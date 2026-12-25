#!/usr/bin/env python3
"""Original-layout NVFP4 MoE decode prototype; run in the serving image."""
import inspect
import json
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    prepare_nvfp4_moe_layer_for_marlin,
)
from vllm.scalar_type import scalar_types

E, TOPK, K, N, GROUP = 512, 10, 2560, 640, 16
REPEAT, PEAK_GBPS = 20, float(os.environ.get("SM80_PEAK_GBPS", "1592"))
CONFIGS = [
    triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=3)
    for bn, bk, w in ((32, 64, 4), (32, 128, 4), (64, 64, 4), (64, 128, 8))
]


@triton.jit
def _e2m1(nibble):
    magnitude = nibble & 7
    bits = 0x3F000000 + (magnitude.to(tl.int32) << 22)
    value = bits.to(tl.float32, bitcast=True)
    value = tl.where(magnitude == 0, 0.0, value)
    value = tl.where(magnitude == 1, 0.5, value)
    return tl.where((nibble & 8) != 0, -value, value)


@triton.jit
def _e4m3(bits):
    # Triton cannot convert fp8e4nv on SM80, so decode E4M3 block scales from their bits.
    b = bits.to(tl.int32)
    exp = (b >> 3) & 15
    man = b & 7
    normal = (((exp + 120) << 23) | (man << 20)).to(tl.float32, bitcast=True)
    value = tl.where(exp == 0, man.to(tl.float32) * 0.001953125, normal)
    return tl.where((b >> 7) == 1, -value, value)


@triton.jit
def _dequant_tile(packed, scales):
    low = _e2m1(packed & 15) * scales
    high = _e2m1((packed >> 4) & 15) * scales
    return tl.trans(tl.interleave(low, high)).to(tl.bfloat16)


@triton.autotune(configs=CONFIGS, key=["K", "N", "TOPK"])
@triton.jit
def _gate_up_kernel(x, w, scales, global_scales, topk_ids, act,
                    K: tl.constexpr, N: tl.constexpr, TOPK: tl.constexpr,
                    GSTRIDE: tl.constexpr, BLOCK_N: tl.constexpr,
                    BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    pair = pid // (N // BLOCK_N)
    offs_n = (pid % (N // BLOCK_N)) * BLOCK_N + tl.arange(0, BLOCK_N)
    token = pair // TOPK
    expert = tl.load(topk_ids + pair)
    offs_m = tl.arange(0, 16)
    offs_kp = tl.arange(0, BLOCK_K // 2)
    acc_gate = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    acc_up = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(x + token * K + offs_m[:, None] * 0 + k0
                    + tl.arange(0, BLOCK_K)[None, :],
                    mask=offs_m[:, None] == 0, other=0.0)
        kp = k0 // 2 + offs_kp
        qbase = w + expert * (2 * N * (K // 2)) + kp[None, :]
        sbase = scales + expert * (2 * N * (K // GROUP)) + (kp[None, :] // 8)
        qg = tl.load(qbase + offs_n[:, None] * (K // 2))
        qu = tl.load(qbase + (N + offs_n[:, None]) * (K // 2))
        sg = tl.load(sbase + offs_n[:, None] * (K // GROUP))
        su = tl.load(sbase + (N + offs_n[:, None]) * (K // GROUP))
        sg = _e4m3(sg)
        su = _e4m3(su)
        acc_gate = tl.dot(a, _dequant_tile(qg, sg), acc=acc_gate)
        acc_up = tl.dot(a, _dequant_tile(qu, su), acc=acc_up)
    gate_scale = tl.load(global_scales + expert * GSTRIDE)
    up_scale = tl.load(global_scales + expert * GSTRIDE + (1 if GSTRIDE == 2 else 0))
    gate = acc_gate * gate_scale
    up = acc_up * up_scale
    result = tl.sum(gate * tl.sigmoid(gate) * up, axis=0)
    tl.store(act + pair * N + offs_n, result.to(tl.bfloat16))


@triton.autotune(configs=CONFIGS, key=["K", "N", "TOPK"])
@triton.jit
def _down_kernel(act, w, scales, global_scales, topk_weights, topk_ids, out,
                 K: tl.constexpr, N: tl.constexpr, TOPK: tl.constexpr,
                 BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    pair = pid // (K // BLOCK_N)
    offs_k = (pid % (K // BLOCK_N)) * BLOCK_N + tl.arange(0, BLOCK_N)
    expert = tl.load(topk_ids + pair)
    offs_m = tl.arange(0, 16)
    offs_np = tl.arange(0, BLOCK_K // 2)
    acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_K):
        a = tl.load(act + pair * N + offs_m[:, None] * 0 + n0
                    + tl.arange(0, BLOCK_K)[None, :],
                    mask=offs_m[:, None] == 0, other=0.0)
        np = n0 // 2 + offs_np
        q = tl.load(w + expert * (K * (N // 2)) + offs_k[:, None] * (N // 2)
                    + np[None, :])
        s = tl.load(scales + expert * (K * (N // GROUP))
                    + offs_k[:, None] * (N // GROUP) + np[None, :] // 8)
        s = _e4m3(s)
        acc = tl.dot(a, _dequant_tile(q, s), acc=acc)
    weight = tl.load(topk_weights + pair)
    global_scale = tl.load(global_scales + expert)
    result = tl.sum(acc, axis=0) * weight * global_scale
    tl.store(out + pair * K + offs_k, result.to(tl.bfloat16))


def nvfp4_moe(x, w13, w13s, g13, w2, w2s, g2, topk_weights, topk_ids):
    m, k = x.shape
    e, two_n, kp = w13.shape
    n = two_n // 2
    topk = topk_ids.shape[1]
    assert m <= 16 and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert w13.dtype == w2.dtype == torch.uint8 and kp * 2 == k
    assert w13s.dtype == w2s.dtype == torch.float8_e4m3fn
    assert w13s.shape == (e, two_n, k // GROUP) and w2.shape == (e, k, n // 2)
    assert w2s.shape == (e, k, n // GROUP) and g13.shape == (e, 2) and g2.shape == (e,)
    assert k % 128 == n % 128 == 0 and topk_weights.dtype == torch.float32
    assert all(t.is_contiguous() for t in (w13, w13s, g13, w2, w2s, g2,
                                           topk_weights, topk_ids))
    act = torch.empty((m, topk, n), dtype=x.dtype, device=x.device)
    partial = torch.empty((m, topk, k), dtype=x.dtype, device=x.device)
    grid13 = lambda meta: (m * topk * (n // meta["BLOCK_N"]),)
    grid2 = lambda meta: (m * topk * (k // meta["BLOCK_N"]),)
    _gate_up_kernel[grid13](x, w13, w13s.view(torch.uint8), g13, topk_ids, act,
                            K=k, N=n, TOPK=topk, GSTRIDE=g13.stride(0))
    _down_kernel[grid2](act, w2, w2s.view(torch.uint8), g2, topk_weights,
                        topk_ids, partial, K=k, N=n, TOPK=topk)
    return torch.sum(partial, dim=1, out=torch.empty_like(x))


def check_api():
    prep = set(inspect.signature(prepare_nvfp4_moe_layer_for_marlin).parameters)
    assert {"layer", "w13", "w13_scale", "w13_scale_2", "w2", "w2_scale",
            "w2_scale_2", "is_act_and_mul"} <= prep, "NVFP4 Marlin prep API changed"
    sig = inspect.signature(fused_marlin_moe)
    assert {"hidden_states", "w1", "w2", "bias1", "bias2", "w1_scale", "w2_scale",
            "topk_weights", "topk_ids", "quant_type_id", "global_num_experts",
            "global_scale1", "global_scale2", "workspace", "intermediate_cache13",
            "intermediate_cache2", "output"} <= set(sig.parameters), (
                "fused_marlin_moe API changed")
    assert sig.parameters["apply_router_weight_on_input"].default is False
    assert sig.parameters["activation"].default.value == "silu"
    assert hasattr(scalar_types.float4_e2m1f, "id"), "FP4 Marlin scalar type changed"


def graph_time(fn):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(REPEAT):
            fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(7):
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / REPEAT)
    return sorted(times)[3]


def rand_scales(shape):
    return torch.randint(0x30, 0x38, shape, dtype=torch.uint8,
                         device="cuda").view(torch.float8_e4m3fn)


def prepare_weights():
    layer = SimpleNamespace(num_experts=E, hidden_size=K,
                            intermediate_size_per_partition=N, params_dtype=torch.bfloat16)
    w13 = torch.randint(256, (E, 2 * N, K // 2), dtype=torch.uint8, device="cuda")
    w2 = torch.randint(256, (E, K, N // 2), dtype=torch.uint8, device="cuda")
    w13s, w2s = rand_scales((E, 2 * N, K // GROUP)), rand_scales((E, K, N // GROUP))
    g13 = torch.full((E, 2), 1 / 448, dtype=torch.float32, device="cuda")
    g2 = torch.full((E,), 1 / 448, dtype=torch.float32, device="cuda")
    original = (w13, w13s, g13, w2, w2s, g2)
    marlin = prepare_nvfp4_moe_layer_for_marlin(
        layer=layer, w13=w13, w13_scale=w13s, w13_scale_2=g13[:, 0].contiguous(),
        w2=w2, w2_scale=w2s, w2_scale_2=g2, is_act_and_mul=True)
    assert marlin[0].dtype == marlin[3].dtype == torch.int32
    assert marlin[1].dtype == marlin[4].dtype == torch.float8_e4m3fn
    return original, (layer, *marlin)


def dequant(q, scales, global_scale):
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device=q.device)
    low = lut[(q & 7).long()] * torch.where((q & 8) != 0, -1., 1.)
    high = lut[((q >> 4) & 7).long()] * torch.where((q & 0x80) != 0, -1., 1.)
    values = torch.stack((low, high), dim=-1).flatten(-2)
    return values * scales.float().repeat_interleave(GROUP, dim=-1) * global_scale


def dense_reference(x, original, topk_weights, topk_ids):
    w13, w13s, g13, w2, w2s, g2 = original
    ref = torch.empty((x.shape[0], K), dtype=torch.float32, device=x.device)
    for t in range(x.shape[0]):
        acc = torch.zeros(K, dtype=torch.float32, device=x.device)
        for j in range(TOPK):
            e = topk_ids[t, j].item()
            gate = F.linear(x[t:t + 1].float(), dequant(w13[e, :N], w13s[e, :N], g13[e, 0]))
            up = F.linear(x[t:t + 1].float(), dequant(w13[e, N:], w13s[e, N:], g13[e, 1]))
            h = F.silu(gate) * up
            acc += F.linear(h, dequant(w2[e], w2s[e], g2[e])).squeeze(0) * topk_weights[t, j]
        ref[t] = acc
    return ref


def rel_err(got, ref):
    return ((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)).item()


def bench(m, original, marlin, bytes_per_expert):
    w13, w13s, g13, w2, w2s, g2 = original
    layer, mw13, mw13s, mg13, mw2, mw2s, mg2 = marlin
    x = torch.randn(m, K, dtype=torch.bfloat16, device="cuda")
    logits = torch.randn(m, E, device="cuda")
    topk_weights, topk_ids = logits.topk(TOPK, dim=-1)
    topk_weights = torch.softmax(topk_weights, dim=-1)
    cache13 = torch.empty(m * TOPK * max(2 * N, K), dtype=x.dtype, device="cuda")
    cache2 = torch.empty(m * TOPK * max(N, K), dtype=x.dtype, device="cuda")
    marlin_out = torch.empty_like(x)

    def marlin_call():
        fused_marlin_moe(hidden_states=x, w1=mw13, w2=mw2, bias1=None, bias2=None,
            w1_scale=mw13s, w2_scale=mw2s, topk_weights=topk_weights, topk_ids=topk_ids,
            quant_type_id=scalar_types.float4_e2m1f.id, global_num_experts=E,
            global_scale1=mg13, global_scale2=mg2, workspace=layer.workspace,
            intermediate_cache13=cache13, intermediate_cache2=cache2, output=marlin_out)

    def triton_call():
        return nvfp4_moe(x, w13, w13s, g13, w2, w2s, g2, topk_weights, topk_ids)

    marlin_call()
    got = triton_call()
    ref = dense_reference(x, original, topk_weights, topk_ids)
    errors = {"rel_err_vs_dense": rel_err(got, ref), "rel_err_vs_marlin": rel_err(got, marlin_out),
              "marlin_rel_err_vs_dense": rel_err(marlin_out, ref)}
    marlin_ms, triton_ms = graph_time(marlin_call), graph_time(triton_call)
    distinct = topk_ids.unique().numel()
    weight_bytes = distinct * bytes_per_expert
    return {"m": m, **errors, "marlin_ms": round(marlin_ms, 5),
            "triton_ms": round(triton_ms, 5), "speedup_vs_marlin": round(marlin_ms / triton_ms, 3),
            "distinct_experts": distinct, "expert_weight_bytes": weight_bytes,
            "triton_effective_GBps": round(weight_bytes / triton_ms / 1e6, 1),
            "triton_percent_of_1592_GBps": round(100 * weight_bytes / triton_ms / 1e6 / PEAK_GBPS, 1)}


def main():
    assert torch.cuda.is_available(), "CUDA GPU required"
    torch.cuda.set_device(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    torch.manual_seed(0)
    check_api()
    original, marlin = prepare_weights()
    total_bytes = sum(t.numel() * t.element_size() for t in original)
    assert total_bytes % E == 0
    bytes_per_expert = total_bytes // E
    print(json.dumps({"device": torch.cuda.get_device_name(), "graph_calls": REPEAT,
                      "original_bytes_per_expert": bytes_per_expert, "peak_GBps": PEAK_GBPS}))
    results = [bench(m, original, marlin, bytes_per_expert) for m in (1, 5, 8, 16)]
    for result in results:
        print(json.dumps(result), flush=True)
    m5 = results[1]
    print(json.dumps({"max_rel_err_vs_dense": max(r["rel_err_vs_dense"] for r in results),
                      "max_rel_err_vs_marlin": max(r["rel_err_vs_marlin"] for r in results),
                      "m5_speedup": m5["speedup_vs_marlin"],
                      "integrate_at_least_25pct_faster": m5["speedup_vs_marlin"] >= 1.25}))


if __name__ == "__main__":
    main()
