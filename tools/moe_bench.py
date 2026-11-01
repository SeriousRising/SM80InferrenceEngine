#!/usr/bin/env python3
"""Benchmark vLLM's NVFP4 Marlin MoE path at Qwen decode shapes.

Run inside the serving image: python3 /t/moe_bench.py [gpu]. Bandwidth counts
unique packed expert weights and scales selected by routing, not measured DRAM traffic.
"""
import inspect
import json
import sys
from types import SimpleNamespace

import torch
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    prepare_nvfp4_moe_layer_for_marlin,
)
from vllm.scalar_type import scalar_types

E, TOPK, K, N, GROUP = 512, 10, 2560, 640, 16
REPEAT, PEAK_GBPS = 20, 1592


def check_api():
    prep = set(inspect.signature(prepare_nvfp4_moe_layer_for_marlin).parameters)
    assert {"layer", "w13", "w13_scale", "w13_scale_2", "w2", "w2_scale",
            "w2_scale_2", "is_act_and_mul"} <= prep, "NVFP4 Marlin prep API changed"
    call = set(inspect.signature(fused_marlin_moe).parameters)
    assert {"hidden_states", "w1", "w2", "bias1", "bias2", "w1_scale", "w2_scale",
            "topk_weights", "topk_ids", "quant_type_id", "global_num_experts",
            "global_scale1", "global_scale2", "workspace", "intermediate_cache13",
            "intermediate_cache2", "output"} <= call, (
                "fused_marlin_moe API changed")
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
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(7):
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / REPEAT)
    return sorted(times)[3]


def rand_scales(shape):
    values = torch.randint(0x30, 0x38, shape, dtype=torch.uint8, device="cuda")
    return values.view(torch.float8_e4m3fn)


def prepare_weights():
    layer = SimpleNamespace(num_experts=E, hidden_size=K,
                            intermediate_size_per_partition=N,
                            params_dtype=torch.bfloat16)
    w13 = torch.randint(256, (E, 2 * N, K // 2), dtype=torch.uint8, device="cuda")
    w2 = torch.randint(256, (E, K, N // 2), dtype=torch.uint8, device="cuda")
    w13s = rand_scales((E, 2 * N, K // GROUP))
    w2s = rand_scales((E, K, N // GROUP))
    g13 = torch.full((E,), 1 / 448, dtype=torch.float32, device="cuda")
    g2 = torch.full((E,), 1 / 448, dtype=torch.float32, device="cuda")
    w13, w13s, g13, w2, w2s, g2 = prepare_nvfp4_moe_layer_for_marlin(
        layer=layer, w13=w13, w13_scale=w13s, w13_scale_2=g13,
        w2=w2, w2_scale=w2s, w2_scale_2=g2, is_act_and_mul=True)
    assert w13.dtype == torch.int32 and w2.dtype == torch.int32, (
        "Marlin prep did not produce packed int32 weights")
    assert w13s.dtype == torch.float8_e4m3fn and w2s.dtype == torch.float8_e4m3fn, (
        "Marlin prep did not produce FP8 block scales")
    return layer, w13, w13s, g13, w2, w2s, g2


def bench(m, shared, weights, bytes_per_expert):
    layer, w13, w13s, g13, w2, w2s, g2 = weights
    x = torch.randn(m, K, dtype=torch.bfloat16, device="cuda")
    logits = torch.randn(m, E, device="cuda")
    topk_weights, topk_ids = logits.topk(TOPK, dim=-1)
    topk_weights = torch.softmax(topk_weights, dim=-1)
    if shared:
        topk_ids = topk_ids[:1].expand(m, -1).contiguous()
        topk_weights = topk_weights[:1].expand(m, -1).contiguous()
    cache13 = torch.empty(m * TOPK * max(2 * N, K), dtype=x.dtype, device="cuda")
    cache2 = torch.empty(m * TOPK * max(N, K), dtype=x.dtype, device="cuda")
    output = torch.empty_like(x)

    def call():
        fused_marlin_moe(
            hidden_states=x, w1=w13, w2=w2, bias1=None, bias2=None,
            w1_scale=w13s, w2_scale=w2s, topk_weights=topk_weights,
            topk_ids=topk_ids, quant_type_id=scalar_types.float4_e2m1f.id,
            global_num_experts=E, global_scale1=g13, global_scale2=g2,
            workspace=layer.workspace, intermediate_cache13=cache13,
            intermediate_cache2=cache2, output=output)

    ms = graph_time(call)
    distinct = topk_ids.unique().numel()
    weight_bytes = distinct * bytes_per_expert
    gbps = weight_bytes / ms / 1e6
    return {"m": m, "routing": "shared_10" if shared else "random",
            "ms": round(ms, 5), "distinct_experts": distinct,
            "expert_weight_bytes": weight_bytes, "effective_GBps": round(gbps, 1),
            "percent_of_1592_GBps": round(100 * gbps / PEAK_GBPS, 1)}


def main():
    assert torch.cuda.is_available(), "CUDA GPU required"
    torch.cuda.set_device(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    torch.manual_seed(0)
    check_api()
    weights = prepare_weights()
    packed = weights[1:]
    total_bytes = sum(t.numel() * t.element_size() for t in packed)
    assert total_bytes % E == 0, "Unexpected per-expert Marlin layout"
    bytes_per_expert = total_bytes // E
    print(json.dumps({"device": torch.cuda.get_device_name(), "graph_calls": REPEAT,
                      "bytes_per_expert": bytes_per_expert, "peak_GBps": PEAK_GBPS}))
    for m in (1, 5, 8, 16, 40):
        print(json.dumps(bench(m, False, weights, bytes_per_expert)), flush=True)
    print(json.dumps(bench(5, True, weights, bytes_per_expert)), flush=True)


if __name__ == "__main__":
    main()
