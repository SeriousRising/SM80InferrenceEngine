#!/usr/bin/env python3
"""SM80 raw-CUDA sub-warp-private-row GDN recurrence checks and isolated microbench.

Default behavior is a dry run that prints the test plan without touching GPUs.
Pass --execute on an SM80 host (inside the serving container or with PyTorch +
Triton + CUDA driver) to verify numerical parity against the vendored Triton
kernels and measure isolated GPU kernel timings. Pass --sweep with --execute to
compare (LANES_PER_ROW, R_V, WARPS_PER_BLOCK, STREAMING_STORE) geometries.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

H = 16
HV = 48
K = 128
V = 128
KEY_DIM = H * K
VALUE_DIM = HV * V
CONV_DIM = 2 * KEY_DIM + VALUE_DIM
STATE_STRIDE = HV * V * K
INDICES_SEQ_STRIDE = 5
Q_SCALE = 1.0 / math.sqrt(K)

PREFILL_CASES = [
    ("prefill_b1_t1", [1]),
    ("prefill_b1_t5", [5]),
    ("prefill_b1_t80", [80]),
    ("prefill_b3_varlen", [1, 17, 62]),
    ("prefill_b4_null_and_empty", [0, 3, 25, 12]),
]

DECODE_CASES = [
    ("decode_b1_t1", [1]),
    ("decode_b1_t5", [5]),
    ("decode_b4_t5", [5, 5, 5, 5]),
    ("decode_b8_t5", [5] * 8),
    ("decode_b16_t5", [5] * 16),
    ("decode_b4_varlen_null", [0, 1, 3, 5]),
]

BENCH_SHAPES = [
    ("prefill", "r1t80", [80]),
    ("prefill", "r1t16", [16]),
    ("decode", "r1t5", [5]),
    ("decode", "r4t5", [5] * 4),
    ("decode", "r8t5", [5] * 8),
    ("decode", "r16t5", [5] * 16),
]

SWEEP_GEOMETRIES = [
    # (lanes_per_row, r_v, warps_per_block, streaming_store)
    (32, 4, 2, 0),
    (16, 2, 1, 0),
    (16, 2, 2, 0),
    (16, 4, 1, 0),
    (8, 1, 2, 0),
    (8, 2, 1, 0),
    (8, 2, 2, 0),
    (4, 1, 1, 0),
    (4, 1, 2, 0),
]


class Driver:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.lib.cuInit(0)
        self.lib.cuModuleLoadData.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p
        ]
        self.lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
        self.lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p
        ]
        self.lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            *([ctypes.c_uint] * 7),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]

    @staticmethod
    def check(result: int) -> None:
        if result:
            raise RuntimeError(f"CUDA driver error {result}")

    def load(
        self, directory: Path
    ) -> tuple[list[ctypes.c_void_p], dict[str, tuple[dict[str, Any], ctypes.c_void_p]]]:
        modules: dict[str, ctypes.c_void_p] = {}
        digests: dict[str, str] = {}
        functions: dict[str, tuple[dict[str, Any], ctypes.c_void_p]] = {}
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for spec in manifest["kernels"]:
            cubin_name = spec["cubin"]
            if cubin_name not in modules:
                image = (directory / cubin_name).read_bytes()
                digests[cubin_name] = hashlib.sha256(image).hexdigest()
                module = ctypes.c_void_p()
                self.check(self.lib.cuModuleLoadData(ctypes.byref(module), image))
                modules[cubin_name] = module
            if digests[cubin_name] != spec["sha256"]:
                raise RuntimeError(f"hash mismatch for {spec['name']}")
            function = ctypes.c_void_p()
            self.check(
                self.lib.cuModuleGetFunction(
                    ctypes.byref(function),
                    modules[cubin_name],
                    spec["entry_symbol"].encode(),
                )
            )
            functions[spec["name"]] = (spec, function)
        return list(modules.values()), functions

    def unload(self, modules: list[ctypes.c_void_p]) -> None:
        for module in modules:
            self.check(self.lib.cuModuleUnload(module))

    def launch(
        self,
        entry: tuple[dict[str, Any], ctypes.c_void_p],
        grid: tuple[int, int, int],
        arguments: list[Any],
        stream_ptr: int,
    ) -> None:
        import torch

        spec, function = entry
        assert len(arguments) == len(spec["arguments"])
        values = []
        for value, argument in zip(arguments, spec["arguments"], strict=True):
            kind = argument["type"]
            if kind.startswith("*"):
                pointer = value.data_ptr() if isinstance(value, torch.Tensor) else int(value)
                values.append(ctypes.c_uint64(pointer))
            elif kind == "fp32":
                values.append(ctypes.c_float(float(value)))
            elif kind == "i64":
                values.append(ctypes.c_int64(int(value)))
            elif kind == "i32":
                values.append(ctypes.c_int32(int(value)))
            else:
                raise ValueError(f"unsupported arg type {kind}")
        pointers = (ctypes.c_void_p * len(values))(*[ctypes.addressof(v) for v in values])
        block_x = int(spec["num_warps"]) * 32
        shared = int(spec["shared_memory_bytes"])
        self.check(
            self.lib.cuLaunchKernel(
                function,
                grid[0], grid[1], grid[2],
                block_x, 1, 1,
                shared,
                ctypes.c_void_p(stream_ptr),
                pointers,
                None,
            )
        )


def make_prefill_inputs(seq_lens: list[int], device: str, seed: int = 1337, include_null: bool = False):
    import torch

    gen = torch.Generator(device=device).manual_seed(seed)
    batch = len(seq_lens)
    total = sum(seq_lens)
    cu = [0]
    for length in seq_lens:
        cu.append(cu[-1] + length)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)

    slots = batch * INDICES_SEQ_STRIDE + 1
    ssm_state_indices = torch.zeros((batch, INDICES_SEQ_STRIDE), dtype=torch.int32, device=device)
    num_accepted = torch.ones((batch,), dtype=torch.int32, device=device)
    for i in range(batch):
        if include_null and i == batch - 1:
            ssm_state_indices[i, 0] = 0
        else:
            ssm_state_indices[i, 0] = 1 + i * INDICES_SEQ_STRIDE
            if i % 2 == 1 and seq_lens[i] > 0:
                num_accepted[i] = 3
                ssm_state_indices[i, 2] = 1 + i * INDICES_SEQ_STRIDE + 2

    rows = max(total, 1)
    conv_out = torch.randn((rows, CONV_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    A_log = torch.randn((HV,), dtype=torch.float32, device=device, generator=gen) * 0.5 - 1.5
    dt_bias = torch.randn((HV,), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    a = torch.randn((rows, HV), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    b = torch.randn((rows, HV), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    h = torch.randn((slots, HV, V, K), dtype=torch.float32, device=device, generator=gen) * 0.1
    o = torch.full((rows, HV, V), -7.0, dtype=torch.bfloat16, device=device)
    return {
        "conv_out": conv_out,
        "A_log": A_log, "a": a, "b": b, "dt_bias": dt_bias,
        "q": torch.empty((rows, H, K), dtype=torch.bfloat16, device=device),
        "k": torch.empty((rows, H, K), dtype=torch.bfloat16, device=device),
        "v": torch.empty((rows, HV, V), dtype=torch.bfloat16, device=device),
        "prepared_q": torch.empty((rows, H, K), dtype=torch.float32, device=device),
        "prepared_k": torch.empty((rows, H, K), dtype=torch.float32, device=device),
        "decay": torch.empty((rows, HV), dtype=torch.float32, device=device),
        "beta": torch.empty((rows, HV), dtype=torch.float32, device=device),
        "o": o, "h": h,
        "cu_seqlens": cu_seqlens,
        "ssm_state_indices": ssm_state_indices,
        "num_accepted": num_accepted,
        "N": batch, "T": total,
    }


def make_decode_inputs(seq_lens: list[int], device: str, seed: int = 2026, include_null: bool = False):
    import torch

    gen = torch.Generator(device=device).manual_seed(seed)
    batch = len(seq_lens)
    total = sum(seq_lens)
    cu = [0]
    for length in seq_lens:
        cu.append(cu[-1] + length)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)

    slots = batch * INDICES_SEQ_STRIDE + 1
    ssm_state_indices = torch.zeros((batch, INDICES_SEQ_STRIDE), dtype=torch.int32, device=device)
    num_accepted = torch.ones((batch,), dtype=torch.int32, device=device)
    for i in range(batch):
        if include_null and i == batch - 1:
            ssm_state_indices[i, :] = 0
        else:
            for t in range(INDICES_SEQ_STRIDE):
                ssm_state_indices[i, t] = 1 + i * INDICES_SEQ_STRIDE + t
            if i % 2 == 1:
                num_accepted[i] = 2

    rows = max(total, 1)
    q_raw = torch.randn((rows, H, K), dtype=torch.float32, device=device, generator=gen)
    k_raw = torch.randn((rows, H, K), dtype=torch.float32, device=device, generator=gen)
    q = (q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + 1e-6)) * Q_SCALE
    k = k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1e-6)
    v = torch.randn((rows, HV, V), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    decay = torch.empty((rows, HV), dtype=torch.float32, device=device).uniform_(0.5, 0.99, generator=gen)
    beta = torch.empty((rows, HV), dtype=torch.float32, device=device).uniform_(0.05, 0.95, generator=gen)
    h = torch.randn((slots, HV, V, K), dtype=torch.float32, device=device, generator=gen) * 0.1
    o = torch.full((rows, HV, V), -7.0, dtype=torch.bfloat16, device=device)
    return {
        "decay": decay, "beta": beta, "q": q, "k": k, "v": v, "o": o, "h": h,
        "cu_seqlens": cu_seqlens,
        "ssm_state_indices": ssm_state_indices,
        "num_accepted": num_accepted,
        "N": batch, "T": total,
    }


def run_triton_prefill(data: dict[str, Any]) -> tuple[Any, Any]:
    from kernels.layer0.gdn import gdn_unpack_qkv_kernel
    from kernels.layer0.vllm_fused_sigmoid_gating import fused_sigmoid_gating_delta_rule_update_kernel

    h = data["h"].clone()
    o = data["o"].clone()
    rows = max(data["T"], 1)
    gdn_unpack_qkv_kernel[(rows, 80, 1)](
        data["conv_out"], data["q"], data["k"], data["v"],
        KEY_DIM=KEY_DIM, VALUE_DIM=VALUE_DIM, CONV_DIM=CONV_DIM, HEAD_DIM=K,
        num_warps=4, num_stages=2,
    )
    fused_sigmoid_gating_delta_rule_update_kernel[(1, 4, data["N"] * HV)](
        data["A_log"], data["a"], data["b"], data["dt_bias"],
        1.0, 20.0,
        data["q"], data["k"], data["v"], o, h, h,
        data["cu_seqlens"], data["ssm_state_indices"], data["num_accepted"],
        Q_SCALE, data["N"], data["T"],
        B=1, H=H, HV=HV, K=K, V=V, BK=K, BV=32,
        stride_init_state_token=STATE_STRIDE,
        stride_final_state_token=STATE_STRIDE,
        stride_indices_seq=INDICES_SEQ_STRIDE,
        stride_indices_tok=1,
        USE_INITIAL_STATE=True,
        INPLACE_FINAL_STATE=True,
        USE_QK_L2NORM_IN_KERNEL=True,
        IS_VARLEN=True,
        IS_CONTINUOUS_BATCHING=True,
        IS_SPEC_DECODING=True,
        FINAL_STATE_ONLY=True,
        IS_KDA=False,
        num_warps=4,
        num_stages=3,
    )
    return o, h


def run_cuda_prefill(
    driver: Driver,
    functions: dict[str, tuple[dict[str, Any], ctypes.c_void_p]],
    data: dict[str, Any],
    stream_ptr: int,
):
    h = data["h"].clone()
    o = data["o"].clone()
    rows = max(data["T"], 1)
    driver.launch(
        functions["gdn_prefill_prepare"],
        (rows, 80, 1),
        [
            data["conv_out"], data["a"], data["b"], data["A_log"], data["dt_bias"],
            data["prepared_q"], data["prepared_k"], data["v"], data["decay"], data["beta"],
            Q_SCALE, 1.0, 20.0,
        ],
        stream_ptr,
    )
    entry = functions["gdn_prefill_warp"]
    v_tiles = int(entry[0]["constexprs"]["V_TILES"])
    driver.launch(
        entry,
        (v_tiles, data["N"] * HV, 1),
        [
            data["decay"], data["beta"], data["prepared_q"], data["prepared_k"],
            data["v"], o, h, h,
            data["cu_seqlens"], data["ssm_state_indices"], data["num_accepted"],
            data["N"], data["T"],
        ],
        stream_ptr,
    )
    return o, h


def run_triton_decode(data: dict[str, Any], bv: int = 32) -> tuple[Any, Any]:
    from kernels.layer0.gdn_fast import gdn_recurrent_prepared_kernel

    h = data["h"].clone()
    o = data["o"].clone()
    gdn_recurrent_prepared_kernel[(1, V // bv, data["N"] * HV)](
        data["decay"], data["beta"], data["q"], data["k"], data["v"], o, h, h,
        data["cu_seqlens"], data["ssm_state_indices"], data["num_accepted"],
        data["N"], data["T"],
        B=1, H=H, HV=HV, K=K, V=V, BK=K, BV=bv,
        stride_init_state_token=STATE_STRIDE,
        stride_final_state_token=STATE_STRIDE,
        stride_indices_seq=INDICES_SEQ_STRIDE,
        stride_indices_tok=1,
        num_warps=4,
        num_stages=3,
    )
    return o, h


def run_cuda_decode(
    driver: Driver,
    entry: tuple[dict[str, Any], ctypes.c_void_p],
    data: dict[str, Any],
    stream_ptr: int,
):
    h = data["h"].clone()
    o = data["o"].clone()
    v_tiles = int(entry[0]["constexprs"]["V_TILES"])
    driver.launch(
        entry,
        (v_tiles, data["N"] * HV, 1),
        [
            data["decay"], data["beta"], data["q"], data["k"], data["v"], o, h, h,
            data["cu_seqlens"], data["ssm_state_indices"], data["num_accepted"],
            data["N"], data["T"],
        ],
        stream_ptr,
    )
    return o, h


def time_fn(fn, warmup: int, reps: int) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def check_parity(driver: Driver, functions: dict[str, Any], device: str) -> None:
    import torch

    stream_ptr = torch.cuda.current_stream().cuda_stream
    print("=== Prefill parity (CUDA prepare+prefill_warp vs Triton unpack+fused_sigmoid_gating/prefill) ===")
    for label, seq_lens in PREFILL_CASES:
        include_null = "null" in label
        data = make_prefill_inputs(seq_lens, device, include_null=include_null)
        ref_o, ref_h = run_triton_prefill(data)
        got_o, got_h = run_cuda_prefill(driver, functions, data, stream_ptr)
        torch.cuda.synchronize()
        o_diff = (got_o.float() - ref_o.float()).abs()
        h_diff = (got_h - ref_h).abs()
        o_max = float(o_diff.max().item())
        h_max = float(h_diff.max().item())
        exact_o = float((got_o == ref_o).float().mean().item()) * 100.0
        print(f"  {label:28s} o_max={o_max:.3e} exact_bf16={exact_o:6.2f}%  h_max={h_max:.3e}")
        if o_max > 2e-2 or h_max > 5e-4:
            raise AssertionError(f"{label} exceeded parity tolerance: o_max={o_max}, h_max={h_max}")

    print("=== Decode parity (CUDA gdn_recurrent_warp vs Triton gdn_recurrent_prepared) ===")
    for label, seq_lens in DECODE_CASES:
        include_null = "null" in label
        data = make_decode_inputs(seq_lens, device, include_null=include_null)
        ref_o, ref_h = run_triton_decode(data)
        got_o, got_h = run_cuda_decode(driver, functions["gdn_recurrent_warp"], data, stream_ptr)
        torch.cuda.synchronize()
        o_diff = (got_o.float() - ref_o.float()).abs()
        h_diff = (got_h - ref_h).abs()
        o_max = float(o_diff.max().item())
        h_max = float(h_diff.max().item())
        exact_o = float((got_o == ref_o).float().mean().item()) * 100.0
        print(f"  {label:28s} o_max={o_max:.3e} exact_bf16={exact_o:6.2f}%  h_max={h_max:.3e}")
        if o_max > 1e-2 or h_max > 2e-4:
            raise AssertionError(f"{label} exceeded parity tolerance: o_max={o_max}, h_max={h_max}")


def run_benchmark(
    driver: Driver,
    functions: dict[str, Any],
    device: str,
    warmup: int,
    reps: int,
    triton_baseline: dict[str, float] | None = None,
) -> dict[str, float]:
    import torch

    stream_ptr = torch.cuda.current_stream().cuda_stream
    results: dict[str, float] = {}
    for kind, label, seq_lens in BENCH_SHAPES:
        if kind == "prefill":
            data = make_prefill_inputs(seq_lens, device)
            prep = functions["gdn_prefill_prepare"]
            entry = functions["gdn_prefill_warp"]
            v_tiles = int(entry[0]["constexprs"]["V_TILES"])
            rows = max(data["T"], 1)
            h_cuda = data["h"].clone()
            o_cuda = data["o"].clone()
            prep_args = [
                data["conv_out"], data["a"], data["b"], data["A_log"], data["dt_bias"],
                data["prepared_q"], data["prepared_k"], data["v"], data["decay"], data["beta"],
                Q_SCALE, 1.0, 20.0,
            ]
            rec_args = [
                data["decay"], data["beta"], data["prepared_q"], data["prepared_k"],
                data["v"], o_cuda, h_cuda, h_cuda,
                data["cu_seqlens"], data["ssm_state_indices"], data["num_accepted"],
                data["N"], data["T"],
            ]
            def run_cuda():
                driver.launch(prep, (rows, 80, 1), prep_args, stream_ptr)
                driver.launch(entry, (v_tiles, data["N"] * HV, 1), rec_args, stream_ptr)
            cuda_ms = time_fn(run_cuda, warmup, reps)
            if triton_baseline is None:
                from kernels.layer0.gdn import gdn_unpack_qkv_kernel
                from kernels.layer0.vllm_fused_sigmoid_gating import fused_sigmoid_gating_delta_rule_update_kernel
                h_tri = data["h"].clone()
                o_tri = data["o"].clone()
                def run_tri():
                    gdn_unpack_qkv_kernel[(rows, 80, 1)](
                        data["conv_out"], data["q"], data["k"], data["v"],
                        KEY_DIM=KEY_DIM, VALUE_DIM=VALUE_DIM, CONV_DIM=CONV_DIM, HEAD_DIM=K,
                        num_warps=4, num_stages=2,
                    )
                    fused_sigmoid_gating_delta_rule_update_kernel[(1, 4, data["N"] * HV)](
                        data["A_log"], data["a"], data["b"], data["dt_bias"],
                        1.0, 20.0,
                        data["q"], data["k"], data["v"], o_tri, h_tri, h_tri,
                        data["cu_seqlens"], data["ssm_state_indices"], data["num_accepted"],
                        Q_SCALE, data["N"], data["T"],
                        B=1, H=H, HV=HV, K=K, V=V, BK=K, BV=32,
                        stride_init_state_token=STATE_STRIDE,
                        stride_final_state_token=STATE_STRIDE,
                        stride_indices_seq=INDICES_SEQ_STRIDE,
                        stride_indices_tok=1,
                        USE_INITIAL_STATE=True, INPLACE_FINAL_STATE=True,
                        USE_QK_L2NORM_IN_KERNEL=True, IS_VARLEN=True,
                        IS_CONTINUOUS_BATCHING=True, IS_SPEC_DECODING=True,
                        FINAL_STATE_ONLY=True, IS_KDA=False,
                        num_warps=4, num_stages=3,
                    )
                tri_ms = time_fn(run_tri, warmup, reps)
            else:
                tri_ms = triton_baseline[label]
        else:
            data = make_decode_inputs(seq_lens, device)
            entry = functions["gdn_recurrent_warp"]
            v_tiles = int(entry[0]["constexprs"]["V_TILES"])
            grid = (v_tiles, data["N"] * HV, 1)
            h_cuda = data["h"].clone()
            o_cuda = data["o"].clone()
            args = [
                data["decay"], data["beta"], data["q"], data["k"], data["v"], o_cuda, h_cuda, h_cuda,
                data["cu_seqlens"], data["ssm_state_indices"], data["num_accepted"],
                data["N"], data["T"],
            ]
            cuda_ms = time_fn(lambda: driver.launch(entry, grid, args, stream_ptr), warmup, reps)
            if triton_baseline is None:
                from kernels.layer0.gdn_fast import gdn_recurrent_prepared_kernel
                h_tri = data["h"].clone()
                o_tri = data["o"].clone()
                tri_ms = time_fn(
                    lambda: gdn_recurrent_prepared_kernel[(1, 4, data["N"] * HV)](
                        data["decay"], data["beta"], data["q"], data["k"], data["v"], o_tri, h_tri, h_tri,
                        data["cu_seqlens"], data["ssm_state_indices"], data["num_accepted"],
                        data["N"], data["T"],
                        B=1, H=H, HV=HV, K=K, V=V, BK=K, BV=32,
                        stride_init_state_token=STATE_STRIDE,
                        stride_final_state_token=STATE_STRIDE,
                        stride_indices_seq=INDICES_SEQ_STRIDE,
                        stride_indices_tok=1,
                        num_warps=4, num_stages=3,
                    ),
                    warmup, reps,
                )
            else:
                tri_ms = triton_baseline[label]
        results[label] = cuda_ms
        if triton_baseline is None:
            results[f"triton_{label}"] = tri_ms
        speedup = tri_ms / cuda_ms if cuda_ms > 0 else 0.0
        print(f"  {kind:7s} {label:7s}: triton={tri_ms*1000:7.1f} us  cuda={cuda_ms*1000:7.1f} us  speedup={speedup:5.2f}x  (x20L: {tri_ms*20:5.2f} -> {cuda_ms*20:5.2f} ms)")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, default=ROOT / "build/kernels/gdn_cuda")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--reps", type=int, default=40)
    parser.add_argument("--execute", action="store_true", help="run GPU parity and timing checks")
    parser.add_argument("--sweep", action="store_true", help="with --execute, sweep warp/row/streaming geometries")
    args = parser.parse_args()

    if not args.execute:
        print("DRY RUN (pass --execute to run GPU parity and benchmark checks)")
        print(f"  kernels: {args.kernels}")
        print(f"  device:  cuda:{args.device}")
        print(f"  prefill parity cases: {[label for label, _ in PREFILL_CASES]}")
        print(f"  decode parity cases:  {[label for label, _ in DECODE_CASES]}")
        print(f"  benchmark shapes:     {[label for _, label, _ in BENCH_SHAPES]}")
        if args.sweep:
            print(f"  sweep geometries:     {SWEEP_GEOMETRIES}")
        return

    import torch
    from tools.gdn_cuda import build_gdn_cuda

    torch.cuda.set_device(args.device)
    device = f"cuda:{args.device}"
    driver = Driver()
    modules, functions = driver.load(args.kernels)
    try:
        check_parity(driver, functions, device)
        print("=== Isolated kernel timings (median of reps) ===")
        base = run_benchmark(driver, functions, device, args.warmup, args.reps)
    finally:
        driver.unload(modules)

    if args.sweep:
        triton_times = {label: base[f"triton_{label}"] for _, label, _ in BENCH_SHAPES}
        print("=== Geometry sweep (LANES_PER_ROW, R_V, WARPS_PER_BLOCK, STREAMING_STORE) ===")
        for lanes, r_v, warps, streaming in SWEEP_GEOMETRIES:
            with tempfile.TemporaryDirectory(prefix="gdn-sweep-") as tmp:
                out = Path(tmp)
                manifest = build_gdn_cuda(
                    out,
                    lanes_per_row=lanes,
                    r_v=r_v,
                    warps_per_block=warps,
                    streaming_store=streaming,
                )
                v_tiles = manifest["kernels"][1]["constexprs"]["V_TILES"]
                mods, funcs = driver.load(out)
                try:
                    print(f"-- L={lanes} R_V={r_v} WARPS={warps} STREAMING={streaming} (V_TILES={v_tiles}) --")
                    run_benchmark(driver, funcs, device, args.warmup, args.reps, triton_baseline=triton_times)
                finally:
                    driver.unload(mods)


if __name__ == "__main__":
    main()
