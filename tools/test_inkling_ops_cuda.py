"""Isolated parity and timing harness for Inkling-2-Mini & DSpark SM80 CUDA kernels (Unit I6).

Default behavior is a dry run (writes no files, requires no GPU/nvcc/torch).
Pass --execute in an approved SM80 GPU window to compile both cubins, verify
exact parity against tools/reference_inkling2.py across all 20 kernels, and
measure GPU latency per case.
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import reference_inkling2 as ref
from tools.inkling_ops_cuda import (
    DSPARK_INTERMEDIATE,
    GATE_RANK,
    HIDDEN_SIZE,
    KERNEL_CONFIGS,
    KV_CHANNELS,
    MARKOV_RANK,
    SCONV_K,
    TOPK_CANDIDATES,
    TOPK_MAX_SPLITS,
    UNPADDED_VOCAB_SIZE,
    VOCAB_SIZE,
    build_inkling_ops_cuda,
)

SOFTCAP = 30.0
EPS = 1e-6

DEFAULT_CASES: list[dict[str, Any]] = [
    {
        "group": "attn_residual",
        "kernel": "attn_residual_cuda",
        "cases": [
            {"m": 1, "h": HIDDEN_SIZE, "num_blocks": 0, "num_queries": 1, "normalize_values": 1},
            {"m": 1, "h": HIDDEN_SIZE, "num_blocks": 4, "num_queries": 1, "normalize_values": 1},
            {"m": 8, "h": HIDDEN_SIZE, "num_blocks": 4, "num_queries": 3, "normalize_values": 1},
            {"m": 8, "h": HIDDEN_SIZE, "num_blocks": 2, "num_queries": 4, "normalize_values": 1},
            {"m": 32, "h": HIDDEN_SIZE, "num_blocks": 8, "num_queries": 3, "normalize_values": 0},
        ],
    },
    {
        "group": "message_gate",
        "kernels": [
            "dual_rmsnorm_concat_bf16_cuda",
            "message_gate_apply_cuda",
            "message_gate_fused_cuda",
        ],
        "cases": [
            {"m": 1, "h": HIDDEN_SIZE, "rank": GATE_RANK},
            {"m": 8, "h": HIDDEN_SIZE, "rank": GATE_RANK},
            {"m": 32, "h": HIDDEN_SIZE, "rank": GATE_RANK},
        ],
    },
    {
        "group": "norm_and_cast_utils",
        "kernels": [
            "rmsnorm_f32_to_bf16_cuda",
            "rmsnorm_bf16_to_bf16_cuda",
            "bf16_to_f32_cuda",
            "residual_add_f32_to_bf16_cuda",
        ],
        "cases": [
            {"m": 1, "h": HIDDEN_SIZE},
            {"m": 8, "h": HIDDEN_SIZE},
            {"m": 64, "h": HIDDEN_SIZE},
        ],
    },
    {
        "group": "sconv4",
        "kernels": [
            "static_sconv4_cuda",
            "dynamic_sconv4_cuda",
            "sconv4_commit_cuda",
        ],
        "cases": [
            {"kind": "static_prefill_decode", "b": 4, "c": HIDDEN_SIZE, "seq_lens": [1, 3, 8, 16]},
            {"kind": "static_spec_rollback", "b": 4, "c": KV_CHANNELS, "verify_len": 8},
            {"kind": "dynamic_prefill_decode", "b": 4, "c": KV_CHANNELS, "head_dim": 128, "seq_lens": [1, 3, 8, 16]},
            {"kind": "dynamic_spec_rollback", "b": 4, "c": KV_CHANNELS, "head_dim": 128, "verify_len": 8},
        ],
    },
    {
        "group": "dspark_helpers",
        "kernels": [
            "dflare_mix_norm_cuda",
            "fused_add_rmsnorm_bf16_cuda",
            "silu_mul_bf16_cuda",
            "dspark_markov_rnn_step_cuda",
            "dspark_add_bias_softcap_bf16_cuda",
        ],
        "cases": [
            {"m": 8, "h": HIDDEN_SIZE, "inter": DSPARK_INTERMEDIATE, "rank": MARKOV_RANK, "v_stride": VOCAB_SIZE, "v_active": UNPADDED_VOCAB_SIZE},
        ],
    },
    {
        "group": "lm_topk_softcap",
        "kernels": [
            "lm_topk_softcap_f32_split_cuda",
            "lm_topk_softcap_f32_merge_cuda",
            "lm_topk_softcap_bf16_split_cuda",
            "lm_topk_softcap_bf16_merge_cuda",
        ],
        "cases": [
            {"name": "target_f32_m1", "dtype": "f32", "m": 1, "v_stride": VOCAB_SIZE, "v_active": UNPADDED_VOCAB_SIZE, "cap": SOFTCAP, "mapped": 0, "special": "normal"},
            {"name": "target_f32_m8", "dtype": "f32", "m": 8, "v_stride": VOCAB_SIZE, "v_active": UNPADDED_VOCAB_SIZE, "cap": SOFTCAP, "mapped": 0, "special": "normal"},
            {"name": "target_f32_ties_sat", "dtype": "f32", "m": 4, "v_stride": VOCAB_SIZE, "v_active": UNPADDED_VOCAB_SIZE, "cap": SOFTCAP, "mapped": 0, "special": "ties"},
            {"name": "target_f32_nan", "dtype": "f32", "m": 3, "v_stride": VOCAB_SIZE, "v_active": UNPADDED_VOCAB_SIZE, "cap": SOFTCAP, "mapped": 0, "special": "nan"},
            {"name": "target_f32_nocap", "dtype": "f32", "m": 2, "v_stride": VOCAB_SIZE, "v_active": UNPADDED_VOCAB_SIZE, "cap": 0.0, "mapped": 0, "special": "normal"},
            {"name": "dspark_bf16_m1", "dtype": "bf16", "m": 1, "v_stride": VOCAB_SIZE, "v_active": UNPADDED_VOCAB_SIZE, "cap": SOFTCAP, "mapped": 0, "special": "normal"},
            {"name": "dspark_bf16_m8_mapped", "dtype": "bf16", "m": 8, "v_stride": 65536, "v_active": 65000, "cap": SOFTCAP, "mapped": 1, "special": "normal"},
            {"name": "dspark_bf16_ties_sat", "dtype": "bf16", "m": 4, "v_stride": VOCAB_SIZE, "v_active": UNPADDED_VOCAB_SIZE, "cap": SOFTCAP, "mapped": 1, "special": "ties"},
            {"name": "dspark_bf16_nan", "dtype": "bf16", "m": 3, "v_stride": VOCAB_SIZE, "v_active": UNPADDED_VOCAB_SIZE, "cap": SOFTCAP, "mapped": 1, "special": "nan"},
            {"name": "dspark_bf16_nocap", "dtype": "bf16", "m": 2, "v_stride": VOCAB_SIZE, "v_active": UNPADDED_VOCAB_SIZE, "cap": 0.0, "mapped": 0, "special": "normal"},
        ],
    },
    {
        "group": "fused_projections_ik3",
        "kernels": [
            "unpack_qrsg_bf16_cuda",
            "unpack_kv_bf16_cuda",
            "message_gate_apply_fg_cuda",
            "static_sconv4_epilogue_cuda",
        ],
        "cases": [
            {"m": 1, "b": 1, "h": HIDDEN_SIZE, "q_dim": 3072, "r_dim": 384, "s_dim": 24, "g_dim": 3072, "kv_dim": KV_CHANNELS},
            {"m": 16, "b": 4, "h": HIDDEN_SIZE, "q_dim": 3072, "r_dim": 384, "s_dim": 24, "g_dim": 3072, "kv_dim": KV_CHANNELS},
        ],
    },
]


def splits_for_v(v_active: int) -> int:
    return 32 if v_active <= 131072 else 64


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def reference_softcap_topk_row(
    row_vals: np.ndarray,
    *,
    v_active: int,
    cap: float,
    bf16_mode: bool,
    topk: int = TOPK_CANDIDATES,
) -> tuple[list[float], list[int], int]:
    """Exact CPU reference for softcapped top-k + argmax over 0..v_active."""
    active = np.asarray(row_vals[:v_active], dtype=np.float32).copy()
    if bf16_mode:
        active = ref.bf16_round(active)
    if cap > 0.0:
        cap_f = np.float32(cap)
        scaled = (active / cap_f).astype(np.float32)
        active = (cap_f * np.tanh(scaled).astype(np.float32)).astype(np.float32)
        if bf16_mode:
            active = ref.bf16_round(active)

    nan_positions = np.flatnonzero(np.isnan(active))
    if nan_positions.size > 0:
        first_nan = int(nan_positions[0])
        return [float("nan")], [first_nan], first_nan

    # Canonicalize -0.0 -> +0.0, stable descending value with ascending index tie-break.
    active = np.where(active == np.float32(0.0), np.float32(0.0), active)
    # Sort descending by value, ascending by index using exact IEEE-754 order keys.
    bits = active.view(np.uint32)
    keys = np.where(bits >= np.uint32(0x8000_0000), ~bits, bits | np.uint32(0x8000_0000))
    order = np.lexsort((np.arange(v_active, dtype=np.int64), -keys.astype(np.int64)))
    k_take = min(topk, v_active)
    ids = [int(i) for i in order[:k_take]]
    vals = [float(active[i]) for i in ids]
    while len(ids) < topk:
        ids.append(0)
        vals.append(float("-inf"))
    return vals, ids, ids[0]


def reference_markov_rnn_step(
    state_in: np.ndarray, raw: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy oracle matching dspark.py:184-188 & reference_inkling2.py:1475-1480."""
    rank = state_in.shape[-1]
    s = ref.bf16_round(state_in)
    r = ref.bf16_round(raw)
    g_raw = r[..., :rank]
    c_raw = r[..., rank : 2 * rank]
    o_raw = r[..., 2 * rank : 3 * rank]

    gate = ref.bf16_round(ref.sigmoid_f32(g_raw))
    cand = ref.bf16_round(np.tanh(c_raw).astype(np.float32))
    one_minus_gate = ref.bf16_round(np.float32(1.0) - gate)
    state_out = ref.bf16_round(
        ref.bf16_round(gate * s) + ref.bf16_round(one_minus_gate * cand)
    )
    latent_out = ref.bf16_round(np.tanh(o_raw).astype(np.float32))
    return state_out, latent_out


class Driver:
    """Minimal libcuda driver loader with per-kernel SHA-256 verification."""

    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self.lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        self._modules: list[ctypes.c_void_p] = []

    def _check(self, status: int, label: str) -> None:
        if status != 0:
            raise RuntimeError(f"CUDA driver call {label} failed with status {status}")

    def load_pack(self, pack_dir: Path) -> dict[str, ctypes.c_void_p]:
        manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != "sm80-cuda-kernels/v1":
            raise RuntimeError(f"unexpected manifest format: {manifest.get('format')!r}")

        loaded_modules: dict[str, ctypes.c_void_p] = {}
        cubin_digests: dict[str, str] = {}
        fns: dict[str, ctypes.c_void_p] = {}

        for entry in manifest["kernels"]:
            name = entry["name"]
            cubin_name = entry["cubin"]
            expected_sha = entry["sha256"]
            if cubin_name not in cubin_digests:
                raw_bytes = (pack_dir / cubin_name).read_bytes()
                actual_sha = hashlib.sha256(raw_bytes).hexdigest()
                if actual_sha != expected_sha:
                    raise RuntimeError(
                        f"SHA-256 mismatch for kernel {name} ({cubin_name}): "
                        f"expected {expected_sha}, got {actual_sha}"
                    )
                cubin_digests[cubin_name] = actual_sha
                mod = ctypes.c_void_p()
                buf = ctypes.create_string_buffer(raw_bytes)
                self._check(
                    self.lib.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p)),
                    f"cuModuleLoadData({cubin_name})",
                )
                loaded_modules[cubin_name] = mod
                self._modules.append(mod)
            else:
                actual_sha = cubin_digests[cubin_name]
                if actual_sha != expected_sha:
                    raise RuntimeError(
                        f"SHA-256 mismatch for kernel {name} ({cubin_name}): "
                        f"expected {expected_sha}, got {actual_sha}"
                    )

            fn = ctypes.c_void_p()
            self._check(
                self.lib.cuModuleGetFunction(
                    ctypes.byref(fn),
                    loaded_modules[cubin_name],
                    entry["entry_symbol"].encode("utf-8"),
                ),
                f"cuModuleGetFunction({name})",
            )
            fns[name] = fn
        return fns

    def launch(
        self,
        fn: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        stream_ptr: ctypes.c_void_p,
        *args: Any,
    ) -> None:
        arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        self._check(
            self.lib.cuLaunchKernel(
                fn,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                0,
                stream_ptr,
                arr,
                None,
            ),
            "cuLaunchKernel",
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args(argv)


def _time_launch(torch: Any, device: Any, fn: Any, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize(device)
    return round(ev0.elapsed_time(ev1) * 1000.0 / max(iters, 1), 2)


def run_gpu(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    torch.cuda.set_device(args.device)
    device = torch.device(f"cuda:{args.device}")
    rng = np.random.default_rng(20261121)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)

    tmp_ctx = tempfile.TemporaryDirectory() if args.out_dir is None else None
    build_dir = Path(tmp_ctx.name) if tmp_ctx is not None else args.out_dir
    try:
        build_inkling_ops_cuda(build_dir)
        driver = Driver()
        fns = driver.load_pack(build_dir)
        results: list[dict[str, Any]] = []

        def to_bf16_gpu(arr: np.ndarray) -> Any:
            return torch.from_numpy(ref.bf16_round(arr).astype(np.float32)).to(
                device=device, dtype=torch.bfloat16
            ).contiguous()

        def to_f32_gpu(arr: np.ndarray) -> Any:
            return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device=device)

        # 1. AttentionResidual
        for case in DEFAULT_CASES[0]["cases"]:
            m, h = case["m"], case["h"]
            nb, nq, nv = case["num_blocks"], case["num_queries"], case["normalize_values"]
            blocks_np = rng.normal(0.0, 0.7, size=(max(nb, 1), m, h)).astype(np.float32)
            partial_np = rng.normal(0.0, 0.7, size=(m, h)).astype(np.float32)
            queries_np = rng.normal(0.0, 0.5, size=(nq, h)).astype(np.float32)
            exp = ref._attention_residual(
                [blocks_np[i] for i in range(nb)], partial_np, queries_np, bool(nv), EPS
            )

            blocks_d = to_f32_gpu(blocks_np)
            partial_d = to_f32_gpu(partial_np)
            queries_d = to_f32_gpu(queries_np)
            out_d = torch.empty((nq, m, h), dtype=torch.float32, device=device)

            def launch_ar() -> None:
                driver.launch(
                    fns["attn_residual_cuda"],
                    (m, 1, 1),
                    (256, 1, 1),
                    stream_ptr,
                    ctypes.c_void_p(blocks_d.data_ptr()),
                    ctypes.c_void_p(partial_d.data_ptr()),
                    ctypes.c_void_p(queries_d.data_ptr()),
                    ctypes.c_void_p(out_d.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(h),
                    ctypes.c_int32(nb),
                    ctypes.c_int32(nq),
                    ctypes.c_int32(nv),
                )

            launch_ar()
            torch.cuda.synchronize(device)
            got = out_d.cpu().numpy()
            exp_qmh = np.swapaxes(exp, 0, 1)
            max_err = float(np.max(np.abs(got - exp_qmh)))
            assert max_err < 1e-4, f"attn_residual max_err={max_err} for {case}"
            us = _time_launch(torch, device, launch_ar, args.warmup, args.iters)
            rec = {"kernel": "attn_residual_cuda", **case, "max_err": max_err, "cuda_us": us}
            results.append(rec)
            print(json.dumps(rec))

        # 2. MessageGate (split + fused)
        for case in DEFAULT_CASES[1]["cases"]:
            m, h, rank = case["m"], case["h"], case["rank"]
            hidden_np = rng.normal(0.0, 0.8, size=(m, h)).astype(np.float32)
            message_np = rng.normal(0.0, 0.8, size=(m, h)).astype(np.float32)
            down_w_np = ref.bf16_round(rng.normal(0.0, 0.05, size=(rank, 2 * h)).astype(np.float32))
            forget_w_np = ref.bf16_round(rng.normal(0.0, 0.05, size=(h, rank)).astype(np.float32))
            gain_w_np = ref.bf16_round(rng.normal(0.0, 0.05, size=(h, rank)).astype(np.float32))
            mg_weights = ref.MessageGateWeights(
                down_proj=down_w_np, forget_proj=forget_w_np, gain_proj=gain_w_np
            )
            exp = ref._message_gate(hidden_np, message_np, mg_weights, EPS)

            hidden_d = to_f32_gpu(hidden_np)
            message_d = to_f32_gpu(message_np)
            down_d = to_bf16_gpu(down_w_np)
            forget_d = to_bf16_gpu(forget_w_np)
            gain_d = to_bf16_gpu(gain_w_np)
            cat_d = torch.empty((m, 2 * h), dtype=torch.bfloat16, device=device)
            out_split_d = torch.empty((m, h), dtype=torch.float32, device=device)
            out_fused_d = torch.empty((m, h), dtype=torch.float32, device=device)

            def launch_cat() -> None:
                driver.launch(
                    fns["dual_rmsnorm_concat_bf16_cuda"],
                    (m, 1, 1),
                    (256, 1, 1),
                    stream_ptr,
                    ctypes.c_void_p(hidden_d.data_ptr()),
                    ctypes.c_void_p(message_d.data_ptr()),
                    ctypes.c_void_p(cat_d.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(h),
                    ctypes.c_float(EPS),
                )

            launch_cat()
            gate_bf16 = torch.matmul(cat_d, down_d.T).to(torch.bfloat16).float()
            forget_pre_d = torch.matmul(gate_bf16, forget_d.float().T).contiguous()
            gain_pre_d = torch.matmul(gate_bf16, gain_d.float().T).contiguous()

            def launch_apply() -> None:
                driver.launch(
                    fns["message_gate_apply_cuda"],
                    (m, cdiv(h, 256), 1),
                    (256, 1, 1),
                    stream_ptr,
                    ctypes.c_void_p(hidden_d.data_ptr()),
                    ctypes.c_void_p(message_d.data_ptr()),
                    ctypes.c_void_p(forget_pre_d.data_ptr()),
                    ctypes.c_void_p(gain_pre_d.data_ptr()),
                    ctypes.c_void_p(out_split_d.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(h),
                )

            def launch_fused() -> None:
                driver.launch(
                    fns["message_gate_fused_cuda"],
                    (m, 1, 1),
                    (256, 1, 1),
                    stream_ptr,
                    ctypes.c_void_p(hidden_d.data_ptr()),
                    ctypes.c_void_p(message_d.data_ptr()),
                    ctypes.c_void_p(down_d.data_ptr()),
                    ctypes.c_void_p(forget_d.data_ptr()),
                    ctypes.c_void_p(gain_d.data_ptr()),
                    ctypes.c_void_p(out_fused_d.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(h),
                    ctypes.c_int32(rank),
                    ctypes.c_float(EPS),
                )

            launch_apply()
            launch_fused()
            torch.cuda.synchronize(device)
            err_split = float(np.max(np.abs(out_split_d.cpu().numpy() - exp)))
            err_fused = float(np.max(np.abs(out_fused_d.cpu().numpy() - exp)))
            assert err_split < 3e-2, f"message_gate split max_err={err_split}"
            assert err_fused < 2e-2, f"message_gate fused max_err={err_fused}"
            us_fused = _time_launch(torch, device, launch_fused, args.warmup, args.iters)
            rec = {
                "kernel": "message_gate",
                **case,
                "split_max_err": err_split,
                "fused_max_err": err_fused,
                "fused_cuda_us": us_fused,
            }
            results.append(rec)
            print(json.dumps(rec))

        # 3. Utility norms / casts / residual add
        for case in DEFAULT_CASES[2]["cases"]:
            m, h = case["m"], case["h"]
            x_f32_np = rng.normal(0.0, 1.0, size=(m, h)).astype(np.float32)
            b_f32_np = rng.normal(0.0, 1.0, size=(m, h)).astype(np.float32)
            w_np = ref.bf16_round(rng.normal(1.0, 0.2, size=(h,)).astype(np.float32))
            x_bf16_np = ref.bf16_round(x_f32_np)

            x_f32_d = to_f32_gpu(x_f32_np)
            b_f32_d = to_f32_gpu(b_f32_np)
            x_bf16_d = to_bf16_gpu(x_bf16_np)
            w_d = to_bf16_gpu(w_np)
            out_n1 = torch.empty((m, h), dtype=torch.bfloat16, device=device)
            out_n2 = torch.empty((m, h), dtype=torch.bfloat16, device=device)
            out_f32 = torch.empty((m, h), dtype=torch.float32, device=device)
            out_res = torch.empty((m, h), dtype=torch.bfloat16, device=device)

            driver.launch(
                fns["rmsnorm_f32_to_bf16_cuda"],
                (m, 1, 1), (256, 1, 1), stream_ptr,
                ctypes.c_void_p(x_f32_d.data_ptr()),
                ctypes.c_void_p(w_d.data_ptr()),
                ctypes.c_void_p(out_n1.data_ptr()),
                ctypes.c_int32(m), ctypes.c_int32(h), ctypes.c_float(EPS),
            )
            driver.launch(
                fns["rmsnorm_bf16_to_bf16_cuda"],
                (m, 1, 1), (256, 1, 1), stream_ptr,
                ctypes.c_void_p(x_bf16_d.data_ptr()),
                ctypes.c_void_p(w_d.data_ptr()),
                ctypes.c_void_p(out_n2.data_ptr()),
                ctypes.c_int32(m), ctypes.c_int32(h), ctypes.c_float(EPS),
            )
            driver.launch(
                fns["bf16_to_f32_cuda"],
                (cdiv(m * h, 256), 1, 1), (256, 1, 1), stream_ptr,
                ctypes.c_void_p(x_bf16_d.data_ptr()),
                ctypes.c_void_p(out_f32.data_ptr()),
                ctypes.c_int32(m * h),
            )
            driver.launch(
                fns["residual_add_f32_to_bf16_cuda"],
                (cdiv(m * h, 256), 1, 1), (256, 1, 1), stream_ptr,
                ctypes.c_void_p(x_f32_d.data_ptr()),
                ctypes.c_void_p(b_f32_d.data_ptr()),
                ctypes.c_void_p(out_res.data_ptr()),
                ctypes.c_int32(m * h),
            )
            torch.cuda.synchronize(device)
            exp_n1 = ref.bf16_round(ref.rms_norm(x_f32_np, w_np, EPS))
            exp_n2 = ref.bf16_round(ref.rms_norm(x_bf16_np, w_np, EPS))
            exp_res = ref.bf16_round(x_f32_np + b_f32_np)
            assert np.max(np.abs(out_n1.float().cpu().numpy() - exp_n1)) <= 2e-2
            assert np.max(np.abs(out_n2.float().cpu().numpy() - exp_n2)) <= 2e-2
            assert np.array_equal(out_f32.cpu().numpy(), x_bf16_np)
            assert np.array_equal(out_res.float().cpu().numpy(), exp_res)
            rec = {"kernel": "norm_and_cast_utils", **case, "exact": True}
            results.append(rec)
            print(json.dumps(rec))

        # 4. Static & Dynamic sconv4 + speculative rollback commit
        for case in DEFAULT_CASES[3]["cases"]:
            kind = case["kind"]
            b = case["b"]
            c = case["c"]
            max_slots = 8
            win_stride = 3 + 8
            slot_ids = np.array([5, 1, 7, 2][:b], dtype=np.int32)
            init_state = rng.normal(0.0, 0.5, size=(max_slots, 3, c)).astype(np.float32)

            if "static" in kind:
                weight_np = ref.bf16_round(rng.normal(0.0, 0.3, size=(c, 4)).astype(np.float32))
                seq_lens = case["seq_lens"] if "seq_lens" in case else [case["verify_len"]] * b
                starts = np.zeros(b + 1, dtype=np.int32)
                starts[1:] = np.cumsum(seq_lens)
                total_m = int(starts[-1])
                x_np = ref.bf16_round(rng.normal(0.0, 0.6, size=(total_m, c)).astype(np.float32))

                state_d = to_f32_gpu(init_state)
                win_d = torch.zeros((max_slots, win_stride, c), dtype=torch.float32, device=device)
                x_d = to_bf16_gpu(x_np)
                w_d = to_bf16_gpu(weight_np)
                out_d = torch.empty((total_m, c), dtype=torch.bfloat16, device=device)
                slots_d = torch.from_numpy(slot_ids).to(device=device)
                starts_d = torch.from_numpy(starts).to(device=device)
                record = 1 if "rollback" in kind else 0

                driver.launch(
                    fns["static_sconv4_cuda"],
                    (b, cdiv(c, 256), 1), (256, 1, 1), stream_ptr,
                    ctypes.c_void_p(x_d.data_ptr()),
                    ctypes.c_void_p(w_d.data_ptr()),
                    ctypes.c_void_p(state_d.data_ptr()),
                    ctypes.c_void_p(win_d.data_ptr()),
                    ctypes.c_void_p(out_d.data_ptr()),
                    ctypes.c_void_p(slots_d.data_ptr()),
                    ctypes.c_void_p(starts_d.data_ptr()),
                    ctypes.c_int32(b), ctypes.c_int32(c),
                    ctypes.c_int32(win_stride), ctypes.c_int32(record),
                )
                torch.cuda.synchronize(device)
                got_out = out_d.float().cpu().numpy()
                got_state = state_d.cpu().numpy()
                for bi in range(b):
                    sl = int(slot_ids[bi])
                    vc = ref.VisitCache(True, 1024, SCONV_K, c, c)
                    vc.conv_states[0] = init_state[sl].copy()
                    txn = ref.VisitTransaction(0, None, None) if record else None
                    exp_o = ref._static_short_conv(
                        x_np[starts[bi] : starts[bi + 1]], weight_np, SCONV_K, 0, vc, txn
                    )
                    assert np.max(np.abs(got_out[starts[bi] : starts[bi + 1]] - exp_o)) <= 2e-2
                    assert np.array_equal(got_state[sl], vc.conv_states[0])

                if record:
                    for acc in range(8):
                        acc_d = torch.full((b,), acc, dtype=torch.int32, device=device)
                        driver.launch(
                            fns["sconv4_commit_cuda"],
                            (b, cdiv(c, 256), 1), (256, 1, 1), stream_ptr,
                            ctypes.c_void_p(win_d.data_ptr()),
                            ctypes.c_void_p(state_d.data_ptr()),
                            ctypes.c_void_p(slots_d.data_ptr()),
                            ctypes.c_void_p(acc_d.data_ptr()),
                            ctypes.c_int32(b), ctypes.c_int32(c), ctypes.c_int32(win_stride),
                        )
                        torch.cuda.synchronize(device)
                        rolled = state_d.cpu().numpy()
                        keep = acc + 1
                        for bi in range(b):
                            sl = int(slot_ids[bi])
                            ctx = np.concatenate([init_state[sl], x_np[starts[bi] : starts[bi + 1]]], axis=0)
                            assert np.array_equal(rolled[sl], ctx[keep : keep + 3])
            else:
                hd = case["head_dim"]
                num_kv = c // hd
                static_w_np = ref.bf16_round(rng.normal(0.0, 0.3, size=(4, c)).astype(np.float32))
                seq_lens = case["seq_lens"] if "seq_lens" in case else [case["verify_len"]] * b
                starts = np.zeros(b + 1, dtype=np.int32)
                starts[1:] = np.cumsum(seq_lens)
                total_m = int(starts[-1])
                x_np = ref.bf16_round(rng.normal(0.0, 0.6, size=(total_m, c)).astype(np.float32))
                dyn_np = ref.bf16_round(rng.normal(0.0, 0.3, size=(total_m, num_kv, 4)).astype(np.float32))

                state_d = to_f32_gpu(init_state)
                win_d = torch.zeros((max_slots, win_stride, c), dtype=torch.float32, device=device)
                x_d = to_bf16_gpu(x_np)
                sw_d = to_bf16_gpu(static_w_np)
                dyn_d = to_bf16_gpu(dyn_np)
                out_d = torch.empty((total_m, c), dtype=torch.bfloat16, device=device)
                slots_d = torch.from_numpy(slot_ids).to(device=device)
                starts_d = torch.from_numpy(starts).to(device=device)
                record = 1 if "rollback" in kind else 0

                driver.launch(
                    fns["dynamic_sconv4_cuda"],
                    (b, cdiv(c, 256), 1), (256, 1, 1), stream_ptr,
                    ctypes.c_void_p(x_d.data_ptr()),
                    ctypes.c_void_p(sw_d.data_ptr()),
                    ctypes.c_void_p(dyn_d.data_ptr()),
                    ctypes.c_void_p(state_d.data_ptr()),
                    ctypes.c_void_p(win_d.data_ptr()),
                    ctypes.c_void_p(out_d.data_ptr()),
                    ctypes.c_void_p(slots_d.data_ptr()),
                    ctypes.c_void_p(starts_d.data_ptr()),
                    ctypes.c_int32(b), ctypes.c_int32(c), ctypes.c_int32(hd),
                    ctypes.c_int32(win_stride), ctypes.c_int32(record),
                )
                torch.cuda.synchronize(device)
                got_out = out_d.float().cpu().numpy()
                got_state = state_d.cpu().numpy()
                for bi in range(b):
                    sl = int(slot_ids[bi])
                    seg_x = x_np[starts[bi] : starts[bi + 1]]
                    seg_d = dyn_np[starts[bi] : starts[bi + 1]]
                    ctx = np.concatenate([init_state[sl], seg_x], axis=0)
                    st_t = static_w_np.T.reshape(1, num_kv, hd, 4)
                    w_tot = (st_t + seg_d[:, :, None, :]).astype(np.float32)
                    acc_o = np.zeros((seg_x.shape[0], num_kv, hd), dtype=np.float32)
                    for lag in range(4):
                        s0 = 3 - lag
                        acc_o += ctx[s0 : s0 + seg_x.shape[0]].reshape(-1, num_kv, hd) * w_tot[:, :, :, lag]
                    exp_o = ref.bf16_round((acc_o.reshape(-1, c) + seg_x) / np.float32(3.0))
                    assert np.max(np.abs(got_out[starts[bi] : starts[bi + 1]] - exp_o)) <= 2e-2
                    assert np.array_equal(got_state[sl], ctx[-3:])

                if record:
                    for acc in range(8):
                        acc_d = torch.full((b,), acc, dtype=torch.int32, device=device)
                        driver.launch(
                            fns["sconv4_commit_cuda"],
                            (b, cdiv(c, 256), 1), (256, 1, 1), stream_ptr,
                            ctypes.c_void_p(win_d.data_ptr()),
                            ctypes.c_void_p(state_d.data_ptr()),
                            ctypes.c_void_p(slots_d.data_ptr()),
                            ctypes.c_void_p(acc_d.data_ptr()),
                            ctypes.c_int32(b), ctypes.c_int32(c), ctypes.c_int32(win_stride),
                        )
                        torch.cuda.synchronize(device)
                        rolled = state_d.cpu().numpy()
                        keep = acc + 1
                        for bi in range(b):
                            sl = int(slot_ids[bi])
                            ctx = np.concatenate([init_state[sl], x_np[starts[bi] : starts[bi + 1]]], axis=0)
                            assert np.array_equal(rolled[sl], ctx[keep : keep + 3])
            rec = {"kernel": f"sconv4:{kind}", "exact": True}
            results.append(rec)
            print(json.dumps(rec))

        # 5. DSpark helpers
        dc = DEFAULT_CASES[4]["cases"][0]
        m, h, inter, rank = dc["m"], dc["h"], dc["inter"], dc["rank"]
        v_stride, v_active = dc["v_stride"], dc["v_active"]

        taps_np = ref.bf16_round(rng.normal(0.0, 0.7, size=(m, 4, h)).astype(np.float32))
        fuse_w_np = ref.bf16_round(rng.normal(0.0, 0.5, size=(4, 4)).astype(np.float32))
        norm_w_np = ref.bf16_round(rng.normal(1.0, 0.2, size=(h,)).astype(np.float32))
        taps_d, fuse_d, nw_d = to_bf16_gpu(taps_np), to_bf16_gpu(fuse_w_np), to_bf16_gpu(norm_w_np)
        dflare_out_d = torch.empty((m, h), dtype=torch.bfloat16, device=device)
        for row_idx in range(4):
            driver.launch(
                fns["dflare_mix_norm_cuda"],
                (m, 1, 1), (256, 1, 1), stream_ptr,
                ctypes.c_void_p(taps_d.data_ptr()),
                ctypes.c_void_p(fuse_d.data_ptr()),
                ctypes.c_void_p(nw_d.data_ptr()),
                ctypes.c_void_p(dflare_out_d.data_ptr()),
                ctypes.c_int32(m), ctypes.c_int32(h), ctypes.c_int32(row_idx), ctypes.c_float(EPS),
            )
            torch.cuda.synchronize(device)
            alpha = ref.bf16_round(ref.softmax_f32(fuse_w_np, axis=-1))[row_idx]
            mixed = sum(taps_np[:, i, :] * alpha[i] for i in range(4))
            exp_df = ref.bf16_round(ref.rms_norm(mixed, norm_w_np, EPS))
            assert np.max(np.abs(dflare_out_d.float().cpu().numpy() - exp_df)) <= 2e-2

        # fused_add_rmsnorm_bf16_cuda
        x_np = ref.bf16_round(rng.normal(0.0, 0.7, size=(m, h)).astype(np.float32))
        r_np = ref.bf16_round(rng.normal(0.0, 0.7, size=(m, h)).astype(np.float32))
        x_d, r_d = to_bf16_gpu(x_np), to_bf16_gpu(r_np)
        ro_d = torch.empty((m, h), dtype=torch.bfloat16, device=device)
        no_d = torch.empty((m, h), dtype=torch.bfloat16, device=device)
        for has_res in (0, 1):
            driver.launch(
                fns["fused_add_rmsnorm_bf16_cuda"],
                (m, 1, 1), (256, 1, 1), stream_ptr,
                ctypes.c_void_p(x_d.data_ptr()),
                ctypes.c_void_p(r_d.data_ptr()),
                ctypes.c_void_p(nw_d.data_ptr()),
                ctypes.c_void_p(ro_d.data_ptr()),
                ctypes.c_void_p(no_d.data_ptr()),
                ctypes.c_int32(m), ctypes.c_int32(h), ctypes.c_int32(has_res), ctypes.c_float(EPS),
            )
            torch.cuda.synchronize(device)
            summed = x_np + r_np if has_res else x_np
            assert np.array_equal(ro_d.float().cpu().numpy(), ref.bf16_round(summed))
            assert np.max(np.abs(no_d.float().cpu().numpy() - ref.bf16_round(ref.rms_norm(summed, norm_w_np, EPS)))) <= 2e-2

        # silu_mul_bf16_cuda
        g_np = ref.bf16_round(rng.normal(0.0, 2.0, size=(m, inter)).astype(np.float32))
        u_np = ref.bf16_round(rng.normal(0.0, 2.0, size=(m, inter)).astype(np.float32))
        g_d, u_d = to_bf16_gpu(g_np), to_bf16_gpu(u_np)
        sm_d = torch.empty((m, inter), dtype=torch.bfloat16, device=device)
        driver.launch(
            fns["silu_mul_bf16_cuda"],
            (cdiv(m * inter, 256), 1, 1), (256, 1, 1), stream_ptr,
            ctypes.c_void_p(g_d.data_ptr()), ctypes.c_void_p(u_d.data_ptr()),
            ctypes.c_void_p(sm_d.data_ptr()), ctypes.c_int32(m * inter),
        )
        torch.cuda.synchronize(device)
        assert np.max(np.abs(sm_d.float().cpu().numpy() - ref.bf16_round(ref.silu_f32(g_np) * u_np))) <= 2e-2

        # dspark_markov_rnn_step_cuda
        st_np = ref.bf16_round(rng.normal(0.0, 0.5, size=(4, rank)).astype(np.float32))
        raw_np = ref.bf16_round(rng.normal(0.0, 1.5, size=(4, 3 * rank)).astype(np.float32))
        st_d, raw_d = to_bf16_gpu(st_np), to_bf16_gpu(raw_np)
        st_out_d = torch.empty((4, rank), dtype=torch.bfloat16, device=device)
        lat_out_d = torch.empty((4, rank), dtype=torch.bfloat16, device=device)
        driver.launch(
            fns["dspark_markov_rnn_step_cuda"],
            (4, cdiv(rank, 256), 1), (256, 1, 1), stream_ptr,
            ctypes.c_void_p(st_d.data_ptr()), ctypes.c_void_p(raw_d.data_ptr()),
            ctypes.c_void_p(st_out_d.data_ptr()), ctypes.c_void_p(lat_out_d.data_ptr()),
            ctypes.c_int32(4), ctypes.c_int32(rank),
        )
        torch.cuda.synchronize(device)
        exp_st, exp_lat = reference_markov_rnn_step(st_np, raw_np)
        assert np.max(np.abs(st_out_d.float().cpu().numpy() - exp_st)) <= 2e-2
        assert np.max(np.abs(lat_out_d.float().cpu().numpy() - exp_lat)) <= 2e-2

        # dspark_add_bias_softcap_bf16_cuda
        base_np = ref.bf16_round(rng.normal(0.0, 15.0, size=(2, v_stride)).astype(np.float32))
        bias_np = ref.bf16_round(rng.normal(0.0, 5.0, size=(2, v_stride)).astype(np.float32))
        base_d, bias_d = to_bf16_gpu(base_np), to_bf16_gpu(bias_np)
        sc_out_d = torch.zeros((2, v_stride), dtype=torch.bfloat16, device=device)
        driver.launch(
            fns["dspark_add_bias_softcap_bf16_cuda"],
            (2, cdiv(v_active, 256), 1), (256, 1, 1), stream_ptr,
            ctypes.c_void_p(base_d.data_ptr()), ctypes.c_void_p(bias_d.data_ptr()),
            ctypes.c_void_p(sc_out_d.data_ptr()),
            ctypes.c_int32(2), ctypes.c_int32(v_stride), ctypes.c_int32(v_active), ctypes.c_float(SOFTCAP),
        )
        torch.cuda.synchronize(device)
        exp_sum = ref.bf16_round(base_np[:, :v_active] + bias_np[:, :v_active])
        exp_sc = ref.bf16_round(np.float32(SOFTCAP) * np.tanh(exp_sum / np.float32(SOFTCAP)))
        assert np.max(np.abs(sc_out_d.float().cpu().numpy()[:, :v_active] - exp_sc)) <= 2e-1
        rec = {"kernel": "dspark_helpers", "exact": True}
        results.append(rec)
        print(json.dumps(rec))

        # 6. Softcapped Split-V Top-64 (FP32 and BF16)
        part_keys = torch.empty(64 * TOPK_MAX_SPLITS * TOPK_CANDIDATES, dtype=torch.int64, device=device)
        part_nan = torch.empty(64 * TOPK_MAX_SPLITS, dtype=torch.int32, device=device)

        for case in DEFAULT_CASES[5]["cases"]:
            m = case["m"]
            v_stride = case["v_stride"]
            v_active = case["v_active"]
            cap = float(case["cap"])
            mapped = case["mapped"]
            is_bf16 = case["dtype"] == "bf16"
            splits = splits_for_v(v_active)

            raw = (rng.normal(0.0, 12.0, size=(m, v_stride))).astype(np.float32)
            # Poison padding columns with +inf / NaN to prove they are never scanned.
            if v_stride > v_active:
                raw[:, v_active:] = np.float32("inf")
                raw[0, v_active] = np.float32("nan")
            if case["special"] == "ties":
                raw[:, :v_active] = np.float32(-0.0)
                raw[0, 12345] = np.float32(0.0)
                raw[0, 500] = np.float32(400.0)   # saturates to +30.0
                raw[0, 40000] = np.float32(500.0) # saturates to +30.0 -> id 500 must win!
                raw[1, :v_active] = np.float32(-1.5)
            elif case["special"] == "nan":
                raw[1, 33333] = np.float32("nan")
                raw[1, 777] = np.float32("nan")

            logits_d = to_bf16_gpu(raw) if is_bf16 else to_f32_gpu(raw)
            id_map = torch.arange(v_active, dtype=torch.int32, device=device) * 3 + 7
            out_logits = torch.empty((m, TOPK_CANDIDATES), dtype=torch.float32, device=device)
            out_ids = torch.empty((m, TOPK_CANDIDATES), dtype=torch.int32, device=device)
            out_argmax = torch.empty((m,), dtype=torch.int32, device=device)

            fn_split = fns["lm_topk_softcap_bf16_split_cuda" if is_bf16 else "lm_topk_softcap_f32_split_cuda"]
            fn_merge = fns["lm_topk_softcap_bf16_merge_cuda" if is_bf16 else "lm_topk_softcap_f32_merge_cuda"]

            def launch_topk() -> None:
                driver.launch(
                    fn_split,
                    (splits, m, 1), (256, 1, 1), stream_ptr,
                    ctypes.c_void_p(logits_d.data_ptr()),
                    ctypes.c_void_p(part_keys.data_ptr()),
                    ctypes.c_void_p(part_nan.data_ptr()),
                    ctypes.c_int32(v_stride),
                    ctypes.c_int32(v_active),
                    ctypes.c_float(cap),
                )
                driver.launch(
                    fn_merge,
                    (m, 1, 1), (256, 1, 1), stream_ptr,
                    ctypes.c_void_p(part_keys.data_ptr()),
                    ctypes.c_void_p(part_nan.data_ptr()),
                    ctypes.c_void_p(out_logits.data_ptr()),
                    ctypes.c_void_p(out_ids.data_ptr()),
                    ctypes.c_void_p(out_argmax.data_ptr()),
                    ctypes.c_void_p(id_map.data_ptr()),
                    ctypes.c_int32(splits),
                    ctypes.c_int32(v_active),
                    ctypes.c_int32(mapped),
                )

            launch_topk()
            torch.cuda.synchronize(device)
            ol_cpu = out_logits.cpu().numpy()
            oi_cpu = out_ids.cpu().numpy()
            oa_cpu = out_argmax.cpu().numpy()
            map_cpu = id_map.cpu().numpy()

            for r in range(m):
                exp_vals, exp_ids, exp_am = reference_softcap_topk_row(
                    raw[r], v_active=v_active, cap=cap, bf16_mode=is_bf16
                )
                if math.isnan(exp_vals[0]):
                    assert math.isnan(float(ol_cpu[r, 0])), f"{case['name']} row {r}: expected NaN"
                    assert int(oi_cpu[r, 0]) == exp_ids[0]
                    exp_mapped = int(map_cpu[exp_am]) if mapped else exp_am
                    assert int(oa_cpu[r]) == exp_mapped
                else:
                    assert oi_cpu[r].tolist() == exp_ids, f"{case['name']} row {r}: ids mismatch"
                    assert np.allclose(ol_cpu[r], np.array(exp_vals, dtype=np.float32), atol=1e-5, rtol=1e-5)
                    exp_mapped = int(map_cpu[exp_am]) if mapped else exp_am
                    assert int(oa_cpu[r]) == exp_mapped

            us = _time_launch(torch, device, launch_topk, args.warmup, args.iters)
            rec = {"case": case["name"], "dtype": case["dtype"], "m": m, "v_active": v_active, "splits": splits, "cuda_us": us, "exact": True}
            results.append(rec)
            print(json.dumps(rec))

        # 7. Unit IK3 fused projection & sconv4 epilogue kernels
        for case in DEFAULT_CASES[6]["cases"]:
            m = case["m"]
            b = case["b"]
            h = case["h"]
            qd, rd, sd, gd, kvd = case["q_dim"], case["r_dim"], case["s_dim"], case["g_dim"], case["kv_dim"]

            # unpack_qrsg_bf16_cuda
            packed_qrsg_np = ref.bf16_round(rng.normal(0.0, 1.0, size=(m, qd + rd + sd + gd)).astype(np.float32))
            packed_qrsg_d = to_bf16_gpu(packed_qrsg_np)
            q_d = torch.empty((m, qd), dtype=torch.bfloat16, device=device)
            r_d = torch.empty((m, rd), dtype=torch.bfloat16, device=device)
            s_d = torch.empty((m, sd), dtype=torch.bfloat16, device=device)
            g_d = torch.empty((m, gd), dtype=torch.bfloat16, device=device)
            driver.launch(
                fns["unpack_qrsg_bf16_cuda"],
                (m, cdiv(qd + rd + sd + gd, 2048), 1), (256, 1, 1), stream_ptr,
                ctypes.c_void_p(packed_qrsg_d.data_ptr()),
                ctypes.c_void_p(q_d.data_ptr()),
                ctypes.c_void_p(r_d.data_ptr()),
                ctypes.c_void_p(s_d.data_ptr()),
                ctypes.c_void_p(g_d.data_ptr()),
                ctypes.c_int32(m), ctypes.c_int32(qd), ctypes.c_int32(rd), ctypes.c_int32(sd), ctypes.c_int32(gd),
            )

            # unpack_kv_bf16_cuda
            packed_kv_np = ref.bf16_round(rng.normal(0.0, 1.0, size=(m, 2 * kvd)).astype(np.float32))
            packed_kv_d = to_bf16_gpu(packed_kv_np)
            k_d = torch.empty((m, kvd), dtype=torch.bfloat16, device=device)
            v_d = torch.empty((m, kvd), dtype=torch.bfloat16, device=device)
            driver.launch(
                fns["unpack_kv_bf16_cuda"],
                (m, cdiv(2 * kvd, 2048), 1), (256, 1, 1), stream_ptr,
                ctypes.c_void_p(packed_kv_d.data_ptr()),
                ctypes.c_void_p(k_d.data_ptr()),
                ctypes.c_void_p(v_d.data_ptr()),
                ctypes.c_int32(m), ctypes.c_int32(kvd), ctypes.c_int32(kvd),
            )

            # message_gate_apply_fg_cuda
            hid_np = rng.normal(0.0, 0.8, size=(m, h)).astype(np.float32)
            msg_np = rng.normal(0.0, 0.8, size=(m, h)).astype(np.float32)
            fg_np = rng.normal(0.0, 1.0, size=(m, 2 * h)).astype(np.float32)
            hid_d, msg_d, fg_d = to_f32_gpu(hid_np), to_f32_gpu(msg_np), to_f32_gpu(fg_np)
            fg_out_d = torch.empty((m, h), dtype=torch.float32, device=device)
            ref_out_d = torch.empty((m, h), dtype=torch.float32, device=device)
            f_sep_d = to_f32_gpu(fg_np[:, :h])
            g_sep_d = to_f32_gpu(fg_np[:, h:])
            driver.launch(
                fns["message_gate_apply_fg_cuda"],
                (m, cdiv(h, 256), 1), (256, 1, 1), stream_ptr,
                ctypes.c_void_p(hid_d.data_ptr()),
                ctypes.c_void_p(msg_d.data_ptr()),
                ctypes.c_void_p(fg_d.data_ptr()),
                ctypes.c_void_p(fg_out_d.data_ptr()),
                ctypes.c_int32(m), ctypes.c_int32(h),
            )
            driver.launch(
                fns["message_gate_apply_cuda"],
                (m, cdiv(h, 256), 1), (256, 1, 1), stream_ptr,
                ctypes.c_void_p(hid_d.data_ptr()),
                ctypes.c_void_p(msg_d.data_ptr()),
                ctypes.c_void_p(f_sep_d.data_ptr()),
                ctypes.c_void_p(g_sep_d.data_ptr()),
                ctypes.c_void_p(ref_out_d.data_ptr()),
                ctypes.c_int32(m), ctypes.c_int32(h),
            )
            torch.cuda.synchronize(device)
            assert np.array_equal(q_d.float().cpu().numpy(), packed_qrsg_np[:, :qd])
            assert np.array_equal(r_d.float().cpu().numpy(), packed_qrsg_np[:, qd : qd + rd])
            assert np.array_equal(s_d.float().cpu().numpy(), packed_qrsg_np[:, qd + rd : qd + rd + sd])
            assert np.array_equal(g_d.float().cpu().numpy(), packed_qrsg_np[:, qd + rd + sd :])
            assert np.array_equal(k_d.float().cpu().numpy(), packed_kv_np[:, :kvd])
            assert np.array_equal(v_d.float().cpu().numpy(), packed_kv_np[:, kvd:])
            assert np.array_equal(fg_out_d.cpu().numpy(), ref_out_d.cpu().numpy())

            # static_sconv4_epilogue_cuda modes 1, 2, 3 bit-exact vs multi-kernel path
            win_stride = 3 + 8
            slot_ids = np.arange(b, dtype=np.int32)
            starts = np.linspace(0, m, b + 1, dtype=np.int32)
            x_np = ref.bf16_round(rng.normal(0.0, 0.6, size=(m, h)).astype(np.float32))
            w_np = ref.bf16_round(rng.normal(0.0, 0.3, size=(h, 4)).astype(np.float32))
            res_in_np = rng.normal(0.0, 0.8, size=(m, h)).astype(np.float32)
            init_st = rng.normal(0.0, 0.5, size=(b, 3, h)).astype(np.float32)
            x_d, w_d, res_in_d = to_bf16_gpu(x_np), to_bf16_gpu(w_np), to_f32_gpu(res_in_np)
            slots_d = torch.from_numpy(slot_ids).to(device=device)
            starts_d = torch.from_numpy(starts).to(device=device)
            for mode in (1, 2, 3):
                st_epi = to_f32_gpu(init_st)
                win_epi = torch.zeros((b, win_stride, h), dtype=torch.float32, device=device)
                res_out_epi = torch.empty((m, h), dtype=torch.float32, device=device)
                xb_out_epi = torch.empty((m, h), dtype=torch.bfloat16, device=device)
                driver.launch(
                    fns["static_sconv4_epilogue_cuda"],
                    (b, cdiv(h, 256), 1), (256, 1, 1), stream_ptr,
                    ctypes.c_void_p(x_d.data_ptr()), ctypes.c_void_p(w_d.data_ptr()),
                    ctypes.c_void_p(st_epi.data_ptr()), ctypes.c_void_p(win_epi.data_ptr()),
                    ctypes.c_void_p(res_in_d.data_ptr()), ctypes.c_void_p(res_out_epi.data_ptr()),
                    ctypes.c_void_p(xb_out_epi.data_ptr()),
                    ctypes.c_void_p(slots_d.data_ptr()), ctypes.c_void_p(starts_d.data_ptr()),
                    ctypes.c_int32(b), ctypes.c_int32(h), ctypes.c_int32(win_stride),
                    ctypes.c_int32(1), ctypes.c_int32(mode),
                )
                st_ref = to_f32_gpu(init_st)
                win_ref = torch.zeros((b, win_stride, h), dtype=torch.float32, device=device)
                y_bf16_ref = torch.empty((m, h), dtype=torch.bfloat16, device=device)
                driver.launch(
                    fns["static_sconv4_cuda"],
                    (b, cdiv(h, 256), 1), (256, 1, 1), stream_ptr,
                    ctypes.c_void_p(x_d.data_ptr()), ctypes.c_void_p(w_d.data_ptr()),
                    ctypes.c_void_p(st_ref.data_ptr()), ctypes.c_void_p(win_ref.data_ptr()),
                    ctypes.c_void_p(y_bf16_ref.data_ptr()),
                    ctypes.c_void_p(slots_d.data_ptr()), ctypes.c_void_p(starts_d.data_ptr()),
                    ctypes.c_int32(b), ctypes.c_int32(h), ctypes.c_int32(win_stride), ctypes.c_int32(1),
                )
                torch.cuda.synchronize(device)
                assert np.array_equal(st_epi.cpu().numpy(), st_ref.cpu().numpy())
                assert np.array_equal(win_epi.cpu().numpy(), win_ref.cpu().numpy())
                y_f32_ref = y_bf16_ref.float().cpu().numpy()
                if mode == 1:
                    assert np.array_equal(res_out_epi.cpu().numpy(), y_f32_ref)
                elif mode == 2:
                    assert np.array_equal(res_out_epi.cpu().numpy(), res_in_np + y_f32_ref)
                else:
                    xb_exp = ref.bf16_round(res_in_np + y_f32_ref)
                    assert np.array_equal(xb_out_epi.float().cpu().numpy(), xb_exp)
                    assert np.array_equal(res_out_epi.cpu().numpy(), xb_exp)
            rec = {"kernel": "fused_projections_ik3", "m": m, "b": b, "exact": True}
            results.append(rec)
            print(json.dumps(rec))

        return {"device": args.device, "results": results}
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.execute:
        payload = {
            "mode": "dry-run",
            "kernels": [cfg[0] for cfg in KERNEL_CONFIGS],
            "groups": DEFAULT_CASES,
        }
        print(json.dumps(payload, indent=2))
        return 0
    run_gpu(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
