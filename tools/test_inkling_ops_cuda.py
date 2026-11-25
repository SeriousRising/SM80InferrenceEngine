"""Isolated parity and timing harness for Inkling-2-Mini & DSpark SM80 CUDA kernels (Unit I6).

Default behavior is a dry run (writes no files, requires no GPU/nvcc/torch).
Pass --execute in an approved SM80 GPU window to compile both cubins, verify
parity against NumPy references and legacy paths across the 69-entry pack, and
measure GPU latency per case.
Pass --host-ik43 to run the IK43 fixtures against the C++17 UBSan CUDA shim.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes.util import find_library
from dataclasses import dataclass
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

if __name__ == "__main__":
    sys.dont_write_bytecode = True

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import reference_inkling2 as ref
from tools.reference_layer0 import bf16_ulp
from tools.inkling_ops_cuda import (
    DSPARK_INTERMEDIATE,
    FIR_IK43_LEGACY,
    GATE_RANK,
    HIDDEN_SIZE,
    KERNEL_CONFIGS,
    KV_CHANNELS,
    LOOP_CD_APPLY,
    LOOP_CD_CASES,
    LOOP_CD_STATS,
    MARKOV_RANK,
    NORM_VEC4_LEGACY,
    OPS_SOURCE_FILE,
    SCONV_K,
    TOPK_CANDIDATES,
    TOPK_MAX_SPLITS,
    UNPADDED_VOCAB_SIZE,
    VOCAB_SIZE,
    arguments,
    build_inkling_ops_cuda,
    loop_cd_parity,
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


@dataclass(frozen=True)
class LoadedKernel:
    name: str
    handle: ctypes.c_void_p
    block: tuple[int, int, int]
    shared_memory_bytes: int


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

    def load_module(self, raw: bytes, name: str) -> ctypes.c_void_p:
        mod = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(raw)
        self._check(self.lib.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p)),
                    f"cuModuleLoadData({name})")
        self._modules.append(mod)
        return mod

    def get_function(self, mod: ctypes.c_void_p, name: str, warps: int, shared: int) -> LoadedKernel:
        fn = ctypes.c_void_p()
        self._check(self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8")),
                    f"cuModuleGetFunction({name})")
        return LoadedKernel(name, fn, (warps * 32, 1, 1), shared)

    def load_pack(self, pack_dir: Path) -> dict[str, LoadedKernel]:
        manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != "sm80-cuda-kernels/v1":
            raise RuntimeError(f"unexpected manifest format: {manifest.get('format')!r}")

        cubins: dict[str, tuple[bytes, str]] = {}
        kernels: dict[str, tuple[str, int, int]] = {}
        configs = {cfg[0]: cfg for cfg in KERNEL_CONFIGS}

        for entry in manifest["kernels"]:
            name = entry["name"]
            if name not in configs:
                raise RuntimeError(f"unknown kernel {name!r}")
            if name in kernels:
                raise RuntimeError(f"duplicate kernel {name!r}")
            _, _, args, warps, shared, _, _ = configs[name]
            for field, expected in (("entry_symbol", name), ("arguments", arguments(args)),
                                    ("num_warps", warps), ("shared_memory_bytes", shared)):
                value = entry.get(field)
                if type(value) is not type(expected) or value != expected:
                    raise RuntimeError(f"{name}: expected {field}={expected!r}, got {value!r}")
            cubin_name = entry["cubin"]
            expected_sha = entry["sha256"]
            if cubin_name not in cubins:
                raw_bytes = (pack_dir / cubin_name).read_bytes()
                cubins[cubin_name] = (raw_bytes, hashlib.sha256(raw_bytes).hexdigest())
            _, actual_sha = cubins[cubin_name]
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"SHA-256 mismatch for kernel {name} ({cubin_name}): "
                    f"expected {expected_sha}, got {actual_sha}"
                )
            kernels[name] = (cubin_name, warps, shared)

        missing = [name for name in configs if name not in kernels]
        if missing:
            raise RuntimeError(f"missing kernels in manifest: {', '.join(missing)}")

        loaded_modules: dict[str, ctypes.c_void_p] = {}
        fns: dict[str, LoadedKernel] = {}
        for name, (cubin_name, warps, shared) in kernels.items():
            if cubin_name not in loaded_modules:
                loaded_modules[cubin_name] = self.load_module(cubins[cubin_name][0], cubin_name)
            fns[name] = self.get_function(loaded_modules[cubin_name], name, warps, shared)
        return fns

    def launch(
        self,
        fn: LoadedKernel,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        stream_ptr: ctypes.c_void_p,
        *args: Any,
        shared_mem: int = 0,
    ) -> None:
        if block != fn.block:
            raise RuntimeError(f"{fn.name}: expected block {fn.block}, got {block}")
        if shared_mem != fn.shared_memory_bytes:
            raise RuntimeError(f"{fn.name}: expected {fn.shared_memory_bytes} shared bytes, got {shared_mem}")
        arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        self._check(
            self.lib.cuLaunchKernel(
                fn.handle,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_mem,
                stream_ptr,
                arr,
                None,
            ),
            "cuLaunchKernel",
        )


ATTENTION_IK7 = {
    "group": "ik7_attention",
    "kernels": ["attn_residual_fast_cuda", "attn_residual_rmsnorm_bf16_cuda"],
    "cases": [
        {"m": 2, "h": h, "num_blocks": nb, "num_queries": nq, "normalize_values": nv}
        for h, nb, nq, nv in (
            (31, 0, 1, 0), (2304, 5, 3, 1), (2303, 7, 4, 0),
            (2304, 8, 3, 0), (2304, 15, 4, 1), (2311, 5, 1, 1), (4609, 15, 3, 0),
        )
    ],
}
FIR_IK7 = {
    "group": "ik7_parallel_fir",
    "kernels": ["static_sconv4_par_cuda", "static_sconv4_epilogue_par_cuda",
                "dynamic_sconv4_par_cuda", "sconv4_advance_state_cuda"],
    "cases": [{"seq_lens": [0, 1, 2, 0, 3, 17, 256, 3, 0], "c": 272,
               "head_dim": 16, "epilogue_modes": [1, 2, 3]}],
}
COMMIT_IK7 = {
    "group": "ik7_batched_commit", "kernels": ["sconv4_commit_batched_cuda"],
    "cases": [{"num_pools": 192, "channels": [1, 257, 1024, 2304], "window_stride": 11}],
}
DSPARK_IK7 = {
    "group": "ik7_markov",
    "kernels": ["dspark_pack_rnn_in_cuda", "dspark_markov_rnn_step_aug_cuda"],
    "cases": [{"rank": 256, "h": 2304, "rank_aug_stride": stride} for stride in (256, 272)],
}
DEFAULT_CASES.extend([ATTENTION_IK7, FIR_IK7, COMMIT_IK7, DSPARK_IK7])


def _bf16_bits(values: np.ndarray) -> np.ndarray:
    return (ref.bf16_round(values).view(np.uint32) >> 16).astype(np.uint16)


class GpuParity:
    """Run the same NumPy fixtures as the host CUDA simulator, using raw BF16 storage."""

    def __init__(self, torch: Any, device: Any, driver: Driver, fns: dict):
        self.torch, self.device = torch, device
        self.driver, self.fns = driver, fns

    def upload(self, array: np.ndarray) -> Any:
        return self.torch.from_numpy(np.ascontiguousarray(array)).to(device=self.device)

    @staticmethod
    def download(tensor: Any) -> np.ndarray:
        return tensor.cpu().numpy()

    @staticmethod
    def address(tensor: Any) -> int:
        return tensor.data_ptr()

    def launch(self, name: str, grid: tuple, *args: Any) -> None:
        packed = [
            ctypes.c_int32(a) if isinstance(a, int) else
            ctypes.c_float(a) if isinstance(a, float) else
            ctypes.c_void_p(None if a is None else a.data_ptr())
            for a in args
        ]
        stream = ctypes.c_void_p(self.torch.cuda.current_stream(self.device).cuda_stream)
        fn = self.fns[name]
        self.driver.launch(fn, grid, fn.block, stream, *packed)


def check_ik7_attention(io: Any, case: dict) -> None:
    rng = np.random.default_rng(7001)
    m, h, nb, nq, nv = (case[k] for k in ("m", "h", "num_blocks", "num_queries", "normalize_values"))
    blocks = rng.standard_normal((max(1, nb), m, h), dtype=np.float32)
    partial = rng.standard_normal((m, h), dtype=np.float32)
    queries = rng.standard_normal((nq, h), dtype=np.float32)
    gamma = _bf16_bits(rng.uniform(.2, 2, (nq, h)))
    expected = ref._attention_residual(list(blocks[:nb]), partial, queries, bool(nv)).swapaxes(0, 1)
    inputs = [io.upload(x) for x in (blocks, partial, queries)]
    fast, ctl = (io.upload(np.full((nq, m, h), np.nan, np.float32)) for _ in range(2))
    fused, norm_ctl = (io.upload(np.full((nq, m, h), 0x7fc0, np.uint16)) for _ in range(2))
    gamma_d = io.upload(gamma)
    eps = 0.03125  # Distinguish output norm epsilon from AttentionResidual's fixed 1e-6.
    grid = (m, 1, 1)
    args = (m, h, nb, nq, nv)
    io.launch("attn_residual_cuda", grid, *inputs, ctl, *args)
    io.launch("attn_residual_fast_cuda", grid, *inputs, fast, *args)
    io.launch("attn_residual_rmsnorm_bf16_cuda", grid, *inputs, gamma_d, fused, *args, eps)
    for q in range(nq):
        io.launch("rmsnorm_f32_to_bf16_cuda", grid, ctl[q], gamma_d[q], norm_ctl[q], m, h, eps)

    got = io.download(fast)
    np.testing.assert_array_equal(got.view(np.uint32), io.download(ctl).view(np.uint32))
    np.testing.assert_allclose(got, expected, rtol=2e-5, atol=1e-5)
    got_bits = io.download(fused)
    np.testing.assert_array_equal(got_bits, io.download(norm_ctl))
    norm_ref = ref.rms_norm(expected, ref.bf16_to_float32(gamma)[:, None, :], eps)
    np.testing.assert_allclose(ref.bf16_to_float32(got_bits), norm_ref, rtol=.004, atol=2e-5)


def check_ik7_fir(io: Any, case: dict) -> None:
    rng = np.random.default_rng(7002)
    lens, c, hd = case["seq_lens"], case["c"], case["head_dim"]
    slots = np.array([2, 8, 1, 5, 6, 3, 4, -1, 0], np.int32)
    starts = np.array([0, *np.cumsum(lens)], np.int32)
    m, b = int(starts[-1]), len(lens)

    def samples(shape: tuple) -> np.ndarray:
        return rng.integers(-32, 33, size=shape).astype(np.float32) / 16

    x, weights, dyn = samples((m, c)), samples((c, 4)), samples((m, c // hd, 4))
    init, residual = samples((b, 3, c)), samples((m, c))
    x_d, w_d, dyn_d, sw_d = [io.upload(_bf16_bits(a)) for a in (x, weights, dyn, weights.T)]
    slots_d, starts_d, st, res = [io.upload(a) for a in (slots, starts, init, residual)]
    metadata = slots_d, starts_d, b, c
    grid = (m, cdiv(c, 256), 1)
    static_y, dynamic_y = (np.full_like(x, -99) for _ in range(2))
    final = init.copy()
    active = np.zeros(m, bool)
    for b_idx, slot in enumerate(slots):
        lo, hi = starts[b_idx:b_idx + 2]
        if slot < 0 or hi == lo:
            continue
        active[lo:hi] = True
        ctx = np.concatenate([init[slot], x[lo:hi]])
        final[slot] = ctx[-3:]
        static_sum, dynamic_sum = np.zeros_like(x[lo:hi]), np.zeros_like(x[lo:hi])
        for j in range(4):
            static_sum += ctx[j:j + hi - lo] * weights[:, j]
            w = weights[:, j] + dyn[lo:hi, :, j].repeat(hd, axis=1)
            dynamic_sum += ctx[3 - j:3 - j + hi - lo] * w
        static_y[lo:hi] = ref.bf16_round((static_sum + x[lo:hi]) / np.sqrt(np.float32(5)))
        dynamic_y[lo:hi] = ref.bf16_round((dynamic_sum + x[lo:hi]) / np.float32(3))

    for name, operands, expected in [
        ("static_sconv4_par_cuda", (x_d, w_d), static_y),
        ("dynamic_sconv4_par_cuda", (x_d, sw_d, dyn_d), dynamic_y),
    ]:
        out = io.upload(_bf16_bits(np.full_like(x, -99)))
        tail = (hd,) if name.startswith("dynamic") else ()
        io.launch(name, grid, *operands, st, out, *metadata, *tail)
        np.testing.assert_array_equal(io.download(out), _bf16_bits(expected))
        np.testing.assert_array_equal(io.download(st), init)

    for mode in case["epilogue_modes"]:
        exp_res, exp_xb = np.full_like(x, -99), np.full_like(x, -99)
        out = io.upload(exp_res)
        xb = io.upload(_bf16_bits(exp_xb))
        exp_res[active] = static_y[active]
        if mode >= 2:
            exp_res[active] += residual[active]
        if mode == 3:
            exp_res[active] = exp_xb[active] = ref.bf16_round(exp_res[active])
        io.launch("static_sconv4_epilogue_par_cuda", grid, x_d, w_d, st, res, out, xb, *metadata, mode)
        np.testing.assert_array_equal(io.download(out), exp_res)
        np.testing.assert_array_equal(io.download(xb), _bf16_bits(exp_xb))
        np.testing.assert_array_equal(io.download(st), init)
    io.launch("sconv4_advance_state_cuda", (b, grid[1], 1), x_d, st, *metadata)
    np.testing.assert_array_equal(io.download(st), final)


def check_ik7_commit(io: Any, case: dict) -> None:
    rng = np.random.default_rng(7003)
    pools, stride = case["num_pools"], case["window_stride"]
    channels = np.resize(np.array(case["channels"], np.int32), pools)
    slots = np.array([4, 0, -1, 1, 2, 3], np.int32)
    accepted = np.array([7, 0, 3, -1, 8, 2], np.int32)
    b = len(slots)
    # Pack all pools into two allocations. Every pool has its own stride and addresses.
    win_offsets = np.r_[0, np.cumsum(channels, dtype=np.int64) * b * stride]
    st_offsets = np.r_[0, np.cumsum(channels, dtype=np.int64) * b * 3]
    windows = rng.standard_normal(win_offsets[-1], dtype=np.float32)
    expected = np.full(st_offsets[-1], -99, np.float32)
    win, st = io.upload(windows), io.upload(expected)
    pointers = np.empty((pools, 2), np.uint64)
    pointers[:, 0] = io.address(win) + win_offsets[:-1] * 4
    pointers[:, 1] = io.address(st) + st_offsets[:-1] * 4
    for p, c in enumerate(channels):
        src = windows[win_offsets[p]:win_offsets[p + 1]].reshape(b, stride, c)
        dst = expected[st_offsets[p]:st_offsets[p + 1]].reshape(b, 3, c)
        for slot, acc in zip(slots, accepted):
            if slot >= 0 and acc >= 0 and acc + 4 <= stride:
                dst[slot] = src[slot, acc + 1:acc + 4]
    io.launch("sconv4_commit_batched_cuda", (b, cdiv(int(max(channels)), 256), pools),
              io.upload(pointers.view(np.uint8)), io.upload(channels), io.upload(slots),
              io.upload(accepted), b, pools, stride)
    np.testing.assert_array_equal(io.download(st), expected)


def check_ik7_markov(io: Any, case: dict) -> None:
    rng = np.random.default_rng(7004)
    rank, h, stride = case["rank"], case["h"], case["rank_aug_stride"]
    tokens = np.array([3, -1, 4, 0], np.int32)
    b, vocab = len(tokens), 4
    state, w1, hidden, raw = [_bf16_bits(rng.standard_normal(shape)) for shape in
                              [(b, rank), (vocab, rank), (b, h), (b, 3 * rank)]]
    width = 2 * rank + h
    packed = rng.integers(0, 65536, size=(b, width + 23), dtype=np.uint16)
    out = io.upload(packed)
    state_d = io.upload(state)
    io.launch("dspark_pack_rnn_in_cuda", (b, cdiv(width, 256), 1), state_d, io.upload(w1),
              io.upload(tokens), io.upload(hidden), out, b, rank, h, packed.shape[1], vocab)
    packed[:, :rank] = state
    packed[:, rank:2 * rank] = 0
    valid = (tokens >= 0) & (tokens < vocab)
    packed[valid, rank:2 * rank] = w1[tokens[valid]]
    packed[:, 2 * rank:width] = hidden
    np.testing.assert_array_equal(io.download(out), packed)

    new_state, latent = reference_markov_rnn_step(ref.bf16_to_float32(state), ref.bf16_to_float32(raw))
    augmented = np.zeros((b, stride), np.uint16)
    augmented[:, :rank] = _bf16_bits(latent)
    if rank < stride:
        augmented[:, rank] = 0x3f80
    latent_d = io.upload(np.full_like(augmented, 0xbeef))
    io.launch("dspark_markov_rnn_step_aug_cuda", (b, cdiv(stride, 256), 1), state_d, io.upload(raw),
              state_d, latent_d, b, rank, stride)
    np.testing.assert_array_equal(io.download(state_d), _bf16_bits(new_state))
    np.testing.assert_array_equal(io.download(latent_d), augmented)


IK7_CHECKS = [(ATTENTION_IK7, check_ik7_attention), (FIR_IK7, check_ik7_fir),
              (COMMIT_IK7, check_ik7_commit), (DSPARK_IK7, check_ik7_markov)]


ARGMAX_IK17 = {
    "group": "greedy_argmax",
    "kernels": ["lm_argmax_softcap_f32_split_cuda", "lm_argmax_softcap_f32_merge_cuda",
                "dspark_add_bias_softcap_argmax_bf16_split_cuda", "lm_argmax_softcap_bf16_merge_cuda"],
    "cases": [
        {"dtype": dtype, "m": m, "v_active": active, "v_stride": stride, "splits": splits, "cap": cap}
        for dtype in ("f32", "bf16")
        for m, active, stride, splits, cap in (
            (1, UNPADDED_VOCAB_SIZE, VOCAB_SIZE, 64, SOFTCAP),
            (8, UNPADDED_VOCAB_SIZE, VOCAB_SIZE, 64, SOFTCAP), (8, 65000, 65536, 32, SOFTCAP),
            (8, 8201, 8209, 1, 0.0), (8, 19, 27, 67, SOFTCAP),
        )
    ],
}
GATE_IK17 = {
    "group": "message_gate_up_apply",
    "kernels": ["message_gate_up_apply_tc_cuda"],
    "cases": [
        {"m": m, "h": h, "rank": rank}
        for m, h, rank in ([(m, HIDDEN_SIZE, 64) for m in (1, 4, 8, 15, 16, 32)]
                           + [(17, 37, 64), (17, 37, 19)])
    ],
}
DEFAULT_CASES.extend([ARGMAX_IK17, GATE_IK17])


def check_greedy_argmax(io: Any, case: dict, *, compare_topk: bool = False) -> dict:
    """Return individual launches for timing after checking active rows and vocab mapping."""
    active, stride, splits, cap = (case[k] for k in ("v_active", "v_stride", "splits", "cap"))
    dtype = case["dtype"]
    bf16 = dtype == "bf16"
    rows = case.get("m", 8)
    rng = np.random.default_rng(1701)
    base = rng.standard_normal((8, stride), dtype=np.float32)
    bias = rng.standard_normal((8, stride), dtype=np.float32) if bf16 else np.zeros_like(base)
    base[0, active - 1] = 15
    base[1, [3, active - 1]] = [5000, 10000]  # Tie only after softcap.
    base[2, :] = -1
    base[2, [1, active - 1]] = [-0.0, +0.0]
    bias[2, :] = -0.0
    base[3, [4, active - 1]] = np.nan
    base[4, :active] = np.nan
    (bias if bf16 else base)[5, [2, active - 1]] = np.nan
    base[6, :] = -np.inf
    base[6, [7, active - 1]] = np.inf
    base[7, :] = -10
    bias[7, :] = 0
    base[7, [0, active - 1]] = 1
    bias[7, active - 1] = 2**-8 if bf16 else 0  # Half a BF16 ULP rounds back to one.
    base[:, active:] = np.resize(np.array([np.inf, 1e30, np.nan], np.float32), stride - active)

    base, bias = base[:rows], bias[:rows]
    base_d = io.upload(_bf16_bits(base) if bf16 else base)
    split_inputs = [base_d]
    logits = base.copy()
    if bf16:
        bias_d = io.upload(_bf16_bits(bias))
        split_inputs.append(bias_d)
        logits = ref.bf16_round(ref.bf16_round(base) + ref.bf16_round(bias))
    expected = np.array([
        reference_softcap_topk_row(row, v_active=active, cap=cap, bf16_mode=bf16, topk=1)[2]
        for row in logits
    ], dtype=np.int32)
    vocab = rng.permutation(active).astype(np.int32) + 17
    vocab_d = io.upload(vocab)
    keys = io.upload(np.zeros((rows, splits), np.int64))
    nans = io.upload(np.full((rows, splits), -1, np.int32))
    out = io.upload(np.full(rows, -1, np.int32))
    split_name = ("dspark_add_bias_softcap_argmax_bf16_split_cuda" if bf16
                  else "lm_argmax_softcap_f32_split_cuda")
    merge_name = f"lm_argmax_softcap_{dtype}_merge_cuda"

    def split():
        io.launch(split_name, (splits, rows, 1), *split_inputs, keys, nans, stride, active, cap)

    def merge(mapped=0):
        io.launch(merge_name, (rows, 1, 1), keys, nans, out, vocab_d, splits, active, mapped)

    split()
    if compare_topk:
        legacy_logits = base_d
        if bf16:
            legacy_logits = io.upload(np.zeros(base.shape, np.uint16))
            io.launch("dspark_add_bias_softcap_bf16_cuda", (rows, cdiv(active, 256), 1),
                      *split_inputs, legacy_logits, rows, stride, active, cap)
        # The retained reference has 16 slots per thread and 64 merge candidates per split.
        old_splits = min(64, max(splits, cdiv(active, 4096)))
        old_keys = io.upload(np.zeros((rows, old_splits, 64), np.int64))
        old_nans = io.upload(np.full((rows, old_splits), -1, np.int32))
        old_out = io.upload(np.full(rows, -1, np.int32))
        old_values = io.upload(np.zeros((rows, 64), np.float32))
        old_ids = io.upload(np.zeros((rows, 64), np.int32))
        io.launch(f"lm_topk_softcap_{dtype}_split_cuda", (old_splits, rows, 1), legacy_logits,
                  old_keys, old_nans, stride, active, 0.0 if bf16 else cap)
        if old_splits == splits:
            np.testing.assert_array_equal(io.download(keys), io.download(old_keys)[:, :, 0])
            np.testing.assert_array_equal(io.download(nans), io.download(old_nans))

    for mapped in (0, 1):
        merge(mapped)
        got = io.download(out)
        np.testing.assert_array_equal(got, vocab[expected] if mapped else expected)
        if compare_topk:
            io.launch(f"lm_topk_softcap_{dtype}_merge_cuda", (rows, 1, 1), old_keys, old_nans,
                      old_values, old_ids, old_out, vocab_d, old_splits, active, mapped)
            np.testing.assert_array_equal(got, io.download(old_out))
    return {split_name: split, merge_name: merge}


def check_gate_up_apply(io: Any, case: dict) -> dict:
    m, h, rank = (case[k] for k in ("m", "h", "rank"))
    rng = np.random.default_rng(1702)
    gate = ref.bf16_round(rng.standard_normal((m, rank), dtype=np.float32) * 0.25)
    weights = ref.bf16_round(rng.standard_normal((2*h, rank), dtype=np.float32) * 0.25)
    hidden = rng.standard_normal((m, h), dtype=np.float32)
    message = rng.standard_normal((m, h), dtype=np.float32)
    f, g = np.split(gate @ weights.T, 2, axis=1)
    expected = (1 - np.tanh(f)) * hidden + np.tanh(g) * message
    gate_d = io.upload(_bf16_bits(gate))
    weights_d = io.upload(_bf16_bits(weights))
    name = "message_gate_up_apply_tc_cuda"

    def launch(hidden_d, message_d, out_d):
        io.launch(name, (cdiv(h, 32), cdiv(m, 16), 1), hidden_d, message_d,
                  gate_d, weights_d, out_d, m, h, rank)

    # Use fresh inputs for each alias and time the out-of-place path with stable values.
    for alias in ("hidden", "message", "separate"):
        hidden_d = io.upload(hidden)
        message_d = io.upload(message)
        out_d = (hidden_d if alias == "hidden" else message_d if alias == "message"
                 else io.upload(np.full_like(hidden, np.nan)))
        launch(hidden_d, message_d, out_d)
        np.testing.assert_allclose(io.download(out_d), expected, atol=1e-5, rtol=1e-5)
    return {name: lambda: launch(hidden_d, message_d, out_d)}


ATTENTION_IK21 = {
    "group": "ik21_attention", "kernels": ["attn_residual_fast_v2_cuda", "attn_residual_rmsnorm_bf16_v2_cuda"],
    "cases": [{"m": m, "h": h, "nb": nb, "nq": nq, "normalize": norm, "offset": off}
              for m, h, nb, nq, norm, off in [
                  *((1, 2304, nb, nq, (nb + nq) % 2, 0) for nb in range(5) for nq in (1, 3, 4)),
                  (2, 2304, 4, 2, 1, 0), (2, 2304, 3, 3, 0, 1),
                  (2, 2304, 5, 3, 1, 0), (2, 267, 2, 4, 1, 0)]],
}
GATES_IK21 = {
    "group": "ik21_gate", "kernels": ["batched_dual_rmsnorm_concat_bf16_cuda", "message_gate_apply_fg_rmsnorm_bf16_cuda"],
    "cases": [{"m": m, "h": h, "branches": 3, "h_stride": hs, "w_stride": ws}
              for m, h in ((1, 2304), (2, 259), (2, 2307))
              for hs, ws in ((0, 0), (m, h), (0, h), (m, 0))],
}
FIR_IK21 = {
    "group": "ik21_fir", "kernels": ["static_sconv4_moe_epilogue_cuda", "static_sconv4_epilogue_64_cuda",
                                    "static_kv_sconv4_cuda", "static_kv_sconv4_par_cuda", "sconv4_advance_state_dual_cuda"],
    "cases": [{"c": c, "record": rec, "mixed": mixed} for c, mixed in ((2304, False), (1024, False), (259, True))
              for rec in (0, 1)],
}
# Keep the production timing cells naturally aligned. Probe BF16-only offsets separately.
ATTENTION_IK21["cases"].append(dict(m=2, h=2304, nb=4, nq=3, normalize=1, offset=0, bf16_offset=1))
for tokens in (4, 256):
    ATTENTION_IK21["cases"].append(dict(m=tokens, h=2304, nb=4, nq=3, normalize=1, offset=0))
    GATES_IK21["cases"].append(dict(m=tokens, h=2304, branches=3, h_stride=tokens, w_stride=2304))
    FIR_IK21["cases"].append(dict(c=1024, record=int(tokens == 4), mixed=False, tokens=tokens))
DEFAULT_CASES.extend((ATTENTION_IK21, GATES_IK21, FIR_IK21))


def check_ik21_attention(io: Any, case: dict, *, version: int = 2) -> dict:
    rng = np.random.default_rng(2101)
    m, h, nb, nq, norm, off = (case[k] for k in ("m", "h", "nb", "nq", "normalize", "offset"))
    states = rng.uniform(-1, 1, (nb + 1, m, h)).astype(np.float32)
    queries = rng.uniform(-1, 1, (nq, h)).astype(np.float32)
    keys = states.astype(np.float64)
    keys /= np.sqrt(np.mean(keys * keys, axis=-1, keepdims=True) + 1e-6)
    scores = np.einsum("smh,qh->qms", keys, queries) / np.sqrt(h)
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    oracle = np.einsum("qms,smh->qmh", probs, keys if norm else states)

    def upload_offset(a: np.ndarray, offset: int) -> Any:
        storage = np.empty(a.size + offset, a.dtype)
        storage[offset:] = a.ravel()
        return io.upload(storage)[offset:].reshape(a.shape)

    blocks = io.upload(states[:nb] if nb else np.full(1, np.nan, np.float32))
    inputs = blocks, upload_offset(states[-1], off), io.upload(queries)
    bf16_offset = case.get("bf16_offset", 0)
    gamma = upload_offset(_bf16_bits(rng.uniform(.2, 2, (nq, h))), bf16_offset)
    grid, scalars = (m, 1, 1), (m, h, nb, nq, norm)
    launches = {}
    for fused, v2_name in enumerate(ATTENTION_IK21["kernels"]):
        name = v2_name.replace("_v2_cuda", f"_v{version}_cuda")
        template = np.full((nq, m, h), 0x7fc0 if fused else np.nan, np.uint16 if fused else np.float32)
        actual = upload_offset(template, bf16_offset if fused else off)
        expected = io.upload(template)
        buffers = (*inputs, gamma) if fused else inputs
        tail = (*scalars, .03125) if fused else scalars
        io.launch(v2_name.replace("_v2_cuda", "_cuda"), grid, *buffers, expected, *tail)
        run = partial(io.launch, name, grid, *buffers, actual, *tail)
        run()
        got = io.download(actual)
        np.testing.assert_array_equal(got.view(template.dtype if fused else np.uint32),
                                      io.download(expected).view(template.dtype if fused else np.uint32))
        if not fused:
            np.testing.assert_allclose(got, oracle, atol=1e-6, rtol=0)
        launches[name] = run
    return launches


def check_ik21_gates(io: Any, case: dict) -> dict:
    rng = np.random.default_rng(2102)
    m, h, b, hs, ws = (case[k] for k in ("m", "h", "branches", "h_stride", "w_stride"))
    hidden, msg, fg = [io.upload(rng.standard_normal(shape, dtype=np.float32))
                       for shape in ((b, m, h), (b, m, h), (b, m, 2*h))]
    weights = io.upload(_bf16_bits(rng.uniform(.25, 2, (b, h))))
    concat, output = [io.upload(np.full((b, m, width), 0xbeef, np.uint16)) for width in (2*h, h)]
    tmp = io.upload(np.zeros((m, h), np.float32))
    dual, gate = GATES_IK21["kernels"]
    launches = {dual: partial(io.launch, dual, (m, b, 1), hidden, msg, concat, m, h, b, hs, EPS),
                gate: partial(io.launch, gate, (m, b, 1), hidden, msg, fg, weights, output, m, h, b, hs, ws, EPS)}
    for launch in launches.values():
        launch()
    for branch in range(b):
        h_row = hidden[branch if hs else 0]
        w_row = weights[branch if ws else 0]
        old_concat, old_output = [io.upload(np.zeros((m, width), np.uint16)) for width in (2*h, h)]
        io.launch("dual_rmsnorm_concat_bf16_cuda", (m, 1, 1), h_row, msg[branch], old_concat, m, h, EPS)
        io.launch("message_gate_apply_fg_cuda", (m, cdiv(h, 256), 1), h_row, msg[branch], fg[branch], tmp, m, h)
        io.launch("rmsnorm_f32_to_bf16_cuda", (m, 1, 1), tmp, w_row, old_output, m, h, EPS)
        np.testing.assert_array_equal(io.download(concat[branch]), io.download(old_concat))
        np.testing.assert_array_equal(io.download(output[branch]), io.download(old_output))
    return launches


def check_ik21_fir(io: Any, case: dict) -> dict:
    rng = np.random.default_rng(2103)
    c, record = case["c"], case["record"]
    lens, slots = ([1, 0, 2, 3, 5], [4, 1, 3, -1, 0]) if case["mixed"] else ([case.get("tokens", 1)], [0])
    m, b, stride = sum(lens), len(lens), 6
    meta = (io.upload(np.asarray(slots, np.int32)), io.upload(np.array([0, *np.cumsum(lens)], np.int32)), b, c)
    grid = (b, cdiv(c, 256), 1)
    small = (b, cdiv(c, 64), 1)
    partials = _bf16_bits(rng.standard_normal((m, 8, c), dtype=np.float32))
    topk = rng.standard_normal((m, 8), dtype=np.float32)
    # Model one FP32 fmaf rounding per rank, including the final BF16 materialization.
    reduced = np.zeros((m, c), np.float32)
    rows = ref.bf16_to_float32(partials).astype(np.float64)
    for rank in range(8):
        reduced = (rows[:, rank] * topk[:, rank, None] + reduced).astype(np.float32)
    x = [io.upload(_bf16_bits(a)) for a in (reduced, rng.normal(size=(m, c)))]
    weights = [io.upload(_bf16_bits(rng.normal(size=(c, 4)))) for _ in x]
    init = rng.standard_normal((2, b, 3, c), dtype=np.float32)
    win = np.full((b, stride, c), -97, np.float32)
    fbuf = np.full((m, c), -96, np.float32)
    bits = np.full((m, c), 0xbeef, np.uint16)
    residual = io.upload(rng.standard_normal((m, c), dtype=np.float32))
    partial_d, topk_d = io.upload(partials), io.upload(topk)
    moe, epi, serial, parallel, advance = FIR_IK21["kernels"]
    launches = {}

    def compare(actual, expected):
        for a, e in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(io.download(a).view(np.uint8), io.download(e).view(np.uint8))

    for mode in (1, 2, 3):
        def epi_buffers():
            return [io.upload(a) for a in (init[0], win, fbuf, bits)]
        st, window, out, xb = reference = epi_buffers()
        io.launch("static_sconv4_epilogue_cuda", grid, x[0], weights[0], st, window, residual, out, xb,
                  *meta, stride, record, mode)
        for name in ((epi, moe) if mode == 3 else (epi,)):
            st, window, out, xb = actual = epi_buffers()
            prefix = (partial_d, topk_d) if name == moe else (x[0],)
            tail = () if name == moe else (mode,)
            run = partial(io.launch, name, small, *prefix, weights[0], st, window, residual,
                          out, xb, *meta, stride, record, *tail)
            run()
            compare(actual, reference)
            launches[name] = run

    def kv_buffers():
        return ([io.upload(a) for a in init], [io.upload(win) for _ in x], [io.upload(bits) for _ in x])

    ref_st, ref_win, ref_out = kv_buffers()
    for i in range(2):
        io.launch("static_sconv4_cuda", grid, x[i], weights[i], ref_st[i], ref_win[i], ref_out[i],
                  *meta, stride, record)
    st, window, out = kv_buffers()
    launches[serial] = partial(io.launch, serial, (b, 2*small[1], 1), *x, *weights, *st, *window,
                               *out, *meta, stride, record)
    launches[serial]()
    compare(st + window + out, ref_st + ref_win + ref_out)

    st, _, out = kv_buffers()
    launches[parallel] = partial(io.launch, parallel, (m, 2*grid[1], 1), *x, *weights, *st, *out, *meta)
    launches[parallel]()
    compare(out, ref_out)
    compare(st, [io.upload(a) for a in init])
    launches[advance] = partial(io.launch, advance, (b, 2*small[1], 1), x[0], st[0], x[1], st[1], *meta)
    launches[advance]()
    compare(st, ref_st)
    return launches


IK21_CHECKS = ((ATTENTION_IK21, check_ik21_attention), (GATES_IK21, check_ik21_gates),
               (FIR_IK21, check_ik21_fir))


MARKOV_IK26 = {
    "group": "ik26_markov_head",
    "kernels": ["dspark_markov_head_argmax_split_cuda"],
    "cases": [
        {"b": b, "v_active": active, "v_stride": stride, "splits": splits,
         "rank_aug": rank_aug, "cap": cap}
        for b, active, stride, splits, rank_aug, cap in (
            (1, UNPADDED_VOCAB_SIZE, VOCAB_SIZE, 64, 264, SOFTCAP),
            (3, UNPADDED_VOCAB_SIZE, VOCAB_SIZE, 64, 264, SOFTCAP),
            (4, UNPADDED_VOCAB_SIZE, VOCAB_SIZE, 64, 264, SOFTCAP),
            (5, UNPADDED_VOCAB_SIZE, VOCAB_SIZE, 128, 264, SOFTCAP),
            (8, UNPADDED_VOCAB_SIZE, VOCAB_SIZE, 216, 264, 0.0),
            (14, UNPADDED_VOCAB_SIZE, VOCAB_SIZE, 64, 264, SOFTCAP),
            (14, UNPADDED_VOCAB_SIZE, VOCAB_SIZE, 32, 257, SOFTCAP),
            (1, UNPADDED_VOCAB_SIZE, VOCAB_SIZE, 128, 257, 0.0),
            (8, 65000, 65536, 32, 264, SOFTCAP), (5, 65000, 65536, 216, 257, 0.0),
        )
    ],
}
TAPS_IK26 = {
    "group": "ik26_gather_taps",
    "kernels": ["dspark_gather_taps_cuda"],
    "cases": [
        {"num_rows": n, "row_elems": elems, "use_dst_rows": scatter, "offset": offset}
        for n, elems, scatter, offset in (
            (1, 9216, 0, 0), (8, 9216, 0, 0), (8, 9216, 1, 0), (14, 9216, 1, 0),
            (8, 9216, 0, 1), (5, 30, 0, 0), (5, 30, 1, 0), (0, 9216, 0, 0), (0, 30, 1, 0),
        )
    ],
}
DEFAULT_CASES.extend([MARKOV_IK26, TAPS_IK26])


def _markov_dot(latent: np.ndarray, fold: np.ndarray, active: int, *, absolute: bool = False) -> np.ndarray:
    """FP64 dot including col 256, optionally using absolute values for sum |x * w|."""
    rank = MARKOV_RANK
    lat = ref.bf16_to_float32(latent[:, :rank + 1]).astype(np.float64)
    if absolute:
        np.abs(lat, out=lat)
    out = np.empty((latent.shape[0], active))
    with np.errstate(invalid="ignore"):
        for lo in range(0, active, 16384):
            w = ref.bf16_to_float32(fold[lo:min(lo + 16384, active), :rank + 1]).astype(np.float64)
            if absolute:
                np.abs(w, out=w)
            out[:, lo:lo + len(w)] = lat[:, :rank] @ w[:, :rank].T + lat[:, rank:rank + 1] * w[:, rank]
    return out


def _markov_dot_warp_f32(latent_aug_u16: np.ndarray, fold_weight_aug_u16: np.ndarray,
                         v_active: int) -> np.ndarray:
    """FP32 lane FMAs for k = lane*8 + [0..7], XOR adds at 16, 8, 4, 2, 1, then col-256 FMA.

    The epilogue rounds this dot to BF16, adds BF16 base in FP32, rounds again to
    BF16, and applies softcap with a final BF16 rounding. All rounding is ties-to-even.
    """
    rank = MARKOV_RANK
    b = len(latent_aug_u16)
    latent = ref.bf16_to_float32(latent_aug_u16[:, :rank + 1]).astype(np.float64)
    x = latent[:, :rank].reshape(b, 1, 32, 8)
    lanes = np.arange(32)
    out = np.empty((b, v_active), np.float32)
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        for lo in range(0, v_active, 4096):
            fold = fold_weight_aug_u16[lo:min(lo + 4096, v_active), :rank + 1]
            weights = ref.bf16_to_float32(fold).astype(np.float64)
            w = weights[:, :rank].reshape(1, len(weights), 32, 8)
            acc = np.zeros((b, len(weights), 32), np.float32)
            # A BF16 product has at most 16 significant bits. The FP64 sum has enough
            # precision for FP32 rounding, including at FP32 subnormal midpoints.
            for k in range(8):
                np.add(acc, x[..., k] * w[..., k], dtype=np.float64, out=acc)
            for offset in (16, 8, 4, 2, 1):
                acc += acc[..., lanes ^ offset]
            np.add(acc[..., 0], latent[:, rank:rank + 1] * weights[:, rank],
                   dtype=np.float64, out=out[:, lo:lo + len(weights)])
    return out


def _check_markov_fp64(latent: np.ndarray, fold: np.ndarray, dot: np.ndarray,
                       out_argmax: np.ndarray) -> None:
    """Check the conditioned dot tolerance and require the FP64 winner at a clear margin."""
    active = dot.shape[1]
    fp64 = _markov_dot(latent, fold, active)
    # The first BF16 product in each lane has at most 16 significant bits and
    # is exact in FP32 for these inputs. The longest path has 7 more lane FMAs,
    # 5 XOR adds, and 1 bias FMA. Higham's gamma_d bounds each product's relative
    # perturbation along that path. The L1 sum includes the col-256 bias product.
    l1_abs_products = _markov_dot(latent, fold, active, absolute=True)
    depth_times_u = 13 * 2.0**-24
    dot_err = (depth_times_u / (1.0 - depth_times_u)) * l1_abs_products
    np.testing.assert_array_equal(np.abs(dot - fp64) <= dot_err, True,
                                  err_msg="FP32 dot exceeds the conditioned tolerance")

    # Only the FP32 endpoint is rounded to BF16. Use the largest possible ULP
    # at that endpoint, with bf16_ulp already flooring the subnormal spacing.
    rounded_err = dot_err + 0.5 * bf16_ulp(np.abs(fp64) + dot_err)
    np.testing.assert_array_equal(np.abs(ref.bf16_round(dot) - fp64) <= rounded_err, True,
                                  err_msg="BF16 dot exceeds the conditioned tolerance")
    if active > 1:
        runner_up, winner = np.partition(fp64, -2, axis=1)[:, -2:].T
        # The zero-base argmax uses BF16 dots. Cover both logits in every comparison.
        clear = winner - runner_up > 2 * rounded_err.max(axis=1)
        np.testing.assert_array_equal(out_argmax[clear], np.argmax(fp64, axis=1)[clear])


def _fold_bits(fold: np.ndarray) -> np.ndarray:
    """BF16 bits of a full fold_weight_aug, converted in row blocks to bound peak host memory."""
    return np.concatenate([_bf16_bits(rows) for rows in np.array_split(fold, cdiv(len(fold), 16384))])


def _upload_offset(io: Any, bits: np.ndarray, pad: int) -> Any:
    """Upload flat BF16 behind `pad` leading elements, so pad=1 breaks 16-byte alignment."""
    return io.upload(np.concatenate([np.zeros(pad, np.uint16), bits.ravel()]))[pad:]


def _check_markov_fixture(io: Any, case: dict, latent: np.ndarray, fold: np.ndarray,
                          base: np.ndarray) -> tuple[Any, np.ndarray, np.ndarray]:
    """Match warp-tree dots through the unfused epilogue, then check the merged IDs."""
    b, active, stride, splits, rank_aug, cap = (
        case[k] for k in ("b", "v_active", "v_stride", "splits", "rank_aug", "cap"))
    pad = case.get("fold_offset", 0)

    def scratch() -> tuple[Any, Any]:
        return (io.upload(np.full((b, splits), -1, np.int64)),
                io.upload(np.full((b, splits), -1, np.int32)))

    dot = _markov_dot_warp_f32(latent, fold, active)
    bias_bits = np.zeros((b, stride), np.uint16)
    bias_bits[:, :active] = _bf16_bits(dot)
    logits = ref.bf16_round(ref.bf16_to_float32(base[:, :active]) + ref.bf16_round(dot))
    expected = np.array([
        reference_softcap_topk_row(row, v_active=active, cap=cap, bf16_mode=True, topk=1)[2]
        for row in logits
    ], dtype=np.int32)

    base_d, latent_d = io.upload(base), io.upload(latent)
    fold_d = _upload_offset(io, fold, pad)
    keys, nans = scratch()

    def split() -> None:
        io.launch("dspark_markov_head_argmax_split_cuda", (splits, cdiv(b, 4), 1),
                  base_d, latent_d, fold_d, keys, nans,
                  b, stride, active, rank_aug, cap)

    split()
    old_keys, old_nans = scratch()
    io.launch("dspark_add_bias_softcap_argmax_bf16_split_cuda", (splits, b, 1), base_d,
              io.upload(bias_bits), old_keys, old_nans, stride, active, cap)
    np.testing.assert_array_equal(io.download(keys), io.download(old_keys))
    np.testing.assert_array_equal(io.download(nans), io.download(old_nans))
    vocab = np.arange(active, 0, -1, dtype=np.int32) + 17
    vocab_d, out = io.upload(vocab), io.upload(np.full(b, -1, np.int32))
    for mapped in (1, 0):
        io.launch("lm_argmax_softcap_bf16_merge_cuda", (b, 1, 1), keys, nans, out, vocab_d,
                  splits, active, mapped)
        np.testing.assert_array_equal(io.download(out), vocab[expected] if mapped else expected)
    return split, dot, io.download(out)


def check_ik26_markov_head(
    io: Any, case: dict, *, fp64_fixture: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    """Check the FP32 warp tree and BF16 epilogue against the NumPy references.

    The optional fp64_fixture supplies BF16 latent and fold bits for the zero-base check.
    """
    b, active, stride, rank_aug = (case[k] for k in ("b", "v_active", "v_stride", "rank_aug"))
    rank = MARKOV_RANK
    rng = np.random.default_rng(2601)

    # Dyadic inputs keep every partial sum exact in FP32, so any summation order gives one dot.
    # NaN fills the columns past 256, which must not be read. Vocab rows past V_active keep a
    # zero bias, so reading one would let the base padding below win its split.
    latent = np.full((14, rank_aug), np.nan, np.float32)
    latent[:, :rank] = rng.integers(-8, 9, (14, rank)) / 8
    latent[:, rank] = 1
    fold = np.full((stride, rank_aug), np.nan, np.float32)
    fold[active:, :rank + 1] = 0
    fold[:active, :rank + 1] = rng.integers(-16, 17, (active, rank + 1), dtype=np.int8)
    fold[:active, :rank + 1] /= 16
    base = rng.standard_normal((14, stride), dtype=np.float32)
    base[1, [3, active - 1]] = [5000, 10000]  # Tie only after softcap.
    latent[2, :rank + 1] = 0
    base[2, :] = -1
    base[2, [1, active - 1]] = [-0.0, +0.0]
    base[3, [4, active - 1]] = np.nan
    latent[4, 17] = np.nan
    base[5, :] = -np.inf
    base[5, [7, active - 1]] = np.inf
    latent[6, rank] = 2
    base[:, active:] = np.resize(np.array([np.inf, 1e30, np.nan], np.float32), stride - active)

    latent_bits, fold_bits, base_bits = _bf16_bits(latent[:b]), _fold_bits(fold), _bf16_bits(base[:b])
    split, _, _ = _check_markov_fixture(io, case, latent_bits, fold_bits, base_bits)

    # Zero base and cap expose the rounded dot in the split keys.
    if fp64_fixture is None:
        latent = np.zeros((b, rank_aug), np.float32)
        latent[:, :rank] = np.tanh(rng.standard_normal((b, rank)))
        latent[:, rank] = 1
        fold[:active, :rank + 1] = rng.standard_normal((active, rank + 1), dtype=np.float32) / 4
        fp64_fixture = _bf16_bits(latent), _fold_bits(fold)
    latent_bits, fold_bits = fp64_fixture
    _, dot, out = _check_markov_fixture(io, dict(case, cap=0.0), latent_bits, fold_bits,
                                        np.zeros_like(base_bits))
    _check_markov_fp64(latent_bits, fold_bits, dot, out)
    return {"dspark_markov_head_argmax_split_cuda": split}


def check_ik26_markov_cancellation(io: Any) -> None:
    """Check cancellation within a lane and across the first XOR pair, with both signs."""
    rank_aug = MARKOV_RANK + 1
    case = dict(b=2, v_active=2, v_stride=2, splits=3, rank_aug=rank_aug, cap=0.0)
    latent = np.ones((2, rank_aug), np.float32)
    latent[1] = -1
    latent_bits = _bf16_bits(latent)
    base_bits = np.zeros((2, 2), np.uint16)
    for columns, residual, winners in (
        ([0, 1, 2], 0.0, [0, 1]),
        ([0, 8, 128], 2.0**-27, [1, 0]),
    ):
        fold = np.zeros((2, rank_aug), np.float32)
        fold[0, 0] = 2.0**-28
        fold[1, columns] = [0.25, 2.0**-27, -0.25]
        fold_bits = _bf16_bits(fold)
        _, dot, out = _check_markov_fixture(io, case, latent_bits, fold_bits, base_bits)
        np.testing.assert_array_equal(dot, [[2.0**-28, residual], [-2.0**-28, -residual]])
        np.testing.assert_array_equal(out, winners)
        _check_markov_fp64(latent_bits, fold_bits, dot, out)

    # The intermediate product would overflow if either FP32 FMA were split into a multiply and add.
    latent[:, [1, MARKOV_RANK]] *= np.float32(2.0**64)
    fold = np.zeros((2, rank_aug), np.float32)
    fold[:, 0] = -(2.0**127)
    fold[0, 1] = fold[1, MARKOV_RANK] = 2.0**64
    latent_bits, fold_bits = _bf16_bits(latent), _bf16_bits(fold)
    _, dot, out = _check_markov_fixture(io, case, latent_bits, fold_bits, base_bits)
    np.testing.assert_array_equal(dot, [[2.0**127, 2.0**127], [-(2.0**127), -(2.0**127)]])
    np.testing.assert_array_equal(out, [0, 0])
    _check_markov_fp64(latent_bits, fold_bits, dot, out)


def check_ik26_markov_invalid(io: Any) -> None:
    """Invalid shapes read nothing and leave merge-safe sentinels for rows below B only."""
    splits, rows = 3, 6
    poison = io.upload(np.full(8, 0x7fc0, np.uint16))
    vocab = io.upload(np.array([100, 101, 102, 103] + [-999] * 32, np.int32))
    for b, stride, active, rank_aug in ((5, 4, 4, 256), (5, 3, 4, 264), (5, 0, 0, 264),
                                        (5, 0, -1, 264), (0, 8, 4, 264), (-3, 8, 4, 264)):
        keys = io.upload(np.full((rows, splits), 77, np.int64))
        nans = io.upload(np.full((rows, splits), 19, np.int32))
        io.launch("dspark_markov_head_argmax_split_cuda", (splits, 2, 1), poison, poison, poison,
                  keys, nans, b, stride, active, rank_aug, SOFTCAP)
        expected_keys = np.full((rows, splits), 77, np.int64)
        expected_nans = np.full((rows, splits), 19, np.int32)
        expected_keys[:max(b, 0)] = 0
        expected_nans[:max(b, 0)] = max(active, 0)
        np.testing.assert_array_equal(io.download(keys), expected_keys)
        np.testing.assert_array_equal(io.download(nans), expected_nans)
        out = io.upload(np.full(rows, -7, np.int32))
        io.launch("lm_argmax_softcap_bf16_merge_cuda", (rows, 1, 1), keys, nans, out, vocab,
                  splits, active, 1)
        np.testing.assert_array_equal(io.download(out), 100 if active > 0 else 0)


def check_ik26_gather_taps(io: Any, case: dict) -> dict:
    """Check gather and scatter rows, zero-fill for bad src rows and skips for bad dst rows."""
    n, elems, scatter = (case[k] for k in ("num_rows", "row_elems", "use_dst_rows"))
    pad = case.get("offset", 0)
    rng = np.random.default_rng(2602)
    # Rows at or past each limit exist in the buffers: src ones must not be copied, dst ones
    # must not be written.
    src_limit = 11
    dst_limit = max(n - 1, 1)
    copy_rows = max(n, 1)
    src = rng.integers(0, 65536, (src_limit + 2, elems), dtype=np.uint16)
    dst = np.full((n + 3, elems), 0xbeef, np.uint16)
    src_rows = rng.integers(0, src_limit, copy_rows).astype(np.int32)
    dst_rows = np.full(copy_rows, -1, np.int32)
    if scatter:
        if n >= 4:
            dst_rows[1:n - 1] = rng.permutation(dst_limit)[:n - 2]
            dst_rows[n - 1] = dst_limit
        else:
            dst_rows[:] = rng.permutation(copy_rows)
    if n >= 4:
        src_rows[[1, n - 2]] = [-1, src_limit]
    expected = dst.copy()
    for i in range(copy_rows):
        d = int(dst_rows[i]) if scatter else i
        if 0 <= d < dst_limit:
            expected[d] = src[src_rows[i]] if 0 <= src_rows[i] < src_limit else 0

    src_d, dst_d = _upload_offset(io, src, pad), _upload_offset(io, dst, pad)
    src_rows_d, dst_rows_d = io.upload(src_rows), io.upload(dst_rows)

    def launch(rows: int) -> None:
        # One extra grid row checks the num_rows guard, and gives num_rows = 0 a valid grid.
        io.launch("dspark_gather_taps_cuda", (rows + 1, cdiv(elems, 2048), 1), src_d, dst_d,
                  src_rows_d, dst_rows_d, rows, elems, src_limit, dst_limit, scatter)

    if n == 0:
        launch(0)
        np.testing.assert_array_equal(io.download(dst_d).reshape(dst.shape), dst)
    # The zero-row fixture also checks a positive copy using the same buffers.
    launch(copy_rows)
    np.testing.assert_array_equal(io.download(dst_d).reshape(dst.shape), expected)
    return {"dspark_gather_taps_cuda": partial(launch, n)}


IK26_CHECKS = ((MARKOV_IK26, check_ik26_markov_head), (TAPS_IK26, check_ik26_gather_taps))


ROUTER_IK30 = {
    "group": "ik30_router_gemm", "kernels": ["router_gemm_bf16_cuda"],
    "cases": [dict(m=m, n=128, k=2304) for m in (1, 4, 8, 16)] + [
        dict(m=4, n=7, k=257), dict(m=8, n=5, k=272, x_pad=1),
        dict(m=16, n=5, k=256, w_pad=1), dict(m=1, n=5, k=256, out_pad=1),
        dict(m=1, n=3, k=1), dict(m=1, n=1, k=1024),
    ],
}
REDUCE_IK30 = {
    "group": "ik30_moe_reduce", "kernels": ["moe_reduce_top8_vec8_bf16_cuda"],
    "cases": [dict(tokens=t, hidden=h, src_pad=src, out_pad=out) for t, h, src, out in (
        (4, 2304, 0, 0), (512, 2304, 0, 0), (3, 256, 0, 0), (3, 257, 0, 0),
        (3, 2304, 1, 0), (3, 256, 0, 1), (3, 257, 1, 1), (1, 1, 0, 0),
    )],
}
FIR_IK30 = {
    "group": "ik30_moe_fir", "kernels": ["static_sconv4_moe_epilogue_w16_cuda"],
    "cases": [dict(b=b, length=length, c=2304 if length in (1, 4, 8) else 19)
              for b in range(1, 5) for length in range(1, 9)],
}


def _router_tree(x: np.ndarray, w: np.ndarray, width: int) -> np.ndarray:
    m, k = x.shape
    n = w.shape[0]
    lanes = np.zeros((m, n, 128), np.float32)
    for tile in range(0, k, 128 * width):
        for within_chunk in range(width):
            cols = slice(tile + within_chunk, tile + 128 * width, width)
            prod = x[:, None, cols] * w[None, :, cols]
            acc = lanes[..., :prod.shape[-1]]
            acc[:] = prod + acc  # Round the FP64 expression once to model FP32 FMA.
    warps = lanes.reshape(m, n, 4, 32)
    for offset in (16, 8, 4, 2, 1):
        warps = warps[..., :offset] + warps[..., offset:]
    w0, w1, w2, w3 = (warps[..., i, 0] for i in range(4))
    return (w0 + w1) + (w2 + w3)


def check_ik30_router(io: Any, case: dict) -> None:
    m, n, k = (case[key] for key in ("m", "n", "k"))
    pads = [case.get(key, 0) for key in ("x_pad", "w_pad", "out_pad")]
    width = 8 if k % 8 == 0 and not any(pads) else 1
    rng = np.random.default_rng(3000)
    x = rng.standard_normal((m, k), dtype=np.float32)
    w = rng.standard_normal((n, k), dtype=np.float32)
    if k > 96 * width:
        x[0] = 1
        w[:2] = 0
        w[0, np.array([0, 16, 8]) * width] = [2**24, -2**24, 1]
        if n > 1:
            w[1, np.array([0, 32, 64, 96]) * width] = [2**24, -2**24, 1, 0]
    x_bits, w_bits = _bf16_bits(x), _bf16_bits(w)
    x = ref.bf16_to_float32(x_bits).astype(np.float64)
    w = ref.bf16_to_float32(w_bits).astype(np.float64)
    tree = _router_tree(x, w, width)
    if k > 96 * width:
        np.testing.assert_array_equal(tree[0, :2], 1.0)
    eps = 2**-24
    depth = width * cdiv(k, 128 * width) + 7
    gamma = depth * eps / (1 - depth * eps)
    dot = x @ w.T
    bound = gamma * (np.abs(x) @ np.abs(w).T)
    assert np.all(np.abs(tree - dot) <= bound)

    out = np.full(m * n + 7, 0xbeef, np.uint16)
    x_d, w_d, out_d = (_upload_offset(io, bits, pad)
                       for bits, pad in zip((x_bits, w_bits, out), pads))
    for tensor, pad in zip((x_d, w_d, out_d), pads):
        assert io.address(tensor) % 16 == 2 * pad
    io.launch("router_gemm_bf16_cuda", (n + 1, 1, 1), x_d, w_d, out_d, m, n, k)
    actual = io.download(out_d)
    actual_bits = actual[:m * n].reshape(m, n)
    np.testing.assert_array_equal(actual_bits, _bf16_bits(tree))
    np.testing.assert_array_equal(actual[m * n:], out[m * n:])
    rounded = ref.bf16_to_float32(actual_bits)
    assert np.all(np.abs(rounded - dot) <= bound + 0.5 * bf16_ulp(tree))


def _ik30_moe_fixture(tokens: int, hidden: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3001)
    values = rng.standard_normal((tokens, 8, hidden), dtype=np.float32)
    weights = rng.standard_normal((tokens, 8), dtype=np.float32)
    # A two-rank cancellation exposes a multiply rounded before the sum.
    values[0, :, 0] = [1, 1 + 2**-7, 0, 0, 0, 0, 0, 0]
    weights[0, :2] = [-np.float32((1 + 2**-7) * (1 + 2**-23)), 1 + 2**-23]
    if hidden > 1:
        values[0, :, -1] = [2**24, 1, -2**24, 2, 0, 0, 0, 0]
    return _bf16_bits(values), weights


def _ik30_moe_oracle(values: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    partials = ref.bf16_to_float32(values)
    acc = np.zeros_like(partials[:, 0])
    if weights is not None:
        # fmaf rounds directly to FP32, including sums near a rounding midpoint.
        fmaf = ctypes.CDLL(find_library("m")).fmaf
        fmaf.argtypes = (ctypes.c_float,) * 3
        fmaf.restype = ctypes.c_float
        fused_step = np.vectorize(fmaf, otypes=[np.float32])
    for rank in range(8):
        v = partials[:, rank]
        if weights is None:
            acc += v
        else:
            acc = fused_step(v, weights[:, rank, None], acc)
    return _bf16_bits(acc)


def _ik30_reduced(io: Any, values: np.ndarray, weights: np.ndarray | None, compare_legacy: bool) -> Any:
    expected = _ik30_moe_oracle(values, weights)
    if not compare_legacy:
        return io.upload(expected)
    tokens, hidden = expected.shape
    out = io.upload(np.full(expected.shape, 0xbeef, np.uint16))
    io.launch("moe_reduce_top8_bf16_cuda", (tokens, cdiv(hidden, 256), 1), io.upload(values),
              None if weights is None else io.upload(weights), out, tokens, hidden, int(weights is not None))
    np.testing.assert_array_equal(io.download(out), expected)
    return out


def check_ik30_reduce(io: Any, case: dict, *, compare_legacy: bool = False) -> None:
    tokens, hidden, src_pad, out_pad = (case[key] for key in ("tokens", "hidden", "src_pad", "out_pad"))
    values, weights = _ik30_moe_fixture(tokens, hidden)
    src = _upload_offset(io, values, src_pad)
    assert io.address(src) % 16 == src_pad * 2
    initial = np.full(tokens * hidden + 7, 0xbeef, np.uint16)
    for apply in (0, 1):
        w = weights if apply else None
        reduced = _ik30_reduced(io, values, w, compare_legacy)
        dst = _upload_offset(io, initial, out_pad)
        assert io.address(dst) % 16 == out_pad * 2
        io.launch("moe_reduce_top8_vec8_bf16_cuda", (tokens + 1, cdiv(hidden, 1024), 1), src,
                  None if w is None else io.upload(w), dst, tokens, hidden, apply)
        actual = io.download(dst)
        np.testing.assert_array_equal(actual[:tokens * hidden], io.download(reduced).ravel())
        np.testing.assert_array_equal(actual[tokens * hidden:], initial[tokens * hidden:])
        if apply:
            assert actual[0] == _bf16_bits(np.array(2**-30, np.float32))
        elif hidden > 1:
            assert actual[hidden - 1] == _bf16_bits(np.array(2, np.float32))


def check_ik30_fir(io: Any, case: dict, *, compare_legacy: bool = False) -> None:
    b, length, c = (case[key] for key in ("b", "length", "c"))
    lens = [max(1, length - i) for i in range(b)]
    slots = (2 * np.arange(b, dtype=np.int32))[::-1].copy()
    tokens, stride = sum(lens), 3 + length - (length % 2)
    rng = np.random.default_rng(3002)
    values, topk = _ik30_moe_fixture(tokens, c)
    partials = io.upload(values)
    weights = io.upload(_bf16_bits(rng.standard_normal((c, 4), dtype=np.float32)))
    residual = io.upload(rng.standard_normal((tokens, c), dtype=np.float32))
    state = rng.standard_normal((2 * b, 3, c), dtype=np.float32)
    window = np.full((2 * b, stride, c), -999, np.float32)
    res_out = np.full((tokens, c), -999, np.float32)
    xb_out = np.full((tokens, c), 0xbeef, np.uint16)
    meta = (io.upload(slots), io.upload(np.array([0, *np.cumsum(lens)], np.int32)), b, c, stride)

    for apply in (0, 1):
        w = topk if apply else None
        reduced = _ik30_reduced(io, values, w, compare_legacy)
        w_d = None if w is None else io.upload(w)
        for record in (0, 1):
            for mode in (1, 2, 3):
                initial = (state, window, res_out, xb_out)
                expected = tuple(io.upload(a) for a in initial)
                actual = tuple(io.upload(a) for a in initial)
                res = residual if mode != 1 else None
                io.launch("static_sconv4_epilogue_cuda", (b, cdiv(c, 256), 1), reduced, weights,
                          *expected[:2], res, *expected[2:], *meta, record, mode)
                io.launch("static_sconv4_moe_epilogue_w16_cuda", (b, cdiv(c, 16), 1), partials,
                          w_d, weights, *actual[:2], res, *actual[2:], *meta, record, apply, mode)
                for got, want in zip(actual, expected):
                    got, want = io.download(got), io.download(want)
                    storage = np.uint32 if got.dtype == np.float32 else np.uint16
                    np.testing.assert_array_equal(got.view(storage), want.view(storage),
                                                  err_msg=f"{case=} {apply=} {record=} {mode=}")


def check_ik30_invalid(io: Any) -> None:
    out = io.upload(np.full(8, 0xbeef, np.uint16))
    for m, n, k in ((0, 1, 1), (17, 1, 1), (1, 0, 1), (1, 1, 0)):
        io.launch("router_gemm_bf16_cuda", (1, 1, 1), None, None, out, m, n, k)
    for tokens, hidden in ((0, 8), (1, 0), (1, -1)):
        io.launch("moe_reduce_top8_vec8_bf16_cuda", (1, 1, 1), None, None, out, tokens, hidden, 1)
    for mode in (0, 4):
        io.launch("static_sconv4_moe_epilogue_w16_cuda", (1, 1, 1), *([None] * 7), out,
                  None, None, 1, 8, 4, 1, 1, mode)
    np.testing.assert_array_equal(io.download(out), 0xbeef)


IK30_CHECKS = ((ROUTER_IK30, check_ik30_router), (REDUCE_IK30, check_ik30_reduce), (FIR_IK30, check_ik30_fir))
DEFAULT_CASES.extend(group for group, _ in IK30_CHECKS)


ATTENTION_IK34 = {
    "group": "ik34_attention",
    "kernels": ["attn_residual_fast_v3_cuda", "attn_residual_rmsnorm_bf16_v3_cuda"],
    "cases": [
        dict(m=1, h=2304, nb=nb, nq=nq, normalize=norm, offset=0)
        for nb in range(8) for nq in (1, 2, 3) for norm in (0, 1)
    ] + [
        dict(m=3, h=2304, nb=7, nq=3, normalize=1, offset=0, bf16_offset=1),
        dict(m=2, h=2304, nb=7, nq=4, normalize=1, offset=0),
        dict(m=2, h=2304, nb=7, nq=3, normalize=1, offset=1, bf16_offset=1),
        dict(m=2, h=2304, nb=8, nq=3, normalize=0, offset=0),
        dict(m=2, h=37, nb=7, nq=2, normalize=1, offset=0),
        dict(m=1024, h=2304, nb=7, nq=3, normalize=1, offset=0, gpu_only=True),
    ],
}

FIR_IK34 = {
    "group": "ik34_moe_fir",
    "kernels": ["static_sconv4_moe_epilogue_vec8_cuda", "static_sconv4_moe_epilogue_tiled_cuda",
                "sconv4_advance_state_moe_cuda"],
    "cases": [
        dict(lens=[length] + [1] * ((length - 1) % 8), c=16, tiled=False)
        for length in range(1, 17)
    ] + [
        dict(lens=[1, 0, 4, 2, 7], c=17, inactive=[2], tiled=False),
        dict(lens=[3, 4], c=32, src_offset=1, tiled=False, stride=2),
        dict(lens=[3, 4], c=32, out_offset=1, tiled=False, stride=5),
        dict(lens=[1, 0, 2, 3, 31, 32, 33, 65], c=16, inactive=[4], tiled=True),
        dict(lens=[33, 1, 2, 7], c=17, inactive=[3], src_offset=1, out_offset=1, tiled=True),
        dict(lens=[64, 129, 257], c=16, tiled=True),
        dict(lens=[1024], c=16, tiled=True),
        dict(lens=[8] * 16, c=2304, tiled=False, gpu_only=True),
        dict(lens=[1024], c=2304, tiled=True, gpu_only=True),
    ],
}


def check_ik34_fir(io: Any, case: dict) -> None:
    lens, c, tiled = (case[key] for key in ("lens", "c", "tiled"))
    b, tokens = len(lens), sum(lens)
    stride = case.get("stride", 3 + max(lens))
    src_offset, out_offset = case.get("src_offset", 0), case.get("out_offset", 0)
    rng = np.random.default_rng(3401)
    slots = np.arange(b - 1, -1, -1, dtype=np.int32)
    slots[case.get("inactive", [])] = -1
    values, topk = _ik30_moe_fixture(tokens, c)
    partials = _upload_offset(io, values, src_offset)
    weights = io.upload(_bf16_bits(rng.standard_normal((c, 4), dtype=np.float32)))
    residual = io.upload(rng.standard_normal((tokens, c), dtype=np.float32))
    state = rng.standard_normal((b, 3, c), dtype=np.float32)
    window = np.full((b, stride, c), -999, np.float32) if not tiled else None
    res_initial = np.full(tokens * c + 8, -999, np.float32)
    bf_initial = np.full(tokens * c + 8, 0xbeef, np.uint16)
    meta = (io.upload(slots), io.upload(np.array([0, *np.cumsum(lens)], np.int32)), b, c)
    seq_grid = (b + 1, cdiv(c, 16), 1)
    ref_grid = (b, cdiv(c, 256), 1)
    tile_grid = (sum(cdiv(length, 32) for length in lens) + 1, seq_grid[1], 1)
    token_grid = (tokens, ref_grid[1], 1)

    def upload_outputs(offset: int) -> tuple[Any, Any]:
        out = io.upload(np.concatenate([np.zeros(offset, np.float32), res_initial]))[offset:]
        return out, _upload_offset(io, bf_initial, offset)

    def equal(actual: Any, expected: Any) -> None:
        got, want = io.download(actual), io.download(expected)
        dtype = np.uint32 if got.dtype == np.float32 else np.uint16
        np.testing.assert_array_equal(got.view(dtype), want.view(dtype), err_msg=str(case))

    for apply in (0, 1):
        routing = io.upload(topk) if apply else None
        reduced = io.upload(np.full((tokens, c), 0xbeef, np.uint16))
        io.launch("moe_reduce_top8_vec8_bf16_cuda", (tokens, cdiv(c, 1024), 1),
                  partials, routing, reduced, tokens, c, apply)
        for mode in range(0 if tiled else 1, 4):
            res = residual if mode >= 2 else None
            if tiled:
                want, got = upload_outputs(0), upload_outputs(out_offset)
                control, actual = io.upload(state), io.upload(state)
                io.launch("static_sconv4_moe_epilogue_tiled_cuda", tile_grid,
                          partials, routing, weights, actual, None, res, *got, *meta, 0, 0, apply, mode)
                np.testing.assert_array_equal(io.download(actual).view(np.uint32), state.view(np.uint32))
                if mode == 0:
                    io.launch("static_sconv4_par_cuda", token_grid, reduced, weights,
                              control, want[1], *meta)
                else:
                    io.launch("static_sconv4_epilogue_par_cuda", token_grid, reduced, weights,
                              control, res, *want, *meta, mode)
                io.launch("sconv4_advance_state_cuda", ref_grid, reduced, control, *meta)
                io.launch("sconv4_advance_state_moe_cuda", seq_grid, partials, routing, actual,
                          *meta, apply)
                equal(actual, control)
                for a, e in zip(got, want):
                    equal(a, e)
                continue

            for record in (0, 1):
                want, got, legacy = upload_outputs(0), upload_outputs(out_offset), upload_outputs(0)
                control, actual, w16 = (io.upload(state) for _ in range(3))
                win_expected, win_actual, win_w16 = (io.upload(window) for _ in range(3))
                io.launch("static_sconv4_epilogue_cuda", ref_grid, reduced, weights, control,
                          win_expected, res, *want, *meta, stride, record, mode)
                io.launch("static_sconv4_moe_epilogue_w16_cuda", seq_grid, partials, routing,
                          weights, w16, win_w16, res, *legacy, *meta, stride, record, apply, mode)
                io.launch("static_sconv4_moe_epilogue_vec8_cuda", seq_grid, partials, routing,
                          weights, actual, win_actual, res, *got, *meta, stride, record, apply, mode)
                for a, e, w in zip((actual, win_actual, *got), (control, win_expected, *want),
                                   (w16, win_w16, *legacy)):
                    equal(a, e)
                    equal(a, w)


FIR_CANCELLATION_CASES = (
    ("first pair", (1 + 2**-23, -1.5, 0), (1.5, 1, 0, 0), 0, 0x33ac),
    ("third tap", (-1.5, 0, 1 + 2**-23), (1, 0, 1.5, 0), 0, 0x33ac),
    # xt*w3 overflows if rounded before cancellation with pair012.
    ("fourth tap", (-np.finfo(np.float32).max, 0, 0), (1, 0, 0, 2**28), 2**100, 0x72f3),
    # conv rounds a tie before adding xt and multiplying by the scale.
    ("conv plus xt", (3 * 2**-25, 0, 0), (1, 0, 0, -1), 1, 0x3365),
)


def check_ik34_fir_cancellation(io: Any, *, compare_legacy: bool) -> None:
    """Make the rounding at each FIR accumulation step visible after BF16 conversion."""
    c = 16
    meta = (io.upload(np.array([0], np.int32)), io.upload(np.array([0, 1], np.int32)), 1, c)
    def widen(bits: np.ndarray) -> np.ndarray:
        return (bits.astype(np.uint32) << 16).view(np.float32)

    for stage, history, taps, xt, expected in FIR_CANCELLATION_CASES:
        state = np.broadcast_to(np.array(history, np.float32)[:, None], (3, c))
        weights = np.broadcast_to(np.array(taps, np.float32), (c, 4))
        x_bits = _bf16_bits(np.full((1, c), xt, np.float32))
        partials = np.zeros((1, 8, c), np.uint16)
        partials[:, 0] = x_bits
        partial_d, x_d, w_d = map(io.upload, (partials, x_bits, _bf16_bits(weights)))
        y = widen(np.full((1, c), expected, np.uint16))
        residual = np.nextafter(-y, np.float32(0))
        for mode in (1, 2, 3):
            res_d = io.upload(residual) if mode >= 2 else None
            want = y if mode == 1 else residual + y
            want_bf = _bf16_bits(want) if mode == 3 else np.full((1, c), 0xbeef, np.uint16)
            if mode == 3:
                want = widen(want_bf)

            def check(name: str, inputs: tuple, window: tuple, flags: tuple) -> None:
                out = io.upload(np.full((1, c), -999, np.float32))
                bfout = io.upload(np.full((1, c), 0xbeef, np.uint16))
                io.launch(name, (1, 1, 1), *inputs, w_d, io.upload(state), *window,
                          res_d, out, bfout, *meta, *flags, mode)
                label = f"{name}, {stage}, mode={mode}"
                np.testing.assert_array_equal(io.download(out).view(np.uint32), want.view(np.uint32),
                                              err_msg=label)
                np.testing.assert_array_equal(io.download(bfout), want_bf, err_msg=label)

            for name in FIR_IK34["kernels"][:2]:
                check(name, (partial_d, None), (None,), (0, 0, 0))
            if compare_legacy:
                check("static_sconv4_epilogue_cuda", (x_d,), (None,), (0, 0))
                check("static_sconv4_epilogue_par_cuda", (x_d,), (), ())


IK34_CHECKS = (
    (ATTENTION_IK34, partial(check_ik21_attention, version=3)),
    (FIR_IK34, check_ik34_fir),
)
DEFAULT_CASES.extend(group for group, _ in IK34_CHECKS)


GATES_IK38 = {
    "group": "ik38_gate",
    "kernels": list(NORM_VEC4_LEGACY),
    "cases": [
        dict(h=h, dyadic=dyadic)
        for h in (1536, 2304, 3072) for dyadic in (False, True)
    ] + [
        dict(h=2304, h_stride=0),
        dict(h=2304, w_stride=0),
        dict(h=2304, h_stride=0, w_stride=0),
        dict(h=2308, offset=0, h_stride=0, w_stride=0),
        dict(h=2300, offset="hidden"),
        dict(h=2303),
        dict(h=4096),
        dict(h=2304, h_stride=3),
        dict(h=2304, w_stride=2305),
        *(dict(h=2304, offset=buf) for buf in ("hidden", "message", "fg", "weight", "out")),
    ],
}
DEFAULT_CASES.append(GATES_IK38)


def check_ik38_gates(io: Any, case: dict) -> None:
    rng = np.random.default_rng(3801)
    m, branches, h = 2, 2, case["h"]
    hs, ws = case.get("h_stride", 4), case.get("w_stride", h + (-h % 4))
    dyadic, offset = case.get("dyadic", False), case.get("offset")
    eps = 0.0 if dyadic else EPS
    hidden = rng.uniform(-2, 2, ((branches - 1) * hs + m, h)).astype(np.float32)
    message = rng.uniform(-2, 2, (branches, m, h)).astype(np.float32)
    fg = rng.uniform(-0.75, 0.75, (branches, m, 2 * h)).astype(np.float32)
    weight = _bf16_bits(rng.uniform(0.25, 2, (branches - 1) * ws + h))
    if dyadic:
        hidden[:] = np.copysign(1, hidden)
        message[:] = np.copysign(2, message)
        fg.fill(0)
    h_rows = hidden[np.arange(branches)[:, None] * hs + np.arange(m)]
    if not dyadic:
        # Equal signs avoid cancellation in the FP64 comparison.
        message[:] = np.copysign(np.abs(message), h_rows * fg[..., h:])

    def upload(key, values):
        pad = int(offset == key)
        buf = io.upload(np.pad(values.ravel(), (pad, 0)))[pad:]
        alignment = 16 if values.dtype == np.float32 else 8
        assert io.address(buf) % alignment == pad * values.itemsize, (case, key)
        return buf

    def rms(values):
        return values / np.sqrt(np.mean(values * values, axis=-1, keepdims=True) + eps)

    def ordered(bits):
        mag = (bits & 0x7fff).astype(np.int32)
        return np.where(bits & 0x8000, -mag, mag)

    h64, m64 = h_rows.astype(np.float64), message.astype(np.float64)
    fg64 = fg.astype(np.float64)
    gate = (1 - np.tanh(fg64[..., :h])) * h64 + np.tanh(fg64[..., h:]) * m64
    w_rows = ref.bf16_to_float32(weight)[np.arange(branches)[:, None] * ws + np.arange(h)]
    concat = np.concatenate((rms(h64), rms(m64)), axis=-1)
    h_d, m_d, fg_d, w_d = (upload(key, value) for key, value in
                           (("hidden", hidden), ("message", message), ("fg", fg), ("weight", weight)))

    single, batched, fused = GATES_IK38["kernels"]
    vec4 = h <= 3072 and h % 4 == 0 and offset not in ("hidden", "message", "out")
    batched_vec4 = vec4 and hs % 4 == 0
    gate_vec4 = batched_vec4 and ws % 4 == 0 and offset not in ("fg", "weight")
    for name, inputs, dims, grid, expected, fast in (
        (single, (h_d, m_d), (m, h), (m, 1, 1), concat[0], vec4),
        (batched, (h_d, m_d), (m, h, branches, hs), (m, branches, 1), concat, batched_vec4),
        (fused, (h_d, m_d, fg_d, w_d), (m, h, branches, hs, ws), (m, branches, 1),
         rms(gate) * w_rows[:, None, :], gate_vec4),
    ):
        initial = np.full(expected.size + 4, 0xbeef, np.uint16)
        legacy = NORM_VEC4_LEGACY[name]
        got, want = (upload("out", initial) for _ in range(2))
        io.launch(name, grid, *inputs, got, *dims, eps)
        io.launch(legacy, grid, *inputs, want, *dims, eps)
        got, want = io.download(got), io.download(want)
        context = f"{name}: {case}"
        np.testing.assert_array_equal(got[-4:], initial[-4:], err_msg=context)
        got, want = got[:-4], want[:-4]
        ref_bits = _bf16_bits(expected.ravel())
        if dyadic or not fast:
            np.testing.assert_array_equal(got, want, err_msg=context)
        if dyadic:
            np.testing.assert_array_equal(got, ref_bits, err_msg=context)
        else:
            for target in (want, ref_bits):
                delta = np.max(np.abs(ordered(got) - ordered(target)))
                assert delta <= 1, f"{context}: {delta} BF16 ULP"


def check_ik38_invalid(io: Any) -> None:
    out = np.full(8, 0xbeef, np.uint16)
    buf = io.upload(out)
    single, batched, fused = GATES_IK38["kernels"]
    for m, h, branches, hs, ws in (
        (0, 4, 1, 0, 0),
        (1, 0, 1, 0, 0),
        (1, 4, 0, 0, 0),
        (1, 4, 1, -1, 0),
        (1, 4, 1, 0, -1),
    ):
        grid = (1, 1, 1)
        if m == 0 or h == 0:
            io.launch(single, grid, None, None, buf, m, h, EPS)
        if ws >= 0:
            io.launch(batched, grid, None, None, buf, m, h, branches, hs, EPS)
        io.launch(fused, grid, None, None, None, None, buf, m, h, branches, hs, ws, EPS)
    np.testing.assert_array_equal(io.download(buf), out)


FIR_IK43 = {
    "group": "ik43_strided_fir",
    "kernels": list(FIR_IK43_LEGACY),
    "cases": [
        dict(c=2304, lengths=[0, 1, 2, 3, 4, 8, 64, 2], window=67),
        dict(c=1024, lengths=[64], window=8, kv_stride=2048),
        dict(c=2308, lengths=[1, 3, 8, 2], window=5),
        dict(c=19, lengths=[0, 1, 2, 4, 2], window=3, kv_stride=41),
        dict(c=1024, lengths=[3, 8, 2], window=2, offset=1, kv_stride=2048),
        dict(c=16, lengths=[0], window=4, kv_stride=32),
        dict(c=16, lengths=[4, 2], window=7, kv_stride=33),
        dict(c=16, lengths=[4, 2], window=7, kv_stride=17),
    ],
}
DEFAULT_CASES.append(FIR_IK43)


def check_ik43_fir(io: Any, case: dict) -> None:
    rng = np.random.default_rng(4300)
    c, lengths, window_stride = (case[key] for key in ("c", "lengths", "window"))
    offset = case.get("offset", 0)
    stride = case.get("kv_stride", c)
    starts = np.array([0, *np.cumsum(lengths)], np.int32)
    b, m = len(lengths), int(starts[-1])
    slots = np.arange(b - 1, -1, -1, dtype=np.int32)
    if b > 1:
        slots[-1] = -1
    meta = (io.upload(slots), io.upload(starts), b, c)

    def sample(shape: tuple) -> np.ndarray:
        return rng.integers(-16384, 16385, shape).astype(np.float32) / 8192

    def padded(values: np.ndarray, fill: int | float) -> tuple[Any, Any]:
        raw = np.full(values.size + offset + 16, fill, values.dtype)
        raw[offset:offset + values.size] = values.ravel()
        data = io.upload(raw)
        return data, data[offset:offset + values.size]

    def same(actual: tuple, expected: tuple, context: str) -> None:
        for got, want in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(io.download(got[0]).view(np.uint8),
                                          io.download(want[0]).view(np.uint8), err_msg=context)

    x = [_bf16_bits(sample((m, c))) for _ in range(2)]
    inputs = [padded(v, 0xbeef)[1] for v in x]
    if stride >= 2 * c:
        packed = np.full((m, stride), 0x7fc0, np.uint16)
        packed[:, :c], packed[:, c:2 * c] = x
        packed_d = padded(packed, 0xbeef)[1]
        strided = (packed_d, packed_d[c:])
    elif stride > c:
        strided = [padded(np.pad(v, ((0, 0), (0, stride - c)),
                                 constant_values=0x7fc0), 0xbeef)[1] for v in x]
    else:
        strided = inputs
    weights = [padded(_bf16_bits(sample((c, 4))), 0xbeef)[1] for _ in range(2)]
    init = [sample((b, 3, c)) for _ in range(2)]
    residual = padded(sample((m, c)), -99)[1]

    def buffers(slot_state: np.ndarray) -> tuple:
        return (padded(slot_state, -88),
                padded(np.full((b, window_stride, c), -7, np.float32), -77),
                padded(np.full((m, c), -6, np.float32), -66),
                padded(np.full((m, c), 0xbeef, np.uint16), 0xdead))

    attn, kv, kv_par, advance, attn_par = FIR_IK43["kernels"]
    for mode in (1, 2, 3):
        for record in (0, 1):
            want, got = buffers(init[0]), buffers(init[0])
            for name, width, fixture in ((FIR_IK43_LEGACY[attn], 256, want), (attn, 16, got)):
                st, win, out, bfout = (v[1] for v in fixture)
                io.launch(name, (b, cdiv(c, width), 1), inputs[0], weights[0], st,
                          win if record else None, residual if mode >= 2 else None, out,
                          bfout if mode == 3 else None, *meta, window_stride, record, mode)
            same(got, want, f"attention sequence mode={mode}, record={record}")

        want, got = buffers(init[0]), buffers(init[0])
        for name, width, fixture in ((FIR_IK43_LEGACY[attn_par], 256, want), (attn_par, 1024, got)):
            st, _, out, bfout = (v[1] for v in fixture)
            io.launch(name, (m + 1, cdiv(c, width), 1), inputs[0], weights[0], st,
                      residual if mode >= 2 else None, out, bfout if mode == 3 else None, *meta, mode)
        same(got, want, f"attention prefill mode={mode}")

    def kv_args(fixtures: list, record: int | None = None) -> tuple:
        states, windows, _, outputs = zip(*[[v[1] for v in entry] for entry in fixtures])
        if record is None:
            return (*weights, *states, *outputs, *meta)
        return (*weights, *states, *(windows if record else (None, None)), *outputs,
                *meta, window_stride, record)

    for record in (0, 1):
        want, got = [[buffers(st) for st in init] for _ in range(2)]
        io.launch(FIR_IK43_LEGACY[kv], (b, 2 * cdiv(c, 64), 1), *inputs, *kv_args(want, record))
        io.launch(kv, (b, 2 * cdiv(c, 16), 1), *strided, *kv_args(got, record), stride)
        for actual, expected in zip(got, want, strict=True):
            same(actual, expected, f"KV sequence record={record}")

    want, got = [[buffers(st) for st in init] for _ in range(2)]
    io.launch(FIR_IK43_LEGACY[kv_par], (m + 1, 2 * cdiv(c, 256), 1), *inputs, *kv_args(want))
    io.launch(kv_par, (m + 1, 2 * cdiv(c, 1024), 1), *strided, *kv_args(got), stride)
    for actual, expected in zip(got, want, strict=True):
        same(actual, expected, "KV prefill, state stays constant")
    for name, xs, fixtures, args in ((FIR_IK43_LEGACY[advance], inputs, want, ()),
                                     (advance, strided, got, (stride,))):
        io.launch(name, (b, 2 * cdiv(c, 64), 1), xs[0], fixtures[0][0][1],
                  xs[1], fixtures[1][0][1], *meta, *args)
    for actual, expected in zip(got, want, strict=True):
        same(actual, expected, "KV prefill after state advance")

    if c == 16 and m:
        grid = (1, 2, 1)
        io.launch(kv, grid, *([None] * 12), 1, c, 7, 1, c - 1)
        io.launch(kv_par, grid, *([None] * 10), 1, c, c - 1)
        io.launch(advance, grid, *([None] * 6), 1, c, c - 1)


def check_ik43_cancellation(io: Any, *, compare_legacy: bool) -> None:
    c = 16
    grid = (1, 1, 1)
    meta = (io.upload(np.array([0], np.int32)), io.upload(np.array([0, 1], np.int32)), 1, c)
    attn, kv, kv_par, _, attn_par = FIR_IK43["kernels"]
    for stage, history, taps, xt, expected in FIR_CANCELLATION_CASES:
        st = np.broadcast_to(np.array(history, np.float32)[:, None], (3, c))
        x = io.upload(_bf16_bits(np.full(c, xt, np.float32)))
        w = io.upload(_bf16_bits(np.broadcast_to(np.array(taps, np.float32), (c, 4))))
        y_bits = np.full(c, expected, np.uint16)
        y = ref.bf16_to_float32(y_bits)
        residual = np.nextafter(-y, np.float32(0))
        for mode in (1, 2, 3):
            r = io.upload(residual) if mode >= 2 else None
            want = y if mode == 1 else residual + y
            want_bf = _bf16_bits(want) if mode == 3 else np.full(c, 0xbeef, np.uint16)
            if mode == 3:
                want = ref.bf16_to_float32(want_bf)
            for name, sequential in ((attn, True), (attn_par, False)):
                names = (name, FIR_IK43_LEGACY[name]) if compare_legacy else (name,)
                for symbol in names:
                    out = io.upload(np.full(c, -999, np.float32))
                    bfout = io.upload(np.full(c, 0xbeef, np.uint16))
                    io.launch(symbol, grid, x, w, io.upload(st), *((None,) if sequential else ()),
                              r, out, bfout, *meta, *((0, 0) if sequential else ()), mode)
                    np.testing.assert_array_equal(io.download(out).view(np.uint32), want.view(np.uint32),
                                                  err_msg=f"{symbol}, {stage}, mode={mode}")
                    np.testing.assert_array_equal(io.download(bfout), want_bf)
        for name, sequential in ((kv, True), (kv_par, False)):
            names = (name, FIR_IK43_LEGACY[name]) if compare_legacy else (name,)
            for symbol in names:
                out = io.upload(np.full(c, 0xbeef, np.uint16))
                io.launch(symbol, grid, x, None, w, None, io.upload(st), None,
                          *((None, None) if sequential else ()), out, None, *meta,
                          *((0, 0) if sequential else ()), *((c,) if symbol == name else ()))
                np.testing.assert_array_equal(io.download(out), y_bits, err_msg=f"{symbol}, {stage}")


def check_ik43_large_offsets(io: Any) -> None:
    import mmap

    c, m, stride, window_stride = 16, 4, 1 << 30, 7
    slot = (1 << 31) // (3 * c) + 1
    state_at = slot * 3 * c
    window_at = slot * window_stride * c
    x = _bf16_bits(np.arange(2 * m * c, dtype=np.float32).reshape(m, 2, c) / 32)
    w = io.upload(_bf16_bits(np.full((c, 4), 0.5, np.float32)))

    with (mmap.mmap(-1, 2 * ((m - 1) * stride + 2 * c)) as x_map,
          mmap.mmap(-1, 4 * (state_at + 3 * c)) as state_map,
          mmap.mmap(-1, 4 * (window_at + window_stride * c)) as window_map):
        packed = np.ndarray((m, 2, c), np.uint16, buffer=x_map, strides=(2 * stride, 2 * c, 2))
        packed[:] = x
        raw = np.ndarray(((m - 1) * stride + 2 * c,), np.uint16, buffer=x_map)
        state = np.ndarray((state_at + 3 * c,), np.float32, buffer=state_map)
        window = np.ndarray((window_at + window_stride * c,), np.float32, buffer=window_map)
        state[state_at:] = 1
        init = np.ones(3 * c, np.float32)
        meta = (io.upload(np.array([slot], np.int32)), io.upload(np.array([0, m], np.int32)), 1, c)
        small_meta = (io.upload(np.array([0], np.int32)), *meta[1:])
        attn, kv, kv_par, advance, _ = FIR_IK43["kernels"]
        want, got = [io.upload(np.full((2, m, c), 0xbeef, np.uint16)) for _ in range(2)]
        small_state = io.upload(init)
        v = io.upload(x[:, 1, :])
        scratch_state = io.upload(init)
        io.launch(FIR_IK43_LEGACY[kv_par], (m, 2, 1), v, v, w, w, small_state,
                  scratch_state, want[0], want[1], *small_meta)
        io.launch(kv_par, (m, 2, 1), raw[c:], raw[c:], w, w, state, state,
                  got[0], got[1], *meta, stride)
        np.testing.assert_array_equal(got, want)
        io.launch(advance, (1, 1, 1), raw[c:], state, None, None, *meta, stride)
        np.testing.assert_array_equal(state[state_at:], ref.bf16_to_float32(x[1:, 1]).ravel())

        state[state_at:] = init
        win_ref = io.upload(np.zeros(window_stride * c, np.float32))
        io.launch(FIR_IK43_LEGACY[kv], (1, 1, 1), v, None, w, None, small_state, None,
                  win_ref, None, want[0], None, *small_meta, window_stride, 1)
        io.launch(kv, (1, 1, 1), raw[c:], None, w, None, state, None, window, None,
                  got[0], None, *meta, window_stride, 1, stride)
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(state[state_at:], small_state)
        np.testing.assert_array_equal(window[window_at:], win_ref)

        # Reuse the third sparse input row as a late token in a dense C-wide sequence.
        late_row = 2 * stride
        late_token = late_row // c
        late_meta = (small_meta[0], io.upload(np.array([late_token, late_token + 1], np.int32)), 1, c)
        one_meta = (small_meta[0], io.upload(np.array([0, 1], np.int32)), 1, c)
        with mmap.mmap(-1, 4 * (late_row + c)) as out_map:
            out = np.ndarray((late_row + c,), np.float32, buffer=out_map)
            expected = io.upload(np.zeros(c, np.float32))
            io.launch(FIR_IK43_LEGACY[attn], (1, 1, 1), io.upload(x[2, 0]), w, io.upload(init),
                      None, None, expected, None, *one_meta, 0, 0, 1)
            io.launch(attn, (1, 1, 1), raw, w, io.upload(init), None, None, out, None,
                      *late_meta, 0, 0, 1)
            np.testing.assert_array_equal(out[late_row:], expected)


def run_ik43_host() -> None:
    import runpy
    import subprocess

    host = runpy.run_path(str(ROOT / "tests" / "test_inkling_ops_cuda_pack.py"))
    names = {*FIR_IK43_LEGACY, *FIR_IK43_LEGACY.values()}
    parallel = {"static_sconv4_epilogue_vec8_cuda", "static_kv_sconv4_strided_vec8_cuda"}
    types = {"*fp32": "float*", "*bf16": "__nv_bfloat16*", "*i32": "int32_t*", "i32": "int32_t"}
    cpp = [f'#include "{OPS_SOURCE_FILE}"']
    for name, _, args, warps, *_ in KERNEL_CONFIGS:
        if name not in names:
            continue
        params = ", ".join(f"{types[t]} {arg}" for arg, t in args)
        passed = ", ".join(arg for arg, _ in args)
        mode = "parallel" if name in parallel else "serial"
        cpp.append(f'extern "C" void sim_{name}(int gx, int gy, int gz, {params}) {{'
                   f'  sim_state().run_{mode}(dim3(gx, gy, gz), [=]() {{ {name}({passed}); }}, {32 * warps});'
                   f'}}')
    with tempfile.TemporaryDirectory(prefix="ik43-ubsan-") as tmp:
        root = Path(tmp)
        # Only the two one-warp sequence kernels need parallel host simulation.
        (root / "cuda_runtime.h").write_text(
            host["MOCK_CUDA_RUNTIME_H"].replace("MAX_THREADS = 256", "MAX_THREADS = 32"))
        (root / "cuda_bf16.h").write_text(host["MOCK_CUDA_BF16_H"])
        (root / "sim.cpp").write_text("\n".join(cpp))
        lib = root / "sim.so"
        subprocess.run(["g++", "-std=c++17", "-O2", "-fPIC", "-shared", "-pthread",
                        "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
                        "-fsanitize=undefined", "-fno-sanitize-recover=undefined", f"-I{root}",
                        str(root / "sim.cpp"), "-o", str(lib)], check=True)
        io = host["HostParity"](ctypes.CDLL(str(lib)))
        for case in FIR_IK43["cases"]:
            check_ik43_fir(io, case)
            print(json.dumps({"group": FIR_IK43["group"], **case, "host_ubsan": "passed"}), flush=True)
        check_ik43_cancellation(io, compare_legacy=False)
        print(json.dumps({"group": FIR_IK43["group"], "cancellation_ubsan": "passed"}), flush=True)
        check_ik43_large_offsets(io)
        print(json.dumps({"group": FIR_IK43["group"], "large_offsets_ubsan": "passed"}))


ATTENTION_IK47 = {
    "group": "ik47_attention",
    "kernels": ["attn_residual_fast_vec4_cuda", "attn_residual_rmsnorm_vec4_cuda"],
    "cases": [
        dict(m=m, h=h, nb=nb, nq=nq, normalize=normalize, pad=pad)
        for m, h, pad in ((2, 2304, 0), (2, 2308, 1))
        for nb in range(8) for nq in range(1, 5) for normalize in (0, 1)
    ] + [
        dict(m=2, h=2304, nb=7, nq=4, normalize=1, pad=0, bf16_pad=1),
        dict(m=2, h=2304, nb=7, nq=3, normalize=0, pad=1),
        dict(m=2, h=2304, nb=15, nq=4, normalize=1, pad=0),
        dict(m=1024, h=2304, nb=7, nq=3, normalize=1, pad=0),
    ],
}

FIR_IK47 = {
    "group": "ik47_moe_fir",
    "kernels": ["static_sconv4_moe_epilogue_par8_cuda", "sconv4_advance_state_moe_vec8_cuda"],
    "cases": [
        dict(lens=[0, 1, 2, 3, 4, 9, 64, 2], c=2304, pad=0),
        dict(lens=[0, 1, 2, 3, 4, 9, 64, 2], c=19, pad=1),
        dict(lens=[3, 0, 7, 1, 3, 4], c=72, pad=0, inactive=[2]),
        dict(lens=[9, 0, 1], c=64, pad=1, start=2),
    ],
}


def check_ik47_attention(io: Any, case: dict) -> None:
    """Compare both new entries with the v3 reduction and output trees bit for bit."""
    m, h, nb, nq, normalize, pad = (case[k] for k in ("m", "h", "nb", "nq", "normalize", "pad"))
    bf16_pad = case.get("bf16_pad", pad)
    rng = np.random.default_rng(4701)

    def upload(a: np.ndarray, offset: int) -> Any:
        return io.upload(np.pad(a.ravel(), (offset, 0)))[offset:]

    states = rng.standard_normal((nb + 1, m, h), dtype=np.float32)
    queries = rng.standard_normal((nq, h), dtype=np.float32)
    gamma = _bf16_bits(rng.uniform(.2, 2, (nq, h)).astype(np.float32))
    inputs = (upload(states[:nb], pad) if nb else None, upload(states[-1], pad), upload(queries, pad))
    args = (m, h, nb, nq, normalize)
    grid = (m, 1, 1)
    for fused, (name, legacy) in enumerate(zip(ATTENTION_IK47["kernels"], ATTENTION_IK34["kernels"])):
        sentinel = np.full(nq * m * h + 8, 0x7fc0 if fused else np.nan, np.uint16 if fused else np.float32)
        dtype = np.uint16 if fused else np.uint32
        offset = bf16_pad if fused else pad
        got, want = (upload(sentinel, offset) for _ in range(2))
        buffers = (*inputs, upload(gamma, bf16_pad)) if fused else inputs
        tail = (*args, EPS) if fused else args
        io.launch(legacy, grid, *buffers, want, *tail)
        io.launch(name, grid, *buffers, got, *tail)
        np.testing.assert_array_equal(io.download(got).view(dtype), io.download(want).view(dtype),
                                      err_msg=f"{name}, {case}")


def check_ik47_fir(io: Any, case: dict) -> None:
    lens, c, pad = (case[k] for k in ("lens", "c", "pad"))
    starts = np.cumsum([case.get("start", 0), *lens], dtype=np.int32)
    b, m = len(lens), int(starts[-1])
    rng = np.random.default_rng(4702)
    slots = np.arange(b - 1, -1, -1, dtype=np.int32)
    slots[case.get("inactive", [])] = -1
    partials, topk = _ik30_moe_fixture(m, c)
    src = _upload_offset(io, partials, pad)
    weights = io.upload(_bf16_bits(rng.standard_normal((c, 4), dtype=np.float32)))
    residual = io.upload(rng.standard_normal((m, c), dtype=np.float32))
    state = rng.standard_normal((b, 3, c), dtype=np.float32)
    meta = (io.upload(slots), io.upload(starts), b, c)
    init = (np.full(m * c + 8, -999, np.float32), np.full(m * c + 8, 0xbeef, np.uint16))
    fused, advance = FIR_IK47["kernels"]
    tile_grid = (cdiv(m, 8), cdiv(c, 64), 1)
    seq_grid = (b, cdiv(c, 64), 1)

    for apply in (0, 1):
        routing = io.upload(topk) if apply else None
        reduced = io.upload(np.full((m, c), 0xbeef, np.uint16))
        io.launch("moe_reduce_top8_vec8_bf16_cuda", (m, cdiv(c, 1024), 1), src, routing, reduced, m, c, apply)
        want_state, got_state = io.upload(state), io.upload(state)
        for mode in (1, 2, 3):
            want = tuple(io.upload(a) for a in init)
            got = tuple(io.upload(a) for a in init)
            res = residual if mode >= 2 else None
            io.launch("static_sconv4_epilogue_par_vec4_cuda", (m, cdiv(c, 1024), 1),
                      reduced, weights, want_state, res, *want, *meta, mode)
            io.launch(fused, tile_grid, src, routing, weights, got_state, res, *got, *meta, apply, mode)
            for a, e, dtype in zip(got, want, (np.uint32, np.uint16)):
                np.testing.assert_array_equal(io.download(a).view(dtype), io.download(e).view(dtype),
                                              err_msg=f"{fused}, {case}, apply={apply}, mode={mode}")
            np.testing.assert_array_equal(io.download(got_state).view(np.uint32), state.view(np.uint32))
        io.launch("sconv4_advance_state_cuda", (b, cdiv(c, 256), 1), reduced, want_state, *meta)
        io.launch(advance, seq_grid, src, routing, got_state, *meta, apply)
        np.testing.assert_array_equal(io.download(got_state).view(np.uint32), io.download(want_state).view(np.uint32),
                                      err_msg=f"{advance}, {case}, apply={apply}")


IK47_CHECKS = ((ATTENTION_IK47, check_ik47_attention), (FIR_IK47, check_ik47_fir))
DEFAULT_CASES.extend(group for group, _ in IK47_CHECKS)
DEFAULT_CASES.append({
    "group": "loop_cd_logits",
    "kernels": [LOOP_CD_STATS, LOOP_CD_APPLY],
    "cases": [*LOOP_CD_CASES, {"case": "invalid_dimensions"}],
})


def _load_ik30_moe_reference(driver: Driver, build_dir: Path) -> LoadedKernel:
    from tools import inkling_moe_cuda

    nvcc = os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc is required to compile the legacy MoE reducer")
    cubin = build_dir / "ik30_reference_inkling_moe.cubin"
    inkling_moe_cuda.compile_cubin(nvcc, inkling_moe_cuda.SOURCE_DIR / "inkling_moe.cu", cubin)
    mod = driver.load_module(cubin.read_bytes(), cubin.name)
    return driver.get_function(mod, "moe_reduce_top8_bf16_cuda", 4, 0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--host-ik43", action="store_true")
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

        io = GpuParity(torch, device, driver, fns)
        for group, check in IK7_CHECKS:
            for case in group["cases"]:
                check(io, case)
                rec = {"group": group["group"], **case, "parity": "passed"}
                results.append(rec)
                print(json.dumps(rec))
        from tools.test_inkling_moe_cuda import _graph_time_us

        check_ik26_markov_invalid(io)
        check_ik26_markov_cancellation(io)
        timed_checks = ((ARGMAX_IK17, partial(check_greedy_argmax, compare_topk=True)),
                        (GATE_IK17, check_gate_up_apply), *IK21_CHECKS, *IK26_CHECKS)
        for group, check in timed_checks:
            for case in group["cases"]:
                for name, launch in check(io, case).items():
                    for _ in range(args.warmup):
                        launch()
                    us = _graph_time_us(lambda _: launch(), max(1, args.iters))
                    rec = {"kernel": name, **case, "parity": "passed", "cuda_graph_us": round(us, 2)}
                    results.append(rec)
                    print(json.dumps(rec))
        legacy_moe = _load_ik30_moe_reference(driver, build_dir)
        fns[legacy_moe.name] = legacy_moe
        check_ik30_invalid(io)
        for group, check in IK30_CHECKS:
            for case in group["cases"]:
                if group is ROUTER_IK30:
                    check(io, case)
                else:
                    check(io, case, compare_legacy=True)
                rec = {"group": group["group"], **case, "parity": "passed"}
                results.append(rec)
                print(json.dumps(rec))
        for group, check in IK34_CHECKS:
            for case in group["cases"]:
                check(io, case)
                rec = {"group": group["group"], **case, "parity": "passed"}
                results.append(rec)
                print(json.dumps(rec))
        check_ik34_fir_cancellation(io, compare_legacy=True)
        rec = {"group": FIR_IK34["group"], "case": "cancellation", "parity": "passed"}
        results.append(rec)
        print(json.dumps(rec))
        check_ik38_invalid(io)
        for case in GATES_IK38["cases"]:
            check_ik38_gates(io, case)
            rec = {"group": GATES_IK38["group"], **case, "parity": "passed"}
            results.append(rec)
            print(json.dumps(rec))
        for case in FIR_IK43["cases"]:
            check_ik43_fir(io, case)
            rec = {"group": FIR_IK43["group"], **case, "parity": "passed"}
            results.append(rec)
            print(json.dumps(rec))
        check_ik43_cancellation(io, compare_legacy=True)
        rec = {"group": FIR_IK43["group"], "case": "cancellation", "parity": "passed"}
        results.append(rec)
        print(json.dumps(rec))
        for group, check in IK47_CHECKS:
            for case in group["cases"]:
                check(io, case)
                rec = {"group": group["group"], **case, "parity": "passed"}
                results.append(rec)
                print(json.dumps(rec))
        for rec in loop_cd_parity(io):
            results.append(rec)
            print(json.dumps(rec))
        return {"device": args.device, "results": results}
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.host_ik43:
        run_ik43_host()
        return 0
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
