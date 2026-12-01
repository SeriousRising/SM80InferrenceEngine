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
INDICES_SEQ_STRIDE_K8 = 8
QKVZ_STRIDE = 16384
CONV_STATE_LEN = 7
CONV_STATE_SEQ_STRIDE = CONV_DIM * CONV_STATE_LEN
SNAPSHOT_TOKENS = 5
SNAPSHOT_TOKENS_K8 = 8
BA_STRIDE = 2 * HV
RMS_EPS = 1e-6
Q_SCALE = 1.0 / math.sqrt(K)
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3

CONV_PREPARE_BA_CASES = [
    ("conv_ba_b1_t1", [1], [1]),
    ("conv_ba_b1_t5_acc3", [5], [3]),
    ("conv_ba_b3_uneven", [1, 3, 5], [1, 4, 2]),
    ("conv_ba_b8_mixed", [1, 2, 3, 4, 5, 2, 4, 5], [1, 2, 3, 4, 5, 3, 1, 5]),
    ("conv_ba_b16_full", [5] * 16, [(i % 5) + 1 for i in range(16)]),
    ("conv_ba_b5_edges_null_empty_oob", [0, 3, 5, 2, 4], [1, 5, 2, 3, 4]),
]

CONV_PREPARE_BA_K8_CASES = [
    ("conv_ba_k8_b1_t1", [1], [1]),
    ("conv_ba_k8_b1_t5_acc3", [5], [3]),
    ("conv_ba_k8_b1_t6", [6], [1]),
    ("conv_ba_k8_b1_t7", [7], [1]),
    ("conv_ba_k8_b1_t8", [8], [1]),
    ("conv_ba_k8_b2_t6_t8", [6, 8], [1, 1]),
    ("conv_ba_k8_b2_t8_t7", [8, 7], [1, 1]),
    ("conv_ba_k8_b5_edges_null_empty_oob", [0, 6, 8, 1, 5], [1, 5, 2, 1, 4]),
]

GATED_RMS_NORM_TOKENS = [0, 1, 5, 16, 80, 256]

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

DECODE_K8_CASES = [
    ("decode_k8_b1_t1", [1]),
    ("decode_k8_b1_t5", [5]),
    ("decode_k8_b1_t6", [6]),
    ("decode_k8_b1_t7", [7]),
    ("decode_k8_b1_t8", [8]),
    ("decode_k8_b2_t6_t8", [6, 8]),
    ("decode_k8_b2_t8_t7", [8, 7]),
    ("decode_k8_b4_varlen_null", [0, 1, 5, 8]),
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
        self.lib.cuFuncGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p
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

    def local_size_bytes(self, function: ctypes.c_void_p) -> int:
        value = ctypes.c_int(-1)
        self.check(
            self.lib.cuFuncGetAttribute(
                ctypes.byref(value),
                CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                function,
            )
        )
        return int(value.value)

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
            elif kind == "u64":
                values.append(ctypes.c_uint64(int(value)))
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


def make_decode_inputs(
    seq_lens: list[int],
    device: str,
    seed: int = 2026,
    include_null: bool = False,
    indices_seq_stride: int = INDICES_SEQ_STRIDE,
):
    import torch

    gen = torch.Generator(device=device).manual_seed(seed)
    batch = len(seq_lens)
    total = sum(seq_lens)
    cu = [0]
    for length in seq_lens:
        cu.append(cu[-1] + length)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)

    slots = batch * indices_seq_stride + 1
    ssm_state_indices = torch.zeros((batch, indices_seq_stride), dtype=torch.int32, device=device)
    num_accepted = torch.ones((batch,), dtype=torch.int32, device=device)
    for i in range(batch):
        if include_null and i == batch - 1:
            ssm_state_indices[i, :] = 0
        else:
            for t in range(indices_seq_stride):
                ssm_state_indices[i, t] = 1 + i * indices_seq_stride + t
            if i % 2 == 1:
                num_accepted[i] = min(indices_seq_stride, 6 if indices_seq_stride > 5 else 2)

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


def run_triton_decode(
    data: dict[str, Any],
    bv: int = 32,
    indices_seq_stride: int = INDICES_SEQ_STRIDE,
) -> tuple[Any, Any]:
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
        stride_indices_seq=indices_seq_stride,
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


def check_manifest_abi(manifest: dict[str, Any]) -> None:
    """Validate the GDN manifest and optional batch-fused kernel without CUDA."""
    from tools.gdn_cuda import (
        BATCH_COMMIT_RESTORE_ARGUMENTS,
        CONV_PREPARE_BA_ARGUMENTS,
        CONV_PREPARE_BA_TREE_ARGUMENTS,
        GATED_RMS_NORM_ARGUMENTS,
        PLE_SHORT_CONV_TREE_ARGUMENTS,
        DELTA_REPLAY_COMMON_ARGUMENTS,
        DELTA_REPLAY_BATCH_FUSED_NORM_ARGUMENTS,
        DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL,
        DELTA_REPLAY_FUSED_NORM_ARGUMENTS,
        DELTA_REPLAY_TREE_ARGUMENTS,
        FLUSH_DELTA_REPLAY_ARGUMENTS,
        PREFILL_PREPARE_ARGUMENTS,
        RECURRENT_ARGUMENTS,
        RECURRENT_FUSED_NORM_ARGUMENTS,
        RECURRENT_TREE_ARGUMENTS,
        arguments,
    )

    if manifest.get("format") != "sm80-cuda-kernels/v1":
        raise AssertionError(f"unexpected format: {manifest.get('format')!r}")
    expected_args = {
        "gdn_prefill_prepare": arguments(PREFILL_PREPARE_ARGUMENTS),
        "gdn_prefill_warp": arguments(RECURRENT_ARGUMENTS),
        "gdn_recurrent_warp": arguments(RECURRENT_ARGUMENTS),
        "gdn_conv_prepare_ba_cuda": arguments(CONV_PREPARE_BA_ARGUMENTS),
        "gdn_conv_prepare_ba_window_cuda": arguments(CONV_PREPARE_BA_ARGUMENTS),
        "gdn_conv_prepare_ba_k8_window_cuda": arguments(CONV_PREPARE_BA_ARGUMENTS),
        "gdn_gated_rms_norm_cuda": arguments(GATED_RMS_NORM_ARGUMENTS),
        "gdn_gated_rms_norm_v2_cuda": arguments(GATED_RMS_NORM_ARGUMENTS),
        "gdn_recurrent_warp_k8": arguments(RECURRENT_ARGUMENTS),
        "gdn_conv_prepare_ba_k8_cuda": arguments(CONV_PREPARE_BA_ARGUMENTS),
        "gdn_batch_commit_restore_cuda": arguments(BATCH_COMMIT_RESTORE_ARGUMENTS),
        "gdn_recurrent_warp_k8_fused_norm": arguments(RECURRENT_FUSED_NORM_ARGUMENTS),
        "gdn_recurrent_warp_tree_k8": arguments(RECURRENT_TREE_ARGUMENTS),
        "gdn_conv_prepare_ba_tree_k8_cuda": arguments(CONV_PREPARE_BA_TREE_ARGUMENTS),
        "ple_short_conv_tree_k8_cuda": arguments(PLE_SHORT_CONV_TREE_ARGUMENTS),
        "gdn_recurrent_delta_replay_k8": arguments(DELTA_REPLAY_COMMON_ARGUMENTS),
        "gdn_recurrent_delta_replay_k8_v2": arguments(DELTA_REPLAY_COMMON_ARGUMENTS),
        "gdn_recurrent_delta_replay_k8_fused_norm": arguments(DELTA_REPLAY_FUSED_NORM_ARGUMENTS),
        "gdn_recurrent_delta_replay_tree_k8": arguments(DELTA_REPLAY_TREE_ARGUMENTS),
        "gdn_flush_delta_replay_cuda": arguments(FLUSH_DELTA_REPLAY_ARGUMENTS),
    }
    by_name = {spec["name"]: spec for spec in manifest.get("kernels", [])}
    if DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL in by_name:
        expected_args[DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL] = arguments(DELTA_REPLAY_BATCH_FUSED_NORM_ARGUMENTS)
        spec = by_name[DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL]
        if (spec["grid"], spec["num_warps"]) != ("(1, B * 48, 1)", 16):
            raise AssertionError("batch fused norm: invalid launch geometry")
    if set(by_name) != set(expected_args):
        raise AssertionError(
            f"manifest kernels {sorted(by_name)} != expected {sorted(expected_args)}"
        )
    for name, want_args in expected_args.items():
        spec = by_name[name]
        if spec.get("entry_symbol") != name:
            raise AssertionError(f"{name}: entry_symbol {spec.get('entry_symbol')!r} != {name!r}")
        if spec.get("arguments") != want_args:
            raise AssertionError(f"{name}: argument ABI mismatch")
        if spec.get("hidden_arguments") != []:
            raise AssertionError(f"{name}: expected empty hidden_arguments")
        if int(spec.get("shared_memory_bytes", -1)) != 0:
            raise AssertionError(f"{name}: expected 0 shared_memory_bytes")
    if int(by_name["gdn_conv_prepare_ba_cuda"]["num_warps"]) != 4:
        raise AssertionError("gdn_conv_prepare_ba_cuda: expected num_warps=4")
    if int(by_name["gdn_conv_prepare_ba_k8_cuda"]["num_warps"]) != 4:
        raise AssertionError("gdn_conv_prepare_ba_k8_cuda: expected num_warps=4")
    if int(by_name["gdn_gated_rms_norm_cuda"]["num_warps"]) != 1:
        raise AssertionError("gdn_gated_rms_norm_cuda: expected num_warps=1")
    if int(by_name["gdn_batch_commit_restore_cuda"]["num_warps"]) != 4:
        raise AssertionError("gdn_batch_commit_restore_cuda: expected num_warps=4")
    batch_c = by_name["gdn_batch_commit_restore_cuda"]["constexprs"]
    if (
        int(batch_c.get("CONV_DIM", -1)) != CONV_DIM
        or int(batch_c.get("STATE_LEN", -1)) != CONV_STATE_LEN
        or int(batch_c.get("INDEX_DIM", -1)) != 128
        or int(batch_c.get("RING", -1)) != 8
    ):
        raise AssertionError(f"gdn_batch_commit_restore_cuda: unexpected constexprs {batch_c}")
    k8_conv_c = by_name["gdn_conv_prepare_ba_k8_cuda"]["constexprs"]
    if (
        int(k8_conv_c.get("SEQLEN", -1)) != 8
        or int(k8_conv_c.get("SNAPSHOT_TOKENS", -1)) != 8
        or int(k8_conv_c.get("STRIDE_STATE_INDICES", -1)) != 8
    ):
        raise AssertionError(f"gdn_conv_prepare_ba_k8_cuda: unexpected k8 constexprs {k8_conv_c}")
    k8_rec_c = by_name["gdn_recurrent_warp_k8"]["constexprs"]
    if int(k8_rec_c.get("STRIDE_STATE_INDICES", -1)) != 8:
        raise AssertionError(f"gdn_recurrent_warp_k8: unexpected k8 constexprs {k8_rec_c}")
    fn_c = by_name["gdn_recurrent_warp_k8_fused_norm"]["constexprs"]
    if int(fn_c.get("VALUE_DIM", -1)) != VALUE_DIM or int(fn_c.get("V_TILES", -1)) <= 0:
        raise AssertionError(f"gdn_recurrent_warp_k8_fused_norm: unexpected constexprs {fn_c}")


def assert_bf16_ulp(actual, expected_f32, label: str, max_ulps: int = 1, near_zero_abs: float = 1e-5) -> None:
    import torch

    actual_bf16 = actual.to(torch.bfloat16)
    expected_bf16 = expected_f32.to(torch.bfloat16)
    diff = (actual_bf16.float() - expected_f32.float()).abs()
    a_bits = actual_bf16.view(torch.int16).to(torch.int32)
    e_bits = expected_bf16.view(torch.int16).to(torch.int32)
    # Ordered signed-magnitude integer representation for exact BF16 ULP distance.
    a_ord = torch.where(a_bits < 0, 0x8000 - (a_bits & 0xFFFF), a_bits)
    e_ord = torch.where(e_bits < 0, 0x8000 - (e_bits & 0xFFFF), e_bits)
    ulps = (a_ord - e_ord).abs()
    bad = (ulps > max_ulps) & (diff > near_zero_abs)
    if bool(bad.any().item()):
        max_diff = float(diff[bad].max().item())
        max_ulp = int(ulps[bad].max().item())
        count = int(bad.sum().item())
        raise AssertionError(
            f"{label}: {count} elements exceeded {max_ulps} BF16 ULP (max_ulp={max_ulp}, max_diff={max_diff:.3e})"
        )


def make_conv_prepare_ba_inputs(
    seq_lens: list[int],
    num_accepted: list[int],
    device: str,
    seed: int = 2121,
    include_edges: bool = False,
    indices_seq_stride: int = INDICES_SEQ_STRIDE,
) -> dict[str, Any]:
    import torch

    gen = torch.Generator(device=device).manual_seed(seed)
    batch = len(seq_lens)
    total = sum(seq_lens)
    cu = [0]
    for length in seq_lens:
        cu.append(cu[-1] + length)
    query_start_loc = torch.tensor(cu, dtype=torch.int32, device=device)
    num_cache_lines = batch + 1
    conv_state_indices = torch.zeros((batch, indices_seq_stride), dtype=torch.int32, device=device)
    for i in range(batch):
        if include_edges and i == 1:
            conv_state_indices[i, 0] = 0  # null block skip
        elif include_edges and i == 4:
            conv_state_indices[i, 0] = num_cache_lines  # >= num_cache_lines OOB guard
        else:
            conv_state_indices[i, 0] = i + 1
    accepted = torch.tensor(num_accepted, dtype=torch.int32, device=device)
    rows = max(total, 1)
    qkvz = torch.randn((rows, QKVZ_STRIDE), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    weight = torch.randn((CONV_DIM, 4), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    conv_state = torch.randn(
        (num_cache_lines, CONV_DIM, CONV_STATE_LEN), dtype=torch.bfloat16, device=device, generator=gen
    ) * 0.5
    ba = torch.randn((rows, BA_STRIDE), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    A_log = torch.randn((HV,), dtype=torch.float32, device=device, generator=gen) * 0.5 - 1.5
    dt_bias = torch.randn((HV,), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    return {
        "qkvz": qkvz,
        "weight": weight,
        "conv_state": conv_state,
        "conv_state_indices": conv_state_indices,
        "num_accepted": accepted,
        "query_start_loc": query_start_loc,
        "ba": ba,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "batch": batch,
        "num_cache_lines": num_cache_lines,
        "total": total,
        "rows": rows,
    }


def run_conv_prepare_ba_reference(
    data: dict[str, Any],
    snapshot_tokens: int = SNAPSHOT_TOKENS,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    device = data["qkvz"].device
    batch = data["batch"]
    num_cache_lines = data["num_cache_lines"]
    rows = data["rows"]
    conv_state = data["conv_state"].clone()
    snapshot = torch.full(
        (num_cache_lines - 1, snapshot_tokens, CONV_DIM, 3), -3.0, dtype=torch.bfloat16, device=device
    )
    o = torch.full((rows, CONV_DIM), -5.0, dtype=torch.bfloat16, device=device)
    q = torch.full((rows, H, K), -5.0, dtype=torch.float32, device=device)
    k = torch.full((rows, H, K), -5.0, dtype=torch.float32, device=device)
    v = torch.full((rows, HV, V), -5.0, dtype=torch.bfloat16, device=device)
    decay = torch.full((rows, HV), -5.0, dtype=torch.float32, device=device)
    beta = torch.full((rows, HV), -5.0, dtype=torch.float32, device=device)

    w = data["weight"].float()
    A_log = data["A_log"].float()
    dt_bias = data["dt_bias"].float()
    cu = data["query_start_loc"].tolist()
    indices = data["conv_state_indices"][:, 0].tolist()
    accepted = data["num_accepted"].tolist()

    for idx_seq in range(batch):
        slot_idx = int(indices[idx_seq])
        if slot_idx <= 0 or slot_idx >= num_cache_lines:
            continue
        q_start = int(cu[idx_seq])
        q_end = int(cu[idx_seq + 1])
        req_len = q_end - q_start
        if req_len <= 0:
            continue
        acc_off = int(accepted[idx_seq]) - 1
        prior = conv_state[slot_idx, :, acc_off : acc_off + 3].clone()
        col0 = prior[:, 0]
        col1 = prior[:, 1]
        col2 = prior[:, 2]
        conv_state[slot_idx, :, 0] = col1
        conv_state[slot_idx, :, 1] = col2
        for idx_tok in range(req_len):
            tok = q_start + idx_tok
            x_tok = data["qkvz"][tok, :CONV_DIM]
            if 2 + idx_tok < CONV_STATE_LEN:
                conv_state[slot_idx, :, 2 + idx_tok] = x_tok
            if idx_tok < snapshot_tokens:
                snapshot[slot_idx - 1, idx_tok, :, 0] = col1
                snapshot[slot_idx - 1, idx_tok, :, 1] = col2
                snapshot[slot_idx - 1, idx_tok, :, 2] = x_tok
            acc = (
                col0.float() * w[:, 0]
                + col1.float() * w[:, 1]
                + col2.float() * w[:, 2]
                + x_tok.float() * w[:, 3]
            )
            col0, col1, col2 = col1, col2, x_tok
            silu = acc / (1.0 + torch.exp(-acc))
            o_bf16 = silu.to(torch.bfloat16)
            o[tok] = o_bf16
            rounded = o_bf16.float()
            q_raw = rounded[:KEY_DIM].view(H, K)
            k_raw = rounded[KEY_DIM : 2 * KEY_DIM].view(H, K)
            q[tok] = (q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + 1e-6)) * Q_SCALE
            k[tok] = k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1e-6)
            v[tok] = o_bf16[2 * KEY_DIM :].view(HV, V)
            b_row = data["ba"][tok, :HV].float()
            a_row = data["ba"][tok, HV : BA_STRIDE].float()
            x_gate = a_row + dt_bias
            softplus_x = F.softplus(x_gate, beta=1.0, threshold=20.0)
            g = -torch.exp(A_log) * softplus_x
            decay[tok] = torch.exp(g)
            beta[tok] = torch.sigmoid(b_row)

    return {
        "conv_state": conv_state,
        "snapshot": snapshot,
        "o": o,
        "q": q,
        "k": k,
        "v": v,
        "decay": decay,
        "beta": beta,
    }


def run_conv_prepare_ba_cuda(
    driver: Driver,
    entry: tuple[dict[str, Any], ctypes.c_void_p],
    data: dict[str, Any],
    stream_ptr: int,
    snapshot_tokens: int = SNAPSHOT_TOKENS,
) -> dict[str, Any]:
    import torch

    device = data["qkvz"].device
    num_cache_lines = data["num_cache_lines"]
    rows = data["rows"]
    conv_state = data["conv_state"].clone()
    snapshot = torch.full(
        (num_cache_lines - 1, snapshot_tokens, CONV_DIM, 3), -3.0, dtype=torch.bfloat16, device=device
    )
    o = torch.full((rows, CONV_DIM), -5.0, dtype=torch.bfloat16, device=device)
    q = torch.full((rows, H, K), -5.0, dtype=torch.float32, device=device)
    k = torch.full((rows, H, K), -5.0, dtype=torch.float32, device=device)
    v = torch.full((rows, HV, V), -5.0, dtype=torch.bfloat16, device=device)
    decay = torch.full((rows, HV), -5.0, dtype=torch.float32, device=device)
    beta = torch.full((rows, HV), -5.0, dtype=torch.float32, device=device)

    driver.launch(
        entry,
        (data["batch"], CONV_DIM // K, 1),
        [
            data["qkvz"],
            data["weight"],
            conv_state,
            data["conv_state_indices"],
            data["num_accepted"],
            data["query_start_loc"],
            snapshot,
            o,
            q,
            k,
            v,
            data["A_log"],
            data["ba"],
            data["dt_bias"],
            decay,
            beta,
            Q_SCALE,
            1.0,
            20.0,
            data["batch"],
            num_cache_lines,
            QKVZ_STRIDE,
            CONV_DIM,
        ],
        stream_ptr,
    )
    return {
        "conv_state": conv_state,
        "snapshot": snapshot,
        "o": o,
        "q": q,
        "k": k,
        "v": v,
        "decay": decay,
        "beta": beta,
    }


def check_conv_prepare_ba_parity(driver: Driver, functions: dict[str, Any], device: str) -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    entry = functions["gdn_conv_prepare_ba_cuda"]
    local_bytes = driver.local_size_bytes(entry[1])
    print(f"=== Decode conv_prepare_ba parity (local_size_bytes={local_bytes}) ===")
    if local_bytes != 0:
        raise AssertionError(f"gdn_conv_prepare_ba_cuda spilled {local_bytes} B to local memory")

    stream_ptr = torch.cuda.current_stream().cuda_stream
    for label, seq_lens, accepted in CONV_PREPARE_BA_CASES:
        include_edges = "edges" in label
        data = make_conv_prepare_ba_inputs(seq_lens, accepted, device, include_edges=include_edges)
        ref = run_conv_prepare_ba_reference(data)
        got = run_conv_prepare_ba_cuda(driver, entry, data, stream_ptr)
        torch.cuda.synchronize()
        if not torch.equal(got["conv_state"], ref["conv_state"]):
            raise AssertionError(f"{label}: conv_state mismatch")
        if not torch.equal(got["snapshot"], ref["snapshot"]):
            raise AssertionError(f"{label}: snapshot mismatch")
        assert_bf16_ulp(got["o"], ref["o"].float(), f"{label} o")
        assert_bf16_ulp(got["v"], ref["v"].float(), f"{label} v")
        q_max = float((got["q"] - ref["q"]).abs().max().item())
        k_max = float((got["k"] - ref["k"]).abs().max().item())
        d_max = float((got["decay"] - ref["decay"]).abs().max().item())
        b_max = float((got["beta"] - ref["beta"]).abs().max().item())
        print(
            f"  {label:32s} conv=exact snap=exact q_max={q_max:.3e} k_max={k_max:.3e} decay_max={d_max:.3e} beta_max={b_max:.3e}"
        )
        if q_max > 1e-3 or k_max > 1e-2 or d_max > 1e-5 or b_max > 1e-5:
            raise AssertionError(
                f"{label} exceeded parity tolerance: q={q_max}, k={k_max}, decay={d_max}, beta={b_max}"
            )

    # Aliasing safety: repeated replay on the same conv_state with varying accepted offsets.
    step1_data = make_conv_prepare_ba_inputs([5, 3, 4], [1, 3, 5], device, seed=9001)
    ref1 = run_conv_prepare_ba_reference(step1_data)
    got1 = run_conv_prepare_ba_cuda(driver, entry, step1_data, stream_ptr)
    torch.cuda.synchronize()
    step2_data = make_conv_prepare_ba_inputs([4, 5, 2], [4, 2, 1], device, seed=9002)
    step2_ref_in = dict(step2_data, conv_state=ref1["conv_state"])
    step2_got_in = dict(step2_data, conv_state=got1["conv_state"])
    ref2 = run_conv_prepare_ba_reference(step2_ref_in)
    got2 = run_conv_prepare_ba_cuda(driver, entry, step2_got_in, stream_ptr)
    torch.cuda.synchronize()
    if not torch.equal(got2["conv_state"], ref2["conv_state"]):
        raise AssertionError("conv_ba repeated replay: conv_state aliasing mismatch")
    if not torch.equal(got2["snapshot"], ref2["snapshot"]):
        raise AssertionError("conv_ba repeated replay: snapshot aliasing mismatch")
    assert_bf16_ulp(got2["o"], ref2["o"].float(), "conv_ba repeated replay o")
    print("  conv_ba_aliasing_2step_replay    PASS (conv_state + snapshot bit-exact)")

    # Null o_ptr (0): matches Wave Q21-v3 non-diagnostic decode path (skips dead conv_output writes).
    null_data = make_conv_prepare_ba_inputs([5, 3], [2, 4], device, seed=9191)
    ref_null = run_conv_prepare_ba_reference(null_data)
    conv_null = null_data["conv_state"].clone()
    snap_null = torch.full(
        (null_data["num_cache_lines"] - 1, SNAPSHOT_TOKENS, CONV_DIM, 3),
        -3.0,
        dtype=torch.bfloat16,
        device=device,
    )
    q_null = torch.full((null_data["rows"], H, K), -5.0, dtype=torch.float32, device=device)
    k_null = torch.full((null_data["rows"], H, K), -5.0, dtype=torch.float32, device=device)
    v_null = torch.full((null_data["rows"], HV, V), -5.0, dtype=torch.bfloat16, device=device)
    d_null = torch.full((null_data["rows"], HV), -5.0, dtype=torch.float32, device=device)
    b_null = torch.full((null_data["rows"], HV), -5.0, dtype=torch.float32, device=device)
    driver.launch(
        entry,
        (null_data["batch"], CONV_DIM // K, 1),
        [
            null_data["qkvz"],
            null_data["weight"],
            conv_null,
            null_data["conv_state_indices"],
            null_data["num_accepted"],
            null_data["query_start_loc"],
            snap_null,
            0,  # nullptr o_ptr
            q_null,
            k_null,
            v_null,
            null_data["A_log"],
            null_data["ba"],
            null_data["dt_bias"],
            d_null,
            b_null,
            Q_SCALE,
            1.0,
            20.0,
            null_data["batch"],
            null_data["num_cache_lines"],
            QKVZ_STRIDE,
            CONV_DIM,
        ],
        stream_ptr,
    )
    torch.cuda.synchronize()
    if not torch.equal(conv_null, ref_null["conv_state"]):
        raise AssertionError("conv_ba_nullptr_o: conv_state mismatch")
    if not torch.equal(snap_null, ref_null["snapshot"]):
        raise AssertionError("conv_ba_nullptr_o: snapshot mismatch")
    assert_bf16_ulp(v_null, ref_null["v"].float(), "conv_ba_nullptr_o v")
    q_null_max = float((q_null - ref_null["q"]).abs().max().item())
    k_null_max = float((k_null - ref_null["k"]).abs().max().item())
    d_null_max = float((d_null - ref_null["decay"]).abs().max().item())
    b_null_max = float((b_null - ref_null["beta"]).abs().max().item())
    if q_null_max > 1e-3 or k_null_max > 1e-2 or d_null_max > 1e-5 or b_null_max > 1e-5:
        raise AssertionError(
            f"conv_ba_nullptr_o exceeded parity tolerance: q={q_null_max}, k={k_null_max}, d={d_null_max}, b={b_null_max}"
        )
    print(
        f"  conv_ba_nullptr_o                PASS (conv/snap exact, q_max={q_null_max:.3e}, k_max={k_null_max:.3e})"
    )

    # Wave V2A (--gdn-linear-conv-window-commit): multi-round linear window commit using the
    # dedicated gdn_conv_prepare_ba_window_cuda entry (WRITE_SNAPSHOT=false, snapshot_ptr = 0)
    # with sliding conv_offset in 0..=4 without any snapshot restore.
    win_entry = functions["gdn_conv_prepare_ba_window_cuda"]
    win_local = driver.local_size_bytes(win_entry[1])
    if win_local != 0:
        raise AssertionError(f"gdn_conv_prepare_ba_window_cuda spilled {win_local} B to local memory")
    win_data0 = make_conv_prepare_ba_inputs([5, 4], [1, 1], device, seed=9292)
    conv_win = win_data0["conv_state"].clone()
    conv_restore_ref = win_data0["conv_state"].clone()
    accepted_rounds = ([3, 2], [4, 0], [1, 3])
    conv_offsets = [0, 0]
    for r_idx, acc_pair in enumerate(accepted_rounds):
        r_data = make_conv_prepare_ba_inputs(
            [5, 4], [conv_offsets[0] + 1, conv_offsets[1] + 1], device, seed=9300 + r_idx
        )
        r_ref_in = dict(
            r_data,
            conv_state=conv_restore_ref.clone(),
            num_accepted=torch.tensor([1, 1], dtype=torch.int32, device=device),
        )
        ref_r = run_conv_prepare_ba_reference(r_ref_in)
        # Restore reference conv[0..3] from snapshot[acc] for next round.
        for s_i, acc in enumerate(acc_pair):
            conv_restore_ref[s_i + 1, :, 0:3] = ref_r["snapshot"][s_i, acc, :, :]

        q_w = torch.full((r_data["rows"], H, K), -5.0, dtype=torch.float32, device=device)
        k_w = torch.full((r_data["rows"], H, K), -5.0, dtype=torch.float32, device=device)
        v_w = torch.full((r_data["rows"], HV, V), -5.0, dtype=torch.bfloat16, device=device)
        d_w = torch.full((r_data["rows"], HV), -5.0, dtype=torch.float32, device=device)
        b_w = torch.full((r_data["rows"], HV), -5.0, dtype=torch.float32, device=device)
        driver.launch(
            win_entry,
            (r_data["batch"], CONV_DIM // K, 1),
            [
                r_data["qkvz"],
                r_data["weight"],
                conv_win,
                r_data["conv_state_indices"],
                r_data["num_accepted"],
                r_data["query_start_loc"],
                0,  # nullptr snapshot_ptr (skip 10.55 MiB/verify snapshot writes)
                0,  # nullptr o_ptr
                q_w,
                k_w,
                v_w,
                r_data["A_log"],
                r_data["ba"],
                r_data["dt_bias"],
                d_w,
                b_w,
                Q_SCALE,
                1.0,
                20.0,
                r_data["batch"],
                r_data["num_cache_lines"],
                QKVZ_STRIDE,
                CONV_DIM,
            ],
            stream_ptr,
        )
        torch.cuda.synchronize()
        for s_i, acc in enumerate(acc_pair):
            if not torch.equal(conv_win[s_i + 1, :, acc : acc + 3], conv_restore_ref[s_i + 1, :, 0:3]):
                raise AssertionError(
                    f"conv_ba_nullptr_snapshot round {r_idx} slot {s_i}: sliding conv window mismatch"
                )
            conv_offsets[s_i] = acc
        assert_bf16_ulp(v_w, ref_r["v"].float(), f"conv_ba_nullptr_snapshot r{r_idx} v")
        if (
            float((q_w - ref_r["q"]).abs().max().item()) > 1e-3
            or float((k_w - ref_r["k"]).abs().max().item()) > 1e-2
            or float((d_w - ref_r["decay"]).abs().max().item()) > 1e-5
            or float((b_w - ref_r["beta"]).abs().max().item()) > 1e-5
        ):
            raise AssertionError(f"conv_ba_nullptr_snapshot round {r_idx} output mismatch")
    print("  conv_ba_nullptr_snapshot_window  PASS (3-round sliding window 0-ULP bit-exact)")


def check_k8_parity(driver: Driver, functions: dict[str, Any], device: str) -> None:
    """Wave Q27 live parity for gdn_conv_prepare_ba_k8_cuda + gdn_recurrent_warp_k8 (T=1..8, null/edge slots)."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    conv_entry = functions["gdn_conv_prepare_ba_k8_cuda"]
    rec_entry = functions["gdn_recurrent_warp_k8"]
    conv_local = driver.local_size_bytes(conv_entry[1])
    rec_local = driver.local_size_bytes(rec_entry[1])
    print(
        f"=== Wave Q27 k8 parity (conv_local={conv_local} B, rec_local={rec_local} B) ==="
    )
    if conv_local != 0:
        raise AssertionError(
            f"gdn_conv_prepare_ba_k8_cuda spilled {conv_local} B to local memory"
        )
    if rec_local != 0:
        raise AssertionError(
            f"gdn_recurrent_warp_k8 spilled {rec_local} B to local memory"
        )

    stream_ptr = torch.cuda.current_stream().cuda_stream
    for label, seq_lens, accepted in CONV_PREPARE_BA_K8_CASES:
        include_edges = "edges" in label
        data = make_conv_prepare_ba_inputs(
            seq_lens,
            accepted,
            device,
            seed=2727 + sum(seq_lens),
            include_edges=include_edges,
            indices_seq_stride=INDICES_SEQ_STRIDE_K8,
        )
        ref = run_conv_prepare_ba_reference(data, snapshot_tokens=SNAPSHOT_TOKENS_K8)
        got = run_conv_prepare_ba_cuda(
            driver, conv_entry, data, stream_ptr, snapshot_tokens=SNAPSHOT_TOKENS_K8
        )
        torch.cuda.synchronize()
        if not torch.equal(got["conv_state"], ref["conv_state"]):
            raise AssertionError(f"{label}: conv_state mismatch")
        if not torch.equal(got["snapshot"], ref["snapshot"]):
            raise AssertionError(f"{label}: k8 snapshot mismatch")
        # Explicitly verify extended token snapshot rows (idx_token = 5, 6, 7) were written.
        for slot_idx, req_len in enumerate(seq_lens):
            for tok in range(5, req_len):
                if not torch.equal(got["snapshot"][slot_idx, tok], ref["snapshot"][slot_idx, tok]):
                    raise AssertionError(f"{label}: slot={slot_idx} idx_token={tok} snapshot mismatch")
        assert_bf16_ulp(got["o"], ref["o"].float(), f"{label} o")
        assert_bf16_ulp(got["v"], ref["v"].float(), f"{label} v")
        q_max = float((got["q"] - ref["q"]).abs().max().item())
        k_max = float((got["k"] - ref["k"]).abs().max().item())
        d_max = float((got["decay"] - ref["decay"]).abs().max().item())
        b_max = float((got["beta"] - ref["beta"]).abs().max().item())
        print(
            f"  {label:32s} conv=exact snap8=exact q_max={q_max:.3e} k_max={k_max:.3e} decay_max={d_max:.3e} beta_max={b_max:.3e}"
        )
        if q_max > 1e-3 or k_max > 1e-2 or d_max > 1e-5 or b_max > 1e-5:
            raise AssertionError(
                f"{label} exceeded parity tolerance: q={q_max}, k={k_max}, decay={d_max}, beta={b_max}"
            )

    for label, seq_lens in DECODE_K8_CASES:
        include_null = "null" in label
        data = make_decode_inputs(
            seq_lens,
            device,
            seed=2780 + sum(seq_lens),
            include_null=include_null,
            indices_seq_stride=INDICES_SEQ_STRIDE_K8,
        )
        ref_o, ref_h = run_triton_decode(data, indices_seq_stride=INDICES_SEQ_STRIDE_K8)
        got_o, got_h = run_cuda_decode(driver, rec_entry, data, stream_ptr)
        torch.cuda.synchronize()
        o_diff = (got_o.float() - ref_o.float()).abs()
        h_diff = (got_h - ref_h).abs()
        o_max = float(o_diff.max().item())
        h_max = float(h_diff.max().item())
        exact_o = float((got_o == ref_o).float().mean().item()) * 100.0
        print(
            f"  {label:32s} o_max={o_max:.3e} exact_bf16={exact_o:6.2f}%  h_max={h_max:.3e}"
        )
        if o_max > 1e-2 or h_max > 2e-4:
            raise AssertionError(
                f"{label} exceeded parity tolerance: o_max={o_max}, h_max={h_max}"
            )


def check_gated_rms_norm_parity(driver: Driver, functions: dict[str, Any], device: str) -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    entry = functions["gdn_gated_rms_norm_cuda"]
    local_bytes = driver.local_size_bytes(entry[1])
    print(f"=== GDN gated RMSNorm parity (local_size_bytes={local_bytes}) ===")
    if local_bytes != 0:
        raise AssertionError(f"gdn_gated_rms_norm_cuda spilled {local_bytes} B to local memory")

    stream_ptr = torch.cuda.current_stream().cuda_stream
    gen = torch.Generator(device=device).manual_seed(4242)
    weight = torch.randn((V,), dtype=torch.bfloat16, device=device, generator=gen) * 0.5 + 1.0
    for tokens in GATED_RMS_NORM_TOKENS:
        rows = max(tokens, 1)
        core = torch.randn((rows, HV, V), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        qkvz = torch.randn((rows, QKVZ_STRIDE), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        z_ptr = qkvz.data_ptr() + CONV_DIM * 2
        out = torch.full((rows, HV, V), -9.0, dtype=torch.bfloat16, device=device)
        grid_x = max(tokens, 1)
        driver.launch(
            entry,
            (grid_x, HV, 1),
            [core, z_ptr, weight, out, RMS_EPS, tokens, QKVZ_STRIDE],
            stream_ptr,
        )
        torch.cuda.synchronize()
        if tokens == 0:
            if not torch.equal(out, torch.full_like(out, -9.0)):
                raise AssertionError("gdn_gated_rms_norm_cuda wrote output when tokens == 0")
            print("  gated_rms_norm M=0               PASS (zero OOB / sentinel preserved)")
            continue
        c_f = core[:tokens].float()
        z_f = qkvz[:tokens, CONV_DIM : CONV_DIM + VALUE_DIM].view(tokens, HV, V).float()
        w_f = weight.float().view(1, 1, V)
        inv_rms = torch.rsqrt((c_f * c_f).mean(dim=-1, keepdim=True) + RMS_EPS)
        ref_f = (c_f * inv_rms * w_f) * torch.sigmoid(z_f)
        assert_bf16_ulp(out[:tokens], ref_f, f"gated_rms_norm M={tokens}")
        max_diff = float((out[:tokens].float() - ref_f).abs().max().item())
        print(f"  gated_rms_norm M={tokens:<4d}            max_diff={max_diff:.3e} (<=1 BF16 ULP)")


def check_batch_commit_restore_parity(
    driver: Driver, functions: dict[str, Any], device: str
) -> None:
    """Wave D4 (Q44) bit-exact parity for gdn_batch_commit_restore_cuda across 20 GDN + 6 QSA layers,
    M=1..8, accepted=0..7, snapshot_tokens in {5, 8}, and batch sizes 1..16."""
    import torch
    from kernels.layer0.gdn import gdn_restore_conv_kernel

    entry = functions["gdn_batch_commit_restore_cuda"]
    local_bytes = driver.local_size_bytes(entry[1])
    print(f"=== Wave D4 batch commit restore parity (local_size_bytes={local_bytes}) ===")
    if local_bytes != 0:
        raise AssertionError(
            f"gdn_batch_commit_restore_cuda spilled {local_bytes} B to local memory"
        )

    stream_ptr = torch.cuda.current_stream().cuda_stream
    gen = torch.Generator(device=device).manual_seed(4444)
    num_gdn = 20
    num_qsa = 6
    num_slots = 16
    index_dim = 128
    ring = 8
    compress_ratio = 4

    def pack_qsa(entries: list[tuple[int, int, int, int]]) -> list[int]:
        words = [0, 0, 0, 0]
        for idx, (slot, start_k, count, start_ring) in enumerate(entries):
            lane = (
                (slot & 0xF)
                | ((start_k & 0xF) << 4)
                | ((count & 0x7) << 8)
                | ((start_ring & 0x7) << 11)
            )
            words[idx >> 2] |= lane << (16 * (idx & 3))
        return words

    # Test both k5 (snapshot_tokens=5, no QSA ring restore) and k8 (snapshot_tokens=8, with QSA ring restore)
    # across M=1..8, accepted=0..7, solo (batch=1) and batched (batch=4, batch=16).
    cases: list[tuple[str, int, list[tuple[int, int, int, bool]]]] = []
    # Solo M=1..8 sweeping accepted=0..M-1 with varied first_pos mod 8
    for m in range(1, 9):
        acc = m - 1
        first_pos = 13 + m
        cases.append((f"k8_20L_b1_m{m}_acc{acc}", 8, [(m % num_slots, acc, first_pos, m > 5)]))
    # Sweep every accepted in 0..7 on k8 with extended QSA ring restore enabled
    for acc in range(8):
        cases.append((f"k8_20L_b1_ext_acc{acc}", 8, [(3, acc, 100 + acc, True)]))
    # Multi-request k8 (batch=4 and batch=16 covering all 4 qsa_pack words + all 16 GDN nibbles)
    cases.append(
        (
            "k8_20L_b4_mixed",
            8,
            [(0, 0, 7, True), (5, 3, 14, True), (9, 6, 21, True), (15, 7, 30, True)],
        )
    )
    cases.append(
        (
            "k8_20L_b16_full",
            8,
            [(s, s % 8, 50 + s * 3, True) for s in range(16)],
        )
    )
    # Legacy k5 stride (snapshot_tokens=5, QSA ring disabled)
    cases.append(("k5_20L_b1_acc4", 5, [(2, 4, 10, False)]))
    cases.append(("k5_20L_b8_mixed", 5, [(s * 2, s % 5, 10 + s, False) for s in range(8)]))

    for label, snap_tokens, reqs in cases:
        gdn_snaps = [
            torch.randn((num_slots, snap_tokens, CONV_DIM, 3), dtype=torch.bfloat16, device=device, generator=gen)
            for _ in range(num_gdn)
        ]
        gdn_convs_ref = [
            torch.randn((num_slots + 1, CONV_DIM, CONV_STATE_LEN), dtype=torch.bfloat16, device=device, generator=gen)
            for _ in range(num_gdn)
        ]
        gdn_convs_got = [t.clone() for t in gdn_convs_ref]

        qsa_snaps = [
            torch.randn((num_slots, snap_tokens, index_dim), dtype=torch.bfloat16, device=device, generator=gen)
            for _ in range(num_qsa)
        ]
        qsa_rings_ref = [
            torch.randn((num_slots, ring, index_dim), dtype=torch.bfloat16, device=device, generator=gen)
            for _ in range(num_qsa)
        ]
        qsa_rings_got = [t.clone() for t in qsa_rings_ref]

        gdn_slots = 0
        gdn_accepted = 0
        qsa_entries: list[tuple[int, int, int, int]] = []
        for idx, (slot, acc, first_pos, use_qsa) in enumerate(reqs):
            gdn_slots |= (slot & 0xF) << (4 * idx)
            gdn_accepted |= (acc & 0xF) << (4 * idx)
            if use_qsa:
                last_pos = first_pos + acc
                rem = (last_pos + 1) % compress_ratio
                if rem > 0:
                    start_k = max(0, (acc + 1) - rem)
                    count = (acc + 1) - start_k
                    start_ring = (first_pos + start_k) % ring
                    qsa_entries.append((slot, start_k, count, start_ring))

        # Reference: 20 Triton gdn_restore_conv_kernel launches + per-layer QSA ring copies.
        for layer in range(num_gdn):
            gdn_restore_conv_kernel[(len(reqs), (CONV_DIM + 127) // 128, 1)](
                gdn_snaps[layer],
                gdn_convs_ref[layer],
                gdn_slots,
                gdn_accepted,
                CONV_DIM=CONV_DIM,
                CONV_STATE_STRIDE=CONV_STATE_LEN,
                SNAPSHOT_TOKENS=snap_tokens,
                BLOCK_C=128,
                num_warps=4,
            )
        for slot, start_k, count, start_ring in qsa_entries:
            for layer in range(num_qsa):
                for j in range(count):
                    qsa_rings_ref[layer][slot, (start_ring + j) % ring].copy_(
                        qsa_snaps[layer][slot, start_k + j]
                    )

        # Single-launch CUDA batched commit restore.
        gdn_snap_ptrs = torch.tensor([t.data_ptr() for t in gdn_snaps], dtype=torch.int64, device=device)
        gdn_conv_ptrs = torch.tensor([t.data_ptr() for t in gdn_convs_got], dtype=torch.int64, device=device)
        qsa_snap_ptrs = torch.tensor([t.data_ptr() for t in qsa_snaps], dtype=torch.int64, device=device)
        qsa_ring_ptrs = torch.tensor([t.data_ptr() for t in qsa_rings_got], dtype=torch.int64, device=device)
        qsa_words = pack_qsa(qsa_entries)
        num_qsa_active = num_qsa if qsa_entries else 0
        gdn_work = num_gdn * len(reqs)
        qsa_work = num_qsa_active * len(qsa_entries)
        grid_x = 80 if gdn_work > 0 else 1
        driver.launch(
            entry,
            (grid_x, gdn_work + qsa_work, 1),
            [
                gdn_snap_ptrs,
                gdn_conv_ptrs,
                qsa_snap_ptrs if num_qsa_active > 0 else 0,
                qsa_ring_ptrs if num_qsa_active > 0 else 0,
                gdn_slots,
                gdn_accepted,
                qsa_words[0],
                qsa_words[1],
                qsa_words[2],
                qsa_words[3],
                num_gdn,
                len(reqs),
                num_qsa_active,
                len(qsa_entries),
                snap_tokens,
            ],
            stream_ptr,
        )
        torch.cuda.synchronize()

        for layer in range(num_gdn):
            if not torch.equal(gdn_convs_got[layer], gdn_convs_ref[layer]):
                raise AssertionError(f"{label}: GDN conv_state mismatch on layer {layer}")
        for layer in range(num_qsa):
            if not torch.equal(qsa_rings_got[layer], qsa_rings_ref[layer]):
                raise AssertionError(f"{label}: QSA ring mismatch on layer {layer}")
        print(
            f"  {label:28s} PASS (20L GDN exact + {len(qsa_entries)} QSA ring restores exact)"
        )


def run_decode_fast_benchmark(
    driver: Driver,
    functions: dict[str, Any],
    device: str,
    warmup: int,
    reps: int,
) -> None:
    import torch
    from kernels.layer0.gdn import gdn_gated_rms_norm_kernel
    from kernels.layer0.gdn_fast import gdn_conv_prepare_kernel

    stream_ptr = torch.cuda.current_stream().cuda_stream
    print("=== Wave Q21 decode-fast isolated timings at M=5 (median of reps) ===")
    data = make_conv_prepare_ba_inputs([5], [1], device, seed=5555)
    num_cache_lines = data["num_cache_lines"]
    rows = data["rows"]
    conv_cuda = data["conv_state"].clone()
    snap_cuda = torch.empty((num_cache_lines - 1, SNAPSHOT_TOKENS, CONV_DIM, 3), dtype=torch.bfloat16, device=device)
    o_cuda = torch.empty((rows, CONV_DIM), dtype=torch.bfloat16, device=device)
    q_cuda = torch.empty((rows, H, K), dtype=torch.float32, device=device)
    k_cuda = torch.empty((rows, H, K), dtype=torch.float32, device=device)
    v_cuda = torch.empty((rows, HV, V), dtype=torch.bfloat16, device=device)
    decay_cuda = torch.empty((rows, HV), dtype=torch.float32, device=device)
    beta_cuda = torch.empty((rows, HV), dtype=torch.float32, device=device)
    conv_entry = functions["gdn_conv_prepare_ba_cuda"]
    conv_args = [
        data["qkvz"], data["weight"], conv_cuda, data["conv_state_indices"],
        data["num_accepted"], data["query_start_loc"], snap_cuda, o_cuda,
        q_cuda, k_cuda, v_cuda, data["A_log"], data["ba"], data["dt_bias"],
        decay_cuda, beta_cuda, Q_SCALE, 1.0, 20.0, data["batch"],
        num_cache_lines, QKVZ_STRIDE, CONV_DIM,
    ]
    cuda_conv_ms = time_fn(
        lambda: driver.launch(conv_entry, (1, CONV_DIM // K, 1), conv_args, stream_ptr),
        warmup, reps,
    )
    a_buf = data["ba"][:, HV:].contiguous()
    b_buf = data["ba"][:, :HV].contiguous()
    conv_tri = data["conv_state"].clone()
    tri_conv_ms = time_fn(
        lambda: gdn_conv_prepare_kernel[(1, CONV_DIM // K, 1)](
            data["qkvz"], data["weight"], conv_tri, data["conv_state_indices"],
            data["num_accepted"], data["query_start_loc"], snap_cuda, o_cuda,
            q_cuda, k_cuda, v_cuda, data["A_log"], a_buf, b_buf, data["dt_bias"],
            decay_cuda, beta_cuda, Q_SCALE, 1.0, 20.0, 1, num_cache_lines,
            QKVZ_STRIDE, CONV_DIM,
            dim=CONV_DIM, seqlen=5, state_len=CONV_STATE_LEN, H=H, HV=HV, K=K, V=V,
            stride_conv_state_seq=CONV_STATE_SEQ_STRIDE, stride_state_indices=INDICES_SEQ_STRIDE,
            SNAPSHOT_TOKENS=SNAPSHOT_TOKENS, NP2_STATELEN=8, BLOCK_N=128,
            num_warps=4, num_stages=2,
        ),
        warmup, reps,
    )
    print(
        f"  conv_prepare_ba r1t5: triton={tri_conv_ms*1000:7.1f} us  cuda={cuda_conv_ms*1000:7.1f} us  "
        f"speedup={tri_conv_ms/cuda_conv_ms:5.2f}x  (x36L: {tri_conv_ms*36:5.3f} -> {cuda_conv_ms*36:5.3f} ms)"
    )

    core = torch.randn((5, HV, V), dtype=torch.bfloat16, device=device)
    weight = torch.randn((V,), dtype=torch.bfloat16, device=device)
    out = torch.empty((5, HV, V), dtype=torch.bfloat16, device=device)
    z_slice = data["qkvz"][:, CONV_DIM:]
    norm_entry = functions["gdn_gated_rms_norm_cuda"]
    norm_args = [core, z_slice.data_ptr(), weight, out, RMS_EPS, 5, QKVZ_STRIDE]
    cuda_norm_ms = time_fn(
        lambda: driver.launch(norm_entry, (5, HV, 1), norm_args, stream_ptr),
        warmup, reps,
    )
    tri_norm_ms = time_fn(
        lambda: gdn_gated_rms_norm_kernel[(5, HV, 1)](
            core, z_slice, weight, out, RMS_EPS,
            NUM_VALUE_HEADS=HV, VALUE_DIM=VALUE_DIM, QKVZ_STRIDE=QKVZ_STRIDE, HEAD_DIM=V,
            num_warps=4, num_stages=2,
        ),
        warmup, reps,
    )
    print(
        f"  gated_rms_norm  r1t5: triton={tri_norm_ms*1000:7.1f} us  cuda={cuda_norm_ms*1000:7.1f} us  "
        f"speedup={tri_norm_ms/cuda_norm_ms:5.2f}x  (x36L: {tri_norm_ms*36:5.3f} -> {cuda_norm_ms*36:5.3f} ms)"
    )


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


def check_fused_norm_parity(
    driver: Driver,
    functions: dict[str, tuple[dict[str, Any], ctypes.c_void_p]],
    device: str,
) -> None:
    import torch

    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    entry_fused = functions["gdn_recurrent_warp_k8_fused_norm"]
    entry_rec = functions["gdn_recurrent_warp_k8"]
    entry_norm = functions["gdn_gated_rms_norm_cuda"]
    v_tiles = int(entry_fused[0]["constexprs"]["V_TILES"])
    local_bytes = driver.local_size_bytes(entry_fused[1])
    if local_bytes != 0:
        raise AssertionError(
            f"gdn_recurrent_warp_k8_fused_norm has {local_bytes} B local memory (expected 0)"
        )
    for label, seq_lens in DECODE_K8_CASES:
        include_null = "null" in label
        data = make_decode_inputs(
            seq_lens,
            device,
            seed=7777 + len(seq_lens),
            include_null=include_null,
            indices_seq_stride=INDICES_SEQ_STRIDE_K8,
        )
        rows = max(data["T"], 1)
        gen = torch.Generator(device=device).manual_seed(9100 + rows)
        qkvz = torch.randn((rows, QKVZ_STRIDE), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        z_ptr = qkvz[:, CONV_DIM:].contiguous() if False else qkvz.data_ptr() + CONV_DIM * 2
        weight = torch.randn((V,), dtype=torch.bfloat16, device=device, generator=gen) * 0.5 + 1.0

        # Reference: gdn_recurrent_warp_k8 + gdn_gated_rms_norm_cuda
        h_ref = data["h"].clone()
        o_ref = data["o"].clone()
        gated_ref = torch.full((rows, VALUE_DIM), -5.0, dtype=torch.bfloat16, device=device)
        grid = (v_tiles, data["N"] * HV, 1)
        driver.launch(
            entry_rec,
            grid,
            [
                data["decay"], data["beta"], data["q"], data["k"], data["v"], o_ref, h_ref, h_ref,
                data["cu_seqlens"], data["ssm_state_indices"], data["num_accepted"],
                data["N"], data["T"],
            ],
            stream_ptr,
        )
        driver.launch(
            entry_norm,
            (data["T"], HV, 1),
            [o_ref, z_ptr, weight, gated_ref, RMS_EPS, data["T"], QKVZ_STRIDE],
            stream_ptr,
        )

        # Fused: gdn_recurrent_warp_k8_fused_norm (run twice to verify cta_done self-cleaning!)
        cta_sq = torch.empty((rows, HV, v_tiles), dtype=torch.float32, device=device)
        cta_done = torch.zeros((rows, HV), dtype=torch.int32, device=device)
        for rep in range(2):
            h_fused = data["h"].clone()
            o_fused = data["o"].clone()
            gated_fused = torch.full((rows, VALUE_DIM), -5.0, dtype=torch.bfloat16, device=device)
            driver.launch(
                entry_fused,
                grid,
                [
                    data["decay"], data["beta"], data["q"], data["k"], data["v"], o_fused,
                    h_fused, h_fused,
                    data["cu_seqlens"], data["ssm_state_indices"], data["num_accepted"],
                    data["N"], data["T"],
                    z_ptr, weight, gated_fused, cta_sq, cta_done,
                    RMS_EPS, QKVZ_STRIDE, INDICES_SEQ_STRIDE_K8,
                ],
                stream_ptr,
            )
            torch.cuda.synchronize(device)
            assert int(cta_done.abs().sum().item()) == 0, f"{label} rep={rep}: cta_done not self-cleaned"
            assert torch.equal(h_fused, h_ref), f"{label} rep={rep}: h mismatch"
            assert torch.equal(o_fused, o_ref), f"{label} rep={rep}: core mismatch"
            # Compare valid (non-null) token rows within <= 1 BF16 ULP.
            valid_tokens = []
            offset = 0
            for idx_n, sl in enumerate(seq_lens):
                if not (include_null and idx_n == len(seq_lens) - 1):
                    valid_tokens.extend(range(offset, offset + sl))
                offset += sl
            if valid_tokens:
                idx_t = torch.tensor(valid_tokens, dtype=torch.long, device=device)
                assert_bf16_ulp(
                    gated_fused[idx_t],
                    gated_ref[idx_t].float(),
                    f"fused_norm/{label}/rep{rep}",
                    max_ulps=1,
                )
    print(f"PASS gdn_recurrent_warp_k8_fused_norm parity ({len(DECODE_K8_CASES)} cases, 0 B local, self-clean)")


DELTA_REPLAY_V2_CASES = [
    ("c1_t5_acc0", [5], 0),
    ("c1_t5_acc4", [5], 4),
    ("c4_varlen_acc3", [1, 5, 3, 8], 3),
    ("c8_t5_acc4", [5] * 8, 4),
    ("c16_t4_acc4", [4] * 16, 4),
]

DELTA_REPLAY_V2_BENCH_SHAPES = [
    ("c1_t5", [5], 4),
    ("c8_t5", [5] * 8, 4),
    ("c16_t4", [4] * 16, 3),
]


def _make_delta_replay_inputs(
    seq_lens: list[int],
    prev_acc: int,
    device: str,
    seed: int,
) -> dict[str, Any]:
    import torch

    batch = len(seq_lens)
    total_t = sum(seq_lens)
    gen = torch.Generator(device=device).manual_seed(seed)
    cu = [0]
    for sl in seq_lens:
        cu.append(cu[-1] + sl)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)

    # 2 ping-pong state rows per slot + slot 0 unused sentinel.
    num_rows = 1 + batch * 2
    h0 = torch.randn((num_rows, HV, V, K), dtype=torch.float32, device=device, generator=gen) * 0.25
    decay = torch.sigmoid(torch.randn((total_t, HV), dtype=torch.float32, device=device, generator=gen))
    beta = torch.sigmoid(torch.randn((total_t, HV), dtype=torch.float32, device=device, generator=gen))
    q = torch.randn((total_t, H, K), dtype=torch.float32, device=device, generator=gen) * 0.25
    k = torch.randn((total_t, H, K), dtype=torch.float32, device=device, generator=gen) * 0.25
    v = torch.randn((total_t, HV, V), dtype=torch.bfloat16, device=device, generator=gen) * 0.5

    max_steps = 8
    entries = batch * 2 * max_steps
    delta_decay = torch.sigmoid(torch.randn((entries, HV), dtype=torch.float32, device=device, generator=gen))
    delta_k = torch.randn((entries, H, K), dtype=torch.float32, device=device, generator=gen) * 0.25
    delta_dv = torch.randn((entries, HV, V), dtype=torch.float32, device=device, generator=gen) * 0.25
    slot_ids = torch.arange(batch, dtype=torch.int32, device=device)
    base_rows = torch.arange(1, 1 + batch * 2, 2, dtype=torch.int32, device=device)
    dst_rows = base_rows + 1
    meta_vals = []
    for i in range(batch):
        read_bank = i & 1
        write_bank = read_bank ^ 1
        path_packed = 0
        for j in range(prev_acc):
            path_packed |= (j & 0xF) << (4 * j)
        meta = (prev_acc & 0xF) | ((read_bank & 1) << 4) | ((write_bank & 1) << 5) | (path_packed << 32)
        meta_vals.append(meta)
    # torch has no uint64 literal constructor on older builds; pack via int64 bit pattern.
    meta_i64 = [val - (1 << 64) if val >= (1 << 63) else val for val in meta_vals]
    delta_meta = torch.tensor(meta_i64, dtype=torch.int64, device=device)
    return {
        "N": batch,
        "T": total_t,
        "cu_seqlens": cu_seqlens,
        "h0": h0,
        "decay": decay,
        "beta": beta,
        "q": q,
        "k": k,
        "v": v,
        "delta_decay": delta_decay,
        "delta_k": delta_k,
        "delta_dv": delta_dv,
        "slot_ids": slot_ids,
        "base_rows": base_rows,
        "dst_rows": dst_rows,
        "delta_meta": delta_meta,
    }


def check_delta_replay_v2_parity(
    driver: Driver,
    functions: dict[str, tuple[dict[str, Any], ctypes.c_void_p]],
    device: str,
) -> None:
    import torch

    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    entry_v1 = functions["gdn_recurrent_delta_replay_k8"]
    entry_v2 = functions["gdn_recurrent_delta_replay_k8_v2"]
    local_bytes = driver.local_size_bytes(entry_v2[1])
    if local_bytes != 0:
        raise AssertionError(
            f"gdn_recurrent_delta_replay_k8_v2 has {local_bytes} B local memory (expected 0)"
        )
    v_tiles_v1 = int(entry_v1[0]["constexprs"]["V_TILES"])
    v_tiles_v2 = int(entry_v2[0]["constexprs"]["V_TILES"])
    for idx, (label, seq_lens, prev_acc) in enumerate(DELTA_REPLAY_V2_CASES):
        data = _make_delta_replay_inputs(seq_lens, prev_acc, device, seed=13100 + idx)
        h_v1 = data["h0"].clone()
        h_v2 = data["h0"].clone()
        o_v1 = torch.empty((data["T"], HV, V), dtype=torch.bfloat16, device=device)
        o_v2 = torch.empty((data["T"], HV, V), dtype=torch.bfloat16, device=device)
        dd_v1, dd_v2 = data["delta_decay"].clone(), data["delta_decay"].clone()
        dk_v1, dk_v2 = data["delta_k"].clone(), data["delta_k"].clone()
        dv_v1, dv_v2 = data["delta_dv"].clone(), data["delta_dv"].clone()

        driver.launch(
            entry_v1,
            (v_tiles_v1, data["N"] * HV, 1),
            [
                data["decay"], data["beta"], data["q"], data["k"], data["v"], o_v1,
                h_v1, h_v1, data["cu_seqlens"], data["N"], data["T"],
                dd_v1, dk_v1, dv_v1, data["slot_ids"], data["base_rows"], data["dst_rows"],
                data["delta_meta"],
            ],
            stream_ptr,
        )
        driver.launch(
            entry_v2,
            (v_tiles_v2, data["N"] * HV, 1),
            [
                data["decay"], data["beta"], data["q"], data["k"], data["v"], o_v2,
                h_v2, h_v2, data["cu_seqlens"], data["N"], data["T"],
                dd_v2, dk_v2, dv_v2, data["slot_ids"], data["base_rows"], data["dst_rows"],
                data["delta_meta"],
            ],
            stream_ptr,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(h_v2, h_v1), f"delta_replay_v2/{label}: committed ht mismatch"
        assert torch.equal(dd_v2, dd_v1), f"delta_replay_v2/{label}: delta_decay mismatch"
        assert torch.equal(dk_v2, dk_v1), f"delta_replay_v2/{label}: delta_k mismatch"
        dv_diff = float((dv_v2 - dv_v1).abs().max().item())
        assert dv_diff <= 1e-5, f"delta_replay_v2/{label}: delta_dv max diff {dv_diff}"
        assert_bf16_ulp(o_v2, o_v1.float(), f"delta_replay_v2/{label}", max_ulps=1)
    print(f"PASS gdn_recurrent_delta_replay_k8_v2 parity ({len(DELTA_REPLAY_V2_CASES)} cases, 0 B local, ht bit-exact, o <= 1 ULP)")


def run_delta_replay_v2_benchmark(
    driver: Driver,
    functions: dict[str, tuple[dict[str, Any], ctypes.c_void_p]],
    device: str,
    warmup: int,
    reps: int,
) -> None:
    import torch

    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    entry_v1 = functions["gdn_recurrent_delta_replay_k8"]
    entry_v2 = functions["gdn_recurrent_delta_replay_k8_v2"]
    v_tiles_v1 = int(entry_v1[0]["constexprs"]["V_TILES"])
    v_tiles_v2 = int(entry_v2[0]["constexprs"]["V_TILES"])
    print("=== Wave V5B GDN delta_replay_k8 v1 vs v2 timings (median of reps) ===")
    for idx, (label, seq_lens, prev_acc) in enumerate(DELTA_REPLAY_V2_BENCH_SHAPES):
        data = _make_delta_replay_inputs(seq_lens, prev_acc, device, seed=14100 + idx)
        h_buf = data["h0"].clone()
        o_buf = torch.empty((data["T"], HV, V), dtype=torch.bfloat16, device=device)
        args = [
            data["decay"], data["beta"], data["q"], data["k"], data["v"], o_buf,
            h_buf, h_buf, data["cu_seqlens"], data["N"], data["T"],
            data["delta_decay"], data["delta_k"], data["delta_dv"],
            data["slot_ids"], data["base_rows"], data["dst_rows"], data["delta_meta"],
        ]
        t_v1 = time_fn(lambda: driver.launch(entry_v1, (v_tiles_v1, data["N"] * HV, 1), args, stream_ptr), warmup, reps)
        t_v2 = time_fn(lambda: driver.launch(entry_v2, (v_tiles_v2, data["N"] * HV, 1), args, stream_ptr), warmup, reps)
        rw_bytes = data["N"] * HV * V * K * 4 * (2 if prev_acc > 0 else 1)
        gbps_v1 = (rw_bytes / (t_v1 * 1e-3)) / 1e9 if t_v1 > 0 else 0.0
        gbps_v2 = (rw_bytes / (t_v2 * 1e-3)) / 1e9 if t_v2 > 0 else 0.0
        speedup = t_v1 / t_v2 if t_v2 > 0 else 0.0
        print(
            f"  delta_replay {label:7s}: v1={t_v1*1000:6.1f} us ({gbps_v1:6.1f} GB/s)  "
            f"v2={t_v2*1000:6.1f} us ({gbps_v2:6.1f} GB/s)  speedup={speedup:5.2f}x  "
            f"(x20L: {t_v1*20:5.2f} -> {t_v2*20:5.2f} ms)"
        )


BATCH_FUSED_NORM_CASES = (
    ("r4_mixed", [0, 1, 5, 8], 0),
    ("r4_t1", [1] * 4, 1),
    ("r8_t5", [5] * 8, 3),
    ("r16_t4", [4] * 16, 4),
    ("r4_t8", [8] * 4, 8),
)


def check_batch_fused_norm(driver, functions, device, warmup: int, reps: int, bench: bool):
    import torch
    from tools.gdn_cuda import DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL

    fused = functions[DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL]
    replay = functions["gdn_recurrent_delta_replay_k8"]
    assert driver.local_size_bytes(fused[1]) == 0
    stream = torch.cuda.current_stream(device).cuda_stream
    tiles = replay[0]["constexprs"]["V_TILES"]

    for idx, (label, lengths, accepted) in enumerate(BATCH_FUSED_NORM_CASES):
        data = _make_delta_replay_inputs(lengths, accepted, device, seed=18300 + idx)
        m, b = data["T"], data["N"]
        gen = torch.Generator(device=device).manual_seed(19000 + idx)
        z = torch.randn((m, QKVZ_STRIDE), dtype=torch.bfloat16, device=device, generator=gen)
        weight = torch.randn((V,), dtype=torch.bfloat16, device=device, generator=gen)
        core = torch.empty((m, HV, V), dtype=torch.bfloat16, device=device)
        want, got = torch.empty_like(core), torch.empty_like(core)
        keys = ("h0", "delta_decay", "delta_k", "delta_dv")
        reference = tuple(data[key] for key in keys)
        candidate = tuple(x.clone() for x in reference)
        inputs = [data[key] for key in ("decay", "beta", "q", "k", "v")]
        tail = [data[key] for key in ("slot_ids", "base_rows", "dst_rows", "delta_meta")]

        def replay_state(buffers):
            h, decay, k, dv = buffers
            return [h, h, data["cu_seqlens"], b, m, decay, k, dv, *tail]

        norm = functions["gdn_gated_rms_norm_v2_cuda" if m >= 32 else "gdn_gated_rms_norm_cuda"]
        norm_heads = 12 if m >= 32 else HV

        def run_reference():
            driver.launch(replay, (tiles, b * HV, 1),
                          [*inputs, core, *replay_state(reference)], stream)
            driver.launch(norm, (m, norm_heads, 1),
                          [core, z, weight, want, RMS_EPS, m, QKVZ_STRIDE], stream)

        def run_candidate():
            driver.launch(fused, (1, b * HV, 1),
                          [*inputs, *replay_state(candidate), z, weight, got, RMS_EPS, QKVZ_STRIDE],
                          stream)

        run_reference()
        run_candidate()
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), f"{label}: gated output"
        for key, a, b_buf in zip(keys, reference, candidate, strict=True):
            assert torch.equal(a.view(torch.int32), b_buf.view(torch.int32)), f"{label}: {key}"
        if bench:
            old_ms = time_fn(run_reference, warmup, reps)
            new_ms = time_fn(run_candidate, warmup, reps)
            print(f"  batch fused norm {label}: separate={old_ms * 1000:.2f} us fused={new_ms * 1000:.2f} us")
    print(f"PASS batch delta replay + gated norm ({len(BATCH_FUSED_NORM_CASES)} cases, bit-exact)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, default=ROOT / "build/kernels/gdn_cuda")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--reps", type=int, default=40)
    parser.add_argument("--execute", action="store_true", help="run GPU parity and timing checks")
    parser.add_argument("--bench", action="store_true", help="with --execute, run isolated benchmarks")
    parser.add_argument("--sweep", action="store_true", help="with --execute, sweep warp/row/streaming geometries")
    args = parser.parse_args()

    if not args.execute:
        print("DRY RUN (pass --execute to run GPU parity and benchmark checks)")
        print(f"  kernels: {args.kernels}")
        print(f"  device:  cuda:{args.device}")
        print(f"  prefill parity cases: {[label for label, _ in PREFILL_CASES]}")
        print(f"  decode parity cases:  {[label for label, _ in DECODE_CASES]}")
        print(f"  decode k8 cases:      {[label for label, _ in DECODE_K8_CASES]}")
        print(f"  conv_prepare_ba cases:{[label for label, _, _ in CONV_PREPARE_BA_CASES]}")
        print(f"  conv_ba k8 cases:     {[label for label, _, _ in CONV_PREPARE_BA_K8_CASES]}")
        print(f"  gated_rms_norm M:     {GATED_RMS_NORM_TOKENS}")
        print("  batch_commit_restore: 20L GDN + 6L QSA, M=1..8, accepted=0..7, b=1/4/16, k5/k8")
        print(f"  fused_norm k8 cases:  {[label for label, _ in DECODE_K8_CASES]}")
        print(f"  delta_replay v2 cases:{[label for label, _, _ in DELTA_REPLAY_V2_CASES]}")
        print(f"  benchmark shapes:     {[label for _, label, _ in BENCH_SHAPES]}")
        print(f"  batch fused norm cases: {[label for label, _, _ in BATCH_FUSED_NORM_CASES]}")
        if args.sweep:
            print(f"  sweep geometries:     {SWEEP_GEOMETRIES}")
        return

    import torch
    from tools.gdn_cuda import build_gdn_cuda

    manifest = json.loads((args.kernels / "manifest.json").read_text(encoding="utf-8"))
    check_manifest_abi(manifest)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_device(args.device)
    device = f"cuda:{args.device}"
    driver = Driver()
    modules, functions = driver.load(args.kernels)
    try:
        check_parity(driver, functions, device)
        if "gdn_conv_prepare_ba_cuda" in functions:
            check_conv_prepare_ba_parity(driver, functions, device)
        if "gdn_conv_prepare_ba_k8_cuda" in functions and "gdn_recurrent_warp_k8" in functions:
            check_k8_parity(driver, functions, device)
        if "gdn_gated_rms_norm_cuda" in functions:
            check_gated_rms_norm_parity(driver, functions, device)
        if "gdn_batch_commit_restore_cuda" in functions:
            check_batch_commit_restore_parity(driver, functions, device)
        if "gdn_recurrent_warp_k8_fused_norm" in functions:
            check_fused_norm_parity(driver, functions, device)
        if "gdn_recurrent_delta_replay_k8" in functions and "gdn_recurrent_delta_replay_k8_v2" in functions:
            check_delta_replay_v2_parity(driver, functions, device)
        from tools.gdn_cuda import DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL
        if DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL in functions:
            check_batch_fused_norm(driver, functions, device, args.warmup, args.reps, args.bench)
        if args.bench or True:
            print("=== Isolated kernel timings (median of reps) ===")
            base = run_benchmark(driver, functions, device, args.warmup, args.reps)
            if "gdn_conv_prepare_ba_cuda" in functions and "gdn_gated_rms_norm_cuda" in functions:
                run_decode_fast_benchmark(driver, functions, device, args.warmup, args.reps)
            if "gdn_recurrent_delta_replay_k8" in functions and "gdn_recurrent_delta_replay_k8_v2" in functions:
                run_delta_replay_v2_benchmark(driver, functions, device, args.warmup, args.reps)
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
