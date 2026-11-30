#!/usr/bin/env python3
"""Check the dense Marlin manifest on CPU. Pass --execute for SM80 device checks.

Checks BF16 row quantization against an exact CPU reference on Qwen projection
shapes and numerical edge cases. Verifies the load-time conversion against
upstream's Python prep when vLLM is importable (gptq_marlin_repack +
marlin_permute_scales), then compares the Marlin GEMM against the
existing Triton W8A16 kernel and a float reference at M=1..5 and 16
for the qkvz shape [16384 x 2560] and a padded draft-head shape
(N=1000 real rows, padded to 1024 by the pack kernels).

For the V4B A100 gate, build the marlin_dense pack and run with --execute
--w4a16-only --bench 50. This checks grouped INT4 preprocessing and GEMMs,
bit-exact m64 layout parity, and times W4A16 and W8A16 on four model shapes.

Unit SSS: at M = 17, 24, 32, 40, 48, 64, 65, 80 the wide tiles
(upstream marlin_mm's split onto thread_m_blocks 2..4, the runtime's
`--marlin-dense-tiles wide`) are compared against the narrow <=16-row
split (bit-exact count and max difference) and against Triton and the
float reference, for qkvz, the padded shape and both draft-head row
counts; then a narrow vs wide timing table per M.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.marlin_dense import (
    BATCH_DECODE_GEMM_CONFIGS,
    DEQUANT_BF16,
    FAST_DECODE_GEMM_CONFIGS,
    N32_DECODE_GEMM_CONFIGS,
    QUANTIZE_BF16_ROWS,
    QUANTIZE_U4, QUANTIZE_GATHER_U4, REPACK_U4, DEQUANT_U4, U4_GEMM_CONFIGS,
    RESCALE_S32_TO_BF16,
    SK4_DECODE_GEMM_CONFIGS,
    UNPACK_S8,
    build_marlin_dense,
    kernel_cache_size,
)

QKVZ_N, K = 16384, 2560
PAD_N = 1000
# Pruned (65,545 ids -> 65,664 rows) and full-vocabulary W8A16 draft heads.
DRAFT_NS = (65664, 248320)
WIDE_MS = (17, 24, 32, 40, 48, 64, 65, 80)
FAST_DECODE_SHAPES = (
    ("gdn_out", 2560, 6144),
    ("qkvz", 12288, 2560),
    ("qsa_qkv_index", 13952, 2560),
)
FAST_DECODE_MS = (1, 4, 5, 8)
N32_DECODE_SHAPES = (
    ("gdn_out", 2560, 6144),
    ("mtp_fc", 2560, 2560),
    ("shared_down", 2560, 640),
    ("shared_gate_up", 1280, 2560),
)
N32_DECODE_MS = (1, 7, 16, 28)
SK4_DECODE_SHAPES = (
    ("gdn_out", 2560, 6144),
    ("qsa_out", 2560, 4096),
    ("mtp_fc", 2560, 2560),
    ("shared_down_k5", 2560, 640),
    ("edge_k4", 2560, 512),
    ("shared_gate_up", 1280, 2560),
)
SK4_DECODE_MS = (1, 5, 7, 8)
DEQUANT_BF16_SHAPES = (
    ("in_proj_qkvz", 16384, 2560),
    ("qsa_qkv_idx", 13952, 2560),
    ("gdn_out", 2560, 6144),
    ("qsa_out", 2560, 4096),
    ("mtp_fc", 2560, 2560),
    ("shared_gate_up", 1280, 2560),
    ("padded_n1000_k2560", 1000, 2560),
    ("edge_k16", 128, 16),
    ("edge_k48", 256, 48),
    ("edge_k80_padded", 130, 80),
)
BATCH_DECODE_SK4_SHAPES = (
    ("gdn_out", 2560, 6144),
    ("qsa_out", 2560, 4096),
    ("mtp_fc", 2560, 2560),
    ("shared_down_k5", 2560, 640),
    ("edge_k4", 2560, 512),
    ("shared_gate_up", 1280, 2560),
)
BATCH_DECODE_WIDE_SHAPES = (
    ("in_proj_qkvz", 16384, 2560),
    ("qsa_qkv_idx", 13952, 2560),
    ("padded_n1000", 1000, 2560),
)
BATCH_DECODE_MS = (9, 15, 16, 20, 25, 32, 40, 48, 49, 64)
MAX_M, WIDE_M = 16, 64


def check_quantize_manifest():
    def mock_cubin(_nvcc, source, output, *flags):
        output.write_bytes(" ".join((source.name, *flags)).encode())

    with tempfile.TemporaryDirectory() as tmp, patch(
        "tools.marlin_dense.compile_cubin", side_effect=mock_cubin
    ):
        directory = Path(tmp)
        manifest = build_marlin_dense(directory, nvcc="mock")
        assert len(manifest["kernels"]) == 49
        spec, = [k for k in manifest["kernels"] if k["name"] == QUANTIZE_BF16_ROWS]
        assert spec["entry_symbol"] == QUANTIZE_BF16_ROWS
        assert spec["cubin"] == "repack.cubin"
        assert spec["sha256"] == hashlib.sha256((directory / spec["cubin"]).read_bytes()).hexdigest()
        assert spec["num_warps"] == 4
        assert spec["shared_memory_bytes"] == 0
        assert spec["grid"] == "(N, 1, 1)"
        assert [(arg["name"], arg["type"]) for arg in spec["arguments"]] == [
            ("input", "*bf16"), ("output_q", "*i8"), ("output_scales", "*fp32"),
            ("size_n", "i32"), ("size_k", "i32"),
        ]
        deq, = [k for k in manifest["kernels"] if k["name"] == DEQUANT_BF16]
        assert deq["entry_symbol"] == DEQUANT_BF16
        assert deq["cubin"] == "repack.cubin"
        assert deq["sha256"] == hashlib.sha256((directory / deq["cubin"]).read_bytes()).hexdigest()
        assert deq["num_warps"] == 4
        assert deq["shared_memory_bytes"] == 0
        assert deq["grid"] == "(1, 1, 1)"
        assert [(arg["name"], arg["type"]) for arg in deq["arguments"]] == [
            ("b_q_weight", "*u8"), ("scales", "*bf16"), ("output", "*bf16"),
            ("size_n", "i32"), ("size_k", "i32"), ("size_n_padded", "i32"),
        ]
        unp, = [k for k in manifest["kernels"] if k["name"] == UNPACK_S8]
        assert unp["entry_symbol"] == UNPACK_S8
        assert unp["cubin"] == "repack.cubin"
        assert unp["sha256"] == hashlib.sha256((directory / unp["cubin"]).read_bytes()).hexdigest()
        assert unp["num_warps"] == 4
        assert unp["shared_memory_bytes"] == 0
        assert unp["grid"] == "(1, 1, 1)"
        assert [(arg["name"], arg["type"]) for arg in unp["arguments"]] == [
            ("b_q_weight", "*u8"), ("scales", "*bf16"), ("output_q", "*i8"),
            ("output_scales", "*fp32"), ("size_n", "i32"), ("size_k", "i32"),
            ("size_n_padded", "i32"),
        ]
        rsc, = [k for k in manifest["kernels"] if k["name"] == RESCALE_S32_TO_BF16]
        assert rsc["entry_symbol"] == RESCALE_S32_TO_BF16
        assert rsc["cubin"] == "repack.cubin"
        assert rsc["sha256"] == hashlib.sha256((directory / rsc["cubin"]).read_bytes()).hexdigest()
        assert rsc["num_warps"] == 8
        assert rsc["shared_memory_bytes"] == 0
        assert rsc["grid"] == "(1, 1, 1)"
        assert [(arg["name"], arg["type"]) for arg in rsc["arguments"]] == [
            ("acc", "*i32"), ("sx", "*fp32"), ("sw", "*fp32"), ("output", "*bf16"),
            ("size_m", "i32"), ("size_n", "i32"),
        ]
        by_name = {k["name"]: k for k in manifest["kernels"]}
        for name, thread_k, thread_n, threads, m8, m_blocks, stages in (
            list(FAST_DECODE_GEMM_CONFIGS)
            + list(N32_DECODE_GEMM_CONFIGS)
            + list(SK4_DECODE_GEMM_CONFIGS)
            + list(BATCH_DECODE_GEMM_CONFIGS)
        ):
            entry = by_name[name]
            assert entry["entry_symbol"] == name
            assert entry["cubin"] == ("marlin_dense_m64.cubin" if m_blocks == 4 else "marlin_dense.cubin")
            assert entry["num_warps"] == threads // 32
            assert entry["num_stages"] == stages == 3
            assert entry["shared_memory_bytes"] == kernel_cache_size(
                thread_k, thread_n, m_blocks, stages
            )
            assert entry["constexprs"] == {
                "M_BLOCK_8": 1 if m8 else 0,
                "M_BLOCKS": m_blocks,
                "THREAD_K": thread_k,
                "THREAD_N": thread_n,
                "THREADS": threads,
                "STAGES": stages,
                "PER_CHANNEL": 1,
            }
        for name, k, n, threads, m8, mb, stages in U4_GEMM_CONFIGS:
            spec = by_name[name]
            assert spec["cubin"] == "marlin_dense_w4.cubin"
            assert spec["constexprs"] == dict(M_BLOCK_8=int(m8), M_BLOCKS=mb, THREAD_K=k,
                                              THREAD_N=n, THREADS=threads, STAGES=stages,
                                              PER_CHANNEL=0, GROUP_BLOCKS=8)
            assert spec["shared_memory_bytes"] == kernel_cache_size(k, n, mb, stages, bits=4)
            assert spec["arguments"] == by_name[FAST_DECODE_GEMM_CONFIGS[0][0]]["arguments"]
    source = (ROOT / "kernels/marlin_dense/repack.cu").read_text()
    assert re.search(
        rf'extern "C" __global__ __launch_bounds__\(128\) void {QUANTIZE_BF16_ROWS}\(',
        source,
    )
    assert re.search(
        rf'extern "C" __global__ __launch_bounds__\(128,\s*4\) void {DEQUANT_BF16}\(',
        source,
    )
    assert re.search(
        rf'extern "C" __global__ __launch_bounds__\(128,\s*4\) void {UNPACK_S8}\(',
        source,
    )
    assert re.search(
        rf'extern "C" __global__ __launch_bounds__\(256,\s*4\) void {RESCALE_S32_TO_BF16}\(',
        source,
    )
    dense_source = (ROOT / "kernels/marlin_dense/marlin_dense.cu").read_text()
    for name, *_ in FAST_DECODE_GEMM_CONFIGS:
        assert re.search(rf"MARLIN_DENSE_U8_S3_ENTRY\({name},", dense_source), name
    for name, *_ in N32_DECODE_GEMM_CONFIGS:
        assert re.search(rf"MARLIN_DENSE_U8_N32_S3_ENTRY\({name},", dense_source), name
    for name, *_ in SK4_DECODE_GEMM_CONFIGS:
        assert re.search(rf"MARLIN_DENSE_U8_N64_SK4_S3_ENTRY\({name},", dense_source), name
    for name, *_ in BATCH_DECODE_GEMM_CONFIGS:
        macro = "MARLIN_DENSE_U8_N64_SK4_S3_ENTRY" if name.endswith("_sk4") else "MARLIN_DENSE_U8_S3_ENTRY"
        assert re.search(rf"(?:{macro}\({name},|void {name}\()", dense_source), name
    for name, *_ in U4_GEMM_CONFIGS:
        assert f"MARLIN_DENSE_U4_G128_ENTRY({name}," in dense_source
    # Wave D8: verify m8 dynamic local-array indexing is eliminated (STACK: 0).
    template_source = (ROOT / "kernels/marlin_dense/marlin_template.h").read_text()
    assert "reinterpret_cast<c_scalar_t*>(&frag_s_half2[i])[idx]" not in template_source
    assert "reinterpret_cast<scalar_t*>(&b_bias[0])[(threadIdx.x % 8) / 4]" not in template_source
    assert "reinterpret_cast<scalar_t*>(&s[0])[(threadIdx.x % 8) / 4]" not in template_source
    print(
        "PASS BF16 quant/dequant + Wave Q18 s3 + Wave D5 n32 + Wave D8 sk4 + Wave P1 batch manifest, ABI, and SM80 launch shape",
        flush=True,
    )


class Driver:
    def __init__(self):
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.lib.cuInit(0)
        self.lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p
        ]
        self.lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint]
        self.lib.cuFuncGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p
        ]
        self.lib.cuDeviceGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int
        ]
        self.lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            *([ctypes.c_uint] * 7),  # grid xyz, block xyz, shared bytes
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]

    @staticmethod
    def check(result):
        if result:
            raise RuntimeError(f"CUDA driver error {result}")

    def modules(self, directory):
        modules = {}
        functions = {}
        manifest = json.loads((directory / "manifest.json").read_text())
        for spec in manifest["kernels"]:
            if spec["cubin"] not in modules:
                image = (directory / spec["cubin"]).read_bytes()
                assert hashlib.sha256(image).hexdigest() == spec["sha256"]
                module = ctypes.c_void_p()
                self.check(self.lib.cuModuleLoadData(ctypes.byref(module), image))
                modules[spec["cubin"]] = module
            function = ctypes.c_void_p()
            self.check(self.lib.cuModuleGetFunction(
                ctypes.byref(function), modules[spec["cubin"]], spec["entry_symbol"].encode()
            ))
            functions[spec["name"]] = (spec, function)
        return manifest["kernels"], functions

    def attribute(self, device, attribute):
        value = ctypes.c_int()
        self.check(self.lib.cuDeviceGetAttribute(ctypes.byref(value), attribute, device))
        return value.value

    def func_attribute(self, function, attribute):
        value = ctypes.c_int()
        self.check(self.lib.cuFuncGetAttribute(ctypes.byref(value), attribute, function))
        return value.value

    def launch(self, entry, grid, block, shared, arguments, stream):
        spec, function = entry
        assert len(arguments) == len(spec["arguments"])
        values = []
        for value, argument in zip(arguments, spec["arguments"], strict=True):
            if argument["type"].startswith("*"):
                pointer = value.data_ptr() if isinstance(value, torch.Tensor) else int(value)
                values.append(ctypes.c_uint64(pointer))
            else:
                assert argument["type"] == "i32"
                values.append(ctypes.c_int32(int(value)))
        pointers = (ctypes.c_void_p * len(values))(*[ctypes.addressof(value) for value in values])
        self.check(self.lib.cuLaunchKernel(
            function, *grid, *block, shared, stream, pointers, None
        ))


def launch(driver, functions, name, grid, block, shared, arguments, stream):
    driver.launch(functions[name], grid, (block, 1, 1), shared, arguments, stream)


def padded_n(size_n):
    return (size_n + 127) // 128 * 128


def reference_quantize_rows(bits):
    """Match quantize_w8a16_rows with FP32 division and ties-to-even rounding."""
    import numpy as np

    weight = (bits.astype(np.uint32) << 16).view(np.float32)
    magnitudes = np.abs(weight)
    magnitudes[np.isnan(magnitudes)] = 0.0
    maxima = magnitudes.max(axis=1, initial=np.float32(1e-8))
    scales = maxima / np.float32(127.0)
    with np.errstate(invalid="ignore"):
        quantized = np.rint(weight / scales[:, None])
    np.clip(quantized, -127, 127, out=quantized)
    np.nan_to_num(quantized, copy=False, nan=0.0)
    return quantized.astype(np.int8), scales


def check_quantization(driver, functions, stream, device):
    generator = torch.Generator().manual_seed(20261126)
    shapes = (
        ("gdn_out", 2560, 6144),
        ("in_proj_ba", 96, 2560),
        ("shared_gate_up", 1280, 2560),
        ("shared_down", 2560, 640),
        ("qsa", 13952, 2560),
        ("hc_down", 336, 10240),
        ("hc_up", 10240, 320),
    )

    def check(label, weight, input_offset=0, output_offset=0):
        size_n, size_k = weight.shape
        storage = torch.empty(weight.numel() + input_offset, dtype=torch.bfloat16, device=device)
        weight_gpu = storage[input_offset:].view_as(weight)
        weight_gpu.copy_(weight)
        storage_q = torch.empty(weight.numel() + output_offset, dtype=torch.int8, device=device)
        actual_q = storage_q[output_offset:].view_as(weight)
        actual_scales = torch.empty(size_n, dtype=torch.float32, device=device)
        launch(driver, functions, QUANTIZE_BF16_ROWS, (size_n, 1, 1), 128, 0,
               [weight_gpu, actual_q, actual_scales, size_n, size_k], stream)
        expected_q, expected_scales = reference_quantize_rows(weight.view(torch.int16).numpy())
        assert torch.equal(actual_q.cpu(), torch.from_numpy(expected_q)), f"{label}: int8 mismatch"
        assert torch.equal(actual_scales.cpu().view(torch.int32),
                           torch.from_numpy(expected_scales).view(torch.int32)), \
            f"{label}: FP32 scale bits mismatch"
        print(f"PASS BF16 row quantization {label} [{size_n}, {size_k}]: "
              "exact int8 weights and FP32 scale bits", flush=True)

    for name, size_n, size_k in shapes:
        weights = torch.randn((size_n, size_k), generator=generator)
        weights *= torch.exp2(torch.randint(-40, 40, (size_n, 1), generator=generator).float())
        check(name, weights.to(torch.bfloat16))

    edge = torch.tensor([
        [0.0] * 8,
        [1e-9, -2e-9, 1e-40, -1e-40, 0.0, 0.0, 0.0, 0.0],
        [127.0, 0.5, 1.5, -2.5, -127.0, -0.5, -1.5, 2.5],
        [float("nan"), float("nan"), -1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
        [float("nan")] * 8,
        [float("inf"), -float("inf"), 123.0, -1.0, 0.0, 0.0, 0.0, 0.0],
    ], dtype=torch.bfloat16)
    edge.view(torch.int16)[3, 0] = 0x7f81  # Signaling BF16 NaN.
    check("aligned edges", edge)
    check("unaligned input", edge, input_offset=1)
    check("unaligned output", edge, output_offset=1)
    check("odd row width", edge[:, :7].contiguous())

    # Invalid dimensions (size_n <= 0 or size_k <= 0) must be a clean no-op leaving outputs untouched.
    guard_in = torch.ones(16, dtype=torch.bfloat16, device=device)
    for bad_n, bad_k in ((0, 8), (-1, 8), (2, 0), (2, -1)):
        guard_q = torch.full((16,), 77, dtype=torch.int8, device=device)
        guard_s = torch.full((4,), -123.5, dtype=torch.float32, device=device)
        launch(
            driver, functions, "marlin_dense_quantize_bf16_rows",
            (2, 1, 1), 128, 0, [guard_in, guard_q, guard_s, bad_n, bad_k], stream,
        )
        torch.cuda.synchronize()
        assert torch.all(guard_q == 77), f"invalid ({bad_n}, {bad_k}) modified output_q"
        assert torch.all(guard_s == -123.5), f"invalid ({bad_n}, {bad_k}) modified output_scales"


def repack(driver, functions, weight_i8, scales_f32, sms, stream):
    """The executor's load-time conversion, launched exactly as in
    runtime/src/executor/marlin_dense.rs."""
    size_n, size_k = weight_i8.shape
    padded = padded_n(size_n)
    packed = torch.empty(size_k // 4 * padded, dtype=torch.uint32, device=weight_i8.device)
    weight_out = torch.empty(padded * size_k, dtype=torch.uint8, device=weight_i8.device)
    scales_out = torch.empty(padded, dtype=torch.bfloat16, device=weight_i8.device)
    launch(driver, functions, "marlin_dense_pack_u8",
           ((packed.numel() + 255) // 256, 1, 1), 256, 0,
           [weight_i8, packed, size_n, size_k, padded], stream)
    launch(driver, functions, "marlin_dense_repack_u8", (sms, 1, 1), 256, 8192,
           [packed, weight_out, size_k, padded], stream)
    launch(driver, functions, "marlin_dense_permute_scales",
           ((padded + 255) // 256, 1, 1), 256, 0,
           [scales_f32, scales_out, size_n, padded], stream)
    return packed, weight_out, scales_out, padded


def reference_pack(weight_i8, padded):
    """Transcription of upstream's GPTQ packing: uint8b128 values
    packed four-per-word along K into [K/4, N_padded] int32."""
    size_n, size_k = weight_i8.shape
    biased = torch.full((padded, size_k), 128, dtype=torch.int32, device=weight_i8.device)
    biased[:size_n] = weight_i8.to(torch.int32) + 128
    words = biased.t().reshape(size_k // 4, 4, padded)
    packed = sum(words[:, i] << (8 * i) for i in range(4))
    return packed.to(torch.uint32).contiguous()


def reference_permute_scales(scales_f32, padded):
    """Transcription of marlin_permute_scales(..., group_size=-1) plus
    zero padding: scale_perm_single within each block of 32."""
    perm = []
    for i in range(4):
        perm.extend(2 * i + j for j in (0, 1, 8, 9, 16, 17, 24, 25))
    full = torch.zeros(padded, dtype=torch.float32, device=scales_f32.device)
    full[: scales_f32.shape[0]] = scales_f32
    permuted = full.reshape(-1, 32)[:, perm].reshape(-1)
    return permuted.to(torch.bfloat16)


def check_preprocessing(driver, functions, sms, stream, device):
    torch.manual_seed(20261103)
    for size_n in (QKVZ_N, PAD_N):
        weight = torch.randint(-127, 128, (size_n, K), dtype=torch.int8, device=device)
        scales = torch.rand(size_n, dtype=torch.float32, device=device) * 0.01 + 0.001
        packed, repacked, permuted, padded = repack(driver, functions, weight, scales, sms, stream)
        torch.cuda.synchronize()
        assert torch.equal(packed, reference_pack(weight, padded).flatten()), \
            f"N={size_n}: pack differs from the upstream GPTQ packing"
        assert torch.equal(permuted, reference_permute_scales(scales, padded)), \
            f"N={size_n}: permuted scales differ from marlin_permute_scales"
        # Only the import and the custom-op lookup may be unavailable; a mismatch must fail.
        try:
            from vllm.model_executor.layers.quantization.utils.marlin_utils import (
                marlin_permute_scales,
            )

            upstream_repack = torch.ops._C.gptq_marlin_repack
        except (ImportError, AttributeError, RuntimeError) as error:
            print(f"SKIP upstream byte-exact check N={size_n} ({error}); "
                  "local transcriptions of the packing and permutation passed", flush=True)
            continue
        upstream_repacked = upstream_repack(
            reference_pack(weight, padded).view(torch.int32), K, padded, 8, False
        )
        upstream_scales = marlin_permute_scales(
            scales.to(torch.bfloat16).view(1, size_n) if padded == size_n
            else torch.cat([scales, torch.zeros(padded - size_n, device=device)]).to(torch.bfloat16).view(1, padded),
            K, padded, -1,
        )
        torch.cuda.synchronize()
        assert torch.equal(repacked.view(torch.int32).flatten(), upstream_repacked.flatten()), \
            f"N={size_n}: repack differs from torch.ops._C.gptq_marlin_repack"
        assert torch.equal(permuted, upstream_scales.flatten()), \
            f"N={size_n}: scales differ from vllm marlin_permute_scales"
        print(f"PASS preprocessing N={size_n}: byte-exact vs upstream repack + scale permute",
              flush=True)


GEMM_CONFIGS = [
    ("k128_n128_t256", 128, 128),
    ("k64_n128_t128", 64, 128),
    ("k128_n64_t128", 128, 64),
]
WIDE_GEMM_CONFIGS = [
    ("k64_n256_t256", 64, 256),
    ("k64_n128_t128", 64, 128),
    ("k128_n64_t128", 128, 64),
]


def split_m(prob_m, prob_n, tiles):
    """Transcription of runtime/src/executor/marlin_dense.rs split_m."""
    max_par = 16 * 8 if prob_n <= 4096 else 16
    blocks, offset = [], 0
    while offset < prob_m:
        rest = prob_m - offset
        if tiles == "narrow":
            rows = min(MAX_M, rest)
        else:
            slots = min(rest // WIDE_M, max_par)
            rows = slots * WIDE_M if slots else rest
        blocks.append((offset, rows))
        offset += rows
    return blocks


def choose(functions, prob_m, prob_n, prob_k, sms, max_shared):
    """Transcription of marlin_dense.rs select_config for one call."""
    assert 1 <= prob_m <= WIDE_M or prob_m % WIDE_M == 0, prob_m
    m_blocks = min((prob_m + 15) // 16, 4)
    tile = "m8" if prob_m <= 8 else f"m{16 * m_blocks}"
    configs = GEMM_CONFIGS if m_blocks == 1 else WIDE_GEMM_CONFIGS
    selected = None
    for suffix, thread_k, thread_n in configs:
        name = f"marlin_dense_u8_{tile}_{suffix}"
        spec, _ = functions[name]
        if prob_k % thread_k or prob_n % thread_n:
            continue
        if spec["shared_memory_bytes"] > max_shared - 512:
            continue
        selected = (name, thread_n)
        break
    assert selected is not None
    name, thread_n = selected
    if prob_n // thread_n * ((prob_m + 16 * m_blocks - 1) // (16 * m_blocks)) * 4 <= sms:
        narrow = f"marlin_dense_u8_{tile}_k128_n64_t128"
        if prob_n % 64 == 0 and prob_k % 128 == 0:
            name = narrow
    return name


def marlin_gemm(driver, functions, x, weight, scales, out, tiles, sms, max_shared,
                locks, c_tmp, stream):
    """The executor's launch_marlin_dense_gemm: one call per split block
    with input/output pointers offset by the block's first row."""
    tokens, padded = x.shape[0], out.shape[1]
    names = []
    for offset, rows in split_m(tokens, padded, tiles):
        name = choose(functions, rows, padded, K, sms, max_shared)
        names.append(name)
        launch(driver, functions, name, (sms, 1, 1),
               functions[name][0]["num_warps"] * 32, max_shared,
               [x[offset:].data_ptr(), weight, out[offset:].data_ptr(), c_tmp, weight, c_tmp,
                scales, c_tmp, weight, rows, padded, K, K, locks, 0, 0, 1, max_shared], stream)
    return names


def check_gemm(driver, functions, sms, max_shared, stream, device):
    from kernels.layer0 import dense

    torch.manual_seed(20261104)
    locks = torch.zeros(sms * 4, dtype=torch.int32, device=device)
    c_tmp = torch.empty(sms * WIDE_M * 256, dtype=torch.float32, device=device)
    for spec, function in functions.values():
        if spec["name"].startswith("marlin_dense_u8_"):
            driver.check(driver.lib.cuFuncSetAttribute(function, 8, max_shared))
    for size_n in (QKVZ_N, PAD_N):
        weight = torch.randint(-127, 128, (size_n, K), dtype=torch.int8, device=device)
        scales = torch.rand(size_n, dtype=torch.float32, device=device) * 0.01 + 0.001
        _, marlin_weight, marlin_scales, padded = repack(
            driver, functions, weight, scales, sms, stream
        )
        dequantized = weight.to(torch.float32) * scales.to(torch.bfloat16).to(torch.float32)[:, None]
        for tokens in (*range(1, 6), 16):
            x = (torch.rand(tokens, K, dtype=torch.float32, device=device) - 0.5).to(torch.bfloat16)
            triton_out = torch.empty(tokens, size_n, dtype=torch.bfloat16, device=device)
            dense.w8a16_gemm_kernel[((tokens + 15) // 16, (size_n + 63) // 64)](
                x, weight, scales, triton_out, tokens, size_n, K,
                BLOCK_M=16, BLOCK_N=64, BLOCK_K=128, num_warps=4, num_stages=3,
            )
            marlin_out = torch.full((tokens, padded), float("nan"),
                                    dtype=torch.bfloat16, device=device)
            (name,) = marlin_gemm(driver, functions, x, marlin_weight, marlin_scales,
                                  marlin_out, "narrow", sms, max_shared, locks, c_tmp, stream)
            torch.cuda.synchronize()
            actual = marlin_out[:, :size_n].float()
            # Padded columns carry zero scales, hence exact zeros.
            if padded > size_n:
                assert bool((marlin_out[:, size_n:] == 0).all()), \
                    f"N={size_n} M={tokens}: padded columns are not zero"
            reference = (x.float() @ dequantized.t()).to(torch.bfloat16).float()
            for label, expected in (("triton", triton_out.float()), ("reference", reference)):
                difference = (actual - expected).abs()
                tolerance = 0.02 + 0.02 * expected.abs()
                assert bool((difference <= tolerance).all()), (
                    f"N={size_n} M={tokens} vs {label}: max={difference.max().item():.6g}, "
                    f"failing={int((difference > tolerance).sum())}/{difference.numel()}, "
                    f"max|ref|={expected.abs().max().item():.6g}"
                )
            print(f"PASS gemm N={size_n} (padded {padded}) M={tokens} via {name}: "
                  f"max_abs_vs_triton={(actual - triton_out.float()).abs().max().item():.6g}",
                  flush=True)


def check_close(label, actual, expected, size_n, tokens):
    difference = (actual - expected).abs()
    tolerance = 0.02 + 0.02 * expected.abs()
    assert bool((difference <= tolerance).all()), (
        f"N={size_n} M={tokens} vs {label}: max={difference.max().item():.6g}, "
        f"failing={int((difference > tolerance).sum())}/{difference.numel()}, "
        f"max|ref|={expected.abs().max().item():.6g}"
    )


def check_wide(driver, functions, sms, max_shared, stream, device, bench):
    """Unit SSS: wide tiles vs the narrow split, Triton and the float
    reference at every WIDE_MS row count; then per-M GPU timing."""
    from kernels.layer0 import dense

    torch.manual_seed(20261105)
    locks = torch.zeros(sms * 4, dtype=torch.int32, device=device)
    c_tmp = torch.empty(sms * WIDE_M * 256, dtype=torch.float32, device=device)
    timings = []
    inexact = []
    for size_n in (QKVZ_N, PAD_N, *DRAFT_NS):
        weight = torch.randint(-127, 128, (size_n, K), dtype=torch.int8, device=device)
        scales = torch.rand(size_n, dtype=torch.float32, device=device) * 0.01 + 0.001
        _, marlin_weight, marlin_scales, padded = repack(
            driver, functions, weight, scales, sms, stream
        )
        dequantized = weight.to(torch.float32) * scales.to(torch.bfloat16).to(torch.float32)[:, None]
        for tokens in WIDE_MS:
            x = (torch.rand(tokens, K, dtype=torch.float32, device=device) - 0.5).to(torch.bfloat16)
            outputs, names = {}, {}
            for tiles in ("narrow", "wide"):
                out = torch.full((tokens, padded), float("nan"), dtype=torch.bfloat16, device=device)
                names[tiles] = marlin_gemm(driver, functions, x, marlin_weight, marlin_scales, out,
                                           tiles, sms, max_shared, locks, c_tmp, stream)
                outputs[tiles] = out
            torch.cuda.synchronize()
            narrow, wide = outputs["narrow"], outputs["wide"]
            assert not torch.isnan(wide).any(), f"N={size_n} M={tokens}: wide left rows unwritten"
            if padded > size_n:
                assert bool((wide[:, size_n:] == 0).all()), \
                    f"N={size_n} M={tokens}: padded columns are not zero"
            different = int((wide != narrow).sum())
            max_vs_narrow = (wide.float() - narrow.float()).abs().max().item()
            if different:
                inexact.append((size_n, tokens, different, max_vs_narrow))
            actual = wide[:, :size_n].float()
            check_close("narrow", actual, narrow[:, :size_n].float(), size_n, tokens)
            triton_out = torch.empty(tokens, size_n, dtype=torch.bfloat16, device=device)
            dense.w8a16_gemm_kernel[((tokens + 15) // 16, (size_n + 63) // 64)](
                x, weight, scales, triton_out, tokens, size_n, K,
                BLOCK_M=16, BLOCK_N=64, BLOCK_K=128, num_warps=4, num_stages=3,
            )
            reference = (x.float() @ dequantized.t()).to(torch.bfloat16).float()
            check_close("triton", actual, triton_out.float(), size_n, tokens)
            check_close("reference", actual, reference, size_n, tokens)
            print(f"PASS wide N={size_n} (padded {padded}) M={tokens}: "
                  f"{len(names['narrow'])} narrow calls -> {'+'.join(names['wide'])}; "
                  f"vs narrow differing={different}/{wide.numel()} max_abs={max_vs_narrow:.6g}; "
                  f"max_abs_vs_triton={(actual - triton_out.float()).abs().max().item():.6g}",
                  flush=True)
            if bench and size_n in (QKVZ_N, DRAFT_NS[0]):
                row = [size_n, tokens]
                for tiles in ("narrow", "wide"):
                    out = outputs[tiles]
                    run = lambda: marlin_gemm(driver, functions, x, marlin_weight, marlin_scales,
                                              out, tiles, sms, max_shared, locks, c_tmp, stream)
                    for _ in range(5):
                        run()
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(bench):
                        run()
                    end.record()
                    end.synchronize()
                    row.append(start.elapsed_time(end) * 1000 / bench)
                timings.append(row)
        del weight, marlin_weight, dequantized
        torch.cuda.empty_cache()
    if inexact:
        print("NOTE wide is not bit-identical to narrow at (N, M, differing, max_abs): "
              f"{inexact}; all within the 0.02 + 0.02|ref| W8A16 tolerance", flush=True)
    else:
        print("PASS wide is bit-identical to the narrow split at every N and M", flush=True)
    if timings:
        print(f"\n| N | M | narrow us | wide us | wide/narrow |  ({bench} reps, CUDA events)")
        print("|---|---|---|---|---|")
        for size_n, tokens, narrow_us, wide_us in timings:
            print(f"| {size_n} | {tokens} | {narrow_us:.1f} | {wide_us:.1f} | "
                  f"{wide_us / narrow_us:.3f} |", flush=True)


def check_fast_decode(driver, functions, sms, max_shared, stream, device):
    """Wave Q18: verify all 4 three-stage m8 decode tiles on Qwen shapes with
    multi-CTA grids (sms * 2, sms * 3, sms * 4) and exact shared_memory_bytes."""
    torch.manual_seed(20261127)
    locks = torch.zeros(sms * 4, dtype=torch.int32, device=device)
    c_tmp = torch.empty(sms * 4 * MAX_M * 256, dtype=torch.float32, device=device)
    for name, _, _, _, _, _, _ in FAST_DECODE_GEMM_CONFIGS:
        spec, function = functions[name]
        shared = spec["shared_memory_bytes"]
        if shared > 48 * 1024:
            driver.check(driver.lib.cuFuncSetAttribute(function, 8, shared))
    for label, size_n, size_k in FAST_DECODE_SHAPES:
        weight = torch.randint(-127, 128, (size_n, size_k), dtype=torch.int8, device=device)
        scales = torch.rand(size_n, dtype=torch.float32, device=device) * 0.01 + 0.001
        _, marlin_weight, marlin_scales, padded = repack(
            driver, functions, weight, scales, sms, stream
        )
        dequantized = weight.to(torch.float32) * scales.to(torch.bfloat16).to(torch.float32)[:, None]
        for tokens in FAST_DECODE_MS:
            x = (torch.rand(tokens, size_k, dtype=torch.float32, device=device) - 0.5).to(
                torch.bfloat16
            )
            reference = (x.float() @ dequantized.t()).to(torch.bfloat16).float()
            for name, thread_k, thread_n, threads, _, _, _ in FAST_DECODE_GEMM_CONFIGS:
                if padded % thread_n != 0 or size_k % thread_k != 0:
                    continue
                spec, _ = functions[name]
                shared = spec["shared_memory_bytes"]
                max_allow = min(4, max_shared // (shared + 1536))
                assert max_allow >= 2, f"{name}: smem {shared} does not fit >=2 CTAs/SM"
                for allow in range(2, max_allow + 1):
                    out = torch.full(
                        (tokens, padded), float("nan"), dtype=torch.bfloat16, device=device
                    )
                    launch(
                        driver,
                        functions,
                        name,
                        (sms * allow, 1, 1),
                        threads,
                        shared,
                        [
                            x.data_ptr(), marlin_weight, out.data_ptr(), c_tmp,
                            marlin_weight, c_tmp, marlin_scales, c_tmp, marlin_weight,
                            tokens, padded, size_k, size_k, locks, 0, 0, 1, shared,
                        ],
                        stream,
                    )
                    torch.cuda.synchronize()
                    assert not torch.isnan(out).any(), (
                        f"{name} {label} [{size_n},{size_k}] M={tokens} allow={allow}: NaN output"
                    )
                    assert bool((locks == 0).all()), (
                        f"{name} {label} [{size_n},{size_k}] M={tokens} allow={allow}: locks not reset"
                    )
                    actual = out[:, :size_n].float()
                    check_close(f"{name}@allow={allow}", actual, reference, size_n, tokens)
            print(
                f"PASS fast-decode s3 {label} [{size_n}, {size_k}] M={tokens}: "
                f"multi-CTA exact-smem parity vs float reference",
                flush=True,
            )
        del weight, marlin_weight, dequantized
        torch.cuda.empty_cache()


def check_n32_decode(driver, functions, sms, max_shared, stream, device, bench):
    """Wave D5: verify zero-lock N=32 3-stage decode/absorb tiles on narrow-N Qwen shapes
    at M=1,7,16,28 against float reference and k128_n64 baselines, plus optional timing."""
    torch.manual_seed(20261128)
    locks = torch.zeros(sms * 4, dtype=torch.int32, device=device)
    c_tmp = torch.empty(sms * 4 * MAX_M * 256, dtype=torch.float32, device=device)
    timings = []
    for label, size_n, size_k in N32_DECODE_SHAPES:
        weight = torch.randint(-127, 128, (size_n, size_k), dtype=torch.int8, device=device)
        scales = torch.rand(size_n, dtype=torch.float32, device=device) * 0.01 + 0.001
        _, marlin_weight, marlin_scales, padded = repack(
            driver, functions, weight, scales, sms, stream
        )
        dequantized = weight.to(torch.float32) * scales.to(torch.bfloat16).to(torch.float32)[:, None]
        for tokens in N32_DECODE_MS:
            x = (torch.rand(tokens, size_k, dtype=torch.float32, device=device) - 0.5).to(
                torch.bfloat16
            )
            reference = (x.float() @ dequantized.t()).to(torch.bfloat16).float()
            if tokens <= 8:
                n32_name = "marlin_dense_u8_m8_k128_n32_t128_s3"
                base_name = "marlin_dense_u8_m8_k128_n64_t128_s3"
            elif tokens <= 16:
                n32_name = "marlin_dense_u8_m16_k128_n32_t128_s3"
                base_name = "marlin_dense_u8_m16_k128_n64_t128"
            else:
                n32_name = "marlin_dense_u8_m32_k128_n32_t128_s3"
                base_name = "marlin_dense_u8_m32_k128_n64_t128"

            n32_spec, _ = functions[n32_name]
            n32_shared = n32_spec["shared_memory_bytes"]
            n32_grid = padded // 32
            n32_out = torch.full((tokens, padded), float("nan"), dtype=torch.bfloat16, device=device)
            launch(
                driver,
                functions,
                n32_name,
                (n32_grid, 1, 1),
                128,
                n32_shared,
                [
                    x.data_ptr(), marlin_weight, n32_out.data_ptr(), c_tmp,
                    marlin_weight, c_tmp, marlin_scales, c_tmp, marlin_weight,
                    tokens, padded, size_k, size_k, locks, 0, 0, 1, n32_shared,
                ],
                stream,
            )

            base_spec, _ = functions[base_name]
            base_shared = base_spec["shared_memory_bytes"] if base_name.endswith("_s3") else max_shared
            base_out = torch.full((tokens, padded), float("nan"), dtype=torch.bfloat16, device=device)
            launch(
                driver,
                functions,
                base_name,
                (sms, 1, 1),
                128,
                base_shared,
                [
                    x.data_ptr(), marlin_weight, base_out.data_ptr(), c_tmp,
                    marlin_weight, c_tmp, marlin_scales, c_tmp, marlin_weight,
                    tokens, padded, size_k, size_k, locks, 0, 0, 1, base_shared,
                ],
                stream,
            )
            torch.cuda.synchronize()
            assert not torch.isnan(n32_out).any(), f"{n32_name} {label} M={tokens}: NaN output"
            assert bool((locks == 0).all()), f"{n32_name} {label} M={tokens}: locks modified"
            actual = n32_out[:, :size_n].float()
            check_close(f"{n32_name}@ref", actual, reference, size_n, tokens)
            check_close(f"{n32_name}@base", actual, base_out[:, :size_n].float(), size_n, tokens)
            max_vs_base = (actual - base_out[:, :size_n].float()).abs().max().item()
            print(
                f"PASS n32 {label} [{size_n}, {size_k}] M={tokens} via {n32_name} "
                f"(grid={n32_grid}, smem={n32_shared}): max_abs_vs_{base_name}={max_vs_base:.6g}",
                flush=True,
            )
            if bench and label in ("gdn_out", "mtp_fc"):
                def time_kernel(kname, kgrid, kshared, kout):
                    for _ in range(5):
                        launch(
                            driver, functions, kname, (kgrid, 1, 1), 128, kshared,
                            [
                                x.data_ptr(), marlin_weight, kout.data_ptr(), c_tmp,
                                marlin_weight, c_tmp, marlin_scales, c_tmp, marlin_weight,
                                tokens, padded, size_k, size_k, locks, 0, 0, 1, kshared,
                            ],
                            stream,
                        )
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(bench):
                        launch(
                            driver, functions, kname, (kgrid, 1, 1), 128, kshared,
                            [
                                x.data_ptr(), marlin_weight, kout.data_ptr(), c_tmp,
                                marlin_weight, c_tmp, marlin_scales, c_tmp, marlin_weight,
                                tokens, padded, size_k, size_k, locks, 0, 0, 1, kshared,
                            ],
                            stream,
                        )
                    end.record()
                    end.synchronize()
                    return start.elapsed_time(end) * 1000 / bench

                base_us = time_kernel(base_name, sms, base_shared, base_out)
                n32_us = time_kernel(n32_name, n32_grid, n32_shared, n32_out)
                timings.append((label, size_n, size_k, tokens, base_name, base_us, n32_name, n32_us))
        del weight, marlin_weight, dequantized
        torch.cuda.empty_cache()
    if timings:
        print(f"\n| shape | M | baseline | base us | n32 | n32 us | n32/base | ({bench} reps)")
        print("|---|---|---|---|---|---|---|")
        for label, size_n, size_k, tokens, base_name, base_us, n32_name, n32_us in timings:
            print(
                f"| {label} [{size_n},{size_k}] | {tokens} | {base_name} | {base_us:.1f} | "
                f"{n32_name} | {n32_us:.1f} | {n32_us / base_us:.3f} |",
                flush=True,
            )


def check_sk4_decode(driver, functions, sms, max_shared, stream, device, bench):
    """Wave D8: verify coalesced N=64 parallel self-cleaning Split-K=4 3-stage m8
    decode kernel on narrow-N Qwen shapes (gdn_out, qsa_out, mtp_fc, plus k_tiles=4,5
    edge cases) at M=1,5,7,8 against float reference, k128_n64_t128, and k128_n64_t128_s3,
    checking bit-exact determinism, self-cleaning locks, and microbench."""
    torch.manual_seed(20261129)
    locks = torch.zeros(sms * 4, dtype=torch.int32, device=device)
    c_tmp = torch.empty(sms * 4 * MAX_M * 256, dtype=torch.float32, device=device)
    sk4_name = "marlin_dense_u8_m8_k128_n64_t128_s3_sk4"
    s4_name = "marlin_dense_u8_m8_k128_n64_t128"
    s3_name = "marlin_dense_u8_m8_k128_n64_t128_s3"
    sk4_shared = functions[sk4_name][0]["shared_memory_bytes"]
    s3_shared = functions[s3_name][0]["shared_memory_bytes"]
    timings = []
    for label, size_n, size_k in SK4_DECODE_SHAPES:
        weight = torch.randint(-127, 128, (size_n, size_k), dtype=torch.int8, device=device)
        scales = torch.rand(size_n, dtype=torch.float32, device=device) * 0.01 + 0.001
        _, marlin_weight, marlin_scales, padded = repack(
            driver, functions, weight, scales, sms, stream
        )
        dequantized = weight.to(torch.float32) * scales.to(torch.bfloat16).to(torch.float32)[:, None]
        sk4_grid = (padded // 64) * 4
        assert (padded // 64) * 4 * 8 * 64 <= c_tmp.numel()
        assert (padded // 64) <= locks.numel()
        for tokens in SK4_DECODE_MS:
            x = (torch.rand(tokens, size_k, dtype=torch.float32, device=device) - 0.5).to(
                torch.bfloat16
            )
            reference = (x.float() @ dequantized.t()).to(torch.bfloat16).float()

            sk4_out = torch.full((tokens, padded), float("nan"), dtype=torch.bfloat16, device=device)
            sk4_out2 = torch.full((tokens, padded), float("nan"), dtype=torch.bfloat16, device=device)
            s4_out = torch.full((tokens, padded), float("nan"), dtype=torch.bfloat16, device=device)
            s3_out = torch.full((tokens, padded), float("nan"), dtype=torch.bfloat16, device=device)

            def run_once(kname, kgrid, kshared, kout):
                launch(
                    driver,
                    functions,
                    kname,
                    (kgrid, 1, 1),
                    128,
                    kshared,
                    [
                        x.data_ptr(), marlin_weight, kout.data_ptr(), c_tmp,
                        marlin_weight, c_tmp, marlin_scales, c_tmp, marlin_weight,
                        tokens, padded, size_k, size_k, locks, 0, 0, 1, kshared,
                    ],
                    stream,
                )

            run_once(sk4_name, sk4_grid, sk4_shared, sk4_out)
            torch.cuda.synchronize()
            assert bool((locks == 0).all()), f"{sk4_name} {label} M={tokens}: locks not self-cleaned"
            run_once(sk4_name, sk4_grid, sk4_shared, sk4_out2)
            run_once(s4_name, sms, max_shared, s4_out)
            run_once(s3_name, sms, s3_shared, s3_out)
            torch.cuda.synchronize()

            assert not torch.isnan(sk4_out).any(), f"{sk4_name} {label} M={tokens}: NaN output"
            assert bool((locks == 0).all()), f"{sk4_name} {label} M={tokens}: locks not zero after repeat"
            assert torch.equal(sk4_out, sk4_out2), (
                f"{sk4_name} {label} M={tokens}: non-deterministic output across back-to-back launches"
            )
            actual = sk4_out[:, :size_n].float()
            check_close(f"{sk4_name}@ref", actual, reference, size_n, tokens)
            check_close(f"{sk4_name}@s4", actual, s4_out[:, :size_n].float(), size_n, tokens)
            check_close(f"{sk4_name}@s3", actual, s3_out[:, :size_n].float(), size_n, tokens)
            max_vs_s4 = (actual - s4_out[:, :size_n].float()).abs().max().item()
            max_vs_s3 = (actual - s3_out[:, :size_n].float()).abs().max().item()
            print(
                f"PASS sk4 {label} [{size_n}, {size_k}] M={tokens} (grid={sk4_grid}, smem={sk4_shared}): "
                f"bit-exact repeat, locks=0, max_vs_s4={max_vs_s4:.6g}, max_vs_s3={max_vs_s3:.6g}",
                flush=True,
            )
            if bench and label in ("gdn_out", "qsa_out", "mtp_fc"):
                def time_kernel(kname, kgrid, kshared, kout):
                    for _ in range(5):
                        run_once(kname, kgrid, kshared, kout)
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(bench):
                        run_once(kname, kgrid, kshared, kout)
                    end.record()
                    end.synchronize()
                    return start.elapsed_time(end) * 1000 / bench

                s4_us = time_kernel(s4_name, sms, max_shared, s4_out)
                s3_us = time_kernel(s3_name, sms, s3_shared, s3_out)
                sk4_us = time_kernel(sk4_name, sk4_grid, sk4_shared, sk4_out)
                timings.append((label, size_n, size_k, tokens, s4_us, s3_us, sk4_us))
        del weight, marlin_weight, dequantized
        torch.cuda.empty_cache()
    if timings:
        print(
            f"\n| shape | M | s4 (k128_n64) us | s3 us | sk4 (160 CTA) us | sk4/s4 | sk4/s3 | ({bench} reps)"
        )
        print("|---|---|---|---|---|---|---|")
        for label, size_n, size_k, tokens, s4_us, s3_us, sk4_us in timings:
            print(
                f"| {label} [{size_n},{size_k}] | {tokens} | {s4_us:.1f} | {s3_us:.1f} | "
                f"{sk4_us:.1f} | {sk4_us / s4_us:.3f} | {sk4_us / s3_us:.3f} |",
                flush=True,
            )


def check_p1_zero_spills(driver, functions):
    """Check local memory use on all P1, V4A, and V4B entry points on the device."""
    cu_func_attribute_local_size_bytes = 3
    cu_func_attribute_num_regs = 4
    names = [
        DEQUANT_BF16, UNPACK_S8, RESCALE_S32_TO_BF16,
        QUANTIZE_U4, QUANTIZE_GATHER_U4, REPACK_U4, DEQUANT_U4,
    ]
    names += [cfg[0] for cfg in BATCH_DECODE_GEMM_CONFIGS + U4_GEMM_CONFIGS]
    for name in names:
        _, function = functions[name]
        local_bytes = driver.func_attribute(function, cu_func_attribute_local_size_bytes)
        num_regs = driver.func_attribute(function, cu_func_attribute_num_regs)
        assert local_bytes == 0, f"{name}: non-zero local spills/stack ({local_bytes} B)"
        print(
            f"PASS zero-spill {name}: LOCAL_SIZE_BYTES=0, NUM_REGS={num_regs}",
            flush=True,
        )


def check_dequant_bf16(driver, functions, sms, stream, device, bench):
    """Wave P1a: verify marlin_dense_dequant_bf16_cuda is 0-ULP bit-exact vs
    (weight_i8 * scales_bf16).to(bf16) across all 6 Qwen shapes + padded/odd K
    shapes, matches torch.matmul at M=512, respects invalid-dim no-op guards,
    and reports HBM throughput."""
    torch.manual_seed(20261130)
    timings = []
    for label, size_n, size_k in DEQUANT_BF16_SHAPES:
        weight = torch.randint(-127, 128, (size_n, size_k), dtype=torch.int8, device=device)
        scales = torch.rand(size_n, dtype=torch.float32, device=device) * 0.01 + 0.001
        _, marlin_weight, marlin_scales, padded = repack(
            driver, functions, weight, scales, sms, stream
        )
        out_bf16 = torch.full((size_n, size_k), float("nan"), dtype=torch.bfloat16, device=device)
        grid = (padded // 64, (size_k + 63) // 64, 1)
        launch(
            driver,
            functions,
            DEQUANT_BF16,
            grid,
            128,
            0,
            [marlin_weight, marlin_scales, out_bf16, size_n, size_k, padded],
            stream,
        )
        torch.cuda.synchronize()
        expected_bf16 = (
            weight.to(torch.float32) * scales.to(torch.bfloat16).to(torch.float32)[:, None]
        ).to(torch.bfloat16)
        assert not torch.isnan(out_bf16).any(), f"{label}: NaN output"
        assert torch.equal(out_bf16.view(torch.int16), expected_bf16.view(torch.int16)), (
            f"dequant {label} [{size_n},{size_k}] (padded {padded}): BF16 bit mismatch "
            f"(max_abs={(out_bf16.float() - expected_bf16.float()).abs().max().item():.6g})"
        )
        # Verify dequant + torch.matmul parity at M=512 (the prefill threshold).
        if size_k >= 64:
            x = (torch.rand(512, size_k, dtype=torch.float32, device=device) - 0.5).to(
                torch.bfloat16
            )
            mm_actual = torch.matmul(x, out_bf16.t())
            mm_expected = torch.matmul(x, expected_bf16.t())
            assert torch.equal(mm_actual.view(torch.int16), mm_expected.view(torch.int16)), (
                f"dequant+matmul {label} M=512: mismatch vs reference BF16 weight"
            )
        print(
            f"PASS dequant_bf16 {label} [{size_n}, {size_k}] (padded {padded}, grid={grid}): "
            "0-ULP bit-exact BF16 + M=512 matmul exact",
            flush=True,
        )
        if bench and label in ("in_proj_qkvz", "qsa_qkv_idx", "gdn_out", "qsa_out", "mtp_fc"):
            for _ in range(5):
                launch(
                    driver, functions, DEQUANT_BF16, grid, 128, 0,
                    [marlin_weight, marlin_scales, out_bf16, size_n, size_k, padded], stream,
                )
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(bench):
                launch(
                    driver, functions, DEQUANT_BF16, grid, 128, 0,
                    [marlin_weight, marlin_scales, out_bf16, size_n, size_k, padded], stream,
                )
            end.record()
            end.synchronize()
            us = start.elapsed_time(end) * 1000 / bench
            bytes_moved = padded * size_k + padded * 2 + size_n * size_k * 2
            gbps = bytes_moved / (us * 1e-6) / 1e9
            timings.append((label, size_n, size_k, us, gbps))
        del weight, marlin_weight, out_bf16, expected_bf16
        torch.cuda.empty_cache()

    # Invalid dimensions must be clean no-ops leaving output untouched.
    dummy_w = torch.zeros(128 * 16, dtype=torch.uint8, device=device)
    dummy_s = torch.zeros(128, dtype=torch.bfloat16, device=device)
    for bad_n, bad_k, bad_pad in (
        (0, 16, 128), (-1, 16, 128), (64, 0, 128), (64, 24, 128), (129, 16, 128), (64, 16, 96)
    ):
        guard = torch.full((128, 16), 3.5, dtype=torch.bfloat16, device=device)
        launch(
            driver, functions, DEQUANT_BF16, (2, 1, 1), 128, 0,
            [dummy_w, dummy_s, guard, bad_n, bad_k, bad_pad], stream,
        )
        torch.cuda.synchronize()
        assert torch.all(guard == 3.5), f"invalid ({bad_n}, {bad_k}, {bad_pad}) modified output"

    if timings:
        print(f"\n| shape | dequant us | HBM GB/s | ({bench} reps)")
        print("|---|---|---|")
        for label, size_n, size_k, us, gbps in timings:
            print(f"| {label} [{size_n},{size_k}] | {us:.1f} | {gbps:.1f} |", flush=True)


def check_batch_decode(driver, functions, sms, max_shared, stream, device, bench):
    """Exercise U8 batch tiles for M=9..64 on narrow, wide and padded Qwen shapes."""
    torch.manual_seed(20261201)
    locks = torch.zeros(sms * 4, dtype=torch.int32, device=device)
    c_tmp = torch.empty(sms * WIDE_M * 256, dtype=torch.float32, device=device)
    for name, *_ in BATCH_DECODE_GEMM_CONFIGS:
        spec, function = functions[name]
        shared = spec["shared_memory_bytes"]
        if shared > 48 * 1024:
            driver.check(driver.lib.cuFuncSetAttribute(function, 8, shared))

    def run_gemm(kname, kgrid, kshared, x, w, s, out, tokens, padded, size_k):
        threads = functions[kname][0]["num_warps"] * 32
        launch(
            driver,
            functions,
            kname,
            (kgrid, 1, 1),
            threads,
            kshared,
            [
                x.data_ptr(), w, out.data_ptr(), c_tmp,
                w, c_tmp, s, c_tmp, w,
                tokens, padded, size_k, size_k, locks, 0, 0, 1, kshared,
            ],
            stream,
        )

    timings = []
    # Narrow-N Split-K=4 tiles.
    for label, size_n, size_k in BATCH_DECODE_SK4_SHAPES:
        weight = torch.randint(-127, 128, (size_n, size_k), dtype=torch.int8, device=device)
        scales = torch.rand(size_n, dtype=torch.float32, device=device) * 0.01 + 0.001
        _, marlin_weight, marlin_scales, padded = repack(
            driver, functions, weight, scales, sms, stream
        )
        dequantized = weight.to(torch.float32) * scales.to(torch.bfloat16).to(torch.float32)[:, None]
        sk4_grid = (padded // 64) * 4
        for tokens in BATCH_DECODE_MS:
            tile = f"m{16 * ((tokens + 15) // 16)}"
            m_blocks = (tokens + 15) // 16
            sk4_name = f"marlin_dense_u8_{tile}_k128_n64_t128_s3_sk4"
            base_name = f"marlin_dense_u8_{tile}_k128_n64_t128"
            sk4_shared = functions[sk4_name][0]["shared_memory_bytes"]
            assert (padded // 64) * 4 * (16 * m_blocks) * 64 <= c_tmp.numel()
            assert (padded // 64) <= locks.numel()

            x = (torch.rand(tokens, size_k, dtype=torch.float32, device=device) - 0.5).to(
                torch.bfloat16
            )
            reference = (x.float() @ dequantized.t()).to(torch.bfloat16).float()
            out1 = torch.full((tokens, padded), float("nan"), dtype=torch.bfloat16, device=device)
            out2 = torch.full((tokens, padded), float("nan"), dtype=torch.bfloat16, device=device)
            base_out = torch.full((tokens, padded), float("nan"), dtype=torch.bfloat16, device=device)

            run_gemm(sk4_name, sk4_grid, sk4_shared, x, marlin_weight, marlin_scales, out1, tokens, padded, size_k)
            torch.cuda.synchronize()
            assert bool((locks == 0).all()), f"{sk4_name} {label} M={tokens}: locks not reset"
            run_gemm(sk4_name, sk4_grid, sk4_shared, x, marlin_weight, marlin_scales, out2, tokens, padded, size_k)
            run_gemm(base_name, sms, max_shared, x, marlin_weight, marlin_scales, base_out, tokens, padded, size_k)
            torch.cuda.synchronize()

            assert not torch.isnan(out1).any(), f"{sk4_name} {label} M={tokens}: NaN output"
            assert bool((locks == 0).all()), f"{sk4_name} {label} M={tokens}: locks not zero after repeat"
            assert torch.equal(out1, out2), f"{sk4_name} {label} M={tokens}: non-deterministic repeat"
            actual = out1[:, :size_n].float()
            check_close(f"{sk4_name}@ref", actual, reference, size_n, tokens)
            check_close(f"{sk4_name}@base", actual, base_out[:, :size_n].float(), size_n, tokens)
            print(
                f"PASS batch-sk4 {label} [{size_n},{size_k}] M={tokens} via {sk4_name} "
                f"(grid={sk4_grid}, smem={sk4_shared}): bit-exact repeat, locks=0",
                flush=True,
            )
            if bench and label == "gdn_out" and tokens in (15, 20, 40, 64):
                def time_one(kname, kgrid, kshared, kout):
                    for _ in range(5):
                        run_gemm(kname, kgrid, kshared, x, marlin_weight, marlin_scales, kout, tokens, padded, size_k)
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(bench):
                        run_gemm(kname, kgrid, kshared, x, marlin_weight, marlin_scales, kout, tokens, padded, size_k)
                    end.record()
                    end.synchronize()
                    return start.elapsed_time(end) * 1000 / bench

                b_us = time_one(base_name, sms, max_shared, base_out)
                p_us = time_one(sk4_name, sk4_grid, sk4_shared, out1)
                timings.append((label, tokens, base_name, b_us, sk4_name, p_us))
        del weight, marlin_weight, dequantized
        torch.cuda.empty_cache()

    # Wide and padded N, including the m64 three-stage tile.
    for label, size_n, size_k in BATCH_DECODE_WIDE_SHAPES:
        weight = torch.randint(-127, 128, (size_n, size_k), dtype=torch.int8, device=device)
        scales = torch.rand(size_n, dtype=torch.float32, device=device) * 0.01 + 0.001
        _, marlin_weight, marlin_scales, padded = repack(
            driver, functions, weight, scales, sms, stream
        )
        dequantized = weight.to(torch.float32) * scales.to(torch.bfloat16).to(torch.float32)[:, None]
        n_tiles = padded // 128
        for tokens in BATCH_DECODE_MS:
            if tokens <= 16:
                kname = "marlin_dense_u8_m16_k64_n128_t128_s3"
                base_name = "marlin_dense_u8_m16_k128_n128_t256"
            elif tokens <= 32:
                kname = "marlin_dense_u8_m32_k64_n128_t128_s3"
                base_name = "marlin_dense_u8_m32_k64_n256_t256" if padded % 256 == 0 else "marlin_dense_u8_m32_k64_n128_t128"
            elif tokens <= 48:
                kname = "marlin_dense_u8_m48_k64_n128_t128_s3"
                base_name = "marlin_dense_u8_m48_k64_n256_t256" if padded % 256 == 0 else "marlin_dense_u8_m48_k64_n128_t128"
            else:
                kname = "marlin_dense_u8_m64_k64_n128_t128_s3"
                base_name = "marlin_dense_u8_m64_k64_n128_t128"
            kshared = functions[kname][0]["shared_memory_bytes"]
            kgrid = n_tiles if n_tiles >= sms else sms
            x = (torch.rand(tokens, size_k, dtype=torch.float32, device=device) - 0.5).to(
                torch.bfloat16
            )
            reference = (x.float() @ dequantized.t()).to(torch.bfloat16).float()
            out = torch.full((tokens, padded), float("nan"), dtype=torch.bfloat16, device=device)
            base_out = torch.full((tokens, padded), float("nan"), dtype=torch.bfloat16, device=device)
            run_gemm(kname, kgrid, kshared, x, marlin_weight, marlin_scales, out, tokens, padded, size_k)
            run_gemm(base_name, sms, max_shared, x, marlin_weight, marlin_scales, base_out, tokens, padded, size_k)
            torch.cuda.synchronize()
            assert not torch.isnan(out).any(), f"{kname} {label} M={tokens}: NaN output"
            assert bool((locks == 0).all()), f"{kname} {label} M={tokens}: locks not reset"
            if padded > size_n:
                assert bool((out[:, size_n:] == 0).all()), f"{kname} {label} M={tokens}: padded cols nonzero"
            actual = out[:, :size_n].float()
            check_close(f"{kname}@ref", actual, reference, size_n, tokens)
            check_close(f"{kname}@base", actual, base_out[:, :size_n].float(), size_n, tokens)
            print(
                f"PASS batch-s3 {label} [{size_n},{size_k}] M={tokens} via {kname} "
                f"(grid={kgrid}, smem={kshared})",
                flush=True,
            )
            if bench and label in ("in_proj_qkvz", "qsa_qkv_idx") and tokens in (15, 20, 40, 64):
                def time_one(kn, kg, ks, ko):
                    for _ in range(5):
                        run_gemm(kn, kg, ks, x, marlin_weight, marlin_scales, ko, tokens, padded, size_k)
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(bench):
                        run_gemm(kn, kg, ks, x, marlin_weight, marlin_scales, ko, tokens, padded, size_k)
                    end.record()
                    end.synchronize()
                    return start.elapsed_time(end) * 1000 / bench

                b_us = time_one(base_name, sms, max_shared, base_out)
                p_us = time_one(kname, kgrid, kshared, out)
                timings.append((label, tokens, base_name, b_us, kname, p_us))
        del weight, marlin_weight, dequantized
        torch.cuda.empty_cache()

    if timings:
        print(f"\n| shape | M | baseline | base us | batch_decode | batch us | ratio | ({bench} reps)")
        print("|---|---|---|---|---|---|---|")
        for label, tokens, base_name, b_us, kname, p_us in timings:
            print(
                f"| {label} | {tokens} | {base_name} | {b_us:.1f} | {kname} | {p_us:.1f} | {p_us / b_us:.3f} |",
                flush=True,
            )


def bf16_bits(values):
    """Round finite float32 values to nearest, ties to even."""
    import numpy as np

    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def reference_u4(input_bits):
    """Independent NumPy oracle for GPTQ words, Marlin tiles, scales and BF16 weights."""
    import numpy as np

    rows, k = input_bits.shape
    assert rows > 0 and k > 0 and k % 128 == 0
    padded = padded_n(rows)
    src = (input_bits.astype(np.uint32) << 16).view(np.float32).reshape(rows, -1, 128)
    maxima = np.fmax.reduce(np.abs(src), axis=2, initial=np.float32(1e-8))
    scale_bits = bf16_bits(maxima / np.float32(7))
    scales = (scale_bits.astype(np.uint32) << 16).view(np.float32)
    q = np.full((padded, k), 8, dtype=np.uint32)
    with np.errstate(invalid="ignore"):
        signed = np.nan_to_num(np.rint(src / scales[:, :, None]), nan=0).clip(-7, 7)
        dequant = bf16_bits(signed * scales[:, :, None]).reshape(rows, k)
    q[:rows] = (signed + 8).reshape(rows, k).astype(np.uint32)
    shifts = np.arange(8, dtype=np.uint32) * 4
    packed = np.bitwise_or.reduce(q.reshape(padded, -1, 8) << shifts, axis=2).T
    # Each physical word is one lane of one warp in a 16 K by 64 N tile.
    physical = np.arange(128)
    lane, warp = physical // 4, physical % 4
    k0, n0 = lane % 4 * 2, warp * 16 + lane // 4
    tiles = q.reshape(padded // 64, 64, k // 16, 16).transpose(2, 0, 1, 3)
    tiled = np.zeros((k // 16, padded // 64, 128), dtype=np.uint32)
    for i, (dk, dn) in enumerate(((0, 0), (8, 0), (0, 8), (8, 8),
                                  (1, 0), (9, 0), (1, 8), (9, 8))):
        tiled |= tiles[:, :, n0 + dn, k0 + dk] << (4 * i)
    per_group = np.zeros((k // 128, padded), dtype=np.uint16)
    per_group[:, :rows] = scale_bits.T
    permuted = per_group.reshape(k // 128, -1, 8, 8).swapaxes(2, 3).reshape(k // 128, padded)
    return packed, tiled, permuted, (dequant.astype(np.uint32) << 16).view(np.float32)


def prepare_u4(driver, functions, weight, sms, stream, ids=None):
    rows, k = weight.shape
    if ids is not None:
        rows = ids.numel()
    n = padded_n(rows)
    raw = torch.empty((k // 8, n), dtype=torch.int32, device=weight.device)
    tiled = torch.empty_like(raw)
    scales = torch.empty((k // 128, n), dtype=torch.bfloat16, device=weight.device)
    args = [weight, raw, scales] + ([] if ids is None else [ids]) + [rows, k]
    launch(driver, functions, QUANTIZE_U4 if ids is None else QUANTIZE_GATHER_U4,
           (n // 4, k // 128, 1), 128, 0, args, stream)
    launch(driver, functions, REPACK_U4, (sms, 1, 1), 256, 4096, [raw, tiled, k, n], stream)
    return raw, tiled, scales


def dense_call(driver, functions, name, grid, x, w, s, y, locks, tmp, stream):
    spec, fn = functions[name]
    shared = spec["shared_memory_bytes"]
    if shared > 48 * 1024:
        driver.check(driver.lib.cuFuncSetAttribute(fn, 8, shared))
    m, k = x.shape
    args = [x, w, y, tmp, w, tmp, s, tmp, w, m, y.shape[1], k, k, locks, 0, 0, 1, shared]
    def run(on_stream=stream):
        launch(driver, functions, name, (grid, 1, 1), spec["num_warps"] * 32, shared, args, on_stream)
    return run


def check_w4a16(driver, functions, sms, stream, device):
    import numpy as np

    torch.manual_seed(4128)
    rows, k = 243, 1024
    n = padded_n(rows)
    # Distinct ranges in every group exercise pipeline wrap at K=192, 384, ...
    source = torch.randn(rows, k).view(rows, -1, 128)
    source *= torch.exp2(torch.randint(-2, 3, (rows, k // 128, 1)).float())
    source[0, 0] = 0
    source[1, 0] = 0
    source[1, 0, :8] = torch.tensor([7, -7, .5, -.5, 1.5, -1.5, 2.5, -2.5])
    source = source.reshape(rows, k).bfloat16()
    gpu = source.to(device)
    locks = torch.zeros(4 * sms, dtype=torch.int32, device=device)
    tmp = torch.empty(sms * 64 * 256, dtype=torch.float32, device=device)
    for indices in (None, torch.arange(rows - 1, 4, -1, dtype=torch.int32)):
        selected = source if indices is None else source[indices.long()]
        raw, w, scales = prepare_u4(driver, functions, gpu, sms, stream,
                                    None if indices is None else indices.to(device))
        packed, tiled, scale_bits, expected = reference_u4(selected.view(torch.int16).numpy())
        np.testing.assert_array_equal(raw.cpu().numpy().view(np.uint32), packed)
        np.testing.assert_array_equal(w.cpu().numpy().view(np.uint32).reshape(tiled.shape), tiled)
        np.testing.assert_array_equal(scales.view(torch.int16).cpu().numpy().view(np.uint16), scale_bits)
        count = selected.shape[0]
        for start in (0, 64):  # second panel retains the original packed/group row strides
            out = torch.full((count - start, k), float("nan"), dtype=torch.bfloat16, device=device)
            launch(driver, functions, DEQUANT_U4, ((count - start + 63) // 64, k // 64, 1), 128, 0,
                   [w.data_ptr() + start * 8, scales.data_ptr() + start * 2, out, count - start, k, n], stream)
            np.testing.assert_array_equal(out.float().cpu().numpy(), expected[start:])
        weights = torch.zeros(n, k, dtype=torch.float32, device=device)
        weights[:count] = torch.from_numpy(expected).to(device)
        for name, _, tn, _, m8, mb, _ in U4_GEMM_CONFIGS:
            tile = 8 if m8 else mb * 16
            for m in sorted({1, max(tile - 3, 1), tile, 2 * tile} if not m8 else {1, 5, 8}):
                x = (torch.randn(m, k, device=device) / k ** .5).bfloat16()
                out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)
                run = dense_call(driver, functions, name, (n // tn) * ((m + tile - 1) // tile),
                                 x, w, scales, out, locks, tmp, stream)
                run()
                ref = (x.float() @ weights.t()).bfloat16().float()
                check_close(name, out.float(), ref, n, m)
                repeat = out.clone()
                run()
                assert torch.equal(repeat, out) and bool((out[:, count:] == 0).all()), name
        assert bool((locks == 0).all())
    print("PASS W4A16 normal and gathered pack, group scales, repack, BF16 expansion and six GEMMs", flush=True)


def check_m64_exact(driver, functions, sms, stream, device):
    """Compare each new row/warp layout with two legacy m32 launches of the same reduction."""
    torch.manual_seed(6404)
    locks = torch.zeros(4 * sms, dtype=torch.int32, device=device)
    tmp = torch.empty(sms * 64 * 256, dtype=torch.float32, device=device)
    for suffix, n, k, grid in (("k64_n128_t128_s3", 1024, 2560, 8),
                               ("k64_n128_t128_s3", 16384, 2560, 64),
                               ("k128_n64_t128_s3_sk4", 2560, 640, 160),
                               ("k128_n64_t128_s3_sk4", 2560, 6144, 160)):
        weights = torch.randint(-127, 128, (n, k), dtype=torch.int8, device=device)
        scales = torch.rand(n, device=device)
        _, packed, permuted, _ = repack(driver, functions, weights, scales, sms, stream)
        for m in (49, 63, 64):
            x = torch.randn(m, k, device=device).bfloat16()
            out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)
            ref = torch.zeros_like(out)
            ref_grid = n // 128 if suffix.endswith("_s3") else grid
            for start in (0, 32):
                dense_call(driver, functions, f"marlin_dense_u8_m32_{suffix}", ref_grid,
                           x[start:start+32], packed, permuted, ref[start:start+32], locks, tmp, stream)()
            for _ in range(2):
                dense_call(driver, functions, f"marlin_dense_u8_m64_{suffix}", grid,
                           x, packed, permuted, out, locks, tmp, stream)()
                assert torch.equal(out, ref), f"{suffix} M={m} K={k}: {(out != ref).sum().item()} unequal"
                assert bool((locks == 0).all()), suffix
    print("PASS U8 m64 S3 and SK4 bit-for-bit against matched legacy m32 tiles", flush=True)


def benchmark_w4a16(driver, functions, sms, stream, device, reps):
    torch.manual_seed(804)
    locks = torch.zeros(4 * sms, dtype=torch.int32, device=device)
    tmp = torch.empty(sms * 64 * 256, dtype=torch.float32, device=device)

    def elapsed(call):
        for _ in range(5):
            call()
        # Capture the launch sequence once so Python/ctypes submission time
        # cannot leave idle gaps between short decode kernels in the timed interval.
        capture = torch.cuda.Stream(device=device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture):
            for _ in range(reps):
                call(ctypes.c_void_p(capture.cuda_stream))
        graph.replay()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / reps

    print(f"CUDA event microseconds ({reps} repetitions), {torch.cuda.get_device_name(device)}", flush=True)
    for label, n, k, batches in (("draft_head", 65664, 2560, (1,)), ("lm_head", 248320, 2560, (5, 8)),
                                  ("qkvz", 16384, 2560, (5, 8)), ("gdn_out", 2560, 6144, (5, 8))):
        source = torch.randn(n, k, dtype=torch.bfloat16, device=device)
        raw, w4, s4 = prepare_u4(driver, functions, source, sms, stream)
        del raw
        q = torch.empty(n, k, dtype=torch.int8, device=device)
        s = torch.empty(n, dtype=torch.float32, device=device)
        launch(driver, functions, QUANTIZE_BF16_ROWS, (n, 1, 1), 128, 0, [source, q, s, n, k], stream)
        raw, w8, s8, _ = repack(driver, functions, q, s, sms, stream)
        del raw
        cfg = U4_GEMM_CONFIGS[1 if n // 64 < sms else 2 if n >= 65536 else 0]
        w4_name, _, tn, _, _, _, _ = cfg
        w8_name = w4_name.replace("_u4_g128_", "_u8_")
        # Both pack formats run one whole output tile per CTA on identical input.
        for m in batches:
            x = (torch.randn(m, k, device=device) / k ** .5).bfloat16()
            y4 = torch.empty(m, n, dtype=torch.bfloat16, device=device)
            y8 = torch.empty_like(y4)
            call4 = dense_call(driver, functions, w4_name, n // tn, x, w4, s4, y4, locks, tmp, stream)
            call8 = dense_call(driver, functions, w8_name, n // tn, x, w8, s8, y8, locks, tmp, stream)
            call4()
            call8()
            # Form references in panels so the full LM head needs no FP32 weight copy.
            for first in range(0, n, 1024):
                panel = slice(first, min(first + 1024, n))
                v = source[panel].float().reshape(-1, k // 128, 128)
                scale = (v.abs().amax(2, keepdim=True).clamp_min(1e-8) / 7).bfloat16().float()
                deq = ((v / scale).round().clamp(-7, 7) * scale).bfloat16().reshape(-1, k)
                ref4 = (x.float() @ deq.float().T).bfloat16().float()
                ref8 = ((x.float() @ q[panel].float().T) * s[panel].bfloat16().float()).bfloat16().float()
                check_close(w4_name, y4[:, panel].float(), ref4, n, m)
                check_close(w8_name, y8[:, panel].float(), ref8, n, m)
            result = f"PASS {label} N={n} K={k} M={m} W8A16 and W4A16 vs PyTorch"
            if reps:
                u8, u4 = elapsed(call8), elapsed(call4)
                result += f" {w8_name}={u8:.2f} us {w4_name}={u4:.2f} us W8/W4={u8/u4:.3f}x"
            print(result, flush=True)
        del source, q, w4, s4, w8, s8


class _CublasLtHeuristicResult(ctypes.Structure):
    _fields_ = [
        ("algo_data", ctypes.c_uint64 * 8),
        ("workspace_size", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("waves_count", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


class CublasLtInt8:
    """Thin ctypes wrapper matching runtime/src/cuda/cublaslt.rs `plan_s8_s32` / `matmul_s8_s32`:
    COMPUTE_32I (72), scale R_32I (10), A=Wq R_8I (3) [K,N] OP_T, B=Xq R_8I (3) [K,M] OP_N,
    C=D=acc R_32I (10) [N,M], host i32 alpha=1, beta=0."""

    COMPUTE_32I = 72
    R_8I = 3
    R_32I = 10
    OP_N = 0
    OP_T = 1
    DESC_TRANSA = 3
    DESC_TRANSB = 4
    PREF_MAX_WORKSPACE_BYTES = 1
    PREF_MIN_ALIGNMENT_A = 5
    PREF_MIN_ALIGNMENT_B = 6
    PREF_MIN_ALIGNMENT_C = 7
    PREF_MIN_ALIGNMENT_D = 8

    def __init__(self):
        lib = None
        for name in (None, "libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"):
            try:
                cand = ctypes.CDLL(name)
                if hasattr(cand, "cublasLtCreate") and hasattr(cand, "cublasLtMatmul"):
                    lib = cand
                    break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError("libcublasLt.so not found for Wave V4A INT8 TC check")
        self.lib = lib
        self.lib.cublasLtCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cublasLtDestroy.argtypes = [ctypes.c_void_p]
        self.lib.cublasLtMatmulDescCreate.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int,
        ]
        self.lib.cublasLtMatmulDescDestroy.argtypes = [ctypes.c_void_p]
        self.lib.cublasLtMatmulDescSetAttribute.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
        ]
        self.lib.cublasLtMatrixLayoutCreate.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_int64,
        ]
        self.lib.cublasLtMatrixLayoutDestroy.argtypes = [ctypes.c_void_p]
        self.lib.cublasLtMatmulPreferenceCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cublasLtMatmulPreferenceDestroy.argtypes = [ctypes.c_void_p]
        self.lib.cublasLtMatmulPreferenceSetAttribute.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
        ]
        self.lib.cublasLtMatmulAlgoGetHeuristic.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(_CublasLtHeuristicResult), ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.cublasLtMatmul.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
        ]
        self.handle = ctypes.c_void_p()
        self._check(self.lib.cublasLtCreate(ctypes.byref(self.handle)), "cublasLtCreate")
        self._plans = {}

    @staticmethod
    def _check(status, op):
        if status != 0:
            raise RuntimeError(f"{op} failed with cuBLASLt status {status}")

    def plan(self, m, n, k, workspace_limit, min_align=16):
        key = (m, n, k, min_align)
        if key in self._plans:
            return self._plans[key]
        desc = ctypes.c_void_p()
        a_lay = ctypes.c_void_p()
        b_lay = ctypes.c_void_p()
        c_lay = ctypes.c_void_p()
        pref = ctypes.c_void_p()
        self._check(
            self.lib.cublasLtMatmulDescCreate(ctypes.byref(desc), self.COMPUTE_32I, self.R_32I),
            "cublasLtMatmulDescCreate",
        )
        op_t = ctypes.c_int32(self.OP_T)
        op_n = ctypes.c_int32(self.OP_N)
        self._check(
            self.lib.cublasLtMatmulDescSetAttribute(
                desc, self.DESC_TRANSA, ctypes.byref(op_t), ctypes.sizeof(op_t)
            ),
            "cublasLtMatmulDescSetAttribute(TRANSA)",
        )
        self._check(
            self.lib.cublasLtMatmulDescSetAttribute(
                desc, self.DESC_TRANSB, ctypes.byref(op_n), ctypes.sizeof(op_n)
            ),
            "cublasLtMatmulDescSetAttribute(TRANSB)",
        )
        self._check(
            self.lib.cublasLtMatrixLayoutCreate(ctypes.byref(a_lay), self.R_8I, k, n, k),
            "cublasLtMatrixLayoutCreate(A)",
        )
        self._check(
            self.lib.cublasLtMatrixLayoutCreate(ctypes.byref(b_lay), self.R_8I, k, m, k),
            "cublasLtMatrixLayoutCreate(B)",
        )
        self._check(
            self.lib.cublasLtMatrixLayoutCreate(ctypes.byref(c_lay), self.R_32I, n, m, n),
            "cublasLtMatrixLayoutCreate(C)",
        )
        self._check(
            self.lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)),
            "cublasLtMatmulPreferenceCreate",
        )
        ws_lim = ctypes.c_uint64(workspace_limit)
        self._check(
            self.lib.cublasLtMatmulPreferenceSetAttribute(
                pref, self.PREF_MAX_WORKSPACE_BYTES, ctypes.byref(ws_lim), ctypes.sizeof(ws_lim)
            ),
            "cublasLtMatmulPreferenceSetAttribute(WS)",
        )
        align_val = ctypes.c_uint32(min_align)
        for attr in (
            self.PREF_MIN_ALIGNMENT_A, self.PREF_MIN_ALIGNMENT_B,
            self.PREF_MIN_ALIGNMENT_C, self.PREF_MIN_ALIGNMENT_D,
        ):
            self._check(
                self.lib.cublasLtMatmulPreferenceSetAttribute(
                    pref, attr, ctypes.byref(align_val), ctypes.sizeof(align_val)
                ),
                "cublasLtMatmulPreferenceSetAttribute(ALIGN)",
            )
        result = _CublasLtHeuristicResult()
        found = ctypes.c_int(0)
        self._check(
            self.lib.cublasLtMatmulAlgoGetHeuristic(
                self.handle, desc, a_lay, b_lay, c_lay, c_lay, pref, 1,
                ctypes.byref(result), ctypes.byref(found),
            ),
            "cublasLtMatmulAlgoGetHeuristic",
        )
        self.lib.cublasLtMatmulPreferenceDestroy(pref)
        if found.value < 1 or result.state != 0:
            raise RuntimeError(f"no INT8 cuBLASLt algorithm for ({m},{n},{k}), state={result.state}")
        entry = (desc, a_lay, b_lay, c_lay, result)
        self._plans[key] = entry
        return entry

    def gemm_s8_s32(self, x_q, w_q, acc, workspace, m, n, k, stream):
        desc, a_lay, b_lay, c_lay, result = self.plan(m, n, k, workspace.numel())
        alpha = ctypes.c_int32(1)
        beta = ctypes.c_int32(0)
        ws_bytes = result.workspace_size
        ws_ptr = workspace.data_ptr() if ws_bytes > 0 else 0
        self._check(
            self.lib.cublasLtMatmul(
                self.handle, desc, ctypes.byref(alpha),
                ctypes.c_void_p(w_q.data_ptr()), a_lay,
                ctypes.c_void_p(x_q.data_ptr()), b_lay,
                ctypes.byref(beta),
                ctypes.c_void_p(acc.data_ptr()), c_lay,
                ctypes.c_void_p(acc.data_ptr()), c_lay,
                ctypes.byref(result.algo_data),
                ctypes.c_void_p(ws_ptr), ws_bytes, stream,
            ),
            "cublasLtMatmul(INT8)",
        )

    def close(self):
        for desc, a_lay, b_lay, c_lay, _ in self._plans.values():
            self.lib.cublasLtMatrixLayoutDestroy(a_lay)
            self.lib.cublasLtMatrixLayoutDestroy(b_lay)
            self.lib.cublasLtMatrixLayoutDestroy(c_lay)
            self.lib.cublasLtMatmulDescDestroy(desc)
        self._plans.clear()
        if self.handle:
            self.lib.cublasLtDestroy(self.handle)
            self.handle = None


W8A8_UNPACK_SHAPES = (
    ("in_proj_qkvz", 16384, 2560),
    ("qsa_qkv_idx", 13952, 2560),
    ("gdn_out", 2560, 6144),
    ("qsa_out", 2560, 4096),
    ("mtp_fc", 2560, 2560),
    ("shared_gate_up", 1280, 2560),
    ("hc_down_padded336", 336, 10240),
    ("padded_n1000_k2560", 1000, 2560),
    ("edge_k16", 128, 16),
    ("edge_k48", 256, 48),
    ("edge_k80_padded", 130, 80),
)

W8A8_BENCH_SHAPES = (
    ("in_proj_qkvz", 16384, 2560),
    ("qwen_6144x2560", 6144, 2560),
    ("qsa_qkv_idx", 13952, 2560),
    ("gdn_out", 2560, 6144),
)


def check_w8a8_int8_tc(driver, functions, sms, stream, device, bench):
    """Wave V4A: verify bit-exact marlin_dense_unpack_s8_cuda round-trip, 0-ULP
    marlin_dense_rescale_s32_to_bf16_cuda, end-to-end W8A8 INT8 TC parity vs
    NumPy/PyTorch reference, and M=3072 SM80 microbenchmark vs BF16 cuBLASLt."""
    import numpy as np

    torch.manual_seed(20261130)

    # 1. Bit-exact marlin_dense_unpack_s8_cuda round-trip (weights + f32(bf16_scale)).
    for label, size_n, size_k in W8A8_UNPACK_SHAPES:
        weight = torch.randint(-127, 128, (size_n, size_k), dtype=torch.int8, device=device)
        scales = torch.rand(size_n, dtype=torch.float32, device=device) * 0.01 + 0.001
        _, marlin_weight, marlin_scales, padded = repack(
            driver, functions, weight, scales, sms, stream
        )
        out_q = torch.full((size_n, size_k), -128, dtype=torch.int8, device=device)
        out_s = torch.full((size_n,), float("nan"), dtype=torch.float32, device=device)
        grid = (padded // 64, (size_k + 127) // 128, 1)
        launch(
            driver, functions, UNPACK_S8, grid, 128, 0,
            [marlin_weight, marlin_scales, out_q, out_s, size_n, size_k, padded], stream,
        )
        torch.cuda.synchronize()
        expected_s = scales.to(torch.bfloat16).to(torch.float32)
        assert torch.equal(out_q, weight), f"unpack_s8 {label} [{size_n},{size_k}]: int8 mismatch"
        assert torch.equal(out_s.view(torch.int32), expected_s.view(torch.int32)), (
            f"unpack_s8 {label} [{size_n},{size_k}]: f32(bf16_scale) bit mismatch"
        )
        print(
            f"PASS unpack_s8 {label} [{size_n}, {size_k}] (padded {padded}, grid={grid}): "
            "bit-exact int8 weights + f32(bf16_scale)",
            flush=True,
        )
        del weight, marlin_weight, out_q, out_s
        torch.cuda.empty_cache()

    # Invalid dimensions must be clean no-ops for unpack_s8.
    dummy_w = torch.zeros(128 * 16, dtype=torch.uint8, device=device)
    dummy_s = torch.zeros(128, dtype=torch.bfloat16, device=device)
    for bad_n, bad_k, bad_pad in (
        (0, 16, 128), (-1, 16, 128), (64, 0, 128), (64, 24, 128), (129, 16, 128), (64, 16, 96)
    ):
        guard_q = torch.full((128, 16), 55, dtype=torch.int8, device=device)
        guard_s = torch.full((128,), -7.25, dtype=torch.float32, device=device)
        launch(
            driver, functions, UNPACK_S8, (2, 1, 1), 128, 0,
            [dummy_w, dummy_s, guard_q, guard_s, bad_n, bad_k, bad_pad], stream,
        )
        torch.cuda.synchronize()
        assert torch.all(guard_q == 55), f"unpack_s8 invalid ({bad_n},{bad_k},{bad_pad}) wrote q"
        assert torch.all(guard_s == -7.25), f"unpack_s8 invalid ({bad_n},{bad_k},{bad_pad}) wrote s"

    # 2. 0-ULP bit-exact marlin_dense_rescale_s32_to_bf16_cuda parity (vector + scalar fallback).
    for label, m, n, out_off in (
        ("aligned_512x16384", 512, 16384, 0),
        ("aligned_512x2560", 512, 2560, 0),
        ("hc_336", 17, 336, 0),
        ("odd_n_1027", 9, 1027, 0),
        ("unaligned_out_off1", 7, 64, 1),
    ):
        acc = torch.randint(-500000, 500001, (m, n), dtype=torch.int32, device=device)
        sx = (torch.rand(m, dtype=torch.float32, device=device) * 0.05 + 1e-4)
        sw = (torch.rand(n, dtype=torch.float32, device=device) * 0.02 + 1e-4)
        out_storage = torch.full((m * n + out_off,), float("nan"), dtype=torch.bfloat16, device=device)
        out_y = out_storage[out_off:].view(m, n)
        grid = ((n + 1023) // 1024, m, 1)
        launch(
            driver, functions, RESCALE_S32_TO_BF16, grid, 256, 0,
            [acc, sx, sw, out_y, m, n], stream,
        )
        torch.cuda.synchronize()
        acc_np = acc.cpu().numpy().astype(np.float32)
        sx_np = sx.cpu().numpy().astype(np.float32)
        sw_np = sw.cpu().numpy().astype(np.float32)
        expected_f32 = (acc_np * sx_np[:, None]) * sw_np[None, :]
        expected_bf16 = torch.from_numpy(expected_f32).to(torch.bfloat16)
        assert torch.equal(out_y.cpu().view(torch.int16), expected_bf16.view(torch.int16)), (
            f"rescale_s32_to_bf16 {label} [{m},{n}]: BF16 bit mismatch"
        )
        print(
            f"PASS rescale_s32_to_bf16 {label} [{m}, {n}] (grid={grid}): 0-ULP bit-exact vs NumPy",
            flush=True,
        )

    # Invalid dimensions must be clean no-ops for rescale_s32_to_bf16.
    dummy_acc = torch.zeros((4, 16), dtype=torch.int32, device=device)
    dummy_sx = torch.ones((4,), dtype=torch.float32, device=device)
    dummy_sw = torch.ones((16,), dtype=torch.float32, device=device)
    for bad_m, bad_n in ((0, 16), (-1, 16), (4, 0), (4, -1)):
        guard_y = torch.full((4, 16), 2.5, dtype=torch.bfloat16, device=device)
        launch(
            driver, functions, RESCALE_S32_TO_BF16, (1, 4, 1), 256, 0,
            [dummy_acc, dummy_sx, dummy_sw, guard_y, bad_m, bad_n], stream,
        )
        torch.cuda.synchronize()
        assert torch.all(guard_y == 2.5), f"rescale invalid ({bad_m},{bad_n}) modified output"

    # 3. End-to-end W8A8 INT8 TC parity + M=3072 SM80 microbenchmark vs BF16 cuBLASLt.
    lt = CublasLtInt8()
    try:
        m_tile = 512
        ws = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=device)
        xq_scratch = torch.empty(m_tile * 6144, dtype=torch.int8, device=device)
        sx_scratch = torch.empty(m_tile, dtype=torch.float32, device=device)
        acc_scratch = torch.empty(m_tile * 16384, dtype=torch.int32, device=device)
        wq_scratch = torch.empty(16384 * 2560, dtype=torch.int8, device=device)
        sw_scratch = torch.empty(16384, dtype=torch.float32, device=device)
        deq_bf16_scratch = torch.empty(16384 * 2560, dtype=torch.bfloat16, device=device)

        def run_w8a8_tiled(x_bf16, m_total, n, k, w_src, s_src, *, from_marlin, padded, out_bf16):
            if from_marlin:
                wq_view = wq_scratch[: n * k].view(n, k)
                sw_view = sw_scratch[:n]
                launch(
                    driver, functions, UNPACK_S8, (padded // 64, (k + 127) // 128, 1), 128, 0,
                    [w_src, s_src, wq_view, sw_view, n, k, padded], stream,
                )
            else:
                wq_view = w_src
                sw_view = s_src
            for row_off in range(0, m_total, m_tile):
                tm = min(m_tile, m_total - row_off)
                xq_view = xq_scratch[: tm * k].view(tm, k)
                sx_view = sx_scratch[:tm]
                acc_view = acc_scratch[: tm * n].view(tm, n)
                launch(
                    driver, functions, QUANTIZE_BF16_ROWS, (tm, 1, 1), 128, 0,
                    [x_bf16[row_off:], xq_view, sx_view, tm, k], stream,
                )
                lt.gemm_s8_s32(xq_view, wq_view, acc_view, ws, tm, n, k, stream)
                launch(
                    driver, functions, RESCALE_S32_TO_BF16, ((n + 1023) // 1024, tm, 1), 256, 0,
                    [acc_view, sx_view, sw_view, out_bf16[row_off:], tm, n], stream,
                )

        # Parity check at M=768 (2 tiles: 512 + 256) on both resident-s8 and marlin-unpack paths.
        for label, size_n, size_k, from_marlin in (
            ("qkvz_resident_s8", 16384, 2560, False),
            ("qsa_qkv_unpack", 13952, 2560, True),
            ("gdn_out_unpack", 2560, 6144, True),
            ("padded_n336_k2560", 336, 2560, True),
        ):
            m_test = 768
            x_bf16 = (torch.randn(m_test, size_k, device=device) * 0.5).to(torch.bfloat16)
            weight_i8 = torch.randint(-127, 128, (size_n, size_k), dtype=torch.int8, device=device)
            scales_f32 = torch.rand(size_n, dtype=torch.float32, device=device) * 0.01 + 0.001
            _, marlin_w, marlin_s, padded = repack(
                driver, functions, weight_i8, scales_f32, sms, stream
            )
            out_w8a8 = torch.empty((m_test, size_n), dtype=torch.bfloat16, device=device)
            run_w8a8_tiled(
                x_bf16, m_test, size_n, size_k,
                marlin_w if from_marlin else weight_i8,
                marlin_s if from_marlin else scales_f32,
                from_marlin=from_marlin, padded=padded, out_bf16=out_w8a8,
            )
            torch.cuda.synchronize()
            # Exact W8A8 CPU/GPU integer reference:
            xq_ref_np, sx_ref_np = reference_quantize_rows(x_bf16.cpu().view(torch.int16).numpy())
            xq_ref = torch.from_numpy(xq_ref_np).to(device=device, dtype=torch.int32)
            wq_ref = weight_i8.to(torch.int32)
            acc_ref = (xq_ref.to(torch.float64) @ wq_ref.to(torch.float64).t()).to(torch.int32)
            sw_ref = (
                scales_f32.to(torch.bfloat16).to(torch.float32) if from_marlin else scales_f32
            )
            sx_ref = torch.from_numpy(sx_ref_np).to(device=device)
            expected_w8a8 = ((acc_ref.float() * sx_ref[:, None]) * sw_ref[None, :]).to(torch.bfloat16)
            assert torch.equal(out_w8a8.view(torch.int16), expected_w8a8.view(torch.int16)), (
                f"W8A8 e2e {label} [{m_test},{size_n},{size_k}]: mismatch vs exact INT8 reference"
            )
            # Also report lossy delta vs BF16 reference.
            w_bf16 = (weight_i8.float() * sw_ref[:, None]).to(torch.bfloat16)
            ref_bf16 = torch.matmul(x_bf16, w_bf16.t()).float()
            rel_err = (out_w8a8.float() - ref_bf16).norm() / ref_bf16.norm().clamp_min(1e-8)
            print(
                f"PASS W8A8 e2e {label} M={m_test} [{size_n},{size_k}]: "
                f"0-ULP exact vs INT8 ref (lossy rel_l2 vs BF16={rel_err.item():.4%})",
                flush=True,
            )
            del x_bf16, weight_i8, marlin_w, out_w8a8, acc_ref, w_bf16, ref_bf16
            torch.cuda.empty_cache()

        # 4. SM80 M=3072 microbenchmark: W8A8 INT8 TC (6x512 tiles) vs BF16 cuBLASLt & P1a.
        if bench:
            m_bench = 3072
            rows = []
            for label, size_n, size_k in W8A8_BENCH_SHAPES:
                x_bf16 = (torch.randn(m_bench, size_k, device=device) * 0.5).to(torch.bfloat16)
                weight_i8 = torch.randint(-127, 128, (size_n, size_k), dtype=torch.int8, device=device)
                scales_f32 = torch.rand(size_n, dtype=torch.float32, device=device) * 0.01 + 0.001
                _, marlin_w, marlin_s, padded = repack(
                    driver, functions, weight_i8, scales_f32, sms, stream
                )
                w_bf16 = (
                    weight_i8.float() * scales_f32.to(torch.bfloat16).float()[:, None]
                ).to(torch.bfloat16)
                out_bf16 = torch.empty((m_bench, size_n), dtype=torch.bfloat16, device=device)
                deq_view = deq_bf16_scratch[: size_n * size_k].view(size_n, size_k)

                def time_fn(fn):
                    for _ in range(5):
                        fn()
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(bench):
                        fn()
                    end.record()
                    end.synchronize()
                    return start.elapsed_time(end) * 1000.0 / bench

                bf16_us = time_fn(lambda: torch.matmul(x_bf16, w_bf16.t(), out=out_bf16))

                def run_p1a():
                    launch(
                        driver, functions, DEQUANT_BF16,
                        (padded // 64, (size_k + 63) // 64, 1), 128, 0,
                        [marlin_w, marlin_s, deq_view, size_n, size_k, padded], stream,
                    )
                    torch.matmul(x_bf16, deq_view.t(), out=out_bf16)

                p1a_us = time_fn(run_p1a)
                w8a8_unpack_us = time_fn(
                    lambda: run_w8a8_tiled(
                        x_bf16, m_bench, size_n, size_k, marlin_w, marlin_s,
                        from_marlin=True, padded=padded, out_bf16=out_bf16,
                    )
                )
                w8a8_res_us = time_fn(
                    lambda: run_w8a8_tiled(
                        x_bf16, m_bench, size_n, size_k, weight_i8, scales_f32,
                        from_marlin=False, padded=padded, out_bf16=out_bf16,
                    )
                )
                rows.append((label, size_n, size_k, bf16_us, p1a_us, w8a8_unpack_us, w8a8_res_us))
                del x_bf16, weight_i8, marlin_w, w_bf16, out_bf16
                torch.cuda.empty_cache()

            print(
                f"\n| shape [N,K] (M={m_bench}, 6x512 tiles) | BF16 cuBLAS us | P1a deq+BF16 us | "
                f"W8A8 unpack us | W8A8 resident us | unpack/P1a | res/BF16 | ({bench} reps)"
            )
            print("|---|---|---|---|---|---|---|")
            for label, n, k, bf16_us, p1a_us, unp_us, res_us in rows:
                print(
                    f"| {label} [{n},{k}] | {bf16_us:.1f} | {p1a_us:.1f} | "
                    f"{unp_us:.1f} | {res_us:.1f} | {unp_us / p1a_us:.3f} | {res_us / bf16_us:.3f} |",
                    flush=True,
                )
    finally:
        lt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, default=ROOT / "build/kernels/marlin_dense")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--execute", action="store_true", help="run the SM80 device checks")
    parser.add_argument("--bench", type=int, default=50,
                        help="timing reps per M for the narrow vs wide table (0 skips it)")
    parser.add_argument("--w4a16-only", action="store_true",
                        help="run the V4B parity checks and W4/W8 benchmarks using only PyTorch and NumPy")
    args = parser.parse_args()
    if args.bench < 0:
        parser.error("--bench must be non-negative")
    check_quantize_manifest()
    if not args.execute:
        return

    global torch
    import torch

    torch.cuda.set_device(args.device)
    torch.cuda.init()
    assert torch.cuda.get_device_capability(args.device) == (8, 0)
    driver = Driver()
    _, functions = driver.modules(args.kernels)
    if QUANTIZE_BF16_ROWS not in functions:
        parser.error(f"rebuild {args.kernels} to test {QUANTIZE_BF16_ROWS}")
    missing_s3 = [name for name, *_ in FAST_DECODE_GEMM_CONFIGS if name not in functions]
    if missing_s3:
        parser.error(f"rebuild {args.kernels} to test Wave Q18 s3 kernels: {', '.join(missing_s3)}")
    missing_n32 = [name for name, *_ in N32_DECODE_GEMM_CONFIGS if name not in functions]
    if missing_n32:
        parser.error(f"rebuild {args.kernels} to test Wave D5 n32 kernels: {', '.join(missing_n32)}")
    missing_sk4 = [name for name, *_ in SK4_DECODE_GEMM_CONFIGS if name not in functions]
    if missing_sk4:
        parser.error(f"rebuild {args.kernels} to test Wave D8 sk4 kernels: {', '.join(missing_sk4)}")
    if DEQUANT_BF16 not in functions:
        parser.error(f"rebuild {args.kernels} to test Wave P1a {DEQUANT_BF16}")
    if UNPACK_S8 not in functions or RESCALE_S32_TO_BF16 not in functions:
        parser.error(
            f"rebuild {args.kernels} to test Wave V4A {UNPACK_S8} and {RESCALE_S32_TO_BF16}"
        )
    missing_batch = [name for name, *_ in BATCH_DECODE_GEMM_CONFIGS if name not in functions]
    if missing_batch:
        parser.error(
            f"rebuild {args.kernels} to test Wave P1b batch-decode kernels: {', '.join(missing_batch)}"
        )
    w4_names = [cfg[0] for cfg in U4_GEMM_CONFIGS] + [QUANTIZE_U4, QUANTIZE_GATHER_U4, REPACK_U4, DEQUANT_U4]
    missing_w4 = [name for name in w4_names if name not in functions]
    if missing_w4:
        parser.error(f"rebuild {args.kernels} for W4A16: {', '.join(missing_w4)}")
    sms = driver.attribute(args.device, 16)
    max_shared = driver.attribute(args.device, 97)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    torch.backends.cuda.matmul.allow_tf32 = False
    check_p1_zero_spills(driver, functions)
    check_m64_exact(driver, functions, sms, stream, args.device)
    check_w4a16(driver, functions, sms, stream, args.device)
    benchmark_w4a16(driver, functions, sms, stream, args.device, args.bench)
    if args.w4a16_only:
        return
    check_quantization(driver, functions, stream, args.device)
    check_preprocessing(driver, functions, sms, stream, args.device)
    check_dequant_bf16(driver, functions, sms, stream, args.device, args.bench)
    print("PASS Wave P1a marlin_dense_dequant_bf16_cuda 0-ULP parity on all Qwen & edge shapes",
          flush=True)
    check_w8a8_int8_tc(driver, functions, sms, stream, args.device, args.bench)
    print("PASS Wave V4A W8A8 INT8 TC unpack_s8 + rescale_s32_to_bf16 + cuBLASLt INT8 parity",
          flush=True)
    check_gemm(driver, functions, sms, max_shared, stream, args.device)
    print("PASS dense Marlin W8A16 M=1..5,16 against Triton W8A16 and the float reference",
          flush=True)
    check_wide(driver, functions, sms, max_shared, stream, args.device, args.bench)
    print(f"PASS dense Marlin wide tiles M={','.join(map(str, WIDE_MS))} against the narrow "
          "split, Triton W8A16 and the float reference", flush=True)
    check_fast_decode(driver, functions, sms, max_shared, stream, args.device)
    print("PASS Wave Q18 fast-decode 3-stage m8 multi-CTA kernels on Qwen shapes", flush=True)
    check_n32_decode(driver, functions, sms, max_shared, stream, args.device, args.bench)
    print("PASS Wave D5 zero-lock N=32 3-stage decode/absorb kernels on narrow-N Qwen shapes",
          flush=True)
    check_sk4_decode(driver, functions, sms, max_shared, stream, args.device, args.bench)
    print("PASS Wave D8 coalesced N=64 Split-K=4 3-stage decode kernel on narrow-N Qwen shapes",
          flush=True)
    check_batch_decode(driver, functions, sms, max_shared, stream, args.device, args.bench)
    print("PASS Wave P1b M=9..64 multi-CTA + SK4 batch-decode kernels on Qwen & edge shapes",
          flush=True)


if __name__ == "__main__":
    main()
