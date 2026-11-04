#!/usr/bin/env python3
"""SM80 dense Marlin W8A16 checks; run in the serving image.

Verifies the load-time conversion byte-exactly against upstream's
Python prep when vLLM is importable (gptq_marlin_repack +
marlin_permute_scales), then compares the Marlin GEMM against the
existing Triton W8A16 kernel and a float reference at M=1..5 and 16
for the qkvz shape [16384 x 2560] and a padded draft-head shape
(N=1000 real rows, padded to 1024 by the pack kernels).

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
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

QKVZ_N, K = 16384, 2560
PAD_N = 1000
# Pruned (65,545 ids -> 65,664 rows) and full-vocabulary W8A16 draft heads.
DRAFT_NS = (65664, 248320)
WIDE_MS = (17, 24, 32, 40, 48, 64, 65, 80)
MAX_M, WIDE_M = 16, 64


class Driver:
    def __init__(self):
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.lib.cuInit(0)
        self.lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p
        ]
        self.lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, default=ROOT / "build/kernels/marlin_dense")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--bench", type=int, default=50,
                        help="timing reps per M for the narrow vs wide table (0 skips it)")
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    torch.cuda.init()
    assert torch.cuda.get_device_capability(args.device) == (8, 0)
    driver = Driver()
    _, functions = driver.modules(args.kernels)
    sms = driver.attribute(args.device, 16)
    max_shared = driver.attribute(args.device, 97)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    check_preprocessing(driver, functions, sms, stream, args.device)
    check_gemm(driver, functions, sms, max_shared, stream, args.device)
    print("PASS dense Marlin W8A16 M=1..5,16 against Triton W8A16 and the float reference",
          flush=True)
    check_wide(driver, functions, sms, max_shared, stream, args.device, args.bench)
    print(f"PASS dense Marlin wide tiles M={','.join(map(str, WIDE_MS))} against the narrow "
          "split, Triton W8A16 and the float reference", flush=True)


if __name__ == "__main__":
    main()
