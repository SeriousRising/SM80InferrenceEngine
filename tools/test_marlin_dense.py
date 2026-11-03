#!/usr/bin/env python3
"""SM80 dense Marlin W8A16 checks; run in the serving image.

Verifies the load-time conversion byte-exactly against upstream's
Python prep when vLLM is importable (gptq_marlin_repack +
marlin_permute_scales), then compares the Marlin GEMM against the
existing Triton W8A16 kernel and a float reference at M=1..5 and 16
for the qkvz shape [16384 x 2560], a padded draft-head shape
(N=1000 real rows, padded to 1024 by the pack kernels), and every
Unit AAA `--int8-projections` shape (docs/int8-projections.md):
GDN out/ba, shared-expert gate_up/down, QSA qkv_index/o and the hc
low-rank down/up pair — including the three padded-N cases
(96 -> 128, 336/320 -> 384), whose padded columns must be exact
zeros just like the draft-head case.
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

# (label, N, K): Unit ZZ's two shapes plus every Unit AAA
# --int8-projections shape (`int8_projection_shape` in
# runtime/src/executor/mod.rs).
SHAPES = [
    ("qkvz", QKVZ_N, K),
    ("draft-head-pad", PAD_N, K),
    ("gdn_out", 2560, 6144),
    ("gdn_ba_pad", 96, 2560),
    ("shared_gate_up", 1280, 2560),
    ("shared_down", 2560, 640),
    ("qsa_qkv_index", 13952, 2560),
    ("qsa_o", 2560, 6144),
    ("hc_down_pad", 336, 10240),
    ("hc_down_final_pad", 320, 10240),
    ("hc_up", 10240, 320),
]
# Byte-exact upstream preprocessing runs on a subset: the two
# original shapes plus one large-K padded case and one small-K case.
PREPROCESS_SHAPES = [
    ("qkvz", QKVZ_N, K),
    ("draft-head-pad", PAD_N, K),
    ("hc_down_pad", 336, 10240),
    ("shared_down", 2560, 640),
]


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
    for label, size_n, size_k in PREPROCESS_SHAPES:
        weight = torch.randint(-127, 128, (size_n, size_k), dtype=torch.int8, device=device)
        scales = torch.rand(size_n, dtype=torch.float32, device=device) * 0.01 + 0.001
        packed, repacked, permuted, padded = repack(driver, functions, weight, scales, sms, stream)
        torch.cuda.synchronize()
        assert torch.equal(packed, reference_pack(weight, padded).flatten()), \
            f"{label} N={size_n} K={size_k}: pack differs from the upstream GPTQ packing"
        assert torch.equal(permuted, reference_permute_scales(scales, padded)), \
            f"{label} N={size_n} K={size_k}: permuted scales differ from marlin_permute_scales"
        # Only the import and the custom-op lookup may be unavailable; a mismatch must fail.
        try:
            from vllm.model_executor.layers.quantization.utils.marlin_utils import (
                marlin_permute_scales,
            )

            upstream_repack = torch.ops._C.gptq_marlin_repack
        except (ImportError, AttributeError, RuntimeError) as error:
            print(f"SKIP upstream byte-exact check {label} N={size_n} K={size_k} ({error}); "
                  "local transcriptions of the packing and permutation passed", flush=True)
            continue
        upstream_repacked = upstream_repack(
            reference_pack(weight, padded).view(torch.int32), size_k, padded, 8, False
        )
        upstream_scales = marlin_permute_scales(
            scales.to(torch.bfloat16).view(1, size_n) if padded == size_n
            else torch.cat([scales, torch.zeros(padded - size_n, device=device)]).to(torch.bfloat16).view(1, padded),
            size_k, padded, -1,
        )
        torch.cuda.synchronize()
        assert torch.equal(repacked.view(torch.int32).flatten(), upstream_repacked.flatten()), \
            f"{label} N={size_n} K={size_k}: repack differs from torch.ops._C.gptq_marlin_repack"
        assert torch.equal(permuted, upstream_scales.flatten()), \
            f"{label} N={size_n} K={size_k}: scales differ from vllm marlin_permute_scales"
        print(f"PASS preprocessing {label} N={size_n} K={size_k}: byte-exact vs upstream repack + scale permute",
              flush=True)


GEMM_CONFIGS = [
    ("k128_n128_t256", 128, 128),
    ("k64_n128_t128", 64, 128),
    ("k128_n64_t128", 128, 64),
]


def choose(functions, prob_m, prob_n, prob_k, sms, max_shared):
    tile = "m8" if prob_m <= 8 else "m16"
    selected = None
    for suffix, thread_k, thread_n in GEMM_CONFIGS:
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
    if prob_n // thread_n * ((prob_m + 15) // 16) * 4 <= sms:
        narrow = f"marlin_dense_u8_{tile}_k128_n64_t128"
        if prob_n % 64 == 0 and prob_k % 128 == 0:
            name = narrow
    return name


def check_gemm(driver, functions, sms, max_shared, stream, device):
    from kernels.layer0 import dense

    torch.manual_seed(20261104)
    locks = torch.zeros(sms * 4, dtype=torch.int32, device=device)
    c_tmp = torch.empty(sms * 16 * 256, dtype=torch.float32, device=device)
    for shape_label, size_n, size_k in SHAPES:
        weight = torch.randint(-127, 128, (size_n, size_k), dtype=torch.int8, device=device)
        scales = torch.rand(size_n, dtype=torch.float32, device=device) * 0.01 + 0.001
        _, marlin_weight, marlin_scales, padded = repack(
            driver, functions, weight, scales, sms, stream
        )
        dequantized = weight.to(torch.float32) * scales.to(torch.bfloat16).to(torch.float32)[:, None]
        for tokens in (*range(1, 6), 16):
            x = (torch.rand(tokens, size_k, dtype=torch.float32, device=device) - 0.5).to(torch.bfloat16)
            triton_out = torch.empty(tokens, size_n, dtype=torch.bfloat16, device=device)
            dense.w8a16_gemm_kernel[((tokens + 15) // 16, (size_n + 63) // 64)](
                x, weight, scales, triton_out, tokens, size_n, size_k,
                BLOCK_M=16, BLOCK_N=64, BLOCK_K=128, num_warps=4, num_stages=3,
            )
            marlin_out = torch.full((tokens, padded), float("nan"),
                                    dtype=torch.bfloat16, device=device)
            name = choose(functions, tokens, padded, size_k, sms, max_shared)
            driver.check(driver.lib.cuFuncSetAttribute(functions[name][1], 8, max_shared))
            launch(driver, functions, name, (sms, 1, 1),
                   functions[name][0]["num_warps"] * 32, max_shared,
                   [x, marlin_weight, marlin_out, c_tmp, marlin_weight, c_tmp,
                    marlin_scales, c_tmp, marlin_weight,
                    tokens, padded, size_k, size_k, locks, 0, 0, 1, max_shared], stream)
            torch.cuda.synchronize()
            actual = marlin_out[:, :size_n].float()
            # Padded columns carry zero scales, hence exact zeros.
            if padded > size_n:
                assert bool((marlin_out[:, size_n:] == 0).all()), \
                    f"{shape_label} N={size_n} K={size_k} M={tokens}: padded columns are not zero"
            reference = (x.float() @ dequantized.t()).to(torch.bfloat16).float()
            for label, expected in (("triton", triton_out.float()), ("reference", reference)):
                difference = (actual - expected).abs()
                tolerance = 0.02 + 0.02 * expected.abs()
                assert bool((difference <= tolerance).all()), (
                    f"{shape_label} N={size_n} K={size_k} M={tokens} vs {label}: max={difference.max().item():.6g}, "
                    f"failing={int((difference > tolerance).sum())}/{difference.numel()}, "
                    f"max|ref|={expected.abs().max().item():.6g}"
                )
            print(f"PASS gemm {shape_label} N={size_n} K={size_k} (padded {padded}) M={tokens} via {name}: "
                  f"max_abs_vs_triton={(actual - triton_out.float()).abs().max().item():.6g}",
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, default=ROOT / "build/kernels/marlin_dense")
    parser.add_argument("--device", type=int, default=0)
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
    print("PASS dense Marlin W8A16 M=1..5,16 against Triton W8A16 and the float reference "
          f"for all {len(SHAPES)} shapes (qkvz, draft head, Unit AAA int8 projections)",
          flush=True)


if __name__ == "__main__":
    main()
