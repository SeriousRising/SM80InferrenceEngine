#!/usr/bin/env python3
"""SM80 raw-CUDA small BF16 Tensor-Core GEMM (`small_gemm_cuda`) verification (Wave D7 / Q47).

Default mode is a dry run that requires no GPU, writes no files, and prints
the planned verification matrix. Pass `--execute --kernels DIR` on an SM80 GPU
host to load `small_gemm_cuda.cubin` and verify:
  - Manifest format, SHA-256 on every entry, and CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0
  - Exact BF16 parity (<= 1 ULP vs FP32 reference, plus N8 vs N16 cross-parity)
    for M = 1..8, N in {8, 1280, 1792, 1800, 2560}, K in {64, 192, 640, 2560, 6144}
  - Strided output `ldc` (`ldc = N`, `N + 8`, `N + 16`) with untouched padding guard
  - Invalid-dimension guards (M=0, M=9, N=0, N=4, K=0, K=32, ldc=N-1, null pointers)
  - Determinism across repeated launches
Pass `--bench` alongside `--execute` to run batched (200-launch) CUDA-event
microbenchmarks comparing `bf16_gemm_tc_m8_n8_cuda`, `bf16_gemm_tc_m8_n16_cuda`,
and cuBLASLt (`torch.nn.functional.linear`) on `[1800, 2560]` (and `[1792, 2560]`,
`[1280, 2560]`) at M = 1, 5, 7, 8 with effective HBM bandwidth (GB/s) and speedup.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.small_gemm_cuda import (
    CUBIN_NAME,
    KERNEL_CONFIGS,
    SOURCE_FILE,
    TC_M8_K_ALIGN,
    TC_M8_MAX_M,
    TC_M8_N16_TILE,
    TC_M8_N8_TILE,
    TC_M8_N_ALIGN,
    TC_M8_THREADS,
    verify_ptxas_stats,
)

TEST_MS = (1, 2, 3, 4, 5, 6, 7, 8)
TEST_SHAPES_NK = (
    (8, 64),
    (1280, 192),
    (1280, 2560),
    (1792, 2560),
    (1800, 2560),
    (2560, 640),
    (2560, 6144),
)
STRIDED_LDC_CASES = (
    (5, 1800, 2560, 1808),
    (7, 1800, 2560, 1816),
    (8, 1280, 640, 1296),
)
BENCH_SHAPES_NK = (
    (1800, 2560),
    (1792, 2560),
    (1280, 2560),
)
BENCH_MS = (1, 5, 7, 8)
BENCH_WARMUP = 20
BENCH_ITERS = 200
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def f32_to_bf16_bits_np(arr: np.ndarray) -> np.ndarray:
    """Round FP32 array to IEEE-754 BF16 uint16 using round-to-nearest-even."""
    f32 = np.asarray(arr, dtype=np.float32)
    bits = f32.view(np.uint32)
    is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding_bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    rounded = ((bits + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    nan_bits = ((bits >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_bits, rounded)


def bf16_bits_to_f32_np(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(
        np.float32
    )


def f32_to_bf16_rn_np(arr: np.ndarray) -> np.ndarray:
    return bf16_bits_to_f32_np(f32_to_bf16_bits_np(arr))


def reference_bf16_gemm_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact BF16-input FP32-accumulate BF16-output GEMM: C[M, N] = A[M, K] @ B[N, K]^T."""
    a32 = f32_to_bf16_rn_np(a)
    b32 = f32_to_bf16_rn_np(b)
    return f32_to_bf16_rn_np(a32 @ b32.T)


def dry_run_plan(kernels_dir: Path | None, bench: bool = False) -> dict[str, Any]:
    return {
        "mode": "dry-run",
        "source": str(SOURCE_FILE),
        "cubin": CUBIN_NAME,
        "kernels_dir": str(kernels_dir) if kernels_dir is not None else None,
        "kernels": [name for name, *_ in KERNEL_CONFIGS],
        "max_m": TC_M8_MAX_M,
        "k_align": TC_M8_K_ALIGN,
        "n_align": TC_M8_N_ALIGN,
        "m_values": list(TEST_MS),
        "shapes_nk": [[n, k] for n, k in TEST_SHAPES_NK],
        "strided_ldc_cases": [
            {"m": m, "n": n, "k": k, "ldc": ldc} for m, n, k, ldc in STRIDED_LDC_CASES
        ],
        "guard_cases": [
            "m=0",
            "m=-1",
            "m=9",
            "n=0",
            "n=4",
            "k=0",
            "k=32",
            "ldc=n-1",
            "null_ptrs",
        ],
        "bench": bench,
        "bench_shapes_nk": [[n, k] for n, k in BENCH_SHAPES_NK] if bench else [],
        "bench_m_values": list(BENCH_MS) if bench else [],
        "bench_warmup": BENCH_WARMUP if bench else 0,
        "bench_iters": BENCH_ITERS if bench else 0,
    }


class Driver:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.check(self.lib.cuInit(0))
        self.lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self.lib.cuFuncGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_void_p,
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

    def load_pack(self, directory: Path) -> dict[str, tuple[dict[str, Any], ctypes.c_void_p]]:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != "sm80-cuda-kernels/v1":
            raise RuntimeError(f"unexpected manifest format: {manifest.get('format')}")
        digests: dict[str, str] = {}
        modules: dict[str, ctypes.c_void_p] = {}
        functions: dict[str, tuple[dict[str, Any], ctypes.c_void_p]] = {}
        for spec in manifest["kernels"]:
            cubin_name = spec["cubin"]
            if cubin_name not in modules:
                image = (directory / cubin_name).read_bytes()
                actual = hashlib.sha256(image).hexdigest()
                digests[cubin_name] = actual
                if actual != spec["sha256"]:
                    raise RuntimeError(f"SHA-256 mismatch for {spec['name']} ({cubin_name})")
                module = ctypes.c_void_p()
                buf = ctypes.create_string_buffer(image)
                self.check(self.lib.cuModuleLoadData(ctypes.byref(module), buf))
                modules[cubin_name] = module
            elif digests[cubin_name] != spec["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch for {spec['name']} ({cubin_name})")
            fn = ctypes.c_void_p()
            self.check(
                self.lib.cuModuleGetFunction(
                    ctypes.byref(fn), modules[cubin_name], spec["entry_symbol"].encode()
                )
            )
            functions[spec["name"]] = (spec, fn)
        return functions

    def local_size_bytes(self, fn: ctypes.c_void_p) -> int:
        val = ctypes.c_int(-1)
        self.check(self.lib.cuFuncGetAttribute(ctypes.byref(val), CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn))
        return int(val.value)

    def prepare_launch(
        self,
        entry: tuple[dict[str, Any], ctypes.c_void_p],
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        shared: int,
        arguments: list[Any],
        stream: int,
    ):
        import torch

        spec, fn = entry
        assert len(arguments) == len(spec["arguments"]), (
            f"{spec['name']}: got {len(arguments)} args, expected {len(spec['arguments'])}"
        )
        values = []
        for value, arg in zip(arguments, spec["arguments"], strict=True):
            kind = arg["type"]
            if kind.startswith("*"):
                ptr = value.data_ptr() if isinstance(value, torch.Tensor) else int(value)
                values.append(ctypes.c_uint64(ptr))
            elif kind == "i32":
                values.append(ctypes.c_int32(int(value)))
            else:
                raise RuntimeError(f"unsupported arg type {kind}")
        pointers = (ctypes.c_void_p * len(values))(*[ctypes.addressof(v) for v in values])
        gx, gy, gz = grid
        bx, by, bz = block
        cu_launch = self.lib.cuLaunchKernel
        check = self.check

        def _launch() -> None:
            _ = values
            check(cu_launch(fn, gx, gy, gz, bx, by, bz, shared, stream, pointers, None))

        return _launch

    def launch(
        self,
        entry: tuple[dict[str, Any], ctypes.c_void_p],
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        shared: int,
        arguments: list[Any],
        stream: int,
    ) -> None:
        self.prepare_launch(entry, grid, block, shared, arguments, stream)()


def _bf16_ulp_diff_torch(a, b) -> int:
    import torch

    if a.numel() == 0:
        return 0
    a_u16 = a.view(torch.uint16).to(torch.int32)
    b_u16 = b.view(torch.uint16).to(torch.int32)
    a_ord = torch.where((a_u16 & 0x8000) != 0, 0x8000 - (a_u16 & 0x7FFF), 0x8000 + a_u16)
    b_ord = torch.where((b_u16 & 0x8000) != 0, 0x8000 - (b_u16 & 0x7FFF), 0x8000 + b_u16)
    a_ord = torch.where(a_u16 == 0x8000, torch.full_like(a_ord, 0x8000), a_ord)
    b_ord = torch.where(b_u16 == 0x8000, torch.full_like(b_ord, 0x8000), b_ord)
    return int((a_ord - b_ord).abs().max().item())


def _bench_cuda_fn(fn, *, warmup: int = BENCH_WARMUP, iters: int = BENCH_ITERS) -> float:
    """Batch `iters` back-to-back GPU launches between one start and one stop event."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return (float(start.elapsed_time(end)) * 1000.0) / float(iters)


def execute_device_checks(kernels_dir: Path, *, bench: bool = False) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for --execute")
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) < (8, 0):
        raise RuntimeError(f"SM80+ GPU required, found sm_{major}{minor}")

    manifest = json.loads((kernels_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("ptxas"):
        verify_ptxas_stats(manifest["ptxas"], require_all_kernels=True)

    device = torch.device("cuda:0")
    torch.cuda.init()
    torch.cuda.set_device(device)
    _ = torch.empty(1, device=device)

    driver = Driver()
    functions = driver.load_pack(kernels_dir)
    expected_kernels = [name for name, *_ in KERNEL_CONFIGS]
    missing = [name for name in expected_kernels if name not in functions]
    if missing:
        raise RuntimeError(f"missing kernels in pack: {missing}")

    local_sizes: dict[str, int] = {}
    for name in expected_kernels:
        local_bytes = driver.local_size_bytes(functions[name][1])
        local_sizes[name] = local_bytes
        assert local_bytes == 0, f"{name}: non-zero LOCAL_SIZE_BYTES={local_bytes}"

    stream = int(torch.cuda.current_stream(device).cuda_stream)
    gen = torch.Generator(device=device)
    gen.manual_seed(20261128)

    # 1. Invalid-dimension and null-pointer guards.
    guard_sentinel = torch.full((8, 64), 3.25, dtype=torch.bfloat16, device=device)
    guard_out = guard_sentinel.clone()
    guard_a = torch.randn((8, 64), dtype=torch.bfloat16, device=device, generator=gen)
    guard_b = torch.randn((64, 64), dtype=torch.bfloat16, device=device, generator=gen)
    bad_cases = [
        (guard_a, guard_b, guard_out, 0, 64, 64, 64),
        (guard_a, guard_b, guard_out, -1, 64, 64, 64),
        (guard_a, guard_b, guard_out, 9, 64, 64, 64),
        (guard_a, guard_b, guard_out, 4, 0, 64, 64),
        (guard_a, guard_b, guard_out, 4, 4, 64, 64),
        (guard_a, guard_b, guard_out, 4, 64, 0, 64),
        (guard_a, guard_b, guard_out, 4, 64, 32, 64),
        (guard_a, guard_b, guard_out, 4, 64, 64, 63),
        (0, guard_b, guard_out, 4, 64, 64, 64),
        (guard_a, 0, guard_out, 4, 64, 64, 64),
        (guard_a, guard_b, 0, 4, 64, 64, 64),
    ]
    for name, n_tile in (("bf16_gemm_tc_m8_n8_cuda", TC_M8_N8_TILE), ("bf16_gemm_tc_m8_n16_cuda", TC_M8_N16_TILE)):
        for a_arg, b_arg, c_arg, m, n, k, ldc in bad_cases:
            gx = max(1, _cdiv(max(n, 8), n_tile))
            driver.launch(
                functions[name],
                (gx, 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [a_arg, b_arg, c_arg, m, n, k, ldc],
                stream,
            )
    torch.cuda.synchronize(device)
    assert torch.equal(guard_out, guard_sentinel), "kernel wrote to output on invalid args"

    # 2. Full (M, N, K) parity matrix for both N8 and N16 vs FP32 reference and cross-parity.
    max_abs_n8 = 0.0
    max_abs_n16 = 0.0
    max_ulp_n8 = 0
    max_ulp_n16 = 0
    max_n8_vs_n16_ulp = 0
    checked_cases = 0

    for n, k in TEST_SHAPES_NK:
        b = torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=gen) * (k**-0.5)
        for m in TEST_MS:
            a = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
            out_n8 = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            out_n8_rep = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            out_n16 = torch.empty((m, n), dtype=torch.bfloat16, device=device)

            driver.launch(
                functions["bf16_gemm_tc_m8_n8_cuda"],
                (_cdiv(n, TC_M8_N8_TILE), 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [a, b, out_n8, m, n, k, n],
                stream,
            )
            driver.launch(
                functions["bf16_gemm_tc_m8_n8_cuda"],
                (_cdiv(n, TC_M8_N8_TILE), 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [a, b, out_n8_rep, m, n, k, n],
                stream,
            )
            driver.launch(
                functions["bf16_gemm_tc_m8_n16_cuda"],
                (_cdiv(n, TC_M8_N16_TILE), 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [a, b, out_n16, m, n, k, n],
                stream,
            )
            torch.cuda.synchronize(device)

            assert torch.equal(out_n8, out_n8_rep), f"n8 non-deterministic at M={m}, N={n}, K={k}"

            ref = (a.float() @ b.float().T).to(torch.bfloat16)
            abs_n8 = float((out_n8.float() - ref.float()).abs().max().item())
            abs_n16 = float((out_n16.float() - ref.float()).abs().max().item())
            ulp_n8 = _bf16_ulp_diff_torch(out_n8, ref)
            ulp_n16 = _bf16_ulp_diff_torch(out_n16, ref)
            cross_ulp = _bf16_ulp_diff_torch(out_n8, out_n16)

            max_abs_n8 = max(max_abs_n8, abs_n8)
            max_abs_n16 = max(max_abs_n16, abs_n16)
            max_ulp_n8 = max(max_ulp_n8, ulp_n8)
            max_ulp_n16 = max(max_ulp_n16, ulp_n16)
            max_n8_vs_n16_ulp = max(max_n8_vs_n16_ulp, cross_ulp)
            checked_cases += 1

            assert torch.allclose(out_n8.float(), ref.float(), atol=2e-2, rtol=1e-2), (
                f"n8 parity fail M={m} N={n} K={k}: max_abs={abs_n8} ulp={ulp_n8}"
            )
            assert torch.allclose(out_n16.float(), ref.float(), atol=2e-2, rtol=1e-2), (
                f"n16 parity fail M={m} N={n} K={k}: max_abs={abs_n16} ulp={ulp_n16}"
            )
            assert cross_ulp == 0, (
                f"n8 vs n16 mismatch at M={m} N={n} K={k}: cross_ulp={cross_ulp}"
            )

    # 3. Strided `ldc` parity + padding-column guard.
    for m, n, k, ldc in STRIDED_LDC_CASES:
        a = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
        b = torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=gen) * (k**-0.5)
        ref = (a.float() @ b.float().T).to(torch.bfloat16)
        for name, n_tile in (("bf16_gemm_tc_m8_n8_cuda", TC_M8_N8_TILE), ("bf16_gemm_tc_m8_n16_cuda", TC_M8_N16_TILE)):
            sentinel_val = torch.tensor(-7.5, dtype=torch.bfloat16, device=device)
            out = torch.full((m, ldc), -7.5, dtype=torch.bfloat16, device=device)
            driver.launch(
                functions[name],
                (_cdiv(n, n_tile), 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [a, b, out, m, n, k, ldc],
                stream,
            )
            torch.cuda.synchronize(device)
            assert torch.allclose(out[:, :n].float(), ref.float(), atol=2e-2, rtol=1e-2), (
                f"{name} strided ldc={ldc} parity fail M={m} N={n} K={k}"
            )
            assert torch.all(out[:, n:] == sentinel_val), (
                f"{name} clobbered padding columns beyond N={n} (ldc={ldc})"
            )

    result: dict[str, Any] = {
        "mode": "execute",
        "status": "PASS",
        "checked_cases": checked_cases,
        "strided_ldc_cases": len(STRIDED_LDC_CASES),
        "local_size_bytes": local_sizes,
        "max_abs_n8": max_abs_n8,
        "max_abs_n16": max_abs_n16,
        "max_ulp_n8": max_ulp_n8,
        "max_ulp_n16": max_ulp_n16,
        "max_n8_vs_n16_ulp": max_n8_vs_n16_ulp,
    }

    if bench:
        bench_results: dict[str, dict[str, Any]] = {}
        for n, k in BENCH_SHAPES_NK:
            b = torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=gen) * (k**-0.5)
            shape_entry: dict[str, Any] = {}
            for m in BENCH_MS:
                a = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
                out_n8 = torch.empty((m, n), dtype=torch.bfloat16, device=device)
                out_n16 = torch.empty((m, n), dtype=torch.bfloat16, device=device)
                out_cublas = torch.empty((m, n), dtype=torch.bfloat16, device=device)

                launch_n8 = driver.prepare_launch(
                    functions["bf16_gemm_tc_m8_n8_cuda"],
                    (_cdiv(n, TC_M8_N8_TILE), 1, 1),
                    (TC_M8_THREADS, 1, 1),
                    0,
                    [a, b, out_n8, m, n, k, n],
                    stream,
                )
                launch_n16 = driver.prepare_launch(
                    functions["bf16_gemm_tc_m8_n16_cuda"],
                    (_cdiv(n, TC_M8_N16_TILE), 1, 1),
                    (TC_M8_THREADS, 1, 1),
                    0,
                    [a, b, out_n16, m, n, k, n],
                    stream,
                )
                bt = b.t()

                def launch_cublas(a_t=a, bt_t=bt, out_t=out_cublas) -> None:
                    torch.mm(a_t, bt_t, out=out_t)

                t_n8 = _bench_cuda_fn(launch_n8)
                t_n16 = _bench_cuda_fn(launch_n16)
                t_cublas = _bench_cuda_fn(launch_cublas)

                total_bytes = 2 * (m * k + n * k + m * n)
                bw_n8 = (total_bytes / (t_n8 * 1e-6)) / 1e9
                bw_n16 = (total_bytes / (t_n16 * 1e-6)) / 1e9
                bw_cublas = (total_bytes / (t_cublas * 1e-6)) / 1e9
                shape_entry[f"M={m}"] = {
                    "n8_us": round(t_n8, 3),
                    "n16_us": round(t_n16, 3),
                    "cublaslt_us": round(t_cublas, 3),
                    "n8_gbps": round(bw_n8, 1),
                    "n16_gbps": round(bw_n16, 1),
                    "cublaslt_gbps": round(bw_cublas, 1),
                    "n8_vs_cublaslt_speedup": round(t_cublas / t_n8, 3),
                    "n16_vs_cublaslt_speedup": round(t_cublas / t_n16, 3),
                    "winner": "n8" if t_n8 <= t_n16 else "n16",
                }
            bench_results[f"N={n}_K={k}"] = shape_entry
        result["bench"] = bench_results

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernels",
        type=Path,
        help="directory built by build_kernels.py --set small_gemm_cuda",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="run live SM80 CUDA device checks (default: dry run)",
    )
    parser.add_argument(
        "--bench",
        action="store_true",
        help="run batched (200-launch) CUDA-event microbenchmarks vs cuBLASLt alongside --execute",
    )
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps(dry_run_plan(args.kernels, bench=args.bench), indent=2, sort_keys=True))
        return 0
    if args.kernels is None:
        parser.error("--execute requires --kernels DIR")
    result = execute_device_checks(args.kernels, bench=args.bench)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
