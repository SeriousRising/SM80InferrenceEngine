"""Build the native SM80 CUDA Qwen3.8-27B (NVFP4 + FP8 + W4G32 + GDN + GQA + DFlash2) kernel pack."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

if __package__:
    from ._cuda_test_common import parse_ptxas_v, verify_ptxas
else:
    from _cuda_test_common import parse_ptxas_v, verify_ptxas

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "qwen38_27b_cuda"
GEMM_SOURCE = SOURCE_DIR / "qwen38_gemm_fp8_nvfp4.cu"
GDN_ATTN_SOURCE = SOURCE_DIR / "qwen38_gdn_attn.cu"

GEMM_CUBIN = "qwen38_gemm_fp8_nvfp4.cubin"
GDN_ATTN_CUBIN = "qwen38_gdn_attn.cubin"
MANIFEST_FORMAT = "sm80-qwen38-27b-cuda-pack-v1"

MAX_STATIC_SMEM_BYTES = 48 * 1024
SM_CHOICES = (80, 86)

GEMM_KERNELS: tuple[str, ...] = (
    "q38_fp8_gemv_bf16",
    "q38_fp8_gemv_f32",
    "q38_fp8_dequant_bf16_2d",
    "q38_nvfp4_gate_up_swiglu",
    "q38_nvfp4_down_add",
    "q38_nvfp4_dequant_bf16_2d",
    "q38_nvfp4_direct_hmma_prefill",
    "q38_lm_head_fp8_argmax",
    "q38_quantize_bf16_to_w4g32",
    "q38_w4g32_gemv_bf16",
    "q38_w4g32_gemv_f32",
    "q38_lm_head_w4g32_argmax",
    "q38_bf16_gemv",
)

GDN_ATTN_KERNELS: tuple[str, ...] = (
    "q38_rmsnorm",
    "q38_add_rmsnorm",
    "q38_embed_lookup",
    "q38_gdn_conv_step_multi",
    "q38_gdn_recurrence_norm_multi",
    "q38_gdn_restore_snapshots_all",
    "q38_gdn_prefill_conv_silu",
    "q38_gdn_prefill_recurrence_norm",
    "q38_attn_qk_norm_rope_kv_write",
    "q38_gqa_gated_decode",
    "q38_gqa_gated_decode_merge",
    "q38_gqa_gated_prefill",
    "q38_swiglu_bf16",
    "q38_dflash2_concat_taps",
    "q38_dflash2_conv_side",
    "q38_dflash2_qk_norm_rope_kv",
    "q38_dflash2_swa_attn",
    "q38_dflash2_selector_walk",
)

_EXTERN_C_KERNEL_RE = re.compile(
    r'extern\s+"C"\s+__global__(?:\s+__launch_bounds__\s*\([^)]*\))?\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(',
    re.MULTILINE,
)


def _validate_sm(sm: int) -> int:
    if isinstance(sm, bool) or sm not in SM_CHOICES:
        raise ValueError(f"unsupported sm {sm!r}; expected one of {SM_CHOICES}")
    return sm


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_extern_c_kernels(source: Path) -> tuple[str, ...]:
    text = source.read_text(encoding="utf-8")
    return tuple(m.group(1) for m in _EXTERN_C_KERNEL_RE.finditer(text))


def nvcc_command(nvcc: str, source: Path, output: Path, *, sm: int = 80) -> list[str]:
    _validate_sm(sm)
    return [
        nvcc,
        "-std=c++17",
        f"-arch=sm_{sm}",
        "--cubin",
        "-O3",
        "--use_fast_math",
        "-Xptxas",
        "-v",
        f"-I{SOURCE_DIR}",
        "-o",
        str(output),
        str(source),
    ]


def compile_cubin(
    nvcc: str, source: Path, output: Path, *, sm: int = 80
) -> tuple[str, dict[str, dict[str, int]]]:
    cmd = nvcc_command(nvcc, source, output, sm=sm)
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"nvcc failed ({proc.returncode}) for {source.name}:\n{proc.stderr}\n{proc.stdout}"
        )
    ptxas = parse_ptxas_v(proc.stderr)
    return proc.stderr, ptxas


def build_pack(out_dir: Path, *, nvcc: str | None = None, sm: int = 80) -> dict[str, Any]:
    _validate_sm(sm)
    nvcc_bin = nvcc or shutil.which("nvcc")
    if not nvcc_bin:
        raise RuntimeError("nvcc not found in PATH; pass --nvcc /path/to/nvcc")
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = (
        (GEMM_SOURCE, out_dir / GEMM_CUBIN, GEMM_KERNELS),
        (GDN_ATTN_SOURCE, out_dir / GDN_ATTN_CUBIN, GDN_ATTN_KERNELS),
    )

    manifest_cubins: dict[str, Any] = {}
    for src, dst, expected_kernels in specs:
        stderr, ptxas = compile_cubin(nvcc_bin, src, dst, sm=sm)
        verify_ptxas(
            ptxas,
            expected_names=expected_kernels,
            max_smem_bytes=MAX_STATIC_SMEM_BYTES,
        )
        manifest_cubins[dst.name] = {
            "source": str(src.relative_to(ROOT)),
            "sha256": _sha256_file(dst),
            "bytes": dst.stat().st_size,
            "kernels": {k: ptxas[k] for k in expected_kernels},
            "ptxas_log": stderr.strip(),
        }

    manifest = {
        "format": MANIFEST_FORMAT,
        "arch": f"sm_{sm}",
        "cubins": manifest_cubins,
        "total_kernels": len(GEMM_KERNELS) + len(GDN_ATTN_KERNELS),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Qwen3.8-27B SM80 CUDA kernel pack")
    ap.add_argument("--out", default=".local/qwen38-27b-kernels")
    ap.add_argument("--nvcc", default=None)
    ap.add_argument("--sm", type=int, default=80, choices=SM_CHOICES)
    ap.add_argument("--execute", action="store_true", help="Compile cubins (dry-run by default)")
    args = ap.parse_args(argv)
    if not args.execute:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "out": args.out,
                    "sm": args.sm,
                    "sources": [
                        str(GEMM_SOURCE.relative_to(ROOT)),
                        str(GDN_ATTN_SOURCE.relative_to(ROOT)),
                    ],
                    "cubins": [GEMM_CUBIN, GDN_ATTN_CUBIN],
                    "total_kernels": len(GEMM_KERNELS) + len(GDN_ATTN_KERNELS),
                },
                indent=2,
            )
        )
        return 0
    manifest = build_pack(Path(args.out), nvcc=args.nvcc, sm=args.sm)
    print(
        json.dumps(
            {
                "built": True,
                "arch": manifest["arch"],
                "total_kernels": manifest["total_kernels"],
                "cubins": {
                    k: {"sha256": v["sha256"][:16], "bytes": v["bytes"]}
                    for k, v in manifest["cubins"].items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
