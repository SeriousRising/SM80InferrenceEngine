"""Build the native SM80 CUDA Qwen3.8-27B (NVFP4 + FP8 + W4G32 + GDN + GQA + DFlash2) kernel pack."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
from typing import Any

if __package__:
    from . import _cuda_pack as pack
    from ._cuda_pack import validate_sm as _validate_sm
else:
    import _cuda_pack as pack
    from _cuda_pack import validate_sm as _validate_sm

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "qwen38_27b_cuda"
GEMM_SOURCE = SOURCE_DIR / "qwen38_gemm_fp8_nvfp4.cu"
GDN_ATTN_SOURCE = SOURCE_DIR / "qwen38_gdn_attn.cu"

GEMM_CUBIN = "qwen38_gemm_fp8_nvfp4.cubin"
GDN_ATTN_CUBIN = "qwen38_gdn_attn.cubin"
MANIFEST_FORMAT = "sm80-qwen38-27b-cuda-pack-v1"

GEMM_KERNELS: tuple[str, ...] = (
    "q38_fp8_gemv_bf16",
    "q38_fp8_gemv_f32",
    "q38_fp8_dequant_bf16_2d",
    "q38_nvfp4_gate_up_swiglu",
    "q38_nvfp4_down_add",
    "q38_nvfp4_dequant_bf16_2d",
    "q38_lm_head_fp8_argmax",
    "q38_quantize_bf16_to_w4g32",
    "q38_w4g32_gemv_bf16",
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
)

_EXTERN_C_KERNEL_RE = re.compile(
    r'extern\s+"C"\s+__global__(?:\s+__launch_bounds__\s*\([^)]*\))?\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(',
    re.MULTILINE,
)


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
) -> subprocess.CompletedProcess[str]:
    command = nvcc_command(nvcc, source, output, sm=sm)
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)


def build_pack(out_dir: Path, *, nvcc: str | None = None, sm: int = 80) -> dict[str, Any]:
    specs = (
        (GEMM_SOURCE, out_dir / GEMM_CUBIN, GEMM_KERNELS),
        (GDN_ATTN_SOURCE, out_dir / GDN_ATTN_CUBIN, GDN_ATTN_KERNELS),
    )

    return pack.build_cubin_pack(out_dir, MANIFEST_FORMAT, specs, compile_cubin, nvcc=nvcc, sm=sm)


def main(argv: list[str] | None = None) -> int:
    plan = {
        "sources": [
            str(GEMM_SOURCE.relative_to(ROOT)),
            str(GDN_ATTN_SOURCE.relative_to(ROOT)),
        ],
        "cubins": [GEMM_CUBIN, GDN_ATTN_CUBIN],
        "total_kernels": len(GEMM_KERNELS) + len(GDN_ATTN_KERNELS),
    }
    return pack.cubin_pack_main(
        argv, "Build Qwen3.8-27B SM80 CUDA kernel pack", ".local/qwen38-27b-kernels", plan, build_pack
    )


if __name__ == "__main__":
    raise SystemExit(main())
