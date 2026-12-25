"""Build the native SM80 CUDA Mistral 5 NemoChonk (GDP + DSA + MXFP4 MoE + Pixtral ViT) kernel pack."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any

if __package__:
    from . import _cuda_pack as pack
    from ._cuda_pack import validate_sm as _validate_sm  # used by the tests
else:
    import _cuda_pack as pack
    from _cuda_pack import validate_sm as _validate_sm

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "nemochonk_cuda"
OPS_SOURCE = SOURCE_DIR / "nemochonk_ops.cu"
MXFP4_SOURCE = SOURCE_DIR / "nemochonk_mxfp4.cu"
VISION_SOURCE = SOURCE_DIR / "nemochonk_vision.cu"

OPS_CUBIN = "nemochonk_ops.cubin"
MXFP4_CUBIN = "nemochonk_mxfp4.cubin"
VISION_CUBIN = "nemochonk_vision.cubin"

OPS_KERNELS: tuple[str, ...] = (
    "nemochonk_init_wide_residual_bf16",
    "nemochonk_scatter_vision_bf16",
    "nemochonk_embed_lookup_bf16",
    "nemochonk_wide_read_norm_bf16",
    "nemochonk_wide_read_dual_norm_bf16",
    "nemochonk_wide_write_read_norm_bf16",
    "nemochonk_wide_write_read_dual_norm_bf16",
    "nemochonk_rmsnorm_bf16",
    "nemochonk_layernorm_bf16",
    "nemochonk_clamped_relu2_bf16",
    "nemochonk_add_bf16",
    "nemochonk_concat_2_bf16",
    "nemochonk_bf16_gemv_bf16",
    "nemochonk_bf16_gemv_f32",
    "nemochonk_bf16_gemv_gate_down",
    "nemochonk_argmax_split_bf16",
    "nemochonk_argmax_split_f32",
    "nemochonk_argmax_merge_f32",
    "nemochonk_gdp_conv1d_qkv_silu",
    "nemochonk_gdp_recurrent",
    "nemochonk_gdp_o_norm_gate",
    "nemochonk_dsa_write_fp8_kv_and_idx",
    "nemochonk_dsa_write_bf16_kv_and_idx",
    "nemochonk_dsa_indexer_score",
    "nemochonk_dsa_indexer_topk",
    "nemochonk_dsa_mqa_splitkv",
    "nemochonk_dsa_mqa_merge",
    "nemochonk_dsa_mqa_tc_prefill",
    "nemochonk_sigmoid_bias_topk",
    "nemochonk_quantize_bf16_to_w8_rowmajor",
    "nemochonk_w8a16_gemv_bf16_m1",
    "nemochonk_w8a16_gemv_bf16_m1_2row",
    "nemochonk_w8a16_gemv_bf16_m2",
    "nemochonk_w8a16_gemv_bf16_m3",
    "nemochonk_w8a16_gemv_bf16_m4",
    "nemochonk_w8_dequant_bf16",
    "nemochonk_gdp_wy_prep",
    "nemochonk_gdp_conv1d_wy_prep_fused",
    "nemochonk_gdp_wy_scan",
    "nemochonk_gdp_wy_scan_cpasync",
    "nemochonk_gdp_wy_scan_cpasync_96",
    "nemochonk_dsa_indexer_score_tc",
    "nemochonk_gdp_conv1d_qkv_silu_prefill",
    "nemochonk_gdp_conv1d_qkv_commit_state",
    "nemochonk_gdp_step_fused_m1",
    "nemochonk_w8a16_qkvg_bf16_db_h2_m1",
    "nemochonk_dsa_qkv_idx_fused_m1",
    "nemochonk_dsa_write_fp8_kv_and_idx_ln",
    "nemochonk_lm_head_w8a16_argmax_m1",
    "nemochonk_w8a16_qkvg_bf16_db_m2",
    "nemochonk_w8a16_qkvg_bf16_db_m3",
    "nemochonk_gdp_step_fused_multi",
    "nemochonk_dsa_qkv_idx_fused_m2",
    "nemochonk_dsa_qkv_idx_fused_m3",
    "nemochonk_lm_head_w8a16_argmax_m2",
    "nemochonk_lm_head_w8a16_argmax_m3",
    "nemochonk_restore_gdp_snapshots_all",
    "nemochonk_quantize_bf16_to_w4g32_rowmajor",
    "nemochonk_lm_head_w4g32_argmax_m1",
    "nemochonk_dsa_topk_dec_p1_hist11",
    "nemochonk_dsa_topk_dec_p2_collect",
    "nemochonk_dsa_topk_dec_p3_finish",
)

MXFP4_KERNELS: tuple[str, ...] = (
    "nemochonk_mxfp4_w1_relu2_gemv",
    "nemochonk_zero_u32",
    "nemochonk_mxfp4_w2_exp_gemv",
    "nemochonk_moe_reduce_rmsnorm_bf16",
    "nemochonk_moe_group_tokens",
    "nemochonk_moe_gather_z_fp16",
    "nemochonk_mxfp4_grouped_w1_relu2",
    "nemochonk_mxfp4_grouped_w2_exp",
)

VISION_KERNELS: tuple[str, ...] = (
    "nemochonk_vit_patchify_bf16",
    "nemochonk_vit_rope_interleaved_bf16",
    "nemochonk_vit_attn_bf16",
    "nemochonk_vit_swiglu_bf16",
    "nemochonk_vit_patch_merge_bf16",
    "nemochonk_vit_gelu_tanh_bf16",
)


def compile_cubin(
    nvcc: str, source: Path, output: Path, *, sm: int = 80
) -> subprocess.CompletedProcess[str]:
    command = [
        nvcc,
        "-std=c++17",
        "-O3",
        "--use_fast_math",
        f"-arch=sm_{sm}",
        "-cubin",
        "-Xptxas=-v",
        f"-I{SOURCE_DIR}",
        "-o",
        str(output),
        str(source),
    ]
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)


def build_pack(out_dir: Path, *, nvcc: str | None = None, sm: int = 80) -> dict[str, Any]:
    specs = (
        (OPS_SOURCE, out_dir / OPS_CUBIN, OPS_KERNELS),
        (MXFP4_SOURCE, out_dir / MXFP4_CUBIN, MXFP4_KERNELS),
        (VISION_SOURCE, out_dir / VISION_CUBIN, VISION_KERNELS),
    )

    return pack.build_cubin_pack(
        out_dir, "sm80-nemochonk-cuda-pack-v1", specs, compile_cubin, nvcc=nvcc, sm=sm
    )


def main(argv: list[str] | None = None) -> int:
    plan = {
        "sources": [
            str(OPS_SOURCE.relative_to(ROOT)),
            str(MXFP4_SOURCE.relative_to(ROOT)),
            str(VISION_SOURCE.relative_to(ROOT)),
        ],
        "total_kernels": len(OPS_KERNELS) + len(MXFP4_KERNELS) + len(VISION_KERNELS),
    }
    return pack.cubin_pack_main(
        argv, "Build NemoChonk SM80 CUDA kernel pack", ".local/nemochonk-kernels", plan, build_pack
    )


if __name__ == "__main__":
    raise SystemExit(main())
