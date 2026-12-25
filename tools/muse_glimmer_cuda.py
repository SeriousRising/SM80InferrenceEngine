"""Build the native SM80 CUDA Muse Glimmer 1.5 30B NVFP4 + 50L ViT-G/14 kernel pack."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any

if __package__:
    from . import _cuda_pack as pack
else:
    import _cuda_pack as pack

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "muse_glimmer_cuda"
OPS_SOURCE = SOURCE_DIR / "muse_ops.cu"
VISION_SOURCE = SOURCE_DIR / "muse_vision.cu"
MARLIN_SOURCE = SOURCE_DIR / "muse_marlin_nvfp4.cu"

OPS_CUBIN = "muse_ops.cubin"
VISION_CUBIN = "muse_vision.cubin"
MARLIN_CUBIN = "muse_marlin_nvfp4.cubin"
MANIFEST_FORMAT = "sm80-muse-glimmer-cuda-pack-v1"

OPS_KERNELS: tuple[str, ...] = (
    "mg_nvfp4_embed_lookup",
    "mg_gemma_rmsnorm",
    "mg_plain_rmsnorm",
    "mg_post_norm_residual_add",
    "mg_post_norm_res_pre_norm",
    "mg_qk_norm_rope_kv_write",
    "mg_gqa_gated_decode_split",
    "mg_gqa_gated_decode_merge",
    "mg_nvfp4_dequant_bf16_2d",
    "mg_nvfp4_gemv_bf16",
    "mg_bf16_logits_softcap_and_argmax",
    "mg_swiglu_bf16",
    "mg_concat_5_taps",
    "mg_scatter_vision",
    "mg_dflash_grouped_conv",
    "mg_dflash_qk_norm_rope_blk",
    "mg_dflash_cand_scores",
    "mg_dflash_cand_walk_greedy",
    "mg_bf16_logits_softcap_top16_s1",
    "mg_bf16_logits_softcap_top16_s2",
    "mg_dflash_conv_finish_res_rmsnorm",
    "mg_concat_5_taps_dyn",
    "mg_dflash_kv_ctx_fused_dyn",
    "mg_dflash_bidir_attn_tc_split",
    "mg_dflash_bidir_attn_merge",
    "mg_gqa_gated_prefill_v2",
    "mg_gqa_gated_decode_tc_v3_m1",
    "mg_gqa_gated_decode_tc_v3_m16",
    "mg_gqa_gated_decode_merge_v3",
    "mg_bf16_logits_softcap_top64_s1",
    "mg_bf16_logits_softcap_top64_s2",
    "mg_precompute_rope_cos_sin",
    "mg_qk_norm_rope_kv_write_tbl",
    "mg_qk_norm_rope_kv_write_tbl_v2",
    "mg_dflash_cand_walk_sampled",
    "mg_bf16_logits_argmax_s1",
    "mg_bf16_logits_argmax_s2",
    "mg_puli_hadamard512_mul_d_bf16",
    "mg_puli_embed_lookup_bf16",
    "mg_puli_repack_ternary_and_dequant_bf16",
    "mg_puli_dequant_quad_bf16",
    "mg_puli_ternary_gemv_bf16",
    "mg_puli_quad_gemv_bf16",
)

VISION_KERNELS: tuple[str, ...] = (
    "mg_vit_add_pos_emb_ij",
    "mg_vit_layernorm_bf16",
    "mg_vit_permute_gather",
    "mg_vit_attn_bf16",
    "mg_mxfp8_dequant_bf16_2d",
    "mg_vit_bias_gelu_exact",
    "mg_vit_bias_add_residual",
    "mg_vit_pixel_shuffle_channel_major",
    "mg_vit_attn_tc_bf16",
    "mg_vit_qkv_bias_rope_2d_neox",
    "mg_vit_bias_gelu_exact_vec",
    "mg_vit_bias_res_layernorm_bf16",
)

MARLIN_KERNELS: tuple[str, ...] = (
    "mg_dense_nvfp4_n256_m8_sk1",
    "mg_dense_nvfp4_n256_m16_sk1",
    "mg_dense_nvfp4_n64_m8_sk1",
    "mg_dense_nvfp4_n64_m16_sk1",
    "mg_dense_nvfp4_n64_k128_m8_sk1_swiglu",
    "mg_dense_nvfp4_n64_k128_m16_sk1_swiglu",
    "mg_dense_nvfp4_n64_t32_m8_sk1",
    "mg_dense_nvfp4_n64_k128_m8_part",
    "mg_dense_nvfp4_n64_k128_m16_part",
    "mg_dense_nvfp4_n64_t32_m8_part",
    "mg_dense_nvfp4_n64_t32_m16_part",
    "mg_dense_reduce_splitk_qk_norm_rope_kv_write",
    "mg_dense_reduce_splitk_qk_norm_rope_kv_write_tbl",
    "mg_dense_reduce_splitk_bf16",
    "mg_dense_reduce_splitk_post_norm_res_pre_norm",
    "mg_dense_nvfp4_n64_k128_m1_s5_sk1_swiglu",
    "mg_dense_nvfp4_n64_k128_m1_streamk",
    "mg_dense_reduce_sk1_post_norm_res_pre_norm_t1024",
    "mg_dense_reduce_splitk_post_norm_res_pre_norm_t1024",
)


def compile_cubin(
    nvcc: str,
    source: Path,
    output: Path,
    extra_flags: tuple[str, ...] = (),
    *,
    sm: int = 80,
) -> subprocess.CompletedProcess[str]:
    command = [
        nvcc,
        "-std=c++17",
        f"-arch=sm_{sm}",
        "--cubin",
        "-O3",
        "--use_fast_math",
        "-Xptxas",
        "-v",
        f"-I{SOURCE_DIR}",
        *extra_flags,
        "-o",
        str(output),
        str(source),
    ]
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)


def build_pack(out_dir: Path, *, nvcc: str | None = None, sm: int = 80) -> dict[str, Any]:
    specs = (
        (OPS_SOURCE, out_dir / OPS_CUBIN, OPS_KERNELS, ()),
        (VISION_SOURCE, out_dir / VISION_CUBIN, VISION_KERNELS, ()),
        (MARLIN_SOURCE, out_dir / MARLIN_CUBIN, MARLIN_KERNELS, ("--expt-relaxed-constexpr",)),
    )

    return pack.build_cubin_pack(out_dir, MANIFEST_FORMAT, specs, compile_cubin, nvcc=nvcc, sm=sm)


def main(argv: list[str] | None = None) -> int:
    plan = {
        "sources": [
            str(OPS_SOURCE.relative_to(ROOT)),
            str(VISION_SOURCE.relative_to(ROOT)),
            str(MARLIN_SOURCE.relative_to(ROOT)),
        ],
        "cubins": [OPS_CUBIN, VISION_CUBIN, MARLIN_CUBIN],
        "total_kernels": len(OPS_KERNELS) + len(VISION_KERNELS) + len(MARLIN_KERNELS),
    }
    return pack.cubin_pack_main(
        argv, "Build Muse Glimmer 1.5 30B SM80 CUDA kernel pack", ".local/muse-glimmer-kernels", plan, build_pack
    )


if __name__ == "__main__":
    raise SystemExit(main())
