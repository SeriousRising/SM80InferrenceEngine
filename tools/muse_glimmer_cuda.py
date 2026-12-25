"""Build the native SM80 CUDA Muse Glimmer 1.5 30B NVFP4 + 50L ViT-G/14 kernel pack."""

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
SOURCE_DIR = ROOT / "kernels" / "muse_glimmer_cuda"
OPS_SOURCE = SOURCE_DIR / "muse_ops.cu"
VISION_SOURCE = SOURCE_DIR / "muse_vision.cu"
MARLIN_SOURCE = SOURCE_DIR / "muse_marlin_nvfp4.cu"

OPS_CUBIN = "muse_ops.cubin"
VISION_CUBIN = "muse_vision.cubin"
MARLIN_CUBIN = "muse_marlin_nvfp4.cubin"
MANIFEST_FORMAT = "sm80-muse-glimmer-cuda-pack-v1"

MAX_STATIC_SMEM_BYTES = 48 * 1024
SM_CHOICES = (80, 86)

OPS_KERNELS: tuple[str, ...] = (
    "mg_nvfp4_embed_lookup",
    "mg_gemma_rmsnorm",
    "mg_plain_rmsnorm",
    "mg_post_norm_residual_add",
    "mg_post_norm_res_pre_norm",
    "mg_qk_norm_rope_kv_write",
    "mg_gqa_gated_decode_split",
    "mg_gqa_gated_decode_merge",
    "mg_gqa_gated_prefill",
    "mg_nvfp4_dequant_bf16_2d",
    "mg_nvfp4_gemv_bf16",
    "mg_nvfp4_lm_head_argmax_m1",
    "mg_argmax_reduce_592",
    "mg_bf16_logits_softcap_and_argmax",
    "mg_bf16_logits_softcap_top16",
    "mg_swiglu_bf16",
    "mg_concat_5_taps",
    "mg_scatter_vision",
    "mg_dflash_grouped_conv",
    "mg_dflash_qk_norm_rope_kv_ctx",
    "mg_dflash_qk_norm_rope_blk",
    "mg_dflash_bidir_attn",
    "mg_dflash_cand_scores",
    "mg_dflash_cand_walk_greedy",
    "mg_add_bf16",
    "mg_gqa_gated_decode_tc",
    "mg_dflash_bidir_attn_tc",
    "mg_bf16_logits_softcap_top16_s1",
    "mg_bf16_logits_softcap_top16_s2",
    "mg_dflash_conv_finish_res_rmsnorm",
    "mg_concat_5_taps_dyn",
    "mg_dflash_kv_ctx_fused_dyn",
    "mg_dflash_bidir_attn_tc_split",
    "mg_dflash_bidir_attn_merge",
    "mg_gqa_gated_decode_tc_v2",
    "mg_gqa_gated_decode_merge_v2",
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
    "mg_vit_rope_2d_neox",
    "mg_vit_attn_bf16",
    "mg_mxfp8_dequant_bf16_2d",
    "mg_vit_bias_gelu_exact",
    "mg_vit_bias_add_residual",
    "mg_vit_add_bias",
    "mg_vit_pixel_shuffle_channel_major",
    "mg_vit_attn_tc_bf16",
    "mg_vit_qkv_bias_rope_2d_neox",
    "mg_vit_bias_gelu_exact_vec",
    "mg_vit_bias_res_layernorm_bf16",
)

MARLIN_KERNELS: tuple[str, ...] = (
    "mg_dense_nvfp4_n256_m8_sk1",
    "mg_dense_nvfp4_n256_m16_sk1",
    "mg_dense_nvfp4_n256_m8_sk2_swiglu",
    "mg_dense_nvfp4_n256_m16_sk2_swiglu",
    "mg_dense_nvfp4_n256_m8_sk8",
    "mg_dense_nvfp4_n256_m16_sk8",
    "mg_dense_nvfp4_n64_m8_sk1",
    "mg_dense_nvfp4_n64_m16_sk1",
    "mg_dense_nvfp4_n64_k128_m8_sk1_swiglu",
    "mg_dense_nvfp4_n64_k128_m16_sk1_swiglu",
    "mg_dense_nvfp4_n64_t32_m8_sk1",
    "mg_dense_nvfp4_n64_k128_m8_part",
    "mg_dense_nvfp4_n64_k128_m16_part",
    "mg_dense_nvfp4_n64_t32_m8_part",
    "mg_dense_nvfp4_n64_t32_m16_sk1",
    "mg_dense_nvfp4_n64_t32_m16_part",
    "mg_dense_reduce_splitk_swiglu_bf16",
    "mg_dense_reduce_splitk_qk_norm_rope_kv_write",
    "mg_dense_reduce_splitk_qk_norm_rope_kv_write_tbl",
    "mg_dense_reduce_splitk_bf16",
    "mg_dense_reduce_splitk_post_norm_res_pre_norm",
    "mg_dense_nvfp4_n64_k128_m1_s5_sk1_swiglu",
    "mg_dense_nvfp4_n64_k128_m1_streamk",
    "mg_dense_reduce_sk1_post_norm_res_pre_norm_t1024",
    "mg_dense_reduce_splitk_post_norm_res_pre_norm_t1024",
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


def nvcc_command(
    nvcc: str,
    source: Path,
    output: Path,
    *,
    sm: int = 80,
    extra_flags: tuple[str, ...] = (),
) -> list[str]:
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
        *extra_flags,
        "-o",
        str(output),
        str(source),
    ]


def compile_cubin(
    nvcc: str,
    source: Path,
    output: Path,
    *,
    sm: int = 80,
    extra_flags: tuple[str, ...] = (),
) -> tuple[str, dict[str, dict[str, int]]]:
    cmd = nvcc_command(nvcc, source, output, sm=sm, extra_flags=extra_flags)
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

    marlin_flags = (
        "--expt-relaxed-constexpr",
        f"-I{ROOT / 'kernels' / 'marlin_moe_fast'}",
        f"-I{ROOT / 'kernels' / 'marlin_common'}",
    )
    specs = (
        (OPS_SOURCE, out_dir / OPS_CUBIN, OPS_KERNELS, ()),
        (VISION_SOURCE, out_dir / VISION_CUBIN, VISION_KERNELS, ()),
        (MARLIN_SOURCE, out_dir / MARLIN_CUBIN, MARLIN_KERNELS, marlin_flags),
    )

    manifest_cubins: dict[str, Any] = {}
    for src, dst, expected_kernels, extra_flags in specs:
        stderr, ptxas = compile_cubin(nvcc_bin, src, dst, sm=sm, extra_flags=extra_flags)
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
        "total_kernels": len(OPS_KERNELS) + len(VISION_KERNELS) + len(MARLIN_KERNELS),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Muse Glimmer 1.5 30B SM80 CUDA kernel pack")
    ap.add_argument("--out", default=".local/muse-glimmer-kernels")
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
                        str(OPS_SOURCE.relative_to(ROOT)),
                        str(VISION_SOURCE.relative_to(ROOT)),
                        str(MARLIN_SOURCE.relative_to(ROOT)),
                    ],
                    "cubins": [OPS_CUBIN, VISION_CUBIN, MARLIN_CUBIN],
                    "total_kernels": len(OPS_KERNELS) + len(VISION_KERNELS) + len(MARLIN_KERNELS),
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
