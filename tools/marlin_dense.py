"""Build the raw-CUDA SM80 dense Marlin W8A16 and grouped W4A16 kernels without a GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from typing import Any

if __package__:
    from . import _cuda_pack as pack
else:
    import _cuda_pack as pack

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "marlin_dense"

GEMM_ARGUMENTS = [
    ("A", "*bf16"),
    ("B", "*u8"),
    ("C", "*bf16"),
    ("C_tmp", "*fp32"),
    ("b_bias", "*bf16"),
    ("a_scales", "*fp32"),
    ("scales", "*bf16"),
    ("global_scale", "*fp32"),
    ("zp", "*u8"),
    ("prob_m", "i32"),
    ("prob_n", "i32"),
    ("prob_k", "i32"),
    ("lda", "i32"),
    ("locks", "*i32"),
    ("has_bias", "i32"),
    ("use_atomic_add", "i32"),
    ("use_fp32_reduce", "i32"),
    ("max_shared_mem", "i32"),
]

STAGES = 4
FAST_DECODE_STAGES = 3


def kernel_cache_size(
    thread_k: int, thread_n: int, m_blocks: int = 1, stages: int = STAGES, *, bits: int = 8
) -> int:
    """Marlin shared storage with one BF16 scale row per pipeline stage,
    packed 4- or 8-bit weights, no zero points, `m_blocks` 16-row
    M tiles (the m8 variant counts as one), and `stages` pipeline stages."""
    tb_m = 16 * m_blocks
    sh_a = stages * tb_m * thread_k * 2
    sh_b = stages * thread_k * thread_n * bits // 8
    sh_red = tb_m * (thread_n + 8) * 2
    sh_bias = thread_n * 2
    tmp = max(sh_b, sh_red, min(sh_b, sh_red) + sh_bias)
    sh_s = thread_n * 2 * stages
    return tmp + sh_a + sh_s


# (name suffix, thread_k, thread_n, threads), in upstream's priority
# order: small_batch_thread_configs for the m8/m16 tiles,
# large_batch_thread_configs for thread_m_blocks > 1 (Unit SSS).
THREAD_CONFIGS = [
    ("k128_n128_t256", 128, 128, 256),
    ("k64_n128_t128", 64, 128, 128),
    ("k128_n64_t128", 128, 64, 128),
]
WIDE_THREAD_CONFIGS = [
    ("k64_n256_t256", 64, 256, 256),
    ("k64_n128_t128", 64, 128, 128),
    ("k128_n64_t128", 128, 64, 128),
]

# (name, thread_k, thread_n, threads, m_block_size_8, thread_m_blocks)
GEMM_CONFIGS = [
    (f"marlin_dense_u8_{tile}_{suffix}", thread_k, thread_n, threads, tile == "m8", 1)
    for tile in ("m8", "m16")
    for suffix, thread_k, thread_n, threads in THREAD_CONFIGS
] + [
    (f"marlin_dense_u8_m{16 * m_blocks}_{suffix}", thread_k, thread_n, threads, False, m_blocks)
    for m_blocks in (2, 3, 4)
    for suffix, thread_k, thread_n, threads in WIDE_THREAD_CONFIGS
]

# Wave Q18: 3-stage SM80 m8 high-occupancy decode tiles (multi-CTA/SM).
# (name, thread_k, thread_n, threads, m_block_size_8, thread_m_blocks, stages)
FAST_DECODE_GEMM_CONFIGS = [
    ("marlin_dense_u8_m8_k64_n128_t128_s3", 64, 128, 128, True, 1, FAST_DECODE_STAGES),
    ("marlin_dense_u8_m8_k64_n64_t128_s3", 64, 64, 128, True, 1, FAST_DECODE_STAGES),
    ("marlin_dense_u8_m8_k64_n256_t128_s3", 64, 256, 128, True, 1, FAST_DECODE_STAGES),
    ("marlin_dense_u8_m8_k128_n64_t128_s3", 128, 64, 128, True, 1, FAST_DECODE_STAGES),
]

# Wave D5: 3-stage SM80 zero-lock N=32 narrow-N decode/absorb tiles (80 tiles for N=2560).
# (name, thread_k, thread_n, threads, m_block_size_8, thread_m_blocks, stages)
N32_DECODE_GEMM_CONFIGS = [
    ("marlin_dense_u8_m8_k128_n32_t128_s3", 128, 32, 128, True, 1, FAST_DECODE_STAGES),
    ("marlin_dense_u8_m16_k128_n32_t128_s3", 128, 32, 128, False, 1, FAST_DECODE_STAGES),
    ("marlin_dense_u8_m32_k128_n32_t128_s3", 128, 32, 128, False, 2, FAST_DECODE_STAGES),
]

# Wave D8: 3-stage SM80 coalesced N=64 parallel self-cleaning Split-K=4 m8 decode tile
# (40 * 4 = 160 CTAs for N=2560, 100% coalesced 16x64 reads, zero spin-waiting).
# (name, thread_k, thread_n, threads, m_block_size_8, thread_m_blocks, stages)
SK4_DECODE_GEMM_CONFIGS = [
    ("marlin_dense_u8_m8_k128_n64_t128_s3_sk4", 128, 64, 128, True, 1, FAST_DECODE_STAGES),
]

# Wave P1b: 3-stage SM80 M=9..48 multi-CTA batch-decode tiles:
#   - k64_n128_t128_s3: 2-4 CTAs/SM zero-lock N/128 grid for qsa_qkv_idx (109) & qkvz (128)
#   - k128_n64_t128_s3_sk4: 2-4 CTAs/SM coalesced Split-K=4 (160 CTAs) for gdn_out/qsa_out/mtp.fc
# (name, thread_k, thread_n, threads, m_block_size_8, thread_m_blocks, stages)
BATCH_DECODE_GEMM_CONFIGS = [
    ("marlin_dense_u8_m16_k64_n128_t128_s3", 64, 128, 128, False, 1, FAST_DECODE_STAGES),
    ("marlin_dense_u8_m32_k64_n128_t128_s3", 64, 128, 128, False, 2, FAST_DECODE_STAGES),
    ("marlin_dense_u8_m48_k64_n128_t128_s3", 64, 128, 128, False, 3, FAST_DECODE_STAGES),
    ("marlin_dense_u8_m16_k128_n64_t128_s3_sk4", 128, 64, 128, False, 1, FAST_DECODE_STAGES),
    ("marlin_dense_u8_m32_k128_n64_t128_s3_sk4", 128, 64, 128, False, 2, FAST_DECODE_STAGES),
    ("marlin_dense_u8_m48_k128_n64_t128_s3_sk4", 128, 64, 128, False, 3, FAST_DECODE_STAGES),
]

U4_GEMM_CONFIGS = [
    ("marlin_dense_u4_g128_m8_k64_n128_t128_s3", 64, 128, 128, True, 1, 3),
    ("marlin_dense_u4_g128_m8_k128_n64_t128_s3", 128, 64, 128, True, 1, 3),
    ("marlin_dense_u4_g128_m8_k128_n128_t256", 128, 128, 256, True, 1, 4),
    ("marlin_dense_u4_g128_m16_k64_n128_t128_s3", 64, 128, 128, False, 1, 3),
    ("marlin_dense_u4_g128_m32_k64_n128_t128_s3", 64, 128, 128, False, 2, 3),
    ("marlin_dense_u4_g128_m64_k64_n256_t256", 64, 256, 256, False, 4, 4),
]

QUANTIZE_U4 = "marlin_dense_quantize_pack_bf16_u4_g128"
REPACK_U4 = "marlin_dense_repack_u4"
DEQUANT_U4 = "marlin_dense_dequant_u4_g128_bf16_cuda"
QUANTIZE_BF16_ROWS = "marlin_dense_quantize_bf16_rows"
DEQUANT_BF16 = "marlin_dense_dequant_bf16_cuda"
PREPROCESS_CONFIGS = [
    (
        "marlin_dense_pack_u8",
        [("input", "*i8"), ("output", "*u32"), ("size_n", "i32"),
         ("size_k", "i32"), ("size_n_padded", "i32")],
        8,
        0,
        "(1, 1, 1)",
    ),
    (
        "marlin_dense_repack_u8",
        [("input", "*u32"), ("output", "*u32"), ("size_k", "i32"),
         ("size_n", "i32")],
        8,
        8192,
        "(1, 1, 1)",
    ),
    (
        "marlin_dense_permute_scales",
        [("input", "*fp32"), ("output", "*bf16"), ("size_n", "i32"),
         ("size_n_padded", "i32")],
        8,
        0,
        "(1, 1, 1)",
    ),
    (QUANTIZE_U4,
     [("x", "*bf16"), ("q_packed", "*u32"), ("scales_bf16", "*bf16"),
      ("rows", "i32"), ("cols", "i32")], 4, 0, "(1, 1, 1)"),
    (REPACK_U4,
     [("input", "*u32"), ("output", "*u32"), ("size_k", "i32"),
      ("size_n", "i32")], 8, 4096, "(1, 1, 1)"),
    (DEQUANT_U4,
     [("b_q_weight", "*u8"), ("scales", "*bf16"), ("output", "*bf16"),
      ("size_n", "i32"), ("size_k", "i32"), ("size_n_padded", "i32")], 4, 0, "(1, 1, 1)"),
    ("marlin_zero_i32", [("values", "*i32"), ("count", "i32")], 4, 0, "(1, 1, 1)"),
    (
        QUANTIZE_BF16_ROWS,
        [("input", "*bf16"), ("output_q", "*i8"), ("output_scales", "*fp32"),
         ("size_n", "i32"), ("size_k", "i32")],
        4,
        0,
        "(N, 1, 1)",
    ),
    (
        DEQUANT_BF16,
        [("b_q_weight", "*u8"), ("scales", "*bf16"), ("output", "*bf16"),
         ("size_n", "i32"), ("size_k", "i32"), ("size_n_padded", "i32")],
        4,
        0,
        "(1, 1, 1)",
    ),
]


def compile_cubin(nvcc: str, source: Path, output: Path, *flags: str, sm: int = 80) -> None:
    pack.validate_sm(sm)
    subprocess.run(
        [
            nvcc,
            "-std=c++17", "--expt-relaxed-constexpr",
            "-O3",
            f"-arch=sm_{sm}",
            "-cubin",
            f"-I{SOURCE_DIR}", f"-I{SOURCE_DIR.parent / 'marlin_common'}", *flags,
            "-o",
            str(output),
            str(source),
        ],
        cwd=ROOT,
        check=True,
    )


def manifest_for_digests(digests: dict[str, str], *, sm: int = 80) -> dict[str, Any]:
    pack.validate_sm(sm)
    kernels = []
    all_gemm_configs = (
        [
            (name, thread_k, thread_n, threads, m8, m_blocks, STAGES)
            for name, thread_k, thread_n, threads, m8, m_blocks in GEMM_CONFIGS
        ]
        + list(FAST_DECODE_GEMM_CONFIGS)
        + list(N32_DECODE_GEMM_CONFIGS)
        + list(SK4_DECODE_GEMM_CONFIGS)
        + list(BATCH_DECODE_GEMM_CONFIGS)
        + U4_GEMM_CONFIGS
    )
    for name, thread_k, thread_n, threads, m8, m_blocks, stages in all_gemm_configs:
        grouped = name.startswith("marlin_dense_u4_g128_")
        cubin = "marlin_dense_w4.cubin" if grouped else "marlin_dense.cubin"
        constexprs = {
            "M_BLOCK_8": 1 if m8 else 0,
            "M_BLOCKS": m_blocks,
            "THREAD_K": thread_k,
            "THREAD_N": thread_n,
            "THREADS": threads,
            "STAGES": stages,
            # group_blocks is -1 upstream; manifest constexprs are
            # unsigned, so per-channel scales are a boolean flag.
            "PER_CHANNEL": int(not grouped),
            **({"GROUP_BLOCKS": 8} if grouped else {}),
        }
        shared = kernel_cache_size(thread_k, thread_n, m_blocks, stages, bits=4 if grouped else 8)
        kernels.append(pack.kernel_entry(
            name, GEMM_ARGUMENTS, threads // 32, shared, "(1, 1, 1)", constexprs, cubin, digests[cubin], stages=stages,
        ))
    for name, args, warps, shared, grid in PREPROCESS_CONFIGS:
        cubin = "repack_w4.cubin" if name in (QUANTIZE_U4, REPACK_U4, DEQUANT_U4) else "repack.cubin"
        kernels.append(pack.kernel_entry(name, args, warps, shared, grid, {}, cubin, digests[cubin], stages=STAGES))
    return {
        **pack.cuda_manifest(kernels, sm),
        "source_revision": "a5a30471ff2bb7f0824f2da10e358af98d304472",
    }


def build_marlin_dense(out: Path, nvcc: str | None = None, *, sm: int = 80) -> dict[str, Any]:
    pack.validate_sm(sm)
    nvcc = pack.find_nvcc(nvcc, "marlin_dense")
    out.mkdir(parents=True, exist_ok=True)
    digests = {}
    for stem, source, flags in (
        ("marlin_dense", "marlin_dense", ()), ("repack", "repack", ()),
        ("marlin_dense_w4", "marlin_dense", ("-DMARLIN_BUILD_W4",)),
        ("repack_w4", "repack", ("-DMARLIN_BUILD_W4",)),
    ):
        cubin = out / f"{stem}.cubin"
        compile_cubin(nvcc, SOURCE_DIR / f"{source}.cu", cubin, *flags, sm=sm)
        digests[cubin.name] = pack.sha256_file(cubin)

    manifest = manifest_for_digests(digests, sm=sm)
    pack.write_manifest(out, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "kernels" / "marlin_dense")
    parser.add_argument("--nvcc", type=str, default=None)
    parser.add_argument("--sm", type=int, choices=pack.SM_CHOICES, default=80)
    parser.add_argument("--execute", action="store_true", help="compile cubins and write manifest (default: dry-run)")
    args = parser.parse_args(argv)
    if not args.execute:
        zero = "0" * 64
        manifest = manifest_for_digests(
            {
                "marlin_dense.cubin": zero,
                "repack.cubin": zero,
                "marlin_dense_w4.cubin": zero,
                "repack_w4.cubin": zero,
            },
            sm=args.sm,
        )
        print(json.dumps({
            "dry_run": True,
            "sm": args.sm,
            "target": manifest["target"],
            "kernels": len(manifest["kernels"]),
        }))
        return 0
    manifest = build_marlin_dense(args.out, nvcc=args.nvcc, sm=args.sm)
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
