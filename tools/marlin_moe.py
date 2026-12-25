"""Build the raw-CUDA SM80 Marlin MoE kernels without a GPU."""

from __future__ import annotations

from functools import partial
from pathlib import Path
import subprocess
from typing import Any

if __package__:
    from . import _cuda_pack as pack
    from ._cuda_pack import arguments  # used by the tests
else:
    import _cuda_pack as pack
    from _cuda_pack import arguments

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "marlin_moe"
ALIGN_KERNELS = (
    "marlin_moe_align8",
    "marlin_moe_align8_warp",
    "marlin_moe_align8_chunk256",
)


def _arch_align_params(arch: str) -> tuple[int, int]:
    if arch == "qwen38":
        return 512, 10
    if arch == "qwen4_35b":
        return 256, 8
    raise ValueError(f"unsupported arch: {arch!r} (expected one of {pack.ARCH_CHOICES})")


def arch_defines(arch: str = "qwen38") -> tuple[str, ...]:
    if arch == "qwen38":
        return ()
    experts, topk = _arch_align_params(arch)
    return (
        f"-DMARLIN_ALIGN_EXPERTS={experts}",
        f"-DMARLIN_ALIGN_TOPK={topk}",
    )

GEMM_ARGUMENTS = [
    ("A", "*bf16"),
    ("B", "*u8"),
    ("C", "*bf16"),
    ("C_tmp", "*fp32"),
    ("b_bias", "*bf16"),
    ("a_scales", "*fp32"),
    ("scales", "*u8"),
    ("global_scale", "*fp32"),
    ("zp", "*u8"),
    ("sorted_token_ids", "*i32"),
    ("expert_ids", "*i32"),
    ("num_tokens_past_padded", "*i32"),
    ("topk_weights", "*fp32"),
    ("top_k", "i32"),
    ("mul_topk_weights", "i32"),
    ("prob_m", "i32"),
    ("prob_n", "i32"),
    ("prob_k", "i32"),
    ("locks", "*i32"),
    ("has_bias", "i32"),
    ("use_atomic_add", "i32"),
    ("use_fp32_reduce", "i32"),
]

GEMM_CONFIGS = [
    ("marlin_nvfp4_m8_k128_n128_t256", 128, 128, 256, 57600),
    ("marlin_nvfp4_m8_k64_n128_t128", 64, 128, 128, 28928),
    ("marlin_nvfp4_m8_k128_n64_t128", 128, 64, 128, 37120),
]

ALIGN_ARGUMENTS = [
    ("topk_ids", "*i32"),
    ("sorted_token_ids", "*i32"),
    ("expert_ids", "*i32"),
    ("total_tokens_post_pad", "*i32"),
    ("tokens", "i32"),
    ("max_num_tokens_padded", "i32"),
    ("max_num_m_blocks", "i32"),
]

PREPROCESS_CONFIGS = [
    (
        "marlin_repack_nvfp4",
        [("input", "*u8"), ("output", "*u8"), ("size_k", "i32"), ("size_n", "i32"),
         ("input_expert_stride", "i32"), ("output_expert_stride", "i32")],
        8,
        4096,
    ),
    ("marlin_zero_i32", [("values", "*i32"), ("count", "i32")], 4, 0),
    (
        "marlin_nvfp4_scale_reduce",
        [("scales", "*u8"), ("max_scaled", "*u32"), ("count", "i32")],
        4,
        0,
    ),
    (
        "marlin_nvfp4_process_scales",
        [("input", "*u8"), ("output", "*u8"), ("max_scaled", "*u32"),
         ("groups", "i32"), ("size_n", "i32")],
        4,
        0,
    ),
    (
        "marlin_nvfp4_process_global_scales",
        [("input", "*fp32"), ("output", "*fp32"), ("max_scaled", "*u32"),
         ("experts", "i32"), ("input_stride", "i32")],
        4,
        0,
    ),
    *[(name, ALIGN_ARGUMENTS, 8, 0) for name in ALIGN_KERNELS],
]


def compile_cubin(
    nvcc: str,
    source: Path,
    output: Path,
    defines: tuple[str, ...] = (),
    *,
    sm: int = 80,
) -> None:
    pack.validate_sm(sm)
    subprocess.run(
        [
            nvcc,
            "-std=c++17", "--expt-relaxed-constexpr",
            "-O3",
            f"-arch=sm_{sm}",
            *defines,
            "-cubin",
            f"-I{SOURCE_DIR}",
            f"-I{SOURCE_DIR.parent / 'marlin_common'}",
            "-o",
            str(output),
            str(source),
        ],
        cwd=ROOT,
        check=True,
    )


def manifest_for_digests(
    digests: dict[str, str],
    arch: str = "qwen38",
    *,
    sm: int = 80,
) -> dict[str, Any]:
    pack.validate_sm(sm)
    experts, topk = _arch_align_params(arch)
    kernels = []
    for name, thread_k, thread_n, threads, shared in GEMM_CONFIGS:
        constexprs = {
            "MOE_BLOCK_SIZE": 8,
            "THREAD_K": thread_k,
            "THREAD_N": thread_n,
            "THREADS": threads,
            "STAGES": 4,
            "GROUP_BLOCKS": 1,
            "dual_w13_global_scale": 1,
        }
        kernels.append(pack.kernel_entry(
            name, GEMM_ARGUMENTS, threads // 32, shared, "(1, 1, 1)", constexprs,
            "marlin_moe.cubin", digests["marlin_moe.cubin"], stages=4,
        ))
    for name, args, warps, shared in PREPROCESS_CONFIGS:
        constexprs = {}
        if name == "marlin_nvfp4_process_global_scales":
            constexprs = {"dual_w13_global_scale": 1}
        elif arch != "qwen38" and name in ALIGN_KERNELS:
            constexprs = {"EXPERTS": experts, "TOPK": topk}
        kernels.append(pack.kernel_entry(
            name, args, warps, shared, "(1, 1, 1)", constexprs, "repack.cubin", digests["repack.cubin"], stages=4,
        ))
    return {
        **pack.cuda_manifest(kernels, sm),
        "source_revision": "a5a30471ff2bb7f0824f2da10e358af98d304472",
    }


def build_marlin(
    out: Path,
    nvcc: str | None = None,
    arch: str = "qwen38",
    *,
    sm: int = 80,
) -> dict[str, Any]:
    defines = arch_defines(arch)
    pack.validate_sm(sm)
    nvcc = pack.find_nvcc(nvcc, "marlin_moe")
    out.mkdir(parents=True, exist_ok=True)
    digests = {}
    for stem in ("marlin_moe", "repack"):
        cubin = out / f"{stem}.cubin"
        compile_cubin(
            nvcc,
            SOURCE_DIR / f"{stem}.cu",
            cubin,
            defines=defines if stem == "repack" else (),
            sm=sm,
        )
        digests[f"{stem}.cubin"] = pack.sha256_file(cubin)

    manifest = manifest_for_digests(digests, arch=arch, sm=sm)
    pack.write_manifest(out, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    dry_manifest = partial(manifest_for_digests, {"marlin_moe.cubin": "0" * 64, "repack.cubin": "0" * 64})
    return pack.manifest_main(
        argv, "Build SM80 Marlin MoE CUDA kernels.", "marlin_moe", "cubins", build_marlin, dry_manifest, arch_defines
    )


if __name__ == "__main__":
    raise SystemExit(main())
