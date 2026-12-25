"""Build the raw-CUDA SM80 Split-V parallel lm_topk+argmax kernels without a GPU."""

from __future__ import annotations

from functools import partial
from pathlib import Path
import subprocess
from typing import Any

if __package__:
    from . import _cuda_pack as pack
else:
    import _cuda_pack as pack

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "topk_cuda"
CUBIN_NAME = "lm_topk_splitv.cubin"

TOPK_CANDIDATES = 64
TOPK_FAST_CANDIDATES = 20
TOPK_MAX_SPLITS = 64

SPLIT_ARGUMENTS = [
    ("logits_ptr", "*bf16"),
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("V", "i32"),
]

SPLIT20_PENALIZED_ARGUMENTS = [
    ("logits_ptr", "*bf16"),
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("presence_mask_ptr", "*u32"),
    ("step_tokens_ptr", "*i32"),
    ("presence_penalty_ptr", "*fp32"),
    ("has_step_tokens", "i32"),
    ("V", "i32"),
]

SPLIT20_PENALIZED_BATCH_ARGUMENTS = [
    ("logits_ptr", "*bf16"),
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("presence_mask_ptr", "*u32"),
    ("row_to_slot_ptr", "*i32"),
    ("row_to_step_offset_ptr", "*i32"),
    ("step_tokens_ptr", "*i32"),
    ("presence_penalty_ptr", "*fp32"),
    ("vocab_words", "i32"),
    ("has_step_tokens", "i32"),
    ("V", "i32"),
]

MERGE_ARGUMENTS = [
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("out_logits_ptr", "*fp32"),
    ("out_ids_ptr", "*i32"),
    ("out_argmax_ptr", "*i32"),
    ("map_ptr", "*i32"),
    ("splits", "i32"),
    ("V", "i32"),
    ("mapped", "i32"),
]

ARGMAX_MERGE_ARGUMENTS = [
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("out_argmax_ptr", "*i32"),
    ("map_ptr", "*i32"),
    ("splits", "i32"),
    ("V", "i32"),
    ("mapped", "i32"),
]


def compile_cubin(nvcc: str, source: Path, output: Path, *, sm: int = 80) -> None:
    command = pack.nvcc_command(nvcc, source, output, "-cubin", sm=sm)
    subprocess.run(command, cwd=ROOT, check=True)


# `arch` stays for the callers that pass one to every pack; these kernels are the same for each model.
def manifest_for_digest(digest: str, arch: str = "qwen38", *, sm: int = 80) -> dict[str, Any]:
    pack.validate_sm(sm)
    topk64 = {"TOPK": TOPK_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS}
    topk20 = {"TOPK": TOPK_FAST_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS}
    argmax = {"MAX_SPLITS": TOPK_MAX_SPLITS}
    # (name, arguments, warps, shared_bytes, grid, constexprs)
    configs = [
        ("lm_topk_split_cuda", SPLIT_ARGUMENTS, 8, 0, "(64, M, 1)", topk64),
        ("lm_topk_merge_cuda", MERGE_ARGUMENTS, 8, 0, "(M, 1, 1)", topk64),
        ("lm_topk20_split_cuda", SPLIT_ARGUMENTS, 8, 0, "(64, M, 1)", topk20),
        ("lm_topk20_merge_cuda", MERGE_ARGUMENTS, 8, 0, "(M, 1, 1)", topk20),
        ("lm_argmax_split_cuda", SPLIT_ARGUMENTS, 8, 0, "(64, M, 1)", argmax),
        ("lm_argmax_merge_cuda", ARGMAX_MERGE_ARGUMENTS, 8, 0, "(M, 1, 1)", argmax),
        ("lm_topk20_penalized_split_cuda", SPLIT20_PENALIZED_ARGUMENTS, 8, 0, "(64, M, 1)", topk20),
        ("lm_topk20_penalized_merge_cuda", MERGE_ARGUMENTS, 8, 0, "(M, 1, 1)", topk20),
        ("lm_topk20_penalized_batch_split_cuda", SPLIT20_PENALIZED_BATCH_ARGUMENTS, 8, 0, "(64, M, 1)", topk20),
    ]
    return pack.cuda_manifest([pack.kernel_entry(*config, CUBIN_NAME, digest) for config in configs], sm)


def build_topk_cuda(
    out: Path,
    nvcc: str | None = None,
    arch: str = "qwen38",
    *,
    sm: int = 80,
) -> dict[str, Any]:
    pack.validate_sm(sm)
    nvcc = pack.find_nvcc(nvcc, "topk_cuda")
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    compile_cubin(nvcc, SOURCE_DIR / "lm_topk_splitv.cu", cubin, sm=sm)
    manifest = manifest_for_digest(pack.sha256_file(cubin), arch=arch, sm=sm)
    pack.write_manifest(out, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    dry_manifest = partial(manifest_for_digest, "0" * 64)
    return pack.manifest_main(
        argv, "Build SM80 topk_cuda kernels.", "topk_cuda", "cubin", build_topk_cuda, dry_manifest, lambda arch: ()
    )


if __name__ == "__main__":
    raise SystemExit(main())
