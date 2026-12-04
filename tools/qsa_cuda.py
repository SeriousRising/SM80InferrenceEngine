"""Build the raw SM80 CUDA 12-bit smem-histogram QSA selector (Unit P4b + Wave Q31)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

if __package__:
    from ._cuda_test_common import parse_ptxas_v, verify_ptxas
else:
    from _cuda_test_common import parse_ptxas_v, verify_ptxas

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "qsa_cuda"
SOURCE_FILE = SOURCE_DIR / "qsa_select_hist.cu"
CUBIN_NAME = "qsa_select_hist.cubin"
TREE_SOURCE_FILE = SOURCE_DIR / "qsa_tree.cu"
TREE_CUBIN_NAME = "qsa_tree.cubin"

PREP_KERNEL = "qsa_prep_fused_cuda"
PREP_CUBIN = "qsa_prep_fused.cubin"
PREP_SOURCE = SOURCE_DIR / "qsa_prep_fused.cu"

BLOCK_TOPK = 512
RATIO = 4
SEL_STRIDE = BLOCK_TOPK * RATIO + RATIO
HIST12_BINS = 4096
CAND_CAP = 3840
MAX_SPLIT_ROWS = 40
SPLIT_META_STRIDE = 4
MAX_STATIC_SMEM_BYTES = 48 * 1024
QSA_HEADS = 24
QSA_KV_HEADS = 2
QSA_HEAD_DIM = 256
QSA_ROT = 64
QSA_INDEX_HEADS = 4
QSA_INDEX_DIM = 128
QSA_RING = 8
QSA_PAGE = 64
QSA_MAX_TREE_DEPTH = 8
QSA_MAX_CLOSED_BLOCKS = 2
ARCH_CHOICES = ("qwen38", "qwen4_35b")
SM_CHOICES = (80, 86)


def _validate_sm(sm: int) -> int:
    if isinstance(sm, bool) or sm not in SM_CHOICES:
        raise ValueError(f"unsupported sm {sm!r}; expected one of {SM_CHOICES}")
    return sm
ARCH_GEOMETRY: dict[str, dict[str, int]] = {
    "qwen38": {"HEADS": 24, "HC_WIDTH": 10240, "QKV_STRIDE": 13952},
    "qwen4_35b": {"HEADS": 16, "HC_WIDTH": 8192, "QKV_STRIDE": 9856},
}

SELECT_ARGUMENTS = (
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("positions_ptr", "*i32"),
    ("selection_ptr", "*i32"),
)

SPLIT_HIST_ARGUMENTS = (
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("positions_ptr", "*i32"),
    ("global_hist_ptr", "*u32"),
)

SPLIT_THRESH_ARGUMENTS = (
    ("positions_ptr", "*i32"),
    ("global_hist_ptr", "*u32"),
    ("meta_ptr", "*u32"),
)

SPLIT_COMPACT_ARGUMENTS = (
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("positions_ptr", "*i32"),
    ("meta_ptr", "*u32"),
    ("cand_keys_ptr", "*u32"),
    ("cand_idx_ptr", "*i32"),
)

SPLIT_FINALIZE_ARGUMENTS = (
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("positions_ptr", "*i32"),
    ("meta_ptr", "*u32"),
    ("cand_keys_ptr", "*u32"),
    ("cand_idx_ptr", "*i32"),
    ("selection_ptr", "*i32"),
)

KERNEL_CONFIGS: tuple[tuple[str, tuple[tuple[str, str], ...], dict[str, int], str], ...] = (
    (
        "qsa_select_hist_cuda",
        SELECT_ARGUMENTS,
        {"BLOCK_TOPK": BLOCK_TOPK, "RATIO": RATIO, "SEL_STRIDE": SEL_STRIDE},
        "(M, 1, 1)",
    ),
    (
        "qsa_select_split_hist_cuda",
        SPLIT_HIST_ARGUMENTS,
        {"BLOCK_TOPK": BLOCK_TOPK, "RATIO": RATIO, "HIST12_BINS": HIST12_BINS},
        "(M, N, 1)",
    ),
    (
        "qsa_select_split_thresh_cuda",
        SPLIT_THRESH_ARGUMENTS,
        {"BLOCK_TOPK": BLOCK_TOPK, "RATIO": RATIO, "HIST12_BINS": HIST12_BINS},
        "(M, 1, 1)",
    ),
    (
        "qsa_select_split_compact_cuda",
        SPLIT_COMPACT_ARGUMENTS,
        {"BLOCK_TOPK": BLOCK_TOPK, "RATIO": RATIO, "CAND_CAP": CAND_CAP},
        "(M, N, 1)",
    ),
    (
        "qsa_select_split_finalize_cuda",
        SPLIT_FINALIZE_ARGUMENTS,
        {
            "BLOCK_TOPK": BLOCK_TOPK,
            "RATIO": RATIO,
            "SEL_STRIDE": SEL_STRIDE,
            "CAND_CAP": CAND_CAP,
        },
        "(M, 1, 1)",
    ),
)

PREP_ARGUMENTS = (
    ("qkv_ptr", "*bf16"),
    ("q_norm_ptr", "*bf16"),
    ("k_norm_ptr", "*bf16"),
    ("index_q_norm_ptr", "*bf16"),
    ("index_k_norm_ptr", "*bf16"),
    ("cos_sin_ptr", "*bf16"),
    ("positions_ptr", "*i32"),
    ("token_request_ptr", "*i32"),
    ("query_start_ptr", "*i32"),
    ("request_slot_ptr", "*i32"),
    ("page_table_ptr", "*i32"),
    ("page_table_stride", "i32"),
    ("q_out_ptr", "*bf16"),
    ("k_cache_ptr", "*bf16"),
    ("v_cache_ptr", "*bf16"),
    ("index_q_ptr", "*bf16"),
    ("ring_ptr", "*bf16"),
    ("compressed_ptr", "*bf16"),
    ("ring_snapshots_ptr", "*bf16"),
    ("eps", "fp32"),
    ("ring_mode", "i32"),
)

TREE_QK_NORM_ROPE_CACHE_ARGUMENTS = (
    ("qkv_ptr", "*bf16"),
    ("q_norm_ptr", "*bf16"),
    ("k_norm_ptr", "*bf16"),
    ("cos_sin_ptr", "*bf16"),
    ("rope_positions_ptr", "*i32"),
    ("cache_positions_ptr", "*i32"),
    ("token_request_ptr", "*i32"),
    ("page_table_ptr", "*i32"),
    ("page_table_stride", "i32"),
    ("q_out_ptr", "*bf16"),
    ("k_cache_ptr", "*bf16"),
    ("v_cache_ptr", "*bf16"),
    ("eps", "fp32"),
)

TREE_INDEX_PREP_ARGUMENTS = (
    ("qkv_ptr", "*bf16"),
    ("q_norm_ptr", "*bf16"),
    ("k_norm_ptr", "*bf16"),
    ("cos_sin_ptr", "*bf16"),
    ("rope_positions_ptr", "*i32"),
    ("token_request_ptr", "*i32"),
    ("query_start_ptr", "*i32"),
    ("request_slot_ptr", "*i32"),
    ("tree_conv_anc_ptr", "*i32"),
    ("index_q_ptr", "*bf16"),
    ("ring_ptr", "*bf16"),
    ("ring_snapshots_ptr", "*bf16"),
    ("tree_compressed_ptr", "*bf16"),
    ("eps", "fp32"),
    ("snapshot_tokens", "i32"),
)

TREE_BLOCK_SCORES_ARGUMENTS = (
    ("index_q_ptr", "*bf16"),
    ("tree_compressed_ptr", "*bf16"),
    ("token_request_ptr", "*i32"),
    ("request_slot_ptr", "*i32"),
    ("tree_closed_nodes_ptr", "*i32"),
    ("tree_closed_blocks_ptr", "*i32"),
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("snapshot_tokens", "i32"),
)

TREE_REMAP_SELECTION_ARGUMENTS = (
    ("selection_ptr", "*i32"),
    ("tree_path_slots_ptr", "*i32"),
    ("tree_base_len_ptr", "*i32"),
)

TREE_SHORT_SELECTION_ARGUMENTS = (
    ("rope_positions_ptr", "*i32"),
    ("tree_path_slots_ptr", "*i32"),
    ("tree_base_len_ptr", "*i32"),
    ("selection_ptr", "*i32"),
)

TREE_COMMIT_COMPACT_ARGUMENTS = (
    ("k_cache_ptrs", "*u64"),
    ("v_cache_ptrs", "*u64"),
    ("comp_cache_ptrs", "*u64"),
    ("tree_comp_ptrs", "*u64"),
    ("ring_snap_ptrs", "*u64"),
    ("ring_cache_ptrs", "*u64"),
    ("streams_a_ptr", "*bf16"),
    ("path_packed", "u64"),
    ("slot", "i32"),
    ("base_len", "i32"),
    ("accepted_len", "i32"),
    ("snapshot_tokens", "i32"),
    ("page_table_stride", "i32"),
    ("num_qsa_layers", "i32"),
    ("compact_streams", "i32"),
)

TREE_KERNEL_CONFIGS: tuple[
    tuple[str, tuple[tuple[str, str], ...], dict[str, int], str, int], ...
] = (
    (
        "qsa_qk_norm_rope_cache_tree_cuda",
        TREE_QK_NORM_ROPE_CACHE_ARGUMENTS,
        {
            "HEADS": QSA_HEADS,
            "KV_HEADS": QSA_KV_HEADS,
            "D": QSA_HEAD_DIM,
            "ROT": QSA_ROT,
            "PAGE": QSA_PAGE,
        },
        "(M, 28, 1)",
        8,
    ),
    (
        "qsa_index_prep_tree_cuda",
        TREE_INDEX_PREP_ARGUMENTS,
        {
            "INDEX_HEADS": QSA_INDEX_HEADS,
            "INDEX_DIM": QSA_INDEX_DIM,
            "ROT": QSA_ROT,
            "RATIO": RATIO,
            "RING": QSA_RING,
        },
        "(M, 5, 1)",
        4,
    ),
    (
        "qsa_tree_block_scores_cuda",
        TREE_BLOCK_SCORES_ARGUMENTS,
        {
            "INDEX_HEADS": QSA_INDEX_HEADS,
            "INDEX_DIM": QSA_INDEX_DIM,
            "MAX_CLOSED_BLOCKS": QSA_MAX_CLOSED_BLOCKS,
        },
        "(M, 2, 1)",
        4,
    ),
    (
        "qsa_tree_remap_selection_cuda",
        TREE_REMAP_SELECTION_ARGUMENTS,
        {
            "SEL_STRIDE": SEL_STRIDE,
            "MAX_TREE_DEPTH": QSA_MAX_TREE_DEPTH,
        },
        "(M, 1, 1)",
        8,
    ),
    (
        "qsa_tree_commit_compact_cuda",
        TREE_COMMIT_COMPACT_ARGUMENTS,
        {
            "KV_HEADS": QSA_KV_HEADS,
            "D": QSA_HEAD_DIM,
            "INDEX_DIM": QSA_INDEX_DIM,
            "RATIO": RATIO,
            "RING": QSA_RING,
            "PAGE": QSA_PAGE,
            "MAX_TREE_DEPTH": QSA_MAX_TREE_DEPTH,
        },
        "(1, N, 1)",
        8,
    ),
    (
        "qsa_tree_short_selection_cuda",
        TREE_SHORT_SELECTION_ARGUMENTS,
        {
            "SEL_STRIDE": SEL_STRIDE,
            "MAX_TREE_DEPTH": QSA_MAX_TREE_DEPTH,
        },
        "(M, 1, 1)",
        8,
    ),
)


def _arguments(values: tuple[tuple[str, str], ...]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def verify_ptxas_stats(
    ptxas_stats: dict[str, dict[str, int]],
    *,
    max_smem_bytes: int = MAX_STATIC_SMEM_BYTES,
    require_all_kernels: bool = False,
    include_tree: bool = False,
) -> None:
    expected = [entry[0] for entry in KERNEL_CONFIGS + (TREE_KERNEL_CONFIGS if include_tree else [])] if require_all_kernels else ()
    verify_ptxas(ptxas_stats, expected_names=expected, max_smem_bytes=max_smem_bytes)


def _arch_geometry(arch: str) -> dict[str, int]:
    if arch not in ARCH_GEOMETRY:
        raise ValueError(f"unsupported arch {arch!r}; expected one of {ARCH_CHOICES}")
    return ARCH_GEOMETRY[arch]


def arch_defines_for_source(source_kind: str, arch: str = "qwen38") -> tuple[str, ...]:
    geom = _arch_geometry(arch)
    if arch == "qwen38":
        return ()
    if source_kind == "tree":
        return (f"-DQSA_HEADS={geom['HEADS']}", f"-DHC_WIDTH={geom['HC_WIDTH']}")
    if source_kind == "prep":
        return (f"-DHEADS={geom['HEADS']}",)
    return ()


def tree_kernel_configs_for_arch(
    arch: str = "qwen38",
) -> tuple[tuple[str, tuple[tuple[str, str], ...], dict[str, int], str, int], ...]:
    if arch == "qwen38":
        return TREE_KERNEL_CONFIGS
    geom = _arch_geometry(arch)
    heads = geom["HEADS"]
    out: list[tuple[str, tuple[tuple[str, str], ...], dict[str, int], str, int]] = []
    for name, args, constexprs, grid, num_warps in TREE_KERNEL_CONFIGS:
        updated_consts = dict(constexprs)
        updated_grid = grid
        if name == "qsa_qk_norm_rope_cache_tree_cuda":
            updated_consts["HEADS"] = heads
            updated_grid = f"(M, {heads + 2 * QSA_KV_HEADS}, 1)"
        out.append((name, args, updated_consts, updated_grid, num_warps))
    return tuple(out)


def compile_cubin(
    nvcc: str,
    source: Path,
    output: Path,
    *,
    extra_flags: tuple[str, ...] = (),
    sm: int = 80,
) -> tuple[str, dict[str, dict[str, int]]]:
    _validate_sm(sm)
    proc = subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O3",
            f"-arch=sm_{sm}",
            "-cubin",
            "-Xptxas=-v",
            *extra_flags,
            "-o",
            str(output),
            str(source),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
    return combined, parse_ptxas_v(combined)


def manifest_for_digest(
    sha256_hex: str,
    ptxas_stats: dict[str, dict[str, int]] | None = None,
    *,
    tree_sha256_hex: str | None = None,
    prep_sha256_hex: str | None = None,
    arch: str = "qwen38",
    sm: int = 80,
) -> dict[str, Any]:
    _validate_sm(sm)
    geom = _arch_geometry(arch)
    kernels = []
    for name, args, constexprs, grid in KERNEL_CONFIGS:
        entry: dict[str, Any] = {
            "name": name,
            "entry_symbol": name,
            "arguments": _arguments(args),
            "hidden_arguments": [],
            "constexprs": dict(constexprs),
            "num_warps": 16,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": grid,
            "cubin": CUBIN_NAME,
            "sha256": sha256_hex,
        }
        if ptxas_stats and name in ptxas_stats:
            entry["ptxas"] = dict(ptxas_stats[name])
        kernels.append(entry)
    if tree_sha256_hex is not None:
        for name, args, constexprs, grid, num_warps in tree_kernel_configs_for_arch(arch):
            entry = {
                "name": name,
                "entry_symbol": name,
                "arguments": _arguments(args),
                "hidden_arguments": [],
                "constexprs": dict(constexprs),
                "num_warps": num_warps,
                "num_stages": 1,
                "shared_memory_bytes": 0,
                "grid": grid,
                "cubin": TREE_CUBIN_NAME,
                "sha256": tree_sha256_hex,
            }
            if ptxas_stats and name in ptxas_stats:
                entry["ptxas"] = dict(ptxas_stats[name])
            kernels.append(entry)
    if prep_sha256_hex is not None:
        prep_work = geom["HEADS"] + 2 * QSA_KV_HEADS + QSA_INDEX_HEADS + 1
        entry = {
            "name": PREP_KERNEL, "entry_symbol": PREP_KERNEL, "arguments": _arguments(PREP_ARGUMENTS),
            "hidden_arguments": [], "constexprs": {"RATIO": RATIO, "RING": QSA_RING},
            "num_warps": 1, "num_stages": 1, "shared_memory_bytes": 0, "grid": f"(M, {prep_work}, 1)",
            "cubin": PREP_CUBIN, "sha256": prep_sha256_hex,
        }
        if ptxas_stats and PREP_KERNEL in ptxas_stats:
            entry["ptxas"] = dict(ptxas_stats[PREP_KERNEL])
        kernels.append(entry)
    manifest: dict[str, Any] = {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": sm, "warp_size": 32},
        "kernels": kernels,
    }
    if ptxas_stats:
        manifest["ptxas"] = {k: dict(v) for k, v in sorted(ptxas_stats.items())}
    return manifest


def build_qsa_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    check_spills: bool = True,
    arch: str = "qwen38",
    sm: int = 80,
) -> dict[str, Any]:
    _arch_geometry(arch)
    _validate_sm(sm)
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for --set qsa_cuda (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    _, ptxas_stats = compile_cubin(nvcc, SOURCE_FILE, cubin, sm=sm)
    tree_cubin = out / TREE_CUBIN_NAME
    _, tree_ptxas_stats = compile_cubin(
        nvcc, TREE_SOURCE_FILE, tree_cubin, extra_flags=arch_defines_for_source("tree", arch), sm=sm
    )
    prep_cubin = out / PREP_CUBIN
    _, prep_stats = compile_cubin(
        nvcc, PREP_SOURCE, prep_cubin, extra_flags=arch_defines_for_source("prep", arch), sm=sm
    )
    combined_ptxas = dict(ptxas_stats)
    combined_ptxas.update(prep_stats)
    combined_ptxas.update(tree_ptxas_stats)
    if check_spills:
        if not combined_ptxas:
            raise RuntimeError("ptxas -v produced no resource stats; cannot verify 0 B spills")
        if PREP_KERNEL not in prep_stats:
            raise RuntimeError(f"missing ptxas -v stats for {PREP_KERNEL}")
        verify_ptxas_stats(combined_ptxas, require_all_kernels=True, include_tree=True)
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()
    tree_digest = hashlib.sha256(tree_cubin.read_bytes()).hexdigest()
    manifest = manifest_for_digest(
        digest,
        combined_ptxas or None,
        tree_sha256_hex=tree_digest,
        prep_sha256_hex=hashlib.sha256(prep_cubin.read_bytes()).hexdigest(),
        arch=arch,
        sm=sm,
    )
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "kernels" / "qsa_cuda")
    parser.add_argument("--nvcc", type=str, default=None)
    parser.add_argument("--arch", choices=ARCH_CHOICES, default="qwen38")
    parser.add_argument("--sm", type=int, choices=SM_CHOICES, default=80)
    parser.add_argument("--execute", action="store_true", help="compile cubins and write manifest (default: dry-run)")
    args = parser.parse_args(argv)
    if not args.execute:
        manifest = manifest_for_digest(
            "0" * 64, tree_sha256_hex="0" * 64, prep_sha256_hex="0" * 64, arch=args.arch, sm=args.sm
        )
        print(json.dumps({
            "dry_run": True,
            "arch": args.arch,
            "sm": args.sm,
            "target": manifest["target"],
            "tree_defines": list(arch_defines_for_source("tree", args.arch)),
            "prep_defines": list(arch_defines_for_source("prep", args.arch)),
            "kernels": len(manifest["kernels"]),
        }))
        return 0
    manifest = build_qsa_cuda(args.out, nvcc=args.nvcc, arch=args.arch, sm=args.sm)
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
