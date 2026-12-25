"""Build the raw-CUDA SM80 sub-warp-private-row GDN recurrence kernels without a GPU."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any

if __package__:
    from . import _cuda_pack as pack
    from ._cuda_pack import arguments  # used by tools/test_gdn_cuda.py
else:
    import _cuda_pack as pack
    from _cuda_pack import arguments

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "gdn_cuda"
CUBIN_NAME = "gdn_warp.cubin"

ARCH_GEOMETRY: dict[str, dict[str, int]] = {
    "qwen38": {"HV": 48},
    "qwen4_35b": {"HV": 32},
}

GDN_PREFILL_LANES_PER_ROW = 8
GDN_PREFILL_R_V = 1
GDN_PREFILL_WARPS_PER_BLOCK = 2

GDN_DECODE_LANES_PER_ROW = 16
GDN_DECODE_R_V = 2
GDN_DECODE_WARPS_PER_BLOCK = 2

GDN_STREAMING_STORE = 0
GDN_V = 128
GDN_SEQLEN = 5
GDN_SEQLEN_K8 = 8
GDN_CONV_STATE_LEN = 7
GDN_SNAPSHOT_TOKENS = 5
GDN_SNAPSHOT_TOKENS_K8 = 8
GDN_INDICES_SEQ_STRIDE = 5
GDN_INDICES_SEQ_STRIDE_K8 = 8
GDN_CONV_PREPARE_WARPS = 4
GDN_GATED_NORM_WARPS = 1
GDN_BATCH_COMMIT_WARPS = 4
QSA_INDEX_DIM = 128
QSA_RING = 8

PREFILL_PREPARE_ARGUMENTS = [
    ("conv_ptr", "*bf16"),
    ("a_ptr", "*bf16"),
    ("b_ptr", "*bf16"),
    ("A_log_ptr", "*fp32"),
    ("dt_bias_ptr", "*bf16"),
    ("prepared_q_ptr", "*fp32"),
    ("prepared_k_ptr", "*fp32"),
    ("v_ptr", "*bf16"),
    ("decay_ptr", "*fp32"),
    ("beta_ptr", "*fp32"),
    ("scale", "fp32"),
    ("softplus_beta", "fp32"),
    ("softplus_threshold", "fp32"),
]

RECURRENT_ARGUMENTS = [
    ("decay", "*fp32"),
    ("beta", "*fp32"),
    ("q", "*fp32"),
    ("k", "*fp32"),
    ("v", "*bf16"),
    ("o", "*bf16"),
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
]

CONV_PREPARE_BA_ARGUMENTS = [
    ("x_ptr", "*bf16"),
    ("w_ptr", "*bf16"),
    ("conv_state_ptr", "*bf16"),
    ("conv_state_indices_ptr", "*i32"),
    ("num_accepted_tokens_ptr", "*i32"),
    ("query_start_loc_ptr", "*i32"),
    ("snapshot_ptr", "*bf16"),
    ("o_ptr", "*bf16"),
    ("q_ptr", "*fp32"),
    ("k_ptr", "*fp32"),
    ("v_ptr", "*bf16"),
    ("A_log_ptr", "*fp32"),
    ("ba_ptr", "*bf16"),
    ("dt_bias_ptr", "*bf16"),
    ("decay_ptr", "*fp32"),
    ("beta_ptr", "*fp32"),
    ("scale", "fp32"),
    ("softplus_beta", "fp32"),
    ("softplus_threshold", "fp32"),
    ("batch", "i32"),
    ("num_cache_lines", "i32"),
    ("stride_x_token", "i64"),
    ("stride_o_token", "i64"),
]

GATED_RMS_NORM_ARGUMENTS = [
    ("core_ptr", "*bf16"),
    ("z_ptr", "*bf16"),
    ("weight_ptr", "*bf16"),
    ("out_ptr", "*bf16"),
    ("eps", "fp32"),
    ("tokens", "i32"),
    ("qkvz_stride", "i32"),
]

BATCH_COMMIT_RESTORE_ARGUMENTS = [
    ("gdn_snap_ptrs", "*u64"),
    ("gdn_conv_ptrs", "*u64"),
    ("qsa_snap_ptrs", "*u64"),
    ("qsa_ring_ptrs", "*u64"),
    ("gdn_slots", "u64"),
    ("gdn_accepted", "u64"),
    ("qsa_pack0", "u64"),
    ("qsa_pack1", "u64"),
    ("qsa_pack2", "u64"),
    ("qsa_pack3", "u64"),
    ("num_gdn_layers", "i32"),
    ("gdn_restores", "i32"),
    ("num_qsa_layers", "i32"),
    ("qsa_restores", "i32"),
    ("snapshot_tokens", "i32"),
]

DELTA_REPLAY_ARGUMENTS = [
    ("decay", "*fp32"),
    ("beta", "*fp32"),
    ("q", "*fp32"),
    ("k", "*fp32"),
    ("v", "*bf16"),
    ("o", "*bf16"),
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
    ("delta_decay", "*fp32"),
    ("delta_k", "*fp32"),
    ("delta_dv", "*fp32"),
    ("delta_slot_ids", "*i32"),
    ("delta_base_rows", "*i32"),
    ("delta_dst_rows", "*i32"),
    ("delta_meta_packed", "*u64"),
]

FLUSH_DELTA_REPLAY_ARGUMENTS = [
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("N", "i64"),
    ("delta_decay", "*fp32"),
    ("delta_k", "*fp32"),
    ("delta_dv", "*fp32"),
    ("delta_slot_ids", "*i32"),
    ("delta_base_rows", "*i32"),
    ("delta_dst_rows", "*i32"),
    ("delta_meta_packed", "*u64"),
]


def v_tiles_for(lanes_per_row: int, r_v: int, warps_per_block: int) -> int:
    if lanes_per_row not in (4, 8, 16, 32):
        raise ValueError(f"lanes_per_row must be 4, 8, 16, or 32, got {lanes_per_row}")
    if r_v <= 0 or warps_per_block <= 0:
        raise ValueError(
            f"r_v and warps_per_block must be positive, got r_v={r_v}, warps_per_block={warps_per_block}"
        )
    rows_per_block = (32 // lanes_per_row) * r_v * warps_per_block
    if GDN_V % rows_per_block != 0:
        raise ValueError(f"GDN_V={GDN_V} must be divisible by rows_per_block={rows_per_block}")
    return GDN_V // rows_per_block


def compile_cubin(
    nvcc: str,
    source: Path,
    output: Path,
    *,
    prefill_lanes: int = GDN_PREFILL_LANES_PER_ROW,
    prefill_r_v: int = GDN_PREFILL_R_V,
    prefill_warps: int = GDN_PREFILL_WARPS_PER_BLOCK,
    decode_lanes: int = GDN_DECODE_LANES_PER_ROW,
    decode_r_v: int = GDN_DECODE_R_V,
    decode_warps: int = GDN_DECODE_WARPS_PER_BLOCK,
    streaming_store: int = GDN_STREAMING_STORE,
    extra_flags: tuple[str, ...] = (),
    sm: int = 80,
) -> None:
    command = pack.nvcc_command(
        nvcc, source, output,
        "-cubin",
        f"-DGDN_PREFILL_LANES_PER_ROW={prefill_lanes}",
        f"-DGDN_PREFILL_R_V={prefill_r_v}",
        f"-DGDN_PREFILL_WARPS_PER_BLOCK={prefill_warps}",
        f"-DGDN_DECODE_LANES_PER_ROW={decode_lanes}",
        f"-DGDN_DECODE_R_V={decode_r_v}",
        f"-DGDN_DECODE_WARPS_PER_BLOCK={decode_warps}",
        f"-DGDN_STREAMING_STORE={streaming_store}",
        *extra_flags,
        sm=sm,
    )
    subprocess.run(command, cwd=ROOT, check=True)


def _arch_params(arch: str) -> dict[str, int]:
    geometry = pack.for_arch(ARCH_GEOMETRY, arch)
    hv = geometry["HV"]
    value_dim = hv * GDN_V
    conv_dim = 2 * 16 * 128 + value_dim
    return {
        "HV": hv,
        "VALUE_DIM": value_dim,
        "CONV_DIM": conv_dim,
        "CONV_CHUNKS": conv_dim // 128,
        "CONV_STATE_SEQ_STRIDE": conv_dim * GDN_CONV_STATE_LEN,
        "BA_STRIDE": 2 * hv,
        "GATED_NORM_V2_GROUPS": hv // 4,
    }


def arch_defines(arch: str = "qwen38") -> tuple[str, ...]:
    params = _arch_params(arch)
    if arch == "qwen38":
        return ()
    return (f"-DGDN_HV={params['HV']}",)


def manifest_for_digest(
    digest: str,
    *,
    prefill_lanes: int = GDN_PREFILL_LANES_PER_ROW,
    prefill_r_v: int = GDN_PREFILL_R_V,
    prefill_warps: int = GDN_PREFILL_WARPS_PER_BLOCK,
    decode_lanes: int = GDN_DECODE_LANES_PER_ROW,
    decode_r_v: int = GDN_DECODE_R_V,
    decode_warps: int = GDN_DECODE_WARPS_PER_BLOCK,
    streaming_store: int = GDN_STREAMING_STORE,
    arch: str = "qwen38",
    sm: int = 80,
) -> dict[str, Any]:
    pack.validate_sm(sm)
    p = _arch_params(arch)
    hv = p["HV"]
    conv_dim = p["CONV_DIM"]
    conv_chunks = p["CONV_CHUNKS"]
    prefill_v_tiles = v_tiles_for(prefill_lanes, prefill_r_v, prefill_warps)
    decode_v_tiles = v_tiles_for(decode_lanes, decode_r_v, decode_warps)

    heads = {"H": 16, "HV": hv, "K": 128, "V": GDN_V}
    prefill = {
        **heads,
        "LANES_PER_ROW": prefill_lanes,
        "R_V": prefill_r_v,
        "WARPS_PER_BLOCK": prefill_warps,
        "V_TILES": prefill_v_tiles,
    }
    decode = {
        **heads,
        "LANES_PER_ROW": decode_lanes,
        "R_V": decode_r_v,
        "WARPS_PER_BLOCK": decode_warps,
        "V_TILES": decode_v_tiles,
    }
    prepare = {**heads, "CONV_DIM": conv_dim}
    conv = {
        **prepare,
        "STATE_LEN": GDN_CONV_STATE_LEN,
        "STRIDE_CONV_STATE_SEQ": p["CONV_STATE_SEQ_STRIDE"],
        "BA_STRIDE": p["BA_STRIDE"],
    }
    norm = {"HV": hv, "V": GDN_V, "VALUE_DIM": p["VALUE_DIM"]}
    k5 = {
        "SEQLEN": GDN_SEQLEN,
        "SNAPSHOT_TOKENS": GDN_SNAPSHOT_TOKENS,
        "STRIDE_STATE_INDICES": GDN_INDICES_SEQ_STRIDE,
    }
    k8 = {
        "SEQLEN": GDN_SEQLEN_K8,
        "SNAPSHOT_TOKENS": GDN_SNAPSHOT_TOKENS_K8,
        "STRIDE_STATE_INDICES": GDN_INDICES_SEQ_STRIDE_K8,
    }
    store = {"STREAMING_STORE": streaming_store}
    replay = {**decode, "MAX_STEPS": GDN_SEQLEN_K8}
    commit = {"CONV_DIM": conv_dim, "STATE_LEN": GDN_CONV_STATE_LEN, "INDEX_DIM": QSA_INDEX_DIM, "RING": QSA_RING}
    prefill_grid = f"({prefill_v_tiles}, B * {hv}, 1)"
    decode_grid = f"({decode_v_tiles}, B * {hv}, 1)"
    conv_grid = f"(B, {conv_chunks}, 1)"
    commit_grid = f"({conv_chunks}, B, 1)"
    conv_warps = GDN_CONV_PREPARE_WARPS

    # (name, arguments, warps, shared_bytes, grid, constexprs)
    configs = [
        ("gdn_prefill_prepare", PREFILL_PREPARE_ARGUMENTS, 1, 0, f"(M, {conv_chunks}, 1)", prepare),
        ("gdn_prefill_warp", RECURRENT_ARGUMENTS, prefill_warps, 0, prefill_grid, prefill),
        ("gdn_recurrent_warp", RECURRENT_ARGUMENTS, decode_warps, 0, decode_grid, {**decode, **store}),
        ("gdn_conv_prepare_ba_cuda", CONV_PREPARE_BA_ARGUMENTS, conv_warps, 0, conv_grid, {**conv, **k5}),
        ("gdn_conv_prepare_ba_window_cuda", CONV_PREPARE_BA_ARGUMENTS, conv_warps, 0, conv_grid, {**conv, **k5}),
        ("gdn_conv_prepare_ba_k8_window_cuda", CONV_PREPARE_BA_ARGUMENTS, conv_warps, 0, conv_grid, {**conv, **k8}),
        ("gdn_gated_rms_norm_cuda", GATED_RMS_NORM_ARGUMENTS, GDN_GATED_NORM_WARPS, 0, f"(M, {hv}, 1)", norm),
        ("gdn_recurrent_warp_k8", RECURRENT_ARGUMENTS, decode_warps, 0, decode_grid, {**decode, **store, **k8}),
        ("gdn_conv_prepare_ba_k8_cuda", CONV_PREPARE_BA_ARGUMENTS, conv_warps, 0, conv_grid, {**conv, **k8}),
        ("gdn_batch_commit_restore_cuda", BATCH_COMMIT_RESTORE_ARGUMENTS, GDN_BATCH_COMMIT_WARPS, 0, commit_grid, commit),
        ("gdn_gated_rms_norm_v2_cuda", GATED_RMS_NORM_ARGUMENTS, 4, 0, f"(M, {p['GATED_NORM_V2_GROUPS']}, 1)", norm),
        ("gdn_recurrent_delta_replay_k8", DELTA_REPLAY_ARGUMENTS, decode_warps, 0, decode_grid, {**replay, **store}),
        ("gdn_flush_delta_replay_cuda", FLUSH_DELTA_REPLAY_ARGUMENTS, decode_warps, 0, decode_grid, replay),
    ]
    return pack.cuda_manifest([pack.kernel_entry(*config, CUBIN_NAME, digest) for config in configs], sm)


def build_gdn_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    lanes_per_row: int | None = None,
    r_v: int | None = None,
    warps_per_block: int | None = None,
    streaming_store: int = GDN_STREAMING_STORE,
    arch: str = "qwen38",
    sm: int = 80,
) -> dict[str, Any]:
    pack.for_arch(ARCH_GEOMETRY, arch)
    pack.validate_sm(sm)
    nvcc = pack.find_nvcc(nvcc, "gdn_cuda")
    tiling = {
        "prefill_lanes": GDN_PREFILL_LANES_PER_ROW if lanes_per_row is None else lanes_per_row,
        "prefill_r_v": GDN_PREFILL_R_V if r_v is None else r_v,
        "prefill_warps": GDN_PREFILL_WARPS_PER_BLOCK if warps_per_block is None else warps_per_block,
        "decode_lanes": GDN_DECODE_LANES_PER_ROW if lanes_per_row is None else lanes_per_row,
        "decode_r_v": GDN_DECODE_R_V if r_v is None else r_v,
        "decode_warps": GDN_DECODE_WARPS_PER_BLOCK if warps_per_block is None else warps_per_block,
        "streaming_store": streaming_store,
    }
    v_tiles_for(tiling["prefill_lanes"], tiling["prefill_r_v"], tiling["prefill_warps"])
    v_tiles_for(tiling["decode_lanes"], tiling["decode_r_v"], tiling["decode_warps"])
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    compile_cubin(nvcc, SOURCE_DIR / "gdn_warp.cu", cubin, **tiling, extra_flags=arch_defines(arch), sm=sm)
    manifest = manifest_for_digest(pack.sha256_file(cubin), **tiling, arch=arch, sm=sm)
    pack.write_manifest(out, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    return pack.arch_main(argv, __doc__, "gdn_cuda", build_gdn_cuda, manifest_for_digest, arch_defines)


if __name__ == "__main__":
    raise SystemExit(main())
