#!/usr/bin/env python3
"""Parity and microbenchmark harness for Wave Q8b `gdn_chunk_cuda` (Chunk-64 WY BF16).

Default behavior is a dry run that touches no GPUs, writes no files, and prints
the planned parity matrix and benchmark shapes as JSON.

Pass `--execute --kernels <gdn_chunk_cuda_dir> --gdn-cuda-kernels <gdn_cuda_dir>`
on an SM80 GPU host to compare `gdn_chunk64_wy_prep_cuda + gdn_chunk64_state_scan_cuda`
against `gdn_prefill_warp` on identical prepared inputs across sequence lengths,
multi-sequence uneven `cu_seqlens`, `h0 == ht` aliasing, non-zero `h0`, and
extreme decay/beta regimes. Recent packs also compare the complete v6 pipeline
with v5 and a PyTorch FP32 token recurrence. Pass `--bench` with `--execute`
to time v5/v6 WY+scan and end-to-end prefill at T=64, 128, 300, 1024, and 3072.
"""

from __future__ import annotations

import argparse
import json
import math
from statistics import median
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.gdn_chunk_cuda import (
    CONV_PREPARE_BA_PREFILL_KERNEL,
    CONV_PREPARE_BA_PREFILL_V5_KERNEL,
    CONV_PREPARE_BA_PREFILL_V6_KERNEL,
    CUBIN_NAME,
    GDN_BA_STRIDE,
    GDN_CHUNK,
    GDN_CONV_CHUNKS,
    GDN_CONV_DIM,
    GDN_CONV_STATE_STRIDE,
    GDN_H,
    GDN_HV,
    GDN_INDICES_SEQ_STRIDE,
    GDN_K,
    GDN_KEY_DIM,
    GDN_V,
    GDN_V_TILES,
    GDN_VALUE_DIM,
    GdnChunkCudaDriver,
    KERNEL_CONFIGS,
    SOURCE_FILE,
    STATE_SCAN_KERNEL,
    STATE_SCAN_V5_KERNEL,
    STATE_SCAN_V6_KERNEL,
    WY_PREP_KERNEL,
    WY_PREP_V5_KERNEL,
    WY_PREP_V6_KERNEL,
)

Q_SCALE = 1.0 / math.sqrt(GDN_K)
RUNTIME_Q_SCALE = 0.08838835  # Existing Rust v5 launch value, rounded to FP32 by ctypes.
GDN_QKVZ_WIDTH = GDN_CONV_DIM + GDN_VALUE_DIM
CONV_PREPARE_MAX_ABS_TOL = 1e-3
MAX_ABS_O_TOL = 1.5e-2
MAX_ABS_HT_TOL = 1.5e-2
MIN_COS_SIM_O = 0.9995
MIN_COS_SIM_HT = 0.9998
MIN_COS_SIM = MIN_COS_SIM_HT
V5_VS_V1_MAX_ABS_O_TOL = 2.5e-4
V5_VS_V1_MIN_COS_SIM_HT = 0.999999
NUM_GDN_LAYERS_RANK0 = 20
V6_LENGTHS = (64, 128, 300, 1024, 3072)
V6_CASES = (
    *((f"t{length}_{decay}", [length], decay) for length in V6_LENGTHS
      for decay in ("slow", "steep")),
    ("uneven", [65, 235], "slow"),
)
V6_KERNELS = (
    (CONV_PREPARE_BA_PREFILL_V5_KERNEL, WY_PREP_V5_KERNEL, STATE_SCAN_V5_KERNEL),
    (CONV_PREPARE_BA_PREFILL_V6_KERNEL, WY_PREP_V6_KERNEL, STATE_SCAN_V6_KERNEL),
)
# Relative L2 and peak error relative to the reference peak. The BF16
# pipeline has a wider envelope against the independent FP32 recurrence.
V6_VS_V5_LIMITS = (0.0075, 0.015)
V6_VS_FP32_LIMITS = (0.02, 0.03)

SINGLE_SEQ_LENGTHS = (1, 17, 63, 64, 65, 128, 257, 1024, 2048)

PARITY_CASES: tuple[dict[str, Any], ...] = (
    *(
        {
            "name": f"single_t{t}",
            "seq_lens": [t],
            "alias_h": True,
            "include_null": False,
            "decay_range": (0.5, 0.99),
            "beta_range": (0.05, 0.95),
            "key_corr": 0.0,
            "seed": 1000 + t,
        }
        for t in SINGLE_SEQ_LENGTHS
    ),
    {
        "name": "single_t257_non_alias_h",
        "seq_lens": [257],
        "alias_h": False,
        "include_null": False,
        "decay_range": (0.5, 0.99),
        "beta_range": (0.05, 0.95),
        "key_corr": 0.0,
        "seed": 3101,
    },
    {
        "name": "multiseq_uneven_empty_0_37_165_165_300",
        "seq_lens": [37, 128, 0, 135],  # cu_seqlens = [0, 37, 165, 165, 300]
        "alias_h": True,
        "include_null": False,
        "decay_range": (0.5, 0.99),
        "beta_range": (0.05, 0.95),
        "key_corr": 0.0,
        "seed": 3102,
    },
    {
        "name": "multiseq_uneven_with_null_slot",
        "seq_lens": [37, 128, 0, 135, 65],
        "alias_h": True,
        "include_null": True,
        "decay_range": (0.5, 0.99),
        "beta_range": (0.05, 0.95),
        "key_corr": 0.0,
        "seed": 3103,
    },
    {
        "name": "single_t65_init_pos_final_null",
        "seq_lens": [65],
        "alias_h": True,
        "include_null": False,
        "init_pos_final_null": True,
        "decay_range": (0.5, 0.99),
        "beta_range": (0.05, 0.95),
        "key_corr": 0.0,
        "seed": 3108,
    },
    {
        "name": "extreme_decay_0.01",
        "seq_lens": [193],
        "alias_h": True,
        "include_null": False,
        "decay_range": (0.01, 0.01),
        "beta_range": (0.5, 0.5),
        "key_corr": 0.0,
        "seed": 3104,
    },
    {
        "name": "extreme_decay_0.9999_beta_0.99",
        "seq_lens": [256],
        "alias_h": True,
        "include_null": False,
        "decay_range": (0.9999, 0.9999),
        "beta_range": (0.99, 0.99),
        "key_corr": 0.0,
        "seed": 3105,
    },
    {
        "name": "extreme_decay_1.0_beta_0.99",
        "seq_lens": [256],
        "alias_h": True,
        "include_null": False,
        "decay_range": (1.0, 1.0),
        "beta_range": (0.99, 0.99),
        "key_corr": 0.0,
        "seed": 3106,
    },
    {
        "name": "correlated_keys_beta_0.99",
        "seq_lens": [128],
        "alias_h": True,
        "include_null": False,
        "decay_range": (0.98, 0.999),
        "beta_range": (0.95, 0.99),
        "key_corr": 0.8,
        "seed": 3107,
    },
)

BENCH_LENGTHS = (1024, 2048, 3072)

CONV_PREPARE_PARITY_CASES: tuple[dict[str, Any], ...] = (
    {
        "name": "conv_single_t1_chunk0",
        "seq_lens": [1],
        "has_initial_state": False,
        "write_o": False,
        "include_null": False,
        "seed": 4101,
    },
    {
        "name": "conv_single_t1_chunk1_short",
        "seq_lens": [1],
        "has_initial_state": True,
        "write_o": True,
        "include_null": False,
        "seed": 4102,
    },
    {
        "name": "conv_single_t2_chunk1_short",
        "seq_lens": [2],
        "has_initial_state": True,
        "write_o": False,
        "include_null": False,
        "seed": 4103,
    },
    {
        "name": "conv_single_t3_chunk1",
        "seq_lens": [3],
        "has_initial_state": True,
        "write_o": True,
        "include_null": False,
        "seed": 4104,
    },
    {
        "name": "conv_single_t15_chunk0",
        "seq_lens": [15],
        "has_initial_state": False,
        "write_o": False,
        "include_null": False,
        "seed": 4105,
    },
    {
        "name": "conv_single_t16_chunk1",
        "seq_lens": [16],
        "has_initial_state": True,
        "write_o": False,
        "include_null": False,
        "seed": 4106,
    },
    {
        "name": "conv_single_t17_chunk1",
        "seq_lens": [17],
        "has_initial_state": True,
        "write_o": True,
        "include_null": False,
        "seed": 4107,
    },
    {
        "name": "conv_single_t63_chunk0",
        "seq_lens": [63],
        "has_initial_state": False,
        "write_o": False,
        "include_null": False,
        "seed": 4108,
    },
    {
        "name": "conv_single_t64_chunk1",
        "seq_lens": [64],
        "has_initial_state": True,
        "write_o": False,
        "include_null": False,
        "seed": 4109,
    },
    {
        "name": "conv_single_t65_chunk1",
        "seq_lens": [65],
        "has_initial_state": True,
        "write_o": True,
        "include_null": False,
        "seed": 4110,
    },
    {
        "name": "conv_multiseq_varlen_short_empty_null",
        "seq_lens": [1, 2, 17, 0, 65, 130, 19],
        "has_initial_state": True,
        "write_o": False,
        "include_null": True,
        "seed": 4111,
    },
    {
        "name": "conv_chained_65_then_2",
        "seq_lens": [65],
        "chain_next_seq_lens": [2],
        "has_initial_state": False,
        "write_o": False,
        "include_null": False,
        "seed": 4112,
    },
    {
        "name": "conv_single_t3072_chunk1",
        "seq_lens": [3072],
        "has_initial_state": True,
        "write_o": False,
        "include_null": False,
        "seed": 4113,
    },
)

CONV_PREPARE_BENCH_LENGTHS = (1024, 2048, 3072)


def max_chunks_for(seq_lens: list[int]) -> int:
    longest = max(seq_lens, default=0)
    return max(1, (longest + GDN_CHUNK - 1) // GDN_CHUNK)


def dry_run_plan(
    kernels_dir: Path | None,
    gdn_cuda_kernels_dir: Path | None,
    *,
    bench: bool = False,
) -> dict[str, Any]:
    return {
        "mode": "dry-run",
        "source": str(SOURCE_FILE),
        "cubin": CUBIN_NAME,
        "kernels_dir": str(kernels_dir) if kernels_dir is not None else None,
        "gdn_cuda_kernels_dir": (
            str(gdn_cuda_kernels_dir) if gdn_cuda_kernels_dir is not None else None
        ),
        "kernels": [cfg[0] for cfg in KERNEL_CONFIGS],
        "single_seq_lengths": list(SINGLE_SEQ_LENGTHS),
        "parity_cases": [case["name"] for case in PARITY_CASES],
        "conv_prepare_parity_cases": [case["name"] for case in CONV_PREPARE_PARITY_CASES],
        "bench_enabled": bench,
        "bench_lengths": list(BENCH_LENGTHS),
        "conv_prepare_bench_lengths": list(CONV_PREPARE_BENCH_LENGTHS),
        "v6_pipeline_cases": [name for name, _, _ in V6_CASES],
        "v6_bench_lengths": list(V6_LENGTHS),
        "tolerances": {
            "max_abs_o": MAX_ABS_O_TOL,
            "max_abs_ht": MAX_ABS_HT_TOL,
            "min_cos_sim_o": MIN_COS_SIM_O,
            "min_cos_sim_ht": MIN_COS_SIM_HT,
            "min_cos_sim": MIN_COS_SIM,
            "conv_prepare_max_abs": CONV_PREPARE_MAX_ABS_TOL,
            "v5_vs_v1_max_abs_o": V5_VS_V1_MAX_ABS_O_TOL,
            "v5_vs_v1_min_cos_sim_ht": V5_VS_V1_MIN_COS_SIM_HT,
            "v6_vs_v5_relative_l2_and_peak": V6_VS_V5_LIMITS,
            "v6_vs_fp32_relative_l2_and_peak": V6_VS_FP32_LIMITS,
        },
        "projected_layers": NUM_GDN_LAYERS_RANK0,
    }


def make_prepared_inputs(
    case: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    import torch

    seq_lens: list[int] = list(case["seq_lens"])
    include_null = bool(case.get("include_null", False))
    init_pos_final_null = bool(case.get("init_pos_final_null", False))
    dec_lo, dec_hi = case["decay_range"]
    bet_lo, bet_hi = case["beta_range"]
    key_corr = float(case.get("key_corr", 0.0))
    seed = int(case.get("seed", 1337))

    gen = torch.Generator(device=device).manual_seed(seed)
    batch = len(seq_lens)
    total = sum(seq_lens)
    cu = [0]
    for length in seq_lens:
        cu.append(cu[-1] + length)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)

    slots = batch * GDN_INDICES_SEQ_STRIDE + 1
    ssm_state_indices = torch.zeros(
        (batch, GDN_INDICES_SEQ_STRIDE), dtype=torch.int32, device=device
    )
    num_accepted = torch.ones((batch,), dtype=torch.int32, device=device)
    for i in range(batch):
        if init_pos_final_null and i == 0:
            num_accepted[i] = 3
            ssm_state_indices[i, 0] = 0
            ssm_state_indices[i, 2] = 1 + i * GDN_INDICES_SEQ_STRIDE + 2
        elif include_null and i == batch - 1:
            ssm_state_indices[i, 0] = 0
        else:
            ssm_state_indices[i, 0] = 1 + i * GDN_INDICES_SEQ_STRIDE
            if i % 2 == 1 and seq_lens[i] > 0:
                num_accepted[i] = 3
                ssm_state_indices[i, 2] = 1 + i * GDN_INDICES_SEQ_STRIDE + 2

    rows = max(total, 1)
    q_raw = torch.randn((rows, GDN_H, GDN_K), dtype=torch.float32, device=device, generator=gen)
    k_raw = torch.randn((rows, GDN_H, GDN_K), dtype=torch.float32, device=device, generator=gen)
    if key_corr > 0.0:
        base_k = torch.randn(
            (1, GDN_H, GDN_K), dtype=torch.float32, device=device, generator=gen
        )
        k_raw = key_corr * base_k + (1.0 - key_corr) * k_raw
    q = (q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + 1e-6)) * Q_SCALE
    k = k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1e-6)
    v = torch.randn((rows, GDN_HV, GDN_V), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    if dec_lo == dec_hi:
        decay = torch.full((rows, GDN_HV), float(dec_lo), dtype=torch.float32, device=device)
    else:
        decay = torch.empty((rows, GDN_HV), dtype=torch.float32, device=device).uniform_(
            float(dec_lo), float(dec_hi), generator=gen
        )
    if bet_lo == bet_hi:
        beta = torch.full((rows, GDN_HV), float(bet_lo), dtype=torch.float32, device=device)
    else:
        beta = torch.empty((rows, GDN_HV), dtype=torch.float32, device=device).uniform_(
            float(bet_lo), float(bet_hi), generator=gen
        )
    h0 = torch.randn(
        (slots, GDN_HV, GDN_V, GDN_K), dtype=torch.float32, device=device, generator=gen
    ) * 0.1
    o_init = torch.full((rows, GDN_HV, GDN_V), -7.0, dtype=torch.bfloat16, device=device)

    return {
        "decay": decay,
        "beta": beta,
        "q": q,
        "k": k,
        "v": v,
        "h0": h0,
        "o_init": o_init,
        "cu_seqlens": cu_seqlens,
        "ssm_state_indices": ssm_state_indices,
        "num_accepted": num_accepted,
        "N": batch,
        "T": total,
        "seq_lens": seq_lens,
        "w_buf": torch.empty((rows, GDN_HV, GDN_K), dtype=torch.bfloat16, device=device),
        "u_buf": torch.empty((rows, GDN_HV, GDN_V), dtype=torch.bfloat16, device=device),
        "g_cum_buf": torch.empty((rows, GDN_HV), dtype=torch.float32, device=device),
        "p_buf": torch.empty((rows, GDN_HV, GDN_CHUNK), dtype=torch.bfloat16, device=device),
        "q_bf16": q.to(torch.bfloat16),
        "g_direct": torch.minimum(torch.log(torch.clamp(decay, min=1e-38)), torch.zeros_like(decay)),
    }


def _cosine_similarity(a, b) -> float:
    import torch

    af = a.reshape(-1).to(torch.float64)
    bf = b.reshape(-1).to(torch.float64)
    denom = float(af.norm().item() * bf.norm().item())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float(torch.dot(af, bf).item() / denom)


def run_warp_ref(
    driver: GdnChunkCudaDriver,
    gdn_cuda_fns: dict[str, Any],
    data: dict[str, Any],
    *,
    alias_h: bool,
    stream_ptr: int,
):
    entry = gdn_cuda_fns["gdn_prefill_warp"]
    v_tiles = int(entry[0]["constexprs"]["V_TILES"])
    h_in = data["h0"].clone()
    h_out = h_in if alias_h else data["h0"].clone()
    o = data["o_init"].clone()
    driver.launch(
        entry,
        (v_tiles, data["N"] * GDN_HV, 1),
        [
            data["decay"],
            data["beta"],
            data["q"],
            data["k"],
            data["v"],
            o,
            h_in,
            h_out,
            data["cu_seqlens"],
            data["ssm_state_indices"],
            data["num_accepted"],
            data["N"],
            data["T"],
        ],
        stream_ptr,
    )
    return o, h_out


def run_chunk64(
    driver: GdnChunkCudaDriver,
    chunk_fns: dict[str, Any],
    data: dict[str, Any],
    *,
    alias_h: bool,
    stream_ptr: int,
):
    h_in = data["h0"].clone()
    h_out = h_in if alias_h else data["h0"].clone()
    o = data["o_init"].clone()
    chunks = max_chunks_for(data["seq_lens"])
    driver.launch(
        chunk_fns[WY_PREP_KERNEL],
        (chunks, data["N"] * GDN_HV, 1),
        [
            data["decay"],
            data["beta"],
            data["k"],
            data["v"],
            data["w_buf"],
            data["u_buf"],
            data["g_cum_buf"],
            data["cu_seqlens"],
            data["ssm_state_indices"],
            data["num_accepted"],
            data["N"],
            data["T"],
        ],
        stream_ptr,
    )
    driver.launch(
        chunk_fns[STATE_SCAN_KERNEL],
        (GDN_V_TILES, data["N"] * GDN_HV, 1),
        [
            data["q"],
            data["k"],
            data["w_buf"],
            data["u_buf"],
            data["g_cum_buf"],
            o,
            h_in,
            h_out,
            data["cu_seqlens"],
            data["ssm_state_indices"],
            data["num_accepted"],
            data["N"],
            data["T"],
        ],
        stream_ptr,
    )
    return o, h_out


def run_chunk64_v5(
    driver: GdnChunkCudaDriver,
    chunk_fns: dict[str, Any],
    data: dict[str, Any],
    *,
    alias_h: bool,
    stream_ptr: int,
):
    h_in = data["h0"].clone()
    h_out = h_in if alias_h else data["h0"].clone()
    o = data["o_init"].clone()
    chunks = max_chunks_for(data["seq_lens"])
    driver.launch(
        chunk_fns[WY_PREP_V5_KERNEL],
        (chunks, data["N"] * GDN_HV, 1),
        [
            data["g_direct"],
            data["beta"],
            data["q_bf16"],
            data["k"],
            data["v"],
            data["w_buf"],
            data["u_buf"],
            data["g_cum_buf"],
            data["p_buf"],
            data["cu_seqlens"],
            data["ssm_state_indices"],
            data["num_accepted"],
            data["N"],
            data["T"],
        ],
        stream_ptr,
    )
    driver.launch(
        chunk_fns[STATE_SCAN_V5_KERNEL],
        (GDN_V_TILES, data["N"] * GDN_HV, 1),
        [
            data["q_bf16"],
            data["k"],
            data["w_buf"],
            data["u_buf"],
            data["g_cum_buf"],
            data["p_buf"],
            o,
            h_in,
            h_out,
            data["cu_seqlens"],
            data["ssm_state_indices"],
            data["num_accepted"],
            data["N"],
            data["T"],
        ],
        stream_ptr,
    )
    return o, h_out


def check_parity(
    driver: GdnChunkCudaDriver,
    chunk_fns: dict[str, Any],
    gdn_cuda_fns: dict[str, Any],
    device: str,
) -> list[dict[str, Any]]:
    import torch

    stream_ptr = torch.cuda.current_stream().cuda_stream
    results: list[dict[str, Any]] = []
    print(
        "=== Parity: gdn_chunk64 (wy_prep + state_scan) vs gdn_prefill_warp ==="
    )
    for case in PARITY_CASES:
        data = make_prepared_inputs(case, device)
        alias_h = bool(case["alias_h"])
        ref_o, ref_h = run_warp_ref(
            driver, gdn_cuda_fns, data, alias_h=alias_h, stream_ptr=stream_ptr
        )
        got_o, got_h = run_chunk64(
            driver, chunk_fns, data, alias_h=alias_h, stream_ptr=stream_ptr
        )
        torch.cuda.synchronize()

        o_max = float((got_o.float() - ref_o.float()).abs().max().item())
        h_max = float((got_h - ref_h).abs().max().item())
        o_cos = _cosine_similarity(got_o.float(), ref_o.float())
        h_cos = _cosine_similarity(got_h, ref_h)
        non_finite = bool(
            (not torch.isfinite(got_o.float()).all().item())
            or (not torch.isfinite(got_h).all().item())
        )
        print(
            f"  {case['name']:40s} o_max={o_max:.3e} o_cos={o_cos:.6f}  "
            f"ht_max={h_max:.3e} ht_cos={h_cos:.6f}"
        )
        results.append(
            {
                "name": case["name"],
                "seq_lens": case["seq_lens"],
                "alias_h": alias_h,
                "max_abs_o": o_max,
                "max_abs_ht": h_max,
                "cos_sim_o": o_cos,
                "cos_sim_ht": h_cos,
                "non_finite": non_finite,
            }
        )
        if (
            non_finite
            or o_max > MAX_ABS_O_TOL
            or h_max > MAX_ABS_HT_TOL
            or o_cos < MIN_COS_SIM_O
            or h_cos < MIN_COS_SIM_HT
        ):
            raise AssertionError(
                f"{case['name']} failed parity: non_finite={non_finite} "
                f"o_max={o_max:.3e} (<= {MAX_ABS_O_TOL}), ht_max={h_max:.3e} (<= {MAX_ABS_HT_TOL}), "
                f"o_cos={o_cos:.6f} (>= {MIN_COS_SIM_O}), ht_cos={h_cos:.6f} (>= {MIN_COS_SIM_HT})"
            )

        if WY_PREP_V5_KERNEL in chunk_fns and STATE_SCAN_V5_KERNEL in chunk_fns:
            v5_o, v5_h = run_chunk64_v5(
                driver, chunk_fns, data, alias_h=alias_h, stream_ptr=stream_ptr
            )
            torch.cuda.synchronize()
            v5_o_max = float((v5_o.float() - got_o.float()).abs().max().item())
            v5_h_max = float((v5_h - got_h).abs().max().item())
            v5_h_cos = _cosine_similarity(v5_h, got_h)
            v5_non_finite = bool(
                (not torch.isfinite(v5_o.float()).all().item())
                or (not torch.isfinite(v5_h).all().item())
            )
            print(
                f"  {case['name'] + ' [v5 vs v1]':40s} o_max={v5_o_max:.3e}  "
                f"ht_max={v5_h_max:.3e} ht_cos={v5_h_cos:.7f}"
            )
            if (
                v5_non_finite
                or v5_o_max > V5_VS_V1_MAX_ABS_O_TOL
                or v5_h_cos < V5_VS_V1_MIN_COS_SIM_HT
            ):
                raise AssertionError(
                    f"{case['name']} v5 failed parity vs v1: non_finite={v5_non_finite} "
                    f"o_max={v5_o_max:.3e} (<= {V5_VS_V1_MAX_ABS_O_TOL}), "
                    f"ht_cos={v5_h_cos:.7f} (>= {V5_VS_V1_MIN_COS_SIM_HT})"
                )
    return results


def _time_batched_ms(fn, *, warmup: int, iters: int) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) / iters


def run_benchmark(
    driver: GdnChunkCudaDriver,
    chunk_fns: dict[str, Any],
    gdn_cuda_fns: dict[str, Any],
    device: str,
    *,
    warmup: int,
    iters: int,
) -> list[dict[str, Any]]:
    import torch

    stream_ptr = torch.cuda.current_stream().cuda_stream
    warp_entry = gdn_cuda_fns["gdn_prefill_warp"]
    warp_v_tiles = int(warp_entry[0]["constexprs"]["V_TILES"])
    wy_entry = chunk_fns[WY_PREP_KERNEL]
    scan_entry = chunk_fns[STATE_SCAN_KERNEL]

    rows: list[dict[str, Any]] = []
    print(
        f"=== Batched CUDA-event benchmark (warmup={warmup}, iters={iters}, x{NUM_GDN_LAYERS_RANK0}L projected) ==="
    )
    for t in BENCH_LENGTHS:
        case = {
            "name": f"bench_t{t}",
            "seq_lens": [t],
            "alias_h": True,
            "include_null": False,
            "decay_range": (0.5, 0.99),
            "beta_range": (0.05, 0.95),
            "key_corr": 0.0,
            "seed": 9000 + t,
        }
        data = make_prepared_inputs(case, device)
        h_warp = data["h0"].clone()
        o_warp = data["o_init"].clone()
        h_chunk = data["h0"].clone()
        o_chunk = data["o_init"].clone()
        chunks = max_chunks_for(data["seq_lens"])

        warp_args = [
            data["decay"], data["beta"], data["q"], data["k"], data["v"],
            o_warp, h_warp, h_warp,
            data["cu_seqlens"], data["ssm_state_indices"], data["num_accepted"],
            data["N"], data["T"],
        ]
        wy_args = [
            data["decay"], data["beta"], data["k"], data["v"],
            data["w_buf"], data["u_buf"], data["g_cum_buf"],
            data["cu_seqlens"], data["ssm_state_indices"], data["num_accepted"],
            data["N"], data["T"],
        ]
        scan_args = [
            data["q"], data["k"], data["w_buf"], data["u_buf"], data["g_cum_buf"],
            o_chunk, h_chunk, h_chunk,
            data["cu_seqlens"], data["ssm_state_indices"], data["num_accepted"],
            data["N"], data["T"],
        ]

        warp_ms = _time_batched_ms(
            lambda: driver.launch(warp_entry, (warp_v_tiles, GDN_HV, 1), warp_args, stream_ptr),
            warmup=warmup,
            iters=iters,
        )
        wy_ms = _time_batched_ms(
            lambda: driver.launch(wy_entry, (chunks, GDN_HV, 1), wy_args, stream_ptr),
            warmup=warmup,
            iters=iters,
        )
        scan_ms = _time_batched_ms(
            lambda: driver.launch(scan_entry, (GDN_V_TILES, GDN_HV, 1), scan_args, stream_ptr),
            warmup=warmup,
            iters=iters,
        )
        total_chunk_ms = _time_batched_ms(
            lambda: (
                driver.launch(wy_entry, (chunks, GDN_HV, 1), wy_args, stream_ptr),
                driver.launch(scan_entry, (GDN_V_TILES, GDN_HV, 1), scan_args, stream_ptr),
            ),
            warmup=warmup,
            iters=iters,
        )
        speedup = warp_ms / total_chunk_ms if total_chunk_ms > 0.0 else 0.0
        row: dict[str, Any] = {
            "T": t,
            "warp_ms": warp_ms,
            "warp_20l_ms": warp_ms * NUM_GDN_LAYERS_RANK0,
            "wy_prep_ms": wy_ms,
            "state_scan_ms": scan_ms,
            "chunk64_ms": total_chunk_ms,
            "chunk64_20l_ms": total_chunk_ms * NUM_GDN_LAYERS_RANK0,
            "speedup": speedup,
        }
        v5_suffix = ""
        if WY_PREP_V5_KERNEL in chunk_fns and STATE_SCAN_V5_KERNEL in chunk_fns:
            wy_v5_entry = chunk_fns[WY_PREP_V5_KERNEL]
            scan_v5_entry = chunk_fns[STATE_SCAN_V5_KERNEL]
            wy_v5_args = [
                data["g_direct"], data["beta"], data["q_bf16"], data["k"], data["v"],
                data["w_buf"], data["u_buf"], data["g_cum_buf"], data["p_buf"],
                data["cu_seqlens"], data["ssm_state_indices"], data["num_accepted"],
                data["N"], data["T"],
            ]
            scan_v5_args = [
                data["q_bf16"], data["k"], data["w_buf"], data["u_buf"], data["g_cum_buf"],
                data["p_buf"], o_chunk, h_chunk, h_chunk,
                data["cu_seqlens"], data["ssm_state_indices"], data["num_accepted"],
                data["N"], data["T"],
            ]
            wy_v5_ms = _time_batched_ms(
                lambda: driver.launch(wy_v5_entry, (chunks, GDN_HV, 1), wy_v5_args, stream_ptr),
                warmup=warmup,
                iters=iters,
            )
            scan_v5_ms = _time_batched_ms(
                lambda: driver.launch(scan_v5_entry, (GDN_V_TILES, GDN_HV, 1), scan_v5_args, stream_ptr),
                warmup=warmup,
                iters=iters,
            )
            total_v5_ms = _time_batched_ms(
                lambda: (
                    driver.launch(wy_v5_entry, (chunks, GDN_HV, 1), wy_v5_args, stream_ptr),
                    driver.launch(scan_v5_entry, (GDN_V_TILES, GDN_HV, 1), scan_v5_args, stream_ptr),
                ),
                warmup=warmup,
                iters=iters,
            )
            row["wy_prep_v5_ms"] = wy_v5_ms
            row["state_scan_v5_ms"] = scan_v5_ms
            row["chunk64_v5_ms"] = total_v5_ms
            row["chunk64_v5_20l_ms"] = total_v5_ms * NUM_GDN_LAYERS_RANK0
            row["v5_vs_v1_speedup"] = total_chunk_ms / total_v5_ms if total_v5_ms > 0.0 else 0.0
            v5_suffix = (
                f"  v5={total_v5_ms:.3f} ms [wy5={wy_v5_ms:.3f} + scan5={scan_v5_ms:.3f}] "
                f"(x20L={total_v5_ms * NUM_GDN_LAYERS_RANK0:5.2f} ms)"
            )
        print(
            f"  T={t:4d}: warp={warp_ms:.3f} ms (x20L={warp_ms * NUM_GDN_LAYERS_RANK0:6.2f} ms)  "
            f"chunk64={total_chunk_ms:.3f} ms [wy={wy_ms:.3f} + scan={scan_ms:.3f}] "
            f"(x20L={total_chunk_ms * NUM_GDN_LAYERS_RANK0:5.2f} ms)  speedup={speedup:5.2f}x{v5_suffix}"
        )
        rows.append(row)
    return rows


def reference_conv_prepare_ba_prefill_torch(
    x_qkvz,
    conv_w,
    conv_state,
    conv_state_indices,
    num_accepted,
    query_starts,
    A_log,
    ba,
    dt_bias,
    *,
    scale: float = Q_SCALE,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
):
    """Exact PyTorch reference matching `gdn_conv_prefill` + `gdn_conv_final_state` + `gdn_prefill_prepare`."""
    import torch

    device = x_qkvz.device
    total = int(x_qkvz.shape[0])
    batch = int(conv_state_indices.shape[0])
    num_cache_lines = int(conv_state.shape[0])
    out_state = conv_state.clone()
    conv_out = torch.full((total, GDN_CONV_DIM), -5.0, dtype=torch.bfloat16, device=device)
    q_out = torch.full((total, GDN_H, GDN_K), -5.0, dtype=torch.float32, device=device)
    k_out = torch.full((total, GDN_H, GDN_K), -5.0, dtype=torch.float32, device=device)
    v_out = torch.full((total, GDN_HV, GDN_V), -5.0, dtype=torch.bfloat16, device=device)
    decay_out = torch.full((total, GDN_HV), -5.0, dtype=torch.float32, device=device)
    beta_out = torch.full((total, GDN_HV), -5.0, dtype=torch.float32, device=device)

    w_f = conv_w.float()  # [10240, 4]
    a_log_f = A_log.float()
    dt_bias_f = dt_bias.float()
    for seq in range(batch):
        state_idx = int(conv_state_indices[seq, 0].item())
        if state_idx <= 0 or state_idx >= num_cache_lines:
            continue
        bos = int(query_starts[seq].item())
        eos = int(query_starts[seq + 1].item())
        seq_len = eos - bos
        if seq_len <= 0:
            continue
        acc_off = int(num_accepted[seq].item()) - 1
        if acc_off < 0 or acc_off + 2 >= GDN_CONV_STATE_STRIDE:
            continue
        init_win = conv_state[state_idx, :, acc_off : acc_off + 3].clone()  # [10240, 3]
        x_seq = x_qkvz[bos:eos, :GDN_CONV_DIM]  # [seq_len, 10240]
        # Concatenate initial 3 taps + sequence inputs: [seq_len + 3, 10240]
        padded = torch.cat([init_win.transpose(0, 1), x_seq], dim=0).float()
        acc = (
            padded[0:seq_len] * w_f[:, 0]
            + padded[1 : seq_len + 1] * w_f[:, 1]
            + padded[2 : seq_len + 2] * w_f[:, 2]
            + padded[3 : seq_len + 3] * w_f[:, 3]
        )
        silu = acc / (1.0 + torch.exp(-acc))
        silu_bf16 = silu.to(torch.bfloat16)
        conv_out[bos:eos] = silu_bf16

        # Final 3 taps written to conv_state[state_idx, :, acc_off..acc_off+3]
        if seq_len >= 3:
            final_taps = x_seq[seq_len - 3 : seq_len].transpose(0, 1)
        elif seq_len == 2:
            final_taps = torch.cat([init_win[:, 2:3], x_seq.transpose(0, 1)], dim=1)
        else:
            final_taps = torch.cat([init_win[:, 1:3], x_seq.transpose(0, 1)], dim=1)
        out_state[state_idx, :, acc_off : acc_off + 3] = final_taps

        # Prepare q, k (L2-norm FP32), v (BF16), decay & beta (FP32)
        c_f = silu_bf16.float()
        q_raw = c_f[:, :GDN_KEY_DIM].view(seq_len, GDN_H, GDN_K)
        k_raw = c_f[:, GDN_KEY_DIM : 2 * GDN_KEY_DIM].view(seq_len, GDN_H, GDN_K)
        q_norm = q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + 1e-6) * scale
        k_norm = k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1e-6)
        q_out[bos:eos] = q_norm
        k_out[bos:eos] = k_norm
        v_out[bos:eos] = silu_bf16[:, 2 * GDN_KEY_DIM :].view(seq_len, GDN_HV, GDN_V)

        b_f = ba[bos:eos, :GDN_HV].float()
        a_f = ba[bos:eos, GDN_HV:GDN_BA_STRIDE].float()
        x_gate = a_f + dt_bias_f[None, :]
        bx = softplus_beta * x_gate
        sp = torch.where(
            bx <= softplus_threshold,
            (1.0 / softplus_beta) * torch.log(1.0 + torch.exp(bx)),
            x_gate,
        )
        g = -torch.exp(a_log_f)[None, :] * sp
        decay_out[bos:eos] = torch.exp(g)
        beta_out[bos:eos] = 1.0 / (1.0 + torch.exp(-b_f))

    return {
        "conv_state": out_state,
        "conv_out": conv_out,
        "q": q_out,
        "k": k_out,
        "v": v_out,
        "decay": decay_out,
        "beta": beta_out,
    }


def _make_conv_prepare_inputs(
    seq_lens: list[int],
    *,
    has_initial_state: bool,
    include_null: bool,
    seed: int,
    device: str,
    existing_state=None,
) -> dict[str, Any]:
    import torch

    gen = torch.Generator(device=device).manual_seed(seed)
    batch = len(seq_lens)
    total = sum(seq_lens)
    rows = max(total, 1)
    cu = [0]
    for length in seq_lens:
        cu.append(cu[-1] + length)
    query_starts = torch.tensor(cu, dtype=torch.int32, device=device)
    num_cache_lines = batch + 2
    conv_state_indices = torch.zeros(
        (batch, GDN_INDICES_SEQ_STRIDE), dtype=torch.int32, device=device
    )
    num_accepted = torch.ones((batch,), dtype=torch.int32, device=device)
    for i in range(batch):
        if include_null and i == batch - 1:
            conv_state_indices[i, 0] = 0
        else:
            conv_state_indices[i, 0] = i + 1
            if batch > 1 and i == 1:
                num_accepted[i] = 3  # exercises non-zero accepted_offset = 2

    if existing_state is not None:
        conv_state = existing_state.clone()
    elif has_initial_state:
        conv_state = (
            torch.randn(
                (num_cache_lines, GDN_CONV_DIM, GDN_CONV_STATE_STRIDE),
                dtype=torch.bfloat16,
                device=device,
                generator=gen,
            )
            * 0.5
        )
    else:
        conv_state = torch.zeros(
            (num_cache_lines, GDN_CONV_DIM, GDN_CONV_STATE_STRIDE),
            dtype=torch.bfloat16,
            device=device,
        )

    x_qkvz = (
        torch.randn(
            (rows, GDN_QKVZ_WIDTH), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.5
    )
    conv_w = (
        torch.randn((GDN_CONV_DIM, 4), dtype=torch.bfloat16, device=device, generator=gen)
        * 0.5
    )
    A_log = torch.empty((GDN_HV,), dtype=torch.float32, device=device).uniform_(
        -3.0, 0.5, generator=gen
    )
    dt_bias = (
        torch.randn((GDN_HV,), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    )
    ba = (
        torch.randn((rows, GDN_BA_STRIDE), dtype=torch.bfloat16, device=device, generator=gen)
        * 1.5
    )
    return {
        "x_qkvz": x_qkvz,
        "conv_w": conv_w,
        "conv_state": conv_state,
        "conv_state_indices": conv_state_indices,
        "num_accepted": num_accepted,
        "query_starts": query_starts,
        "A_log": A_log,
        "ba": ba,
        "dt_bias": dt_bias,
        "batch": batch,
        "total": total,
        "num_cache_lines": num_cache_lines,
        "seq_lens": seq_lens,
    }


def check_conv_prepare_parity(
    driver: GdnChunkCudaDriver,
    chunk_fns: dict[str, Any],
    device: str,
) -> list[dict[str, Any]]:
    import torch

    if CONV_PREPARE_BA_PREFILL_KERNEL not in chunk_fns:
        print(f"=== Skipping {CONV_PREPARE_BA_PREFILL_KERNEL} (legacy v2 pack) ===")
        return []

    stream_ptr = torch.cuda.current_stream().cuda_stream
    entry = chunk_fns[CONV_PREPARE_BA_PREFILL_KERNEL]
    results: list[dict[str, Any]] = []
    print(f"=== Parity: {CONV_PREPARE_BA_PREFILL_KERNEL} vs PyTorch reference ===")

    def _run_one(label: str, data: dict[str, Any], write_o: bool):
        ref = reference_conv_prepare_ba_prefill_torch(
            data["x_qkvz"],
            data["conv_w"],
            data["conv_state"],
            data["conv_state_indices"],
            data["num_accepted"],
            data["query_starts"],
            data["A_log"],
            data["ba"],
            data["dt_bias"],
        )
        got_state = data["conv_state"].clone()
        rows = max(data["total"], 1)
        got_o = torch.full((rows, GDN_CONV_DIM), -5.0, dtype=torch.bfloat16, device=device)
        got_q = torch.full((rows, GDN_H, GDN_K), -5.0, dtype=torch.float32, device=device)
        got_k = torch.full((rows, GDN_H, GDN_K), -5.0, dtype=torch.float32, device=device)
        got_v = torch.full((rows, GDN_HV, GDN_V), -5.0, dtype=torch.bfloat16, device=device)
        got_decay = torch.full((rows, GDN_HV), -5.0, dtype=torch.float32, device=device)
        got_beta = torch.full((rows, GDN_HV), -5.0, dtype=torch.float32, device=device)

        max_tiles = max(1, (data["total"] + GDN_CHUNK - 1) // GDN_CHUNK)
        driver.launch(
            entry,
            (max_tiles, data["batch"] * GDN_CONV_CHUNKS, 1),
            [
                data["x_qkvz"],
                data["conv_w"],
                got_state,
                data["conv_state_indices"],
                data["num_accepted"],
                data["query_starts"],
                got_o if write_o else 0,
                got_q,
                got_k,
                got_v,
                data["A_log"],
                data["ba"],
                data["dt_bias"],
                got_decay,
                got_beta,
                Q_SCALE,
                1.0,
                20.0,
                data["batch"],
                data["num_cache_lines"],
                GDN_QKVZ_WIDTH,
                GDN_CONV_DIM,
            ],
            stream_ptr,
        )
        torch.cuda.synchronize()

        state_max = float((got_state.float() - ref["conv_state"].float()).abs().max().item())
        q_max = float((got_q - ref["q"]).abs().max().item())
        k_max = float((got_k - ref["k"]).abs().max().item())
        v_max = float((got_v.float() - ref["v"].float()).abs().max().item())
        dec_max = float((got_decay - ref["decay"]).abs().max().item())
        bet_max = float((got_beta - ref["beta"]).abs().max().item())
        o_max = (
            float((got_o.float() - ref["conv_out"].float()).abs().max().item())
            if write_o
            else 0.0
        )
        print(
            f"  {label:40s} state={state_max:.1e} q={q_max:.2e} k={k_max:.2e} "
            f"v={v_max:.2e} dec={dec_max:.2e} bet={bet_max:.2e} o={o_max:.2e}"
        )
        if (
            state_max != 0.0
            or max(q_max, k_max, v_max, dec_max, bet_max, o_max) > CONV_PREPARE_MAX_ABS_TOL
        ):
            raise AssertionError(
                f"{label} failed conv_prepare_ba_prefill parity: "
                f"state={state_max}, q={q_max}, k={k_max}, v={v_max}, "
                f"dec={dec_max}, bet={bet_max}, o={o_max}"
            )
        results.append(
            {
                "name": label,
                "seq_lens": data["seq_lens"],
                "state_max": state_max,
                "q_max": q_max,
                "k_max": k_max,
                "v_max": v_max,
                "decay_max": dec_max,
                "beta_max": bet_max,
                "o_max": o_max,
            }
        )
        return got_state

    for case in CONV_PREPARE_PARITY_CASES:
        data = _make_conv_prepare_inputs(
            list(case["seq_lens"]),
            has_initial_state=bool(case["has_initial_state"]),
            include_null=bool(case["include_null"]),
            seed=int(case["seed"]),
            device=device,
        )
        final_state = _run_one(case["name"], data, bool(case["write_o"]))
        if "chain_next_seq_lens" in case:
            next_data = _make_conv_prepare_inputs(
                list(case["chain_next_seq_lens"]),
                has_initial_state=True,
                include_null=False,
                seed=int(case["seed"]) + 1000,
                device=device,
                existing_state=final_state,
            )
            _run_one(f"{case['name']}_step2", next_data, False)

    if CONV_PREPARE_BA_PREFILL_V5_KERNEL in chunk_fns:
        v5_entry = chunk_fns[CONV_PREPARE_BA_PREFILL_V5_KERNEL]
        print(f"=== Parity: {CONV_PREPARE_BA_PREFILL_V5_KERNEL} (direct g + BF16 q) ===")
        for case in CONV_PREPARE_PARITY_CASES:
            data = _make_conv_prepare_inputs(
                list(case["seq_lens"]),
                has_initial_state=bool(case["has_initial_state"]),
                include_null=bool(case["include_null"]),
                seed=int(case["seed"]),
                device=device,
            )
            ref = reference_conv_prepare_ba_prefill_torch(
                data["x_qkvz"],
                data["conv_w"],
                data["conv_state"],
                data["conv_state_indices"],
                data["num_accepted"],
                data["query_starts"],
                data["A_log"],
                data["ba"],
                data["dt_bias"],
            )
            got_state = data["conv_state"].clone()
            rows = max(data["total"], 1)
            got_q = torch.full((rows, GDN_H, GDN_K), -5.0, dtype=torch.bfloat16, device=device)
            got_k = torch.full((rows, GDN_H, GDN_K), -5.0, dtype=torch.float32, device=device)
            got_v = torch.full((rows, GDN_HV, GDN_V), -5.0, dtype=torch.bfloat16, device=device)
            got_g = torch.full((rows, GDN_HV), -5.0, dtype=torch.float32, device=device)
            got_beta = torch.full((rows, GDN_HV), -5.0, dtype=torch.float32, device=device)
            max_tiles = max(1, (data["total"] + GDN_CHUNK - 1) // GDN_CHUNK)
            driver.launch(
                v5_entry,
                (max_tiles, data["batch"] * GDN_CONV_CHUNKS, 1),
                [
                    data["x_qkvz"],
                    data["conv_w"],
                    got_state,
                    data["conv_state_indices"],
                    data["num_accepted"],
                    data["query_starts"],
                    0,
                    got_q,
                    got_k,
                    got_v,
                    data["A_log"],
                    data["ba"],
                    data["dt_bias"],
                    got_g,
                    got_beta,
                    Q_SCALE,
                    1.0,
                    20.0,
                    data["batch"],
                    data["num_cache_lines"],
                    GDN_QKVZ_WIDTH,
                    GDN_CONV_DIM,
                ],
                stream_ptr,
            )
            torch.cuda.synchronize()
            ref_q_bf16 = ref["q"].to(torch.bfloat16)
            ref_g = torch.where(
                ref["decay"] > -4.0,
                torch.minimum(torch.log(torch.clamp(ref["decay"], min=1e-38)), torch.zeros_like(ref["decay"])),
                ref["decay"],
            )
            state_max = float((got_state.float() - ref["conv_state"].float()).abs().max().item())
            q_max = float((got_q.float() - ref_q_bf16.float()).abs().max().item())
            k_max = float((got_k - ref["k"]).abs().max().item())
            v_max = float((got_v.float() - ref["v"].float()).abs().max().item())
            g_max = float((got_g - ref_g).abs().max().item())
            bet_max = float((got_beta - ref["beta"]).abs().max().item())
            if (
                state_max != 0.0
                or max(q_max, k_max, v_max, g_max, bet_max) > CONV_PREPARE_MAX_ABS_TOL
            ):
                raise AssertionError(
                    f"{case['name']} failed conv_prepare_ba_prefill_v5 parity: "
                    f"state={state_max}, q={q_max}, k={k_max}, v={v_max}, g={g_max}, bet={bet_max}"
                )
        # Finite gate overflow edge case (A_log=88, x_gate=20 -> raw g=-Inf):
        # direct-log v5 must floor at logf(1e-38f) and produce finite outputs (zero NaNs).
        ov = _make_conv_prepare_inputs([64], has_initial_state=False, include_null=False, seed=9901, device=device)
        ov["A_log"][0] = 88.0
        ov["dt_bias"][0] = torch.tensor(0.0, dtype=torch.bfloat16, device=device)
        ov["ba"][:, GDN_HV + 0] = torch.tensor(20.0, dtype=torch.bfloat16, device=device)
        ov_ref = reference_conv_prepare_ba_prefill_torch(
            ov["x_qkvz"], ov["conv_w"], ov["conv_state"], ov["conv_state_indices"],
            ov["num_accepted"], ov["query_starts"], ov["A_log"], ov["ba"], ov["dt_bias"],
        )
        ov_state = ov["conv_state"].clone()
        ov_q = torch.empty((64, GDN_H, GDN_K), dtype=torch.bfloat16, device=device)
        ov_k = torch.empty((64, GDN_H, GDN_K), dtype=torch.float32, device=device)
        ov_v = torch.empty((64, GDN_HV, GDN_V), dtype=torch.bfloat16, device=device)
        ov_g = torch.empty((64, GDN_HV), dtype=torch.float32, device=device)
        ov_beta = torch.empty((64, GDN_HV), dtype=torch.float32, device=device)
        driver.launch(
            v5_entry,
            (1, ov["batch"] * GDN_CONV_CHUNKS, 1),
            [
                ov["x_qkvz"], ov["conv_w"], ov_state, ov["conv_state_indices"],
                ov["num_accepted"], ov["query_starts"], 0, ov_q, ov_k, ov_v,
                ov["A_log"], ov["ba"], ov["dt_bias"], ov_g, ov_beta,
                Q_SCALE, 1.0, 20.0, ov["batch"], ov["num_cache_lines"],
                GDN_QKVZ_WIDTH, GDN_CONV_DIM,
            ],
            stream_ptr,
        )
        torch.cuda.synchronize()
        ov_ref_g = torch.minimum(torch.log(torch.clamp(ov_ref["decay"], min=1e-38)), torch.zeros_like(ov_ref["decay"]))
        if not torch.isfinite(ov_g).all():
            raise AssertionError("conv_prepare_ba_prefill_v5 produced non-finite log-decay on A_log=88, x_gate=20")
        if float((ov_g - ov_ref_g).abs().max().item()) > CONV_PREPARE_MAX_ABS_TOL:
            raise AssertionError(
                f"conv_prepare_ba_prefill_v5 finite-overflow mismatch: max_abs={float((ov_g - ov_ref_g).abs().max().item())}"
            )
    return results


def run_conv_prepare_benchmark(
    driver: GdnChunkCudaDriver,
    chunk_fns: dict[str, Any],
    device: str,
    *,
    warmup: int,
    iters: int,
) -> list[dict[str, Any]]:
    import torch

    if CONV_PREPARE_BA_PREFILL_KERNEL not in chunk_fns:
        return []
    stream_ptr = torch.cuda.current_stream().cuda_stream
    entry = chunk_fns[CONV_PREPARE_BA_PREFILL_KERNEL]
    rows: list[dict[str, Any]] = []
    print(
        f"=== Batched CUDA-event benchmark: {CONV_PREPARE_BA_PREFILL_KERNEL} "
        f"(warmup={warmup}, iters={iters}, x{NUM_GDN_LAYERS_RANK0}L projected) ==="
    )
    for t in CONV_PREPARE_BENCH_LENGTHS:
        data = _make_conv_prepare_inputs(
            [t], has_initial_state=True, include_null=False, seed=9500 + t, device=device
        )
        q_buf = torch.empty((t, GDN_H, GDN_K), dtype=torch.float32, device=device)
        k_buf = torch.empty((t, GDN_H, GDN_K), dtype=torch.float32, device=device)
        v_buf = torch.empty((t, GDN_HV, GDN_V), dtype=torch.bfloat16, device=device)
        dec_buf = torch.empty((t, GDN_HV), dtype=torch.float32, device=device)
        bet_buf = torch.empty((t, GDN_HV), dtype=torch.float32, device=device)
        max_tiles = (t + GDN_CHUNK - 1) // GDN_CHUNK
        args = [
            data["x_qkvz"],
            data["conv_w"],
            data["conv_state"],
            data["conv_state_indices"],
            data["num_accepted"],
            data["query_starts"],
            0,
            q_buf,
            k_buf,
            v_buf,
            data["A_log"],
            data["ba"],
            data["dt_bias"],
            dec_buf,
            bet_buf,
            Q_SCALE,
            1.0,
            20.0,
            data["batch"],
            data["num_cache_lines"],
            GDN_QKVZ_WIDTH,
            GDN_CONV_DIM,
        ]
        ms = _time_batched_ms(
            lambda: driver.launch(entry, (max_tiles, GDN_CONV_CHUNKS, 1), args, stream_ptr),
            warmup=warmup,
            iters=iters,
        )
        print(f"  T={t:4d}: fused_conv_prepare={ms:.3f} ms (x20L={ms * NUM_GDN_LAYERS_RANK0:5.2f} ms)")
        rows.append(
            {
                "T": t,
                "conv_prepare_ms": ms,
                "conv_prepare_20l_ms": ms * NUM_GDN_LAYERS_RANK0,
            }
        )
    return rows


def make_v6_pipeline(
    driver: GdnChunkCudaDriver,
    chunk_fns: dict[str, Any],
    data: dict[str, Any],
    initial_h,
    *,
    v6: bool,
    alias_h: bool,
    diagnostics: bool,
):
    import torch

    t, batch = data["total"], data["batch"]
    device = initial_h.device
    bf16, fp32 = torch.bfloat16, torch.float32

    def buf(*shape, dtype=bf16):
        # A skipped row or head must fail the finite-output checks.
        return torch.full((t, *shape), float("nan"), dtype=dtype, device=device)

    conv = buf(GDN_CONV_DIM) if diagnostics else None
    q = buf(GDN_H, GDN_K)
    k = buf(GDN_H, GDN_K, dtype=bf16 if v6 else fp32)
    v = buf(GDN_HV, GDN_V)
    g = buf(GDN_HV, dtype=fp32)
    beta = buf(GDN_HV, dtype=fp32)
    w = buf(GDN_HV, GDN_K)
    u = buf(GDN_HV, GDN_V)
    g_cum = buf(GDN_HV, dtype=fp32)
    attn = buf(GDN_HV, GDN_CHUNK)
    o = buf(GDN_HV, GDN_V)
    conv_state = data["conv_state"].clone()
    h_in = initial_h.clone()
    h_out = h_in if alias_h else initial_h.clone()

    starts = data["query_starts"]
    accepted = data["num_accepted"]
    conv_indices = data["conv_state_indices"]
    # Conv indices use column 0. Recurrence reads the accepted column and
    # stores final state at column 0.
    indices = conv_indices.clone()
    indices.scatter_(1, accepted.long().unsqueeze(1) - 1, conv_indices[:, :1])
    recurrence = [starts, indices, accepted, batch, t]
    chunks = max_chunks_for(data["seq_lens"])
    conv_name, wy_name, scan_name = V6_KERNELS[int(v6)]
    grids = [(chunks, batch * GDN_CONV_CHUNKS, 1),
             (chunks, batch * (GDN_H if v6 else GDN_HV), 1),
             (GDN_V_TILES, batch * GDN_HV, 1)]
    args = [
        [
            data["x_qkvz"], data["conv_w"], conv_state, conv_indices, accepted, starts,
            conv if diagnostics else 0, q, k, v, data["A_log"], data["ba"], data["dt_bias"],
            g, beta, RUNTIME_Q_SCALE, 1.0, 20.0, batch, data["num_cache_lines"],
            GDN_QKVZ_WIDTH, GDN_CONV_DIM,
        ],
        [g, beta, q, k, v, w, u, g_cum, attn, *recurrence],
        [q, k, w, u, g_cum, attn, o, h_in, h_out, *recurrence],
    ]
    stream = torch.cuda.current_stream().cuda_stream

    def launch(stage: int, stream_ptr: int = stream):
        name = (conv_name, wy_name, scan_name)[stage]
        driver.launch(chunk_fns[name], grids[stage], args[stage], stream_ptr)

    results = {
        "conv": conv, "conv_state": conv_state, "q": q, "k": k, "v": v,
        "g": g, "beta": beta, "g_cum": g_cum, "attn": attn, "O": o, "H_out": h_out,
    }
    return launch, results


def reference_v6_recurrence(data: dict[str, Any], initial_h):
    """Independent FP32 token recurrence, including conv/prepare reference."""
    import torch

    prepared = reference_conv_prepare_ba_prefill_torch(
        *(data[name] for name in (
            "x_qkvz", "conv_w", "conv_state", "conv_state_indices", "num_accepted",
            "query_starts", "A_log", "ba", "dt_bias",
        ))
    )
    q = prepared["q"].repeat_interleave(GDN_HV // GDN_H, dim=1)
    k = prepared["k"].repeat_interleave(GDN_HV // GDN_H, dim=1)
    v = prepared["v"].float()
    output = torch.empty_like(v)
    final = initial_h.clone()
    bos = 0
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for seq, length in enumerate(data["seq_lens"]):
            state = initial_h[seq + 1].clone()
            for row in range(bos, bos + length):
                state.mul_(prepared["decay"][row, :, None, None])
                key = k[row, :, :, None]
                prediction = torch.bmm(state, key).squeeze(-1)
                delta = prepared["beta"][row, :, None] * (v[row] - prediction)
                state.addcmul_(delta.unsqueeze(-1), key.transpose(1, 2))
                output[row] = torch.bmm(state, q[row, :, :, None]).squeeze(-1)
            final[seq + 1] = state
            bos += length
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    return {"O": output, "H_out": final}


def check_v6_pipeline(driver: GdnChunkCudaDriver, chunk_fns: dict[str, Any], device: str) -> None:
    import torch

    print("=== v6 end-to-end parity against v5 and FP32 ===")
    for i, (name, lengths, decay) in enumerate(V6_CASES):
        data = _make_conv_prepare_inputs(
            lengths, has_initial_state=True, include_null=False, seed=16_000 + i, device=device
        )
        data["A_log"].fill_(-5.0)
        if decay == "steep":
            # Within each Q/K group, include near-zero, moderately steep, and
            # clamped underflow gates. Include decays across a chunk boundary.
            data["A_log"][1::3] = 2.0
            data["A_log"][2::3] = 6.0
            data["ba"][2::8, GDN_HV + 2 : GDN_BA_STRIDE : 3] = 24.0
        gen = torch.Generator(device=device).manual_seed(17_000 + i)
        h0 = 0.1 * torch.randn(
            (data["num_cache_lines"], GDN_HV, GDN_V, GDN_K),
            generator=gen, device=device,
        )
        h0[0].zero_()
        results = []
        for v6 in (False, True):
            launch, result = make_v6_pipeline(
                driver, chunk_fns, data, h0, v6=v6, alias_h=i % 2 == 0, diagnostics=True
            )
            for stage in range(3):
                launch(stage)
            torch.cuda.synchronize()
            results.append(result)
        v5, v6 = results
        for key in ("conv", "conv_state", "q", "v", "g", "beta", "g_cum", "attn"):
            if not torch.equal(v6[key], v5[key]):
                raise AssertionError(f"{name}: v6 {key} differs from v5")
        if not torch.equal(v6["k"], v5["k"].to(torch.bfloat16)):
            raise AssertionError(f"{name}: v6 K differs from BF16-rounded v5 K")
        fp32 = reference_v6_recurrence(data, h0)
        for ref_name, ref, limits in (
            ("v5", v5, V6_VS_V5_LIMITS),
            ("fp32", fp32, V6_VS_FP32_LIMITS),
        ):
            for key in ("O", "H_out"):
                got = v6[key].float()
                want = ref[key].float()
                if key == "H_out":
                    populated = slice(1, data["batch"] + 1)
                    if not torch.equal(got[0], h0[0]) or not torch.equal(
                        got[data["batch"] + 1 :], h0[data["batch"] + 1 :]
                    ):
                        raise AssertionError(f"{name}: v6 wrote to an unrelated state slot")
                    got, want = got[populated], want[populated]
                if not torch.isfinite(got).all() or not torch.isfinite(want).all():
                    raise AssertionError(f"{name}: nonfinite {key} in v6 or {ref_name}")
                delta = got - want
                max_abs = float(delta.abs().max().item())
                rel_l2 = float((delta.norm() / want.norm().clamp_min(1e-20)).item())
                rel_peak = max_abs / max(float(want.abs().max().item()), 1e-20)
                print(
                    f"  {name:12s} {key:5s} vs {ref_name:4s} "
                    f"max_abs={max_abs:.5g} rel_l2={rel_l2:.5g} rel_peak={rel_peak:.5g}"
                )
                if rel_l2 > limits[0] or rel_peak > limits[1]:
                    raise AssertionError(f"{name}: {key} exceeds the {ref_name} error envelope")


def benchmark_v6_pipeline(
    driver: GdnChunkCudaDriver, chunk_fns: dict[str, Any], device: str, *, warmup: int, iters: int
) -> None:
    import torch

    print("=== v5/v6 CUDA graph timings, ms per layer (median and range, 5 paired runs) ===")
    for t in V6_LENGTHS:
        data = _make_conv_prepare_inputs(
            [t], has_initial_state=True, include_null=False, seed=18_000 + t, device=device
        )
        h0 = torch.zeros((data["num_cache_lines"], GDN_HV, GDN_V, GDN_K), device=device)
        pipelines = [
            make_v6_pipeline(driver, chunk_fns, data, h0, v6=v6, alias_h=False, diagnostics=False)
            for v6 in (False, True)
        ]
        # Warm both versions before timing WY and scan together and the full
        # pipeline. Conv rolling history converges to the same taps in both.
        for launch, _ in pipelines:
            for stage in range(3):
                launch(stage)
            launch(0)
        for label, stages in (("wy+scan", (1, 2)), ("end-to-end", (0, 1, 2))):
            graphs = []
            for launch, _ in pipelines:
                for _ in range(warmup):
                    for stage in stages:
                        launch(stage)
                # A single replay keeps Python launcher gaps out of short timings.
                graph = torch.cuda.CUDAGraph()
                capture = torch.cuda.Stream()
                capture.wait_stream(torch.cuda.current_stream())
                with torch.cuda.graph(graph, stream=capture):
                    for _ in range(iters):
                        for stage in stages:
                            launch(stage, capture.cuda_stream)
                graph.replay()
                graphs.append(graph)
            samples = [[], []]
            for i in range(5):
                for j in (i % 2, 1 - i % 2):
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                    graphs[j].replay()
                    end.record()
                    end.synchronize()
                    samples[j].append(begin.elapsed_time(end) / iters)
            v5, v6 = [median(side) for side in samples]
            print(
                f"  T={t:4d} {label:10s} v5={v5:.4f} [{min(samples[0]):.4f}, {max(samples[0]):.4f}] "
                f"v6={v6:.4f} [{min(samples[1]):.4f}, {max(samples[1]):.4f}] "
                f"reduction={1 - v6 / v5:.2%}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernels",
        type=Path,
        default=ROOT / "build" / "kernels" / "gdn_chunk_cuda",
        help="directory containing compiled gdn_chunk_cuda pack",
    )
    parser.add_argument(
        "--gdn-cuda-kernels",
        type=Path,
        default=ROOT / "build" / "kernels" / "gdn_cuda",
        help="directory containing compiled gdn_cuda pack (reference gdn_prefill_warp)",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--execute", action="store_true", help="run live SM80 GPU parity checks")
    parser.add_argument(
        "--bench",
        action="store_true",
        help="with --execute, also time prefill, including v5/v6 at T=64, 128, 300, 1024, and 3072",
    )
    args = parser.parse_args(argv)

    if not args.execute:
        print(
            json.dumps(
                dry_run_plan(args.kernels, args.gdn_cuda_kernels, bench=args.bench),
                indent=2,
            )
        )
        return 0

    import torch

    torch.cuda.set_device(args.device)
    device = f"cuda:{args.device}"
    driver = GdnChunkCudaDriver()
    chunk_mods, chunk_fns = driver.load_pack(args.kernels)
    gdn_mods, gdn_fns = driver.load_pack(args.gdn_cuda_kernels)
    try:
        for name, entry in chunk_fns.items():
            local_bytes = driver.local_size_bytes(entry)
            if local_bytes != 0:
                raise AssertionError(
                    f"{name}: non-zero CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES={local_bytes}"
                )
        check_parity(driver, chunk_fns, gdn_fns, device)
        check_conv_prepare_parity(driver, chunk_fns, device)
        v6_entries = set(V6_KERNELS[1]) & chunk_fns.keys()
        if v6_entries and v6_entries != set(V6_KERNELS[1]):
            raise AssertionError("partial v6 pipeline in gdn_chunk_cuda manifest")
        if v6_entries:
            check_v6_pipeline(driver, chunk_fns, device)
        else:
            print("v6 pipeline unavailable in this legacy pack")
        if args.bench:
            run_benchmark(
                driver,
                chunk_fns,
                gdn_fns,
                device,
                warmup=args.warmup,
                iters=args.iters,
            )
            if v6_entries:
                benchmark_v6_pipeline(
                    driver, chunk_fns, device, warmup=args.warmup, iters=args.iters
                )
            run_conv_prepare_benchmark(
                driver,
                chunk_fns,
                device,
                warmup=args.warmup,
                iters=args.iters,
            )
    finally:
        driver.unload(chunk_mods)
        driver.unload(gdn_mods)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
