#!/usr/bin/env python3
"""Parity and microbenchmark harness for Wave Q8b `gdn_chunk_cuda` (Chunk-64 WY BF16).

Default behavior is a dry run that touches no GPUs, writes no files, and prints
the planned parity matrix and benchmark shapes as JSON.

Pass `--execute --kernels <gdn_chunk_cuda_dir> --gdn-cuda-kernels <gdn_cuda_dir>`
on an SM80 GPU host to compare `gdn_chunk64_wy_prep_cuda + gdn_chunk64_state_scan_cuda`
against `gdn_prefill_warp` on identical prepared inputs across sequence lengths,
multi-sequence uneven `cu_seqlens`, `h0 == ht` aliasing, non-zero `h0`, and
extreme decay/beta regimes. Pass `--bench` with `--execute` for batched CUDA-event
timing at `T=1024` and `T=2048` (per-layer ms and 20-layer projected ms).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.gdn_chunk_cuda import (
    CUBIN_NAME,
    GDN_CHUNK,
    GDN_H,
    GDN_HV,
    GDN_INDICES_SEQ_STRIDE,
    GDN_K,
    GDN_V,
    GDN_V_TILES,
    GdnChunkCudaDriver,
    KERNEL_CONFIGS,
    SOURCE_FILE,
    STATE_SCAN_KERNEL,
    WY_PREP_KERNEL,
)

Q_SCALE = 1.0 / math.sqrt(GDN_K)
MAX_ABS_O_TOL = 1.5e-2
MAX_ABS_HT_TOL = 1.5e-2
MIN_COS_SIM_O = 0.9995
MIN_COS_SIM_HT = 0.9998
MIN_COS_SIM = MIN_COS_SIM_HT
NUM_GDN_LAYERS_RANK0 = 20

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

BENCH_LENGTHS = (1024, 2048)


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
        "bench_enabled": bench,
        "bench_lengths": list(BENCH_LENGTHS),
        "tolerances": {
            "max_abs_o": MAX_ABS_O_TOL,
            "max_abs_ht": MAX_ABS_HT_TOL,
            "min_cos_sim_o": MIN_COS_SIM_O,
            "min_cos_sim_ht": MIN_COS_SIM_HT,
            "min_cos_sim": MIN_COS_SIM,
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
        print(
            f"  T={t:4d}: warp={warp_ms:.3f} ms (x20L={warp_ms * NUM_GDN_LAYERS_RANK0:6.2f} ms)  "
            f"chunk64={total_chunk_ms:.3f} ms [wy={wy_ms:.3f} + scan={scan_ms:.3f}] "
            f"(x20L={total_chunk_ms * NUM_GDN_LAYERS_RANK0:5.2f} ms)  speedup={speedup:5.2f}x"
        )
        rows.append(
            {
                "T": t,
                "warp_ms": warp_ms,
                "warp_20l_ms": warp_ms * NUM_GDN_LAYERS_RANK0,
                "wy_prep_ms": wy_ms,
                "state_scan_ms": scan_ms,
                "chunk64_ms": total_chunk_ms,
                "chunk64_20l_ms": total_chunk_ms * NUM_GDN_LAYERS_RANK0,
                "speedup": speedup,
            }
        )
    return rows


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
        help="with --execute, also run batched CUDA-event benchmarks at T=1024 and T=2048",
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
        check_parity(driver, chunk_fns, gdn_fns, device)
        if args.bench:
            run_benchmark(
                driver,
                chunk_fns,
                gdn_fns,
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
