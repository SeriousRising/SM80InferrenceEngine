"""Isolated bit-exactness and timing harness for kernels/topk_cuda/lm_topk_splitv.cu.

Default behavior is a dry run. Pass --execute in an approved SM80 GPU window
to compile, verify bit-exact parity against PyTorch/integer reference across
ties, -0.0, NaNs, pruned 65536 vocab, and full 248320 vocab, and time each shape.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import _cuda_pack as pack
from tools._cuda_test_common import Driver, time_batched_us, verify_ptxas
from tools.topk_cuda import (
    TOPK_CANDIDATES,
    TOPK_FAST_CANDIDATES,
    TOPK_MAX_SPLITS,
    build_topk_cuda,
)

DEFAULT_CASES = [
    {"name": "draft_m1_v65536", "m": 1, "v": 65536, "mapped": 1, "special": "normal"},
    {"name": "draft_m1_v65664", "m": 1, "v": 65664, "mapped": 1, "special": "normal"},
    {"name": "draft_m8_v65664", "m": 8, "v": 65664, "mapped": 1, "special": "normal"},
    {"name": "target_m5_v248320", "m": 5, "v": 248320, "mapped": 0, "special": "normal"},
    {"name": "target_m40_v248320", "m": 40, "v": 248320, "mapped": 0, "special": "normal"},
    {"name": "ties_and_neg_zero", "m": 4, "v": 65664, "mapped": 1, "special": "ties"},
    {"name": "nan_row", "m": 3, "v": 65664, "mapped": 1, "special": "nan"},
]

TOPK20_CASES = [
    {"name": "topk20_draft_m1_v65664", "m": 1, "v": 65664, "mapped": 1, "special": "normal"},
    {"name": "topk20_draft_m7_v65664", "m": 7, "v": 65664, "mapped": 1, "special": "normal"},
    {"name": "topk20_target_m5_v248320", "m": 5, "v": 248320, "mapped": 0, "special": "normal"},
    {"name": "topk20_target_m8_v248320", "m": 8, "v": 248320, "mapped": 0, "special": "normal"},
    {"name": "topk20_ties_and_neg_zero", "m": 4, "v": 65664, "mapped": 1, "special": "ties"},
    {"name": "topk20_nan_row", "m": 3, "v": 65664, "mapped": 1, "special": "nan"},
]

def penalized_case(name, m, *, penalty=1.5, has_step_tokens=1, special="normal"):
    return dict(
        name=name, m=m, v=248320, penalty=penalty, has_step_tokens=has_step_tokens, special=special,
    )


PENALIZED_TOPK20_CASES = [
    *(penalized_case(f"penalized_topk20_m{m}_v248320", m) for m in (1, 5, 7, 8)),
    penalized_case("penalized_topk20_m5_non_dyadic_0p7", 5, penalty=0.7),
    penalized_case("penalized_topk20_m5_no_step_tokens", 5, has_step_tokens=0),
    penalized_case("penalized_topk20_ties_and_neg_zero", 5, special="ties"),
    penalized_case("penalized_topk20_nan_row", 3, special="nan"),
]

ARGMAX_CASES = [
    {"name": "argmax_draft_m1_v65664", "m": 1, "v": 65664, "mapped": 1, "special": "normal"},
    {"name": "argmax_draft_m7_v65664", "m": 7, "v": 65664, "mapped": 1, "special": "normal"},
    {"name": "argmax_target_m7_v248320", "m": 7, "v": 248320, "mapped": 0, "special": "normal"},
    {"name": "argmax_target_m8_v248320", "m": 8, "v": 248320, "mapped": 0, "special": "normal"},
    {"name": "argmax_target_m20_s4_v248320", "m": 20, "v": 248320, "mapped": 0, "splits": 4, "special": "normal"},
    {"name": "argmax_target_m40_s4_v248320", "m": 40, "v": 248320, "mapped": 0, "splits": 4, "special": "normal"},
    {"name": "argmax_target_m64_s2_v248320", "m": 64, "v": 248320, "mapped": 0, "splits": 2, "special": "normal"},
    {"name": "argmax_ties_and_neg_zero", "m": 4, "v": 65664, "mapped": 1, "special": "ties"},
    {"name": "argmax_nan_row", "m": 3, "v": 248320, "mapped": 0, "special": "nan"},
]

PENALIZED_BATCH_TOPK20_CASES = [
    {"name": "penalized_batch_m1_s64", "m": 1, "v": 248320, "splits": 64, "special": "normal"},
    {"name": "penalized_batch_m8_s16", "m": 8, "v": 248320, "splits": 16, "special": "normal"},
    {"name": "penalized_batch_m16_s8", "m": 16, "v": 248320, "splits": 8, "special": "normal"},
    {"name": "penalized_batch_m20_s4", "m": 20, "v": 248320, "splits": 4, "special": "normal"},
    {"name": "penalized_batch_m32_s4", "m": 32, "v": 248320, "splits": 4, "special": "normal"},
    {"name": "penalized_batch_m40_s4", "m": 40, "v": 248320, "splits": 4, "special": "normal"},
    {"name": "penalized_batch_m64_s2", "m": 64, "v": 248320, "splits": 2, "special": "normal"},
    {"name": "penalized_batch_m20_ties_mixed", "m": 20, "v": 248320, "splits": 4, "special": "ties"},
    {"name": "penalized_batch_m20_nan_mixed", "m": 20, "v": 248320, "splits": 4, "special": "nan"},
    {"name": "penalized_batch_m20_ascending_stress", "m": 20, "v": 248320, "splits": 4, "special": "ascending"},
    {"name": "penalized_batch_m4_s64_tail_v248317", "m": 4, "v": 248317, "splits": 64, "special": "normal"},
]


def reference_topk_row(row, count):
    import torch

    row = torch.where(row == 0.0, torch.zeros_like(row), row)
    values, _ = torch.topk(row, count, largest=True, sorted=True)
    cutoff = float(values[-1].item())
    above = (row > cutoff).nonzero(as_tuple=False).squeeze(-1).tolist()
    tied = (row == cutoff).nonzero(as_tuple=False).squeeze(-1).tolist()
    ordered = sorted(above, key=lambda i: (-float(row[i].item()), i))
    indices = ordered + tied[:count - len(ordered)]
    return indices, [float(row[i].item()) for i in indices]


def splits_for_v(v: int) -> int:
    return 32 if v <= 131072 else 64


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args(argv)


def run_gpu(args: argparse.Namespace) -> None:
    import torch

    torch.cuda.set_device(args.device)
    torch.manual_seed(20261119)
    device = torch.device(f"cuda:{args.device}")

    driver = Driver()
    modules = []

    tmp_ctx = tempfile.TemporaryDirectory() if args.out_dir is None else None
    build_dir = Path(tmp_ctx.name) if tmp_ctx is not None else args.out_dir
    try:
        build_topk_cuda(build_dir)
        modules, functions = driver.load_modules(build_dir)

        fn_split = functions["lm_topk_split_cuda"]
        fn_merge = functions["lm_topk_merge_cuda"]
        fn_split20 = functions["lm_topk20_split_cuda"]
        fn_merge20 = functions["lm_topk20_merge_cuda"]
        fn_pen_split20 = functions["lm_topk20_penalized_split_cuda"]
        fn_pen_merge20 = functions["lm_topk20_penalized_merge_cuda"]
        fn_pen_batch_split20 = functions["lm_topk20_penalized_batch_split_cuda"]
        fn_argmax_split = functions["lm_argmax_split_cuda"]
        fn_argmax_merge = functions["lm_argmax_merge_cuda"]

        # Verify 0 B spills / stack frame via ptxas verbose compile check.
        import os
        import shutil

        nvcc = os.environ.get("NVCC") or shutil.which("nvcc")
        if nvcc is not None:
            stats = pack.run_nvcc(pack.nvcc_command(
                nvcc, ROOT / "kernels" / "topk_cuda" / "lm_topk_splitv.cu", build_dir / "check_spills.cubin",
                "-Xptxas=-v", "-cubin", sm=80,
            ))
            verify_ptxas(
                {name: stats[name] for name in functions if name in stats},
                expected_names=functions,
            )

        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        part_keys = torch.empty(80 * TOPK_MAX_SPLITS * TOPK_CANDIDATES, dtype=torch.int64, device=device)
        part_nan = torch.empty(80 * TOPK_MAX_SPLITS, dtype=torch.int32, device=device)

        def report_us(fn, key, case, m, v, splits, **extra):
            us = time_batched_us(fn, args.warmup, args.iters)
            rec = {"case": case["name"], "m": m, "v": v, "splits": splits, **extra, key: round(us, 2), "exact": True}
            print(json.dumps(rec))

        def split(entry, logits, m, v, splits):
            driver.launch_manifest(entry, (splits, m, 1), [logits, part_keys, part_nan, v], stream_ptr)

        def merge(entry, m, v, splits, outputs, id_map, mapped):
            driver.launch_manifest(
                entry, (m, 1, 1),
                [part_keys, part_nan, *outputs, id_map, splits, v, mapped], stream_ptr,
            )

        def make_logits(m_rows: int, vocab: int, special: str | None, dev) -> torch.Tensor:
            t = (torch.randn(m_rows, vocab, device=dev) * 4.0).to(torch.bfloat16)
            if special == "ties":
                t.fill_(-0.0)
                t[0, min(12345, vocab - 1)] = 0.0
                t[0, min(500, vocab - 1)] = 3.5
                t[0, min(40000, vocab - 1)] = 3.5
                if m_rows > 1:
                    t[1, :] = -1.5
            elif special == "nan":
                row = 1 if m_rows > 1 else 0
                t[row, min(33333, vocab - 1)] = float("nan")
                t[row, min(777, vocab - 1)] = float("nan")
            return t

        for case in DEFAULT_CASES:
            m, v, mapped = case["m"], case["v"], case["mapped"]
            logits = make_logits(m, v, case["special"], device)
            id_map = torch.arange(v, dtype=torch.int32, device=device) * 3 + 7
            out_logits = torch.empty(m, TOPK_CANDIDATES, dtype=torch.float32, device=device)
            out_ids = torch.empty(m, TOPK_CANDIDATES, dtype=torch.int32, device=device)
            out_argmax = torch.empty(m, dtype=torch.int32, device=device)
            splits = splits_for_v(v)

            def launch() -> None:
                split(fn_split, logits, m, v, splits)

                merge(fn_merge, m, v, splits, [out_logits, out_ids, out_argmax], id_map, mapped)

            launch()
            torch.cuda.synchronize(device)

            # Bit-exact host verification
            l_cpu = logits.float().cpu()
            ol_cpu = out_logits.cpu()
            oi_cpu = out_ids.cpu()
            oa_cpu = out_argmax.cpu()
            map_cpu = id_map.cpu()

            for r in range(m):
                row = l_cpu[r]
                nans = torch.isnan(row).nonzero(as_tuple=False)
                if nans.numel() > 0:
                    first_nan = int(nans[0].item())
                    assert torch.isnan(ol_cpu[r, 0]), f"{case['name']} row {r}: expected NaN at slot 0"
                    assert int(oi_cpu[r, 0].item()) == first_nan
                    exp_am = int(map_cpu[first_nan].item()) if mapped else first_nan
                    assert int(oa_cpu[r].item()) == exp_am
                else:
                    exp_ids, exp_vals = reference_topk_row(row, TOPK_CANDIDATES)
                    assert oi_cpu[r].tolist() == exp_ids, f"{case['name']} row {r}: ids mismatch"
                    assert ol_cpu[r].tolist() == exp_vals, f"{case['name']} row {r}: logits mismatch"
                    exp_am = int(map_cpu[exp_ids[0]].item()) if mapped else exp_ids[0]
                    assert int(oa_cpu[r].item()) == exp_am

            report_us(launch, "cuda_us", case, m, v, splits)

        # Bit-exact parity & timing for lm_topk20_{split,merge}_cuda vs lm_topk_{split,merge}_cuda (Wave D2)
        for case in TOPK20_CASES:
            m, v, mapped = case["m"], case["v"], case["mapped"]
            logits = make_logits(m, v, case["special"], device)
            id_map = torch.arange(v, dtype=torch.int32, device=device) * 3 + 7
            # Pre-fill output buffers with stale finite garbage to verify 20..64 padding clears them.
            ref_logits = torch.full((m, TOPK_CANDIDATES), 99.0, dtype=torch.float32, device=device)
            ref_ids = torch.full((m, TOPK_CANDIDATES), 99, dtype=torch.int32, device=device)
            ref_argmax = torch.full((m,), -1, dtype=torch.int32, device=device)
            fast_logits = torch.full((m, TOPK_CANDIDATES), 99.0, dtype=torch.float32, device=device)
            fast_ids = torch.full((m, TOPK_CANDIDATES), 99, dtype=torch.int32, device=device)
            fast_argmax = torch.full((m,), -1, dtype=torch.int32, device=device)
            splits = splits_for_v(v)

            def launch_ref() -> None:
                split(fn_split, logits, m, v, splits)
                merge(fn_merge, m, v, splits, [ref_logits, ref_ids, ref_argmax], id_map, mapped)

            def launch_fast20() -> None:
                split(fn_split20, logits, m, v, splits)
                merge(fn_merge20, m, v, splits, [fast_logits, fast_ids, fast_argmax], id_map, mapped)

            launch_ref()
            launch_fast20()
            torch.cuda.synchronize(device)

            rl_cpu, ri_cpu, ra_cpu = ref_logits.cpu(), ref_ids.cpu(), ref_argmax.cpu()
            fl_cpu, fi_cpu, fa_cpu = fast_logits.cpu(), fast_ids.cpu(), fast_argmax.cpu()
            assert torch.equal(fa_cpu, ra_cpu), f"{case['name']}: argmax mismatch"
            for r in range(m):
                if torch.isnan(rl_cpu[r, 0]):
                    assert torch.isnan(fl_cpu[r, 0]), f"{case['name']} row {r}: expected NaN at slot 0"
                    assert int(fi_cpu[r, 0].item()) == int(ri_cpu[r, 0].item())
                else:
                    assert torch.equal(
                        fl_cpu[r, :TOPK_FAST_CANDIDATES], rl_cpu[r, :TOPK_FAST_CANDIDATES]
                    ), f"{case['name']} row {r}: top20 logits mismatch vs top64"
                    assert torch.equal(
                        fi_cpu[r, :TOPK_FAST_CANDIDATES], ri_cpu[r, :TOPK_FAST_CANDIDATES]
                    ), f"{case['name']} row {r}: top20 ids mismatch vs top64"
                # Verify tail slots 20..64 are overwritten with (-inf, 0).
                assert torch.all(torch.isneginf(fl_cpu[r, TOPK_FAST_CANDIDATES:])), (
                    f"{case['name']} row {r}: expected -inf in tail slots 20..64"
                )
                assert torch.all(fi_cpu[r, TOPK_FAST_CANDIDATES:] == 0), (
                    f"{case['name']} row {r}: expected 0 in tail id slots 20..64"
                )

            report_us(launch_fast20, "topk20_us", case, m, v, splits)

        # Parity & timing verification for Wave D10b Split-V lm_argmax_{split,merge}_cuda
        for case in ARGMAX_CASES:
            m, v, mapped = case["m"], case["v"], case["mapped"]
            ref_splits = splits_for_v(v)
            splits = int(case.get("splits", ref_splits))
            logits = make_logits(m, v, case["special"], device)
            id_map = (torch.arange(v, dtype=torch.int32, device=device) * 3 + 7) % 248320
            ref_logits = torch.empty((m, TOPK_CANDIDATES), dtype=torch.float32, device=device)
            ref_ids = torch.empty((m, TOPK_CANDIDATES), dtype=torch.int32, device=device)
            ref_argmax = torch.empty((m,), dtype=torch.int32, device=device)
            fast_argmax = torch.empty((m,), dtype=torch.int32, device=device)


            split(fn_split, logits, m, v, ref_splits)
            merge(fn_merge, m, v, ref_splits, [ref_logits, ref_ids, ref_argmax], id_map, mapped)

            def launch_argmax():
                split(fn_argmax_split, logits, m, v, splits)
                merge(fn_argmax_merge, m, v, splits, [fast_argmax], id_map, mapped)

            launch_argmax()
            torch.cuda.synchronize(device)
            assert torch.equal(fast_argmax.cpu(), ref_argmax.cpu()), f"{case['name']}: lm_argmax mismatch"

            report_us(launch_argmax, "argmax_us", case, m, v, splits)

        # Bit-exact parity & timing for Wave D12 lm_topk20_penalized_{split,merge}_cuda
        def check_penalized_row(label, kind, pen_row, logits_row, ids_row, argmax):
            """Check one merged top-20 row against the reference for `pen_row`, its logits after the penalty."""
            nans = torch.isnan(pen_row).nonzero(as_tuple=False)
            if nans.numel() > 0:
                first_nan = int(nans[0].item())
                assert torch.isnan(logits_row[0]), f"{label}: expected NaN"
                assert int(ids_row[0].item()) == first_nan
                assert int(argmax.item()) == first_nan
                return
            exp_ids, exp_vals = reference_topk_row(pen_row, TOPK_FAST_CANDIDATES)
            assert ids_row[:TOPK_FAST_CANDIDATES].tolist() == exp_ids, f"{label}: {kind} top20 ids mismatch"
            assert logits_row[:TOPK_FAST_CANDIDATES].tolist() == exp_vals, (
                f"{label}: {kind} top20 logits mismatch"
            )
            assert int(argmax.item()) == exp_ids[0], f"{label}: {kind} argmax mismatch"

        for case in PENALIZED_TOPK20_CASES:
            m = case["m"]
            v = case["v"]
            penalty = float(case["penalty"])
            has_step_tokens = int(case["has_step_tokens"])
            splits = splits_for_v(v)
            logits = make_logits(m, v, case["special"], device)

            # Build realistic base presence bitmask (~512 committed reply tokens) +
            # per-row step_tokens[0..8] including a -1 prompt slot on row 0 for m >= 5.
            mask_words = (v + 31) // 32
            mask_cpu = torch.zeros((mask_words,), dtype=torch.int64)
            base_present = set(range(17, v, 487))
            if case["special"] == "ties":
                # Force exact post-penalty ties across penalized and unpenalized tokens:
                # token 500 has 3.5 -> penalized by 1.5 -> 2.0; token 600 has 2.0 unpenalized.
                logits[0, 600] = 2.0
                logits[0, 40000] = 3.5
                base_present.add(500)
                base_present.add(40000)
                base_present.discard(600)
                # Force -0.0 present token -> -1.5 vs unpenalized -1.5 tie.
                logits[1, 1000] = -0.0
                logits[1, 2000] = -1.5
                base_present.add(1000)
                base_present.discard(2000)
            for tok in base_present:
                mask_cpu[tok >> 5] |= 1 << (tok & 31)
            mask_u32_dev = mask_cpu.to(torch.uint32).to(device)

            # Choose step tokens that are top logits on rows 0..m-1 so progressive
            # step_tokens[0..=r] visibility directly flips winners between adjacent rows.
            step_tokens_list = [-1] * 8
            row0_top = torch.topk(logits[0].float(), 12).indices.cpu().tolist()
            for k in range(m):
                if m >= 5 and k == 0 and case["special"] == "normal":
                    # Exercise prompt-token sentinel (-1) on row 0.
                    step_tokens_list[k] = -1
                else:
                    tok = row0_top[k % len(row0_top)]
                    step_tokens_list[k] = int(tok)
            step_tokens_dev = torch.tensor(step_tokens_list, dtype=torch.int32, device=device)
            penalty_dev = torch.tensor([penalty], dtype=torch.float32, device=device)

            out_logits = torch.full((m, TOPK_CANDIDATES), 99.0, dtype=torch.float32, device=device)
            out_ids = torch.full((m, TOPK_CANDIDATES), 99, dtype=torch.int32, device=device)
            out_argmax = torch.full((m,), -1, dtype=torch.int32, device=device)

            def launch_penalized() -> None:
                driver.launch_manifest(
                    fn_pen_split20, (splits, m, 1),
                    [
                        logits, part_keys, part_nan, mask_u32_dev, step_tokens_dev, penalty_dev,
                        has_step_tokens, v,
                    ],
                    stream_ptr,
                )
                merge(fn_pen_merge20, m, v, splits, [out_logits, out_ids, out_argmax], out_argmax, 0)

            launch_penalized()
            torch.cuda.synchronize(device)

            l_cpu = logits.float().cpu()
            ol_cpu = out_logits.cpu()
            oi_cpu = out_ids.cpu()
            oa_cpu = out_argmax.cpu()
            base_mask_bool = torch.zeros((v,), dtype=torch.bool)
            for tok in base_present:
                base_mask_bool[tok] = True
            penalty_f32 = torch.tensor(penalty, dtype=torch.float32)

            for r in range(m):
                raw_row = l_cpu[r]
                row_present = base_mask_bool.clone()
                if has_step_tokens:
                    for k in range(r + 1):
                        st = step_tokens_list[k]
                        if 0 <= st < v:
                            row_present[st] = True
                pen_row = torch.where(row_present, raw_row - penalty_f32, raw_row)
                check_penalized_row(
                    f"{case['name']} row {r}", "penalized", pen_row, ol_cpu[r], oi_cpu[r], oa_cpu[r]
                )
                assert torch.all(torch.isneginf(ol_cpu[r, TOPK_FAST_CANDIDATES:])), (
                    f"{case['name']} row {r}: expected -inf in tail slots 20..64"
                )
                assert torch.all(oi_cpu[r, TOPK_FAST_CANDIDATES:] == 0), (
                    f"{case['name']} row {r}: expected 0 in tail id slots 20..64"
                )

            report_us(launch_penalized, "penalized_topk20_us", case, m, v, splits, penalty=penalty)

        # Bit-exact parity & timing for Wave P4b lm_topk20_penalized_batch_split_cuda
        max_slots = 16
        for case in PENALIZED_BATCH_TOPK20_CASES:
            m = case["m"]
            v = case["v"]
            splits = int(case["splits"])
            if case["special"] == "ascending":
                # Adversarial strictly ascending BF16 values to stress overflow-free flushing.
                base_row = torch.linspace(-12.0, 12.0, v, dtype=torch.float32, device=device).to(torch.bfloat16)
                logits = base_row.unsqueeze(0).repeat(m, 1).contiguous()
            else:
                logits = make_logits(m, v, case["special"], device)

            vocab_words = (v + 31) // 32
            masks_cpu = torch.zeros((max_slots, vocab_words), dtype=torch.int64)
            slot_present_sets = []
            for s in range(max_slots):
                pset = set(range(13 + s * 7, v, 491 + s * 3))
                if case["special"] == "ties" and s == 0:
                    logits[0, 600] = 2.0
                    logits[0, 40000] = 3.5
                    pset.add(500)
                    pset.add(40000)
                    pset.discard(600)
                for tok in pset:
                    masks_cpu[s, tok >> 5] |= 1 << (tok & 31)
                slot_present_sets.append(pset)
            masks_dev = masks_cpu.to(torch.uint32).to(device)

            # Mix slots: some with penalty 1.5, some 0.7, some 0.0, some greedy (slot=-1).
            row_to_slot = []
            row_to_offset = []
            row_penalty = []
            step_tokens_table = [[-1] * 8 for _ in range(max_slots)]
            rows_per_req = 5 if m >= 5 else m
            for r in range(m):
                req_idx = r // rows_per_req
                local_off = r % rows_per_req
                slot = req_idx % max_slots
                if req_idx % 4 == 0:
                    pen = 1.5
                elif req_idx % 4 == 1:
                    pen = 0.0
                elif req_idx % 4 == 2:
                    pen = 0.7
                else:
                    slot = -1
                    pen = 0.0
                row_to_slot.append(slot)
                row_to_offset.append(local_off)
                row_penalty.append(pen)
                if slot >= 0 and local_off < 8:
                    top_tok = int(torch.topk(logits[r].float(), 8).indices[local_off % 8].item())
                    step_tokens_table[slot][local_off] = -1 if (local_off == 0 and req_idx == 0) else top_tok

            r2s_dev = torch.tensor(row_to_slot, dtype=torch.int32, device=device)
            r2o_dev = torch.tensor(row_to_offset, dtype=torch.int32, device=device)
            st_dev = torch.tensor(step_tokens_table, dtype=torch.int32, device=device)
            pen_dev = torch.tensor(row_penalty, dtype=torch.float32, device=device)
            out_logits = torch.full((m, TOPK_CANDIDATES), 99.0, dtype=torch.float32, device=device)
            out_ids = torch.full((m, TOPK_CANDIDATES), 99, dtype=torch.int32, device=device)
            out_argmax = torch.full((m,), -1, dtype=torch.int32, device=device)

            def launch_penalized_batch() -> None:
                driver.launch_manifest(
                    fn_pen_batch_split20, (splits, m, 1),
                    [
                        logits, part_keys, part_nan, masks_dev, r2s_dev, r2o_dev, st_dev, pen_dev,
                        vocab_words, 1, v,
                    ],
                    stream_ptr,
                )
                merge(fn_pen_merge20, m, v, splits, [out_logits, out_ids, out_argmax], out_argmax, 0)

            launch_penalized_batch()
            torch.cuda.synchronize(device)

            l_cpu = logits.float().cpu()
            ol_cpu = out_logits.cpu()
            oi_cpu = out_ids.cpu()
            oa_cpu = out_argmax.cpu()
            slot_bool_masks = {}
            for s in set(x for x in row_to_slot if x >= 0):
                bm = torch.zeros((v,), dtype=torch.bool)
                for tok in slot_present_sets[s]:
                    bm[tok] = True
                slot_bool_masks[s] = bm

            for r in range(m):
                raw_row = l_cpu[r]
                slot = row_to_slot[r]
                pen = row_penalty[r]
                if slot >= 0 and pen != 0.0:
                    row_present = slot_bool_masks[slot].clone()
                    for k in range(row_to_offset[r] + 1):
                        st = step_tokens_table[slot][k]
                        if 0 <= st < v:
                            row_present[st] = True
                    pen_f32 = torch.tensor(pen, dtype=torch.float32)
                    pen_row = torch.where(row_present, raw_row - pen_f32, raw_row)
                else:
                    pen_row = raw_row
                check_penalized_row(
                    f"{case['name']} row {r}", "batch penalized", pen_row, ol_cpu[r], oi_cpu[r], oa_cpu[r]
                )
                assert torch.all(torch.isneginf(ol_cpu[r, TOPK_FAST_CANDIDATES:]))
                assert torch.all(oi_cpu[r, TOPK_FAST_CANDIDATES:] == 0)

            report_us(launch_penalized_batch, "penalized_batch_topk20_us", case, m, v, splits)

    finally:
        driver.unload(modules)
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.execute:
        print(
            json.dumps(
                {
                    "mode": "dry-run",
                    "cases": DEFAULT_CASES,
                    "topk20_cases": TOPK20_CASES,
                    "penalized_topk20_cases": PENALIZED_TOPK20_CASES,
                    "penalized_batch_topk20_cases": PENALIZED_BATCH_TOPK20_CASES,
                    "argmax_cases": ARGMAX_CASES,
                },
                indent=2,
            )
        )
        return 0
    run_gpu(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
