import hashlib
import json
import os
import random
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools import build_kernels, qsa_cuda

ROOT = Path(__file__).resolve().parents[1]

SAMPLE_PTXAS_CLEAN = """\
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'qsa_select_hist_cuda' for 'sm_80'
ptxas info    : Function properties for qsa_select_hist_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 44 registers, 47296 bytes smem, 376 bytes cmem[0]
ptxas info    : Compiling entry function 'qsa_select_split_hist_cuda' for 'sm_80'
ptxas info    : Function properties for qsa_select_split_hist_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, 16384 bytes smem, 376 bytes cmem[0]
ptxas info    : Compiling entry function 'qsa_select_split_thresh_cuda' for 'sm_80'
ptxas info    : Function properties for qsa_select_split_thresh_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 30 registers, 16520 bytes smem, 368 bytes cmem[0]
ptxas info    : Compiling entry function 'qsa_select_split_compact_cuda' for 'sm_80'
ptxas info    : Function properties for qsa_select_split_compact_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 36 registers, 30856 bytes smem, 392 bytes cmem[0]
ptxas info    : Compiling entry function 'qsa_select_split_finalize_cuda' for 'sm_80'
ptxas info    : Function properties for qsa_select_split_finalize_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 46 registers, 38028 bytes smem, 400 bytes cmem[0]
ptxas info    : Compiling entry function 'qsa_qk_norm_rope_cache_tree_cuda' for 'sm_80'
ptxas info    : Function properties for qsa_qk_norm_rope_cache_tree_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 38 registers, 2048 bytes smem, 400 bytes cmem[0]
ptxas info    : Compiling entry function 'qsa_index_prep_tree_cuda' for 'sm_80'
ptxas info    : Function properties for qsa_index_prep_tree_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 36 registers, 1024 bytes smem, 400 bytes cmem[0]
ptxas info    : Compiling entry function 'qsa_tree_block_scores_cuda' for 'sm_80'
ptxas info    : Function properties for qsa_tree_block_scores_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, 512 bytes smem, 392 bytes cmem[0]
ptxas info    : Compiling entry function 'qsa_tree_remap_selection_cuda' for 'sm_80'
ptxas info    : Function properties for qsa_tree_remap_selection_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 24 registers, 0 bytes smem, 368 bytes cmem[0]
ptxas info    : Compiling entry function 'qsa_tree_commit_compact_cuda' for 'sm_80'
ptxas info    : Function properties for qsa_tree_commit_compact_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 30 registers, 0 bytes smem, 416 bytes cmem[0]
ptxas info    : Compiling entry function 'qsa_tree_short_selection_cuda' for 'sm_80'
ptxas info    : Function properties for qsa_tree_short_selection_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 24 registers, 0 bytes smem, 368 bytes cmem[0]
"""


SAMPLE_PTXAS_CLEAN += """ptxas info : Compiling entry function 'qsa_prep_fused_cuda' for 'sm_80'
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info : Used 48 registers
"""


def _ordered_key(score: float) -> int:
    if score == 0.0:
        score = 0.0
    bits = struct.unpack("<I", struct.pack("<f", score))[0]
    mask = 0xFFFFFFFF if (bits & 0x80000000) else 0x80000000
    return (bits ^ mask) & 0xFFFFFFFF


def _reference_select(row_scores: list[float], position: int) -> list[int]:
    """Exact bit-for-bit reference for QSA top-512 block selection."""
    ratio = qsa_cuda.RATIO
    topk = qsa_cuda.BLOCK_TOPK
    width = qsa_cuda.SEL_STRIDE - 1
    visible = (position + 1) // ratio
    out = [-1] * qsa_cuda.SEL_STRIDE
    if visible <= topk:
        count = position + 1
        for col in range(min(count, width)):
            out[col] = col
        out[width] = count
        return out

    pairs = [(_ordered_key(row_scores[i]), -i, i) for i in range(visible)]
    pairs.sort(reverse=True)
    winners = sorted(p[2] for p in pairs[:topk])
    for idx, blk in enumerate(winners):
        tok = blk * ratio
        out[idx * 4 + 0] = tok
        out[idx * 4 + 1] = tok + 1
        out[idx * 4 + 2] = tok + 2
        out[idx * 4 + 3] = tok + 3
    tail_start = visible * ratio
    count = topk * ratio + (position + 1) - tail_start
    for t in range(ratio):
        col = topk * ratio + t
        if col < width:
            out[col] = (tail_start + t) if col < count else -1
    out[width] = count
    return out


def _bitonic_sort_u32(arr: list[int], n: int) -> None:
    """Exact CPU simulation of `bitonic_sort_u32` from `qsa_select_hist.cu`."""
    half_n = n >> 1
    k = 2
    while k <= n:
        j = k >> 1
        while j > 0:
            for p in range(half_n):
                low = p & (j - 1)
                i = ((p - low) << 1) | low
                ixj = i | j
                ascending = (i & k) == 0
                a = arr[i]
                b = arr[ixj]
                if (a > b) if ascending else (a < b):
                    arr[i] = b
                    arr[ixj] = a
            j >>= 1
        k <<= 1


def _find_descending_bin(hist: list[int], target: int) -> tuple[int, int]:
    acc = 0
    for b in range(len(hist) - 1, -1, -1):
        c = hist[b]
        if acc + c >= target:
            return b, acc
        acc += c
    raise AssertionError("target exceeded histogram sum")


def _simulate_split_selector(
    scores_rows: list[list[float]],
    positions: list[int],
    splits: int,
    global_hist: list[list[int]],
    rng: random.Random,
) -> list[list[int]]:
    """Exact CPU simulation of the 4-kernel split-block selector, including
    adversarial random split arrival ordering in Kernel 3 and self-zeroing of
    `global_hist` in Kernel 2."""
    m = len(positions)
    ratio = qsa_cuda.RATIO
    topk = qsa_cuda.BLOCK_TOPK
    width = qsa_cuda.SEL_STRIDE - 1
    cand_cap = qsa_cuda.CAND_CAP
    meta = [[0, 0, 0, 0] for _ in range(m)]
    cand_keys = [[0] * cand_cap for _ in range(m)]
    cand_idx = [[0] * cand_cap for _ in range(m)]

    def chunk_bounds(visible: int, split: int) -> tuple[int, int]:
        chunk = (((visible + splits - 1) // splits) + 3) & ~3
        start = split * chunk
        end = min(visible, start + chunk)
        return start, end

    # Kernel 1: qsa_select_split_hist_cuda
    for row in range(m):
        vis = (positions[row] + 1) // ratio
        if vis <= topk:
            continue
        for s in range(splits):
            start, end = chunk_bounds(vis, s)
            if start >= end:
                continue
            local_hist = [0] * qsa_cuda.HIST12_BINS
            for idx in range(start, end):
                local_hist[_ordered_key(scores_rows[row][idx]) >> 20] += 1
            for b, c in enumerate(local_hist):
                if c:
                    global_hist[row][b] += c

    # Kernel 2: qsa_select_split_thresh_cuda (reads AND self-zeroes global_hist)
    for row in range(m):
        vis = (positions[row] + 1) // ratio
        if vis <= topk:
            meta[row] = [0, 0, 0, 0]
            continue
        hist = list(global_hist[row])
        for b in range(qsa_cuda.HIST12_BINS):
            if global_hist[row][b] != 0:
                global_hist[row][b] = 0
        b1, greater_b1 = _find_descending_bin(hist, topk)
        cand_total = greater_b1 + hist[b1]
        meta[row] = [b1, greater_b1, cand_total, 0]

    # Kernel 3: qsa_select_split_compact_cuda (shuffle split arrival order!)
    for row in range(m):
        vis = (positions[row] + 1) // ratio
        b1, _greater_b1, cand_total, _written = meta[row]
        if vis <= topk or cand_total > cand_cap:
            continue
        split_order = list(range(splits))
        rng.shuffle(split_order)
        for s in split_order:
            start, end = chunk_bounds(vis, s)
            if start >= end:
                continue
            lkeys = []
            lidx = []
            for idx in range(start, end):
                k = _ordered_key(scores_rows[row][idx])
                if (k >> 20) >= b1:
                    lkeys.append(k)
                    lidx.append(idx)
            if not lkeys:
                continue
            gbase = meta[row][3]
            meta[row][3] += len(lkeys)
            assert meta[row][3] <= cand_cap
            for i, (k, ix) in enumerate(zip(lkeys, lidx, strict=True)):
                cand_keys[row][gbase + i] = k
                cand_idx[row][gbase + i] = ix

    # Kernel 4: qsa_select_split_finalize_cuda
    outputs: list[list[int]] = []
    for row in range(m):
        pos = positions[row]
        vis = (pos + 1) // ratio
        out = [-1] * qsa_cuda.SEL_STRIDE
        if vis <= topk:
            count = pos + 1
            for col in range(min(count, width)):
                out[col] = col
            out[width] = count
            outputs.append(out)
            continue

        b1, greater_b1, cand_total, written = meta[row]
        if cand_total <= cand_cap:
            assert written == cand_total
            ckeys = cand_keys[row][:written] + [0] * (4096 - written)
            cidx = cand_idx[row][:written]

            h2 = [0] * 1024
            for i in range(written):
                if (ckeys[i] >> 20) == b1:
                    h2[(ckeys[i] >> 10) & 0x3FF] += 1
            b2, g2 = _find_descending_bin(h2, topk - greater_b1)
            greater_12 = greater_b1 + g2

            h3 = [0] * 1024
            prefix22 = (b1 << 10) | b2
            for i in range(written):
                if (ckeys[i] >> 10) == prefix22:
                    h3[ckeys[i] & 0x3FF] += 1
            b3, g3 = _find_descending_bin(h3, topk - greater_12)
            greater_all = greater_12 + g3
            threshold = (b1 << 20) | (b2 << 10) | b3
            ties_needed = topk - greater_all

            # Step 1: compact strictly greater
            win_idx = [cidx[i] for i in range(written) if ckeys[i] > threshold]
            assert len(win_idx) == greater_all

            # Step 2: compact exact ties into ckeys, pad to pow2, bitonic sort
            if ties_needed > 0:
                tie_cnt = 0
                for base in range(0, written, 512):
                    chunk_end = min(written, base + 512)
                    eq_items = [cidx[i] for i in range(base, chunk_end) if ckeys[i] == threshold]
                    for off, val in enumerate(eq_items):
                        assert tie_cnt + off < chunk_end
                        ckeys[tie_cnt + off] = val
                    tie_cnt += len(eq_items)
                if tie_cnt > 1:
                    pow2 = 1
                    while pow2 < tie_cnt:
                        pow2 <<= 1
                    for i in range(tie_cnt, pow2):
                        ckeys[i] = 0x7FFFFFFF
                    _bitonic_sort_u32(ckeys, pow2)
                win_idx.extend(ckeys[:ties_needed])

            assert len(win_idx) == topk
            # Step 3: bitonic sort all 512 winning block indices
            _bitonic_sort_u32(win_idx, topk)

            # Step 4: emit 2048 tokens
            for i, blk in enumerate(win_idx):
                tok = blk * ratio
                out[i * 4 + 0] = tok
                out[i * 4 + 1] = tok + 1
                out[i * 4 + 2] = tok + 2
                out[i * 4 + 3] = tok + 3
        else:
            # Massive-tie fallback
            h2 = [0] * 1024
            for i in range(vis):
                k = _ordered_key(scores_rows[row][i])
                if (k >> 20) == b1:
                    h2[(k >> 10) & 0x3FF] += 1
            b2, g2 = _find_descending_bin(h2, topk - greater_b1)
            greater_12 = greater_b1 + g2

            h3 = [0] * 1024
            prefix22 = (b1 << 10) | b2
            for i in range(vis):
                k = _ordered_key(scores_rows[row][i])
                if (k >> 10) == prefix22:
                    h3[k & 0x3FF] += 1
            b3, g3 = _find_descending_bin(h3, topk - greater_12)
            greater_all = greater_12 + g3
            threshold = (b1 << 20) | (b2 << 10) | b3
            ties_needed = topk - greater_all

            emitted = 0
            ties_seen = 0
            for i in range(vis):
                k = _ordered_key(scores_rows[row][i])
                take = False
                if k > threshold:
                    take = True
                elif k == threshold:
                    if ties_seen < ties_needed:
                        take = True
                    ties_seen += 1
                if take:
                    tok = i * ratio
                    out[emitted * 4 + 0] = tok
                    out[emitted * 4 + 1] = tok + 1
                    out[emitted * 4 + 2] = tok + 2
                    out[emitted * 4 + 3] = tok + 3
                    emitted += 1
                    if emitted == topk:
                        break

        tail_start = vis * ratio
        count = topk * ratio + (pos + 1) - tail_start
        for t in range(ratio):
            col = topk * ratio + t
            if col < width:
                out[col] = (tail_start + t) if col < count else -1
        out[width] = count
        outputs.append(out)
    return outputs


class QsaCudaPackTest(unittest.TestCase):
    def test_build_qsa_cuda_manifest_schema_and_ptxas(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_nvcc = tmp_path / "fake_nvcc.sh"
            fake_nvcc.write_text(
                "#!/bin/sh\n"
                "out=''\n"
                "while [ $# -gt 0 ]; do\n"
                "  if [ \"$1\" = '-o' ]; then out=\"$2\"; shift 2; continue; fi\n"
                "  shift\n"
                "done\n"
                "printf 'FAKE_SM80_CUBIN_QSA_CUDA' > \"$out\"\n"
                "cat >&2 <<'EOF'\n"
                + SAMPLE_PTXAS_CLEAN
                + "EOF\n",
                encoding="utf-8",
            )
            fake_nvcc.chmod(fake_nvcc.stat().st_mode | stat.S_IEXEC)

            out_dir = tmp_path / "qsa_cuda"
            manifest = qsa_cuda.build_qsa_cuda(out_dir, nvcc=str(fake_nvcc))
            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            expected_sha = hashlib.sha256((out_dir / qsa_cuda.CUBIN_NAME).read_bytes()).hexdigest()
            expected_tree_sha = hashlib.sha256(
                (out_dir / qsa_cuda.TREE_CUBIN_NAME).read_bytes()
            ).hexdigest()
            self.assertEqual(
                [k["name"] for k in manifest["kernels"]],
                [
                    "qsa_select_hist_cuda",
                    "qsa_select_split_hist_cuda",
                    "qsa_select_split_thresh_cuda",
                    "qsa_select_split_compact_cuda",
                    "qsa_select_split_finalize_cuda",
                    "qsa_qk_norm_rope_cache_tree_cuda",
                    "qsa_index_prep_tree_cuda",
                    "qsa_tree_block_scores_cuda",
                    "qsa_tree_remap_selection_cuda",
                    "qsa_tree_commit_compact_cuda",
                    "qsa_tree_short_selection_cuda",
                    "qsa_prep_fused_cuda",
                ],
            )
            for k in manifest["kernels"][:5]:
                self.assertEqual(k["sha256"], expected_sha)
                self.assertEqual(k["cubin"], qsa_cuda.CUBIN_NAME)
                self.assertEqual(k["num_warps"], 16)
                self.assertEqual(k["shared_memory_bytes"], 0)
                self.assertEqual(k["ptxas"]["stack_frame_bytes"], 0)
                self.assertEqual(k["ptxas"]["spill_stores_bytes"], 0)
                self.assertEqual(k["ptxas"]["spill_loads_bytes"], 0)
            for k in manifest["kernels"][5:-1]:
                self.assertEqual(k["sha256"], expected_tree_sha)
                self.assertEqual(k["cubin"], qsa_cuda.TREE_CUBIN_NAME)
                self.assertEqual(k["shared_memory_bytes"], 0)

            prep = manifest["kernels"][-1]
            self.assertEqual(prep["cubin"], qsa_cuda.PREP_CUBIN)
            self.assertEqual(prep["grid"], "(M, 33, 1)")
            self.assertEqual(prep["num_warps"], 1)
            self.assertEqual([(a["name"], a["type"]) for a in prep["arguments"]], list(qsa_cuda.PREP_ARGUMENTS))
            out_dir2 = tmp_path / "via_build_kernels"
            env = {**os.environ, "NVCC": str(fake_nvcc)}
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "build_kernels.py"),
                    "--set",
                    "qsa_cuda",
                    "--out",
                    str(out_dir2),
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("wrote 12 kernels", proc.stdout)
            saved = json.loads((out_dir2 / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, manifest)

    def test_test_qsa_cuda_default_dry_run_lists_split_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "test_qsa_cuda.py")],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["mode"], "dry-run")
            self.assertGreaterEqual(len(payload["cases"]), 9)
            self.assertEqual(qsa_cuda.MAX_SPLIT_ROWS, 40)
            self.assertIn(40, [c["m"] for c in payload["split_cases"]])
            self.assertEqual({mode for mode, _ in payload["prep_lengths"]}, {0, 1, 2, 3})
            self.assertEqual(payload["prep_contexts"], [120000, 170000, 262144])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_qsa_cuda_source_invariants(self):
        src = qsa_cuda.SOURCE_FILE.read_text(encoding="utf-8")
        for sym in (
            "qsa_select_hist_cuda",
            "qsa_select_split_hist_cuda",
            "qsa_select_split_thresh_cuda",
            "qsa_select_split_compact_cuda",
            "qsa_select_split_finalize_cuda",
        ):
            self.assertIn(f"void {sym}(", src)
        self.assertIn("bitonic_sort_u32", src)
        self.assertIn("block_u32_scan", src)
        self.assertIn("split_chunk_bounds", src)
        self.assertIn("row_ghist[i] = 0u;", src)
        compact_body = src.split("void qsa_select_split_compact_cuda(")[1].split(
            "void qsa_select_split_finalize_cuda("
        )[0]
        self.assertIn("reinterpret_cast<const float4*>(chunk_scores)", compact_body)
        self.assertIn("block_u32_scan(", compact_body)
        self.assertIn("tail_base", compact_body)

    def test_split_selector_cpu_simulation_bit_exact_parity_and_self_zeroing(self):
        rng = random.Random(20261127)
        global_hist = [[0] * qsa_cuda.HIST12_BINS for _ in range(qsa_cuda.MAX_SPLIT_ROWS)]

        cases = [
            # (label, m, visible, splits, kind)
            ("vis10_m1_s32", 1, 10, 32, "normal"),
            ("boundary_m40_s4", 40, 513, 4, "mixed_budget"),
            ("vis512_m7_s9", 7, 512, 9, "normal"),
            ("vis513_m1_s32", 1, 513, 32, "normal"),
            ("vis513_m7_s8", 7, 513, 8, "normal"),
            ("vis8192_m1_s32", 1, 8192, 32, "normal"),
            ("vis8192_m7_s16", 7, 8192, 16, "normal"),
            ("vis8193_tail1_m7_s16", 7, 8193, 16, "normal"),
            ("vis8194_tail2_m7_s16", 7, 8194, 16, "normal"),
            ("vis8195_tail3_m1_s32", 1, 8195, 32, "normal"),
            ("vis8192_m16_s4", 16, 8192, 4, "normal"),
            ("edge_neg_zero_nan_m7_s16", 7, 2048, 16, "edge"),
            ("heavy_threshold_ties_1000_need37_m7_s16", 7, 4096, 16, "threshold_ties"),
            ("massive_ties_fallback_m4_s8", 4, 6000, 8, "massive_ties"),
            ("mixed_budget_m16_s4", 16, 2048, 4, "mixed_budget"),
        ]

        for label, m, vis, splits, kind in cases:
            if kind == "mixed_budget":
                positions = [
                    (10 * 4 - 1 + (r % 4)) if (r % 3 == 0)
                    else (512 * 4 - 1 + (r % 4)) if (r % 3 == 1)
                    else (vis * 4 - 1 + (r % 4))
                    for r in range(m)
                ]
            else:
                positions = [vis * 4 - 1 + (r % 4) for r in range(m)]

            rows: list[list[float]] = []
            for r in range(m):
                if kind in ("normal", "mixed_budget"):
                    row = [max(0.0, rng.gauss(0.0, 2.0)) for _ in range(vis)]
                elif kind == "edge":
                    row = [rng.gauss(0.0, 2.0) for _ in range(vis)]
                    for i in range(0, min(600, vis)):
                        row[i] = -0.0
                    for i in range(600, min(1200, vis)):
                        row[i] = 0.0
                    row[10] = float("nan")
                    row[20] = float("-inf")
                    row[30] = float("inf")
                    if r == 2:
                        row = [-0.0] * vis
                elif kind == "threshold_ties":
                    row = [0.25] * vis
                    order = list(range(vis))
                    rng.shuffle(order)
                    for idx_i, blk in enumerate(order[:475]):
                        row[blk] = 10.0 + idx_i * 0.01
                    for blk in order[475:1475]:
                        row[blk] = 5.0
                elif kind == "massive_ties":
                    row = [1.5] * vis
                    if r == 0:
                        for i in range(100, 200):
                            row[i] = 3.0
                    elif r == 1:
                        row = [0.0] * vis
                    elif r == 2:
                        for i in range(0, vis, 2):
                            row[i] = 2.0
                else:
                    raise AssertionError(kind)
                rows.append(row)

            # Back-to-back calls prove self-zeroing of global_hist across invocations.
            for rep in range(2):
                ref = [_reference_select(rows[r], positions[r]) for r in range(m)]
                got = _simulate_split_selector(rows, positions, splits, global_hist, rng)
                self.assertEqual(got, ref, msg=f"{label} rep={rep}: split != reference")
                for row_h in global_hist:
                    self.assertTrue(
                        all(v == 0 for v in row_h),
                        msg=f"{label} rep={rep}: global_hist not zeroed",
                    )


if __name__ == "__main__":
    unittest.main()
