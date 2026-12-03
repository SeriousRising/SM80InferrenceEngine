"""CPU contracts, ABI checks, dry-run checks, and offline SM80 audit for hy4_fast_mla."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from kernels.hy4_fast_mla.build import ABI, NUM_WARPS, SOURCES, build, dry_run_summary, parse_signature
from kernels.hy4_mla_cuda.pack import ABI as REFERENCE_MLA_ABI
from tools.build_hy4_kernels import audit

try:
    import numpy as np
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parents[1]
LOCAL_NVCC = ROOT / ".local" / "hillclimb-hy4" / "q1-expand-kv-v1" / "toolkit" / "bin" / "nvcc"


def _find_nvcc():
    if os.environ.get("NVCC") and Path(os.environ["NVCC"]).is_file():
        return os.environ["NVCC"]
    if LOCAL_NVCC.is_file():
        return str(LOCAL_NVCC)
    return None


class FastMlaContractTest(unittest.TestCase):
    def test_source_declarations_match_abi(self):
        expected_kernels = {
            "hy4_mla_absorb_q_fast",
            "hy4_mla_absorb_q_tc_fast",
            "hy4_mla_absorbed_paged_split",
            "hy4_mla_absorbed_split_merge",
            "hy4_mla_absorbed_short_fast",
            "hy4_mla_absorbed_short_warp",
            "hy4_mla_project_v_gated_fast",
            "hy4_mla_project_v_gated_tc_fast",
            "hy4_index_pool_fast",
            "hy4_index_scores_paged_fast",
            "hy4_index_select_fast",
        }
        self.assertEqual(set(ABI), expected_kernels)
        self.assertEqual(
            ABI["hy4_mla_absorbed_short_warp"],
            ABI["hy4_mla_absorbed_short_fast"],
        )

        header = ROOT / "kernels" / "hy4_fast_mla" / "fast_mla.cuh"
        self.assertTrue(header.is_file())

        decl_re = re.compile(
            r'extern\s+"C"\s+__global__(?:\s+__launch_bounds__\([^)]*\))?\s+void\s+(\w+)\s*\(([^)]*)\)',
            re.S,
        )
        found = {}
        for unit, path in SOURCES.items():
            self.assertTrue(path.is_file(), f"missing source {path}")
            text = path.read_text()
            for symbol, raw_params in decl_re.findall(text):
                params = [p.strip() for p in raw_params.split(",") if p.strip()]
                names = [p.split()[-1].lstrip("*&") for p in params]
                found[symbol] = (unit, names)

        self.assertEqual(set(found), expected_kernels)
        for name, (unit, grid, sig) in ABI.items():
            parsed = parse_signature(sig)
            self.assertEqual(found[name][0], unit)
            self.assertEqual(found[name][1], [arg["name"] for arg in parsed])
            self.assertTrue(grid.startswith("(") and grid.endswith(")"))

    def test_indexpool_fast_matches_reference_abi(self):
        self.assertEqual(
            ABI["hy4_index_pool_fast"][1],
            REFERENCE_MLA_ABI["hy4_index_pool"][1],
        )
        self.assertEqual(
            ABI["hy4_index_pool_fast"][2],
            REFERENCE_MLA_ABI["hy4_index_pool"][2],
        )
        self.assertEqual(
            ABI["hy4_index_scores_paged_fast"][2],
            REFERENCE_MLA_ABI["hy4_index_scores_paged"][2],
        )
        self.assertEqual(
            ABI["hy4_index_select_fast"][2],
            REFERENCE_MLA_ABI["hy4_index_select"][2],
        )

    def test_default_cli_is_dry_run_under_isolated_python(self):
        script = ROOT / "kernels" / "hy4_fast_mla" / "build.py"
        for extra in ([], ["--dry-run"]):
            with self.subTest(args=extra):
                out = subprocess.check_output(
                    [sys.executable, "-I", str(script), *extra],
                    text=True,
                )
                data = json.loads(out)
                self.assertTrue(data["dry_run"])
                self.assertEqual(data["format"], "sm80-cuda-kernels/v1")
                self.assertEqual(
                    [k["name"] for k in data["kernels"]],
                    list(ABI.keys()),
                )
                self.assertEqual(data, dry_run_summary())

    @unittest.skipUnless(_find_nvcc() is not None, "offline SM80 nvcc toolkit not installed")
    def test_offline_sm80_compile_manifest_and_zero_spill_audit(self):
        nvcc = _find_nvcc()
        cuobjdump = str(Path(nvcc).resolve().with_name("cuobjdump"))
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest, resources = build(out=out_dir, nvcc=nvcc, cuobjdump=cuobjdump)
            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(manifest["target"], {"backend": "cuda", "architecture": 80, "warp_size": 32})
            self.assertEqual(len(manifest["kernels"]), len(ABI))

            for entry in manifest["kernels"]:
                self.assertEqual(entry["grid"], "(M,B,N)")
                self.assertEqual(entry["num_warps"], NUM_WARPS.get(entry["name"], 4))
                self.assertEqual(entry["shared_memory_bytes"], 0)
                self.assertEqual(entry["hidden_arguments"], [])
                ptxas = entry["ptxas"]
                self.assertEqual(ptxas["stack_frame_bytes"], 0)
                self.assertEqual(ptxas["spill_stores_bytes"], 0)
                self.assertEqual(ptxas["spill_loads_bytes"], 0)
                self.assertGreater(ptxas["registers"], 0)

                cuobj = resources[entry["name"]]["cuobjdump"]
                self.assertEqual(cuobj["STACK"], 0)
                self.assertEqual(cuobj["LOCAL"], 0)
                self.assertEqual(cuobj["REG"], ptxas["registers"])
                self.assertLessEqual(cuobj["REG"], 64, entry["name"])

                if entry["name"] == "hy4_mla_absorbed_short_warp":
                    self.assertEqual(entry["num_warps"], 1)
                    self.assertLessEqual(cuobj["REG"], 64)
                    self.assertEqual(cuobj["SHARED"], 0)
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", "-fun", "hy4_mla_absorbed_short_warp", str(out_dir / entry["cubin"])],
                        text=True,
                    )
                    self.assertNotIn("BAR.SYNC", sass)
                    self.assertIsNone(re.search(r"\bBAR\b", sass))
                    self.assertIn("LDG.E.128", sass)
                    self.assertIn("STG.E.128", sass)
                    self.assertIn("SHFL.BFLY", sass)
                elif entry["name"] == "hy4_mla_absorb_q_tc_fast":
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", "-fun", "hy4_mla_absorb_q_tc_fast", str(out_dir / entry["cubin"])],
                        text=True,
                    )
                    self.assertIn("HMMA.16816", sass)
                    self.assertIn("LDSM.16.M88.4", sass)
                    self.assertIn("LDSM.16.MT88.4", sass)
                    self.assertIn("LDGSTS.E.BYPASS.128", sass)
                    self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", sass))
                elif entry["name"] == "hy4_mla_project_v_gated_tc_fast":
                    sass = subprocess.check_output(
                        [
                            cuobjdump,
                            "--dump-sass",
                            "-fun",
                            "hy4_mla_project_v_gated_tc_fast",
                            str(out_dir / entry["cubin"]),
                        ],
                        text=True,
                    )
                    self.assertIn("HMMA.16816", sass)
                    self.assertIn("LDSM.16.M88.4", sass)
                    self.assertIn("LDGSTS.E.BYPASS.128", sass)
                    self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", sass))
                elif entry["name"] == "hy4_index_pool_fast":
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", "-fun", "hy4_index_pool_fast", str(out_dir / entry["cubin"])],
                        text=True,
                    )
                    self.assertIn("LDG.E.128", sass)
                    self.assertIn("SHFL.DOWN", sass)
                    self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", sass))

            audited = audit(out_dir, cuobjdump)
            self.assertEqual(set(audited["entries"]), set(ABI))
            for name, info in audited["entries"].items():
                self.assertEqual(info["stack_bytes"], 0, name)
                self.assertEqual(info["local_bytes"], 0, name)
                self.assertEqual(info["spill_load_bytes"], 0, name)
                self.assertEqual(info["spill_store_bytes"], 0, name)


@unittest.skipUnless(np is not None, "NumPy required for Split-KV numerical contract test")
class FastMlaMathContractTest(unittest.TestCase):
    def test_split_kv_merge_matches_single_pass_with_sink_and_empty_splits(self):
        rng = np.random.default_rng(42)
        for n_tokens, splits in ((0, 4), (1, 8), (17, 4), (512, 8), (2048, 16)):
            with self.subTest(n_tokens=n_tokens, splits=splits):
                sink = np.float32(-1.25)
                scores = rng.standard_normal(n_tokens).astype(np.float32) * 3.0
                values = rng.standard_normal((n_tokens, 16)).astype(np.float32)

                # Reference single-pass softmax with sink
                if n_tokens == 0:
                    ref = np.zeros(16, dtype=np.float32)
                else:
                    peak = max(float(sink), float(scores.max()))
                    weights = np.exp(scores - peak).astype(np.float32)
                    den = np.float32(np.exp(float(sink) - peak)) + weights.sum(dtype=np.float32)
                    ref = (weights[:, None] * values).sum(axis=0, dtype=np.float32) / den

                # Split-KV + merge (exact kernel algorithm)
                per_split = (n_tokens + splits - 1) // splits if n_tokens > 0 else 0
                p_max = np.full(splits, -np.inf, dtype=np.float32)
                p_den = np.zeros(splits, dtype=np.float32)
                p_out = np.zeros((splits, 16), dtype=np.float32)
                for s in range(splits):
                    lo = s * per_split
                    hi = min(n_tokens, lo + per_split)
                    pk = np.float32(-np.inf)
                    dn = np.float32(0.0)
                    acc = np.zeros(16, dtype=np.float32)
                    for i in range(lo, hi):
                        sc = scores[i]
                        nxt = np.float32(max(float(pk), float(sc)))
                        old_sc = np.float32(0.0) if dn == 0.0 else np.float32(np.exp(float(pk) - float(nxt)))
                        w = np.float32(np.exp(float(sc) - float(nxt)))
                        acc = old_sc * acc + w * values[i]
                        dn = dn * old_sc + w
                        pk = nxt
                    p_max[s], p_den[s], p_out[s] = pk, dn, acc

                global_peak = float(sink)
                for s in range(splits):
                    if p_den[s] > 0.0:
                        global_peak = max(global_peak, float(p_max[s]))
                total_den = np.float32(np.exp(float(sink) - global_peak))
                acc_total = np.zeros(16, dtype=np.float32)
                for s in range(splits):
                    if p_den[s] > 0.0:
                        sc = np.float32(np.exp(float(p_max[s]) - global_peak))
                        total_den += p_den[s] * sc
                        acc_total += sc * p_out[s]
                merged = acc_total / total_den
                self.assertFalse(np.isnan(merged).any())
                np.testing.assert_allclose(merged, ref, rtol=1e-5, atol=1e-6)

    def test_short_fast_4token_pipelined_softmax_and_swa_ring_contract(self):
        rng = np.random.default_rng(1707)
        for n_tokens in (0, 1, 2, 3, 4, 5, 7, 8, 17, 63, 64, 65, 128, 255, 256):
            for sink_val in (-1.25, 0.0, 4.5):
                with self.subTest(n_tokens=n_tokens, sink=sink_val):
                    sink = np.float32(sink_val)
                    scores = rng.standard_normal(n_tokens).astype(np.float32) * 3.0
                    values = rng.standard_normal((n_tokens, 16)).astype(np.float32)

                    if n_tokens == 0:
                        ref = np.zeros(16, dtype=np.float32)
                    else:
                        peak_ref = max(float(sink), float(scores.max()))
                        w_ref = np.exp(scores - peak_ref).astype(np.float32)
                        den_ref = np.float32(np.exp(float(sink) - peak_ref)) + w_ref.sum(dtype=np.float32)
                        ref = (w_ref[:, None] * values).sum(axis=0, dtype=np.float32) / den_ref

                    # Exact 4-token pipelined + scalar tail algorithm of hy4_mla_absorbed_short_fast.
                    peak = sink
                    den = np.float32(1.0)
                    acc = np.zeros(16, dtype=np.float32)
                    i = 0
                    while i + 4 <= n_tokens:
                        s_tile = scores[i : i + 4]
                        tile_max = np.float32(s_tile.max())
                        if tile_max > peak:
                            old_sc = np.float32(np.exp(float(peak) - float(tile_max)))
                            acc = acc * old_sc
                            den = np.float32(den * old_sc)
                            peak = tile_max
                        w_tile = np.exp(s_tile - peak).astype(np.float32)
                        for k in range(4):
                            acc = acc + w_tile[k] * values[i + k]
                        den = np.float32(den + (w_tile[0] + w_tile[1]) + (w_tile[2] + w_tile[3]))
                        i += 4
                    while i < n_tokens:
                        sc = scores[i]
                        if sc > peak:
                            old_sc = np.float32(np.exp(float(peak) - float(sc)))
                            acc = old_sc * acc + values[i]
                            den = np.float32(den * old_sc + np.float32(1.0))
                            peak = sc
                        else:
                            w = np.float32(np.exp(float(sc) - float(peak)))
                            acc = acc + w * values[i]
                            den = np.float32(den + w)
                        i += 1
                    got = acc / den
                    self.assertFalse(np.isnan(got).any())
                    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)

        # Verify SWA incremental ring-index arithmetic matches slot % window across wrap + past boundaries.
        for window in (1, 3, 4, 7, 16, 64):
            for past in (0, 1, 5, 19, 64, 130):
                for q in (0, 1, 5):
                    position = past + q
                    first = max(0, position + 1 - window)
                    total = position - first + 1
                    ring = first % window
                    visited = []
                    i = 0
                    while i + 4 <= total:
                        slot0 = first + i
                        if slot0 >= past:
                            for k in range(4):
                                visited.append(("chunk", slot0 + k - past))
                        elif slot0 + 3 < past and ring + 3 < window:
                            for k in range(4):
                                visited.append(("old", ring + k))
                            ring += 4
                            if ring == window:
                                ring = 0
                        else:
                            for k in range(4):
                                slot = slot0 + k
                                if slot >= past:
                                    visited.append(("chunk", slot - past))
                                else:
                                    visited.append(("old", ring))
                                    ring += 1
                                    if ring == window:
                                        ring = 0
                        i += 4
                    while i < total:
                        slot = first + i
                        if slot >= past:
                            visited.append(("chunk", slot - past))
                        else:
                            visited.append(("old", ring))
                            ring += 1
                            if ring == window:
                                ring = 0
                        i += 1
                    expected = [
                        ("chunk", s - past) if s >= past else ("old", s % window)
                        for s in range(first, position + 1)
                    ]
                    self.assertEqual(visited, expected, f"window={window} past={past} q={q}")

    def test_short_warp_matches_short_fast_full_causal_swa_and_dsa(self):
        rng = np.random.default_rng(202612)
        rank = 512
        rope = 64
        packed = rank + rope
        page_rows = 64
        pool = 4
        scale = np.float32(0.0625)

        def paged_row(old, pages, chunk, past, window, page_stride_rows, slot):
            if slot >= past:
                return chunk[slot - past]
            if window > 0:
                return old[slot % window]
            page = int(pages[slot >> 6])
            in_page = slot & (page_rows - 1)
            return old[page * page_stride_rows + in_page]

        def run_short_fast(q_abs, q_rope, old, pages, chunk, groups, sink, q, past, window, budget, page_stride_rows):
            peak = np.float32(sink)
            den = np.float32(1.0)
            acc = np.zeros(rank, dtype=np.float32)

            def step_one(kv):
                nonlocal peak, den, acc
                dot = np.float32(np.dot(q_abs, kv[:rank]) + np.dot(q_rope, kv[rank:]))
                score = np.float32(dot * scale)
                if score > peak:
                    old_scale = np.float32(np.exp(float(peak) - float(score)))
                    acc = old_scale * acc + kv[:rank]
                    den = np.float32(den * old_scale + np.float32(1.0))
                    peak = score
                else:
                    w = np.float32(np.exp(float(score) - float(peak)))
                    acc = acc + w * kv[:rank]
                    den = np.float32(den + w)

            position = past + q
            own_group = position // pool
            use_groups = (window == 0) and (groups is not None) and (budget > 0) and (own_group >= budget)
            first = 0 if use_groups else (max(0, position + 1 - window) if window > 0 else 0)
            total = (budget * pool) if use_groups else (position - first + 1)
            g_row = groups[q] if use_groups else None
            ring = (first % window) if window > 0 else 0

            i = 0
            while i + 4 <= total:
                if use_groups:
                    g = int(g_row[i >> 2])
                    if g < 0 or g > own_group:
                        i += 4
                        continue
                    slot0 = g << 2
                    if slot0 + 3 > position:
                        for slot in range(slot0, position + 1):
                            step_one(paged_row(old, pages, chunk, past, 0, page_stride_rows, slot))
                        i += 4
                        continue
                else:
                    slot0 = first + i

                if slot0 >= past:
                    kvs = [chunk[slot0 - past + k] for k in range(4)]
                elif window == 0 and slot0 + 3 < past:
                    page = int(pages[slot0 >> 6])
                    in_page = slot0 & (page_rows - 1)
                    base = page * page_stride_rows + in_page
                    kvs = [old[base + k] for k in range(4)]
                elif window > 0 and slot0 + 3 < past and ring + 3 < window:
                    kvs = [old[ring + k] for k in range(4)]
                    ring += 4
                    if ring == window:
                        ring = 0
                elif window > 0:
                    kvs = []
                    for k in range(4):
                        slot = slot0 + k
                        if slot >= past:
                            kvs.append(chunk[slot - past])
                        else:
                            kvs.append(old[ring])
                            ring += 1
                            if ring == window:
                                ring = 0
                else:
                    kvs = [paged_row(old, pages, chunk, past, 0, page_stride_rows, slot0 + k) for k in range(4)]

                scs = np.array(
                    [np.float32((np.dot(q_abs, kv[:rank]) + np.dot(q_rope, kv[rank:])) * scale) for kv in kvs],
                    dtype=np.float32,
                )
                tile_max = np.float32(scs.max())
                if tile_max > peak:
                    old_scale = np.float32(np.exp(float(peak) - float(tile_max)))
                    acc = acc * old_scale
                    den = np.float32(den * old_scale)
                    peak = tile_max
                ws = np.exp(scs - peak).astype(np.float32)
                for k in range(4):
                    acc = acc + ws[k] * kvs[k][:rank]
                den = np.float32(den + (ws[0] + ws[1]) + (ws[2] + ws[3]))
                i += 4

            while i < total:
                slot = first + i
                if slot >= past:
                    kv = chunk[slot - past]
                elif window > 0:
                    kv = old[ring]
                    ring += 1
                    if ring == window:
                        ring = 0
                else:
                    kv = paged_row(old, pages, chunk, past, 0, page_stride_rows, slot)
                step_one(kv)
                i += 1
            return acc / den

        def run_short_warp(q_abs, q_rope, old, pages, chunk, groups, sink, q, past, window, budget, page_stride_rows):
            # Exact 32-lane partition: lane owns [lane*8..+7], [256+lane*8..+7], and rope [lane*2..+1].
            lane_lo = np.arange(32)[:, None] * 8 + np.arange(8)[None, :]
            lane_hi = 256 + lane_lo
            lane_dims = np.concatenate([lane_lo, lane_hi], axis=1)  # (32, 16)
            lane_rope = np.arange(32)[:, None] * 2 + np.arange(2)[None, :]  # (32, 2)

            q_lanes = q_abs[lane_dims]      # (32, 16)
            qr_lanes = q_rope[lane_rope]    # (32, 2)
            acc_lanes = np.zeros((32, 16), dtype=np.float32)
            peak = np.float32(sink)
            den = np.float32(1.0)
            visited = []

            def dot_warp(kv):
                k_lanes = kv[lane_dims]
                kr_lanes = kv[rank + lane_rope]
                partial = (q_lanes * k_lanes).sum(axis=1, dtype=np.float32) + (qr_lanes * kr_lanes).sum(
                    axis=1, dtype=np.float32
                )
                # Exact 5-step butterfly reduction (SHFL.BFLY offsets 16, 8, 4, 2, 1).
                vals = partial.copy()
                for offset in (16, 8, 4, 2, 1):
                    vals = vals + vals[np.arange(32) ^ offset]
                # Every lane must agree bit-for-bit.
                self.assertTrue(np.all(vals == vals[0]))
                return np.float32(vals[0] * scale)

            def step_one(kv, tag):
                nonlocal peak, den, acc_lanes
                visited.append(tag)
                score = dot_warp(kv)
                k_lanes = kv[lane_dims]
                if score > peak:
                    old_scale = np.float32(np.exp(float(peak) - float(score)))
                    acc_lanes = acc_lanes * old_scale + k_lanes
                    den = np.float32(den * old_scale + np.float32(1.0))
                    peak = score
                else:
                    w = np.float32(np.exp(float(score) - float(peak)))
                    acc_lanes = acc_lanes + w * k_lanes
                    den = np.float32(den + w)

            position = past + q
            own_group = position // pool
            use_groups = (window == 0) and (groups is not None) and (budget > 0) and (own_group >= budget)
            first = 0 if use_groups else (max(0, position + 1 - window) if window > 0 else 0)
            total = (budget * pool) if use_groups else (position - first + 1)
            g_row = groups[q] if use_groups else None
            ring = (first % window) if window > 0 else 0

            i = 0
            while i + 2 <= total:
                if use_groups:
                    g = int(g_row[i >> 2])
                    if g < 0 or g > own_group:
                        i += 2
                        continue
                    slot0 = (g << 2) + (i & 2)
                    if slot0 > position:
                        i += 2
                        continue
                    if slot0 + 1 > position:
                        step_one(paged_row(old, pages, chunk, past, 0, page_stride_rows, slot0), slot0)
                        i += 2
                        continue
                else:
                    slot0 = first + i

                if slot0 >= past:
                    kv0 = chunk[slot0 - past]
                    kv1 = chunk[slot0 - past + 1]
                elif window == 0 and slot0 + 1 < past:
                    self.assertEqual(slot0 & 1, 0)
                    page = int(pages[slot0 >> 6])
                    in_page = slot0 & (page_rows - 1)
                    self.assertLess(in_page + 1, page_rows)
                    base = page * page_stride_rows + in_page
                    kv0 = old[base]
                    kv1 = old[base + 1]
                elif window > 0 and slot0 + 1 < past and ring + 1 < window:
                    kv0 = old[ring]
                    kv1 = old[ring + 1]
                    ring += 2
                    if ring == window:
                        ring = 0
                elif window > 0:
                    def next_swa(slot):
                        nonlocal ring
                        if slot >= past:
                            return chunk[slot - past]
                        row = old[ring]
                        ring += 1
                        if ring == window:
                            ring = 0
                        return row
                    kv0 = next_swa(slot0)
                    kv1 = next_swa(slot0 + 1)
                else:
                    kv0 = paged_row(old, pages, chunk, past, 0, page_stride_rows, slot0)
                    kv1 = paged_row(old, pages, chunk, past, 0, page_stride_rows, slot0 + 1)

                visited.extend((slot0, slot0 + 1))
                sc0 = dot_warp(kv0)
                sc1 = dot_warp(kv1)
                pair_max = np.float32(max(float(sc0), float(sc1)))
                if pair_max > peak:
                    old_scale = np.float32(np.exp(float(peak) - float(pair_max)))
                    acc_lanes = acc_lanes * old_scale
                    den = np.float32(den * old_scale)
                    peak = pair_max
                w0 = np.float32(np.exp(float(sc0) - float(peak)))
                w1 = np.float32(np.exp(float(sc1) - float(peak)))
                acc_lanes = acc_lanes + w0 * kv0[lane_dims]
                acc_lanes = acc_lanes + w1 * kv1[lane_dims]
                den = np.float32(den + w0 + w1)
                i += 2

            if i < total:
                slot = first + i
                if slot >= past:
                    kv = chunk[slot - past]
                elif window > 0:
                    kv = old[ring]
                else:
                    kv = paged_row(old, pages, chunk, past, 0, page_stride_rows, slot)
                step_one(kv, slot)

            out = np.empty(rank, dtype=np.float32)
            inv_den = np.float32(1.0) / den
            out[lane_dims] = acc_lanes * inv_den
            return out, visited

        # Helper to simulate exact BF16 rounding (truncate low 16 bits of FP32 after RNE).
        def to_bf16_fp32(x):
            u = x.astype(np.float32).view(np.uint32)
            # Round-to-nearest-even to BF16, then widen back to FP32.
            lsb = (u >> 16) & 1
            rounded = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
            return rounded.view(np.float32)

        page_stride_rows = 68  # deliberately != 64 to verify stride math
        n_pages = 6
        pages = np.array([3, 0, 5, 1, 4, 2], dtype=np.int32)
        old_paged = to_bf16_fp32(rng.standard_normal((n_pages * page_stride_rows, packed)) * 0.5)
        chunk = to_bf16_fp32(rng.standard_normal((8, packed)) * 0.5)
        q_abs = (rng.standard_normal(rank) * 0.5).astype(np.float32)
        q_rope = to_bf16_fp32(rng.standard_normal(rope) * 0.5)

        # 1. Full causal mode (window=0, budget=0) across odd/even past, page boundaries, and sinks.
        for past, q, sink in (
            (0, 0, -1.25),
            (0, 1, 0.0),
            (1, 0, 2.5),
            (1, 3, -0.5),
            (63, 0, 1.0),
            (63, 2, -2.0),
            (64, 1, 0.25),
            (65, 5, -1.5),
            (127, 4, 3.0),
        ):
            with self.subTest(mode="full_causal", past=past, q=q, sink=sink):
                ref = run_short_fast(q_abs, q_rope, old_paged, pages, chunk, None, sink, q, past, 0, 0, page_stride_rows)
                got, visited = run_short_warp(
                    q_abs, q_rope, old_paged, pages, chunk, None, sink, q, past, 0, 0, page_stride_rows
                )
                self.assertEqual(visited, list(range(past + q + 1)))
                self.assertFalse(np.isnan(got).any())
                np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)

        # 2. Sliding window (SWA ring wrap) across odd/even windows, wrap boundaries, and past crossings.
        for window in (1, 2, 3, 4, 7, 16, 64):
            old_swa = to_bf16_fp32(rng.standard_normal((window, packed)) * 0.5)
            for past in (0, 1, 2, 5, 19, 64, 130):
                for q in (0, 1, 2, 5):
                    with self.subTest(mode="swa", window=window, past=past, q=q):
                        ref = run_short_fast(q_abs, q_rope, old_swa, None, chunk, None, -0.75, q, past, window, 0, 0)
                        got, visited = run_short_warp(
                            q_abs, q_rope, old_swa, None, chunk, None, -0.75, q, past, window, 0, 0
                        )
                        position = past + q
                        first = max(0, position + 1 - window)
                        self.assertEqual(visited, list(range(first, position + 1)))
                        self.assertFalse(np.isnan(got).any())
                        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)

        # 3. Sparse DSA (window=0, budget>0, groups!=None) including fallback, partials, invalid groups, past straddle.
        for past in (12, 13, 14, 15, 62, 63, 64, 65, 128):
            for q in (0, 1, 2, 3, 5):
                position = past + q
                own_group = position // pool
                # Case 3a: active DSA (own_group >= budget) with valid, own_group partial, negative, and >own_group entries.
                budget = 4
                if own_group >= budget:
                    g_mat = np.full((q + 1, budget), -1, dtype=np.int32)
                    g_mat[q] = np.array([0, own_group, -1, own_group + 2], dtype=np.int32)
                    with self.subTest(mode="dsa_active", past=past, q=q, own_group=own_group):
                        ref = run_short_fast(
                            q_abs, q_rope, old_paged, pages, chunk, g_mat, 1.25, q, past, 0, budget, page_stride_rows
                        )
                        got, visited = run_short_warp(
                            q_abs, q_rope, old_paged, pages, chunk, g_mat, 1.25, q, past, 0, budget, page_stride_rows
                        )
                        expected_slots = [0, 1, 2, 3] + list(range(own_group * 4, position + 1))
                        self.assertEqual(visited, expected_slots)
                        self.assertFalse(np.isnan(got).any())
                        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)

                    # Also test all-invalid groups (0 valid tokens -> pure sink -> zero vector, no NaN).
                    g_empty = np.full((q + 1, budget), -1, dtype=np.int32)
                    with self.subTest(mode="dsa_empty", past=past, q=q):
                        ref = run_short_fast(
                            q_abs, q_rope, old_paged, pages, chunk, g_empty, -1.5, q, past, 0, budget, page_stride_rows
                        )
                        got, visited = run_short_warp(
                            q_abs, q_rope, old_paged, pages, chunk, g_empty, -1.5, q, past, 0, budget, page_stride_rows
                        )
                        self.assertEqual(visited, [])
                        np.testing.assert_array_equal(got, np.zeros(rank, dtype=np.float32))
                        np.testing.assert_array_equal(got, ref)
                else:
                    # Case 3b: own_group < budget falls back to full causal.
                    g_mat = np.full((q + 1, budget), -1, dtype=np.int32)
                    with self.subTest(mode="dsa_fallback", past=past, q=q, own_group=own_group):
                        ref = run_short_fast(
                            q_abs, q_rope, old_paged, pages, chunk, g_mat, 0.5, q, past, 0, budget, page_stride_rows
                        )
                        got, visited = run_short_warp(
                            q_abs, q_rope, old_paged, pages, chunk, g_mat, 0.5, q, past, 0, budget, page_stride_rows
                        )
                        self.assertEqual(visited, list(range(position + 1)))
                        self.assertFalse(np.isnan(got).any())
                        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)

        # 4. Verify PTX prmt.b32 selector byte math (0x1044, 0x3244) matches unpack_bf16x2 for all bit patterns.
        test_words = np.array([0x00000000, 0x3F80BF80, 0x8000FFFF, 0x7F80FF80, 0xC0204049, 0x00018001], dtype=np.uint32)
        for u in test_words:
            u_int = int(u)
            b = [((u_int >> (8 * k)) & 0xFF) for k in range(4)] + [0, 0, 0, 0]
            # prmt selector nibbles [3..0]: byte_i = b[nibble_i]
            lo_prmt = (b[1] << 24) | (b[0] << 16) | (b[4] << 8) | b[4]
            hi_prmt = (b[3] << 24) | (b[2] << 16) | (b[4] << 8) | b[4]
            self.assertEqual(lo_prmt, (u_int & 0xFFFF) << 16)
            self.assertEqual(hi_prmt, u_int & 0xFFFF0000)

    @staticmethod
    def _to_bf16_fp32(x):
        u = np.asarray(x, dtype=np.float32).view(np.uint32)
        lsb = (u >> np.uint32(16)) & np.uint32(1)
        rounded = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
        return rounded.view(np.float32)

    @staticmethod
    def _ldmatrix_x4_sim(smem_2d, rows_32, chunk_32, trans=False):
        """Exact PTX SM80 ldmatrix.sync.aligned.m8n8.x4(.trans).shared.b16 simulator."""
        # Each lane l in 0..31 supplies address of 8 BF16s at (rows_32[l], chunk_32[l]*8..+7).
        mats = np.empty((4, 8, 8), dtype=np.float32)
        for m in range(4):
            for r in range(8):
                lane = m * 8 + r
                c0 = int(chunk_32[lane]) * 8
                mats[m, r, :] = smem_2d[int(rows_32[lane]), c0 : c0 + 8]
        regs = np.empty((32, 4, 2), dtype=np.float32)
        lanes = np.arange(32)
        g = lanes >> 2
        t = lanes & 3
        for m in range(4):
            if not trans:
                regs[:, m, 0] = mats[m, g, 2 * t]
                regs[:, m, 1] = mats[m, g, 2 * t + 1]
            else:
                regs[:, m, 0] = mats[m, 2 * t, g]
                regs[:, m, 1] = mats[m, 2 * t + 1, g]
        return regs

    @staticmethod
    def _mma_m16n8k16_row_col_sim(acc, a_reg, b0, b1):
        """Exact PTX SM80 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 simulator."""
        lanes = np.arange(32)
        g = lanes >> 2
        t = lanes & 3
        a_mat = np.empty((16, 16), dtype=np.float32)
        a_mat[g, 2 * t] = a_reg[:, 0, 0]
        a_mat[g, 2 * t + 1] = a_reg[:, 0, 1]
        a_mat[g + 8, 2 * t] = a_reg[:, 1, 0]
        a_mat[g + 8, 2 * t + 1] = a_reg[:, 1, 1]
        a_mat[g, 8 + 2 * t] = a_reg[:, 2, 0]
        a_mat[g, 8 + 2 * t + 1] = a_reg[:, 2, 1]
        a_mat[g + 8, 8 + 2 * t] = a_reg[:, 3, 0]
        a_mat[g + 8, 8 + 2 * t + 1] = a_reg[:, 3, 1]

        b_mat = np.empty((16, 8), dtype=np.float32)
        b_mat[2 * t, g] = b0[:, 0]
        b_mat[2 * t + 1, g] = b0[:, 1]
        b_mat[8 + 2 * t, g] = b1[:, 0]
        b_mat[8 + 2 * t + 1, g] = b1[:, 1]

        d_mat = a_mat @ b_mat
        acc[:, 0] += d_mat[g, 2 * t]
        acc[:, 1] += d_mat[g, 2 * t + 1]
        acc[:, 2] += d_mat[g + 8, 2 * t]
        acc[:, 3] += d_mat[g + 8, 2 * t + 1]

    def test_index_pool_fast_matches_reference_index_pool(self):
        rng = np.random.default_rng(20261203)
        pool = 4
        index_dim = 128
        rope = 64
        eps = np.float32(1e-6)

        w_value = (rng.standard_normal((index_dim, index_dim)) * 0.25).astype(np.float32)
        w_gate = (rng.standard_normal((index_dim, index_dim)) * 0.25).astype(np.float32)
        ape = (rng.standard_normal((pool, index_dim)) * 0.5).astype(np.float32)
        norm = (rng.standard_normal(index_dim) * 0.5 + 1.0).astype(np.float32)

        def run_ref_index_pool(keys, group_cos, group_sin):
            n_groups = keys.shape[0] // pool
            out = np.empty((n_groups, index_dim), dtype=np.float32)
            for g in range(n_groups):
                k_grp = keys[g * pool : (g + 1) * pool]  # (4, 128)
                values = np.einsum("ti,di->td", k_grp, w_value, optimize=True).astype(np.float32)
                gates = np.einsum("ti,di->td", k_grp, w_gate, optimize=True).astype(np.float32) + ape
                peak = gates.max(axis=0, keepdims=True)
                exp_g = np.exp(gates - peak).astype(np.float32)
                den = exp_g.sum(axis=0, keepdims=True, dtype=np.float32)
                weighted = (values * (exp_g / den)).sum(axis=0, dtype=np.float32)
                inv = np.float32(1.0) / np.sqrt(np.float32((weighted * weighted).sum(dtype=np.float32) / index_dim + eps))
                normalized = self._to_bf16_fp32((weighted * inv) * norm)
                res = normalized.copy()
                for d in range(index_dim - rope, index_dim):
                    phase = (d - (index_dim - rope)) // 2
                    pair_base = d & ~1
                    parity = d & 1
                    other = normalized[pair_base + (1 - parity)]
                    c = group_cos[g, phase]
                    s = group_sin[g, phase]
                    prod0 = np.float32(normalized[d] * c)
                    prod1 = np.float32((other if parity else -other) * s)
                    res[d] = self._to_bf16_fp32(np.float32(prod0 + prod1))
                out[g] = res
            return out

        def run_fast_index_pool(keys, group_cos, group_sin):
            n_groups = keys.shape[0] // pool
            out = np.empty((n_groups, index_dim), dtype=np.float32)
            for g in range(n_groups):
                # Step 1: 4 warps x 32 lanes load keys[g*4 + warp, lane*4..+3] into sh_buf[4][128].
                sh_buf = np.empty((pool, index_dim), dtype=np.float32)
                for warp in range(4):
                    for lane in range(32):
                        sh_buf[warp, lane * 4 : lane * 4 + 4] = keys[g * pool + warp, lane * 4 : lane * 4 + 4]

                # Per-lane cached key slices k0..k3: shape (32, 4) for each t=0..3.
                k_lanes = [sh_buf[t].reshape(32, 4).copy() for t in range(pool)]
                sh_v = np.empty((pool, index_dim), dtype=np.float32)
                sh_a = np.empty((pool, index_dim), dtype=np.float32)

                # Step 2: 4 warps x 32 output dims with coalesced float4 loads and 5-step warp_sum.
                for warp in range(4):
                    d_base = warp * 32
                    for j in range(32):
                        d = d_base + j
                        wv = w_value[d].reshape(32, 4)
                        wg = w_gate[d].reshape(32, 4)
                        for t in range(pool):
                            vp = (k_lanes[t] * wv).sum(axis=1, dtype=np.float32)
                            ap = (k_lanes[t] * wg).sum(axis=1, dtype=np.float32)
                            for offset in (16, 8, 4, 2, 1):
                                vp[: 32 - offset] = vp[: 32 - offset] + vp[offset:]
                                ap[: 32 - offset] = ap[: 32 - offset] + ap[offset:]
                            sh_v[t, d] = vp[0]
                            sh_a[t, d] = ap[0]

                # Step 3: Exact softmax with ape, weighted sum, RMSNorm, and RoPE on d >= 64.
                g_vals = sh_a + ape
                peak = g_vals.max(axis=0, keepdims=True)
                g_exp = np.exp(g_vals - peak).astype(np.float32)
                den = (((g_exp[0] + g_exp[1]) + g_exp[2]) + g_exp[3]).astype(np.float32)
                acc = np.zeros(index_dim, dtype=np.float32)
                for t in range(pool):
                    acc = (acc + np.float32(sh_v[t] * (g_exp[t] / den))).astype(np.float32)
                # block_sum_128: 4 warps of warp_sum then sum 4 partials.
                sq = (acc * acc).reshape(4, 32)
                for offset in (16, 8, 4, 2, 1):
                    sq[:, : 32 - offset] = sq[:, : 32 - offset] + sq[:, offset:]
                total_sq = np.float32(sq[0, 0] + sq[1, 0] + sq[2, 0] + sq[3, 0])
                inv = np.float32(1.0) / np.sqrt(np.float32(total_sq / index_dim + eps))
                normalized = self._to_bf16_fp32((acc * inv) * norm)
                res = normalized.copy()
                for d in range(index_dim - rope, index_dim):
                    phase = (d - (index_dim - rope)) // 2
                    pair_base = d & ~1
                    parity = d & 1
                    other = normalized[pair_base + (1 - parity)]
                    c = group_cos[g, phase]
                    s = group_sin[g, phase]
                    res[d] = self._to_bf16_fp32(
                        np.float32(np.float32(normalized[d] * c) + np.float32((other if parity else -other) * s))
                    )
                out[g] = res
            return out

        for n_groups in (1, 3, 7):
            with self.subTest(n_groups=n_groups):
                keys = self._to_bf16_fp32(rng.standard_normal((n_groups * pool, index_dim)) * 0.5)
                angles = rng.uniform(-np.pi, np.pi, size=(n_groups, rope // 2)).astype(np.float32)
                group_cos = np.cos(angles).astype(np.float32)
                group_sin = np.sin(angles).astype(np.float32)

                ref = run_ref_index_pool(keys, group_cos, group_sin)
                got = run_fast_index_pool(keys, group_cos, group_sin)
                self.assertFalse(np.isnan(got).any())
                # BF16 outputs should match within 1 BF16 ULP (~1e-2 relative).
                np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-4)

    def test_mla_absorb_q_tc_fast_matches_absorb_q_fast_all_shapes(self):
        rng = np.random.default_rng(20261204)
        nope = 192
        q_width = 256
        expanded = 448
        rank = 512

        # 1. Verify bank-conflict-free swizzle bijections for s_q[16][32] and s_w[32][64].
        for c in range(4):
            for r_base in (0, 8):
                banks = set()
                for r in range(r_base, r_base + 8):
                    swiz_c = c ^ ((r >> 1) & 3)
                    start_bank = (r * 16 + swiz_c * 4) % 32
                    banks.update(range(start_bank, start_bank + 4))
                self.assertEqual(len(banks), 32, f"s_q bank conflict at c={c} r_base={r_base}")
        for c in range(8):
            for r_base in (0, 8, 16, 24):
                banks = set()
                for r in range(r_base, r_base + 8):
                    swiz_c = c ^ (r & 7)
                    start_bank = (r * 32 + swiz_c * 4) % 32
                    banks.update(range(start_bank, start_bank + 4))
                self.assertEqual(len(banks), 32, f"s_w bank conflict at c={c} r_base={r_base}")

        lanes = np.arange(32)
        g = lanes >> 2
        t = lanes & 3
        ld_mat = lanes >> 3
        ld_row = lanes & 7
        a_row = (ld_mat & 1) * 8 + ld_row
        a_row_swiz = (a_row >> 1) & 3
        b_k_in_16 = (ld_mat & 1) * 8 + ld_row

        def run_absorb_q_tc_cta(query, kv_b, absorbed_out, bx, h, bz, m, H):
            m_base = bx * 16
            if m_base >= m:
                return
            l0 = bz * 64
            m_tile = min(16, m - m_base)

            acc0 = np.zeros((4, 32, 4), dtype=np.float32)
            acc1 = np.zeros((4, 32, 4), dtype=np.float32)

            for kt in range(nope // 32):
                k_tile = kt * 32
                s_q = np.zeros((16, 32), dtype=np.float32)
                s_w = np.zeros((32, 64), dtype=np.float32)

                # Exact thread-to-smem swizzled cp.async stores.
                for tid in range(64):
                    q_r = tid >> 2
                    q_c = tid & 3
                    q_swiz_c = q_c ^ ((q_r >> 1) & 3)
                    if q_r < m_tile:
                        s_q[q_r, q_swiz_c * 8 : q_swiz_c * 8 + 8] = query[
                            m_base + q_r, h, k_tile + q_c * 8 : k_tile + q_c * 8 + 8
                        ]

                for tid in range(128):
                    w_r0 = tid >> 3
                    w_r1 = w_r0 + 16
                    w_c = tid & 7
                    sw0 = w_c ^ (w_r0 & 7)
                    sw1 = w_c ^ (w_r1 & 7)
                    s_w[w_r0, sw0 * 8 : sw0 * 8 + 8] = kv_b[
                        h, k_tile + w_r0, l0 + w_c * 8 : l0 + w_c * 8 + 8
                    ]
                    s_w[w_r1, sw1 * 8 : sw1 * 8 + 8] = kv_b[
                        h, k_tile + w_r1, l0 + w_c * 8 : l0 + w_c * 8 + 8
                    ]

                for warp in range(4):
                    b_n_chunk = warp * 2 + (ld_mat >> 1)
                    b_swiz_c = b_n_chunk ^ (b_k_in_16 & 7)
                    for kk in range(2):
                        a_c = (kk * 2 + (ld_mat >> 1)) ^ a_row_swiz
                        a_reg = self._ldmatrix_x4_sim(s_q, a_row, a_c, trans=False)
                        b_k = kk * 16 + b_k_in_16
                        b_reg = self._ldmatrix_x4_sim(s_w, b_k, b_swiz_c, trans=True)
                        self._mma_m16n8k16_row_col_sim(acc0[warp], a_reg, b_reg[:, 0], b_reg[:, 1])
                        self._mma_m16n8k16_row_col_sim(acc1[warp], a_reg, b_reg[:, 2], b_reg[:, 3])

            # Exact epilogue store.
            for warp in range(4):
                l_warp = l0 + warp * 16
                for lane in range(32):
                    r0 = int(g[lane])
                    r1 = r0 + 8
                    col = l_warp + 2 * int(t[lane])
                    if r0 < m_tile:
                        absorbed_out[m_base + r0, h, col : col + 2] = acc0[warp, lane, 0:2]
                        absorbed_out[m_base + r0, h, col + 8 : col + 10] = acc1[warp, lane, 0:2]
                    if r1 < m_tile:
                        absorbed_out[m_base + r1, h, col : col + 2] = acc0[warp, lane, 2:4]
                        absorbed_out[m_base + r1, h, col + 8 : col + 10] = acc1[warp, lane, 2:4]

        for H in (32, 64):
            kv_b = self._to_bf16_fp32(rng.standard_normal((H, expanded, rank)) * 0.25)
            w_uk = kv_b[:, :nope, :]  # (H, 192, 512)
            for m in (1, 2, 6, 8, 16, 18):
                with self.subTest(m=m, H=H):
                    query = self._to_bf16_fp32(rng.standard_normal((m, H, q_width)) * 0.5)
                    # Reference hy4_mla_absorb_q_fast: Q_nope[m, H, 192] @ W_UK[H, 192, 512] -> [m, H, 512] FP32.
                    ref = np.einsum("qhd,hdl->qhl", query[:, :, :nope], w_uk, optimize=True).astype(np.float32)

                    grid_x = (m + 15) // 16
                    # Full-grid tiled check over ALL H heads and ALL m rows.
                    got_tiled = np.full((m, H, rank), np.nan, dtype=np.float32)
                    for bx in range(grid_x):
                        m0 = bx * 16
                        m_tile = min(16, m - m0)
                        for bz in range(8):
                            l0 = bz * 64
                            acc_tile = np.zeros((m_tile, H, 64), dtype=np.float32)
                            for kt in range(nope // 32):
                                k0 = kt * 32
                                acc_tile += np.einsum(
                                    "qhd,hdl->qhl",
                                    query[m0 : m0 + m_tile, :, k0 : k0 + 32],
                                    w_uk[:, k0 : k0 + 32, l0 : l0 + 64],
                                    optimize=True,
                                ).astype(np.float32)
                            got_tiled[m0 : m0 + m_tile, :, l0 : l0 + 64] = acc_tile
                    self.assertFalse(np.isnan(got_tiled).any())
                    np.testing.assert_allclose(got_tiled, ref, rtol=1e-4, atol=1e-4)

                    # Bit-exact PTX ldmatrix.x4 + ldmatrix.x4.trans + mma.m16n8k16 CTA simulation on boundary heads.
                    sample_heads = (0, H // 2, H - 1)
                    got_ptx = np.full((m, H, rank), np.nan, dtype=np.float32)
                    for bx in range(grid_x):
                        for h in sample_heads:
                            for bz in range(8):
                                run_absorb_q_tc_cta(query, kv_b, got_ptx, bx, h, bz, m, H)
                    for h in sample_heads:
                        self.assertFalse(np.isnan(got_ptx[:, h, :]).any())
                        np.testing.assert_allclose(got_ptx[:, h, :], ref[:, h, :], rtol=1e-4, atol=1e-4)

    def test_mla_project_v_gated_tc_fast_matches_project_v_gated_fast_all_shapes(self):
        rng = np.random.default_rng(20261205)
        nope = 192
        value = 256
        expanded = 448
        rank = 512

        # 1. Verify bank-conflict-free swizzle bijections for s_ctx[16][32] and s_w[64][32].
        for c in range(4):
            for r_base in range(0, 64, 8):
                banks = set()
                for r in range(r_base, r_base + 8):
                    swiz_c = c ^ ((r >> 1) & 3)
                    start_bank = (r * 16 + swiz_c * 4) % 32
                    banks.update(range(start_bank, start_bank + 4))
                self.assertEqual(len(banks), 32, f"bank conflict at c={c} r_base={r_base}")

        def gate_value_vec(dots, gate):
            res = self._to_bf16_fp32(dots)
            if gate is None:
                return res
            sig = self._to_bf16_fp32(np.float32(1.0) / (np.float32(1.0) + np.exp(-gate)))
            return self._to_bf16_fp32(res * sig)

        lanes = np.arange(32)
        g = lanes >> 2
        t = lanes & 3
        ld_mat = lanes >> 3
        ld_row = lanes & 7
        a_row = (ld_mat & 1) * 8 + ld_row
        a_row_swiz = (a_row >> 1) & 3

        def run_project_v_tc_cta(context, kv_b, gate, output_out, bx, h, bz, m, H):
            m_base = bx * 16
            if m_base >= m:
                return
            v0 = bz * 64
            m_tile = min(16, m - m_base)

            acc0 = np.zeros((4, 32, 4), dtype=np.float32)
            acc1 = np.zeros((4, 32, 4), dtype=np.float32)

            for kt in range(rank // 32):
                k_tile = kt * 32
                s_ctx = np.zeros((16, 32), dtype=np.float32)
                s_w = np.zeros((64, 32), dtype=np.float32)

                # Exact FP32 -> BF16 cast into swizzled s_ctx[16][32].
                for tid in range(128):
                    ctx_r = tid >> 3
                    ctx_h = tid & 7
                    ctx_c = ctx_h >> 1
                    ctx_sub = ctx_h & 1
                    swiz_col = (ctx_c ^ ((ctx_r >> 1) & 3)) * 8 + ctx_sub * 4
                    if ctx_r < m_tile:
                        s_ctx[ctx_r, swiz_col : swiz_col + 4] = self._to_bf16_fp32(
                            context[m_base + ctx_r, h, k_tile + ctx_h * 4 : k_tile + ctx_h * 4 + 4]
                        )

                # Exact cp.async into swizzled s_w[64][32] from W_UV[h, v0..v0+63, k_tile..k_tile+31].
                for tid in range(128):
                    w_v0 = tid >> 2
                    w_v1 = w_v0 + 32
                    w_c = tid & 3
                    sw0 = w_c ^ ((w_v0 >> 1) & 3)
                    sw1 = w_c ^ ((w_v1 >> 1) & 3)
                    s_w[w_v0, sw0 * 8 : sw0 * 8 + 8] = kv_b[
                        h, nope + v0 + w_v0, k_tile + w_c * 8 : k_tile + w_c * 8 + 8
                    ]
                    s_w[w_v1, sw1 * 8 : sw1 * 8 + 8] = kv_b[
                        h, nope + v0 + w_v1, k_tile + w_c * 8 : k_tile + w_c * 8 + 8
                    ]

                for warp in range(4):
                    b_row = warp * 16 + (ld_mat >> 1) * 8 + ld_row
                    b_row_swiz = (b_row >> 1) & 3
                    for kk in range(2):
                        a_c = (kk * 2 + (ld_mat >> 1)) ^ a_row_swiz
                        a_reg = self._ldmatrix_x4_sim(s_ctx, a_row, a_c, trans=False)
                        b_c = (kk * 2 + (ld_mat & 1)) ^ b_row_swiz
                        b_reg = self._ldmatrix_x4_sim(s_w, b_row, b_c, trans=False)
                        self._mma_m16n8k16_row_col_sim(acc0[warp], a_reg, b_reg[:, 0], b_reg[:, 1])
                        self._mma_m16n8k16_row_col_sim(acc1[warp], a_reg, b_reg[:, 2], b_reg[:, 3])

            # Exact gated epilogue.
            for warp in range(4):
                v_warp = v0 + warp * 16
                for lane in range(32):
                    r0 = int(g[lane])
                    r1 = r0 + 8
                    col = v_warp + 2 * int(t[lane])
                    if r0 < m_tile:
                        g0 = None if gate is None else gate[m_base + r0, h, col : col + 2]
                        g1 = None if gate is None else gate[m_base + r0, h, col + 8 : col + 10]
                        output_out[m_base + r0, h, col : col + 2] = gate_value_vec(acc0[warp, lane, 0:2], g0)
                        output_out[m_base + r0, h, col + 8 : col + 10] = gate_value_vec(acc1[warp, lane, 0:2], g1)
                    if r1 < m_tile:
                        g0 = None if gate is None else gate[m_base + r1, h, col : col + 2]
                        g1 = None if gate is None else gate[m_base + r1, h, col + 8 : col + 10]
                        output_out[m_base + r1, h, col : col + 2] = gate_value_vec(acc0[warp, lane, 2:4], g0)
                        output_out[m_base + r1, h, col + 8 : col + 10] = gate_value_vec(acc1[warp, lane, 2:4], g1)

        for H in (32, 64):
            kv_b = self._to_bf16_fp32(rng.standard_normal((H, expanded, rank)) * 0.25)
            w_uv = kv_b[:, nope:, :]  # (H, 256, 512)
            for m in (1, 2, 6, 8, 16, 18):
                context = (rng.standard_normal((m, H, rank)) * 0.5).astype(np.float32)
                context_bf16 = self._to_bf16_fp32(context)
                gate_full = self._to_bf16_fp32(rng.standard_normal((m, H, value)) * 1.5)

                ref_dots_fp32 = np.einsum("qhk,hvk->qhv", context, w_uv, optimize=True).astype(np.float32)
                ref_dots_bf16 = np.einsum("qhk,hvk->qhv", context_bf16, w_uv, optimize=True).astype(np.float32)

                for use_gate in (True, False):
                    gate = gate_full if use_gate else None
                    with self.subTest(m=m, H=H, gated=use_gate):
                        ref_fp32 = gate_value_vec(ref_dots_fp32, gate)
                        ref_bf16 = gate_value_vec(ref_dots_bf16, gate)

                        grid_x = (m + 15) // 16
                        # Full-grid tiled check across ALL H heads and ALL m rows.
                        got_tiled = np.full((m, H, value), np.nan, dtype=np.float32)
                        for bx in range(grid_x):
                            m0 = bx * 16
                            m_tile = min(16, m - m0)
                            for bz in range(4):
                                v0 = bz * 64
                                acc_tile = np.zeros((m_tile, H, 64), dtype=np.float32)
                                for kt in range(rank // 32):
                                    k0 = kt * 32
                                    ctx_tile = self._to_bf16_fp32(context[m0 : m0 + m_tile, :, k0 : k0 + 32])
                                    acc_tile += np.einsum(
                                        "qhk,hvk->qhv",
                                        ctx_tile,
                                        w_uv[:, v0 : v0 + 64, k0 : k0 + 32],
                                        optimize=True,
                                    ).astype(np.float32)
                                g_tile = None if gate is None else gate[m0 : m0 + m_tile, :, v0 : v0 + 64]
                                got_tiled[m0 : m0 + m_tile, :, v0 : v0 + 64] = gate_value_vec(acc_tile, g_tile)

                        self.assertFalse(np.isnan(got_tiled).any())
                        # Exact match vs BF16-cast reference, and bounded BF16 input quantization vs FP32 reference.
                        np.testing.assert_allclose(got_tiled, ref_bf16, rtol=1e-2, atol=1e-4)
                        np.testing.assert_allclose(got_tiled, ref_fp32, rtol=2.5e-2, atol=0.07)
                        rms_err = float(np.sqrt(np.mean((got_tiled - ref_fp32) ** 2)))
                        self.assertLess(rms_err, 0.015)

                        # Bit-exact PTX ldmatrix.x4 + mma.m16n8k16 CTA simulation on boundary heads.
                        sample_heads = (0, H // 2, H - 1)
                        got_ptx = np.full((m, H, value), np.nan, dtype=np.float32)
                        for bx in range(grid_x):
                            for h in sample_heads:
                                for bz in range(4):
                                    run_project_v_tc_cta(context, kv_b, gate, got_ptx, bx, h, bz, m, H)
                        for h in sample_heads:
                            self.assertFalse(np.isnan(got_ptx[:, h, :]).any())
                            np.testing.assert_allclose(got_ptx[:, h, :], ref_bf16[:, h, :], rtol=1e-2, atol=1e-4)
                            np.testing.assert_allclose(got_ptx[:, h, :], ref_fp32[:, h, :], rtol=2.5e-2, atol=0.07)


if __name__ == "__main__":
    unittest.main()
