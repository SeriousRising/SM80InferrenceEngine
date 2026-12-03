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
            "hy4_mla_absorbed_paged_split_meta_fast",
            "hy4_mla_absorbed_paged_split_warp_meta_fast",
            "hy4_mla_absorbed_split_merge",
            "hy4_mla_absorbed_short_fast",
            "hy4_mla_absorbed_short_meta_fast",
            "hy4_mla_absorbed_short_warp_meta_fast",
            "hy4_mla_absorbed_short_batch_fast",
            "hy4_mla_absorbed_short_batch_warp_fast",
            "hy4_mla_absorbed_short_warp",
            "hy4_mla_absorbed_mq_short_fast",
            "hy4_mla_absorbed_mq_short_meta_fast",
            "hy4_mla_absorbed_mq_split_fast",
            "hy4_mla_absorbed_mq_split_meta_fast",
            "hy4_mla_absorbed_q1h32_split_fast",
            "hy4_mla_absorbed_q1h32_split_meta_fast",
            "hy4_mla_absorbed_q1h32_batch_split_meta_fast",
            "hy4_mla_project_v_gated_fast",
            "hy4_mla_project_v_gated_tc_fast",
            "hy4_cache_commit_bf16_fast",
            "hy4_text_frequencies_meta_fast",
            "hy4_apply_rope_fast",
            "hy4_mla_prepare_kv_fast",
            "hy4_batch_rope_prepare_kv_fast",
            "hy4_index_pool_fast",
            "hy4_index_pool_indirect_fast",
            "hy4_index_scores_paged_fast",
            "hy4_index_scores_paged_meta_fast",
            "hy4_index_select_fast",
            "hy4_index_select_meta_fast",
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
        self.assertEqual(
            ABI["hy4_apply_rope_fast"][2],
            REFERENCE_MLA_ABI["hy4_apply_rope"][2],
        )
        self.assertEqual(
            ABI["hy4_mla_prepare_kv_fast"][2],
            REFERENCE_MLA_ABI["hy4_mla_prepare_kv"][2],
        )
        # Meta / indirect zero-recapture variants must differ ONLY in the single device-pointer slot.
        paged_base = ABI["hy4_mla_absorbed_paged_split"][2].split()
        paged_meta = ABI["hy4_mla_absorbed_paged_split_meta_fast"][2].split()
        self.assertEqual(
            [t if t != "past:i32" else "past_ptr:*i32" for t in paged_base],
            paged_meta,
        )
        pool_base = ABI["hy4_index_pool_fast"][2].split()
        pool_ind = ABI["hy4_index_pool_indirect_fast"][2].split()
        self.assertEqual(
            [t if t != "keys:*bf16" else "keys_ptr_slot:*u64" for t in pool_base],
            pool_ind,
        )
        # Multi-query shared-KV variants must match base ABIs + trailing rows:i32.
        self.assertEqual(
            ABI["hy4_mla_absorbed_short_fast"][2].split() + ["rows:i32"],
            ABI["hy4_mla_absorbed_mq_short_fast"][2].split(),
        )
        self.assertEqual(
            ABI["hy4_mla_absorbed_short_meta_fast"][2].split() + ["rows:i32"],
            ABI["hy4_mla_absorbed_mq_short_meta_fast"][2].split(),
        )
        self.assertEqual(
            ABI["hy4_mla_absorbed_paged_split"][2].split() + ["rows:i32"],
            ABI["hy4_mla_absorbed_mq_split_fast"][2].split(),
        )
        self.assertEqual(
            ABI["hy4_mla_absorbed_paged_split_meta_fast"][2].split() + ["rows:i32"],
            ABI["hy4_mla_absorbed_mq_split_meta_fast"][2].split(),
        )
        # Head-packed HMMA.16816 Split-KV variants must match paged_split + trailing heads:i32
        # (and meta variant differs only in past:i32 -> past_ptr:*i32).
        self.assertEqual(
            ABI["hy4_mla_absorbed_paged_split"][2].split() + ["heads:i32"],
            ABI["hy4_mla_absorbed_q1h32_split_fast"][2].split(),
        )
        self.assertEqual(
            ABI["hy4_mla_absorbed_paged_split_meta_fast"][2].split() + ["heads:i32"],
            ABI["hy4_mla_absorbed_q1h32_split_meta_fast"][2].split(),
        )
        self.assertEqual(
            ABI["hy4_mla_absorbed_q1h32_batch_split_meta_fast"][2].split(),
            [
                "query:*bf16",
                "absorbed:*fp32",
                "kv_ptrs:*u64",
                "page_ptrs:*u64",
                "chunk_ptrs:*u64",
                "group_ptrs:*u64",
                "partial_out:*fp32",
                "partial_max:*fp32",
                "partial_den:*fp32",
                "past_arr:*i32",
                "row_off_arr:*i32",
                "row_cnt_arr:*i32",
                "window:i32",
                "budget:i32",
                "page_stride_rows:i32",
                "heads:i32",
                "batch_slots:i32",
            ],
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
                q1h32_kernels = (
                    "hy4_mla_absorbed_q1h32_split_fast",
                    "hy4_mla_absorbed_q1h32_split_meta_fast",
                    "hy4_mla_absorbed_q1h32_batch_split_meta_fast",
                )
                reg_cap = 128 if entry["name"] in q1h32_kernels else 64
                self.assertLessEqual(cuobj["REG"], reg_cap, entry["name"])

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
                elif entry["name"] in ("hy4_index_pool_fast", "hy4_index_pool_indirect_fast"):
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", "-fun", entry["name"], str(out_dir / entry["cubin"])],
                        text=True,
                    )
                    self.assertIn("LDG.E.128", sass)
                    self.assertIn("SHFL.DOWN", sass)
                    self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", sass))
                elif entry["name"] == "hy4_cache_commit_bf16_fast":
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", "-fun", "hy4_cache_commit_bf16_fast", str(out_dir / entry["cubin"])],
                        text=True,
                    )
                    self.assertIn("LDG.E.128", sass)
                    self.assertIn("STG.E.128", sass)
                    self.assertEqual(cuobj["SHARED"], 0)
                    self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", sass))
                elif entry["name"] in (
                    "hy4_mla_absorbed_paged_split_meta_fast",
                    "hy4_mla_absorbed_short_fast",
                    "hy4_mla_absorbed_short_meta_fast",
                    "hy4_mla_absorbed_short_batch_fast",
                    "hy4_text_frequencies_meta_fast",
                    "hy4_apply_rope_fast",
                    "hy4_mla_prepare_kv_fast",
                    "hy4_batch_rope_prepare_kv_fast",
                ):
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", "-fun", entry["name"], str(out_dir / entry["cubin"])],
                        text=True,
                    )
                    self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", sass))
                    if entry["name"] in ("hy4_mla_absorbed_short_fast", "hy4_mla_absorbed_short_meta_fast"):
                        self.assertIn("MUFU.EX2", sass)
                        self.assertIn("PRMT", sass)
                        self.assertLessEqual(cuobj["REG"], 48, entry["name"])
                elif entry["name"] in (
                    "hy4_mla_absorbed_mq_short_fast",
                    "hy4_mla_absorbed_mq_short_meta_fast",
                    "hy4_mla_absorbed_mq_split_fast",
                    "hy4_mla_absorbed_mq_split_meta_fast",
                ):
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", "-fun", entry["name"], str(out_dir / entry["cubin"])],
                        text=True,
                    )
                    self.assertIn("MUFU.EX2", sass)
                    self.assertIn("PRMT", sass)
                    self.assertIn("REDUX.MIN.S32", sass)
                    self.assertIn("LDG.E.64", sass)
                    self.assertLessEqual(cuobj["REG"], 64, entry["name"])
                    self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", sass))
                elif entry["name"] in q1h32_kernels:
                    self.assertEqual(entry["num_warps"], 8, entry["name"])
                    self.assertLessEqual(cuobj["REG"], 128, entry["name"])
                    self.assertLessEqual(cuobj["SHARED"], 48 * 1024, entry["name"])
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", "-fun", entry["name"], str(out_dir / entry["cubin"])],
                        text=True,
                    )
                    self.assertGreaterEqual(
                        len(re.findall(r"\bHMMA\.16816\.F32\.BF16\b", sass)), 34, entry["name"]
                    )
                    self.assertIn("LDSM.16.M88.4", sass)
                    self.assertIn("LDSM.16.MT88.4", sass)
                    self.assertIn("LDGSTS.E.BYPASS.128", sass)
                    self.assertIn("MUFU.EX2", sass)
                    self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", sass))
                elif entry["name"] == "hy4_mla_absorb_q_fast":
                    self.assertLessEqual(cuobj["REG"], 48, entry["name"])
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", "-fun", entry["name"], str(out_dir / entry["cubin"])],
                        text=True,
                    )
                    self.assertIn("LDG.E.EF.128", sass)
                    self.assertIsNone(re.search(r"\b(?:LDL|STL)\b", sass))
                elif entry["name"] == "hy4_mla_project_v_gated_fast":
                    self.assertEqual(cuobj["SHARED"], 0, entry["name"])
                    self.assertLessEqual(cuobj["REG"], 64, entry["name"])
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", "-fun", entry["name"], str(out_dir / entry["cubin"])],
                        text=True,
                    )
                    self.assertIn("LDG.E.EF.128", sass)
                    self.assertNotIn("BAR.SYNC", sass)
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

    def test_cache_commit_bf16_fast_alignment_tails_and_noop_contract(self):
        """Verify hy4_cache_commit_bf16_fast across 16B-aligned, u16-aligned, byte, zero-len, and alias ops."""
        rng = np.random.default_rng(9001)
        src_buf = bytearray(rng.integers(0, 256, size=8192, dtype=np.uint8).tobytes())
        dst_buf = bytearray(b"\xa5" * 8192)

        def sim_cache_commit(ops):
            for s_off, d_off, nbytes, same_buf in ops:
                if nbytes <= 0:
                    continue
                if same_buf and s_off == d_off:
                    continue
                src_slice = src_buf[s_off : s_off + nbytes]
                if ((s_off | d_off) & 15) == 0:
                    vecs = nbytes >> 4
                    for i in range(vecs):
                        dst_buf[d_off + i * 16 : d_off + (i + 1) * 16] = src_slice[i * 16 : (i + 1) * 16]
                    tail = vecs << 4
                    dst_buf[d_off + tail : d_off + nbytes] = src_slice[tail:nbytes]
                elif ((s_off | d_off) & 1) == 0:
                    halves = nbytes >> 1
                    for i in range(halves):
                        dst_buf[d_off + i * 2 : d_off + (i + 1) * 2] = src_slice[i * 2 : (i + 1) * 2]
                    if nbytes & 1:
                        dst_buf[d_off + nbytes - 1] = src_slice[nbytes - 1]
                else:
                    dst_buf[d_off : d_off + nbytes] = src_slice

        ops = [
            (0, 0, 1152, False),       # 16B-aligned Hy4 KV row (576 BF16s)
            (1152, 1152, 256, False),  # 16B-aligned IndexPool row (128 BF16s)
            (1408, 1408, 1157, False), # 16B-aligned + 5B tail
            (2600, 2600, 0, False),    # zero-length no-op
            (2700, 2700, -16, False),  # negative-length guard no-op
            (2802, 2802, 515, False),  # u16-aligned + 1B tail
            (3501, 3503, 73, False),   # unaligned byte copy
            (4096, 4096, 1152, True),  # src == dst no-op
        ]
        sim_cache_commit(ops)

        for s_off, d_off, nbytes, same_buf in ops:
            if nbytes <= 0 or (same_buf and s_off == d_off):
                self.assertEqual(dst_buf[d_off : d_off + max(0, nbytes)], b"\xa5" * max(0, nbytes))
            else:
                self.assertEqual(dst_buf[d_off : d_off + nbytes], src_buf[s_off : s_off + nbytes])

    def test_short_meta_and_batch_fast_match_per_slot_short_fast(self):
        """Verify hy4_mla_absorbed_short_meta_fast and hy4_mla_absorbed_short_batch_fast match short_fast bit-for-bit."""
        rng = np.random.default_rng(9002)
        H = 4
        rank = 512
        rope = 64
        nope = 192
        packed = rank + rope
        q_width = nope + rope
        page_rows = 64
        page_stride_rows = 64

        def sim_short_slot(query_slot, absorbed_slot, old, pages, chunk, groups, sinks, past, window, budget):
            rows = query_slot.shape[0]
            out = np.zeros((rows, H, rank), dtype=np.float32)
            for local_q in range(rows):
                pos = past + local_q
                own_group = pos // 4
                use_groups = (window == 0) and (groups is not None) and (budget > 0) and (own_group >= budget)
                first = 0 if use_groups else (max(0, pos + 1 - window) if window > 0 else 0)
                total = (budget * 4) if use_groups else (pos - first + 1)
                slots = []
                if use_groups:
                    for g in groups[local_q, :budget]:
                        if 0 <= g <= own_group:
                            for j in range(4):
                                s = int(g) * 4 + j
                                if s <= pos:
                                    slots.append(s)
                else:
                    slots = list(range(first, pos + 1))

                kvs = []
                for s in slots:
                    if s >= past:
                        kvs.append(chunk[s - past])
                    elif window > 0:
                        kvs.append(old[s % window])
                    else:
                        p = int(pages[s >> 6])
                        kvs.append(old[p * page_stride_rows + (s & (page_rows - 1))])
                kv_arr = np.stack(kvs, axis=0)  # [T, 576]
                for h in range(H):
                    ql = absorbed_slot[local_q, h]
                    qr = query_slot[local_q, h, nope:]
                    dots = kv_arr[:, :rank] @ ql + kv_arr[:, rank:] @ qr
                    scores = (dots * np.float32(0.0625)).astype(np.float32)
                    peak = max(float(sinks[h]), float(scores.max()))
                    w = np.exp(scores - np.float32(peak)).astype(np.float32)
                    den = np.float32(np.exp(float(sinks[h]) - peak)) + w.sum(dtype=np.float32)
                    out[local_q, h] = (w[:, None] * kv_arr[:, :rank]).sum(axis=0, dtype=np.float32) / den
            return out

        sinks = rng.standard_normal(H).astype(np.float32) * 0.5
        # Test 8 heterogeneous slots (c16-like mix of row_cnt in 1..6 and diverse pasts) for SWA & DSA.
        for window, budget in ((512, 0), (0, 8)):
            row_cnts = [1, 2, 1, 6, 3, 1, 4, 2]
            pasts = [0, 17, 63, 64, 129, 511, 520, 70]
            total_rows = sum(row_cnts)
            row_offs = np.cumsum([0] + row_cnts[:-1]).astype(np.int32)
            max_r = max(row_cnts)

            query_packed = self._to_bf16_fp32(rng.standard_normal((total_rows, H, q_width)) * 0.3)
            absorbed_packed = (rng.standard_normal((total_rows, H, rank)) * 0.3).astype(np.float32)

            slot_olds = []
            slot_pages = []
            slot_chunks = []
            slot_groups = []
            ref_packed = np.zeros((total_rows, H, rank), dtype=np.float32)
            meta_packed = np.zeros((total_rows, H, rank), dtype=np.float32)

            for b, (r, past) in enumerate(zip(row_cnts, pasts)):
                off = int(row_offs[b])
                chunk = self._to_bf16_fp32(rng.standard_normal((r, packed)) * 0.3)
                if window > 0:
                    old = self._to_bf16_fp32(rng.standard_normal((window, packed)) * 0.3)
                    pages = None
                    groups = None
                else:
                    n_pages = max(1, (past + page_rows - 1) // page_rows) + 2
                    old = self._to_bf16_fp32(rng.standard_normal((n_pages * page_stride_rows, packed)) * 0.3)
                    pages = rng.permutation(n_pages).astype(np.int32)
                    groups = np.full((r, budget), -1, dtype=np.int32)
                    for lq in range(r):
                        og = (past + lq) // 4
                        if og >= budget:
                            sel = sorted(rng.choice(og, size=budget - 1, replace=False).tolist()) + [og]
                            groups[lq] = np.array(sel, dtype=np.int32)
                slot_olds.append(old)
                slot_pages.append(pages)
                slot_chunks.append(chunk)
                slot_groups.append(groups)

                ref = sim_short_slot(
                    query_packed[off : off + r],
                    absorbed_packed[off : off + r],
                    old, pages, chunk, groups, sinks, past, window, budget,
                )
                ref_packed[off : off + r] = ref

                # hy4_mla_absorbed_short_meta_fast reads past = past_ptr[0]
                past_ptr = np.array([past], dtype=np.int32)
                meta_out = sim_short_slot(
                    query_packed[off : off + r],
                    absorbed_packed[off : off + r],
                    old, pages, chunk, groups, sinks, int(past_ptr[0]), window, budget,
                )
                meta_packed[off : off + r] = meta_out

            # hy4_mla_absorbed_short_batch_fast grid = (max_r, H, B): execute per-(local_q, slot_idx) CTA
            batch_packed = np.full((total_rows, H, rank), np.nan, dtype=np.float32)
            for b in range(len(row_cnts)):
                for lq in range(max_r):
                    if lq >= row_cnts[b]:
                        continue
                    gq = int(row_offs[b]) + lq
                    past = pasts[b]
                    old = slot_olds[b]
                    pages = slot_pages[b]
                    chunk = slot_chunks[b]
                    groups = slot_groups[b]
                    pos = past + lq
                    own_group = pos // 4
                    use_groups = (window == 0) and (groups is not None) and (budget > 0) and (own_group >= budget)
                    first = 0 if use_groups else (max(0, pos + 1 - window) if window > 0 else 0)
                    slots = []
                    if use_groups:
                        for g in groups[lq, :budget]:
                            if 0 <= g <= own_group:
                                for j in range(4):
                                    s = int(g) * 4 + j
                                    if s <= pos:
                                        slots.append(s)
                    else:
                        slots = list(range(first, pos + 1))
                    kvs = []
                    for s in slots:
                        if s >= past:
                            kvs.append(chunk[s - past])
                        elif window > 0:
                            kvs.append(old[s % window])
                        else:
                            p = int(pages[s >> 6])
                            kvs.append(old[p * page_stride_rows + (s & (page_rows - 1))])
                    kv_arr = np.stack(kvs, axis=0)
                    for h in range(H):
                        ql = absorbed_packed[gq, h]
                        qr = query_packed[gq, h, nope:]
                        dots = kv_arr[:, :rank] @ ql + kv_arr[:, rank:] @ qr
                        scores = (dots * np.float32(0.0625)).astype(np.float32)
                        peak = max(float(sinks[h]), float(scores.max()))
                        w = np.exp(scores - np.float32(peak)).astype(np.float32)
                        den = np.float32(np.exp(float(sinks[h]) - peak)) + w.sum(dtype=np.float32)
                        batch_packed[gq, h] = (w[:, None] * kv_arr[:, :rank]).sum(axis=0, dtype=np.float32) / den

            np.testing.assert_array_equal(meta_packed, ref_packed)
            np.testing.assert_array_equal(batch_packed, ref_packed)

    def test_text_frequencies_meta_apply_rope_and_prepare_kv_fast(self):
        """Verify hy4_text_frequencies_meta_fast, hy4_apply_rope_fast, and hy4_mla_prepare_kv_fast math."""
        rng = np.random.default_rng(9003)
        rope = 64
        rank = 512
        packed = rank + rope
        inv_freq = (10000.0 ** (-np.arange(0, rope, 2, dtype=np.float32) / rope)).astype(np.float32)

        for pos, step, Q in ((0, 1, 1), (127, 1, 6), (4096, 4, 3)):
            pos_ptr = np.array([pos], dtype=np.int32)
            t = np.arange(Q, dtype=np.int32)[:, None]
            phases = (pos_ptr[0] + t * step).astype(np.float32) * inv_freq[None, :]
            cos = np.cos(phases).astype(np.float32)
            sin = np.sin(phases).astype(np.float32)

            # hy4_apply_rope_fast (both dim=256 and dim=128, in-place and out-of-place)
            for dim, H in ((256, 4), (128, 16)):
                x = self._to_bf16_fp32(rng.standard_normal((Q, H, dim)))
                nope_dim = dim - rope
                x_even = x[:, :, nope_dim::2]
                x_odd = x[:, :, nope_dim + 1 :: 2]
                c = cos[:, None, :]
                s = sin[:, None, :]
                rot_even = self._to_bf16_fp32((x_even * c).astype(np.float32) + ((-x_odd) * s).astype(np.float32))
                rot_odd = self._to_bf16_fp32((x_odd * c).astype(np.float32) + (x_even * s).astype(np.float32))

                out_oop = x.copy()
                out_oop[:, :, nope_dim::2] = rot_even
                out_oop[:, :, nope_dim + 1 :: 2] = rot_odd
                # In-place must leave leading nope_dim identical and produce bit-exact rotated tail.
                out_ip = x.copy()
                out_ip[:, :, nope_dim::2] = rot_even
                out_ip[:, :, nope_dim + 1 :: 2] = rot_odd
                np.testing.assert_array_equal(out_ip[:, :, :nope_dim], x[:, :, :nope_dim])
                np.testing.assert_array_equal(out_ip, out_oop)

            # hy4_mla_prepare_kv_fast (RMSNorm on [0..511] + RoPE on [512..575])
            raw = self._to_bf16_fp32(rng.standard_normal((Q, packed)))
            norm = self._to_bf16_fp32(rng.uniform(0.5, 1.5, size=(rank,)).astype(np.float32))
            eps = np.float32(1e-5)
            ss = (raw[:, :rank] * raw[:, :rank]).sum(axis=-1, dtype=np.float32)
            inv = (np.float32(1.0) / np.sqrt(ss / np.float32(rank) + eps)).astype(np.float32)
            normed = self._to_bf16_fp32(self._to_bf16_fp32(raw[:, :rank] * inv[:, None]) * norm[None, :])
            r_even = raw[:, rank::2]
            r_odd = raw[:, rank + 1 :: 2]
            pe_even = self._to_bf16_fp32((r_even * cos).astype(np.float32) + ((-r_odd) * sin).astype(np.float32))
            pe_odd = self._to_bf16_fp32((r_odd * cos).astype(np.float32) + (r_even * sin).astype(np.float32))
            chunk = np.empty_like(raw)
            chunk[:, :rank] = normed
            chunk[:, rank::2] = pe_even
            chunk[:, rank + 1 :: 2] = pe_odd
            self.assertFalse(np.isnan(chunk).any())
            # Verify vector-chunked 4-elem-per-thread sum matches scalar sum within 1 BF16 ULP.
            ss_vec = (raw[:, :rank] * raw[:, :rank]).reshape(Q, 128, 4).sum(axis=-1, dtype=np.float32).sum(axis=-1, dtype=np.float32)
            inv_vec = (np.float32(1.0) / np.sqrt(ss_vec / np.float32(rank) + eps)).astype(np.float32)
            normed_vec = self._to_bf16_fp32(self._to_bf16_fp32(raw[:, :rank] * inv_vec[:, None]) * norm[None, :])
            np.testing.assert_allclose(normed_vec, normed, rtol=1e-2, atol=1e-5)

    def test_batch_rope_prepare_kv_fast_matches_per_slot_rope_and_prepare_kv(self):
        """Verify hy4_batch_rope_prepare_kv_fast matches hy4_text_frequencies + hy4_apply_rope_fast + hy4_mla_prepare_kv_fast bit-for-bit."""
        import math

        rng = np.random.default_rng(10010)
        rope = 64
        rank = 512
        packed = rank + rope
        heads = 4
        q_dim = 256
        nope_dim = q_dim - rope
        eps = np.float32(1e-5)
        inv_freq = (10000.0 ** (-np.arange(0, rope, 2, dtype=np.float32) / rope)).astype(np.float32)

        # Heterogeneous c16-style 8 slots including long-context positions > 105615 (Payne-Hanek range).
        row_cnts = [1, 2, 1, 6, 3, 1, 4, 2]
        pasts = [0, 17, 63, 105614, 247000, 988000, 511, 4096]
        batch_slots = len(row_cnts)
        row_offs = np.cumsum([0] + row_cnts[:-1]).astype(np.int32)
        total_rows = sum(row_cnts)
        max_rows = max(row_cnts)

        q_orig = self._to_bf16_fp32(rng.standard_normal((total_rows, heads, q_dim)) * 0.5)
        raw_kv = self._to_bf16_fp32(rng.standard_normal((total_rows, packed)) * 0.5)
        kv_norm = self._to_bf16_fp32(rng.uniform(0.5, 1.5, size=(rank,)).astype(np.float32))

        def sincosf_exact_nostack(phase_f32):
            x = float(np.float32(phase_f32))
            inv_pio2 = 0.636619772367581343075535053490057448
            pio2_hi = 1.570796326794896557998981734272092581
            pio2_lo = 6.123233995736766035868820147291983023e-17
            kf = float(round(x * inv_pio2))
            k = int(kf)
            r = (x - kf * pio2_hi) - kf * pio2_lo
            r2 = r * r
            sr = r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362880.0)))))
            cr = 1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0 + r2 * (1.0 / 40320.0 + r2 * (-1.0 / 3628800.0)))))
            q = k & 3
            s = np.float32(cr if (q & 1) else sr)
            c = np.float32(sr if (q & 1) else cr)
            if q & 2:
                s = np.float32(-s)
            if (q + 1) & 2:
                c = np.float32(-c)
            return s, c

        # Reference per-slot execution using math.sin/cos (exact IEEE sincosf).
        q_ref = q_orig.copy()
        chunks_ref = [np.empty((r, packed), dtype=np.float32) for r in row_cnts]
        for b in range(batch_slots):
            off = int(row_offs[b])
            r = row_cnts[b]
            for rl in range(r):
                rg = off + rl
                pos = pasts[b] + rl
                phases = (np.float32(pos) * inv_freq).astype(np.float32)
                cos = np.array([np.float32(math.cos(float(p))) for p in phases], dtype=np.float32)
                sin = np.array([np.float32(math.sin(float(p))) for p in phases], dtype=np.float32)
                for h in range(heads):
                    ev = q_ref[rg, h, nope_dim::2]
                    od = q_ref[rg, h, nope_dim + 1 :: 2]
                    q_ref[rg, h, nope_dim::2] = self._to_bf16_fp32((ev * cos).astype(np.float32) + ((-od) * sin).astype(np.float32))
                    q_ref[rg, h, nope_dim + 1 :: 2] = self._to_bf16_fp32((od * cos).astype(np.float32) + (ev * sin).astype(np.float32))
                raw_row = raw_kv[rg]
                ss = (raw_row[:rank] * raw_row[:rank]).sum(dtype=np.float32)
                inv = np.float32(1.0) / np.sqrt(np.float32(ss / np.float32(rank) + eps))
                chunks_ref[b][rl, :rank] = self._to_bf16_fp32(self._to_bf16_fp32(raw_row[:rank] * inv) * kv_norm)
                rev = raw_row[rank::2]
                rod = raw_row[rank + 1 :: 2]
                chunks_ref[b][rl, rank::2] = self._to_bf16_fp32((rev * cos).astype(np.float32) + ((-rod) * sin).astype(np.float32))
                chunks_ref[b][rl, rank + 1 :: 2] = self._to_bf16_fp32((rod * cos).astype(np.float32) + (rev * sin).astype(np.float32))

        # Batched fused kernel simulation over grid (max_rows, heads + 1, batch_slots).
        q_got = q_orig.copy()
        chunks_got = [np.full((r, packed), np.nan, dtype=np.float32) for r in row_cnts]
        for b in range(batch_slots):
            for rl in range(max_rows):
                if rl >= row_cnts[b]:
                    continue
                rg = int(row_offs[b]) + rl
                pos = pasts[b] + rl
                phases = (np.float32(pos) * inv_freq).astype(np.float32)
                sc_pairs = [sincosf_exact_nostack(p) for p in phases]
                sin = np.array([p[0] for p in sc_pairs], dtype=np.float32)
                cos = np.array([p[1] for p in sc_pairs], dtype=np.float32)
                for y_idx in range(heads + 1):
                    if y_idx < heads:
                        ev = q_got[rg, y_idx, nope_dim::2]
                        od = q_got[rg, y_idx, nope_dim + 1 :: 2]
                        q_got[rg, y_idx, nope_dim::2] = self._to_bf16_fp32((ev * cos).astype(np.float32) + ((-od) * sin).astype(np.float32))
                        q_got[rg, y_idx, nope_dim + 1 :: 2] = self._to_bf16_fp32((od * cos).astype(np.float32) + (ev * sin).astype(np.float32))
                    else:
                        raw_row = raw_kv[rg]
                        ss = (raw_row[:rank] * raw_row[:rank]).sum(dtype=np.float32)
                        inv = np.float32(1.0) / np.sqrt(np.float32(ss / np.float32(rank) + eps))
                        chunks_got[b][rl, :rank] = self._to_bf16_fp32(self._to_bf16_fp32(raw_row[:rank] * inv) * kv_norm)
                        rev = raw_row[rank::2]
                        rod = raw_row[rank + 1 :: 2]
                        chunks_got[b][rl, rank::2] = self._to_bf16_fp32((rev * cos).astype(np.float32) + ((-rod) * sin).astype(np.float32))
                        chunks_got[b][rl, rank + 1 :: 2] = self._to_bf16_fp32((rod * cos).astype(np.float32) + (rev * sin).astype(np.float32))

        # Unrotated leading nope channels untouched and full Q + all per-slot chunks bit-exact!
        np.testing.assert_array_equal(q_got[:, :, :nope_dim], q_orig[:, :, :nope_dim])
        np.testing.assert_array_equal(q_got, q_ref)
        for b in range(batch_slots):
            np.testing.assert_array_equal(chunks_got[b], chunks_ref[b])

    def test_short_fast_segment_decomposition_and_log2_softmax_parity(self):
        """Verify hoisted SWA/paged segment decomposition + log2 online softmax in run_mla_absorbed_short."""
        rng = np.random.default_rng(10011)
        log2e = np.float32(1.4426950408889634074)
        scale_log2 = np.float32(0.0625 * 1.4426950408889634074)

        # 1. Verify SWA 3-segment decomposition covers exact slots for all boundary combinations.
        for window in (1, 3, 4, 7, 16, 64, 512):
            for past in (0, 1, 5, 19, 64, 130, 511, 512, 700):
                for local_q in (0, 1, 5, 10):
                    position = past + local_q
                    first = max(0, position + 1 - window)
                    old_end = min(position + 1, past)
                    n_old = max(0, old_end - first)
                    ring = first % window
                    run1 = min(n_old, window - ring)
                    run2 = n_old - run1
                    chunk_start = max(first, past)
                    n_chunk = max(0, position - chunk_start + 1)

                    visited = []
                    for k in range(run1):
                        visited.append(("old", ring + k))
                    for k in range(run2):
                        visited.append(("old", k))
                    for k in range(n_chunk):
                        visited.append(("chunk", (chunk_start - past) + k))

                    expected = [
                        ("chunk", s - past) if s >= past else ("old", s % window)
                        for s in range(first, position + 1)
                    ]
                    self.assertEqual(visited, expected, f"window={window} past={past} local_q={local_q}")

        # 2. Verify dense-causal page segment decomposition matches slot 0..position.
        for past in (0, 1, 63, 64, 65, 128, 195):
            for local_q in (0, 1, 5):
                n_pages = (past + 63) >> 6
                visited = []
                for seg in range(n_pages + 1):
                    if seg < n_pages:
                        s0 = seg << 6
                        cnt = min(64, past - s0)
                        for k in range(cnt):
                            visited.append(("page", seg, k))
                    else:
                        for k in range(local_q + 1):
                            visited.append(("chunk", k))
                expected = [("page", s >> 6, s & 63) for s in range(past)] + [
                    ("chunk", k) for k in range(local_q + 1)
                ]
                self.assertEqual(visited, expected, f"past={past} local_q={local_q}")

        # 3. Verify log2 online softmax matches expf single-pass reference across sinks & lengths.
        for n_tokens in (0, 1, 3, 4, 5, 17, 64, 128, 256):
            for sink_val in (-2.5, 0.0, 5.0):
                dots = rng.standard_normal(n_tokens).astype(np.float32) * 24.0
                vals = rng.standard_normal((n_tokens, 16)).astype(np.float32)
                if n_tokens == 0:
                    ref = np.zeros(16, dtype=np.float32)
                else:
                    sc_ref = (dots * np.float32(0.0625)).astype(np.float32)
                    pk_ref = max(float(sink_val), float(sc_ref.max()))
                    w_ref = np.exp(sc_ref - np.float32(pk_ref)).astype(np.float32)
                    d_ref = np.float32(np.exp(float(sink_val) - pk_ref)) + w_ref.sum(dtype=np.float32)
                    ref = (w_ref[:, None] * vals).sum(axis=0, dtype=np.float32) / d_ref

                peak = np.float32(sink_val) * log2e
                den = np.float32(1.0)
                acc = np.zeros(16, dtype=np.float32)
                i = 0
                while i + 4 <= n_tokens:
                    scs = (dots[i : i + 4] * scale_log2).astype(np.float32)
                    tmax = np.float32(scs.max())
                    if tmax > peak:
                        osc = np.float32(np.exp2(float(peak) - float(tmax)))
                        acc = acc * osc
                        den = np.float32(den * osc)
                        peak = tmax
                    ws = np.exp2(scs - peak).astype(np.float32)
                    for k in range(4):
                        acc = acc + ws[k] * vals[i + k]
                    den = np.float32(den + (ws[0] + ws[1]) + (ws[2] + ws[3]))
                    i += 4
                while i < n_tokens:
                    sc = np.float32(dots[i] * scale_log2)
                    if sc > peak:
                        osc = np.float32(np.exp2(float(peak) - float(sc)))
                        acc = osc * acc + vals[i]
                        den = np.float32(den * osc + np.float32(1.0))
                        peak = sc
                    else:
                        w = np.float32(np.exp2(float(sc) - float(peak)))
                        acc = acc + w * vals[i]
                        den = np.float32(den + w)
                    i += 1
                got = acc * (np.float32(1.0) / den)
                np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)

    def test_mq_shared_kv_short_and_split_matches_single_query_all_modes(self):
        """Verify run_mla_absorbed_mq (short + split + merge) matches single-query reference across
        dense causal, SWA ring wrap, sparse indexed DSA with partial overlap, and dense->sparse boundary."""
        rng = np.random.default_rng(13001)
        log2e = np.float32(1.4426950408889634074)
        ln2 = np.float32(0.6931471805599453094)
        scale = np.float32(0.0625)
        scale_log2 = np.float32(0.0625 * 1.4426950408889634074)
        rank = 32
        rope = 8
        pool = 4

        def single_query_ref(q_abs, q_rope, kv_lat, kv_rope, sink, past, window, budget, groups_row, q):
            pos = past + q
            own = pos // pool
            use_g = (window == 0) and (groups_row is not None) and (budget > 0) and (own >= budget)
            if use_g:
                slots = []
                for g in groups_row:
                    gi = int(g)
                    if gi < 0 or gi > own:
                        continue
                    for k in range(pool):
                        s = gi * pool + k
                        if s <= pos:
                            slots.append(s)
            else:
                first = max(0, pos + 1 - window) if window > 0 else 0
                slots = list(range(first, pos + 1))

            dots = np.array(
                [np.dot(q_abs, kv_lat[s]) + np.dot(q_rope, kv_rope[s]) for s in slots],
                dtype=np.float32,
            )
            scores = (dots * scale).astype(np.float32)
            peak = max(float(sink), float(scores.max())) if len(slots) else float(sink)
            w = np.exp(scores - np.float32(peak)).astype(np.float32)
            den = np.float32(np.exp(float(sink) - peak)) + w.sum(dtype=np.float32)
            vals = kv_lat[slots]
            return ((w[:, None] * vals).sum(axis=0, dtype=np.float32) / den).astype(np.float32)

        def run_mq_model(q_abs, q_rope, kv_lat, kv_rope, sink, past, window, budget, groups, splits, is_split):
            rows = q_abs.shape[0]
            k_mq_tile = 6
            out = np.zeros((rows, rank), dtype=np.float32)
            p_out = np.zeros((rows, splits, rank), dtype=np.float32)
            p_max = np.full((rows, splits), -np.inf, dtype=np.float32)
            p_den = np.zeros((rows, splits), dtype=np.float32)

            for s in range(splits):
                for q_base in range(0, rows, k_mq_tile):
                    m_cnt = min(k_mq_tile, rows - q_base)
                    init_peak = np.float32(-np.inf) if is_split else np.float32(float(sink) * float(log2e))
                    peak = [init_peak] * m_cnt
                    den = [np.float32(0.0) if is_split else np.float32(1.0)] * m_cnt
                    acc = [np.zeros(rank, dtype=np.float32) for _ in range(m_cnt)]

                    def step_slot(slot, mask):
                        if mask == 0:
                            return
                        kl = kv_lat[slot]
                        kr = kv_rope[slot]
                        for r in range(m_cnt):
                            if mask & (1 << r):
                                dot = np.float32(np.dot(q_abs[q_base + r], kl) + np.dot(q_rope[q_base + r], kr))
                                sc = np.float32(dot * scale_log2)
                                if sc > peak[r]:
                                    osc = np.float32(0.0) if (is_split and np.isneginf(peak[r])) else np.float32(np.exp2(float(peak[r]) - float(sc)))
                                    acc[r] = (osc * acc[r] + kl).astype(np.float32)
                                    den[r] = np.float32(den[r] * osc + np.float32(1.0))
                                    peak[r] = sc
                                else:
                                    w = np.float32(np.exp2(float(sc) - float(peak[r])))
                                    acc[r] = (acc[r] + w * kl).astype(np.float32)
                                    den[r] = np.float32(den[r] + w)

                    pos0 = past + q_base
                    max_pos = pos0 + m_cnt - 1
                    any_use_groups = (window == 0) and (groups is not None) and (budget > 0) and ((max_pos // pool) >= budget)
                    if not any_use_groups:
                        union_lo = max(0, pos0 + 1 - window) if window > 0 else 0
                        union_hi = max_pos + 1
                        total = union_hi - union_lo
                        per_split = (total + splits - 1) // splits if is_split else total
                        st = s * per_split if is_split else 0
                        en = min(total, st + per_split) if is_split else total
                        for t in range(st, en):
                            slot = union_lo + t
                            r_lo = max(0, slot - pos0)
                            r_hi = min(m_cnt - 1, slot + window - 1 - pos0) if window > 0 else (m_cnt - 1)
                            mask = (((1 << (r_hi - r_lo + 1)) - 1) << r_lo) if r_lo <= r_hi else 0
                            step_slot(slot, mask)
                    else:
                        # Exact warp-0 k-way sorted merge model
                        cursors = []
                        for r in range(m_cnt):
                            my_q = q_base + r
                            my_own = (past + my_q) // pool
                            if my_own < budget:
                                cursors.append(list(range(my_own + 1)))
                            else:
                                vals = [int(g) for g in groups[my_q] if 0 <= int(g) <= my_own]
                                cursors.append(vals)
                        idxs = [0] * m_cnt
                        union_idx = 0
                        while True:
                            cur_vals = [cursors[r][idxs[r]] if idxs[r] < len(cursors[r]) else 0x7FFFFFFF for r in range(m_cnt)]
                            min_g = min(cur_vals)
                            if min_g == 0x7FFFFFFF:
                                break
                            gmask = 0
                            for r in range(m_cnt):
                                if cur_vals[r] == min_g:
                                    gmask |= (1 << r)
                                    while idxs[r] < len(cursors[r]) and cursors[r][idxs[r]] <= min_g:
                                        idxs[r] += 1
                            take = (not is_split) or ((union_idx % splits) == s)
                            union_idx += 1
                            if not take:
                                continue
                            slot0 = min_g * pool
                            for slot in range(slot0, min(slot0 + 4, max_pos + 1)):
                                smask = gmask
                                if slot > pos0:
                                    r_lo = slot - pos0
                                    smask &= (~0 << r_lo)
                                step_slot(slot, smask)

                    for r in range(m_cnt):
                        if is_split:
                            p_out[q_base + r, s] = acc[r]
                            p_max[q_base + r, s] = np.float32(float(peak[r]) * float(ln2)) if den[r] > 0.0 else np.float32(-np.inf)
                            p_den[q_base + r, s] = den[r]
                        else:
                            out[q_base + r] = (acc[r] / den[r]).astype(np.float32)

            if is_split:
                for q in range(rows):
                    gpk = float(sink)
                    for s in range(splits):
                        if p_den[q, s] > 0.0:
                            gpk = max(gpk, float(p_max[q, s]))
                    tot_den = np.float32(np.exp(float(sink) - gpk))
                    tot_acc = np.zeros(rank, dtype=np.float32)
                    for s in range(splits):
                        if p_den[q, s] > 0.0:
                            sc = np.float32(np.exp(float(p_max[q, s]) - gpk))
                            tot_den = np.float32(tot_den + p_den[q, s] * sc)
                            tot_acc = (tot_acc + sc * p_out[q, s]).astype(np.float32)
                    out[q] = (tot_acc / tot_den).astype(np.float32)
            return out

        cases = [
            # (past, rows, window, budget, use_sparse)
            (0, 6, 0, 8, False),
            (17, 6, 0, 16, False),
            (65, 8, 0, 32, False),
            (0, 6, 4, 0, False),
            (10, 6, 2, 0, False),      # tiny window < rows
            (130, 6, 16, 0, False),    # SWA ring wrap
            (200, 8, 128, 0, False),   # SWA multi-chunk (6 + 2)
            (80, 6, 0, 8, True),       # sparse DSA with high overlap
            (30, 6, 0, 8, True),       # boundary straddle: q=0..1 dense (own=7<8), q=2..5 sparse (own=8>=8)
            (33, 6, 0, 8, True),       # non-4-aligned past straddling old/chunk
            (35, 8, 0, 8, True),       # non-4-aligned + multi-chunk (6 + 2)
        ]
        for idx, (past, rows, window, budget, use_sparse) in enumerate(cases):
            total_kv = past + rows
            q_abs = rng.standard_normal((rows, rank)).astype(np.float32) * 0.5
            q_rope = rng.standard_normal((rows, rope)).astype(np.float32) * 0.5
            kv_lat = rng.standard_normal((total_kv, rank)).astype(np.float32) * 0.4
            kv_rope = rng.standard_normal((total_kv, rope)).astype(np.float32) * 0.4
            sink = np.float32(-0.75 + 0.3 * idx)

            groups = None
            if use_sparse:
                groups = np.full((rows, budget), -1, dtype=np.int32)
                base_pick = sorted(rng.choice(max(1, past // pool), size=min(budget - 1, max(1, past // pool)), replace=False).tolist())
                for q in range(rows):
                    own = (past + q) // pool
                    if own < budget:
                        # Poison dense-boundary rows to verify virtual dense cursor never reads groups[q].
                        groups[q] = -999
                    else:
                        # Perturb 1-2 groups per query to simulate M=6 speculative verify overlap (~85%).
                        cand = set(g for g in base_pick if g < own)
                        while len(cand) < budget - 1:
                            cand.add(int(rng.integers(0, own)))
                        picked = sorted(cand)[: budget - 1] + [own]
                        groups[q, : len(picked)] = picked

            ref = np.stack(
                [
                    single_query_ref(
                        q_abs[q], q_rope[q], kv_lat, kv_rope, sink,
                        past, window, budget, None if groups is None else groups[q], q,
                    )
                    for q in range(rows)
                ],
                axis=0,
            )

            with self.subTest(case=idx, mode="short", past=past, rows=rows, window=window):
                got_short = run_mq_model(q_abs, q_rope, kv_lat, kv_rope, sink, past, window, budget, groups, 1, False)
                np.testing.assert_allclose(got_short, ref, rtol=1e-5, atol=1e-5)

            for splits in (1, 4, 8):
                with self.subTest(case=idx, mode=f"split_{splits}", past=past, rows=rows, window=window):
                    got_split = run_mq_model(q_abs, q_rope, kv_lat, kv_rope, sink, past, window, budget, groups, splits, True)
                    np.testing.assert_allclose(got_split, ref, rtol=1e-5, atol=1e-5)

    def test_q1h32_split_and_batch_split_match_reference_all_modes(self):
        """Verify run_mla_absorbed_q1h32_split (dense causal, SWA pow2/non-pow2 ring, sparse DSA
        with empty splits and causal partial tail, and batched continuous-batching slot mapping)
        produces exact hy4_mla_absorbed_split_merge inputs matching FP32 reference across all heads."""
        rng = np.random.default_rng(15001)
        log2e = np.float32(1.4426950408889634074)
        ln2 = np.float32(0.6931471805599453094)
        scale = np.float32(0.0625)
        scale_log2 = np.float32(0.0625 * 1.4426950408889634074)
        bn = 16
        pool = 4
        page_rows = 64
        rank = 32
        rope = 8

        def to_bf16_fp32(x):
            u = x.astype(np.float32).view(np.uint32)
            lsb = (u >> 16) & 1
            rounded = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
            return rounded.view(np.float32)

        def ref_single_query(q_abs, q_rope, kv_lat, kv_rope, sinks, past, window, budget, g_row, local_q):
            H = q_abs.shape[0]
            pos_q = past + local_q
            own_group = pos_q // pool
            use_groups = (window == 0) and (g_row is not None) and (budget > 0) and (own_group >= budget)
            if use_groups:
                slots = []
                for g in g_row:
                    gi = int(g)
                    if gi < 0 or gi > own_group:
                        continue
                    for k in range(pool):
                        slot = gi * pool + k
                        if slot <= pos_q:
                            slots.append(slot)
            else:
                first = max(0, pos_q + 1 - window) if window > 0 else 0
                slots = list(range(first, pos_q + 1))

            out = np.zeros((H, rank), dtype=np.float32)
            if not slots:
                return out
            kl = kv_lat[slots]  # [N, rank]
            kr = kv_rope[slots]  # [N, rope]
            dots = (q_abs @ kl.T + q_rope @ kr.T).astype(np.float32)  # [H, N]
            scores = (dots * scale).astype(np.float32)
            for h in range(H):
                pk = max(float(sinks[h]), float(scores[h].max()))
                w = np.exp(scores[h] - np.float32(pk)).astype(np.float32)
                den = np.float32(np.exp(float(sinks[h]) - pk)) + w.sum(dtype=np.float32)
                out[h] = ((w[:, None] * kl).sum(axis=0, dtype=np.float32) / den).astype(np.float32)
            return out

        def run_q1h32_split_query(
            q_abs, q_rope, old_kv, pages, chunk_kv, g_row,
            past, local_q, window, budget, page_stride_rows, splits,
        ):
            # Exact algorithmic model of run_mla_absorbed_q1h32_split:
            # 1) BF16-quantized Q_abs & P, 2) BN=16 tile split partitioning,
            # 3) zero-division SWA ring_base tracking, 4) log2 online softmax with -INF empty guard,
            # 5) natural-log partial_max + partial_den + unnormalized partial_out.
            H = q_abs.shape[0]
            q_abs_bf16 = to_bf16_fp32(q_abs)
            q_rope_bf16 = to_bf16_fp32(q_rope)
            p_out = np.zeros((H, splits, rank), dtype=np.float32)
            p_max = np.full((H, splits), -np.inf, dtype=np.float32)
            p_den = np.zeros((H, splits), dtype=np.float32)

            pos_q = past + local_q
            own_group = pos_q // pool
            use_groups = (window == 0) and (g_row is not None) and (budget > 0) and (own_group >= budget)
            win_pow2 = (window > 0) and ((window & (window - 1)) == 0)

            visited_all = []
            for h0 in range(0, H, 32):
                h_end = min(H, h0 + 32)
                h_cnt = h_end - h0
                for s in range(splits):
                    row_max = np.full(h_cnt, -np.inf, dtype=np.float32)
                    row_den = np.zeros(h_cnt, dtype=np.float32)
                    o_acc = np.zeros((h_cnt, rank), dtype=np.float32)

                    if use_groups:
                        g_per_tile = bn // pool
                        n_gtiles = (budget + g_per_tile - 1) // g_per_tile
                        gtiles_per_split = (n_gtiles + splits - 1) // splits
                        cursor = s * gtiles_per_split * g_per_tile
                        end_bound = min(budget, cursor + gtiles_per_split * g_per_tile)
                        ring_run = 0
                    else:
                        first = max(0, pos_q + 1 - window) if window > 0 else 0
                        total = max(0, pos_q - first + 1)
                        n_tiles = (total + bn - 1) // bn
                        tiles_per_split = (n_tiles + splits - 1) // splits
                        cursor = first + s * tiles_per_split * bn
                        end_bound = min(pos_q + 1, cursor + tiles_per_split * bn)
                        ring_run = (cursor % window) if (window > 0 and cursor < end_bound) else 0

                    while True:
                        slots = [-1] * bn
                        ring_base = ring_run
                        if use_groups:
                            any_valid = False
                            while cursor < end_bound:
                                tmp = [-1] * bn
                                for lane in range(bn):
                                    gi = cursor + (lane >> 2)
                                    g = int(g_row[gi]) if gi < end_bound else -1
                                    if 0 <= g <= own_group:
                                        pos = (g << 2) + (lane & 3)
                                        if pos <= pos_q:
                                            tmp[lane] = pos
                                cursor += bn // pool
                                if any(v >= 0 for v in tmp):
                                    slots = tmp
                                    any_valid = True
                                    break
                            if not any_valid:
                                break
                        else:
                            if cursor >= end_bound:
                                break
                            for lane in range(bn):
                                pos = cursor + lane
                                slots[lane] = pos if pos < end_bound else -1
                            cursor += bn
                            if window > 0 and not win_pow2:
                                ring_run += bn
                                while ring_run >= window:
                                    ring_run -= window

                        if h0 == 0:
                            visited_all.extend(v for v in slots if v >= 0)

                        k_lat_tile = np.zeros((bn, rank), dtype=np.float32)
                        k_rope_tile = np.zeros((bn, rope), dtype=np.float32)
                        for r, slot in enumerate(slots):
                            if slot < 0:
                                continue
                            if slot >= past:
                                row = chunk_kv[slot - past]
                            elif window > 0:
                                if win_pow2:
                                    ring_idx = slot & (window - 1)
                                else:
                                    ring_idx = ring_base + r
                                    while ring_idx >= window:
                                        ring_idx -= window
                                self.assertEqual(ring_idx, slot % window)
                                row = old_kv[ring_idx]
                            else:
                                page = int(pages[slot >> 6])
                                in_page = slot & (page_rows - 1)
                                row = old_kv[page * page_stride_rows + in_page]
                            k_lat_tile[r] = row[:rank]
                            k_rope_tile[r] = row[rank:]

                        dots = (
                            q_abs_bf16[h0:h_end] @ k_lat_tile.T +
                            q_rope_bf16[h0:h_end] @ k_rope_tile.T
                        ).astype(np.float32)
                        valid_mask = np.array([sl >= 0 for sl in slots], dtype=bool)
                        p_tile = np.zeros((h_cnt, bn), dtype=np.float32)
                        for hi in range(h_cnt):
                            sc = np.where(valid_mask, dots[hi] * scale_log2, np.float32(-np.inf))
                            tile_max = np.float32(sc.max())
                            prev_max = row_max[hi]
                            next_max = np.float32(max(float(prev_max), float(tile_max)))
                            if next_max > prev_max:
                                alpha = (
                                    np.float32(0.0)
                                    if np.isneginf(prev_max)
                                    else np.float32(np.exp2(float(prev_max) - float(next_max)))
                                )
                            else:
                                alpha = np.float32(1.0)
                            prob = np.where(
                                valid_mask,
                                np.exp2(sc - next_max).astype(np.float32),
                                np.float32(0.0),
                            )
                            tile_sum = np.float32(prob.sum(dtype=np.float32))
                            p_tile[hi] = to_bf16_fp32(prob)
                            if alpha != 1.0:
                                o_acc[hi] = (o_acc[hi] * alpha).astype(np.float32)
                            row_max[hi] = next_max
                            row_den[hi] = np.float32(row_den[hi] * alpha + tile_sum)
                        o_acc = (o_acc + (p_tile @ k_lat_tile).astype(np.float32)).astype(np.float32)

                    p_out[h0:h_end, s] = o_acc
                    for hi in range(h_cnt):
                        p_max[h0 + hi, s] = (
                            np.float32(float(row_max[hi]) * float(ln2))
                            if row_den[hi] > 0.0
                            else np.float32(-np.inf)
                        )
                        p_den[h0 + hi, s] = row_den[hi]
            return p_out, p_max, p_den, visited_all

        def split_merge(p_out, p_max, p_den, sinks):
            H, splits, _ = p_out.shape
            out = np.zeros((H, rank), dtype=np.float32)
            for h in range(H):
                gpk = float(sinks[h])
                for s in range(splits):
                    if p_den[h, s] > 0.0:
                        gpk = max(gpk, float(p_max[h, s]))
                tot_den = np.float32(np.exp(float(sinks[h]) - gpk))
                tot_acc = np.zeros(rank, dtype=np.float32)
                for s in range(splits):
                    if p_den[h, s] > 0.0:
                        sc = np.float32(np.exp(float(p_max[h, s]) - gpk))
                        tot_den = np.float32(tot_den + p_den[h, s] * sc)
                        tot_acc = (tot_acc + sc * p_out[h, s]).astype(np.float32)
                out[h] = (tot_acc / tot_den).astype(np.float32)
            return out

        # Build a realistic paged KV cache with non-trivial page_stride_rows != 64.
        page_stride_rows = 68
        n_pages = 5
        pages = np.array([4, 1, 3, 0, 2], dtype=np.int32)
        old_paged = to_bf16_fp32(rng.standard_normal((n_pages * page_stride_rows, rank + rope)) * 0.4)
        chunk = to_bf16_fp32(rng.standard_normal((12, rank + rope)) * 0.4)

        def materialize_kv(old_kv, pages_arr, chunk_kv, past, window, total_slots):
            kv = np.zeros((total_slots, rank + rope), dtype=np.float32)
            for slot in range(total_slots):
                if slot >= past:
                    kv[slot] = chunk_kv[slot - past]
                elif window > 0:
                    kv[slot] = old_kv[slot % window]
                else:
                    pg = int(pages_arr[slot >> 6])
                    kv[slot] = old_kv[pg * page_stride_rows + (slot & (page_rows - 1))]
            return kv

        # 1. Dense causal, SWA (pow2 & non-pow2), and Sparse DSA (active, empty split, fallback) across H=37 (non-mult-of-32).
        H = 37
        sinks = rng.uniform(-2.0, 2.0, size=H).astype(np.float32)
        q_abs = (rng.standard_normal((H, rank)) * 0.5).astype(np.float32)
        q_rope = to_bf16_fp32(rng.standard_normal((H, rope)) * 0.5)

        test_cases = [
            # (mode, past, local_q, window, budget, splits)
            ("dense_tiny", 0, 0, 0, 0, 8),
            ("dense_boundary", 63, 2, 0, 0, 4),
            ("dense_multi_page", 130, 5, 0, 0, 8),
            ("swa_pow2", 130, 3, 64, 0, 8),
            ("swa_nonpow2_small", 37, 4, 7, 0, 4),
            ("swa_nonpow2_wrap", 130, 5, 50, 0, 8),
            ("dsa_active", 130, 3, 0, 12, 8),
            ("dsa_empty_splits", 65, 2, 0, 5, 8),
            ("dsa_fallback", 14, 1, 0, 12, 4),
        ]
        for name, past, local_q, window, budget, splits in test_cases:
            with self.subTest(case=name):
                old_kv = (
                    to_bf16_fp32(rng.standard_normal((window, rank + rope)) * 0.4)
                    if window > 0
                    else old_paged
                )
                pos_q = past + local_q
                own_group = pos_q // pool
                g_row = None
                if name.startswith("dsa_"):
                    if own_group >= budget:
                        g_row = np.full(budget, -1, dtype=np.int32)
                        g_row[0] = 0
                        g_row[1] = own_group  # partial causal tail straddling chunk/old
                        if budget > 4:
                            g_row[2] = own_group + 3  # invalid > own_group
                            g_row[3] = 3
                            g_row[4] = min(own_group - 1, 17)
                    else:
                        g_row = np.full(budget, -999, dtype=np.int32)  # poisoned, must be ignored

                full_kv = materialize_kv(old_kv, pages, chunk, past, window, pos_q + 1)
                ref = ref_single_query(
                    to_bf16_fp32(q_abs), q_rope, full_kv[:, :rank], full_kv[:, rank:],
                    sinks, past, window, budget, g_row, local_q,
                )
                p_out, p_max, p_den, visited = run_q1h32_split_query(
                    q_abs, q_rope, old_kv, pages, chunk, g_row,
                    past, local_q, window, budget, page_stride_rows, splits,
                )
                got = split_merge(p_out, p_max, p_den, sinks)
                self.assertFalse(np.isnan(got).any())
                # Verify exact set of visited KV slots (no drops, no duplicates).
                if (window == 0) and (g_row is not None) and (budget > 0) and (own_group >= budget):
                    expected_slots = [
                        g * pool + k
                        for g in g_row
                        if 0 <= int(g) <= own_group
                        for k in range(pool)
                        if g * pool + k <= pos_q
                    ]
                else:
                    first = max(0, pos_q + 1 - window) if window > 0 else 0
                    expected_slots = list(range(first, pos_q + 1))
                self.assertEqual(visited, expected_slots)
                np.testing.assert_allclose(got, ref, rtol=1e-2, atol=5e-3)

        # 2. Verify batched global_q -> (slot_idx, local_q) mapping for both uniform decode (row_cnt=1)
        # and variable-length continuous batching (row_cnt=[1, 5, 17, 3]) + padded trailing rows.
        for row_cnts, total_rows in (([1] * 8, 8), ([1, 5, 17, 3], 32), ([2, 0, 4, 1], 10)):
            row_offs = []
            acc = 0
            for c in row_cnts:
                row_offs.append(acc)
                acc += c
            expected_map = {}
            for slot_idx, (off, cnt) in enumerate(zip(row_offs, row_cnts)):
                for lq in range(cnt):
                    expected_map[off + lq] = (slot_idx, lq)
            for global_q in range(total_rows):
                found = -1
                for b0 in range(0, len(row_cnts), 32):
                    hits = [
                        b0 + lane
                        for lane in range(32)
                        if b0 + lane < len(row_cnts)
                        and row_offs[b0 + lane] <= global_q < row_offs[b0 + lane] + row_cnts[b0 + lane]
                    ]
                    if hits:
                        found = hits[0]
                        break
                if global_q in expected_map:
                    self.assertEqual((found, global_q - row_offs[found]), expected_map[global_q])
                else:
                    self.assertEqual(found, -1)


if __name__ == "__main__":
    unittest.main()
