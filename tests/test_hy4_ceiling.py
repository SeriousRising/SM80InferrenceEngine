"""CPU-only dimensional and negative witnesses for Hy4 ceiling evidence."""

import contextlib
import copy
import gzip
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from test_bench_hy4 import FixtureCodec, LocalService, sampling_fixture

from experiments.hy4 import ceiling as c
from experiments.hy4 import physical as p
from experiments.hy4 import traffic as t

b = c.bench
REAL_CAL = ROOT / ".local/hillclimb-hy4/calibration-20261201T213855Z"


def synthetic_cal():
    rates = []
    for rank, speed in ((0, 10.0), (1, 20.0)):
        for kind, rate in (("sm_stream_read_bytes", speed), ("sm_copy_read_plus_write_bytes", speed * 0.9)):
            rates.append({"kind": kind, "rank": rank, "work": 2**29, "peak": 2 * rate, "sustained_175w": rate})
        rates.append(
            {
                "kind": "pinned_h2d_bytes",
                "rank": rank,
                "work": 2**26,
                "peak": 2 * speed / 10,
                "sustained_175w": speed / 10,
            }
        )
    rates.append({"kind": "nvme_direct_qd1", "rank": None, "work": 2**31, "peak": 2.0, "sustained_175w": 1.0})
    return {"rates": rates, "calibration_sha256": "c" * 64}


def event(rid, rank, idx, start, end, read=10**9):
    return {
        "id": f"{rid}/{idx}/{rank}",
        "launch_correlated": True,  # low-level timeline fixture; file ingest always recomputes this
        "kind": "gpu",
        "rank": rank,
        "start_ns": start,
        "end_ns": end,
        "dram_read_bytes": read,
        "dram_write_bytes": 0,
        "l2_read_bytes": 5 * read,
        "l2_write_bytes": 0,
        "work": [[rid, idx, "target"]],
    }


def window(events, ids, **extra):
    return {
        "scope": "decode_rounds",
        "response_ids": ids,
        "complete": True,
        "dropped_events": 0,
        "events": events,
        **extra,
    }


class ArithmeticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inv = t.inventory()

    def test_real_header_inventory_against_independent_math_audit(self):
        inv = self.inv
        self.assertEqual(
            (inv["shards"], inv["tensors"], inv["file_bytes"], inv["tensor_bytes"]),
            (50, 2429, 161078497990, 161078199806),
        )
        src = inv["source_bytes"]
        self.assertEqual(src["host_engram"], 66002574688)
        self.assertEqual((src["vision"], src["draft_confidence"]), (933258720, 6146))
        self.assertEqual(src["vocab_head"], 120832 * 3072 * 2)
        # Three packed matrices, per-group scale bytes and one FP32 global scale per matrix.
        one_expert = 3 * (1536 * 768 + 1536 * 96 + 4)
        self.assertEqual({x["per_expert"] for x in inv["layer_source_bytes"][1:]}, {one_expert})
        self.assertEqual(src["routed_experts"], one_expert * 41 * 512)
        check = t.audit_example(inv)
        self.assertEqual(check["rank_bytes"], [5837158944, 5879065044])
        self.assertAlmostEqual(check["serial_ms_at_audit_1230_GB_s"], 9.525, places=3)
        self.assertAlmostEqual(1000 / check["serial_ms_at_audit_1230_GB_s"], 104.98, places=2)
        self.assertAlmostEqual(check["five_sequential_draft_BF16_head_bytes"] / 1e9, 4.5377, places=4)
        self.assertAlmostEqual(check["five_sequential_draft_W8_hypothetical_bytes"] / 1e9, 2.6842, places=4)
        self.assertAlmostEqual(check["one_W8_head_negative_witness_bytes"] / 1e9, 1.0912, places=4)
        audit = REAL_CAL.parent / "math-audit.md"
        if audit.is_file():
            source = audit.read_text()
            for key in (
                "five_sequential_draft_BF16_head_bytes",
                "five_sequential_draft_W8_hypothetical_bytes",
                "one_W8_head_negative_witness_bytes",
            ):
                self.assertIn(f"{check[key] / 1e9:.4f} GB", source)
            self.assertIn(f"{check['serial_ms_at_audit_1230_GB_s']:.3f} ms", source)
        # The rejected one-head witness cannot produce five sequentially conditioned IDs.
        self.assertGreater(
            check["five_sequential_draft_BF16_head_bytes"], 4 * check["one_W8_head_negative_witness_bytes"]
        )

    def test_same_E_eff_at_different_layers_yields_different_rank_costs(self):
        a, bcounts = [16] * 41, [16] * 41
        a[0], bcounts[-1] = 32, 32
        p0, p1 = t.target_source(self.inv, a, 32, 2), t.target_source(self.inv, bcounts, 32, 2)
        self.assertEqual(sum(a), sum(bcounts))
        self.assertEqual(p0[0]["experts"] - p1[0]["experts"], 16 * 3981324)
        self.assertEqual(p0[1]["experts"] - p1[1]["experts"], -16 * 3981324)
        self.assertLess(sum(r["total"] for r in p0), sum(r["total"] for r in t.target_source(self.inv, a)))
        self.assertIsNone(t.target_source(self.inv, None, 32, 1)[0]["total"])
        with tempfile.TemporaryDirectory() as d:
            x = json.loads(gzip.decompress(t.HEADERS.read_bytes()))
            f = next(iter(x["headers"]))
            x["headers"][f] += " "
            forged = Path(d) / "headers.gz"
            forged.write_bytes(gzip.compress(json.dumps(x).encode()))
            with self.assertRaisesRegex(ValueError, "wrong pinned"):
                t.inventory(forged)

    def test_bf16_SWA_and_indexpool_boundaries_and_actual_verify_width(self):
        short = t.target_cache(31, 1)
        self.assertEqual(sum(r["latent_kv_read_per_query"] for r in short), 42 * 32 * 1152)
        self.assertEqual(sum(r["index_pooled_key_write"] for r in short), 12 * 256)
        self.assertEqual(sum(r["index_scan_per_query"] for r in t.target_cache(2047, 1)), 0)
        row = t.target_cache(1048575, 1)
        self.assertEqual(sum(r["index_scan_per_query"] for r in row), 12 * 262143 * 256)
        self.assertEqual(sum(r["latent_kv_read_per_query"] for r in row), (12 * 2048 + 30 * 512) * 1152)
        self.assertEqual(sum(r["index_score_dot_flops"] for r in row), 12 * 262143 * 2 * 16 * 128)
        two = t.target_cache(2047, 2)
        self.assertEqual(sum(r["index_scan_per_query"] for r in two), 12 * (511 + 512) * 256)
        self.assertEqual(sum(r["index_scan_with_ideal_row_reuse"] for r in two), 12 * 512 * 256)
        self.assertEqual(sum(r["index_token_key_write"] for r in two), 12 * 2 * 256)
        with self.assertRaisesRegex(ValueError, "context"):
            t.target_cache(1048575, 2)

    def test_alternate_splits_conserve_work_and_cannot_use_the_split22_physical_model(self):
        counts = [16] * 41
        weights = [t.target_source(self.inv, counts, 2047, 2, split=s) for s in (21, 22, 23)]
        cache = [t.target_cache(2047, 2, split=s) for s in (21, 22, 23)]
        for partitions in (weights, cache):
            for key in partitions[0][0]:
                self.assertEqual(len({a[key] + b[key] for a, b in partitions}), 1, key)
        self.assertEqual([r[0]["index_token_key_write"] for r in cache], [6*2*256, 7*2*256, 7*2*256])
        self.assertEqual([r[0]["latent_kv_write"] for r in cache], [s*2*1152 for s in (21, 22, 23)])
        for split in (21, 23):
            with self.assertRaisesRegex(ValueError, "calibrated for split 22"):
                c.derive({"service": {"pp_split": split}}, self.inv, {}, {})

    def test_five_head_draft_attribution_respects_the_measured_boundary(self):
        draft = t.draft_source(self.inv, 5, 33)
        self.assertEqual(
            (draft["backbone_calls"], draft["block_rows"], draft["correction_calls"], draft["head_calls"]), (1, 6, 5, 5)
        )
        self.assertEqual(draft["head_bytes"], 5 * 742391808)
        self.assertEqual(draft["latent_kv_read_per_query"], 5 * 1152 * (33 * 6 + 21))
        self.assertEqual(draft["embedding_row_payload"], 5 * 6144)
        row = {
            "index": 0,
            "verify_rows": 2,
            "verification_policy": "batch",
            "target_forward_rows": [2],
            "distinct_experts_L1_L41": [16] * 41,
            "proposed": 5,
            "accepted": 2,
            "emitted": 2,
            "group_id": None,
            "E_eff": 16,
            "next_proposal_count": 0,
        }
        s = {
            "response_id": "r",
            "input_tokens": 33,
            "cached_tokens": 0,
            "trace": {"prefill_proposal_count": 5, "rounds": [row]},
        }
        logical = c.logical_request(self.inv, s, 5, synthetic_cal())
        self.assertEqual(logical["prefill_draft"]["head_calls"], 5)
        self.assertEqual(logical["rounds"][0]["next_draft"]["head_calls"], 0)
        self.assertEqual(logical["rounds"][0]["accepted"], 2)
        self.assertGreater(logical["algorithmic_serial_decode_tok_s"]["peak"], 0)
        row["next_proposal_count"] = None
        logical = c.logical_request(self.inv, s, 5, synthetic_cal())
        self.assertIsNone(logical["rounds"][0]["next_draft"])
        self.assertIsNone(logical["algorithmic_serial_decode_tok_s"])

    def test_serial_q1_repeats_target_weights_and_charges_draft_once(self):
        row = {
            "index": 0,
            "verify_rows": 6,
            "verification_policy": "serial-q1",
            "target_forward_rows": [1] * 6,
            "target_forward_expert_counts_by_layer": [[16] * 41] * 6,
            "distinct_experts_L1_L41": [16] * 41,
            "proposed": 5,
            "accepted": 5,
            "emitted": 6,
            "E_eff": 16,
            "group_id": None,
            "next_proposal_count": 5,
        }

        def calculate(r):
            trace = {"prefill_proposal_count": 5, "rounds": [r]}
            return c.logical_request(
                self.inv, {"response_id": "r", "input_tokens": 2046, "trace": trace}, 5, synthetic_cal()
            )

        serial = calculate(row)["rounds"][0]
        batch = calculate(
            {
                **row,
                "verification_policy": "batch",
                "target_forward_rows": [6],
                "target_forward_expert_counts_by_layer": None,
            }
        )["rounds"][0]
        self.assertEqual([f["past"] for f in serial["target_forwards"]], list(range(2046, 2052)))
        self.assertEqual((serial["next_draft"]["head_calls"], serial["next_draft"]["correction_calls"]), (5, 5))
        for rank in (0, 1):
            s = serial["weight_source_bytes_by_rank"][rank]
            m = batch["weight_source_bytes_by_rank"][rank]
            self.assertEqual(s["experts"], 6 * m["experts"])
            # Six loads of each always-used weight. The index scorer starts only at step 2.
            self.assertGreater(s["nonexpert"], 5 * m["nonexpert"])
            self.assertLess(s["nonexpert"], 6 * m["nonexpert"])
            single = [t.target_cache(i, 1)[rank] for i in range(2046, 2052)]
            cache = serial["logical_cache_bytes_and_flops_by_rank"][rank]
            self.assertEqual(cache, {key: sum(v[key] for v in single) for key in single[0]})
            self.assertGreater(
                cache["index_scan_with_ideal_row_reuse"],
                batch["logical_cache_bytes_and_flops_by_rank"][rank]["index_scan_with_ideal_row_reuse"],
            )
        partial = calculate({**row, "target_forward_expert_counts_by_layer": [None] + [[16] * 41] * 5})
        self.assertIsNone(partial["rounds"][0]["algorithmic_projection"])
        self.assertEqual(partial["rounds"][0]["E_eff"], 16)
        self.assertIn("per-forward routed expert unions", partial["missing"])
        legacy = calculate({**row, "verification_policy": None, "target_forward_rows": None})
        self.assertIsNone(legacy["rounds"][0]["target_forwards"])
        self.assertIsNone(legacy["rounds"][0]["algorithmic_projection"])
        archived = calculate(
            {
                **row,
                "verification_policy": None,
                "target_forward_rows": None,
                "target_forward_expert_counts_by_layer": None,
                "source_bound_verification_policy": "batch",
            }
        )
        inferred = archived["rounds"][0]
        self.assertEqual(inferred["weight_source_bytes_by_rank"], batch["weight_source_bytes_by_rank"])
        self.assertEqual(inferred["target_forwards"][0]["rows"], 6)
        self.assertIn("pinned W8 executable", inferred["target_forwards"][0]["shape_basis"])
        self.assertIsNone(inferred["target_forward_rows"])

        independent = calculate(
            {
                **row,
                "verification_policy": "independent-q1",
                "target_forward_rows": [6],
                "target_forward_expert_counts_by_layer": [[16] * 41],
                "emitted": 1,
                "accepted": 0,
            }
        )
        r = independent["rounds"][0]
        self.assertEqual((r["verify_rows"], r["emitted"], r["accepted"]), (6, 1, 0))
        self.assertEqual(len(r["target_forwards"]), 1)
        (ticket,) = r["target_forwards"]
        self.assertEqual(
            ticket["distinct_expert_inventory_bytes_by_rank"],
            [w["experts"] for w in batch["weight_source_bytes_by_rank"]],
        )
        self.assertIsNone(ticket["operator_weight_pass_counts"])
        self.assertIsNone(r["weight_source_bytes_by_rank"])
        self.assertIsNone(r["algorithmic_projection"])
        self.assertIsNone(independent["algorithmic_serial_decode_tok_s"])
        self.assertEqual((r["next_draft"]["correction_calls"], r["next_draft"]["head_calls"]), (5, 5))
        for rank, ops in enumerate(ticket["logical_query_and_cache_update_bytes_by_rank"]):
            self.assertNotIn("score_write", ops)
            self.assertEqual(
                ops["index_pool_input"], batch["logical_cache_bytes_and_flops_by_rank"][rank]["index_pool_input"]
            )
        incomplete = {**row, "verify_rows": 1, "target_forward_rows": None, "verification_policy": None}
        sample = {"input_tokens": 128, "trace": {"prefill_proposal_count": 5, "rounds": [incomplete]}}
        partial = c.logical_request(self.inv, sample, 5, synthetic_cal(), "independent-q1")
        self.assertIsNone(partial["rounds"][0]["target_forwards"])
        self.assertIsNone(partial["algorithmic_serial_decode_tok_s"])

    def test_separate_and_fused_expert_traffic(self):
        requests = {}
        for rid in ("a", "b"):
            requests[rid] = {
                "rounds": [
                    {
                        "group_id": "pair",
                        "expert_counts_by_layer": [16] * 41,
                        "weight_source_bytes_by_rank": t.target_source(self.inv, [16] * 41),
                    }
                ]
            }
        pair = {"complete": True, "expert_batch": "separate", "response_ids": ["a", "b"], "elapsed_ms": 2.0}
        run = {"decode_groups": {"pair": pair}}
        group = c.expert_groups(self.inv, run, requests)["pair"]
        self.assertEqual(group["expert_source_bytes_by_rank"], [2 * 21 * 16 * 3981324, 2 * 20 * 16 * 3981324])
        self.assertIsNone(group["physical_overlap_from_group_wall"])
        pair.update(expert_batch="fused", distinct_experts_L1_L41=[17] * 41)
        group = c.expert_groups(self.inv, run, requests)["pair"]
        self.assertEqual(group["expert_source_bytes_by_rank"], [21 * 17 * 3981324, 20 * 17 * 3981324])
        pair["complete"] = False
        self.assertIsNone(c.expert_groups(self.inv, run, requests)["pair"]["expert_source_bytes_by_rank"])


class PhysicalTest(unittest.TestCase):
    def test_device_remap_preserves_physical_card_and_peer_direction(self):
        cal = synthetic_cal()
        cal["rates"].append({"rank": 1, "kind": "peer_to_0_bytes", "work": 8192, "peak": 2.0, "sustained_175w": 1.0})
        cal["calibration_device_by_rank"] = [1, 0]
        self.assertEqual(p.probe(cal, 0, "sm_stream_read_bytes")["sustained_175w"], 20.0)
        self.assertEqual(p.probe(cal, 0, "peer_to_1_bytes", work=8192)["sustained_175w"], 1.0)
        self.assertIsNone(p.probe(cal, 1, "peer_to_0_bytes", work=8192))

    def test_serial_vs_witnessed_pair_and_pipeline_fill_and_drain(self):
        dt = 200_000_000
        events = [
            event("a", 0, 0, 0, dt),
            event("a", 1, 0, dt, 2 * dt),
            event("b", 0, 0, dt, 2 * dt),
            event("b", 1, 0, 2 * dt, 3 * dt),
        ]
        claims = {(rid, 0, "target", r) for rid in ("a", "b") for r in (0, 1)}
        groups = {"pair": [("a", 0), ("b", 0)]}

        def calc():
            return p.physical_window(
                synthetic_cal(), window(events, ["a", "b"]), claims, ["b", "a"], "decode_rounds", groups=groups
            )

        paired = calc()
        self.assertEqual(paired["missing"], [])
        self.assertEqual(paired["paired_target_overlap_ns"], {"pair": dt})
        self.assertEqual(paired["cross_rank_overlap_ns"], dt)
        self.assertEqual(paired["rank_counters"][1]["l2_read_bytes"], 10**10)
        self.assertAlmostEqual(paired["calibrated_floor_seconds"]["sustained_175w"], 0.25)
        for i, e in enumerate(events):
            e["start_ns"], e["end_ns"] = i * dt, (i + 1) * dt
        serial = calc()
        self.assertEqual(serial["paired_target_overlap_ns"], {"pair": 0})
        self.assertAlmostEqual(serial["calibrated_floor_seconds"]["sustained_175w"], 0.3)
        self.assertAlmostEqual(serial["calibrated_floor_seconds"]["peak"], 0.15)
        events[2]["start_ns"] -= 1
        partial_overlap = calc()
        self.assertEqual(partial_overlap["cross_rank_overlap_ns"], 1)
        self.assertAlmostEqual(partial_overlap["calibrated_floor_seconds"]["sustained_175w"], 0.3 - 1e-9, places=12)
        events[2]["start_ns"] += 1
        del events[1]["l2_read_bytes"]
        partial = calc()
        self.assertIsNone(partial["calibrated_floor_seconds"])
        self.assertIsNone(partial["rank_counters"][1]["l2_read_bytes"])
        self.assertEqual(partial["rank_counters"][0]["dram_read_bytes"], 2 * 10**9)
        events[1]["start_ns"] = dt // 2
        with self.assertRaisesRegex(ValueError, "dependent ranks"):
            calc()

    def test_unequal_serial_lanes_need_each_q1_on_both_ranks(self):
        dt = 10_000
        shapes = {("a", 0): [1] * 6, ("b", 0): [1, 1]}
        claims = {(rid, idx, "target", rank) for rid, idx in shapes for rank in (0, 1)}
        events = []
        start = 0
        for i in range(6):
            for (rid, _), widths in shapes.items():
                if i >= len(widths):
                    continue
                for rank in (0, 1):
                    tick = start + (rank + int(rid == "b")) * dt
                    e = event(rid, rank, 0, tick, tick + dt, read=1024)
                    e.update(id=e["id"] + f"/{i}", target_forward_index=i, target_forward_rows=1)
                    events.append(e)
            start += (3 if i < 2 else 2) * dt

        def calc():
            return p.physical_window(
                synthetic_cal(),
                window(events, ["a", "b"]),
                claims,
                ["a", "b"],
                "decode_rounds",
                groups={"pair": list(shapes)},
                serial_forwards=shapes,
            )

        good = calc()
        self.assertEqual(good["missing"], [])
        self.assertIsNotNone(good["calibrated_floor_seconds"])
        self.assertEqual(good["paired_target_overlap_ns"]["pair"], 2 * dt)
        self.assertEqual(len(good["serial_forward_coverage"]), (6 + 2) * 2)
        self.assertTrue(all(r["counter_bytes"]["dram_read_bytes"] == 1024 for r in good["serial_forward_coverage"]))
        # Moving A's second Q1 under B's first head violates the native paired-call drain.
        a1 = events[4]
        a1["start_ns"] -= dt
        a1["end_ns"] -= dt
        with self.assertRaisesRegex(ValueError, "paired Q1 iteration"):
            calc()
        a1["start_ns"] += dt
        a1["end_ns"] += dt
        for e in events:
            del e["target_forward_index"], e["target_forward_rows"]
        coarse = calc()
        self.assertIsNone(coarse["calibrated_floor_seconds"])
        self.assertEqual(coarse["paired_target_overlap_ns"]["pair"], 2 * dt)
        self.assertEqual(coarse["rank_counters"], good["rank_counters"])
        self.assertTrue(all(r["counter_bytes"] is None for r in coarse["serial_forward_coverage"]))
        self.assertIn("rank launches for every executed serial-q1 forward", coarse["missing"])

    def test_actual_io_uses_each_cards_size_direction_and_page_state(self):
        nvme = {
            "id": "disk",
            "kind": "nvme_direct_qd1",
            "bytes": 10**9,
            "start_ns": 0,
            "end_ns": 2_000_000_000,
            "direct": True,
            "queue_depth": 1,
        }
        transfer = [
            {
                "id": f"h2d{r}",
                "kind": "pinned_h2d_bytes",
                "rank": r,
                "bytes": 2**26,
                "bytes_per_copy": 2**26,
                "copies": 1,
                "start_ns": 2_000_000_000,
                "end_ns": 2_500_000_000,
            }
            for r in (0, 1)
        ]
        w = window([nvme, *transfer], [], scope="cold_startup", page_cache="cold-observed", complete_io=True)
        calc = lambda: p.physical_window(synthetic_cal(), w, (), [], "cold_startup")
        r = calc()
        self.assertAlmostEqual(r["calibrated_floor_seconds"]["sustained_175w"], 1 + 2**26 / 1e9)
        self.assertEqual(r["transferred_bytes"]["pinned_h2d_bytes/1"], 2**26)
        transfer[1].update(bytes_per_copy=6144, bytes=6144)
        self.assertIsNone(calc()["calibrated_floor_seconds"])
        w["page_cache"] = "unknown"
        self.assertIn("measured initial page-cache state", calc()["missing"])

    @unittest.skipUnless(REAL_CAL.is_dir(), "private VM131 calibration receipts unavailable")
    def test_actual_two_card_175w_calibration_independent_baseline(self):
        cal = p.calibration(REAL_CAL)
        rates = [p.probe(cal, r, "sm_stream_read_bytes") for r in (0, 1)]
        self.assertAlmostEqual(rates[0]["sustained_175w"], 1533.61, places=2)
        self.assertAlmostEqual(rates[1]["sustained_175w"], 1528.54, places=2)
        self.assertAlmostEqual(p.probe(cal, 1, "pinned_h2d_bytes", work=2**26)["sustained_175w"], 1.632, places=3)
        self.assertAlmostEqual(p.probe(cal, None, "nvme_direct_qd1")["sustained_175w"], 1.403, places=3)
        rank_bytes = [5837158944, 5879065044]
        self.assertAlmostEqual(
            1 / sum(n / (r["sustained_175w"] * 1e9) for n, r in zip(rank_bytes, rates)), 130.68, places=2
        )


class EvidenceBridgeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.service = LocalService()
        self.addCleanup(self.service.close)
        self.service.frozen.update(k=0, dfly2_arithmetic=None, device_ordinals=[0, 1], nvtx=True)
        del self.service.frozen["manifests"]["dfly2"]
        self.cal = synthetic_cal()
        self.calibration_patch = mock.patch.object(p, "calibration", return_value=self.cal)
        self.calibration_patch.start()
        self.addCleanup(self.calibration_patch.stop)

    def path(self, name):
        return self.directory / name

    def collect(self, *, serial=False, independent=False):
        service = self.path("frozen.json")
        raw = self.path("raw.json")
        k = 5 if serial or independent else 0
        policy = "independent-q1" if independent else "serial-q1"
        if k:
            self.service.frozen.update(
                k=k,
                verification_policy=policy,
                dfly2_arithmetic="ordered",
                artifacts={"dfly2_cubin": "a" * 64, "dfly2_kernel_manifest": "b" * 64},
            )
            self.service.frozen["manifests"]["dfly2"] = "d" * 64
            if independent:
                self.service.frozen.update(fidelity=True, strict_q1=False, tiled_prefill=False)
        b.write_json(service, self.service.frozen)
        with mock.patch.object(b, "Codec", FixtureCodec):
            self.assertEqual(
                b.main(
                    [
                        "--execute",
                        "--service",
                        str(service),
                        "--tokenizer-dir",
                        ".",
                        "--k",
                        str(k),
                        "--profile",
                        "A",
                        "--cells",
                        "decode-math-t06",
                        "--leg",
                        "control-before",
                        "--output",
                        str(raw),
                    ]
                ),
                0,
            )
        run = b.read_json(raw)
        run["process_epoch"] = "synthetic-boot/731/120"
        b.write_json(raw, run)
        trace = self.path("rounds.jsonl")
        captures = []
        with trace.open("w") as f:
            for wave in run["cells"][0]["waves"]:
                (s,) = wave["samples"]
                rid = s["response_id"]
                ids = s["output_ids"]
                rounds, events = [], []
                stride = 2 if k else 1
                for i, at in enumerate(range(1, len(ids), stride)):
                    emitted = ids[at : at + stride]
                    next_count = k if at + stride < len(ids) else 0
                    accepted = len(emitted) - 1
                    layers = [list(range(16)) for _ in range(41)]
                    rounds.append(
                        {
                            "index": i,
                            "verify_rows": len(emitted),
                            "proposed_ids": emitted[:accepted] + [555] * (k - accepted),
                            "accepted": accepted,
                            "emitted_ids": emitted,
                            "elapsed_ms": 1,
                            "next_proposal_count": next_count,
                            "expert_ids_by_layer": layers,
                        }
                    )
                    widths = [1] * len(emitted) if serial else [len(emitted)]
                    if k:
                        rounds[-1].update(
                            verification_policy=policy,
                            target_forward_rows=widths,
                            target_forward_count=len(widths),
                            target_forward_expert_ids_by_layer=[layers] * len(widths),
                        )
                    start = 1000000 + wave["repetition"] * 10**9 + i * 1000000
                    for forward, width in enumerate(widths):
                        for rank in (0, 1):
                            e = event(rid, rank, i, start, start + 100000, read=1024)
                            if k:
                                e.update(
                                    id=e["id"] + f"/{forward}", target_forward_index=forward, target_forward_rows=width
                                )
                            events.append(e)
                            start += 100000
                    if next_count:
                        draft = event(rid, 1, i, start, start + 100000, read=64)
                        draft.update(id=draft["id"] + "/draft", work=[[rid, i, "draft"]])
                        events.append(draft)
                record = {
                    "schema": "hy4-rounds-v1",
                    "instance_id": run["instance_id"],
                    "response_id": rid,
                    "k": k,
                    "prompt_ids_sha256": s["prompt_ids_sha256"],
                    "output_ids": ids,
                    "prefill_output_ids": ids[:1],
                    "expert_scope": "request",
                    "prefill_proposal_count": k,
                    "nvtx_enabled": True,
                    "sampling": sampling_fixture(s, k),
                    "dfly2_arithmetic": self.service.frozen["dfly2_arithmetic"],
                    "rounds": rounds,
                }
                if k:
                    record["verification_policy"] = policy
                if independent:
                    record.update(
                        target_math="hy4-serving-v1",
                        arithmetic="ordered-fidelity",
                        tiled_prefill=False,
                        strict_q1=False,
                        direct_q1_pack=None,
                    )
                f.write(json.dumps(record) + "\n")
                captures.append(window(events, [rid], cell="decode-math-t06", repetition=wave["repetition"]))
        capture = {
            "schema": "hy4-rank-activity-v1",
            "collector": "synthetic CPU counter fixture",
            "run_id": run["run_id"],
            "instance_id": run["instance_id"],
            "service_sha256": run["service_sha256"],
            "trace_sha256": b.file_digest(trace),
            "hardware_id": run["service"]["hardware_id"],
            "power_limit_w": [175, 175],
            "device_ordinals": [0, 1],
            "calibration_device_by_rank": [0, 1],
            "clock_domain": "common-monotonic-ns",
            "calibration_sha256": self.cal["calibration_sha256"],
            "windows": captures,
        }
        self.publish_source(capture)
        return capture

    def publish_source(self, capture):
        original = self.path("test-export.json")
        raw = {
            key: capture[key]
            for key in (
                "hardware_id",
                "instance_id",
                "power_limit_w",
                "clock_domain",
                "windows",
                "device_ordinals",
                "calibration_device_by_rank",
            )
        }
        raw.update(process_epoch="synthetic-boot/731/120", cuda_apis=[], nvtx_ranges=[])
        for w in raw["windows"]:
            for e in w["events"]:
                rid, idx, phase = e["work"][0]
                a = e["start_ns"] - 100
                cid = 1 + len(raw["cuda_apis"])
                e.update(pid=731, correlation_id=cid, device=e["rank"])
                raw["cuda_apis"].append(
                    {
                        "pid": 731,
                        "correlation_id": cid,
                        "thread_id": 738,
                        "name": "cuLaunchKernel",
                        "start_ns": a,
                        "end_ns": a + 1,
                    }
                )
                label = {
                    "instance_id": raw["instance_id"],
                    "rank": e["rank"],
                    "device": e["device"],
                    "group_id": None,
                    "work": [[rid, idx, "verify" if phase == "target" else "next_proposal"]],
                }
                if "target_forward_index" in e:
                    label.update(
                        target_forward_index=e["target_forward_index"], target_forward_rows=e["target_forward_rows"]
                    )
                raw["nvtx_ranges"].append(
                    {
                        "pid": 731,
                        "thread_id": 738,
                        "domain_id": 0,
                        "event_type": 59,
                        "start_ns": a - 1,
                        "end_ns": a + 2,
                        "text": "hy4.work.v1 " + json.dumps(label),
                    }
                )
        b.write_json(original, raw)
        capture["raw_sources"] = [{"file": original.name, "sha256": b.file_digest(original), "pointer": "/windows"}]

    def analyze(self, with_events=True):
        args = [
            "--calibration",
            "fixture",
            "--run",
            str(self.path("raw.json")),
            "--trace",
            str(self.path("rounds.jsonl")),
            "--output",
            str(self.path("report.json")),
            "--metadata-out",
            str(self.path("meta.json")),
        ]
        if with_events:
            args += ["--events", str(self.path("events.json"))]
        return c.main(args)

    def test_complete_six_wave_proof_round_trips_through_benchmark_analyze(self):
        capture = self.collect()
        b.write_json(self.path("events.json"), capture)
        self.assertEqual(self.analyze(), 0)
        name = "decode-math-t06"
        report = b.read_json(self.path("report.json"))
        self.assertEqual(len(report["physical_windows"][name]), 6)
        self.assertEqual(set(report["records"]), {name})
        record = report["records"][name]["sustained_175w"]
        self.assertAlmostEqual(record["value"], 1 / (1024 / 10e9 + 1024 / 20e9), places=4)
        dest = self.path("qualified.json")
        self.assertEqual(
            b.main(
                [
                    "--analyze",
                    str(self.path("raw.json")),
                    "--trace",
                    str(self.path("rounds.jsonl")),
                    "--metadata",
                    str(self.path("meta.json")),
                    "--output",
                    str(dest),
                ]
            ),
            0,
        )
        checked = b.read_json(dest)
        self.assertIn(name, checked["ceiling_percent"])
        self.assertEqual(checked["summary"][name]["workload_sha256"], record["workload_sha256"])
        self.assertFalse(checked["ceiling_95_qualified"])  # one synthetic workload, no startup or full profile
        self.assertEqual(self.analyze(with_events=False), 0)
        only_rounds = b.read_json(self.path("report.json"))
        self.assertTrue(only_rounds["logical_requests"])
        self.assertEqual(only_rounds["records"], {})
        self.assertEqual(b.read_json(self.path("meta.json"))["ceilings"], {})

    def test_serial_proof_requires_native_forward_ranges_through_benchmark_import(self):
        capture = self.collect(serial=True)
        name = "decode-math-t06"
        b.write_json(self.path("events.json"), capture)
        self.assertEqual(self.analyze(), 0)
        report_path = self.path("report.json")
        report = b.read_json(report_path)
        self.assertEqual(report["records"][name]["peak"]["independent_samples"], 6)
        first = report["physical_windows"][name][0]["serial_forward_coverage"][0]
        self.assertEqual((first["target_forward_rows"], first["counter_bytes"]["dram_read_bytes"]), (1, 1024))
        raw_run = b.read_json(self.path("raw.json"))
        b.enrich(raw_run, self.path("rounds.jsonl"), None)
        meta_path = self.path("meta.json")
        b.read_metadata(raw_run, meta_path)
        self.assertIn(name, b.summarize_run(raw_run)["ceiling_percent"])
        reordered = {**report, "physical_windows": {name: list(reversed(report["physical_windows"][name]))}}
        self.assertTrue(b.serial_forward_evidence(raw_run, raw_run["cells"][0], reordered))
        self.assertFalse(b.serial_forward_evidence(raw_run, raw_run["cells"][0], {**report, "physical_source": None}))

        # A scalar with the correct regime and workload digest is still missing
        # physical scope if one of the two ranks' Q1 rows disappeared from the report.
        report["physical_windows"][name][0]["serial_forward_coverage"].pop()
        b.write_json(report_path, report)
        meta = b.read_json(meta_path)
        for regime in p.REGIMES:
            meta["ceilings"][name][regime]["sha256"] = b.file_digest(report_path)
        b.write_json(meta_path, meta)
        b.read_metadata(raw_run, meta_path)
        b.summarize_run(raw_run)
        self.assertNotIn(name, raw_run["ceiling_percent"])
        self.assertIn(name, raw_run["missing_ceiling_evidence"])
        self.assertTrue(raw_run["summary"][name]["measurement_qualified"])

        # The original counters still have matching event-supplied indices. Only
        # the native launch-range fields can establish the physical forward.
        original = self.path("test-export.json")
        raw = b.read_json(original)
        self.assertIn("target_forward_index", raw["windows"][0]["events"][0])
        label = raw["nvtx_ranges"][0]
        value = json.loads(label["text"].removeprefix("hy4.work.v1 "))
        del value["target_forward_index"], value["target_forward_rows"]
        label["text"] = "hy4.work.v1 " + json.dumps(value)
        b.write_json(original, raw)
        capture["raw_sources"][0]["sha256"] = b.file_digest(original)
        b.write_json(self.path("events.json"), capture)
        self.assertEqual(self.analyze(), 0)
        partial = b.read_json(report_path)
        self.assertEqual(partial["records"], {})
        w = partial["physical_windows"][name][0]
        self.assertGreater(w["rank_counters"][0]["dram_read_bytes"], 0)
        self.assertIn("rank launches for every executed serial-q1 forward", w["missing"])
        self.assertIsNone(w["calibrated_floor_seconds"])

    def test_independent_ceiling_joins_one_multirow_ticket_per_rank(self):
        capture = self.collect(independent=True)
        self.assertEqual(len(capture["windows"]), 6)
        name = "decode-math-t06"
        b.write_json(self.path("events.json"), capture)
        self.assertEqual(self.analyze(), 0)
        report = b.read_json(self.path("report.json"))
        self.assertEqual(report["records"][name]["peak"]["independent_samples"], 6)
        self.assertEqual(report["service_modes"]["verification_policy"], "independent-q1")
        self.assertIsNone(report["service_modes"]["direct_q1_pack"])
        window = report["physical_windows"][name][0]
        self.assertFalse(window["serial_forward_coverage"])
        first = window["independent_forward_coverage"][0]
        self.assertEqual(
            (first["target_forward_index"], first["target_forward_rows"], first["linked_gpu_events"]), (0, 2, 1)
        )
        self.assertIsNone(first["operator_weight_pass_counts"])
        self.assertEqual(first["correlated_gemms"], [])
        run = b.read_json(self.path("raw.json"))
        b.enrich(run, self.path("rounds.jsonl"), None)
        b.read_metadata(run, self.path("meta.json"))
        self.assertIn(name, b.summarize_run(run)["ceiling_percent"])
        wrong_mode = {**report, "service_modes": {**report["service_modes"], "strict_q1": True}}
        self.assertFalse(b.forward_evidence(run, run["cells"][0], wrong_mode, "independent-q1"))
        for malformed in ("serial_forward_coverage", "independent_forward_coverage"):
            wrong = copy.deepcopy(report)
            window = wrong["physical_windows"][name][0]
            if malformed == "serial_forward_coverage":
                window[malformed] = window.pop("independent_forward_coverage")
            else:
                window[malformed][0]["target_forward_rows"] = 1
            self.assertFalse(b.forward_evidence(run, run["cells"][0], wrong, "independent-q1"))
        # Counters remain diagnostic if a real range only named the request or claimed a singleton.
        original = self.path("test-export.json")
        raw = b.read_json(original)
        original.write_bytes(b"changed physical source")
        b.read_metadata(run, self.path("meta.json"))
        self.assertNotIn(name, b.summarize_run(run)["ceiling_percent"])
        self.assertTrue(run["summary"][name]["measurement_qualified"])
        label = raw["nvtx_ranges"][0]
        value = json.loads(label["text"].removeprefix("hy4.work.v1 "))
        value["target_forward_rows"] = 1
        label["text"] = "hy4.work.v1 " + json.dumps(value)
        b.write_json(original, raw)
        capture["raw_sources"][0]["sha256"] = b.file_digest(original)
        b.write_json(self.path("events.json"), capture)
        self.assertEqual(self.analyze(), 0)
        partial = b.read_json(self.path("report.json"))
        self.assertFalse(partial["records"])
        w = partial["physical_windows"][name][0]
        self.assertIsNone(w["calibrated_floor_seconds"])
        self.assertIn("rank launches for every executed independent-q1 forward", w["missing"])
        self.assertGreater(w["rank_counters"][0]["dram_read_bytes"], 0)

    def test_a_missing_counter_wave_or_original_capture_cannot_supply_the_denominator(self):
        capture = self.collect()
        del capture["windows"][2]["events"][0]["dram_read_bytes"]
        capture["windows"].pop()
        self.publish_source(capture)
        b.write_json(self.path("events.json"), capture)
        self.assertEqual(self.analyze(), 0)
        report = b.read_json(self.path("report.json"))
        self.assertIn("GPU 0 dram_read_bytes", report["missing"]["decode-math-t06"])
        self.assertEqual(report["records"], {})
        self.path("test-export.json").write_text('{"changed":true}')
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.analyze(), 2)

    def test_wrong_trace_or_reused_event_cannot_be_attributed(self):
        capture = self.collect()
        event_id = capture["windows"][0]["events"][0]["id"]
        capture["windows"][-1]["events"][0]["id"] = event_id
        with contextlib.redirect_stderr(io.StringIO()):
            b.write_json(self.path("events.json"), capture)
            self.assertEqual(self.analyze(), 2)
            self.publish_source(capture)
            b.write_json(self.path("events.json"), capture)
            self.assertEqual(self.analyze(), 2)
            capture["trace_sha256"] = "0" * 64
            b.write_json(self.path("events.json"), capture)
            self.assertEqual(self.analyze(), 2)

    def test_even_full_counters_require_actual_cuda_launch_correlation(self):
        capture = self.collect()
        original = self.path("test-export.json")
        raw = b.read_json(original)
        raw["cuda_apis"][0]["thread_id"] += 1
        b.write_json(original, raw)
        capture["raw_sources"][0]["sha256"] = b.file_digest(original)
        b.write_json(self.path("events.json"), capture)
        self.assertEqual(self.analyze(), 0)
        report = b.read_json(self.path("report.json"))
        self.assertEqual(report["records"], {})
        w = report["physical_windows"]["decode-math-t06"][0]
        self.assertIn("correlated CUDA API, device and native work range for every attributed activity", w["missing"])
        self.assertGreater(w["rank_counters"][0]["dram_read_bytes"], 0)

    def test_measured_shape_requires_correlated_implementation_and_exact_dimensions(self):
        capture = self.collect(independent=True)
        raw_file = self.path("test-export.json")
        raw = b.read_json(raw_file)
        gemm = {"kind": "bf16_lt_flops", "m": 1, "n": 128, "k": 256, "calls": 1}
        self.cal["rates"].append({**gemm, "rank": 0, "work": 65536, "peak": 4.0, "sustained_175w": 2.0})
        raw["windows"][0]["events"][0]["gemms"] = [gemm]
        other = {**gemm, "m": 2}
        self.cal["rates"].append({**other, "rank": 1, "work": 131072, "peak": 4.0, "sustained_175w": 2.0})
        raw["windows"][0]["events"][1]["gemms"] = [other]
        raw["cuda_apis"][1].update(shape_source="captured-kernel-arguments", measured_gemms=[other])
        del capture["windows"]
        raw["cuda_apis"][0].update(shape_source="captured-library-descriptor", measured_gemms=[{**gemm, "k": 255}])

        def process():
            b.write_json(raw_file, raw)
            capture["raw_sources"][0]["sha256"] = b.file_digest(raw_file)
            b.write_json(self.path("events.json"), capture)
            self.assertEqual(self.analyze(), 0)
            return b.read_json(self.path("report.json"))

        bad = process()
        self.assertEqual(bad["records"], {})
        self.assertIn(
            "GEMM shape and implementation from the correlated launch parameters",
            bad["physical_windows"]["decode-math-t06"][0]["missing"],
        )
        raw["cuda_apis"][0]["measured_gemms"] = [gemm]
        good = process()
        proof = good["physical_windows"]["decode-math-t06"][0]["work_coverage"]
        self.assertEqual(sum(row.get("events_with_measured_shapes", 0) for row in proof), 2)
        pair = good["physical_windows"]["decode-math-t06"][0]["independent_forward_coverage"][:2]
        self.assertEqual([r["target_forward_rows"] for r in pair], [2, 2])
        self.assertEqual([r["correlated_gemms"][0]["gemms"][0]["m"] for r in pair], [1, 2])
        self.assertTrue(all(r["operator_weight_pass_counts"] is None for r in pair))
        self.assertEqual(good["records"]["decode-math-t06"]["peak"]["independent_samples"], 6)
        del raw["windows"][0]["events"][0]["dram_write_bytes"]
        partial = process()
        self.assertEqual(partial["records"], {})
        self.assertEqual(partial["physical_windows"]["decode-math-t06"][0]["work_coverage"], proof)
