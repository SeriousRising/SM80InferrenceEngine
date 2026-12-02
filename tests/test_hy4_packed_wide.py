"""Packed selector receipts and split-rank dispatch accounting on the desktop."""
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_hy4 as bench


class WidePackedTests(unittest.TestCase):
    def qualification(self):
        pins = bench.PACKED_CONSUMER
        return dict(schema=bench.PACKED_QUALIFICATION_SCHEMA, physical_component_passed=True,
                    card_uuids=bench.PACKED_QUALIFICATION_CARDS,
                    control_cubin_sha256=pins["control_cubin_sha256"],
                    candidate_cubin_sha256=pins["cubin_sha256"], archive_log_sha256s=["1" * 64],
                    geometry=[dict(past=8192, rows=64, heads=[32])])

    def test_receipt_hash_shapes_and_raw_dispatches(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            path = directory / bench.PACKED_QUALIFICATION_FILE
            original = self.qualification()
            path.write_text(json.dumps(original))
            pin = sha256(path.read_bytes()).hexdigest()
            artifacts = {}
            pins = bench.PACKED_CONSUMER
            def digest(path):
                key = {"manifest.json": "manifest_sha256", "packed.cubin": "cubin_sha256"}[path.name]
                return pins[key]
            with patch.object(bench, "file_digest", side_effect=digest):
                selection = bench.selected_packed_consumer(directory, pin, artifacts)
                unchanged = bench.selected_packed_consumer(directory, None, {})
                self.assertEqual(bench.packed_consumer_counts(8192, 64, 22, unchanged), [0, 0])
                self.assertEqual(bench.packed_consumer_counts(8192, 64, 22, selection), [70, 50])
                self.assertEqual(bench.packed_consumer_counts(8192, 48, 22, selection), [0, 0])
                self.assertEqual(bench.packed_consumer_counts(8128, 64, 22, selection), [86, 70])
                with self.assertRaisesRegex(ValueError, "native launch digest"):
                    bench.selected_packed_consumer(directory, "0" * 64, {})
                for edit in ({"physical_component_passed": 1}, {"card_uuids": ["0", "1"]},
                             {"archive_log_sha256s": []},
                             {"geometry": [dict(past=8192, rows=64, heads=[32, 32])]},
                             {"geometry": [dict(past=8192, rows=64, heads=[32.0])]},
                             {"geometry": [dict(past=8128, rows=64, heads=[32])]}):
                    path.write_text(json.dumps(original | edit))
                    with self.assertRaisesRegex(ValueError, "qualification|acquisition"):
                        bench.selected_packed_consumer(directory, sha256(path.read_bytes()).hexdigest(), {})
            service = {bench.PACKED_CONSUMER_FIELD: selection, "pp_split": 22, "artifacts": artifacts,
                       "fidelity": True, "reuse_kv_prefill": True}
            bench.check_target_variant(service)
            step = dict(past=8192, rows=64, ticket=1, packed_consumer_launches_by_rank=[70, 50])
            trace = {bench.PACKED_CONSUMER_FIELD: selection, "prefill_forwards": [step]}
            sample = dict(cached_tokens=8192, input_tokens=8256)
            self.assertEqual(bench.checked_packed_consumer_dispatches(trace, service, sample), [70, 50])
            step["packed_consumer_launches_by_rank"] = [100, 80]
            with self.assertRaisesRegex(ValueError, "wrong packed consumer launch counts"):
                bench.checked_packed_consumer_dispatches(trace, service, sample)

    @unittest.skipUnless(find_spec("numpy"), "NumPy required by physical component replay")
    def test_one_card_or_overlapping_ranges_leave_only_the_other_head_count_eligible(self):
        from stage_hy4_packed_wide import SCOPES, summarize

        tickets = [dict(past=4096, rows=64, elapsed_ns=100)]
        sampled = {4096: {(card, heads): 20 for card in (0, 1) for heads in (32, 64)}}
        win = dict(candidate_wins=6, range_ms=[[2., 3.], [.5, 1.]])
        row = {k: deepcopy(win) for k in SCOPES} | {"stripes": [deepcopy(win)]}
        evidence = {(4096, 64, 32, "common", 0): row, (4096, 64, 32, "common", 1): row,
                    (4096, 64, 32, "spread", 0): row, (4096, 64, 64, "swa", 0): row,
                    (4096, 64, 64, "swa", 1): row}
        logs = [dict(raw_log_sha256="a" * 64)]
        report, receipt = summarize(logs, tickets, sampled, .2, evidence, {})
        self.assertEqual(report["coverage"]["qualified"]["fully_covered_tickets"], 0)
        self.assertEqual(receipt["geometry"], [dict(past=4096, rows=64, heads=[64])])
        evidence[4096, 64, 32, "spread", 1] = row | {"stripes": [win | {"range_ms": [[1., 3.], [.5, 1.5]]}]}
        report, receipt = summarize(logs, tickets, sampled, .2, evidence, {})
        self.assertEqual([x["verdict"] for x in report["points"][0]["checks"]], ["win", "win", "win", "miss"])
        self.assertEqual(receipt["geometry"], [dict(past=4096, rows=64, heads=[64])])

    def test_rejected_words_stay_out_of_the_verified_case_log(self):
        from verify_hy4_packed_consumer import verify

        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            label = "cut-4096-p64-swa"
            header = dict(inventory_sha256="1" * 64, binaries={})
            case = dict(case=label, past=4096, rows=64, heads=64)
            def write(name, rows):
                (run / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
            write("packed-consumer-preflight.log", [header | {"mode": "dry"}, case,
                  dict(complete=True, device_executed=False, cases=1)])
            failed = [case | dict(ordinal=i, failure="raw word mismatch") for i in (0, 1)]
            write("packed-consumer.log", [header | {"mode": "cuda"},
                  dict(ordinal=0, device={}), failed[0], dict(ordinal=1, device={}), failed[1],
                  dict(complete=True, device_executed=True, cases_per_ordinal=1)])
            with self.assertRaisesRegex(ValueError, "case failed"):
                verify(run)
            report = verify(run, allow_case_failures=True)
            self.assertFalse(report["passed"])
            self.assertEqual(report["failed_cases"], failed)
            self.assertEqual(report["cases"], [])
