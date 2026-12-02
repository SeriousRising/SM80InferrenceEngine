"""Qualification gates for sealed W17 context replay."""

from collections import defaultdict
import json
import unittest

from tools import assemble_hy4_baseline as baseline
from tools import ingest_hy4_w17_context as context


class ContextQualificationTests(unittest.TestCase):
    def test_each_short_cell_needs_six_passes_in_one_worker(self):
        report = {"original_matrix": baseline.matrix_rows(), "observations": {}}
        qualified = defaultdict(lambda: defaultdict(dict))
        singles = []
        for process in ("first", "second"):
            attempts = {}
            for rep in range(context.bench.MIN_REPS):
                for cell, phase in (("cold-32", "cold"), ("cold-52", "cold"), ("warm-52", "warm")):
                    outcome = "answer_mismatch" if cell == "cold-32" and rep == 0 else "passed"
                    attempts[f"{cell}-{rep}"] = {
                        "phase": phase, "cell": cell, "repetition": rep, "outcome": outcome, "output_ids": [1],
                        "idle_boundary_complete": True, "source": "fixture/result.json", "raw": {},
                        "first_content_seconds": rep + 1, "native_trace": None,
                    }
            context.install(report, {"physical_qualification": True, "profile": "A", "k": 0, "attempts": attempts},
                            process, qualified, singles)
        context.install_medians(report, qualified)
        cells = report["original_matrix"]["A"]
        self.assertIsNone(cells["cold-32"]["metrics"])
        self.assertIsNone(cells["warm-52"]["metrics"])
        measurements = cells["cold-52"]["metrics"]["0"]["per_process"]
        self.assertEqual(set(measurements), {"first", "second"})
        for record in measurements.values():
            self.assertEqual(record["http_distributions"]["first_content_seconds"],
                             {"count": 6, "min": 1, "max": 6, "median": 3.5})
        self.assertIsNone(cells["cold-52"]["metrics"]["5"])

    def test_single_depth_retains_sample_and_leaves_cell_median_null(self):
        report = {"original_matrix": baseline.matrix_rows(), "observations": {}}
        qualified = defaultdict(lambda: defaultdict(dict))
        row = {"phase": "needle", "cell": "needle-14000-50", "repetition": 0, "outcome": "passed", "output_ids": [1],
               "idle_boundary_complete": True, "source": "fixture/result.json", "raw": {}, "native_trace": None,
               "first_content_seconds": 7}
        singles = []
        context.install(report, {"physical_qualification": True, "profile": "A", "k": 5, "attempts": {"call": row}},
                        "depth", qualified, singles)
        context.install_medians(report, qualified)
        self.assertEqual(singles, ["depth/call"])
        self.assertEqual(report["observations"]["depth/call"]["samples"][0]["first_content_seconds"], 7)
        self.assertIsNone(report["observations"]["depth/call"]["http_distributions"])
        self.assertIsNone(report["original_matrix"]["A"][row["cell"]]["metrics"])

    def test_failed_sse_retains_raw_tail_but_complete_sse_requires_exact_event_coverage(self):
        instance = {"instance_id": "w17-test"}
        rid = f"chatcmpl-{context.bench.sha(b'w17-test')[:24]}-1"
        chunk = {"id": rid, "model": context.bench.SERVED_ID, "choices": []}
        line = b"data: " + json.dumps(chunk).encode() + b"\n"
        raw = line + b"data: {invalid json}\n"
        points = [{"kind": "chunk", "byte_end": len(line), "event_sha256": context.bench.sha(line)}]
        self.assertEqual(context.event_replay(raw, points, instance, partial=True), (None, None, rid))
        with self.assertRaisesRegex(ValueError, "event journal"):
            context.event_replay(raw, points, instance)
        points[0]["event_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "event digest"):
            context.event_replay(raw, points, instance, partial=True)

    def test_truncated_stream_retains_journaled_final_event_without_a_newline(self):
        instance = {"instance_id": "cut-stream"}
        rid = f"chatcmpl-{context.bench.sha(b'cut-stream')[:24]}-2"
        chunk = {"id": rid, "model": context.bench.SERVED_ID, "choices": []}
        line = b"data: " + json.dumps(chunk).encode()
        point = {"kind": "chunk", "byte_end": len(line), "event_sha256": context.bench.sha(line)}
        self.assertEqual(context.event_replay(line, [point], instance, partial=True), (None, None, rid))
        self.assertEqual(context.event_replay(b"data: {", [], instance, partial=True), (None, None, None))

    def test_open_worker_still_validates_each_retained_owner(self):
        cmd = ["/serve"]
        cards = [[0, "a"], [1, "b"]]
        worker = dict(pid=5, pgid=5, start_ticks=99, exe=cmd[0], argv=cmd)
        row = dict(monotonic_ns=3, launcher_pid=5, listener_pid=5, worker=worker, gpu_owners=[["a", 5], ["b", 5]])
        def check(rows):
            raw = b"\n".join(json.dumps(r).encode() for r in rows)
            return context.ownership_coverage(raw, cmd, 5, 99, cards, 1, 4, None)
        self.assertEqual(check([row]), (3, None))
        self.assertEqual(check([{**row, "monotonic_ns": 7}]), (7, None))
        self.assertEqual(check([row, {**row, "monotonic_ns": 7}]), (7, 7))
        with self.assertRaisesRegex(ValueError, "foreign owner"):
            check([{**row, "gpu_owners": [["a", 6], ["b", 5]]}])
