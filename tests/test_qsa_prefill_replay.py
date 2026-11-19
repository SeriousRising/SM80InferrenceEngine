"""CPU gates for native prefill captures and the 80-row historical decode proxy."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def fixture_rows(positions, marker):
    # Strictly increasing finite scores make the packed result independent of the benchmark oracle.
    widths = (positions + 1) // 4
    scores = np.zeros((len(positions), max(widths)), dtype="<f4")
    packed = np.full((len(positions), 2052), -1, dtype="<i4")
    for row, (position, width) in enumerate(zip(positions, widths)):
        scores[row, :width] = np.arange(width, dtype=np.float32) + marker + row
        selected = np.arange(4 * (width - 512), position + 1, dtype=np.int32)
        packed[row, :len(selected)] = selected
        packed[row, -1] = len(selected)
    return widths, scores, packed


@unittest.skipUnless(importlib.util.find_spec("triton"), "Triton is not installed")
class PrefillReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            import bench_qsa_prefill
        finally:
            sys.path.pop(0)
        cls.replay = bench_qsa_prefill

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)

    def test_proxy_validates_all_sources_and_materializes_in_sample_order(self):
        bench = self.replay
        history = json.loads(bench.HISTORY.read_bytes())
        recorded = bench.historical_positions(history)
        captures = self.scratch / "historical"
        for marker, (name, recorded_positions) in enumerate(recorded.items()):
            layer = captures / name
            layer.mkdir(parents=True)
            positions = np.array(recorded_positions, dtype="<i4")
            positions.tofile(layer / "positions.i32")
            widths, scores, packed = fixture_rows(positions, marker)
            with (layer / "scores.f32").open("wb") as output:
                for row, width in zip(scores, widths):
                    row[:width].tofile(output)
            packed.tofile(layer / "selection.i32")
            history["reference_index_hashes"][name] = hashlib.sha256(packed.tobytes()).hexdigest()
            if int(layer.name.split("-")[1]) in (23, 47, 48):
                for filename, size in (("query.bf16", 2 * len(positions) * 4 * 128),
                                       ("keys.bf16", 2 * int(widths[-1]) * 128)):
                    with (layer / filename).open("wb") as output:
                        output.truncate(size)

        records, retained = bench.verified_captures(captures, history)
        self.assertEqual((len(records), sum(len(r["positions"]) for r in records), len(retained)),
                         (117, 549, 45))
        cases = list(bench.proxy_cases(retained))
        keys = [(m["depth"], m["rank"], m["layer"]) for _, m in cases]
        self.assertEqual(keys, [(depth, rank, layer) for depth in (8300, 96000, 184500)
                                for rank, layer in (("target0", 3), ("target0", 23),
                                                    ("target1", 27), ("target1", 47), ("drafter", 48))])
        for (_, positions, scores, packed), metadata in cases:
            self.assertTrue(scores.flags.c_contiguous and packed.flags.c_contiguous)
            self.assertEqual((positions.shape, scores.shape[0], packed.shape), ((80,), 80, (80, 2052)))
            per_sample = 1 if metadata["rank"] == "drafter" else 5
            self.assertEqual(metadata["source_rows"],
                             [(i // per_sample % 3, i % per_sample) for i in range(80)])
            for i, (sample, row) in enumerate(metadata["source_rows"]):
                src_pos, src_score, src_packed = retained[metadata["source_cases"][sample]]
                width = (int(positions[i]) + 1) // 4
                self.assertEqual(positions[i], src_pos[row])
                np.testing.assert_array_equal(scores[i, :width], src_score[row, :width])
                np.testing.assert_array_equal(packed[i], src_packed[row])
            duplicate = 3 * per_sample
            original = scores[duplicate, 0]
            scores[0, 0] = -123456
            self.assertEqual(scores[duplicate, 0], original)

        layer = captures / "depth-8300-rank0-sample1/layer-3"
        positions_file = layer / "positions.i32"
        original_positions = positions_file.read_bytes()
        positions_file.write_bytes(original_positions + b"\x00")
        with self.assertRaisesRegex(ValueError, "unexpected position byte count"):
            bench.verified_captures(captures, history)
        positions_file.write_bytes(original_positions)
        indices_file = layer / "selection.i32"
        original_indices = indices_file.read_bytes()
        indices_file.write_bytes(bytes(len(original_indices)))
        with self.assertRaisesRegex(ValueError, "selection hash"):
            bench.verified_captures(captures, history)
        indices_file.write_bytes(original_indices)
        with (layer / "scores.f32").open("r+b") as output:
            np.array([1e10], dtype="<f4").tofile(output)
        with self.assertRaisesRegex(AssertionError, "source packed selection vs host oracle"):
            bench.verified_captures(captures, history)
        layer.rename(layer.with_name("missing-layer"))
        with self.assertRaisesRegex(ValueError, "layer identities"):
            bench.verified_captures(captures, history)

    def test_native_cpu_cli_reports_complete_work_and_rejects_bad_metadata(self):
        bench = self.replay
        captures = self.scratch / "native"
        for depth in (8192, 96000, 184000):
            for rank, layer in ((0, 3), (0, 23), (26, 27), (26, 47), (48, 48)):
                folder = captures / f"depth-{depth}-rank{rank}-sample1" / f"layer-{layer}"
                folder.mkdir(parents=True)
                first = 8240 if depth == 8192 else depth
                positions = np.arange(first, first + 80, dtype="<i4")
                _, scores, native = fixture_rows(positions, layer)
                positions.tofile(folder / "positions.i32")
                scores.tofile(folder / "scores.f32")
                native.tofile(folder / "selection.i32")
                meta = {"depth": depth, "rank": rank, "layer": layer, "row_count": 80,
                        "score_stride": scores.shape[1], "first_position": first, "last_position": first + 79,
                        "max_context": 262144, "native_score_stride": 65536, "selection_stride": 2052,
                        "slot": 1, "generation": 1}
                (folder / "meta.json").write_text(json.dumps(meta))
        output = self.scratch / "plan.ndjson"
        with patch.object(sys, "argv", ["bench", "--mode", "actual", "--captures", str(captures),
                                      "--out", str(output)]):
            bench.main()
        source, *cases, complete = map(json.loads, output.read_text().splitlines())
        self.assertEqual((source["source_cases"], source["source_rows"], source["input_kind"]),
                         (15, 1200, "native_prefill"))
        self.assertEqual(len(cases), 15)
        for case in cases:
            self.assertEqual(case["kind"], "native_prefill")
            first = 8240 if case["depth"] == 8192 else case["depth"]
            self.assertEqual(case["positions"], list(range(first, first + 80)))
            self.assertEqual((case["source_max_context"], case["source_native_score_stride"]), (262144, 65536))
            source_dir = captures / case["source_case"]
            for filename, key in (("scores.f32", "scores_sha256"),
                                  ("selection.i32", "source_selection_sha256")):
                self.assertEqual(case[key], hashlib.sha256((source_dir / filename).read_bytes()).hexdigest())
            self.assertEqual(case["index_sha256"], case["source_selection_sha256"])
            self.assertEqual((case["rows"], case["repeats"], case["trials"]), (80, 20, 7))
            self.assertEqual((case["baseline_launches"], case["baseline_scratch_bytes"]), (1, 3932160))
            leaves, other, launches = {8192: (2, 0, 2), 96000: (12, 6, 5),
                                       184000: (23, 12, 6)}[case["depth"]]
            self.assertEqual(case["parallel_launches"], launches)
            self.assertEqual(case["parallel_run_strides"], [leaves, other])
            self.assertEqual(case["parallel_scratch_bytes"], 80 * 8 * 512 * (leaves + other))
        self.assertEqual(complete, {"kind": "complete", "executed": False, "cases": 15,
                                    "matrix_rows": 1200, "packed_i32_per_row": 2052,
                                    "measured_calls_per_arm_if_executed": 2100,
                                    "measured_launches_if_executed": {"baseline": 2100, "parallel": 9100}})

        metadata = folder / "meta.json"
        metadata.write_text(json.dumps(dict(meta, score_stride=meta["score_stride"] + 1)))
        with self.assertRaisesRegex(ValueError, "incorrect capture metadata"):
            list(bench.actual_cases(captures))
        metadata.write_text(json.dumps(meta))
        positions[1], positions[2] = positions[2], positions[1]
        positions.tofile(folder / "positions.i32")
        with self.assertRaisesRegex(ValueError, "incorrect positions"):
            list(bench.actual_cases(captures))
        positions[1], positions[2] = positions[2], positions[1]
        positions.tofile(folder / "positions.i32")

        # A valid writer capture at a lower pitch still cannot be timed as a serving-pitch replay.
        metadata.write_text(json.dumps(dict(meta, max_context=196608, native_score_stride=49152)))
        output = self.scratch / "invalid.ndjson"
        with (patch.object(sys, "argv", ["bench", "--mode", "actual", "--captures", str(captures),
                                       "--out", str(output), "--execute", "--device", "0"]),
              patch.dict(sys.modules, {"torch": None}),
              self.assertRaisesRegex(ValueError, "requires max_context=262144 and native_score_stride=65536")):
            bench.main()
        self.assertFalse(output.exists())

    def test_paired_graphs_capture_all_stages_and_catch_a_stale_output(self):
        module = self.replay
        bench = module.bench
        positions = np.arange(96000, 96080, dtype="<i4")
        _, scores, native = fixture_rows(positions, 0)
        case = ("host-test", positions, scores, native)
        active = None
        submissions = []
        skip_parallel = False

        class Tensor:
            def __init__(self, array):
                self.array = array

            def fill_(self, value):
                self.array.fill(value)

            def cuda(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self.array

        class Graph:
            def __init__(self):
                self.calls = []

            def __enter__(self):
                nonlocal active
                active = self

            def __exit__(self, *exc):
                nonlocal active
                active = None

            def replay(self):
                submissions.append([stage for stage, _ in self.calls])
                if skip_parallel and self.calls[0][0] == "tile":
                    return
                for _, call in self.calls:
                    call()

        class Kernel:
            def __init__(self, name, output_arg=None):
                self.name = name
                self.output_arg = output_arg

            def __getitem__(self, grid):
                self_outer.assertEqual(grid[0], 80)

                def launch(*args, **_constants):
                    def run():
                        if self.output_arg is not None:
                            args[self.output_arg].array[:] = native

                    if active is None:
                        run()
                    else:
                        active.calls.append((self.name, run))

                return launch

        self_outer = self
        event = SimpleNamespace(record=lambda: None, synchronize=lambda: None, elapsed_time=lambda _: 0.5)
        torch = SimpleNamespace(float32=np.float32, int32=np.int32, int64=np.int64, from_numpy=Tensor,
                                empty=lambda shape, dtype, device: Tensor(np.empty(shape, dtype)),
                                cuda=SimpleNamespace(CUDAGraph=Graph, graph=lambda graph: graph))
        spec = bench.baseline_spec()
        reference = SimpleNamespace(constants=spec.constants, num_warps=spec.num_warps,
                                    num_stages=spec.num_stages, function=Kernel("baseline", 3))
        with patch.multiple(bench.parallel, _tile_topk=Kernel("tile"), _join_runs=Kernel("join"),
                            _pack_selection=Kernel("pack", 3)):
            result = bench.check_case(case, reference, module.replay, torch, (event, event), 20, 7)
            baseline = ["baseline"] * 20
            parallel = ["tile", "join", "join", "join", "pack"] * 20
            self.assertEqual(submissions, [baseline, parallel] + [baseline, parallel, parallel, baseline] * 3
                             + [baseline, parallel])
            self.assertEqual(result["baseline_us"], [25.0] * 7)
            self.assertEqual(result["parallel_us"], [25.0] * 7)
            skip_parallel = True
            with self.assertRaisesRegex(AssertionError, "parallel warm graph"):
                bench.check_case(case, reference, module.replay, torch, (event, event), 20, 7)
            with self.assertRaisesRegex(ValueError, "must be positive"):
                bench.check_case(case, reference, module.replay, torch, (event, event), 0, 7)


if __name__ == "__main__":
    unittest.main()
