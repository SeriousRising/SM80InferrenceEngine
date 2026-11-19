"""CPU checks for the native scorer replay contract and launch guard."""

from contextlib import nullcontext, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bench_qsa_score4 as replay


def write_fixture(captures, inputs, depths=replay.DEPTHS):
    """Write capture-writer-shaped fixtures with every score tied at one."""
    for depth in depths:
        first = (depth + replay.ROWS - 1) // replay.ROWS * replay.ROWS
        last = first + replay.ROWS - 1
        positions = np.arange(first, last + 1, dtype="<i4")
        width = (last + 1) // replay.RATIO
        score = np.zeros((replay.ROWS, width), dtype="<f4")
        packed = np.full((replay.ROWS, replay.PACKED), -1, dtype="<i4")
        for row, pos in enumerate(positions):
            visible, tail = divmod(int(pos) + 1, replay.RATIO)
            score[row, :visible] = 1
            count = replay.TOPK * replay.RATIO
            packed[row, :count] = np.arange(count)
            packed[row, count:count+tail] = np.arange(visible * replay.RATIO, int(pos) + 1)
            packed[row, -1] = count + tail
        for slot, (rank, layers) in enumerate(replay.RANK_LAYERS.items(), 1):
            case = f"depth-{depth}-rank{rank}-sample1"
            for layer in layers:
                metadata = {
                    "depth": depth, "rank": rank, "layer": layer, "slot": slot, "generation": 7,
                    "row_count": replay.ROWS, "first_position": first, "last_position": last,
                    "max_context": replay.CONTEXT, "score_stride": width,
                    "native_score_stride": replay.PITCH, "selection_stride": replay.PACKED,
                }
                output = captures / case / f"layer-{layer}"
                output.mkdir(parents=True)
                (output / "meta.json").write_text(json.dumps(metadata))
                positions.tofile(output / "positions.i32")
                score.tofile(output / "scores.f32")
                packed.tofile(output / "selection.i32")
            folder = inputs / case / f"layer-{layers[-1]}"
            folder.mkdir(parents=True)
            (folder / "meta.json").write_text(json.dumps({
                **metadata, "index_heads": replay.HEADS, "index_dim": replay.DIM,
                "page_size": replay.PAGE, "physical_page_base": slot * replay.PAGE_PITCH,
            }))
            query = np.zeros((replay.ROWS, replay.HEADS, replay.DIM), dtype="<u2")
            query[:, 0, 0] = 0x3F80
            query.tofile(folder / "query.bf16")
            keys = np.zeros((width, replay.DIM), dtype="<u2")
            keys[:, 0] = 0x3F80
            keys.tofile(folder / "keys.bf16")


class NativeMatrixTest(unittest.TestCase):
    def test_full_matrix_produces_raw_hashes_and_exact_eager_launches(self):
        with tempfile.TemporaryDirectory() as tmp:
            captures, inputs = Path(tmp) / "captures", Path(tmp) / "inputs"
            write_fixture(captures, inputs)
            with redirect_stdout(io.StringIO()):
                cells, receipt = replay.capture_matrix(captures, inputs)
            self.assertEqual((len(receipt["outputs"]), len(cells)), (15, 9))
            for cell, recorded in zip(cells, receipt["replays"], strict=True):
                self.assertEqual(recorded["input_sha256"]["query.bf16"],
                                 replay.sha((inputs / cell.name / "query.bf16").read_bytes()))
                self.assertEqual(recorded["output_sha256"]["scores.f32"],
                                 replay.sha((captures / cell.name / "scores.f32").read_bytes()))
                tiles = (cell.scores.shape[1] + 63) // 64
                self.assertEqual(cell.grids, {"stock": (80, tiles, 1), "packed": (20, tiles, 1),
                                              "select": (80, 1, 1)})
                self.assertEqual(cell.pages[0], recorded["meta"]["physical_page_base"])

    def test_sidecar_base_or_missing_capture_cannot_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            captures, inputs = Path(tmp) / "captures", Path(tmp) / "inputs"
            write_fixture(captures, inputs)
            path = inputs / "depth-8192-rank0-sample1/layer-23/meta.json"
            meta = json.loads(path.read_bytes())
            meta["physical_page_base"] += 1
            path.write_text(json.dumps(meta))
            with redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "physical page base"):
                    replay.capture_matrix(captures, inputs)
                shutil.rmtree(captures / "depth-184000-rank0-sample1/layer-3")
                with self.assertRaisesRegex(ValueError, "first and last"):
                    replay.capture_matrix(captures, inputs)

    def test_truncated_and_nonfinite_bf16_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "keys.bf16"
            path.write_bytes(b"\x00")
            with self.assertRaisesRegex(ValueError, "incorrect BF16 byte count"):
                replay.input_array(path, (1,))
            path.write_bytes(b"\xc0\x7f")
            with self.assertRaisesRegex(ValueError, "non-finite BF16"):
                replay.input_array(path, (1,))


class ExecutionGateTest(unittest.TestCase):
    def setUp(self):
        self.case = replay.fixture()
        self.device = object.__new__(replay.DeviceCell)
        self.device.cell = self.case
        self.device.expected_score = replay.expected_scores(self.case)
        self.device.expected_selection = np.vstack((
            self.case.selection, np.full(replay.PACKED, replay.SELECTION_POISON, dtype=np.int32),
        ))
        output = SimpleNamespace
        self.score = self.device.expected_score.copy()
        self.selection = self.device.expected_selection.copy()

        def tensor(array):
            return output(cpu=lambda: output(numpy=lambda: array), fill_=array.fill)

        self.device.score = tensor(self.score)
        self.device.selection = tensor(self.selection)
        self.device.scores = {"stock": None, "packed": None}

    def test_fixture_checks_live_bits_every_packed_slot_and_masked_guards(self):
        self.assertFalse(np.all(np.diff(self.case.pages) == 1))
        self.assertGreater(self.case.scores[0, 0], 0)
        self.assertEqual(self.case.scores[0, 1], self.case.scores[0, 2])
        self.device.check("good")
        for array, index, message in (
            (self.score, (0, 0), "score bits/guards"),
            (self.score, (0, 543), "score bits/guards"),
            (self.score, (-1, 0), "score bits/guards"),
            (self.selection, (0, -1), "packed slots/guard row"),
            (self.selection, (-1, 0), "packed slots/guard row"),
        ):
            with self.subTest(index=index):
                original = array[index]
                array[index] = 0
                with self.assertRaisesRegex(ValueError, message):
                    self.device.check("changed")
                array[index] = original

    def test_eager_noop_and_graph_noop_both_fail_after_fresh_poison(self):
        self.device.operation = lambda *_: None
        with self.assertRaisesRegex(ValueError, "stock eager"):
            self.device.gate()

        def write(*_):
            self.score[:] = self.device.expected_score
            self.selection[:] = self.device.expected_selection

        self.device.operation = write
        no_op_graph = SimpleNamespace(replay=lambda: None)
        self.device.torch = SimpleNamespace(cuda=SimpleNamespace(
            CUDAGraph=lambda: no_op_graph, graph=lambda _: nullcontext(),
        ))
        with self.assertRaisesRegex(ValueError, "stock graph replay"):
            self.device.gate()

    def test_timing_alternates_and_rejects_nonpositive_events(self):
        calls = []
        self.device.operation = lambda arm, select: calls.append((arm, select))
        self.device.check = mock.Mock()
        event = SimpleNamespace(record=lambda: None, synchronize=lambda: None,
                                elapsed_time=mock.Mock(return_value=20.0))
        self.device.torch = SimpleNamespace(cuda=SimpleNamespace(
            Event=lambda **_: event, synchronize=lambda: None,
        ))
        result = self.device.measure(0)
        for mode in result.values():
            self.assertEqual(len(mode["rounds_ms_per_op"]), 7)
            for index, row in enumerate(mode["rounds_ms_per_op"]):
                self.assertEqual(row["order"], ("stock", "packed") if index % 2 == 0 else ("packed", "stock"))
                self.assertEqual((row["stock"], row["packed"]), (1.0, 1.0))
        self.assertEqual(len(calls), 2 * 2 * (3 + 7 * 20))
        self.assertEqual(self.device.check.call_count, 2 * 7 * 2)
        event.elapsed_time.return_value = 0.0
        with self.assertRaisesRegex(ValueError, "positive finite CUDA timing"):
            self.device.measure(0)


class WrapperTest(unittest.TestCase):
    def test_dry_run_falls_through_and_gpu_guard_propagates_inner_failure(self):
        gpu = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            script = shutil.copy(ROOT / "tools/run_qsa_score4_replay.sh", bundle / "run.sh")
            (bundle / "test").write_bytes(b"")
            (bundle / "SHA256SUMS").write_text(f"{replay.sha(b'')}  test\n")
            fake_docker = bundle / "docker"
            fake_docker.write_text("#!/bin/bash\n"
                                   "if [[ $1 == image ]]; then printf 'sha256:%064d\\n' 0; exit; fi\n"
                                   "printf '%s\\n' \"$@\"\nexit 47\n")
            fake_smi = bundle / "nvidia-smi"
            fake_smi.write_text("#!/bin/bash\n"
                                "if [[ $3 == --query-gpu=* ]]; then echo \"$2, 8.0, 2048\"; exit; fi\n"
                                "if [[ -n $BUSY ]]; then echo 123; fi\n")
            for path in (fake_docker, fake_smi):
                path.chmod(0o700)
            env = {**os.environ, "PATH": f"{bundle}:{os.environ['PATH']}", "BUSY": ""}

            def launch(*options, env=env):
                return subprocess.run([str(script), *options, tmp, tmp, tmp],
                                      capture_output=True, text=True, env=env)

            result = launch("--dry-run")
            self.assertEqual(result.returncode, 47, result.stderr)
            self.assertNotIn("--gpus", result.stdout)
            (bundle / "plan.json").write_text("{}")
            result = launch("--execute", gpu)
            self.assertEqual(result.returncode, 47, result.stderr)
            self.assertIn(f"--gpus\ndevice={gpu}", result.stdout)
            result = launch("--execute", gpu, env={**env, "BUSY": "yes"})
            self.assertEqual(result.returncode, 1)
            self.assertIn("active compute processes", result.stderr)


if __name__ == "__main__":
    unittest.main()
