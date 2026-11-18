"""Check the opt-in selector's exact output using the Triton CPU interpreter."""

import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np

from test_qsa_kernels import Buffer


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("triton"), "Triton is not installed")
class ParallelSelectorInterpreterTest(unittest.TestCase):
    def test_packed_rows(self):
        result = subprocess.run(
            [sys.executable, __file__],
            env={**os.environ, "TRITON_INTERPRET": "1"},
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class KeyBuffer(Buffer):
    NAMES = {**Buffer.NAMES, np.dtype(np.int64): "int64"}


def independent_packed(scores, positions):
    """Order raw FP32 sign/magnitude, then encode the selected tokens independently."""
    result = np.full((len(positions), 2052), -1, dtype=np.int32)
    for output, row, position in zip(result, scores, positions):
        visible, tail = divmod(int(position) + 1, 4)
        words = row[:visible].view(np.uint32).astype(np.int64)
        magnitude = words % (1 << 31)
        signed_magnitude = np.where(words >= (1 << 31), -magnitude, magnitude)
        indices = np.arange(visible)
        order = np.lexsort((indices, -signed_magnitude))
        blocks = np.sort(order[:512])
        end = 4 * len(blocks)
        output[:end].reshape(-1, 4)[:] = 4 * blocks[:, None] + np.arange(4)
        output[end:end + tail] = 4 * visible + np.arange(tail)
        output[2051] = end + tail
    return result


def run_checks(replay_tools=None):
    sys.path.insert(0, str(ROOT))
    from tools.bench_qsa_parallel import edge_cases
    from kernels.qsa.parallel_selector import MAX_SCORES, SelectorPlan

    cases = list(edge_cases())
    if replay_tools:
        sys.path.insert(0, str(replay_tools))
        # Only the shared fixtures and NumPy oracle run in the CPU interpreter.
        with patch.dict(sys.modules, {"torch": ModuleType("torch")}):
            import bench_qsa_replay as replay
        synthetic = list(replay.synthetic())
        for name, positions, scores, _ in cases + synthetic:
            widths = (positions + 1) // 4
            inherited = np.stack([
                replay.packed_selection(replay.select_blocks(values[:width], 512), int(pos), replay.CONFIG)
                for values, width, pos in zip(scores, widths, positions)
            ])
            np.testing.assert_array_equal(inherited, independent_packed(scores, positions),
                                          err_msg=f"{name}: inherited oracle")
        print("The 27 replay controls and 3 edge fixtures match both CPU oracles", flush=True)
        # The full 27-case device matrix includes the same depths with five and fifteen rows.
        cases += [case for case in synthetic if case[0] in {
            "synthetic-equal-t8380-m1", "synthetic-cutoff_ties-t96136-m1", "synthetic-random-t184722-m1",
        }]

    for name, positions, scores, _ in cases:
        widths = (positions + 1) // 4
        plan = SelectorPlan(int(widths.max()))
        rows = len(positions)
        padded = np.full((rows, MAX_SCORES), 0x7fffffff, dtype=np.uint32)
        for row, width in enumerate(widths):
            padded[row, :width] = scores[row, :width].view(np.uint32)
        data = KeyBuffer(padded.view(np.float32))
        scratch = tuple(KeyBuffer(np.full(shape, (1 << 56) + 7, dtype=np.int64))
                        for shape in plan.scratch_shapes(rows))
        result = np.full((rows * 2052 + 2,), -2, dtype=np.int32)
        output = KeyBuffer(result[1:-1].reshape(rows, 2052))
        expected = independent_packed(scores, positions)
        plan.launch(data, MAX_SCORES, KeyBuffer(positions), output, scratch, rows)
        np.testing.assert_array_equal(output.array, expected, err_msg=name)
        np.testing.assert_array_equal(result[[0, -1]], [-2, -2], err_msg=f"{name}: output guards")
        print(f"{name} matches the independent packed oracle", flush=True)

        if name == "edges-overflow-max-width":
            # Reuse the deepest workspace with changed row widths and live subtrees.
            shorter = np.array([2050, 4 * 4097, 4 * 2048 - 1, 0], dtype=np.int32)
            output.array.fill(-2)
            plan.launch(data, MAX_SCORES, KeyBuffer(shorter), output, scratch, rows)
            np.testing.assert_array_equal(output.array, independent_packed(scores, shorter),
                                          err_msg="shorter replay in the same bucket")

    print(f"{len(cases)} fixtures match the independent packed oracle")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-tools", type=Path, help="optional tools directory from 2a44ff8")
    run_checks(parser.parse_args().replay_tools)
