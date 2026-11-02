import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from reference_rank1 import FinalHeadReference, HeadConfig


def tiny_head():
    config = HeadConfig(hidden_size=2, hc_count=2, hc_lowrank=1, vocab_size=3)
    return FinalHeadReference(
        config,
        np.zeros(4, dtype=np.float32),
        np.zeros((1, 4), dtype=np.float32),
        np.zeros((4, 1), dtype=np.float32),
        np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32),
    )


class FinalHeadTest(unittest.TestCase):
    def test_mix_and_argmax(self):
        out = tiny_head().forward(np.array([[3, 4, 3, 4]], dtype=np.float32))
        inv = 1.0 / np.sqrt(12.5 + 1e-6)
        np.testing.assert_allclose(out.sample, [[0.5 * 3 * inv, 0.5 * 4 * inv]], rtol=1e-6)
        self.assertEqual(out.argmax.tolist(), [2])

    def test_pending_combine(self):
        out = tiny_head().forward(
            np.array([[3, 4, 3, 4]], dtype=np.float32),
            np.array([[1, -1]], dtype=np.float32),
            np.zeros((1, 2), dtype=np.float32),
        )
        np.testing.assert_array_equal(out.multi, [[4, 3, 4, 3]])

    def test_shape_errors(self):
        head = tiny_head()
        with self.assertRaises(ValueError):
            head.forward(np.zeros((1, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            head.forward(np.zeros((1, 4), dtype=np.float32), np.zeros((1, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            FinalHeadReference(head.config, np.zeros(3), np.zeros((1, 4)), np.zeros((4, 1)), head.lm_head)


if __name__ == "__main__":
    unittest.main()
