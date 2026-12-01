"""Exercise the capture inspector with synthetic capture files."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import inspect_capture

HC, HIDDEN = 2, 3


class CaptureInspectorTests(unittest.TestCase):
    def test_inspect_counts_prefill_chunks_and_decode_steps(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for kind, index in (("prefill", 0), ("prefill", 1), ("decode", 0)):
            stem = f"{kind}_{index:06d}"
            np.savez(directory / f"{stem}.npz", input_streams=np.zeros((3, HC, HIDDEN), np.float32))
            (directory / f"{stem}.json").write_text(json.dumps({"step": {"kind": kind, "index": index}}))
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(inspect_capture.main([str(directory)]), 0)
        self.assertIn("2 prefill chunk(s), 1 decode step(s)", stdout.getvalue())

    def test_inspect_reports_missing_layer(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        np.savez(directory / "decode_000000.npz", input_streams=np.zeros((3, HC, HIDDEN), np.float32))
        (directory / "decode_000000.json").write_text(json.dumps({
            "step": {"kind": "decode", "index": 0},
            "layers": {"0": "linear_attention", "5": "linear_attention"},
        }))
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(inspect_capture.main([str(directory)]), 1)
        self.assertIn("MISSING layers [5]", stdout.getvalue())

    def test_inspect_reads_pre_multi_layer_capture(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        np.savez(directory / "prefill_000000.npz", input_streams=np.zeros((3, HC, HIDDEN), np.float32))
        (directory / "prefill_000000.json").write_text(
            json.dumps({"format": "sm80-layer0-capture/v1", "step": {"kind": "prefill", "index": 0}}))
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(inspect_capture.main([str(directory)]), 0)
        self.assertIn("prefill_000000: prefill layers [0]", stdout.getvalue())
        self.assertIn("input_streams", stdout.getvalue())

    def test_inspect_lists_rank_subdirectory(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rank = directory / "rank24"
        rank.mkdir()
        np.savez(rank / "decode_000000.npz",
                 layer24_input_streams=np.zeros((3, HC, HIDDEN), np.float32),
                 final_sample=np.zeros((3, HIDDEN), np.float32))
        (rank / "decode_000000.json").write_text(json.dumps(
            {"format": "sm80-layer0-capture/v1", "step": {"kind": "decode", "index": 0},
             "layers": {"24": "linear_attention"}}))
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(inspect_capture.main([str(directory)]), 0)
        self.assertIn("rank24/decode_000000: decode layers [24]", stdout.getvalue())
        self.assertIn("final_sample", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
