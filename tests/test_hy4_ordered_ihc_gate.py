"""Receipt checks for the standalone ordered iHC gate."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kernels.hy4_ordered_ihc_cuda import gate


class OrderedIhcGateTest(unittest.TestCase):
    def test_uses_the_driver_from_the_selected_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            source = b"class Driver:\n    location = __file__\n"
            path = bundle / "driver.py"
            path.write_bytes(source)
            manifest = {"files": {"driver.py": gate.digest(source)}}
            with patch.dict(sys.modules, {"driver": SimpleNamespace(Driver=object)}):
                self.assertEqual(gate.load_driver(bundle, manifest).location, str(path))
            path.write_bytes(b"raise AssertionError('unexpected helper ran')\n")
            with self.assertRaisesRegex(ValueError, "driver helper differs"):
                gate.load_driver(bundle, manifest)

    def test_timing_keeps_completed_pairs_and_the_failing_interval(self):
        result = {}
        graph = {"w17_jit": lambda: 2.0, "candidate": lambda: 1.0}
        checks = []

        def verify(side):
            checks.append(side)
            if len(checks) == 13:
                raise ValueError("post-gain word differs")

        with self.assertRaisesRegex(ValueError, "post-gain word differs"):
            gate.measure_pairs("trained", graph, lambda: None, verify, 4, 12, result)
        samples = result["event_samples"]
        self.assertEqual(len(samples), 7)
        for index, sample in enumerate(samples[:6]):
            self.assertEqual(sample["verified"], {"w17_jit": True, "candidate": True})
            self.assertEqual(list(sample["milliseconds"]), list(checks[2 * index:2 * index + 2]))
            self.assertEqual(sample["warmup"], index < 4)
        self.assertEqual(samples[-1]["milliseconds"], {"w17_jit": 2.0})
        self.assertEqual(samples[-1]["verified"], {"w17_jit": False})
        self.assertNotIn("event_summary_ms", result)
