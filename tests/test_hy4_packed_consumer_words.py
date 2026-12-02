"""Raw device readbacks must preserve FP32 NaN payloads and signed zero."""
from contextlib import redirect_stdout
import io
import json
import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy required for the device capture fixtures")
class ConsumerReadbackTests(unittest.TestCase):
    def test_exact_compares_the_float_words_used_by_the_device_gate(self):
        from kernels.hy4_prefill_cuda.reuse_consume_packed_gate import edge_cases, exact

        for case in edge_cases():
            if case.label.endswith("overflow"):
                self.assertTrue(np.isnan(case.sinks).any())
                exact(case.sinks.copy(), case.sinks, case.label)
        words = np.array([0x7fc01234, 0, 0x80000000], dtype="u4")
        for offset, replacement in ((0, 0x7fc01235), (1, 0x80000000)):
            changed = words.copy()
            changed[offset] = replacement
            result = io.StringIO()
            with self.assertRaisesRegex(ValueError, "raw word mismatch"), redirect_stdout(result):
                exact(changed.view("f4"), words.view("f4"), "sink")
            self.assertEqual(json.loads(result.getvalue()), {
                "failed_comparison": "sink", "offsets": [offset],
                "got": [replacement], "expected": [int(words[offset])]})
