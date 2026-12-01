"""Exercise event placement and aliased Q restoration without opening CUDA."""

import ctypes
import unittest
from types import SimpleNamespace

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy required for the frozen operands")
class PrefillEventsTest(unittest.TestCase):
    def test_each_attention_sample_receives_original_q_and_only_first_selection_is_timed(self):
        from kernels.hy4_prefill_cuda.w9 import TimedDevice

        log = []
        query = np.arange(4, dtype=np.uint16)
        words = {1: query.copy(), 2: query.copy()}

        def copy(dst, src, size):
            self.assertEqual(size, query.nbytes)
            words[dst][:] = words[src]
            log.append("restore")

        def prepare(name, grid, block, shared, args, stream):
            self.assertEqual((grid, block, shared, stream), ((2, 32, 1), (128, 1, 1), 0, None))
            def launch():
                if name == "hy4_prefill_dsa":
                    np.testing.assert_array_equal(words[args[0]], query)
                    words[args[0]][:] = 99
                log.append("kernel")
            return launch

        def record(event, stream):
            self.assertIsNone(stream)
            log.append(event)
            return 0

        def elapsed(out, begin, end):
            ctypes.cast(out, ctypes.POINTER(ctypes.c_float))[0] = 1
            log.append("elapsed")
            return 0

        driver = SimpleNamespace(prepare_launch=prepare, check=lambda code: self.assertEqual(code, 0))
        lib = SimpleNamespace(cuEventRecord=record, cuEventElapsedTime=elapsed,
                              cuEventSynchronize=lambda event: log.append("done") or 0)
        names = ("hy4_prefill_dsa", "hy4_index_select")
        device = SimpleNamespace(driver=driver, lib=lib, functions={n:n for n in names},
                                 copy=copy, write=lambda a, dtype: 2, run=lambda *args: log.append("comparator"))
        timed = TimedDevice(device, ["start", "end"], query, warmup=1, repeat=3)
        timed.run(names[0], (2,32), 1)
        self.assertEqual(log, ["restore", "start", "kernel", "end", "done", "elapsed"] * 4)
        log.clear()
        timed.run(names[1], (2,32), 1)
        timed.run(names[1], (2,32), 2)
        self.assertEqual(log, ["start", "kernel", "end", "done", "elapsed"] * 4 + ["comparator"])
        self.assertEqual([len(v["samples_ms"]) for v in timed.times.values()], [3,3])
