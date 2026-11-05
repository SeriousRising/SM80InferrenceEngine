import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.marlin_moe import GEMM_CONFIGS, small_m_table


class MarlinSmallMTest(unittest.TestCase):
    def measurements(self):
        return [
            {"kernel": kernel, "m": rows, "variant": name,
             "default_variant": GEMM_CONFIGS[1][0], "abba_ms": [1.0, 1.0, 1.0, 1.0]}
            for kernel in ("marlin_gate_up", "marlin_down")
            for rows in range(1, 6) for name, *_ in GEMM_CONFIGS
        ]

    def test_table_keeps_default_without_a_repeated_win(self):
        rows = self.measurements()
        rows[0]["abba_ms"] = [1.0, 0.5, 1.1, 1.0]
        rows[2]["abba_ms"] = [1.0, 0.98, 0.98, 1.0]
        table = small_m_table(rows)
        self.assertEqual(len(table["entries"]), 10)
        self.assertEqual({entry["variant"] for entry in table["entries"]}, {"default"})

    def test_table_selects_each_projection_and_row_separately(self):
        rows = self.measurements()
        rows[0]["abba_ms"] = [1.0, 0.9, 0.9, 1.0]
        rows[2]["abba_ms"] = [1.0, 0.8, 0.8, 1.0]
        table = small_m_table(rows)
        self.assertEqual(table["entries"][0], {
            "kernel": "marlin_gate_up", "m_max": 1, "variant": GEMM_CONFIGS[2][0]})
        self.assertTrue(all(e["variant"] == "default" for e in table["entries"][1:]))
        self.assertEqual(table["measurements"], rows)

    def test_table_rejects_nan_zero_missing_and_duplicate_measurements(self):
        for invalid in (float("nan"), float("inf"), 0, -1):
            rows = self.measurements()
            rows[0]["abba_ms"][1] = invalid
            with self.assertRaises(ValueError):
                small_m_table(rows)
        for rows in (self.measurements()[:-1], self.measurements() + self.measurements()[:1]):
            with self.assertRaises(ValueError):
                small_m_table(rows)

    @staticmethod
    def device_module():
        # Import the native harness without Torch or a CUDA context on CPU-only hosts.
        fake_torch = SimpleNamespace(
            isfinite=lambda values: SimpleNamespace(all=lambda: all(map(math.isfinite, values))),
            count_nonzero=lambda values: sum(value != 0 for value in values),
        )
        path = Path(__file__).resolve().parents[1] / "tools/test_marlin_moe.py"
        spec = importlib.util.spec_from_file_location("marlin_device_cpu_test", path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            spec.loader.exec_module(module)
        return module

    def test_device_guard_rejects_vacuous_nan_and_zero_inputs(self):
        module = self.device_module()
        for values in ([float("nan"), 1], [float("inf")], [0, 0], []):
            with self.assertRaises(AssertionError):
                module.finite_nonzero(values, "test")
        module.finite_nonzero([0.0, -0.5, 1.0], "test")

    def test_native_config_selection_matches_retained_occupancy_and_forced_tiles(self):
        module = self.device_module()
        functions = {name: ({"constexprs": {"THREADS": threads},
                             "shared_memory_bytes": shared}, name)
                     for name, _, _, threads, shared in GEMM_CONFIGS}
        driver = SimpleNamespace(registers=lambda _: 64, check=lambda _: None,
                                 lib=SimpleNamespace(cuFuncSetAttribute=lambda *_: 0))
        for rows in (*range(1, 6), 40, 80):
            for m, n, k, topk in ((rows, 1280, 2560, 10), (rows * 10, 2560, 640, 1)):
                default = module.choose(driver, functions, m, n, k, topk, 74, 101376)
                self.assertEqual(default, (GEMM_CONFIGS[1][0], 222, 32768))
                for name, *_ in GEMM_CONFIGS:
                    selected = module.choose(driver, functions, m, n, k, topk, 74, 101376, name)
                    self.assertEqual(selected[0], name)
                    self.assertGreaterEqual(selected[2], functions[name][0]["shared_memory_bytes"])
                with self.assertRaises(AssertionError):
                    module.choose(driver, functions, m, n, k, topk, 74, 101376, "missing")

    def test_graph_capture_uses_its_current_stream_for_the_raw_driver_launch(self):
        module = self.device_module()
        current = [10]
        calls = []

        class Output(list):
            def fill_(self, value):
                self[:] = [value]

        output = Output([1.0])

        class Graph:
            def __enter__(self):
                current[0] = 20

            def __exit__(self, *_):
                current[0] = 10

            def replay(self):
                calls.append("replay")
                output[:] = [1.0]

        event = lambda *_: SimpleNamespace(record=lambda: None, elapsed_time=lambda _: 1.5)
        module.torch.cuda = SimpleNamespace(
            CUDAGraph=Graph, graph=lambda g: g, Event=event, synchronize=lambda: None,
            current_stream=lambda: SimpleNamespace(cuda_stream=current[0]))
        flush = SimpleNamespace(zero_=lambda: calls.append("flush"))
        streams = []
        median = module.cold_median_ms(lambda s: streams.append(s.value), flush, output)
        self.assertEqual(streams, [10, 20])
        self.assertEqual(calls, ["flush", "replay"] * 12)
        self.assertEqual(median, 1.5)
        with patch.object(Graph, "replay", lambda _: None):
            with self.assertRaises(AssertionError):
                module.cold_median_ms(lambda _: None, flush, output)


if __name__ == "__main__":
    unittest.main()
