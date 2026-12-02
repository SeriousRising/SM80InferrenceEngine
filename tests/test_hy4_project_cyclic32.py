from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from kernels.hy4_prefill_cuda import reuse_project_cyclic32 as gate


class MemoryDriver:
    """Exercise the actual host launch and readback order with CPU buffers."""

    def __init__(self, slab, q_expected, corrupt=None):
        self.slab, self.q_expected, self.corrupt = slab, q_expected, corrupt
        self.mem, self.stream = {}, 0
        self.pending_uploads = {}
        self.in_timed_graph = False
        self.graphs_built = 0
        self.timing_scope = None

    def array(self, ptr, count, dtype):
        ptr = int(ptr)
        base = max(p for p in self.mem if p <= ptr)
        return np.frombuffer(self.mem[base], dtype, count, ptr-base)

    def allocate(self, scope, size, source=None):
        ptr = (len(self.mem)+1)*10_000_000
        self.mem[ptr] = bytearray(size)
        if source is not None:
            self.pending_uploads[ptr] = source.tobytes()
        return ptr

    def read(self, ptr, count, dtype):
        return self.array(ptr, count, dtype).copy()

    def fill(self, ptr, size, byte):
        self.array(ptr, size, "u1")[:] = byte

    def sync(self):
        pass

    def call(self, method, signature, *args):
        if method == "cuStreamSynchronize" and args[0].value is None:
            for ptr, source in self.pending_uploads.items():
                self.mem[ptr][:] = source
            self.pending_uploads.clear()
            return
        if method != "cuMemcpyDtoDAsync_v2":
            raise AssertionError(method)
        dest, src, size, stream = args
        self.array(dest, size, "u1")[:] = self.array(src, size, "u1")

    def launch(self, symbol, grid, block, values):
        args = [v.value for v in values]
        slab = self.slab
        if symbol == gate.POSITIONS:
            maps = self.array(args[1], slab.map_words, "i4")
            maps[0] = len(slab.slots)
            maps[1:1+len(slab.slots)] = slab.slots
            maps[1+slab.cap:] = slab.compact.ravel()
        elif symbol == gate.CONSUME:
            h = slice(args[-2], args[-2]+grid[1])
            q = self.array(args[8], self.q_expected.size, "u2").reshape(self.q_expected.shape)
            q[:, h] = self.q_expected[:, h]
        else:
            if self.in_timed_graph and self.corrupt == (symbol, "skip-timed"):
                return
            h0 = args[-1]
            if self.in_timed_graph and self.corrupt == (symbol, self.timing_scope, h0):
                return
            expanded = self.array(args[5], slab.expanded_words, "u2").reshape(
                slab.stripe, slab.cap, gate.CHANNELS)
            expanded[:grid[1], :len(slab.slots)] = h0+1
            if self.corrupt == (symbol, h0):
                expanded[0, 0, 192] = 0
            if self.corrupt == (symbol, "canary"):
                self.array(args[5]-1, 1, "u1")[0] = 0

    def event_span(self, scope, work):
        return work, lambda: 1.0

    def timed_graph(self, scope, work):
        timing_scope = "projection" if self.graphs_built < len(gate.ARMS) else "whole"
        self.graphs_built += 1
        def sample():
            self.in_timed_graph = True
            self.timing_scope = timing_scope
            try:
                work()
            finally:
                self.in_timed_graph = False
            return 3.25
        return sample


class CyclicProjection(unittest.TestCase):
    def test_raw_fixture_finishes_default_stream_uploads_before_first_launch(self):
        funcs = {symbol: symbol for symbol in gate.POINTERS}
        dev = MemoryDriver(None, None)
        with ExitStack() as scope, patch.object(dev, "launch", side_effect=StopIteration) as launch:
            with self.assertRaises(StopIteration):
                gate.raw_device(dev, scope, funcs)
            self.assertEqual(launch.call_args.args[0], gate.W12)
            self.assertFalse(dev.pending_uploads)

        dev = MemoryDriver(None, None)
        with ExitStack() as scope, patch.object(dev, "call"), patch.object(gate, "emit") as report:
            with self.assertRaisesRegex(AssertionError, "raw/finite/input/old"):
                gate.raw_device(dev, scope, funcs)
            self.assertGreater(report.call_args.kwargs["differing_words"], 0)

    def test_tile_partition_and_fallback(self):
        for capacity, live in ((65536, 2076), (65536, 65440), (65536, 65536),
                               (57344, 57260), (543, 543), (64, 63), (64, 1)):
            symbol, (grid, _, _) = gate.projection(gate.CYCLIC, capacity, 1, capacity)
            self.assertEqual(symbol, gate.CYCLIC)
            self.assertLessEqual(grid, 192)
            tiles = [i for block in range(grid)
                     for i in range(block*32, live, grid*32)]
            self.assertEqual(sorted(tiles), list(range(0, live, 32)))
        self.assertEqual(gate.projection(gate.CYCLIC, 36, 32, 36)[0], gate.W12)
        self.assertEqual(gate.projection(gate.CYCLIC, 512, 64, 1)[0], gate.W12)

    def test_second_slab_reads_absolute_selected_rows(self):
        past = 64
        selected = np.full((64, 512), -1, "i4")
        for row in range(64):
            count = (past+row)//4+1
            selected[row, :count] = np.arange(count)
        slabs = list(gate.slabs_for(past, 64, 32, selected))
        self.assertEqual([s.first for s in slabs], [0, 32])
        self.assertEqual([int(s.slots[-1]) for s in slabs], [95, 127])

    def replay(self, corrupt=None):
        orig = np.zeros((1, 5, gate.WIDTH), "u2")
        expected = np.arange(orig.size, dtype="u2").reshape(orig.shape)
        slab = gate.Slab(0, 1, 64, 3, 2, np.array([0, 1], "i4"),
                         np.array([[0, 1, -1]], "i4"))
        dev = MemoryDriver(slab, expected, corrupt)
        with ExitStack() as scope:
            return gate.compare(dev, scope, {symbol: symbol for symbol in gate.POINTERS},
                "mock", 63, None, [slab],
                (0, 0, 0, 0), orig, orig, np.ones(1, "u2"), np.zeros(5, "f4"),
                expected, lambda slots, h: np.full((h.stop-h.start, len(slots), gate.CHANNELS),
                                                   h.start+1, "u2"))

    def test_matched_events_and_short_final_stripe(self):
        report = self.replay()
        projection = report["slabs"][0]["projection_events"]
        attention = report["map_to_consumer_events"]
        for result in (projection, attention):
            for arm in gate.ARMS:
                self.assertEqual(result["arms"][arm]["samples_ms"], [3.0]*6)
                self.assertEqual(list(result["arms"][arm]["graph_including_diagnostics_ms"]), [3.25]*6)
                self.assertEqual(list(result["arms"][arm]["stripe_intervals_ms"]), [[1.0]*3]*6)
                self.assertEqual([order.index(arm) for order in result["order"]].count(0), 2)
        self.assertEqual(report["slabs"][0]["expansion_words_all_arms"], 3*5*2*448)

    def test_detects_candidate_drift_in_stripe_before_later_overwrite(self):
        with self.assertRaisesRegex(AssertionError, f"{gate.CYCLIC}/row0/head0"):
            self.replay(corrupt=(gate.CYCLIC, 0))

    def test_rejects_a_write_into_expansion_canary(self):
        with self.assertRaisesRegex(ValueError, "device buffer canary changed"):
            self.replay(corrupt=(gate.W18, "canary"))

    def test_each_timed_arm_must_write_its_own_expansion(self):
        for arm in gate.ARMS:
            with self.subTest(arm=arm), self.assertRaisesRegex(AssertionError, f"{arm}/timed projection"):
                self.replay(corrupt=(arm, "skip-timed"))

    def test_timed_middle_stripe_must_write_before_next_head_reuses_scratch(self):
        for arm in gate.ARMS:
            for scope in ("projection", "whole"):
                with self.subTest(arm=arm, scope=scope), self.assertRaisesRegex(AssertionError, "stripe readback"):
                    self.replay(corrupt=(arm, scope, 2))

    def test_deep_workspace_fits_the_original_scratch(self):
        first, count, cap, stride, stripe = next(gate.batches(1_048_512, 64, 32))
        slab = gate.Slab(first, count, cap, stride, stripe, np.empty(0), np.empty(0))
        self.assertEqual((4*slab.map_words, 2*slab.expanded_words), (524_292, 58_720_256))
        self.assertEqual(gate.history_layout(1_048_512, 0)[-1], 8_454_758_400)

    def test_inventory_tampering_rejected_before_driver_load(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(gate, "Driver") as driver:
            root = Path(directory)
            (root / "inventory.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "unexpected bytes"):
                gate.seal(root, "bad")
            driver.assert_not_called()


if __name__ == "__main__":
    unittest.main()
