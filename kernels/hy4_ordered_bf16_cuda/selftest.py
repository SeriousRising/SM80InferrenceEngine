import unittest

import numpy as np

from fixtures import bf16, probe_operands
from gate import BASE, HEAD, HEAD_BATCH, alternating, plan, require_words


class OrderedTest(unittest.TestCase):
    def test_mode_and_alignment(self):
        def inspect(m, n, k, candidate=True):
            return list(plan(m, n, k, m, False, True, candidate, 16, 32, 64))

        for m in (1, 2, 3, 4, 5, 6, 7, 32, 36, 64):
            launch, = inspect(m, 129, 1056)
            self.assertEqual(launch.grid, (17 if m == 1 else 5, (m + 3) // 4, 1)
                             if m not in (2, 3) else (5, 1, 1))
            self.assertEqual(launch.name, BASE + f"_m{min(4, m)}_v1")
            self.assertEqual(launch.threads, 128)
            self.assertEqual([a.value for a in launch.args],
                             [16, 32, 64, 129, 1056, 1] if m == 1
                             else [16, 32, 64, m, 129, 1056, 1024, 1])
        x, y = inspect(65536, 129, 32, candidate=False)
        self.assertEqual([x.grid, y.grid], [(129, 65534, 1), (129, 2, 1)])
        self.assertEqual([a.value for a in y.args[:3]], [16 + 65534 * 64, 32, 64 + 65534 * 258])
        x, y = inspect(65536, 129, 32)
        self.assertEqual([x.grid, y.grid], [(5, 16384, 1), (5, 1, 1)])
        self.assertEqual([a.value for a in y.args[3:]], [2, 129, 32, 512, 1])
        small, = inspect(5, 128, 3072)
        self.assertEqual((small.name, small.grid, small.threads), (BASE + "_small_v1", (128, 2, 1), 32))
        for dims in [(0, 7, 32), (2, 0, 32), (2, 9, 31), (1, 262144, 65536)]:
            with self.assertRaises(ValueError):
                inspect(*dims)
        with self.assertRaises(ValueError):
            list(plan(3, 129, 32, 3, False, True, True, 8, 32, 64))

    def test_head_single_and_batched_tail(self):
        for logical, symbol, threads, arguments in [
            (1, HEAD, 4, (3072,)), (2, HEAD_BATCH, 1, (3072, 0)),
            (3, HEAD_BATCH, 1, (3072, 0)), (4, HEAD_BATCH, 1, (3072, 192)),
            (36, HEAD_BATCH, 1, (3072, 192)),
        ]:
            launch, = plan(1, 120832, 3072, logical, True, False, False, 16, 32, 64)
            self.assertEqual((launch.name, launch.grid, launch.threads), (symbol, (120832, 1, 1), threads))
            self.assertEqual(tuple(a.value for a in launch.args), (16, 32, 64) + arguments)

    def test_banks_and_tail(self):
        def bank(row, pair):
            return row ^ ((pair // 4) * 4)

        for row_offset in range(0, 32, 4):
            for word in range(4):
                banks = {bank(row_offset + lane // 8, 4 * (lane % 8) + word)
                         for lane in range(32)}
                self.assertEqual(banks, set(range(32)))
        for pair in range(32):
            self.assertEqual({bank(row, pair) for row in range(32)}, set(range(32)))
        for k in (32, 480, 512, 544, 960, 992, 1024, 1056, 3072, 8192, 13824, 16384):
            panel = 512 if k <= 1024 else 1024
            starts = list(range(0, k, panel))
            for warps in (4, 8):
                actual = [group + warp * panel for group in range(0, k, panel * warps)
                          for warp in range(warps) if group + warp * panel < k]
                self.assertEqual(actual, starts)
            for start in starts:
                for p in range(start // 2, min(start + panel, k) // 2, 32):
                    self.assertIn(min(32, min(start + panel, k) // 2 - p), (16, 32))

    def test_comparison_and_timing_order(self):
        bits = np.array([0x3F808000, 0x3F818000, 0, 0x80004000], dtype="<u4")
        expected = np.array([0x3F80, 0x3F82, 0, 0x8000], dtype="<u2")
        require_words(bf16(bits.view("<f4")), expected, "tie, signed zero, underflow")
        with self.assertRaisesRegex(ValueError, "first at 3"):
            require_words(expected, expected & 0x7fff, "equal numeric value, different bit pattern")
        order = []
        stats = alternating(2, 6, lambda side: order.append(side) or 1 + (side == "candidate"))
        self.assertEqual(len(order), 16)
        self.assertEqual(stats["order"][:2], [("original", "candidate"), ("candidate", "original")])
        self.assertEqual(stats["original"]["median_ms"], 1)
        self.assertEqual(stats["candidate"]["median_ms"], 2)

    def test_packed_probe_geometry(self):
        x, w = probe_operands()
        self.assertEqual((x.shape, w.shape), ((5, 1056), (129, 1056)))
        self.assertEqual(int(w[-1, -1]), 0xBF80)


if __name__ == "__main__":
    unittest.main()
