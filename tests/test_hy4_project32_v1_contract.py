"""CPU-only checks for the isolated Hy4 projection32 comparison."""
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from kernels.hy4_prefill_cuda.reuse_project32_v1 import (
    Host, SYMBOL, projection_op, work,
)
from kernels.hy4_prefill_cuda.reuse_project32_v1_device import (
    BRANCHES, events_for_case, raw_words,
)


class Project32V1(unittest.TestCase):
    def test_dispatch_preserves_arguments_head_stripes_and_short_launches(self):
        for cap in (1, 16, 32, 36, 63, 64, 65, 2118, 65536):
            with self.subTest(cap=cap):
                args = (11, 0, 23, 34, 45, 56, 120, 127, 64, cap, 30)
                base = ("hy4_reuse_project", ((cap+15)//16, 2, 7), args)
                got = projection_op(base)
                expected = base if cap < 64 else (SYMBOL, ((cap+31)//32, 2, 7), args)
                self.assertEqual(got, expected)

    def test_payload_and_compute_counts_with_capacity_overlaunch(self):
        base = work(used=2106, capacity=2118, heads=32, context=2118, candidate=False)
        test = work(used=2106, capacity=2118, heads=32, context=2118, candidate=True)
        self.assertEqual((base["active_ctas"], test["active_ctas"]), (132*32*7, 66*32*7))
        self.assertEqual((base["launched_ctas"], test["launched_ctas"]), (133*32*7, 67*32*7))
        self.assertEqual(test["weight_payload_bytes"]*2, base["weight_payload_bytes"])
        for key in ("active_projection_flops", "issued_projection_flops",
                    "latent_payload_bytes", "output_payload_bytes"):
            self.assertEqual(test[key], base[key])
        self.assertEqual(test["active_projection_flops"], 2*2106*32*448*512)
        self.assertEqual(test["issued_projection_flops"], 2*2112*32*448*512)
        for used in (1, 15, 16, 17, 31, 32, 33, 48, 49, 63, 64, 65):
            with self.subTest(used=used):
                result = work(used=used, capacity=96, heads=2, context=120, candidate=True)
                self.assertEqual(result["issued_projection_flops"], 2*((used+15)//16)*16*2*448*512)
        bos = work(used=1, capacity=1, heads=32, context=1, candidate=True)
        self.assertEqual(bos["bos_reduction_adds"], 32*448*15)
        self.assertEqual(bos["issued_projection_flops"], 2*32*448*512)

    def test_host_recovers_every_pair_order_sensitive_word_and_preserves_tail(self):
        heads, cap = 1, 97
        keys = np.zeros((cap,576),dtype="u2")
        # Each row, lane, channel tile and half must remain in its assigned output.
        keys[:,[28,30,31]] = (0x4b80, 0x3f80, 0xcb80)  # 2**24, 1, -2**24
        keys[:,33] = 0x3f80
        keys[1::2,33] = 0xbf80
        weights_t = np.full((512,heads*448),0x3f80,"u2")
        weights_t[33,1::2] = 0xbf80
        expected = np.broadcast_to(np.array([0x4000,0],dtype="u2"),(cap,224,2)).reshape(cap,448).copy()
        expected[1::2] = expected[1::2,::-1]
        with tempfile.TemporaryDirectory() as tmp:
            host = Host(tmp)
            for used in (16, 17, 31, 32, 47, 48, 49, 64, 65, cap):
                with self.subTest(used=used):
                    out = np.full((cap,heads*448),0xffff,"u2")
                    host.project(used,heads,keys,weights_t,out)
                    np.testing.assert_array_equal(out[:used], expected[:used])
                    np.testing.assert_array_equal(out[used:], np.full_like(out[used:],0xffff))

    def test_timing_pairs_balance_order_and_place_resets_outside_events(self):
        notes = []
        shape = (0,1,64,64,2)
        position = ("hy4_reuse_positions",(1,1,1),())
        project = ("hy4_reuse_project",(4,2,7),(64,0))
        consume = ("hy4_reuse_consume",(1,2,1),())
        ops = [(shape,0,op) for op in (position,project,consume)]
        expected = np.zeros((1,2,256),"u2")

        class Device:
            def copy(self, *args):
                notes.append("restore")

            def read(self, *args):
                notes.append("read")
                return expected

        def elapsed(dev, events, launchers):
            notes.append("start")
            for fn in launchers:
                fn()
            notes.append("stop")
            return 1.0

        def prepare(dev, functions, op):
            return lambda: notes.append(op[0])

        def expansion(*args, **kwargs):
            notes.append("read")
            return {"expansion":{"passed":True}}

        name = "kernels.hy4_prefill_cuda.reuse_project32_v1_device"
        with patch(name+".operations",return_value=ops), patch(name+".elapsed",elapsed), \
                patch(name+".prepare",prepare), patch(name+".validate_projection",expansion):
            result = events_for_case(Device(),(),{},dict(q=1,original=2),
                                     dict(q=expected,expected=expected),{}, {0:([],None)}, 1, 2)
        for i, symbol in enumerate((SYMBOL,project[0],project[0],SYMBOL,SYMBOL,project[0])):
            a = i*5
            self.assertEqual(notes[a:a+5], [position[0],"start",symbol,"stop","read"])
            b = 30+i*7
            self.assertEqual(notes[b:b+7], ["restore","start",position[0],symbol,consume[0],"stop","read"])
        self.assertEqual(result["attention"]["order"], [list(BRANCHES),list(BRANCHES[::-1])])
        self.assertEqual(result["attention"]["project32"]["samples_ms"], [1.0,1.0])

    def test_raw_comparison_distinguishes_signed_zero(self):
        words = raw_words(np.array([-0.0],dtype="f4"),np.array([0.0],dtype="f4"))
        self.assertFalse(words["passed"])
        self.assertEqual(words["actual_bits"],0x80000000)


if __name__ == "__main__":
    unittest.main()
