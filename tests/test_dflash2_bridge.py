"""Exercise the native bridge with a scripted CPU fixture and the real cache layout."""

import ctypes as c
import os
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(os.environ.get("SM80_TEST_DFLASH2_BRIDGE"), "requires a built libtorch bridge")
class DFlash2BridgeTest(unittest.TestCase):
    def test_cache_commit_fork_reuse_and_wrap(self):
        import torch

        class Fixture(torch.nn.Module):
            @torch.jit.export
            def project(self, rows: torch.Tensor, pos: torch.Tensor):
                value = rows[:, 0].view(1, -1, 1, 1).expand(5, -1, 8, 128)
                return value, value

            def forward(
                self,
                anchors: torch.Tensor,
                positions: torch.Tensor,
                keys: torch.Tensor,
                values: torch.Tensor,
                valid: torch.Tensor,
            ):
                # Encode both ends of the cache to detect stale, misordered or cross-slot rows.
                count = valid.long().sum(-1)
                last = values[4, :, :, 7, 127].gather(1, (count - 1).unsqueeze(1)).flatten()
                first = keys[0, :, 0, 0, 0]
                return (first.long() + last.long() + anchors + count).unsqueeze(1) + positions[
                    :, 1:
                ]

        class Span(c.Structure):
            _fields_ = [("slot", c.c_int64), ("position", c.c_int64), ("n", c.c_int64)]

        lib = c.CDLL(os.environ["SM80_TEST_DFLASH2_BRIDGE"])
        ctx = c.c_void_p()
        for name, signature in {
            "open": [c.c_char_p, c.c_int, c.c_int64, c.POINTER(c.c_void_p)],
            "append": [c.c_void_p, c.POINTER(Span), c.c_int64, c.c_void_p, c.c_int64],
            "draft": [c.c_void_p, c.POINTER(Span), c.c_int64, c.POINTER(c.c_int32)],
            "fork": [c.c_void_p, c.c_int64, c.c_int64],
            "reset": [c.c_void_p, c.c_int64],
        }.items():
            fun = getattr(lib, "sm80_dflash2_" + name)
            fun.argtypes, fun.restype = signature, c.c_char_p
        lib.sm80_dflash2_close.argtypes = [c.c_void_p]
        lib.sm80_dflash2_close.restype = None

        def append(spans, values):
            rows = torch.zeros(len(values), 12800, dtype=torch.bfloat16)
            rows[:, 0] = torch.tensor(values, dtype=torch.bfloat16)
            return lib.sm80_dflash2_append(
                ctx, (Span * len(spans))(*spans), len(spans), rows.data_ptr(), len(values)
            )

        def draft(spans):
            out = (c.c_int32 * (len(spans) * 7))()
            self.assertIsNone(
                lib.sm80_dflash2_draft(ctx, (Span * len(spans))(*spans), len(spans), out)
            )
            return list(out)

        with tempfile.TemporaryDirectory() as work:
            model = Path(work) / "fixture.pt"
            torch.jit.save(torch.jit.script(Fixture()), str(model))
            self.assertIsNone(lib.sm80_dflash2_open(os.fsencode(model), -1, 3, c.byref(ctx)))
            try:
                self.assertIsNone(append([Span(0, 0, 2), Span(1, 0, 1)], [3, 7, 11]))
                self.assertIsNone(lib.sm80_dflash2_fork(ctx, 0, 2))
                self.assertIsNone(append([Span(2, 2, 1)], [20]))
                self.assertIsNotNone(append([Span(0, 2, 1), Span(1, 7, 1)], [90, 80]))
                self.assertEqual(
                    draft([Span(0, 2, 4), Span(1, 1, 0), Span(2, 3, 2)])[::7], [19, 25, 32]
                )
                self.assertIsNone(lib.sm80_dflash2_reset(ctx, 1))
                self.assertIsNone(append([Span(1, 0, 2049)], [80, 2] + [3] * 2046 + [7]))
                self.assertEqual(draft([Span(1, 2049, 0)])[0], 2 + 7 + 2048 + 2050)
            finally:
                lib.sm80_dflash2_close(ctx)
