"""DFlash2 v1 transfer probe. Set SM80_TEST_DFLASH2_DEVICE_BRIDGE and SM80_TEST_DFLASH2_TAP_GPUS=0,1."""

import ctypes as c
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import tempfile
import unittest


class Span(c.Structure):
    _fields_ = [("slot", c.c_int64), ("position", c.c_int64), ("value", c.c_int64)]


class Matrix(c.Structure):
    _fields_ = [
        ("data", c.c_uint64), ("context", c.c_void_p), ("event", c.c_void_p),
        ("rows", c.c_int64), ("first", c.c_int64), ("count", c.c_int64),
    ]


class Driver:
    def __init__(self):
        self.lib = c.CDLL("libcuda.so.1")
        self.call("cuInit", 0)

    def call(self, name, *args):
        result = getattr(self.lib, name)(*args)
        if result:
            description = c.c_char_p()
            self.lib.cuGetErrorString(result, c.byref(description))
            raise RuntimeError(f"{name} failed ({result}): {description.value!r}")

    def current(self):
        ctx = c.c_void_p()
        self.call("cuCtxGetCurrent", c.byref(ctx))
        return ctx.value

    @contextmanager
    def pushed(self, ctx):
        original = self.current()
        self.call("cuCtxPushCurrent_v2", c.c_void_p(ctx))
        try:
            yield
        finally:
            restored = c.c_void_p()
            self.call("cuCtxPopCurrent_v2", c.byref(restored))
            if restored.value != ctx or self.current() != original:
                raise AssertionError("driver context stack changed during the bridge call")

    @contextmanager
    def uploaded(self, tensor, ordinal, first, taps):
        """Publish one private-context matrix after an asynchronous HtoD on a non-default stream."""
        source = tensor.contiguous()
        size = c.c_size_t(source.numel() * source.element_size())
        original = self.current()
        dev, ctx = c.c_int(), c.c_void_p()
        self.call("cuDeviceGet", c.byref(dev), ordinal)
        self.call("cuCtxCreate_v2", c.byref(ctx), 0, dev)
        pinned, memory, stream, event = c.c_void_p(), c.c_uint64(), c.c_void_p(), c.c_void_p()
        try:
            try:
                self.call("cuMemAlloc_v2", c.byref(memory), size)
                self.call("cuMemAllocHost_v2", c.byref(pinned), size)
                c.memmove(pinned, source.data_ptr(), size.value)
                self.call("cuStreamCreate", c.byref(stream), 1)
                self.call("cuEventCreate", c.byref(event), 2)
                self.call("cuMemcpyHtoDAsync_v2", memory, pinned, size, stream)
                self.call("cuEventRecord", event, stream)
            finally:
                restored = c.c_void_p()
                self.call("cuCtxPopCurrent_v2", c.byref(restored))
            if self.current() != original:
                raise AssertionError("private context did not restore its caller")
            yield Matrix(memory.value, ctx.value, event.value, len(source), first, taps)
        finally:
            try:
                if pinned.value:
                    with self.pushed(ctx.value):
                        self.call("cuCtxSynchronize")
                        self.call("cuMemFreeHost", pinned)
            finally:
                # cuCtxDestroy releases the context's events, streams and allocations.
                self.call("cuCtxDestroy_v2", ctx)


@unittest.skipUnless(os.environ.get("SM80_TEST_DFLASH2_DEVICE_BRIDGE"), "requires the v1 tap bridge")
class DeviceTapTest(unittest.TestCase):
    def setUp(self):
        import torch

        self.lib = c.CDLL(os.environ["SM80_TEST_DFLASH2_DEVICE_BRIDGE"])
        for name, types in {
            "open": [c.c_char_p, c.c_int, c.c_int64, c.POINTER(c.c_void_p)],
            "append": [c.c_void_p, c.POINTER(Span), c.c_int64, c.c_void_p, c.c_int64],
            "append_device_v1": [c.c_void_p, c.POINTER(Span), c.c_int64, c.POINTER(c.c_int64),
                                 c.POINTER(Matrix), c.c_int64],
            "draft": [c.c_void_p, c.POINTER(Span), c.c_int64, c.POINTER(c.c_int32)],
            "reset": [c.c_void_p, c.c_int64],
        }.items():
            method = getattr(self.lib, "sm80_dflash2_" + name)
            method.argtypes, method.restype = types, c.c_char_p
        self.lib.sm80_dflash2_close.argtypes, self.lib.sm80_dflash2_close.restype = [c.c_void_p], None
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        # Independent bytes for each checkpoint layer, hidden column, target row and slot.
        col = (torch.arange(12800, dtype=torch.int32) * 7 % 127).to(torch.uint8)
        row = (torch.arange(2061, dtype=torch.int32) * 11 % 113).to(torch.uint8)
        self.features = (row[:, None] + col).to(torch.bfloat16)
        self.spans = (Span * 2)(Span(2, 0, 2), Span(0, 0, 2051))
        self.physical = (c.c_int64 * 2)(7, 2054)
        # Slot 2 rejects five rows. Slot 0 rejects three and evicts its three oldest committed rows.
        expected = torch.cat([self.features[:2], self.features[10:2058]])
        positions = torch.cat([torch.arange(2), torch.arange(3, 2051)])

        class Fixture(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("reference", expected)
                self.register_buffer("locations", positions)

            @torch.jit.export
            def project(self, rows: torch.Tensor, pos: torch.Tensor):
                if not torch.equal(rows, self.reference) or not torch.equal(pos, self.locations):
                    raise RuntimeError("DFlash2 projection received incorrect BF16 features or positions")
                sentinel = rows[:, ::2560].T.contiguous().reshape(5, -1, 1, 1)
                values = sentinel.expand(5, -1, 8, 128)
                return values, values

            def forward(self, anchors: torch.Tensor, pos: torch.Tensor, keys: torch.Tensor,
                        values: torch.Tensor, valid: torch.Tensor):
                count = valid.long().sum(1)
                tail = values[-1, :, :, 0, 0].gather(1, (count - 1)[:, None]).flatten()
                return (anchors + count + keys[0, :, 0, 0, 0].long() + tail.long())[:, None] + pos[:, 1:]

        self.archive = Path(self.work.name) / "test.pt"
        torch.jit.script(Fixture()).save(str(self.archive))

    def open(self, device):
        handle = c.c_void_p()
        self.assertIsNone(self.lib.sm80_dflash2_open(os.fsencode(self.archive), device, 3, c.byref(handle)))
        self.addCleanup(self.lib.sm80_dflash2_close, handle)
        return handle

    def host_reference(self, handle):
        import torch

        committed = torch.cat([self.features[:2], self.features[7:2058]])
        self.assertIsNone(self.lib.sm80_dflash2_append(handle, self.spans, 2, committed.data_ptr(), len(committed)))
        ids = self.draft(handle)
        for slot in (2, 0):
            self.assertIsNone(self.lib.sm80_dflash2_reset(handle, slot))
        return ids

    def draft(self, handle):
        requests = (Span * 2)(Span(2, 2, 17), Span(0, 2051, 67))
        ids = (c.c_int32 * 14)()
        self.assertIsNone(self.lib.sm80_dflash2_draft(handle, requests, 2, ids))
        return list(ids)

    def test_cpu_host_reference_and_device_rejection(self):
        handle = self.open(-1)
        self.assertEqual(self.host_reference(handle), self.host_reference(handle))
        error = self.lib.sm80_dflash2_append_device_v1(handle, self.spans, 2, self.physical, (Matrix * 2)(), 2)
        self.assertIn(b"invalid DFlash2 device tap arguments", error)

    @unittest.skipUnless(os.environ.get("SM80_TEST_DFLASH2_TAP_GPUS"), "set both reserved GPU ordinals")
    def test_two_private_contexts_commit_and_restore(self):
        rank0, rank1 = map(int, os.environ["SM80_TEST_DFLASH2_TAP_GPUS"].split(","))
        self.assertNotEqual(rank0, rank1)
        handle = self.open(rank1)
        reference = self.host_reference(handle)
        driver = Driver()
        with ExitStack() as stack:
            split = 3 * 2560
            left = stack.enter_context(driver.uploaded(self.features[:, :split], rank0, 0, 3))
            right = stack.enter_context(driver.uploaded(self.features[:, split:], rank1, 3, 2))
            with driver.pushed(left.context):
                def append(matrices):
                    result = self.lib.sm80_dflash2_append_device_v1(
                        handle, self.spans, 2, self.physical, (Matrix * 2)(*matrices), 2)
                    self.assertEqual(driver.current(), left.context)
                    return result

                # Fail after the first rank's copies were queued; retry at the same cache positions.
                wrong = Matrix.from_buffer_copy(right)
                wrong.context = left.context
                self.assertIn(b"source allocation", append([left, wrong]))
                self.assertIsNone(append([left, right]))
        # Producer allocations and events have been destroyed before draft reads the cache.
        self.assertEqual(self.draft(handle), reference)


if __name__ == "__main__":
    unittest.main(verbosity=2)
