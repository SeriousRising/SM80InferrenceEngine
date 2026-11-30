"""DFlash2 v1 transfer probe. Set SM80_TEST_DFLASH2_DEVICE_BRIDGE and SM80_TEST_DFLASH2_TAP_GPUS=0,1."""

import ctypes as c
import hashlib
import json
from contextlib import ExitStack, contextmanager
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class Span(c.Structure):
    _fields_ = [("slot", c.c_int64), ("position", c.c_int64), ("value", c.c_int64)]


class Matrix(c.Structure):
    _fields_ = [
        ("data", c.c_uint64), ("context", c.c_void_p), ("event", c.c_void_p),
        ("rows", c.c_int64), ("first", c.c_int64), ("count", c.c_int64),
    ]


def load_bridge():
    lib = c.CDLL(os.environ["SM80_TEST_DFLASH2_DEVICE_BRIDGE"])
    for name, types in {
        "open": [c.c_char_p, c.c_int, c.c_int64, c.POINTER(c.c_void_p)],
        "append": [c.c_void_p, c.POINTER(Span), c.c_int64, c.c_void_p, c.c_int64],
        "append_device_v1": [c.c_void_p, c.POINTER(Span), c.c_int64, c.POINTER(c.c_int64),
                             c.POINTER(Matrix), c.c_int64],
        "draft": [c.c_void_p, c.POINTER(Span), c.c_int64, c.POINTER(c.c_int32)],
        "reset": [c.c_void_p, c.c_int64],
    }.items():
        method = getattr(lib, "sm80_dflash2_" + name)
        method.argtypes, method.restype = types, c.c_char_p
    lib.sm80_dflash2_close.argtypes, lib.sm80_dflash2_close.restype = [c.c_void_p], None
    return lib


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

    def primary_active(self, ordinal):
        flags, active = c.c_uint(), c.c_int()
        self.call("cuDevicePrimaryCtxGetState", c.c_int(ordinal), c.byref(flags), c.byref(active))
        return bool(active.value)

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


def real_features():
    import torch

    values = torch.randn((28, 12800), generator=torch.Generator().manual_seed(719),
                         device="cpu", dtype=torch.float32).to(torch.bfloat16)
    left = values[:, :7680].contiguous()
    right = values[:, 7680:].contiguous()
    if not torch.equal(values, torch.cat((left, right), dim=1)):
        raise AssertionError("rank tap slices did not reconstruct the original BF16 features")
    digest = hashlib.sha256(c.string_at(values.data_ptr(), values.numel() * values.element_size())).hexdigest()
    return values, digest


def archive_order(order):
    """Run a transfer order in this fresh process and return one result per invocation."""
    import torch

    if not order or set(order) - {"H", "D"}:
        raise ValueError("archive order must contain H and D transfer modes")
    rank0, rank1 = map(int, os.environ["SM80_TEST_DFLASH2_TAP_GPUS"].split(","))
    lib = load_bridge()
    driver = Driver()
    values, digest = real_features()
    rows = len(values)
    append = (Span * 1)(Span(0, 0, rows))
    draft = (Span * 1)(Span(0, rows, 794))
    physical = (c.c_int64 * 1)(rows)
    archive = os.fsencode(os.environ["SM80_TEST_DFLASH2_REAL_MODEL"])

    def checked(error):
        if error is not None:
            raise RuntimeError(error.decode())

    with ExitStack() as allocations:
        left = allocations.enter_context(driver.uploaded(values[:, :7680], rank0, 0, 3))
        right = allocations.enter_context(driver.uploaded(values[:, 7680:], rank1, 3, 2))
        matrices = (Matrix * 2)(left, right)

        def run():
            handle = c.c_void_p()
            checked(lib.sm80_dflash2_open(archive, rank1, 1, c.byref(handle)))
            observed = []
            try:
                for index, mode in enumerate(order):
                    if index:
                        checked(lib.sm80_dflash2_reset(handle, 0))
                    if mode == "D":
                        checked(lib.sm80_dflash2_append_device_v1(handle, append, 1, physical, matrices, 2))
                    else:
                        checked(lib.sm80_dflash2_append(handle, append, 1, values.data_ptr(), rows))
                    ids = (c.c_int32 * 7)()
                    checked(lib.sm80_dflash2_draft(handle, draft, 1, ids))
                    observed.append(list(ids))
            finally:
                lib.sm80_dflash2_close(handle)
            return {"order": order, "features_sha256": digest, "ids": observed}

        with ThreadPoolExecutor(max_workers=1) as worker:
            return worker.submit(run).result()


def fresh_archive_order(order):
    result = subprocess.run([sys.executable, __file__, "--archive-order", order],
                            capture_output=True, text=True)
    if result.returncode:
        raise AssertionError(f"{order} failed in a fresh process\n{result.stdout}\n{result.stderr}")
    return json.loads(result.stdout.strip().splitlines()[-1])


@unittest.skipUnless(os.environ.get("SM80_TEST_DFLASH2_REAL_MODEL") and os.environ.get("SM80_TEST_DFLASH2_TAP_GPUS"),
                     "set the real model path and both reserved GPU ordinals")
class RealArchiveOrderTest(unittest.TestCase):
    def test_same_invocation_parity_across_fresh_processes(self):
        host = fresh_archive_order("HHHH")
        for order in ("DDDD", "HHDH", "DDDH", "HDDH", "DHHD"):
            with self.subTest(order=order):
                result = fresh_archive_order(order)
                print(json.dumps(result), flush=True)
                self.assertEqual(result["features_sha256"], host["features_sha256"])
                self.assertEqual(result["ids"], host["ids"])


@unittest.skipUnless(os.environ.get("SM80_TEST_DFLASH2_DEVICE_BRIDGE"), "requires the v1 tap bridge")
class DeviceTapTest(unittest.TestCase):
    def setUp(self):
        import torch

        self.lib = load_bridge()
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


@unittest.skipUnless(os.environ.get("SM80_TEST_DFLASH2_REAL_MODEL") and os.environ.get("SM80_TEST_DFLASH2_TAP_GPUS"),
                     "set the real model path and both reserved GPU ordinals")
class RealArchiveDeviceTest(unittest.TestCase):
    def test_first_projection_on_fresh_libtorch_threads(self):
        import torch

        rank0, rank1 = map(int, os.environ["SM80_TEST_DFLASH2_TAP_GPUS"].split(","))
        self.assertNotEqual(rank0, rank1)
        archive = os.fsencode(os.environ["SM80_TEST_DFLASH2_REAL_MODEL"])
        selected = os.environ.get("SM80_TEST_DFLASH2_CONTEXT_MODE")
        tls_modes = ("private0", "deferred1")
        if selected is None:
            # Each case requires a process in which GPU 0's primary has never
            # been created. A new worker thread alone cannot provide that.
            for mode in tls_modes:
                subprocess.run([sys.executable, __file__, "RealArchiveDeviceTest"], check=True,
                               env={**os.environ, "SM80_TEST_DFLASH2_CONTEXT_MODE": mode})
        # A cold device call must match a cold host call. Use an independent
        # process so the two paths have identical project/forward call history.
        host_reference = fresh_archive_order("HH")
        observer = None
        if helper := os.environ.get("SM80_TEST_DFLASH2_C10_PROBE"):
            observer = c.CDLL(helper)
            observer.sm80_test_c10_device.argtypes = [c.POINTER(c.c_int)]
            observer.sm80_test_c10_maybe_set_device.argtypes = [c.c_int]
        if selected in tls_modes:
            self.assertIsNotNone(observer, "set SM80_TEST_DFLASH2_C10_PROBE to the pinned c10 test helper")
        lib = load_bridge()
        driver = Driver()
        cudart = c.CDLL("libcudart.so." + torch.version.cuda.split(".")[0])
        # First HTTP prefill in the serving receipt contained 28 rows. Do not
        # run a host projection before the device path initializes cuBLAS.
        rows = 28
        features, digest = real_features()
        self.assertEqual(digest, host_reference["features_sha256"])
        spans = (Span * 1)(Span(0, 0, rows))
        physical = (c.c_int64 * 1)(rows)
        draft = (Span * 1)(Span(0, rows, 794))

        def runtime_device():
            device = c.c_int(-1)
            self.assertEqual(cudart.cudaGetDevice(c.byref(device)), 0)
            return device.value

        def logical_device():
            device = c.c_int(-1)
            self.assertEqual(observer.sm80_test_c10_device(c.byref(device)), 0)
            return device.value

        with ExitStack() as allocations:
            left = allocations.enter_context(driver.uploaded(features[:, :7680], rank0, 0, 3))
            right = allocations.enter_context(driver.uploaded(features[:, 7680:], rank1, 3, 2))
            matrices = (Matrix * 2)(left, right)

            def run(mode):
                handle = c.c_void_p()
                def open_model():
                    self.assertIsNone(lib.sm80_dflash2_open(archive, rank1, 1, c.byref(handle)))
                try:
                    with ExitStack() as state:
                        if mode in tls_modes:
                            state.enter_context(driver.pushed(left.context))
                            self.assertFalse(driver.primary_active(rank0), "use a fresh process")
                            if mode == "deferred1":
                                self.assertFalse(driver.primary_active(rank1), "defer before model load")
                                self.assertEqual(observer.sm80_test_c10_maybe_set_device(rank1), 0)
                            self.assertEqual(logical_device(), rank1 if mode == "deferred1" else rank0)
                            self.assertEqual(runtime_device(), rank0)
                            self.assertEqual(driver.current(), left.context)
                            def load_on_draft_gpu():
                                self.assertEqual(cudart.cudaSetDevice(rank1), 0)
                                open_model()
                            with ThreadPoolExecutor(max_workers=1) as loader:
                                loader.submit(load_on_draft_gpu).result()
                            self.assertTrue(driver.primary_active(rank1))
                            self.assertFalse(driver.primary_active(rank0))
                        else:
                            open_model()
                        if mode in ("runtime0", "runtime1", "null"):
                            device = rank1 if mode == "runtime1" else rank0
                            torch.cuda.set_device(device)
                            self.assertEqual(cudart.cudaSetDevice(device), 0)
                        if mode == "runtime1":
                            explicit_stream = torch.cuda.Stream(device=rank1)
                            state.enter_context(torch.cuda.stream(explicit_stream))
                        if mode == "null":
                            driver.call("cuCtxSetCurrent", c.c_void_p())
                            self.assertIsNone(driver.current())
                        if mode in ("foreign0", "foreign1"):
                            state.enter_context(driver.pushed(left.context if mode == "foreign0" else right.context))
                        before = driver.current()
                        # In cold/null mode even cudaGetDevice may initialize
                        # the runtime. Observe the unmodified driver state first.
                        ordinal = None if mode in ("cold", "null") else runtime_device()
                        logical = logical_device() if observer and ordinal is not None else None
                        def check_caller():
                            self.assertEqual(driver.current(), before, mode)
                            if ordinal is not None:
                                self.assertEqual(runtime_device(), ordinal, mode)
                            if logical is not None:
                                self.assertEqual(logical_device(), logical, mode)
                            if mode == "runtime1":
                                self.assertEqual(torch.cuda.current_stream(rank1), explicit_stream)
                            if mode in tls_modes:
                                for ctx, dev in ((left.context, rank0), (right.context, rank1)):
                                    with driver.pushed(ctx):
                                        self.assertEqual(runtime_device(), dev)
                                        self.assertEqual(logical_device(), rank1 if mode == "deferred1" else dev)
                        check_caller()
                        if mode in tls_modes:
                            invalid = (Matrix * 2)(left, right)
                            invalid[1].context = left.context
                            error = lib.sm80_dflash2_append_device_v1(handle, spans, 1, physical, invalid, 2)
                            self.assertIn(b"source allocation", error)
                            check_caller()
                        error = lib.sm80_dflash2_append_device_v1(handle, spans, 1, physical, matrices, 2)
                        after = driver.current()
                        self.assertIsNone(error, f"{mode} entry={before!r} exit={after!r}: {error!r}")
                        check_caller()
                        # Fail on a stale cache position and verify error cleanup as well.
                        error = lib.sm80_dflash2_append_device_v1(handle, spans, 1, physical, matrices, 2)
                        self.assertIn(b"expected 0", error)
                        check_caller()
                    result = (c.c_int32 * 7)()
                    self.assertIsNone(lib.sm80_dflash2_draft(handle, draft, 1, result))
                    device_ids = list(result)
                    self.assertIsNone(lib.sm80_dflash2_reset(handle, 0))
                    self.assertIsNone(lib.sm80_dflash2_append(handle, spans, 1, features.data_ptr(), rows))
                    self.assertIsNone(lib.sm80_dflash2_draft(handle, draft, 1, result))
                    self.assertEqual(device_ids, host_reference["ids"][0], f"{mode} cold device vs cold host")
                    self.assertEqual(list(result), host_reference["ids"][1], f"{mode} second host vs second host")
                    print(f"real DFlash2 project {mode}: entry={before!r} exit={after!r} "
                          f"runtime_device={ordinal!r} c10_device={logical!r} proposals={device_ids}", flush=True)
                    return device_ids
                finally:
                    if handle.value:
                        lib.sm80_dflash2_close(handle)

            reference = None
            modes = ("cold", "runtime0", "runtime1", "null", "foreign0", "foreign1")
            if selected:
                self.assertIn(selected, modes + tls_modes)
            for mode in ((selected,) if selected else modes):
                with self.subTest(mode=mode), ThreadPoolExecutor(max_workers=1) as worker:
                    proposals = worker.submit(run, mode).result()
                    if reference is None:
                        reference = proposals
                    self.assertEqual(proposals, reference, mode)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--archive-order":
        print(json.dumps(archive_order(sys.argv[2])), flush=True)
    else:
        unittest.main(verbosity=2)
