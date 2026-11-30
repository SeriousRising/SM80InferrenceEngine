"""Check the native B=8 proposal path, including graph invalidation on a CUDA host.

Set SM80_TEST_DFLASH2_GRAPH_BRIDGE to the built bridge. The default test device
is CPU. Set SM80_TEST_DFLASH2_GRAPH_DEVICE to a CUDA ordinal for the device gates.
"""

import ctypes as c
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class Span(c.Structure):
    _fields_ = [("slot", c.c_int64), ("pos", c.c_int64), ("value", c.c_int64)]

@contextmanager
def native_log():
    with tempfile.TemporaryFile(mode="w+b") as log:
        stderr = os.dup(2)
        try:
            os.dup2(log.fileno(), 2)
            yield log
        finally:
            os.dup2(stderr, 2)
            os.close(stderr)
            log.seek(0)



@unittest.skipUnless(os.environ.get("SM80_TEST_DFLASH2_GRAPH_BRIDGE"), "requires a DFlash2 bridge")
class DraftGraphTest(unittest.TestCase):
    def setUp(self):
        import torch

        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.device = int(os.environ.get("SM80_TEST_DFLASH2_GRAPH_DEVICE", "-1"))
        if self.device >= 0 and not torch.cuda.is_available():
            self.skipTest("selected CUDA device is unavailable")
        self.lib = c.CDLL(os.environ["SM80_TEST_DFLASH2_GRAPH_BRIDGE"])
        for name, args in {
            "open": [c.c_char_p, c.c_int, c.c_int64, c.POINTER(c.c_void_p)],
            "append": [c.c_void_p, c.POINTER(Span), c.c_int64, c.c_void_p, c.c_int64],
            "draft": [c.c_void_p, c.POINTER(Span), c.c_int64, c.POINTER(c.c_int32)],
            "fork": [c.c_void_p, c.c_int64, c.c_int64],
            "reset": [c.c_void_p, c.c_int64],
        }.items():
            fn = getattr(self.lib, "sm80_dflash2_" + name)
            fn.argtypes, fn.restype = args, c.c_char_p
        self.lib.sm80_dflash2_close.argtypes = [c.c_void_p]
        self.lib.sm80_dflash2_close.restype = None
        self.rows = {}
        self.handle = c.c_void_p()
        self.model_cleanup = ExitStack()
        self.addCleanup(self.model_cleanup.close)

    def open(self, mode=0, slots=9, graph_error="", graph_flag="padded"):
        import torch

        self.model_cleanup.close()
        self.rows.clear()

        class Fixture(torch.nn.Module):
            __constants__ = ["mode"]
            graph_error: str

            def __init__(self, mode: int, graph_error: str):
                super().__init__()
                self.mode = mode
                self.graph_error = graph_error

            @torch.jit.export
            def project(self, rows: torch.Tensor, pos: torch.Tensor):
                values = rows[:, 0].view(1, -1, 1, 1).expand(5, -1, 8, 128)
                if self.mode == 4 and rows.size(0) == 11:
                    scratch = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=rows.device)
                    values = values + scratch[:1].zero_()
                return values, values

            def forward(self, anchors: torch.Tensor, positions: torch.Tensor,
                        keys: torch.Tensor, values: torch.Tensor, valid: torch.Tensor):
                count = valid.long().sum(1)
                last = values[4, :, :, 7, 127].gather(1, count[:, None] - 1).squeeze(1)
                start = keys[0, :, 0, 0, 0]
                # Sum even the padding, to detect stale tail rows after reset or reorder.
                total = values[0, :, :, 0, 0].float().sum(1)
                ids = anchors + count + start.long() + last.long() + total.long()
                if self.mode == 1:
                    # A host scalar read works eagerly but is illegal inside device capture.
                    ids = ids + int(anchors[0].item())
                if self.mode == 2 and keys.size(2) == 128:
                    raise RuntimeError("bad proposal numerics in fixture")
                if self.graph_error != "" and keys.size(2) == 128:
                    raise RuntimeError(self.graph_error)
                if self.mode == 3 and keys.size(2) == 128:
                    scratch = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=anchors.device)
                    ids = ids + scratch[:8].zero_().long()
                return ids[:, None] + positions[:, 1:]

        archive = Path(self.work.name, "model.pt")
        torch.jit.script(Fixture(mode, graph_error)).save(str(archive))
        with patch.dict(os.environ, SM80_DFLASH2_CUDA_GRAPHS=graph_flag):
            result = self.lib.sm80_dflash2_open(os.fsencode(archive), self.device, slots, c.byref(self.handle))
        self.assertIsNone(result)
        self.model_cleanup.callback(self.lib.sm80_dflash2_close, self.handle)

    def append(self, slot, count):
        self.append_batch([(slot, count)])

    def append_batch(self, lanes, *, error=None):
        import torch

        spans, additions = [], []
        for slot, count in lanes:
            start = len(self.rows.get(slot, ()))
            spans.append(Span(slot, start, count))
            additions.append([1 + (3 * slot + i) % 17 for i in range(start, start + count)])
        values = [v for rows in additions for v in rows]
        features = torch.zeros((len(values), 12800), dtype=torch.bfloat16)
        features[:, 0] = torch.tensor(values)
        result = self.lib.sm80_dflash2_append(self.handle, (Span * len(spans))(*spans), len(spans),
                                              features.data_ptr(), len(values))
        if error is not None:
            self.assertIn(error, result.decode() if result else "")
            return
        self.assertIsNone(result)
        for span, new in zip(spans, additions, strict=True):
            self.rows.setdefault(span.slot, []).extend(new)

    def draft(self, lanes, seed, *, host_scalar=False, error=None):
        anchors = [seed + 3 * slot for slot in lanes]
        req = (Span * len(lanes))(*(Span(slot, len(self.rows[slot]), tok)
                                    for slot, tok in zip(lanes, anchors, strict=True)))
        out = (c.c_int32 * (7 * len(lanes)))()
        result = self.lib.sm80_dflash2_draft(self.handle, req, len(lanes), out)
        if error is not None:
            self.assertIn(error, result.decode() if result else "")
            return
        self.assertIsNone(result)
        expected = []
        for slot, tok in zip(lanes, anchors, strict=True):
            history = self.rows[slot]
            ring = history[-2048:]
            base = tok + len(ring) + ring[0] + ring[-1] + sum(ring) + len(history)
            if host_scalar:
                base += anchors[0]
            expected.extend(base + j for j in range(1, 8))
        self.assertEqual(list(out), expected)

    def test_lane_reorder_reset_fork_bucket_and_wrap(self):
        self.open()
        with native_log() as log:
            self.exercise_slots()
            log.seek(0)
            lines = log.read().decode().splitlines()
        captured = [line for line in lines if line.startswith("DFlash2 graph replay ")]
        expected = [] if self.device < 0 else [f"DFlash2 graph replay b=8 ctx={n}" for n in (128, 384, 896)]
        self.assertEqual(captured, expected, lines)

    def exercise_slots(self):
        lanes = list(range(8))
        for i in lanes:
            self.append(i, 4 + 3 * i)
        self.draft(lanes, 7)
        self.draft(lanes[::-1], 29)
        self.assertIsNone(self.lib.sm80_dflash2_fork(self.handle, 1, 8))
        self.rows[8] = self.rows[1].copy()
        self.assertIsNone(self.lib.sm80_dflash2_reset(self.handle, 7))
        del self.rows[7]
        self.append(7, 1)
        self.draft([8, 7, 3, 4, 0, 1, 2, 6], 15)
        self.append(5, 144)
        self.draft(lanes, 10)
        self.append(6, 400)
        self.draft(lanes, 13)
        self.draft([0, 1, 2, 3, 4, 5, 7, 8], 17)
        self.draft([8, 7], 5)
        self.append(2, 2053)
        self.draft(lanes, 23)
        self.append(2, 7)
        self.draft(lanes[::-1], 41)

    def test_capture_incompatible_forward_finishes_eagerly(self):
        self.open(mode=1)
        for i in range(8):
            self.append(i, i + 1)
        with native_log() as log:
            for seed in (11, 19):
                self.draft(list(range(8)), seed, host_scalar=True)
            log.seek(0)
            text = log.read().decode()
        self.assertEqual(text.count("DFlash2 graphs disabled"), int(self.device >= 0), text)

    def test_graph_shape_numerical_error_reaches_caller(self):
        if self.device < 0:
            self.skipTest("requires CUDA graph setup")
        self.open(mode=2)
        for i in range(8):
            self.append(i, i + 1)
        self.draft(list(range(8)), 2, error="bad proposal numerics in fixture")
        self.draft([0], 2)

    def test_numeric_one_uses_exact_width_eager(self):
        self.open(mode=2, graph_flag="1")  # This fixture raises at padded width 128.
        for i in range(8):
            self.append(i, i + 1)
        with native_log() as log:
            self.draft(list(range(8)), 13)
            log.seek(0)
            self.assertNotIn("DFlash2 graph", log.read().decode())

    def test_wrapped_backend_errors_in_graph_setup(self):
        if self.device < 0:
            self.skipTest("requires CUDA graph setup")
        for diagnostic, recover in (
            ("DFlash2 gconv2 cuLibraryLoadData failed (2): out of memory", True),
            ("DFlash2 gconv2 cuLaunchKernel failed (901): operation failed during capture", True),
            ("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`", True),
            ("DFlash2 gconv2 cuLaunchKernel failed (700): an illegal memory access was encountered", False),
            ("CUDA error: CUBLAS_STATUS_EXECUTION_FAILED when calling `cublasGemmEx(...)`", False),
            ("model rejected fixture mentioning CUDA out of memory.", False),
        ):
            with self.subTest(diagnostic=diagnostic):
                self.open(graph_error=diagnostic)
                for i in range(8):
                    self.append(i, i + 1)
                with native_log() as log:
                    self.draft(list(range(8)), 13, error=None if recover else diagnostic)
                    log.seek(0)
                    self.assertEqual(log.read().decode().count("DFlash2 graphs disabled"), int(recover))

    def test_graph_workspace_oom_retries_exact_width(self):
        import torch

        if self.device < 0:
            self.skipTest("requires a CUDA process allocation limit")
        self.open(mode=3)
        for i in range(8):
            self.append(i, i + 1)
        # Limit only this test process. The padded warmup requests 256 MiB of
        # scratch, while the real width (8) needs no scratch.
        old = torch.cuda.get_per_process_memory_fraction(self.device)
        self.addCleanup(torch.cuda.set_per_process_memory_fraction, old, self.device)
        torch.cuda.empty_cache()
        total = torch.cuda.get_device_properties(self.device).total_memory
        budget = torch.cuda.memory_reserved(self.device) + 80 * 1024 * 1024
        torch.cuda.set_per_process_memory_fraction(min(old, budget / total), self.device)
        with native_log() as log:
            for seed in (11, 19):
                self.draft(list(range(8)), seed)
            log.seek(0)
            text = log.read().decode()
        self.assertEqual(text.count("DFlash2 graphs disabled"), 1, text)

    def capture_graph(self, *, width=896, mode=0, slots=9):
        import torch

        if self.device < 0:
            self.skipTest("requires a CUDA graph and a process allocation limit")
        # Native allocation can precede Python's lazy CUDA initialization. Until
        # initialized, memory_allocated() reports zero even with live native rings.
        torch.cuda.init()
        self.open(mode, slots)
        for i in range(8):
            self.append(i, width if i == 0 else i + 1)
        ring_bytes = torch.cuda.memory_allocated(self.device)
        with native_log() as log:
            self.draft(list(range(8)), 7)
            log.seek(0)
            self.assertIn(f"DFlash2 graph replay b=8 ctx={width}", log.read().decode())
        return ring_bytes

    @contextmanager
    def limit_after_capture(self, operation, *, expected_ooms=1):
        import torch

        torch.cuda.empty_cache()
        old = torch.cuda.get_per_process_memory_fraction(self.device)
        total = torch.cuda.get_device_properties(self.device).total_memory
        # A new ring needs two 20 MiB tensors. One can fit before eviction.
        budget = torch.cuda.memory_reserved(self.device) + 24 * 1024 * 1024
        before = torch.cuda.memory_stats(self.device)["num_ooms"]
        caller = torch.cuda.current_device()
        with native_log() as log:
            torch.cuda.set_per_process_memory_fraction(min(old, budget / total), self.device)
            try:
                yield
            finally:
                torch.cuda.set_per_process_memory_fraction(old, self.device)
            log.seek(0)
            text = log.read().decode()
        self.assertEqual(torch.cuda.current_device(), caller)
        self.assertEqual(torch.cuda.memory_stats(self.device)["num_ooms"] - before, expected_ooms, text)
        self.assertEqual(text.count(f"DFlash2 graphs disabled after {operation} allocation OOM"), 1, text)

    def test_cached_graph_yields_to_b7_width897_eager_draft(self):
        import torch

        ring_bytes = self.capture_graph(width=128)
        with native_log() as log:
            for width in (384, 896):
                self.append(0, width - len(self.rows[0]))
                self.draft(list(range(8)), 17)
            log.seek(0)
            self.assertEqual(log.read().decode().count("DFlash2 graph replay b=8"), 2)
        self.append(0, 1)
        with self.limit_after_capture("eager draft"):
            self.draft(list(range(7)), 19)
            self.draft(list(reversed(range(7))), 23)
        self.assertLessEqual(torch.cuda.memory_allocated(self.device), ring_bytes + 1024 * 1024)

    def test_cached_graph_yields_to_project_workspace(self):
        self.capture_graph(mode=4)
        with self.limit_after_capture("project"):
            self.append(0, 11)
        self.draft([0], 11)

    def test_cached_graph_yields_to_new_ring_before_writing_any_lane(self):
        self.capture_graph()
        with self.limit_after_capture("append ring"):
            self.append_batch([(0, 1), (8, 2)])
        self.draft([0, 8], 11)

    def test_cached_graph_yields_to_fork_clone(self):
        self.capture_graph()
        with self.limit_after_capture("fork"):
            self.assertIsNone(self.lib.sm80_dflash2_fork(self.handle, 0, 8))
        self.rows[8] = self.rows[0].copy()
        self.append(8, 1)
        self.draft([0, 8], 11)

    def test_failed_ring_retry_preserves_batch_and_frees_prepared_rings(self):
        import torch

        ring_bytes = self.capture_graph(width=128, slots=12)
        batch = [(0, 1)] + [(i, 1) for i in range(8, 12)]
        with self.limit_after_capture("append ring", expected_ooms=2):
            self.append_batch(batch, error="out of memory")
        self.assertLessEqual(torch.cuda.memory_allocated(self.device), ring_bytes + 1024 * 1024)
        self.draft([0], 11)
        self.append_batch(batch)
        self.draft([0, 8, 9, 10, 11], 17)

    @unittest.skipUnless(os.environ.get("SM80_TEST_DFLASH2_GRAPH_MODEL") and
                         os.environ.get("SM80_TEST_DFLASH2_GRAPH_ROWS"), "requires real archive and captured rows")
    def test_real_archive_native_eager_and_graph_proposals(self):
        import torch

        archive = os.environ["SM80_TEST_DFLASH2_GRAPH_MODEL"]
        capture = torch.load(os.environ["SM80_TEST_DFLASH2_GRAPH_ROWS"], map_location="cpu", weights_only=True)
        features, ids = capture["features"].contiguous(), capture["ids"].tolist()
        offsets = (8, 16, 26, 27, 32, 42, 52, 62)
        results = []
        for graph in ("0", "padded"):
            ctx = c.c_void_p()
            with patch.dict(os.environ, SM80_DFLASH2_CUDA_GRAPHS=graph):
                self.assertIsNone(self.lib.sm80_dflash2_open(os.fsencode(archive), self.device, 8, c.byref(ctx)))
            try:
                positions = [0] * 8
                outputs = []
                with native_log() as log:
                    for step, shift in enumerate((0, 4, 72, 330)):
                        spans, rows = [], []
                        for slot, start in enumerate(positions):
                            end = shift + offsets[slot]
                            spans.append(Span(slot, start, end - start))
                            rows.append(features[torch.arange(start, end) % len(features)])
                            positions[slot] = end
                        packed = torch.cat(rows)
                        self.assertIsNone(self.lib.sm80_dflash2_append(
                            ctx, (Span * 8)(*spans), 8, packed.data_ptr(), len(packed)))
                        lanes = range(8) if step % 2 == 0 else reversed(range(8))
                        requests = (Span * 8)(*(Span(lane, positions[lane], ids[positions[lane] % len(ids)])
                                                for lane in lanes))
                        out = (c.c_int32 * 56)()
                        self.assertIsNone(self.lib.sm80_dflash2_draft(ctx, requests, 8, out))
                        outputs.append(list(out))
                    log.seek(0)
                    evidence = log.read().decode()
                count = 3 if self.device >= 0 and graph == "padded" else 0
                self.assertEqual(evidence.count("DFlash2 graph replay b=8"), count, evidence)
                self.assertNotIn("graphs disabled", evidence)
                results.append(outputs)
            finally:
                self.lib.sm80_dflash2_close(ctx)
        self.assertNotEqual(results[0][0], results[0][1])
        self.assertEqual(*results)
