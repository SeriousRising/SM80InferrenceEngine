"""Run with CUDA libtorch and SM80_TEST_DFLASH2_NATIVE_FAULTS=1. The driver is simulated."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


@unittest.skipUnless(os.environ.get("SM80_TEST_DFLASH2_NATIVE_FAULTS"), "requires CUDA libtorch development files")
class NativeTapFaults(unittest.TestCase):
    def test_borrowed_reads_and_ring_recovery(self):
        import torch

        class Fixture(torch.nn.Module):
            @torch.jit.export
            def project(self, rows: torch.Tensor, pos: torch.Tensor):
                if int(rows[0, 0]) == 99:
                    raise RuntimeError("fixture projection failure")
                values = rows[:, 0].reshape(1, -1, 1, 1).expand(5, -1, 8, 128)
                return values, values

            def forward(self, anchors: torch.Tensor, pos: torch.Tensor, keys: torch.Tensor,
                        values: torch.Tensor, valid: torch.Tensor):
                size = valid.long().sum(1)
                tail = keys[0, :, :, 0, 0].long().gather(1, (size - 1).unsqueeze(1))
                return tail + pos[:, 1:]

        root = Path(__file__).resolve().parents[1]
        bridge = root / "runtime/dflash2"
        fixtures = root / "runtime/tests/fixtures"
        native = (bridge / "bridge.cpp").read_text()
        # Inject queue markers around real CPU TorchScript and ATen ring writes.
        # Stream selection, cleanup, poisoning and the public ABI run as shipped.
        replacements = {
            '#include "device_taps.h"': '#include "device_taps.h"\nvoid after_test_projection();\n'
                                        'void before_test_ring(int64_t);\nvoid record_test_ring();',
            "m && m->device.is_cuda() &&": "m &&",
            "auto ordinal = m->device.index();": "auto ordinal = c10::DeviceIndex(1);",
            "const auto &kv = projected->elements();": "after_test_projection();\n        const auto &kv = projected->elements();",
            "Slot &cache = slot(s.slot);": "Slot &cache = slot(s.slot);\n                before_test_ring(i);",
            "if (write) ring_rows.copy_(linear_rows);": "if (write) { ring_rows.copy_(linear_rows); record_test_ring(); }",
        }
        for original, changed in replacements.items():
            self.assertEqual(native.count(original), 1, original)
            native = native.replace(original, changed)

        package = Path(torch.__file__).resolve().parent
        site = package.parent
        headers = [bridge, package / "include", package / "include/torch/csrc/api/include",
                   Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "include",
                   site / "nvidia/cu13/include", site / "triton/backends/nvidia/include"]
        compiler = [os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-pthread",
                    f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
                    *(f"-I{path}" for path in headers if path.is_dir())]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "instrumented.cpp").write_text(native)
            torch.jit.script(Fixture()).save(str(out / "fixture.pt"))
            subprocess.run([*compiler, "-fPIC", "-shared", fixtures / "dflash2_fault_driver.cpp",
                            "-Wl,-soname,libcuda.so.1", "-o", "libcuda.so.1"], cwd=out, check=True)
            subprocess.run([*compiler, "-DSM80_DFLASH2_DEVICE_TAPS", f"-I{out}", fixtures / "dflash2_fault_case.cpp",
                            "-L.", "-Wl,--no-as-needed", "-l:libcuda.so.1", f"-L{package / 'lib'}",
                            "-ltorch_cpu", "-lc10_cuda", "-lc10", "-Wl,-rpath,$ORIGIN", "-o", "fault-case"],
                           cwd=out, check=True)
            libs = [out, package / "lib", *(path for path in (site / "nvidia").glob("*/lib"))]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "LD_LIBRARY_PATH": os.pathsep.join(str(path) for path in libs) + os.pathsep +
                                      os.environ.get("LD_LIBRARY_PATH", "")}
            modes = ("ordinary", "project-error", "partial-ring", "sync-error", "release-error", "fence-push",
                     "restore-pop", "same-ordinal-private", "copy-push", "copy-pop", "ring-sync", "partial-copy",
                     "ring-private", "quarantine", "final-get", "ring-displaced-fence", "stream-project")
            per_thread = ("ordinary", "ptds-restore", "ptds-null-restore", "final-get", "ring-displaced-fence", "stream-project")
            for stream, cases in (("0", modes), ("77", (*modes, "foreign-stream", "fence-query")), ("2", per_thread)):
                for mode in cases:
                    with self.subTest(stream=stream, mode=mode):
                        subprocess.run([out / "fault-case", mode, stream], cwd=out, env=env, check=True, timeout=30)
            with self.assertRaises(subprocess.TimeoutExpired) as blocked:
                subprocess.run([out / "fault-case", "ring-permanent", "0"], cwd=out, env=env,
                               capture_output=True, check=True, timeout=2)
            self.assertIn(b"retained ring writes=4", blocked.exception.stderr)
