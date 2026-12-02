"""CPU contracts for the strict-Q1 expansion candidate and CUDA gate wiring."""

import ctypes as C
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from kernels.hy4_q1_expand_cuda.cases import (SCALAR, SYMBOL, adversarial, adversarial_checks,
                                             visible_count, word_check)
from kernels.hy4_q1_expand_cuda.device_gate import measure, projectors
from kernels.hy4_q1_expand_cuda.host import all_passed, compile_host, project

ROOT = Path(__file__).resolve().parents[1]


class Q1ExpansionTest(unittest.TestCase):
    def test_geometry_and_scalar_abi(self):
        self.assertEqual([visible_count(32, n) for n in (2047, 2048, 2049, 2056)], [2047, 2048, 2045, 2048])
        self.assertEqual([visible_count(64, n) for n in (511, 512, 513)], [511, 512, 512])

        class Driver:
            @staticmethod
            def prepare_launch(entry, grid, block, shared, args, stream):
                return entry, grid, block, shared, args, stream

        class Device:
            driver = Driver()
            functions = {SCALAR: "scalar", SYMBOL: "candidate"}

        scalar, candidate = projectors(Device(), 51, 64, 51, 111, 222, 333).values()
        self.assertEqual(scalar, ("scalar", (51, 64, 1), (128, 1, 1), 0, (111, 222, 333, 51), None))
        self.assertEqual(candidate, ("candidate", (4, 64, 7), (128, 1, 1), 0, (111, 222, 333, 51, 51), None))

    @unittest.skipUnless(shutil.which("c++"), "C++ compiler required for host replay")
    def test_exact_projection_on_partial_tile_and_gemv(self):
        with tempfile.TemporaryDirectory() as directory:
            args = [C.c_int, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int]
            scalar = compile_host(ROOT, directory, "kernels/hy4_mla_cuda/fidelity_host.cpp", SCALAR, args)
            tiled = compile_host(ROOT, directory, "kernels/hy4_q1_expand_cuda/project_host.cpp",
                                 SYMBOL+"_host", args)
            for n, h in ((1, 32), (17, 64)):
                with self.subTest(visible=n, heads=h):
                    x, w, columns = adversarial(n, h)
                    original, original_guards = project(scalar, x, w, n)
                    candidate, candidate_guards = project(tiled, x, w, n)
                    checks = (original_guards, candidate_guards, adversarial_checks(candidate, columns),
                              word_check(candidate, original))
                    self.assertTrue(all(map(all_passed, checks)), checks)

    def test_dry_run_and_help_under_isolated_python(self):
        entry = ROOT/"kernels/hy4_q1_expand_cuda/gate.py"
        for args, expected in (([], "Dry run."), (["--help"], "--preflight")):
            with self.subTest(args=args):
                result = subprocess.check_output([sys.executable, "-I", str(entry), *args], text=True)
                self.assertIn(expected, result)

    def test_paired_events_wrap_only_the_work(self):
        actions = []

        class Driver:
            check = staticmethod(lambda _code: None)

        class API:
            cuEventRecord = staticmethod(lambda event, _stream: actions.append(event))
            cuEventSynchronize = staticmethod(lambda _event: actions.append("sync"))

            @staticmethod
            def cuEventElapsedTime(pointer, _begin, _end):
                pointer._obj.value = 1

        class Device:
            driver, lib = Driver(), API()

        variants = {label: (lambda label=label: actions.append(label),) for label in ("scalar", "candidate")}
        report = measure(Device(), ("begin", "end"), variants, 1, 2,
                         restore=lambda: actions.append("restore"))
        self.assertEqual([p["order"] for p in report["pairs"]], [("candidate", "scalar"), ("scalar", "candidate")])
        self.assertEqual(actions[:10], ["restore", "begin", "scalar", "end", "sync",
                                       "restore", "begin", "candidate", "end", "sync"])


if __name__ == "__main__":
    unittest.main()
