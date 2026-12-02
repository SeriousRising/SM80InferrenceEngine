"""Shape, indexing and numerical qualification contracts for the raw HY4 kernels."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from kernels.hy4_mla_cuda.pack import ABI, check_attention_shape

try:
    import numpy as np
except ImportError:
    np = None


class Dispatch(unittest.TestCase):
    def test_swa_and_dsa_have_different_capacity_and_visibility_requirements(self):
        check_attention_shape(64, 1_000_000, 1024, 512, 512, 0)
        check_attention_shape(32, 2000, 48, 2048, 0, 0)
        check_attention_shape(32, 2000, 49, 2049, 0, 512)
        for shape in [(64, 0, 3, 511, 512, 0), (32, 2000, 49, 2049, 0, 0),
                      (32, 2000, 49, 2048, 0, 512), (64, 4, 2, 512, 512, 512),
                      (32, 0, 3, 3, 0, 513), (16, 0, 1, 1, 0, 1)]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                check_attention_shape(*shape)

    def test_default_prints_abi_without_loading_cuda(self):
        cli = Path(__file__).resolve().parents[1] / "tools" / "test_hy4_mla.py"
        data = json.loads(subprocess.check_output([sys.executable, str(cli)], text=True))
        self.assertTrue(data["dry_run"])
        self.assertEqual(data["entries"], sorted(ABI))

    def test_serial_replay_dry_run_needs_no_fixture_or_device(self):
        cli = Path(__file__).resolve().parents[1] / "tools/test_hy4_mla_q1.py"
        out = subprocess.check_output([sys.executable, "-I", str(cli), "--strict-q1",
                                      "--case", "page_boundary", "--fixture", "/missing"], text=True)
        self.assertEqual(json.loads(out)["cases"], ["page_boundary"])
        self.assertTrue(json.loads(out)["dry_run"])

    def test_trained_prefill_replay_defaults_to_dry_run(self):
        cli = Path(__file__).resolve().parents[1] / "tools/test_hy4_mla_dense.py"
        result = json.loads(subprocess.check_output([sys.executable, "-I", str(cli)], text=True))
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["cases"], ["chat_l0_m36", "chat_l1_m36", "cold_l0_m32"])


@unittest.skipUnless(np is not None, "NumPy required for CPU parity fixtures")
class Numerics(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++"), "requires C++ for the host attention controls")
    def test_fp32_observer_preserves_original_host_outputs_and_sink_column(self):
        from kernels.hy4_mla_cuda.dense_replay import Replay, compare
        from tools._cuda_test_common import f32_to_bf16_bits_np

        rows, heads = 2, 32
        q = np.zeros((rows, heads, 256), "u2")
        selected = np.full((rows, 512), -1, "i4")
        selected[:, 0] = 0
        mask = np.tri(rows, dtype=bool)
        a = dict(q=q, kv=np.zeros((rows, 576), "u2"), w=np.zeros((heads, 448, 512), "u2"),
                 sinks=np.zeros(heads, "f4"), gate=q, expected=q, selected=selected,
                 pinned_mask=np.packbits(mask, axis=1, bitorder="little"))
        mass = np.zeros((rows, heads, rows+1), "f4")
        for r in range(rows):
            p = np.float32(1) / np.float32(r+2)
            mass[r, :, :r+1] = p
            mass[r, :, -1] = p
        scaled = np.zeros((rows, heads, rows), "u2")
        truth = dict(expansion=np.zeros((rows, heads, 448), "u2"), scaled=scaled,
                     probability=f32_to_bf16_bits_np(mass[..., :-1]), ungated=q,
                     sigmoid=np.full_like(q, 0x3f00))
        diag = dict(scaled=scaled, masked=np.where(mask[:, None, :], scaled, np.uint16(0xff80)),
                    softmax_with_sink=mass)
        direct = dict(**truth, gated=q, softmax_with_sink=mass,
                      expansion_offsets=np.zeros(rows+1, "i4"), expansion_indices=np.empty(0, "i4"),
                      expansion_words=np.empty(0, "u2"))
        with tempfile.TemporaryDirectory() as tmp:
            result = compare(Replay(tmp), a, truth, diag, direct)
        for mode in ("scalar", "w8", "reuse", "strict_q1"):
            with self.subTest(mode=mode):
                self.assertTrue(result[mode]["bit_exact"])
                observed = result[mode]["stages"]["fp32_probability_with_sink"]
                self.assertEqual((observed["elements"], observed["bit_mismatches"]), (mass.size, 0))

    def test_in_place_host_kernel_cannot_mutate_the_frozen_upload_source(self):
        import ctypes
        from tools.test_hy4_mla_fidelity import Host

        host = object.__new__(Host)
        host.np, host.arrays = np, []
        source = np.array([0x3f80, 0x4000], dtype=np.uint16)
        address = host.write(source, "u2")
        ctypes.c_uint16.from_address(address).value = 0
        np.testing.assert_array_equal(host.read(address, (2,), "u2"), [0, 0x4000])
        np.testing.assert_array_equal(source, [0x3f80, 0x4000])

    def test_independent_q1_sparse_slots_and_exactness_at_the_cutoff(self):
        from tools.test_hy4_mla_q1 import bits_result, token_slots

        for pos, first in [(2047, 0), (2048, 1), (2055, 2)]:
            groups = np.arange(first, first + 512, dtype=np.int32)
            slots = token_slots(pos, groups)
            np.testing.assert_array_equal(slots, np.arange(4 * first, pos + 1))
        with self.assertRaises(ValueError):
            token_slots(2055, np.arange(512, dtype=np.int32))  # Missing the query's own group.
        groups = np.arange(2, 514, dtype=np.int32)
        groups[1] = groups[0]
        with self.assertRaises(ValueError):
            token_slots(2055, groups)
        np.testing.assert_array_equal(token_slots(515, None), np.arange(4, 516))

        changed = bits_result(np.array([0x3f81, 0x8000], "u2"), np.array([0x3f80, 0], "u2"))
        self.assertEqual((changed["bit_mismatches"], changed["max_ordered_ulp"], changed["over_1ulp"]),
                         (2, 1, 0))
        self.assertFalse(changed["exact"])

    @unittest.skipUnless(shutil.which("c++"), "requires a C++ compiler for ordered host replay")
    def test_ordered_phase_and_single_vs_batched_kv_expansion(self):
        from tools.test_hy4_mla_fidelity import Host
        from tools.test_hy4_mla_reference import bf16

        with tempfile.TemporaryDirectory() as tmp:
            dev = Host(tmp)
            pos = np.array([[0,0,0],[1_048_575,1_048_574,1_048_573]], dtype="i4")
            inv = np.power(1.e7, -np.arange(32)/32).astype("f4")
            c, s = dev.empty((2,32),"f4"), dev.empty((2,32),"f4")
            dev.run("hy4_fidelity_frequencies",(2,1),dev.write(pos,"i4"),dev.write(inv,"f4"),c,s,0,1)
            axes = np.array([j%3 if j<30 else 0 for j in range(32)])
            angles = (pos[:,axes].astype("f4") * inv).astype("f8")
            np.testing.assert_array_equal(dev.read(c,(2,32),"f4"),np.cos(angles).astype("f4"))
            np.testing.assert_array_equal(dev.read(s,(2,32),"f4"),np.sin(angles).astype("f4"))

            rng = np.random.default_rng(801)
            weight = bf16(rng.standard_normal((448,512),dtype="f4"))
            key = bf16(rng.standard_normal(576,dtype="f4"))
            # Near cancellation distinguishes the ordered accumulation at BF16 output precision.
            weight[0] = 0
            weight[0,:4] = [2**24,1,-2**24,1]
            key[:4] = 1
            prod = weight * key[:512]
            src, w = dev.write(key,"bf16"), dev.write(weight,"bf16")
            for shape in (1,3):
                if shape == 1:
                    lanes = np.zeros((448,16),"f4")
                    for j in range(0,512,32):
                        lanes += prod[:,j+1:j+32:2]
                        lanes += prod[:,j:j+32:2]
                    lanes = lanes[:,:8]+lanes[:,8:]
                    lanes = lanes[:,:4]+lanes[:,4:]
                    expected = (lanes[:,0]+lanes[:,1])+(lanes[:,2]+lanes[:,3])
                else:
                    expected = np.zeros(448,dtype="f4")
                    for j in range(0,512,2):
                        expected += prod[:,j+1]
                        expected += prod[:,j]
                out = dev.empty((448,),"u2")
                dev.run("hy4_fidelity_expand_kv",(1,1),src,w,out,shape)
                self.assertEqual(expected[0], 1 if shape == 1 else 0)
                np.testing.assert_array_equal(dev.read(out,(448,),"bf16"),bf16(expected))

    def test_standalone_cpu_runner_needs_only_the_portable_source_files(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            for name in ("kernels/__init__.py", "kernels/hy4_mla_cuda/pack.py", "tools/_cuda_test_common.py",
                         "tools/test_hy4_mla.py", "tools/test_hy4_mla_reference.py", "tools/test_hy4_mla_device.py"):
                target = bundle / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / name, target)
            receipt = bundle / "result.json"
            run = subprocess.run([sys.executable, "-I", str(bundle / "tools/test_hy4_mla.py"),
                                  "--cpu", "--json", str(receipt)], cwd=bundle,
                                 env={**os.environ, "OPENBLAS_NUM_THREADS": "2"}, capture_output=True, text=True)
            self.assertTrue(receipt.is_file(), run.stderr)
            result = json.loads(receipt.read_text())
            self.assertEqual(run.returncode, 0 if result["passed"] else 1)
            self.assertFalse(result["device_executed"])
            self.assertIn("swa64/numpy_eager_vs_numpy_absorbed", result["checks"])

    def test_all_driver_fixture_paths_reach_launch_with_manifest_argument_counts(self):
        # Catch host exceptions independently of device availability. This mock checks the
        # fixture wiring only. Numerical checks against native code require --execute.
        from contextlib import nullcontext
        from tools.test_hy4_mla_device import boundary, device_chunks, paged
        from tools.test_hy4_mla_reference import fixture, oracle

        class TraceDevice:
            calls = set()
            def scope(self):
                return nullcontext()
            def empty(self, *args, **kwargs):
                return 4096
            write = empty
            def read(self, ptr, shape, dtype):
                return np.zeros(shape, dtype="f4" if dtype == "bf16" else dtype)
            def copy(self, *args):
                pass
            def run(inner, name, grid, *args):
                self.assertEqual(len(args), len(ABI[name][2].split()), name)
                self.assertTrue(all(v > 0 for v in grid))
                inner.calls.add(name)

        class Shapes:
            def check(inner, name, actual, expected, *args, **kwargs):
                self.assertEqual(np.shape(actual), np.shape(expected), name)
            drift = check

        dev = TraceDevice()
        for h in (32,64):
            x = fixture(h)
            ref = oracle(x)
            ref["pinned_stages"] = ref.copy()
            ref["pinned_eager"] = ref["eager"]
            device_chunks(dev, x, ref, Shapes())
            boundary(dev, Shapes(), h == 64)
            paged(dev, Shapes(), x)
        self.assertEqual(dev.calls, set(ABI))

    def test_portable_reference_stages_verify_dtype_shape_and_content(self):
        from types import SimpleNamespace
        from tools.test_hy4_mla_reference import capture_references, reference_schema, restore_references

        x = SimpleNamespace(thw=np.zeros((4,3), dtype="i4"), heads=1, index={})
        for source in ("reference", "pinned"):
            fields = reference_schema(x, source)
            expected = {name: np.full(shape, .75, dtype="f4") for name, (_, shape) in fields.items()}
            saved = capture_references(x, expected, "tiny", source)
            restored = restore_references(saved, x, "tiny", source)
            for name in expected:
                np.testing.assert_array_equal(restored[name], expected[name])
            name = f"tiny.{source}.q"
            expected_bits = saved[name].copy()
            saved[name][0,0,0] ^= np.uint16(1)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                restore_references(saved, x, "tiny", source)
            saved[name] = expected_bits.view("i2")
            with self.assertRaisesRegex(ValueError, "invalid captured reference stage"):
                restore_references(saved, x, "tiny", source)
            saved[name] = expected_bits.ravel()
            with self.assertRaisesRegex(ValueError, "invalid captured reference stage"):
                restore_references(saved, x, "tiny", source)

    def test_index_pool_fp32_gain_changes_the_rounded_output(self):
        from tools.test_hy4_mla_reference import bf16, pool_keys

        token = np.tile(np.array([1.,1.5], dtype="f4"), (4,64))
        value = np.eye(128, dtype="f4")
        gate = np.zeros_like(value)
        ape = np.zeros_like(token)
        cos = np.ones((4,32), dtype="f4")
        sin = np.zeros_like(cos)
        gain = np.full(128, 1.0038, dtype="f4")
        native = pool_keys(token, value, gate, ape, gain, cos, sin)
        hf_cast = pool_keys(token, value, gate, ape, bf16(gain), cos, sin)
        np.testing.assert_array_equal(native[0,::2], .7890625)
        np.testing.assert_array_equal(hf_cast[0,::2], .78515625)
        self.assertEqual(np.count_nonzero(native != hf_cast), 64)

    def test_2048_boundary_reserves_own_group_and_excludes_future_slots(self):
        from tools.test_hy4_mla_reference import select_groups, visibility

        pos = np.arange(2047, 2053)
        score = np.broadcast_to(np.arange(513, dtype="f4"), (len(pos), 513))
        groups = select_groups(score, pos, 512)
        mask = visibility(pos, 2053, groups=groups)
        self.assertEqual(np.flatnonzero(mask[0]).tolist(), list(range(2048)))
        for q, p in enumerate(pos[1:], 1):
            start = 4 * (p // 4 - 511)
            self.assertEqual(np.flatnonzero(mask[q]).tolist(), list(range(start, p+1)))
        # The pinned code rotates a group key at its first position. The current
        # group is always visible, even when it has no pooled key yet.
        self.assertEqual(groups[-1, -1], 513)
        self.assertFalse(mask[-1, 0])

    def test_score_relu_precedes_signed_head_weight_and_causal_filter(self):
        from tools.test_hy4_mla_reference import index_scores

        q = np.zeros((1,16,128), dtype="f4")
        k = np.zeros((2,128), dtype="f4")
        w = np.zeros((1,16), dtype="f4")
        q[0,:2,0], k[:,0], w[0,:2] = [2,-7], 1, [-3,-11]
        result = index_scores(q, w, k, np.array([4]))
        self.assertAlmostEqual(float(result[0,0]), -6 / np.sqrt(16*128), places=6)
        self.assertTrue(np.isneginf(result[0,1]))

    def test_stable_ties_keep_lowest_closed_groups_before_own_group(self):
        from tools.test_hy4_mla_reference import select_groups

        pos = np.array([17,18,19,20])
        scores = np.full((4,6), -2.0, dtype="f4")
        scores[:,2], scores[:,5] = -1, 100
        np.testing.assert_array_equal(select_groups(scores, pos, 3),
                                      [[0,2,4], [0,2,4], [0,2,4], [0,2,5]])

    def test_sink_mass_has_zero_value_and_obeys_window(self):
        from tools.test_hy4_mla_reference import probabilities, visibility

        mask = visibility(np.array([512,513]), 514, 512)
        self.assertEqual(np.flatnonzero(mask[0]).tolist(), list(range(1,513)))
        self.assertEqual(np.flatnonzero(mask[1]).tolist(), list(range(2,514)))
        scores = np.zeros((2,2,514), dtype="f4")
        sink = np.log(np.array([512, 256], dtype="f4"))
        got = probabilities(scores, mask, sink).sum(-1)
        np.testing.assert_allclose(got, [[.5,.5], [2/3,2/3]], atol=3e-7)

    def test_one_ulp_gate_covers_sign_changes_and_is_distinct_from_tolerance(self):
        from tools._cuda_test_common import bf16_bits_to_f32_np
        from tools.test_hy4_mla import Report

        expected = bf16_bits_to_f32_np([1, 0, 0x3f80])
        actual = bf16_bits_to_f32_np([0x8001, 0x8000, 0x3f81])
        report = Report()
        report.check("rounded", actual, expected, .01, 0., bf16=True)
        report.drift("algebra", expected, expected)
        status = report.finish()
        self.assertTrue(status["functional_passed"])
        self.assertFalse(status["matched_path_1ulp_passed"])
        self.assertTrue(status["absorbed_vs_eager_1ulp_passed"])
        self.assertFalse(status["passed"])
        row = report.rows["/rounded"]
        self.assertEqual((row["max_bf16_ulp"], row["exceeding_1ulp"], row["bit_mismatches"]), (2,1,3))

    def test_two_text_heads_use_distinct_rope_phases_and_interleaved_pairs(self):
        from tools.test_hy4_mla_reference import frequencies, rotate

        pos = np.array([[3,5,7]], dtype="i4")
        for theta in (10_000, 10_000_000):
            inv = 1 / np.power(np.float32(theta), np.arange(32, dtype="f4") / 32)
            c, s = frequencies(pos, inv)
            for i in (0,1,2,28,29,30,31):
                angle = pos[0, i % 3 if i < 30 else 0] * inv[i]
                self.assertAlmostEqual(c[0,i], np.cos(angle), places=6)
            x = np.ones((1,128), dtype="f4")
            x[:,64::2], x[:,65::2] = 2, 3
            result = rotate(x, np.zeros_like(c), np.ones_like(s))
            np.testing.assert_array_equal(result[:,:64], 1)
            np.testing.assert_array_equal(result[:,64::2], -3)
            np.testing.assert_array_equal(result[:,65::2], 2)


if __name__ == "__main__":
    unittest.main()
