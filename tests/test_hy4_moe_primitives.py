import hashlib
import json
import os
import runpy
import shutil
import subprocess
import tempfile
import sys
import unittest
from pathlib import Path

import numpy as np

from tools._cuda_test_common import f32_to_bf16_rn_np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "kernels/hy4_moe_cuda"

# Exercise the exact C++ oracle linked into the native binary on a host without CUDA.
PROBE = r"""
#include "reference.hpp"
#include <cstdio>
int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "ordered") == 0) {
    for (uint32_t word = 0; word < 65536; ++word) {
      if ((word & 0x7f80) == 0x7f80) continue;
      uint32_t bits = word << 16;
      float value;
      std::memcpy(&value, &bits, sizeof value);
      uint16_t key = oracle::ordered_bf16(value);
      std::fwrite(&key, sizeof(key), 1, stdout);
    }
    return 0;
  }
  if (argc > 1) {
    for (int c=0; c<16; ++c) for (int s=0; s<127; ++s) {
      float w = oracle::e2m1(c) * oracle::e4m3(s);
      std::fwrite(&w, sizeof(w), 1, stdout);
    }
    return 0;
  }
  auto r = oracle::row(0);
  auto write = [](const auto& a) {std::fwrite(a.data(), sizeof(a[0]), a.size(), stdout);};
  write(r.routes.ids); write(r.routes.weights); write(r.pre);
  write(r.gate); write(r.up); write(r.act); write(r.down);
  write(r.reduced); write(r.joined); write(r.output);
}
"""


def mix(x):
    x = np.asarray(x, dtype=np.uint32)
    x = (x ^ (x >> np.uint32(16))) * np.uint32(0x7FEB352D)
    x = (x ^ (x >> np.uint32(15))) * np.uint32(0x846CA68B)
    return x ^ (x >> np.uint32(16))


def e4m3_table():
    # Decode the layout directly, including subnormals and the top finite binade.
    return np.array([fraction / 512 if expo == 0 else (1 + fraction / 8) * 2 ** (expo - 7)
                     for expo in range(16) for fraction in range(8)][:127], dtype=np.float32)


FP4 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
R = f32_to_bf16_rn_np


def matrix(projection, expert):
    # Recreate checkpoint bytes, then unpack nibbles independently of the C++ oracle.
    k = np.arange(1536, dtype=np.uint32)
    sig = mix((projection * 512 + expert) * 8 + np.arange(8, dtype=np.uint32))[:, None]
    codes = (mix(sig + k) >> 28).astype(np.uint8)
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    values = np.empty(codes.shape)
    values[:, ::2] = FP4[packed & 15]
    values[:, 1::2] = FP4[packed >> 4]
    groups = 0x20 + (mix((sig ^ 0x5CE2) + k[:96]) >> 27)
    scales = np.repeat(e4m3_table()[groups], 16, axis=1)
    global_scale = (0.125, 0.03125, 0.015625)[projection] * (1 if expert & 1 else 0.5)
    return values * scales * global_scale


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def swiglu(g, u, capped):
    if capped:
        g, u = np.minimum(g, 10), np.clip(u, -10, 10)
    return R(R(g * sigmoid(g)) * u)


def check_pinned_upstream(hf, probe):
    """Run one full-width row through the pinned eager code, materializing its 16 selected experts."""
    import torch
    if hashlib.sha256(Path(hf.__file__).read_bytes()).hexdigest() != (
        "13b630dd4f268c306a50e9a65c8c80229891428e1e918cc0bfa3d67f7b3f9722"
    ):
        raise ValueError("modeling source differs from the pinned Hy4 upstream fixture")
    torch.set_num_threads(2)
    data = subprocess.check_output([probe])
    expected_ids = np.frombuffer(data[:64], dtype=np.int32)
    expected_weights = np.frombuffer(data[64:128], dtype=np.float32)
    expected_final = np.frombuffer(data[-3072*4:], dtype=np.float32)
    cfg = hf.HYV4FlashTextConfig(rms_norm_eps=1e-5)
    cfg._experts_implementation = "eager"
    # Defer allocation of the 512 full expert matrices. The router below still sees all 512.
    with torch.device("meta"):
        layer = hf.HYV4FlashMoE(cfg)
    del layer.experts
    layer = layer.to_empty(device="cpu").to(torch.bfloat16)
    cfg.n_routed_experts = 16
    with torch.device("meta"):
        selected = hf.HYV4FlashExperts(cfg)
    selected = selected.to(dtype=torch.bfloat16).to_empty(device="cpu")
    h = torch.arange(3072)
    n = torch.arange(1536)
    e = torch.arange(512)
    layer.gate.e_score_correction_bias = (((e * 73 % 512) - 256) / 8192).float()
    x = torch.from_numpy(((mix(0x79A011 + np.arange(3072)) >> 24).astype(np.float32) - 128) / 32)
    x = x.to(torch.bfloat16).view(1, -1)
    with torch.inference_mode():
        layer.gate.weight.zero_()
        layer.gate.weight[e, e] = 1
        logits, weights, ids = layer.gate(x)
        order = ids.argsort()
        np.testing.assert_array_equal(ids.gather(1, order).numpy()[0], expected_ids)
        np.testing.assert_allclose(weights.gather(1, order).numpy()[0], expected_weights, atol=1e-7, rtol=0)
        torch.testing.assert_close(logits, x[:, :512].float(), atol=0, rtol=0)
        sign = torch.where((n & 4) > 0, -1., 1.)
        for proj, mult, offset, scale in [(layer.pre_expert_proj, 5, 11, 1),
                                           (layer.shared_experts.gate_proj, 7, 28, 4),
                                           (layer.shared_experts.up_proj, 11, 45, 8)]:
            proj.weight.zero_()
            proj.weight[n, (n * mult + offset) % 3072] = (sign * scale).bfloat16()
        out_sign = torch.where((h & 2) > 0, -1., 1.)
        for proj, mult, offset, scale in [(layer.post_expert_proj, 5, 3, .5),
                                           (layer.shared_experts.down_proj, 7, 16, .125)]:
            proj.weight.zero_()
            proj.weight[h, (h * mult + offset) % 1536] = (out_sign * scale).bfloat16()
        layer.combine_output_norm.weight.copy_(torch.where((h & 1) > 0, .875, 1.125))
        classes = (n ^ (n >> 3) ^ (n >> 6) ^ (n >> 9)) % 8
        for j, original in enumerate(expected_ids):
            for p, dest in enumerate((selected.gate_up_proj[j, :1536], selected.gate_up_proj[j, 1536:],
                                      selected.down_proj[j])):
                dest.copy_(torch.from_numpy(matrix(p, int(original))).bfloat16()[classes])

        # Upstream indexes the source expert id. Remap only the physical backing rows.
        class ExpertView(torch.nn.Module):
            def forward(self, inp, picked, w):
                return selected(inp, torch.searchsorted(torch.tensor(expected_ids.copy()), picked), w)

        layer.experts = ExpertView()
        actual = layer(x).float().numpy()[0]
        np.testing.assert_array_equal(actual, expected_final)


@unittest.skipUnless(shutil.which("g++"), "C++17 compiler needed to run the host oracle")
class Hy4MoeOracleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        source = root / "probe.cpp"
        source.write_text(PROBE)
        cls.probe = root / "probe"
        subprocess.run(["g++", "-O2", "-std=c++17", f"-I{SRC}", str(source), "-o", str(cls.probe)],
                       check=True, capture_output=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @unittest.skipUnless(os.environ.get("HY4_UPSTREAM_TEST"), "set HY4_UPSTREAM_TEST with pinned CPU Transformers")
    def test_native_oracle_against_pinned_eager_moe(self):
        # Load Transformers before the repository's own top-level kernels package.
        script = (
            "from transformers.models.hy_v4_flash import modeling_hy_v4_flash as hf; "
            "import sys; sys.path[:0] = sys.argv[1:3]; "
            "from test_hy4_moe_primitives import check_pinned_upstream; "
            "check_pinned_upstream(hf, sys.argv[3])"
        )
        subprocess.run([sys.executable, "-I", "-c", script, str(ROOT), str(ROOT / "tests"), str(self.probe)],
                       check=True, timeout=120)

    def test_codebook_all_finite_nonnegative_scales(self):
        raw = subprocess.check_output([self.probe, "table"])
        actual = np.frombuffer(raw, dtype=np.float32).reshape(16, 127)
        np.testing.assert_array_equal(actual, FP4[:, None] * e4m3_table())
        self.assertEqual(actual[7, 1], 6 / 512)
        self.assertEqual(actual[15, 126], -2688)

    def test_ordered_bf16_distance_includes_subnormals_and_crosses_signed_zero(self):
        keys = np.frombuffer(subprocess.check_output([self.probe, "ordered"]), np.uint16).astype(np.int32)
        nonnegative, nonpositive = np.split(keys, 2)
        self.assertEqual(nonnegative[0], nonpositive[0])
        np.testing.assert_array_equal(np.diff(nonnegative), 1)
        np.testing.assert_array_equal(np.diff(nonpositive), -1)
        self.assertEqual(nonnegative[1] - nonpositive[1], 2)

    def test_complete_row_against_source_order_dense_products(self):
        data = memoryview(subprocess.check_output([self.probe]))

        def take(n, dtype=np.float32):
            nonlocal data
            out = np.frombuffer(data, dtype=dtype, count=n)
            data = data[out.nbytes:]
            return out

        ids, weights, pre = take(16, np.int32), take(16), take(1536)
        gate, up, act, down = [take(16 * 8).reshape(16, 8) for _ in range(4)]
        combined, joined, output = take(8), take(3072), take(3072)
        self.assertEqual(len(data), 0)

        h = np.arange(3072)
        n = np.arange(1536)
        e = np.arange(512)
        x = ((mix(0x79A011 + h) >> 24).astype(np.float32) - 128) / 32
        score = sigmoid(x[:512])
        selected = np.sort(np.argsort(-(score + ((e * 73 % 512) - 256) / 8192), kind="stable")[:16])
        np.testing.assert_array_equal(ids, selected)
        expected_weights = (score[ids] / np.sum(score[ids], dtype=np.float64)).astype(np.float32) * np.float32(3.998)
        np.testing.assert_allclose(weights, expected_weights, atol=4e-8, rtol=1e-7)
        self.assertAlmostEqual(float(weights.sum()), 3.998, places=5)

        sign = np.where(n & 4, -1, 1)
        full_pre = x[(5 * n + 11) % 3072] * sign
        np.testing.assert_array_equal(pre, full_pre)
        shared = swiglu(x[(7 * n + 28) % 3072] * sign * 4,
                        x[(11 * n + 45) % 3072] * sign * 8, False)
        row_classes = (n ^ (n >> 3) ^ (n >> 6) ^ (n >> 9)) % 8
        weighted = np.zeros(8, dtype=np.float32)
        for j, expert in enumerate(ids):
            g, u = (R(np.sum(matrix(p, int(expert)) * full_pre, axis=1)) for p in (0, 1))
            a = swiglu(g, u, True)
            d = R(np.sum(matrix(2, int(expert)) * a[row_classes], axis=1))
            for actual, expected in [(gate[j], g), (up[j], u), (act[j], a), (down[j], d)]:
                np.testing.assert_array_equal(actual, expected)
            weighted = R(weighted + R(d * weights[j]))
        np.testing.assert_array_equal(combined, weighted)
        out_sign = np.where(h & 2, -1, 1)
        post = R(weighted[row_classes[(h * 5 + 3) % 1536]] * out_sign * .5)
        shared_down = R(shared[(h * 7 + 16) % 1536] * out_sign * .125)
        val = R(post + shared_down)
        np.testing.assert_array_equal(joined, val)
        inv = 1 / np.sqrt(np.float32(np.mean(val.astype(np.float64) ** 2)) + np.float32(1e-5))
        expected = R(R(val * inv) * np.where(h & 1, .875, 1.125))
        np.testing.assert_array_equal(output, expected)
        self.assertGreater(np.unique(output).size, 100)


class Hy4MoeHarnessTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("HY4_UPSTREAM_TEST"), "set HY4_UPSTREAM_TEST with pinned CPU PyTorch")
    def test_pinned_cpu_dot_order_across_batch_sizes(self):
        import torch

        capabilities = torch.cpu.get_capabilities()
        if not capabilities.get("avx512_bf16") or capabilities.get("amx_bf16"):
            self.skipTest("the captured eager oracle uses the AVX512-BF16 oneDNN backend")
        canonical = runpy.run_path(str(SRC / "checkpoint_case.py"))["canonical_linear"]
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        rng = np.random.default_rng(1073)
        for k, n in ((1536, 1536), (1536, 3072), (3072, 1536)):
            w = torch.from_numpy(rng.standard_normal((n, k), dtype=np.float32)).bfloat16()
            x = torch.from_numpy(rng.standard_normal((256, k), dtype=np.float32)).bfloat16()
            # Keep the real output dimension for backend dispatch and compare a spread of columns.
            sampled = w[::23].float().numpy()
            for m in (1, 2, 3, 6, 48, 96, 97, 256):
                with self.subTest(k=k, n=n, m=m):
                    sample_rows = min(m, 16)
                    expected = torch.nn.functional.linear(x[:m], w)[:sample_rows, ::23].float().numpy()
                    actual = canonical(x[:sample_rows].float().numpy(), sampled)
                    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        signed_zero_weights = np.full((2, 1536), -0., dtype=np.float32)
        for m in (1, 3):
            zero = canonical(np.ones((m, 1536), dtype=np.float32), signed_zero_weights)
            np.testing.assert_array_equal(zero.view(np.uint32), np.zeros((m, 2), dtype=np.uint32))

    def test_default_is_cpu_only_dry_run(self):
        run = subprocess.run(["python3", str(ROOT / "tools/test_hy4_moe.py")],
                             check=True, capture_output=True, text=True, timeout=10)
        self.assertIn("Dry run", run.stdout)

    @unittest.skipUnless(os.environ.get("NVCC"), "set NVCC for the offline CUDA build")
    def test_sm80_zero_spill_audit_and_native_dry_run(self):
        from tools.test_hy4_moe import ENTRIES, EXECUTABLE, build
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            report = build(out, os.environ["NVCC"])
            self.assertEqual(set(report["production_entries"]), {k for entries in ENTRIES.values() for k in entries})
            for stats in report["production_entries"].values():
                self.assertEqual((stats["stack_frame_bytes"], stats["spill_stores_bytes"], stats["spill_loads_bytes"]),
                                 (0, 0, 0))
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual({e["name"] for e in manifest["kernels"]}, set(report["production_entries"]))
            for entry in manifest["kernels"]:
                self.assertEqual(entry["sha256"], hashlib.sha256((out / entry["cubin"]).read_bytes()).hexdigest())
            run = subprocess.run([out / EXECUTABLE], check=True, capture_output=True, text=True, timeout=10)
            self.assertIn("Dry run", run.stdout)
