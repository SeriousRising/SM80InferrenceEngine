import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from test_qsa_kernels import Buffer, grid, patch_interpreter_bf16_dot, to_bf16


ROOT = Path(__file__).resolve().parents[1]
HAS_TRITON = importlib.util.find_spec("triton") is not None


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
class Full80PackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        # Use the same default output path as a caller invoking the CLI.
        cls.run_builder("--set", "qsa")
        cls.run_builder("--set", "qsa-parallel")
        cls.stock = cls.root / "build/kernels/qsa"
        cls.parallel = cls.root / "build/kernels/qsa-parallel"

    @classmethod
    def run_builder(cls, *args, error=None):
        result = subprocess.run(
            [sys.executable, ROOT / "tools/build_kernels.py", *args],
            cwd=cls.root, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True, text=True, timeout=180,
        )
        if error is None:
            if result.returncode:
                raise AssertionError(result.stdout + result.stderr)
        elif result.returncode != 2 or error not in result.stderr:
            raise AssertionError(f"expected refusal mentioning {error!r}: {result.stdout}{result.stderr}")

    def test_default_qsa_output_and_each_extension(self):
        stock, parallel = (json.loads((p / "manifest.json").read_bytes()) for p in (self.stock, self.parallel))
        self.assertEqual(len(stock["kernels"]), 8)
        self.assertEqual(parallel["kernels"][:8], stock["kernels"])
        self.assertEqual(
            [entry["name"] for entry in parallel["kernels"][8:]],
            ["qsa_select_tiles", "qsa_select_join", "qsa_select_pack"],
        )
        cases = (
            ("score-only", self.stock, ("qsa_index_scores_full80",)),
            ("attention-only", self.parallel, ("qsa_attention_direct_pages",)),
            ("both", self.parallel, ("qsa_index_scores_full80", "qsa_attention_direct_pages")),
        )
        for mode, base, names in cases:
            with self.subTest(mode=mode):
                original_files = {p.name: p.read_bytes() for p in base.iterdir()}
                original = json.loads(original_files["manifest.json"])
                out = self.root / mode
                self.run_builder("--qsa-base", base, "--full80", mode, "--out", out)
                new = json.loads((out / "manifest.json").read_bytes())
                added = new["kernels"][len(original["kernels"]):]
                self.assertEqual(tuple(e["name"] for e in added), names)
                self.assertEqual({**new, "kernels": new["kernels"][:-len(added)]}, original)
                for name, data in original_files.items():
                    self.assertEqual((base / name).read_bytes(), data, name)
                    if name != "manifest.json":
                        self.assertEqual((out / name).read_bytes(), data, name)
                self.assertEqual(
                    {p.name for p in out.iterdir()} - original_files.keys(),
                    {e[k] for e in added for k in ("cubin", "ptx")},
                )
                baseline = {e["name"]: e for e in original["kernels"]}
                abi = {
                    "qsa_index_scores_full80": (
                        "qsa_index_scores", "qsa_prefill_scores4_round2_kernel",
                        "packed-adjacent", "(cdiv(M, 4), cdiv(N, 64), 1)", 20480, {"STOCK_COLUMNS": False},
                    ),
                    "qsa_attention_direct_pages": (
                        "qsa_attention", "qsa_attention_direct_pages_kernel",
                        "qsa_attention_direct_pages", "(M, 2, 1)", 40960, {},
                    ),
                }
                for entry in added:
                    name = entry["name"]
                    control, symbol, stem, grid_expr, shared, extra = abi[name]
                    image = (out / f"{stem}.cubin").read_bytes()
                    self.assertEqual(
                        entry,
                        {
                            **baseline[control], "name": name, "entry_symbol": symbol,
                            "constexprs": {**baseline[control]["constexprs"], **extra},
                            "grid": grid_expr, "shared_memory_bytes": shared,
                            "cubin": f"{stem}.cubin", "ptx": f"{stem}.ptx",
                            "sha256": hashlib.sha256(image).hexdigest(),
                        },
                    )
                    ptx = (out / entry["ptx"]).read_text()
                    self.assertIn(".target sm_80", ptx)
                    self.assertIn(f".entry {symbol}(", ptx)
                    if control == "qsa_attention":
                        self.assertEqual(entry["sha256"],
                            "3228925a01b71137a36d7fca0a999df319d5ed5bc2ac093b0ba03b3d00ee1ac8")

    def test_refuses_invalid_base_and_output(self):
        out = self.root / "refused"
        self.run_builder("--full80", "both", "--out", out, error="--qsa-base")
        self.run_builder("--qsa-base", self.stock, "--full80", "both", error="--out")
        self.run_builder("--qsa-base", self.stock, "--full80", "both", "--out", out, "--set", "qsa",
                         error="--set")
        self.run_builder("--qsa-base", self.stock, "--full80", "both", "--out", self.stock / "nested",
                         error="outside the input pack")
        out.mkdir()
        sentinel = out / "keep"
        sentinel.write_bytes(b"existing output")
        self.run_builder("--qsa-base", self.stock, "--full80", "both", "--out", out, error="File exists")
        self.assertEqual({p.name: p.read_bytes() for p in out.iterdir()}, {"keep": b"existing output"})
        sentinel.unlink()
        out.rmdir()
        for change, error in (
            ("version", "SM80 Triton 3.7.1"), ("stale-score", "expected stock QSA"),
            ("traversal", "expected stock QSA"), ("partial-parallel", "expected stock QSA"),
            ("hash", "SHA-256 mismatch"), ("missing", "missing qsa_index_prep.prefill.cubin"),
            ("already-extended", "already contains packed-adjacent.ptx"),
        ):
            with self.subTest(change=change):
                base = self.root / change
                shutil.copytree(self.parallel, base)
                path = base / "manifest.json"
                manifest = json.loads(path.read_bytes())
                entries = manifest["kernels"]
                score = next(e for e in entries if e["name"] == "qsa_index_scores")
                variant = base / "qsa_index_prep.prefill.cubin"
                if change == "version":
                    manifest["triton_version"] = "3.6.0"
                elif change == "stale-score":
                    score["grid"] = "(M, 256, 1)"
                elif change == "traversal":
                    score["cubin"] = "../qsa_index_scores.cubin"
                elif change == "partial-parallel":
                    entries.pop()
                elif change == "hash":
                    variant.write_bytes(variant.read_bytes() + b"changed")
                elif change == "missing":
                    variant.unlink()
                elif change == "already-extended":
                    (base / "packed-adjacent.ptx").touch()
                path.write_text(json.dumps(manifest))
                self.run_builder("--qsa-base", base, "--full80", "both", "--out", out, error=error)
                self.assertFalse(out.exists())


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
class Full80CpuParityTest(unittest.TestCase):
    def test_actual_kernels_match_stock_bits(self):
        result = subprocess.run(
            [sys.executable, __file__],
            env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def check_cpu_bits():
    sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
    from tools.build_kernels import qsa_full80_kernel_specs, qsa_kernel_specs

    patch_interpreter_bf16_dot()
    stock = {s.name: s for s in qsa_kernel_specs()}
    score, flat = qsa_full80_kernel_specs()
    rows = 80
    requests = np.zeros(rows, np.int32)
    rng = np.random.default_rng(932)

    def launch(spec, n, *values):
        args = [Buffer(v) if isinstance(v, np.ndarray) else v for v in values]
        spec.function[grid(spec.grid, rows, 1, n)](*args, **spec.constants)

    positions = np.arange(235, 235 + rows, dtype=np.int32)
    score_stride = 192
    pages = np.array([3, 0, 4, 2, 1], np.int32)
    # Dyadic inputs keep the interpreter's dot and four-head sum exact.
    query = to_bf16(rng.integers(-4, 5, (rows, 4, 128)).astype(np.float32) / 16)
    compressed = to_bf16(rng.integers(-4, 5, (len(pages) * 16, 128)).astype(np.float32) / 16)

    def scores(spec):
        out = np.full((rows + 1, score_stride), -1, dtype=np.float32)
        launch(spec, score_stride, query, compressed, pages, len(pages), positions, requests, out, score_stride)
        return out.view(np.uint32)

    scored = scores(score)
    np.testing.assert_array_equal(scored, scores(stock["qsa_index_scores"]))
    live = np.arange(score_stride) < (positions[:, None] + 1) // 4
    np.testing.assert_array_equal(scored[:rows][~live], np.float32(-1).view(np.uint32))
    np.testing.assert_array_equal(scored[rows:], np.float32(-1).view(np.uint32))
    assert np.any((scored[:rows].view(np.float32) > 0) & live)
    # Exercise the score reduction where a left-to-right sum would lose both ones.
    query.fill(0)
    query[:, :, 0] = to_bf16(np.array([2**24, 1, 1, 1], np.float32))
    compressed.fill(0)
    compressed[:, 0] = to_bf16(np.array([1], np.float32))[0]
    np.testing.assert_array_equal(scores(score)[:rows][live], np.float32(2**24 + 2).view(np.uint32))

    q = to_bf16(rng.normal(0, 0.2, (rows, 24, 256)).astype(np.float32))
    qkv = to_bf16(rng.normal(0, 0.5, (rows, 13952)).astype(np.float32))
    k, v = (to_bf16(rng.normal(0, 0.5, (6, 64, 2, 256)).astype(np.float32)) for _ in range(2))
    selection = np.full((rows, 2052), -1, dtype=np.int32)
    for row in range(rows):
        count = row * 7 % 96
        selection[row, :count] = np.sort(rng.choice(3 * 64, size=count, replace=False))
        selection[row, -1] = count
    partial = np.full(1, -1, dtype=np.float32)

    def attention(spec, table, key, value):
        out = np.full((rows + 1, 24, 256), 0x7FC1, dtype=np.uint16)
        launch(spec, 1, q, qkv, key, value, selection, table, len(table), requests,
               out, partial, partial, 1, 0.0625)
        return out

    table = np.array([2, 3, 4], np.int32)
    original = attention(stock["qsa_attention"], table, k, v)
    np.testing.assert_array_equal(attention(flat, table, k, v), original)
    np.testing.assert_array_equal(original[0], 0)
    np.testing.assert_array_equal(original[rows:], 0x7FC1)
    np.testing.assert_array_equal(partial, -1)
    assert np.all(original[1:rows] != 0x7FC1)
    shuffled = table[[0, 2, 1]]
    k[shuffled], v[shuffled] = k[table], v[table]
    np.testing.assert_array_equal(attention(stock["qsa_attention"], shuffled, k, v), original)
    assert np.any(attention(flat, shuffled, k, v) != original)
    print("Full-80 score FP32 and direct attention BF16 match stock bits on CPU")


if __name__ == "__main__":
    if os.environ.get("TRITON_INTERPRET") == "1":
        check_cpu_bits()
    else:
        unittest.main()
