import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from test_qsa_kernels import Buffer, grid, patch_interpreter_bf16_dot, to_bf16


ROOT = Path(__file__).resolve().parents[1]
HAS_TRITON = importlib.util.find_spec("triton") is not None


def pack_files(directory):
    return {
        path.name: (os.readlink(path) if path.is_symlink() else None, path.read_bytes())
        for path in directory.iterdir()
    }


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

    def test_normalizes_output_and_preserves_symlinks(self):
        base = shutil.copytree(self.stock, self.root / "normalized-input")
        original = pack_files(base)
        alias = self.root / "input-alias"
        alias.symlink_to(base, target_is_directory=True)
        self.run_builder("--qsa-base", base, "--full80", "both", "--out", alias / "nested",
                         error="outside the input pack")

        out = self.root / "normalized-output"
        for label, target in (("existing", self.parallel), ("dangling", out)):
            with self.subTest(link=label):
                dest = self.root / f"{label}-output-link"
                dest.symlink_to(target, target_is_directory=True)
                self.run_builder("--qsa-base", base, "--full80", "both", "--out", dest,
                                 error="File exists")
                self.assertEqual(dest.readlink(), target)
                self.assertFalse(out.exists())

        self.run_builder("--qsa-base", alias, "--full80", "both",
                         "--out", alias / "missing-parent" / ".." / ".." / out.name)
        self.assertTrue((out / "manifest.json").is_file())
        self.assertEqual(pack_files(base), original)

    def test_preserves_legacy_metadata_and_unselected_files(self):
        for mode, unselected_stem in (
            ("score-only", "qsa_attention_direct_pages"),
            ("attention-only", "packed-adjacent"),
        ):
            with self.subTest(mode=mode):
                base = shutil.copytree(self.stock, self.root / f"legacy-{mode}")
                manifest_path = base / "manifest.json"
                manifest = json.loads(manifest_path.read_bytes())
                manifest["legacy_annotation"] = {"source": "legacy"}
                manifest["target"]["legacy"] = True
                control = manifest["kernels"][0]
                control["legacy"] = "keep"
                control["arguments"][0]["legacy"] = True
                manifest["kernels"].append(dict(control, name="legacy_unused"))
                manifest_path.write_text(json.dumps(manifest))
                (base / f"{unselected_stem}.ptx").write_bytes(b"unselected legacy PTX")
                (base / "qsa_attention.ptx").unlink()
                (base / "legacy.README").symlink_to(control["ptx"])
                cubin = base / "qsa_attention.cubin"
                cubin.unlink()
                cubin.symlink_to(Path("..") / self.stock.relative_to(self.root) / cubin.name)
                original = pack_files(base)
                out = self.root / f"legacy-out-{mode}"
                self.run_builder("--qsa-base", base, "--full80", mode, "--out", out)
                rebuilt = json.loads((out / "manifest.json").read_bytes())
                self.assertEqual(dict(rebuilt, kernels=rebuilt["kernels"][:-1]), manifest)
                self.assertEqual(pack_files(base), original)
                for name, (_, data) in original.items():
                    if name != "manifest.json":
                        self.assertEqual((out / name).read_bytes(), data, name)
                self.assertFalse((out / "qsa_attention.ptx").exists())

    def test_adds_second_opt_in_and_rejects_selected_collisions(self):
        first = self.root / "first-opt-in"
        both = self.root / "second-opt-in"
        self.run_builder("--qsa-base", self.parallel, "--full80", "attention-only", "--out", first)
        original = pack_files(first)
        self.run_builder("--qsa-base", first, "--full80", "score-only", "--out", both)
        manifest = json.loads((both / "manifest.json").read_bytes())
        self.assertEqual([entry["name"] for entry in manifest["kernels"][-2:]],
                         ["qsa_attention_direct_pages", "qsa_index_scores_full80"])
        self.assertEqual(pack_files(first), original)
        out = self.root / "duplicate-opt-in"
        self.run_builder("--qsa-base", first, "--full80", "attention-only", "--out", out,
                         error="already contains qsa_attention_direct_pages")
        self.assertFalse(out.exists())

        base = shutil.copytree(self.stock, self.root / "referenced-output")
        path = base / "manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["kernels"].append(dict(manifest["kernels"][0], name="legacy_unused",
                                        cubin="packed-adjacent.cubin"))
        path.write_text(json.dumps(manifest))
        self.run_builder("--qsa-base", base, "--full80", "score-only", "--out", out,
                         error="already references packed-adjacent.cubin")
        self.assertFalse(out.exists())

    def test_compile_failure_leaves_destination_retryable(self):
        from tools import build_kernels as builder

        out = self.root / "compile-failure"
        original = pack_files(self.stock)
        original_paths = set(self.root.iterdir())
        compile_kernel = builder.compile_kernel

        def fail_second(spec, stage, stem):
            if spec.name == "qsa_attention_direct_pages":
                self.assertFalse(out.exists())
                raise OSError("injected second compile failure")
            return compile_kernel(spec, stage, stem)

        with patch.object(builder, "compile_kernel", side_effect=fail_second):
            with self.assertRaisesRegex(OSError, "injected second compile failure"):
                builder.extend_qsa(out, self.stock, "both")
        self.assertEqual(set(self.root.iterdir()), original_paths)
        self.assertEqual(pack_files(self.stock), original)
        self.run_builder("--qsa-base", self.stock, "--full80", "both", "--out", out)

    def pause_builder(self, base, out, label):
        ready = self.root / f"{label}.ready"
        release = self.root / f"{label}.release"
        driver = """
from pathlib import Path
import sys
import time
sys.path.insert(0, sys.argv[1])
from tools import build_kernels as builder
out, base, ready, release = map(Path, sys.argv[2:])
compile_kernel = builder.compile_kernel
def pause(spec, stage, stem):
    entry = compile_kernel(spec, stage, stem)
    if stem == "qsa_attention_direct_pages":
        ready.touch()
        while not release.exists():
            time.sleep(0.02)
    return entry
builder.compile_kernel = pause
sys.argv[1:] = ["--qsa-base", str(base), "--full80", "both", "--out", str(out)]
builder.main()
"""
        process = subprocess.Popen(
            [sys.executable, "-c", driver, ROOT, out, base, ready, release],
            cwd=self.root, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )

        def stop():
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)

        self.addCleanup(process.stdout.close)
        self.addCleanup(stop)
        deadline = time.monotonic() + 30
        while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        if not ready.exists():
            stop()
            output, _ = process.communicate(timeout=10)
            self.fail(f"builder stopped before the end of compilation ({process.returncode})\n{output}")
        return process, release

    def test_sigterm_leaves_destination_retryable(self):
        out = self.root / "terminated-output"
        original = pack_files(self.stock)
        process, _ = self.pause_builder(self.stock, out, "terminated")
        self.assertFalse(out.exists())
        process.terminate()
        process.communicate(timeout=10)
        self.assertEqual(process.returncode, -signal.SIGTERM)
        self.assertFalse(out.exists())
        self.assertEqual(pack_files(self.stock), original)
        self.run_builder("--qsa-base", self.stock, "--full80", "both", "--out", out)

    def test_competing_builders_publish_one_complete_pack(self):
        out = self.root / "contended-output"
        first, publish_first = self.pause_builder(self.stock, out, "first")
        second, publish_second = self.pause_builder(self.parallel, out, "second")
        self.assertFalse(out.exists())
        publish_first.touch()
        first_output, _ = first.communicate(timeout=10)
        self.assertEqual(first.returncode, 0, first_output)
        winner = pack_files(out)
        self.assertEqual(len(json.loads(winner["manifest.json"][1])["kernels"]), 10)
        self.assertIn("qsa_attention_direct_pages.cubin", winner)
        self.assertIn("packed-adjacent.cubin", winner)
        publish_second.touch()
        second_output, _ = second.communicate(timeout=10)
        self.assertEqual(second.returncode, 2, second_output)
        self.assertIn("File exists", second_output)
        self.assertEqual(pack_files(out), winner)

    def test_concurrent_empty_destination_survives(self):
        out = self.root / "empty-concurrent-output"
        process, publish = self.pause_builder(self.stock, out, "empty-concurrent")
        out.mkdir()
        inode = out.stat().st_ino
        publish.touch()
        output, _ = process.communicate(timeout=10)
        self.assertEqual(process.returncode, 2, output)
        self.assertIn("File exists", output)
        self.assertEqual(out.stat().st_ino, inode)
        self.assertEqual(list(out.iterdir()), [])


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
