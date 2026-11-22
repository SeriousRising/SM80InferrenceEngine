#!/usr/bin/env python3
"""Unit tests for tools/build_inkling2_draft_vocab.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "build_inkling2_draft_vocab.py"
sys.path.insert(0, str(REPO_ROOT / "tools"))

import build_inkling2_draft_vocab as builder  # noqa: E402


def _write_synthetic_tokenizer(
    path: Path,
    bpe_count: int = 512,
    special_ids: list[int] | None = None,
    include_oob_ids: bool = False,
) -> Path:
    if special_ids is None:
        # Mirror Inkling-2-Mini layout: special tokens live at the top of the active vocab
        # (199998..=200057) while regular BPE merge-rank IDs start at 0, 1, 2, ...
        special_ids = list(range(199_998, 200_058))

    vocab = {f"tok_{i}": i for i in range(bpe_count)}
    # Duplicate one special ID inside model.vocab to verify deduplication.
    if special_ids:
        vocab["<|dup_special|>"] = special_ids[0]
    if include_oob_ids:
        vocab["<|oob_unpadded_boundary|>"] = 200_058
        vocab["<|oob_high|>"] = 201_024
        vocab["<|oob_neg|>"] = -1

    added_tokens = [
        {"id": tid, "content": f"<|special_{tid}|>", "special": True}
        for tid in reversed(special_ids)  # intentionally unsorted in JSON
    ]
    if include_oob_ids:
        added_tokens.append({"id": 200_058, "content": "<|oob_pad_start|>", "special": True})
        added_tokens.append({"id": 201_024, "content": "<|oob_pad|>", "special": True})
        added_tokens.append({"id": 205_000, "content": "<|oob_far|>", "special": True})

    data = {
        "version": "1.0",
        "added_tokens": added_tokens,
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [],
        },
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class TestBuildInkling2DraftVocab(unittest.TestCase):
    def test_dry_run_default_does_not_write_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "ckpt"
            ckpt.mkdir()
            _write_synthetic_tokenizer(ckpt / "tokenizer.json", bpe_count=400)
            out_path = root / "out" / "draft_vocab.json"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--checkpoint",
                    str(ckpt),
                    "--size",
                    "256",
                    "--output",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertFalse(out_path.exists(), "dry-run must not write --output")
            self.assertFalse(out_path.parent.exists(), "dry-run must not create output dir")

            summary = json.loads(proc.stdout)
            self.assertEqual(summary["size"], 256)
            self.assertEqual(summary["special_count"], 60)
            self.assertEqual(summary["bpe_count"], 196)
            self.assertEqual(summary["first_10"], list(range(199_998, 200_008)))
            self.assertEqual(summary["last_10"], list(range(186, 196)))
            self.assertEqual(summary["would_write"], str(out_path))
            self.assertFalse(summary["written"])

    def test_write_atomic_output_special_preservation_and_non_ascending(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tok_path = _write_synthetic_tokenizer(
                root / "tokenizer.json",
                bpe_count=500,
                include_oob_ids=True,
            )
            out_path = root / "nested" / "inkling2-draft-384.json"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--tokenizer-json",
                    str(tok_path),
                    "--size",
                    "384",
                    "--output",
                    str(out_path),
                    "--write",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue(out_path.is_file())
            # No stray temp files left in output directory.
            self.assertEqual(list(out_path.parent.iterdir()), [out_path])

            summary = json.loads(proc.stdout)
            self.assertEqual(summary["size"], 384)
            self.assertEqual(summary["special_count"], 60)
            self.assertEqual(summary["bpe_count"], 324)
            self.assertTrue(summary["written"])

            ids = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(ids), 384)
            self.assertEqual(len(set(ids)), 384, "IDs must be deduplicated")
            # All 60 special IDs (199998..=200057) come first, sorted ascending.
            self.assertEqual(ids[:60], list(range(199_998, 200_058)))
            # Next 324 IDs are regular BPE IDs 0..324 sorted ascending.
            self.assertEqual(ids[60:], list(range(324)))
            # Out-of-bounds IDs (>= 200058 unpadded active vocab or < 0) were excluded.
            self.assertTrue(all(0 <= tid < 200_058 for tid in ids))

            # Non-ascending check matching runtime/src/serve/engine.rs:908
            # (`all.windows(2).all(|pair| pair[0] < pair[1])` must be False so
            # `--draft-vocab-size` prefix slicing is accepted by `load_draft_vocab`).
            is_strictly_ascending = all(a < b for a, b in zip(ids, ids[1:]))
            self.assertFalse(
                is_strictly_ascending,
                "output must be priority-ordered (non-ascending) so load_draft_vocab accepts prefixes",
            )
            # Any multiple-of-128 prefix still retains every single special token.
            for prefix_size in (128, 256):
                prefix = ids[:prefix_size]
                self.assertEqual(prefix[:60], list(range(199_998, 200_058)))
                self.assertEqual(prefix[60:], list(range(prefix_size - 60)))

    def test_write_without_output_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tok_path = _write_synthetic_tokenizer(Path(td) / "tokenizer.json")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--tokenizer-json",
                    str(tok_path),
                    "--size",
                    "128",
                    "--write",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("--write requires --output", proc.stderr)

    def test_invalid_sizes_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tok_path = _write_synthetic_tokenizer(Path(td) / "tokenizer.json", bpe_count=300)
            for bad_size in (0, -128, 64, 127, 129, 200, 200_064, 201_024, 201_025, 201_152):
                with self.subTest(bad_size=bad_size):
                    with self.assertRaises(ValueError):
                        builder.build_draft_vocab_ids(tok_path, size=bad_size)

            # Valid multiple of 128, but exceeds available IDs in this small synthetic tokenizer.
            with self.assertRaises(ValueError):
                builder.build_draft_vocab_ids(tok_path, size=512)

            # CLI also exits non-zero on invalid size.
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--tokenizer-json",
                    str(tok_path),
                    "--size",
                    "130",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)

    def test_special_count_exceeding_size_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tok_path = _write_synthetic_tokenizer(
                Path(td) / "tokenizer.json",
                bpe_count=200,
                special_ids=list(range(199_900, 200_050)),  # 150 special IDs > 128
            )
            with self.assertRaises(ValueError):
                builder.build_draft_vocab_ids(tok_path, size=128)


if __name__ == "__main__":
    unittest.main()
