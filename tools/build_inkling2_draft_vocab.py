#!/usr/bin/env python3
"""Deterministic Inkling-2 pruned draft vocabulary builder.

Reads HuggingFace `tokenizer.json` (`model.vocab` + `added_tokens`) from
`--checkpoint DIR` or `--tokenizer-json FILE` and builds a deduplicated integer
token-ID list of exact `--size N` (default 32768; `128 <= N <= 199936`,
`N % 128 == 0`, matching `DRAFT_VOCAB_ROW_ALIGN = 128` and `DSparkOptions::validate`'s
`DSPARK_UNPADDED_VOCAB_SIZE = 200058` bound):

1. All `added_tokens` IDs in `0..200058` sorted ascending (for Inkling-2-Mini,
   IDs `199998..=200057`, preserving EOS, thinking, text, tool-call, and
   end-sampling special tokens).
2. Regular BPE vocabulary IDs in `0..200058` (excluding any already-added
   special IDs) sorted ascending by ID (`0, 1, 2, ...`, exact tiktoken BPE
   merge-rank / frequency order).

Because special tokens (`199998..=200057`) precede BPE IDs (`0, 1, 2, ...`),
the output is frequency/priority-ordered rather than strictly ascending overall,
so `load_draft_vocab(path, Some(k))` also accepts any smaller multiple-of-128
`--draft-vocab-size` prefix without losing special tokens.

Dry-run is the default: no file is written unless `--write` is passed alongside
`--output PATH`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

UNPADDED_VOCAB_SIZE = 200_058
DRAFT_VOCAB_ROW_ALIGN = 128
MAX_DRAFT_VOCAB_SIZE = (UNPADDED_VOCAB_SIZE // DRAFT_VOCAB_ROW_ALIGN) * DRAFT_VOCAB_ROW_ALIGN
DEFAULT_DRAFT_VOCAB_SIZE = 32_768


def validate_size(size: int) -> None:
    if (
        isinstance(size, bool)
        or not isinstance(size, int)
        or size < DRAFT_VOCAB_ROW_ALIGN
        or size > MAX_DRAFT_VOCAB_SIZE
        or size % DRAFT_VOCAB_ROW_ALIGN != 0
    ):
        raise ValueError(
            f"--size must be an integer in {DRAFT_VOCAB_ROW_ALIGN}..={MAX_DRAFT_VOCAB_SIZE} "
            f"and a multiple of {DRAFT_VOCAB_ROW_ALIGN}, got {size!r}"
        )


def _extract_tokenizer_ids(tokenizer_data: dict[str, Any]) -> tuple[list[int], list[int]]:
    if not isinstance(tokenizer_data, dict):
        raise ValueError("tokenizer.json root must be a JSON object")

    added_tokens = tokenizer_data.get("added_tokens", [])
    if not isinstance(added_tokens, list):
        raise ValueError("tokenizer.json 'added_tokens' must be a list")

    special_set: set[int] = set()
    for entry in added_tokens:
        if not isinstance(entry, dict):
            raise ValueError("each entry in 'added_tokens' must be a JSON object")
        tid = entry.get("id")
        if isinstance(tid, bool) or not isinstance(tid, int):
            raise ValueError(f"added_tokens entry has non-integer id: {tid!r}")
        if 0 <= tid < UNPADDED_VOCAB_SIZE:
            special_set.add(tid)

    model = tokenizer_data.get("model")
    if not isinstance(model, dict) or "vocab" not in model:
        raise ValueError("tokenizer.json must contain 'model.vocab'")
    raw_vocab = model["vocab"]

    bpe_set: set[int] = set()
    if isinstance(raw_vocab, dict):
        for token, tid in raw_vocab.items():
            if isinstance(tid, bool) or not isinstance(tid, int):
                raise ValueError(f"model.vocab entry {token!r} has non-integer id: {tid!r}")
            if 0 <= tid < UNPADDED_VOCAB_SIZE and tid not in special_set:
                bpe_set.add(tid)
    elif isinstance(raw_vocab, list):
        for tid in range(len(raw_vocab)):
            if tid < UNPADDED_VOCAB_SIZE and tid not in special_set:
                bpe_set.add(tid)
    else:
        raise ValueError("tokenizer.json 'model.vocab' must be a JSON object or list")

    return sorted(special_set), sorted(bpe_set)


def build_draft_vocab_ids(
    tokenizer_path: Path, size: int = DEFAULT_DRAFT_VOCAB_SIZE
) -> tuple[list[int], int, int]:
    """Builds exact `size` deduplicated draft vocab IDs from `tokenizer.json`.

    Returns `(ids, special_count, bpe_count)`.
    """
    validate_size(size)
    with tokenizer_path.open("r", encoding="utf-8") as fh:
        tokenizer_data = json.load(fh)

    special_ids, bpe_ids = _extract_tokenizer_ids(tokenizer_data)
    if len(special_ids) > size:
        raise ValueError(
            f"requested --size {size} is smaller than added_tokens count ({len(special_ids)})"
        )
    needed_bpe = size - len(special_ids)
    if len(bpe_ids) < needed_bpe:
        raise ValueError(
            f"tokenizer has only {len(special_ids) + len(bpe_ids)} valid IDs < {UNPADDED_VOCAB_SIZE} "
            f"(special={len(special_ids)}, bpe={len(bpe_ids)}), cannot build --size {size}"
        )

    selected_bpe = bpe_ids[:needed_bpe]
    ids = special_ids + selected_bpe
    return ids, len(special_ids), len(selected_bpe)


def write_json_atomic(path: Path, ids: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(ids, fh, separators=(",", ":"))
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a deterministic Inkling-2 pruned draft vocabulary JSON ID list "
            "(dry-run by default; pass --write --output PATH to write)."
        )
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--checkpoint",
        type=Path,
        help="Checkpoint directory containing tokenizer.json.",
    )
    src.add_argument(
        "--tokenizer-json",
        type=Path,
        help="Direct path to tokenizer.json.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=DEFAULT_DRAFT_VOCAB_SIZE,
        help=(
            f"Exact output vocabulary size ({DRAFT_VOCAB_ROW_ALIGN}..={MAX_DRAFT_VOCAB_SIZE}, "
            f"multiple of {DRAFT_VOCAB_ROW_ALIGN}; default {DEFAULT_DRAFT_VOCAB_SIZE})."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination JSON file path (required with --write).",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Atomically write the draft vocabulary file to --output (default is dry-run).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.write and args.output is None:
        print("error: --write requires --output PATH", file=sys.stderr)
        return 2

    tokenizer_path = (
        args.tokenizer_json
        if args.tokenizer_json is not None
        else args.checkpoint / "tokenizer.json"
    )
    if not tokenizer_path.is_file():
        print(f"error: tokenizer.json not found at {tokenizer_path}", file=sys.stderr)
        return 2

    try:
        ids, special_count, bpe_count = build_draft_vocab_ids(tokenizer_path, size=args.size)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.write:
        assert args.output is not None
        if args.output.resolve() == tokenizer_path.resolve():
            print("error: --output must not overwrite tokenizer.json", file=sys.stderr)
            return 2
        write_json_atomic(args.output, ids)

    summary = {
        "size": len(ids),
        "special_count": special_count,
        "bpe_count": bpe_count,
        "first_10": ids[:10],
        "last_10": ids[-10:],
        "would_write": str(args.output) if args.output is not None else None,
        "written": bool(args.write),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
