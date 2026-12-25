"""Offline audit of the V7 Vision 200 comparison. No network or model calls."""
import argparse
from collections import Counter
import json
from statistics import median

from .data import PRIVATE, digest, encode
from .grading import unique
from .media.__main__ import field_results
from .media.pack import load_pack, score

HOME = PRIVATE / "vision200"
PACK = "a9f9167f8868ae73dcbd506306167fe18ba390497078782448294295d1e8473f"
INDEX = "196a5365456a87071ed87d429da14c7d425222d5e6d474f1d4443fc8f41f3cb2"
BATCHES = ("common/forms.pack", "common/screens.pack", "real/final.pack",
           "common/plots.pack", "common/motion.pack")


def verified_index():
    """Check each source batch against the portable, consolidated pack."""
    rows, fingerprint = load_pack(HOME / "vision200.json")
    if fingerprint != PACK or len(rows) != 200:
        raise ValueError("Unexpected Vision 200 pack")
    batches = {}
    for path in BATCHES:
        cases, batch = load_pack(HOME / path)
        for case in cases:
            if case["id"] in batches:
                raise ValueError("Duplicate batch case")
            batches[case["id"]] = batch
    if digest(batches) != INDEX or set(batches) != {c["id"] for c in rows}:
        raise ValueError("Batch membership changed")
    return {c["id"]: (c, batches[c["id"]]) for c in rows}


def audit(model, rows, index):
    """Recompute scores and reject mixed, duplicate or incomplete runs."""
    seen = set()
    status = Counter()
    kinds, groups, fields, documents = {}, {}, Counter(), Counter()
    seconds = []
    for row in rows:
        key = row["id"]
        if key not in index or key in seen:
            raise ValueError("Unknown or repeated case")
        seen.add(key)
        case, batch = index[key]
        kind, group = case["kind"], case["source_group"]
        if (model, batch, kind, group) != (row["model"], row["pack"], row["kind"], row["group"]):
            raise ValueError("Receipt provenance mismatch")
        result = row["status"]
        if result == "error":
            raise ValueError("Unresolved transport error")
        if result != "truncated":
            if not isinstance(row["text"], str) or result != score(case, row["text"]):
                raise ValueError("Score mismatch")
            checks = field_results(case, row["text"], result)
            if checks != row["fields"]:
                raise ValueError("Field mismatch")
            fields.update(checks.values())
            if kind == "document":
                documents.update(checks.values())
        elif "text" in row or "fields" in row:
            raise ValueError("Unexpected truncated receipt")
        status[result] += 1
        kinds.setdefault(kind, Counter())[result] += 1
        groups.setdefault(group, Counter())[result] += 1
        seconds.append(row["seconds"])
    if seen != index.keys() or not seen:
        raise ValueError(f"Incomplete coverage for {model} ({len(seen)}/{len(index)})")
    return dict(model=model, cases=len(seen), status=status, kinds=kinds, groups=groups,
                fields=fields, document_fields=documents, median_s=round(median(seconds), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="Run directories to audit. Defaults to all.")
    requested = set(parser.parse_args().models)
    index = verified_index()
    folders = {d.name: d for d in (HOME / "results").iterdir() if d.is_dir()}
    if not folders or requested - folders.keys():
        parser.error("No matching run")
    results = []
    for model in sorted(requested or folders):
        rows = (json.loads(p.read_bytes(), object_pairs_hook=unique)
                for p in folders[model].glob("*.json"))
        results.append(audit(model, rows, index))
    print(encode(dict(pack=PACK, results=results)))


if __name__ == "__main__":
    main()
