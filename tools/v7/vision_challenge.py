"""Offline scoring of V7 Challenge pairs and local-only media receipts.

The output excludes prompts, images, identifiers, field names and document values.
"""
from collections import Counter, defaultdict
import json

from .data import PRIVATE, digest, encode
from .grading import unique
from .media.pack import load_pack


HOME = PRIVATE / "vision-hard"
PACKS = {
    "hard": ("vision-hard/hard/pack.json", 200,
             "72b9925619da8feadd7bb9bf028dd7122d736c33152b98406f017571a4433e57"),
    "files": ("media/files/private.json", 50,
              "f5375c60a0550e39ff1a99fc926f04cf9fa1cad81c72eaab9e5ce9c29a3f1484"),
    "pilot": ("media/pilot.json", 24,
              "5268a7f1b5e4f9fa3f9e1ed5781159bb9d087529ca5cf5bf4794985296add17e"),
}
LOCAL = {"nemo", "27b", "35b", "ink", "flash"}
CLOUD = {
    f"v7-{name}-high" for name in (
        "deepseek-v4-1-flash", "fable-5-2", "gemini-4-carbon", "gemini-4-hydrogen",
        "gemini-4-neon", "gemini-helium", "glm-5-4", "gpt-6-3-astra", "haiku-5-5",
        "muse-ember-1-1", "opus-5-5", "sonnet-5-5",
    )
}
STATUSES = {"pass", "fenced", "invalid", "wrong", "truncated"}
FIELDS = {"correct", "incorrect", "abstained", "invented", "missing"}


def paired_cases(cases):
    groups = defaultdict(list)
    for case in cases:
        stem, _, variant = case["id"].rpartition("-")
        if not stem or variant not in ("0", "1"):
            raise ValueError("Unrecognized matched case")
        groups[stem].append(case)
    for group in groups.values():
        if len(group) != 2:
            raise ValueError("Missing paired case")
        a, b = group
        if (a["id"] == b["id"] or a["kind"] != b["kind"]
                or a["prompt"] != b["prompt"] or a["expected"] == b["expected"]
                or a["source_group"] != b["source_group"]):
            raise ValueError("Mismatched pair")
        changes = [i for i, (x, y) in enumerate(zip(a["images"], b["images"], strict=True))
                   if a["hashes"][x] != b["hashes"][y]]
        if len(changes) != 1 or (a["kind"] == "video" and changes[0] in (0, 7)):
            raise ValueError("Expected exactly one changed still or interior frame")
    return list(groups.values())


def summarize(label, model, cases, fingerprint, folder):
    if label not in PACKS or (label != "hard" and model not in LOCAL):
        raise ValueError("Private data may only be scored locally")
    if len(list(folder.glob("*.json"))) != len(cases) or not cases:
        raise ValueError(f"Incomplete {label} run")
    counts, groups, fields = Counter(), defaultdict(Counter), Counter()
    answers = {}
    for c in cases:
        key = digest(c["id"])
        row = json.loads((folder / (key + ".json")).read_bytes(), object_pairs_hook=unique)
        if set(row) != {"case", "model", "pack", "status", "fields", "attempts", "seconds"}:
            raise ValueError("Unexpected receipt keys")
        status = row["status"]
        if (row["case"] != key or row["pack"] != fingerprint or row["model"] != model
                or status not in STATUSES or c["id"] in answers):
            raise ValueError("Invalid receipt or unresolved error")
        checks = row["fields"]
        if (checks.keys() != (set() if status == "truncated" else c["expected"].keys())
                or not set(checks.values()) <= FIELDS
                or (status in ("pass", "fenced") and set(checks.values()) != {"correct"})
                or (status == "invalid" and set(checks.values()) != {"missing"})):
            raise ValueError("Invalid field grade")
        answers[c["id"]] = status
        counts[status] += 1
        fields.update(checks.values())
        group = c["source_group"] if label == "files" else c["kind"]
        groups[group][status] += 1
    result = dict(cases=len(cases), status=counts, groups=groups, fields=fields)
    if label == "hard":
        pairs = Counter()
        # A post-run sensitivity check. "Tabletop" can describe multiple tiles.
        clear = Counter()
        for a, b in paired_cases(cases):
            outcomes = [answers[c["id"]] for c in (a, b)]
            pairs["total"] += 1
            pairs["both"] += outcomes.count("pass") == 2
            pairs["one"] += outcomes.count("pass") == 1
            pairs["neither"] += outcomes.count("pass") == 0
            pairs["both_allow_fences"] += set(outcomes) <= {"pass", "fenced"}
            if a["kind"] != "photo" or "tabletop" not in a["prompt"].lower():
                clear.update(outcomes)
                clear["cases"] += 2
                clear["both"] += outcomes.count("pass") == 2
        result["pairs"] = pairs
        result["without_tabletop"] = clear
    return result


def run_folders(root):
    folders = {p.name: p for p in root.iterdir() if p.is_dir()}
    if folders.keys() != LOCAL | CLOUD:
        raise ValueError("Expected all five local and twelve cloud runs")
    for model, folder in folders.items():
        labels = {"hard", "pilot", "files"} if model in LOCAL else {"hard"}
        if {p.name for p in folder.iterdir() if p.is_dir()} != labels:
            raise ValueError("Unexpected or missing run")
    return folders


def audit():
    packs = {}
    for label, (path, size, expected) in PACKS.items():
        cases, fp = load_pack(PRIVATE / path)
        if fp != expected or len(cases) != size:
            raise ValueError("Changed pack")
        packs[label] = cases, fp
    results = {}
    for model, folder in sorted(run_folders(HOME / "grades").items()):
        results[model] = {p.name: summarize(p.name, model, *packs[p.name], p)
                          for p in folder.iterdir() if p.is_dir()}
    return results


if __name__ == "__main__":
    print(encode(audit()))
