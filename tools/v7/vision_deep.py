"""Offline scoring and audit of V7 Vision Deep full-document and real-video receipts.

The output excludes prompts, images, case identifiers, field names, and document values.
Private receipts are restricted strictly to the six local VM131 models.
GPT 6.3 Astra is intentionally excluded from the cloud roster.
"""
from collections import Counter, defaultdict
import json
from statistics import median

from .data import PRIVATE, digest, encode
from .grading import unique
from .media.pack import load_pack


HOME = PRIVATE / "vision-deep"
PACKS = {
    "public": (
        "vision-deep/public/pack.json",
        100,
        "093a8a984f4adb6118b1c812b42b4d7a01e2aeb3338afadd25de255585ce6b9a",
        {"document": 50, "video": 50},
    ),
    "private": (
        "vision-deep/private/pack.json",
        60,
        "f17c34c6b3f138ccef4ade7d4205401baf76d17f4b63e4dbac882dc6b5c0eb8d",
        {"document": 45, "video": 15},
    ),
}
LOCAL = {"nemo", "27b", "35b", "ink", "flash", "glimmer15"}
CLOUD = {
    f"v7-{name}-high"
    for name in (
        "deepseek-v4-1-flash",
        "fable-5-2",
        "gemini-4-carbon",
        "gemini-4-hydrogen",
        "gemini-4-neon",
        "gemini-helium",
        "glm-5-4",
        "haiku-5-5",
        "muse-ember-1-1",
        "opus-5-5",
        "opus-5-6",
        "sonnet-5-5",
        "sonnet-5-6",
    )
}
EXCLUDED_CLOUD = {"v7-gpt-6-3-astra-high"}
STATUSES = {"pass", "fenced", "invalid", "wrong", "truncated"}
FIELDS = {"correct", "incorrect", "abstained", "invented", "missing"}

# Post-run audit sensitivity masks (frozen pack scores are never altered):
# 1. Public vid-jug-02: frames 1 and 4 both satisfy the teal-back-centered wording.
PUBLIC_AUDIT_AMBIGUOUS = {"vid-jug-02"}
# 2. Private: 7 paystub-full cases mapped employer_contributions_cents to Page 1 col 5
#    (Adjustments) instead of Page 2 Employer Contributions; 1 new-policy insurance bill
#    (pdoc-insurance-full-19) lacked a Prior Balance row and shifted Payments up 11 pt.
PRIVATE_AUDIT_PARSER_BUGS = {
    "pdoc-insurance-full-19",
    "pdoc-paystub-full-34",
    "pdoc-paystub-full-35",
    "pdoc-paystub-full-36",
    "pdoc-paystub-full-37",
    "pdoc-paystub-full-38",
    "pdoc-paystub-full-39",
    "pdoc-paystub-full-40",
}


def validate_pack_shape(label, cases):
    if label not in PACKS:
        raise ValueError(f"Unknown pack label: {label}")
    _, expected_size, _, expected_kinds = PACKS[label]
    if len(cases) != expected_size:
        raise ValueError(f"Expected {expected_size} cases in {label}, got {len(cases)}")
    kinds = Counter(c["kind"] for c in cases)
    if dict(kinds) != expected_kinds:
        raise ValueError(f"Unexpected kind mix in {label}: {dict(kinds)}")
    for c in cases:
        if c["kind"] == "document":
            if not (1 <= len(c["images"]) <= 8):
                raise ValueError("Document case must attach 1-8 pages")
        elif c["kind"] == "video":
            if len(c["images"]) != 8:
                raise ValueError("Video case must attach 8 sampled frames")
        else:
            raise ValueError(f"Unexpected case kind in Vision Deep: {c['kind']}")


def summarize(label, model, cases, fingerprint, folder, *, allow_errors=False):
    if label not in PACKS:
        raise ValueError(f"Unknown pack label: {label}")
    if model in EXCLUDED_CLOUD:
        raise ValueError("Excluded model must not appear in Vision Deep receipts")
    if label != "public" and model not in LOCAL:
        raise ValueError("Private data may only be scored locally")
    if model not in (LOCAL | CLOUD):
        raise ValueError(f"Unexpected model: {model}")
    if allow_errors and model in LOCAL:
        raise ValueError("Local VM131 runs must have zero unresolved errors")
    if len(list(folder.glob("*.json"))) != len(cases) or not cases:
        raise ValueError(f"Incomplete {label} run for {model}")

    valid_statuses = STATUSES | ({"error"} if allow_errors else set())
    counts = Counter()
    kinds = defaultdict(Counter)
    groups = defaultdict(Counter)
    fields = Counter()
    sensitivity = Counter()
    sensitivity_kinds = defaultdict(Counter)
    latencies = []
    seen = set()
    excluded_ids = PUBLIC_AUDIT_AMBIGUOUS if label == "public" else PRIVATE_AUDIT_PARSER_BUGS

    for c in cases:
        key = digest(c["id"])
        row = json.loads((folder / (key + ".json")).read_bytes(), object_pairs_hook=unique)
        if set(row) != {"case", "model", "pack", "status", "fields", "attempts", "seconds"}:
            raise ValueError("Unexpected receipt keys")
        status = row["status"]
        if (
            row["case"] != key
            or row["pack"] != fingerprint
            or row["model"] != model
            or status not in valid_statuses
            or c["id"] in seen
        ):
            raise ValueError("Invalid receipt or unresolved error")
        checks = row["fields"]
        expected_keys = set() if status in ("truncated", "error") else c["expected"].keys()
        if (
            checks.keys() != expected_keys
            or not set(checks.values()) <= FIELDS
            or (status in ("pass", "fenced") and set(checks.values()) != {"correct"})
            or (status == "invalid" and set(checks.values()) != {"missing"})
        ):
            raise ValueError("Invalid field grade")
        seen.add(c["id"])
        counts[status] += 1
        kinds[c["kind"]][status] += 1
        groups[c["source_group"]][status] += 1
        fields.update(checks.values())
        latencies.append(float(row["seconds"]))
        if c["id"] not in excluded_ids:
            sensitivity["cases"] += 1
            sensitivity[status] += 1
            sensitivity_kinds[c["kind"]][status] += 1

    strict_pass = counts["pass"]
    allow_fences = counts["pass"] + counts["fenced"]
    graded = len(cases) - counts["error"]
    sens_name = "without_vid_jug_02" if label == "public" else "verified_keyed_subset"
    return {
        "cases": len(cases),
        "graded": graded,
        "unresolved_errors": counts["error"],
        "strict_pass": strict_pass,
        "allow_fences": allow_fences,
        "status": dict(counts),
        "kinds": {k: dict(v) for k, v in sorted(kinds.items())},
        "groups": {k: dict(v) for k, v in sorted(groups.items())},
        "fields": dict(fields),
        sens_name: {
            "cases": sensitivity["cases"],
            "strict_pass": sensitivity["pass"],
            "allow_fences": sensitivity["pass"] + sensitivity["fenced"],
            "kinds": {k: dict(v) for k, v in sorted(sensitivity_kinds.items())},
        },
        "median_seconds": round(median(latencies), 2) if latencies else 0.0,
        "mean_seconds": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
    }


def run_folders(root):
    folders = {p.name: p for p in root.iterdir() if p.is_dir()}
    if folders.keys() & EXCLUDED_CLOUD:
        raise ValueError("Excluded cloud model found in receipts")
    if folders.keys() != LOCAL | CLOUD:
        raise ValueError("Expected all six local and thirteen cloud runs (excluding Astra)")
    for model, folder in folders.items():
        labels = {"public", "private"} if model in LOCAL else {"public"}
        if {p.name for p in folder.iterdir() if p.is_dir()} != labels:
            raise ValueError(f"Unexpected or missing split folder for {model}")
    return folders


def audit(*, allow_cloud_errors=True):
    packs = {}
    for label, (path, size, expected, _) in PACKS.items():
        cases, fp = load_pack(PRIVATE / path)
        if fp != expected or len(cases) != size:
            raise ValueError(f"Changed {label} pack")
        validate_pack_shape(label, cases)
        packs[label] = (cases, fp)
    results = {}
    for model, folder in sorted(run_folders(HOME / "grades").items()):
        results[model] = {
            p.name: summarize(
                p.name,
                model,
                *packs[p.name],
                p,
                allow_errors=(allow_cloud_errors and model in CLOUD),
            )
            for p in sorted(folder.iterdir())
            if p.is_dir()
        }
    return results


if __name__ == "__main__":
    print(encode(audit()))
