#!/usr/bin/env python3
"""Build a fresh private W17 controller bundle for the original sampled Profile B cells."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import bench_hy4 as bench


GROUPED = "window/grouped-domains-v4"
GROUPED_INVENTORY = "f59f08bd6bae82101a76b15d67ec75ed3df4d56e8389ed50ed02444bd4fb7998"
GROUPED_MATRIX = "4e77a4e6dd70de7d4746f18035e4b8e1171476bfdc4094a168a8e350649c6aea"
ORIGINAL_MATRIX = "71bdc81a914fb27d95323e60a9546f43d6f9f8dfe2dd5f01077bc93c387357f7"
B_INVENTORY = "cfba34d62267c04e71dc1c5943ace49e78588e116d1f01ed76b13520960af59b"
B_MATRIX = "dc3828ed7c0315153eb1fbeafa7088eda6d6598318ca9934a899f9d2817f23c6"
ORIGINAL = "provenance/domains/phase3-original-matrix.json"
ELF = "7292a227186d07c69d37c88e4549d1eb3530a4094102464dd883bf346a768418"
LAUNCH = "b8ee5bc8ccf8c1b16f018ba5b9cc638fe9fab9f9b8480c22684e9041b008e096"
SEED = 17
MODE = "t06"
B_CELLS = ("c1-t06", "c1-to-c4-t06", "c8-t06", "c16-t06")
B_SELECTIONS = {
    f"phase3-b{suffix}-t06-k{k}": (k, cells)
    for k in (0, 5)
    for suffix, cells in (("", B_CELLS), ("-c1-c4", B_CELLS[:2]), ("-c8-c16", B_CELLS[2:]))
}


def encode(data):
    return (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def write(path, data):
    with path.open("xb") as stream:
        stream.write(encode(data))


def checked(root, name, pin):
    path = root / name
    bench.require(path.resolve() == path and path.is_relative_to(root)
                  and bench.file_digest(path) == pin, f"changed or missing frozen file: {name}")
    return path


def grouped_inventory(root):
    path = checked(root, "payload/inventory.json", GROUPED_INVENTORY)
    return bench.read_json(path)


def original_cells(profile, k=0):
    return {cell.name: cell for cell in bench.matrix(profile, k)}


def exact_work(codec, profile, cell):
    waves = []
    for rep in range(bench.MIN_REPS):
        calls = []
        for lane in range(cell.lanes):
            prompt = bench.prepare(codec, cell, bench.PROFILES[profile][0], rep, lane, SEED)
            body = bench.wire_body(bench.SERVED_ID, prompt.text, bench.generation(cell, SEED + rep*16 + lane))
            calls.append({"body": body, "request_sha256": bench.sha(bench.wire_bytes(body)),
                          "input_tokens": len(prompt.ids), "prompt_ids_sha256": bench.ids_digest(prompt.ids),
                          "answer_kind": prompt.answer_kind, "expected_answer": prompt.expected, "repetition": rep,
                          "lane": lane, "phase": "single", "cached_tokens": prompt.expected_cached,
                          "needle_token_index": prompt.needle_token, "max_tokens": cell.max_tokens,
                          "reserve_tokens": {str(k): bench.verify_reserve(k, cell.max_tokens) for k in (0, 5)}})
        waves.append([calls])
    return {"profiles": [profile], "spec": asdict(cell), "prefix_entries": 0,
            "request_timeout": 900, "transition": cell.kind == "transition", "waves": waves}


def build(root, codec, dest):
    inventory = grouped_inventory(root)
    payload = root / "payload"
    base = bench.read_json(checked(payload, "domains/matrix.json", GROUPED_MATRIX))
    original = bench.read_json(checked(payload, ORIGINAL, ORIGINAL_MATRIX))
    bench.require(original["elf_sha256"] == base["elf_sha256"] == ELF, "original Phase 3 ELF differs")
    launch = checked(root, "launch.py", LAUNCH)
    works = {name: exact_work(codec, "B", cell) for name, cell in original_cells("B").items()
             if cell.kind in ("concurrent", "transition") and cell.sampling == MODE}
    bench.require(tuple(works) == B_CELLS, "original Profile B matrix changed")
    dest.mkdir(mode=0o700)
    shutil.copy2(launch, dest / "launch.py")
    to = dest / "payload"
    replaced = {"jobs.json", "domains/matrix.json", "domains/matrix.sha256"}
    members = {}
    for name, entry in inventory.items():
        if entry["group"] not in ("common", "domains") or name in replaced or name.startswith("domains/bodies/"):
            continue
        source = checked(payload, name, entry["sha256"])
        target = to / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        members[name] = entry

    files = {name: pin for name, pin in base["files"].items() if not name.startswith("bodies/")}
    for name, work in works.items():
        path = f"bodies/{name}.json"
        target = to / "domains" / path
        target.parent.mkdir(exist_ok=True)
        write(target, work)
        files[path] = bench.file_digest(target)

    stages = {}
    for selection, (k, cells) in B_SELECTIONS.items():
        policy = bench.launch_verification(k, "serial-q1" if k else None)
        stages[selection] = [{"id": f"01-b-{policy}-off", "profile": "B", "policy": policy,
                              "k": k, "mode": "off", "workloads": list(cells)}]
    argv = list(base["argv"])
    # The guarded leg path includes the acquisition UUID even when a selection is repeated.
    argv[argv.index("--instance-id") + 1] = "@LEG@"
    matrix = {**base, "derived_from": GROUPED_MATRIX, "argv": argv, "files": files, "selections": stages,
              "workloads": list(works), "original_phase3_sha256": ORIGINAL_MATRIX, "seed": SEED}
    write(to / "domains/matrix.json", matrix)
    matrix_pin = bench.file_digest(to / "domains/matrix.json")
    (to / "domains/matrix.sha256").write_text(matrix_pin + "  matrix.json\n")
    jobs = bench.read_json(checked(payload, "jobs.json", inventory["jobs.json"]["sha256"]))
    template = jobs["series"]["normal-c1-to-c4-k0"]["rows"][0]
    series = {}
    for select, (_, cells) in B_SELECTIONS.items():
        label = "hy4-" + select
        argv = ["--plan", "@BUNDLE@/domains/matrix.json", "--plan-sha256", matrix_pin,
                "--select", select, "--run", "@RUN@/" + label]
        cap = matrix["startup_timeout"] + bench.MIN_REPS * sum(
            works[name]["request_timeout"] + 180 for name in cells) + 120
        series[select] = {"group": "domains", "rows": [
            {**template, "label": label, "arguments": argv, "timeout_seconds": cap}]}
    write(to / "jobs.json", {"schema": jobs["schema"], "series": series})
    for name in sorted(replaced | {f"domains/bodies/{name}.json" for name in works}):
        members[name] = {"sha256": bench.file_digest(to / name), "executable": False,
                         "group": "common" if name == "jobs.json" else "domains"}
    write(to / "inventory.json", dict(sorted(members.items())))
    pin = bench.file_digest(to / "inventory.json")
    bench.require(pin == B_INVENTORY and matrix_pin == B_MATRIX,
                  "generated B wire, matrix or inventory differs from its approved pins")
    (dest / "inventory.sha256").write_text(pin + "  payload/inventory.json\n")
    return pin


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    archive = args.archive_root.resolve()
    dest = args.output.resolve()
    os.umask(0o077)
    pin = build(archive / GROUPED, bench.Codec(archive / "hy4-serve-language"), dest)
    print(f"Profile B inventory SHA-256 {pin}")
    return subprocess.run([sys.executable, "-B", str(dest / "launch.py"), "--desktop-root", str(archive.parent)],
                          check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
