#!/usr/bin/env python3
"""Build a fresh private W17 controller bundle for original Profile B concurrency cells."""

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
B_EXTENDED_INVENTORY = "54b6ef33bf78866492f006fb787db18059c2363582738019f1e8429bee98b7ec"
B_EXTENDED_MATRIX = "54a612f75e9b2ac47f3047774dfb1d315518adb6b87083ff671985d6bba0de96"
B_LEGACY_INVENTORY = "e6674984903c8726e5b8d47ed41cc7cfe902d1494cd33a4f4e82ad331a603a1f"
B_LEGACY_MATRIX = "c48c3514379b2ed5e27e3eab9bd01015ab25ca0ab79bbd8018107ca2902294b0"
GROUPED_CLOCK = "window/grouped-domains-v5-clock"
GROUPED_CLOCK_INVENTORY = "3d82cc0f10a8880ea2a6ab493ea421197ee0160d9d464b3e22ef29f5d8325b76"
CLOCK_PINS = {
    GROUPED_INVENTORY: GROUPED_CLOCK_INVENTORY,
    B_INVENTORY: "1da6dd466fed9078a9a46011a072b462a0b0510eb7ea469b068180b36b83f357",
    B_EXTENDED_INVENTORY: "107598649913d55d35bd1dea010e356009e5cc54089d8b5a790dab7aa2fda4d3",
}
B_PINS = {B_INVENTORY: B_MATRIX, B_EXTENDED_INVENTORY: B_EXTENDED_MATRIX,
          B_LEGACY_INVENTORY: B_LEGACY_MATRIX, CLOCK_PINS[B_INVENTORY]: B_MATRIX,
          CLOCK_PINS[B_EXTENDED_INVENTORY]: B_EXTENDED_MATRIX}
B_WIDTHS = ("c1", "c1-to-c4", "c8", "c16")
HISTORICAL_CPU_ATTEMPT = "w16-cpu-reference/attempt-02.receipt.json"
HISTORICAL_CPU_PIN = "beec89fb2057c2f644ee620bc9a757405c1e57c3508d30043cf9589fc3a97be8"


def selections(modes):
    for mode in modes:
        cells = tuple(f"{width}-{mode}" for width in B_WIDTHS)
        groups = [("", cells), ("-c1-c4", cells[:2]), ("-c8-c16", cells[2:])]
        if mode != "t06":
            groups.extend((f"-{width}", (cell,)) for width, cell in zip(B_WIDTHS, cells, strict=True))
        for k in (0, 5):
            for suffix, selection in groups:
                yield f"phase3-b{suffix}-{mode}-k{k}", (k, selection)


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


def greedy_cases(works):
    cases = {}
    for name, work in works.items():
        if work["spec"]["sampling"] != "greedy":
            continue
        for (calls,) in work["waves"]:
            for call in calls:
                key = bench.reference_key({"prompt_ids_sha256": call["prompt_ids_sha256"], "parameters": call["body"]})
                bench.require(key not in cases, "duplicate original Profile B greedy prompt")
                cases[key] = (name, call)
    return cases


def cpu_prepared(codec, spec, call, k=0):
    params = {key: value for key, value in call["body"].items() if key not in ("model", "messages")}
    text = call["body"]["messages"][0]["content"]
    ids = codec.encode(codec.render(text))
    digest = bench.ids_digest(ids)
    bench.require(len(ids) == call["input_tokens"] and digest == call["prompt_ids_sha256"],
                  "CPU preparation differs from the pinned wire tokenization")
    return {"checkpoint": [bench.MODEL, bench.REVISION], "tokenizer": [bench.TOKENIZER, bench.TOKENIZER_REV],
            "cell": spec, "rep": call["repetition"], "lane": call["lane"], "parameters": params,
            "k": k, "verify_reserve_tokens": call["reserve_tokens"][str(k)],
            "reference_key": bench.reference_key({"prompt_ids_sha256": digest, "parameters": params}),
            "prompt_ids_sha256": digest, "input_tokens": len(ids), "prompt_ids": ids, "prompt": text,
            "needle_token_index": call["needle_token_index"], "expected_cached_tokens": call["cached_tokens"]}


def historical_snapshot(archive, codec, works):
    historical = bench.read_json(checked(archive, HISTORICAL_CPU_ATTEMPT, HISTORICAL_CPU_PIN))
    planned = greedy_cases(works)
    cases, replies, pins = {}, {}, {}
    for row in historical["cases"]:
        key = row["reference_key"]
        if key not in planned:
            continue
        name, call = planned[key]
        pin = row["case_receipt"]["sha256"]
        seal = bench.read_json(checked(archive, f"w16-cpu-reference/reference.cases/{key}.json", pin))
        case = seal["case"]
        prepared = checked(archive, f"w16-cpu-reference/prepared/B-{call['repetition']}.json",
                           case["prepared"]["sha256"])
        bench.require(bench.read_json(prepared) == cpu_prepared(codec, works[name]["spec"], call, k=5)
                      and row["status"] == "verified" and all(row[k] == value for k, value in case.items()),
                      "historical CPU generation differs from the original Profile B wire")
        ids = cases[key] = bench.token_ids(case["generated_ids"])
        replies[key] = {"utf8_sha256": bench.sha(codec.bpe.decode(ids, skip_special_tokens=True).encode("utf-8")),
                        "finish_reason": case["finish_reason"]}
        pins[key] = pin
    return {"schema": "hy4-greedy-replies/v2", "checkpoint": [bench.MODEL, bench.REVISION],
            "tokenizer": [bench.TOKENIZER, bench.TOKENIZER_REV], "target_head": "native-bf16",
            "source": f"{historical['method']} (sealed cases from receipt SHA-256 {HISTORICAL_CPU_PIN})",
            "receipt_sha256": HISTORICAL_CPU_PIN, "weight_evidence_sha256": historical["oracle"]["weight_evidence_sha256"],
            "cases": cases, "replies": replies, "case_receipts": pins}


def stage_cpu_inputs(dest, codec, works, matrix_pin, pins):
    directory = dest / "cpu/prepared"
    directory.mkdir(parents=True)
    cases = {}
    for key, (name, call) in greedy_cases(works).items():
        path = directory / f"{key}.json"
        write(path, cpu_prepared(codec, works[name]["spec"], call))
        cases[key] = {"cell": name, "repetition": call["repetition"], "lane": call["lane"], "domain": call["answer_kind"],
                      "request_sha256": call["request_sha256"], "prepared_sha256": bench.file_digest(path),
                      "historical_case_sha256": pins.get(key)}
    write(directory.parent / "inputs.json", {"matrix_sha256": matrix_pin, "policies": [0, 5], "cases": cases,
                                            "historical_attempt_sha256": HISTORICAL_CPU_PIN,
                                            "missing_reference_keys": sorted(cases.keys() - pins.keys())})


def build(root, codec, dest, *, extended=False):
    inventory = grouped_inventory(root)
    payload = root / "payload"
    base = bench.read_json(checked(payload, "domains/matrix.json", GROUPED_MATRIX))
    original = bench.read_json(checked(payload, ORIGINAL, ORIGINAL_MATRIX))
    bench.require(original["elf_sha256"] == base["elf_sha256"] == ELF, "original Phase 3 ELF differs")
    launch = checked(root, "launch.py", LAUNCH)
    modes = ("greedy", "t09") if extended else ("t06",)
    selected = dict(selections(modes))
    works = {name: exact_work(codec, "B", cell) for name, cell in original_cells("B").items()
             if cell.kind in ("concurrent", "transition") and cell.sampling in modes}
    bench.require(tuple(works) == tuple(f"{width}-{mode}" for width in B_WIDTHS for mode in modes)
                  and all(original_cells("B", 5)[name] == original_cells("B")[name] for name in works),
                  "original Profile B matrix changed")
    dest.mkdir(mode=0o700)
    shutil.copy2(launch, dest / "launch.py")
    to = dest / "payload"
    replaced = {"jobs.json", "domains/matrix.json", "domains/matrix.sha256"}
    members = {}
    for name, entry in inventory.items():
        if entry["group"] not in ("common", "domains") or name in replaced or name.startswith("domains/bodies/"):
            continue
        if extended and name == "domains/reference.json":
            continue
        source = checked(payload, name, entry["sha256"])
        target = to / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        members[name] = entry

    files = {name: pin for name, pin in base["files"].items()
             if not name.startswith("bodies/") and not (extended and name == "reference.json")}
    for name, work in works.items():
        path = f"bodies/{name}.json"
        target = to / "domains" / path
        target.parent.mkdir(exist_ok=True)
        write(target, work)
        files[path] = bench.file_digest(target)
    if extended:
        snapshot = historical_snapshot(root.parents[1], codec, works)
        target = to / "domains/reference.json"
        write(target, snapshot)
        files["reference.json"] = bench.file_digest(target)
        replaced.add("domains/reference.json")

    stages = {}
    for selection, (k, cells) in selected.items():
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
    for select, (_, cells) in selected.items():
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
    expected = (B_EXTENDED_INVENTORY, B_EXTENDED_MATRIX) if extended else (B_INVENTORY, B_MATRIX)
    bench.require((pin, matrix_pin) == expected,
                  f"generated B wire, matrix or inventory differs from its approved pins: {pin}, {matrix_pin}")
    (dest / "inventory.sha256").write_text(pin + "  payload/inventory.json\n")
    if extended:
        stage_cpu_inputs(dest, codec, works, matrix_pin, snapshot["case_receipts"])
    return pin


def add_guard_clock(root, dest):
    """Derive an acquisition package while retaining the original W17 plan and ELF."""
    payload = root / "payload"
    original = bench.file_digest(payload / "inventory.json")
    bench.require(original in (B_EXTENDED_INVENTORY, B_INVENTORY, GROUPED_INVENTORY),
                  "expected a released Profile B or grouped acquisition")
    members = bench.read_json(checked(payload, "inventory.json", original))
    dest.mkdir(mode=0o700)
    shutil.copy2(checked(root, "launch.py", LAUNCH), dest / "launch.py")
    to = dest / "payload"
    for name, entry in members.items():
        source = checked(payload, name, entry["sha256"])
        target = to / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name == "remote.py":
            text = source.read_text()
            for old, new in (("import roster\n", "import roster\nfrom phase3_clock import timestamp\n"),
                             ('"started_utc": guard.utc()', '**timestamp("started_utc")'),
                             ('"finished_utc": guard.utc()', '**timestamp("finished_utc")')):
                bench.require(old in text, "unexpected W22 guard timestamp writer")
                text = text.replace(old, new)
            target.write_text(text)
            shutil.copymode(source, target)
            entry["sha256"] = bench.file_digest(target)
        else:
            shutil.copy2(source, target)
    helper = to / "phase3_clock.py"
    shutil.copy2(Path(__file__).resolve().parents[1] / "experiments/hy4/phase3_clock.py", helper)
    members[helper.name] = {"sha256": bench.file_digest(helper), "executable": False, "group": "common"}
    write(to / "inventory.json", dict(sorted(members.items())))
    pin = bench.file_digest(to / "inventory.json")
    bench.require(pin == CLOCK_PINS[original], "guest clock package does not reproduce its release")
    (dest / "inventory.sha256").write_text(pin + "  payload/inventory.json\n")
    return pin


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extended", action="store_true", help="stage original greedy and temperature 0.9 cells")
    parser.add_argument("--clock-source", type=Path, help="add guest clock brackets to an existing original package")
    args = parser.parse_args(argv)
    archive = args.archive_root.resolve()
    dest = args.output.resolve()
    os.umask(0o077)
    if args.clock_source:
        pin = add_guard_clock(args.clock_source.resolve(), dest)
    else:
        pin = build(archive / GROUPED, bench.Codec(archive / "hy4-serve-language"), dest, extended=args.extended)
    print(f"Profile B inventory SHA-256 {pin}")
    return subprocess.run([sys.executable, "-B", str(dest / "launch.py"), "--desktop-root", str(archive.parent)],
                          check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
