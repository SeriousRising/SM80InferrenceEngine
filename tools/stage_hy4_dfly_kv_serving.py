"""Seal one same-release DFly2 KV campaign from pinned local W22 artifacts."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "experiments/hy4"
sys.path.insert(0, str(SCRIPTS))
from dfly_kv_archive import COMPONENT_INVENTORY, check, component, digest, read

RUNTIME_TREE = "5b1037489b1b5f74b881072f43afbd8a7301ae15"
RELEASE_SOURCE = "cd6a661999a83813b2f7bf3580b583987d2d131f"
ELF_SHA256 = "9d18382c6f4a1ab672110b6ac8d958da58a36526203a25ed1313405344617363"
GUARD_INVENTORY = "15b9276c3cb5e265a3b6b5fcbe6c32c3b178500292045e568e6d8813ebeaaae0"
LAUNCH = "50f63426747253b284f1b9b2cab5a74785676e288dd0e884ce3ffe1039c819b6"
FLANKS_INVENTORY = "c69e5da424ed41b2eb9ad799695e927e0a056df4d5f38f004987faf87cafe94d"
FLANKS_REPORT = "47f26d31a316c3d6778c84367ccfe88bed3d81082edce01d94cfdfae0c4fe1de"
FLANKS_HANDBACK = "c7a17cc693a969b5cb06801b43456fcd723832befdf879cecdf221d139c67527"
SERIES = "dfly-kv-serving"
JOB = {"kind": "operator", "label": SERIES, "binary": "serve/dfly_kv_serving.py",
       "arguments": ["--run", "@RUN@/serving"], "preflight_args": ["--preflight"],
       "timeout_seconds": 8760, "max_mib": 61440}
PAUSE = JOB["timeout_seconds"] + 765


def pinned(path, pin):
    check(path.is_file() and digest(path) == pin, f"changed W22 input: {path}")
    return path


def copy(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def replace_once(text, old, new):
    check(text.count(old) == 1, "unexpected W22 guard source")
    return text.replace(old, new)


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args], text=True).strip()


def stage(controller, elf, repeat, out):
    operator_revision = git("rev-parse", "HEAD")
    check(git("rev-parse", f"{RELEASE_SOURCE}:runtime") == RUNTIME_TREE and not git("status", "--porcelain"),
          "expected the qualified DFly2 runtime and a clean operator checkout")
    check(not elf.samefile(repeat) and digest(elf) == digest(repeat) == ELF_SHA256 and elf.read_bytes()[:4] == b"\x7fELF",
          "independently built native ELFs differ")
    window = controller / ".local/window"
    original = window / "dfly-kv-backbone/payload"
    raw = window / "continued-qualification/dfly-backbone-component/component-j5_a_asz"
    flank_raw = window / "continued-qualification/flanks-owned-serial-q1/serial-q1-nlz0jjcm"
    guard = window / "packed-consumer-native-final"
    flanks = window / "flanked-serving-qualified-vm5/payload"
    guard_index = read(pinned(guard / "payload/inventory.json", GUARD_INVENTORY))
    flank_index = read(pinned(flanks / "inventory.json", FLANKS_INVENTORY))
    original_index = read(pinned(original / "inventory.json", COMPONENT_INVENTORY))
    qualified = lambda name: pinned(original / name, original_index[name]["sha256"])
    flag_source = read(ROOT / "runtime/src/package/hy4_dfly_kv_v1.json")
    evidence = pinned(flank_raw / "run/flanked-serving-serial-q1/comparison.json", FLANKS_REPORT)
    check(read(evidence)["passed"] is True, "the retained preconnected C2 comparison did not pass")
    pinned(flank_raw / "handoff.json", FLANKS_HANDBACK)
    gate = importlib.util.spec_from_file_location("dfly_component_gate", qualified("component/dfly_gate.py"))
    module = importlib.util.module_from_spec(gate)
    gate.loader.exec_module(module)
    old_incumbent = read(qualified("provenance/w20-incumbent.json"))
    raw_replay = component(raw, module, old_incumbent, read(qualified("component/cases/cases.json"))["cases"])
    out.mkdir(mode=0o700)
    payload, serve = out / "payload", out / "payload/serve"
    for name, item in guard_index.items():
        if item["group"] == "common" and name != "jobs.json":
            copy(pinned(guard / "payload" / name, item["sha256"]), payload / name)
    check((payload / "packed_guard.py").is_file() and (payload / "phase3_clock.py").is_file(),
          "current checked W22 guard assets are incomplete")
    jobs = payload / "jobs.py"
    text = replace_once(jobs.read_text(), '("domains/driver.py", "moe/campaign/serve-triplet.py", "trained/measure.py")',
                        '("serve/dfly_kv_serving.py",)')
    text = replace_once(text, 'if executing and group == "moe-serve":\n'
                        '        pins = read(bundle / "moe/campaign/runtime/src/package/hy4_pins.json")',
                        'if executing and group == "serve":\n'
                        '        pins = read(bundle / "serve/runtime/src/package/hy4_pins.json")')
    jobs.write_text(text)
    write(payload / "jobs.json", {"schema": "hy4-w22-qualification/v1", "series": {
        SERIES: {"group": "serve", "min_pause": PAUSE, "rows": [JOB]}}})
    launcher = pinned(guard / "launch.py", LAUNCH).read_text()
    launcher = replace_once(launcher, '    args = parser.parse_args()\n',
                            '    parser.add_argument("--inventory-sha256", help="approved W22 inventory digest")\n'
                            '    args = parser.parse_args()\n')
    pin_line = '    pin = (ROOT / "inventory.sha256").read_text().split()[0]\n'
    launcher = replace_once(launcher, pin_line, pin_line +
                            '    if args.execute or args.inventory_sha256 is not None:\n'
                            '        if args.inventory_sha256 != pin or pin != jobs.sha(PAYLOAD / "inventory.json"):\n'
                            '            parser.error("approved inventory digest is missing or differs")\n')
    launcher = replace_once(launcher, '    if group == "trained":\n',
                            '    if group == "serve":\n'
                            '        command = [PAYLOAD / "serve/dfly_kv_serving.py", "--replay", run.parent]\n'
                            '    elif group == "trained":\n')
    launcher = replace_once(launcher, "        members = jobs.verify(pin, args.series)\n",
                            '        jobs.require(args.pause_seconds == jobs.table()[args.series]["min_pause"],\n'
                            '                     "approved pause differs from the sealed campaign")\n'
                            "        members = jobs.verify(pin, args.series)\n")
    (out / "launch.py").write_text(launcher)
    for name, item in flank_index.items():
        if not name.startswith("campaign/"):
            continue
        relative = name.removeprefix("campaign/")
        if relative.startswith(("packs/", "dfly/", "tools/", "experiments/")) or relative in (
                "events17.py", "flanks.py", "native_campaign.py", "native_window.py", "report.py"):
            copy(pinned(flanks / name, item["sha256"]), serve / relative)
    for name in ("dfly_kv_serving.py", "dfly_kv_archive.py"):
        copy(SCRIPTS / name, serve / name)
    copy(ROOT / "tools/bench_hy4.py", serve / "tools/bench_hy4.py")
    for name in ("hy4_pins.json", "hy4_ordered_ihc_v1.json", "hy4_index_scores_v1.json",
                 "hy4_ordered_q1_shapes.json", "hy4_dfly_kv_v1.json"):
        package = f"runtime/src/package/{name}"
        check(not git("diff", RELEASE_SOURCE, operator_revision, "--", package),
              f"native package differs from the sealed runtime: {package}")
        copy(ROOT / package, serve / package)
    copy(elf, serve / "sm80-serve")
    for src, dest, key in (
            (qualified("component/project.cubin"), "project.cubin", "cubin_sha256"),
            (raw / "run/component-verdict.json", "component-verdict.json", "component_verdict_sha256"),
            (raw / "handoff.json", "handoff.json", "authenticated_handoff_sha256")):
        copy(pinned(src, flag_source[key]), serve / "candidate" / dest)
    write(out / "archived-component-replay.json", raw_replay)
    old_plan = read(pinned(flanks / "campaign/campaign.json", flank_index["campaign/campaign.json"]["sha256"]))
    argv = old_plan["argv"]
    for flag, value in (("--profile", "A"), ("--prefix-cache", "0")):
        argv[argv.index(flag) + 1] = value
    argv += ["--pp-pipeline"]
    cases = {name: old_plan["cases"][name] for name in ("c1", "c2", "cold32")}
    physical_draws = [row["ids"] for row in raw_replay["proposals"] if row["mode"] == "greedy"][1:]
    check(all([row["proposed_ids"] for row in cases[name][0]["rounds"]["rounds"][:3]] == physical_draws
              for name in ("c1", "cold32")), "serving reference differs from the physically exercised proposals")
    write(serve / "campaign.json", {"schema": "hy4-dfly-kv-w22-plan/v1", "argv": argv, "cases": cases,
                                   "elf_sha256": digest(elf), "backbone_artifacts": old_plan["backbone_artifacts"]})
    archive = out / "source.tar"
    with archive.open("xb") as f:
        subprocess.run(["git", "-C", ROOT, "archive", "--format=tar", RELEASE_SOURCE], stdout=f, check=True)
    check(not git("diff", RELEASE_SOURCE, operator_revision, "--", "runtime/Cargo.lock"), "native Cargo lock differs")
    write(serve / "release.json", {
        "controller_base": git("rev-parse", f"{RELEASE_SOURCE}^"),
        "source_commit": RELEASE_SOURCE, "source_tree": git("rev-parse", f"{RELEASE_SOURCE}^{{tree}}"),
        "operator_source_commit": operator_revision, "operator_source_tree": git("rev-parse", "HEAD^{tree}"),
        "runtime_tree": RUNTIME_TREE,
        "source_tar_sha256": digest(archive), "elf_sha256": digest(elf),
        "reproduced_elf_sha256": digest(repeat), "cargo_lock_sha256": digest(ROOT / "runtime/Cargo.lock"),
        "cargo": subprocess.check_output(["cargo", "--version"], text=True).strip(),
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True).strip(),
        "build": "cargo build --offline --locked --manifest-path runtime/Cargo.toml --release --bin sm80-serve",
        "component_inventory_sha256": COMPONENT_INVENTORY, "guard_inventory_sha256": GUARD_INVENTORY,
        "guard_launcher_sha256": LAUNCH, "flanks_inventory_sha256": FLANKS_INVENTORY,
        "flanks_report_sha256": FLANKS_REPORT, "flanks_handback_sha256": FLANKS_HANDBACK,
        "archived_component_replay_sha256": digest(out / "archived-component-replay.json"),
    })
    inventory = payload / "inventory.json"
    write(inventory, {file.relative_to(payload).as_posix():
                      {"sha256": digest(file), "group": "serve" if file.is_relative_to(serve) else "common",
                       "executable": bool(file.stat().st_mode & 0o100)}
                      for file in sorted(payload.rglob("*")) if file.is_file()})
    (out / "inventory.sha256").write_text(digest(inventory) + "\n")
    print(digest(inventory))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--elf", type=Path, required=True)
    parser.add_argument("--repeat-elf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    stage(args.controller, args.elf, args.repeat_elf, args.out)


if __name__ == "__main__":
    main()
