#!/usr/bin/env python3
"""Stage the C1 v2 observer over the exact original W22 guarded payload."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


BASE = "8cbf2775bbd980cf17526455c4de7b25ca20cc16"
V1_INVENTORY = "54bd208f155b7879f8547090b9304ae894deabf73a565463e669ce9c63ddaf7b"
LAUNCHER = "3d19cdbc9c06ad36e450323069b09f023186946a6f9ef2e0baa241d0bbcd830f"
SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parents[2]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def require(condition, error):
    if not condition:
        raise ValueError(error)


def seal(original, output, binary, reproduction, rustc, cargo):
    launcher = original / "launch.py"
    old_payload = (original / "payload").resolve()
    old_inventory = old_payload / "inventory.json"
    require(sha(launcher) == LAUNCHER and sha(old_inventory) == V1_INVENTORY, "original W22 stage differs")
    inventory = json.loads(old_inventory.read_bytes())
    for name, member in inventory.items():
        path = old_payload / name
        require(path == path.resolve() and path.is_relative_to(old_payload)
                and sha(path) == member["sha256"]
                and bool(path.stat().st_mode & 0o100) == member["executable"],
                f"original W22 member differs: {name}")
    executable_digest = sha(binary)
    require(not binary.samefile(reproduction) and executable_digest == sha(reproduction),
            "independent offline ELF hashes differ")
    revision = git("rev-parse", "HEAD")
    require(git("merge-base", BASE, revision) == BASE
            and not git("status", "--porcelain", "--", "runtime", "tools/bench_hy4.py", str(SOURCE)),
            "seal from a clean, committed C1 revision")
    output.mkdir(mode=0o700)
    payload = output / "payload"
    for name in inventory:
        destination = payload / name
        destination.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(old_payload / name, destination)
    shutil.copy2(launcher, output / "launch.py")
    serve = payload / "serve"
    old = serve / "provenance/native-release.json"
    old.rename(old.with_name("v1-native-release.json"))
    for source, name in ((SOURCE / "run.py", "followup.py"), (SOURCE / "read_phases.py", "read_phases.py"),
                         (SOURCE / "http_clock.py", "http_clock.py"), (REPO / "tools/bench_hy4.py", "tools/bench_hy4.py"),
                         (binary, "sm80-serve")):
        shutil.copy2(source, serve / name)
    subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "--no-backup-if-mismatch", "-p0",
                    "-i", str(SOURCE / "operations.patch")], cwd=serve, check=True)
    campaign = serve / "campaign.json"
    plan = json.loads(campaign.read_bytes())
    plan["elf_sha256"] = executable_digest
    campaign.unlink()
    write(campaign, plan)
    write(old, {
        "source_revision": revision, "source_tree": git("rev-parse", "HEAD^{tree}"),
        "v1_source_revision": BASE, "v1_inventory_sha256": V1_INVENTORY,
        "launcher_sha256": LAUNCHER, "binary_sha256": executable_digest,
        "cargo_lock_sha256": sha(REPO / "runtime/Cargo.lock"),
        "command": "cargo build --locked --offline --manifest-path runtime/Cargo.toml --release --bin sm80-serve",
        "rustc": subprocess.check_output([rustc, "-Vv"], text=True),
        "cargo": subprocess.check_output([cargo, "--version"], text=True).strip(),
        "bench_sha256": sha(serve / "tools/bench_hy4.py"),
        "independent_target_elf_sha256": [executable_digest, sha(reproduction)],
    })
    write(payload / "inventory.json", {
        str(path.relative_to(payload)): {
            "sha256": sha(path), "group": "serve" if path.is_relative_to(serve) else "common",
            "executable": bool(path.stat().st_mode & 0o100),
        }
        for path in sorted(payload.rglob("*")) if path.is_file()
    })
    pin = sha(payload / "inventory.json")
    (output / "inventory.sha256").write_text(f"{pin}  payload/inventory.json\n")
    for path in sorted(output.rglob("*"), reverse=True):
        path.chmod(path.stat().st_mode & ~0o222)
    output.chmod(output.stat().st_mode & ~0o222)
    return pin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "output", "binary", "reproduction"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rustc", default="rustc")
    parser.add_argument("--cargo", default="cargo")
    args = parser.parse_args()
    print(seal(args.original, args.output, args.binary, args.reproduction, args.rustc, args.cargo))


if __name__ == "__main__":
    main()
