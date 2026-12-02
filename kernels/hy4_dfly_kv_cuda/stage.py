"""Stage the DFly KV acquisition over the pinned W22 component guard."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from gate import CUBIN, PREFIXES, read, require, sha

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parents[1]
PARENT = "478d82ad8a4fc34fa4b74ed97e12b15360012238"
GUARD = "3e2b7d604b9d05704088f96630618984ff73931401d0ce8d92909d5fc8a6cef6"
INVENTORY = "e422354b0d488b763d3c573e26b9bde1b0deb4289a21ce78079a43af04e95b09"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def write(path, data):
    with path.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")


def stage(controller, binary, compiled, output):
    guard = controller / "window/dfly-proposal/component-window"
    inventory = guard / "payload/inventory.json"
    require(sha(guard / "launch.py") == GUARD and sha(inventory) == INVENTORY,
            "retained W22 guard does not match")
    require(sha(compiled / "project.cubin") == CUBIN, "candidate CUDA image does not match")
    require(git("rev-parse", "HEAD^") == PARENT and not git("status", "--porcelain"),
            "stage from the clean candidate commit on the named parent")
    output.mkdir(mode=0o700)
    payload = output / "payload"
    component = payload / "component"
    for name, member in read(inventory).items():
        if member["group"] == "common" or (
            name.startswith(("component/cases/", "component/pack/"))
            or name in ("component/dfly2.ref.qep", "component/verify_receipt.py",
                        "component/provenance/w17-cuda-profile.jsonl",
                        "component/provenance/w17-release.json")
        ):
            src = guard / "payload" / name
            require(src.resolve() == src and sha(src) == member["sha256"], f"guard member differs: {name}")
            dest = payload / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
    shutil.copy2(guard / "launch.py", output)
    cold = controller / "hillclimb-hy4/w12-numerics/merged-profile-a/cold"
    for prefix in PREFIXES[1:]:
        shutil.copy2(cold / f"{prefix}.safetensors", component / "cases")
    shutil.copy2(SOURCE / "gate.py", component / "dfly_gate.py")
    shutil.copy2(binary, component / "resident-test")
    for name in ("project.cubin", "ptxas.log", "project.resources", "project.sass", "control.sass", "toolchain.json"):
        shutil.copy2(compiled / name, component / "provenance")
    shutil.copy2(compiled / "project.cubin", component)
    shutil.copy2(SOURCE / "project.cu", component / "provenance")

    capture = controller / ("window/continued-qualification/coarse-c1-serving/serving-0mhxzj30"
                            "/run/serving/serial-k5-phases")
    phase_evidence = {
        capture / "phases.jsonl": "4d8bb4f5b316f92816252750b87b26f992c68c18a39005746943728e97b3e24f",
        capture / "rounds.jsonl": "e675e2725c133ef9c3aa392a9f110441893c450473ca362ae629c9768215cb04",
        capture / "join.json": "d5fd2835ab10c5789117502607c894147ba986404297ceec7ce02086576b8c57",
        controller / "hillclimb-hy4/continued-evidence/coarse-c1-replay.json":
            "65755fac775c84ea6ee517ebfd9a31541ef68e9f02993b16c71f8988d914612b",
    }
    for src, pin in phase_evidence.items():
        require(sha(src) == pin, f"W22 evidence differs: {src.name}")
        shutil.copy2(src, component / "provenance")
    ordered = controller / "window/w20-staging-first-draft/gates-20/ordered/provenance"
    for name in ("ordered-bf16-cases.json", "ordered-bf16-raw-parity.json", "ordered-bf16-alternating-events.json"):
        shutil.copy2(ordered / name, component / "provenance")

    jobs = read(guard / "payload/jobs.json")
    row, = jobs["series"]["component"]["rows"]
    row["label"] = "dfly-kv"
    (payload / "jobs.json").unlink()
    write(payload / "jobs.json", jobs)
    write(component / "provenance/release.json", {
        "schema": "hy4-dfly-kv-release/v1", "parent": PARENT, "source": git("rev-parse", "HEAD"),
        "source_tree": git("rev-parse", "HEAD^{tree}"), "cuda_toolchain": "12.9.86",
        "candidate_cubin_sha256": CUBIN, "resident_test_sha256": sha(binary),
        "cargo_lock_sha256": sha(REPO / "runtime/Cargo.lock"),
        "upstream_guard_sha256": GUARD, "upstream_inventory_sha256": INVENTORY,
        "extra_persistent_tensor_bytes": 0, "peak_extra_gate_device_bytes": (40 * 14336 + 64) * 2,
    })
    staged = payload / "inventory.json"
    write(staged, {
        str(p.relative_to(payload)): {
            "sha256": sha(p), "group": "component" if p.is_relative_to(component) else "common",
            "executable": bool(p.stat().st_mode & 0o100)
        } for p in sorted(payload.rglob("*")) if p.is_file()
    })
    pin = sha(staged)
    (output / "inventory.sha256").write_text(f"{pin}  payload/inventory.json\n")
    for path in sorted(output.rglob("*"), reverse=True):
        path.chmod(path.stat().st_mode & ~0o222)
    output.chmod(output.stat().st_mode & ~0o222)
    return pin


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controller", "binary", "compiled", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(stage(args.controller.resolve(), args.binary.resolve(), args.compiled.resolve(), args.output.resolve()))
