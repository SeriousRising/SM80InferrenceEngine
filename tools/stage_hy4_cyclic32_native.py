"""Stage the released cyclic32 image and native HTTP triplet with the shared W22 guard."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/hy4"))
from cyclic32_evidence import CANDIDATE, CONTROL_SHA, CUBIN_SHA, LOG_SHA, MANIFEST_SHA, PREFLIGHT_SHA, SEAL, summarize

NATIVE = "8220b40817799500b814ac88e6aa0910fadfa20b212f0690b25b11478e90eed1"
COMPONENT = "6be2e403d328037df6b17b4ae870a6f71cc11f8f9813398fcfac39c9325440ae"
LAUNCH = "ec639aaa0e9cc5c936b91053097e34807288ce1dd845fe247c690f3529f6757a"
W19_PLAN = "34f39662dd376f1cca28d5ea4f3420ad72abf20a739d74233112177f8c6b06ae"
W12_MANIFEST = "1ace654eaab63b93b853e44ec9e7e39cb1ac87e709f47fc3958e7b137f530ff6"
SAMPLED = "d38c04dd40a737a91db2e7f2be5d800d8474444312f795880647e5081c9f131b"
GEOMETRY = [dict(past=13952, rows=rows, heads=32) for rows in (48, 64)]
HTTP_CAPS = {"14K-50": 19_350, "81K-50": 46_350}
COMPONENT_CAP = 1800
RESTORE_SECONDS = 765
CUBIN = "cyclic32-593c9f64761717fd.cubin"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pinned(path, sha):
    if digest(path) != sha:
        raise ValueError(f"archive digest differs: {path}")
    return path


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def copy(src, dest, sha=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pinned(src, sha) if sha else src, dest)


def trained_geometry(trace):
    terminal = trace["prefill_forwards"][-1]
    if (trace["prefill_step_rows"] != [64] * 218 + [48]
            or len(trace["ordered_projection_prefill"]["shapes"]) != 80
            or (terminal["past"], terminal["rows"], terminal["head"]) != (13952, 48, "last")):
        raise ValueError("trained 14K launch geometry or W19 mode differs")
    ranks = []
    for expected_rank, rank in enumerate(terminal["kv_diagnostic"]):
        if (rank["rank"], rank["ticket"], rank["absolute_start"]) != (expected_rank, terminal["ticket"], 13952):
            raise ValueError("trained slab ownership differs")
        indexed = [layer for layer in rank["layers"] if layer["indexed"]]
        unions = [[], []]
        for layer in indexed:
            for i, slab in enumerate(layer["slabs"]):
                if (slab["rows"], slab["capacity"], slab["head_stripes"], slab["query_output_alias"]) != (
                        (32, 13984, 8, True) if i == 0 else (16, 14000, 8, True)):
                    raise ValueError("trained indexed stripe geometry differs")
                unions[i].append(slab["union_len"])
        ranks.append(dict(rank=expected_rank, layers=[layer["layer"] for layer in indexed],
                          unions_by_slab=unions, expected_launches=16 * len(indexed)))
    if [r["expected_launches"] for r in ranks] != [112, 80]:
        raise ValueError("trained split-22 indexed layer ownership differs")
    return dict(ticket_start=13952, rows=48, ranks=ranks, sampled_trace_sha256=SAMPLED)


def stage(controller, elf, repeat_elf, source, out):
    if elf == repeat_elf or digest(elf) != digest(repeat_elf):
        raise ValueError("independent release ELF builds differ")
    if elf.read_bytes()[:4] != b"\x7fELF":
        raise ValueError("expected a native serving ELF")
    window = controller / ".local/window"
    native = window / "trained-kv-qualified80-v2"
    component = window / "cyclic32-v4/payload"
    control = native / "payload"
    original = read(pinned(control / "trained/campaign.json", W19_PLAN))
    ni = read(pinned(control / "inventory.json", NATIVE))
    ci = read(pinned(component / "inventory.json", COMPONENT))
    raw = window / "continued-qualification/cyclic-retry-cyclic32/cyclic32-ukqcca3o/run/cyclic32.log"
    evidence = summarize(pinned(raw, LOG_SHA))
    history = window / "continued-qualification/trained-kv-owned-14K-50/14K-50-7xsvy5l9/run/trained"
    trained = trained_geometry(read(pinned(history / "sampled/14K-50/rounds.jsonl", SAMPLED)))
    prior = {
        "14K-50": (history / "normal/14K-50/rounds.jsonl",
                   "0056dbc8fdebbbe465b6ab7936e8c6c9321d5a2a71a3be624c3bda3dc5616241"),
        "cold32": (history / "normal/cold32/rounds.jsonl",
                   "6bd5c54c5a0e2ce36bfda699d7bc01c680d6187e942ee21dfa680d0891a1c221"),
        "81K-50": (window / "w21-long/physical-81k-from-calibration/receipts"
                   / "physical-81k-from-calibration-ae6abe479fa0.nijx7G1F/w21-long/81K-50/rounds.jsonl",
                   "48e4978de319011a90e062b701fffc933818d6f9338adf1a59a0ab35dec29ccd"),
    }
    out.mkdir(mode=0o700, parents=True)
    payload = out / "payload"
    campaign = payload / "trained"
    copy(native / f"controller-launch-{LAUNCH[:16]}.py", out / "launch.py", LAUNCH)
    (out / "launch.py").chmod(0o700)
    for name, member in ni.items():
        if member["group"] == "common" and name != "jobs.json":
            copy(control / name, payload / name, member["sha256"])
    for name, member in ci.items():
        if member["group"] == "cyclic32" and (name.startswith("cyclic32/") or name == "run_cyclic.py"):
            copy(component / name, payload / name, member["sha256"])
    pinned(payload / "cyclic32/inventory.json", SEAL)
    for name, sha in original["files"].items():
        if name.startswith(("packs/", "projection/", "dfly/", "tools/", "runtime/")) or name in {
                "allowlist.json", "long21.py", "native_campaign.py", "native_window.py",
                "provenance/w17-cold32-rounds.jsonl", "workloads/cold32-request.json",
                "workloads/cold32-independent.json", *(original["requests"][k] for k in HTTP_CAPS)}:
            copy(control / "trained" / name, campaign / name, sha)
    copy(control / "trained/measure.py", campaign / "trained_kv_helpers.py", original["files"]["measure.py"])
    for name, (src, sha) in prior.items():
        copy(src, campaign / f"provenance/{name}-rounds.jsonl", sha)
    copy(history / "sampled/14K-50/rounds.jsonl", campaign / "provenance/14K-trained-shapes.jsonl", SAMPLED)
    copy(raw, campaign / "provenance/cyclic32.log", LOG_SHA)
    copy(raw.with_name("cyclic32-preflight.log"), campaign / "provenance/cyclic32-preflight.log", PREFLIGHT_SHA)
    write(campaign / "provenance/component-medians.json", evidence)
    write(campaign / "provenance/trained-geometry.json", trained)
    copy(payload / "cyclic32/candidate-manifest.json", campaign / "candidate/manifest.json", MANIFEST_SHA)
    copy(payload / f"cyclic32/{CUBIN}", campaign / f"candidate/{CUBIN}", CUBIN_SHA)
    pinned(campaign / "packs/prefill_reuse_kv/manifest.json", W12_MANIFEST)
    pinned(campaign / f"packs/prefill_reuse_kv/reuse-kv-{CONTROL_SHA[:16]}.cubin", CONTROL_SHA)
    copy(ROOT / "experiments/hy4/cyclic32_evidence.py", campaign / "cyclic32_evidence.py")
    copy(ROOT / "experiments/hy4/cyclic32_serving.py", campaign / "measure.py")
    copy(source, campaign / "provenance/native-source.tar")
    copy(elf, campaign / "sm80-serve")
    (campaign / "sm80-serve").chmod(0o700)
    selection = dict(abi="hy4-reuse-project-cyclic32/v1", architecture="sm_80", entry=CANDIDATE,
                     scope="ordinary_indexed_prefill", manifest_sha256=MANIFEST_SHA, cubin_sha256=CUBIN_SHA,
                     component_log_sha256=LOG_SHA, control_manifest_sha256=W12_MANIFEST,
                     control_cubin_sha256=CONTROL_SHA, geometry=GEOMETRY, extra_tensor_workspace_bytes_per_rank=[0, 0])
    write(campaign / "campaign.json", dict(
        schema="hy4-cyclic32-http/v1", argv=original["argv"], elf_sha256=digest(elf),
        requests={k: original["requests"][k] for k in HTTP_CAPS}, selection=selection,
        files={p.relative_to(campaign).as_posix(): digest(p) for p in sorted(campaign.rglob("*")) if p.is_file()},
        release={"source_tar_sha256": digest(source), "identical_elf_builds": 2, "w19_plan_sha256": W19_PLAN},
    ))
    plan = digest(campaign / "campaign.json")
    flanks = [dict(kind="operator", label=f"cyclic32-component-{leg}", binary="run_cyclic.py",
                   arguments=["--bundle", "@BUNDLE@/cyclic32", "--seal", SEAL],
                   timeout_seconds=COMPONENT_CAP, max_mib=16384) for leg in ("before", "after")]
    jobs = {"schema": "hy4-w22-qualification/v1", "series": {}}
    for case, cap in HTTP_CAPS.items():
        job = dict(kind="operator", label="trained-kv", binary="trained/measure.py",
                   arguments=["--case", case, "--plan-sha256", plan, "--run", "@RUN@/trained"],
                   preflight_args=["--preflight"], timeout_seconds=cap)
        jobs["series"][case] = dict(group="trained", plan_sha256=plan, rows=[flanks[0], job, flanks[1]],
                                    min_pause=cap + 2 * COMPONENT_CAP + RESTORE_SECONDS)
    write(payload / "jobs.json", jobs)
    files = {}
    for path in sorted(payload.rglob("*")):
        if path.is_file():
            name = path.relative_to(payload).as_posix()
            files[name] = dict(sha256=digest(path), executable=name == "trained/sm80-serve",
                               group="common" if name in ni and ni[name]["group"] == "common" else "trained")
    write(payload / "inventory.json", files)
    (out / "inventory.sha256").write_text(f"{digest(payload / 'inventory.json')}  payload/inventory.json\n")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("controller", "elf", "repeat-elf", "source", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    stage(*(getattr(args, k).resolve() for k in ("controller", "elf", "repeat_elf", "source", "out")))
