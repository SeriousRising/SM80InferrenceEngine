"""Stage the R2 release, a finite W22 HTTP triplet, and the additional cut comparison."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys

from stage_hy4_cyclic32_native import LAUNCH, NATIVE, ROOT, W19_PLAN, copy, digest, pinned, read, write
import bench_hy4 as bench
from audit_hy4_consume import NORMAL, SAMPLED, SUMMARY
from packed_consumer_evidence import replay
from packed_guard import CUT_CAP, CUT_SEAL, HTTP_CAP, RESTORE, job_for

R2 = "38e1b32eabf13647527338f5d224b041c8d01773249279349c6e069319b1f8b0"
COLD_TRACE = "6bd5c54c5a0e2ce36bfda699d7bc01c680d6187e942ee21dfa680d0891a1c221"
ORIGINAL = {
    "14K-50": (NORMAL, "4bd37c9b3054e46e40abf7b474a787f85f584733b0eee8084c4a692b082de0cd",
                "6288e12baaa769bec5b8617733ece3ee6edef941adc9b959d00bbd20604db0e9"),
    "cold32": (COLD_TRACE, "ced4b4b92827ee250a434b81295b7c6b958b70f44737e9a1a62b42841c23eed1",
               "c418b5810c4dae99bd60dfa6cea33b3b3a50af169dad40937f0d672530b36e38"),
}
def stage_cuts(r2, payload):
    original = r2 / "packed-consumer"
    inventory = read(pinned(original / "inventory.json", bench.PACKED_CONSUMER["manifest_sha256"]))
    out = payload / "packed-consumer"
    module = "kernels/hy4_prefill_cuda/reuse_consume_packed_gate.py"
    resources = {"packed.cubin", "packed-trace.cubin", "w12.cubin", "w12-trace.cubin", "assembly.json",
                 "host-oracle.json", "w22.json", "w22/component_probe.py", "w22/roster.py"}
    for name, sha in inventory.items():
        if name.startswith(("kernels/", "tools/", "w22/source/")) or name in resources:
            copy(original / name, out / name, sha)
    copy(ROOT / module, out / module)
    copy(r2 / "run_packed_consumer.py", payload / "run_packed_consumer.py")
    files = {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    write(out / "inventory.json", files)
    pinned(out / "inventory.json", CUT_SEAL)
    return job_for("packed-cuts")


def stage_guard(payload):
    copy(ROOT / "experiments/hy4/packed_guard.py", payload / "packed_guard.py")
    copy(ROOT / "experiments/hy4/phase3_clock.py", payload / "phase3_clock.py")
    remote = payload / "remote.py"
    text = remote.read_text()
    patches = (
        ("import roster\n", "import roster\nfrom phase3_clock import timestamp\n"),
        ('"started_utc": guard.utc(), "snapshot_sha256"', '**timestamp("started_utc"), "snapshot_sha256"'),
        ('"finished_utc": guard.utc()', '**timestamp("finished_utc")'),
        ('"snapshot-pin.json", {"sha256": jobs.sha(run / "predecessor.json")}',
         '"snapshot-pin.json", {"sha256": jobs.sha(run / "predecessor.json"), **timestamp("captured_utc")}'),
        ('    deadline = time.monotonic() + available\n',
         '    deadline = time.monotonic() + available\n'
         '    started = timestamp("started_utc")\n'),
        ('                                start_new_session=True, env=jobs.env_for(args.base, True, args.python))\n'
         '        try:\n',
         '                                start_new_session=True, env=jobs.env_for(args.base, True, args.python))\n'
         '        try:\n'
         '            jobs.write(root / (row["label"] + "-operator-start.json"), started | {"pid": proc.pid})\n'),
        ('\n    jobs.write(root / (row["label"] + "-exit.json"),',
         '\n            jobs.write(root / (row["label"] + "-exit.json"),'),
    )
    for old, new in patches:
        if old not in text:
            raise ValueError("unrecognized W22 guard acquisition writer")
        text = text.replace(old, new)
    remote.write_text(text)


def stage_stream_clocks(campaign):
    client = campaign / "long21.py"
    source = client.read_text()
    changes = (
        ("import native_campaign as native", "from phase3_clock import timestamp\nimport native_campaign as native"),
        ("    submit = time.monotonic()\n", '    clocks = {"submitted": timestamp("utc")}\n'
         '    submit_ns = clocks["submitted"]["clock"]["before_ns"]\n    submit = submit_ns / 1e9\n'),
        ("submitted_at=bench.utc(),", 'stream_clocks=clocks, submitted_at=clocks["submitted"]["utc"],'),
        ('        result.update(phase="streaming", ttft_seconds=time.monotonic()-submit)',
         '        clocks["first_content"] = timestamp("utc")\n'
         '        result.update(phase="streaming", ttft_seconds=(clocks["first_content"]["clock"]["before_ns"] - submit_ns) / 1e9)'),
        ("    completed = time.monotonic()\n", '    clocks["completed"] = timestamp("utc")\n'
         '    completed_ns = clocks["completed"]["clock"]["before_ns"]\n    completed = completed_ns / 1e9\n'),
        ("client_wall_seconds=completed-submit", "client_wall_seconds=(completed_ns - submit_ns) / 1e9"),
        ("completed_at=bench.utc(),", 'completed_at=clocks["completed"]["utc"],'),
    )
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError("unrecognized pinned HTTP acquisition client")
        source = source.replace(old, new)
    client.write_text(source)
    copy(ROOT / "experiments/hy4/phase3_clock.py", campaign / "phase3_clock.py")


def stage(controller, elf, repeat_elf, source, out, qualification=None):
    elf_sha = digest(elf)
    if elf.samefile(repeat_elf) or elf_sha != digest(repeat_elf) or elf.read_bytes()[:4] != b"\x7fELF":
        raise ValueError("independent native release builds differ")
    window = controller / ".local/window"
    original_window = window / "continued-qualification"
    frozen = original_window / "packed-consumer-packed-consumer/packed-consumer-z761kapy"
    r2 = window / "consume-packed-r2/payload"
    r2_inventory = read(pinned(r2 / "inventory.json", R2))
    incumbent = read(pinned(r2 / "provenance/w20-incumbent.json",
                            r2_inventory["provenance/w20-incumbent.json"]["sha256"]))
    evidence = replay(frozen, incumbent)
    release = bench.PACKED_CONSUMER
    checks = ("raw_log_sha256", "inventory_sha256", "handback_sha256")
    if tuple(evidence[k] for k in checks) != tuple(release[k] for k in
            ("component_log_sha256", "manifest_sha256", "handback_sha256")):
        raise ValueError("W22 packed component archive differs from the native selector")
    if read(frozen / "locations.json")["manifest_sha256"] != R2:
        raise ValueError("the physical replay used another W22 guard bundle")
    targeted = [row for row in evidence["cases"] if (row["past"], row["rows"]) in bench.PACKED_CONSUMER_TICKETS]
    if len(targeted) != 12 or any(row[scope]["candidate_wins"] != 6 for row in targeted
                                 for scope in ("consumer_summed", "map_through_consume")):
        raise ValueError("the exact eligible geometries lack six paired wins on both cards")
    if any(row[scope]["range_ms"][0][0] <= row[scope]["range_ms"][1][1] for row in targeted
           for scope in ("consumer_summed", "map_through_consume")):
        raise ValueError("eligible component timing ranges overlap")

    history = original_window / "trained-kv-owned-14K-50/14K-50-7xsvy5l9/run"
    summaries = window / "consume-packed-r2-receipts"
    native = window / "trained-kv-qualified80-v2"
    control = native / "payload"
    ni = read(pinned(control / "inventory.json", NATIVE))
    original = read(pinned(control / "trained/campaign.json", W19_PLAN))
    out.mkdir(mode=0o700, parents=True)
    payload = out / "payload"
    campaign = payload / "trained"
    launcher = pinned(native / f"controller-launch-{LAUNCH[:16]}.py", LAUNCH).read_text()
    branch = '    elif group in ("long", "domains"):'
    if launcher.count(branch) != 1:
        raise ValueError("unrecognized W22 controller launcher")
    launcher = launcher.replace(branch, '''    elif group == "cuts":
        command = [PAYLOAD / "trained/packed_consumer_evidence.py", run.parent,
                   PAYLOAD / "provenance/w20-incumbent.json", "--extension"]
''' + branch)
    (out / "launch.py").write_text(launcher)
    (out / "launch.py").chmod(0o700)
    for name, member in ni.items():
        if member["group"] == "common" and name != "jobs.json":
            copy(control / name, payload / name, member["sha256"])
    stage_guard(payload)
    for name, sha in original["files"].items():
        if name.startswith(("packs/", "projection/", "dfly/", "tools/", "runtime/")) or name in {
                "allowlist.json", "long21.py", "native_campaign.py", "native_window.py",
                "provenance/w17-cold32-rounds.jsonl", "workloads/cold32-request.json",
                "workloads/cold32-independent.json", *(original["requests"][k] for k in ("14K-50", "81K-50"))}:
            copy(control / "trained" / name, campaign / name, sha)
    stage_stream_clocks(campaign)
    copy(control / "trained/measure.py", campaign / "trained_kv_helpers.py", original["files"]["measure.py"])
    copy(ROOT / "tools/bench_hy4.py", campaign / "tools/bench_hy4.py")
    copy(ROOT / "tools/verify_hy4_packed_consumer.py", campaign / "tools/verify_hy4_packed_consumer.py")
    for name in ("hy4_ordered_ihc_v1.json", "hy4_index_scores_v1.json", "hy4_ordered_q1_shapes.json"):
        copy(ROOT / "runtime/src/package" / name, campaign / "runtime/src/package" / name)
    for name, pins in ORIGINAL.items():
        for filename, sha in zip(("rounds.jsonl", "wire.json", "response.sse"), pins, strict=True):
            copy(history / "trained/normal" / name / filename, campaign / f"provenance/{name}-{filename}", sha)
    copy(summaries / "trained-sampled-rounds.json", campaign / "provenance/14K-sampled-rounds.json", SAMPLED)
    stage_report = pinned(summaries / "trained-14k-stages.json", SUMMARY)
    work = json.loads(subprocess.check_output([sys.executable, "-B", ROOT / "tools/audit_hy4_consume.py",
                                               history, stage_report]))
    for ticket in work["tickets"]:
        expected = bench.packed_consumer_counts(ticket["past"], ticket["rows"], 22)
        actual = [sum(group["calls"] for group in ticket["ranks"] if group["rank"] == rank) for rank in (0, 1)]
        if expected != [0, 0] and actual != expected:
            raise ValueError("native dispatch counts differ from the sampled 14K cut")
    write(campaign / "provenance/trained-geometry.json", work)
    write(campaign / "provenance/w22-component-orders.json", evidence)
    copy(frozen / "run/packed-consumer.log", campaign / "provenance/packed-consumer.log", release["component_log_sha256"])
    copy(frozen / "handoff.json", campaign / "provenance/component-handoff.json", release["handback_sha256"])
    copy(r2 / "packed-consumer/inventory.json", campaign / "candidate/manifest.json", release["manifest_sha256"])
    copy(r2 / "packed-consumer/packed.cubin", campaign / "candidate/packed.cubin", release["cubin_sha256"])
    pinned(campaign / "packs/prefill_reuse_kv/manifest.json", release["control_manifest_sha256"])
    control_cubin = release["control_cubin_sha256"]
    pinned(campaign / f"packs/prefill_reuse_kv/reuse-kv-{control_cubin[:16]}.cubin", control_cubin)
    for name in ("cyclic32_evidence.py", "cyclic32_serving.py", "packed_consumer_evidence.py"):
        copy(ROOT / "experiments/hy4" / name, campaign / name)
    copy(ROOT / "experiments/hy4/packed_consumer_serving.py", campaign / "measure.py")
    copy(source, campaign / "provenance/native-source.tar")
    copy(elf, campaign / "sm80-serve", elf_sha)
    (campaign / "sm80-serve").chmod(0o700)
    qualification_pin = None
    if qualification is not None:
        qualification_pin = digest(qualification)
        copy(qualification, campaign / "candidate" / bench.PACKED_QUALIFICATION_FILE, qualification_pin)
    selection = bench.selected_packed_consumer(campaign / "candidate", qualification_pin, {})
    write(campaign / "campaign.json", dict(
        schema="hy4-packed-consumer-http/v1", argv=original["argv"], elf_sha256=elf_sha,
        requests={k: original["requests"][k] for k in ("14K-50", "81K-50")}, selection=selection,
        files={p.relative_to(campaign).as_posix(): digest(p) for p in sorted(campaign.rglob("*")) if p.is_file()},
        release={"source_tar_sha256": digest(source), "identical_elf_builds": 2, "w19_plan_sha256": W19_PLAN},
    ))
    pin = digest(campaign / "campaign.json")
    job = job_for("14K-50", pin)
    cut = stage_cuts(r2, payload)
    write(payload / "jobs.json", dict(schema="hy4-w22-qualification/v1", series={
        "14K-50": dict(group="trained", plan_sha256=pin, rows=[job], min_pause=HTTP_CAP + RESTORE),
        "packed-cuts": dict(group="cuts", rows=[cut], min_pause=CUT_CAP + RESTORE),
    }))
    files = {}
    for path in sorted(payload.rglob("*")):
        if path.is_file():
            name = path.relative_to(payload).as_posix()
            if name.startswith("trained/"):
                group = "trained" if name not in ("trained/packed_consumer_evidence.py",
                                                   "trained/tools/verify_hy4_packed_consumer.py") else "common"
            elif name.startswith("packed-consumer/") or name == "run_packed_consumer.py":
                group = "cuts"
            else:
                group = "common"
            files[name] = dict(sha256=digest(path), executable=name == "trained/sm80-serve", group=group)
    write(payload / "inventory.json", files)
    inventory = digest(payload / "inventory.json")
    (out / "inventory.sha256").write_text(f"{inventory}  payload/inventory.json\n")
    print(json.dumps(dict(bundle=str(out), inventory_sha256=inventory, elf_sha256=elf_sha,
                          campaign_sha256=pin, extension_sha256=cut["arguments"][3]), indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for option in ("controller", "elf", "repeat-elf", "source", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    stage(*(getattr(args, k).resolve() for k in ("controller", "elf", "repeat_elf", "source", "out")))
