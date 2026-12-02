"""Run the W22 Pack32 HTTP comparison from a sealed W22 campaign bundle."""

import argparse
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
import uuid

sys.dont_write_bytecode = True
import events17 as w17
import native_campaign as native
from native_campaign import check, digest, flag, read, save

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments/hy4"))
BENCH = native.ready_bench(ROOT)
SCHEMA = "hy4-w22-pack32-serving/v1"
POLICIES = {"plain-q1": 0, "serial-q1": 5}
SIDES = ("off-before", "on", "off-after")
WAVES = ("c1", "c2", "cold32")
REPEATS = 6
ARM_SECONDS = 1200
STARTUP_SECONDS = 900
WAVE_SECONDS = 100
FIELD, FLAG = BENCH.PACK32_FIELD, BENCH.PACK32_FLAG
CARDS = ("GPU-a8100439-6342-27fc-dd1a-f8dddf7e07c2", "GPU-f03b4a79-10cd-4acf-47de-be6a4d056cd8")


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def seal(path, pin):
    check(path.resolve() == ROOT / "campaign.json" and digest(path) == pin, "campaign digest differs")
    plan = read(path)
    files = plan["files"]
    check(plan["schema"] == SCHEMA and plan["elf_sha256"] == files["sm80-serve"], "campaign identity differs")
    for name, expected in files.items():
        source = ROOT / name
        check(source.resolve() == source and source.is_relative_to(ROOT) and digest(source) == expected,
              f"campaign member differs: {name}")
    selected = BENCH.selected_target_pack(FIELD, ROOT / "pack32", None, {})
    check(files["packs/moe/fidelity-dbce8f8abfb6ead3.cubin"] == selected["w9_fidelity_cubin_sha256"],
          "W22 serving pack differs from the physical W9 control")
    return plan, selected


def startup_contract(record, expected, policy, execute):
    ident = record[0]["identity"]
    check(record[-1]["outcome"] == ("listener_ready" if execute else "dry_run")
          and ident["entry_point"] == "sm80-serve hy4" and ident["execute"] is execute
          and ident["verification_policy"] == policy and ident["strict_q1"] and ident["reuse_kv_prefill"]
          and ident["prefix_cache_entries"] == 0 and ident["pp_split"] == 22 and ident["pipeline"]
          and ident["parallel_routed_upload"] and ident.get(FIELD) == expected,
          "startup or requested Pack32 selection differs")


def dry(plan, selected, run, desktop, inputs):
    commands = {}
    for policy, k in POLICIES.items():
        policy_root = run / policy
        policy_root.mkdir()
        controls = {}
        for side in SIDES:
            args = w17.argv_for(plan, policy_root, dict(label=side, k=k, policy=policy, every=None), desktop)
            out = policy_root / side
            if side == "on":
                args[-3:-3] = [FLAG, str(ROOT / "pack32")]
            else:
                check(FLAG not in args, "a control already enabled Pack32")
            args[args.index("--instance-id")+1] = "pack32-" + uuid.uuid4().hex
            (out / "service-argv.json").unlink()
            save(out / "service-argv.json", args)
            normalized = BENCH.comparable_argv(args)
            if side == "on":
                at = normalized.index(FLAG)
                del normalized[at:at+2]
            if side == SIDES[0]:
                control_args = normalized
            check(normalized == control_args, "same-mode arguments differ beyond the selector and trace destinations")
            expected = selected if side == "on" else None
            for wave, lanes in inputs.items():
                for i, lane in enumerate(lanes):
                    label = f"{wave}-{i}"
                    body = run / "requests" / f"{label}.json"
                    check(w17.dry_elf(args, body, out, label) == 0, f"dry admission failed: {policy}/{side}/{label}")
                    report = read(out / f"{label}.json")
                    startup_contract(lines(out / f"{label}-startup.jsonl"), expected, policy, False)
                    check(report["mode"] == "dry_run" and report["verification_policy"] == policy
                          and report["target_manifests_checked"] and report["tokenizer_checked"]
                          and report["pp_split"] == 22 and report["paired_decode_dispatch"]
                          and report["request"]["prompt_tokens"] == lane["prompt_tokens"]
                          and report["request"]["generation_executed"] is False
                          and report.get(FIELD) == expected, f"native dry identity differs: {policy}/{side}/{label}")
                    report.pop(FIELD, None)
                    if side == SIDES[0]:
                        controls[label] = report
                    check(controls[label] == report, "same-mode request or allocation plan differs")
            commands[policy, side] = args
    save(run / "preflight.json", dict(passed=True, cuda_opened=False, selection=selected,
                                      elf_sha256=plan["elf_sha256"], repetitions=REPEATS,
                                      arm_seconds=ARM_SECONDS, startup_seconds=STARTUP_SECONDS,
                                      per_wave_seconds=WAVE_SECONDS))
    return commands


def wave_client(leg, output, name, timeout):
    plan = read(ROOT / "campaign.json")
    lanes = w17.load_inputs(plan, BENCH)[name]
    process = read(leg / "process.json")
    service, instance, pid = (process[k] for k in ("frozen", "instance", "pid"))
    check(BENCH.attest(service, pid, 5, require_http_instance=True)[1] == instance, "worker changed before HTTP")
    passed = w17.wave_client(BENCH, native.ORIGIN, lanes, output, leg / "rounds.jsonl", service, instance, timeout)
    check(BENCH.attest(service, pid, 5, require_http_instance=True)[1] == instance, "worker changed during HTTP")
    check(passed, "HTTP wave is incomplete or differs from the frozen outputs")
    report = read(output / "run.json")
    samples = [
        {**sample, "input_tokens": lane["prompt_tokens"], "prompt_ids_sha256": lane["prompt_ids_sha256"],
         "parameters": lane["request"], "output_ids_source": "http"}
        for sample, lane in zip(report["samples"], lanes, strict=True)
    ]
    run = dict(instance, service=service, cells=[{"waves": [{"samples": samples}]}])
    BENCH.enrich(run, output / "rounds.jsonl", None)
    check(all(s.get("target_mode_complete") is True and s.get("trace") for s in samples),
          "public receiver could not attest the request selection or native decisions")
    check(all(g["complete"] for g in run["decode_groups"].values()), "incomplete paired target round")
    save(output / "receiver.json", run)


def live(plan, expected, policy, argv, out, cards):
    native.no_owner()
    check(native.gpu_table("index,uuid,pci.bus_id,driver_version,power.limit") == cards, "physical rig changed")
    caps = native.gpu_table("index,uuid,memory.free,memory.total")
    demand = read(out / "cold32-0.json")["resident_allocation_plan"]["startup_peak_bytes_per_rank"]
    check([row[:2] for row in caps] == [row[:2] for row in cards]
          and all(int(row[2]) * 2**20 > size for row, size in zip(caps, demand, strict=True)),
          "physical startup capacity differs")
    save(out / "rig.json", dict(cards=cards, capacity=caps, required=demand))
    arm_cutoff = time.monotonic() + ARM_SECONDS
    with (out / "server.log").open("xb") as log, (out / "owners.jsonl").open("x") as owners:
        proc = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        worker = native.Worker(proc, argv, set(CARDS), False, owners)
        monitor = lambda: worker.sample(require_ready=True)
        try:
            startup_cutoff = time.monotonic() + STARTUP_SECONDS
            while time.monotonic() < startup_cutoff:
                if worker.sample() and native.idle(native.get_health(BENCH)):
                    break
                time.sleep(.25)
            else:
                raise TimeoutError("native worker missed startup deadline")
            monitor()
            service, instance = BENCH.process_info(worker.pid, native.URL)
            check(BENCH.attest(service, worker.pid, 5, require_http_instance=True)[1] == instance
                  and service["binary_sha256"] == plan["elf_sha256"]
                  and service["argv_sha256"] == BENCH.digest(BENCH.comparable_argv(argv))
                  and service["verification_policy"] == policy and service["k"] == POLICIES[policy]
                  and service.get(FIELD) == expected and instance["instance_id"] == flag(argv, "--instance-id"),
                  "live frozen worker differs from the same-ELF command")
            native_files = {name.removeprefix("packs/"): pin for name, pin in plan["files"].items() if name.startswith("packs/")}
            native_files["rope_phase_cache"] = native.ROPE_SHA
            if POLICIES[policy]:
                native_files.update(dfly2_cubin=plan["files"]["dfly/dfly-serving-v1.cubin"],
                                    dfly2_kernel_manifest=plan["files"]["dfly/manifest.json"])
            if expected:
                native_files.update({f"{FIELD}/{name}": plan["files"][f"pack32/{name}"]
                                     for name in ("manifest.json", "ordered.cubin")})
            check(all(native_files.get(name) == pin for name, pin in service["artifacts"].items()),
                  "serving file hashes differ from the frozen files")
            startup_contract(lines(out / "startup-trace.jsonl"), expected, policy, True)
            save(out / "process.json", dict(frozen=service, instance=instance, pid=worker.pid))
            for i in range(REPEATS):
                for name in WAVES:
                    wave = out / f"repeat-{i}-{name}"
                    wave.mkdir()
                    cutoff = min(arm_cutoff, time.monotonic() + WAVE_SECONDS)
                    native.idle_until(BENCH, monitor, cutoff)
                    try:
                        native.stage_run(
                            [sys.executable, "-B", __file__, "--client", str(out), "--wave", name,
                             "--wave-out", str(wave), "--timeout", str(max(1, int(cutoff-time.monotonic())))],
                            out / f"{wave.name}.log", cutoff, monitor, cwd=ROOT,
                        )
                    except (TimeoutError, subprocess.CalledProcessError) as exc:
                        save(wave / "incomplete.json", dict(error=str(exc)))
        finally:
            try:
                worker.stop_worker()
            finally:
                native.scoped_stop(proc)
            native.no_owner()


def measured(wave, name):
    failed = wave / "incomplete.json"
    if failed.is_file():
        raise ValueError(f"wave supervisor recorded failure: {read(failed)['error']}")
    report, receiver = read(wave / "run.json"), read(wave / "receiver.json")
    trace_path = wave / "rounds.jsonl"
    trace_sha = digest(trace_path)
    rows = lines(trace_path)
    native_rows = {r["response_id"]: r for r in rows}
    samples = report["samples"]
    check(report["passed"] and len(samples) == (2 if name == "c2" else 1)
          and all(s["cached_tokens"] == 0 for s in samples) and len(rows) == len(native_rows) == len(samples)
          and set(native_rows) == {sample["response_id"] for sample in samples}
          and receiver["trace_sha256"] == trace_sha,
          "incomplete or non-cold HTTP wave")
    residency = BENCH.residency_overlap([
        BENCH.checked_residency(native_rows[s["response_id"]]["residency"], s["prompt_tokens"],
                               receiver["service"]["slots"]) for s in samples
    ], len(samples))
    check(residency == report["residency"], "HTTP slot summary differs from the native intervals")
    if name == "c2":
        check(residency["all_full_prompts_overlap"] and residency["common_overlap_ns"] > 0
              and residency["peak_simultaneously_resident_slots"] == 2 and len(set(residency["slots"])) == 2,
              "C2 lacks positive committed residency on two distinct slots")
    requests = []
    for sample in samples:
        row = native_rows[sample["response_id"]]
        rounds = [{k: step[k] for k in ("verification_policy", "proposed_ids", "accepted", "emitted_ids",
                    "target_forward_rows", "next_proposal_count")} for step in row["rounds"]]
        forwards = sum(len(r["target_forward_rows"]) for r in rounds)
        check(forwards == len(sample["output_ids"]) - 1, "request has an unexpected number of singleton target calls")
        requests.append(dict(response_id=row["response_id"], prompt_ids_sha256=row["prompt_ids_sha256"],
            request_sha256=sample["request_sha256"], output_ids=sample["output_ids"], content=sample["content"],
            finish_reason=sample["finish_reason"], prefill_output_ids=row["prefill_output_ids"],
            prefill_proposal_count=row["prefill_proposal_count"], rounds=rounds, target_singleton_forwards=forwards,
            selected_experts_per_layer=16, pack32_launches_by_rank=row.get(BENCH.PACK32_DISPATCHES, [0, 0]),
            ttft_s=BENCH.timed(sample["http_ttft_content_s"]), wall_s=BENCH.timed(sample["http_wall_s"]),
            after_first_content_s=BENCH.timed(sample["http_wall_s"] - sample["http_ttft_content_s"]),
            single_round_host_ms=[step["elapsed_ms"] for step in row["rounds"] if step["elapsed_ms"] is not None]))
    return dict(wall_s=BENCH.timed(report["wall_s"]), requests=requests, residency=residency,
                group_round_host_ms={i: v["elapsed_ms"] for i, v in receiver["decode_groups"].items()},
                trace_sha256=trace_sha)


def compare(run):
    output = {}
    for policy in POLICIES:
        output[policy] = {}
        for name in WAVES:
            matched, incomplete = [], []
            for repeat in range(REPEATS):
                result, errors = {}, {}
                for side in SIDES:
                    wave = run / policy / side / f"repeat-{repeat}-{name}"
                    try:
                        result[side] = measured(wave, name)
                    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
                        errors[side] = str(exc)
                keys = ("request_sha256", "prompt_ids_sha256", "output_ids", "content", "finish_reason",
                        "prefill_output_ids", "prefill_proposal_count", "rounds")
                decisions = [[{key: r[key] for key in keys} for r in row["requests"]] for row in result.values()]
                if errors or decisions[1:] != decisions[:-1]:
                    incomplete.append(dict(repetition=repeat, errors=errors or {"parity": "HTTP or target decisions differ"},
                                           completed_arms=result))
                else:
                    matched.append(dict(repetition=repeat, arms=result))
            output[policy][name] = dict(matched=matched, incomplete=incomplete, complete=len(matched) == REPEATS,
                median_wave_wall_s={side: statistics.median(r["arms"][side]["wall_s"] for r in matched)
                                    for side in SIDES} if matched else None)
    return dict(passed=all(v["complete"] for policy in output.values() for v in policy.values()), results=output,
        timing_scope="unprofiled host HTTP completion and native request/group round wall times",
        active_expert_scope="per physical singleton target call and routed layer, 16 distinct IDs by the checked router contract",
        device_scope="Pack32 operator CUDA-event and host submission times belong to the guarded component archive",
        datacenter_cupti="unsupported on the qualified CMP 170HX rig; hardware counters unmeasured")


def active_window(run):
    payload = ROOT.parents[1]
    work = payload.parent
    leg = run.parent
    name = "pack32-serving"
    check(run == work / "run" / name and not any(
        (leg / marker).exists() for marker in ("cleanup.json", "restored.json", name + "-exit.json")),
        "execution requires a fresh leg of the active Pack32 acquisition")
    guard_pid = os.getppid()
    argv = (Path("/proc") / str(guard_pid) / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    guard = os.fsencode(payload / "remote.py")
    check(len(argv) >= 3 and argv[2] == guard, "only the running W22 guard can execute this leg")
    args = list(map(os.fsdecode, argv[3:]))
    selected = read(leg / "selection.json")
    series = read(payload / "jobs.json")["series"][name]
    check(flag(args, "--series") == name and Path(flag(args, "--work")) == work
          and flag(args, "--manifest-sha") == digest(payload / "inventory.json")
          and selected["series"] == name and selected["remote"] is True and selected["jobs"] == series["rows"]
          and selected["pause_seconds"] == int(flag(args, "--pause-seconds"))
          and selected["pause_seconds"] >= series["minimum_pause_seconds"],
          "guard selection, payload or pause budget differs from the current acquisition")
    owner = Path(f"/run/user/{os.getuid()}/hy4-vm131-qualified-followups.lock").stat()
    lock_id = f"{os.major(owner.st_dev):02x}:{os.minor(owner.st_dev):02x}:{owner.st_ino}"
    check(any(fields[1:6] == ["FLOCK", "ADVISORY", "WRITE", str(guard_pid), lock_id]
              for fields in map(str.split, Path("/proc/locks").read_text().splitlines())),
          "the parent guard does not hold the VM131 lock")
    check(read(leg / "takeover.json")["snapshot_sha256"] == digest(leg / "predecessor.json")
          and read(leg / "predecessor.json")["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
          "takeover does not match this boot and predecessor")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--desktop-root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--client", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--wave", choices=WAVES, help=argparse.SUPPRESS)
    parser.add_argument("--wave-out", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--timeout", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.umask(0o077)
    if args.client:
        return wave_client(args.client, args.wave_out, args.wave, args.timeout)
    check(args.plan and args.plan_sha256 and args.run and not (args.execute and args.desktop_root),
          "supply the detached plan, its digest and a fresh run directory")
    plan, selected = seal(args.plan, args.plan_sha256)
    run = args.run.resolve()
    if args.execute:
        active_window(run)
    run.mkdir(mode=0o700)
    (run / "requests").mkdir()
    inputs = w17.load_inputs(plan, BENCH)
    inputs = {name: inputs[name] for name in WAVES}
    tokenizer = (args.desktop_root / ".local/hy4-serve-language" if args.desktop_root
                 else Path(flag(plan["argv"], "--tokenizer-dir")))
    codec = BENCH.Codec(tokenizer)
    for name, lanes in inputs.items():
        for i, lane in enumerate(lanes):
            ids = codec.encode(codec.render(lane["request"]["messages"][0]["content"]))
            check(len(ids) == lane["prompt_tokens"] and BENCH.ids_digest(ids) == lane["prompt_ids_sha256"],
                  f"frozen prompt differs for {name}/{i}")
            save(run / "requests" / f"{name}-{i}.json", lane["request"])
    commands = dry(plan, selected, run, args.desktop_root, inputs)
    if not args.execute:
        return 0

    def stop(sig, _frame):
        raise InterruptedError(signal.Signals(sig).name)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    cards = native.gpu_table("index,uuid,pci.bus_id,driver_version,power.limit")
    check([row[0] for row in cards] == ["0", "1"] and [row[1].lower().split("-", 1)[1] for row in cards]
          == [card.split("-", 1)[1] for card in CARDS] and all(float(row[-1]) == 175 for row in cards),
          "expected the two qualified CMP 170HX cards in ordinal order at 175 W")
    try:
        for (policy, side), argv in commands.items():
            live(plan, selected if side == "on" else None, policy, argv, run / policy / side, cards)
    finally:
        summary = compare(run)
        save(run / "comparison.json", summary)
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
