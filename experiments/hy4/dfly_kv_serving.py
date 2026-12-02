"""Run and replay an ordinary W22 DFly2 KV projection off/on/off comparison."""
import argparse
from math import ceil
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys
import time

import events17 as w17
from flanks import submit
import native_campaign as native
from native_campaign import check, digest, read, save
from native_window import expand
from report import BENCH, records, review_wave

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import jobs
from packed_guard import BASE, CARDS, check_prefill_time, clock_stamp, operator_argv, telemetry_peaks, utc_ns

SERIES = LABEL = "dfly-kv-serving"
ARMS = ("control-before", "candidate", "control-after")
WORKLOADS = ("c1", "c2", "cold32")
REPS = 6
STARTUP_SECONDS = 800
WAVE_SECONDS = 90
JOB_SECONDS = 8760
PAUSE_SECONDS = JOB_SECONDS + 765
MAX_MIB = 61440
FIELD = BENCH.DFLY_KV_FIELD
FLAG = BENCH.DFLY_KV_FLAG


def schedule():
    return [(f"repeat-{i:02d}-{workload}", workload) for i in range(REPS) for workload in WORKLOADS]


def command(plan, run, arm, desktop=None, bundle=ROOT):
    leg = run / arm
    argv = expand(plan["argv"], BASE, bundle, run, leg)
    if desktop:
        local = desktop / ".local"
        packages = local / "hy4-reference/local-packages"
        paths = {"--checkpoint-dir": local / "hy4-reference/verified-local",
                 "--tokenizer-dir": local / "hy4-serve-language"}
        paths.update({f"--{part}-package": packages / f"{part}.ref.qep" for part in ("rank0", "rank1", "dfly2")})
        for flag, path in paths.items():
            argv[argv.index(flag) + 1] = str(path)
        for part in ("rank0", "rank1", "dfly2"):
            flag = f"--{part}-manifest-sha256"
            argv[argv.index(flag) + 1] = (packages / f"{part}.ref.qep.manifest.sha256").read_text().strip()
    if arm == "candidate":
        argv += [FLAG, str(bundle / "candidate")]
    return [str(bundle / "sm80-serve"), *argv, "--startup-trace", str(leg / "startup-trace.jsonl"), "--execute"]


def verify_service(plan, arm, service, instance, argv):
    options = BENCH.serving_launch_options(argv)
    BENCH.validate_service(service, 5)
    BENCH.check_launch_target(options, service)
    expected = (BENCH.DFLY_KV if arm == "candidate" else None)
    artifacts = dict(plan["backbone_artifacts"])
    if expected:
        artifacts.update({f"{FIELD}/{name}": pin for name, pin in BENCH.DFLY_KV_FILES.items()})
    check(service.get(FIELD) == expected and service["artifacts"] == artifacts
          and service["binary_sha256"] == plan["elf_sha256"]
          and service["argv_sha256"] == BENCH.digest(BENCH.comparable_argv(argv))
          and instance["launch_argv_sha256"] == BENCH.digest(argv[1:])
          and instance["instance_id"] == options["--instance-id"]
          and service.get("pp_split", 22) == 22 and service["device_ordinals"] == [0, 1]
          and service["verification_policy"] == "serial-q1" and service["reuse_kv_prefill"]
          and service["strict_q1"] and not service["trace_experts"] and not service["nvtx"]
          and not any(flag in options for flag in (*w17.PROFILE_FLAGS, "--hy4-coarse-phases",
                                                   BENCH.GRAPH_FLAG, BENCH.PROPOSAL_HEAD_FLAG)),
          f"ordinary same-release worker identity differs for {arm}")


def preflight(plan, run, desktop):
    plans, arms = [], []
    for arm in ARMS:
        leg = run / arm
        leg.mkdir()
        argv = command(plan, run, arm, desktop)
        save(leg / "service-argv.json", argv)
        expected = BENCH.DFLY_KV if arm == "candidate" else None
        geometry = None
        for name, lanes in plan["cases"].items():
            for i, lane in enumerate(lanes):
                label = f"{name}-{i}"
                path = leg / f"{label}-body.json"
                save(path, lane["request"])
                check(w17.dry_elf(argv, path, leg, label) == 0, f"dry request failed: {leg.name}/{label}")
                report = read(leg / f"{label}.json")
                request = report.pop("request")
                expected_flags = dict(mode="dry_run", profile="A", pp_split=22, devices=[0, 1],
                                      verification_policy="serial-q1", strict_q1=True, reuse_kv_prefill=True,
                                      prefix_cache_entries=0, target_manifests_checked=True, tokenizer_checked=True,
                                      arithmetic="ordered-fidelity", paired_decode_dispatch=True)
                check(all(report.get(k) == v for k, v in expected_flags.items())
                      and report.pop(FIELD, None) == expected
                      and request["prompt_tokens"] == lane["prompt_tokens"]
                      and request["prompt_ids_sha256"] == lane["prompt_ids_sha256"]
                      and request["generation_executed"] is False,
                      f"dry target, request geometry or selector differs: {leg.name}/{label}")
                if geometry is None:
                    geometry = report["resident_allocation_plan"]
                check(geometry == report["resident_allocation_plan"], "request admission changed the allocation")
        save(leg / "allocation.json", geometry)
        normalized = BENCH.comparable_argv(argv)
        if expected:
            i = normalized.index(FLAG)
            del normalized[i:i + 2]
        plans.append((normalized, geometry))
        arms.append((leg, argv))
    check(plans[0] == plans[1] == plans[2], "dry plans differ beyond the candidate selector")
    save(run / "preflight.json", {"passed": True, "cuda_opened": False, "order": ARMS, "workloads": WORKLOADS,
                                 "waves_per_workload_per_arm": REPS, "elf_sha256": plan["elf_sha256"]})
    return arms


def client(plan, leg, out, workload):
    process = read(leg / "process.json")
    service, instance, pid = (process[k] for k in ("frozen", "instance", "pid"))
    check(BENCH.attest(service, pid, 5, require_http_instance=True)[1] == instance, "worker changed before HTTP")
    lanes = plan["cases"][workload]
    barrier = dict(released_perf_counter_ns=None, clock="perf_counter_ns", instance_id=instance["instance_id"],
                   wave=workload, parties=len(lanes))

    def released():
        barrier["released_perf_counter_ns"] = time.perf_counter_ns()

    try:
        passed = w17.wave_client(BENCH, native.ORIGIN, lanes, out, leg / "rounds.jsonl",
                                 service, instance, WAVE_SECONDS, submit, released)
    finally:
        barrier["lanes"] = [read(path) if path.is_file() else None for path in
                            (out / f"lane-{i}/submission.json" for i in range(len(lanes)))]
        save(out / "submissions.json", barrier)
    check(BENCH.attest(service, pid, 5, require_http_instance=True)[1] == instance, "worker changed during HTTP")
    return int(not passed)


def live(plan, leg, argv):
    native.no_owner()
    cards = native.gpu_table("index,uuid,pci.bus_id,memory.free,power.limit")
    needed = read(leg / "allocation.json")["startup_peak_bytes_per_rank"]
    check([tuple(card[:3]) for card in cards] == list(CARDS)
          and all(float(card[4]) == 175 and 0 < n < int(card[3]) * 2**20
                  for card, n in zip(cards, needed, strict=True)), "serving rig or capacity differs")
    with (leg / "server.log").open("xb") as log, (leg / "owners.jsonl").open("x") as seen:
        started = time.monotonic_ns()
        proc = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        worker = native.Worker(proc, argv, {r[1] for r in cards}, False, seen)
        monitor = lambda: worker.sample(require_ready=True)
        try:
            end = started / 1e9 + STARTUP_SECONDS
            while time.monotonic() < end:
                if worker.sample() and native.idle(health := native.get_health(BENCH)):
                    break
                time.sleep(.25)
            else:
                raise TimeoutError("native worker missed its readiness deadline")
            ready = time.monotonic_ns()
            service, instance = BENCH.process_info(worker.pid, native.URL)
            verify_service(plan, leg.name, service, instance, argv)
            startup = records(leg / "startup-trace.jsonl")[0]["identity"]
            check(startup.get(FIELD) == service.get(FIELD) and startup["instance_id"] == instance["instance_id"],
                  "startup DFly2 KV projection or instance differs")
            save(leg / "process.json", dict(frozen=service, instance=instance, pid=worker.pid, argv=argv,
                                            started_ns=started, ready_ns=ready, first_idle_health=health))
            for label, workload in [("warmup-c1", "c1"), *schedule()]:
                out = leg / label
                out.mkdir()
                deadline = time.monotonic() + WAVE_SECONDS
                native.idle_until(BENCH, monitor, deadline)
                before = time.monotonic_ns()
                native.stage_run([sys.executable, "-B", __file__, "--client", str(leg),
                                  "--wave", workload, "--wave-out", str(out)],
                                 leg / f"{label}.log", deadline, monitor, cwd=ROOT)
                observed = time.monotonic_ns()
                save(out / "wave-clock.json", dict(instance=instance, wave=label, clock="CLOCK_MONOTONIC",
                                                   before_client_ns=before, trace_observed_ns=observed))
                native.idle_until(BENCH, monitor, time.monotonic() + 30)
        finally:
            try:
                worker.stop_worker()
            finally:
                native.scoped_stop(proc)
            deadline = time.monotonic() + 12
            while time.monotonic() < deadline and (native.listener() is not None or native.compute_owners()):
                time.sleep(.25)
            native.no_owner()
            save(leg / "stopped.json", dict(pid=proc.pid, proc_exit=proc.returncode, released_ns=time.monotonic_ns()))


def checked_wave(plan, directory, workload, service, instance, owner_bounds):
    cases = plan["cases"][workload]
    report = review_wave(directory, cases, service, instance)
    check(not report["errors"] and all(report[k] for k in ("http_exact", "rounds_exact", "cold")),
          f"{directory}: {report['errors']}")
    if workload == "c2":
        timing = report["submission"]["lanes"]
        check(max(lane["send_end_ns"] for lane in timing) < min(lane["response_end_ns"] for lane in timing),
              "C2 requests did not both reach the socket before either finished")
    saved = read(directory / "run.json")
    rows = {row["response_id"]: row for row in records(directory / "rounds.jsonl")}
    launches, lanes = [], []
    for i, (sample, case) in enumerate(zip(saved["samples"], cases, strict=True)):
        submission = read(directory / f"lane-{i}/submission.json")
        send, sent, done = (submission[key] for key in ("send_start_ns", "send_end_ns", "response_end_ns"))
        check(all(type(t) is int for t in (send, sent, done))
              and owner_bounds[0] <= send <= sent < done <= owner_bounds[1]
              and sample["send_monotonic_s"] == send / 1e9 and sample["done_monotonic_s"] == done / 1e9,
              "wave outside worker ownership or differs from socket timestamps")
        check(sent / 1e9 <= sample["first_content_at"] <= done / 1e9,
              "first content falls outside the socket read interval")
        row = rows[sample["response_id"]]
        resident = row["residency"]
        check(resident["clock"] == "monotonic_ns_since_trace_open", "unknown native residency clock")
        lane = dict(send_ns=send, first_content_ns=ceil(sample["first_content_at"] * 1e9), done_ns=done,
                    resident_start_ns=resident["start_ns"], resident_end_ns=resident["end_ns"])
        if service["binary_sha256"] == plan["elf_sha256"]:
            check_prefill_time(row, sample["http_ttft_content_s"])
            tickets = row["prefill_forwards"]
            tokens = case["prompt_tokens"]
            check(row["prefill_step_rows"] == [tokens]
                  and [(t["past"], t["rows"], t["head"]) for t in tickets] == [(0, tokens, "last")],
                  "native prefill tickets differ from the frozen cold prompt")
            lane["prefill_start_ns"] = tickets[0]["start_ns"]
            lane["prefill_commit_ns"] = tickets[0]["start_ns"] + tickets[0]["elapsed_ns"]
        lanes.append(lane)
        _, decode = BENCH.decode_trace(
            row, sample | {"prompt_ids_sha256": case["prompt_ids_sha256"]}, {"service": service, **instance})
        if service.get(FIELD):
            used = decode[BENCH.DFLY_KV_LAUNCHES]
            check([width for width, count in used if count] == ([] if workload == "c2" else [38, 39, 40]),
                  f"{workload} did not exercise its expected DFly2 projection dispatches")
            launches.append(used)
    if workload == "c2" and service["binary_sha256"] == plan["elf_sha256"]:
        first, second = sorted(lanes, key=lambda lane: lane["prefill_start_ns"])
        check(first["prefill_commit_ns"] <= second["prefill_start_ns"],
              "serial C2 prefill tickets overlap")
    return dict(latency=report["latency"], residency=report["residency"], launches=launches, lanes=lanes,
                response_ids=[s["response_id"] for s in saved["samples"]])


def wave_clock(mark, label, instance, previous_end, last_owned, lanes, origin):
    begin, observed = mark["before_client_ns"], mark["trace_observed_ns"]
    check(mark["clock"] == "CLOCK_MONOTONIC" and mark["instance"] == instance and mark["wave"] == label
          and type(begin) is type(observed) is int and previous_end <= begin < observed <= last_owned
          and observed - begin <= WAVE_SECONDS * 10**9, "HTTP waves overlap or lie outside worker ownership")
    earliest, latest = origin
    for lane in lanes:
        check(begin <= lane["send_ns"] < lane["done_ns"] <= observed, "socket time lies outside its HTTP wave")
        # Full-prompt residency starts after submission and before first content. The client
        # reads the terminal native trace before it exits, including when SSE finishes earlier.
        first_native = lane.get("prefill_start_ns", lane["resident_start_ns"])
        earliest = max(earliest, lane["send_ns"] - first_native)
        latest = min(latest, lane["first_content_ns"] - lane["resident_start_ns"],
                     observed - lane["resident_end_ns"])
    check(earliest <= latest, "native residency cannot fit its worker and HTTP wave on the same clock")
    return observed, (earliest, latest)


def guard(run):
    expected = jobs.argv_for(BASE, jobs.VM_BASE / ".local/python/venv/bin/python",
                             ROOT.parent, run, job_for(), True)
    selection = read(run / "selection.json")
    parent = Path("/proc") / str(os.getppid())
    lock = Path(f"/run/user/{os.getuid()}/hy4-vm131-qualified-followups.lock")
    parent_argv = ["/usr/bin/python3", "-B", str(ROOT.parent / "remote.py"),
                   "--base", str(BASE), "--work", str(ROOT.parent.parent), "--series", SERIES,
                   "--manifest-sha", digest(ROOT.parent / "inventory.json"),
                   "--launcher", read(run / "predecessor.json")["launcher"], "--pause-seconds", str(PAUSE_SECONDS)]
    def argv(path):
        return path.read_bytes().rstrip(b"\0").decode().split("\0")

    check(run == ROOT.parent.parent / "run" and selection == expected_selection()
          and argv(parent / "cmdline") == parent_argv and argv(Path("/proc/self/cmdline")) == expected
          and any(fd.resolve() == lock and "FLOCK  ADVISORY  WRITE" in (parent / "fdinfo" / fd.name).read_text()
                  for fd in (parent / "fd").iterdir())
          and read(run / "takeover.json")["snapshot_sha256"] == digest(run / "predecessor.json")
          and read(run / f"{LABEL}-operator-argv.json") == expected,
          "execution requires the active W22 window guard")


def job_for():
    return dict(kind="operator", label=LABEL, binary="serve/dfly_kv_serving.py",
                arguments=["--run", "@RUN@/serving"], preflight_args=["--preflight"],
                timeout_seconds=JOB_SECONDS, max_mib=MAX_MIB)


def expected_selection():
    return dict(schema="hy4-w22-selection/v1", series=SERIES, remote=True,
                pause_seconds=PAUSE_SECONDS, jobs=[job_for()])


def ownership(leg, process, boot, operator, bounds, rig):
    pid, argv = (process[k] for k in ("pid", "argv"))
    epoch_boot, epoch_pid, ticks = process["instance"]["process_epoch"].split("/")
    stopped = read(leg / "stopped.json")
    start, ready, release = process["started_ns"], process["ready_ns"], stopped["released_ns"]
    check((epoch_boot, epoch_pid) == (boot, str(pid)) and ticks.isdecimal() and int(ticks) > 0
          and stopped["pid"] == pid and stopped["proc_exit"] in (0, -15)
          and bounds[0] <= start < ready < release <= bounds[1]
          and (ready - start) / 1e9 <= STARTUP_SECONDS and native.idle(process["first_idle_health"]),
          "owned worker lifetime or readiness differs")
    first, *_, last = records(leg / "startup-trace.jsonl")
    check(first["event"] == "start" and last["event"] == "finish"
          and first["identity"]["execute"] is True and first["identity"]["process_epoch"] ==
          process["instance"]["process_epoch"] and first["identity"].get(FIELD) == process["frozen"].get(FIELD)
          and first["identity"]["instance_id"] == process["instance"]["instance_id"]
          and last["detail"]["address"] == "127.0.0.1:18431", "startup trace differs from the owned worker")
    previous, full = start, []
    cards = {card[1] for card in rig}
    for row in records(leg / "owners.jsonl"):
        at, owners = row["monotonic_ns"], row["gpu_owners"]
        assigned = {card for card, _ in owners}
        check(previous <= at < release and row["launcher_pid"] == pid
              and row["listener_pid"] in (None, pid) and assigned <= cards and len(assigned) == len(owners)
              and all(owner == pid for _, owner in owners), "foreign owner or invalid observation time")
        previous = at
        if owners or row["listener_pid"] is not None:
            worker = row["worker"]
            check((worker["pid"], worker["ppid"], worker["pgid"], worker["start_ticks"], worker["exe"],
                   worker["argv"]) == (pid, operator, pid, ticks, argv[0], argv), "worker epoch or command changed")
        if assigned == cards and row["listener_pid"] == pid:
            full.append(at)
        else:
            check(not full, "worker lost a card or its listener during measurement")
    check(full and full[0] <= ready <= full[-1], "missing readiness under full ownership")
    return start, release, (ready, full[-1])


def replay(plan, archive):
    from dfly_kv_archive import handback
    run = archive / "run"
    pin = digest(ROOT.parent / "inventory.json")
    jobs.verify(pin, SERIES)
    location = read(archive / "locations.json")
    work = Path(location["work"])
    selected = jobs.table()[SERIES]
    check(location["manifest_sha256"] == pin and location["series"] == SERIES
          and work.is_absolute() and ".." not in work.parts and work.name.startswith("w22-")
          and selected["min_pause"] == PAUSE_SECONDS and selected["rows"] == [job_for()]
          and read(run / "selection.json") == expected_selection()
          and read(run / f"{LABEL}-operator-argv.json") == operator_argv(work, job_for()),
          "archive does not belong to the pinned W22 acquisition")
    receipt = handback(archive, read(ROOT.parent / "provenance/w20-incumbent.json"), LABEL)
    rig = read(run / "gpu-before.json")
    boot = read(run / "predecessor.json")["boot_id"]
    operator = read(run / f"{LABEL}-operator-start.json")
    snap, take, start, end, cleanup = [
        clock_stamp(read(run / f"{name}.json"), field, boot) for name, field in
        (("snapshot-pin", "captured_utc"), ("takeover", "started_utc"), (f"{LABEL}-operator-start", "started_utc"),
         (f"{LABEL}-exit", "finished_utc"), ("cleanup", "finished_utc"))]
    stamps = (snap, take, start, end, cleanup)
    restored = utc_ns(read(run / "restored.json")["checked_utc"])
    check(all(a[1] <= b[0] and a[2] <= b[2] for a, b in zip(stamps, stamps[1:]))
          and end[2] <= restored <= cleanup[2] and restored <= utc_ns(receipt["authenticated_utc"])
          and end[1] - start[0] <= JOB_SECONDS * 10**9 and cleanup[1] - take[0] <= PAUSE_SECONDS * 10**9
          and max(wall - after for before, after, wall in stamps)
          <= min(wall + 999 - before for before, after, wall in stamps),
          "guard window chronology or cap differs")
    reports, ids = {}, set()
    previous = start[1]
    for arm in ARMS:
        leg = run / "serving" / arm
        process = read(leg / "process.json")
        service, instance, argv = (process[k] for k in ("frozen", "instance", "argv"))
        check(argv == read(leg / "service-argv.json") ==
              command(plan, work / "run/serving", arm, bundle=work / "payload/serve"), "archived argv differs")
        verify_service(plan, arm, service, instance, argv)
        begin, release, bounds = ownership(leg, process, boot, operator["pid"], (start[1], end[0]), rig)
        check(previous <= begin, "serving arms overlapped or were reordered")
        previous = release
        reports[arm] = {}
        last_wave, origin = bounds[0], (begin, bounds[0])
        for label, workload in [("warmup-c1", "c1"), *schedule()]:
            result = checked_wave(plan, leg / label, workload, service, instance, bounds)
            last_wave, origin = wave_clock(read(leg / label / "wave-clock.json"), label, instance, last_wave,
                                           bounds[1], result["lanes"], origin)
            check(len(set(result["response_ids"])) == len(result["response_ids"])
                  and not ids.intersection(result["response_ids"]), "response ID was reused")
            ids.update(result["response_ids"])
            if label != "warmup-c1":
                reports[arm][label] = result
    summaries = {}
    for workload in WORKLOADS:
        labels = [name for name, case in schedule() if case == workload]
        def arm_wall(arm):
            return [reports[arm][name]["latency"]["wall_s"] for name in labels]

        before, on, after = map(arm_wall, ARMS)
        summaries[workload] = dict(wall_median_s_by_arm=list(map(median, (before, on, after))),
                                   candidate_saving_vs_flank_mean_s_by_wave=[
                                       (a + c) / 2 - b for a, b, c in zip(before, on, after, strict=True)])
    return dict(schema="hy4-dfly-kv-w22-serving/v1", passed=True, order=ARMS, waves_per_workload_per_arm=REPS,
                elf_sha256=plan["elf_sha256"], component=BENCH.DFLY_KV, authenticated_handback=receipt,
                window_peak_gpu_mib=telemetry_peaks(run, MAX_MIB), serving=summaries, waves=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--desktop-root", type=Path)
    parser.add_argument("--client", type=Path)
    parser.add_argument("--wave", choices=WORKLOADS)
    parser.add_argument("--wave-out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--replay", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    plan = read(ROOT / "campaign.json")
    check(plan["schema"] == "hy4-dfly-kv-w22-plan/v1" and digest(ROOT / "sm80-serve") == plan["elf_sha256"]
          and {name: len(lanes) for name, lanes in plan["cases"].items()} == {"c1": 1, "c2": 2, "cold32": 1},
          "frozen serving release or workload matrix differs")
    if args.replay:
        import json
        print(json.dumps(replay(plan, args.replay), indent=2, allow_nan=False))
        return 0
    if args.client:
        return client(plan, args.client, args.wave_out, args.wave)
    check(not args.execute or not args.desktop_root, "desktop paths are CPU only")
    if args.execute:
        guard(args.run.parent)

        def stop(sig, _frame):
            raise InterruptedError(signal.Signals(sig).name)

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, stop)
    args.run.mkdir(mode=0o700)
    arms = preflight(plan, args.run, args.desktop_root)
    if args.execute:
        for leg, argv in arms:
            live(plan, leg, argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
