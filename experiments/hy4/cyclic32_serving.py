"""Run the sealed cyclic32 off/on/off HTTP comparison under the W22 guard."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
from shutil import copyfile
import subprocess
import sys
import time
from types import SimpleNamespace

from cyclic32_evidence import CARDS, summarize
import trained_kv_helpers as http

w21, bench, native = http.w21, http.BENCH, http.NATIVE
check, digest, flag, read, save = http.check, http.digest, http.flag, http.read, http.save
ROOT = Path(__file__).resolve().parent
FLAG = "--hy4-reuse-project-cyclic32"
FIELD = "reuse_project_cyclic32"
ARMS = ("off-before", "on", "off-after")
POLICY = "serial-q1"
STARTUP_SECONDS = 2400
REQUEST_SECONDS = http.PCAPS


@dataclass(frozen=True)
class Trial:
    schema: str
    flag: str
    field: str
    load_stage: str
    witness: object
    replay_guard: object
    verify_process: object = w21.verify_process
    extra_dry_cases: tuple = ()
    guard_execution: object = None
    check_request_time: object = None
    qualification_flag: str | None = None

    def selection_flags(self, identity):
        if identity is None:
            return []
        flags = [self.flag, "@BUNDLE@/candidate"]
        if self.qualification_flag and "qualification_sha256" in identity:
            flags.extend((self.qualification_flag, identity["qualification_sha256"]))
        return flags


def load_plan(pin, trial):
    check(digest(ROOT / "campaign.json") == pin, "trial campaign digest differs")
    plan = read(ROOT / "campaign.json")
    check(plan["schema"] == trial.schema
          and plan["files"]["sm80-serve"] == plan["elf_sha256"]
          and trial.flag not in plan["argv"] and "--hy4-kv-diagnostics" not in plan["argv"]
          and len(w21.projection_identity(plan)["shapes"]) == 80, "trial campaign contract differs")
    for name, sha in plan["files"].items():
        path = ROOT / name
        check(path.resolve() == path and path.is_relative_to(ROOT) and digest(path) == sha,
              f"campaign member differs: {name}")
    return plan


def startup_selection(path, identity, live, trial):
    first, last = http.startup_records(path)
    loads = {r["scope"]: r["calls"] for r in last["timings"] if r["stage"] == trial.load_stage}
    check(first["identity"].get(trial.field) == identity
          and last["outcome"] == ("listener_ready" if live else "dry_run")
          and loads == ({"rank0": 1, "rank1": 1} if identity is not None and live else {}),
          "trial startup mode or per-rank load counts differ")
    return first


def normalized(argv, on, trial):
    args = bench.comparable_argv(argv)
    check(args.count(trial.flag) == int(on), "wrong number of trial options")
    if on:
        i = args.index(trial.flag)
        check(Path(args[i + 1]).name == "candidate", "unrecognized trial release directory")
        del args[i:i + 2]
        if trial.qualification_flag and trial.qualification_flag in args:
            i = args.index(trial.qualification_flag)
            del args[i:i + 2]
    return args


def preflight(plan, base, name, desktop_root, trial):
    commands, exact = {}, None
    for arm in ARMS:
        folder = base / arm
        folder.mkdir(mode=0o700)
        identity = plan["selection"] if arm == "on" else None
        flags = trial.selection_flags(identity)
        argv = w21.launch(plan | {"argv": [*plan["argv"], *flags]}, folder,
                          SimpleNamespace(policy=POLICY, desktop_repo=desktop_root))
        commands[arm] = argv
        dry_names = tuple(dict.fromkeys((name, *trial.extra_dry_cases)))
        w21.preflight(plan, argv, folder, POLICY, dry_names, w21.projection_identity(plan))
        case, packet = http.packet_for(plan, "cold32")
        codec = bench.Codec(Path(flag(argv, "--tokenizer-dir")))
        ids = codec.bpe.encode(codec.render(case["body"]["messages"][0]["content"]),
                               add_special_tokens=False).ids
        check(len(ids) == case["input_tokens"] and bench.ids_digest(ids) == case["prompt_ids_sha256"],
              "cold32 prompt IDs differ")
        wire = folder / "cold32-body.json"
        wire.write_bytes(packet)
        startup = folder / "cold32-dry-startup.jsonl"
        dry = [*argv[:-3], "--startup-trace", str(startup), "--validate-request", str(wire), "--dry-run"]
        with (folder / "cold32-dry.json").open("xb") as out:
            subprocess.run(dry, stdout=out, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, check=True, timeout=85)
        report = read(folder / "cold32-dry.json")
        check(report["request"]["prompt_tokens"] == case["input_tokens"]
              and report["request"]["generation_executed"] is False, "cold32 CPU admission failed")
        plans = []
        for key in ("cold32", *dry_names):
            startup_selection(folder / f"{key}-dry-startup.jsonl", identity, False, trial)
            result = read(folder / f"{key}-dry.json")
            check(result.pop(trial.field, None) == identity, "native dry selector identity differs")
            plans.append(result)
        equal = normalized(argv, arm == "on", trial), plans
        if exact is None:
            exact = equal
        check(equal == exact, "dry arms differ beyond the selector and trace output paths")
    return commands


def rig():
    cards = w21.power_cards()
    check(tuple(r[1].removeprefix("GPU-").replace("-", "") for r in cards) == tuple(CARDS),
          "trial requires the two qualified physical cards")
    return cards


def stop_arm(worker, proc, cards, folder, trial):
    try:
        worker.stop_worker()
    finally:
        native.scoped_stop(proc)
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline and (native.listener() is not None or native.compute_owners()):
        time.sleep(.25)
    native.no_owner()
    check([c[:2] for c in rig()] == [c[:2] for c in cards], "card identity changed during the arm")
    stopped = dict(proc_exit=proc.returncode, owners_released=True)
    if trial.guard_execution:
        stopped["owners_released_monotonic_ns"] = time.monotonic_ns()
    save(folder / "stopped.json", stopped)


def run_arm(plan, name, folder, argv, trial):
    on = folder.name == "on"
    native.no_owner()
    cards = rig()
    allocation = read(folder / f"{name}-dry.json")["resident_allocation_plan"]["startup_peak_bytes_per_rank"]
    check(all(int(c[2]) * 2**20 > n for c, n in zip(cards, allocation, strict=True)),
          "free VRAM is below the native startup allocation")
    save(folder / "rig.json", dict(gpus=cards, minimum_peak_bytes=allocation))
    with (folder / "server.log").open("xb") as logs, (folder / "owners.jsonl").open("x") as owners:
        start_ns = time.monotonic_ns()
        start = start_ns / 1e9
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,1"}
        if trial.guard_execution:
            spawn_clock = dict(ticks_per_second=os.sysconf("SC_CLK_TCK"),
                               before_boot_ns=time.clock_gettime_ns(time.CLOCK_BOOTTIME))
        proc = subprocess.Popen(argv, cwd=ROOT, stdout=logs, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        if trial.guard_execution:
            spawn_clock.update(after_boot_ns=time.clock_gettime_ns(time.CLOCK_BOOTTIME),
                               after_monotonic_ns=time.monotonic_ns())
        worker = native.Worker(proc, argv, {c[1] for c in cards}, False, owners)
        monitor = lambda: worker.sample(require_ready=True)
        ready = False
        try:
            while time.monotonic() < start + STARTUP_SECONDS:
                if worker.sample() and native.idle(health := native.get_health(bench)):
                    ready = True
                    break
                time.sleep(.25)
            check(ready, "native worker missed the startup deadline")
            monitor()
            ready_ns = time.monotonic_ns()
            frozen, instance = bench.process_info(worker.pid, native.URL)
            startup = startup_selection(folder / "startup-trace.jsonl", plan["selection"] if on else None, True, trial)
            projection = w21.projection_identity(plan)
            trial.verify_process(plan, argv, POLICY, projection, frozen, instance, startup, worker.pid)
            check(bench.attest(frozen, worker.pid, 5, require_http_instance=True)[1] == instance,
                  "startup process identity changed")
            process = dict(frozen=frozen, instance=instance, argv=argv, pid=worker.pid,
                           startup_seconds=(ready_ns - start_ns) / 1e9 if trial.guard_execution else time.monotonic()-start,
                           startup_health=health,
                           ordered_projection_prefill=projection)
            if trial.guard_execution:
                process.update(launch_monotonic_ns=start_ns, first_health_monotonic_ns=ready_ns,
                               spawn_clock=spawn_clock)
            save(folder / "process.json", process)
            post, boundaries = {}, {}
            for request in (name, "cold32"):
                http.invoke_request(plan, request, folder, worker, process)
                native.idle_until(bench, monitor, time.monotonic() + http.DRAIN)
                check(bench.attest(frozen, worker.pid, 5, require_http_instance=True)[1] == instance,
                      "request process identity changed")
                post[request] = instance
                save(folder / "post-request.json", post)
                if trial.guard_execution:
                    boundaries[request] = time.monotonic_ns()
                    save(folder / "request-boundaries.json", boundaries)
        finally:
            request_error = sys.exc_info()[1]
            try:
                try:
                    if ready and proc.poll() is None:
                        native.idle_until(bench, monitor, time.monotonic() + http.DRAIN)
                finally:
                    stop_arm(worker, proc, cards, folder, trial)
            except Exception as cleanup_error:
                if request_error is None:
                    raise
                request_error.add_note(f"Worker cleanup also failed: {cleanup_error}")


def witness(trace, tokens, identity):
    check(trace.get(FIELD) == identity and trace["pp_split"] == 22, "request selector or split differs")
    http.sampled_rows(trace, tokens, False)
    selected = []
    for ticket in trace["prefill_forwards"]:
        use = identity is not None and ticket["past"] == 13952 and ticket["rows"] in (48, 64)
        expect = [112, 80] if use else [0, 0]
        check(ticket["cyclic32_launches_by_rank"] == expect,
              f"wrong cyclic32 launch counts at position {ticket['past']}")
        if use:
            selected.append({k: ticket[k] for k in ("past", "rows", "head", "elapsed_ns", "cyclic32_launches_by_rank")})
    check(len(selected) == int(identity is not None and tokens in (14000, 81000)), "selected ticket never ran")
    tail = trace["prefill_forwards"][-1]
    return dict(selected=selected, tail={k: tail[k] for k in ("past", "rows", "head", "cyclic32_launches_by_rank")})


def replay_request(plan, folder, process, name, identity, attached_trace, trial):
    case, packet = http.packet_for(plan, name)
    out = folder / name
    row, trace, proto = (read(out / f) for f in ("result.json", "rounds.jsonl", "trace-source.json"))
    raw_trace = (out / "rounds.jsonl").read_bytes()
    segment = attached_trace[proto["start_byte"]:proto["end_byte"]]
    prompt = out / "native-prompt-ids.u32le"
    check(proto["matching_records"] == 1 and proto["incomplete_tail_bytes"] == 0
          and segment == raw_trace and bench.sha(segment) == proto["source_segment_sha256"]
          and digest(out / "rounds.jsonl") == row["trace_sha256"]
          and row["outcome"] == "passed" and row["request_sha256"] == case["request_sha256"]
          and (out / "wire.json").read_bytes() == packet
          and prompt.stat().st_size == 4 * case["input_tokens"] and digest(prompt) == case["prompt_ids_sha256"]
          and digest(out / "response.sse") == row["sse_sha256"], "raw joined request artifacts differ")
    with (out / "response.sse").open("rb") as stream:
        response = bench.stream(stream, bench.SERVED_ID)
    response.pop("first_content_at")
    check(response == row["response"], "raw SSE differs from the request receipt")
    http.verify_response(case, row, trace, process)
    frozen = read(ROOT / f"provenance/{name}-rounds.jsonl")
    check(http.fingerprint(trace) == http.fingerprint(frozen), f"{name} IDs or target decisions differ from physical archive")
    original_stream = ROOT / f"provenance/{name}-response.sse"
    if original_stream.is_file():
        check((ROOT / f"provenance/{name}-wire.json").read_bytes() == packet, "original sealed wire differs")
        with original_stream.open("rb") as stream:
            original_response = bench.stream(stream, bench.SERVED_ID)
        check(all(response[k] == original_response[k] for k in ("content", "finish_reason", "output_ids")),
              "response differs from the original physical stream")
    first, wall = (http.duration(row[key]) for key in ("ttft_seconds", "client_wall_seconds"))
    check(first <= wall, "first content arrived after completion")
    if trial.check_request_time:
        trial.check_request_time(trace, first)
    return dict(trial.witness(trace, case["input_tokens"], identity), ttft_seconds=first, wall_seconds=wall,
                rounds_sha256=row["trace_sha256"], response_id=row["response_id"], sse_sha256=row["sse_sha256"],
                output_ids=response["output_ids"], content=response["content"], finish_reason=response["finish_reason"])


RECEIPT_ERRORS = (ValueError, RuntimeError, OSError, KeyError, TypeError, IndexError)


def compare(plan, root, name, trial, results=None):
    results = {} if results is None else results
    args, epochs, instances, hardware = [], set(), set(), set()
    errors = []
    for arm in ARMS:
        folder = root / arm
        identity = plan["selection"] if arm == "on" else None
        try:
            process = read(folder / "process.json")
            instance, frozen, argv = (process[k] for k in ("instance", "frozen", "argv"))
            startup = startup_selection(folder / "startup-trace.jsonl", identity, True, trial)
            trial.verify_process(plan, argv, POLICY, w21.projection_identity(plan),
                                 frozen, instance, startup, process["pid"])
            epochs.add(instance["process_epoch"])
            instances.add(instance["instance_id"])
            hardware.add(frozen["hardware_id"])
            args.append(normalized(argv, arm == "on", trial))
            post = read(folder / "post-request.json")
            attached = (folder / "rounds.jsonl").read_bytes()
            startup_seconds = http.duration(process["startup_seconds"])
        except RECEIPT_ERRORS as exc:
            errors.append(f"{arm}: {exc}")
            continue
        try:
            check(read(folder / "stopped.json")["owners_released"] is True, "compute owners did not release")
        except RECEIPT_ERRORS as exc:
            errors.append(f"{arm}: {exc}")
        if set(post) != {name, "cold32"} or len(attached.splitlines()) != 2:
            errors.append(f"{arm}: request continuity or trace coverage differs")
        requests = {}
        for key in (name, "cold32"):
            try:
                check(post.get(key) == instance, "post-request worker identity differs")
                requests[key] = replay_request(plan, folder, process, key, identity, attached, trial)
            except RECEIPT_ERRORS as exc:
                errors.append(f"{arm}/{key}: {exc}")
        if requests:
            results[arm] = dict(process_epoch=instance["process_epoch"], startup_seconds=startup_seconds,
                                requests=requests)
    check(not errors, "\n".join(errors))
    check(len(epochs) == len(instances) == 3 and len(hardware) == 1 and args[0] == args[1] == args[2],
          "same-ELF launch differs beyond the selector or processes are not fresh")
    for request in (name, "cold32"):
        replies = [results[arm]["requests"][request] for arm in ARMS]
        check(all(reply["content"] == replies[0]["content"] for reply in replies[1:]),
              f"streamed response bytes differ across arms: {request}")
    return dict(case=name, arm_order=list(ARMS), arms=results, http_triplets=1,
                timing_scope="normal HTTP wall and first content with synchronous ticket host intervals")


def replay_cyclic32_guard(archive):
    flanks = {}
    for arm in ("before", "after"):
        label = f"cyclic32-component-{arm}"
        run = archive / "run"
        check(read(run / f"{label}-exit.json")["returncode"] == 0, f"component flank failed: {arm}")
        flanks[arm] = summarize(run / f"{label}.log", ROOT / "provenance/cyclic32-preflight.log")
    return dict(handback=http.handback(archive), component_flanks=flanks)


CYCLIC32 = Trial("hy4-cyclic32-http/v1", FLAG, FIELD, "cyclic32_load", witness, replay_cyclic32_guard)


def main(trial=CYCLIC32):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--case", required=True, choices=REQUEST_SECONDS if trial is CYCLIC32 else ("14K-50",))
    paths = parser.add_mutually_exclusive_group(required=True)
    paths.add_argument("--run", type=Path)
    paths.add_argument("--replay", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--execute", action="store_true")
    modes.add_argument("--preflight", action="store_true")
    parser.add_argument("--desktop-root", type=Path)
    args = parser.parse_args()
    plan = load_plan(args.plan_sha256, trial)
    if args.replay:
        check(not args.execute and not args.preflight and args.desktop_root is None, "replay is CPU-only")
        run = args.replay / "run"
        recovered = {}
        try:
            result = compare(plan, run / "trained", args.case, trial, recovered)
            check(result == read(run / "trained/comparison.json"), "stored HTTP comparison differs")
            guard = trial.replay_guard(args.replay)
        except (ValueError, RuntimeError, OSError, KeyError, TypeError, IndexError) as exc:
            if not trial.guard_execution:
                raise
            print(json.dumps(dict(evidence_scope="incomplete guarded receipt", http_triplets=0,
                                  replayed_arms=recovered, error=str(exc)), indent=2))
            parser.exit(1, f"{exc}\n")
        print(json.dumps(dict(result, **guard), indent=2, allow_nan=False))
        return
    root = args.run.resolve()
    if args.execute:
        check(args.desktop_root is None and root.name == "trained", "execution requires the W22 window guard")
        if trial.guard_execution:
            trial.guard_execution(ROOT.parent, root.parent, args.case)
        else:
            check((root.parent / "takeover.json").is_file()
                  and os.fsencode(ROOT.parent / "remote.py") in Path(f"/proc/{os.getppid()}/cmdline").read_bytes(),
                  "execution requires the W22 window guard")
    root.mkdir(mode=0o700)
    if args.execute and trial.guard_execution:
        commands = {}
        for arm in ARMS:
            folder = root / arm
            folder.mkdir(mode=0o700)
            flags = trial.selection_flags(plan["selection"] if arm == "on" else None)
            argv = w21.launch(plan | {"argv": [*plan["argv"], *flags]}, folder,
                             SimpleNamespace(policy=POLICY, desktop_repo=None))
            dry = root.with_name("trained-preflight") / arm
            check(bench.comparable_argv(argv) == bench.comparable_argv(read(dry / "service-argv.json")),
                  "native launch differs from guarded CPU preflight")
            copyfile(dry / f"{args.case}-dry.json", folder / f"{args.case}-dry.json")
            commands[arm] = argv
    else:
        commands = preflight(plan, root, args.case, args.desktop_root, trial)
    if not args.execute:
        return
    def interrupt(sig, _):
        raise KeyboardInterrupt(signal.Signals(sig).name)
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)
    recovered = {}
    try:
        for arm in ARMS:
            run_arm(plan, args.case, root / arm, commands[arm], trial)
        save(root / "comparison.json", compare(plan, root, args.case, trial, recovered))
    except (Exception, KeyboardInterrupt) as exc:
        if trial.guard_execution:
            try:
                compare(plan, root, args.case, trial, recovered)
            except RECEIPT_ERRORS as replay_error:
                exc.add_note(f"Incomplete acquisition replay: {replay_error}")
            save(root / "comparison-incomplete.json", dict(
                http_triplets=0, error=str(exc), stopped_arms=[arm for arm in ARMS if (root / arm / "stopped.json").exists()],
                replayed_arms=recovered))
        raise


if __name__ == "__main__":
    main()
