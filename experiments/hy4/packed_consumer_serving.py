"""Run the R2 packed consumer off/on/off trial on one native ELF."""
import json
from pathlib import Path
import re
import sys

from cyclic32_serving import ARMS, POLICY, STARTUP_SECONDS, Trial, bench, check, http, main, native, read, w21
from packed_consumer_evidence import handback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from packed_guard import (
    MAX_GPU_MIB, check_prefill_time, check_worker_order, clock_stamp, guard_window, require_guard, telemetry_peaks,
)

FLAG = bench.PACKED_CONSUMER_FLAG
FIELD = bench.PACKED_CONSUMER_FIELD
CALLS = bench.PACKED_CONSUMER_CALLS


def verify_process(plan, argv, policy, projection, frozen, instance, startup, pid):
    bench.check_target_variant(frozen)
    bench.check_launch_target(bench.serving_launch_options(argv), frozen)
    selected = plan["selection"] if FLAG in argv else None
    check(frozen.get(FIELD) == selected and startup["identity"].get(FIELD) == selected
          and frozen.get(w21.PROJECTION) == projection
          and frozen.get("pp_split", 22) == 22 and "--hy4-reuse-project-cyclic32" not in argv,
          "native trial selection, projection or rank split differs")
    # The inherited W19 verifier accounts for the base pack artifacts.
    artifacts = {k: v for k, v in frozen["artifacts"].items()
                 if k.split("/", 1)[0] not in (FIELD, w21.PROJECTION)}
    w21.verify_process(plan, argv, policy, projection, frozen | {"artifacts": artifacts},
                       instance, startup, pid)


def witness(trace, tokens, identity):
    http.sampled_rows(trace, tokens, False)
    check(trace["pp_split"] == 22 and trace.get("reuse_project_cyclic32") is None,
          "normal packed comparison requires split 22 and the W12 projection")
    counts = bench.checked_packed_consumer_dispatches(
        trace, {FIELD: identity, "pp_split": 22}, {"input_tokens": tokens, "cached_tokens": 0})
    check(all(t.get("cyclic32_launches_by_rank") == [0, 0] for t in trace["prefill_forwards"])
          and (all(counts) if identity and tokens == 14_000 else counts == [0, 0]),
          "selected packed tickets or W12 projection dispatch differs")
    tail = trace["prefill_forwards"][-1]
    fields = ("past", "rows", "head", "elapsed_ns", CALLS)
    return dict(selected=[{k: t[k] for k in fields} for t in trace["prefill_forwards"] if any(t[CALLS])],
                tail={k: tail[k] for k in fields}, total_launches_by_rank=counts)


def arm_acquisition(plan, run, work, arm, boot, cards, bounds, offset, operator_pid):
    folder = run / "trained" / arm
    process, stopped, rig = (read(folder / name) for name in ("process.json", "stopped.json", "rig.json"))
    argv, instance, pid = (process[k] for k in ("argv", "instance", "pid"))
    bundle, remote_arm = work / "payload/trained", work / "run/trained" / arm
    flags = TRIAL.selection_flags(plan["selection"] if arm == "on" else None)
    expected = [str(bundle / "sm80-serve"), *w21.expand([*plan["argv"], *flags],
                bundle, bundle, remote_arm, remote_arm), "--startup-trace", str(remote_arm / "startup-trace.jsonl"),
                "--execute"]
    expected[expected.index("--hy4-verify") + 1] = POLICY
    expected[expected.index("--instance-id") + 1] = instance["instance_id"]
    check(argv == expected == read(folder / "service-argv.json")
          and re.fullmatch(r"w21-[0-9a-f]{32}", instance["instance_id"]), "worker argv differs from the frozen launch")
    epoch_boot, epoch_pid, ticks = instance["process_epoch"].split("/")
    check(type(pid) is int and pid > 1 and (epoch_boot, epoch_pid) == (boot, str(pid))
          and ticks.isascii() and ticks.isdecimal() and int(ticks) > 0, "worker epoch differs from the guard boot")
    observed = rig["gpus"]
    peak = read(run / "trained-preflight" / arm / "14K-50-dry.json")[
        "resident_allocation_plan"]["startup_peak_bytes_per_rank"]
    check(rig["minimum_peak_bytes"] == peak and len(peak) == len(observed) == 2
          and all(len(row) == 5 and row[:2] == card[:2] and int(row[3]) == int(card[5])
                  and 0 < int(row[2]) <= int(row[3]) and float(row[4]) == float(card[6])
                  and type(n) is int and 0 < n <= MAX_GPU_MIB * 2**20 and n < int(row[2]) * 2**20
                  for row, card, n in zip(observed, cards, peak, strict=True)), "arm rig or startup allocation differs")

    start, ready = (process[k] for k in ("launch_monotonic_ns", "first_health_monotonic_ns"))
    release = stopped["owners_released_monotonic_ns"]
    check(all(type(n) is int for n in (start, ready, release))
          and bounds[0] <= start < ready < release <= bounds[1]
          and (ready - start) / 1e9 == process["startup_seconds"] <= STARTUP_SECONDS
          and native.idle(process["startup_health"]) and stopped["owners_released"] is True
          and type(stopped["proc_exit"]) is int and stopped["proc_exit"] in (0, -15),
          "worker startup, readiness or release falls outside the guarded operator window")
    spawn = process["spawn_clock"]
    hz, boot_before, boot_after, spawned = (spawn[key] for key in (
        "ticks_per_second", "before_boot_ns", "after_boot_ns", "after_monotonic_ns"))
    # Linux exposes process start time as whole USER_HZ ticks since boot.
    check(all(type(n) is int for n in (hz, boot_before, boot_after, spawned))
          and hz == 100 and start <= boot_before <= boot_after and start <= spawned < ready
          and boot_after - boot_before <= spawned - start
          and int(ticks) * 10**9 <= boot_after * hz and boot_before * hz < (int(ticks) + 1) * 10**9,
          "worker start tick disagrees with its observed process creation")
    first, last = http.startup_records(folder / "startup-trace.jsonl")
    native_start, native_ready, elapsed = first["unix_ns"], last["listener_ready_ns"], last["elapsed_ns"]
    check(first["schema"] == last["schema"] == "hy4-startup/v1" and first["event"] == "start"
          and last["event"] == "finish" and last["detail"]["address"] == "127.0.0.1:18431"
          and all(type(n) is int for n in (native_start, native_ready, elapsed))
          and 0 < native_ready <= elapsed <= ready - start
          and max(offset[0], native_start + native_ready - ready) <= min(offset[1], native_start - start)
          and first["identity"]["instance_id"] == instance["instance_id"],
          "native startup trace disagrees with same-boot launch and readiness")
    worker = (pid, ticks, argv[0], argv)
    owner_rows = (json.loads(line) for line in (folder / "owners.jsonl").read_bytes().splitlines())
    expected_cards = {card[1] for card in cards}
    previous = start
    first_full = last_full = None
    for row in owner_rows:
        stamp, owners = row["monotonic_ns"], row["gpu_owners"]
        assigned = {uuid for uuid, _ in owners}
        check(type(stamp) is int and previous <= stamp < release and row["launcher_pid"] == pid
              and row["listener_pid"] in (None, pid) and len(assigned) == len(owners)
              and assigned <= expected_cards and all(owner == pid for _, owner in owners),
              "foreign owner or clock in the serving ownership journal")
        previous = stamp
        if owners or row["listener_pid"] is not None:
            observed = row["worker"]
            check(observed["ppid"] == operator_pid and observed["pgid"] == pid
                  and tuple(observed[k] for k in ("pid", "start_ticks", "exe", "argv")) == worker,
                  "worker epoch or command changed in the ownership journal")
        if assigned == expected_cards and row["listener_pid"] == pid:
            first_full = stamp if first_full is None else first_full
            last_full = stamp
        else:
            check(first_full is None, "worker lost a card or its listener during acquisition")
    check(first_full is not None and first_full <= ready <= last_full,
          "owner samples do not cover readiness on both cards")

    post = read(folder / "request-boundaries.json")
    check(set(post) == {"14K-50", "cold32"}, "missing post-request boundaries")
    previous = ready
    client_ids = set()
    for name, budget in (("14K-50", http.PCAPS["14K-50"]), ("cold32", http.COLD_LIMIT)):
        row = read(folder / name / "result.json")
        clocks = row["stream_clocks"]
        stamps = [clock_stamp(clocks[key], "utc", boot) for key in ("submitted", "first_content", "completed")]
        submit, first, done = (before for before, _, _ in stamps)
        offset = (max(offset[0], *(wall - after for before, after, wall in stamps)),
                  min(offset[1], *(wall + 999 - before for before, after, wall in stamps)))
        boundary = post[name]
        check(type(boundary) is int and previous <= submit < first <= done
              and stamps[0][1] <= first and stamps[1][1] <= done
              and stamps[2][1] <= min(last_full, boundary) and boundary < release
              and done - submit <= budget * 10**9 and offset[0] <= offset[1]
              and row["submitted_at"] == clocks["submitted"]["utc"] and row["completed_at"] == clocks["completed"]["utc"]
              and http.duration(row["submitted_monotonic"]) == submit / 1e9
              and http.duration(row["ttft_seconds"]) == (first - submit) / 1e9
              and http.duration(row["client_wall_seconds"]) == (done - submit) / 1e9
              and row["native_tokens_verified"] is True
              and row["phase"] == "stream_complete" and re.fullmatch(r"[0-9a-f]{32}", row["client_id"]),
              f"request acquisition falls outside the owned worker or deadline: {name}")
        previous = boundary
        client_ids.add(row["client_id"])
    check(len(client_ids) == 2, "reused request acquisition ID")
    return start, release, boot_before, boot_after, spawned


def replay_guard(archive):
    work, boot, rig, bounds, offset, operator_pid = guard_window(archive, ROOT.parent, "14K-50")
    receipt = handback(archive, read(ROOT.parent / "provenance/w20-incumbent.json"), "trained-kv")
    run = archive / "run"
    plan = read(ROOT / "campaign.json")
    check_worker_order(arm_acquisition(plan, run, work, arm, boot, rig, bounds, offset, operator_pid) for arm in ARMS)
    synthetic = (archive / "SYNTHETIC-CPU-FIXTURE").is_file()
    return dict(handback=receipt, window_peak_gpu_mib=telemetry_peaks(run, MAX_GPU_MIB),
                guard_boot_id=boot, evidence_scope="synthetic CPU replay" if synthetic else "guarded physical HTTP receipt",
                **({"http_triplets": 0, "synthetic_http_triplets": 1} if synthetic else {}))


TRIAL = Trial("hy4-packed-consumer-http/v1", FLAG, FIELD, "packed_consumer_load",
              witness, replay_guard, verify_process, ("81K-50",), require_guard,
              check_request_time=check_prefill_time, qualification_flag=bench.PACKED_QUALIFICATION_FLAG)


if __name__ == "__main__":
    main(TRIAL)
