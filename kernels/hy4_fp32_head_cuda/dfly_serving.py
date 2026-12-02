"""Run a same-ELF unprofiled W17 k5 triplet with one fixed target head."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import events17 as w17
import native_campaign as native
from native_campaign import check, digest, read, save

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments/hy4"))
from nsight_normal import load_wave

BENCH = native.ready_bench(ROOT)
ORDER = ("control-before", "candidate", "control-after")
WAVES = ("c1", "c2")
PROPOSAL = "dfly_proposal_head"
TARGET = "ordered_head_singleton"
FLAG = "--hy4-dfly-proposal-head-v1"
PROOF_FLAG = "--hy4-dfly-proposal-head-qualification-sha256"
TARGET_FLAG = "--hy4-ordered-head-singleton-v1"
STARTUP_LIMIT = 800
WAVE_LIMIT = 150


def records(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def stable_command(argv):
    flags = list(w17.ordinary(argv))
    for flag in (FLAG, PROOF_FLAG):
        if flag in flags:
            start = flags.index(flag)
            del flags[start:start + 2]
    return flags


def preflight(args, plan, inputs):
    head = ROOT / "head"
    proof = head / "proposal-qualification.json"
    sealed = proof.is_file()
    check(not args.execute or sealed, "serving awaits an authenticated component receipt")
    expected_target = args.target == "r2"
    arms = []
    bodies = args.run / "requests"
    bodies.mkdir()
    for name, lanes in inputs.items():
        for i, case in enumerate(lanes):
            save(bodies / f"{name}-{i}.json", case["request"])
    for name in ORDER:
        leg = args.run / name
        argv = w17.argv_for(plan, args.run, dict(label=name, k=5, policy="serial-q1", every=None),
                            args.desktop_root)
        selected = name == "candidate" and sealed
        if expected_target:
            argv[-3:-3] = [TARGET_FLAG, str(head)]
        if selected:
            argv[-3:-3] = [FLAG, str(head), PROOF_FLAG, digest(proof)]
        (leg / "service-argv.json").write_text(json.dumps(argv, indent=2) + "\n")
        check(not any(flag in argv for flag in (*w17.PROFILE_FLAGS, "--hy4-nvtx", "--trace-experts")),
              "timing requires ordinary unprofiled serving")
        dry = json.loads(subprocess.check_output(argv[:-3], cwd=ROOT, timeout=120,
                                                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}))
        check(dry["mode"] == "dry_run" and dry["strict_q1"] and dry["reuse_kv_prefill"]
              and dry["prefix_cache_entries"] == 0 and dry["target_manifests_checked"]
              and dry["tokenizer_checked"], "ordinary k5 dry plan differs")
        target = dry.get(TARGET)
        candidate = dry.get(PROPOSAL)
        check(bool(target) == expected_target and bool(candidate) == selected, "selector identity differs")
        if target:
            check(target["scope"] == "target_singleton", "wrong target selector scope")
        if selected:
            check(candidate["scope"] == "dfly2_proposal" and candidate["projections_per_block"] == 5
                  and candidate["qualification_sha256"] == digest(proof), "wrong proposal selector scope")
        save(leg / "plan.json", dry)
        if name != "control-after":
            for wave, lanes in inputs.items():
                for i, case in enumerate(lanes):
                    label = f"{wave}-{i}"
                    check(w17.dry_elf(argv, bodies / (label + ".json"), leg, label) == 0,
                          f"request admission failed: {label}")
                    request = read(leg / (label + ".json"))["request"]
                    check(request["prompt_tokens"] == case["prompt_tokens"] and not request["generation_executed"],
                          f"request token geometry differs: {label}")
        arms.append((leg, argv, target, candidate))
    plans = []
    for leg, argv, *_ in arms:
        plan = read(leg / "plan.json")
        for key in (PROPOSAL, "instance_id", "round_trace"):
            plan.pop(key, None)
        plans.append((stable_command(argv), plan))
    check(plans[0] == plans[1] == plans[2], "same-ELF allocation or ordinary flags differ")
    save(args.run / "preflight.json", dict(passed=True, proposal_ready=sealed, cuda_opened=False,
                                             elf_sha256=plan_pin(), target_regime=args.target,
                                             order=ORDER, waves=WAVES))
    return arms


def plan_pin():
    return digest(ROOT / "sm80-serve")


def live(arm, inputs, elf):
    leg, argv, target, candidate = arm
    native.no_owner()
    cards = native.gpu_table("index,uuid,memory.free,memory.total,power.limit")
    allocation = read(leg / "plan.json")["resident_allocation_plan"]["startup_peak_bytes_per_rank"]
    check([r[0] for r in cards] == ["0", "1"] and all(
        int(r[2]) * 2**20 > size for r, size in zip(cards, allocation, strict=True)), "insufficient GPU memory")
    with (leg / "server.log").open("xb") as log, (leg / "owned-process-samples.jsonl").open("x") as owned:
        proc = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        worker = native.Worker(proc, argv, {r[1] for r in cards}, False, owned)
        monitor = lambda: worker.sample(require_ready=True)
        try:
            deadline = time.monotonic() + STARTUP_LIMIT
            while time.monotonic() < deadline:
                if worker.sample() and native.idle(native.get_health(BENCH)):
                    break
                time.sleep(.25)
            else:
                raise TimeoutError("normal k5 worker did not become ready")
            monitor()
            service, instance = BENCH.process_info(worker.pid, native.URL)
            startup = records(leg / "startup-trace.jsonl")[0]["identity"]
            check(service["binary_sha256"] == elf and service["k"] == 5
                  and service["verification_policy"] == "serial-q1"
                  and service["argv_sha256"] == BENCH.digest(BENCH.comparable_argv(argv))
                  and startup.get(TARGET) == target and startup.get(PROPOSAL) == candidate,
                  "worker command or selector attestation differs")
            save(leg / "process.json", dict(frozen=service, instance=instance, pid=worker.pid, argv=argv))
            for name, lanes in inputs.items():
                out = leg / name
                out.mkdir()
                native.idle_until(BENCH, monitor, time.monotonic() + 30)
                check(BENCH.attest(service, worker.pid, 5, require_http_instance=True)[1] == instance,
                      "worker changed before timed HTTP wave")
                check(w17.wave_client(BENCH, native.ORIGIN, lanes, out, leg / "rounds.jsonl",
                                      service, instance, WAVE_LIMIT), f"HTTP contract failed at {leg.name}/{name}")
                native.idle_until(BENCH, monitor, time.monotonic() + 30)
                check(BENCH.attest(service, worker.pid, 5, require_http_instance=True)[1] == instance,
                      "worker changed during timed HTTP wave")
                round_rows = records(out / "rounds.jsonl")
                check(all(r.get(TARGET) == target and r.get(PROPOSAL) == candidate
                          and r["prefill_proposal_count"] == 5 for r in round_rows),
                      "request selector identity or first proposal differs")
                check(all(any(len(round_["proposed_ids"]) == 5 for round_ in r["rounds"])
                          for r in round_rows), "HTTP request failed to exercise the k5 proposer")
        finally:
            try:
                worker.stop_worker()
            finally:
                native.scoped_stop(proc)
            deadline = time.monotonic() + 12
            while time.monotonic() < deadline and (native.listener() is not None or native.compute_owners()):
                time.sleep(.25)
            native.no_owner()


def fingerprint(row):
    header = ("prompt_ids_sha256", "output_ids", "prefill_output_ids", "prefill_proposal_count",
              "verification_policy", "sampling")
    decision = ("index", "verification_policy", "proposed_ids", "accepted", "emitted_ids",
                "target_forward_count", "target_forward_rows", "verify_rows", "next_proposal_count")
    return ([row[k] for k in header], [[r[k] for k in decision] for r in row["rounds"]])


def compare(args, arms):
    waves = {}
    for name in WAVES:
        runs = []
        for leg, *_ in arms:
            folder = leg / name
            run = read(folder / "run.json")
            if name == "c2":
                check(run["residency"]["all_full_prompts_overlap"], "C2 did not retain simultaneous full prompts")
            by_id = {r["response_id"]: fingerprint(r) for r in records(folder / "rounds.jsonl")}
            keys = ("request_sha256", "output_ids", "content", "finish_reason", "cached_tokens")
            parity = [([s[k] for k in keys], by_id[s["response_id"]]) for s in run["samples"]]
            runs.append((run, parity))
        check(runs[0][1] == runs[1][1] == runs[2][1], f"HTTP token, text or decision drift for {name}")
        wall = [r["wall_s"] for r, _ in runs]
        waves[name] = dict(wall_seconds=wall, flank_range_seconds=[min(wall[::2]), max(wall[::2])],
                           speedup_vs_flank_mean=(wall[0] + wall[2]) / (2 * wall[1]),
                           ttft_seconds_by_lane=[[s.get("http_ttft_content_s") for s in r["samples"]]
                                                 for r, _ in runs],
                           tokens_per_wall_second=[r["completion_tokens_per_wall_s_including_eos"] for r, _ in runs])
    save(args.run / "comparison.json", dict(passed=True, order=ORDER, profile="A", target_regime=args.target,
                                              timed_short_waves=6, cuda_profiling=False,
                                              whole_serving_ceiling=None, waves=waves))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--desktop-root", type=Path)
    parser.add_argument("--target", required=True, choices=("incumbent", "r2"))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    check(not args.execute or args.desktop_root is None, "desktop paths cannot execute")
    args.run.mkdir(mode=0o700)
    plan = read(ROOT / "campaign.json")
    check(plan_pin() == plan["elf_sha256"], "same-ELF campaign digest differs")
    inputs = {name: load_wave(ROOT / "profiler/short-waves.json", native.WAVE_SHA, name) for name in WAVES}
    arms = preflight(args, plan, inputs)
    if args.execute:
        for arm in arms:
            live(arm, inputs, plan["elf_sha256"])
        compare(args, arms)


if __name__ == "__main__":
    main()
