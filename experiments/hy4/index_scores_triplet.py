"""Run the sealed W22 needle with the same ELF and W8/tiled/W8 score dispatch."""

import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError as WaitTimeout
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
import long21 as w22
from native_campaign import check, digest, flag, read, save

ROOT = Path(__file__).resolve().parent
BENCH = w22.bench
NATIVE = w22.native
FIELD, FLAG = BENCH.INDEX_SCORE_FIELD, BENCH.INDEX_SCORE_FLAG
SIDES = ("off-before", "on", "off-after")
POLICY = "serial-q1"
# Historical W22 requests took 740 s at 14K and 5,344 s at 81K.
CAP = {"14K-50": 1200, "81K-50": 7800}
CASES = (*CAP, "244K-50", "1M-50")
STARTUP_SECONDS = 1800
CARDS = ("GPU-a8100439-6342-27fc-dd1a-f8dddf7e07c2", "GPU-f03b4a79-10cd-4acf-47de-be6a4d056cd8")


def load(pin):
    path = ROOT / "campaign.json"
    check(digest(path) == pin, "detached campaign digest differs")
    plan = read(path)
    check(plan["schema"] == "hy4-w22-index-score-triplet/v1"
          and plan["elf_sha256"] == plan["files"]["sm80-serve"], "campaign or ELF identity differs")
    for name, expected in plan["files"].items():
        file = ROOT / name
        check(file.resolve() == file and file.is_relative_to(ROOT) and digest(file) == expected,
              f"campaign member differs: {name}")
    release = read(ROOT / "provenance/release.json")
    check(release["elf_sha256"] == plan["elf_sha256"] and release["source_commit"] == plan["source_commit"]
          and release["source_tar_sha256"] == plan["files"]["release-source.tar.gz"]
          and release["patch_sha256"] == plan["files"]["release.patch"],
          "release source, patch or ELF pin differs")
    return plan


def preflight(plan, args, projection, selected, cases):
    commands = {}
    normal_argv, reports = None, {}
    for side in SIDES:
        folder = args.run / side
        folder.mkdir()
        argv = w22.launch(plan | {"argv": plan["argv"] + ([FLAG, "@BUNDLE@/index-scores"] if side == "on" else [])},
                          folder, SimpleNamespace(policy=POLICY, desktop_repo=args.desktop_root))
        commands[side] = argv
        normalized = BENCH.comparable_argv(argv)
        if side == "on":
            i = normalized.index(FLAG)
            del normalized[i:i + 2]
        if normal_argv is None:
            normal_argv = normalized
        check(normalized == normal_argv, "same-ELF commands differ beyond the scorer and per-launch paths")
        # Scratch and memory planning must be byte-identical for all three arms.
        w22.preflight(plan, argv, folder, POLICY, cases, projection)
        for name in cases:
            report = read(folder / f"{name}-dry.json")
            startup = [json.loads(line) for line in (folder / f"{name}-dry-startup.jsonl").read_bytes().splitlines()]
            expected = selected if side == "on" else None
            check(report.get(FIELD) == startup[0]["identity"].get(FIELD) == expected
                  and startup[-1]["outcome"] == "dry_run", f"CPU selector identity differs for {side}/{name}")
            report.pop(FIELD, None)
            if side == SIDES[0]:
                reports[name] = report
            check(report == reports[name], f"CPU request or allocation plan differs for {side}/{name}")
    save(args.run / "preflight.json", {"passed": True, "mode": "desktop" if args.desktop_root else "operator",
         "cases": cases, "sides": SIDES, "elf_sha256": plan["elf_sha256"], "selector": selected,
         "allocation_plan_identical": True, "cuda_opened": False})
    return commands


def fingerprint(trace):
    request = ("prompt_ids_sha256", "output_ids", "prefill_output_ids", "prefill_proposal_count", "verification_policy")
    rounds = ("index", "verification_policy", "proposed_ids", "accepted", "emitted_ids",
              "target_forward_count", "target_forward_rows", "verify_rows", "next_proposal_count")
    return {k: trace[k] for k in request} | {"rounds": [{k: r[k] for k in rounds} for r in trace["rounds"]]}


def collect(plan, name, leg, worker, process):
    case, = read(ROOT / plan["requests"][name])["requests"]
    packet = (leg / (name + "-body.json")).read_bytes()
    check(BENCH.sha(packet) == case["request_sha256"], "request bytes changed")
    out = leg / name
    out.mkdir()
    row = {"input_tokens": case["input_tokens"]}
    trace_path = leg / "rounds.jsonl"
    offset = trace_path.stat().st_size
    transport = BENCH.Phase2Transport(NATIVE.URL, CAP[name])
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(w22.stream_client, case, packet, transport, out, row,
                                     lambda: save(out / "latest.json", row))
            try:
                while not future.done():
                    try:
                        future.result(timeout=min(5, max(0, transport.deadline - time.monotonic())))
                    except WaitTimeout:
                        check(time.monotonic() < transport.deadline, "request timed out")
                        worker.sample(require_ready=True)
                future.result()
            finally:
                transport.cancel("request finished")
        w22.qualified(case, row, trace_path, offset, process, out)
        trace = read(out / "rounds.jsonl")
        totals = BENCH.checked_index_score_dispatches(trace, process["frozen"])
        check(totals is not None, "missing committed scorer dispatches")
        past = 0
        timings = []
        for step in trace["prefill_forwards"]:
            rows = min(64, case["input_tokens"] - past)
            check(rows > 0 and (step["past"], step["rows"]) == (past, rows)
                  and step["head"] == ("last" if past + rows == case["input_tokens"] else "none")
                  and type(step["elapsed_ns"]) is int and step["elapsed_ns"] > 0, "invalid prefill ticket")
            timings.append({key: step[key] for key in ("ticket", "past", "rows", "elapsed_ns", "index_scores_by_rank")})
            past += rows
        check(past == case["input_tokens"] and all(bool(r["candidate"]) == (leg.name == "on") for r in totals),
              "prefill count or candidate rank coverage differs")
        row.update(index_scores_by_rank=totals, prefill_forwards=timings,
                   prefill_commit_seconds=sum(t["elapsed_ns"] for t in timings) / 1e9,
                   fingerprint=fingerprint(trace), outcome="passed")
        save(out / "result.json", row)
        return row
    except BaseException as error:
        save(out / "result.json", row | {"outcome": "failed", "error": str(error) or type(error).__name__})
        raise


def live(plan, leg, argv, projection, identity, cases):
    NATIVE.no_owner()
    rig = w22.power_cards()
    check(tuple(row[1] for row in rig) == CARDS, "cards differ from the R4 physical proof")
    peak = read(leg / "14K-50-dry.json")["resident_allocation_plan"]["startup_peak_bytes_per_rank"]
    check(all(int(card[2]) * 2**20 > required for card, required in zip(rig, peak, strict=True)),
          "free GPU memory is below the authenticated startup allocation")
    save(leg / "rig.json", rig)
    with (leg / "server.log").open("xb") as log, (leg / "owners.jsonl").open("x") as owners:
        proc = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        worker = NATIVE.Worker(proc, argv, set(CARDS), False, owners)
        try:
            deadline = time.monotonic() + STARTUP_SECONDS
            while time.monotonic() < deadline:
                if worker.sample() and NATIVE.idle(health := NATIVE.get_health(BENCH)):
                    break
                time.sleep(1)
            else:
                raise TimeoutError("native worker did not reach idle readiness")
            frozen, instance = BENCH.process_info(worker.pid, NATIVE.URL)
            check(frozen["binary_sha256"] == plan["elf_sha256"]
                  and frozen["argv_sha256"] == BENCH.digest(BENCH.comparable_argv(argv))
                  and instance["launch_argv_sha256"] == BENCH.digest(argv[1:])
                  and frozen.get(FIELD) == identity and frozen.get(w22.PROJECTION) == projection
                  and frozen["verification_policy"] == POLICY and frozen["k"] == 5
                  and frozen.get("pp_split", 22) == 22 and frozen["reuse_kv_prefill"] and frozen["strict_q1"]
                  and frozen["device_ordinals"] == [0, 1] and not frozen["trace_experts"] and not frozen["nvtx"]
                  and all(frozen[k] == v for k, v in w22.GEOMETRY.items()), "wrong measured process")
            files = plan["files"]
            pins = {name.removeprefix("packs/"): value for name, value in files.items() if name.startswith("packs/")}
            pins.update(rope_phase_cache=NATIVE.ROPE_SHA, dfly2_cubin=files["dfly/dfly-serving-v1.cubin"],
                        dfly2_kernel_manifest=files["dfly/manifest.json"])
            BENCH.selected_target_pack(w22.PROJECTION, ROOT / "projection", ROOT / "allowlist.json", pins)
            if identity is not None:
                BENCH.selected_target_pack(FIELD, ROOT / "index-scores", None, pins)
            check(all(pins.get(k) == v for k, v in frozen["artifacts"].items()), "loaded artifact pin differs")
            startup = [json.loads(line) for line in (leg / "startup-trace.jsonl").read_bytes().splitlines()]
            check(startup[-1]["outcome"] == "listener_ready" and startup[0]["pid"] == worker.pid
                  and startup[0]["identity"]["process_epoch"] == instance["process_epoch"]
                  and startup[0]["identity"].get(FIELD) == identity, "selector startup receipt differs")
            process = {"frozen": frozen, "instance": instance, w22.PROJECTION: projection, "first_idle_health": health}
            save(leg / "process.json", process)
            results = {}
            for name in cases:
                check(BENCH.attest(frozen, worker.pid, 5, require_http_instance=True)[1] == instance,
                      "worker epoch differs before request")
                results[name] = collect(plan, name, leg, worker, process)
                NATIVE.idle_until(BENCH, lambda: worker.sample(require_ready=True), time.monotonic() + 60)
                check(BENCH.attest(frozen, worker.pid, 5, require_http_instance=True)[1] == instance,
                      "worker epoch differs after request")
            return results
        finally:
            try:
                worker.stop_worker()
            finally:
                NATIVE.scoped_stop(proc)
            NATIVE.no_owner()


def compare(results, cases):
    report = {}
    for name in cases:
        before, on, after = (results[side][name] for side in SIDES)
        check(before["fingerprint"] == on["fingerprint"] == after["fingerprint"],
              f"token IDs or DFly verification differ for {name}")
        rows = [row["prefill_forwards"] for row in (before, on, after)]
        matched = []
        for a, b, c in zip(*rows, strict=True):
            check((a["past"], a["rows"]) == (b["past"], b["rows"]) == (c["past"], c["rows"]),
                  "prefill boundaries differ between arms")
            candidate = any(rank["candidate"] for rank in b["index_scores_by_rank"])
            matched.append({"past": b["past"], "rows": b["rows"], "groups": (b["past"] + b["rows"]) // 4,
                            "candidate": candidate, "prefill_wall_ns": [t["elapsed_ns"] for t in (a, b, c)]})
        report[name] = {
            "greedy_and_verify_exact": True,
            "arms": {side: {key: results[side][name][key] for key in
                           ("ttft_seconds", "client_wall_seconds", "prefill_commit_seconds", "index_scores_by_rank")}
                     for side in SIDES},
            "matched_ticket_wall": matched,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, default="14K-50")
    parser.add_argument("--desktop-root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    check(args.plan.resolve() == ROOT / "campaign.json", "campaign must be adjacent to the runner")
    check(not args.execute or args.desktop_root is None, "desktop override is CPU-only")
    check(not args.execute or args.case in CAP, "244K and 1M are packaged for CPU preflight")
    os.umask(0o077)
    args.run = args.run.resolve()
    args.run.mkdir()
    plan = load(args.plan_sha256)
    cases = tuple(dict.fromkeys(("14K-50", args.case)))
    projection = w22.projection_identity(plan)
    identity = BENCH.selected_target_pack(FIELD, ROOT / "index-scores", None, {})
    commands = preflight(plan, args, projection, identity, cases)
    if not args.execute:
        return
    def interrupt(sig, _):
        for value in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(value, signal.SIG_IGN)
        raise KeyboardInterrupt(signal.Signals(sig).name)
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, interrupt)
    results = {side: live(plan, args.run / side, commands[side], projection, identity if side == "on" else None, cases)
               for side in SIDES}
    save(args.run / "triplet.json", {"schema": "hy4-w22-index-score-triplet-result/v1", "side_order": SIDES,
         "elf_sha256": plan["elf_sha256"], "cases": compare(results, cases)})


if __name__ == "__main__":
    main()
