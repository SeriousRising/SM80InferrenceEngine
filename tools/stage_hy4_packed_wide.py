"""Plan, stage and replay the wider packed 14K qualification on the W22 guard."""
from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

from stage_hy4_packed_consumer_native import R2, stage
from stage_hy4_cyclic32_native import ROOT, copy, digest, pinned, read, write
from audit_hy4_consume import NORMAL, SAMPLED, aggregate
import bench_hy4 as bench
from packed_consumer_evidence import replay
from packed_guard import CUT_SEAL, RESTORE, WIDE_CAP, WIDE_SERIES, job_for

EXPERIMENT = ROOT / "experiments/hy4"
BASE = "b4430e1a1a261ee8328c58c6e38eda9ac09dd10d4d8635677ae46c224876bdf5"
CUT_BASE = "2ed3edcc2fdf65546ddd1d48581abc640dffd74357a0766025c6a57166f5e8fd"
NORMAL_HTTP = "48655533a302328be5b5f4ce98dad0686380b359954ce1d115c11dbfad0c6632"
ARCHIVES = {
    "historical": "packed-consumer-packed-consumer/packed-consumer-z761kapy",
    "cuts": "packed-native-packed-cuts/packed-cuts-7xnxobby",
    "trained": "trained-kv-owned-14K-50/14K-50-7xsvy5l9",
}
SCOPES = ("consumer_summed", "map_through_consume")


def archived(controller):
    window = controller / ".local/window"
    base = window / "packed-consumer-native-r3/payload"
    inv = read(pinned(base / "inventory.json", BASE))
    incumbent = read(pinned(base / "provenance/w20-incumbent.json", inv["provenance/w20-incumbent.json"]["sha256"]))
    history = window / "continued-qualification"
    first, cuts, trained = (history / ARCHIVES[k] for k in ("historical", "cuts", "trained"))
    if read(first / "locations.json")["manifest_sha256"] != R2:
        raise ValueError("historical packed job inventory differs")
    cut_base = window / "packed-consumer-native-r2/payload"
    pinned(cut_base / "inventory.json", CUT_BASE)
    proofs = [replay(first, incumbent), replay(cuts, incumbent, extension_payload=cut_base)]
    if (proofs[0]["raw_log_sha256"] != bench.PACKED_CONSUMER["component_log_sha256"]
            or proofs[0]["handback_sha256"] != bench.PACKED_CONSUMER["handback_sha256"]
            or proofs[1]["inventory_sha256"] != CUT_SEAL
            or proofs[1]["evidence_scope"] != "guarded physical cut extension"):
        raise ValueError("unexpected archived packed component evidence")
    record = [json.loads(line) for line in (history / "jobs.jsonl").read_text().splitlines()]
    for series, directory, proof in zip(("packed-consumer", "packed-cuts"), (first, cuts), proofs, strict=True):
        if sum(row.get("series") == series and row.get("exit_code") == 0
               and row.get("sha256") == proof["handback_sha256"]
               and Path(row["handback"]).parts[-3:] == (directory.parent.name, directory.name, "handoff.json")
               for row in record) != 1:
            raise ValueError("continued qualification recorder differs from the handback")
    first_run, cuts_run = first / "run", cuts / "run"
    first_exit, cuts_exit = (read(p / "packed-consumer-exit.json") for p in (first_run, cuts_run))
    observed_wall = [
        (datetime.fromisoformat(first_exit["finished_utc"]) - datetime.fromisoformat(first_exit["started_utc"])).total_seconds(),
        (cuts_exit["clock"]["before_ns"] -
         read(cuts_run / "packed-consumer-operator-start.json")["clock"]["before_ns"]) / 1e9,
    ]
    normal, sampled = [read(pinned(trained / f"run/trained/{arm}/14K-50/rounds.jsonl", sha))
                       for arm, sha in (("normal", NORMAL), ("sampled", SAMPLED))]
    tickets = normal["prefill_forwards"]
    if (normal["pp_split"] != 22 or normal["prefill_step_rows"] != [64] * 218 + [48]
            or [(t["past"], t["rows"], t["head"]) for t in tickets] !=
            [(i * 64, 64, "none") for i in range(218)] + [(13952, 48, "last")]
            or any(normal[k] != sampled[k] for k in
                   ("output_ids", "prompt_ids_sha256", "reuse_kv_prefill_pack", "checkpoint_revision"))):
        raise ValueError("frozen trained 14K tickets differ")
    sampled_work = {}
    for ticket in sampled["prefill_forwards"]:
        if not ticket.get("kv_diagnostic"):
            continue
        past, rows = ticket["past"], ticket["rows"]
        sampled_work[past] = {}
        for group in aggregate(ticket):
            heads = 32 if group["kind"] == "dsa" else 64
            stripes = list(bench.packed_consume_stripes(past, rows, heads))
            if group["calls"] != len(stripes) * group["layers"]:
                raise ValueError("observed launch count differs from the frozen dispatch geometry")
            sampled_work[past][group["rank"], heads] = group["consume_ms"]
    if set(sampled_work) != {0, 960, 4032, 8128, 13952}:
        raise ValueError("unexpected trained timing anchors")
    ttft = read(pinned(trained / "run/trained/normal/14K-50/result.json", NORMAL_HTTP))["ttft_seconds"]
    return base, incumbent, proofs, tickets, sampled_work, ttft, observed_wall


def observed_points(proofs, tickets):
    allowed = {(t["past"], t["rows"]) for t in tickets}
    observed = {}
    for proof in proofs:
        for row in proof["cases"]:
            if not all(k in row for k in SCOPES) or (row["past"], row["rows"]) not in allowed:
                continue
            pattern = row["case"].rsplit("-", 1)[-1]
            key = (row["past"], row["rows"], row["heads"], pattern, row["ordinal"])
            if key in observed:
                raise ValueError(f"duplicate component observation {key}")
            # Check each launch's actual stripe, including the remainder.
            stripes = list(bench.packed_consume_stripes(*key[:3]))
            shape = [[first, start, count] for first, _, _, _, start, count in stripes]
            if [s["geometry"] for s in row["stripes"]] != shape:
                raise ValueError(f"component stripe geometry differs at {key}")
            for slab in row["slabs"]:
                match = [x for x in stripes if x[0] == slab["first"]]
                if not match or (slab["rows"], slab["capacity"], slab["stripe"], slab["calls"]) != (
                        match[0][1], match[0][2], match[0][5], len(match)):
                    raise ValueError(f"component slab geometry differs at {key}")
            observed[key] = row
        for rejected in proof.get("failed_cases", ()):
            key = (rejected["past"], rejected["rows"], rejected["heads"],
                   rejected["case"].rsplit("-", 1)[-1], rejected["ordinal"])
            if key in observed or key[:2] not in allowed:
                raise ValueError(f"unexpected failed component case {key}")
            observed[key] = rejected
    return observed


def patterns(past, rows, heads):
    if heads == 64:
        return ("swa",)
    # Before saturation every prior group is compulsory, so spread has identical operands.
    return ("common", "spread") if past + rows > 2048 else ("common",)


def event_seconds(rows):
    # Six measured pairs plus two warmups in each graph scope.
    return sum(sum(map(sum, r[s]["pairs_ms"])) for r in rows for s in SCOPES) * (8 / 6) / 1000


def bounded_plan(proofs, tickets, observed, wall):
    anchors = defaultdict(list)
    for (past, rows, heads, pattern, _), row in observed.items():
        anchors[pattern].append((past, rows, heads, row))
    overhead = max((seconds - event_seconds([r for r in proof["cases"] if SCOPES[0] in r])) /
                   len(proof["cases"]) for seconds, proof in zip(wall, proofs, strict=True))
    selections, points, estimate = {}, [], 25.0
    for ticket in tickets:
        past, rows = ticket["past"], ticket["rows"]
        upcoming = []
        cost = 0
        for heads in (32, 64):
            for pattern in patterns(past, rows, heads):
                if all((past, rows, heads, pattern, card) in observed for card in (0, 1)):
                    continue
                # Round up to the next observed depth. Inflate the P48 tail to P64.
                candidates = anchors[pattern]
                nearby = min((p for p, *_ in candidates if p >= past), default=max(p for p, *_ in candidates))
                ceiling = max(event_seconds([r]) * max(1, rows / n)
                              for p, n, _, r in candidates if p == nearby)
                cost += 2 * (1.75 * ceiling + 1.75 * overhead)
                upcoming.append(dict(past=past, rows=rows, heads=heads, pattern=pattern,
                                     case=f"cut-{past}-p{rows}-{pattern}"))
        if not upcoming:
            continue
        if points and estimate + cost > 420:
            selections[f"packed-wide-{len(selections)+1:02}"] = dict(points=points, estimated_operator_seconds=estimate)
            points, estimate = [], 25.0
        points.extend(upcoming)
        estimate += cost
    if points:
        selections[f"packed-wide-{len(selections)+1:02}"] = dict(points=points, estimated_operator_seconds=estimate)
    return dict(schema="hy4-packed-wide-component/v1", frozen_trained_trace_sha256=NORMAL,
                observed_operator_seconds=wall,
                observed_event_seconds=[event_seconds([r for r in p["cases"] if SCOPES[0] in r]) for p in proofs],
                observed_residual_seconds_per_card_case=overhead, selections=selections)


def qualifying(row):
    def win(stats):
        baseline, candidate = stats["range_ms"]
        return stats["candidate_wins"] == 6 and baseline[0] > candidate[1]
    return all(win(row[k]) for k in SCOPES) and all(win(s) for s in row["stripes"])


def estimate_work(sampled, past, rank, heads):
    if past in sampled:
        return sampled[past][rank, heads]
    anchors = [(p, group[rank, heads]) for p, group in sorted(sampled.items())]
    for (left, lo), (right, hi) in zip(anchors, anchors[1:]):
        if past < right:
            if right == 13952:
                hi *= 64 / 48
            if left == 0 and heads == 64:
                right = 512
            return lo + min(1, (past-left)/(right-left)) * (hi-lo)
    raise ValueError("past exceeds the last trained timing anchor")


def summarize(proofs, tickets, sampled, ttft, observed, errors):
    available = defaultdict(list)
    points = []
    for ticket in tickets:
        past, rows = ticket["past"], ticket["rows"]
        for heads in (32, 64):
            checks = []
            for pattern in patterns(past, rows, heads):
                for card in (0, 1):
                    row = observed.get((past, rows, heads, pattern, card))
                    if row is None:
                        checks.append(dict(pattern=pattern, ordinal=card, verdict="missing"))
                    elif "failure" in row:
                        checks.append(dict(pattern=pattern, ordinal=card, verdict="failed", failure=row["failure"]))
                    else:
                        checks.append(dict(pattern=pattern, ordinal=card,
                                           verdict="win" if qualifying(row) else "miss", timing=row))
            control = (past, rows) in bench.PACKED_CONSUMER_TICKETS
            won = all(check["verdict"] == "win" for check in checks)
            if won and not control:
                available[past, rows].append(heads)
            points.append(dict(past=past, rows=rows, heads=heads, checks=checks,
                               admitted=control or won, historical_control=control))
    additions = [dict(past=past, rows=rows, heads=heads) for (past, rows), heads in sorted(available.items())]
    receipt = dict(schema=bench.PACKED_QUALIFICATION_SCHEMA, physical_component_passed=True,
                   card_uuids=bench.PACKED_QUALIFICATION_CARDS,
                   control_cubin_sha256=bench.PACKED_CONSUMER["control_cubin_sha256"],
                   candidate_cubin_sha256=bench.PACKED_CONSUMER["cubin_sha256"],
                   archive_log_sha256s=sorted({r["raw_log_sha256"] for r in proofs}), geometry=additions)
    totals = {}
    for label, selected in (("current", [p for p in points if p["historical_control"]]),
                            ("qualified", [p for p in points if p["admitted"]]), ("all", points)):
        launches, work = [0, 0], [0., 0.]
        locations = defaultdict(set)
        for point in selected:
            past, rows, heads = (point[k] for k in ("past", "rows", "heads"))
            locations[past].add(heads)
            count = sum(1 for _ in bench.packed_consume_stripes(past, rows, heads))
            for card, layers in enumerate((7, 5) if heads == 32 else (15, 15)):
                launches[card] += count * layers
                work[card] += estimate_work(sampled, past, card, heads) / 1000
        totals[label] = dict(tickets=len(locations), fully_covered_tickets=sum(len(h) == 2 for h in locations.values()),
                             launches_by_rank=launches, estimated_consume_seconds_by_rank=work,
                             summed_consume_seconds_over_reference_ttft=sum(work) / ttft)
    report = dict(schema="hy4-packed-wide-coverage/v1", trained_reference_ttft_seconds=ttft,
                  trained_reference_prefill_seconds=sum(t["elapsed_ns"] for t in tickets) / 1e9,
                  trained_time_scope="sampled per-rank CUDA event sums, interpolated at unsampled past positions",
                  component_operand_scope="synthetic exact-position common/spread DSA and SWA",
                  coverage=totals, archive_errors=errors, points=points)
    return report, receipt


def stage_components(base, plan, out):
    out.mkdir(mode=0o700, parents=True)
    payload = out / "payload"
    inv = read(base / "inventory.json")
    updated = {"jobs.json", "packed_guard.py", "trained/packed_consumer_evidence.py", "packed-consumer/inventory.json",
               "trained/tools/verify_hy4_packed_consumer.py"}
    for name, member in inv.items():
        if member["group"] in ("common", "cuts") and name not in updated and name != "run_packed_consumer.py":
            copy(base / name, payload / name, member["sha256"])
    for name, dest in (("packed_guard.py", "packed_guard.py"), ("run_packed_wide.py", "run_packed_wide.py"),
                       ("packed_consumer_evidence.py", "trained/packed_consumer_evidence.py")):
        copy(EXPERIMENT / name, payload / dest)
    copy(ROOT / "tools/verify_hy4_packed_consumer.py", payload / "trained/tools/verify_hy4_packed_consumer.py")
    component = payload / "packed-consumer"
    pinned(component / "w12.cubin", bench.PACKED_CONSUMER["control_cubin_sha256"])
    pinned(component / "packed.cubin", bench.PACKED_CONSUMER["cubin_sha256"])
    write(component / "wide-plan.json", plan)
    write(component / "inventory.json", {p.relative_to(component).as_posix(): digest(p)
                                        for p in sorted(component.rglob("*")) if p.is_file()})
    seal = digest(component / "inventory.json")
    preflights = {}
    for series in plan["selections"]:
        stdout = subprocess.check_output([sys.executable, "-B", str(payload / "run_packed_wide.py"),
                                          "--bundle", str(component), "--seal", seal, "--series", series])
        preflights[series] = bench.sha(stdout)
    write(payload / "wide-preflight-sha256.json", preflights)
    jobs = payload / "jobs.py"
    old_dry = '''        with (run / (row["label"] + "-preflight.log")).open("xb") as log:
            result = subprocess.run(argv, cwd=bundle, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=PREFLIGHT_SECONDS, env=env)
        require(result.returncode == 0, f"CPU preflight failed: {log.name} under {run}")'''
    new_dry = '''        stdout = run / (row["label"] + "-preflight.log")
        with stdout.open("xb") as log, stdout.with_suffix(".stderr").open("xb") as err:
            result = subprocess.run(argv, cwd=bundle, stdout=log, stderr=err, timeout=PREFLIGHT_SECONDS, env=env)
        require(result.returncode == 0, f"CPU preflight failed: {stdout} under {run}")
        require(sha(stdout) == read(bundle / "wide-preflight-sha256.json")[series],
                "CPU preflight stdout differs from the sealed series")'''
    remote = payload / "remote.py"
    old_live = '''    with (root / (row["label"] + ".log")).open("xb") as log:
        proc = subprocess.Popen(argv, cwd=bundle, stdout=log, stderr=subprocess.STDOUT,'''
    new_live = '''    stdout = root / (row["label"] + ".log")
    with stdout.open("xb") as log, stdout.with_suffix(".stderr").open("xb") as err:
        proc = subprocess.Popen(argv, cwd=bundle, stdout=log, stderr=err,'''
    for script, old, new in ((jobs, old_dry, new_dry), (remote, old_live, new_live)):
        original = script.read_text()
        if original.count(old) != 1:
            raise ValueError(f"unrecognized W22 output capture in {script.name}")
        script.write_text(original.replace(old, new))
    write(payload / "jobs.json", dict(schema="hy4-w22-qualification/v1", series={
        series: dict(group="cuts", rows=[job_for(series, wide_seal=seal)], min_pause=WIDE_CAP + RESTORE)
        for series in plan["selections"]}))
    launcher = (base.parent / "launch.py").read_text()
    old = 'PAYLOAD / "provenance/w20-incumbent.json", "--extension"]'
    if launcher.count(old) != 1:
        raise ValueError("unrecognized packed cut replay in the archived controller launcher")
    (out / "launch.py").write_text(launcher.replace(old, old.replace('"--extension"', '"--wide-series", args.series')))
    (out / "launch.py").chmod(0o700)
    write(payload / "inventory.json", {p.relative_to(payload).as_posix(): dict(
        group="cuts" if p.is_relative_to(component) else "common", executable=False, sha256=digest(p))
        for p in sorted(payload.rglob("*")) if p.is_file()})
    (out / "inventory.sha256").write_text(f"{digest(payload / 'inventory.json')}  payload/inventory.json\n")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--controller", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--components", type=Path)
    parser.add_argument("--components-pin", help="sealed component payload digest when replaying guarded archives")
    parser.add_argument("--archive", type=Path, action="append", default=[])
    parser.add_argument("--serving", type=Path)
    for flag in ("elf", "repeat-elf", "source"):
        parser.add_argument(f"--{flag}", type=Path)
    args = parser.parse_args()
    if args.archive and not (args.components and args.components_pin):
        parser.error("replaying archives requires the staged component bundle and its payload digest")
    if args.serving and not all((args.elf, args.repeat_elf, args.source)):
        parser.error("serving requires two release ELFs and the runtime source archive")
    base, incumbent, proofs, tickets, sampled, ttft, wall = archived(args.controller.resolve())
    observed = observed_points(proofs, tickets)
    plan = bounded_plan(proofs, tickets, observed, wall)
    errors = {}
    if args.components_pin:
        payload = args.components.resolve() / "payload"
        inv = read(pinned(payload / "inventory.json", args.components_pin))
        path = "packed-consumer/wide-plan.json"
        if read(pinned(payload / path, inv[path]["sha256"])) != plan:
            raise ValueError("component payload does not match the frozen wide plan")
        seen = set()
        for archive in args.archive:
            try:
                series = read(archive / "locations.json")["series"]
                if not WIDE_SERIES.fullmatch(series) or series not in plan["selections"] or series in seen:
                    raise ValueError("unexpected or repeated component selection")
                proof = replay(archive, incumbent, extension_payload=payload, wide_series=series)
                if proof["evidence_scope"] != "guarded physical wide component":
                    raise ValueError("the archive does not contain physical two-card evidence")
                evidence = observed_points([proof], tickets)
                if observed.keys() & evidence.keys():
                    raise ValueError("duplicate or conflicting physical point")
            except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
                errors[str(archive)] = str(exc)
                continue
            seen.add(series)
            observed.update(evidence)
            proofs.append(proof)
    elif args.components:
        stage_components(base, plan, args.components.resolve())
    report, receipt = summarize(proofs, tickets, sampled, ttft, observed, errors)
    report["selection_opportunity"] = {}
    for name, batch in plan["selections"].items():
        shapes = {(r["past"], r["rows"], r["heads"]) for r in batch["points"]}
        report["selection_opportunity"][name] = dict(
            launches_by_rank=[
                sum(sum(1 for _ in bench.packed_consume_stripes(past, rows, heads)) *
                    ((7, 5)[card] if heads == 32 else 15) for past, rows, heads in shapes)
                for card in (0, 1)],
            estimated_consume_seconds_by_rank=[
                sum(estimate_work(sampled, past, card, heads) for past, _, heads in shapes) / 1000
                for card in (0, 1)])
    args.report.mkdir(mode=0o700, parents=True)
    write(args.report / "coverage.json", report)
    write(args.report / "component-plan.json", plan)
    if receipt["geometry"]:
        proof_path = args.report / "qualification.json"
        write(proof_path, receipt)
        if args.serving:
            stage(args.controller.resolve(), args.elf.resolve(), args.repeat_elf.resolve(),
                  args.source.resolve(), args.serving.resolve(), qualification=proof_path)
    elif args.serving:
        raise ValueError("no qualified widened dispatches")


if __name__ == "__main__":
    main()
