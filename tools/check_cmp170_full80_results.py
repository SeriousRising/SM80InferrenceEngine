"""Verify full80 receipt tables using only the portable JSON and the standard library."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median


DEPTHS = ("8k", "96k", "185k")
BEFORE, PACKED, BOTH, DIRECT, AFTER = LABELS = tuple(
    "full80-" + name for name in ("before", "packed", "both", "direct", "after")
)
MODES = dict(zip(LABELS, ("stock", "score-only", "both", "attention-only", "stock")))
CANDIDATES = (PACKED, BOTH, DIRECT)
WORKLOADS = ("prime", "cold", "deep", "seeded", "decode")
GROUP_CASES = {
    "cold": [(d, i, None) for i in range(5) for d in DEPTHS[:2]],
    "deep": [(DEPTHS[2], 0, family) for family in range(211, 216)],
    "seeded": [(d, 0, 207) for d in DEPTHS[:2]],
}
METRICS = ("earliest_first", "latest_first", "last_done")
MEASURED_SOURCE = "186b95559168b9342450f58fa8b20155eb363eb6"
DEVICE_ORDER = ["01:00.0", "02:00.0"]
CRITERIA = dict(deep_latest_first_median_reduction_pct=3, faster_pairs_at_least=4, pairs=5,
                shallow_and_cached_decode_median_loss_below_pct=3,
                bracket="Same deep depth against both stock processes",
                combined="Also clear both stock and both individual kernel comparisons at the same deep depth")
LAUNCH_FIELDS = ("binary_sha256", "layer_manifest_sha256", "tokenizer_wrapper_sha256",
                 "tokenizer_helper_sha256", "argv_except_qsa_sha256")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def object_digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def read_json(path):
    def unique(pairs):
        fields = dict(pairs)
        require(len(fields) == len(pairs), "duplicate JSON field")
        return fields

    def invalid_constant(value):
        raise ValueError(f"invalid JSON number {value}")

    return json.loads(path.read_bytes(), object_pairs_hook=unique, parse_constant=invalid_constant)


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def seconds(value):
    return type(value) in (int, float) and isfinite(value)


def request_plan():
    yield ("prime", "96k:739:greedy", "first", 8)
    for kind, cases in GROUP_CASES.items():
        for depth, trial, family in cases:
            case = [depth, trial] if family is None else [depth, trial, family]
            for branch in range(3):
                yield (kind, case, branch, 512 if kind == "cold" else 128)
    for depth in DEPTHS[:2]:
        for trial in range(5):
            for stage in ("first", "repeat"):
                yield ("decode", f"{depth}:{trial}:greedy", stage, 512)


def process_digest(label, process):
    fields = {key: value for key, value in process.items() if key != "evidence_sha256"}
    return object_digest([label, fields])


def check_process(receipt, label):
    arm = receipt["processes"][label]
    pid, started = arm["pid"], arm["started_epoch"]
    require(type(pid) is int and pid > 0 and seconds(started) and started > 0
            and arm["mode"] == MODES[label], f"{label}: invalid process identity")
    require(process_digest(label, arm) == arm["evidence_sha256"], f"{label}: process evidence digest mismatch")
    require(all(is_digest(arm[k]) for k in (*LAUNCH_FIELDS, "qsa_manifest_sha256", "request_log_lines_sha256")),
            f"{label}: invalid provenance digest")
    key = arm["ordered_request_fields_sha256"]
    requests = receipt["request_manifests"][key]
    require(object_digest(requests) == key, f"{label}: request manifest digest mismatch")
    require(len(requests) == arm["requests"] == 72 and arm["generated_ids"] == 28296,
            f"{label}: incorrect request totals")

    jobs = arm["workload_files"]
    require(set(jobs) == set(WORKLOADS) == set(arm["request_offsets_s"]) == set(arm["telemetry_per_workload"]),
            f"{label}: incomplete workload evidence")
    previous = started
    for kind in WORKLOADS:
        job = jobs[kind]
        begin, end = job["started_epoch"], job["ended_epoch"]
        require(seconds(begin) and seconds(end) and previous <= begin < end and type(job["pid"]) is int
                and job["pid"] == pid and type(job["exit_code"]) is int and job["exit_code"] == 0
                and is_digest(job["sha256"]), f"{label}/{kind}: invalid job provenance")
        previous = end

    offsets = {kind: iter(arm["request_offsets_s"][kind]) for kind in WORKLOADS}
    times = {kind: [] for kind in WORKLOADS}
    warm = {depth: [] for depth in DEPTHS[:2]}
    for i, (row, (kind, case, member, count)) in enumerate(zip(requests, request_plan(), strict=True)):
        where = f"{label}/{kind} request {i}"
        member_key = "branch" if kind in GROUP_CASES else "stage"
        require(canonical([row["workload"], row["case"], row[member_key], row["generated_tokens"]])
                == canonical([kind, case, member, count]) and row["finish"] == "length",
                f"{where}: unexpected workload order, identity or completion")
        cached, prompt = row["previously_cached"], row["prompt_tokens"]
        require(type(cached) is int and type(prompt) is int and 0 <= cached <= prompt and prompt > 0,
                f"{where}: invalid prompt or cache credit")
        require((kind == "decode" or cached == 0) and (member != "repeat" or cached > 0),
                f"{where}: invalid cold or repeat cache credit")
        require(all(is_digest(row[k]) for k in ("prompt_sha256", "output_ids_sha256", "output_text_sha256")),
                f"{where}: invalid request digest")
        clock = next(offsets[kind], ())
        require(len(clock) == 3 and all(map(seconds, clock)), f"{where}: missing or invalid timings")
        begin, first, done = clock
        job = jobs[kind]
        require(0 <= begin < first < done <= job["ended_epoch"] - job["started_epoch"],
                f"{where}: offsets outside the workload interval")
        require(kind in GROUP_CASES or begin == 0, f"{where}: incorrect singleton origin")
        times[kind].append(clock)
        if member == "repeat":
            rate = (count - 1) / (done - first)
            require(isfinite(rate), f"{where}: invalid decode rate")
            warm[case.split(":")[0]].append(rate)
    require(all(next(rows, None) is None for rows in offsets.values()), f"{label}: extra timings")

    expected_groups = [(kind, depth, family if kind == "deep" else trial)
                       for kind, cases in GROUP_CASES.items() for depth, trial, family in cases]
    groups = {depth: [] for depth in DEPTHS}
    for group, (kind, depth, case) in zip(arm["groups"], expected_groups, strict=True):
        require(canonical([group["kind"], group["depth"], group["case"]]) == canonical([kind, depth, case]),
                f"{label}/{kind}: incorrect group sequence")
        branches = times[kind][:3]
        del times[kind][:3]
        begin, first, done = zip(*branches)
        clocks = [min(first), max(first), max(done)]
        require(min(begin) == 0 and canonical(clocks) == canonical(group["clocks"]),
                f"{label}/{kind} {case}: group clocks differ from request offsets")
        require([s["gpu"] for s in group["hardware"]] == [0, 1]
                and all(s["samples"] > 0 for s in group["hardware"]), f"{label}/{kind}: missing GPU samples")
        if kind != "seeded":
            groups[depth].append(clocks)

    mtp = arm["periodic_mtp"]
    require(len(mtp) == arm["periodic_mtp_blocks"] > 0 and object_digest(mtp) == arm["periodic_mtp_sha256"],
            f"{label}: periodic MTP evidence mismatch")
    posts = arm["cold_post_sha256"]
    require(len(posts) == 30 and all(map(is_digest, posts)), f"{label}: missing fixed-cut POST digests")
    return groups, warm, requests


def paired(ref, trial):
    changes = [100 * (b / a - 1) for a, b in zip(ref, trial, strict=True)]
    require(len(changes) == 5, "expected five matched cases")
    return dict(n=len(changes), ref_median=median(ref), trial_median=median(trial),
                median_paired_pct=median(changes),
                median_paired_difference=median(b - a for a, b in zip(ref, trial, strict=True)),
                lower=sum(b < a for a, b in zip(ref, trial, strict=True)),
                paired_change_pct=changes, raw=[ref, trial])


def speed_depths(observations):
    return [d for d in DEPTHS[1:] if observations[d]["latest_first"]["median_paired_pct"] <= -3
            and observations[d]["latest_first"]["lower"] >= 4]


def compare(a, b, left, right):
    groups_a, warm_a, requests_a = left
    groups_b, warm_b, requests_b = right
    observations = {d: {metric: paired(list(x), list(y))
                        for metric, x, y in zip(METRICS, zip(*groups_a[d]), zip(*groups_b[d]), strict=True)}
                    for d in DEPTHS}
    cached = {d: paired(warm_a[d], warm_b[d]) for d in DEPTHS[:2]}
    guards_pass = all(row["latest_first"]["median_paired_pct"] < 3 for row in observations.values())
    guards_pass &= all(row["median_paired_pct"] > -3 for row in cached.values())
    matched_mtp = a["periodic_mtp"] == b["periodic_mtp"] and all(
        x["work"] == y["work"] for x, y in zip(a["groups"], b["groups"], strict=True)
    )
    # Portable digests identify which request changed. Locating a token within it needs the private IDs.
    differences = [{"index": i} for i, (x, y) in enumerate(zip(requests_a, requests_b, strict=True)) if x != y]
    cold_start = 1  # The prime precedes the 30 fixed-cut branches in the request manifest.
    changed_posts = [dict(index=cold_start + i) for i, (x, y) in
                     enumerate(zip(a["cold_post_sha256"], b["cold_post_sha256"], strict=True)) if x != y]
    differences = sorted({row["index"] for row in differences + changed_posts})
    exact = matched_mtp and not differences
    return dict(qualifying_depths=speed_depths(observations) if exact and guards_pass else [],
                exact=exact, guards_pass=guards_pass, matched_mtp=matched_mtp,
                total_mtp_blocks=[a["periodic_mtp_blocks"], b["periodic_mtp_blocks"]],
                differences=[dict(index=i) for i in differences], observations=observations, cached_decode=cached)


def pairs_for(names):
    return [(trial, ref) for trial in names if trial in CANDIDATES
            for ref in (BEFORE, AFTER, PACKED, DIRECT) if ref != trial and ref in names]


def stock_depths(pairs):
    return {label: sorted(set(pairs[f"{label}/{BEFORE}"]["qualifying_depths"])
                          & set(pairs[f"{label}/{AFTER}"]["qualifying_depths"]))
            for label in CANDIDATES if f"{label}/{AFTER}" in pairs}


def rebuild(receipt):
    names = receipt["order"]
    require(receipt["schema_version"] == 2, "expected receipt schema version 2")
    require(names and names == list(LABELS[:len(names)]) and set(names) == set(receipt["processes"]),
            "expected a nonempty ordered prefix of the five processes")
    require(receipt["partial"] is (len(names) != len(LABELS)), "incorrect partial status")
    require(receipt["measured_source"] == MEASURED_SOURCE and receipt["device_order"] == DEVICE_ORDER
            and canonical(receipt["criteria"]) == canonical(CRITERIA), "frozen source, devices or criteria changed")
    processes = receipt["processes"]
    rows = {name: check_process(receipt, name) for name in names}
    require(set(receipt["request_manifests"]) == {a["ordered_request_fields_sha256"] for a in processes.values()},
            "unexpected request manifests")
    require(len({a["pid"] for a in processes.values()}) == len(names), "process IDs must be distinct")
    stock = processes[BEFORE]
    previous = 0
    packs = {}
    for name in names:
        arm = processes[name]
        require(all(arm[k] == stock[k] for k in (*LAUNCH_FIELDS, "options", "switches", "settings")),
                f"{name}: launch identity differs outside the QSA pack")
        require(arm["started_epoch"] > previous, f"{name}: processes overlap or are out of order")
        previous = arm["workload_files"]["decode"]["ended_epoch"]
        mode, pack = arm["mode"], arm["qsa_manifest_sha256"]
        require(packs.setdefault(mode, pack) == pack, f"{name}: QSA pack differs within a mode")
    require(len(set(packs.values())) == len(packs), "distinct modes must use distinct QSA packs")
    pairs = {f"{trial}/{ref}": compare(processes[ref], processes[trial], rows[ref], rows[trial])
             for trial, ref in pairs_for(names)}
    bracket = stock_depths(pairs)
    combined = None
    if not receipt["partial"]:
        singles = [pairs[f"{BOTH}/{ref}"] for ref in (PACKED, DIRECT)]
        combined = [d for d in bracket[BOTH]
                    if all(pair["exact"] and d in speed_depths(pair["observations"]) for pair in singles)]
    return rows, pairs, bracket, combined


def verify(receipt):
    rows, pairs, bracket, combined = rebuild(receipt)
    claims = receipt["comparisons"]
    require(set(claims) == set(pairs), "incomplete or unexpected comparison matrix")
    for key, pair in pairs.items():
        require(canonical(claims[key]) == canonical(pair), f"{key}: comparison differs from ordered evidence")
    require(canonical(receipt["depths_passing_both_stock"]) == canonical(bracket),
            "stock-bracket verdict differs from ordered evidence")
    require(canonical(receipt["combined_incremental_depths"]) == canonical(combined),
            "combined incremental verdict differs from ordered evidence")
    return rows, pairs, bracket, combined


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    args = cli.parse_args()
    try:
        receipt = read_json(args.receipt)
        rows, pairs, bracket, combined = verify(receipt)
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
        cli.exit(1, f"Invalid full80 receipt: {exc}\n")
    print(f"{'Partial progress' if receipt['partial'] else 'Complete receipt'}: "
          f"{len(rows)} processes, {len(pairs)} verified comparisons")
    print("Group medians in seconds (8k, 96k, 185k): latest first text and last DONE")
    for name, (groups, _, _) in rows.items():
        first = [round(median(row[1] for row in groups[d]), 4) for d in DEPTHS]
        done = [round(median(row[2] for row in groups[d]), 4) for d in DEPTHS]
        print(name, first, done)
    print("Matched change: latest first text (8k, 96k, 185k) and warm decode rate (8k, 96k)")
    for key, pair in pairs.items():
        cold = [pair["observations"][d]["latest_first"] for d in DEPTHS]
        warm = [pair["cached_decode"][d] for d in DEPTHS[:2]]
        print(key, *(f"{r['median_paired_pct']:+.3f}% ({r['lower']}/5 faster)" for r in cold),
              "|", *(f"{r['median_paired_pct']:+.3f}%" for r in warm))
    if not receipt["partial"]:
        before, after = rows[BEFORE][0], rows[AFTER][0]
        drift = [paired([r[1] for r in before[d]], [r[1] for r in after[d]]) for d in DEPTHS]
        print(f"{AFTER}/{BEFORE}", *(f"{r['median_paired_pct']:+.3f}%" for r in drift))
        print("Depths passing both stock processes:", json.dumps(bracket))
        print("Combined incremental depths:", json.dumps(combined))


if __name__ == "__main__":
    main()
