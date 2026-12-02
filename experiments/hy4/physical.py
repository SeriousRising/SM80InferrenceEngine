"""Per-device empirical limits and activity captured on a common hardware timeline."""

import math
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import pairwise
from statistics import median

if __package__:
    from . import startup, summarize_calibration
    from .traffic import bench, require
else:
    import startup
    import summarize_calibration
    from traffic import bench, require

REGIMES = ("peak", "sustained_175w")
COUNTERS = ("dram_read_bytes", "dram_write_bytes", "l2_read_bytes", "l2_write_bytes")


def nat(value, name):
    require(type(value) is int and value >= 0, f"invalid {name}")
    return value


def calibration(directory):
    summary = summarize_calibration.summarize(directory)
    sources = {name: bench.file_digest(directory / name) for name in ("gpu.jsonl", "gpu.csv", "exit-codes.json")}
    rates = []
    for row in summary["rates"]:
        rates.append(
            {
                "rank": row["gpu"],
                "kind": row["kind"],
                "m": row["m"],
                "n": row["n"],
                "k": row["k"],
                "work": row["work_per_op"],
                "unit": row["unit"],
                "warm_seconds": row["warm_seconds"],
                "samples": 9,
                "operations_per_timing": row["batch"],
                "peak": row["fastest_sample_rate"],
                "sustained_175w": row["median_rate"],
            }
        )
    if "nvme_direct_qd1_GB_s" in summary:
        raw = summarize_calibration.load_jsonl(directory / "nvme.jsonl")
        require(
            [r["sample"] for r in raw] == list(range(7)) and len({r["file"] for r in raw}) == 1,
            "inconsistent NVMe calibration samples",
        )
        sources["nvme.jsonl"] = bench.file_digest(directory / "nvme.jsonl")
        rates.append(
            {
                "rank": None,
                "kind": "nvme_direct_qd1",
                "work": 2**31,
                "unit": "GB/s",
                "peak": max(r["bytes"] / r["seconds"] / 1e9 for r in raw),
                "sustained_175w": summary["nvme_direct_qd1_GB_s"],
                "samples": len(raw),
            }
        )
    return {
        "source_sha256": sources,
        "calibration_sha256": bench.digest(sources),
        "power_limit_w": 175,
        "peak_definition": "fastest validated warmed sample under the 175 W cap",
        "sustained_definition": "median of nine warmed GPU timings or seven direct storage reads",
        "rates": rates,
    }


def probe(cal, rank, kind, *, work=None, shape=None):
    mapping = cal.get("calibration_device_by_rank")
    if rank is not None and mapping is not None:
        rank = mapping[rank]
        if kind in ("peer_to_0_bytes", "peer_to_1_bytes"):
            dest = 0 if kind == "peer_to_0_bytes" else 1
            kind = f"peer_to_{mapping[dest]}_bytes"
    rows = [
        r
        for r in cal["rates"]
        if r["rank"] == rank
        and r["kind"] == kind
        and (work is None or r["work"] == work)
        and (shape is None or tuple(r.get(key) for key in ("m", "n", "k")) == shape)
    ]
    return rows[0] if len(rows) == 1 else None


def io_projections(inv, cal):
    """Separate illustrative streaming scenarios. Startup paths need observed I/O, including extra hashing passes."""
    src = inv["source_bytes"]
    device = [
        sum(
            v.get("always", 0) + v.get("score_weights", 0) + v.get("pool_weights", 0) + 512 * v.get("per_expert", 0)
            for v in layers
        )
        for layers in (inv["layer_source_bytes"][:22], inv["layer_source_bytes"][22:])
    ]
    device[1] += src["vocab_head"] + src["final_norm_and_hc_head"]
    choices = [
        ("all nonvision source tensor data", inv["tensor_bytes"] - src["vision"], None, "nvme_direct_qd1", 2**31),
        ("rank 0 target device source tensors", device[0], 0, "pinned_h2d_bytes", 2**26),
        ("rank 1 target device source tensors", device[1], 1, "pinned_h2d_bytes", 2**26),
        (
            "rank 1 additional DFly2 source tensors",
            sum(src[k] for k in ("draft_backbone", "draft_correction", "draft_confidence")),
            1,
            "pinned_h2d_bytes",
            2**26,
        ),
    ]
    result = []
    for label, size, rank, kind, block in choices:
        rate = probe(cal, rank, kind, work=block)
        result.append(
            {
                "scenario": label,
                "source_bytes": size,
                "calibration": kind,
                "rank": rank,
                "streaming_seconds": {r: size / (rate[r] * 1e9) for r in REGIMES} if rate else None,
            }
        )
    return result


def gpu_limits(cal, event, missing):
    rank = event["rank"]
    require(type(rank) is int and rank in (0, 1), "invalid GPU rank")
    counts = {}
    for key in COUNTERS:
        val = event.get(key)
        if val is None:
            missing.add(f"GPU {rank} {key}")
        else:
            counts[key] = nat(val, key)
    read = probe(cal, rank, "sm_stream_read_bytes")
    copy = probe(cal, rank, "sm_copy_read_plus_write_bytes")
    seconds = {r: 0.0 for r in REGIMES}
    if read is None or copy is None:
        missing.add(f"GPU {rank} SM bandwidth calibration")
    elif "dram_read_bytes" in counts and "dram_write_bytes" in counts:
        rd, wr = counts["dram_read_bytes"], counts["dram_write_bytes"]
        # Empirical SM memory envelope. A cache hit contributes no DRAM bytes. L2 bytes
        # are a separate counter and are never divided by a DRAM bandwidth.
        for r in REGIMES:
            seconds[r] = max(rd / (read[r] * 1e9), (rd + wr) / (max(read[r], copy[r]) * 1e9))
    shape_time = {r: 0.0 for r in REGIMES}
    for op in event.get("gemms", []):
        shape = tuple(nat(op[k], k) for k in ("m", "n", "k"))
        calls = nat(op["calls"], "GEMM calls")
        require(min(*shape, calls) > 0, "empty GEMM dispatch")
        rate = probe(cal, rank, "bf16_lt_flops", shape=shape) if op["kind"] == "bf16_lt_flops" else None
        if rate is None:
            missing.add(f"GPU {rank} calibrated {op['kind']} {shape}")
            continue
        for r in REGIMES:
            shape_time[r] += calls * 2 * math.prod(shape) / (rate[r] * 1e12)
    return {r: max(seconds[r], shape_time[r]) for r in REGIMES}, counts


def io_limits(cal, event, missing):
    kind, size = event["kind"], nat(event["bytes"], "transfer bytes")
    require(size > 0, "empty transfer")
    rank = event.get("rank")
    if kind == "nvme_direct_qd1":
        require(
            rank is None and event.get("queue_depth") == 1 and event.get("direct") is True,
            "wrong direct NVMe queue or scope",
        )
        rate = probe(cal, None, kind)
    elif kind in ("nvme_direct_workers", "sha256_memory"):
        require(rank is None, "storage or CPU SHA attributed to a GPU")
        rate = startup.transfer_rate(cal, event)
    elif kind == "buffered_file_read":
        require(rank is None and event.get("direct") is False, "buffered reads require their actual access mode")
        rate = None
    elif kind in ("pinned_h2d_bytes", "peer_to_0_bytes", "peer_to_1_bytes"):
        require(type(rank) is int and rank in (0, 1) and kind != f"peer_to_{rank}_bytes", "invalid transfer direction")
        # Small copies do not get a bulk bandwidth. Events can group equal-size copies
        # only if the exporter measured all of them consecutively on that resource.
        op_size, calls = nat(event["bytes_per_copy"], "copy size"), nat(event["copies"], "copies")
        require(op_size * calls == size, "copy counts disagree with transfer bytes")
        rate = probe(cal, rank, kind, work=op_size)
    else:
        rate = None
    if rate is None:
        missing.add(f"matched {kind} size/direction calibration")
        return {r: 0.0 for r in REGIMES}
    return {r: size / (rate[r] * 1e9) for r in REGIMES}


def timeline(events, regime):
    """Longest chain of nonoverlapping measured intervals, preserving their observed order.

    Costs are computed from counters and calibration. Timings determine ordering and
    overlap only. The wall time being evaluated never supplies a ceiling by construction.
    """
    ordered = sorted(events, key=lambda e: e["end_ns"])
    ends, longest = [], [0.0]
    for e in ordered:
        previous = bisect_right(ends, e["start_ns"])
        longest.append(max(longest[-1], longest[previous] + e["seconds"][regime]))
        ends.append(e["end_ns"])
    union_ns = 0
    last = 0
    total_ns = 0
    for event in sorted(events, key=lambda e: e["start_ns"]):
        begin, end = event["start_ns"], event["end_ns"]
        total_ns += end - begin
        union_ns += max(0, end - max(begin, last))
        last = max(last, end)
    observed_overlap_savings = (total_ns - union_ns) * 1e-9
    # One nanosecond of observed overlap cannot hide a millisecond of modeled
    # work. No interpolation of within-event memory counters is necessary.
    return max(longest[-1], sum(e["seconds"][regime] for e in events) - observed_overlap_savings)


def intersections(first, second):
    a, b = sorted(first), sorted(second)
    i = j = 0
    while i < len(a) and j < len(b):
        left, right = a[i], b[j]
        start, stop = max(left[0], right[0]), min(left[1], right[1])
        if start < stop:
            yield start, stop
        if left[1] <= right[1]:
            i += 1
        else:
            j += 1


def verify_order(dispatch, indexed, steps, groups, missing, independent):
    def before(first, second, message):
        if first and second:
            require(max(end for _, end in first) <= min(start for start, _ in second), message)

    # Both ranks participate in each target invocation. Another lane can be in
    # flight while this lane waits for its head or advances to the next ticket.
    for rid, idx, phase, rank in dispatch:
        if phase != "target" or rank != 1:
            continue
        final = dispatch[rid, idx, phase, 1]
        if (rid, idx) in indexed:
            previous = []
            for i in range(len(indexed[rid, idx] or ())):
                rank0 = steps.get((rid, idx, i, 0), [])
                rank1 = steps.get((rid, idx, i, 1), [])
                before(previous, rank0, "next Q1 forward precedes its preceding target decision")
                before(rank0, rank1, "same Q1 forward overlapped its dependent ranks")
                previous = rank1
            final = previous
        else:
            before(dispatch.get((rid, idx, phase, 0)), final, "same verify overlapped its dependent ranks")
        before(final, dispatch.get((rid, idx, "draft", 1)), "next proposal precedes target decision")
    for (rid, idx), widths in indexed.items():
        if not widths:
            missing.add("request-linked target forward widths to establish physical verify order")
        elif any((rid, idx, i, rank) not in steps for i in range(len(widths)) for rank in (0, 1)):
            policy = "independent-q1" if (rid, idx) in independent else "serial-q1"
            missing.add(f"rank launches for every executed {policy} forward")
    for members in groups.values():
        if not any(key in indexed and indexed[key] for key in members):
            continue
        # The native paired call drains both heads before advancing surviving lanes.
        last_heads = []
        for i in range(max(len(indexed.get(key) or ()) for key in members)):
            rank0, rank1 = [], []
            for key in members:
                if key in indexed:
                    rank0.extend(steps.get((*key, i, 0), ()))
                    rank1.extend(steps.get((*key, i, 1), ()))
                elif i == 0:  # A plain fallback in this group performs one forward.
                    rank0.extend(dispatch.get((*key, "target", 0), ()))
                    rank1.extend(dispatch.get((*key, "target", 1), ()))
            before(last_heads, rank0, "paired Q1 iteration precedes the previous pair's target decisions")
            last_heads = rank1
        for key in members:
            before(last_heads, dispatch.get((*key, "draft", 1)), "paired next proposal precedes target decisions")


def physical_window(
    cal,
    window,
    claims,
    response_ids,
    scope,
    *,
    compute=False,
    groups=None,
    serial_forwards=None,
    independent_forwards=None,
):
    """Validate normalized activity exported from actual profiler counters and aligned timestamps."""
    require(
        window["scope"] == scope and sorted(window["response_ids"]) == sorted(response_ids),
        "physical capture has wrong metric scope or response IDs",
    )
    missing = set()
    if (
        window.get("complete") is not True
        or type(window.get("dropped_events")) is not int
        or window["dropped_events"] != 0
    ):
        missing.add("complete activity capture with zero dropped events")
    if compute and window.get("compute_coverage") != "complete-matched-shapes":
        missing.add("exact shape and implementation calibration for all prefill compute")
    expected = set(claims)
    groups = groups or {}
    serial_forwards = serial_forwards or {}
    independent_forwards = independent_forwards or {}
    require(serial_forwards.keys().isdisjoint(independent_forwards), "one target round cannot have two verifiers")
    require(
        all(
            widths is None or len(widths) == 1 and type(widths[0]) is int and 1 <= widths[0] <= 6
            for widths in independent_forwards.values()
        ),
        "independent-q1 requires one target ticket up to six rows",
    )
    indexed = {**serial_forwards, **independent_forwards}
    seen = set()
    dispatch = defaultdict(list)
    steps = defaultdict(list)
    step_counters = defaultdict(Counter)
    step_shapes = defaultdict(list)
    rank_totals = [Counter(), Counter()]
    counter_coverage = [Counter(), Counter()]
    rank_events = [0, 0]
    intervals = defaultdict(list)
    io_bytes = Counter()
    compute_ranks = set()
    work_evidence = defaultdict(Counter)
    ids, modeled = set(), []
    for e in window["events"]:
        start, stop = nat(e["start_ns"], "event start"), nat(e["end_ns"], "event end")
        require(
            start < stop and isinstance(e["id"], str) and e["id"] and e["id"] not in ids,
            "invalid or reused physical event",
        )
        ids.add(e["id"])
        kind, rank = e["kind"], e.get("rank")
        if not scope.endswith("startup") and e.get("launch_correlated") is not True:
            missing.add("correlated CUDA API, device and native work range for every attributed activity")
        storage_read = kind in ("nvme_direct_qd1", "nvme_direct_workers", "buffered_file_read")
        resource = ("storage_read" if storage_read else kind, rank)
        if kind == "gpu":
            secs, cnt = gpu_limits(cal, e, missing)
            if compute and (
                e.get("compute_class") not in ("memory-only", "bf16-lt")
                or (e["compute_class"] == "bf16-lt") != bool(e.get("gemms"))
            ):
                missing.add("implemented compute calibration for every recorded GPU dispatch")
            rank_events[rank] += 1
            rank_totals[rank].update(cnt)
            counter_coverage[rank].update(cnt.keys())
            if e.get("gemms"):
                compute_ranks.add(rank)
                if e.get("shape_verified") is not True:
                    missing.add("GEMM shape and implementation from the correlated launch parameters")
            for claim in e["work"]:
                require(isinstance(claim, list) and len(claim) == 3, "invalid event claim")
                key = (*claim, rank)
                require(key in expected, "GPU event refers to an unexpected request, rank, phase or round")
                seen.add(key)
                dispatch[key].append((start, stop))
                rid, idx, phase = claim
                if phase == "target" and (rid, idx) in indexed:
                    widths = indexed[rid, idx]
                    i, width = e.get("target_forward_index"), e.get("target_forward_rows")
                    if (
                        e.get("launch_correlated") is True
                        and widths
                        and type(i) is int
                        and 0 <= i < len(widths)
                        and type(width) is int
                        and width == widths[i]
                    ):
                        steps[rid, idx, i, rank].append((start, stop))
                        if all(k in cnt for k in COUNTERS):
                            step_counters[rid, idx, i, rank].update(cnt)
                            step_counters[rid, idx, i, rank]["events"] += 1
                        if (rid, idx) in independent_forwards and e.get("shape_verified") is True and e.get("gemms"):
                            step_shapes[rid, idx, i, rank].append({"event_id": e["id"], "gemms": e["gemms"]})
                    else:
                        missing.add("CUDA launch correlation to the actual target forward index and width")
                counts = work_evidence[key]
                if e.get("launch_correlated") is True:
                    counts["correlated_events"] += 1
                    if cnt:
                        counts["events_with_measured_counters"] += 1
                    if e.get("shape_verified") is True and e.get("gemms"):
                        counts["events_with_measured_shapes"] += 1
            require(e["work"] or scope.endswith("startup"), "unattributed GPU event")
        else:
            secs = io_limits(cal, e, missing)
            io_bytes[f"{kind}/{rank}"] += e["bytes"]
        intervals[resource].append((start, stop))
        modeled.append({"start_ns": start, "end_ns": stop, "seconds": secs})
    for resource, interval in intervals.items():
        ordered = sorted(interval)
        require(
            all(x[1] <= y[0] for x, y in pairwise(ordered)),
            f"overlapping counters or transfers on {resource}; export disjoint activity intervals",
        )
    verify_order(dispatch, indexed, steps, groups, missing, independent_forwards)
    if expected != seen:
        missing.add(f"rank events for {len(expected - seen)} requested dispatches")
    if compute and compute_ranks != {0, 1}:
        missing.add("per-rank compute dispatches")
    if not ids:
        missing.add("recorded events")
    if scope.endswith("startup"):
        if window.get("page_cache") != ("cold-observed" if scope == "cold_startup" else "warm-observed"):
            missing.add("measured initial page-cache state")
        if window.get("complete_io") is not True or not all(io_bytes[f"pinned_h2d_bytes/{r}"] for r in (0, 1)):
            missing.add("complete startup transfers to both ranks")
        if scope == "cold_startup" and not any(
            io_bytes[k] for k in ("nvme_direct_qd1/None", "nvme_direct_workers/None", "buffered_file_read/None")
        ):
            missing.add("measured cold reads and matched storage calibration")
    observed_overlap = sum(b - a for a, b in intersections(intervals["gpu", 0], intervals["gpu", 1]))
    pair_overlap = {}
    for gid, members in groups.items():
        # A joint range on one rank can name several members; count each crossing
        # interval once and only for distinct requests in the same paired verify.
        crossings = set()
        for left, li in members:
            for right, ri in members:
                if left == right:
                    continue
                crossings.update(
                    intersections(dispatch.get((left, li, "target", 0), ()), dispatch.get((right, ri, "target", 1), ()))
                )
        pair_overlap[gid] = sum(b - a for a, b in crossings)
    for r in (0, 1):
        # Absent counters must survive as null even when other events had a count.
        for key in COUNTERS:
            if not rank_events[r] or counter_coverage[r][key] != rank_events[r]:
                rank_totals[r][key] = None
    bound = {r: timeline(modeled, r) for r in REGIMES} if modeled and not missing else None
    if bound is not None and not all(t > 0 for t in bound.values()):
        missing.add("positive calibrated workload time")
        bound = None
    span = max(e["end_ns"] for e in modeled) - min(e["start_ns"] for e in modeled) if modeled else None
    if bound and bound["peak"] > span * 1e-9 + 1e-9:
        missing.add("captured activity is faster than its calibrated peak envelope")
        bound = None
    serial_coverage, independent_coverage = [], []
    for (rid, idx), widths in sorted(indexed.items()):
        independent = (rid, idx) in independent_forwards
        coverage = independent_coverage if independent else serial_coverage
        for i, width in enumerate(widths or ()):
            for rank in (0, 1):
                key = (rid, idx, i, rank)
                linked = len(steps.get(key, ()))
                counts = step_counters[key]
                coverage.append(
                    {
                        "response_id": rid,
                        "round_index": idx,
                        "rank": rank,
                        "target_forward_index": i,
                        "target_forward_rows": width,
                        **(
                            {"correlated_gemms": step_shapes[key], "operator_weight_pass_counts": None}
                            if independent
                            else {}
                        ),
                        "linked_gpu_events": linked,
                        "events_with_all_counters": counts["events"],
                        "counter_bytes": {k: counts[k] for k in COUNTERS}
                        if linked and linked == counts["events"]
                        else None,
                    }
                )
    return {
        "events": len(ids),
        "event_ids": sorted(ids),
        "rank_gpu_events": rank_events,
        "rank_counters": list(map(dict, rank_totals)),
        "rank_busy_ns": [sum(e - s for s, e in intervals["gpu", r]) for r in (0, 1)],
        "cross_rank_overlap_ns": observed_overlap,
        "paired_target_overlap_ns": pair_overlap,
        "serial_forward_coverage": serial_coverage,
        "independent_forward_coverage": independent_coverage,
        "work_coverage": [
            {
                "response_id": rid,
                "round_index": idx,
                "phase": phase,
                "rank": rank,
                **work_evidence[rid, idx, phase, rank],
            }
            for rid, idx, phase, rank in sorted(expected)
        ],
        "rank_timing": "overlapping" if observed_overlap else "nonoverlapping",
        "observed_span_ns": span,
        "transferred_bytes": dict(io_bytes),
        "missing": sorted(missing),
        "calibrated_floor_seconds": bound,
    }


def reference(metric, regime, value, workload, unit):
    require(math.isfinite(value) and value > 0, "invalid empirical ceiling")
    return {
        "metric": metric,
        "unit": unit,
        "regime": regime,
        "value": value,
        "workload_sha256": workload,
        "power_limit_w": 175,
        "method": "matched observed activity and counter bytes, per-device isolated limits, observed serial/overlap order",
    }


def median_reference(metric, workload, windows, numerators):
    unit = "s" if metric.endswith("seconds") else "tok/s"
    if (
        len(windows) < bench.MIN_REPS
        or len(windows) != len(numerators)
        or any(not w["calibrated_floor_seconds"] for w in windows)
    ):
        return None
    result = {}
    for regime in REGIMES:
        seconds = [w["calibrated_floor_seconds"][regime] for w in windows]
        values = seconds if unit == "s" else [n / t for n, t in zip(numerators, seconds, strict=True)]
        result[regime] = reference(metric, regime, median(values), workload, unit)
        result[regime]["independent_samples"] = len(values)
    return result
