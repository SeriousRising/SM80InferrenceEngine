"""Attribute native Hy4 NVTX ranges to actual profiled CUDA activities."""

import hashlib
import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict

if __package__:
    from .traffic import bench, require
else:
    from traffic import bench, require

PREFIX = "hy4.work.v1 "
API_TABLES = ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER")
KERNELS = ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL")
TRANSFERS = ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET")


def expected_work(run):
    """Only trace-validated phases. A skipped or uninstrumented draft is never a measured launch."""
    expected = {}
    for sample in bench.sample_iter(run):
        rid, trace = sample.get("response_id"), sample.get("trace")
        if not rid or trace is None:
            continue
        for rank in (0, 1):
            expected[rid, None, "prefill", rank] = None
        if trace.get("prefill_proposal_count"):
            expected[rid, None, "next_proposal", 1] = None
        for row in trace["rounds"]:
            idx, group = row["index"], row["group_id"]
            for rank in (0, 1):
                expected[rid, idx, "verify", rank] = group
            if row.get("next_proposal_count"):
                expected[rid, idx, "next_proposal", 1] = group
    return expected


def expected_forwards(run):
    return {
        (sample["response_id"], row["index"]): row["target_forward_rows"]
        for sample in bench.sample_iter(run)
        if sample.get("response_id")
        for row in (sample.get("trace") or {}).get("rounds", [])
        if row.get("target_forward_rows")
    }


def prefill_modes(run):
    service = run["service"]
    reuse, ordered = service.get("reuse_kv_prefill", False), service.get("ordered_prefill", False)
    return {
        "reuse_kv_prefill": reuse,
        "reuse_kv_prefill_pack": bench.REUSE_KV_PREFILL if reuse else None,
        "ordered_prefill": ordered,
        "ordered_prefill_pack": bench.ORDERED_PREFILL if ordered else None,
        **({"arithmetic": "ordered-fidelity" if service["fidelity"] else "native"} if "fidelity" in service else {}),
    }


def launch_scope(text, instance, devices, expected, forward_shapes=None, prefill_config=None):
    """A new native launch scope has exactly one membership, even in a paired verify."""
    data = json.loads(text[len(PREFIX) :])
    require(isinstance(data, dict) and data.get("instance_id") == instance, "foreign or missing NVTX instance")
    rank, device, work = data["rank"], data["device"], data["work"]
    require(
        type(rank) is int and rank in (0, 1) and type(device) is int and device == devices[rank],
        "NVTX CUDA device differs from frozen rank",
    )
    require(
        isinstance(work, list) and len(work) == 1 and isinstance(work[0], list) and len(work[0]) == 3,
        "ambiguous NVTX work membership",
    )
    rid, index, phase = work[0]
    require(
        isinstance(rid, str) and (index is None or type(index) is int and index >= 0) and isinstance(phase, str),
        "invalid NVTX work",
    )
    key = (rid, index, phase, rank)
    require(key in expected, "NVTX work outside validated benchmark trace")
    require(data["group_id"] == expected[key], "NVTX pair identity differs from native trace")
    if phase == "prefill" and prefill_config is not None:
        for name, value in prefill_config.items():
            if name in data:
                require(
                    type(data[name]) is type(value) and data[name] == value,
                    "NVTX prefill configuration differs from frozen process",
                )
    forward, width = data.get("target_forward_index"), data.get("target_forward_rows")
    if forward is None and width is None:
        return key, None
    shapes = (forward_shapes or {}).get((rid, index))
    require(
        phase == "verify"
        and shapes
        and type(forward) is int
        and 0 <= forward < len(shapes)
        and type(width) is int
        and width == shapes[forward],
        "NVTX target forward differs from native trace",
    )
    return key, (forward, width)


def decode(text, instance, devices, expected):
    return launch_scope(text, instance, devices, expected)[0]


def append_interval(ordered, start, end):
    if ordered and start <= ordered[-1][1]:
        ordered[-1] = (ordered[-1][0], max(ordered[-1][1], end))
    else:
        ordered.append((start, end))


def merge(intervals):
    result = []
    for start, end in sorted(intervals):
        append_interval(result, start, end)
    return result


def intersection_ns(first, second):
    i = j = total = 0
    while i < len(first) and j < len(second):
        total += max(0, min(first[i][1], second[j][1]) - max(first[i][0], second[j][0]))
        if first[i][1] <= second[j][1]:
            i += 1
        else:
            j += 1
    return total


def record(key, expected):
    rid, index, phase, rank = key
    return {"response_id": rid, "round_index": index, "phase": phase, "rank": rank, "group_id": expected[key]}


def check_exported_launches(raw, windows, run):
    """Check independent API and NVTX records in the counter tool's original export.

    A human-supplied work list or a typed counter field cannot establish a CUDA
    enqueue. Missing evidence remains diagnostic rather than filling a ceiling.
    """
    epoch = run.get("process_epoch")
    fields = epoch.rsplit("/", 2) if isinstance(epoch, str) else []
    pid = int(fields[1]) if len(fields) == 3 and fields[1].isdigit() else None
    pinned = bool(
        pid
        and raw.get("process_epoch") == epoch
        and run["service"].get("nvtx") is True
        and run.get("trace_conditions", {}).get("nvtx_enabled") is True
    )
    expected = expected_work(run) if pinned else {}
    forward_shapes = expected_forwards(run) if pinned else {}
    prefill_config = prefill_modes(run) if pinned else None
    apis, scopes = defaultdict(list), defaultdict(list)
    for a in raw.get("cuda_apis", []):
        if pinned and a["pid"] == pid:
            apis[a["correlation_id"]].append(a)
    for s in raw.get("nvtx_ranges", []):
        if (
            pinned
            and s["pid"] == pid
            and s.get("event_type") == 59
            and s.get("domain_id") == 0
            and isinstance(s.get("text"), str)
            and s["text"].startswith(PREFIX)
            and s["start_ns"] < s["end_ns"]
            and s.get("end_thread_id", s["thread_id"]) == s["thread_id"]
        ):
            scopes[s["thread_id"]].append((s["start_ns"], s["end_ns"], s["text"]))
    indexed = index_ranges(scopes, Counter())
    for w in windows:
        if w["scope"].endswith("startup"):
            continue
        for e in w["events"]:
            e["launch_correlated"] = False
            e["shape_verified"] = False
            e.pop("target_forward_index", None)
            e.pop("target_forward_rows", None)
            rank = e.get("rank")
            cid = e.get("correlation_id")
            if (
                type(rank) is not int
                or rank not in (0, 1)
                or type(cid) is not int
                or cid <= 0
                or len(apis[cid]) != 1
                or e.get("pid") != pid
                or e.get("device") != raw["device_ordinals"][rank]
            ):
                continue
            (a,) = apis[cid]
            pattern = (
                r"^(?:cu|cuda)Launch(?:Cooperative)?Kernel" if e["kind"] == "gpu" else r"^(?:cu|cuda)Mem(?:cpy|set)"
            )
            if not re.match(pattern, a["name"]) or a["start_ns"] > e["start_ns"]:
                continue
            label = in_scope(indexed, a["thread_id"], a["start_ns"], a["end_ns"])
            if label is None:
                continue
            try:
                key, forward = launch_scope(
                    label, run["instance_id"], raw["device_ordinals"], expected, forward_shapes, prefill_config
                )
                rid, idx, phase, owner = key
            except (KeyError, ValueError, TypeError):
                continue
            normalized = [
                rid,
                -1 if idx is None else idx,
                {"verify": "target", "prefill": "prefill", "next_proposal": "draft"}[phase],
            ]
            e["launch_correlated"] = owner == rank and e.get("work") == [normalized] and rid in w["response_ids"]
            if e["launch_correlated"] and forward is not None:
                e["target_forward_index"], e["target_forward_rows"] = forward
            if e["launch_correlated"] and e.get("gemms"):
                e["shape_verified"] = (
                    a.get("shape_source") in ("captured-kernel-arguments", "captured-library-descriptor")
                    and a.get("measured_gemms") == e["gemms"]
                )


def scope_rows(db, tables, pid, instance, devices, expected, rejected, forward_shapes, prefill_config):
    scopes = defaultdict(list)
    if "NVTX_EVENTS" not in tables:
        return scopes
    cols = {r[1] for r in db.execute("PRAGMA table_info(NVTX_EVENTS)")}
    if not {"start", "end", "globalTid", "eventType", "domainId"} <= cols or not {"text", "textId"} & cols:
        rejected["NVTX record lacks thread, domain, range or text fields"] += 1
        return scopes
    text = "n.text" if "text" in cols else "NULL"
    join = ""
    if "textId" in cols and "StringIds" in tables:
        join = " LEFT JOIN StringIds s ON s.id=n.textId"
        text = f"coalesce(nullif({text}, ''), s.value)"
    sql = (
        f"SELECT n.*, {text} AS label FROM NVTX_EVENTS n {join} WHERE "
        "((n.globalTid >> 24) & 16777215)=? AND n.eventType=59 AND n.domainId=0 ORDER BY n.start"
    )
    for row in db.execute(sql, (pid,)):
        label = row["label"]
        if not isinstance(label, str) or not label.startswith(PREFIX):
            continue
        start, end, tid = row["start"], row["end"], row["globalTid"]
        if type(start) is not int or type(end) is not int or end <= start:
            rejected["open or invalid NVTX range"] += 1
            continue
        if "endGlobalTid" in cols and row["endGlobalTid"] not in (None, 0, tid):
            rejected["NVTX push/pop crossing threads"] += 1
            continue
        try:
            key = launch_scope(label, instance, devices, expected, forward_shapes, prefill_config)
        except (ValueError, TypeError, KeyError) as exc:
            rejected[str(exc)] += 1
            key = None
        scopes[tid].append((start, end, key))
    return index_ranges(scopes, rejected)


def index_ranges(scopes, rejected):
    # Ambiguous overlapping Hy4 labels on one thread cannot resolve an enqueue.
    result = {}
    for tid, ranges in scopes.items():
        nonoverlap = []
        for start, end, key in sorted(ranges, key=lambda r: r[0]):
            if nonoverlap and start < nonoverlap[-1][1]:
                prior = nonoverlap[-1]
                nonoverlap[-1] = (prior[0], max(end, prior[1]), None)
                rejected["overlapping native work ranges on one thread"] += 1
            else:
                nonoverlap.append((start, end, key))
        result[tid] = ([x[0] for x in nonoverlap], nonoverlap)
    return result


def in_scope(scopes, tid, begin, end):
    if tid not in scopes:
        return None
    starts, intervals = scopes[tid]
    i = bisect_right(starts, begin) - 1
    if i >= 0 and intervals[i][0] <= begin <= end <= intervals[i][1]:
        return intervals[i][2]
    return None


def api_calls(db, tables, pid, rejected):
    """SQLite's temporary correlation index avoids loading a long launch trace into Python."""
    db.execute("CREATE TEMP TABLE hy4_api (process INTEGER,corr INTEGER,tid INTEGER,a INTEGER,b INTEGER,name TEXT)")
    for table in API_TABLES:
        if table not in tables:
            continue
        cols = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
        if not {"globalTid", "correlationId", "start", "end"} <= cols:
            rejected["CUDA API table missing correlation fields"] += 1
            continue
        join = ""
        if "nameId" in cols and "StringIds" in tables:
            name, join = "s.value", "LEFT JOIN StringIds s ON s.id=a.nameId"
        elif "name" in cols:
            name = "a.name"
        else:
            rejected["CUDA API names unavailable"] += 1
            continue
        db.execute(
            f"INSERT INTO hy4_api SELECT a.globalTid >> 24,a.correlationId,a.globalTid,a.start,a.end,{name} "
            f"FROM {table} a {join} WHERE ((a.globalTid >> 24) & 16777215)=? AND a.correlationId > 0",
            (pid,),
        )
    db.execute("CREATE INDEX temp.hy4_api_corr ON hy4_api(process,corr)")
    db.execute(
        "CREATE TEMP TABLE hy4_unique AS SELECT process,corr,count(*) AS matches,min(tid) AS tid,"
        "min(a) AS a,min(b) AS b,min(name) AS name FROM hy4_api GROUP BY process,corr"
    )
    db.execute("CREATE UNIQUE INDEX temp.hy4_unique_corr ON hy4_unique(process,corr)")


def systems(db, tables, pid, instance, devices, expected, forward_shapes=None, prefill_config=None):
    rejected, totals, linked = Counter(), {}, defaultdict(list)
    forward_events = defaultdict(Counter)
    forward_kernels = defaultdict(list)
    kernel_profiles = defaultdict(dict)
    hashes = {}
    scopes = scope_rows(db, tables, pid, instance, devices, expected, rejected, forward_shapes, prefill_config)
    if scopes:
        api_calls(db, tables, pid, rejected)
        for table in (*KERNELS, *TRANSFERS):
            if table not in tables:
                continue
            cols = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
            if not {"globalPid", "correlationId", "deviceId", "start", "end"} <= cols:
                rejected["device activity missing correlation fields"] += 1
                continue
            kernel = table in KERNELS
            name_col = next((col for col in ("demangledName", "shortName") if col in cols), None)
            names = f" LEFT JOIN StringIds kn ON kn.id=g.{name_col}" if (
                kernel and name_col and "StringIds" in tables
            ) else ""
            name = "kn.value" if names else "NULL"
            sql = (
                f"SELECT g.*,g.rowid AS source_row,u.matches,u.tid,u.a,u.b,u.name AS api_name,"
                f"{name} AS kernel_name FROM {table} g "
                f"LEFT JOIN hy4_unique u ON u.corr=g.correlationId AND u.process=(g.globalPid >> 24){names} "
                "WHERE ((g.globalPid >> 24) & 16777215)=? ORDER BY g.start"
            )
            for e in db.execute(sql, (pid,)):
                if e["matches"] != 1:
                    rejected["no unique same-process CUDA API correlation"] += 1
                    continue
                tid = e["tid"]
                if tid not in scopes:
                    rejected["enqueue thread has no native work range"] += 1
                    continue
                matched = in_scope(scopes, tid, e["a"], e["b"])
                if matched is None:
                    rejected["enqueue outside a unique validated NVTX scope"] += 1
                    continue
                key, forward = matched
                # Only the actual launch API can supply the mapping. A nearby
                # synchronization and graph/API correlations with unknown ownership cannot.
                pattern = r"^(?:cu|cuda)Launch(?:Cooperative)?Kernel" if kernel else r"^(?:cu|cuda)Mem(?:cpy|set)"
                if not re.match(pattern, e["api_name"] or ""):
                    rejected["CUDA API kind does not prove this dispatch"] += 1
                    continue
                if devices[key[-1]] != e["deviceId"] or e["start"] < e["a"] or e["end"] < e["start"]:
                    rejected["device or timeline disagrees with enqueue"] += 1
                    continue
                row = totals.setdefault(key, Counter())
                h = hashes.setdefault(key, hashlib.sha256())
                h.update(
                    f"{table}/{e['source_row']}/{e['correlationId']}/{tid}/{e['a']}/{e['b']}/{e['deviceId']}/{e['start']}/{e['end']}\n".encode()
                )
                if kernel:
                    row["linked_kernel_events"] += 1
                    append_interval(linked[key], e["start"], e["end"])
                    if e["kernel_name"]:
                        grid = tuple(e[a] for a in ("gridX", "gridY", "gridZ") if a in cols)
                        block = tuple(e[a] for a in ("blockX", "blockY", "blockZ") if a in cols)
                        fidx = forward[0] if forward is not None else None
                        profile = kernel_profiles[key].setdefault((fidx, e["kernel_name"], grid, block), [0, 0])
                        profile[0] += 1
                        profile[1] += e["end"] - e["start"]
                else:
                    require(
                        "bytes" in cols and type(e["bytes"]) is int and e["bytes"] >= 0, "missing CUDA transfer extent"
                    )
                    row["linked_transfer_events"] += 1
                    label = f"{table}/kind={e['copyKind'] if 'copyKind' in cols else 'none'}"
                    row[label] += e["bytes"]
                if forward is not None:
                    fkey = (*key, forward[0])
                    if kernel:
                        forward_events[fkey]["linked_kernel_events"] += 1
                        append_interval(forward_kernels[fkey], e["start"], e["end"])
                    else:
                        forward_events[fkey]["linked_transfer_events"] += 1
                        forward_events[fkey][label] += e["bytes"]
    rows, pairs = [], defaultdict(dict)
    for key in expected:
        obs = totals.get(key, {})
        row = {
            **record(key, expected),
            **obs,
            "linked_kernel_events": obs.get("linked_kernel_events", 0),
            "counter_bytes": None,
            "measured_compute_shape": None,
            "evidence": "timing-only" if obs else "unmeasured",
        }
        if obs:
            row["joined_evidence_sha256"] = hashes[key].hexdigest()
            row["kernel_busy_ns"] = sum(b - a for a, b in linked[key])
        if kernel_profiles[key]:
            row["kernel_profiles"] = [
                {"target_forward_index": fidx, "kernel": name, "grid": grid or None,
                 "block": block or None, "launches": launches, "summed_kernel_ns": elapsed}
                for (fidx, name, grid, block), (launches, elapsed) in sorted(
                    kernel_profiles[key].items(), key=lambda item: -item[1][1]
                )
            ]
        if obs.get("linked_transfer_events"):
            row["transfer_extent_evidence"] = "measured bytes on launch-correlated device copy/memset records"
        widths = (forward_shapes or {}).get((key[0], key[1])) if key[2] == "verify" else None
        if widths is not None:
            row["target_forwards"] = []
            for i, width in enumerate(widths):
                fkey = (*key, i)
                kernels = forward_kernels[fkey]
                row["target_forwards"].append(
                    {
                        "target_forward_index": i,
                        "target_forward_rows": width,
                        "linked_kernel_events": 0,
                        **forward_events[fkey],
                        "kernel_busy_ns": sum(b - a for a, b in kernels) if kernels else None,
                        "counter_bytes": None,
                    }
                )
        if key[2] == "verify" and expected[key] is not None:
            pairs[expected[key]][key[0], key[3]] = linked[key]
        rows.append(row)
    overlap = {}
    for group, members in pairs.items():
        ids = sorted({rid for rid, _ in members})
        if len(ids) == 2 and all(members.get((rid, rank)) for rid in ids for rank in (0, 1)):
            # All cross-rank kernel overlaps between the two distinct members. Union
            # each direction first. Simultaneous 4-way kernels must not count twice.
            crosses = []
            for left, right in (ids, ids[::-1]):
                a, b = members[left, 0], members[right, 1]
                i = j = 0
                while i < len(a) and j < len(b):
                    begin, end = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
                    if end > begin:
                        crosses.append((begin, end))
                    if a[i][1] <= b[j][1]:
                        i += 1
                    else:
                        j += 1
            overlap[group] = sum(b - a for a, b in merge(crosses))
        else:
            overlap[group] = None
    return {
        "method": "same-thread NVTX push/pop contains a unique CUDA API correlated to the same process and device",
        "work": rows,
        "paired_verify_kernel_overlap_ns": overlap,
        "unlinked_or_rejected": dict(rejected),
        "linked_events": sum(r.get("linked_kernel_events", 0) + r.get("linked_transfer_events", 0) for r in rows),
        "whole_workload_counter_coverage": None,
        "qualified_workload_ceiling": False,
    }
