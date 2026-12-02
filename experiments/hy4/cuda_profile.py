#!/usr/bin/env python3
"""Summarize one byte window of a live Hy4 CUDA event profile."""
import argparse
import json
import os
from pathlib import Path


SCHEMA = "hy4.cuda_profile.v1"
COUNTS = ("eligible", "selected", "timed", "unsupported", "failed_dispatch",
          "incomplete", "dropped_samples")


def complete_lines(file, end):
    while file.tell() < end:
        line = file.readline(end - file.tell())
        if not line.endswith(b"\n"):
            break
        yield json.loads(line), file.tell()


def tick(total, cell, completed):
    for field in COUNTS:
        total[field] = total.get(field, 0) + cell[field]
    total["cuda_ms_sum"] = total.get("cuda_ms_sum", 0.0) + (cell["cuda_ms_sum"] or 0.0)
    payload = cell["submitted_copy_bytes"]
    if payload is not None:
        direction = cell["dispatch"]["name"]
        field = "copy_payload_bytes" if completed else "unconfirmed_copy_payload_bytes"
        copies = total.setdefault(field, {})
        copies[direction] = copies.get(direction, 0) + payload


def measured(total):
    return {**total, "cuda_ms_sum": round(total["cuda_ms_sum"], 6) if total["timed"] else None}


def summarize(path, start=0, end=None, wave=None, requests=(), top=8):
    with path.open("rb") as file:
        size = os.fstat(file.fileno()).st_size
        end = size if end is None else end
        if not 0 <= start <= end <= size:
            raise ValueError("byte window must be inside the profile")
        lines = complete_lines(file, size)
        header, _ = next(lines, ({}, 0))
        if header.get("schema") != SCHEMA:
            raise ValueError(header.get("error", "missing native CUDA profile header"))
        ready, ready_at = next(lines, ({}, 0))
        if ready.get("record") != "ready":
            raise ValueError("native CUDA profile has not reached ready")
        if start:
            file.seek(start - 1)
            if start < ready_at or file.read(1) != b"\n":
                raise ValueError("--from-byte must mark a complete record at or after ready")
        if end < ready_at:
            raise ValueError("--through-byte precedes the ready record")
        start = start or ready_at
        file.seek(start)
        ranks, classes, work, kernels = {}, {}, {}, {}
        errors = {}
        seen = set()
        coverage = {"dropped_cell_dispatches": 0, "scope_mismatches": 0,
                    "failed_fences": 0, "stopped": False}
        through = start
        for record, through in complete_lines(file, end):
            kind = record["record"]
            if kind == "stopped":
                coverage["stopped"] = True
            if kind == "cleanup_error":
                errors[record["error"]] = errors.get(record["error"], 0) + 1
            if kind != "fence":
                continue
            rank, device = record["rank"], record["device"]
            for field in ("dropped_cell_dispatches", "scope_mismatches"):
                coverage[field] += record[field]
            fault = record["boundary_error"]
            if fault:
                coverage["failed_fences"] += 1
                errors[fault] = errors.get(fault, 0) + 1
            for batch in record["batches"]:
                for cell in batch["observations"]:
                    scope = cell["scope"]
                    if scope is not None:
                        response = scope["response_id"]
                        if requests and response not in requests:
                            continue
                        seen.add(response)
                    dispatch = cell["dispatch"]
                    label = "request" if scope is not None else "process"
                    rank_key = (rank, device, label)
                    work_key = (rank, device, json.dumps(scope, sort_keys=True))
                    if cell["event_error"]:
                        error = cell["event_error"]
                        errors[error] = errors.get(error, 0) + 1
                    tick(ranks.setdefault(rank_key, {}), cell, not fault)
                    tick(classes.setdefault((*rank_key, dispatch["class"]), {}), cell, not fault)
                    if scope is not None:
                        tick(work.setdefault(work_key, {}), cell, not fault)
                    if dispatch["class"] in ("kernel", "cublaslt"):
                        kernel_key = (*rank_key, json.dumps(dispatch, sort_keys=True))
                        tick(kernels.setdefault(kernel_key, {}), cell, not fault)
        coverage["trailing_partial_bytes"] = end - through
        coverage["observed_request_ids"] = sorted(seen)
        coverage["expected_request_count"] = {"c1": 1, "c2": 2}.get(wave)
        coverage["unseen_filtered_requests"] = sorted(set(requests) - seen)
        expected = coverage["expected_request_count"]
        coverage["expected_request_count_seen"] = len(seen) == expected if expected is not None else None

    def by_key(entry):
        return (entry[0][0] is None, entry[0][0], *entry[0][1:])

    def row(key, value):
        rank, device, label = key[:3]
        return {"rank": rank, "device": device, "scope": label, **measured(value)}

    result = {
        "schema": SCHEMA,
        "instance_id": header["instance_id"],
        "pid": header["pid"],
        "devices_by_rank": header["devices"],
        "every": header["every"],
        "setup_probe_ns": header.get("setup_probe_ns"),
        "wave": wave,
        "from_byte": start, "through_byte": through,
        "timing": "summed sampled same-stream CUDA event intervals from the profiled execution",
        "coverage": coverage,
        "errors": errors,
        "ranks": [],
        "work": [{"rank": rank, "device": device, **json.loads(scope), **measured(counts)}
                 for (rank, device, scope), counts in sorted(work.items(), key=by_key)],
    }
    for key, counts in sorted(ranks.items(), key=by_key):
        matching = [(kind, stats) for (*prefix, kind), stats in kernels.items()
                    if tuple(prefix) == key and stats["timed"]]
        matching.sort(key=lambda entry: (-entry[1]["cuda_ms_sum"], entry[0]))
        result["ranks"].append({
            **row(key, counts),
            "classes": {name: measured(stats) for (*prefix, name), stats in classes.items()
                        if tuple(prefix) == key},
            "top": [{"dispatch": json.loads(kind), **measured(stats)}
                    for kind, stats in matching[:top]],
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--wave", choices=("c1", "c2"))
    parser.add_argument("--from-byte", type=int, default=0)
    parser.add_argument("--through-byte", type=int)
    parser.add_argument("--request", action="append", default=[], help="select a response ID; keep process copies")
    parser.add_argument("--top", type=int, default=8, help="top timed kernel/library cells per rank and scope")
    parser.add_argument("--mark", action="store_true", help="print the last complete record's byte offset")
    args = parser.parse_args()
    if args.top < 0:
        parser.error("--top must be nonnegative")
    try:
        result = summarize(args.profile, args.from_byte, args.through_byte,
                           args.wave, args.request, args.top)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(result["through_byte"] if args.mark else json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
