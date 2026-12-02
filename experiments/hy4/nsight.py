#!/usr/bin/env python3
"""Collect optional process-scoped profiles of an explicitly pinned native Hy4 launch.

  python3 experiments/hy4/nsight.py collect --tool nsys --directory NEW_DIR \
    --binary-sha256 HEX -- /absolute/sm80-serve hy4 --execute --listen 127.0.0.1:18431 \
    --instance-id UNIQUE --round-trace NEW_FILE <actual pinned launch arguments>

The default prints commands. Add --execute only in the operator's hardware window.
Collect a normal PID-frozen benchmark leg while the new profiled listener is up.
Shut it down through its normal lifecycle so the profiler can finish the report.
For a separate NCU capture choose --tool ncu --device 0|1 --count N [--skip N]
[--kernel-name regex:...]. With native --hy4-nvtx add --nvtx-include 'regex:hy4.*/'
to select work ranges after startup. Each capture needs its own instance ID and output paths.

  python3 experiments/hy4/nsight.py convert --capture NEW_DIR/capture.json \
    --run MATCHING_RAW_BENCH.json --output process-evidence.json
  python3 experiments/hy4/ceiling.py --calibration CAL_DIR --run MATCHING_RAW_BENCH.json \
    --trace MATCHING_ROUNDS.jsonl --events process-evidence.json --output ceilings.json

Nsight Systems supplies process CUDA kernel/copy timestamps and transfer bytes.
Nsight Compute supplies per-profiled-launch counters under kernel replay. For
request-linked evidence, add --hy4-nvtx to the native launch and --trace ROUNDS.jsonl
to convert. Systems joins host launch ranges to correlated device events. Compute
can retain the NVTX label of each selected measured kernel. Each profiler keeps
its own process and timing scope. Neither supplies a complete workload ceiling.
"""

import argparse
import csv
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

if __package__:
    from . import nvtx
    from .traffic import bench, require
else:
    import nvtx
    from traffic import bench, require

METRICS = {
    "dram__bytes_read.sum": ("dram_read_bytes", 1),
    "dram__bytes_write.sum": ("dram_write_bytes", 1),
    "lts__t_sectors_op_read.sum": ("l2_read_bytes", 32),
    "lts__t_sectors_op_write.sum": ("l2_write_bytes", 32),
}
KERNEL_TABLES = nvtx.KERNELS
TRANSFER_TABLES = nvtx.TRANSFERS


def launch(args, command):
    require(command and command[0] == "--", "put the explicit native server argv after --")
    cmd = command[1:]
    require(
        len(cmd) >= 3
        and cmd[1] == "hy4"
        and "--execute" in cmd
        and "--mock-engine" not in cmd
        and "--dry-run" not in cmd,
        "expected executing native Hy4 server",
    )
    binary = Path(cmd[0]).resolve(strict=True)
    require(bench.file_digest(binary) == args.binary_sha256, "native executable digest mismatch")
    flags = [a for a in cmd[2:] if a.startswith("--")]
    require(len(set(flags)) == len(flags), "duplicate native launch options")

    def opt(name, default=None):
        return cmd[cmd.index(name) + 1] if name in flags else default

    listen = opt("--listen")
    require(
        listen and re.fullmatch(r"127\.0\.0\.1:[0-9]+", listen), "explicit dedicated Hy4 loopback listener required"
    )
    url = bench.service_url("http://" + listen + "/v1")
    instance = opt("--instance-id")
    require(
        instance and opt("--round-trace") and opt("--model", bench.SERVED_ID) in (bench.SERVED_ID, bench.MODEL),
        "missing actual Hy4 identity, --instance-id or --round-trace",
    )
    for flag in ("--rank0-manifest-sha256", "--rank1-manifest-sha256"):
        require(
            re.fullmatch("[0-9a-f]{64}", opt(flag, "")) and opt(flag.replace("-manifest-sha256", "-package")),
            f"missing pinned launch option {flag}",
        )
    k, _ = bench.launch_shape(cmd[2:])
    policy = bench.launch_verification(k, opt("--hy4-verify"))
    strict = "--hy4-strict-q1" in flags
    reuse = "--hy4-reuse-kv-prefill" in flags
    ordered = reuse or "--hy4-ordered-prefill" in flags
    fidelity = ordered or strict or "--hy4-fidelity" in flags
    pins = bench.direct_q1_artifacts() if strict else {}
    if reuse:
        pins.update(bench.pack_artifacts(bench.ORDERED_PREFILL, "prefill"))
        pins.update(bench.pack_artifacts(bench.REUSE_KV_PREFILL, "reuse-kv"))
    observed = {}
    if pins:
        root = opt("--packs") or opt("--kernels")
        require(root, "missing the loaded kernel pack directory")
        observed = {key: bench.file_digest(Path(root) / key) for key in pins}
    target = {
        "k": k,
        "verification_policy": policy,
        "strict_q1": strict,
        "fidelity": fidelity,
        "ordered_prefill": ordered,
        "reuse_kv_prefill": reuse,
        "tiled_prefill": "--hy4-tiled-prefill" in flags,
        "binary_sha256": args.binary_sha256,
        "artifacts": observed,
    }
    bench.check_target_variant(target)
    if reuse:
        bench.check_prefill_packs(target)
    if k:
        require(
            bench.file_digest(Path(opt("--dfly2-cubin"))) == opt("--dfly2-cubin-sha256"), "wrong trusted DFly2 cubin"
        )
    devices = [int(opt("--device0", 0)), int(opt("--device1", 1))]
    require(min(devices) >= 0 and len(set(devices)) == 2, "invalid CUDA rank mapping")
    out = args.directory.resolve()
    if args.tool == "nsys":
        prefix = out / "systems"
        profile = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none", "--output", str(prefix)]
        source, export = prefix.with_suffix(".nsys-rep"), prefix.with_suffix(".sqlite")
        convert = ["nsys", "export", "--type=sqlite", "--output", str(export), str(source)]
    else:
        require(
            args.device in devices and args.count is not None and args.count > 0 and args.skip >= 0,
            "NCU needs an enabled --device and explicit positive --count",
        )
        prefix = out / "compute"
        profile = [
            "ncu",
            "--devices",
            str(args.device),
            "--clock-control",
            "none",
            "--cache-control",
            "none",
            "--replay-mode",
            "kernel",
            "--launch-skip",
            str(args.skip),
            "--launch-count",
            str(args.count),
            "--metrics",
            ",".join(METRICS),
            "--export",
            str(prefix),
        ]
        if args.kernel_name:
            profile += ["--kernel-name", args.kernel_name]
        if "--hy4-nvtx" in flags:
            profile += ["--nvtx"]
            if args.nvtx_include:
                profile += ["--nvtx-include", args.nvtx_include]
        source, export = prefix.with_suffix(".ncu-rep"), prefix.with_suffix(".csv")
        convert = ["ncu", "--import", str(source), "--page", "raw", "--csv", "--print-units", "base"]
    require(
        not args.nvtx_include or (args.tool == "ncu" and "--hy4-nvtx" in flags),
        "--nvtx-include requires NCU and the native --hy4-nvtx option",
    )
    return {
        "schema": "hy4-nsight-capture-v1",
        "profiler": args.tool,
        "instance_id": instance,
        "base_url": url,
        "device_ordinals": devices,
        "ncu_device": args.device if args.tool == "ncu" else None,
        "binary_sha256": args.binary_sha256,
        "launch_argv_sha256": bench.digest(cmd[1:]),
        "native_nvtx": "--hy4-nvtx" in flags,
        "verification_policy": policy,
        "strict_q1": strict,
        "direct_q1_pack": bench.DIRECT_Q1 if strict else None,
        "reuse_kv_prefill": reuse,
        "reuse_kv_prefill_pack": bench.REUSE_KV_PREFILL if reuse else None,
        **({"ordered_prefill": True, "ordered_prefill_pack": bench.ORDERED_PREFILL} if reuse else {}),
        "round_trace": str(Path(opt("--round-trace")).resolve()),
        **(
            {"range_export": "compute-nvtx.csv", "range_export_command": [*convert, "--print-nvtx-rename", "kernel"]}
            if args.tool == "ncu" and "--hy4-nvtx" in flags
            else {}
        ),
        "profile_command": [*profile, str(binary), *cmd[1:]],
        "export_command": convert,
        "native_report": source.name,
        "export": export.name,
    }


def collect(args):
    receipt = launch(args, args.command)
    if not args.execute:
        bench.write_json(None, {"mode": "dry-run", **receipt})
        return 0
    profiler = shutil.which(args.tool)
    require(profiler, f"{args.tool} is unavailable on this host")
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    receipt["profiler_version"] = subprocess.check_output(
        [profiler, "--version"], text=True, stderr=subprocess.STDOUT
    ).strip()
    receipt["started_at_utc"] = bench.utc()
    bench.write_json(directory / "capture.json", receipt)
    with (directory / "profiler.log").open("wb") as log:
        proc = subprocess.run(receipt["profile_command"], stdout=log, stderr=subprocess.STDOUT, check=False)
        receipt["profile_exit_code"] = proc.returncode
        receipt["finished_at_utc"] = bench.utc()
        source, export = directory / receipt["native_report"], directory / receipt["export"]
        if not source.is_file():
            bench.write_json(directory / "capture.json", receipt)
            raise ValueError(f"{args.tool} produced no report; see {log.name}")
        if args.tool == "ncu":
            with export.open("xb") as csv_out:
                converted = subprocess.run(receipt["export_command"], stdout=csv_out, stderr=log, check=False)
        else:
            converted = subprocess.run(receipt["export_command"], stdout=log, stderr=subprocess.STDOUT, check=False)
        receipt["export_exit_code"] = converted.returncode
        if "range_export" in receipt and converted.returncode == 0:
            ranges = directory / receipt["range_export"]
            with ranges.open("xb") as csv_out:
                extra = subprocess.run(receipt["range_export_command"], stdout=csv_out, stderr=log, check=False)
            receipt["range_export_exit_code"] = extra.returncode
            if extra.returncode == 0:
                receipt["range_export_sha256"] = bench.file_digest(ranges)
    trace = Path(receipt["round_trace"])
    if receipt["native_nvtx"] and trace.is_file():
        receipt["round_trace_sha256"] = bench.file_digest(trace)
    receipt["native_report_sha256"] = bench.file_digest(source)
    if converted.returncode == 0 and export.is_file():
        receipt["export_sha256"] = bench.file_digest(export)
    bench.write_json(directory / "capture.json", receipt)
    require("export_sha256" in receipt, f"{args.tool} export failed; see {directory / 'profiler.log'}")
    return int(proc.returncode != 0)


def systems(path, pid, ordinals, scoped=None):
    """Read Nsight's process-specific CUDA ordinal and encoded globalPid in its original SQLite export."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        intervals = [[], []]
        spans = [None, None]
        counters = [Counter(), Counter()]
        copies = [Counter(), Counter()]
        used = []
        for table in (*KERNEL_TABLES, *TRANSFER_TABLES):
            if table not in tables:
                continue
            cols = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
            needed = {"start", "end", "deviceId", "globalPid"}
            require(needed <= cols, f"{table} lacks process-correlated timestamps or CUDA device identity")
            xfer = table in TRANSFER_TABLES
            if xfer:
                require("bytes" in cols, f"{table} lacks measured transfer bytes")
            data = db.execute(f"SELECT * FROM {table} WHERE ((globalPid >> 24) & 16777215) = ? ORDER BY start", (pid,))
            count = 0
            for row in data:
                dev = row["deviceId"]
                require(dev in ordinals, "activity device outside frozen launch")
                rank = ordinals.index(dev)
                a, stop = row["start"], row["end"]
                require(type(a) is int and type(stop) is int and 0 <= a <= stop, "invalid Nsight activity interval")
                size = stop - a
                count += 1
                if xfer:
                    byte_count = row["bytes"]
                    require(type(byte_count) is int and byte_count >= 0, "invalid Nsight transfer extent")
                    # Copy-kind is the numeric CUPTI enum from this export. memset is distinct.
                    copies[rank][f"{table}/kind={row['copyKind'] if 'copyKind' in cols else 'none'}"] += byte_count
                    counters[rank]["transfer_events"] += 1
                else:
                    intervals[rank].append((a, stop))
                    counters[rank]["kernel_events"] += 1
                    counters[rank]["summed_kernel_ns"] += size
                spans[rank] = (a, stop) if spans[rank] is None else (min(a, spans[rank][0]), max(stop, spans[rank][1]))
            if count:
                used.append(table)
        require(any(t in used for t in KERNEL_TABLES), "no kernel activity for the attested native PID")
        require(sum(t in used for t in KERNEL_TABLES) == 1, "ambiguous duplicate kernel activity tables")
        merged = [nvtx.merge(r) for r in intervals]
        result = {
            "tables": used,
            "cuda_device_ordinals": ordinals,
            "rank_events": list(map(dict, counters)),
            "rank_copy_bytes_by_cupti_kind": list(map(dict, copies)),
            "rank_activity_span_ns": spans,
            "rank_kernel_busy_ns": [sum(b - a for a, b in r) for r in merged],
            "observed_cross_rank_kernel_overlap_ns": nvtx.intersection_ns(*merged),
            "request_or_round_attribution": None,
            "rank_dram_l2_counters": None,
            "nvtx_table_present": "NVTX_EVENTS" in tables,
        }
        if scoped is not None:
            result["request_or_round_attribution"] = nvtx.systems(db, tables, pid, scoped[0], ordinals, *scoped[1:])
        return result


def integer_cell(value):
    try:
        val = Decimal(value.replace(",", "").strip())
    except (InvalidOperation, AttributeError) as exc:
        raise ValueError("invalid raw NCU counter") from exc
    require(val.is_finite() and val >= 0 and val == val.to_integral(), "NCU expected integral, nonnegative base units")
    return int(val)


def raw_actions(path, pid, device):
    """Read each actual reported launch once, retaining missing counter values."""
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next((row for row in reader if {"ID", "Process ID", "Kernel Name"} <= set(row)), None)
        require(header is not None and len(set(header)) == len(header), "missing or ambiguous NCU raw CSV columns")
        unit_row = next(reader, None)
        require(
            unit_row is not None and len(unit_row) == len(header) and not unit_row[header.index("ID")],
            "missing NCU base-unit row",
        )
        units = dict(zip(header, unit_row, strict=True))
        for values in reader:
            if not values or len(values) == 1 and values[0].startswith("=="):
                continue
            require(len(values) == len(header), "invalid raw NCU CSV row")
            row = dict(zip(header, values, strict=True))
            if integer_cell(row["Process ID"]) != pid:
                continue
            device_text = row.get("Device ID", row.get("Device", "")).strip()
            match = re.fullmatch(r".*\(([0-9]+)\)|([0-9]+)", device_text)
            actual = int(match[1] or match[2]) if match else None
            if actual is not None:
                require(actual == device, "NCU device disagrees with explicit capture filter")
            key = (row["ID"], row.get("Context"), row.get("Stream"))
            require(row["ID"] and key not in result, "duplicate NCU launch result")
            counts = {}
            for metric, (name, multiplier) in METRICS.items():
                val = row.get(metric, "").strip()
                if val.lower() in ("", "n/a", "nan", "not available"):
                    continue
                unit = units[metric].lower().strip()
                require(
                    unit in (("sector", "sectors") if multiplier == 32 else ("b", "byte", "bytes")),
                    f"unexpected NCU unit for {metric}: {unit}",
                )
                counts[name] = integer_cell(val) * multiplier
            result[key] = (row["Kernel Name"], actual, counts)
    require(result, "no measured kernel for the attested native PID")
    return result


def compute(path, pid, device, ordinals, scoped=None, renamed=None):
    """Never extrapolate a selected kernel replay to a request total or native timing."""
    launches = raw_actions(path, pid, device)
    sums, observed = Counter(), Counter()
    for _, _, counts in launches.values():
        sums.update(counts)
        observed.update(counts.keys())
    result = {
        "device": device,
        "rank": ordinals.index(device),
        "profiled_launches": len(launches),
        "measured_launch_count_by_counter": dict(observed),
        "known_partial_sums_bytes": dict(sums),
        "profiled_launches_total_bytes": {
            name: sums[name] if observed[name] == len(launches) else None for name, _ in METRICS.values()
        },
        "process_total_bytes": None,
        "clock_or_overlap": None,
        "request_or_round_attribution": None,
        "scope": "only reported kernel-replay results",
    }
    if scoped is None or renamed is None:
        return result
    labels = raw_actions(renamed, pid, device)
    require(labels.keys() == launches.keys(), "ordinary and NVTX exports have different measured launches")
    items, rejected, by_work = [], Counter(), {}
    instance, expected = scoped[:2]
    forward_shapes = scoped[2] if len(scoped) > 2 else None
    prefill_config = scoped[3] if len(scoped) > 3 else None
    for key, (name, observed_device, counts) in launches.items():
        label, other_device, corroborated = labels[key]
        require(other_device == observed_device and counts == corroborated, "NCU exports disagree on measured launch")
        if not label.startswith(nvtx.PREFIX):
            rejected["no native work range on profiled kernel"] += 1
            continue
        try:
            claim, forward = nvtx.launch_scope(label, instance, ordinals, expected, forward_shapes, prefill_config)
            require(
                observed_device is not None and ordinals[claim[-1]] == observed_device,
                "unverified device on NVTX-named launch",
            )
            require(all(k is not None and k != "" for k in key), "NCU launch lacks action/context/stream identity")
        except (ValueError, KeyError, TypeError) as exc:
            rejected[str(exc)] += 1
            continue
        by_work.setdefault(claim, []).append(counts)
        items.append(
            {
                **nvtx.record(claim, expected),
                **({"target_forward_index": forward[0], "target_forward_rows": forward[1]} if forward else {}),
                "launch_id": key[0],
                "context": key[1],
                "stream": key[2],
                "kernel": name,
                "counter_bytes": {field: counts.get(field) for field, _ in METRICS.values()},
                "evidence": "measured-profiled-kernel-counters" if counts else "unmeasured",
            }
        )
    result["request_or_round_attribution"] = {
        "method": "NCU launch-time NVTX state and raw counters from identical report actions, PID, context, stream and device",
        "profiled_actions": items,
        "work": [
            {
                **nvtx.record(claim, expected),
                "selected_launches": len(observed_actions),
                "selected_counter_bytes": {
                    field: sum(a[field] for a in observed_actions)
                    if observed_actions and all(field in a for a in observed_actions)
                    else None
                    for field, _ in METRICS.values()
                },
                "whole_phase_total_bytes": None,
            }
            for claim in expected
            if claim[-1] == ordinals.index(device)
            for observed_actions in [by_work.get(claim, [])]
        ],
        "unlinked_or_rejected": dict(rejected),
        "linked_events": len(items),
        "whole_workload_counter_coverage": None,
        "qualified_workload_ceiling": False,
    }
    return result


def evidence(path, run, outdir, use_trace):
    r = bench.read_json(path)
    require(
        r["schema"] == "hy4-nsight-capture-v1" and run["schema"] == bench.SCHEMA and run.get("completed_at_utc"),
        "wrong capture or incomplete benchmark",
    )
    require(r.get("export_exit_code") == 0 and r.get("profiler_version"), "incomplete profiler export")
    devices = r["device_ordinals"]
    require(
        len(devices) == 2
        and all(type(d) is int and d >= 0 for d in devices)
        and devices[0] != devices[1]
        and run["service"].get("device_ordinals", devices) == devices,
        "wrong profiler device-to-rank mapping",
    )
    require(bench.digest(run["service"]) == run["service_sha256"], "frozen service digest differs")
    if "verification_policy" in r and "verification_policy" in run["service"]:
        require(
            r["verification_policy"] == run["service"]["verification_policy"], "profiler verification policy differs"
        )
    service = run["service"]
    if not service.get("reuse_kv_prefill"):
        require(
            r.get("reuse_kv_prefill", False) is False and r.get("reuse_kv_prefill_pack") is None,
            "profiler reuse KV prefill mode or pack differs from frozen launch",
        )
    if not service.get("strict_q1"):
        require(
            r.get("strict_q1", False) is False and r.get("direct_q1_pack") is None,
            "profiler strict Q1 mode or pack differs from frozen launch",
        )
    if service.get("reuse_kv_prefill"):
        bench.check_prefill_packs(service)
        require(
            r.get("reuse_kv_prefill") is service.get("reuse_kv_prefill") is True
            and r.get("reuse_kv_prefill_pack") == bench.REUSE_KV_PREFILL
            and r.get("ordered_prefill") is True
            and r.get("ordered_prefill_pack") == bench.ORDERED_PREFILL,
            "profiler reuse KV prefill mode or pack differs from frozen launch",
        )
    if service.get("strict_q1") or service.get("verification_policy") == "independent-q1":
        bench.check_target_variant(service)
        require(
            r.get("verification_policy") == service.get("verification_policy")
            and r.get("strict_q1") is service.get("strict_q1")
            and "direct_q1_pack" in r
            and r["direct_q1_pack"] == (bench.DIRECT_Q1 if service.get("strict_q1") else None),
            "profiler independent/strict Q1 policy or pack differs from frozen launch",
        )
    require(
        r["base_url"] == run["service"]["base_url"]
        and r["instance_id"] == run["instance_id"]
        and r["binary_sha256"] == run["service"]["binary_sha256"]
        and r["launch_argv_sha256"] == run["launch_argv_sha256"],
        "profiler executable, arguments, listener or instance differs from frozen run",
    )
    parts = run["process_epoch"].rsplit("/", 2)
    require(
        len(parts) == 3 and parts[0] and parts[1].isdigit() and parts[2].isdigit(), "missing PID-based process epoch"
    )
    pid = int(parts[1])
    require(pid > 0, "invalid target PID")
    times = [
        datetime.fromisoformat(value)
        for value in (r["started_at_utc"], run["started_at_utc"], run["completed_at_utc"], r["finished_at_utc"])
    ]
    require(
        all(x.tzinfo is not None for x in times) and times == sorted(times),
        "benchmark falls outside the profiled process lifetime",
    )
    sources = []
    fields = ["native_report", "export"]
    if r.get("range_export_exit_code") == 0:
        fields.append("range_export")
    for field in fields:
        artifact = path.parent / r[field]
        require(bench.file_digest(artifact) == r[field + "_sha256"], f"changed Nsight {field}")
        sources.append({"file": os.path.relpath(artifact, outdir), "sha256": r[field + "_sha256"]})
    sources.append({"file": os.path.relpath(path, outdir), "sha256": bench.file_digest(path)})
    scoped = None
    if use_trace and r.get("native_nvtx"):
        require(
            run["service"].get("nvtx") is True
            and r.get("round_trace_sha256")
            and r["round_trace_sha256"] == run.get("trace_sha256"),
            "frozen NVTX option or captured round trace differs",
        )
        if run.get("trace_conditions", {}).get("nvtx_enabled") is True:
            scoped = (run["instance_id"], nvtx.expected_work(run), nvtx.expected_forwards(run), nvtx.prefill_modes(run))
    export = path.parent / r["export"]
    if r["profiler"] == "nsys":
        obs = systems(export, pid, devices, scoped)
    else:
        require(r["profiler"] == "ncu", "unknown profiler")
        renamed = path.parent / r["range_export"] if "range_export" in fields else None
        obs = compute(export, pid, r["ncu_device"], devices, scoped, renamed)
    attributed = obs.get("request_or_round_attribution")
    linked = bool(attributed and attributed["linked_events"])
    missing = [] if linked else ["native Hy4 request/round/phase identifiers on CUDA activities"]
    missing.append(
        "same-execution per-rank DRAM and L2 counters"
        if r["profiler"] == "nsys"
        else "concurrent device timestamps from the same non-replayed workload"
    )
    return {
        "schema": "hy4-rank-activity-v1",
        "scope": "launch-correlated" if linked else "process-only",
        **({"trace_sha256": run["trace_sha256"]} if scoped is not None else {}),
        "collector": r["profiler_version"],
        "run_id": run["run_id"],
        "instance_id": run["instance_id"],
        "service_sha256": run["service_sha256"],
        "hardware_id": run["service"]["hardware_id"],
        "process_epoch": run["process_epoch"],
        "pid": pid,
        "raw_sources": sources,
        "windows": [],
        "observations": obs,
        "missing": missing,
    }


def convert(args):
    run = bench.read_json(args.run)
    if args.trace:
        old = run.get("trace_sha256")
        bench.enrich(run, args.trace, None)
        require(old is None or old == run["trace_sha256"], "benchmark joined a different trace")
    dest = evidence(args.capture.resolve(), run, args.output.parent, bool(args.trace))
    inputs = {args.run.resolve(), *((args.output.parent / s["file"]).resolve() for s in dest["raw_sources"])}
    if args.trace:
        inputs.add(args.trace.resolve())
    require(args.output.resolve() not in inputs, "output overlaps source")
    bench.write_json(args.output, dest)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="op", required=True)
    launch_parser = sub.add_parser("collect", help="dry-run unless --execute is explicit")
    launch_parser.add_argument("--tool", choices=("nsys", "ncu"), required=True)
    launch_parser.add_argument("--directory", type=Path, required=True)
    launch_parser.add_argument("--binary-sha256", required=True)
    launch_parser.add_argument("--device", type=int)
    launch_parser.add_argument("--count", type=int)
    launch_parser.add_argument("--skip", type=int, default=0)
    launch_parser.add_argument("--kernel-name")
    launch_parser.add_argument("--nvtx-include", help="NCU range filter on an opt-in native --hy4-nvtx launch")
    launch_parser.add_argument("--execute", action="store_true")
    launch_parser.add_argument("command", nargs=argparse.REMAINDER)
    conv = sub.add_parser("convert", help="CPU-only conversion of source-pinned Nsight exports")
    conv.add_argument("--capture", type=Path, required=True)
    conv.add_argument("--run", type=Path, required=True)
    conv.add_argument("--trace", type=Path, help="validate native NVTX labels against the pinned request/round JSONL")
    conv.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        return collect(args) if args.op == "collect" else convert(args)
    except (ValueError, TypeError, KeyError, IndexError, OSError, sqlite3.Error, subprocess.SubprocessError) as exc:
        print(f"Hy4 profiler evidence rejected: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
