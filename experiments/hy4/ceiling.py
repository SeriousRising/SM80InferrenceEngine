#!/usr/bin/env python3
"""Calculate Hy4 workload-specific empirical ceilings from local evidence. Uses CPU only.

  python3 experiments/hy4/ceiling.py --calibration .local/hillclimb-hy4/calibration-20261201T213855Z
  python3 experiments/hy4/ceiling.py --calibration CAL_DIR --storage-calibration storage-queued.jsonl \
      --startup-observations W8_DIR --output startup-report.json
  python3 experiments/hy4/ceiling.py --calibration DIR --run checked.json --trace rounds.jsonl \
      --events physical.json --output report.json --metadata-out metadata.json
  python3 tools/bench_hy4.py --analyze checked.json --trace rounds.jsonl --metadata metadata.json --output scored.json

--formats describes the physical activity interchange. Inventory and isolated probes
alone produce no workload ceiling. The source traffic calculations never populate
the benchmark's measured ceiling fields.
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

if __package__:
    from . import nsight, physical, startup
    from .traffic import (
        HEADERS,
        audit_example,
        bench,
        draft_source,
        inventory,
        require,
        target_cache,
        target_source,
    )
else:
    import nsight
    import physical
    import startup
    from traffic import (
        HEADERS,
        audit_example,
        bench,
        draft_source,
        inventory,
        require,
        target_cache,
        target_source,
    )

METRICS = {
    "decode": ("traced_decode_tok_s", "decode_rounds"),
    "deep": ("traced_decode_tok_s", "decode_rounds"),
    "concurrent": ("aggregate_end_to_end_tok_s", "whole_wave"),
    "transition": ("aggregate_end_to_end_tok_s", "whole_wave"),
    "cold": ("prompt_to_first_content_tok_s", "to_first_content"),
    "warm": ("first_content_seconds", "to_first_content"),
}

FORMATS = """Physical input is an optional JSON export in a common nanosecond clock domain.
  schema: hy4-rank-activity-v1
  collector: tool/build that measured the activity
  run_id, instance_id, service_sha256, trace_sha256, hardware_id: from the verified run
  calibration_sha256: raw file set digest from the calibration-only report
  clock_domain: common-monotonic-ns
  power_limit_w: [175,175] from the serving capture
  device_ordinals: the launch's two frozen visible CUDA ordinals, in rank order
  calibration_device_by_rank: actual devices from this capture mapped to GPU indices
    0 and 1 in calibration, in rank order. A reordered CUDA visibility namespace
    must be resolved by the collector before applying physical bandwidth rates.
  raw_sources: list of {file, sha256, pointer} for original activity exports;
    pointer is a JSON pointer to an array of windows in each hashed file. The
    records and counters are read directly from those exports. Each raw export
    also identifies instance_id, hardware_id, power_limit_w, clock_domain and
    the same two device mappings.
  Each source window has {cell, repetition, scope, response_ids, complete, dropped_events, events}.

For per-request evidence, each original export identifies the frozen process_epoch.
Each device activity carries pid, device and correlation_id. The original cuda_apis
array records pid, thread_id, correlation_id, name, start_ns and end_ns. The
nvtx_ranges array records pid, thread_id, event_type=59, domain_id=0, start_ns,
end_ns and the native hy4.work.v1 JSON range text. The converter checks enqueue
containment, a unique API correlation, rank, request, round and phase. Actual
GEMM descriptors also require matching measured_gemms on the correlated API
and shape_source=captured-kernel-arguments or captured-library-descriptor.
Serial and independent Q1 require native target_forward_index and target_forward_rows
on each launch range. Each lane has its own sequence of rank 0 then rank 1 per
forward. For independent Q1 a single index 0 identifies the whole ticket, including
on early rejection. Each operator's GEMM dimensions come from its own captured
launch. Round-only ranges retain phase attribution.

Use one non-overlapping counter range per GPU event, with timestamps correlated
across ranks. Do not duplicate counts from a replay or assign pair-wide counts to
both members. The event id identifies an activity uniquely in this capture.

GPU event fields
  id, kind="gpu", rank=0|1, start_ns, end_ns, work
  dram_read_bytes, dram_write_bytes, l2_read_bytes, l2_write_bytes
  work entries are [server_response_id, round_index, phase]. For instance,
  ["chatcmpl-...",0,"target"]. Each verify needs both ranks. A measured next
  proposal has phase "draft" on rank 1. Prefill uses index -1, phases "prefill"
  and "draft". The current native ranges identify a single owner per launch. A paired
  wall-clock interval alone supplies neither rank events nor counters.
  Optional gemms contain {kind:"bf16_lt_flops", m, n, k, calls} for serial measured
  invocations on this event. Other arithmetic needs matching isolated probes.
  For compute coverage, label each GPU event compute_class="bf16-lt" with its
  actual GEMMs or compute_class="memory-only" for memory-only operations.
  For prefill and first-content scopes use compute_coverage="complete-matched-shapes"
  only when every material compute operation maps to its implemented calibration.

I/O event fields
  id, kind, start_ns, end_ns, bytes
  pinned_h2d_bytes and peer_to_0_bytes or peer_to_1_bytes also need rank,
  bytes_per_copy and copies. rank is the H2D destination or the peer source.
  nvme_direct_qd1 needs direct=true and queue_depth=1.
  nvme_direct_workers uses direct=true, synchronous_per_worker=true, workers
  and block_bytes from the observed parallel direct-read operation. sha256_memory
  matches workers, source_bytes, independent_streams=true, input_source=resident-memory
  and implementation=python-hashlib-sha256. Other SHA implementations need a matching
  calibration for end-to-end qualification. buffered_file_read
  preserves the actual buffered access mode. Process I/O or partition totals
  alone cannot populate file-attributed physical reads or H2D bytes. Other I/O paths or
  unmatched transfer sizes remain uncalibrated. Include hash/validation rereads.
  For startup use cell=cold_start_seconds|warm_start_seconds, scope=cold_startup|
  warm_startup, response_ids=[], startup_instance_id, page_cache=cold-observed|
  warm-observed and complete_io=true. Full startup qualification needs observed
  hash work and complete_validation_work=true across six independent process starts.

Report fields
  logical_requests: actual request/round rows, source-weight bytes, per-query KV
  and IndexPool operands. Source assumptions do not establish cache or DRAM traffic.
  physical_windows: captured bytes, rank activity, cross-rank overlap, and missing fields.
  records: calibrated per-workload values from complete comparable physical captures.
  The peak uses the fastest isolated sample under the cap. Sustained uses medians.
  HBM time uses the larger of measured read bytes/SM read rate and total DRAM
  traffic/fastest isolated SM total-byte rate, for that rank. L2 bytes are reported
  independently; the calibration contains no L2 bandwidth probe. This is an empirical
  HBM envelope, not a latency guarantee. Stage costs also include matched compute
  or transfer bounds. Overlapping events may overlap in the modeled critical path
  only where the correlated hardware timestamps demonstrate overlap.
"""


def target_passes(inv, row, past, configured_policy=None, *, split=22):
    """Apply source and cache costs at the actual start position of each forward."""
    widths = row.get("target_forward_rows")
    basis = "recorded target_forward_rows"
    if (row.get("verification_policy") or configured_policy) == "independent-q1":
        if not widths:
            return None, None, None
        require(widths == [row["verify_rows"]], "independent-q1 requires one measured target ticket")
        experts = row.get("distinct_experts_L1_L41")
        footprint = [r["experts"] for r in target_source(inv, experts, past, widths[0], split=split)] if experts else None
        operand_keys = (
            "latent_kv_read_per_query",
            "latent_kv_write",
            "index_token_key_write",
            "index_pool_input",
            "index_pooled_key_write",
        )
        operands = [{key: rank[key] for key in operand_keys} for rank in target_cache(past, widths[0], split=split)]
        # A ticket can batch dequantization while issuing singleton head and causal attention work.
        # Its routed inventory footprint counts each selected tensor once, independently of execution.
        ticket = {
            "index": 0,
            "past": past,
            "rows": widths[0],
            "shape_basis": basis,
            "expert_counts_by_layer": experts,
            "distinct_expert_inventory_bytes_by_rank": footprint,
            "logical_query_and_cache_update_bytes_by_rank": operands,
            "operator_weight_pass_counts": None,
            "weight_source_bytes_by_rank": None,
            "logical_cache_bytes_and_flops_by_rank": None,
        }
        return [ticket], None, None
    if widths is None:
        if row.get("source_bound_verification_policy"):
            widths = [row["verify_rows"]]
            basis = "recorded verify_rows and one target forward per lane in the pinned W8 executable"
        elif row["verify_rows"] == 1:
            widths = [1]
            basis = "single forward implied by one total verify row"
        else:
            return None, None, None
    counts = row.get("target_forward_expert_counts_by_layer") or [None] * len(widths)
    forwards = []
    for i, (width, experts) in enumerate(zip(widths, counts, strict=True)):
        if experts is None and len(widths) == 1:
            experts = row["distinct_experts_L1_L41"]
        forwards.append(
            {
                "index": i,
                "past": past,
                "rows": width,
                "shape_basis": basis,
                "expert_counts_by_layer": experts,
                "weight_source_bytes_by_rank": target_source(inv, experts, past, width, split=split),
                "logical_cache_bytes_and_flops_by_rank": target_cache(past, width, split=split),
            }
        )
        past += width

    def totals(field):
        summed = []
        for rank in (0, 1):
            values = [f[field][rank] for f in forwards]
            summed.append(
                {
                    key: sum(v[key] for v in values) if all(v[key] is not None for v in values) else None
                    for key in values[0]
                }
            )
        return summed

    return forwards, totals("weight_source_bytes_by_rank"), totals("logical_cache_bytes_and_flops_by_rank")


def logical_request(inv, sample, k, cal, configured_policy=None, *, split=22):
    trace = sample.get("trace")
    result = {
        "response_id": sample.get("response_id"),
        "input_tokens": sample.get("input_tokens"),
        "cached_tokens": sample.get("cached_tokens"),
        "rounds": [],
        "missing": [],
    }
    if trace is None:
        result["missing"].append("request-linked trace")
        return result
    past = sample["input_tokens"]
    n = trace["prefill_proposal_count"] if k else 0
    result["prefill_proposal_count"] = trace.get("prefill_proposal_count")
    result["source_bound_verification_build"] = trace.get("source_bound_verification_build")
    result["prefill_draft"] = draft_source(inv, n, past) if n is not None else None
    if n is None:
        result["missing"].append("prefill proposal generation count")
    for row in trace["rounds"]:
        counts, width = row["distinct_experts_L1_L41"], row["verify_rows"]
        policy = row.get("verification_policy") or trace.get("verification_policy") or configured_policy
        forwards, weights, cache = target_passes(inv, row, past, policy, split=split)
        if policy == "independent-q1":
            result["missing"].append("independent-q1 per-operator passes and cache traffic within the target ticket")
        if forwards is None:
            result["missing"].append("target forward widths for multirow verify")
        elif any(f["expert_counts_by_layer"] is None for f in forwards):
            result["missing"].append("per-forward routed expert unions")
        next_count = row["next_proposal_count"] if k else 0
        draft = draft_source(inv, next_count, past + row["emitted"]) if next_count is not None else None
        projection = modeled = None
        if draft is not None and weights is not None and all(w["total"] is not None for w in weights):
            # One source-weight pass per target forward, per-query KV/pooled scans, score writes and minimum
            # selection reads. Excludes dequant scratch, cache copies, spill/reloads and host traffic.
            keys = (
                "latent_kv_read_per_query",
                "latent_kv_write",
                "index_token_key_write",
                "index_pool_input",
                "index_pooled_key_write",
                "index_scan_per_query",
                "score_write",
                "selection_score_read_min",
                "selected_group_ids_written",
            )
            modeled = [w["total"] + sum(c[key] for key in keys) for w, c in zip(weights, cache, strict=True)]
            modeled[1] += draft["weight_source_bytes"] + draft["latent_kv_read_per_query"] + draft["latent_kv_write"]
            if cal is not None:
                projection = {}
                for regime in physical.REGIMES:
                    seconds = [
                        n / (physical.probe(cal, r, "sm_stream_read_bytes")[regime] * 1e9) for r, n in enumerate(modeled)
                    ]
                    projection[regime] = {
                        "source_and_logical_bytes": modeled,
                        "seconds_by_rank": seconds,
                        "serial_seconds": sum(seconds) if row["group_id"] is None else None,
                    }
        result["rounds"].append(
            {
                "index": row["index"],
                "past": past,
                "verify_rows": width,
                "verification_policy": row.get("verification_policy"),
                "source_bound_verification_policy": row.get("source_bound_verification_policy"),
                "target_forward_rows": row.get("target_forward_rows"),
                "target_forwards": forwards,
                "proposed": row["proposed"],
                "accepted": row["accepted"],
                "emitted": row["emitted"],
                "group_id": row["group_id"],
                "expert_counts_by_layer": counts,
                "E_eff": row["E_eff"],
                "weight_source_bytes_by_rank": weights,
                "logical_cache_bytes_and_flops_by_rank": cache,
                "next_proposal_count": row.get("next_proposal_count"),
                "next_draft": draft,
                "modeled_source_and_logical_bytes_by_rank": modeled,
                "algorithmic_projection": projection,
            }
        )
        past += row["emitted"]
        if counts is None:
            result["missing"].append("per-layer routed unions")
        if draft is None:
            result["missing"].append("next proposal generation count within timed round")
        if row["accepted"] is None:
            result["missing"].append("verified accepted proposals")
    result["missing"] = sorted(set(result["missing"]))
    result["algorithmic_serial_decode_tok_s"] = None
    if result["rounds"] and all(r["algorithmic_projection"] and r["group_id"] is None for r in result["rounds"]):
        result["algorithmic_serial_decode_tok_s"] = {
            regime: sum(r["emitted"] for r in result["rounds"])
            / sum(r["algorithmic_projection"][regime]["serial_seconds"] for r in result["rounds"])
            for regime in physical.REGIMES
        }
    return result


def expert_groups(inv, run, logical):
    by_group = defaultdict(list)
    for rid, req in logical.items():
        for r in req["rounds"]:
            if r["group_id"]:
                by_group[r["group_id"]].append((rid, r))
    output = {}
    for gid, group in run.get("decode_groups", {}).items():
        members = by_group[gid]
        rows = [r for _, r in members]
        dispatch_bytes = None
        if group["complete"] and sorted(rid for rid, _ in members) == sorted(group["response_ids"]):
            if group["expert_batch"] == "fused" and group.get("distinct_experts_L1_L41") is not None:
                require(
                    all(r.get("verification_policy") not in bench.INDEXED_POLICIES for r in rows),
                    "indexed target verification cannot fuse lanes",
                )
                src = target_source(inv, group["distinct_experts_L1_L41"])
                dispatch_bytes = [r["experts"] for r in src]
            if group["expert_batch"] == "separate" and all(
                r["weight_source_bytes_by_rank"] and r["weight_source_bytes_by_rank"][0]["experts"] is not None
                for r in rows
            ):
                dispatch_bytes = [
                    sum(r["weight_source_bytes_by_rank"][rank]["experts"] for r in rows) for rank in (0, 1)
                ]
        output[gid] = {
            "members": group["response_ids"],
            "target_forward_rows_by_member": {rid: r.get("target_forward_rows") for rid, r in members},
            "expert_batch": group["expert_batch"],
            "captured_group_wall_ms": group["elapsed_ms"],
            "expert_source_bytes_by_rank": dispatch_bytes,
            "physical_overlap_from_group_wall": None,
        }
    return output


def load_activity(path, run, cal):
    capture = bench.read_json(path)
    if capture.get("scope") in ("process-only", "launch-correlated"):
        require(
            capture.get("schema") == "hy4-rank-activity-v1"
            and capture.get("windows") == []
            and capture.get("raw_sources"),
            "invalid process-only or launch-correlated profiler evidence",
        )
        for key in ("run_id", "instance_id", "process_epoch", "service_sha256"):
            require(run.get(key) is not None and capture.get(key) == run[key], f"profiler {key} mismatch")
        require(capture["hardware_id"] == run["service"]["hardware_id"], "profiler host differs")
        receipt = path.parent / capture["raw_sources"][-1]["file"]
        verified = nsight.evidence(receipt, run, path.parent, "trace_sha256" in capture)
        require(
            bench.digest(capture) == bench.digest(verified),
            "profiler observations differ from pinned native report and export",
        )
        return {}, {
            "file": str(path),
            "sha256": bench.file_digest(path),
            "scope": capture["scope"],
            "collector": capture["collector"],
            "observations": capture["observations"],
            "missing": capture["missing"],
            "raw_sources": capture["raw_sources"],
        }
    require(
        capture["schema"] == "hy4-rank-activity-v1"
        and capture["clock_domain"] == "common-monotonic-ns"
        and isinstance(capture["collector"], str)
        and capture["collector"].strip(),
        "invalid physical activity source or clock",
    )
    for key in ("run_id", "instance_id", "service_sha256", "trace_sha256"):
        require(key in run and capture[key] == run[key], f"physical activity {key} mismatch")
    require(
        capture["hardware_id"] == run["service"]["hardware_id"]
        and capture["power_limit_w"] == [175, 175]
        and capture["calibration_sha256"] == cal["calibration_sha256"],
        "wrong hardware, cap or calibration",
    )
    devices = capture.get("calibration_device_by_rank")
    require(
        isinstance(devices, list)
        and all(type(d) is int for d in devices)
        and sorted(devices) == [0, 1]
        and run["service"].get("device_ordinals") is not None
        and capture.get("device_ordinals") == run["service"]["device_ordinals"],
        "missing or conflicting physical rank mapping to calibrated cards",
    )
    require(capture["raw_sources"], "missing original activity/counter artifacts")
    sources = []
    source_windows = []
    for source in capture["raw_sources"]:
        original = (path.parent / source["file"]).read_bytes()
        require(bench.sha(original) == source["sha256"], "original physical artifact digest mismatch")
        raw = json.loads(original)
        require(
            all(
                raw.get(field) == capture[field]
                for field in (
                    "hardware_id",
                    "instance_id",
                    "power_limit_w",
                    "clock_domain",
                    "device_ordinals",
                    "calibration_device_by_rank",
                )
            ),
            "original physical capture identity mismatch",
        )
        require(source["pointer"].startswith("/"), "missing physical source JSON pointer")
        node = raw
        for key in source["pointer"][1:].split("/"):
            key = key.replace("~1", "/").replace("~0", "~")
            node = node[int(key)] if isinstance(node, list) else node[key]
        require(isinstance(node, list), "physical source pointer must name a window array")
        sources.extend(node)
        source_windows.append((raw, node))
    if "windows" in capture:
        require(capture["windows"] == sources, "inline activity disagrees with measured source")
    for raw, windows in source_windows:
        nsight.nvtx.check_exported_launches(raw, windows, run)
    by_window = {}
    ids = set()
    for w in sources:
        rep = physical.nat(w["repetition"], "repetition")
        key = (w["cell"], rep)
        require(key not in by_window, "duplicate physical capture window")
        for e in w["events"]:
            require(e["id"] not in ids, "reused physical event across windows")
            ids.add(e["id"])
        by_window[key] = w
    provenance = {
        "file": str(path),
        "sha256": bench.file_digest(path),
        "collector": capture["collector"],
        "clock_domain": capture["clock_domain"],
        "calibration_device_by_rank": devices,
        "raw_sources": capture["raw_sources"],
    }
    return by_window, provenance


def coverage(wave, scope, k):
    expected, numerator, missing = set(), 0, set()
    for s in wave["samples"]:
        rid, t = s.get("response_id"), s.get("trace")
        if not rid or t is None:
            missing.add("request-linked decode/prefill trace")
            continue
        if scope != "decode_rounds":
            expected.update((rid, -1, "prefill", r) for r in (0, 1))
            if k and t.get("prefill_proposal_count") is None:
                missing.add("observed prefill proposal generation count")
            elif t["prefill_proposal_count"]:
                expected.add((rid, -1, "draft", 1))
        if scope != "to_first_content":
            for row in t["rounds"]:
                i = row["index"]
                expected.update((rid, i, "target", r) for r in (0, 1))
                if k and row["next_proposal_count"] is None:
                    missing.add("observed timed next proposal generation count")
                elif row["next_proposal_count"]:
                    expected.add((rid, i, "draft", 1))
        if scope == "decode_rounds":
            numerator += sum(r["emitted"] for r in t["rounds"])
        elif scope == "whole_wave":
            numerator += s["completion_tokens"]
        else:
            if s.get("uncached_prompt_tokens") is None:
                missing.add("observed prompt tail")
            else:
                numerator += s["uncached_prompt_tokens"]
    return expected, numerator, missing


def derive(run, inv, cal, windows):
    require(run["service"].get("pp_split", 22) == 22, "the Hy4 physical ceiling is calibrated for split 22")
    out = {"logical_requests": {}, "physical_windows": {}, "records": {}, "missing": {}}
    logical = out["logical_requests"]
    for s in bench.sample_iter(run):
        if s.get("response_id"):
            logical[s["response_id"]] = logical_request(
                inv, s, run["service"]["k"], cal, run["service"].get("verification_policy")
            )
    out["expert_groups"] = expert_groups(inv, run, logical)
    remaining = set(windows)
    for cell in run["cells"]:
        name, kind = cell["spec"]["name"], cell["spec"]["kind"]
        if kind not in METRICS:
            continue
        metric, scope = METRICS[kind]
        measured, numerators, missing = [], [], set()
        for wave in cell["waves"]:
            key = (name, wave["repetition"])
            w = windows.get(key)
            if w is None:
                missing.add("physical per-rank DRAM/L2 counters and aligned dispatch/transfer events")
                continue
            remaining.remove(key)
            claims, numerator, gaps = coverage(wave, scope, run["service"]["k"])
            missing.update(gaps)
            reqs = [s["response_id"] for s in wave["samples"]]
            groups = defaultdict(list)
            serial_forwards = {}
            independent_forwards = {}
            for rid in reqs:
                for row in logical.get(rid, {}).get("rounds", []):
                    if scope == "to_first_content":
                        break
                    if row["group_id"]:
                        groups[row["group_id"]].append((rid, row["index"]))
                    policy = row["verification_policy"] or run["service"].get("verification_policy")
                    if policy == "independent-q1":
                        independent_forwards[rid, row["index"]] = row["target_forward_rows"]
                    elif policy == "serial-q1" or (
                        row["verify_rows"] > 1
                        and not row["target_forward_rows"]
                        and not row["source_bound_verification_policy"]
                    ):
                        serial_forwards[rid, row["index"]] = row["target_forward_rows"]
            window = physical.physical_window(
                cal,
                w,
                claims,
                reqs,
                scope,
                compute=scope in ("to_first_content", "whole_wave"),
                groups=groups,
                serial_forwards=serial_forwards,
                independent_forwards=independent_forwards,
            )
            if scope == "whole_wave" and len(reqs) > 1 and not any(window["paired_target_overlap_ns"].values()):
                window["missing"].append("physically overlapping target ranks for different members of a paired verify")
                # The serial envelope remains available for diagnosis.
                window["observed_schedule_floor_seconds"] = window["calibrated_floor_seconds"]
                window["calibrated_floor_seconds"] = None
            window["repetition"] = wave["repetition"]
            missing.update(window["missing"])
            measured.append(window)
            numerators.append(numerator)
        if len(measured) != run["repetitions"] or len(measured) < bench.MIN_REPS:
            missing.add("complete physical capture for every independent wave (minimum six)")
        if not run["summary"][name]["measurement_qualified"] or run["run_errors"]:
            missing.add("qualified measured workload")
        if run["service"]["k"] and not all(
            isinstance(run["service"].get("artifacts", {}).get(f), str) and len(run["service"]["artifacts"][f]) == 64
            for f in ("dfly2_cubin", "dfly2_kernel_manifest")
        ):
            missing.add("frozen DFly2 cubin and ABI manifest digests")
        out["physical_windows"][name] = measured
        records = (
            None
            if missing
            else physical.median_reference(metric, bench.workload_digest(run, name), measured, numerators)
        )
        if records:
            out["records"][name] = records
        if missing:
            out["missing"][name] = sorted(missing)
    processes = set()
    for metric, state in (("cold_start_seconds", "cold"), ("warm_start_seconds", "warm")):
        measured, missing = [], set()
        for key in sorted(k for k in remaining if k[0] == metric):
            w = windows[key]
            remaining.remove(key)
            instance = w.get("startup_instance_id")
            require(
                isinstance(instance, str) and instance and instance not in processes,
                "startup process instance was reused or omitted",
            )
            processes.add(instance)
            window = physical.physical_window(cal, w, (), [], state + "_startup")
            if w.get("complete_validation_work") is not True or not any(
                e["kind"] == "sha256_memory" for e in w["events"]
            ):
                window["missing"].append(
                    "complete measured startup hash passes with a matched implementation calibration"
                )
                window["partial_io_floor_seconds"] = window["calibrated_floor_seconds"]
                window["calibrated_floor_seconds"] = None
            measured.append(window)
            missing.update(window["missing"])
        if not measured:
            missing.add("startup I/O activity and initial cache-state measurement")
        elif len(measured) < bench.MIN_REPS:
            missing.add("six independent observed process startups with matching cache state")
        if run["run_errors"]:
            missing.add("complete attested benchmark run")
        out["physical_windows"][metric] = measured
        records = (
            None
            if missing
            else physical.median_reference(metric, bench.workload_digest(run, metric), measured, [1] * len(measured))
        )
        if records:
            out["records"][metric] = records
        if missing:
            out["missing"][metric] = sorted(missing)
    require(not remaining, "physical events refer to unknown cell/repetition")
    return out


def metadata(run, report, report_path, dest, base):
    body = {
        "schema": "hy4-measurements-v1",
        "run_id": run["run_id"],
        "service_sha256": run["service_sha256"],
        "measurements": {},
        "ceilings": {},
    }
    if base:
        old = bench.read_json(base)
        require(
            all(body[k] == old.get(k) for k in ("schema", "run_id", "service_sha256")),
            "base metadata belongs to another run",
        )
        for name, ref in old.get("measurements", {}).items():
            body["measurements"][name] = {**ref, "file": os.path.relpath(base.parent / ref["file"], dest.parent)}
    digest = bench.file_digest(report_path)
    for name, records in report["records"].items():
        entry = {"metric": records["peak"]["metric"]}
        for regime, value in records.items():
            escaped = name.replace("~", "~0").replace("/", "~1")
            entry[regime] = {
                "file": os.path.relpath(report_path, dest.parent),
                "sha256": digest,
                "pointer": f"/records/{escaped}/{regime}",
                "unit": value["unit"],
                "method": value["method"],
            }
        body["ceilings"][name] = entry
    return body


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument(
        "--storage-calibration", type=Path, help="optional storage.py direct-worker and in-memory SHA JSONL"
    )
    parser.add_argument(
        "--startup-observations",
        type=Path,
        help="W8 directory with partial file-cache, process and partition observations",
    )
    parser.add_argument("--headers", type=Path, default=HEADERS)
    parser.add_argument("--run", type=Path, help="completed raw or enriched bench_hy4 receipt")
    parser.add_argument("--trace", type=Path, help="request-linked native round JSONL")
    parser.add_argument("--reference", type=Path, help="independent greedy-ID oracle for raw input")
    parser.add_argument("--events", type=Path, help="optional actual per-rank activity JSON")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--metadata-out", type=Path)
    parser.add_argument("--base-metadata", type=Path, help="retain existing startup, memory or detok references")
    parser.add_argument("--formats", action="store_true")
    args = parser.parse_args(argv)
    if args.formats:
        print(FORMATS)
        return 0
    try:
        require(args.calibration, "--calibration is required")
        require(bool(args.run) == bool(args.trace), "use --run with its actual --trace")
        require(not (args.events or args.reference) or args.run, "physical events/oracle require a run")
        require(not args.metadata_out or (args.run and args.output), "metadata needs --run and --output")
        require(not args.base_metadata or args.metadata_out, "--base-metadata needs --metadata-out")
        inputs = {
            p.resolve()
            for p in (
                args.run,
                args.trace,
                args.events,
                args.reference,
                args.base_metadata,
                args.headers,
                args.storage_calibration,
            )
            if p
        }
        inputs.update(
            (args.calibration / name).resolve() for name in ("gpu.jsonl", "gpu.csv", "exit-codes.json", "nvme.jsonl")
        )
        if args.startup_observations:
            inputs.update((args.startup_observations / name).resolve() for name in startup.OBSERVATION_FILES)
        outputs = [p.resolve() for p in (args.output, args.metadata_out) if p]
        require(
            len(set(outputs)) == len(outputs) and not inputs.intersection(outputs),
            "outputs must be distinct from inputs",
        )
        inv = inventory(args.headers)
        cal = physical.calibration(args.calibration)
        if args.storage_calibration:
            cal = startup.storage_calibration(cal, args.storage_calibration)
        report = {
            "schema": "hy4-ceilings-v1",
            "inventory": inv,
            "audit_check": audit_example(inv),
            "calibration": cal,
            "source_io_scenarios": physical.io_projections(inv, cal),
            "required_device_source_storage": startup.source_floors(inv, cal),
            "records": {},
            "missing": [
                "completed frozen application workload and matching native rounds",
                "request-scoped DRAM and L2 byte counters on both ranks",
                "time-aligned per-rank activity and startup I/O",
            ],
            "unmeasured_isolated_rates": ["L2 bandwidth"],
            "model_scope": "native BF16 target and draft head, split 22; source estimates are separate from physical event counters",
        }
        run = None
        if args.run:
            run = bench.read_json(args.run)
            require(run.get("schema") == bench.SCHEMA and run.get("completed_at_utc"), "incomplete benchmark receipt")
            bench.validate_service(run["service"], run["service"]["k"])
            require(run["service"].get("pp_split", 22) == 22, "the Hy4 physical ceiling is calibrated for split 22")
            require(bench.digest(run["service"]) == run["service_sha256"], "frozen service digest changed")
            old_trace = run.get("trace_sha256")
            bench.enrich(run, args.trace, args.reference)
            require(old_trace is None or old_trace == run["trace_sha256"], "checked run used another trace")
            bench.summarize_run(run)
            windows, provenance = load_activity(args.events, run, cal) if args.events else ({}, None)
            if provenance and args.output:
                provenance["report_relative_file"] = os.path.relpath(args.events, args.output.parent)
            mapping = (provenance or {}).get("calibration_device_by_rank")
            if mapping is not None:
                cal = {**cal, "calibration_device_by_rank": mapping}
            report.update(
                run_id=run["run_id"],
                service_sha256=run["service_sha256"],
                run_sha256=bench.file_digest(args.run),
                trace_sha256=run["trace_sha256"],
                physical_source=provenance,
                projection_device_mapping={
                    "calibration_device_by_rank": mapping or [0, 1],
                    "basis": "physical activity source" if mapping else "illustrative calibration ordering",
                },
                service_modes={
                    key: run["service"].get(key)
                    for key in (
                        "k",
                        "verification_policy",
                        "fidelity",
                        "tiled_prefill",
                        "ordered_prefill",
                        "reuse_kv_prefill",
                        "strict_q1",
                        "dfly2_arithmetic",
                        "nvtx",
                        "startup_trace",
                        "device_ordinals",
                    )
                },
                draft_artifacts={
                    key: run["service"].get("artifacts", {}).get(key)
                    for key in ("dfly2_cubin", "dfly2_kernel_manifest")
                },
            )
            if "strict_q1" in run["service"]:
                report["service_modes"]["direct_q1_pack"] = bench.DIRECT_Q1 if run["service"]["strict_q1"] else None
            if run["service"].get("reuse_kv_prefill"):
                report["service_modes"].update(
                    ordered_prefill_pack=bench.ORDERED_PREFILL, reuse_kv_prefill_pack=bench.REUSE_KV_PREFILL
                )
            report.update(derive(run, inv, cal, windows))
        if args.startup_observations:
            report["startup_observations"] = startup.observations(args.startup_observations, inv, cal, run)
        bench.write_json(args.output, report)
        if args.metadata_out:
            bench.write_json(
                args.metadata_out, metadata(run, report, args.output, args.metadata_out, args.base_metadata)
            )
    except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
        print(f"Hy4 ceiling evidence rejected: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
