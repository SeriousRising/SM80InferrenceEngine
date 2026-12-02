"""Join normal Hy4 HTTP lanes to real routed forwards and the logical ceiling model."""

import hashlib
import statistics

from .ceiling import bench, logical_request, require
from .traffic import SPLIT

EOS = 120025
ROUTE_FIELDS = ("expert_ids_by_layer", "target_forward_expert_ids_by_layer")
ROUND_FIELDS = ("verification_policy", "verify_rows", "target_forward_rows", "proposed_ids",
                "accepted", "emitted_ids", "next_proposal_count")


def lane_stats(values):
    return {"mean": statistics.mean(values), "max": max(values)} if values else None


def process_contract(process, startup):
    """Validate observed flags against the actual argv, independent of stage names."""
    argv, service, instance = (process[k] for k in ("argv", "frozen", "instance"))

    def opt(name):
        return argv[argv.index(name) + 1]

    require(argv[1] == "hy4" and "--execute" in argv and "--dry-run" not in argv,
            "expected an executing normal service")
    require(service["name"] == "sm80-serve hy4"
            and service["argv_sha256"] == bench.digest(bench.comparable_argv(argv))
            and instance["launch_argv_sha256"] == bench.digest(argv[1:]),
            "process argv differs from its recorded identity")
    require(startup["process_epoch"] == instance["process_epoch"]
            and startup["instance_id"] == instance["instance_id"] == opt("--instance-id"),
            "startup and serving process epochs differ")
    k, (context, slots, max_batch) = bench.launch_shape(argv[2:])
    split = bench.launch_split(argv[2:])
    require(service.get("pp_split", SPLIT) == startup.get("pp_split", SPLIT) == split,
            "startup or frozen service pipeline split differs from argv")
    policy = bench.launch_verification(k, opt("--hy4-verify") if "--hy4-verify" in argv else None)
    require(service["k"] == k and service["verification_policy"] == policy
            and (service["max_context"], service["slots"], service["max_batch"]) == (context, slots, max_batch),
            "service geometry or policy disagrees with argv")
    expected = {"execute": True, "entry_point": "sm80-serve hy4", "profile": opt("--profile"),
                "prefix_cache_entries": int(opt("--prefix-cache")), "prefill_chunk": int(opt("--prefill-chunk")),
                "verification_policy": policy, "max_context": context, "slots": slots, "max_batch": max_batch,
                "arithmetic": "ordered-fidelity", "rope_phase_cache": service["rope_phase_cache"],
                "cuda_profile_every": int(opt("--hy4-cuda-profile-every")) if "--hy4-cuda-profile-every" in argv else None}
    flags = {"parallel_routed_upload": "--hy4-parallel-routed-upload", "round_trace": "--round-trace",
             "trace_experts": "--trace-experts", "strict_q1": "--hy4-strict-q1", "nvtx": "--hy4-nvtx",
             "reuse_kv_prefill": "--hy4-reuse-kv-prefill"}
    for field, flag in flags.items():
        expected[field] = flag in argv
        require(service.get(field, False) is expected[field], f"service {field} differs from argv")
    require(all(startup.get(key) == value for key, value in expected.items())
            and (startup["dfly2"] is not None) == bool(k), "startup options disagree with launched argv")
    return expected


def check_http(call, result, instance):
    body = call["body"]
    prefix = hashlib.sha256(instance.encode()).hexdigest()[:24]
    rid = result["response_id"]
    worker_id = rid.removeprefix(f"chatcmpl-{prefix}-")
    require(rid == f"chatcmpl-{prefix}-{worker_id}" and worker_id.isdecimal()
            and rid.startswith(f"chatcmpl-{prefix}-"), "HTTP response ID belongs to a different instance")
    output = bench.token_ids(result["output_ids"])
    require(result["prompt_tokens"] == call["input_tokens"] and result["cached_tokens"] == call["cached_tokens"]
            and len(output) == result["completion_tokens"] > 0
            and bench.completion_length_ok(result, body["max_tokens"]), "HTTP usage or generation budget mismatch")
    require((result["finish_reason"] == "stop") == (output[-1] == EOS) and EOS not in output[:-1],
            "HTTP finish reason and EOS disagree")
    return (bench.answer_ok(call["answer_kind"], call["expected_answer"], result["content"])
            if call["answer_kind"] is not None else None)


def request_evidence(inv, call, sample, row, process, groups):
    service, instance = process["frozen"], process["instance"]
    rid = sample["response_id"]
    capture = service["trace_experts"]
    output, summary = bench.decode_trace(row, {**sample, "prompt_ids_sha256": call["prompt_ids_sha256"]},
                                        {"instance_id": instance["instance_id"], "service": service})
    require(summary is not None and bench.trace_has_contract(row, bench.target_trace_contract(service))
            and row["verification_policy"] == service["verification_policy"]
            and row["checkpoint_revision"] == bench.REVISION and row["routing_capture_in_timing"] is capture
            and row["nvtx_enabled"] is service["nvtx"], "incomplete trace or mismatching observer/math contract")
    body, sampling = call["body"], row["sampling"]
    full_draft = row["prefill_proposal_count"] > 0
    width = 120832 if body["temperature"] else 1
    expected = {"seed": body["seed"], "top_p": body["top_p"], "top_k_resolved": 120832,
                "target_top_k_effective": width, "draft_top_k_effective": width if full_draft else None,
                "repetition_penalty": 1, "frequency_penalty": 0, "presence_penalty": 0,
                "target_penalty_order": "before_top_k", "draft_uses_reply_penalties": False if full_draft else None}
    require(row["seed"] == body["seed"] and abs(sampling["temperature"] - body["temperature"]) < 1e-7
            and all(sampling[k] == v for k, v in expected.items()), "observed sampler differs from the HTTP body")
    prefix = row["prefill_output_ids"]
    require(len(prefix) == 1, "missing prefill emission")
    split = service.get("pp_split", SPLIT)
    rank_layers = (range(1, split), range(split, 42))
    logical = logical_request(inv, {**sample, "input_tokens": call["input_tokens"], "trace": summary},
                              service["k"], None, service["verification_policy"], split=split)
    request_union = [set() for _ in range(41)]
    forward_means = [[], [], []]
    round_means = []
    emission_index = 1
    proposal_count = row["prefill_proposal_count"]
    for raw, modeled in zip(row["rounds"], logical["rounds"], strict=True):
        i = raw["index"]
        pair = raw["group_timing"]
        require(raw["round_id"] == f"{rid}/{i}" and raw["target_forward_count"] == len(raw["target_forward_rows"])
                and (raw["elapsed_ms"] is None) == (pair is not None), "missing round/forward/timing identity")
        require(len(raw["proposed_ids"]) == proposal_count, "round proposal count differs from the previous emission")
        require(raw["verification_policy"] != "plain-q1" or raw["accepted"] == 0, "plain round accepted drafts")
        proposal_count = raw["next_proposal_count"]
        if pair is not None:
            require(pair["group_id"].startswith(instance["instance_id"] + "/") and pair["expert_batch"] == "separate",
                    "invalid native group or expert dispatch scope")
            bench.join_group(groups, rid, raw)
        require(all((field in raw) == capture for field in ROUTE_FIELDS), "routed expert observer coverage differs")
        forwards = modeled["target_forwards"]
        require(forwards and modeled["past"] == call["input_tokens"] + emission_index - 1,
                "target forwards lack their committed cache position")
        proposed = raw["proposed_ids"]
        committed = raw["emitted_ids"]
        for forward in forwards:
            start = forward["past"] - modeled["past"]
            inputs = [output[emission_index - 1], *(committed if raw["verification_policy"] == "serial-q1" else proposed)]
            forward["input_ids"] = inputs[start:start + forward["rows"]]
            require(len(forward["input_ids"]) == forward["rows"], "forward inputs exceed the recorded proposals")
            forward["committed_query_rows"] = min(forward["rows"], max(0, len(committed) - start))
            if not capture:
                continue
            layers = raw[ROUTE_FIELDS[1]][forward["index"]]
            counts = forward["expert_counts_by_layer"]
            require(layers is not None and counts == list(map(len, layers)), "missing per-forward routed expert sets")
            forward["expert_sets_by_rank"] = [
                {layer: layers[layer - 1] for layer in rank} for rank in rank_layers
            ]
            for union, experts in zip(request_union, layers, strict=True):
                union.update(experts)
            for values, selected in zip(forward_means, (counts, counts[:split - 1], counts[split - 1:]), strict=True):
                values.append(statistics.mean(selected))
        if capture:
            require(modeled["E_eff"] is not None, "routed round lacks its expert union")
            round_means.append(modeled["E_eff"])
        modeled.update(round_id=raw["round_id"], emission_begin=emission_index,
                       **{key: raw[key] for key in ("emitted_ids", "proposed_ids", "elapsed_ms", "group_timing")})
        emission_index += len(committed)
    require(emission_index == len(output) and proposal_count == 0, "incomplete emitted sequence or live terminal proposal")
    capture_complete = capture and bool(row["rounds"])
    modeled_bytes = [round_["modeled_source_and_logical_bytes_by_rank"] for round_ in logical["rounds"]]
    return {**logical, "process_epoch": instance["process_epoch"],
            "prefill_output_ids": prefix, "output_ids": output, "residency": bench.checked_residency(
                row["residency"], call["input_tokens"], service["slots"]),
            "forward_E_eff": lane_stats(forward_means[0]), "forward_E_eff_by_rank": [lane_stats(v) for v in forward_means[1:]],
            "round_union_E_eff": lane_stats(round_means),
            "request_expert_union_by_rank": [{layer: sorted(request_union[layer - 1]) for layer in rank}
                                             for rank in rank_layers] if capture_complete else None,
            "modeled_decode_source_and_logical_bytes_by_rank": [
                sum(values[rank] for values in modeled_bytes) for rank in range(2)
            ] if modeled_bytes and all(values is not None for values in modeled_bytes) else None,
            "physical_dram_bytes": None, "physical_l2_bytes": None}


def join_wave(inv, calls, samples, rows, process):
    require(len(calls) == len(samples) and bool(samples), "incomplete HTTP wave")
    response_ids = {sample["response_id"] for sample in samples}
    by_id = {row["response_id"]: row for row in rows}
    require(len(response_ids) == len(samples) and len(by_id) == len(rows), "duplicate request or trace ID")
    require(set(by_id) == (response_ids if process["frozen"]["round_trace"] else set()),
            "HTTP and trace response IDs do not match")
    groups = {}
    result = []
    for call, sample in zip(calls, samples, strict=True):
        answer_ok = check_http(call, sample, process["instance"]["instance_id"])
        row = by_id.get(sample["response_id"])
        receipt = request_evidence(inv, call, sample, row, process, groups) if row else None
        result.append({"answer_ok": answer_ok, "trace": receipt})
    bench.finish_groups(groups)
    require(all(row["complete"] for row in groups.values()), "a paired timing group lacks a peer")
    return result, groups


def comparable_rounds(trace):
    if trace is None:
        return None
    return [{key: row[key] for key in ROUND_FIELDS} for row in trace["rounds"]]


def expert_comparisons(left, right):
    """Compare singleton forwards at the same committed token prefix and position."""
    if not left or not right or not left["request_expert_union_by_rank"] or not right["request_expert_union_by_rank"]:
        return None

    def forwards(trace):
        return {f["past"]: (f, r["emission_begin"] + f["index"])
                for r in trace["rounds"] for f in r["target_forwards"] if f["rows"] == 1}
    a, b = forwards(left), forwards(right)
    comparable, differing = [], []
    for past in sorted(a.keys() & b.keys()):
        af, ai = a[past]
        bf, bi = b[past]
        if ai != bi or left["output_ids"][:ai] != right["output_ids"][:bi] or af["input_ids"] != bf["input_ids"]:
            continue
        comparable.append(past)
        if af["expert_sets_by_rank"] != bf["expert_sets_by_rank"]:
            differing.append(past)
    return {"comparable_positions": comparable, "differing_positions": differing}


def cross_arm(left, right):
    require(len(left) == len(right), "arm lane coverage differs")
    left_ids = {row["response_id"]: row["client_id"] for row in left}
    right_ids = {row["response_id"]: row["client_id"] for row in right}

    def group_members(trace, identities):
        return [sorted(identities[rid] for rid in row["group_timing"]["response_ids"])
                if row["group_timing"] else None for row in trace["rounds"]]

    result = []
    for a, b in zip(left, right, strict=True):
        key = ("workload", "repetition", "phase", "lane", "request_sha256", "prompt_ids_sha256", "client_id")
        require(all(a[k] == b[k] for k in key), "cross-arm frozen request identity differs")
        ta, tb = a["trace"], b["trace"]
        ar, br = comparable_rounds(ta), comparable_rounds(tb)
        full_routes_equal = None
        if ar is not None and ar == br and ta["request_expert_union_by_rank"] and tb["request_expert_union_by_rank"]:
            full_routes_equal = all(
                [f["expert_sets_by_rank"] for f in x["target_forwards"]]
                == [f["expert_sets_by_rank"] for f in y["target_forwards"]]
                for x, y in zip(ta["rounds"], tb["rounds"], strict=True))
        result.append({**{k: a[k] for k in key}, "response_ids": [a["response_id"], b["response_id"]],
                       "epochs": [a["process_epoch"], b["process_epoch"]],
                       "output_ids_equal": a["output_ids"] == b["output_ids"],
                       "cache_usage_equal": a["cached_tokens"] == b["cached_tokens"],
                       "rounds_equal": ar == br if ar is not None and br is not None else None,
                       "round_group_members_equal": group_members(ta, left_ids) == group_members(tb, right_ids)
                       if ar is not None and br is not None else None,
                       "all_matching_round_routes_equal": full_routes_equal,
                       "singleton_route_comparison": expert_comparisons(ta, tb)})
    return result
