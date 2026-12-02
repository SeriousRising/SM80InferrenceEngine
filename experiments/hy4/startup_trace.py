"""Read an opt-in Hy4 startup receipt and optionally join the same process's external health observation."""

import argparse
import json
from pathlib import Path

if __package__:
    from .startup import bench, integer, process_io, require
else:
    from startup import bench, integer, process_io, require


def records(finish, name, keys):
    rows = finish[name]
    require(isinstance(rows, list), f"invalid {name} records")
    seen = set()
    for row in rows:
        key = tuple(row[k] for k in keys)
        require(key not in seen, f"duplicate {name} group {key!r}")
        require(isinstance(row["scope"], str) and row["scope"], f"missing {name} scope")
        seen.add(key)
        yield row


def check_finish(row):
    elapsed = integer(row["elapsed_ns"], "elapsed_ns")
    require(isinstance(row["outcome"], str) and row["outcome"], "missing startup outcome")
    require(all(row[key] is None for key in (
        "physical_storage_read_bytes", "all_process_file_read_bytes", "h2d_device_ns", "repack_device_ns",
        "external_health_ns",
    )), "host startup trace contains a device, physical or external measurement")
    require(integer(row["instrumentation_added_cuda_syncs"], "added syncs") == 0, "unexpected added CUDA sync")
    ends = {}
    for t in records(row, "timings", ("scope", "stage")):
        begin = integer(t["first_start_ns"], "stage start")
        end = integer(t["last_end_ns"], "stage end")
        require(begin <= end <= elapsed and integer(t["calls"], "calls") > 0, "invalid stage interval or calls")
        integer(t["host_wall_ns"], "stage wall time")
        ends[t["scope"], t["stage"]] = end
    for f in records(row, "verified_files", ("scope", "pass", "source")):
        require(isinstance(f["source"], str) and f["source"], "missing verified source")
        require(integer(f["ranges"], "ranges") > 0, "empty verified pass")
        integer(f["verified_bytes"], "verified bytes")
    for c in records(row, "pinned_h2d", ("scope", "bytes_per_copy")):
        size = integer(c["bytes_per_copy"], "copy size")
        count = integer(c["copies"], "copy count")
        require(count > 0 and size * count == integer(c["submitted_bytes"], "submitted bytes"), "H2D bytes differ")
    for batch in records(row, "moe_repack_submissions", ("scope",)):
        for field in ("batches", "input_code_bytes", "input_scale_bytes"):
            require(integer(batch[field], field) > 0, "empty repack submission")
    if row["outcome"] == "listener_ready":
        worker = integer(row["worker_ready_ns"], "worker ready")
        listener = integer(row["listener_ready_ns"], "listener ready")
        require(worker <= listener <= elapsed
                and worker == ends.get(("service", "worker_start_through_ready_handshake"))
                and listener == ends.get(("service", "listener_bind_and_spawn")), "unmatched readiness boundary")
    else:
        require(row["worker_ready_ns"] is None and row["listener_ready_ns"] is None, "unexpected readiness claim")


def joined_health(start, finish, path):
    identity = start["identity"]
    require(finish and finish["outcome"] == "listener_ready" and identity.get("execute") is True
            and identity.get("entry_point") == "sm80-serve hy4", "only a ready normal service can join health")
    raw = Path(path).read_bytes()
    health = json.loads(raw)
    instance, frozen = health["instance"], health["frozen"]
    for key in ("process_epoch", "instance_id"):
        require(isinstance(identity[key], str) and identity[key] and identity[key] == instance[key],
                f"external {key} differs from the startup trace")
    epoch = instance["process_epoch"].rsplit("/", 2)
    require(len(epoch) == 3 and epoch[0] and epoch[1] == str(start["pid"]) and epoch[2].isdigit(),
            "startup PID differs from the process epoch")
    bench.validate_service(frozen, frozen["k"])
    require(identity.get("pp_split", 22) == frozen.get("pp_split", 22)
            and type(identity.get("pp_split", 22)) is int, "frozen pipeline split differs from startup")
    require(frozen["name"] == "sm80-serve hy4" and frozen.get("startup_trace", True) is True,
            "frozen launch differs from the instrumented normal service")
    ranks = identity["rank_packages"]
    require(isinstance(ranks, list) and len(ranks) == 2, "missing two rank manifest pins")
    manifests = {f"rank{i}": p["manifest_sha256"] for i, p in enumerate(ranks)}
    if identity["dfly2"] is not None:
        draft = identity["dfly2"]
        manifests["dfly2"] = draft["package"]["manifest_sha256"]
        require(draft["cubin_sha256"] == frozen["artifacts"]["dfly2_cubin"], "DFly cubin pin differs")
        if "dfly2_arithmetic" in frozen:
            require(draft["arithmetic"] == frozen["dfly2_arithmetic"], "frozen DFly arithmetic differs")
    require(manifests == frozen["manifests"]
            and identity["checkpoint_revision"] == frozen["checkpoint"][1]
            and identity["tokenizer_revision"] == frozen["tokenizer"][1], "frozen package or revision pins differ")
    for field in ("max_context", "max_batch", "slots", "verification_policy", "ordered_prefill", "tiled_prefill",
                  "nvtx", "round_trace", "trace_experts"):
        if field in frozen and field in identity:
            require(identity[field] == frozen[field], f"frozen {field} differs")
    if "device_ordinals" in frozen:
        require(identity["devices"] == frozen["device_ordinals"], "frozen device topology differs")
    require(health["health"].get("status") == "ok", "external health did not report ready")
    return {
        "source_sha256": bench.sha(raw), "service_sha256": bench.digest(frozen),
        "binary_sha256": frozen["binary_sha256"], "instance": instance,
        "ready_seconds": bench.timed(health["ready_seconds"]),
        "process_io_at_first_external_health": process_io(health["process_io_at_first_external_health"]),
    }


def read_trace(path, observed=None):
    """Return original scoped rows, a content digest and optional independently observed health."""
    raw = Path(path).read_bytes()
    try:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        require(1 <= len(rows) <= 2 and all(r["schema"] == "hy4-startup/v1" for r in rows), "invalid startup trace")
        start = rows[0]
        require(start["event"] == "start" and integer(start["pid"], "PID") > 0
                and isinstance(start["identity"], dict), "missing startup identity")
        integer(start["unix_ns"], "start time")
        finish = rows[1] if len(rows) == 2 else None
        if finish is not None:
            require(finish["event"] == "finish", "missing terminal startup event")
            check_finish(finish)
        return {
            "schema": "hy4-startup-report/v1", "source_sha256": bench.sha(raw), "start": start, "finish": finish,
            "external_health": joined_health(start, finish, observed) if observed is not None else None,
            "qualified_workload_ceiling": False,
        }
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"invalid startup trace or observation: {error}") from error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--observed-startup", type=Path, help="same process's http/observed-startup.json")
    args = parser.parse_args()
    try:
        print(json.dumps(read_trace(args.trace, args.observed_startup), indent=2))
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
