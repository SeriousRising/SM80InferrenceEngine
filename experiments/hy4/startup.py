"""Isolated storage/SHA rates and source-pinned, partial Linux startup observations."""

import json
import math
from itertools import pairwise
from statistics import median

if __package__:
    from .traffic import PINS_PATH, bench, require
else:
    from traffic import PINS_PATH, bench, require

OBSERVATION_FILES = (
    "file-cache-initial.json",
    "file-cache-before.json",
    "storage-before-launch.json",
    "owned-process-samples.jsonl",
    "http/observed-startup.json",
)


def integer(value, name):
    require(type(value) is int and value >= 0, f"invalid {name}")
    return value


def process_io(counters):
    require(
        all(type(v) is int and (k == "cancelled_write_bytes" or v >= 0) for k, v in counters.items()),
        "invalid process I/O counters",
    )
    return counters


def storage_calibration(cal, path):
    raw = path.read_bytes()
    measured = {"direct_read": [], "sha256_memory": []}
    kinds = {
        "direct_read": ("block_bytes", 4 << 20, {1, 2, 4, 8, 16}),
        "sha256_memory": ("source_bytes", 8 << 20, {1, 4, 8, 16}),
    }
    for line in raw.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        label, workers = row["test"], integer(row["workers"], "worker count")
        require(label in kinds, "unknown storage calibration")
        key, block, settings = kinds[label]
        size = integer(row["bytes"], "bytes per timing")
        require(
            workers in settings and size > 0 and row[key] == block and size % (block * workers) == 0,
            "work or worker dimensions disagree with storage.py",
        )
        times = row["seconds"]
        require(
            isinstance(times, list)
            and len(times) >= bench.MIN_REPS
            and all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in times),
            "incomplete isolated storage timings",
        )
        values = [size / t / 1e9 for t in times]
        rate = size / median(times) / 1e9
        require(
            math.isclose(rate, row["median_GB_s"], rel_tol=1e-9),
            "published storage median differs from original timings",
        )
        record = {
            "workers": workers,
            "bytes_per_timing": size,
            key: block,
            "samples": len(times),
            "fastest_GB_s": max(values),
            "median_GB_s": rate,
            "seconds": times,
        }
        if label == "direct_read":
            require(isinstance(row["file"], str) and row["file"], "missing calibrated direct-read file")
            record.update(file=row["file"], maximum_outstanding_reads=workers, observed_device_queue_depth=None)
        measured[label].append(record)
    for key, rows in measured.items():
        require(
            len(rows) == len(kinds[key][2]) and {r["workers"] for r in rows} == kinds[key][2],
            f"missing or duplicate {key} worker series",
        )
        require(
            len({r["bytes_per_timing"] for r in rows}) == 1 and len({r["samples"] for r in rows}) == 1,
            "incomparable storage calibration series",
        )
    require(len({r["file"] for r in measured["direct_read"]}) == 1, "direct read sweep changed shard")
    sources = {**cal["source_sha256"], "storage_worker_sweep": bench.sha(raw)}
    isolated = {}
    for key, rows in measured.items():
        isolated[key] = {}
        for name, column in (("peak", "fastest_GB_s"), ("sustained", "median_GB_s")):
            best = max(rows, key=lambda r: r[column])
            isolated[key][name] = {
                "GB_s": best[column],
                "workers": best["workers"],
                "bytes_per_timing": best["bytes_per_timing"],
            }
    best_storage = {k: {**v, "source": "storage_worker_sweep"} for k, v in isolated["direct_read"].items()}
    for older in cal.get("rates", []):
        if older["kind"] == "nvme_direct_qd1":
            for name, regime in (("peak", "peak"), ("sustained", "sustained_175w")):
                if older[regime] > best_storage[name]["GB_s"]:
                    best_storage[name] = {
                        "GB_s": older[regime],
                        "workers": 1,
                        "source": "nvme.jsonl",
                        "bytes_per_timing": older["work"],
                    }
    return {
        **cal,
        "source_sha256": sources,
        "calibration_sha256": bench.digest(sources),
        "best_isolated_storage_read": best_storage,
        "storage_sweep": {
            "file": str(path),
            "sha256": bench.sha(raw),
            "rates": measured,
            "best_isolated": isolated,
            "io_method": "synchronous O_DIRECT 4 MiB reads per worker; device queue occupancy was not sampled",
            "sha_method": "concurrent independent SHA-256 of an 8 MiB in-memory block",
        },
    }


def transfer_rate(cal, event):
    """Match the operation actually measured by storage.py, including concurrency and issue size."""
    sweep = cal.get("storage_sweep")
    if not sweep:
        return None
    direct = event["kind"] == "nvme_direct_workers"
    if direct and (event.get("direct") is not True or event.get("synchronous_per_worker") is not True):
        return None
    if not direct and (
        event.get("implementation") != "python-hashlib-sha256"
        or event.get("input_source") != "resident-memory"
        or event.get("independent_streams") is not True
    ):
        return None
    group = "direct_read" if direct else "sha256_memory"
    chunk = "block_bytes" if direct else "source_bytes"
    for r in sweep["rates"][group]:
        if (
            type(event.get("workers")) is int
            and event["workers"] == r["workers"]
            and event.get(chunk) == r[chunk]
            and event["bytes"] >= r["bytes_per_timing"]
            and event["bytes"] % (r[chunk] * r["workers"]) == 0
        ):
            return {"peak": r["fastest_GB_s"], "sustained_175w": r["median_GB_s"]}
    return None


def required_source(inv, k):
    src = inv["source_bytes"]
    draft = sum(src[f"draft_{part}"] for part in ("backbone", "correction", "confidence"))
    target = inv["tensor_bytes"] - sum(src[f] for f in ("vision", "host_embedding", "host_engram")) - draft
    # These categories are disjoint pinned file extents. Host-mapped tables,
    # inactive draft confidence, package metadata and repeated SHA passes are excluded.
    return {"target_device": target, "draft": draft - src["draft_confidence"] if k else 0}


def storage_floor(size, cal):
    sweep = cal.get("storage_sweep")
    if not sweep:
        return None
    rates = cal["best_isolated_storage_read"]
    return {regime: size / (source["GB_s"] * 1e9) for regime, source in rates.items()}


def source_floors(inv, cal):
    result = {}
    for k in (0, 5):
        extents = required_source(inv, k)
        size = sum(extents.values())
        result[f"k{k}"] = {
            "mandatory_unique_source_bytes_by_category": extents,
            "unique_source_bytes": size,
            "optimistic_storage_seconds_if_all_these_bytes_require_reading": storage_floor(size, cal),
            "scope": "one pass through distinct required target and active draft source extents, at the best isolated direct-read rate",
        }
    return result


def cache_snapshot(blob, inv):
    require(
        blob["method"] == "linux_mincore" and type(blob["targeted_fadvise_dontneed"]) is bool,
        "unrecognized page-cache capture",
    )
    start, stop = integer(blob["started_unix_ns"], "mincore start"), integer(blob["finished_unix_ns"], "mincore finish")
    require(start <= stop and integer(blob["page_bytes"], "page size") > 0, "invalid mincore interval")
    pins = bench.read_json(PINS_PATH)["shards"]
    files, cats = blob["files"], blob["categories"]
    require(
        all(n in files and files[n]["bytes"] == p["bytes"] for n, p in pins.items()),
        "page cache file set differs from pinned inventory",
    )
    for rows in (files, cats):
        for row in rows.values():
            require(
                integer(row["resident_bytes"], "resident bytes") <= integer(row["bytes"], "file extent"),
                "residency exceeds file extent",
            )
    for field in ("bytes", "resident_bytes"):
        require(
            sum(v[field] for v in files.values()) == sum(v[field] for v in cats.values()),
            "mincore category extents differ from files",
        )
    pinned = required_source(inv, 5)
    require(
        cats["target_device"]["bytes"] == pinned["target_device"]
        and cats["draft"]["bytes"] == pinned["draft"] + inv["source_bytes"]["draft_confidence"],
        "wrong required mincore categories",
    )
    return {
        key: blob[key]
        for key in ("started_unix_ns", "finished_unix_ns", "page_bytes", "targeted_fadvise_dontneed", "categories")
    }


def observations(directory, inv, cal, run=None):
    """Read W8 receipts as written. There is no readiness-aligned sample of partition sectors."""
    inputs = {}

    def original(name):
        p = directory / name
        if not p.is_file():
            return None
        raw = p.read_bytes()
        inputs[name] = bench.sha(raw)
        return raw

    def obj(name):
        raw = original(name)
        return json.loads(raw) if raw is not None else None

    first, before = (obj(f"file-cache-{kind}.json") for kind in ("initial", "before"))
    ready = obj("http/observed-startup.json")
    disk = obj("storage-before-launch.json")
    raw = original("owned-process-samples.jsonl")
    series = [json.loads(line) for line in (raw or b"").splitlines() if line.strip()]
    require(inputs, "no recognized startup observation files")
    out = {
        "source_directory": str(directory),
        "source_sha256": inputs,
        "startup_count": int(ready is not None),
        "scope": "buffered file access and process/partition observations",
        "file_access": "buffered/mmap" if ready is not None else None,
        "file_access_basis": "W8 native checkpoint loader" if ready is not None else None,
        "qualified_workload_ceiling": False,
        "per_file_block_io_attribution": None,
        "h2d_transfers": None,
        "process_io_at_first_health_observation": None,
        "storage_read_bytes_at_readiness": None,
    }
    if ready is not None:
        frozen, instance = ready["frozen"], ready["instance"]
        bench.validate_service(frozen, frozen["k"])
        if run is not None:
            require(
                bench.digest(frozen) == run["service_sha256"] and instance["instance_id"] == run["instance_id"],
                "startup observation belongs to another frozen service or instance",
            )
        require(ready["health"].get("status") == "ok", "missing ready service")
        out.update(
            service_sha256=bench.digest(frozen),
            instance=instance,
            ready_seconds=bench.timed(ready["ready_seconds"]),
            process_io_at_first_health_observation=process_io(ready["process_io_at_first_external_health"]),
        )
    for name, blob in (("initial", first), ("before_launch", before)):
        if blob is not None:
            out[f"cache_{name}"] = cache_snapshot(blob, inv)
    if first and before:
        require(first["finished_unix_ns"] <= before["started_unix_ns"], "misordered page-cache snapshots")
    if disk:
        d = disk["disk"]
        require(isinstance(d["node"], str) and d["node"] and len(d["raw"]) >= 3, "invalid partition sample")
        sectors = int(d["raw"][2])
        require(sectors >= 0, "negative disk sectors")
        out["partition_before_launch"] = {
            "node": d["node"],
            "unix_ns": integer(d["when_unix_ns"], "sector time"),
            "sectors_read": sectors,
        }
        out["targeted_cold_requested"] = disk.get("targeted_cold_requested")
        if before:
            require(
                before["finished_unix_ns"] <= d["when_unix_ns"],
                "cache snapshot is later than prelaunch partition sample",
            )
            require(
                before["targeted_fadvise_dontneed"] is disk["targeted_cold_requested"],
                "page-cache eviction receipts disagree",
            )
    if series:
        pids = {integer(r["pid"], "observed PID") for r in series}
        require(len(pids) == 1 and 0 not in pids, "process sampling changed PID")
        if ready:
            require(
                str(next(iter(pids))) == ready["instance"]["process_epoch"].rsplit("/", 2)[1],
                "startup sampler PID differs",
            )
        for r in series:
            for field in (
                "monotonic_ns",
                "unix_ns",
                "disk_sectors_read",
                "user_ticks",
                "sys_ticks",
                "majflt",
                "clk_tck",
            ):
                integer(r[field], field)
            require(r["clk_tck"] > 0, "invalid /proc tick rate")
            process_io(r["process_io"])
        start, end = series[0], series[-1]
        require(
            all(
                b["monotonic_ns"] > a["monotonic_ns"]
                and all(b[key] >= a[key] for key in ("disk_sectors_read", "user_ticks", "sys_ticks", "majflt"))
                for a, b in pairwise(series)
            ),
            "unordered or reset startup samples",
        )
        require(len({r["clk_tck"] for r in series}) == 1, "changed CPU clock ticks")
        out["periodic_samples"] = {
            "count": len(series),
            "first": start,
            "last": end,
            "covered_seconds": (end["monotonic_ns"] - start["monotonic_ns"]) / 1e9,
            "user_cpu_seconds_first_to_last": (end["user_ticks"] - start["user_ticks"]) / start["clk_tck"],
            "system_cpu_seconds_first_to_last": (end["sys_ticks"] - start["sys_ticks"]) / start["clk_tck"],
            "major_faults_first_to_last": end["majflt"] - start["majflt"],
            "process_io_delta_first_to_last": {
                k: end["process_io"][k] - v for k, v in start["process_io"].items() if k in end["process_io"]
            },
            "partition_read_bytes_first_to_last": (end["disk_sectors_read"] - start["disk_sectors_read"]) * 512,
            "scope": "whole partition between periodic samples; may include other readers and time after readiness",
        }
        if disk:
            d = out["partition_before_launch"]
            require(
                start["unix_ns"] >= d["unix_ns"] and start["disk_sectors_read"] >= d["sectors_read"],
                "partition counter reset or sampler predates launch",
            )
            out["periodic_samples"]["partition_read_bytes_prelaunch_to_last"] = (
                end["disk_sectors_read"] - d["sectors_read"]
            ) * 512
    if before and disk and ready:
        required = required_source(inv, ready["frozen"]["k"])
        lower = {key: max(0, size - before["categories"][key]["resident_bytes"]) for key, size in required.items()}
        total = sum(lower.values())
        out["optimistic_required_storage"] = {
            "min_unique_nonresident_source_bytes_by_category": lower,
            "min_unique_nonresident_source_bytes": total,
            "storage_seconds_at_best_isolated_rate": storage_floor(total, cal),
            "assumptions": "file-cache state immediately before launch; mandatory verified source extents on the calibrated storage path; one physical fetch per missing byte at the best isolated read rate",
            "partial_application_scope": True,
            "qualified_workload_ceiling": False,
        }
    return out
