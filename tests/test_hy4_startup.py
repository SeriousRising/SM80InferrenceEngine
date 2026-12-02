"""CPU fixtures for direct-worker calibration, buffered startup and partial media bounds."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from experiments.hy4 import physical, startup, traffic

b = traffic.bench
REAL = b.ROOT / ".local/hillclimb-hy4/storage-queued.jsonl"


def sweep(file):
    rows = []
    for name, workers in (("direct_read", [1, 2, 4, 8, 16]), ("sha256_memory", [1, 4, 8, 16])):
        for n in workers:
            size = 2 << 30
            times = [(1 + 0.1 * i) / n for i in range(7)]
            row = {"test": name, "workers": n, "bytes": size, "seconds": times, "median_GB_s": size / times[3] / 1e9}
            row.update(
                {"file": "fixture.safetensors", "block_bytes": 4 << 20}
                if name == "direct_read"
                else {"source_bytes": 8 << 20}
            )
            rows.append(row)
    file.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


class StartupTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.sweep = self.d / "sweep.jsonl"
        self.rows = sweep(self.sweep)
        self.base = {"source_sha256": {"hardware": "c" * 64}, "rates": []}
        self.cal = startup.storage_calibration(self.base, self.sweep)
        self.inv = traffic.inventory()

    def test_sweep_checks_original_times_and_matches_the_issued_algorithm(self):
        direct = {
            "kind": "nvme_direct_workers",
            "bytes": 2 << 30,
            "workers": 4,
            "direct": True,
            "synchronous_per_worker": True,
            "block_bytes": 4 << 20,
        }
        limits = physical.io_limits(self.cal, direct, set())
        self.assertAlmostEqual(limits["sustained_175w"], 1.3 / 4)
        self.assertAlmostEqual(limits["peak"], 1 / 4)
        for override in ({"direct": False}, {"workers": 3}, {"block_bytes": 8192}, {"synchronous_per_worker": False}):
            missing = set()
            physical.io_limits(self.cal, {**direct, **override}, missing)
            self.assertTrue(missing)
        missing = set()
        physical.io_limits(self.cal, {"kind": "buffered_file_read", "bytes": 2 << 30, "direct": False}, missing)
        self.assertIn("matched buffered_file_read size/direction calibration", missing)
        for field, val in [("median_GB_s", 99), ("seconds", [0] * 7), ("workers", 3)]:
            rows = copy.deepcopy(self.rows)
            rows[0][field] = val
            self.sweep.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with self.assertRaises(ValueError):
                startup.storage_calibration(self.base, self.sweep)

    @unittest.skipUnless(REAL.is_file(), "private queued storage calibration unavailable")
    def test_actual_seven_sample_sweep_and_optimistic_unique_byte_arithmetic(self):
        cal = startup.storage_calibration(self.base, REAL)
        rates = cal["storage_sweep"]["best_isolated"]
        self.assertAlmostEqual(rates["direct_read"]["peak"]["GB_s"], 3.047966, places=6)
        self.assertAlmostEqual(rates["direct_read"]["sustained"]["GB_s"], 3.034926, places=6)
        self.assertEqual(rates["direct_read"]["sustained"]["workers"], 4)
        self.assertAlmostEqual(rates["sha256_memory"]["sustained"]["GB_s"], 5.533197, places=6)
        r = startup.source_floors(self.inv, cal)["k5"]
        self.assertEqual(r["unique_source_bytes"], 93399968444)
        self.assertAlmostEqual(
            r["optimistic_storage_seconds_if_all_these_bytes_require_reading"]["peak"], 30.643375, places=6
        )

    def observations(self):
        pins = b.read_json(traffic.PINS_PATH)["shards"]
        src = self.inv["source_bytes"]
        sizes = {
            "target_device": startup.required_source(self.inv, 5)["target_device"],
            "draft": sum(src[k] for k in ("draft_backbone", "draft_correction", "draft_confidence")),
            "embedding": src["host_embedding"],
            "engram_host": src["host_engram"],
            "vision": src["vision"],
            "safetensors_header": self.inv["file_bytes"] - self.inv["tensor_bytes"],
        }

        def snapshot(at, evict):
            return {
                "method": "linux_mincore",
                "page_bytes": 4096,
                "targeted_fadvise_dontneed": evict,
                "started_unix_ns": at,
                "finished_unix_ns": at + 1,
                "categories": {k: {"bytes": v, "resident_bytes": 0 if evict else v} for k, v in sizes.items()},
                "files": {
                    n: {"bytes": v["bytes"], "resident_bytes": 0 if evict else v["bytes"]} for n, v in pins.items()
                },
            }

        b.write_json(self.d / "file-cache-initial.json", snapshot(10, False))
        b.write_json(self.d / "file-cache-before.json", snapshot(15, True))
        b.write_json(
            self.d / "storage-before-launch.json",
            {
                "targeted_cold_requested": True,
                "disk": {"when_unix_ns": 20, "node": "/sys/fixture/partition/stat", "raw": ["0", "0", "99"]},
            },
        )
        frozen = {
            "name": "Hy4 fixture",
            "model": b.SERVED_ID,
            "provider": "unit",
            "base_url": "http://127.0.0.1:18431/v1",
            "checkpoint": [b.MODEL, b.REVISION],
            "tokenizer": [b.TOKENIZER, b.TOKENIZER_REV],
            "max_context": 16384,
            "max_batch": 16,
            "slots": 16,
            "k": 5,
            "manifests": {i: "1" * 64 for i in ("rank0", "rank1", "dfly2")},
            "binary_sha256": "a" * 64,
            "argv_sha256": "b" * 64,
            "hardware_id": "c" * 64,
        }
        (self.d / "http").mkdir()
        b.write_json(
            self.d / "http/observed-startup.json",
            {
                "ready_seconds": 100.0,
                "health": {"status": "ok"},
                "instance": {"process_epoch": "boot/9/188", "instance_id": "id"},
                "frozen": frozen,
                "process_io_at_first_external_health": {"rchar": 10**12, "read_bytes": 10**11},
            },
        )
        samples = [
            {
                "monotonic_ns": 1000000 + i * 10**9,
                "unix_ns": 100 + i * 10**9,
                "disk_sectors_read": 100 + i * 100,
                "pid": 9,
                "clk_tck": 100,
                "majflt": i,
                "user_ticks": i,
                "sys_ticks": i,
                "process_io": {"read_bytes": 100 + i * 1200},
            }
            for i in range(3)
        ]
        (self.d / "owned-process-samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in samples))
        return frozen

    def test_buffered_proc_partition_and_mincore_observations_keep_separate_scopes(self):
        frozen = self.observations()
        r = startup.observations(self.d, self.inv, self.cal, {"service_sha256": b.digest(frozen), "instance_id": "id"})
        self.assertEqual(r["file_access"], "buffered/mmap")
        self.assertEqual(r["startup_count"], 1)
        self.assertFalse(r["qualified_workload_ceiling"])
        self.assertIsNone(r["storage_read_bytes_at_readiness"])
        self.assertEqual(r["process_io_at_first_health_observation"]["read_bytes"], 10**11)
        self.assertEqual(r["periodic_samples"]["partition_read_bytes_first_to_last"], 200 * 512)
        self.assertEqual(r["periodic_samples"]["partition_read_bytes_prelaunch_to_last"], 201 * 512)
        minimum = r["optimistic_required_storage"]
        self.assertEqual(minimum["min_unique_nonresident_source_bytes"], 93399968444)
        self.assertTrue(minimum["partial_application_scope"])
        self.assertNotEqual(minimum["min_unique_nonresident_source_bytes"], 10**11)
        (self.d / "file-cache-before.json").unlink()
        r = startup.observations(self.d, self.inv, self.cal)
        self.assertNotIn("optimistic_required_storage", r)
        self.assertIsNone(r["per_file_block_io_attribution"])

    def test_stale_cache_or_wrong_pid_cannot_supply_measurements(self):
        self.observations()
        ready = self.d / "http/observed-startup.json"
        obj = b.read_json(ready)
        obj["instance"]["process_epoch"] = "boot/22/188"
        b.write_json(ready, obj)
        with self.assertRaisesRegex(ValueError, "PID differs"):
            startup.observations(self.d, self.inv, self.cal)
        ready.unlink()
        before = self.d / "file-cache-before.json"
        obj = b.read_json(before)
        obj["finished_unix_ns"] = 1_000_000_000
        b.write_json(before, obj)
        with self.assertRaisesRegex(ValueError, "later than prelaunch"):
            startup.observations(self.d, self.inv, self.cal)
