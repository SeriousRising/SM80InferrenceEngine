"""CPU checks for the normal Hy4 startup trace and its external health join."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from experiments.hy4 import startup_trace as reader


class StartupTraceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.trace = Path(temp.name) / "trace.jsonl"
        self.observation = Path(temp.name) / "observed-startup.json"
        b = reader.bench
        manifests = {"rank0": "a" * 64, "rank1": "b" * 64}
        self.start = {
            "schema": "hy4-startup/v1", "event": "start", "pid": 7, "unix_ns": 100,
            "identity": {
                "entry_point": "sm80-serve hy4", "execute": True, "instance_id": "run-A", "process_epoch": "boot/7/4",
                "rank_packages": [{"manifest_sha256": sha} for sha in manifests.values()], "dfly2": None,
                "checkpoint_revision": b.REVISION, "tokenizer_revision": b.TOKENIZER_REV,
            },
        }
        self.finish = {
            "schema": "hy4-startup/v1", "event": "finish", "outcome": "listener_ready", "elapsed_ns": 90,
            "worker_ready_ns": 75, "listener_ready_ns": 84, "external_health_ns": None,
            "timings": [
                {"scope": "service", "stage": "worker_start_through_ready_handshake", "calls": 1,
                 "first_start_ns": 10, "last_end_ns": 75, "host_wall_ns": 65},
                {"scope": "service", "stage": "listener_bind_and_spawn", "calls": 1,
                 "first_start_ns": 78, "last_end_ns": 84, "host_wall_ns": 6},
            ],
            "verified_files": [
                {"scope": "rank1", "pass": p, "source": "shard", "ranges": 2, "verified_bytes": 97}
                for p in ("device_preverify_pread_sha", "device_upload_pread_sha")
            ],
            "pinned_h2d": [{"scope": "rank1", "copies": 2, "bytes_per_copy": 16, "submitted_bytes": 32}],
            "moe_repack_submissions": [], "all_process_file_read_bytes": None, "physical_storage_read_bytes": None,
            "h2d_device_ns": None, "repack_device_ns": None, "instrumentation_added_cuda_syncs": 0,
        }
        self.health = {
            "instance": {"instance_id": "run-A", "process_epoch": "boot/7/4"}, "health": {"status": "ok"},
            "ready_seconds": 0.25, "process_io_at_first_external_health": {"read_bytes": 4096},
            "frozen": {
                "name": "sm80-serve hy4", "provider": "sm80-native", "model": b.SERVED_ID,
                "base_url": "http://127.0.0.1:18431/v1", "k": 0, "max_context": 16384, "slots": 16, "max_batch": 16,
                "checkpoint": [b.MODEL, b.REVISION], "tokenizer": [b.TOKENIZER, b.TOKENIZER_REV],
                "binary_sha256": "c" * 64, "hardware_id": "d" * 64, "argv_sha256": "e" * 64,
                "manifests": manifests, "startup_trace": True,
            },
        }

    def write(self, *rows):
        self.trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.observation.write_text(json.dumps(self.health))

    def test_join_preserves_scopes_and_external_counter_boundaries(self):
        self.write(self.start, self.finish)
        report = reader.read_trace(self.trace, self.observation)
        self.assertEqual(report["finish"], self.finish)
        self.assertIsNone(report["finish"]["physical_storage_read_bytes"])
        self.assertEqual(report["external_health"]["process_io_at_first_external_health"], {"read_bytes": 4096})
        self.assertEqual(report["source_sha256"], reader.bench.sha(self.trace.read_bytes()))
        self.assertFalse(report["qualified_workload_ceiling"])
        command = [sys.executable, reader.__file__, str(self.trace), "--observed-startup", str(self.observation)]
        self.assertEqual(json.loads(subprocess.check_output(command)), report)

    def test_both_process_keys_and_manifest_pins_must_match(self):
        for field in ("instance_id", "process_epoch"):
            with self.subTest(field=field):
                wrong = copy.deepcopy(self.start)
                wrong["identity"][field] += "-other"
                self.write(wrong, self.finish)
                with self.assertRaisesRegex(ValueError, field):
                    reader.read_trace(self.trace, self.observation)
        self.health["frozen"]["manifests"]["rank0"] = "0" * 64
        self.write(self.start, self.finish)
        with self.assertRaisesRegex(ValueError, "pins differ"):
            reader.read_trace(self.trace, self.observation)

    def test_serial_dfly_observation_binds_draft_image_and_launch_policy(self):
        self.start["identity"].update(
            verification_policy="serial-q1",
            dfly2={"package": {"manifest_sha256": "6" * 64}, "cubin_sha256": "7" * 64, "arithmetic": "ordered"},
        )
        frozen = self.health["frozen"]
        frozen.update(k=5, verification_policy="serial-q1", dfly2_arithmetic="ordered",
                      artifacts={"dfly2_cubin": "7" * 64})
        frozen["manifests"]["dfly2"] = "6" * 64
        self.write(self.start, self.finish)
        self.assertEqual(reader.read_trace(self.trace, self.observation)["external_health"]["ready_seconds"], 0.25)
        frozen["verification_policy"] = "batch"
        self.write(self.start, self.finish)
        with self.assertRaisesRegex(ValueError, "verification_policy"):
            reader.read_trace(self.trace, self.observation)
        frozen["artifacts"]["dfly2_cubin"] = "8" * 64
        self.write(self.start, self.finish)
        with self.assertRaisesRegex(ValueError, "DFly cubin"):
            reader.read_trace(self.trace, self.observation)

    def test_incomplete_and_cpu_receipts_cannot_join_a_live_observation(self):
        self.write(self.start)
        self.assertIsNone(reader.read_trace(self.trace)["finish"])
        with self.assertRaisesRegex(ValueError, "only a ready normal service"):
            reader.read_trace(self.trace, self.observation)
        for outcome in ("dry_run", "cpu_package_verified", "failed"):
            finish = dict(self.finish, outcome=outcome, worker_ready_ns=None, listener_ready_ns=None)
            self.write(self.start, finish)
            self.assertEqual(reader.read_trace(self.trace)["finish"]["outcome"], outcome)
            with self.assertRaisesRegex(ValueError, "only a ready normal service"):
                reader.read_trace(self.trace, self.observation)

    def test_rejects_inconsistent_copy_sizes_timing_or_physical_claims(self):
        for mutate in (
            lambda end: end["pinned_h2d"][0].update(submitted_bytes=16),
            lambda end: end.update(listener_ready_ns=80),
            lambda end: end.update(physical_storage_read_bytes=0),
            lambda end: end["verified_files"].append(end["verified_files"][0]),
        ):
            finish = copy.deepcopy(self.finish)
            mutate(finish)
            self.write(self.start, finish)
            with self.assertRaises(ValueError):
                reader.read_trace(self.trace, self.observation)
