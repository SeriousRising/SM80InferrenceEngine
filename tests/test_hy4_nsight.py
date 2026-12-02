"""CPU tests using representative Nsight SQLite tables and base-unit CSV export."""

import contextlib
import csv
import io
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.hy4 import ceiling
from experiments.hy4 import nsight as n

b = n.bench


def systems_fixture(path, pid):
    db = sqlite3.connect(path)
    try:
        db.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER,end INTEGER,deviceId INTEGER,globalPid INTEGER,correlationId INTEGER)"
        )
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?)",
            [
                (10, 30, 3, pid << 24, 1),
                (20, 40, 1, pid << 24, 2),
                (20, 35, 3, pid << 24, 3),
                (0, 100, 9, (pid + 1) << 24, 2),
            ],
        )
        db.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER,end INTEGER,deviceId INTEGER,globalPid INTEGER,bytes INTEGER,copyKind INTEGER)"
        )
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (10,15,1,?,6144,1)", (pid << 24,))
        db.commit()
    finally:
        db.close()


def ncu_fixture(path):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Process ID", "Kernel Name", "Context", "Stream", "Device", *n.METRICS])
        w.writerow([""] * 6 + ["byte", "byte", "sector", "sector"])
        w.writerow(["0", "52", "DFly", "4", "7", "NVIDIA Graphics Device (1)", "1,024", "16", "128", "2"])
        w.writerow(["1", "52", "MLA", "4", "8", "1", "2,048", "n/a", "16", "0"])
        w.writerow(["0", "99", "other", "2", "8", "1", "9", "12", "10", "2"])


class NsightTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.exe = self.d / "sm80-serve"
        self.exe.write_bytes(b"test fixture; never executed")
        self.command = [
            "--",
            str(self.exe),
            "hy4",
            "--execute",
            "--listen",
            "127.0.0.1:18431",
            "--instance-id",
            "unit-instance",
            "--round-trace",
            str(self.d / "rounds.jsonl"),
            "--rank0-package",
            "r0",
            "--rank0-manifest-sha256",
            "0" * 64,
            "--rank1-package",
            "r1",
            "--rank1-manifest-sha256",
            "1" * 64,
            "--device0",
            "3",
            "--device1",
            "1",
        ]
        self.base = [
            "collect",
            "--tool",
            "nsys",
            "--directory",
            str(self.d / "capture"),
            "--binary-sha256",
            b.file_digest(self.exe),
        ]

    def test_dry_collection_refuses_production_or_wrong_binary(self):
        with (
            contextlib.redirect_stdout(io.StringIO()) as text,
            mock.patch.object(subprocess, "run", side_effect=AssertionError),
        ):
            self.assertEqual(n.main(self.base + self.command), 0)
            planned = json.loads(text.getvalue())
            self.assertEqual(planned["device_ordinals"], [3, 1])
            self.assertIn("--trace=cuda,nvtx", planned["profile_command"])
            self.assertFalse((self.d / "capture").exists())
        cmd = self.command.copy()
        cmd[cmd.index("127.0.0.1:18431")] = "127.0.0.1:18420"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(n.main(self.base + cmd), 2)
            self.exe.write_bytes(b"wrong")
            self.assertEqual(n.main(self.base + self.command), 2)

    def test_ncu_capture_preserves_clock_and_cache_and_exact_device_filter(self):
        args = self.base.copy()
        args[args.index("nsys")] = "ncu"
        with contextlib.redirect_stdout(io.StringIO()) as text:
            self.assertEqual(n.main(args + ["--device", "1", "--count", "7", "--skip", "2"] + self.command), 0)
            plan = json.loads(text.getvalue())
        cmd = plan["profile_command"]
        self.assertEqual(cmd[cmd.index("--clock-control") + 1], "none")
        self.assertEqual(cmd[cmd.index("--cache-control") + 1], "none")
        self.assertEqual(cmd[cmd.index("--devices") + 1], "1")
        self.assertEqual(cmd[cmd.index("--launch-count") + 1], "7")
        self.assertEqual(cmd[cmd.index("--replay-mode") + 1], "kernel")
        self.assertEqual(plan["export_command"][-4:], ["raw", "--csv", "--print-units", "base"])

    def test_dry_profile_binds_independent_policy_and_optional_direct_pack(self):
        draft = self.d / "dfly.cubin"
        draft.write_bytes(b"cpu fixture")
        cmd = self.command + [
            "--dfly2-package",
            "dfly",
            "--dfly2-manifest-sha256",
            "a" * 64,
            "--dfly2-cubin",
            str(draft),
            "--dfly2-cubin-sha256",
            b.file_digest(draft),
            "--hy4-verify",
            "independent-q1",
        ]
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(n.main(self.base + cmd), 2)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(n.main(self.base + cmd + ["--hy4-fidelity"]), 0)
            nonstrict = json.loads(out.getvalue())
            self.assertEqual(nonstrict["verification_policy"], "independent-q1")
            self.assertIs(nonstrict["strict_q1"], False)
            self.assertIsNone(nonstrict["direct_q1_pack"])
        with mock.patch.dict(
            b.DIRECT_Q1, manifest_sha256=b.sha(b"fixture manifest"), cubin_sha256=b.sha(b"fixture image")
        ):
            pack = self.d / "direct_q1"
            pack.mkdir()
            manifest = pack / "manifest.json"
            manifest.write_bytes(b"fixture manifest")
            image = pack / f"direct-q1-{b.DIRECT_Q1['cubin_sha256'][:16]}.cubin"
            image.write_bytes(b"fixture image")
            strict = cmd + ["--hy4-strict-q1", "--packs", str(self.d)]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(n.main(self.base + strict), 0)
                plan = json.loads(out.getvalue())
                self.assertTrue(plan["strict_q1"])
                self.assertEqual(plan["direct_q1_pack"], b.DIRECT_Q1)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(n.main(self.base + strict + ["--hy4-tiled-prefill"]), 2)
                manifest.write_bytes(b"stale manifest")
                self.assertEqual(n.main(self.base + strict), 2)

    def test_reused_kv_prefill_dry_profile_requires_both_scoring_and_attention_images(self):
        with (
            mock.patch.dict(
                b.ORDERED_PREFILL, manifest_sha256=b.sha(b"ordered manifest"), cubin_sha256=b.sha(b"ordered image")
            ),
            mock.patch.dict(
                b.REUSE_KV_PREFILL, manifest_sha256=b.sha(b"reuse manifest"), cubin_sha256=b.sha(b"reuse image")
            ),
        ):
            for pack, prefix, word in (
                (b.ORDERED_PREFILL, "prefill", "ordered"),
                (b.REUSE_KV_PREFILL, "reuse-kv", "reuse"),
            ):
                d = self.d / pack["pack"]
                d.mkdir()
                (d / "manifest.json").write_bytes((word + " manifest").encode())
                (d / f"{prefix}-{pack['cubin_sha256'][:16]}.cubin").write_bytes((word + " image").encode())
            cmd = self.command + ["--hy4-reuse-kv-prefill", "--packs", str(self.d)]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(n.main(self.base + cmd), 0)
                plan = json.loads(out.getvalue())
                self.assertIs(plan["reuse_kv_prefill"], True)
                self.assertEqual(plan["reuse_kv_prefill_pack"], b.REUSE_KV_PREFILL)
                self.assertEqual(plan["ordered_prefill_pack"], b.ORDERED_PREFILL)
            with contextlib.redirect_stderr(io.StringIO()):
                (self.d / b.ORDERED_PREFILL["pack"] / "manifest.json").write_bytes(b"stale")
                self.assertEqual(n.main(self.base + cmd), 2)

    def test_ncu_uses_actual_base_units_partial_counts_and_no_replay_timing(self):
        path = self.d / "ncu.csv"
        ncu_fixture(path)
        obs = n.compute(path, 52, 1, [3, 1])
        self.assertEqual((obs["profiled_launches"], obs["rank"]), (2, 1))
        self.assertEqual(
            obs["profiled_launches_total_bytes"],
            {
                "dram_read_bytes": 3072,
                "dram_write_bytes": None,
                "l2_read_bytes": (128 + 16) * 32,
                "l2_write_bytes": 2 * 32,
            },
        )
        self.assertEqual(obs["known_partial_sums_bytes"]["dram_write_bytes"], 16)
        self.assertIsNone(obs["process_total_bytes"])
        self.assertIsNone(obs["clock_or_overlap"])
        with self.assertRaisesRegex(ValueError, "device"):
            n.compute(path, 52, 3, [3, 1])
        with self.assertRaisesRegex(ValueError, "native PID"):
            n.compute(path, 10, 1, [3, 1])
        path.write_text(path.read_text().replace(",sector,sector", ",Mbyte,sector"))
        with self.assertRaisesRegex(ValueError, "unit"):
            n.compute(path, 52, 1, [3, 1])

    def test_sqlite_process_overlap_without_request_or_DRAM_attribution(self):
        path = self.d / "sys.sqlite"
        systems_fixture(path, 52)
        obs = n.systems(path, 52, [3, 1])
        self.assertEqual([r["kernel_events"] for r in obs["rank_events"]], [2, 1])
        self.assertEqual(obs["rank_kernel_busy_ns"], [25, 20])
        self.assertEqual(obs["observed_cross_rank_kernel_overlap_ns"], 15)
        self.assertEqual(obs["rank_copy_bytes_by_cupti_kind"][1], {"CUPTI_ACTIVITY_KIND_MEMCPY/kind=1": 6144})
        self.assertIsNone(obs["request_or_round_attribution"])
        self.assertIsNone(obs["rank_dram_l2_counters"])
        with self.assertRaisesRegex(ValueError, "no kernel activity"):
            n.systems(path, 10, [3, 1])

    def test_pinned_collection_conversion_and_ceiling_ingest_remain_process_scoped(self):
        out = self.d / "capture"

        def fake_profiler(cmd, **kwargs):
            if "profile" in cmd:
                (out / "systems.nsys-rep").write_bytes(b"nsys synthetic report")
            else:
                systems_fixture(out / "systems.sqlite", 52)
            return subprocess.CompletedProcess(cmd, 0)

        with (
            mock.patch.object(n.shutil, "which", return_value="/synthetic/nsys"),
            mock.patch.object(subprocess, "check_output", return_value="nsys synthetic fixture 1"),
            mock.patch.object(subprocess, "run", side_effect=fake_profiler),
        ):
            self.assertEqual(n.main(self.base + ["--execute"] + self.command), 0)
        cap = out / "capture.json"
        receipt = b.read_json(cap)
        service = {"base_url": receipt["base_url"], "binary_sha256": receipt["binary_sha256"], "hardware_id": "a" * 64}
        run = {
            "schema": b.SCHEMA,
            "service": service,
            "service_sha256": b.digest(service),
            "run_id": "fixture-run",
            "launch_argv_sha256": receipt["launch_argv_sha256"],
            "instance_id": receipt["instance_id"],
            "process_epoch": "boot/52/525",
            "started_at_utc": receipt["started_at_utc"],
            "completed_at_utc": receipt["finished_at_utc"],
        }
        raw = self.d / "bench.json"
        dest = self.d / "physical.json"
        b.write_json(raw, run)
        cli = ["convert", "--capture", str(cap), "--run", str(raw), "--output", str(dest)]
        self.assertEqual(n.main(cli), 0)
        evidence = b.read_json(dest)
        self.assertEqual(evidence["scope"], "process-only")
        self.assertEqual(evidence["windows"], [])
        windows, prov = ceiling.load_activity(dest, run, None)
        self.assertEqual(windows, {})
        self.assertEqual(prov["observations"]["observed_cross_rank_kernel_overlap_ns"], 15)
        evidence["windows"] = [{"cell": "forged"}]
        b.write_json(dest, evidence)
        with self.assertRaisesRegex(ValueError, "process-only"):
            ceiling.load_activity(dest, run, None)
        with contextlib.redirect_stderr(io.StringIO()):
            run["instance_id"] = "another-instance"
            b.write_json(raw, run)
            self.assertEqual(n.main(cli), 2)
            run["instance_id"] = receipt["instance_id"]
            b.write_json(raw, run)
            (out / "systems.nsys-rep").write_bytes(b"changed after capture")
            self.assertEqual(n.main(cli), 2)

    def test_checked_launch_ranges_join_api_threads_devices_and_real_rounds(self):
        pid, devices = 52, [3, 1]
        path = self.d / "scoped.sqlite"
        expected = {(rid, 0, "verify", rank): "pair" for rid in ("a", "b") for rank in (0, 1)}
        label = lambda rid, rank: (
            n.nvtx.PREFIX
            + json.dumps(
                {
                    "instance_id": "inst",
                    "group_id": "pair",
                    "rank": rank,
                    "device": devices[rank],
                    "work": [[rid, 0, "verify"]],
                }
            )
        )
        with sqlite3.connect(path) as db:
            db.executescript("""
            CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,globalTid INTEGER,endGlobalTid INTEGER,
                                     domainId INTEGER,eventType INTEGER,text TEXT,textId INTEGER);
            CREATE TABLE StringIds(id INTEGER PRIMARY KEY,value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,globalTid INTEGER,correlationId INTEGER,nameId INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,globalPid INTEGER,deviceId INTEGER,correlationId INTEGER,
                                                    demangledName INTEGER,gridX INTEGER,gridY INTEGER,gridZ INTEGER,
                                                    blockX INTEGER,blockY INTEGER,blockZ INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER,end INTEGER,globalPid INTEGER,deviceId INTEGER,correlationId INTEGER,bytes INTEGER,copyKind INTEGER);
            """)
            tid = (pid << 24) | 37
            db.executemany(
                "INSERT INTO StringIds VALUES (?,?)",
                [(19, label("a", 1)), (20, "cuLaunchKernel"), (21, "cuMemcpyDtoDAsync_v2"), (22, "hy4_bf16")],
            )
            schedule = [("a", 0, 1, 40, 120), ("a", 1, 6, 125, 185), ("b", 0, 11, 100, 150), ("b", 1, 16, 186, 215)]
            for corr, (rid, rank, start, ga, gb) in enumerate(schedule, 1):
                db.execute(
                    "INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,0,59,?,?)",
                    (start, start + 4, tid, None, None if corr == 2 else label(rid, rank), 19 if corr == 2 else None),
                )
                db.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,20)", (start + 1, start + 2, tid, corr)
                )
                db.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,22,1536,1,1,128,1,1)",
                    (ga, gb, pid << 24, devices[rank], corr),
                )
            # Activity happens well after the host push/pop. Correlate to the enqueue.
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (2,3,?,19,21)", (tid,))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (22,26,?,3,19,8192,8)", (pid << 24,))
            # Same times on another launch thread, another process, unmatched device, and reused ID.
            for corr, thread, dev in [
                (40, tid + 1, 3),
                (41, ((pid + 1) << 24) | 37, 3),
                (42, tid, 1),
                (43, tid, 3),
                (44, tid, 3),
            ]:
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (2,3,?,?,20)", (thread, corr))
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES "
                           "(55,60,?,?,?,22,1536,1,1,128,1,1)", (pid << 24, dev, corr))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (3,4,?,43,20)", (tid,))
            db.execute("UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET start=3,end=6 WHERE correlationId=44")
        result = n.systems(path, pid, devices, ("inst", expected))["request_or_round_attribution"]
        self.assertEqual(result["linked_events"], 5)
        self.assertEqual(result["paired_verify_kernel_overlap_ns"], {"pair": 25})
        first = result["work"][0]
        self.assertEqual(first["CUPTI_ACTIVITY_KIND_MEMCPY/kind=8"], 8192)
        self.assertEqual(first["kernel_busy_ns"], 80)
        self.assertEqual(first["evidence"], "timing-only")
        self.assertIsNone(first["counter_bytes"])
        self.assertIsNone(first["measured_compute_shape"])
        self.assertEqual(sum(result["unlinked_or_rejected"].values()), 5)
        self.assertFalse(result["qualified_workload_ceiling"])
        with sqlite3.connect(path) as db:
            scope = json.loads(label("a", 0).removeprefix(n.nvtx.PREFIX))
            scope.update(target_forward_index=1, target_forward_rows=1)
            db.execute("UPDATE NVTX_EVENTS SET text=? WHERE start=1", (n.nvtx.PREFIX + json.dumps(scope),))
        shapes = {("a", 0): [1, 1], ("b", 0): [1]}
        checked = n.systems(path, pid, devices, ("inst", expected, shapes))["request_or_round_attribution"]
        steps = checked["work"][0]["target_forwards"]
        self.assertEqual(steps[1]["kernel_busy_ns"], 80)
        self.assertEqual(steps[1]["CUPTI_ACTIVITY_KIND_MEMCPY/kind=8"], 8192)
        self.assertEqual(checked["work"][0]["kernel_profiles"], [
            {"target_forward_index": 1, "kernel": "hy4_bf16", "grid": (1536, 1, 1),
             "block": (128, 1, 1), "launches": 1, "summed_kernel_ns": 80},
        ])
        self.assertIsNone(steps[0]["kernel_busy_ns"])
        self.assertIsNone(steps[1]["counter_bytes"])
        self.assertEqual(checked["paired_verify_kernel_overlap_ns"], {"pair": 25})
        wrong = n.systems(path, pid, devices, ("inst", expected, {("a", 0): [2]}))["request_or_round_attribution"]
        self.assertEqual(wrong["work"][0]["linked_kernel_events"], 0)
        self.assertIn("NVTX target forward differs from native trace", wrong["unlinked_or_rejected"])
        with sqlite3.connect(path) as db:
            db.execute("ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL RENAME COLUMN demangledName TO shortName")
        short = n.systems(path, pid, devices, ("inst", expected, shapes))["request_or_round_attribution"]
        self.assertEqual(short["work"][0]["kernel_profiles"], checked["work"][0]["kernel_profiles"])

    def test_ncu_actions_match_both_pinned_exports_and_observed_device(self):
        path, names = self.d / "raw.csv", self.d / "names.csv"
        ncu_fixture(path)
        expected = {("a", None, "next_proposal", 1): None}
        label = n.nvtx.PREFIX + json.dumps(
            {"instance_id": "inst", "group_id": None, "rank": 1, "device": 1, "work": [["a", None, "next_proposal"]]}
        )
        with path.open() as f:
            rows = list(csv.reader(f))
        rows[2][2] = label
        with names.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        obs = n.compute(path, 52, 1, [3, 1], ("inst", expected), names)["request_or_round_attribution"]
        self.assertEqual(obs["linked_events"], 1)
        self.assertEqual(obs["profiled_actions"][0]["kernel"], "DFly")
        self.assertEqual(obs["profiled_actions"][0]["counter_bytes"]["l2_read_bytes"], 4096)
        self.assertEqual(obs["profiled_actions"][0]["evidence"], "measured-profiled-kernel-counters")
        self.assertIsNone(obs["whole_workload_counter_coverage"])
        bad = n.compute(path, 52, 1, [3, 1], ("another", expected), names)["request_or_round_attribution"]
        self.assertEqual(bad["linked_events"], 0)
        shape = {
            "instance_id": "inst",
            "group_id": None,
            "rank": 1,
            "device": 1,
            "work": [["a", 0, "verify"]],
            "target_forward_index": 1,
            "target_forward_rows": 1,
        }
        rows[2][2] = n.nvtx.PREFIX + json.dumps(shape)
        with names.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        scoped = ("inst", {("a", 0, "verify", 1): None}, {("a", 0): [1, 1]})
        actual = n.compute(path, 52, 1, [3, 1], scoped, names)["request_or_round_attribution"]
        (launch,) = actual["profiled_actions"]
        self.assertEqual((launch["target_forward_index"], launch["target_forward_rows"]), (1, 1))
        self.assertEqual(launch["counter_bytes"]["l2_read_bytes"], 4096)
        self.assertFalse(actual["qualified_workload_ceiling"])
        rows[2][6] = "3"
        with names.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        with self.assertRaisesRegex(ValueError, "exports disagree"):
            n.compute(path, 52, 1, [3, 1], ("inst", expected), names)

    def test_native_work_schema_checks_rank_group_and_observed_proposal(self):
        r = {
            "cells": [
                {
                    "waves": [
                        {
                            "samples": [
                                {
                                    "response_id": "a",
                                    "trace": {
                                        "prefill_proposal_count": 5,
                                        "rounds": [{"index": 0, "group_id": "pair", "next_proposal_count": 0}],
                                    },
                                }
                            ]
                        }
                    ]
                }
            ]
        }
        expected = n.nvtx.expected_work(r)
        self.assertEqual(len(expected), 5)
        val = {"instance_id": "inst", "rank": 0, "device": 3, "group_id": "pair", "work": [["a", 0, "verify"]]}
        text = lambda d: n.nvtx.PREFIX + json.dumps(d)
        self.assertEqual(n.nvtx.decode(text(val), "inst", [3, 1], expected), ("a", 0, "verify", 0))
        config = n.nvtx.prefill_modes(
            {"service": {"fidelity": True, "ordered_prefill": True, "reuse_kv_prefill": True}}
        )
        prefill = {**val, "group_id": None, "work": [["a", None, "prefill"]]}
        for label in (prefill, {**prefill, **config}):
            self.assertEqual(
                n.nvtx.launch_scope(text(label), "inst", [3, 1], expected, None, config),
                (("a", None, "prefill", 0), None),
            )
        with self.assertRaisesRegex(ValueError, "prefill configuration"):
            n.nvtx.launch_scope(
                text({**prefill, **config, "reuse_kv_prefill_pack": b.ORDERED_PREFILL}),
                "inst",
                [3, 1],
                expected,
                None,
                config,
            )
        with self.assertRaisesRegex(ValueError, "prefill configuration"):
            n.nvtx.launch_scope(
                text({**prefill, **config, "arithmetic": "native"}), "inst", [3, 1], expected, None, config
            )
        for replacement in (
            {"rank": True},
            {"device": 1},
            {"group_id": None},
            {"work": [["a", 0, "next_proposal"]]},
            {"work": [["a", 0, "verify"], ["b", 0, "verify"]]},
            {"work": [["a", True, "verify"]]},
        ):
            with self.assertRaises(ValueError):
                n.nvtx.decode(text({**val, **replacement}), "inst", [3, 1], expected)

    def test_scoped_ncu_command_exports_raw_and_range_names_from_same_report(self):
        args = self.base.copy()
        args[args.index("nsys")] = "ncu"
        with contextlib.redirect_stdout(io.StringIO()) as text:
            self.assertEqual(
                n.main(
                    args
                    + ["--device", "1", "--count", "9", "--nvtx-include", "regex:hy4.*/"]
                    + self.command
                    + ["--hy4-nvtx"]
                ),
                0,
            )
        plan = json.loads(text.getvalue())
        self.assertIn("--nvtx", plan["profile_command"])
        self.assertTrue(plan["native_nvtx"])
        self.assertEqual(plan["range_export_command"], [*plan["export_command"], "--print-nvtx-rename", "kernel"])

    def test_scoped_capture_conversion_rejoins_trace_and_rechecks_original_measurement(self):
        out = self.d / "capture"
        newcmd = [*self.command, "--hy4-nvtx"]
        rid = "chatcmpl-cpu-fixture"
        trace = self.d / "rounds.jsonl"
        trace.write_text(
            json.dumps(
                {
                    "schema": "hy4-rounds-v1",
                    "instance_id": "unit-instance",
                    "response_id": rid,
                    "k": 0,
                    "prompt_ids_sha256": "a" * 64,
                    "output_ids": [4, 7],
                    "prefill_output_ids": [4],
                    "prefill_proposal_count": 0,
                    "expert_scope": "request",
                    "nvtx_enabled": True,
                    "rounds": [
                        {
                            "index": 0,
                            "verify_rows": 1,
                            "proposed_ids": [],
                            "accepted": 0,
                            "next_proposal_count": 0,
                            "emitted_ids": [7],
                            "elapsed_ms": 1,
                        }
                    ],
                }
            )
            + "\n"
        )

        def fake(cmd, **kwargs):
            if "profile" in cmd:
                (out / "systems.nsys-rep").write_bytes(b"mock native report")
            else:
                sql = out / "systems.sqlite"
                systems_fixture(sql, 52)
                with sqlite3.connect(sql) as db:
                    db.execute(
                        "CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,globalTid INTEGER,eventType INTEGER,domainId INTEGER,text TEXT)"
                    )
                    db.execute(
                        "CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,globalTid INTEGER,correlationId INTEGER,name TEXT)"
                    )
                    tid = (52 << 24) | 37
                    for cid, rank in [(1, 0), (2, 1)]:
                        a = cid * 3
                        label = n.nvtx.PREFIX + json.dumps(
                            {
                                "instance_id": "unit-instance",
                                "rank": rank,
                                "device": [3, 1][rank],
                                "group_id": None,
                                "work": [[rid, 0, "verify"]],
                            }
                        )
                        db.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,?,59,0,?)", (a, a + 3, tid, label))
                        db.execute(
                            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,'cuLaunchKernel')",
                            (a + 1, a + 2, tid, cid),
                        )
            return subprocess.CompletedProcess(cmd, 0)

        with (
            mock.patch.object(n.shutil, "which", return_value="/synthetic/nsys"),
            mock.patch.object(subprocess, "check_output", return_value="synthetic Nsight"),
            mock.patch.object(subprocess, "run", side_effect=fake),
        ):
            self.assertEqual(n.main(self.base + ["--execute"] + newcmd), 0)
        cap = out / "capture.json"
        receipt = b.read_json(cap)
        service = {
            "base_url": receipt["base_url"],
            "binary_sha256": receipt["binary_sha256"],
            "hardware_id": "e" * 64,
            "device_ordinals": [3, 1],
            "k": 0,
            "nvtx": True,
        }
        run = {
            "schema": b.SCHEMA,
            "service": service,
            "service_sha256": b.digest(service),
            "run_id": "example",
            "launch_argv_sha256": receipt["launch_argv_sha256"],
            "instance_id": "unit-instance",
            "process_epoch": "boot/52/555",
            "started_at_utc": receipt["started_at_utc"],
            "completed_at_utc": receipt["finished_at_utc"],
            "cells": [
                {
                    "waves": [
                        {
                            "samples": [
                                {
                                    "response_id": rid,
                                    "completion_tokens": 2,
                                    "output_ids": [4, 7],
                                    "prompt_ids_sha256": "a" * 64,
                                    "parameters": {"seed": 19},
                                    "output_ids_source": "api",
                                }
                            ]
                        }
                    ]
                }
            ],
        }
        runpath, dest = self.d / "run.json", self.d / "profiled.json"
        b.write_json(runpath, run)
        cli = ["convert", "--capture", str(cap), "--run", str(runpath), "--trace", str(trace), "--output", str(dest)]
        self.assertEqual(n.main(cli), 0)
        profiled = b.read_json(dest)
        self.assertEqual(profiled["scope"], "launch-correlated")
        self.assertEqual(profiled["observations"]["request_or_round_attribution"]["linked_events"], 2)
        b.enrich(run, trace, None)
        self.assertEqual(ceiling.load_activity(dest, run, None)[0], {})
        profiled["observations"]["request_or_round_attribution"]["work"][0]["counter_bytes"] = {"dram_read_bytes": 991}
        b.write_json(dest, profiled)
        with self.assertRaisesRegex(ValueError, "observations differ"):
            ceiling.load_activity(dest, run, None)
        trace.write_text(trace.read_text() + "\n")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(n.main(cli), 2)
