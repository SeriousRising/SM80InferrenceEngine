"""Offline Phase 3 replay tests. Private integration checks opt into retained archives."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

from tools import assemble_hy4_baseline as baseline, ingest_hy4_phase3 as ingestion
from tools import package_hy4_phase3_b as profile_b


bench = baseline.bench
ARCHIVE = os.environ.get("HY4_PHASE3_TEST_ARCHIVE")
BUNDLE = os.environ.get("HY4_PHASE3_TEST_B_BUNDLE")
CPU_ATTEMPT = os.environ.get("HY4_PHASE3_TEST_CPU_ATTEMPT")


class QualificationTests(unittest.TestCase):
    def test_wave_clock_places_the_worker_inside_the_operator_window(self):
        ns = 1_000_000_000
        record = {"launch_monotonic_ns": ns, "owners_released_monotonic_ns": 21 * ns,
                  "first_health_monotonic_ns": 2 * ns, "native_start_unix_ns": 100 * ns + 2000,
                  "native_listener_ready_unix_ns": 101 * ns}
        row = {"utc": "1970-01-01T00:01:50+00:00", "monotonic_ns": 11 * ns,
               "gpu_rows": [["0", "P0", 50, 100, 175], ["1", "P0", 50, 100, 175]],
               "health": {"status": "ok", "busy": False, "inflight": 0}}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            evidence = ingestion.Evidence(baseline.Archive(root), None)
            boundary = root / "before.json"
            profile_b.write(boundary, row)
            bounds = (99 * ns, 121 * ns)
            clock = ingestion.WorkerClock.from_worker(record, [])
            self.assertEqual(ingestion.wave_boundary(evidence, boundary, bounds, record, 105 * ns, clock),
                             (11.0, 110 * ns))
            self.assertTrue(clock.legacy_guard_coverage(record, bounds))
            with self.assertRaisesRegex(ValueError, "guarded operator window"):
                clock.legacy_guard_coverage(record, (99 * ns, 115 * ns))
            with self.assertRaisesRegex(ValueError, "wave UTC chronology"):
                ingestion.wave_boundary(evidence, boundary, bounds, record, 111 * ns, clock)

    def test_sequential_utc_read_retains_uncertainty_at_guard_edges(self):
        ns = 1_000_000_000
        true_offset = 100 * ns
        record = {"launch_monotonic_ns": ns, "owners_released_monotonic_ns": 21 * ns,
                  "first_health_monotonic_ns": 3 * ns, "native_start_unix_ns": 101 * ns + 150000,
                  "native_listener_ready_unix_ns": 103 * ns - 100000}
        legacy = ingestion.WorkerClock.from_worker(record, [])
        legacy.constrain(3 * ns, 11 * ns + 14500, 111 * ns)
        self.assertFalse(legacy.legacy_guard_coverage(record, (101 * ns - 5000, 122 * ns)))
        self.assertFalse(legacy.legacy_guard_coverage(record, (100 * ns, 121 * ns - 10000)))
        with self.assertRaisesRegex(ValueError, "chronology"):
            bad = ingestion.WorkerClock.from_worker({**record, "native_start_unix_ns": 92 * ns}, [])
            bad.constrain(3 * ns, 11 * ns + 14500, 111 * ns)
        # Fresh windows bracket UTC with monotonic reads on each side of the worker.
        stamps = [(ns - 5100, ns - 4900, 101 * ns - 5000), (22 * ns, 22 * ns + 600, 122 * ns)]
        clock = ingestion.WorkerClock.from_worker(record, stamps)
        clock.constrain(3 * ns, 11 * ns + 14500, 111 * ns)
        self.assertLessEqual(clock.minimum, true_offset)
        self.assertGreaterEqual(clock.maximum, true_offset)
        with self.assertRaisesRegex(ValueError, "same-boot guarded operator window"):
            ingestion.WorkerClock.from_worker(record, [stamps[0], (21 * ns - 10100, 21 * ns - 9900, 121 * ns - 10000)])

    def test_one_exclusive_worker_per_boot_across_acquisitions(self):
        ingestion.exclusive_lifetimes([("boot-a", 5, 10), ("boot-b", 5, 10), ("boot-a", 10, 13)])
        with self.assertRaisesRegex(ValueError, "exclusive GPU lifetimes overlap"):
            ingestion.exclusive_lifetimes([("boot-a", 101, 1001), ("boot-a", 100, 1000)])

    def test_owner_journal_binds_both_cards_to_the_worker_through_readiness(self):
        cards = [["0", "first"], ["1", "second"]]
        argv = ["/guard/work-A/serve", "--instance-id", "/guard/work-A/leg"]
        worker = {"pid": 52, "pgid": 52, "start_ticks": "77", "exe": argv[0], "argv": argv}
        startup = {"monotonic_ns": 10, "launcher_pid": 52, "listener_pid": None, "gpu_owners": []}
        ready = {**startup, "monotonic_ns": 15, "worker": worker, "listener_pid": 52,
                 "gpu_owners": [["first", 52], ["second", 52]]}
        end = {**ready, "monotonic_ns": 28}

        def replay(*rows):
            raw = b"\n".join(json.dumps(row).encode() for row in rows)
            return ingestion.check_owners(raw, argv, 52, "77", cards, 8, 20, 30)

        self.assertEqual(replay(startup, ready, end), 28)
        for rows in ((), (startup, end), (startup, ready),
                     (ready, {**end, "worker": {**worker, "start_ticks": "78"}}),
                     (ready, {**end, "gpu_owners": [["second", 52]]})):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                replay(*rows)

    def test_operator_exit_and_command_belong_to_the_guarded_work_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            job = {"label": "profile-b", "binary": "domains/driver.py", "arguments": ["--run", "@RUN@/profile-b"]}
            for uid in ("1" * 32, "2" * 32):
                remote = Path("/mnt/experiments") / ("w22-" + uid)
                leg = remote / "run" / job["label"]
                run = base / uid / "run"
                run.mkdir(parents=True)
                command = ["/mnt/cmpmodel/hy4-flash-data/.local/python/venv/bin/python", "-B",
                           str(remote / "payload/domains/driver.py"), "--run", str(leg), "--execute"]
                profile_b.write(run / "profile-b-operator-argv.json", command)
                evidence = ingestion.Evidence(baseline.Archive(base), None)
                with self.assertRaises(FileNotFoundError):
                    ingestion.operator_window(evidence, run.parent, remote, job, (0, 2000), True)
                profile_b.write(run / "profile-b-exit.json", {"finished_utc": "1970-01-01T00:00:00.000001Z",
                                                              "returncode": 0})
                self.assertEqual(ingestion.operator_window(evidence, run.parent, remote, job, (0, 2000), True),
                                 ((0, 1000), True))
                with self.assertRaisesRegex(ValueError, "guarded acquisition"):
                    ingestion.operator_window(evidence, run.parent, leg, job, (0, 2000), True)

    def test_missing_or_mismatched_reference_and_incomplete_waves_keep_metrics_null(self):
        row = {"semantic_constraints_passed": True, "independent_greedy": {
            "ids_equal": None, "utf8_equal": None, "finish_equal": None}}
        wave = {"idle_boundary_complete": True}
        cell = {"wave_metrics": [wave] * 6, "samples": [row]}
        self.assertFalse(ingestion.ready_cell(cell))
        row["independent_greedy"].update(ids_equal=True, utf8_equal=True, finish_equal=False)
        self.assertFalse(ingestion.ready_cell(cell))
        row["independent_greedy"]["finish_equal"] = True
        self.assertTrue(ingestion.ready_cell(cell))
        self.assertFalse(ingestion.ready_cell({**cell, "wave_metrics": [wave] * 5}))

    def test_complete_b_cell_keeps_unmeasured_metrics_and_other_policy_null(self):
        name = "c1-t06"
        sample = {"semantic_constraints_passed": True, "independent_greedy": None,
                  "first_content_seconds": 1.0, "http_wall_seconds": 2.0,
                  "post_first_output_tokens_per_s": None, "end_to_end_tok_s": 3.0}
        wave = {"aggregate_end_to_end_tok_s": 3.0, "idle_boundary_complete": True}
        observation = {"samples": [sample] * 6, "wave_metrics": [wave] * 6}
        report = {"original_matrix": baseline.matrix_rows(), "observations": {"capture": observation}}
        ingestion.install_metrics(report, "B", name, 0, ["capture"])
        result = report["original_matrix"]["B"][name]["metrics"]
        self.assertIsNone(result["5"])
        metrics = result["0"]["per_observation"]["capture"]
        self.assertEqual(metrics["first_content_seconds"]["count"], 6)
        self.assertIsNone(metrics["observed_effective_sampling"])
        self.assertIsNone(metrics["post_first_output_tokens_per_s"])

    def test_original_sampled_transition_has_six_deterministic_four_lane_waves(self):
        class Codec:
            def render(self, text):
                return text

            def encode(self, text):
                return list(text.encode())

        cell = profile_b.original_cells("B")["c1-to-c4-t06"]
        work = profile_b.exact_work(Codec(), "B", cell)
        self.assertIs(work["transition"], True)
        self.assertEqual(work["spec"]["max_tokens"], 192)
        self.assertEqual(len(work["waves"]), 6)
        for rep, (wave,) in enumerate(work["waves"]):
            self.assertEqual([call["lane"] for call in wave], list(range(4)))
            self.assertEqual([call["body"]["seed"] for call in wave], list(range(17 + 16*rep, 21 + 16*rep)))
            self.assertEqual([call["body"]["temperature"] for call in wave], [0.6] * 4)
            self.assertEqual([call["answer_kind"] for call in wave], list(bench.DOMAINS))

    def test_extended_selections_preserve_six_original_waves_and_unique_greedy_cases(self):
        from experiments.hy4.greedy_reference import Prepared

        class Codec:
            def render(self, text):
                return text

            def encode(self, text):
                return list(text.encode())

        codec = Codec()
        selected = dict(profile_b.selections(("greedy", "t09")))
        singleton = {(k, cells[0]) for k, cells in selected.values() if len(cells) == 1}
        self.assertEqual(len(selected), 28)
        self.assertEqual(len(singleton), 16)
        works = {}
        for k, name in sorted(singleton):
            cell = profile_b.original_cells("B", k)[name]
            work = works[name] = profile_b.exact_work(codec, "B", cell)
            self.assertEqual(len(work["waves"]), 6)
            self.assertEqual(work["transition"], name.startswith("c1-to-c4"))
            for rep, (calls,) in enumerate(work["waves"]):
                self.assertEqual(len(calls), cell.lanes)
                for lane, call in enumerate(calls):
                    body = call["body"]
                    self.assertEqual((call["answer_kind"], body["seed"], body["temperature"]),
                                     (bench.DOMAINS[lane % 4], 17 + rep * 16 + lane, bench.TEMPS[cell.sampling]))
                    self.assertEqual(bench.sha(bench.wire_bytes(body)), call["request_sha256"])
                    self.assertEqual(call["reserve_tokens"][str(k)], bench.verify_reserve(k, 192))
                    if cell.sampling == "greedy":
                        Prepared.parse(profile_b.cpu_prepared(codec, work["spec"], call)).reproduce(codec)
        self.assertEqual(len(profile_b.greedy_cases(works)), 174)


@unittest.skipUnless(ARCHIVE, "set HY4_PHASE3_TEST_ARCHIVE for retained controller receipts")
class RetainedReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(ARCHIVE).resolve()
        cls.grouped = cls.root / profile_b.GROUPED
        cls.domains = cls.grouped / "payload/domains"
        sys.path.append(str(cls.domains))
        cls.addClassCleanup(sys.path.remove, str(cls.domains))

    def test_historical_seed_replays_byte_for_byte_and_w20_is_not_a_frozen_matrix_measurement(self):
        result = baseline.assemble(baseline.Archive(self.root))
        encoded = profile_b.encode(result)
        self.assertEqual(bench.sha(encoded), "63d8b5399dcd5647e6a740c03eeed9dbf37188d7680ce5c52a7cbc21440945c3")
        self.assertEqual(result["counts"]["original_matrix_cells_with_frozen_metrics"], 0)
        self.assertIn("W20-routes-01-a-plain-q1-off/c1-short", result["observations"])
        self.assertEqual(result["processes"]["W20-routes-01-a-plain-q1-off"]["elf_sha256"], profile_b.ELF)
        self.assertEqual(result["observations"]["W20-routes-01-a-plain-q1-off/c1-short"]["samples"][0]["max_output_tokens"], 4)
        self.assertNotEqual(result["processes"]["W20-B"]["elf_sha256"], profile_b.ELF)

    def test_v4_capture_verifier_rejects_out_of_order_and_keeps_missing_references(self):
        from grouped_report import assess_runs

        fixtures = self.grouped / "loopback-proof"
        arms = [fixtures / f"grouped-k5-{tag}" for tag in ("a1", "b", "a2")]
        result = assess_runs(arms)
        self.assertTrue(result["profile_aba_complete"])
        self.assertEqual(result["missing_greedy_request_instances"], 57)
        self.assertFalse(result["passed"])
        qualification = [{"stage": {"id": arm["stage"], "profile": arm["profile"], "k": arm["k"], "mode": "off"},
                          "record": arm, "epoch": arm["process_epoch"], "hardware_id": "loopback"}
                         for arm in result["arms"]]
        ingestion.qualify_aba(qualification, 5)
        qualification[0]["record"]["owners_released_monotonic_ns"] = qualification[1]["record"]["launch_monotonic_ns"] + 1
        with self.assertRaisesRegex(ValueError, "overlap"):
            ingestion.qualify_aba(qualification, 5)
        with self.assertRaisesRegex((RuntimeError, ValueError), "order"):
            assess_runs([arms[1], arms[0], arms[2]])
        with self.assertRaises((OSError, ValueError)):
            ingestion.handback(ingestion.Evidence(baseline.Archive(self.root), None), arms[0],
                               self.domains.parent, profile_b.GROUPED_INVENTORY, {})

    def test_valid_auth_handback_checks_real_roster_and_rejects_wrong_inventory(self):
        root = self.root / "window/w22-qualification"
        run = root / "after-calibration/long-components/long-components-40todhdp"
        evidence = ingestion.Evidence(baseline.Archive(self.root), None)
        payload = root / "payload"
        jobs = evidence.load(payload / "jobs.json")
        pin = evidence.load(run / "locations.json")["manifest_sha256"]
        self.assertEqual(ingestion.handback(evidence, run, payload, pin, jobs)[0], "long-components")
        with self.assertRaisesRegex(ValueError, "physical window"):
            ingestion.handback(evidence, run, payload, profile_b.GROUPED_INVENTORY, jobs)

    @unittest.skipUnless(CPU_ATTEMPT, "set HY4_PHASE3_TEST_CPU_ATTEMPT to a snapshot of the real CPU receipt")
    def test_later_cpu_seal_replays_without_mutating_grouped_matrix(self):
        cpu = Path(CPU_ATTEMPT).resolve()
        evidence = ingestion.Evidence(baseline.Archive(self.root), cpu.parent)
        _, domains, matrix, _ = ingestion.plan(evidence, self.grouped, profile_b.GROUPED_INVENTORY,
                                               profile_b.GROUPED_MATRIX)
        works = ingestion.original_a_works(evidence, domains, matrix)
        old = ingestion.independent_replies(evidence, domains, matrix, works)
        new = ingestion.independent_replies(evidence, domains, matrix, works, cpu, bench.file_digest(cpu))
        self.assertEqual(len(old), 5)
        self.assertGreaterEqual(len(new), 6)
        self.assertEqual({key: new[key] for key in old}, old)
        self.assertEqual(bench.file_digest(domains / "matrix.json"), profile_b.GROUPED_MATRIX)

    @unittest.skipUnless(CPU_ATTEMPT, "set HY4_PHASE3_TEST_CPU_ATTEMPT to a snapshot of the real CPU receipt")
    def test_authentic_cpu_schedule_replay_rejects_a_changed_query(self):
        from copy import deepcopy

        evidence = ingestion.Evidence(baseline.Archive(self.root), Path(CPU_ATTEMPT).resolve().parent)
        receipt = evidence.load(Path(CPU_ATTEMPT).resolve())
        ingestion.oracle_identity(receipt)
        for row in receipt["cases"]:
            if row["status"] != "verified":
                continue
            root = self.root / ingestion.CPU_ROOT
            seal = evidence.load(root / "full-greedy-reference.cases" / f"{row['reference_key']}.json",
                                 row["case_receipt"]["sha256"])
            case = seal["case"]
            prepared = evidence.load(root / "frozen/prepared" / f"{case['cell'].split('-')[1]}-{case['rep']}.json",
                                     case["prepared"]["sha256"])
            ingestion.verify_cpu_steps(case, prepared["prompt_ids"], case["generated_ids"])
            damaged = deepcopy(case)
            damaged["calls"][0]["query_ids"][0] ^= 1
            with self.assertRaisesRegex(ValueError, "steps differ"):
                ingestion.verify_cpu_steps(damaged, prepared["prompt_ids"], case["generated_ids"])

    @unittest.skipUnless(BUNDLE, "set HY4_PHASE3_TEST_B_BUNDLE to the staged Profile B payload")
    def test_exact_b_transition_on_loopback_and_early_follower_rejection(self):
        from operations import capture_wave

        bundle = Path(BUNDLE).resolve()
        codec = bench.Codec(self.root / "hy4-serve-language")
        work = bench.read_json(bundle / "payload/domains/bodies/c1-to-c4-t06.json")
        (calls,) = work["waves"][0]
        process = {"frozen": {"k": 0, "round_trace": False},
                   "instance": {"instance_id": "loopback-hy4", "process_epoch": "fixture"}}
        prefix = bench.sha(b"loopback-hy4")[:24]
        by_wire = {bench.wire_bytes(call["body"]): call for call in calls}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                call = by_wire[raw]
                if self.path == "/tokenize":
                    content = call["body"]["messages"][0]["content"]
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps({"tokens": codec.encode(codec.render(content))}).encode())
                    return
                kind, expected = call["answer_kind"], call["expected_answer"]
                answer = {
                    "json": lambda: json.dumps(expected, separators=(",", ":")),
                    "math": lambda: ", ".join(map(str, expected)),
                    "code": lambda: "def lookup():\n    return " + str({int(k): v for k, v in expected.items()}),
                    "prose": lambda: (
                        f"At first light the harbor smelled of rain. Mara found a gull asleep on buoy {expected[2]} "
                        "and waited for it to stir. When the tide tugged the old chain, the bird rose silently "
                        "into the thick morning fog, and behind her the lamp went out."),
                }[kind]()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                common = {"id": f"chatcmpl-{prefix}-{call['lane']}", "model": bench.SERVED_ID}

                def event(data):
                    self.wfile.write(("data: " + json.dumps({**common, **data}) + "\n\n").encode())
                    self.wfile.flush()

                ids = codec.encode(answer) + [ingestion.public.route_matrix.EOS]
                first = codec.bpe.decode(ids[:1])
                event({"choices": [{"index": 0, "delta": {"content": first}}]})
                time.sleep(.15)
                event({"choices": [{"index": 0, "delta": {"content": answer[len(first):]},
                                    "finish_reason": "stop", "token_ids": ids}]})
                event({"choices": [], "usage": {"prompt_tokens": call["input_tokens"], "completion_tokens": len(ids),
                       "total_tokens": call["input_tokens"] + len(ids), "prompt_tokens_details": {"cached_tokens": 0}}})
                self.wfile.write(b"data: [DONE]\n\n")

        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            directory = Path(tmp)
            packet = directory / "packet.json"
            profile_b.write(packet, {"calls": calls, "workload": "c1-to-c4-t06", "trace": None,
                                     "timeout": work["request_timeout"], "process": process, "transition": True})
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                start = time.monotonic()
                capture_wave(f"http://127.0.0.1:{server.server_port}", packet, directory)
            finally:
                server.shutdown()
                thread.join()
            evidence = ingestion.Evidence(baseline.Archive(directory), None)
            replay = lambda: ingestion.replay_wave(evidence, directory, "c1-to-c4-t06", calls, work, process,
                                                   start, time.monotonic(), routes=False, codec=codec)
            rows, wave = replay()
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(row["semantic_constraints_passed"] and row["native_trace"] is None for row in rows))
            self.assertGreater(wave["common_client_overlap_seconds"], 0)
            path = directory / "wave.json"
            saved = bench.read_json(path)
            first, follower = saved["samples"][:2]
            delta = follower["send_monotonic_s"] - first["first_content_at"] + .001
            for key in ("send_monotonic_s", "first_content_at", "done_monotonic_s"):
                follower[key] -= delta
            follower["http_wall_s"] = follower["done_monotonic_s"] - follower["send_monotonic_s"]
            follower["http_ttft_content_s"] = follower["first_content_at"] - follower["send_monotonic_s"]
            follower["http_stream_decode_estimate_tok_s"] = (follower["completion_tokens"] - 1) / (
                follower["done_monotonic_s"] - follower["first_content_at"])
            times = [row["send_monotonic_s"] for row in saved["samples"]]
            saved["client_start_spread_s"] = max(times) - min(times)
            saved["wall_s"] = max(row["done_monotonic_s"] for row in saved["samples"]) - min(times)
            saved["aggregate_completion_tok_s"] = sum(row["completion_tokens"] for row in saved["samples"]) / saved["wall_s"]
            path.write_bytes(profile_b.encode(saved))
            evidence = ingestion.Evidence(baseline.Archive(directory), None)
            with self.assertRaisesRegex(ValueError, "before leader"):
                replay()
