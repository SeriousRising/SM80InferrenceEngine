"""CPU fixtures for the Hy4 workload, wire protocol and evidence gates."""

import contextlib
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_hy4 as b


class FixtureCodec:
    """Injectable test tokenizer. The CLI cannot select it."""
    def __init__(self, _directory=None):
        pass

    def render(self, text):
        return "User\n" + text + "\nAssistant"

    def encode(self, text):
        return [int(b.sha(s.encode())[:4], 16) for s in re.findall(r"\w+|[^\w\s]", text)]

    def filler(self, n):
        return " x" * n

    def token_position(self, rendered, char_offset):
        return next(i for i, m in enumerate(re.finditer(r"\w+|[^\w\s]", rendered))
                    if m.start() <= char_offset < m.end())


def event(value):
    return ("data: " + (value if isinstance(value, str) else json.dumps(value)) + "\n\n").encode()


def frames(rid, model, text, input_n, ids, fault=None):
    common = {"id": rid, "model": model, "object": "chat.completion.chunk"}
    choice = {"index": 0, "delta": {"content": text}, "finish_reason": None}
    if fault != "missing_ids":
        choice["token_ids"] = ids if fault != "partial_ids" else ids[:-1]
    finish = {**common, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    if fault == "finish_ids":
        finish["choices"][0]["token_ids"] = choice.pop("token_ids")
    counts = {"prompt_tokens": input_n, "completion_tokens": len(ids), "total_tokens": input_n+len(ids),
              "prompt_tokens_details": {"cached_tokens": 4 if fault == "cold_hit" else 0}}
    if fault == "missing_cache":
        del counts["prompt_tokens_details"]
    if fault == "wrong_prompt":
        counts["prompt_tokens"] += 1
        counts["total_tokens"] += 1
    if fault == "missing_usage":
        counts = None
    chunks = [{**common, "choices": [choice]}, finish, {**common, "choices": [], "usage": counts}, "[DONE]"]
    if fault == "partial":
        chunks.pop()
    if fault == "wrong_model":
        chunks[1] = {**finish, "model": "Qwen"}
    if fault == "changed_id":
        chunks[1] = {**finish, "id": "unexpected"}
    if fault == "after_finish":
        chunks.insert(2, chunks[0])
    return b"".join(event(v) for v in chunks)


class LocalService:
    def __init__(self):
        self.posts = []
        self.generated = {}
        self.fault = None
        self.barrier = None
        self.codec = FixtureCodec()
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != "/v1/models":
                    self.send_error(404)
                    return
                entry = {"id": b.SERVED_ID, "owned_by": "fixture-provider", "instance_id": "fixture-instance",
                         "hy4_benchmark": fixture.frozen}
                if fixture.fault == "wrong_listing":
                    entry["id"] = "Qwen"
                elif fixture.fault == "wrong_provider":
                    entry["owned_by"] = "another provider"
                elif fixture.fault == "wrong_live_k":
                    entry["hy4_benchmark"] = {**fixture.frozen, "k": 0}
                elif fixture.fault == "unattested":
                    del entry["hy4_benchmark"]
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"data": [entry]}).encode())

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    self.send_error(404)
                    return
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                rid = self.headers["X-Request-Id"]
                fixture.posts.append((rid, body))
                text = body["messages"][0]["content"]
                if match := re.search(r"triangular numbers T\((\d+)\)", text):
                    n = int(match[1])
                    answer = ", ".join(str((n+i)*(n+i+1)//2) for i in range(14))
                elif match := re.search(r"ascending order from (\d+)", text):
                    answer = json.dumps(b.corpus("json", int(match[1]))[1])
                elif match := re.search(r"mapping each integer (\d+)", text):
                    answer = "def lookup():\n    return " + repr(b.corpus("code", int(match[1]))[1])
                elif match := re.search(r"Mention buoy (\d+)", text):
                    answer = (f"At first light the harbor keeper passed buoy {match[1]} on her way across the water. "
                              "A gull watched the oars from a silent boat. She found the old chart in a chest "
                              "near the lighthouse door and unfolded the salt stained paper just before the lamp went out.")
                elif match := re.search(r"The recovery code is (HY-\w+)\.", text):
                    answer = "wrong code" if fixture.fault == "wrong_needle" else match[1]
                else:
                    answer = "ELM" if "Say ELM." in text else "OAK"
                ids = fixture.codec.encode(answer)
                if fixture.fault == "missing_ids":
                    # Mimic a different valid tokenization of the same first visible text.
                    ids[0] = (ids[0]+1) % b.VOCAB
                fixture.generated["response-"+rid] = ids
                payload = frames("response-" + rid, b.SERVED_ID, answer,
                                 len(fixture.codec.encode(fixture.codec.render(text))), ids, fixture.fault)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if fixture.barrier:
                    first, rest = payload.split(b"\n\n", 1)
                    self.wfile.write(first + b"\n\n")
                    self.wfile.flush()
                    fixture.barrier.wait(timeout=10)
                    self.wfile.write(rest)
                else:
                    self.wfile.write(payload)

            def log_message(self, *_args):
                pass

        class Server(ThreadingHTTPServer):
            request_queue_size = 32

        self.httpd = Server(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": .01})
        self.base_url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        self.frozen = {"name": "Hy4 fixture", "base_url": self.base_url, "model": b.SERVED_ID,
                       "provider": "fixture-provider", "checkpoint": [b.MODEL, b.REVISION],
                       "tokenizer": [b.TOKENIZER, b.TOKENIZER_REV], "argv_sha256": "a"*64, "binary_sha256": "b"*64,
                       "hardware_id": "c"*64, "manifests": {"rank0": "0"*64, "rank1": "1"*64, "dfly2": "d"*64},
                       "k": 5, "max_context": 262144, "max_batch": 3, "slots": 5}
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join()


def trace_row(s, run, ids=None):
    ids = ids if ids is not None else s["output_ids"]
    rounds = []
    for at in range(1, len(ids), 3):
        emitted = ids[at:at+3]
        accepted = len(emitted)-1
        proposed = emitted[:accepted] + [500]*(5-accepted)
        rounds.append({"index": len(rounds), "proposed_ids": proposed, "emitted_ids": emitted,
                       "verify_rows": 6, "accepted": accepted, "elapsed_ms": 2.5,
                       "expert_ids_by_layer": [list(range(16 + layer % 4)) for layer in range(41)]})
    return {"schema": "hy4-rounds-v1", "instance_id": run["instance_id"], "response_id": s["response_id"],
            "prompt_ids_sha256": s["prompt_ids_sha256"], "output_ids": ids, "prefill_output_ids": ids[:1],
            "k": 5, "expert_scope": "request", "rounds": rounds}


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.server = LocalService()
        self.addCleanup(self.server.close)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.frozen = self.directory / "service.json"
        b.write_json(self.frozen, self.server.frozen)

    def collect(self, cell="decode-math-greedy", leg="control-before", tag="raw", profile="A", **kwargs):
        output = self.directory / (tag+".json")
        with mock.patch.object(b, "Codec", FixtureCodec):
            with contextlib.redirect_stderr(io.StringIO()):
                rc = b.main(["--execute", "--service", str(self.frozen), "--tokenizer-dir", "fixture",
                             "--k", str(kwargs.get("k", 5)), "--profile", profile, "--cells", cell,
                             "--leg", leg, "--output", str(output)])
        return rc, b.read_json(output) if output.exists() else None

    def analyze(self, raw, *, ids_from_fixture=False):
        trace = self.directory / "trace.jsonl"
        oracle = {"schema": "hy4-greedy-reference-v1", "checkpoint": [b.MODEL, b.REVISION],
                  "tokenizer": [b.TOKENIZER, b.TOKENIZER_REV], "target_head": "native-bf16",
                  "source": "independent fixture", "cases": {}}
        with trace.open("w") as f:
            for s in b.sample_iter(raw):
                ids = self.server.generated[s["response_id"]] if ids_from_fixture else s["output_ids"]
                f.write(json.dumps(trace_row(s, raw, ids)) + "\n")
                oracle["cases"][s["reference_key"]] = ids
        ref = self.directory / "oracle.json"
        b.write_json(ref, oracle)
        b.enrich(raw, trace, ref)
        return b.summarize_run(raw)

    def test_dry_run_has_all_domains_and_widths_without_network_or_tokenizer(self):
        plan = self.directory / "plan.json"
        with mock.patch.object(b, "opener", side_effect=AssertionError), mock.patch.object(b, "Codec", side_effect=AssertionError):
            self.assertEqual(b.main(["--output", str(plan)]), 0)
        result = b.read_json(plan)
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["k"], [0, 5])
        specs = result["cells"]
        self.assertEqual({(c["domain"], c["sampling"]) for c in specs["A"] if c["kind"] == "decode"},
                         {(d, m) for d in b.DOMAINS for m in b.TEMPS})
        self.assertEqual({c["lanes"] for c in specs["B"] if c["kind"] in ("concurrent", "transition")}, {1, 4, 8, 16})
        self.assertEqual({(c["depth"], c["fraction"]) for c in specs["1M"] if c["kind"] == "needle"},
                         {(n, p) for n in (524288, 1048576) for p in (.5, .99)})
        self.assertEqual(result["repetitions"], 6)

    def test_production_ports_wrong_model_provider_pins_and_k_never_receive_prompts(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertNotEqual(b.main(["--execute"]), 0)
        for url in ("http://127.0.0.1:18420/v1", "http://127.0.0.1:18421/v1", "http://example.org/v1"):
            with self.assertRaises(ValueError):
                b.service_url(url)
        for f in ("wrong_listing", "wrong_provider", "wrong_live_k", "unattested"):
            with self.subTest(f=f):
                self.server.fault = f
                self.assertNotEqual(self.collect()[0], 0)
        self.server.fault = None
        self.assertNotEqual(self.collect(k=0)[0], 0)
        fake = copy.deepcopy(self.server.frozen)
        fake["manifests"]["rank1"] = "2"*64
        b.write_json(self.frozen, fake)
        self.assertNotEqual(self.collect()[0], 0)
        self.assertEqual(self.server.posts, [])

    def test_partial_stream_wrong_chunk_model_and_inconsistent_usage_do_not_qualify(self):
        for fault in ("partial", "changed_id", "after_finish", "missing_usage", "partial_ids", "wrong_model", "wrong_prompt",
                      "cold_hit", "missing_cache"):
            with self.subTest(fault=fault):
                self.server.fault = fault
                rc, raw = self.collect(tag=fault)
                self.assertNotEqual(rc, 0)
                self.assertFalse(raw["measurement_qualified"])
                self.assertFalse(raw["ceiling_95_qualified"])
                self.assertIsNone(raw["summary"]["decode-math-greedy"]["aggregate_end_to_end_tok_s"])

    def test_needle_is_scored_as_the_entire_answer(self):
        self.server.fault = "wrong_needle"
        rc, raw = self.collect(cell="needle-14000-50")
        self.assertNotEqual(rc, 0)
        s = next(b.sample_iter(raw))
        self.assertGreater(s["needle_token_index"], 6950)
        self.assertEqual(s["input_tokens"], 14000)
        self.assertIn("answer failed the workload check", s["errors"])
        self.assertFalse(raw["measurement_qualified"])
        self.assertFalse(b.answer_ok("exact", "HY-123", "I saw HY-123 in the log"))

    def test_prepare_cli_reproduces_the_stream_and_reserves_verify_positions(self):
        rc, raw = self.collect()
        self.assertEqual(rc, 0)
        sample = raw["cells"][0]["waves"][3]["samples"][0]
        dest = self.directory/"prompt.json"
        with mock.patch.object(b, "Codec", FixtureCodec), mock.patch.object(b, "opener", side_effect=AssertionError):
            self.assertEqual(b.main(["--prepare", "decode-math-greedy", "--profile", "A", "--k", "5",
                                     "--rep", "3", "--tokenizer-dir", "fixture", "--output", str(dest)]), 0)
        prompt = b.read_json(dest)
        self.assertEqual(prompt["prompt_ids_sha256"], sample["prompt_ids_sha256"])
        self.assertEqual(prompt["parameters"], sample["parameters"])
        self.assertEqual(prompt["reference_key"], sample["reference_key"])
        self.assertEqual(prompt["verify_reserve_tokens"], 4)
        for k, cap in [(0, 64), (5, 60)]:
            c, = b.choose_cells("1M", "warm-1048576", k)
            self.assertEqual(c.max_tokens, cap)
            small = b.replace(c, depth=1024)
            p = b.prepare(FixtureCodec(), small, 1024, 0, 0, 17, k)
            self.assertEqual(len(p.ids) + cap + b.verify_reserve(k, cap), 1024)
            self.assertEqual(len(p.ids) - p.expected_cached, 64)

    def test_plain_text_never_supplies_generated_ids_and_missing_rounds_block_qualification(self):
        self.server.fault = "missing_ids"
        rc, raw = self.collect()
        self.assertEqual(rc, 0)
        self.assertFalse(raw["measurement_qualified"])
        self.assertFalse(raw["ceiling_95_qualified"])
        sample = next(b.sample_iter(raw))
        self.assertIsNone(sample["output_ids_sha256"])
        self.assertEqual(sample["output_text_sha256"], b.sha(sample["content"].encode()))
        checked = self.analyze(raw, ids_from_fixture=True)
        self.assertTrue(checked["measurement_qualified"])
        self.assertFalse(checked["ceiling_95_qualified"])
        self.assertNotEqual(sample["output_ids_sha256"], sample["output_text_sha256"])
        self.assertEqual(sample["output_ids_sha256"], b.ids_digest(sample["output_ids"]))
        summary = checked["summary"]["decode-math-greedy"]
        self.assertEqual(summary["aggregate_end_to_end_tok_s"]["n"], 6)
        self.assertEqual(summary["per_user"][0]["mean_round_ms"]["median"], 2.5)
        self.assertTrue(all(s["greedy_id_parity"] for s in b.sample_iter(checked)))

    def test_rounds_need_all_actual_layers_ids_and_committed_tokens(self):
        raw = self.collect()[1]
        s = next(b.sample_iter(raw))
        row = trace_row(s, raw)
        _, good = b.decode_trace(row, s, raw)
        self.assertEqual(good["rounds"][0]["E_eff"], sum(16+i%4 for i in range(41))/41)
        self.assertEqual(good["rounds"][0]["accepted"], 2)
        self.assertEqual(good["rounds"][0]["emitted"], 3)
        for mutate in (lambda r: r.update(instance_id="stale"), lambda r: r.update(prompt_ids_sha256="abc"),
                       lambda r: r.update(k=0), lambda r: r["rounds"].pop(),
                       lambda r: r["rounds"][0].update(accepted=4),
                       lambda r: r["rounds"][0]["proposed_ids"].__setitem__(0, 777),
                       lambda r: r["rounds"][0]["expert_ids_by_layer"].pop(),
                       lambda r: r["rounds"][0]["expert_ids_by_layer"][0].append(2),
                       lambda r: r["rounds"][0].update(elapsed_ms=float("inf")),
                       lambda r: r.update(expert_scope="whole_process")):
            bad = copy.deepcopy(row)
            mutate(bad)
            with self.assertRaises(ValueError):
                b.decode_trace(bad, s, raw)

    def test_minimum_is_six_independent_waves_and_per_user_observations(self):
        run = self.analyze(self.collect()[1])
        cell = run["cells"][0]
        cell["waves"].pop()
        self.assertFalse(b.summarize_run(run)["measurement_qualified"])
        self.assertIsNone(run["summary"][cell["spec"]["name"]]["per_user"][0]["end_to_end_tok_s"])
        clone = copy.deepcopy(cell["waves"][-1])
        clone["repetition"] = 5
        cell["waves"].append(clone)
        self.assertFalse(b.summarize_run(run)["measurement_qualified"])
        self.assertIn("duplicate client_id", run["run_errors"])
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(b.main(["--repetitions", "5"]), 1)

    def test_greedy_divergence_and_prefix_cache_misses(self):
        run = self.analyze(self.collect()[1])
        sample = next(b.sample_iter(run))
        ref = self.directory / "oracle.json"
        oracle = b.read_json(ref)
        oracle["cases"][sample["reference_key"]][0] += 1
        b.write_json(ref, oracle)
        b.enrich(run, None, ref)
        self.assertFalse(b.summarize_run(run)["measurement_qualified"])
        rc, raw = self.collect(cell="warm-14000", tag="warm")
        self.assertEqual(rc, 1)
        w = raw["cells"][0]["waves"][0]
        self.assertEqual(len(w["primes"]), 1)
        self.assertEqual(w["primes"][0]["errors"], [])
        self.assertEqual(w["samples"][0]["cached_tokens"], 0)
        self.assertEqual(w["samples"][0]["input_tokens"]-w["samples"][0]["expected_cached_tokens"], 64)
        self.assertFalse(raw["measurement_qualified"])

    def test_flanks_require_three_distinct_runs_and_identical_workloads(self):
        runs = [self.analyze(self.collect(leg=leg, tag=leg)[1]) for leg in b.LEGS]
        self.assertTrue(b.compare(runs)["comparable"])
        bad = copy.deepcopy(runs)
        bad[2]["service"]["argv_sha256"] = "e"*64
        with self.assertRaisesRegex(ValueError, "control service"):
            b.compare(bad)
        bad = copy.deepcopy(runs)
        bad[2]["trace_conditions"]["arithmetic"] = "ordered-fidelity"
        with self.assertRaisesRegex(ValueError, "control trace conditions"):
            b.compare(bad)
        bad = copy.deepcopy(runs)
        next(b.sample_iter(bad[1]))["request_sha256"] = "e"*64
        with self.assertRaisesRegex(ValueError, "request content"):
            b.compare(bad)
        bad = copy.deepcopy(runs)
        bad[2]["run_id"] = bad[0]["run_id"]
        with self.assertRaisesRegex(ValueError, "reused measurement"):
            b.compare(bad)

    def test_metadata_ingests_only_the_bound_measured_value(self):
        run = self.analyze(self.collect()[1])
        proof = self.directory / "memory.json"
        b.write_json(proof, {"peak": [1000, 2000]})
        entry = {"file": proof.name, "pointer": "/peak", "sha256": b.sha(proof.read_bytes()),
                 "unit": "bytes/rank", "method": "fixture samples for both ranks"}
        meta = self.directory / "metadata.json"
        body = {"schema": "hy4-measurements-v1", "service_sha256": b.digest(run["service"]),
                "run_id": run["run_id"], "measurements": {"post_long_peak_vram_bytes": entry}}
        b.write_json(meta, body)
        b.read_metadata(run, meta)
        self.assertEqual(run["measurements"]["post_long_peak_vram_bytes"]["value"], [1000, 2000])
        b.write_json(proof, {"peak": [2000, 1000]})
        with self.assertRaisesRegex(ValueError, "digest"):
            b.read_metadata(run, meta)
        body["run_id"] = "other run"
        b.write_json(meta, body)
        with self.assertRaisesRegex(ValueError, "another run"):
            b.read_metadata(run, meta)

    def test_target_only_width_is_observed_and_sent_as_a_service_setting(self):
        self.server.frozen["k"] = 0
        self.server.fault = "finish_ids"
        del self.server.frozen["manifests"]["dfly2"]
        b.write_json(self.frozen, self.server.frozen)
        rc, run = self.collect(k=0)
        self.assertEqual(rc, 0)
        self.assertTrue(all("k" not in body and "dfly_k" not in body for _, body in self.server.posts))
        s = next(b.sample_iter(run))
        self.assertEqual(s["output_ids"], self.server.generated[s["response_id"]])
        self.assertEqual(s["output_ids_sha16"], b.ids_digest(s["output_ids"])[:16])
        row = trace_row(s, run)
        row["k"] = 0
        row["rounds"] = [
            {"index": i, "proposed_ids": [], "emitted_ids": [value], "accepted": 0, "verify_rows": 1,
             "elapsed_ms": 3, "expert_ids_by_layer": [list(range(16)) for _ in range(41)]}
            for i, value in enumerate(row["output_ids"][1:])]
        _, trace = b.decode_trace(row, s, run)
        self.assertEqual(trace["mean_accepted_proposals"], 0)
        self.assertEqual(trace["mean_emitted_per_round"], 1)
        self.assertEqual(trace["mean_E_eff"], 16)
        self.assertEqual(trace["round_count"], len(row["output_ids"])-1)

    def test_live_transition_and_six_concurrent_waves_have_separate_per_user_rates(self):
        self.server.frozen.update(max_context=16384, slots=16, max_batch=16)
        b.write_json(self.frozen, self.server.frozen)
        for lanes, cell in [(4, "c1-to-c4-t09"), (8, "c8-t06"), (16, "c16-greedy")]:
            with self.subTest(cell=cell):
                self.server.barrier = threading.Barrier(lanes)
                rc, run = self.collect(cell=cell, tag=cell, profile="B")
                self.assertEqual(rc, 0)
                summary = run["summary"][cell]
                self.assertEqual(summary["completed_streams"], 6*lanes)
                self.assertEqual(summary["aggregate_end_to_end_tok_s"]["n"], 6)
                self.assertEqual([u["end_to_end_tok_s"]["n"] for u in summary["per_user"]], [6]*lanes)
                for w in run["cells"][0]["waves"]:
                    last_start = max(s["start_offset_seconds"] for s in w["samples"])
                    self.assertLess(last_start, min(s["end_offset_seconds"] for s in w["samples"]))
                    self.assertEqual(w["aggregate_end_to_end_tok_s"], sum(s["completion_tokens"] for s in w["samples"])/w["wall_seconds"])
                    if lanes == 4:
                        first = w["samples"][0]
                        self.assertTrue(all(s["start_offset_seconds"] >= first["start_offset_seconds"] + first["first_content_seconds"]
                                            for s in w["samples"][1:]))

    def test_analysis_cli_writes_unqualified_report_without_instrumentation(self):
        self.collect()
        checked = self.directory / "checked.json"
        rc = b.main(["--analyze", str(self.directory/"raw.json"), "--output", str(checked)])
        self.assertEqual(rc, 1)
        result = b.read_json(checked)
        self.assertFalse(result["measurement_qualified"])
        self.assertEqual(result["ceiling_percent"], {})

    def test_pid_freeze_binds_listener_packages_k_kernels_and_runtime_epoch(self):
        procfs = self.directory / "proc"
        pid = procfs / "23"
        for d in ("net", "fd", "cwd", "ns"):
            (pid / d).mkdir(parents=True)
        (procfs/"self/ns").mkdir(parents=True)
        (procfs/"self/ns/net").write_bytes(b"namespace")
        (pid/"ns/net").hardlink_to(procfs/"self/ns/net")
        boot = procfs / "sys/kernel/random/boot_id"
        boot.parent.mkdir(parents=True)
        boot.write_text("boot\n")
        (pid/"stat").write_text("23 (server) " + " ".join(["S"] + ["0"]*18 + ["77"]))
        (pid/"net/tcp").write_text("header\n0: 0100007F:47FF 0 0A 0 0 0 0 0 4171\n")
        (pid/"fd/5").symlink_to("socket:[4171]")
        (pid/"exe").write_bytes(b"fixture binary")
        args = ["sm80-serve", "hy4", "--profile", "B", "--dfly-k", "5", "--execute", "--packs", "packs",
                "--tokenizer-dir", "tokenizer", "--checkpoint-dir", "checkpoint", "--dfly2-cubin", "draft.cubin",
                "--instance-id", "before", "--round-trace", "before.jsonl", "--trace-experts"]
        cwd = pid/"cwd"
        (cwd/"draft.cubin").write_bytes(b"draft")
        for pack in ("fp8", "engram_ihc", "mla", "moe"):
            d = cwd/"packs"/pack
            d.mkdir(parents=True)
            (d/"manifest.json").write_bytes(b"{}")
            (d/"kernel.cubin").write_bytes(pack.encode())
        for part in ("rank0", "rank1", "dfly2"):
            header = f"sm80-exec/v2\nmodel {b.MODEL}@{b.REVISION}\nshape hy4_flash {part} 0-4 native\nend\n".encode()
            (cwd/part).write_bytes(header)
            args.extend([f"--{part}-package", part, f"--{part}-manifest-sha256", b.sha(header)])
        url = "http://127.0.0.1:18431/v1"

        def snapshot(*extra_flags):
            (pid/"cmdline").write_bytes(("\0".join([*args, *extra_flags])+"\0").encode())
            with mock.patch.object(b, "verify_files"):
                return b.process_info(23, url, procfs)

        frozen, instance = snapshot()
        b.validate_service(frozen, 5)
        self.assertEqual((frozen["max_context"], frozen["slots"], frozen["max_batch"]), b.PROFILES["B"])
        self.assertIs(frozen["fidelity"], False)
        self.assertIs(frozen["tiled_prefill"], False)
        fidelity_launch, fidelity_instance = snapshot("--hy4-fidelity")
        tiled_launch, _ = snapshot("--hy4-tiled-prefill")
        for actual, fidelity, tiled in [(fidelity_launch, True, False), (tiled_launch, False, True)]:
            self.assertIs(actual["fidelity"], fidelity)
            self.assertIs(actual["tiled_prefill"], tiled)
            self.assertNotEqual(actual["argv_sha256"], frozen["argv_sha256"])
        with self.assertRaisesRegex(ValueError, "incompatible"):
            b.validate_service({**fidelity_launch, "tiled_prefill": True}, 5)
        legacy = fidelity_launch.copy()
        del legacy["fidelity"]
        listing = {"data": [{"id": b.SERVED_ID, "owned_by": "sm80-native",
                             "instance_id": fidelity_instance["instance_id"]}]}
        with (mock.patch.object(b, "process_info", return_value=(fidelity_launch, fidelity_instance)),
              mock.patch.object(b, "opener") as op):
            op.return_value.open.return_value = contextlib.nullcontext(io.BytesIO(json.dumps(listing).encode()))
            self.assertEqual(b.attest(legacy, 23, 1), (fidelity_launch, fidelity_instance))
            for mismatched in ({**legacy, "fidelity": False}, {**legacy, "argv_sha256": frozen["argv_sha256"]}):
                with self.assertRaisesRegex(ValueError, "differs from frozen service"):
                    b.attest(mismatched, 23, 1)
        self.assertEqual(instance["instance_id"], "before")
        self.assertEqual(instance["process_epoch"], "boot/23/77")
        args[args.index("before")] = "after"
        args[args.index("before.jsonl")] = "after.jsonl"
        after, new_instance = snapshot()
        self.assertEqual(frozen, after)
        self.assertNotEqual(new_instance, instance)
        (cwd/"packs/moe/kernel.cubin").write_bytes(b"changed")
        self.assertNotEqual(snapshot()[0], frozen)
        args[args.index("5")] = "0"
        with self.assertRaisesRegex(ValueError, "disagrees"):
            snapshot()
        (pid/"fd/5").unlink()
        with self.assertRaisesRegex(ValueError, "listener"):
            snapshot()

    def test_trace_mode_flags_must_agree_with_the_frozen_launch(self):
        self.server.frozen.update(fidelity=True, tiled_prefill=False)
        b.write_json(self.frozen, self.server.frozen)
        raw = self.collect()[1]
        rows = [trace_row(s, raw) for s in b.sample_iter(raw)]
        path = self.directory/"modes.jsonl"

        def write_modes(**flags):
            path.write_text("".join(json.dumps({**row, **flags})+"\n" for row in rows))

        write_modes(arithmetic="ordered-fidelity", tiled_prefill=False)
        b.enrich(raw, path, None)
        self.assertEqual(raw["trace_conditions"], {"arithmetic": "ordered-fidelity", "tiled_prefill": False})
        for field, val in (("arithmetic", "native"), ("tiled_prefill", True), ("tiled_prefill", 0)):
            write_modes(**{field: val})
            with self.assertRaisesRegex(ValueError, f"trace {field} differs"):
                b.enrich(raw, path, None)
        write_modes(arithmetic="unknown")
        with self.assertRaisesRegex(ValueError, "unknown trace arithmetic"):
            b.enrich(raw, path, None)
        # Older traces can still provide IDs and rounds. They never attest a mode.
        write_modes()
        b.enrich(raw, path, None)
        self.assertEqual(raw["trace_conditions"], {})

    def test_capped_verify_can_accept_its_last_prediction_without_a_bonus_row(self):
        raw = self.collect()[1]
        s = next(b.sample_iter(raw))
        row = trace_row(s, raw)
        last = row["rounds"][-1]
        last.update(proposed_ids=last["emitted_ids"]+[501]*(5-len(last["emitted_ids"])),
                    accepted=len(last["emitted_ids"]), verify_rows=len(last["emitted_ids"]),
                    expert_ids_by_layer=[list(range(16)) for _ in range(41)])
        _, result = b.decode_trace(row, s, raw)
        self.assertEqual(result["rounds"][-1]["accepted"], len(last["emitted_ids"]))
        last["verify_rows"] -= 1
        with self.assertRaisesRegex(ValueError, "verify width"):
            b.decode_trace(row, s, raw)

    def test_partial_telemetry_keeps_observed_acceptance_and_revokes_old_qualification(self):
        run = self.analyze(self.collect()[1])
        self.assertTrue(run["measurement_qualified"])
        path = self.directory/"trace.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            for r in row["rounds"]:
                del r["expert_ids_by_layer"]
                del r["elapsed_ms"]
        path.write_text("".join(json.dumps(row)+"\n" for row in rows))
        b.enrich(run, path, None)
        b.summarize_run(run)
        self.assertFalse(run["measurement_qualified"])
        metrics = run["summary"]["decode-math-greedy"]["per_user"][0]
        self.assertIsNone(metrics["mean_E_eff"])
        self.assertIsNone(metrics["traced_decode_tok_s"])
        self.assertIsNotNone(metrics["mean_accepted_proposals"])
        path.write_text("")
        b.enrich(run, path, None)
        self.assertIsNone(b.summarize_run(run)["summary"]["decode-math-greedy"]["per_user"][0]["mean_accepted_proposals"])

    def test_group_elapsed_is_counted_once_and_separate_moe_calls_are_never_unioned(self):
        self.server.frozen.update(max_context=16384, slots=16, max_batch=16)
        b.write_json(self.frozen, self.server.frozen)
        self.server.barrier = threading.Barrier(4)
        run = self.collect(cell="c1-to-c4-t06", profile="B")[1]
        trace = self.directory/"group-trace.jsonl"
        for layout in ("separate", "fused"):
            with trace.open("w") as f:
                for w in run["cells"][0]["waves"]:
                    members = [s["response_id"] for s in w["samples"][:2]]
                    for lane,s in enumerate(w["samples"]):
                        row = trace_row(s, run)
                        if lane < 2:
                            r = row["rounds"][0]
                            r["group_timing"] = {"group_id": str(w["repetition"]), "response_ids": members,
                                                 "elapsed_ms": 4, "expert_batch": layout}
                            r["elapsed_ms"] = None
                            r["expert_ids_by_layer"] = [list(range(16*lane, 16*lane+16)) for _ in range(41)]
                        f.write(json.dumps(row)+"\n")
            b.enrich(run, trace, None)
            b.summarize_run(run)
            self.assertTrue(run["measurement_qualified"])
            self.assertEqual(len(run["decode_groups"]), 6)
            self.assertEqual(sum(g["elapsed_ms"] for g in run["decode_groups"].values()), 24)
            self.assertIsNone(run["summary"]["c1-to-c4-t06"]["per_user"][0]["mean_round_ms"])
            self.assertEqual(run["decode_groups"]["0"]["E_eff"], 32 if layout == "fused" else None)

    def test_ceiling_requires_measured_workload_bound_regimes(self):
        run = self.analyze(self.collect()[1])
        cell = "decode-math-greedy"
        summary = run["summary"][cell]
        metric = "traced_decode_tok_s"
        actual = summary["per_user"][0][metric]["median"]
        source = self.directory/"calibration.json"
        base = {"workload_sha256": summary["workload_sha256"], "method": "fixture calibration", "metric": metric, "unit": "tok/s"}
        obj = {"peak": {**base, "regime": "peak", "value": actual*2},
               "sustained_175w": {**base, "regime": "sustained_175w", "power_limit_w": 175, "value": actual/.96}}
        meta = self.directory/"ceilings.json"

        def input_files():
            b.write_json(source, obj)
            refs = {key: {"unit": "tok/s", "method": "fixture calibration", "file": source.name,
                          "sha256": b.file_digest(source), "pointer": "/"+key} for key in obj}
            b.write_json(meta, {"schema": "hy4-measurements-v1", "run_id": run["run_id"],
                                "service_sha256": run["service_sha256"], "ceilings": {cell: {"metric": metric, **refs}}})

        input_files()
        b.read_metadata(run, meta)
        b.summarize_run(run)
        self.assertAlmostEqual(run["ceiling_percent"][cell]["sustained_175w"], 96)
        self.assertAlmostEqual(run["ceiling_percent"][cell]["peak"], 50)
        self.assertFalse(run["ceiling_95_qualified"])
        obj["sustained_175w"]["workload_sha256"] = "0"*64
        input_files()
        with self.assertRaisesRegex(ValueError, "observed workload"):
            b.read_metadata(run, meta)

@unittest.skipUnless(os.environ.get("HY4_BENCH_TOKENIZER_DIR"), "set HY4_BENCH_TOKENIZER_DIR to run pinned BPE tests")
class PinnedTokenizerTests(unittest.TestCase):
    def test_real_template_lengths_and_retrieval_offsets(self):
        codec = b.Codec(Path(os.environ["HY4_BENCH_TOKENIZER_DIR"]))
        for c in b.choose_cells("A", "cold-32,warm-32,cold-52,warm-52,needle-14000-50,needle-14000-99,warm-14000"):
            with self.subTest(cell=c.name):
                p = b.prepare(codec, c, 262144, 0, 0, 17)
                require_n = c.depth if c.kind != "warm" or c.depth < 64 else c.depth//64*64
                self.assertEqual(len(p.ids), require_n)
                self.assertEqual(p.ids, codec.encode(codec.render(p.text)))
                if c.fraction:
                    encoding = codec.bpe.encode(codec.render(p.text), add_special_tokens=False)
                    start, end = encoding.offsets[p.needle_token]
                    marker = codec.render(p.text).index(p.expected)
                    self.assertLessEqual(start, marker)
                    self.assertGreater(end, marker)
                if c.kind == "warm" and c.depth >= 64:
                    self.assertEqual(len(p.ids)-64, b.prefix_length(p.ids, p.prime.ids)//64*64)


if __name__ == "__main__":
    unittest.main()
