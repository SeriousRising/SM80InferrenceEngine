"""CPU fixtures for the Hy4 workload, wire protocol and evidence gates."""

import contextlib
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import itertools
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

PINNED_TOKENIZER_DIR = os.getenv("HY4_BENCH_TOKENIZER_DIR")
NATIVE_SERIAL_TRACE = os.getenv("HY4_BENCH_SERIAL_TRACE")
NATIVE_INDEPENDENT_TRACE = os.getenv("HY4_BENCH_INDEPENDENT_TRACE")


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


class DflyKvReceiptTests(unittest.TestCase):
    def test_launch_flag_and_exact_files_bind_the_native_receipt(self):
        field, identity = b.DFLY_KV_FIELD, b.DFLY_KV
        package = Path(__file__).resolve().parents[1] / "runtime/src/package/hy4_dfly_kv_v1.json"
        self.assertEqual(identity, json.loads(package.read_bytes()))
        service = dict(k=5, verification_policy="serial-q1", strict_q1=True, fidelity=True,
                       dfly2_arithmetic="ordered", tiled_prefill=False, max_batch=3,
                       manifests={"dfly2": identity["dfly_manifest_sha256"]},
                       artifacts={**b.direct_q1_artifacts(), "dfly2_cubin": identity["dfly_cubin_sha256"],
                                  **{f"{field}/{k}": v for k, v in b.DFLY_KV_FILES.items()}},
                       **{field: identity})
        launch = {b.DFLY_KV_FLAG: "/qualified", "--dfly2-manifest-sha256": identity["dfly_manifest_sha256"],
                  "--dfly2-cubin-sha256": identity["dfly_cubin_sha256"]}
        b.check_target_variant(service)
        b.check_dfly_kv_launch(launch, service)
        proposal_pin = "a" * 64
        combined = {
            **service, b.GRAPH_FIELD: b.CORRECTION_GRAPH,
            b.PROPOSAL_HEAD_FIELD: {**b.PROPOSAL_HEAD, "qualification_sha256": proposal_pin},
            "artifacts": {
                **service["artifacts"],
                f"{b.PROPOSAL_HEAD_FIELD}/manifest.json": b.PROPOSAL_HEAD["manifest_sha256"],
                f"{b.PROPOSAL_HEAD_FIELD}/head.cubin": b.PROPOSAL_HEAD["cubin_sha256"],
                f"{b.PROPOSAL_HEAD_FIELD}/{b.PROPOSAL_PROOF_FILE}": proposal_pin,
            },
        }
        contract = b.target_trace_contract(combined)
        self.assertEqual(contract[field], identity)
        self.assertEqual(contract[b.PROPOSAL_HEAD_FIELD]["scope"], "dfly2_proposal")
        self.assertIs(contract[b.GRAPH_ACTIVE], True)
        with self.assertRaisesRegex(ValueError, "disagrees with launch"):
            b.check_dfly_kv_launch({}, service)
        with self.assertRaisesRegex(ValueError, "cold strict serial"):
            b.check_dfly_kv_launch({**launch, "--prefix-cache": "1"}, service)
        with self.assertRaisesRegex(ValueError, "projection or draft pins"):
            b.check_target_variant({**service, field: {**identity, "qualified_rows": [7, 38, 39, 40, 51]}})
        del service["artifacts"][f"{field}/handoff.json"]
        with self.assertRaisesRegex(ValueError, "projection or draft pins"):
            b.check_target_variant(service)

    def test_public_decode_counts_only_exercised_draft_blocks(self):
        field, count = b.DFLY_KV_FIELD, b.DFLY_KV_LAUNCHES
        options = dict(temperature=0, top_k_resolved=b.VOCAB, top_p=1, seed=17,
                       repetition_penalty=1, presence_penalty=0, frequency_penalty=0)
        steps = [dict(emitted_ids=[42], next_proposal_count=5), dict(emitted_ids=[43], next_proposal_count=0)]
        selected = {field: b.DFLY_KV}
        row = dict(**selected, sampling=options, prefill_proposal_count=5, rounds=steps)
        for prompt, expected in ((32, [[38, 5], [39, 5]]), (45, [[51, 0], [52, 0]])):
            sample = dict(prompt_tokens=prompt, cached_tokens=0)
            row[count] = expected
            self.assertEqual(b.checked_dfly_kv_launches(row, selected, sample), expected)
            with self.assertRaisesRegex(ValueError, "differ from the qualified"):
                b.checked_dfly_kv_launches({**row, count: [[expected[0][0], 4]]}, selected, sample)
        sample = dict(input_tokens=32, cached_tokens=0)
        row[count] = [[38, 0], [39, 0]]
        row["sampling"] = {**options, "temperature": 0.5}
        self.assertEqual(b.checked_dfly_kv_launches(row, selected, sample), row[count])
        with self.assertRaisesRegex(ValueError, "unexpected DFly2"):
            b.checked_dfly_kv_launches({count: []}, {}, sample)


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
        self.phase2_record = None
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
                if self.path == "/tokenize" and fixture.phase2_record is not None:
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    text = body["messages"][0]["content"]
                    tokens = fixture.codec.encode(fixture.codec.render(text))
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"tokens": tokens}).encode())
                    return
                if self.path != "/v1/chat/completions":
                    self.send_error(404)
                    return
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                rid = self.headers["X-Request-Id"]
                fixture.posts.append((rid, body))
                text = body["messages"][0]["content"]
                if fixture.phase2_record is not None:
                    answer = text.splitlines()[0]
                elif match := re.search(r"triangular numbers T\((\d+)\)", text):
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
                if fixture.phase2_record is not None:
                    ids = [1]
                    fixture.phase2_record(body, "response-" + rid, ids)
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


def sampling_fixture(s, k):
    return {"temperature": s["parameters"]["temperature"], "top_p":1.0, "seed":s["parameters"]["seed"],
            "repetition_penalty":1.0, "presence_penalty":0.0, "frequency_penalty":0.0,
            "top_k_resolved": b.VOCAB,
            "target_top_k_effective": 1 if s["parameters"]["temperature"] == 0 else b.VOCAB,
            "draft_top_k_effective": (1 if s["parameters"]["temperature"] == 0 else 64) if k else None}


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
            "k": 5, "expert_scope": "request", "sampling":sampling_fixture(s,run["service"]["k"]), "rounds": rounds}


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
                             "--leg", leg, "--output", str(output),
                             *(["--expect-verification", kwargs["expect_verification"]] if "expect_verification" in kwargs else [])])
        return rc, b.read_json(output) if output.exists() else None

    def analyze(self, raw, *, ids_from_fixture=False, trace_fields=None):
        trace = self.directory / "trace.jsonl"
        oracle = {"schema": "hy4-greedy-reference-v1", "checkpoint": [b.MODEL, b.REVISION],
                  "tokenizer": [b.TOKENIZER, b.TOKENIZER_REV], "target_head": "native-bf16",
                  "source": "independent fixture", "cases": {}}
        with trace.open("w") as f:
            for s in b.sample_iter(raw):
                ids = self.server.generated[s["response_id"]] if ids_from_fixture else s["output_ids"]
                row = trace_row(s, raw, ids)
                row.update(trace_fields or {})
                f.write(json.dumps(row) + "\n")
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
        self.assertEqual(result["verification_policies_by_k"], {"0": ["plain-q1"], "5": ["batch", "serial-q1", "independent-q1"]})
        specs = result["cells"]
        self.assertEqual({(c["domain"], c["sampling"]) for c in specs["A"] if c["kind"] == "decode"},
                         {(d, m) for d in b.DOMAINS for m in b.TEMPS})
        self.assertEqual({c["lanes"] for c in specs["B"] if c["kind"] in ("concurrent", "transition")}, {1, 4, 8, 16})
        self.assertEqual({(c["depth"], c["fraction"]) for c in specs["1M"] if c["kind"] == "needle"},
                         {(n, p) for n in (524288, 1048576) for p in (.5, .99)})
        self.assertEqual(result["repetitions"], 6)

    def test_expected_verifier_rejects_wrong_or_unattested_service_before_prompts(self):
        for configured in (None, "batch", "serial-q1"):
            if configured:
                self.server.frozen["verification_policy"] = configured
            b.write_json(self.frozen, self.server.frozen)
            rc, run = self.collect(expect_verification="serial-q1")
            if configured == "serial-q1":
                self.assertEqual(rc, 0)
                self.assertEqual(run["service"]["verification_policy"], "serial-q1")
            else:
                self.assertNotEqual(rc, 0)
                self.assertFalse(self.server.posts)

    def test_phase2_checks_singleton_flags_against_the_frozen_process(self):
        plan_path, process_path, trace, report = (self.directory / name for name in
                                                  ("plan.json", "process.json", "trace.jsonl", "check.json"))
        for k, policy in ((0, "plain-q1"), (5, "serial-q1")):
            plan = b.phase2_plan("A-short", k, self.server.codec, 17)
            b.write_json(plan_path, plan)
            base = ["sm80-serve", "hy4", "--execute", "--profile", "A", "--hy4-fidelity"]
            if k:
                base += ["--hy4-verify", policy, "--dfly2-package", "draft", "--dfly2-manifest-sha256", "a"*64,
                         "--dfly2-cubin", "draft.cubin", "--dfly2-cubin-sha256", "b"*64]
            for field in (b.ORDERED_HEAD_FIELD, b.ORDERED_IHC_FIELD, b.PACK32_FIELD):
                flag, = b.TARGET_PACK_FLAGS[field]
                pins, image, _ = b.TARGET_SELECTIONS[field]
                for selected, args in ((False, [flag, "pack"]), (True, []), (True, [flag]), (True, [flag, ""]),
                                       (True, [flag, "one", flag, "two"])):
                    with self.subTest(k=k, field=field, args=args):
                        argv = base + args
                        frozen = {**self.server.frozen, "name": "sm80-serve hy4", "provider": "sm80-native",
                                  "fidelity": True, "tiled_prefill": False, "k": k, "verification_policy": policy,
                                  "argv_sha256": b.digest(argv[1:])}
                        if not k:
                            frozen["manifests"] = {key: v for key, v in frozen["manifests"].items() if key != "dfly2"}
                        if selected:
                            frozen[field] = {"extra_tensor_workspace_bytes_per_rank": [0, 0], **pins}
                            frozen["artifacts"] = {f"{field}/manifest.json": pins["manifest_sha256"],
                                                   f"{field}/{image}": pins["cubin_sha256"]}
                            if field == b.PACK32_FIELD:
                                frozen["artifacts"]["moe/fidelity.cubin"] = pins["w9_fidelity_cubin_sha256"]
                        instance = {"instance_id": "cpu", "process_epoch": "test/7/100", "launch_argv_sha256": b.digest(argv[1:])}
                        b.write_json(process_path, {"frozen": frozen, "instance": instance, "argv": argv})
                        with contextlib.redirect_stderr(io.StringIO()) as stderr:
                            rc = b.main(["--phase2-check", str(plan_path), "--process", str(process_path),
                                         "--streams-dir", str(self.directory), "--trace", str(trace), "--output", str(report)])
                        self.assertEqual(rc, 1)
                        self.assertIn(flag, stderr.getvalue())
                        self.assertFalse(report.exists())

    def test_frozen_target_math_matches_consumed_launch_arguments(self):
        pin = "a" * 64
        argv = ["--hy4-rope-cache", "--phase-table", "--hy4-rope-cache-sha256", pin,
                "--hy4-reuse-kv-prefill", "--hy4-strict-q1", "--startup-trace", b.ORDERED_HEAD_FLAG]
        opts = b.native_launch_options(argv)
        frozen = {"k": 5, "dfly2_arithmetic": "ordered", "fidelity": True, "strict_q1": True,
                  "ordered_prefill": True, "reuse_kv_prefill": True,
                  "rope_phase_cache": {"sha256": pin, "version": "hy4-text-rope-cache/v1"}}
        b.check_launch_target(opts, frozen)
        for field in ("fidelity", "strict_q1", "ordered_prefill", "reuse_kv_prefill", "rope_phase_cache"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                b.check_launch_target(opts, {k: v for k, v in frozen.items() if k != field})
        with self.assertRaisesRegex(ValueError, "digest"):
            b.check_launch_target({**opts, "--hy4-rope-cache-sha256": "b" * 64}, frozen)
        with self.assertRaisesRegex(ValueError, "DFly2 arithmetic"):
            b.check_launch_target({**opts, "--dfly2-arithmetic": "tensor-core"}, frozen)
        for option in ("--hy4-rope-cache", "--hy4-rope-cache-sha256"):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "rope_phase_cache"):
                b.check_launch_target({k: v for k, v in opts.items() if k != option}, frozen)
        self.assertEqual(b.comparable_argv(["serve", "hy4", "--model", "--instance-id", "--pp-split", "23"]),
                         ["hy4", "--model", "--instance-id", "--pp-split", "23"])
        self.assertEqual(b.launch_split(["--model", "--pp-split"]), 22)
        for args in (["--startup-trace", "--help"], ["--model", "-h"], ["--backend", "cuda"]):
            with self.subTest(args=args), self.assertRaises(ValueError):
                b.serving_launch_options(["serve", "hy4", "--execute", *args])
        self.assertEqual(b.serving_launch_options(["serve", "hy4-replay", "--backend", "cuda", "--execute"])["--backend"], "cuda")

    def test_phase2_plans_and_offline_slot_evidence(self):
        codec = FixtureCodec()
        for case, parties in (("A-short", 5), ("B-short", 16)):
            plan = b.phase2_plan(case, 5, codec, 17)
            self.assertEqual(plan["barrier_parties"], parties)
            cases = plan["requests"]
            self.assertEqual([v["body"]["seed"] for v in cases], list(range(17, 17+parties)))
            self.assertEqual(len({v["prompt_ids_sha256"] for v in cases}), parties)
            self.assertEqual(len({v["expected_answer"] for v in cases}), parties)
            self.assertTrue(all(v["body"]["chat_template_kwargs"] == {"reasoning_effort": "no_think"} for v in cases))
        # Use the operator's actual file contract with independent synthetic observations.
        plan_path, proc, trace = [self.directory / n for n in ("plan.json", "process.json", "rounds.jsonl")]
        b.write_json(plan_path, plan)
        argv = ["sm80-serve", "hy4", "--execute", "--profile", "B", "--hy4-verify", "serial-q1",
                "--dfly2-package", "p", "--dfly2-manifest-sha256", "a"*64, "--dfly2-cubin", "c",
                "--dfly2-cubin-sha256", "b"*64]
        service = {**self.server.frozen, **plan["geometry"], "provider": "sm80-native", "name": "sm80-serve hy4",
                   "verification_policy": "serial-q1", "argv_sha256": b.digest(b.comparable_argv(argv))}
        instance = {"instance_id": "cpu", "process_epoch": "test/7/100", "launch_argv_sha256": b.digest(argv[1:])}
        b.write_json(proc, {"frozen": service, "instance": instance, "argv": argv})
        barrier = {"parties": 16, "plan_sha256": b.file_digest(plan_path), "instance_id": "cpu",
                   "released_monotonic_ns": 1000, "submissions": []}
        records = []
        for c in cases:
            i = c["lane"]
            rid, answer = f"r{i}", c["expected_answer"]
            prompt = codec.encode(codec.render(c["body"]["messages"][0]["content"]))
            ids = [i+1]
            sse = self.directory / f"lane-{i:02d}.sse"
            sse.write_bytes(frames(rid, b.SERVED_ID, answer, len(prompt), ids))
            with sse.open("rb") as f:
                response = b.stream(f, b.SERVED_ID)
            start, end = 1001+i, 1200+i
            b.write_json(self.directory / f"lane-{i:02d}.json",
                         {"lane": i, "expected": answer, "request": c["body"], "prompt_ids": prompt,
                          "prompt_ids_sha256": b.ids_digest(prompt), "client_start_monotonic_ns": start,
                          "client_end_monotonic_ns": end, "response": response})
            barrier["submissions"].append({"lane": i, "start_ns": start, "end_ns": end, "response_id": rid})
            records.append({"schema": "hy4-rounds-v1", "instance_id": "cpu", "response_id": rid, "k": 5,
                            "prompt_ids_sha256": c["prompt_ids_sha256"], "seed": c["body"]["seed"],
                            "verification_policy": "serial-q1", "checkpoint_revision": b.REVISION,
                            "prefill_output_ids": ids, "output_ids": ids, "prefill_proposal_count": 0,
                            "expert_scope": "request", "rounds": [],
                            "residency": {"clock": "monotonic_ns_since_trace_open", "slot": i, "prompt_tokens": len(prompt),
                                          "start_ns": i, "end_ns": i+50}})
        b.write_json(self.directory / "barrier.json", barrier)
        def check(rows=records, process=proc):
            trace.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with mock.patch.object(b, "opener", side_effect=AssertionError):
                return b.phase2_check(plan_path, self.directory, process, trace, "serial-q1")
        all_ok = check()
        self.assertTrue(all_ok["smoke_passed"])
        self.assertEqual(all_ok["common_client_in_flight_ns"], 184)
        self.assertEqual((all_ok["submitted"], all_ok["exact_answers"], all_ok["trace_joins"]), (16,16,16))
        self.assertEqual(all_ok["residency"]["common_overlap_ns"], 35)
        self.assertEqual(all_ok["completed_waves"], 1)
        self.assertFalse(all_ok["ceiling_95_qualified"])

        field = b.INDEX_SCORE_FIELD
        pins, image, _ = b.TARGET_SELECTIONS[field]
        launch = [*argv, "--hy4-ordered-prefill", b.INDEX_SCORE_FLAG, "score-pack",
                  "--hy4-parallel-routed-upload", "--hy4-offset-routed-readers"]
        score_service = {**service, field: pins, "ordered_prefill": True, "fidelity": True, "tiled_prefill": False,
                         "parallel_routed_upload": True, "offset_routed_readers": True,
                         "argv_sha256": b.digest(b.comparable_argv(launch)),
                         "artifacts": {**b.INDEX_SCORE_CONTROLS, **b.pack_artifacts(b.ORDERED_PREFILL, "prefill"),
                                       f"{field}/manifest.json": pins["manifest_sha256"],
                                       f"{field}/{image}": pins["cubin_sha256"]}}
        score_process = self.directory / "score-process.json"
        b.write_json(score_process, {"frozen": score_service, "argv": launch,
                                     "instance": {**instance, "launch_argv_sha256": b.digest(launch[1:])}})
        zeros = [{"w8": 0, "candidate": 0}] * 2
        rows = [{**record, **b.target_trace_contract(score_service), "prefill_forwards": [
            {"ticket": 1, "past": 0, "rows": case["input_tokens"], "index_scores_by_rank": zeros}
        ]} for record, case in zip(records, cases)]
        checked = check(rows, score_process)
        self.assertTrue(checked["smoke_passed"], checked["lanes"][0]["errors"])
        self.assertEqual(checked[field], pins)
        self.assertEqual(checked["lanes"][0]["trace"]["index_scores_by_rank"], zeros)
        del rows[0][field]
        self.assertFalse(check(rows, score_process)["lanes"][0]["trace_joined"])
        with self.assertRaisesRegex(ValueError, "offset routed readers"):
            b.check_launch_target(b.serving_launch_options(launch[:-1]), score_service)

        for mode, pack, identity in (("ordered_prefill", "ordered_prefill_pack", b.ORDERED_PREFILL),
                                     ("strict_q1", "direct_q1_pack", b.DIRECT_Q1),
                                     ("reuse_kv_prefill", "reuse_kv_prefill_pack", b.REUSE_KV_PREFILL)):
            rows = [{**record, mode: False, pack: None} for record in records]
            self.assertTrue(check(rows)["smoke_passed"])
            rows[0][pack] = identity
            result = check(rows)
            self.assertFalse(result["smoke_passed"])
            self.assertIn(pack, result["lanes"][0]["errors"][0])

        for field in (b.ORDERED_HEAD_FIELD, b.ORDERED_IHC_FIELD):
            flag, = b.TARGET_PACK_FLAGS[field]
            pins, image, _ = b.TARGET_SELECTIONS[field]
            launch = [*argv, "--hy4-fidelity", "--startup-trace", flag, flag, "--pack-directory"]
            identity = {"extra_tensor_workspace_bytes_per_rank": [0, 0], **pins}
            selected = {**service, "fidelity": True, "tiled_prefill": False, field: identity,
                        "argv_sha256": b.digest(b.comparable_argv(launch)),
                        "artifacts": {f"{field}/manifest.json": pins["manifest_sha256"], f"{field}/{image}": pins["cubin_sha256"]}}
            process = self.directory / "selected-process.json"
            b.write_json(process, {"frozen": selected, "argv": launch,
                                   "instance": {**instance, "launch_argv_sha256": b.digest(launch[1:])}})
            rows = [{**record, **b.target_trace_contract(selected)} for record in records]
            checked = check(rows, process)
            self.assertTrue(checked["smoke_passed"])
            self.assertEqual(checked[field], identity)
            for state in ("missing", "disabled", "changed"):
                if state == "missing":
                    del rows[0][field]
                else:
                    rows[0][field] = None if state == "disabled" else {**identity, "cubin_sha256": "0"*64}
                checked = check(rows, process)
                self.assertFalse(checked["smoke_passed"])
                self.assertEqual(checked["lanes"][0]["singleton_selector_states"][field], state)
                self.assertEqual(checked["lanes"][1]["singleton_selector_states"][field], "selected")
                self.assertIn(field, checked["lanes"][0]["errors"][0])

        field, counts = b.ORDERED_EXPERT_FIELD, b.ORDERED_EXPERT_DISPATCHES
        expert_proc = self.directory / "expert-process.json"
        expert_argv = [*argv, "--hy4-fidelity", "--hy4-ordered-expert-prefill", "expert-pack"]
        expert_service = {**service, "fidelity": True, "tiled_prefill": False,
                          "argv_sha256": b.digest(b.comparable_argv(expert_argv)),
                          "artifacts": {**service.get("artifacts", {}), f"{field}/manifest.json": b.ORDERED_EXPERT["manifest_sha256"],
                                        f"{field}/ordered.cubin": b.ORDERED_EXPERT["cubin_sha256"]},
                          field: {**b.ORDERED_EXPERT, "extra_tensor_workspace_bytes_per_rank": [0, 0]}}
        b.write_json(expert_proc, {"frozen": expert_service, "argv": expert_argv,
                                   "instance": {**instance, "launch_argv_sha256": b.digest(expert_argv[1:])}})
        self.assertLess(cases[0]["input_tokens"], min(b.ORDERED_EXPERT["qualified_rows"]))
        observed = [{**r, **b.target_trace_contract(expert_service), counts: []} for r in records]
        selected_wave = check(observed, expert_proc)
        self.assertTrue(selected_wave["smoke_passed"], selected_wave["lanes"][0]["errors"])
        self.assertEqual(selected_wave["lanes"][0][counts], [])
        observed[0][counts] = [{"rows": 36, "launches_by_rank": [63, 60]}]
        self.assertFalse(check(observed, expert_proc)["smoke_passed"])
        del observed[0][counts]
        incomplete_wave = check(observed, expert_proc)
        self.assertFalse(incomplete_wave["smoke_passed"])
        self.assertFalse(incomplete_wave["lanes"][0]["trace_joined"])
        check()
        checker = ["--phase2-check", str(plan_path), "--streams-dir", str(self.directory), "--process", str(proc),
                   "--trace", str(trace), "--expect-verification", "serial-q1", "--repetitions", "1"]
        result_path = self.directory / "checked.json"
        with mock.patch.object(b, "opener", side_effect=AssertionError):
            self.assertEqual(b.main([*checker, "--output", str(result_path)]), 0)
            self.assertEqual(b.read_json(result_path), all_ok)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertNotEqual(b.main([*checker, "--output", str(trace)]), 0)
        with mock.patch.object(b, "Codec", FixtureCodec), mock.patch.object(b, "opener", side_effect=AssertionError):
            named = self.directory / "named-plan.json"
            self.assertEqual(b.main(["--phase2-plan", "A-short", "--k", "5", "--tokenizer-dir", "fixture",
                                     "--expect-verification", "independent-q1", "--repetitions", "1", "--output", str(named)]), 0)
            self.assertEqual(b.read_json(named)["expected_verification_policy"], "independent-q1")
        receipt_path = self.directory / "lane-00.json"
        sse_path = self.directory / "lane-00.sse"
        receipt = b.read_json(receipt_path)
        for fault, cached_tokens, cold, cache_counts in (
            ("cold_hit", 4, False, (15, 1, 0)),
            ("missing_cache", None, None, (15, 0, 1)),
        ):
            with self.subTest(fault=fault):
                sse_path.write_bytes(frames("r0", b.SERVED_ID, cases[0]["expected_answer"],
                                            cases[0]["input_tokens"], [1], fault))
                b.write_json(receipt_path, {**receipt, "response": {**receipt["response"], "cached_tokens": cached_tokens}})
                result = check()
                self.assertFalse(result["smoke_passed"])
                self.assertEqual(result["exact_answers"], 16)
                self.assertEqual(result["common_client_in_flight_ns"], 184)
                self.assertEqual(result["residency"]["common_overlap_ns"], 35)
                self.assertEqual(result["lanes"][0]["cached_tokens"], cached_tokens)
                cache = result["cold_cache"]
                self.assertIs(cache["all_lanes_cold"], cold)
                self.assertEqual((cache["zero_cache_lanes"], cache["reused_cache_lanes"],
                                  cache["unmeasured_cache_lanes"]), cache_counts)
        self.assertTrue(all_ok["cold_cache"]["all_lanes_cold"])
        sse_path.write_bytes(frames("r0", b.SERVED_ID, cases[0]["expected_answer"], cases[0]["input_tokens"], [1]))
        b.write_json(receipt_path, receipt)
        for key, value in (("start_ns", 1000), ("end_ns", 1201), ("response_id", "another-response")):
            with self.subTest(bad_barrier_field=key):
                sub = barrier["submissions"][0]
                original = sub[key]
                sub[key] = value
                b.write_json(self.directory / "barrier.json", barrier)
                result = check()
                self.assertFalse(result["smoke_passed"])
                self.assertIsNone(result["common_client_in_flight_ns"])
                self.assertEqual(result["residency"]["common_overlap_ns"], 35)
                self.assertTrue(result["cold_cache"]["all_lanes_cold"])
                sub[key] = original
        b.write_json(self.directory / "barrier.json", barrier)
        sub = barrier["submissions"][0]
        sub["end_ns"] = 1002
        b.write_json(self.directory / "barrier.json", barrier)
        b.write_json(receipt_path, {**receipt, "client_end_monotonic_ns": 1002})
        disjoint = check()
        self.assertFalse(disjoint["smoke_passed"])
        self.assertEqual(disjoint["common_client_in_flight_ns"], 0)
        self.assertTrue(disjoint["residency"]["all_full_prompts_overlap"])
        sub["end_ns"] = receipt["client_end_monotonic_ns"]
        b.write_json(self.directory / "barrier.json", barrier)
        b.write_json(receipt_path, receipt)
        records[-1]["residency"].update(start_ns=100, end_ns=120, slot=0)
        partial = check()
        self.assertEqual(partial["residency"]["peak_simultaneously_resident_slots"], 15)
        self.assertEqual(partial["common_client_in_flight_ns"], 184)
        self.assertTrue(partial["cold_cache"]["all_lanes_cold"])
        self.assertFalse(partial["smoke_passed"])
        records[-1]["residency"].update(start_ns=0, end_ns=50)
        self.assertIn("same slot", check()["errors"][0])
        records[-1]["residency"].update(slot=15, clock="different")
        self.assertIsNone(check()["residency"]["peak_simultaneously_resident_slots"])
        records[-1]["residency"]["clock"] = "monotonic_ns_since_trace_open"
        records[2]["instance_id"] = "different"
        foreign_slot = check()
        self.assertEqual(foreign_slot["residency"]["peak_simultaneously_resident_slots"], 15)
        self.assertIsNone(foreign_slot["residency"]["all_full_prompts_overlap"])
        self.assertEqual(foreign_slot["common_client_in_flight_ns"], 184)
        self.assertTrue(foreign_slot["cold_cache"]["all_lanes_cold"])
        (self.directory/"lane-00.sse").write_bytes(frames("r0", b.SERVED_ID, "wrong", cases[0]["input_tokens"], [1]))
        (self.directory/"lane-01.sse").write_bytes(frames("r1", b.SERVED_ID, "wrong", cases[1]["input_tokens"], [2], "partial"))
        partial = check()
        self.assertFalse(partial["smoke_passed"])
        self.assertEqual((partial["submitted"], partial["completed_streams"], partial["exact_answers"],
                          partial["trace_joins"], partial["completed_waves"]), (16,15,14,14,0))
        self.assertIsNone(partial["residency"]["all_full_prompts_overlap"])
        self.assertIsNone(partial["common_client_in_flight_ns"])
        self.assertIsNone(partial["cold_cache"]["all_lanes_cold"])
        self.assertIsNone(partial["lanes"][1]["cached_tokens"])
        self.assertTrue(any("before [DONE]" in e for e in partial["lanes"][1]["errors"]))

    def test_phase2_execution_captures_wire_bytes_and_preserves_partial_streams(self):
        plan = b.phase2_plan("A-short", 5, self.server.codec, 17)
        plan_path = self.directory / "plan.json"
        trace = self.directory / "native.jsonl"
        b.write_json(plan_path, plan)
        trace.write_text("")
        argv = ["sm80-serve", "hy4", "--execute", "--profile", "A", "--hy4-verify", "serial-q1",
                "--dfly2-package", "p", "--dfly2-manifest-sha256", "a"*64, "--dfly2-cubin", "c",
                "--dfly2-cubin-sha256", "b"*64]
        identity = {"instance_id": "fixture", "process_epoch": "test/7/100", "launch_argv_sha256": b.digest(argv[1:])}
        service = {**self.server.frozen, **plan["geometry"], "name": "sm80-serve hy4", "provider": "sm80-native",
                   "verification_policy": "serial-q1", "argv_sha256": b.digest(b.comparable_argv(argv))}
        lock = threading.Lock()
        def record(body, rid, ids):
            i = body["seed"] - plan["seed"]
            case = plan["requests"][i]
            row = {"schema": "hy4-rounds-v1", "instance_id": "fixture", "response_id": rid, "k": 5,
                   "prompt_ids_sha256": case["prompt_ids_sha256"], "seed": body["seed"],
                   "verification_policy": "serial-q1", "checkpoint_revision": b.REVISION, "expert_scope": "request",
                   "prefill_output_ids": ids, "output_ids": ids, "prefill_proposal_count": 0, "rounds": [],
                   "residency": {"clock": "monotonic_ns_since_trace_open", "slot": i,
                                 "prompt_tokens": case["input_tokens"], "start_ns": 50+i, "end_ns": 100+i}}
            with lock, trace.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
        self.server.phase2_record = record
        self.server.barrier = threading.Barrier(5)
        process = {"frozen": service, "instance": identity, "argv": argv}
        def run(name, digest):
            output = self.directory / name
            with mock.patch.object(b, "phase2_process", return_value=(process, trace)), contextlib.redirect_stderr(io.StringIO()):
                code = b.main(["--phase2-execute", str(plan_path), "--pid", "7", "--base-url", self.server.base_url,
                               "--plan-sha256", digest, "--streams-dir", str(output), "--timeout", "5"])
            return code, output
        code, out = run("wrong-hash", "0"*64)
        self.assertNotEqual(code, 0)
        self.assertFalse(out.exists())
        self.assertFalse(self.server.posts)
        code, out = run("complete", b.file_digest(plan_path))
        self.assertEqual(code, 0)
        result = b.read_json(out/"summary.json")
        self.assertEqual((result["exact_answers"], result["trace_joins"], result["residency"]["common_overlap_ns"]), (5,5,46))
        self.assertEqual(b.read_json(out/"trace-source.json")["matching_records"], 5)
        self.assertEqual((out/"plan.json").read_bytes(), plan_path.read_bytes())
        self.server.fault = "partial"
        code, out = run("partial", b.file_digest(plan_path))
        self.assertNotEqual(code, 0)
        self.assertEqual(b.read_json(out/"summary.json")["completed_streams"], 0)
        self.assertEqual(b.read_json(out/"lane-00.json")["state"], "incomplete")
        self.assertIn(b"data:", (out/"lane-00.sse").read_bytes())
        self.assertNotIn(b"[DONE]", (out/"lane-00.sse").read_bytes())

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
        b.enrich(checked, self.directory/"trace.jsonl", None)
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
        self.server.frozen.update(k=0, dfly2_arithmetic=None)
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
        row["dfly2_arithmetic"] = None
        path = self.directory/"disabled-draft.jsonl"
        path.write_text(json.dumps(row)+"\n")
        b.enrich(run, path, None)
        self.assertEqual(run["trace_conditions"], {"dfly2_arithmetic": None})
        row["dfly2_arithmetic"] = "ordered"
        path.write_text(json.dumps(row)+"\n")
        with self.assertRaisesRegex(ValueError, "invalid DFly2 arithmetic"):
            b.enrich(run, path, None)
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
                "--dfly2-cubin-sha256", b.sha(b"draft"),
                "--instance-id", "before", "--round-trace", "before.jsonl", "--trace-experts"]
        cwd = pid/"cwd"
        (cwd/"draft.cubin").write_bytes(b"draft")
        (cwd/"manifest.json").write_bytes(b"{}")
        for pack in ("fp8", "engram_ihc", "mla", "moe", "prefill", "engram_fidelity", "mla_fidelity"):
            d = cwd/"packs"/pack
            d.mkdir(parents=True)
            (d/"manifest.json").write_bytes(b"{}")
            (d/"kernel.cubin").write_bytes(pack.encode())
        for part, span in (("rank0", "0-21"), ("rank1", "22-41"), ("dfly2", "0-4")):
            header = f"sm80-exec/v2\nmodel {b.MODEL}@{b.REVISION}\nshape hy4_flash {part} {span} native\nend\n".encode()
            (cwd/part).write_bytes(header)
            args.extend([f"--{part}-package", part, f"--{part}-manifest-sha256", b.sha(header)])
        url = "http://127.0.0.1:18431/v1"

        def snapshot(*extra_flags):
            (pid/"cmdline").write_bytes(("\0".join([*args, *extra_flags])+"\0").encode())
            with mock.patch.object(b, "verify_files"):
                return b.process_info(23, url, procfs)

        frozen, instance = snapshot()
        b.validate_service(frozen, 5)
        (cwd/"phases.bin").write_bytes(b"rotary test bytes")
        phase_pin = b.sha(b"rotary test bytes")
        phase_flags = ("--hy4-rope-cache", "phases.bin", "--hy4-rope-cache-sha256", phase_pin)
        with self.assertRaisesRegex(ValueError, "ordered target"):
            snapshot(*phase_flags)
        with self.assertRaisesRegex(ValueError, "launch digest"):
            snapshot("--hy4-fidelity", *phase_flags[:-1], "0"*64)
        with_phases, _ = snapshot("--hy4-fidelity", *phase_flags, "--hy4-parallel-routed-upload")
        self.assertTrue(with_phases["parallel_routed_upload"])
        self.assertEqual(with_phases["artifacts"]["rope_phase_cache"], phase_pin)
        b.validate_service(with_phases, 5)
        contract = b.target_trace_contract(with_phases)
        self.assertTrue(b.trace_has_contract(contract, contract))
        self.assertFalse(b.trace_has_contract({**contract, "rope_phase_cache": None}, contract))
        self.assertFalse(b.trace_has_contract(contract, b.target_trace_contract(frozen)))
        with self.assertRaisesRegex(ValueError, "phase-cache pin"):
            b.validate_service({**with_phases, "artifacts": frozen["artifacts"]}, 5)
        self.assertEqual((frozen["max_context"], frozen["slots"], frozen["max_batch"]), b.PROFILES["B"])
        self.assertIs(frozen["fidelity"], False)
        self.assertIs(frozen["tiled_prefill"], False)
        self.assertIs(frozen["ordered_prefill"], False)
        self.assertEqual(frozen["dfly2_arithmetic"], "ordered")
        self.assertEqual(frozen["verification_policy"], "batch")
        self.assertFalse(frozen["startup_trace"])
        startup1, _ = snapshot("--startup-trace", "one.jsonl")
        startup2, _ = snapshot("--startup-trace", "two.jsonl")
        self.assertTrue(startup1["startup_trace"])
        self.assertEqual(startup1, startup2)
        self.assertNotEqual(startup1["argv_sha256"], frozen["argv_sha256"])
        self.assertEqual(snapshot("--hy4-verify", "serial-q1")[0]["verification_policy"], "serial-q1")
        flags = ("--hy4-verify", "independent-q1")
        with self.assertRaisesRegex(ValueError, "ordered target"):
            b.validate_service(snapshot(*flags)[0], 5)
        new, _ = snapshot(*flags, "--hy4-fidelity")
        b.validate_service(new, 5)
        self.assertFalse(new["strict_q1"])
        for elf in b.PRE_INDEPENDENT_ELFS:
            with self.assertRaisesRegex(ValueError, "predates"):
                b.validate_service({**new, "binary_sha256": elf}, 5)
        with self.assertRaisesRegex(ValueError, "invalid frozen strict_q1"):
            b.validate_service({**new, "strict_q1": 0}, 5)
        with mock.patch.dict(b.DIRECT_Q1, manifest_sha256=b.sha(b"direct manifest"), cubin_sha256=b.sha(b"direct image")):
            pack = cwd / "packs" / "direct_q1"
            pack.mkdir()
            (pack / "manifest.json").write_bytes(b"direct manifest")
            image = pack / f"direct-q1-{b.DIRECT_Q1['cubin_sha256'][:16]}.cubin"
            image.write_bytes(b"direct image")
            direct, _ = snapshot(*flags, "--hy4-strict-q1")
            self.assertTrue(direct["strict_q1"] and direct["fidelity"])
            b.validate_service(direct, 5)
            for field, (pins, filename, selector) in b.TARGET_SELECTIONS.items():
                if field == b.PACKED_CONSUMER_FIELD:
                    continue  # The W12 fixture below supplies both control packs.
                with self.subTest(field=field), contextlib.ExitStack() as fixtures:
                    fixtures.enter_context(mock.patch.dict(
                        pins, manifest_sha256=b.sha(b"manifest"), cubin_sha256=b.sha(b"image")
                    ))
                    directory = cwd / field
                    directory.mkdir()
                    (directory / "manifest.json").write_bytes(b"manifest")
                    (directory / filename).write_bytes(b"image")
                    selection = {"schema": pins["abi"], "manifest_sha256": pins["manifest_sha256"]}
                    if selector is None:
                        table = None
                        if field == b.ORDERED_HEAD_FIELD:
                            options = ["--hy4-verify", "serial-q1", b.ORDERED_HEAD_FLAG, field]
                        elif field == b.PACK32_FIELD:
                            fixtures.enter_context(mock.patch.dict(
                                pins, w9_fidelity_cubin_sha256=b.file_digest(cwd / "packs/moe/kernel.cubin")
                            ))
                            options = ["--hy4-verify", "serial-q1", b.PACK32_FLAG, field]
                        elif field == b.ORDERED_IHC_FIELD:
                            options = ["--hy4-ordered-ihc-v1", field]
                        elif field == b.INDEX_SCORE_FIELD:
                            fixtures.enter_context(mock.patch.dict(b.ORDERED_PREFILL,
                                manifest_sha256=b.sha(b"score manifest"), cubin_sha256=b.sha(b"score w8")))
                            score_files = b.pack_artifacts(b.ORDERED_PREFILL, "prefill")
                            folder = cwd / "packs" / b.ORDERED_PREFILL["pack"]
                            folder.mkdir()
                            fixtures.callback(folder.rmdir)
                            for name, data in zip(score_files, (b"score manifest", b"score w8"), strict=True):
                                path = cwd / "packs" / name
                                path.write_bytes(data)
                                fixtures.callback(path.unlink)
                            controls = {k: v for k, v in score_files.items() if k.endswith(".cubin")}
                            for pack, name in (("mla", "indexpool.cubin"), ("mla_fidelity", "fidelity.cubin")):
                                path = cwd / "packs" / pack / name
                                path.write_bytes(pack.encode())
                                fixtures.callback(path.unlink)
                                controls[f"{pack}/{name}"] = b.file_digest(path)
                            fixtures.enter_context(mock.patch.object(b, "INDEX_SCORE_CONTROLS", controls))
                            options = ["--hy4-ordered-prefill", b.INDEX_SCORE_FLAG, field]
                        else:
                            options = ["--hy4-ordered-expert-prefill", field]
                    elif field == "ordered_projection_prefill":
                        selection["shapes"] = [[32, 1024, 3072, False]]
                        table = directory / "allowlist.json"
                        options = ["--hy4-ordered-projection-prefill", field,
                                   "--hy4-ordered-projection-allowlist", str(table.relative_to(cwd))]
                    elif field == "ordered_projection_q1":
                        table = b.ROOT / "runtime/src/package/hy4_ordered_q1_shapes.json"
                        options = ["--hy4-verify", "serial-q1", "--hy4-ordered-projection-q1-v1", field]
                    else:
                        selection["ranges"] = [[32, 32, 64]]
                        table = directory / "selection.json"
                        options = ["--hy4-q1-expand-kv", field]
                    if table is not None and field != "ordered_projection_q1":
                        table.write_text(json.dumps(selection))
                    selected, _ = snapshot("--hy4-strict-q1", *options)
                    b.validate_service(selected, 5)
                    contract = b.target_trace_contract(selected)
                    if table is None:
                        self.assertEqual(contract[field], {"extra_tensor_workspace_bytes_per_rank": [0, 0], **pins})
                    else:
                        self.assertEqual(contract[field][selector], b.file_digest(table))
                    self.assertTrue(b.trace_has_contract(contract, contract))
                    self.assertFalse(b.trace_has_contract(b.target_trace_contract(direct), contract))
                    self.assertFalse(b.trace_has_contract(contract, b.target_trace_contract(direct)))
                    altered = {**contract, field: {**contract[field], selector or "cubin_sha256": "a"*64}}
                    self.assertFalse(b.trace_has_contract(altered, contract))
                    if field == b.ORDERED_EXPERT_FIELD:
                        with mock.patch.dict(b.ORDERED_EXPERT_W22, manifest_sha256=pins["manifest_sha256"],
                                             cubin_sha256=pins["cubin_sha256"]):
                            extended, _ = snapshot("--hy4-strict-q1", "--hy4-ordered-expert-prefill-w22", field)
                            self.assertEqual(extended["artifacts"], selected["artifacts"])
                            self.assertEqual(extended[field], {**b.ORDERED_EXPERT_W22,
                                             "extra_tensor_workspace_bytes_per_rank": [0, 0]})
                            b.validate_service(extended, 5)
                            self.assertFalse(b.trace_has_contract(b.target_trace_contract(extended), contract))
                            with self.assertRaisesRegex(ValueError, "choose one"):
                                snapshot("--hy4-strict-q1", *options, "--hy4-ordered-expert-prefill-w22", field)
                    (directory / filename).write_bytes(b"different image")
                    with self.assertRaisesRegex(ValueError, "pinned release"):
                        snapshot("--hy4-strict-q1", *options)
            with mock.patch.dict(b.ORDERED_HEAD, manifest_sha256=b.sha(b"manifest"), cubin_sha256=b.sha(b"different image")), \
                 mock.patch.dict(b.ORDERED_IHC, manifest_sha256=b.sha(b"manifest"), cubin_sha256=b.sha(b"different image")):
                for head, ihc in itertools.product((False, True), repeat=2):
                    selection = ([b.ORDERED_HEAD_FLAG, b.ORDERED_HEAD_FIELD] if head else [])
                    if ihc:
                        selection += ["--hy4-ordered-ihc-v1", b.ORDERED_IHC_FIELD]
                    combined, witness = snapshot("--hy4-strict-q1", "--hy4-verify", "serial-q1",
                                                 "--pp-overlap-prefill", "--hy4-cuda-profile", "cuda.jsonl", *selection)
                    b.validate_service(combined, 5)
                    self.assertEqual(witness["process_epoch"], instance["process_epoch"])
                    self.assertEqual(witness["instance_id"], instance["instance_id"])
                    self.assertEqual(combined["artifacts"]["dfly2_cubin"], frozen["artifacts"]["dfly2_cubin"])
                    self.assertFalse(combined["nvtx"])
                    self.assertEqual(b.ORDERED_HEAD_FIELD in combined, head)
                    self.assertEqual(b.ORDERED_IHC_FIELD in combined, ihc)
                    if ihc:
                        self.assertEqual(combined[b.ORDERED_IHC_FIELD]["extra_tensor_workspace_bytes_per_rank"], [36, 36])
            for artifact in b.direct_q1_artifacts():
                wrong = {**direct, "artifacts": {**direct["artifacts"], artifact: "0"*64}}
                with self.assertRaisesRegex(ValueError, "pack pins"):
                    b.validate_service(wrong, 5)
            self.check_pid_w22_selectors(cwd, args, snapshot)
            image.write_bytes(b"changed direct image")
            with self.assertRaisesRegex(ValueError, "pack pins"):
                b.validate_service(snapshot(*flags, "--hy4-strict-q1")[0], 5)
        with self.assertRaisesRegex(ValueError, "verification policy"):
            snapshot("--hy4-verify", "fused")
        self.assertEqual(frozen["artifacts"]["dfly2_kernel_manifest"], b.sha(b"{}"))
        (cwd/"manifest.json").write_bytes(b'{"changed":true}')
        self.assertNotEqual(snapshot()[0], frozen)
        (cwd/"manifest.json").write_bytes(b"{}")
        (cwd/"draft.cubin").write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "wrong pinned DFly2 cubin"):
            snapshot()
        (cwd/"draft.cubin").write_bytes(b"draft")
        fidelity_launch, fidelity_instance = snapshot("--hy4-fidelity")
        instrumented, _ = snapshot("--hy4-nvtx", "--device0", "1", "--device1", "0")
        self.assertEqual((instrumented["nvtx"], instrumented["device_ordinals"]), (True, [1,0]))
        self.assertEqual((frozen["nvtx"], frozen["device_ordinals"]), (False, [0,1]))
        tiled_launch, _ = snapshot("--hy4-tiled-prefill")
        directory = cwd / "packs" / "prefill_faithful"
        directory.mkdir()
        (directory / "manifest.json").write_bytes(b"ordered manifest")
        cubin_digest = b.sha(b"ordered cubin")
        cubin_path = directory / f"prefill-{cubin_digest[:16]}.cubin"
        cubin_path.write_bytes(b"ordered cubin")
        with mock.patch.dict(b.ORDERED_PREFILL, manifest_sha256=b.sha(b"ordered manifest"), cubin_sha256=cubin_digest):
            ordered, _ = snapshot("--hy4-ordered-prefill")
            self.assertEqual((ordered["fidelity"], ordered["tiled_prefill"], ordered["ordered_prefill"]), (True, False, True))
            self.assertIn("mla_fidelity/manifest.json", ordered["artifacts"])
            b.validate_service(ordered, 5)
            reuse_dir = cwd / "packs" / "prefill_reuse_kv"
            reuse_dir.mkdir()
            (reuse_dir / "manifest.json").write_bytes(b"reuse manifest")
            reuse_image = b.sha(b"reuse image")
            (reuse_dir / f"reuse-kv-{reuse_image[:16]}.cubin").write_bytes(b"reuse image")
            with mock.patch.dict(b.REUSE_KV_PREFILL, manifest_sha256=b.sha(b"reuse manifest"), cubin_sha256=reuse_image):
                new, _ = snapshot("--hy4-reuse-kv-prefill", "--hy4-verify", "independent-q1")
                self.assertTrue(all(new[key] is True for key in ("fidelity", "ordered_prefill", "reuse_kv_prefill")))
                self.assertIs(new["strict_q1"], False)
                b.validate_service(new, 5)
                contract = b.target_trace_contract(new)
                self.assertEqual(contract["reuse_kv_prefill_pack"], b.REUSE_KV_PREFILL)
                self.assertEqual(contract["ordered_prefill_pack"], b.ORDERED_PREFILL)
                for field in ("reuse_kv_prefill_pack", "ordered_prefill_pack"):
                    self.assertFalse(b.trace_has_contract({**contract, field: None}, contract))
                for key in ("prefill_faithful/manifest.json", "prefill_reuse_kv/manifest.json",
                            f"prefill_reuse_kv/reuse-kv-{reuse_image[:16]}.cubin"):
                    with self.assertRaisesRegex(ValueError, "prefill pack pins"):
                        b.validate_service({**new, "artifacts": {**new["artifacts"], key: "f"*64}}, 5)
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    b.validate_service({**new, "tiled_prefill": True}, 5)
                field, flag = b.PACKED_CONSUMER_FIELD, b.PACKED_CONSUMER_FLAG
                candidate = cwd / field
                candidate.mkdir()
                (candidate / "manifest.json").write_bytes(b"packed manifest")
                image = candidate / "packed.cubin"
                image.write_bytes(b"packed cubin")
                with mock.patch.dict(b.PACKED_CONSUMER, manifest_sha256=b.sha(b"packed manifest"),
                                     cubin_sha256=b.sha(b"packed cubin"),
                                     control_manifest_sha256=b.REUSE_KV_PREFILL["manifest_sha256"],
                                     control_cubin_sha256=reuse_image):
                    selected, _ = snapshot("--hy4-reuse-kv-prefill", flag, field)
                    b.validate_service(selected, 5)
                    self.assertEqual(selected[field], {**b.PACKED_CONSUMER, "extra_tensor_workspace_bytes_per_rank": [0, 0]})
                    with self.assertRaisesRegex(ValueError, "64-row"):
                        snapshot("--hy4-reuse-kv-prefill", "--prefill-chunk", "48", flag, field)
                    image.write_bytes(b"bad packed cubin")
                    with self.assertRaisesRegex(ValueError, "pinned release"):
                        snapshot("--hy4-reuse-kv-prefill", flag, field)
            cubin_path.write_bytes(b"other release")
            with self.assertRaisesRegex(ValueError, "wrong ordered prefill pack pins"):
                b.validate_service(snapshot("--hy4-ordered-prefill")[0], 5)
        for pack, enabled in (("prefill", tiled_launch), ("mla_fidelity", fidelity_launch),
                              ("engram_fidelity", fidelity_launch)):
            self.assertEqual(enabled["artifacts"][f"{pack}/kernel.cubin"], b.sha(pack.encode()))
            self.assertIn(f"{pack}/manifest.json", enabled["artifacts"])
            self.assertNotIn(f"{pack}/kernel.cubin", frozen["artifacts"])
        for target in ((), ("--hy4-fidelity",)):
            for mode in ("ordered", "tensor-core"):
                modes, _ = snapshot("--dfly2-arithmetic", mode, *target)
                self.assertEqual((modes["fidelity"], modes["dfly2_arithmetic"]), (bool(target), mode))
        with self.assertRaisesRegex(ValueError, "invalid DFly2 arithmetic"):
            snapshot("--dfly2-arithmetic", "unknown")
        for actual, fidelity, tiled in [(fidelity_launch, True, False), (tiled_launch, False, True)]:
            self.assertIs(actual["fidelity"], fidelity)
            self.assertIs(actual["tiled_prefill"], tiled)
            self.assertNotEqual(actual["argv_sha256"], frozen["argv_sha256"])
        with self.assertRaisesRegex(ValueError, "incompatible"):
            b.validate_service({**fidelity_launch, "tiled_prefill": True}, 5)
        legacy = fidelity_launch.copy()
        del legacy["fidelity"]
        del legacy["ordered_prefill"]
        del legacy["dfly2_arithmetic"]
        del legacy["verification_policy"]
        listing = {"data": [{"id": b.SERVED_ID, "owned_by": "sm80-native",
                             "instance_id": fidelity_instance["instance_id"]}]}
        with (mock.patch.object(b, "process_info", return_value=(fidelity_launch, fidelity_instance)),
              mock.patch.object(b, "opener") as op):
            op.return_value.open.return_value = contextlib.nullcontext(io.BytesIO(json.dumps(listing).encode()))
            self.assertEqual(b.attest(legacy, 23, 1), (fidelity_launch, fidelity_instance))
            for mismatched in ({**legacy, "fidelity": False}, {**legacy, "dfly2_arithmetic": "tensor-core"},
                               {**legacy, "argv_sha256": frozen["argv_sha256"]}):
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
        for flag in ("--dfly2-package", "--dfly2-manifest-sha256", "--dfly2-cubin", "--dfly2-cubin-sha256"):
            i = args.index(flag)
            del args[i:i+2]
        self.assertIsNone(snapshot()[0]["dfly2_arithmetic"])
        self.assertEqual(snapshot()[0]["verification_policy"], "plain-q1")
        with self.assertRaisesRegex(ValueError, "requires k=5"):
            snapshot("--hy4-verify", "batch")
        with self.assertRaisesRegex(ValueError, "invalid DFly2 arithmetic"):
            snapshot("--dfly2-arithmetic", "ordered")
        (pid/"fd/5").unlink()
        with self.assertRaisesRegex(ValueError, "listener"):
            snapshot()

    def check_pid_w22_selectors(self, cwd, args, snapshot):
        q1_field = "q1_expand_kv"
        expert_field = b.ORDERED_EXPERT_FIELD
        receipts = cwd / q1_field
        component_path = receipts / "component.json"
        selection_path = receipts / "selection.json"
        q1_pins = {"manifest_sha256": b.sha(b"manifest"), "cubin_sha256": b.sha(b"different image")}
        expert_pins = dict(q1_pins)
        component_packs = {name: b.file_digest(cwd / "packs" / name / "manifest.json")
                           for name in b.Q1_EXPANSION_COMPONENT_PACKS}
        component_images = {f"{name}/kernel.cubin": b.file_digest(cwd / "packs" / name / "kernel.cubin")
                            for name in ("mla", "mla_fidelity")}
        with (mock.patch.dict(b.Q1_EXPANSION, q1_pins),
              mock.patch.dict(b.ORDERED_EXPERT, expert_pins),
              mock.patch.dict(b.ORDERED_EXPERT_W22, expert_pins),
              mock.patch.dict(b.Q1_EXPANSION_COMPONENT_PACKS, component_packs),
              mock.patch.dict(b.Q1_EXPANSION_COMPONENT_IMAGES, component_images, clear=True)):
            event = {arm: dict(min_ms=ms, max_ms=ms, median_ms=ms) for arm, ms in (("scalar", 2), ("candidate", 1))}
            event["pairs"] = [
                dict(order=["scalar", "candidate"] if i % 2 == 0 else ["candidate", "scalar"],
                     ms=dict(scalar=2, candidate=1)) for i in range(8)
            ]
            cases = {}
            for h, lo, hi in [[32, 64, 64], [64, 64, 64], *b.Q1_EXPANSION_RANGE_ADDITIONS]:
                for n in range(lo, hi + 1):
                    row = dict(heads=h, visible=n, context=n, offset_in_ticket=0, scalar_grid=[n, h, 1],
                               candidate_grid=[(n + 15) // 16, h, 7], passed=True,
                               result_sha256=dict(scalar="a" * 64, candidate="a" * 64))
                    if n in b.Q1_EXPANSION_TIMED:
                        row["events"] = dict(expansion=event, gather_expand_strict_q1=event)
                    cases[f"H{h}-{n}"] = row
            component = dict(format=b.Q1_EXPANSION_RANGE_ABI, fixture_sha256=b.Q1_EXPANSION_FIXTURE,
                             device_executed=True, complete=True, passed=True,
                             artifacts_sha256={**component_packs, "candidate": q1_pins["manifest_sha256"],
                                               "candidate_cubin": q1_pins["cubin_sha256"]},
                             devices={str(i): dict(uuid=f"GPU-{i}0000000-0000-0000-0000-000000000000",
                                                   resources=dict(static_shared=24832, local=0, registers=61,
                                                                  binary_version=80), cases=cases)
                                      for i in range(2)})
            selection = dict(schema=b.Q1_EXPANSION_RANGE_ABI, manifest_sha256=q1_pins["manifest_sha256"],
                             ranges=b.Q1_EXPANSION_RANGE_ADDITIONS)

            def seal(receipt, **changes):
                b.write_json(component_path, receipt)
                b.write_json(selection_path, {**selection, "component_receipt_sha256": b.file_digest(component_path),
                                              **changes})

            seal(component)
            expert_flags = ["--hy4-ordered-expert-prefill-w22", expert_field]
            q1_flags = ["--hy4-q1-expand-kv", q1_field]
            for expert, q1 in itertools.product((False, True), repeat=2):
                flags = ["--hy4-strict-q1", "--pp-overlap-prefill", "--hy4-verify", "serial-q1",
                         *(expert_flags if expert else ()), *(q1_flags if q1 else ())]
                selected, _ = snapshot(*flags)
                b.validate_service(selected, 5)
                b.check_launch_target(b.serving_launch_options([*args, *flags]), selected)
                self.assertEqual(expert_field in selected, expert)
                self.assertEqual(q1_field in selected, q1)
                if expert:
                    self.assertEqual(selected["ordered_expert_prefill_chunk"], 64)
                    wrong = b.serving_launch_options([*args, *flags, "--prefill-chunk", "48"])
                    with self.assertRaisesRegex(ValueError, "chunk disagrees"):
                        b.check_launch_target(wrong, selected)
                if q1:
                    stale = {**selected, "artifacts": {**selected["artifacts"], "mla/kernel.cubin": "f" * 64}}
                    with self.assertRaisesRegex(ValueError, "serving packs"):
                        b.validate_service(stale, 5)
                    sample = dict(response_id="id", prompt_ids_sha256=b.sha(b"prompt"),
                                  completion_tokens=1, output_ids=[1])
                    run = dict(instance_id="test", service=selected)
                    record = dict(schema="hy4-rounds-v1", instance_id="test", k=5, rounds=None,
                                  **sample, **b.target_trace_contract(selected))
                    self.assertEqual(b.decode_trace(record, sample, run), ([1], None))
                    with self.assertRaisesRegex(ValueError, "missing the measured Q1"):
                        b.decode_trace({k: v for k, v in record.items() if k != q1_field}, sample, run)
                    with self.assertRaisesRegex(ValueError, "trace q1_expand_kv differs"):
                        b.decode_trace({**record, q1_field: {**selected[q1_field],
                                       "component_receipt_sha256": "f" * 64}}, sample, run)
            literal, _ = snapshot("--hy4-strict-q1", "--model", expert_flags[0])
            self.assertNotIn(expert_field, literal)
            with self.assertRaisesRegex(ValueError, "ambiguous repeated launch flag"):
                snapshot("--hy4-strict-q1", *expert_flags, *expert_flags)
            with self.assertRaisesRegex(ValueError, "requires ordered multirow"):
                snapshot("--hy4-strict-q1", *expert_flags, "--prefill-chunk", "1")
            with self.assertRaisesRegex(ValueError, "requires native strict Q1"):
                snapshot(*q1_flags)
            for changes, message in (({"ranges": selection["ranges"][:-1]}, "pins differ"),
                                     ({"component_receipt_sha256": "0" * 64}, "pins differ")):
                seal(component, **changes)
                with self.assertRaisesRegex(ValueError, message):
                    snapshot("--hy4-strict-q1", *q1_flags)
            for changes, message in (({"device_executed": False}, "invalid measured"),
                                     ({"devices": {"0": component["devices"]["0"]}}, "invalid measured"),
                                     ({"artifacts_sha256": {}}, "invalid measured")):
                seal({**component, **changes})
                with self.assertRaisesRegex(ValueError, message):
                    snapshot("--hy4-strict-q1", *q1_flags)
            for change, message in (({"candidate_grid": [1, 64, 7]}, "geometry"),
                                    ({"events": {"expansion": event}}, "timing scopes"),
                                    ({"events": {scope: {**event, "candidate": {**event["candidate"], "median_ms": 9}}
                                                 for scope in ("expansion", "gather_expand_strict_q1")}},
                                     "timing summary")):
                row = cases["H64-209"]
                cases["H64-209"] = {**row, **change}
                seal(component)
                with self.assertRaisesRegex(ValueError, message):
                    snapshot("--hy4-strict-q1", *q1_flags)
                cases["H64-209"] = row
            seal(component)
            with component_path.open("ab") as f:
                f.write(b"\n")
            with self.assertRaisesRegex(ValueError, "pins differ"):
                snapshot("--hy4-strict-q1", *q1_flags)

    def test_sampled_target_policy_uses_execution_support_independently_of_draft(self):
        raw = self.collect(cell="decode-math-t06")[1]
        rows = [trace_row(s,raw) for s in b.sample_iter(raw)]
        trace = self.directory/"sampling.jsonl"

        def result():
            trace.write_text("".join(json.dumps(row)+"\n" for row in rows))
            b.enrich(raw,trace,None)
            return b.summarize_run(raw)["summary"]["decode-math-t06"]

        observed=result()
        self.assertTrue(observed["measurement_qualified"])
        self.assertEqual(observed["model_card_sampling"]["target_top_k_observed"],[120832])
        self.assertEqual(observed["model_card_sampling"]["draft_top_k_observed"],[64])
        rows[0]["sampling"]["target_top_k_effective"]=64
        bounded=result()
        self.assertFalse(bounded["model_card_sampling"]["target_policy_qualified"])
        self.assertFalse(bounded["measurement_qualified"])
        self.assertEqual(bounded["aggregate_end_to_end_tok_s"],observed["aggregate_end_to_end_tok_s"])
        rows[0]["sampling"]["target_top_k_effective"]=b.VOCAB
        rows[0]["sampling"]["presence_penalty"]=0.5
        sample=next(b.sample_iter(raw))
        sample["parameters"]["presence_penalty"]=0.5
        self.assertFalse(result()["model_card_sampling"]["target_policy_qualified"])
        del sample["parameters"]["presence_penalty"]
        for row in rows:
            del row["sampling"]
        legacy=result()
        self.assertFalse(legacy["model_card_sampling"]["target_policy_qualified"])
        self.assertIn("request-linked effective target sampling policy",legacy["missing"])
        self.assertEqual(legacy["model_card_sampling"]["target_top_k_observed"],[])
        self.assertEqual(legacy["completed_streams"],6)

    def test_trace_mode_flags_must_agree_with_the_frozen_launch(self):
        self.server.frozen.update(fidelity=True, tiled_prefill=False, dfly2_arithmetic="tensor-core", nvtx=True)
        b.write_json(self.frozen, self.server.frozen)
        raw = self.collect()[1]
        rows = [trace_row(s, raw) for s in b.sample_iter(raw)]
        path = self.directory/"modes.jsonl"

        def write_modes(**flags):
            path.write_text("".join(json.dumps({**row, **flags})+"\n" for row in rows))

        flags = {"arithmetic":"ordered-fidelity", "tiled_prefill":False, "dfly2_arithmetic":"tensor-core", "nvtx_enabled":True}
        write_modes(**flags)
        b.enrich(raw, path, None)
        self.assertEqual(raw["trace_conditions"], flags)
        for field, val in (("arithmetic", "native"), ("tiled_prefill", True), ("tiled_prefill", 0),
                           ("dfly2_arithmetic", "ordered"), ("nvtx_enabled", False)):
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
        raw["service"]["ordered_prefill"] = True
        qualified = {**flags, "ordered_prefill": True, "ordered_prefill_pack": b.ORDERED_PREFILL}
        write_modes(**qualified)
        b.enrich(raw, path, None)
        self.assertEqual(raw["trace_conditions"], qualified)
        for bad in (flags, {**qualified, "ordered_prefill": False}, {**qualified, "ordered_prefill_pack": None}):
            write_modes(**bad)
            with self.assertRaisesRegex(ValueError, "trace ordered"):
                b.enrich(raw, path, None)

    def test_enrich_binds_selected_kernels_to_each_request(self):
        service = dict(k=0, verification_policy="plain-q1", fidelity=True, strict_q1=True,
                       tiled_prefill=False, artifacts=b.direct_q1_artifacts())
        for field, (pins, image, selector) in b.TARGET_SELECTIONS.items():
            if field == b.ORDERED_IHC_FIELD:
                service[field] = dict(pins)
                service["artifacts"].update({f"{field}/manifest.json": pins["manifest_sha256"],
                                             f"{field}/{image}": pins["cubin_sha256"]})
            if selector is None:
                continue
            service[field] = {**pins, selector: b.sha(field.encode()), "extra_tensor_workspace_bytes_per_rank": [0, 0]}
            service["artifacts"].update({f"{field}/manifest.json": pins["manifest_sha256"],
                                         f"{field}/{image}": pins["cubin_sha256"],
                                         f"{field}/{selector}": service[field][selector]})
        service["ordered_projection_prefill"]["shapes"] = [{"m": 32, "n": 1024, "k": 3072, "fp8": False}]
        service["q1_expand_kv"]["visible_ranges_by_heads"] = [[32, 32, 64]]
        q1_field = "ordered_projection_q1"
        service[q1_field] = b.ordered_q1_projection_identity()
        service["artifacts"][f"{q1_field}/selection_sha256"] = service[q1_field]["selection_sha256"]
        for change in ({"selection_sha256": "0" * 64}, {"shapes": service[q1_field]["shapes"][:-1]}):
            with self.assertRaisesRegex(ValueError, q1_field):
                b.target_trace_contract({**service, q1_field: {**service[q1_field], **change}})
        samples = [dict(response_id=rid, prompt_ids_sha256=b.sha(rid.encode()), completion_tokens=1, output_ids=[40])
                   for rid in ("one", "two")]
        run = {"instance_id": "test-worker", "service": service, "cells": [{"waves": [{"samples": samples}]}]}
        rows = [dict(schema="hy4-rounds-v1", instance_id=run["instance_id"], k=0, rounds=None,
                     **sample, **b.target_trace_contract(service)) for sample in samples]
        path = self.directory / "selected-kernels.jsonl"

        def enrich():
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            b.enrich(run, path, None)

        enrich()
        for sample in samples:
            self.assertEqual(sample["target_mode_trace_sha256"], run["trace_sha256"])
        for field, (_, _, selector) in b.TARGET_SELECTIONS.items():
            if selector is None and field != b.ORDERED_IHC_FIELD:
                continue
            with self.subTest(field=field):
                self.assertEqual(run["trace_conditions"][field], service[field])
                selected = rows[0].pop(field)
                enrich()
                self.assertFalse(samples[0]["target_mode_complete"])
                self.assertNotIn("target_mode_trace_sha256", samples[0])
                self.assertTrue(samples[1]["target_mode_complete"])
                rows[0][field] = {**selected, (selector or "cubin_sha256"): "0" * 64}
                with self.assertRaisesRegex(ValueError, field):
                    enrich()
                rows[0][field] = selected
                run["service"] = {key: value for key, value in service.items() if key != field}
                with self.assertRaisesRegex(ValueError, field):
                    enrich()
                run["service"] = service
                enrich()

    def test_correction_graph_trace_distinguishes_fallback_from_replay(self):
        field, active = b.GRAPH_FIELD, b.GRAPH_ACTIVE
        graph = b.CORRECTION_GRAPH
        service = dict(k=5, verification_policy="serial-q1", fidelity=True, tiled_prefill=False, strict_q1=True,
                       dfly2_arithmetic="ordered", manifests={"dfly2": graph["dfly_manifest_sha256"]},
                       artifacts={**b.direct_q1_artifacts(), "dfly2_cubin": graph["dfly_cubin_sha256"]},
                       **{field: graph})
        sample = dict(response_id="stream", prompt_ids_sha256=b.sha(b"prompt"), completion_tokens=1, output_ids=[40])
        run = {"instance_id": "worker", "service": service, "cells": [{"waves": [{"samples": [sample]}]}]}
        row = dict(schema="hy4-rounds-v1", instance_id="worker", k=5, rounds=None,
                   **sample, **b.target_trace_contract(service))
        trace = self.directory / "correction.jsonl"
        for mode in (True, False, None):
            if mode is None:
                del row[active]
            else:
                row[active] = mode
            trace.write_text(json.dumps(row) + "\n")
            b.enrich(run, trace, None)
            self.assertIs(sample["target_mode_complete"], mode is True)
        row[active] = True
        service.pop(field)
        with self.assertRaisesRegex(ValueError, field):
            b.decode_trace(row, sample, run)
        del row[field]
        with self.assertRaisesRegex(ValueError, "unexpected active"):
            b.decode_trace(row, sample, run)
        with self.assertRaisesRegex(ValueError, "selection disagrees with launch"):
            b.check_launch_target({b.GRAPH_FLAG: True}, service)

    def test_raw_collection_accepts_selected_experts_before_trace_join(self):
        field = b.ORDERED_EXPERT_FIELD
        service = self.server.frozen
        service.update(fidelity=True, tiled_prefill=False)
        service[field] = {**b.ORDERED_EXPERT, "extra_tensor_workspace_bytes_per_rank": [0, 0]}
        service["artifacts"] = {
            f"{field}/manifest.json": b.ORDERED_EXPERT["manifest_sha256"],
            f"{field}/ordered.cubin": b.ORDERED_EXPERT["cubin_sha256"],
        }
        b.write_json(self.frozen, service)
        rc, run = self.collect()
        self.assertEqual(rc, 0)
        cell = run["summary"]["decode-math-greedy"]
        self.assertEqual(cell["completed_streams"], 6)
        self.assertEqual(cell["errors"], [])
        self.assertIn("request-linked ordered expert dispatch counts", cell["missing"])
        self.assertFalse(run["measurement_qualified"])

        conditions = b.target_trace_contract(service)
        with self.assertRaisesRegex(ValueError, "without dispatch evidence"):
            self.analyze(run, trace_fields=conditions)
        checked = self.analyze(run, trace_fields={**conditions, b.ORDERED_EXPERT_DISPATCHES: []})
        self.assertTrue(checked["measurement_qualified"])

    def test_raw_collection_accepts_selected_index_scores_before_trace_join(self):
        field = b.INDEX_SCORE_FIELD
        pins, image, _ = b.TARGET_SELECTIONS[field]
        service = self.server.frozen
        service.update(ordered_prefill=True, fidelity=True, tiled_prefill=False)
        service[field] = pins
        service["artifacts"] = {**b.INDEX_SCORE_CONTROLS, **b.pack_artifacts(b.ORDERED_PREFILL, "prefill"),
                                f"{field}/manifest.json": pins["manifest_sha256"],
                                f"{field}/{image}": pins["cubin_sha256"]}
        b.write_json(self.frozen, service)
        rc, run = self.collect(cell="cold-32")
        self.assertEqual(rc, 0)
        cell = run["summary"]["cold-32"]
        self.assertEqual(cell["errors"], [])
        self.assertIn("request-linked IndexPool scorer dispatch counts", cell["missing"])
        self.assertFalse(run["measurement_qualified"])
        conditions = b.target_trace_contract(service)
        zeros = [{"w8": 0, "candidate": 0}] * 2
        forwards = [{"ticket": 1, "past": 0, "rows": 32, "index_scores_by_rank": zeros}]
        checked = self.analyze(run, trace_fields={**conditions, "prefill_forwards": forwards})
        self.assertTrue(checked["measurement_qualified"])
        for sample in b.sample_iter(checked):
            self.assertEqual(sample["trace"]["index_scores_by_rank"], zeros)
        with self.assertRaisesRegex(ValueError, "do not cover the prompt suffix"):
            self.analyze(run, trace_fields={**conditions, "prefill_forwards": []})
        del conditions[field]
        with self.assertRaisesRegex(ValueError, "trace index score release differs"):
            self.analyze(run, trace_fields={**conditions, "prefill_forwards": forwards})

    def test_collect_and_analyze_w22_dispatches_for_cold32_and_14k_at_each_split(self):
        field, dispatch = b.ORDERED_EXPERT_FIELD, b.ORDERED_EXPERT_DISPATCHES
        pins = b.ORDERED_EXPERT_W22
        service = self.server.frozen
        service.update(fidelity=True, tiled_prefill=False, ordered_expert_prefill_chunk=64)
        service[field] = {**pins, "extra_tensor_workspace_bytes_per_rank": [0, 0]}
        service["artifacts"] = {f"{field}/manifest.json": pins["manifest_sha256"],
                                f"{field}/ordered.cubin": pins["cubin_sha256"]}
        for split in (21, 22, 23):
            for cell, widths in (("cold-32", [32]), ("needle-14000-50", [64] * 218 + [48])):
                with self.subTest(split=split, cell=cell):
                    service["pp_split"] = split
                    b.write_json(self.frozen, service)
                    tag = f"w22-{split}-{cell}"
                    rc, raw = self.collect(cell=cell, tag=tag)
                    self.assertEqual(rc, 0)
                    self.assertFalse(raw["measurement_qualified"])
                    self.assertIn("request-linked ordered expert dispatch counts", raw["summary"][cell]["missing"])
                    counts = [3 * (split - 1), 3 * (42 - split)]
                    forwards, past = [], 0
                    for width in widths:
                        forwards.append(dict(past=past, rows=width, launches_by_rank=counts.copy()))
                        past += width
                    observed = [{"rows": w, "launches_by_rank": [n * widths.count(w) for n in counts]}
                                for w in sorted(set(widths))]
                    rows, oracle = [], {"schema": "hy4-greedy-reference-v1", "checkpoint": [b.MODEL, b.REVISION],
                                        "tokenizer": [b.TOKENIZER, b.TOKENIZER_REV], "target_head": "native-bf16",
                                        "source": "independent fixture", "cases": {}}
                    for sample in b.sample_iter(raw):
                        self.assertEqual((sample["input_tokens"], sample["cached_tokens"]), (past, 0))
                        rows.append({**trace_row(sample, raw), **b.target_trace_contract(service),
                                     "prefill_forwards": forwards, "prefill_step_rows": widths, dispatch: observed})
                        oracle["cases"][sample["reference_key"]] = sample["output_ids"]
                    trace, ref, result = [self.directory / f"{tag}-{name}" for name in ("trace", "ref", "result")]
                    b.write_json(ref, oracle)
                    command = ["--analyze", str(self.directory / f"{tag}.json"), "--trace", str(trace),
                               "--reference", str(ref), "--output", str(result)]

                    def analyze(changed):
                        trace.write_text("".join(json.dumps(row) + "\n" for row in changed))
                        return b.main(command)

                    self.assertEqual(analyze(rows), 0)
                    checked = b.read_json(result)
                    self.assertTrue(checked["measurement_qualified"])
                    for sample in b.sample_iter(checked):
                        self.assertEqual(sample[dispatch], observed)
                        self.assertEqual(sample["prefill_forwards"], forwards)
                    original = rows[0]
                    for change in ({dispatch: observed[1:]}, {"prefill_forwards": forwards[:-1]},
                                   {"prefill_step_rows": widths[:-1]},
                                   {"prefill_forwards": [*forwards[:-1], {**forwards[-1], "launches_by_rank": [0, 0]}]}):
                        with contextlib.redirect_stderr(io.StringIO()) as errors:
                            self.assertEqual(analyze([{**original, **change}, *rows[1:]]), 1)
                        self.assertIn("ordered expert dispatch", errors.getvalue())

    def test_enrich_distinguishes_ordered_expert_selection_from_dispatch_by_request(self):
        field, dispatches = b.ORDERED_EXPERT_FIELD, b.ORDERED_EXPERT_DISPATCHES
        pins = b.ORDERED_EXPERT
        identity = {"extra_tensor_workspace_bytes_per_rank": [0, 0], **pins}
        service = dict(k=0, verification_policy="plain-q1", fidelity=True, tiled_prefill=False,
                       artifacts={f"{field}/manifest.json": pins["manifest_sha256"],
                                  f"{field}/ordered.cubin": pins["cubin_sha256"]}, **{field: identity})
        samples = [dict(response_id=rid, prompt_ids_sha256=b.sha(rid.encode()), completion_tokens=1,
                        input_tokens=width, cached_tokens=0, output_ids=[40])
                   for rid, width in (("full", 64), ("fallback", 32))]
        run = {"instance_id": "test-worker", "service": service, "cells": [{"waves": [{"samples": samples}]}]}
        rows = [dict(schema="hy4-rounds-v1", instance_id=run["instance_id"], k=0, rounds=None,
                     **sample, **b.target_trace_contract(service)) for sample in samples]
        path = self.directory / "expert-dispatches.jsonl"

        def enrich():
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            b.enrich(run, path, None)

        good = [{"rows": 64, "launches_by_rank": [63, 60]}]
        rows[0][dispatches] = good
        rows[1][dispatches] = []
        enrich()
        self.assertEqual(run["trace_conditions"][field], identity)
        self.assertEqual(samples[0][dispatches], good)
        self.assertEqual(samples[1][dispatches], [])
        self.assertTrue(all(sample["target_mode_complete"] for sample in samples))
        for bad in ([{"rows": 32, "launches_by_rank": [63, 60]}],
                    [{"rows": 64, "launches_by_rank": [63, 120]}],
                    [{"rows": 64, "launches_by_rank": [126, 120]}], None):
            rows[0][dispatches] = bad
            with self.assertRaisesRegex(ValueError, "ordered expert dispatch"):
                enrich()
        del rows[0][dispatches]
        with self.assertRaisesRegex(ValueError, "without dispatch evidence"):
            enrich()
        rows[0][dispatches] = good
        rows[0][field] = {**identity, "qualified_rows": [32, 36, 45, 64]}
        with self.assertRaisesRegex(ValueError, field):
            enrich()
        del rows[0][field], rows[1][field], service[field]
        service["artifacts"] = {}
        with self.assertRaisesRegex(ValueError, "invalid ordered expert dispatch"):
            enrich()
        rows[0][dispatches] = []
        enrich()
        self.assertEqual(samples[0][dispatches], [])
        del rows[0][dispatches], rows[1][dispatches]
        enrich()
        self.assertNotIn(dispatches, samples[0])

    def test_target_head_joins_only_the_authenticated_normal_selection(self):
        field, pins = b.ORDERED_HEAD_FIELD, b.ORDERED_HEAD
        identity = {**pins, "extra_tensor_workspace_bytes_per_rank": [0, 0]}
        artifacts = {f"{field}/manifest.json": pins["manifest_sha256"],
                     f"{field}/head.cubin": pins["cubin_sha256"]}
        service = dict(k=0, fidelity=True, tiled_prefill=False, verification_policy="plain-q1",
                       artifacts=artifacts, **{field: identity})
        contract = b.target_trace_contract(service)
        self.assertTrue(b.trace_has_contract(contract, contract))
        for witness in (None, {**identity, "logical_mnk": [36, 120832, 3072]}):
            row = {**contract, field: witness}
            self.assertFalse(b.trace_has_contract(row, contract))
        for policy in ("batch", "independent-q1"):
            with self.assertRaisesRegex(ValueError, field):
                b.target_trace_contract({**service, "k": 5, "verification_policy": policy})
        with self.assertRaisesRegex(ValueError, field):
            b.target_trace_contract({**service, "artifacts": {}})
        with self.assertRaisesRegex(ValueError, field):
            b.target_trace_contract({**service, field: None})
        self.assertEqual(b.target_trace_contract({**service, "k": 5,
                                                 "verification_policy": "serial-q1"})[field], identity)

    def test_offline_analysis_verifies_the_compiled_singleton_selector(self):
        rc, run = self.collect()
        self.assertEqual(rc, 0)
        field = "ordered_projection_q1"
        identity = b.ordered_q1_projection_identity()
        service = run["service"]
        service.update(fidelity=True, tiled_prefill=False, verification_policy="serial-q1")
        service[field] = identity
        service.setdefault("artifacts", {}).update({f"{field}/manifest.json": identity["manifest_sha256"],
                                                   f"{field}/projection.cubin": identity["cubin_sha256"],
                                                   f"{field}/selection_sha256": identity["selection_sha256"]})
        b.summarize_run(run)
        service[field] = {**identity, "shapes": identity["shapes"][:-1]}
        with self.assertRaisesRegex(ValueError, field):
            b.summarize_run(run)

    def test_pack32_receiver_checks_each_physical_forward_and_accepts_legacy_off(self):
        for split in (21, 22, 23):
            for k, policy, widths, output, proposed in (
                (0, "plain-q1", [1], [7, 8], []),
                (5, "serial-q1", [1, 1], [7, 8, 9], [8, 10, 11, 12, 13]),
            ):
                pins, image, _ = b.TARGET_SELECTIONS[b.PACK32_FIELD]
                service = dict(k=k, fidelity=True, tiled_prefill=False, verification_policy=policy, pp_split=split)
                sample = dict(response_id="test-id", prompt_ids_sha256=b.ids_digest([42]),
                              output_ids=output, completion_tokens=len(output))
                row = dict(schema="hy4-rounds-v1", instance_id="test", k=k, pp_split=split,
                           expert_scope="request", verification_policy=policy, prefill_output_ids=output[:1],
                           rounds=[dict(index=0, round_id="test-id/0", proposed_ids=proposed,
                                        emitted_ids=output[1:], accepted=len(widths)-1, verify_rows=len(widths),
                                        target_forward_count=len(widths), target_forward_rows=widths,
                                        verification_policy=policy, elapsed_ms=1.0)], **sample)
                run = dict(instance_id="test", service=service)
                self.assertNotIn(b.PACK32_DISPATCHES, b.decode_trace(row, sample, run)[1])
                explicit_off = {**row, b.PACK32_FIELD: None, b.PACK32_DISPATCHES: [0, 0]}
                self.assertEqual(b.decode_trace(explicit_off, sample, run)[1][b.PACK32_DISPATCHES], [0, 0])
                counts = [3 * (split-1), 3 * (42-split)]
                step = row["rounds"][0] | {b.PACK32_FORWARDS: [counts] * len(widths)}
                totals = [v * len(widths) for v in counts]
                with self.assertRaisesRegex(ValueError, "Pack32 launches"):
                    b.decode_trace({**row, "rounds": [step]}, sample, run)
                service[b.PACK32_FIELD] = {**pins, "extra_tensor_workspace_bytes_per_rank": [0, 0]}
                service["artifacts"] = {f"{b.PACK32_FIELD}/manifest.json": pins["manifest_sha256"],
                                        f"{b.PACK32_FIELD}/{image}": pins["cubin_sha256"],
                                        "moe/fidelity.cubin": pins["w9_fidelity_cubin_sha256"]}
                measured = {**row, **b.target_trace_contract(service), "rounds": [step], b.PACK32_DISPATCHES: totals}
                _, summary = b.decode_trace(measured, sample, run)
                self.assertEqual(summary[b.PACK32_DISPATCHES], totals)
                self.assertEqual(summary["rounds"][0][b.PACK32_FORWARDS], [counts] * len(widths))
                witness = self.directory / "pack32-joined.jsonl"
                joined = {**run, "cells": [{"waves": [{"samples": [sample]}]}]}
                witness.write_text(json.dumps(measured) + "\n")
                b.enrich(joined, witness, None)
                self.assertTrue(sample["target_mode_complete"])
                self.assertEqual(sample["singleton_selector_states"], {b.PACK32_FIELD: "selected"})
                self.assertEqual(sample["trace"][b.PACK32_DISPATCHES], totals)
                missing_identity = {key: v for key, v in measured.items() if key != b.PACK32_FIELD}
                witness.write_text(json.dumps(missing_identity) + "\n")
                b.enrich(joined, witness, None)
                self.assertFalse(sample["target_mode_complete"])
                for changed in (
                    {b.PACK32_DISPATCHES: counts[::-1]},
                    {"rounds": [step | {b.PACK32_FORWARDS: [counts[::-1]] * len(widths)}]},
                    {"rounds": [step | {b.PACK32_FORWARDS: None}]},
                    {"rounds": [step | {"target_forward_rows": [2]}]},
                ):
                    with self.assertRaisesRegex(ValueError, "Pack32"):
                        b.decode_trace({**measured, **changed}, sample, run)

    def test_offline_analysis_joins_target_and_draft_selectors_to_the_same_request(self):
        _, run = self.collect()
        service = run["service"]
        service.update(fidelity=True, strict_q1=True, dfly2_arithmetic="ordered", tiled_prefill=False,
                       verification_policy="serial-q1", nvtx=False)
        for field in (b.ORDERED_HEAD_FIELD, b.ORDERED_IHC_FIELD):
            pins, image, _ = b.TARGET_SELECTIONS[field]
            service[field] = {"extra_tensor_workspace_bytes_per_rank": [0, 0], **pins}
            service.setdefault("artifacts", {}).update({f"{field}/manifest.json": pins["manifest_sha256"],
                                                        f"{field}/{image}": pins["cubin_sha256"]})
        field = b.PROPOSAL_HEAD_FIELD
        identity = service[field] = {**b.PROPOSAL_HEAD, "qualification_sha256": "c" * 64}
        service["manifests"]["dfly2"] = identity["dfly_manifest_sha256"]
        service["artifacts"].update({**b.direct_q1_artifacts(), "dfly2_cubin": identity["dfly_cubin_sha256"],
                                     f"{field}/manifest.json": identity["manifest_sha256"],
                                     f"{field}/head.cubin": identity["cubin_sha256"],
                                     f"{field}/{b.PROPOSAL_PROOF_FILE}": identity["qualification_sha256"]})
        selectors = tuple(field for field in b.SINGLETON_SELECTIONS if field in service)
        rows = [{**trace_row(s, run), **b.target_trace_contract(service), "nvtx_enabled": False}
                for s in b.sample_iter(run)]
        raw, trace, report = (self.directory / name for name in ("combined.json", "combined.jsonl", "report.json"))
        run["service_sha256"] = b.digest(service)
        raw.write_text(json.dumps(run))

        def analyze():
            trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
            return b.main(["--analyze", str(raw), "--trace", str(trace), "--output", str(report)])

        self.assertEqual(analyze(), 1)
        analyzed = json.loads(report.read_text())
        self.assertFalse(analyzed["measurement_qualified"])
        for field in selectors:
            self.assertEqual(analyzed["trace_conditions"][field], service[field])
        for sample in b.sample_iter(analyzed):
            self.assertTrue(sample["target_mode_complete"])
            self.assertEqual(sample["singleton_selector_states"], dict.fromkeys(selectors, "selected"))
        report.unlink()
        for field in selectors:
            del rows[0][field]
            self.assertEqual(analyze(), 1)
            incomplete = b.read_json(report)
            samples = list(b.sample_iter(incomplete))
            self.assertEqual(samples[0]["singleton_selector_states"][field], "missing")
            self.assertFalse(samples[0]["target_mode_complete"])
            self.assertTrue(samples[1]["target_mode_complete"])
            self.assertNotIn("target_mode_trace_sha256", samples[0])
            report.unlink()
            for state, observed in (("changed", {**service[field], "cubin_sha256": "0" * 64}), ("disabled", None)):
                rows[0][field] = observed
                with contextlib.redirect_stderr(io.StringIO()) as stderr:
                    self.assertEqual(analyze(), 1)
                self.assertIn(field, stderr.getvalue())
                self.assertIn(state, stderr.getvalue())
                self.assertFalse(report.exists())
            rows[0][field] = service[field]

    def test_dfly_proposal_proof_matches_launch_digest_and_physical_draft(self):
        field, pins = b.PROPOSAL_HEAD_FIELD, b.PROPOSAL_HEAD
        proof = {"schema": "hy4-dfly-proposal-head-qualification/v1", "physical_component_passed": True,
                 "candidate_cubin_sha256": pins["cubin_sha256"], "baseline_ptx_sha256": pins["baseline_ptx_sha256"],
                 "dfly_manifest_sha256": pins["dfly_manifest_sha256"], "dfly_cubin_sha256": pins["dfly_cubin_sha256"],
                 "raw_words_per_card": 15 * b.VOCAB, "sampler_modes": ["greedy", "seeded_shortlist", "seeded_wide"],
                 "card_uuids": ["GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", "GPU-bbbbbbbb-BBBB-bbbb-bbbb-bbbbbbbbbbbb"]}
        proof_path = self.directory / b.PROPOSAL_PROOF_FILE
        images = {"manifest.json": pins["manifest_sha256"], "head.cubin": pins["cubin_sha256"]}
        with mock.patch.object(b, "file_digest", side_effect=lambda path: images[path.name]):
            for key, value in ((None, None), ("physical_component_passed", False), ("raw_words_per_card", b.VOCAB),
                               ("dfly_cubin_sha256", "0"*64), ("card_uuids", [proof["card_uuids"][0]]*2),
                               ("card_uuids", [proof["card_uuids"][0], proof["card_uuids"][0].upper()]),
                               ("card_uuids", [proof["card_uuids"][0], "GPU-" + "g"*36])):
                body = proof if key is None else {**proof, key: value}
                proof_path.write_text(json.dumps(body))
                pin = b.sha(proof_path.read_bytes())
                if key is not None:
                    with self.subTest(key=key), self.assertRaisesRegex(ValueError, "qualification"):
                        b.selected_proposal_head(self.directory, pin, {})
                    continue
                artifacts = {}
                identity = b.selected_proposal_head(self.directory, pin.upper(), artifacts)
                self.assertEqual(identity, {**pins, "qualification_sha256": pin})
                self.assertEqual(artifacts[f"{field}/{b.PROPOSAL_PROOF_FILE}"], pin)
                service = {field: identity, "k": 5, "fidelity": True, "strict_q1": True, "dfly2_arithmetic": "ordered"}
                opts = {b.PROPOSAL_HEAD_FLAG: "--head-dir", b.PROPOSAL_PROOF_FLAG: pin.upper(), "--hy4-strict-q1": None,
                        "--dfly2-manifest-sha256": pins["dfly_manifest_sha256"], "--dfly2-cubin-sha256": pins["dfly_cubin_sha256"]}
                b.check_launch_target(opts, service)
                for flag in (b.PROPOSAL_PROOF_FLAG, "--dfly2-manifest-sha256", "--dfly2-cubin-sha256"):
                    with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "launch digest"):
                        b.check_launch_target({**opts, flag: "0"*64}, service)
                with self.assertRaisesRegex(ValueError, "native launch"):
                    b.check_launch_target(opts, {**service, field: None})
                with self.assertRaisesRegex(ValueError, "launch digest"):
                    b.selected_proposal_head(self.directory, "0"*64, {})
            proof_path.unlink()
            with self.assertRaises(FileNotFoundError):
                b.selected_proposal_head(self.directory, pin, {})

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

    def test_reuse_kv_prefill_freezes_both_loaded_packs_and_binds_each_request(self):
        artifacts = {**b.pack_artifacts(b.ORDERED_PREFILL, "prefill"), **b.pack_artifacts(b.REUSE_KV_PREFILL, "reuse-kv")}
        phases = {"version": "hy4-text-rope-cache/v1", "sha256": "a" * 64}
        artifacts["rope_phase_cache"] = phases["sha256"]
        self.server.frozen.update(verification_policy="batch", fidelity=True, ordered_prefill=True, reuse_kv_prefill=True,
                                  tiled_prefill=False, rope_phase_cache=phases, artifacts=artifacts)
        b.write_json(self.frozen, self.server.frozen)
        raw = self.collect()[1]
        self.assertIsNotNone(raw)
        samples = list(b.sample_iter(raw))
        path = self.directory / "reuse.jsonl"
        contract = b.target_trace_contract(raw["service"])
        rows = [{**trace_row(s, raw), **contract} for s in samples]
        for row in rows:
            for step in row["rounds"]:
                step.update(verification_policy="batch", target_forward_rows=[step["verify_rows"]])
        def analyze():
            path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            b.enrich(raw, path, None)
        analyze()
        self.assertTrue(all(s["target_mode_trace_sha256"] == raw["trace_sha256"] for s in samples))
        del rows[0]["rope_phase_cache"]
        analyze()
        self.assertEqual(sum(s["target_mode_complete"] for s in samples), 5)
        rows[0]["rope_phase_cache"] = {**phases, "sha256": "b" * 64}
        with self.assertRaisesRegex(ValueError, "rope_phase_cache"):
            analyze()
        rows[0]["rope_phase_cache"] = phases
        del rows[0]["reuse_kv_prefill_pack"]
        analyze()
        self.assertNotIn("target_mode_trace_sha256", samples[0])
        self.assertEqual(sum(s["target_mode_complete"] for s in samples), 5)
        cell = b.summarize_run(raw)["summary"]["decode-math-greedy"]
        self.assertIn("request-linked verification policy, target arithmetic and enabled pack pins", cell["missing"])
        rows[0]["reuse_kv_prefill_pack"] = b.ORDERED_PREFILL
        with self.assertRaisesRegex(ValueError, "reuse_kv_prefill_pack"):
            analyze()

    def test_packed_consumer_binds_the_release_to_actual_public_benchmark_tickets(self):
        field, calls = b.PACKED_CONSUMER_FIELD, b.PACKED_CONSUMER_CALLS
        identity = {**b.PACKED_CONSUMER, "extra_tensor_workspace_bytes_per_rank": [0, 0]}
        service = self.server.frozen
        service.update(verification_policy="batch", fidelity=True, ordered_prefill=True,
                       reuse_kv_prefill=True, tiled_prefill=False)
        service[field] = identity
        service["artifacts"] = {
            **b.pack_artifacts(b.ORDERED_PREFILL, "prefill"),
            **b.pack_artifacts(b.REUSE_KV_PREFILL, "reuse-kv"),
            f"{field}/manifest.json": identity["manifest_sha256"],
            f"{field}/packed.cubin": identity["cubin_sha256"],
        }
        b.write_json(self.frozen, service)
        with self.assertRaisesRegex(ValueError, "missing|disagrees"):
            b.check_launch_target({}, service)
        for cell, widths, total in (("cold-32", [32], [0, 0]),
                                    ("needle-14000-50", [64] * 218 + [48], [228, 180])):
            rc, run = self.collect(cell=cell, tag=f"packed-{cell}")
            self.assertEqual(rc, 0)
            self.assertIn("request-linked packed consumer launch counts", run["summary"][cell]["missing"])
            forwards, past = [], 0
            for index, width in enumerate(widths):
                counts = {8128: [86, 70], 13952: [142, 110]}.get(past, [0, 0])
                forwards.append(dict(ticket=index + 1, past=past, rows=width, **{calls: counts}))
                past += width
            sample = next(b.sample_iter(run))
            row = {**trace_row(sample, run), **b.target_trace_contract(service), "prefill_forwards": forwards}
            for step in row["rounds"]:
                step.update(verification_policy="batch", target_forward_rows=[step["verify_rows"]])
            self.assertEqual(b.decode_trace(row, sample, run)[1][calls], total)
            with self.assertRaisesRegex(ValueError, "launch counts"):
                b.decode_trace({**row, "prefill_forwards": [{**forwards[0], calls: [1, 0]}, *forwards[1:]]},
                               sample, run)
            with self.assertRaisesRegex(ValueError, "cover the prompt suffix"):
                b.decode_trace({**row, "prefill_forwards": forwards[:-1]}, sample, run)
            with self.assertRaisesRegex(ValueError, "differs from frozen"):
                b.decode_trace({**row, field: {**identity, "handback_sha256": "0" * 64}}, sample, run)

            rows = []
            for sample in b.sample_iter(run):
                row = trace_row(sample, run) | b.target_trace_contract(service)
                row["prefill_forwards"] = copy.deepcopy(forwards)
                for step in row["rounds"]:
                    step.update(verification_policy="batch", target_forward_rows=[step["verify_rows"]])
                sample["greedy_id_parity"] = True
                rows.append(row)
            trace_path = self.directory / "packed.jsonl"
            report_path = self.directory / "packed-output.json"
            raw_path = self.directory / f"packed-{cell}.json"
            b.write_json(raw_path, run)

            def analyze(expected_exit):
                trace_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                self.assertEqual(b.main(["--analyze", str(raw_path), "--trace", str(trace_path),
                                         "--output", str(report_path)]), expected_exit)
                report = b.read_json(report_path)
                self.assertTrue(all(s.get("trace") and s["output_ids"] for s in b.sample_iter(report)))
                return report["summary"][cell]["packed_consumer_coverage"], report

            state = "selected" if any(total) else "fallback"
            counts, _ = analyze(int(state != "selected"))
            self.assertEqual(counts[state], len(rows))
            del rows[-1]["prefill_forwards"][-1][calls]
            counts, report = analyze(1)
            self.assertEqual(counts[state], len(rows) - 1)
            self.assertEqual(counts["insufficient"], 1)
            self.assertIsNone(report["summary"][cell]["aggregate_end_to_end_tok_s"])
            self.assertEqual([s["trace"]["packed_consumer_coverage"]["state"] for s in b.sample_iter(report)],
                             [state] * (len(rows) - 1) + ["insufficient"])

    def test_disabled_packed_trace_keeps_valid_requests_when_one_ticket_lacks_counters(self):
        calls = b.PACKED_CONSUMER_CALLS
        service = self.server.frozen
        service.update(verification_policy="batch", fidelity=True, ordered_prefill=True,
                       reuse_kv_prefill=True, tiled_prefill=False,
                       artifacts={**b.pack_artifacts(b.ORDERED_PREFILL, "prefill"),
                                  **b.pack_artifacts(b.REUSE_KV_PREFILL, "reuse-kv")})
        b.write_json(self.frozen, service)
        cell = "needle-14000-50"
        rc, run = self.collect(cell=cell, tag="disabled-packed")
        self.assertEqual(rc, 0)
        rows = []
        for sample in b.sample_iter(run):
            row = trace_row(sample, run) | b.target_trace_contract(service)
            row["prefill_forwards"] = [dict(ticket=i + 1, past=past, rows=min(64, 14000 - past), **{calls: [0, 0]})
                                       for i, past in enumerate(range(0, 14000, 64))]
            for step in row["rounds"]:
                step.update(verification_policy="batch", target_forward_rows=[step["verify_rows"]])
            sample["greedy_id_parity"] = True
            rows.append(row)
        raw = self.directory / "disabled-packed.json"
        b.write_json(raw, run)
        trace = self.directory / "disabled-trace.jsonl"
        for damaged in (False, True):
            if damaged:
                del rows[-1]["prefill_forwards"][-1][calls]
            trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
            output = self.directory / f"disabled-packed-analysis-{damaged}.json"
            self.assertEqual(b.main(["--analyze", str(raw), "--trace", str(trace), "--output", str(output)]),
                             int(damaged))
            report = b.read_json(output)
            summary = report["summary"][cell]
            self.assertEqual(summary["measurement_qualified"], not damaged)
            self.assertEqual(summary["packed_consumer_coverage"], {"baseline": 6 - int(damaged),
                                                                  "insufficient": int(damaged)})
            self.assertEqual(len([s for s in b.sample_iter(report) if s.get("trace") and s["output_ids"]]), 6)

    def test_independent_q1_has_one_physical_ticket_without_claiming_operator_passes(self):
        self.server.frozen.update(verification_policy="independent-q1", fidelity=True, strict_q1=False, tiled_prefill=False)
        b.write_json(self.frozen, self.server.frozen)
        rc, raw = self.collect(expect_verification="independent-q1")
        self.assertEqual(rc, 0)
        self.analyze(raw)
        path = self.directory / "trace.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row.update(verification_policy="independent-q1", arithmetic="ordered-fidelity", target_math="hy4-serving-v1",
                       tiled_prefill=False, strict_q1=False, direct_q1_pack=None)
            for r in row["rounds"]:
                r.update(verification_policy="independent-q1", target_forward_rows=[6], target_forward_count=1,
                         target_forward_expert_ids_by_layer=[r["expert_ids_by_layer"]])
        def check():
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            b.enrich(raw, path, self.directory / "oracle.json")
            return b.summarize_run(raw)["summary"]["decode-math-greedy"]
        cell = check()
        self.assertTrue(cell["measurement_qualified"])
        self.assertEqual(cell["observed_target_forwards_by_row_count"], {6: sum(len(row["rounds"]) for row in rows)})
        s = next(b.sample_iter(raw))
        row = rows[0]
        for changes in ({"target_forward_rows": [1]*6}, {"target_forward_count": 6}, {"verification_policy": "serial-q1"}):
            bad = {**row, "rounds": [{**row["rounds"][0], **changes}, *row["rounds"][1:]]}
            with self.assertRaises(ValueError):
                b.decode_trace(bad, s, raw)
        pair = {"group_id": "gid", "response_ids": ["a", "b"], "elapsed_ms": 1.0, "expert_batch": "separate"}
        groups = {}
        b.join_group(groups, "a", {**row["rounds"][0], "group_timing": pair})
        with self.assertRaisesRegex(ValueError, "fallback lane"):
            b.join_group(groups, "b", {"verification_policy": "plain-q1", "group_timing": pair})
        del rows[0]["direct_q1_pack"]
        cell = check()
        self.assertFalse(cell["measurement_qualified"])
        self.assertEqual(cell["per_user"][0]["traced_decode_tok_s"]["n"], 6)
        self.assertEqual(sum(s["target_mode_complete"] for s in b.sample_iter(raw)), 5)
        for item in rows:
            item.update(direct_q1_pack=None)
        del rows[0]["rounds"][0]["target_forward_count"]
        self.assertIn("one measured target ticket per independent or fallback round", check()["missing"])

    def test_serial_verification_counts_only_executed_forwards_and_unions(self):
        run = {"instance_id": "cpu", "service": {"k": 5, "verification_policy": "serial-q1"}}
        proposed = [31, 32, 33, 34, 35]
        def fixture(emitted, accepted, drafts=proposed):
            s = {"response_id": "r", "prompt_ids_sha256": "p", "output_ids": [18] + emitted,
                 "completion_tokens": 1 + len(emitted)}
            layers = [[list(range(i, i+16)) for _ in range(41)] for i in range(len(emitted))]
            step = {"index": 0, "verify_rows": len(emitted), "target_forward_count": len(emitted),
                    "verification_policy": "serial-q1", "target_forward_rows": [1] * len(emitted),
                    "target_forward_expert_ids_by_layer": layers, "proposed_ids": drafts,
                    "expert_ids_by_layer": [list(range(15 + len(emitted))) for _ in range(41)],
                    "accepted": accepted, "emitted_ids": emitted}
            row = {"schema": "hy4-rounds-v1", "k": 5, "instance_id": "cpu", "response_id": "r",
                   "verification_policy": "serial-q1", "expert_scope": "request", "prompt_ids_sha256": "p",
                   "output_ids": s["output_ids"], "prefill_output_ids": [18], "rounds": [step]}
            return row, s

        for emitted, accepted in (([77], 0), ([31, 32, 78], 2), ([31, 32], 2), (proposed + [36], 5)):
            row, sample = fixture(emitted, accepted)
            _, trace = b.decode_trace(row, sample, run)
            step, = trace["rounds"]
            self.assertEqual((step["accepted"], step["emitted"], step["target_forward_rows"]),
                             (accepted, len(emitted), [1] * len(emitted)))
            self.assertEqual(step["E_eff"], 15 + len(emitted))
            self.assertEqual(step["target_forward_expert_counts_by_layer"], [[16]*41] * len(emitted))

        row, sample = fixture(proposed + [36], 5)
        for changes in ({"target_forward_rows": [6]}, {"target_forward_rows": [1]*5},
                        {"target_forward_rows": [True]*6}, {"target_forward_count": 1},
                        {"verification_policy": "batch"}, {"verification_policy": "plain-q1"},
                        {"expert_ids_by_layer": [list(range(22)) for _ in range(41)]},
                        {"target_forward_expert_ids_by_layer": [None]}):
            with self.subTest(changes=list(changes)), self.assertRaises(ValueError):
                b.decode_trace({**row, "rounds": [{**row["rounds"][0], **changes}]}, sample, run)
        with self.assertRaisesRegex(ValueError, "differs from frozen"):
            b.decode_trace({**row, "verification_policy":"batch"}, sample, run)
        partial = row["rounds"][0]["target_forward_expert_ids_by_layer"]
        partial[0] = None
        _, trace = b.decode_trace(row, sample, run)
        self.assertEqual(trace["mean_E_eff"], 21)
        self.assertIsNone(trace["rounds"][0]["target_forward_expert_counts_by_layer"][0])
        row, sample = fixture([77], 0, [])
        row["rounds"][0]["verification_policy"] = "plain-q1"
        _, trace = b.decode_trace(row, sample, run)
        self.assertEqual((trace["verification_policy"], trace["rounds"][0]["verification_policy"]),
                         ("serial-q1", "plain-q1"))
        plain = {"instance_id": "cpu", "service": {"k": 0, "verification_policy": "plain-q1"}}
        _, trace = b.decode_trace({**row, "k": 0, "verification_policy": "plain-q1"}, sample, plain)
        self.assertEqual(trace["rounds"][0]["target_forward_rows"], [1])
        with self.assertRaisesRegex(ValueError, "invalid target verification policy"):
            b.decode_trace({**row, "k": 0, "verification_policy": "batch"}, sample, plain)
        row, sample = fixture([77], 0)
        row["verification_policy"] = "batch"
        row["rounds"][0].update(verification_policy="batch", verify_rows=6, target_forward_rows=[6])
        batched = {"instance_id": "cpu", "service": {"k": 5, "verification_policy": "batch"}}
        _, trace = b.decode_trace(row, sample, batched)
        self.assertEqual((trace["rounds"][0]["target_forward_rows"], trace["rounds"][0]["emitted"]), ([6], 1))

    def test_legacy_rounds_keep_rates_but_cannot_attest_a_serial_freeze(self):
        self.server.frozen["verification_policy"] = "serial-q1"
        b.write_json(self.frozen, self.server.frozen)
        run = self.analyze(self.collect()[1])
        name = "decode-math-greedy"
        cell = run["summary"][name]
        self.assertFalse(cell["measurement_qualified"])
        self.assertEqual(cell["observed_target_forwards_by_row_count"], {})
        self.assertEqual(cell["per_user"][0]["traced_decode_tok_s"]["n"], 6)
        trace = self.directory / "trace.jsonl"
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        n = 0
        for row in rows:
            row["verification_policy"] = "serial-q1"
            for r in row["rounds"]:
                w = len(r["emitted_ids"])
                layers = [list(range(16)) for _ in range(41)]
                r.update(verification_policy="serial-q1", verify_rows=w, target_forward_rows=[1]*w,
                         target_forward_expert_ids_by_layer=[layers]*w, expert_ids_by_layer=layers)
                n += w
        def check():
            trace.write_text("".join(json.dumps(r) + "\n" for r in rows))
            b.enrich(run, trace, self.directory / "oracle.json")
            return b.summarize_run(run)["summary"][name]

        cell = check()
        self.assertTrue(cell["measurement_qualified"])
        self.assertEqual(cell["observed_target_forwards_by_row_count"], {1: n})
        self.assertEqual(cell["observed_waves"], 6)
        self.assertFalse(run["ceiling_95_qualified"])
        rows[0]["rounds"][0]["target_forward_expert_ids_by_layer"][0] = None
        cell = check()
        self.assertFalse(cell["measurement_qualified"])
        self.assertIn("per-forward routed expert unions for serial-q1", cell["missing"])

    def test_legacy_batch_implementation_can_only_supply_its_own_source_bound_shape(self):
        service = {"k": 5, "name": "sm80-serve hy4", "provider": "sm80-native",
                   "binary_sha256": b.LEGACY_BATCH_BUILD["elf_sha256"]}
        run = {"instance_id": "instance", "service": service, "process_epoch": "boot/123/456",
               "launch_argv_sha256": "a"*64,
               "service_sha256": b.digest(service)}
        sample = {"response_id": "r", "prompt_ids_sha256": "p", "output_ids": [17, 12, 50], "completion_tokens": 3}
        row = {"schema": "hy4-rounds-v1", "instance_id": "instance", "response_id": "r",
               "prompt_ids_sha256": "p", "k": 5, "output_ids": sample["output_ids"], "prefill_output_ids": [17],
               "expert_scope": "request", "rounds": [{"index": 0, "accepted": 1, "verify_rows": 6,
                   "proposed_ids": [12, 2, 3, 4, 5], "emitted_ids": [12, 50]}]}
        _, trace = b.decode_trace(row, sample, run)
        self.assertEqual(trace["source_bound_verification_build"], b.LEGACY_BATCH_BUILD)
        step, = trace["rounds"]
        self.assertIsNone(step["target_forward_rows"])
        self.assertIsNone(step["verification_policy"])
        self.assertEqual(step["source_bound_verification_policy"], "batch")
        for changed in ({"process_epoch": None}, {"process_epoch": "not-a-process"}, {"launch_argv_sha256": None},
                        {"service_sha256": "f"*64},
                        {"service": {**service, "binary_sha256": "0"*64}}):
            _, unknown = b.decode_trace(row, sample, {**run, **changed})
            self.assertIsNone(unknown["rounds"][0]["source_bound_verification_policy"])
        with self.assertRaisesRegex(ValueError, "predates"):
            b.decode_trace({**row, "verification_policy": "serial-q1"}, sample, run)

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

class NativeSerialTraceTests(unittest.TestCase):
    @unittest.skipUnless(NATIVE_SERIAL_TRACE, "set HY4_BENCH_SERIAL_TRACE to the native CPU pair fixture")
    def test_actual_scheduler_trace_matches_its_mock_target_and_keeps_pair_time_shared(self):
        rows = [json.loads(line) for line in Path(NATIVE_SERIAL_TRACE).read_text().splitlines()]
        # Inputs and expected outputs from serial_tests.rs::paired_serial_lanes_can_reject_or_finish_on_eos_at_different_depths.
        instance = "q1-control"
        run = {"instance_id": instance, "service": {"k": 5, "verification_policy": "serial-q1"}}
        prefix = "chatcmpl-" + b.sha(instance.encode())[:24]
        expected = {prefix+"-1": (41, list(range(42, 49)), 0, 1), prefix+"-2": (697, [698, 699, 700, 120025], 3, 3)}
        self.assertCountEqual([r["response_id"] for r in rows], expected)
        groups = {}
        for row in rows:
            rid = row["response_id"]
            prompt, ids, accepted, steps = expected[rid]
            sample = {"response_id": rid, "prompt_ids_sha256": b.ids_digest([prompt]), "output_ids": ids,
                      "completion_tokens": len(ids)}
            decoded, trace = b.decode_trace(row, sample, run)
            self.assertEqual(decoded, ids)
            first = trace["rounds"][0]
            self.assertEqual((first["accepted"], first["target_forward_rows"]), (accepted, [1] * steps))
            self.assertEqual(first["target_forward_expert_counts_by_layer"], [[16]*41] * steps)
            self.assertEqual(first["E_eff"], 15 + steps)
            self.assertIsNone(first["elapsed_ms"])
            b.join_group(groups, rid, row["rounds"][0])
        paired, = groups.values()
        self.assertEqual(paired["seen"], set(expected))
        self.assertEqual(paired["expert_batch"], "separate")
        self.assertGreater(paired["elapsed_ms"], 0)

    @unittest.skipUnless(NATIVE_INDEPENDENT_TRACE, "set HY4_BENCH_INDEPENDENT_TRACE to the ordered CPU pair fixture")
    def test_actual_independent_tickets_can_have_different_widths_and_early_rejection(self):
        rows = [json.loads(line) for line in Path(NATIVE_INDEPENDENT_TRACE).read_text().splitlines()]
        run = {"instance_id": "q1-control", "service": {"k": 5, "verification_policy": "independent-q1",
               "fidelity": True, "tiled_prefill": False, "strict_q1": False}}
        prefix = "chatcmpl-" + b.sha(b"q1-control")[:24]
        expected = {prefix+"-1": ([42, 44, 45, 46, 48, 50, 52], 6), prefix+"-2": ([42, 44, 45], 2)}
        self.assertCountEqual([r["response_id"] for r in rows], expected)
        groups = {}
        for row in rows:
            rid = row["response_id"]
            ids, width = expected[rid]
            sample = {"response_id": rid, "prompt_ids_sha256": b.ids_digest([41]),
                      "completion_tokens": len(ids), "output_ids": ids}
            out, trace = b.decode_trace(row, sample, run)
            self.assertEqual(out, ids)
            first = trace["rounds"][0]
            self.assertEqual((first["target_forward_rows"], first["target_forward_count"]), ([width], 1))
            self.assertEqual(first["target_forward_expert_counts_by_layer"], [first["distinct_experts_L1_L41"]])
            self.assertIsNone(first["elapsed_ms"])
            if width == 6:
                self.assertEqual((first["accepted"], first["emitted"]), (0, 1))
            b.join_group(groups, rid, row["rounds"][0])
            with self.assertRaisesRegex(ValueError, "arithmetic"):
                b.decode_trace({**row, "arithmetic": "native"}, sample, run)
        paired, = groups.values()
        self.assertEqual(paired["expert_batch"], "separate")
        self.assertEqual(paired["seen"], set(expected))


@unittest.skipUnless(PINNED_TOKENIZER_DIR, "set HY4_BENCH_TOKENIZER_DIR to run pinned BPE tests")
class PinnedTokenizerTests(unittest.TestCase):
    def test_short_profile_file_hashes_reproduce_the_frozen_operator_wave(self):
        codec = b.Codec(Path(PINNED_TOKENIZER_DIR))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            for case, expected in (("B-short", "c5d0f9e87e1fbfc7b1351f0064d7d139b5440c52ec45f865609f1c9994051af0"),
                                   ("A-short", "16d316a666e1bad016a8a505689bc3e0aa2bbc12cdaf71fe2fac7a056bde048d")):
                plan = b.phase2_plan(case, 5, codec, 17)
                b.write_json(path, plan)
                self.assertEqual(b.file_digest(path), expected)
                self.assertEqual({r["input_tokens"] for r in plan["requests"]}, {45})

    def test_real_template_lengths_and_retrieval_offsets(self):
        codec = b.Codec(Path(PINNED_TOKENIZER_DIR))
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


class IndexScoreDispatchTests(unittest.TestCase):
    def test_committed_scores_bind_both_ranks_to_the_matching_geometry(self):
        field = b.INDEX_SCORE_FIELD
        service = {"ordered_prefill": True, field: b.INDEX_SCORES}
        def step(ticket, past, rows, candidate):
            return {"ticket": ticket, "past": past, "rows": rows, "index_scores_by_rank": [
                {"w8": 0 if candidate else n, "candidate": n if candidate else 0} for n in (7, 5)]}
        for prefix, tail, tail_candidate in ((13824, 48, True), (80832, 40, False)):
            with self.subTest(end=prefix+128+tail):
                first = prefix > 14000
                forwards = [step(1, prefix, 64, first), step(2, prefix+64, 64, True),
                            step(3, prefix+128, tail, tail_candidate)]
                trace = {field: b.INDEX_SCORES, "prefill_forwards": forwards}
                self.assertEqual(b.checked_index_score_dispatches(trace, service),
                                 [{"w8": 7, "candidate": 14}, {"w8": 5, "candidate": 10}])
                forwards[2]["index_scores_by_rank"].reverse()
                with self.assertRaisesRegex(ValueError, "unexpected prefill scorer"):
                    b.checked_index_score_dispatches(trace, service)
        with self.assertRaisesRegex(ValueError, "differs from frozen launch"):
            b.checked_index_score_dispatches({}, service)

    def test_disabled_and_missing_counters_stay_distinct(self):
        service = {"ordered_prefill": True}
        self.assertIsNone(b.checked_index_score_dispatches({}, service))
        trace = {"prefill_forwards": [{"ticket": 1, "past": 13888, "rows": 64, "index_scores_by_rank": [
            {"w8": 7, "candidate": 0}, {"w8": 5, "candidate": 0}]}]}
        self.assertEqual(b.checked_index_score_dispatches(trace, service), trace["prefill_forwards"][0]["index_scores_by_rank"])
        trace["prefill_forwards"][0]["index_scores_by_rank"][0] = {"w8": 0, "candidate": 7}
        with self.assertRaisesRegex(ValueError, "unexpected prefill scorer"):
            b.checked_index_score_dispatches(trace, service)


if __name__ == "__main__":
    unittest.main()
