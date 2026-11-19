from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Lock, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import bench_cmp170_cache_questions as bench


CLI = Path(bench.__file__).resolve()
DOCUMENT = ("a" * bench.STARTS["B"] + "b" * (bench.STARTS["C"] - bench.STARTS["B"])
            + "c" * bench.EXCERPT_CHARS)
VISITS = {
    question: (family, visit, index)
    for family, visits in bench.QUESTIONS.items()
    for visit, questions in enumerate(visits)
    for index, question in enumerate(questions)
}
ORDER = ["A-first", "A-marker-mismatch", "A-changed", "B-first", "B-changed",
         "C-first", "C-changed", "A-evicted"]


def synthetic_ids(body):
    content = body["messages"][0]["content"]
    marker, _, _ = content.partition(" ")
    _, _, excerpt_and_question = content.partition("\n")
    excerpt, _, tail = excerpt_and_question.rpartition("\n\n")
    question, _, _ = tail.partition(" Write a detailed answer")
    family, visit, index = VISITS[question]
    if len(excerpt) != 320_000 or set(excerpt) != {family.lower()}:
        raise AssertionError("Wrong frozen slice")
    return [1, ord(marker[0])] + [ord(family)] * 160 + [10 * visit + index + 1] * (index + 4)


def wrong_lookahead(body):
    ids = synthetic_ids(body)
    if ids[-1] >= 11:
        ids[160] += 500
    return ids


class NativeHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ids = synthetic_ids(body)
        server = self.server
        if self.path == "/tokenize":
            server.encoded += 1
            if server.bad_tokenizer:
                ids[-1] += 1
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"tokens": ids}).encode())
            return
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return

        group = body["start_group"]
        index = group["index"]
        with server.lock:
            requests = server.requests.setdefault(group["id"], {})
            requests[index] = body
            cached = server.hits[len(server.requests) - 1]
            stream_id = f"chatcmpl-{(len(server.requests) - 1) * 3 + index + 25}"
        server.barrier.wait()
        if index == 0:
            counts = [len(synthetic_ids(requests[i])) for i in range(3)]
            with server.native_log.open("a") as log:
                for i in (2, 0, 1):
                    output = [42 + i] * 128
                    print(f"sm80-serve request: status=length prompt_tokens={counts[i]} "
                          f"completion_tokens=128 generated_ids={json.dumps(output)} "
                          f"detokenize_ms=0.001 decode_calls=1 total_ms=1.000 cached_tokens={cached}", file=log)
        server.barrier.wait()

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        count = len(ids)
        events = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
            {"choices": [{"index": 0, "delta": {"content": f"café {index}"}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
            {"choices": [], "usage": {
                "prompt_tokens": count, "completion_tokens": 128, "total_tokens": count + 128,
                "prompt_tokens_details": {"cached_tokens": cached}}},
        ]
        if server.bad_stream and index == 1:
            events[-1]["id"] = "chatcmpl-123456"
        for event in events:
            event.setdefault("id", stream_id)
            event["model"] = bench.bench.MODEL
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


class HeldOutGroupsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads(json.dumps(bench.preflight(DOCUMENT, synthetic_ids)[0]))

    def run_policy(self, policy, *, bad_tokenizer=False, bad_stream=False):
        with TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), NativeHandler) as server:
            log = Path(directory) / "native.log"
            log.write_text("group prefix cache: on (docs/prefix-cache.md)\n" if policy == "on" else "")
            server.native_log = log
            server.lock = Lock()
            server.barrier = Barrier(3, timeout=5)
            server.requests = {}
            server.encoded = 0
            server.bad_tokenizer = bad_tokenizer
            server.bad_stream = bad_stream
            server.hits = [row["expected_on_cached"] if policy == "on" else 0 for row in self.plan["groups"]]
            argv = ["sm80-serve"] + ([bench.GROUP_FLAG] if policy == "on" else [])
            identity = dict(pid=1 if policy == "off" else 2, start_ticks=10, argv=argv, cwd="/work",
                            qsa_manifest_sha256=bench.QSA_SHA, binary_sha256="binary")
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                args = SimpleNamespace(url=url, log=log, policy=policy)
                with patch.object(bench, "server_identity", return_value=identity):
                    if bad_tokenizer:
                        with self.assertRaisesRegex(bench.bench.StreamError, "frozen prompt manifest"):
                            bench.run(args, DOCUMENT, self.plan)
                        self.assertEqual(server.requests, {})
                        return
                    if bad_stream:
                        with self.assertRaisesRegex(bench.bench.StreamError, "inconsistent native stream identity"):
                            bench.run(args, DOCUMENT, self.plan)
                        return
                    result = bench.run(args, DOCUMENT, self.plan)
            finally:
                server.shutdown()
                thread.join()
            self.assertEqual(server.encoded, 24)
            self.assertEqual(len(server.requests), 8)
            for sent, spec, row in zip(server.requests.values(), self.plan["groups"], result["groups"], strict=True):
                self.assertEqual(set(sent), {0, 1, 2})
                self.assertEqual(row["case"], spec["case"])
                for i in range(3):
                    body = sent[i]
                    self.assertEqual(body["start_group"], {"id": row["group_id"], "index": i, "count": 3})
                    self.assertEqual(body["shared_prefixes"], [spec["hint"]])
                    self.assertEqual(body["max_tokens"], 128)
                    self.assertEqual(body["temperature"], 0)
                    self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
                    self.assertEqual(row["branches"][i]["ids"], [42 + i] * 128)
                self.assertEqual(row["native_finish_order"], [168, 166, 167])
                self.assertIsNone(row["native_reported_cut"])
                self.assertGreaterEqual(row["preflight_to_post_s"], 0)
            return result

    def test_default_dry_run_uses_fixed_group_order(self):
        output = subprocess.check_output([sys.executable, str(CLI), "--doc", "/does-not-exist"], text=True)
        self.assertTrue(output.startswith("Dry run. No HTTP requests."))
        self.assertEqual([line.partition(":")[0] for line in output.splitlines()[1:] if not line.startswith(" ")], ORDER)

    def test_receipt_target_is_checked_before_live_requests(self):
        with TemporaryDirectory() as directory:
            out = Path(directory) / "missing-parent" / "receipt.json"
            command = [sys.executable, str(CLI), "--execute", "--doc", "unused", "--manifest", "unused",
                       "--server-state", "unused", "--policy", "off", "--log", "unused", "--out", str(out)]
            result = subprocess.run(command, text=True, capture_output=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn(str(out.parent), result.stderr)

    def test_token_preflight_and_controls(self):
        plan = self.plan["groups"]
        self.assertEqual([r["case"] for r in plan], ORDER)
        self.assertEqual([r["expected_on_cached"] for r in plan], [0, 0, 160, 0, 160, 0, 160, 0])
        self.assertEqual([r["cross_visit_lcp"] for r in plan if r["expected_on_cached"]], [162] * 3)
        self.assertEqual({r[2] for r in self.plan["cross_marker_lcps"]}, {1})
        self.assertEqual(plan[2]["prompt_hashes"], plan[-1]["prompt_hashes"])
        self.assertEqual(plan[0]["questions"], plan[1]["questions"])
        self.assertNotEqual(plan[0]["prompt_hashes"], plan[1]["prompt_hashes"])
        self.assertEqual(plan[5]["planned_eviction"], "A-first")
        self.assertEqual(plan[6]["planned_retained_lru_to_mru"], ["B-first", "C-first"])
        with self.assertRaisesRegex(bench.bench.StreamError, "distinct depths"):
            bench.preflight(DOCUMENT, lambda body: synthetic_ids(body)[:166])
        with self.assertRaisesRegex(bench.bench.StreamError, "earlier cut and its lookahead"):
            bench.preflight(DOCUMENT, wrong_lookahead)

    def test_loopback_and_comparison_gates(self):
        off = self.run_policy("off")
        on = self.run_policy("on")
        for i in range(8):
            for row in (off["groups"][i], on["groups"][i]):
                for j, branch in enumerate(row["branches"]):
                    branch.update(begin_s=j * 0.01, first_text_s=8.0 + j, last_text_s=12.0 + j, done_s=13.0 + j)
                row["first_post_monotonic"] = i * 20.0
                row.update(bench.clock_summary(row["branches"]))
            if self.plan["groups"][i]["expected_on_cached"]:
                for j, branch in enumerate(on["groups"][i]["branches"]):
                    branch["first_text_s"] = 3.0 + j
                on["groups"][i].update(bench.clock_summary(on["groups"][i]["branches"]))
        self.assertTrue(bench.compare(off, on)["passed"])
        changed = deepcopy(on)
        changed["groups"][-1]["branches"][2]["cached"] = 160
        changed["groups"][1]["branches"][0]["text_hash"] = "wrong text"
        changed["groups"][2]["branches"][2]["first_text_s"] = 5.1
        changed["groups"][2].update(bench.clock_summary(changed["groups"][2]["branches"]))
        comparison = bench.compare(off, changed)
        self.assertFalse(comparison["passed"])
        self.assertFalse(comparison["comparisons"][-1]["cache_ok"])
        self.assertFalse(comparison["comparisons"][1]["exact_output_parity"])
        self.assertFalse(comparison["comparisons"][2]["half_wait_for_first_and_last_client"])
        changed["groups"][0]["branches"][0]["ids"][2] += 1
        with self.assertRaisesRegex(bench.bench.StreamError, "invalid native IDs"):
            bench.compare(off, changed)
        changed = deepcopy(on)
        changed["groups"][2]["first_client_done_s"] += 1
        with self.assertRaisesRegex(bench.bench.StreamError, "invalid common clock"):
            bench.compare(off, changed)
        changed = deepcopy(on)
        changed["groups"][3], changed["groups"][4] = changed["groups"][4], changed["groups"][3]
        with self.assertRaisesRegex(bench.bench.StreamError, "group order"):
            bench.compare(off, changed)
        changed = deepcopy(on)
        changed["server"]["binary_sha256"] = "different"
        with self.assertRaisesRegex(bench.bench.StreamError, "identical binaries"):
            bench.compare(off, changed)

    def test_bad_tokenizer_stops_before_completions(self):
        self.run_policy("off", bad_tokenizer=True)

    def test_stream_identity_must_survive_through_usage(self):
        self.run_policy("off", bad_stream=True)

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux /proc")
    def test_process_identity_binds_log_policy_and_live_executable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "test.pid"
            log = root / "native.log"
            manifest = root / "manifest.json"
            manifest.write_text("synthetic pack")
            argv = [sys.executable, "-c", "import time; time.sleep(20)",
                    "--listen", "127.0.0.1:18431", "--pp-split", "26", "--slots", "5", "--max-batch", "3",
                    "--prefix-cache", "2", "--prefill-chunk", "80", "--mtp", "4",
                    "--qsa-kernels", ".", bench.GROUP_FLAG]
            with log.open("wb") as output, subprocess.Popen(argv, cwd=root, stderr=output) as proc:
                try:
                    state.write_text(json.dumps({"pid": proc.pid, "cmd": argv}))
                    args = SimpleNamespace(log=log, server_state=state, url="http://127.0.0.1:18431", policy="on")
                    with patch.object(bench, "QSA_SHA", bench.file_sha(manifest)):
                        identity = bench.server_identity(args)
                        self.assertEqual(identity["binary_sha256"], bench.file_sha(Path(sys.executable)))
                        self.assertEqual(identity["argv"], argv)
                        args.policy = "off"
                        with self.assertRaisesRegex(bench.bench.StreamError, "group-cache policy"):
                            bench.server_identity(args)
                        args.log = state
                        with self.assertRaisesRegex(bench.bench.StreamError, "stderr file"):
                            bench.server_identity(args)
                finally:
                    proc.terminate()


if __name__ == "__main__":
    unittest.main()
