from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest


CLI = Path(__file__).resolve().parents[1] / "tools/bench_cmp170_replay.py"
PROMPT_IDS = [7, 256, 201001]
OUTPUT_IDS = [321, 14, 0]
ROUND = "sm80-serve: batched MTP acceptance after 20 request-rounds: mean emitted 3.250 tokens/round"


class NativeHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        wire = self.rfile.read(int(self.headers["Content-Length"]))
        body = json.loads(wire)
        self.server.requests.append((self.path, self.headers["Content-Type"], wire))
        if self.path == "/tokenize":
            self.server.repeats = 0
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"tokens": PROMPT_IDS, "count": len(PROMPT_IDS)}).encode())
            return
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        ids = OUTPUT_IDS[:body["max_tokens"]]
        cached = self.server.repeats
        self.server.repeats += 1
        fault = self.server.fault if cached else None
        usage = {"prompt_tokens": len(PROMPT_IDS), "completion_tokens": len(ids)}
        if body["max_tokens"] != 1:
            usage["prompt_tokens_details"] = {"cached_tokens": cached}
        if fault == "prompt":
            usage["prompt_tokens"] += 1
        if fault == "count":
            usage["completion_tokens"] += 1
        with self.server.log.open("a") as log:
            print(ROUND, file=log)
            log_prompt = len(PROMPT_IDS) + (fault == "logged-prompt")
            print(f"sm80-serve request: status=length prompt_tokens={log_prompt} "
                  f"completion_tokens={len(ids)} generated_ids={ids}", file=log)
            if fault == "duplicate":
                print(f"sm80-serve request: status=length generated_ids={ids}", file=log)
        events = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"content": "answer", "reasoning_content": "scratch"}}]},
            {"choices": [{"delta": {"content": "!"}}]},
            {"choices": [{"delta": {}, "finish_reason": None if fault == "finish" else "length"}]},
            {"choices": [], "usage": usage},
        ]
        for event in events:
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
        if fault != "done":
            self.wfile.write(b"data: [DONE]\n\n")


class ReplayTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.doc = self.root / "source.txt"
        self.document = "Synthetic café notes.\n" * 1600
        self.doc.write_text(self.document, encoding="utf-8")
        self.log = self.root / "server.log"
        self.log.write_text("old mean emitted\nold generated_ids=[999]\n")
        self.out = self.root / "receipt.json"
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), NativeHandler)
        self.server.requests = []
        self.server.fault = None
        self.server.log = self.log
        thread = Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def cli(self, workload, *args):
        return subprocess.run([
            sys.executable, str(CLI), "--workload", workload, "--doc", str(self.doc),
            "--log", str(self.log), "--out", str(self.out),
            "--url", f"http://127.0.0.1:{self.server.server_port}/", *args,
        ], capture_output=True, text=True, timeout=10)

    def test_overlap_benches_require_explicit_execution(self):
        for name in ("bench_tokenize_overlap.py", "bench_chat_overlap.py"):
            with self.subTest(name=name):
                result = subprocess.run(
                    [sys.executable, str(CLI.with_name(name)), "--url", f"http://127.0.0.1:{self.server.server_port}",
                     "--doc", str(self.root / "missing"), "--log", str(self.log), "--out", str(self.out)],
                    capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--execute", result.stdout)
                self.assertEqual(self.server.requests, [])
                self.assertFalse(self.out.exists())

    def test_help_and_dry_run_send_nothing(self):
        help_result = subprocess.run([sys.executable, str(CLI), "--help"], capture_output=True, text=True, check=True)
        self.assertIn("--execute", help_result.stdout)
        result = self.cli("warm", "--warm", "185k:03:sample", "smoke:2:greedy")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("185k:03:sample seed=24 max_tokens=256: tokenize, first, repeat", result.stdout)
        self.assertEqual(self.server.requests, [])
        self.assertFalse(self.out.exists())

    def test_all_workloads_preserve_wire_order_and_receipts(self):
        cold_question = ("Write a detailed summary of the document, with at least 300 words. "
                         "Continue until you explain the main design tradeoffs.")
        questions = (
            "Describe the two GPUs and the effect of pipeline scheduling on long prompts.",
            "Summarize how the individual optimization experiments affected performance.",
        )
        cases = ("8k:03:sample", "8k:4:greedy")
        for workload, prefix, length in (("cold", None, 33000), ("warm", "Read the project notes at depth 8k.", 33000),
                                         ("prefix-seed", "Seeded shared document at 8k.", 29904)):
            with self.subTest(workload=workload):
                result = self.cli(workload, "--execute", "--warm", *cases)
                self.assertEqual(result.returncode, 0, result.stderr)
                expected = []
                for index, case in enumerate(cases):
                    _, number, sampling = case.split(":")
                    heading = prefix or f"Case {number} at 8k in {sampling}."
                    question = cold_question if workload == "cold" else questions[index] + " Answer in detail, with at least 600 words."
                    wire = {"model": "qwen3.8-flash-next", "messages": [
                        {"role": "user", "content": heading + "\n" + self.document[:length] + "\n\n" + question}],
                        "stream": True, "stream_options": {"include_usage": True}, "seed": 24 + index, "max_tokens": 256}
                    if workload == "prefix-seed":
                        wire.update(temperature=0.7, top_p=0.9, chat_template_kwargs={"enable_thinking": False})
                    if sampling == "greedy":
                        wire.update(temperature=0, chat_template_kwargs={"enable_thinking": False})
                    for endpoint in ("/tokenize", "/v1/chat/completions", "/v1/chat/completions"):
                        expected.append((endpoint, "application/json", json.dumps(wire).encode()))
                self.assertEqual(self.server.requests, expected)
                self.server.requests.clear()
                rows = json.loads(self.out.read_text())
                self.out.unlink()
                self.assertEqual([(row["case"], row["stage"]) for row in rows],
                                 [(case, stage) for case in cases for stage in ("first", "repeat")])
                self.assertEqual([row["cached_tokens"] for row in rows], [0, 1, 0, 1])
                for row in rows:
                    self.assertEqual(row["prompt_tokens"], 3)
                    self.assertEqual(row["prompt_ids_sha256"], sha256(struct.pack("<3i", *PROMPT_IDS)).hexdigest())
                    self.assertEqual(row["token_ids"], OUTPUT_IDS)
                    self.assertEqual(row["output_ids_sha256"], sha256(struct.pack("<3i", *OUTPUT_IDS)).hexdigest())
                    self.assertEqual(row["text_sha256"], sha256(b"scratchanswer!").hexdigest())
                    self.assertEqual(row["completion_tokens"], 3)
                    self.assertEqual(row["finish_reason"], "length")
                    self.assertEqual(row["rounds"], [ROUND])
                    self.assertLessEqual(row["epoch_start"], row["epoch_end"])
                    self.assertLessEqual(0, row["headers_s"])
                    self.assertLessEqual(row["headers_s"], row["first_s"])
                    self.assertLess(row["first_s"], row["total_s"])
                    self.assertEqual(row["decode_tok_s"], 2 / (row["total_s"] - row["first_s"]))

    def test_short_source_rejected_before_starting_any_case(self):
        for workload, depth, chars in (("cold", "96k", 330000), ("warm", "185k", 625000),
                                       ("prefix-seed", "8k", 29904)):
            with self.subTest(workload=workload):
                self.doc.write_text("a" * (chars - 1), encoding="utf-8")
                self.out = self.root / f"{workload}.json"
                self.server.requests.clear()
                result = self.cli(workload, "--execute", "smoke:0:greedy", f"{depth}:1:sample")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(str(chars), result.stderr)
                self.assertEqual(self.server.requests, [])
                self.assertFalse(self.out.exists())

    def test_single_completion_and_existing_receipt(self):
        result = self.cli("cold", "--execute", "--tokens", "1", "smoke:1:greedy")
        self.assertEqual(result.returncode, 0, result.stderr)
        receipt = self.out.read_bytes()
        row, = json.loads(receipt)
        self.assertIsNone(row["decode_tok_s"])
        self.assertIsNone(row["cached_tokens"])
        result = self.cli("cold", "--execute", "smoke:1:greedy")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(self.server.requests), 2)
        self.assertEqual(self.out.read_bytes(), receipt)

    def test_invalid_repeat_preserves_first_receipt(self):
        for fault in ("done", "finish", "prompt", "count", "duplicate", "logged-prompt"):
            with self.subTest(fault=fault):
                self.server.fault = fault
                result = self.cli("cold", "--execute", "--warm", "smoke:1:greedy")
                self.assertNotEqual(result.returncode, 0)
                row, = json.loads(self.out.read_text())
                self.assertEqual(row["stage"], "first")
                self.out.unlink()


if __name__ == "__main__":
    unittest.main()
