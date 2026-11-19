from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, BrokenBarrierError, Event, Lock, Thread
import unittest
from unittest.mock import patch

from tools import bench_cmp170_groups


CLI = Path(__file__).resolve().parents[1] / "tools/bench_cmp170_groups.py"
QUESTIONS = (
    "Summarize the experiments in detail.",
    "Report the exact numbers and explain which tests support each result in detail.",
    "Compare the two graphics cards and the model serving experiments and explain how the timing data was collected.",
)
PREFIX_COUNTS = {5000: 1330, 33000: 8343, 330000: 96099, 625000: 184690}
ROUND = "sm80-serve: batched MTP acceptance after 20 request-rounds: mean emitted 3.250 tokens/round"
SSE_BODY = (
    b'data: {"choices":[{"index":0,"delta":{"content":"answer"}}]}\n\n'
    b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11,'
    b'"prompt_tokens_details":{"cached_tokens":0}}}\n\n'
    b'data: [DONE]\n\n'
)
HTTP_SSE = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
CHUNKED_SSE = HTTP_SSE + b"Transfer-Encoding: chunked\r\n\r\n"
CLOCK = """
import runpy, sys, threading, time
stamps = [(10, 12, 20, 28), (11, 15, 22, 25), (13, 17, 19, 24)]
clocks = [iter(values) for values in stamps]
monotonic = time.monotonic
def tick():
    name = threading.current_thread().name
    if name.startswith("ThreadPoolExecutor-"):
        return next(clocks[int(name.rsplit("_", 1)[1])])
    return monotonic()
time.monotonic = tick
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
REPEATED_CLOCK = CLOCK.replace("[(10, 12, 20, 28), (11, 15, 22, 25), (13, 17, 19, 24)]",
                               "[(10, 17, 20, 28), (11, 15, 22, 31), (13, 16, 19, 24)]")


def digest(ids):
    return sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def output_ids(index, count):
    if count == 1:
        return [320 + index]
    return [320 + index, *range(count - 2), 910 + index]


def prompt_ids(body, fault=None):
    content = body["messages"][0]["content"]
    heading, _, rest = content.partition("\n")
    document, _, question = rest.rpartition("\n\n")
    question = question.removesuffix(" Write at least 900 words.")
    family = re.fullmatch(r"Shared-prefill document (8k|96k|185k)/(-?\d+)\.", heading)
    trial = 0
    if family:
        question, _, tail = question.partition(" Review pass ")
        trial = int(tail.removesuffix("."))
    index = QUESTIONS.index(question)
    shared = PREFIX_COUNTS[len(document)]
    if fault == "mixed depth" and len(document) == 5000:
        shared = 1900
    suffix = (26, 32, 37)[index]
    if fault == "duplicate tokenize" and index == 1:
        suffix = 26
    prefix = list(range(shared))
    if family:
        prefix[:2] = len(document), int(family[2]) + 10000
        if fault == "changed prefix" and trial > 1:
            prefix[2] = 42
        return prefix + [500000 + index] * (suffix - 1) + [600000 + trial]
    return prefix + [500000 + index] * suffix


class NativeHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with self.server.lock:
            self.server.requests.append((self.path, body))
        if self.path == "/tokenize":
            self.reply("application/json")
            ids = prompt_ids(body, self.server.fault)
            self.wfile.write(json.dumps({"tokens": ids, "count": len(ids)}).encode())
            return
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return

        group = body["start_group"]
        index, key = group["index"], group["id"]
        with self.server.lock:
            if key not in self.server.groups:
                self.server.groups[key] = Barrier(3), Barrier(3), Barrier(3), {}
            admitted, first_text, logged, logs = self.server.groups[key]
        admitted.wait(4)
        try:
            self.stream(body, index, first_text, logged, logs)
        except (BrokenBarrierError, BrokenPipeError, ConnectionResetError):
            pass

    def reply(self, content_type):
        fault = self.server.fault if self.path == "/v1/chat/completions" else None
        self.send_response(206 if fault == "partial HTTP status" else 200)
        if fault == "wrong media type":
            content_type = "text/plain"
        self.send_header("Content-Type", content_type)
        if fault == "truncated transport":
            self.send_header("Content-Length", "1000000")
        self.end_headers()

    def event(self, **event):
        self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")

    def stream(self, body, index, first_text, logged, logs):
        fault = self.server.fault
        content = body["messages"][0]["content"]
        if fault == "later bad log":
            fault = "malformed" if content.startswith("Group trial 0 at 96k.") else None
        fault = fault if index == 0 else None
        prompt = len(prompt_ids(body))
        mixed = content.startswith("Group trial 0 at mixed.")
        finish = "stop" if mixed and index == 0 else "length"
        count = 21 if finish == "stop" else body["max_tokens"]
        if fault == "early stop":
            finish, count = "stop", body["max_tokens"] - 1
        ids = output_ids(index, count)
        cached = 7 * index
        usage = {
            "prompt_tokens": prompt + (fault == "prompt usage"),
            "completion_tokens": count + (1 if fault == "over cap" else -1 if fault == "under cap" else 0),
            "total_tokens": prompt + count + (fault == "total usage"),
            "prompt_tokens_details": {"cached_tokens": prompt + 1 if fault == "cached usage" else cached},
        }
        self.reply("text/event-stream")
        self.event(choices=[{"index": 0, "delta": {"role": "assistant"}}])
        self.event(choices=[{"index": 0, "delta": {"content": ""}}])
        self.event(choices=[{"index": 0, "delta": {"content": f"branch {index}"}}])
        first_text.wait(4)
        self.event(choices=[{"index": 0, "delta": {"content": " answer"}}])
        log_ids = ids[:-1] if fault == "short log ids" else ids
        if fault == "invalid id":
            log_ids[-1] = 2**31
        encoded = {"malformed": "[1, nope]", "malformed JSON": "[1, ]"}.get(fault, json.dumps(log_ids))
        log_line = (
            f"sm80-serve request: status={'stop' if fault == 'log finish' else finish} "
            f"prompt_tokens={prompt + (fault == 'foreign log')} "
            f"completion_tokens={count + (fault == 'log count')} generated_ids={encoded} "
            f"detokenize_ms=0.123 decode_calls=9 total_ms=1.234 cached_tokens={cached + (fault == 'log cached')}"
        )
        if fault == "malformed duration":
            log_line = log_line.replace("0.123", "0.1.2")
        with self.server.lock:
            logs[index] = [] if fault == "missing log" else [log_line] * (2 if fault == "duplicate log" else 1)
        logged.wait(4)
        if index == 0:
            if fault == "receipt race":
                self.server.out.write_text("other writer")
            with self.server.log.open("a", encoding="utf-8") as log:
                print(ROUND, file=log)
                prefill = "sm80-serve: start group shared_tokens=8343 cut_tokens="
                if fault in ("reported cut", "duplicate cut", "bad cut", "malformed cut"):
                    print(prefill + ("8360" if fault == "bad cut" else "invalid" if fault == "malformed cut" else "8320"),
                          file=log)
                    if fault == "duplicate cut":
                        print(prefill + "8320", file=log)
                for branch in reversed(range(3)):
                    for line in logs[branch]:
                        print(line, file=log, end="" if branch == 0 and fault == "partial log line" else "\n")
        self.event(choices=[{"index": 2 if fault == "choice index" else 0, "delta": {},
                             "finish_reason": None if fault == "missing finish" else finish}])
        self.event(choices=[], usage=usage)
        if fault != "missing done":
            self.wfile.write(b"data: [DONE]\n\n")


class RawResponseHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        for part in self.server.response_parts:
            self.wfile.write(part)


class StreamFramingTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), RawResponseHandler)
        thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def read_stream(self):
        url = f"http://127.0.0.1:{self.server.server_port}"
        return bench_cmp170_groups.read_stream(url, {}, 10)

    def test_chunked_stream_waits_for_final_crlf_after_timestamping_done(self):
        stamped, release_trailer, close_socket = Event(), Event(), Event()
        stamps = iter((1, 2, 3))

        def tick():
            stamp = next(stamps)
            if stamp == 3:
                stamped.set()
            return stamp

        def response_parts():
            split = SSE_BODY.index(b"[DONE]") + 3
            yield CHUNKED_SSE + f"{split:X};test=split\r".encode()
            yield b"\n" + SSE_BODY[:split] + b"\r\n"
            yield f"{len(SSE_BODY) - split:X}\r\n".encode() + SSE_BODY[split:] + b"\r"
            yield b"\n0;test=end\r\nX-Timing: finished\r\n\r"
            release_trailer.wait(5)
            yield b"\n"
            close_socket.wait(5)

        self.server.response_parts = response_parts()
        with patch.object(bench_cmp170_groups, "time") as clock, ThreadPoolExecutor(1) as pool:
            clock.monotonic.side_effect = tick
            future = pool.submit(self.read_stream)
            try:
                self.assertTrue(stamped.wait(3), "[DONE] was not timestamped before the final CRLF")
                with self.assertRaises(TimeoutError):
                    future.result(timeout=0.1)
                release_trailer.set()
                completion = future.result(timeout=3)
            finally:
                release_trailer.set()
                close_socket.set()
        self.assertEqual((completion.begin, completion.first, completion.last, completion.end), (1, 2, 2, 3))
        self.assertEqual(completion.text_hash, sha256(b"answer").hexdigest())

    def test_rejects_truncated_or_malformed_chunk_framing_after_done(self):
        for ending in (
            b"\r\n",                               # Missing final chunk header.
            b"\r\n0",                              # Final chunk header cut off at EOF.
            b"\r\n0;test=end\r",                    # Final chunk extension cut off at EOF.
            b"\r\n0\n\r\n",                        # Invalid final chunk header delimiter.
            b"\r\n+0\r\n\r\n",                     # Chunk size must be hexadecimal digits.
            b"\r\n0\r\n",                          # Missing trailer terminator.
            b"\r\n0\r\nX-Timing: unfinished",       # Trailer field cut off at EOF.
            b"\r\n0\r\nX-Timing: finished\r\n",     # Complete trailer field, no terminator.
            b"\r\n0\r\n\n",                        # Invalid trailer terminator.
            b"XX0\r\n\r\n",                        # Invalid chunk-data delimiter.
            b"\r\n4\r\n ",                         # Chunk data cut off at EOF.
        ):
            with self.subTest(ending=ending):
                self.server.response_parts = (CHUNKED_SSE, f"{len(SSE_BODY):X}\r\n".encode(), SSE_BODY, ending)
                with self.assertRaises(HTTPException):
                    self.read_stream()

    def test_accepts_exact_length_and_connection_delimited_responses(self):
        for framing in (f"Content-Length: {len(SSE_BODY)}", "Connection: close"):
            with self.subTest(framing=framing):
                self.server.response_parts = (HTTP_SSE, framing.encode() + b"\r\n\r\n", SSE_BODY)
                completion = self.read_stream()
                self.assertEqual((completion.tokens, completion.finish), (1, "stop"))


class GroupReplayTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.doc, self.log, self.out = (self.root / name for name in ("source.txt", "native.log", "receipt.ndjson"))
        self.document = "Synthetic café source document for a private timing test.\n" * 5900
        self.assertGreater(len(self.document), 330000)
        self.doc.write_text(self.document, encoding="utf-8")
        self.log.write_text("old mean emitted\nsm80-serve request: generated_ids=[invalid]\n")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), NativeHandler)
        self.server.log = self.log
        self.server.out = self.out
        self.server.requests = []
        self.server.groups = {}
        self.server.lock = Lock()
        self.server.fault = None
        thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def cli(self, *flags, clock=False):
        runner = ["-c", clock if isinstance(clock, str) else CLOCK] if clock else []
        env = {**os.environ, "PYTHONPATH": str(CLI.parent)}
        return subprocess.run(
            [sys.executable, *runner, str(CLI), "--url", f"http://127.0.0.1:{self.server.server_port}/v1/",
             "--doc", str(self.doc), "--log", str(self.log), "--out", str(self.out), *flags],
            env=env, text=True, capture_output=True, timeout=15,
        )

    def test_dry_run_needs_no_files_or_network_and_lists_frozen_defaults(self):
        self.doc.unlink()
        self.log.unlink()
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("No warmup", result.stdout)
        self.assertEqual(
            re.findall(r"(\w+) trial=(\d) seed=(\d+) max_tokens=512 clients=3", result.stdout),
            [(d, str(t), str(93 + t)) for t in range(3) for d in ("8k", "96k")],
        )
        self.assertEqual(self.server.requests, [])
        self.assertFalse(self.out.exists())

    def test_homogeneous_payloads_and_ordered_receipts_match_private_workload(self):
        result = self.cli("--execute")
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [json.loads(line) for line in self.out.read_text().splitlines()]
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(self.server.requests), 36)
        keys = set()
        for i, row in enumerate(rows):
            trial, depth = i // 2, ("8k", "96k")[i % 2]
            chars = {"8k": 33000, "96k": 330000}[depth]
            shared = PREFIX_COUNTS[chars]
            self.assertEqual((row["depth"], row["trial"], row["shared"]), (depth, trial, shared))
            self.assertLessEqual(row["epoch_start"], row["epoch_end"])
            self.assertEqual(row["rounds"], [ROUND])
            self.assertEqual(min(arm["begin_offset_s"] for arm in row["branches"]), 0)
            self.assertEqual(
                [path for path, _ in self.server.requests[6 * i:6 * i + 6]],
                ["/tokenize"] * 3 + ["/v1/chat/completions"] * 3,
            )
            tokenization = [body for _, body in self.server.requests[6 * i:6 * i + 3]]
            chats = sorted((body for _, body in self.server.requests[6 * i + 3:6 * i + 6]),
                           key=lambda body: body["start_group"]["index"])
            group_ids = {body["start_group"]["id"] for body in chats}
            self.assertEqual(len(group_ids), 1)
            (key,) = group_ids
            keys.add(key)
            self.assertRegex(key, r"^[0-9a-f]{32}$")
            for index, branch in enumerate(row["branches"]):
                expected = {
                    "model": "qwen3.8-flash-next", "temperature": 0, "seed": 93 + trial,
                    "max_tokens": 512, "chat_template_kwargs": {"enable_thinking": False},
                    "stream": True, "stream_options": {"include_usage": True},
                    "messages": [{"role": "user", "content": f"Group trial {trial} at {depth}.\n"
                        + self.document[:chars] + "\n\n" + QUESTIONS[index] + " Write at least 900 words."}],
                }
                self.assertEqual(tokenization[index], expected)
                normalized = {**chats[index], "start_group": {**chats[index]["start_group"], "id": "<random>"}}
                self.assertEqual(normalized, {**expected, "start_group": {"id": "<random>", "count": 3, "index": index},
                                              "shared_prefixes": [shared]})
                self.assertEqual(branch["prompt_tokens"], len(prompt_ids(expected)))
                self.assertEqual(branch["prompt_hash"], digest(prompt_ids(expected)))
                self.assertEqual(branch["tokens"], 512)
                self.assertEqual(branch["finish"], "length")
                self.assertEqual(branch["cached"], 7 * index)
                self.assertEqual(branch["ids_hash"], digest(output_ids(index, 512)))
                self.assertEqual(branch["text_hash"], sha256(f"branch {index} answer".encode()).hexdigest())
                self.assertNotIn("ids", branch)
                self.assertLessEqual(branch["begin_offset_s"], branch["first_text_offset_s"])
                self.assertLessEqual(branch["first_text_offset_s"], branch["last_text_offset_s"])
                self.assertLessEqual(branch["last_text_offset_s"], branch["done_offset_s"])
        self.assertEqual(len(keys), 6)

    def test_mixed_cli_checks_concurrent_branches_and_common_clock_overlap(self):
        result = self.cli("--mixed", "--execute", clock=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.server.requests), 6)
        row = json.loads(self.out.read_text())
        self.assertEqual((row["depth"], row["trial"], row["shared"]), ("mixed", 0, 1330))
        self.assertEqual(row["overlap_s"], 2)
        self.assertEqual(stat.S_IMODE(self.out.stat().st_mode), 0o600)
        arms = row["branches"]
        self.assertEqual([b["index"] for b in arms], [0, 1, 2])
        self.assertEqual([b["depth"] for b in arms], ["short", "96k", "8k"])
        self.assertEqual([b["prompt_tokens"] for b in arms], [1356, 96131, 8380])
        self.assertEqual([b["finish"] for b in arms], ["stop", "length", "length"])
        self.assertEqual([b["tokens"] for b in arms], [21, 512, 512])
        self.assertEqual(sorted((b["begin_offset_s"], b["first_text_offset_s"], b["last_text_offset_s"],
                                 b["done_offset_s"], b["first_s"], b["total_s"]) for b in arms),
                         [(0, 2, 10, 18, 2, 18), (1, 5, 12, 15, 4, 14), (3, 7, 9, 14, 4, 11)])
        self.assertAlmostEqual(row["total_tok_s"], 1045 / 18)
        self.assertAlmostEqual(row["after_first_tok_s"], 1042 / 16)
        chats = sorted((body for _, body in self.server.requests[3:]), key=lambda body: body["start_group"]["index"])
        self.assertEqual(len({body["start_group"]["id"] for body in chats}), 1)
        for index, (body, arm, chars) in enumerate(zip(chats, arms, (5000, 330000, 33000))):
            self.assertEqual(body["messages"], [{"role": "user", "content": "Group trial 0 at mixed.\n"
                + self.document[:chars] + "\n\n" + QUESTIONS[index] + " Write at least 900 words."}])
            self.assertEqual(body["shared_prefixes"], [1330])
            self.assertEqual(body["start_group"]["count"], 3)
            self.assertEqual([body[key] for key in ("model", "seed", "max_tokens", "temperature")],
                             ["qwen3.8-flash-next", 93, 512, 0])
            self.assertEqual(arm["ids"], output_ids(index, arm["tokens"]))
            self.assertEqual(arm["ids_hash"], digest(arm["ids"]))

    def test_repeated_family_receipt_uses_the_common_group_clock_and_keeps_ordered_ids(self):
        result = self.cli("--family", "201", "--depths", "8k", "--rounds", "1", "--execute", clock=REPEATED_CLOCK)
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(self.out.read_text())
        self.assertEqual(tuple(row[k] for k in ("family", "trial", "requests_finished", "first_s", "total_s")),
                         (201, 0, 3, 5, 21))
        self.assertEqual(row["max_tokens"], 128)
        self.assertIsNone(row["reported_shared"])
        self.assertIsNone(row["reported_cut"])
        bodies = dict((body["start_group"]["index"], body) for path, body in self.server.requests
                      if path == "/v1/chat/completions")
        self.assertEqual({body["start_group"]["id"] for body in bodies.values()}, {row["group_id"]})
        self.assertEqual(row["prompt_prefix_hash"], digest(prompt_ids(bodies[0])[:row["shared"]]))
        self.assertEqual(sorted((arm["begin_offset_s"], arm["first_text_offset_s"], arm["last_text_offset_s"],
                                 arm["done_offset_s"], arm["first_s"], arm["total_s"]) for arm in row["branches"]),
                         [(0, 7, 10, 18, 7, 18), (1, 5, 12, 21, 4, 20), (3, 6, 9, 14, 3, 11)])
        for index, arm in enumerate(row["branches"]):
            self.assertEqual((arm["index"], arm["cached"], arm["tokens"], arm["finish"]),
                             (index, 7 * index, 128, "length"))
            self.assertEqual(arm["ids"], output_ids(index, 128))
            self.assertEqual(arm["ids_hash"], digest(arm["ids"]))
            self.assertEqual(arm["prompt_hash"], digest(prompt_ids(bodies[index])))
            self.assertEqual(arm["text_hash"], sha256(f"branch {index} answer".encode()).hexdigest())
            self.assertNotIn("prompt_ids", arm)

    def test_repeated_families_change_at_the_start_and_rounds_change_after_the_question(self):
        flags = ("--family", "201:202", "--depths", "8k", "96k", "--rounds", "2",
                 "--sampling", "sample", "--seed", "71", "--max-tokens", "16")
        preview = self.cli(*flags)
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertEqual(self.server.requests, [])
        result = self.cli(*flags, "--execute")
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [json.loads(line) for line in self.out.read_text().splitlines()]
        self.assertEqual([(r["depth"], r["family"], r["trial"], r["seed"]) for r in rows],
                         [(d, f, t, 71 + t) for d in ("8k", "96k") for f in (201, 202) for t in range(2)])
        groups = []
        for i, row in enumerate(rows):
            bodies = [body for _, body in self.server.requests[6 * i:6 * i + 3]]
            groups.append([prompt_ids(body) for body in bodies])
            for index, body in enumerate(bodies):
                chars = {"8k": 33000, "96k": 330000}[row["depth"]]
                self.assertEqual(body["messages"][0]["content"],
                                 f"Shared-prefill document {row['depth']}/{row['family']}.\n"
                                 + self.document[:chars] + "\n\n" + QUESTIONS[index]
                                 + f" Review pass {row['trial'] + 1}. Write at least 900 words.")
                self.assertEqual((body["temperature"], body["top_p"], body["seed"], body["max_tokens"]),
                                 (0.7, 0.9, row["seed"], 16))
        for i in (0, 2, 4, 6):
            shared = rows[i]["shared"]
            self.assertEqual(bench_cmp170_groups.common_prefix(groups[i] + groups[i + 1]), shared)
            self.assertEqual(rows[i]["prompt_prefix_hash"], rows[i + 1]["prompt_prefix_hash"])
            self.assertTrue(all(a != b for a, b in zip(groups[i], groups[i + 1])))
        for i, j in ((0, 2), (0, 4), (4, 6), (2, 6)):
            self.assertLess(bench_cmp170_groups.common_prefix(groups[i] + groups[j]), 10)

    def test_repeated_round_rejects_a_changed_common_prefix_before_chat(self):
        self.server.fault = "changed prefix"
        result = self.cli("--family", "201", "--depths", "8k", "--rounds", "2", "--execute")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Common token prefix changed across rounds", result.stderr)
        self.assertEqual([path for path, _ in self.server.requests].count("/v1/chat/completions"), 3)
        self.assertFalse(self.out.exists())

    def test_repeated_receipt_reads_only_the_current_groups_reported_cut(self):
        self.log.write_text("sm80-serve: start group shared_tokens=1 cut_tokens=1\n")
        self.server.fault = "reported cut"
        result = self.cli("--family", "201", "--depths", "8k", "--rounds", "1", "--execute")
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(self.out.read_text())
        self.assertEqual((row["shared"], row["reported_shared"], row["reported_cut"]), (8343, 8343, 8320))

    def test_repeated_group_rejects_incorrect_diagnostics_and_request_counts(self):
        for fault, error in (
            ("duplicate cut", "Duplicate native start group prefill"),
            ("bad cut", "Native start group prefill counts"),
            ("malformed cut", "Malformed native start group prefill"),
            ("missing log", "Missing native generated_ids"),
            ("under cap", "Usage completion_tokens does not agree with length and cap 128"),
            ("early stop", "Branch 0 ended with stop after 127 of 128 tokens"),
        ):
            with self.subTest(fault=fault):
                self.server.fault = fault
                result = self.cli("--family", "201", "--depths", "8k", "--rounds", "1", "--execute")
                self.assertEqual(result.returncode, 1)
                self.assertIn(error, result.stderr)
                self.assertFalse(self.out.exists())

    def test_repeated_cli_rejects_invalid_family_schedule(self):
        for options, error in (
            (("--family", "4:3"), "ascending inclusive START:END"),
            (("--family", "4:5:6"), "ascending inclusive START:END"),
            (("--family", "4", "--depths", "8k", "8k"), "distinct depths"),
            (("--family", "4", "--seed", str(2**64 - 1), "--rounds", "2"), "unsigned 64-bit"),
            (("--family", "4", "--mixed"), "cannot be combined with --mixed"),
        ):
            with self.subTest(options=options):
                result = self.cli(*options)
                self.assertEqual(result.returncode, 2)
                self.assertIn(error, result.stderr)
        self.assertEqual(self.server.requests, [])

    def test_rejects_bad_tokenization_before_chat(self):
        for fault, mode, error in (
            ("duplicate tokenize", ["--rounds", "1", "--depths", "8k"], "Expected distinct"),
            ("mixed depth", ["--mixed"], "Expected mixed prompt depths"),
        ):
            with self.subTest(fault=fault):
                self.server.fault = fault
                self.server.requests.clear()
                result = self.cli("--execute", *mode)
                self.assertEqual(result.returncode, 1)
                self.assertIn(error, result.stderr)
                self.assertEqual([path for path, _ in self.server.requests], ["/tokenize"] * 3)
                self.assertFalse(self.out.exists())

    def test_short_document_is_rejected_before_tokenization(self):
        self.doc.write_text(self.document[:300000])
        for mode in (["--mixed"], []):
            with self.subTest(mode=mode):
                result = self.cli("--execute", *mode)
                self.assertEqual(result.returncode, 1)
                self.assertIn("330000 characters", result.stderr)
                self.assertEqual(self.server.requests, [])
                self.assertFalse(self.out.exists())

    def test_185k_group_requires_the_full_slice_and_sends_three_requests(self):
        flags = ("--depths", "185k", "--rounds", "1", "--execute")
        short = self.cli(*flags)
        self.assertEqual(short.returncode, 1, short.stderr)
        self.assertIn("625000 characters", short.stderr)
        self.assertEqual(self.server.requests, [])

        self.doc.write_text(self.document * 2)
        result = self.cli(*flags)
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(self.out.read_text())
        self.assertEqual((row["depth"], row["trial"], row["shared"]), ("185k", 0, 184690))
        self.assertEqual([b["ids_hash"] for b in row["branches"]],
                         [digest(output_ids(i, 512)) for i in range(3)])

    def test_rejects_invalid_stream_or_log_without_a_receipt(self):
        for fault, error in (
            ("malformed", "Malformed native generated_ids"),
            ("malformed JSON", "Malformed native generated_ids"),
            ("duplicate log", "Duplicate native generated_ids"),
            ("foreign log", "Unexpected native generated_ids"),
            ("missing log", "Missing native generated_ids"),
            ("invalid id", "nonnegative 32-bit token IDs"),
            ("short log ids", "generated_ids length differs"),
            ("log count", "Native log counts or finish disagree"),
            ("log cached", "Native log counts or finish disagree"),
            ("log finish", "Native log counts or finish disagree"),
            ("prompt usage", "Usage prompt_tokens"),
            ("total usage", "Usage total_tokens"),
            ("cached usage", "Usage cached_tokens"),
            ("over cap", "Usage completion_tokens"),
            ("under cap", "Usage completion_tokens"),
            ("choice index", "choice index 0"),
            ("missing finish", "usage object after finish"),
            ("missing done", "Stream ended before [DONE]"),
            ("partial HTTP status", "Expected HTTP 200"),
            ("wrong media type", "Expected text/event-stream"),
            ("truncated transport", "IncompleteRead"),
            ("malformed duration", "Malformed native generated_ids"),
            ("partial log line", "Unterminated native generated_ids"),
        ):
            with self.subTest(fault=fault):
                self.server.fault = fault
                result = self.cli("--execute", "--rounds", "1", "--depths", "8k")
                self.assertEqual(result.returncode, 1)
                self.assertIn(error, result.stderr)
                self.assertFalse(self.out.exists())
                self.assertEqual(set(self.root.iterdir()), {self.doc, self.log})

    def test_never_publishes_partial_receipt_or_replaces_existing_path(self):
        self.server.fault = "later bad log"
        result = self.cli("--execute", "--rounds", "1")
        self.assertEqual(result.returncode, 1)
        self.assertIn("96k trial 0", result.stderr)
        self.assertEqual(len(self.server.requests), 12)
        self.assertFalse(self.out.exists())
        self.server.requests.clear()
        self.out.write_text("original")
        result = self.cli("--execute")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Receipt already exists", result.stderr)
        self.assertEqual(self.out.read_text(), "original")
        self.out.unlink()
        self.out.symlink_to(self.root / "missing")
        result = self.cli("--execute")
        self.assertEqual(result.returncode, 1)
        self.assertTrue(self.out.is_symlink())
        self.assertEqual(self.server.requests, [])
        self.out.unlink()
        self.server.fault = "receipt race"
        result = self.cli("--execute", "--rounds", "1", "--depths", "8k")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Receipt already exists", result.stderr)
        self.assertEqual(len(self.server.requests), 6)
        self.assertEqual(self.out.read_text(), "other writer")
