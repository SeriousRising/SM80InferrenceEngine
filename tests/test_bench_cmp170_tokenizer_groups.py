from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from types import SimpleNamespace
import unittest

from tools import bench_cmp170_tokenizer_groups as study


CLI = Path(study.__file__)
COUNTS = [8200, 8201, 8202]
CUT = 8160


class LoopbackHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        index = body["start_group"]["index"]
        count = COUNTS[index]
        cached = self.server.cached
        if self.server.fault == "cache" and index == 1:
            cached += 1
        usage = dict(prompt_tokens=count, completion_tokens=128, total_tokens=count + 128,
                     prompt_tokens_details={"cached_tokens": cached})
        events = [dict(choices=[dict(index=0, delta={"content": "answer"})]),
                  dict(choices=[dict(index=0, delta={}, finish_reason="length")]),
                  dict(choices=[], usage=usage)]
        wire = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        if self.server.fault != "truncated" or index != 2:
            wire += "data: [DONE]\n\n"
        ids = list(range(index, index + 128))
        with self.server.lock, self.server.native_log.open("a") as log:
            self.server.received.append((self.path, body))
            print(f"sm80-serve request: status=length prompt_tokens={count} completion_tokens=128 "
                  f"generated_ids={ids} detokenize_ms=0.000 decode_calls=1 total_ms=1.000 cached_tokens={cached}", file=log)
        data = wire.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class TokenizerGroupsTest(unittest.TestCase):
    def test_dry_run_without_private_inputs(self):
        result = subprocess.run([sys.executable, CLI, "--doc", "/missing", "--plan", "/missing",
                                 "--url", "http://192.0.2.1"], capture_output=True, text=True, check=True)
        self.assertIn("Dry run", result.stdout)

    def test_execute_rejects_non_loopback_before_reading_corpus(self):
        result = subprocess.run([sys.executable, CLI, "--execute", "--doc", "/missing", "--plan", "/missing",
                                 "--log", "/missing", "--out", "/missing", "--url", "http://192.0.2.1"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("loopback", result.stderr)

    def test_changed_body_in_last_group_fails_before_opening_receipt(self):
        groups = list(study.workloads("A" * 910_000))
        plan = {group.label: dict(counts=COUNTS, common=CUT + 1, cut=CUT,
                                 body_sha256=study.body_hashes(group), prompt_sha256=["0" * 64] * 3)
                for group in groups}
        plan[groups[-1].label]["body_sha256"][2] = "0" * 64
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "receipt"
            with self.assertRaisesRegex(study.bench.StreamError, "96k-4-revisit"):
                study.run(SimpleNamespace(out=out), groups, plan)
            self.assertFalse(out.exists())

    def test_group_streams_over_loopback(self):
        groups = iter(study.workloads("A" * 910_000))
        first, revisit = next(groups), next(groups)
        for group, cached, fault, error in (
            (first, 0, None, None),
            (revisit, CUT, None, None),
            (revisit, CUT, "cache", "cached 8161 tokens, expected 8160"),
            (first, 0, "truncated", r"before \[DONE\]"),
        ):
            with self.subTest(case=group.label, fault=fault), TemporaryDirectory() as tmp:
                log = Path(tmp) / "native.log"
                log.touch()
                ctx = dict(counts=COUNTS, common=CUT + 1, cut=CUT,
                           body_sha256=study.body_hashes(group), prompt_sha256=["unused"] * 3)
                with ThreadingHTTPServer(("127.0.0.1", 0), LoopbackHandler) as server:
                    server.cached, server.fault, server.native_log = cached, fault, log
                    server.received, server.lock = [], Lock()
                    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
                    thread.start()
                    url = f"http://127.0.0.1:{server.server_port}"
                    try:
                        with ThreadPoolExecutor(max_workers=3) as pool:
                            if error:
                                with self.assertRaisesRegex(study.bench.StreamError, error):
                                    study.trial(url, log, ctx, group, pool)
                            else:
                                row = study.trial(url, log, ctx, group, pool)
                                self.assertEqual([b["cached"] for b in row["branches"]], [cached] * 3)
                                self.assertEqual(min(b["post_s"] for b in row["branches"]), 0)
                                self.assertEqual(row["latest_first_s"], max(b["first_s"] for b in row["branches"]))
                                self.assertEqual(row["makespan_s"], max(b["done_s"] for b in row["branches"]))
                    finally:
                        server.shutdown()
                        thread.join()
                requests = sorted(server.received, key=lambda req: req[1]["start_group"]["index"])
                self.assertEqual([path for path, _ in requests], ["/v1/chat/completions"] * 3)
                self.assertEqual([body["shared_prefixes"] for _, body in requests], [[262144]] * 3)
