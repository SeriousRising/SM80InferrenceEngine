"""Deterministic parser checks and a real local streaming HTTP round trip."""

import importlib.util
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import tempfile
import threading
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("bench_chat", Path(__file__).resolve().parents[1] / "tools/bench_chat.py")
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


def event(value):
    return ("data: " + (value if isinstance(value, str) else json.dumps(value)) + "\n\n").encode()


def chunk(delta=None, finish=None):
    return {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}


class StreamTests(unittest.TestCase):
    def test_reasoning_is_first_text_and_usage_only_final_chunk_counts(self):
        stream = b"".join([
            b": keepalive\n\n", event(chunk({"role": "assistant", "content": ""})),
            event(chunk({"reasoning_content": "thinking"})), event(chunk({"content": "answer"})),
            event(chunk(finish="stop")),
            event({"choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": 6, "total_tokens": 14}}),
            event("[DONE]"),
        ])
        ticks = iter([12.0, 14.0])
        result = bench.consume_stream(stream.splitlines(keepends=True), 10.0, lambda: next(ticks))
        self.assertEqual(result["first_generated_text_seconds"], 2)
        self.assertEqual(result["end_to_end_seconds"], 4)
        self.assertEqual(result["completion_tokens"], 6)
        self.assertEqual(result["output_tokens_per_second"], 1.5)

    def test_reasoning_alias_and_missing_usage(self):
        stream = event(chunk({"reasoning": "one long string"})) + event(chunk(finish="length")) + event("[DONE]")
        result = bench.consume_stream(stream.splitlines(keepends=True), 0, lambda: 1)
        self.assertEqual(result["first_generated_text_seconds"], 1)
        self.assertIsNone(result["completion_tokens"])
        self.assertIsNone(result["output_tokens_per_second"])

    def test_no_text_has_no_first_text_latency(self):
        stream = event(chunk(finish="stop")) + event("[DONE]")
        result = bench.consume_stream(stream.splitlines(keepends=True), 0, lambda: 1)
        self.assertIsNone(result["first_generated_text_seconds"])

    def test_multiline_sse_data(self):
        stream = b'data: {"choices":\r\ndata: []}\r\n\r\n'
        self.assertEqual(list(bench.sse_events(stream.splitlines(keepends=True))), ['{"choices":\n[]}'])

    def test_malformed_and_truncated_streams_fail(self):
        streams = [
            b'data: {oops}\n\n',
            b'data: {}',
            event(chunk({"content": "unfinished"})),
            event("[DONE]"),
            event({"error": {"message": "private prompt"}}),
            event({"choices": [], "usage": {"completion_tokens": True}}),
            event(chunk({"content": ["invalid"]})),
            event(chunk(finish="stop")),
        ]
        for stream in streams:
            with self.subTest(stream=stream), self.assertRaises(bench.StreamError):
                bench.consume_stream(stream.splitlines(keepends=True), 0, lambda: 1)

    def test_base_url_rejects_credentials_and_query(self):
        for url in ["http://user:secret@localhost/v1", "http://localhost/v1?key=secret", "ftp://localhost/v1"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                bench.normalize_base_url(url)


class HttpTests(unittest.TestCase):
    def test_cli_warmup_and_samples_without_recording_text_or_key(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                received.append((self.path, self.headers.get("Authorization"),
                                 json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(event(chunk({"content": "private generated answer"})))
                self.wfile.flush()
                self.wfile.write(event(chunk(finish="stop")))
                self.wfile.write(event({"choices": [], "usage": {"completion_tokens": 2}}))
                self.wfile.write(event("[DONE]"))

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {"OPENAI_API_KEY": "private-key"}):
                output = Path(directory) / "report.json"
                code = bench.main(["--base-url", f"http://127.0.0.1:{server.server_port}/v1",
                                   "--prompt", "private prompt", "--requests", "2", "--warmup", "--output", str(output)])
                self.assertEqual(code, 0)
                text = output.read_text()
                report = json.loads(text)
                self.assertEqual(report["status"], "ok")
                self.assertEqual(report["warmup_status"], "ok")
                self.assertEqual(len(report["samples"]), 2)
                self.assertEqual(len(received), 3)
                self.assertEqual(received[0][0], "/v1/chat/completions")
                self.assertEqual(received[0][1], "Bearer private-key")
                self.assertEqual(received[0][2]["stream_options"], {"include_usage": True})
                self.assertEqual(report['generation'], bench.GENERATION)
                for key, value in bench.GENERATION.items():
                    self.assertEqual(received[0][2][key], value)
                for private in ["private prompt", "private generated answer", "private-key"]:
                    self.assertNotIn(private, text)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_redirect_does_not_forward_credentials(self):
        redirected = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.send_response(302)
                self.send_header('Location', f'http://localhost:{self.server.server_port}/target')
                self.end_headers()

            def do_GET(self):
                redirected.append(self.headers.get('Authorization'))
                self.send_response(200)
                self.end_headers()

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.dict('os.environ', {'OPENAI_API_KEY': 'secret'}):
                with self.assertRaisesRegex(bench.StreamError, 'redirects are disabled'):
                    bench.measure(f'http://127.0.0.1:{server.server_port}', 'model', 'prompt', 10, 2)
            self.assertEqual(redirected, [])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_failed_request_writes_error_and_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(bench, "measure", side_effect=bench.StreamError("Stream ended before [DONE]")):
            output = Path(directory) / "error.json"
            self.assertEqual(bench.main(["--prompt", "secret", "--output", str(output)]), 1)
            report = json.loads(output.read_text())
            self.assertEqual(report["status"], "error")
            self.assertEqual(len(report["samples"]), 1)
            self.assertIsNone(report["samples"][0]["completion_tokens"])


if __name__ == "__main__":
    unittest.main()
