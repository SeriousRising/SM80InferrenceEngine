#!/usr/bin/env python3
"""Replay the CMP170 three-client native decode groups."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http import client
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import time
from typing import NamedTuple
from urllib.error import HTTPError
from urllib.request import HTTPHandler, HTTPSHandler, build_opener
import uuid

if __package__:
    from .bench_branches import common_prefix, tokenize
    from .bench_chat import StreamError, normalize_base_url, positive_int, sse_events
    from .bench_chat_overlap import digest, request
    from .bench_cmp170_replay import validate_ids
else:
    from bench_branches import common_prefix, tokenize
    from bench_chat import StreamError, normalize_base_url, positive_int, sse_events
    from bench_chat_overlap import digest, request
    from bench_cmp170_replay import validate_ids

MODEL = "qwen3.8-flash-next"
CAP = 512
REPEATED_CAP = 128
TIMEOUT = 360
DEPTH_CHARS = {"8k": 33000, "96k": 330000, "185k": 625000}
MIXED_DEPTHS = ("short", "96k", "8k")
MIXED_COUNTS = ((1, 1800), (80000, 110000), (6500, 11000))
QUESTIONS = (
    "Summarize the experiments in detail.",
    "Report the exact numbers and explain which tests support each result in detail.",
    "Compare the two graphics cards and the model serving experiments and explain how the timing data was collected.",
)
NATIVE_RECORD = re.compile(
    rb"sm80-serve request: status=(stop|length) prompt_tokens=(\d+) "
    rb"completion_tokens=(\d+) generated_ids=(\[[0-9, ]*\]) "
    rb"detokenize_ms=\d+\.\d{3} decode_calls=\d+ total_ms=\d+\.\d{3} cached_tokens=(\d+)"
)
GROUP_PREFILL_RECORD = b"sm80-serve: start group shared_tokens="


class StreamResponse(client.HTTPResponse):
    def _read_chunk_line(self, name):
        line = self.fp.readline(client._MAXLINE + 1)
        if len(line) > client._MAXLINE:
            raise client.LineTooLong(name)
        if not line.endswith(b"\r\n") or b"\r" in line[:-2]:
            raise client.HTTPException(f"Missing CRLF at end of HTTP {name}")
        return line[:-2]

    def _get_chunk_left(self):
        # Keep http.client's chunk state and body reads, but validate each framing boundary.
        if self.chunk_left:
            return self.chunk_left
        if self.chunk_left == 0 and self._safe_read(2) != b"\r\n":
            raise client.HTTPException("Invalid HTTP chunk-data delimiter")

        header = self._read_chunk_line("chunk header")
        size = re.fullmatch(rb"([0-9a-fA-F]+)(?:[ \t]*;.*)?", header)
        if size is None:
            raise client.HTTPException("Invalid HTTP chunk size")
        chunk_left = int(size.group(1), 16)
        if chunk_left == 0:
            while self._read_chunk_line("chunk trailer"):
                pass
            self._close_conn()
            chunk_left = None
        self.chunk_left = chunk_left
        return chunk_left


class StreamHTTPConnection(client.HTTPConnection):
    response_class = StreamResponse


class StreamHTTPSConnection(client.HTTPSConnection):
    response_class = StreamResponse


class StreamHandler(HTTPHandler, HTTPSHandler):
    def do_open(self, http_class, req, **kwargs):
        connection = StreamHTTPSConnection if http_class is client.HTTPSConnection else StreamHTTPConnection
        return super().do_open(connection, req, **kwargs)


STREAM_OPENER = build_opener(StreamHandler())


class Completion(NamedTuple):
    begin: float
    first: float
    last: float
    end: float
    text_hash: str
    tokens: int
    cached: int
    finish: str


def chat_body(depth, trial, index, document, *, family=None, cap=CAP, sampling="greedy", seed=None):
    if depth == "mixed":
        chars = (5000, DEPTH_CHARS["96k"], DEPTH_CHARS["8k"])[index]
    else:
        chars = DEPTH_CHARS[depth]
    if family is None:
        heading = f"Group trial {trial} at {depth}."
        tail = ""
    else:
        heading = f"Shared-prefill document {depth}/{family}."
        tail = f" Review pass {trial + 1}."
    prompt = f"{heading}\n{document[:chars]}\n\n{QUESTIONS[index]}{tail} Write at least 900 words."
    body = {
        "model": MODEL,
        "temperature": 0,
        "seed": 93 + trial if seed is None else seed,
        "max_tokens": cap,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": prompt}],
    }
    if sampling == "sample":
        body.update(temperature=0.7, top_p=0.9)
    return body


def read_stream(url, body, prompt_count, *, ready=None, check_event=None):
    cap = body.get("max_tokens", CAP)
    req = request(url + "/v1/chat/completions", json.dumps(body).encode())
    if ready is not None:
        ready()
    begin = time.monotonic()
    first, last, finish, usage = None, None, None, None
    text = sha256()
    with STREAM_OPENER.open(req, timeout=TIMEOUT) as response:
        if response.status != 200:
            raise StreamError(f"Expected HTTP 200 for the completion, received {response.status}")
        media_type = response.headers.get_content_type()
        if media_type != "text/event-stream":
            raise StreamError(f"Expected text/event-stream for the completion, received {media_type}")
        for payload in sse_events(response):
            if payload == "[DONE]":
                end = time.monotonic()
                if response.read().strip():
                    raise StreamError("Unexpected response data after [DONE]")
                break
            event = json.loads(payload)
            if not isinstance(event, dict) or "error" in event:
                raise StreamError("Server sent an invalid or error completion event")
            choices = event.get("choices")
            if not isinstance(choices, list) or len(choices) > 1:
                raise StreamError("Expected one streamed choice or one usage event")
            if event.get("usage") is not None:
                if choices or finish is None or usage is not None or not isinstance(event["usage"], dict):
                    raise StreamError("Expected a single usage object after finish")
                usage = event["usage"]
            for choice in choices:
                if (finish is not None or not isinstance(choice, dict)
                        or type(choice.get("index")) is not int or choice["index"] != 0):
                    raise StreamError("Expected choice index 0 before finish")
                delta = choice.get("delta")
                if not isinstance(delta, dict):
                    raise StreamError("Expected a completion delta object")
                piece = delta.get("content")
                if piece is not None and not isinstance(piece, str):
                    raise StreamError("Expected streamed text to be a string")
                if piece:
                    last = time.monotonic()
                    if first is None:
                        first = last
                    text.update(piece.encode())
                finish = choice.get("finish_reason")
                if finish is not None and finish not in ("stop", "length"):
                    raise StreamError("Expected finish_reason stop or length")
            if check_event is not None:
                check_event(event)
        else:
            raise StreamError("Stream ended before [DONE]")
    if first is None or finish is None or usage is None:
        raise StreamError("Expected text, finish_reason, and usage before [DONE]")

    if type(usage.get("prompt_tokens")) is not int or usage["prompt_tokens"] != prompt_count:
        raise StreamError("Usage prompt_tokens differs from /tokenize")
    tokens = usage.get("completion_tokens")
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if type(tokens) is not int or not 1 <= tokens <= cap or (finish == "length" and tokens != cap):
        raise StreamError(f"Usage completion_tokens does not agree with {finish} and cap {cap}")
    if type(usage.get("total_tokens")) is not int or usage["total_tokens"] != prompt_count + tokens:
        raise StreamError("Usage total_tokens differs from prompt_tokens plus completion_tokens")
    if type(cached) is not int or not 0 <= cached <= prompt_count:
        raise StreamError("Usage cached_tokens is missing or out of range")
    return Completion(begin, first, last, end, text.hexdigest(), tokens, cached, finish)


def native_ids(data, streams):
    by_prompt_count = {}
    for line in data.splitlines(keepends=True):
        if not line.startswith(b"sm80-serve request:") and b"generated_ids=" not in line:
            continue
        if not line.endswith(b"\n"):
            raise StreamError("Unterminated native generated_ids record in appended log")
        matched = NATIVE_RECORD.fullmatch(line.removesuffix(b"\n").removesuffix(b"\r"))
        if matched is None:
            raise StreamError("Malformed native generated_ids record in appended log")
        finish, prompt, tokens, encoded, cached = matched.groups()
        prompt = int(prompt)
        if prompt in by_prompt_count:
            raise StreamError(f"Duplicate native generated_ids record for {prompt} prompt tokens")
        if prompt not in streams:
            raise StreamError(f"Unexpected native generated_ids record for {prompt} prompt tokens")
        arm = streams[prompt]
        if (int(tokens), int(cached), finish.decode()) != (arm.tokens, arm.cached, arm.finish):
            raise StreamError(f"Native log counts or finish disagree with usage for {prompt} prompt tokens")
        try:
            ids = json.loads(encoded)
        except json.JSONDecodeError as exc:
            raise StreamError(f"Malformed native generated_ids for {prompt} prompt tokens") from exc
        validate_ids(ids)
        if len(ids) != arm.tokens:
            raise StreamError(f"Native generated_ids length differs from completion_tokens for {prompt} prompt tokens")
        by_prompt_count[prompt] = ids
    missing = streams.keys() - by_prompt_count.keys()
    if missing:
        raise StreamError(f"Missing native generated_ids records for prompt counts {sorted(missing)}")
    return by_prompt_count


def native_group_prefill(data, common):
    line = None
    for record in data.splitlines(keepends=True):
        if not record.startswith(GROUP_PREFILL_RECORD):
            continue
        if line is not None:
            raise StreamError("Duplicate native start group prefill record in appended log")
        line = record
    if line is None:
        return None, None
    match = re.fullmatch(GROUP_PREFILL_RECORD + rb"(\d+) cut_tokens=(\d+)\r?\n", line)
    if match is None:
        raise StreamError("Malformed native start group prefill record in appended log")
    shared, cut = map(int, match.groups())
    if not 0 <= cut <= shared <= common or cut >= common:
        raise StreamError("Native start group prefill counts disagree with the common prefix or lookahead")
    return shared, cut


def run_group(args, document, depth, trial, *, family=None, expected_prefix=None):
    repeated = family is not None
    options = dict(family=family, cap=args.max_tokens, sampling=args.sampling,
                   seed=args.seed + trial) if repeated else {}
    bodies = [chat_body(depth, trial, index, document, **options) for index in range(len(QUESTIONS))]
    prompt_ids = [validate_ids(tokenize(args, body)) for body in bodies]
    counts = list(map(len, prompt_ids))
    if len(set(counts)) != len(counts):
        raise StreamError(f"Expected distinct /tokenize prompt counts, got {counts}")
    mixed = depth == "mixed"
    if mixed and any(not low <= count <= high for count, (low, high) in zip(counts, MIXED_COUNTS)):
        raise StreamError(f"Expected mixed prompt depths short <=1800, ~96k, ~8k in index order, got {counts}")
    shared = common_prefix(prompt_ids)
    if not 0 < shared < min(counts):
        raise StreamError("Expected a shared token prefix that forks before the end of every prompt")
    if repeated:
        prefix_hash = digest(prompt_ids[0][:shared])
        if expected_prefix is not None and (shared, prefix_hash) != expected_prefix:
            raise StreamError(f"Common token prefix changed across rounds for {depth} family {family}")
    group = uuid.uuid4().hex
    for index, body in enumerate(bodies):
        body.update(start_group={"id": group, "count": len(bodies), "index": index}, shared_prefixes=[shared])

    def measure(index):
        try:
            return read_stream(args.url, bodies[index], counts[index])
        except HTTPError as exc:
            raise StreamError(f"Branch {index} returned HTTP {exc.code}") from exc
        except (ValueError, OSError, client.HTTPException) as exc:
            raise StreamError(f"Branch {index} failed ({exc})") from exc

    with args.log.open("rb") as log:
        log.seek(0, 2)
        epoch_start = time.time()
        with ThreadPoolExecutor(len(bodies)) as pool:
            arms = list(pool.map(measure, range(len(bodies))))
        epoch_end = time.time()
        # The native server logs each request before sending its finish and [DONE].
        data = log.read()
    generated = native_ids(data, dict(zip(counts, arms)))

    origin = min(arm.begin for arm in arms)
    branches = []
    for index, (values, arm) in enumerate(zip(prompt_ids, arms)):
        if repeated and (arm.finish != "length" or arm.tokens != args.max_tokens):
            raise StreamError(
                f"Branch {index} ended with {arm.finish} after {arm.tokens} of {args.max_tokens} tokens"
            )
        ids = generated[len(values)]
        branch = dict(prompt_tokens=len(values), cached=arm.cached, tokens=arm.tokens, finish=arm.finish,
                      prompt_hash=digest(values), ids_hash=digest(ids), text_hash=arm.text_hash,
                      first_s=arm.first - arm.begin, total_s=arm.end - arm.begin,
                      begin_offset_s=arm.begin - origin, first_text_offset_s=arm.first - origin,
                      last_text_offset_s=arm.last - origin, done_offset_s=arm.end - origin)
        if mixed:
            branch.update(index=index, depth=MIXED_DEPTHS[index], ids=ids)
        elif repeated:
            branch.update(index=index, ids=ids)
        branches.append(branch)

    end = max(arm.end for arm in arms)
    first = min(arm.first for arm in arms)
    nout = sum(arm.tokens for arm in arms)
    total = end - origin
    after_first = end - first
    row = dict(depth=depth, trial=trial, shared=shared, epoch_start=epoch_start, epoch_end=epoch_end,
               branches=branches, total_tok_s=nout / total if total > 0 else None,
               after_first_tok_s=(nout - len(arms)) / after_first if after_first > 0 else None,
               rounds=[line for line in data.decode(errors="replace").splitlines() if "mean emitted" in line])
    if mixed:
        row["overlap_s"] = max(0, min(arm.last for arm in arms) - max(arm.first for arm in arms))
    elif repeated:
        reported_shared, reported_cut = native_group_prefill(data, shared)
        row.update(family=family, group_id=group, prompt_prefix_hash=prefix_hash,
                   sampling=args.sampling, seed=bodies[0]["seed"], max_tokens=args.max_tokens,
                   requests_finished=len(generated), first_s=first - origin, total_s=total,
                   reported_shared=reported_shared, reported_cut=reported_cut)
    return row


def family_range(value):
    try:
        first, separator, last = value.partition(":")
        start = int(first)
        end = int(last) if separator else start
        if start <= end:
            return range(start, end + 1)
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected an integer or an ascending inclusive START:END range")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="Run against an idle native server with --max-batch of at least three and its live log. "
               "Use fresh family IDs when reusing a server process. "
               "Mixed timings are descriptive. Overlap is the intersection of the three first-to-last "
               "text intervals. Keep the receipt private.",
    )
    parser.add_argument("--url", default="http://127.0.0.1:18431", help="native server URL, optionally ending in /v1")
    parser.add_argument("--doc", type=Path, help="UTF-8 workload document")
    parser.add_argument("--log", type=Path, help="live native server log")
    parser.add_argument("--out", type=Path, help="new private NDJSON receipt")
    parser.add_argument("--rounds", type=positive_int, help="homogeneous rounds (default 3)")
    parser.add_argument("--depths", choices=tuple(DEPTH_CHARS), nargs="+", help="homogeneous depths (default 8k 96k)")
    parser.add_argument("--mixed", action="store_true", help="run one short, 96k, 8k parity group")
    parser.add_argument("--family", type=family_range,
                        help="repeat each depth/family consecutively (integer or inclusive START:END)")
    parser.add_argument("--max-tokens", type=positive_int, help="completion cap with --family (default 128)")
    parser.add_argument("--sampling", choices=("greedy", "sample"), help="decoding mode with --family (default greedy)")
    parser.add_argument("--seed", type=int, help="first round's seed with --family (default 93, increments each round)")
    parser.add_argument("--execute", action="store_true", help="send requests and write the receipt (default dry run)")
    args = parser.parse_args(argv)
    if args.mixed and (args.rounds is not None or args.depths is not None):
        parser.error("--mixed runs one group and cannot be combined with --rounds or --depths")
    if args.family is not None and args.mixed:
        parser.error("--family cannot be combined with --mixed")
    if args.family is None and any(x is not None for x in (args.max_tokens, args.sampling, args.seed)):
        parser.error("--max-tokens, --sampling, and --seed require --family")
    if args.execute and (args.doc is None or args.log is None or args.out is None):
        parser.error("--execute requires --doc, --log, and --out")

    depths = ("mixed",) if args.mixed else tuple(args.depths or ("8k", "96k"))
    rounds = 1 if args.mixed else args.rounds or 3
    if args.family is not None:
        if len(set(depths)) != len(depths):
            parser.error("--family requires distinct depths")
        args.max_tokens = args.max_tokens or REPEATED_CAP
        args.sampling = args.sampling or "greedy"
        args.seed = 93 if args.seed is None else args.seed
        if not 0 <= args.seed <= 2**64 - rounds:
            parser.error("each round's seed must be an unsigned 64-bit integer")
        groups = ((depth, trial, family) for depth in depths for family in args.family for trial in range(rounds))
    else:
        groups = ((depth, trial, None) for trial in range(rounds) for depth in depths)
    try:
        args.url = normalize_base_url(args.url).removesuffix("/v1")
        if not args.execute:
            print(f"Dry run. Use --execute to send requests to {args.url}. No warmup.")
            for depth, trial, family in groups:
                label = "mixed (short, 96k, 8k)" if depth == "mixed" else depth
                if family is None:
                    print(f"{label} trial={trial} seed={93 + trial} max_tokens={CAP} clients={len(QUESTIONS)}")
                else:
                    print(f"{label} family={family} trial={trial} seed={args.seed + trial} "
                          f"max_tokens={args.max_tokens} clients={len(QUESTIONS)} sampling={args.sampling}")
            return 0

        if args.out.exists() or args.out.is_symlink():
            raise StreamError(f"Receipt already exists at {args.out}")
        if not args.log.is_file():
            raise StreamError(f"Live native log is not a regular file at {args.log}")
        document = args.doc.read_text(encoding="utf-8")
        required_chars = DEPTH_CHARS["96k"] if args.mixed else max(DEPTH_CHARS[d] for d in depths)
        if len(document) < required_chars:
            raise StreamError(f"The selected workload requires at least {required_chars} characters, got {len(document)}")
        args.base_url = args.url + "/v1"
        args.timeout = TIMEOUT
        prefix_by_family = {}
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.out.parent) as receipt:
            for depth, trial, family in groups:
                label = depth if family is None else f"{depth} family={family}"
                try:
                    row = run_group(args, document, depth, trial, family=family,
                                    expected_prefix=prefix_by_family.get((depth, family)))
                except HTTPError as exc:
                    raise StreamError(f"{label} trial {trial} /tokenize returned HTTP {exc.code}") from exc
                except (ValueError, KeyError, TypeError, OSError, client.HTTPException) as exc:
                    raise StreamError(f"{label} trial {trial} failed ({exc})") from exc
                if family is not None:
                    prefix_by_family[(depth, family)] = row["shared"], row["prompt_prefix_hash"]
                print(json.dumps(row), file=receipt)
                print(f"{label} trial={trial} completion_tokens={sum(b['tokens'] for b in row['branches'])}",
                      flush=True)
            receipt.flush()
            try:
                args.out.hardlink_to(receipt.name)
            except FileExistsError as exc:
                raise StreamError(f"Receipt already exists at {args.out}") from exc
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Group replay failed. {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
