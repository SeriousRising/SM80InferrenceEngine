#!/usr/bin/env python3
"""Replay the ten stock cold groups at a cut shared by 64- and 80-row prefill."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from http.client import HTTPException
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "frozen"))
import bench_cmp170_groups as stock

DOCUMENT_SHA = "7adeafe169dc4f3c1dadfe25ab1f91474be5920a6e5bc77e8c597e72a5074470"
CUTS = {"8k": 8320, "96k": 96000}
CASES = tuple((depth, trial) for trial in range(5) for depth in CUTS)


def validate_cut(cut, common):
    if type(cut) is not int or cut <= 0 or cut % 64 or cut % 80 or cut >= common:
        raise stock.StreamError(f"Bad fixed cut {cut!r} for {common} common tokens")
    return cut


def run_group(args, document, depth, trial, expected):
    bodies = [stock.chat_body(depth, trial, index, document) for index in range(3)]
    for body in bodies:
        if type(body["max_tokens"]) is not int or body["max_tokens"] != 512 or body["stream"] is not True:
            raise stock.StreamError("Expected a streaming POST capped at 512 tokens")
    prompt_ids = [stock.validate_ids(stock.tokenize(args, body)) for body in bodies]
    counts = list(map(len, prompt_ids))
    hashes = [stock.digest(ids) for ids in prompt_ids]
    common = stock.common_prefix(prompt_ids)
    cut = validate_cut(CUTS[depth], common)
    if (counts, hashes, common) != (expected["counts"], expected["hashes"], expected["common"]):
        raise stock.StreamError(f"{depth} trial {trial} /tokenize differs from stock reference")
    # The server only uses this opaque ID to assemble a start group. Both processes get
    # identical bytes, with distinct IDs for each group within either process.
    group = sha256(f"cmp170-width-study:{depth}:{trial}".encode()).hexdigest()[:32]
    for index, body in enumerate(bodies):
        body.update(start_group={"id": group, "count": len(bodies), "index": index}, shared_prefixes=[cut])

    with args.log.open("rb") as log:
        log.seek(0, 2)
        epoch_start = time.time()
        with ThreadPoolExecutor(len(bodies)) as pool:
            streams = list(pool.map(partial(stock.read_stream, args.url), bodies, counts))
        epoch_end = time.time()
        data = log.read()
    generated = stock.native_ids(data, dict(zip(counts, streams)))
    origin = min(stream.begin for stream in streams)
    branches = []
    for index, (count, prompt_hash, stream, body) in enumerate(zip(counts, hashes, streams, bodies)):
        if (stream.tokens, stream.finish, stream.cached) != (512, "length", 0):
            raise stock.StreamError(
                f"{depth} trial {trial} branch {index} expected length/512/0 cached, "
                f"got {stream.finish}/{stream.tokens}/{stream.cached}"
            )
        branches.append(dict(
            prompt_tokens=count, prompt_hash=prompt_hash, cached=stream.cached,
            tokens=stream.tokens, finish=stream.finish, ids_hash=stock.digest(generated[count]),
            text_hash=stream.text_hash, post_hash=sha256(json.dumps(body).encode()).hexdigest(),
            first_s=stream.first - stream.begin, total_s=stream.end - stream.begin,
            begin_offset_s=stream.begin - origin, first_text_offset_s=stream.first - origin,
            last_text_offset_s=stream.last - origin, done_offset_s=stream.end - origin,
        ))
    first = min(branch["first_text_offset_s"] for branch in branches)
    latest_first = max(branch["first_text_offset_s"] for branch in branches)
    total = max(branch["done_offset_s"] for branch in branches)
    return dict(
        depth=depth, trial=trial, shared=cut, common_tokens=common, group_id=group,
        epoch_start=epoch_start, epoch_end=epoch_end, branches=branches,
        first_s=first, last_client_first_text_s=latest_first, total_s=total,
        rounds=[line for line in data.decode(errors="replace").splitlines() if "mean emitted" in line],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--port", type=int, default=18431, help="loopback server port")
    parser.add_argument("--doc", type=Path, help="stock workload document")
    parser.add_argument("--log", type=Path, help="live native request log")
    parser.add_argument("--out", type=Path, help="new private NDJSON receipt")
    parser.add_argument("--execute", action="store_true", help="send the requests and write the receipt")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("port must be 1..65535")
    args.url = f"http://127.0.0.1:{args.port}"
    if not args.execute:
        print(f"Dry run against {args.url}. A separate operator handles the prime.")
        for depth, trial in CASES:
            print(f"{depth} trial={trial} seed={93 + trial} cap=512 clients=3 hint={CUTS[depth]}")
        return 0
    if None in (args.doc, args.log, args.out):
        parser.error("--execute requires --doc, --log, and --out")

    args.base_url = args.url + "/v1"
    args.timeout = stock.TIMEOUT
    try:
        if args.out.exists() or args.out.is_symlink():
            raise stock.StreamError(f"Receipt already exists at {args.out}")
        if not args.log.is_file():
            raise stock.StreamError(f"Expected a live log file at {args.log}")
        if sha256(args.doc.read_bytes()).hexdigest() != DOCUMENT_SHA:
            raise stock.StreamError("Workload document SHA-256 differs from the stock document")
        document = args.doc.read_text(encoding="utf-8")
        manifest = json.loads((HERE / "stock-prompts.json").read_text(encoding="utf-8"))
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.out.parent) as receipt:
            for depth, trial in CASES:
                try:
                    row = run_group(args, document, depth, trial, manifest[f"{depth}:{trial}"])
                except (OSError, ValueError, KeyError, TypeError, HTTPException) as exc:
                    raise stock.StreamError(f"{depth} trial {trial}: {exc}") from exc
                print(json.dumps(row), file=receipt)
                print(f"{depth} trial={trial} cut={row['shared']} completion_tokens=1536", flush=True)
            receipt.flush()
            args.out.hardlink_to(receipt.name)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Width study failed. {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
