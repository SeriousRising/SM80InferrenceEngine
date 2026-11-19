#!/usr/bin/env python3
"""Replay the frozen CMP170 tokenizer-prefix workload with synchronized groups."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPException
import json
from pathlib import Path
import re
import sys
from threading import Barrier
import time
from types import SimpleNamespace
from typing import NamedTuple
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

# Running the benchmark directly must leave a fresh checkout untouched on dry run.
if __name__ == "__main__":
    sys.dont_write_bytecode = True

if __package__:
    from . import bench_cmp170_groups as bench
    from .bench_branches import common_prefix, tokenize
    from .bench_cmp170_cache_questions import CHUNK, QUESTIONS, load_document
else:
    import bench_cmp170_groups as bench
    from bench_branches import common_prefix, tokenize
    from bench_cmp170_cache_questions import CHUNK, QUESTIONS, load_document

STARTS = (0, 25_000, 125_500, 309_000, 580_000)
DEPTHS = ("8k", "96k")
CAP = bench.REPEATED_CAP
PREFIX_LIMIT = 262144


class Group(NamedTuple):
    label: str
    depth: str
    family: int
    revisit: bool
    bodies: list[dict]


def workloads(document):
    families = tuple(QUESTIONS.values())
    for family, start in enumerate(STARTS):
        for depth in DEPTHS:
            end = start + bench.DEPTH_CHARS[depth]
            prefix = (f"SM80 study {depth} document {family}.\n{document[start:end]}\n\n"
                      "Write a detailed explanation of at least 800 words. ")
            for visit, questions in enumerate(families[family % len(families)]):
                label = f"{depth}-{family}-" + ("revisit" if visit else "first")
                bodies = []
                for index, question in enumerate(questions):
                    body = dict(model=bench.MODEL, messages=[dict(role="user", content=prefix + question)],
                                chat_template_kwargs={"enable_thinking": False}, max_tokens=CAP,
                                seed=310 + family, temperature=0, stream=True, stream_options={"include_usage": True},
                                shared_prefixes=[PREFIX_LIMIT],
                                start_group=dict(id="tokenizer-study-" + label, count=3, index=index))
                    if family == 4:
                        body.update(temperature=.7, top_p=.9)
                    bodies.append(body)
                yield Group(label, depth, family, bool(visit), bodies)


def body_hashes(group):
    return [sha256(json.dumps(body).encode()).hexdigest() for body in group.bodies]


def freeze(groups, checkpoint):
    from transformers import AutoTokenizer
    if __package__:
        from .tokenize_prompt import encode_chat
    else:
        from tokenize_prompt import encode_chat

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    plan, earlier = {}, {}
    for group in groups:
        ids = [encode_chat(tokenizer, body["messages"], body["chat_template_kwargs"]) for body in group.bodies]
        common = common_prefix(ids)
        cut = (common - 1) // CHUNK * CHUNK
        counts = list(map(len, ids))
        if len(set(counts)) != 3 or cut <= 8000:
            raise bench.StreamError(f"{group.label} needs three distinct counts and a document prefix")
        key = (group.depth, group.family)
        if group.revisit:
            old_cut, owner = earlier[key]
            if cut != old_cut or common_prefix([owner, *ids]) <= cut:
                raise bench.StreamError(f"{group.label} does not reuse the first visit's cut")
        else:
            if any(common_prefix([other, ids[0]]) >= CHUNK for _, other in earlier.values()):
                raise bench.StreamError(f"{group.label} shares an earlier document's first chunk")
            earlier[key] = cut, ids[0]
        plan[group.label] = dict(common=common, cut=cut, counts=counts, prompt_sha256=[bench.digest(row) for row in ids],
                                 body_sha256=body_hashes(group))
    return plan


def validate_plan(groups, plan):
    if not isinstance(plan, dict) or list(plan) != [group.label for group in groups]:
        raise bench.StreamError("Frozen plan must cover the twenty groups in workload order")
    for group in groups:
        row = plan[group.label]
        counts, common, cut, hashes = (row[key] for key in ("counts", "common", "cut", "prompt_sha256"))
        if (not isinstance(counts, list) or len(counts) != 3 or any(type(n) is not int for n in counts)
                or len(set(counts)) != 3 or type(common) is not int or type(cut) is not int
                or not 8000 < cut == (common - 1) // CHUNK * CHUNK < common <= min(counts)
                or max(counts) >= PREFIX_LIMIT
                or not isinstance(hashes, list) or len(hashes) != 3
                or any(not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes)
                or row["body_sha256"] != body_hashes(group)):
            raise bench.StreamError(f"{group.label} differs from the frozen request plan")


def trial(url, logfile, ctx, group, pool):
    barrier = Barrier(3)

    def call(index):
        barrier.wait(timeout=15)
        return bench.read_stream(url, group.bodies[index], ctx["counts"][index])

    with logfile.open("rb") as log:
        log.seek(0, 2)
        at = time.monotonic()
        epoch = time.time()
        streams = list(pool.map(call, range(3)))
        raw = log.read()
    ids = bench.native_ids(raw, dict(zip(ctx["counts"], streams, strict=True)))
    _, reported = bench.native_group_prefill(raw, ctx["common"])
    if reported is not None and reported != ctx["cut"]:
        raise bench.StreamError(f"{group.label} native group cut differs from the frozen cut")
    origin = min(r.begin for r in streams)
    branches = []
    expected_cached = ctx["cut"] if group.revisit else 0
    for index, (r, n) in enumerate(zip(streams, ctx["counts"], strict=True)):
        if r.cached != expected_cached:
            raise bench.StreamError(f"{group.label} client {index} cached {r.cached} tokens, expected {expected_cached}")
        if (r.tokens, r.finish) != (CAP, "length"):
            raise bench.StreamError(f"{group.label} client {index} did not reach the {CAP}-token cap")
        branches.append(dict(index=index, count=n, cached=r.cached, tokens=r.tokens, finish=r.finish,
                             prompt_sha256=ctx["prompt_sha256"][index], body_sha256=ctx["body_sha256"][index],
                             ids=ids[n], ids_sha256=bench.digest(ids[n]), text_sha256=r.text_hash,
                             post_s=r.begin-origin, first_s=r.first-origin, last_s=r.last-origin, done_s=r.end-origin))
    return dict(case=group.label, depth=group.depth, family=group.family, revisit=group.revisit,
                common=ctx["common"], cut=ctx["cut"], reported_cut=reported, epoch_start=epoch+origin-at,
                earliest_first_s=min(r.first for r in streams)-origin, latest_first_s=max(r.first for r in streams)-origin,
                makespan_s=max(r.end for r in streams)-origin, branches=branches)


def run(args, groups, plan):
    validate_plan(groups, plan)
    with args.out.open("x") as out, ThreadPoolExecutor(max_workers=3) as pool:
        for group in groups:
            row = trial(args.url, args.log, plan[group.label], group, pool)
            print(json.dumps(row), file=out, flush=True)
            print(group.label, round(row["latest_first_s"], 3), [b["cached"] for b in row["branches"]], flush=True)
        endpoint = SimpleNamespace(base_url=args.url, timeout=90)
        for group in groups:
            hashes = [bench.digest(bench.validate_ids(tokenize(endpoint, body))) for body in group.bodies]
            if hashes != plan[group.label]["prompt_sha256"]:
                raise bench.StreamError(f"{group.label} live prompt hashes differ from the frozen plan")
            print(json.dumps(dict(tokenize_case=group.label, prompt_sha256=hashes)), file=out, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze", type=Path, metavar="CHECKPOINT")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--doc", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:18431")
    args = parser.parse_args(argv)
    if not args.execute and not args.freeze:
        print("Dry run. Twenty synchronized three-client groups with changed questions at 8k and 96k.")
        return
    if not args.doc or not args.plan:
        parser.error("--freeze and --execute require --doc and --plan")
    if args.execute:
        if not args.log or not args.out:
            parser.error("--execute requires --log and a fresh --out")
        try:
            args.url = bench.normalize_base_url(args.url)
            endpoint = urlsplit(args.url)
            if endpoint.scheme != "http" or endpoint.hostname not in ("127.0.0.1", "::1") or endpoint.path:
                raise ValueError("--url must be an HTTP loopback origin")
            if getproxies().get("http") and not proxy_bypass(endpoint.netloc):
                raise ValueError("--url must bypass the configured HTTP proxy")
        except ValueError as exc:
            parser.error(str(exc))
    try:
        groups = list(workloads(load_document(args.doc)))
        if args.freeze:
            plan = freeze(groups, args.freeze)
            with args.plan.open("x") as out:
                print(json.dumps(plan, indent=2), file=out)
        else:
            run(args, groups, json.loads(args.plan.read_bytes()))
    except (ValueError, OSError, HTTPException, KeyError, TypeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
