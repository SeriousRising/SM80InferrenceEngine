#!/usr/bin/env python3
"""Measure the pinned eight-prompt Qwen workload on an already running endpoint."""

import argparse
import ast
import concurrent.futures
import hashlib
import json
import threading
import time
import urllib.request
import uuid
from pathlib import Path


PROMPT_SCRIPT_SHA256 = "c45f3c794c9ef96d05679dde9e1820707f5ba14af0b1f7f83ffdef8b8993fe54"
SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "stream": False,
    "chat_template_kwargs": {"enable_thinking": False},
}


def load_prompts(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROMPT_SCRIPT_SHA256:
        raise ValueError("unexpected upstream conc8.py SHA-256")
    for node in ast.parse(raw).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "P" for t in node.targets):
            prompts = ast.literal_eval(node.value)
            if len(prompts) == len(set(prompts)) == 8 and all(isinstance(p, str) for p in prompts):
                return prompts
    raise ValueError("expected eight distinct coding prompts")


def batches(repeats, unseeded):
    yield "warmup", 64, 53, False
    yield "greedy-check", 96, 71, True
    for r in range(repeats):
        yield f"fixed-{r + 1}", 192, 73000 + 101 * r, False
    for r in range(repeats):
        yield f"seeded-{r + 1}", 800, 31000 + 101 * r, False
    for r in range(unseeded):
        yield f"unseeded-{r + 1}", 800, None, False


def measure(url, model, prompts, cap, seed, greedy, native_health, start_group=None):
    ready = threading.Barrier(len(prompts) + 1, timeout=10)

    def request(pair):
        i, prompt = pair
        body = {**SAMPLING, "model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": cap}
        if seed is not None:
            body["seed"] = seed + i
        if start_group is not None:
            body["start_group"] = {"id": start_group, "count": len(prompts), "index": i}
        if greedy:
            body.update(temperature=0, top_k=-1, top_p=1)
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        ready.wait()
        with urllib.request.urlopen(req, timeout=900) as response:
            obj = json.load(response)
        choice = obj["choices"][0]
        count = obj["usage"]["completion_tokens"]
        content = choice["message"].get("content")
        if (obj["model"] != model or not isinstance(content, str) or not content.strip()
                or type(count) is not int or not 0 < count <= cap
                or choice["finish_reason"] not in ("stop", "length")
                or choice["message"].get("reasoning_content")
                or (obj["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens")):
            raise RuntimeError(f"unexpected completion on prompt {i}")
        return {"tokens": count, "finish": choice["finish_reason"],
                "content_sha256": hashlib.sha256(content.encode()).hexdigest()}

    stopped = threading.Event()
    observed = []

    def sample_inflight():
        while not stopped.is_set():
            try:
                with urllib.request.urlopen(url + "/health", timeout=2) as response:
                    observed.append(json.load(response)["inflight"])
            except OSError:
                pass
            stopped.wait(0.06)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        futures = [pool.submit(request, pair) for pair in enumerate(prompts)]
        monitor = threading.Thread(target=sample_inflight) if native_health else None
        if monitor:
            monitor.start()
        try:
            start = time.perf_counter()
            ready.wait()
            rows = [f.result() for f in futures]
            wall = time.perf_counter() - start
        finally:
            stopped.set()
            if monitor:
                monitor.join()
    peak = max(observed, default=None)
    if native_health and peak != len(prompts):
        raise RuntimeError(f"peak native in-flight count was {peak}")
    tokens = sum(row["tokens"] for row in rows)
    return {"tokens": tokens, "wall_s": wall, "tok_s": tokens / wall, "requests": rows, "peak_inflight": peak}


def save_progress(path, result):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-script", required=True, type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:18428")
    parser.add_argument("--model", default="qwen3.8-flash-next")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--unseeded-repeats", type=int, default=2)
    parser.add_argument("--native-health", action="store_true")
    parser.add_argument("--replay-greedy", action="store_true",
                        help="repeat the greedy checks concurrently and one request at a time after timing")
    parser.add_argument("--ordered-greedy", action="store_true",
                        help="check two synchronized native groups in fixed request order after timing")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true", help="send requests; otherwise print the protocol")
    args = parser.parse_args()
    if args.repeats < 1 or args.unseeded_repeats < 0:
        parser.error("repeats must be positive and unseeded-repeats nonnegative")
    prompts = load_prompts(args.upstream_script)
    schedule = list(batches(args.repeats, args.unseeded_repeats))
    result = {"prompt_script_sha256": PROMPT_SCRIPT_SHA256, "model": args.model,
              "sampling": SAMPLING, "concurrency": len(prompts), "batches": []}
    if not args.execute:
        print(json.dumps({**result, "schedule": schedule, "replay_greedy": args.replay_greedy,
                          "ordered_greedy": args.ordered_greedy}, indent=2))
        return
    if args.output is None:
        parser.error("--execute requires --output")
    url = args.url.rstrip("/")
    with args.output.open("x") as dest:
        json.dump(result, dest)
    for name, cap, seed, greedy in schedule:
        values = measure(url, args.model, prompts, cap, seed, greedy, args.native_health)
        result["batches"].append({"name": name, "cap": cap, "seed_base": seed, "greedy": greedy, **values})
        save_progress(args.output, result)
        print(f"{name} {values['tokens']} tokens in {values['wall_s']:.4f}s = {values['tok_s']:.2f} tok/s", flush=True)
    if args.replay_greedy:
        result["greedy_replay"] = measure(url, args.model, prompts, 96, 71, True, args.native_health)["requests"]
        result["greedy_serial"] = [
            measure(url, args.model, [prompt], 96, 71 + i, True, False)["requests"][0]
            for i, prompt in enumerate(prompts)
        ]
        save_progress(args.output, result)
    if args.ordered_greedy:
        result["greedy_ordered"] = [
            measure(url, args.model, prompts, 96, 71, True,
                    args.native_health, uuid.uuid4().hex)["requests"]
            for _ in range(2)
        ]
        save_progress(args.output, result)


if __name__ == "__main__":
    main()
