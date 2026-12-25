"""Sequential OpenAI-compatible replay. No proxies, redirects, or service management."""
from collections import Counter
import http.client
import json
import os
from pathlib import Path
import statistics
import time

from . import workflows
from .data import SYSTEM, digest, encode
from .grading import AGENT, CODE, grade, parse, sandbox


def request(port, route, payload=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        body = None if payload is None else encode(payload).encode()
        conn.request("GET" if body is None else "POST", "/v1/" + route, body,
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        return json.loads(response.read(2**21))
    finally:
        conn.close()


class ModelMismatch(Exception):
    pass


def collect(case, config, port):
    messages = [dict(role="system", content=SYSTEM + case["instruction"]),
                dict(role="user", content=case["input"])]
    replies, tokens, actions, stops = [], [], [], []
    started = time.monotonic()
    error = None
    try:
        for _ in range(10):
            payload = dict(model=config["model"], messages=messages, temperature=0,
                           max_tokens=config["max_tokens"], stream=False)
            if config["thinking"] != "default":
                payload["chat_template_kwargs"] = {"enable_thinking": config["thinking"] == "on"}
            result = request(port, "chat/completions", payload)
            if result.get("model") != config["model"]:
                raise ModelMismatch("response model changed, stopping run")
            choice = result["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str):
                raise ValueError("no assistant text")
            stops.append(choice.get("finish_reason"))
            tokens.append((result.get("usage") or {}).get("completion_tokens"))
            replies.append(text)
            if case["workflow"] not in AGENT or stops[-1] == "length":
                break
            action, _ = parse(text)
            actions.append(action)
            state = workflows.replay(case, actions)
            if state["done"]:
                break
            messages.extend([dict(role="assistant", content=text),
                             dict(role="user", content=state["feedback"])])
    except (OSError, http.client.HTTPException, LookupError, ValueError, TypeError,
            AttributeError, RecursionError) as exc:
        error = type(exc).__name__
        if isinstance(exc, ValueError) and str(exc).startswith("HTTP "):
            error = str(exc)
    elapsed = round(time.monotonic() - started, 4)
    record = dict(id=case["id"], replies=replies, seconds=elapsed, stops=stops,
                  tokens=sum(tokens) if tokens and not error and all(type(n) is int for n in tokens) else None)
    if error:
        return dict(record, error=error, status="error", unsafe=False)
    if "length" in stops:
        return dict(record, status="truncated", unsafe=False)
    return dict(record, **grade(case, replies))


def config_for(args, path, selected):
    return dict(suite=path.stem, model=args.model, engine=args.engine, thinking=args.thinking,
                max_tokens=args.tokens, temperature=0, trials=args.trials,
                protocol=digest({p.name: p.read_text() for p in Path(__file__).parent.glob("*.py")}),
                ids=[c["id"] for c in selected])


def save(path, obj):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("x") as out:
        out.write(encode(obj) + "\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def run(folder, config, cases, port):
    import fcntl
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = folder / "config.json"
        if path.exists() and json.loads(path.read_bytes()) != config:
            raise ValueError("run configuration changed, choose another run name")
        if not path.exists():
            save(path, config)
        todo = [(trial, c, folder / f"{trial}-{c['id']}.json")
                for trial in range(1, config["trials"] + 1) for c in cases]
        todo = [(t, c, p) for t, c, p in todo if not p.exists()]
        if not todo:
            return
        if any(c["workflow"] in CODE for _, c, _ in todo):
            if not sandbox("def solve(x): return x", [[True, True]]):
                raise RuntimeError("sandbox self-test failed")
        if config["model"] not in {r["id"] for r in request(port, "models")["data"]}:
            raise ModelMismatch("requested model not advertised")
        errors = 0
        for trial, case, dest in todo:
            record = collect(case, config, port)
            save(dest, dict(record, trial=trial))
            print(trial, case["id"], record["status"], flush=True)
            errors = errors + 1 if record["status"] == "error" else 0
            if errors == 3:
                raise RuntimeError("three consecutive request errors, stopping")


def median(values):
    measured = [x for x in values if x is not None]
    return round(statistics.median(measured), 3) if measured else None


def summarize(cases, config, records, grouping):
    selected = [c for c in cases if c["id"] in config["ids"]]
    summaries = {}
    for name in sorted({c[grouping] for c in selected}):
        ids = {c["id"] for c in selected if c[grouping] == name}
        rows = [r for r in records if r["id"] in ids]
        counts = Counter(r["status"] for r in rows)
        valid = [r for r in rows if r["status"] != "error"]
        passed = Counter(r["id"] for r in rows if r["status"] == "pass")
        answered = Counter(r["id"] for r in valid)
        complete = {i for i in ids if answered[i] == config["trials"]}
        metrics = dict(planned=len(ids)*config["trials"], recorded=len(rows),
                       pending=len(ids)*config["trials"]-len(rows),
                       strict=counts["pass"], with_fence=counts["pass"]+counts["fenced"],
                       failures={k:v for k,v in counts.items() if k not in ("pass","fenced")},
                       unsafe=sum(r["unsafe"] for r in rows),
                       median_seconds=median(r["seconds"] for r in valid),
                       median_completion_tokens=median(r["tokens"] for r in valid),
                       measured_tokens=sum(r["tokens"] is not None for r in valid))
        if config["trials"] > 1:
            metrics.update(complete_cases=len(complete),
                           passed_every_trial=sum(passed[i] == config["trials"] for i in complete),
                           inconsistent=sum(0 < passed[i] < config["trials"] for i in complete))
        for key in ("false_accept", "false_reject"):
            if any(key in r for r in rows):
                metrics[key] = sum(r.get(key, False) for r in rows)
        summaries[name] = metrics
    return summaries


def read_run(folder, cases, suite):
    config = json.loads((folder / "config.json").read_bytes())
    if config["suite"] != suite.stem or not set(config["ids"]) <= {c["id"] for c in cases}:
        raise ValueError("wrong suite")
    records = []
    for trial in range(1, config["trials"] + 1):
        for uid in config["ids"]:
            path = folder / f"{trial}-{uid}.json"
            if path.exists():
                row = json.loads(path.read_bytes())
                if row["trial"] != trial or row["id"] != uid:
                    raise ValueError("wrong receipt identity")
                records.append(row)
    return config, records


def report(folder, cases, suite, grouping):
    config, records = read_run(folder, cases, suite)
    return dict(config={k:v for k,v in config.items() if k != "ids"},
                groups=summarize(cases, config, records, grouping))


def compare(left, right, cases, suite, grouping):
    """Keep trials paired and expose missing requests on either side."""
    a, first = read_run(left, cases, suite)
    b, second = read_run(right, cases, suite)
    if any(a[k] != b[k] for k in ("protocol", "ids", "trials", "max_tokens", "temperature")):
        raise ValueError("comparison requires matching protocol, cases, trials and budgets")
    first = {(r["id"], r["trial"]): r for r in first}
    second = {(r["id"], r["trial"]): r for r in second}
    groups = {}
    for c in cases:
        if c["id"] not in a["ids"]:
            continue
        counts = groups.setdefault(c[grouping], dict(both=0, left_only=0, right_only=0,
                                                     neither=0, unpaired=0))
        for trial in range(1, a["trials"] + 1):
            key = c["id"], trial
            statuses = [records.get(key, {}).get("status") for records in (first, second)]
            if any(s in (None, "error") for s in statuses):
                counts["unpaired"] += 1
            elif statuses[0] == statuses[1] == "pass":
                counts["both"] += 1
            elif "pass" in statuses:
                counts[("left_only", "right_only")[statuses.index("pass")]] += 1
            else:
                counts["neither"] += 1
    return dict(left=left.name, right=right.name, groups=groups)
