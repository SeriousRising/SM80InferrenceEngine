"""V7 media pilot. Plan offline by default. Only run --execute contacts loopback."""
import argparse
from collections import Counter
import fcntl
import http.client
import json
import os
from pathlib import Path
import re
import time

from .. import runner
from ..data import PRIVATE, digest, encode
from ..grading import parse
from .pack import load_pack, messages, score

HOME = PRIVATE / "media"
KINDS = ("photo", "screenshot", "document", "video")


def field_results(case, text, status):
    # Missing keys and explicit nulls have distinct meanings in a form.
    obj = None
    if status in ("pass", "fenced", "wrong"):
        obj, _ = parse(text)
    obj = obj or {}
    result = {}
    for key, expected in case["expected"].items():
        if key not in obj:
            result[key] = "missing"
        elif encode(obj[key]) == encode(expected):
            result[key] = "correct"
        elif expected is None:
            result[key] = "invented"
        elif obj[key] is None:
            result[key] = "abstained"
        else:
            result[key] = "incorrect"
    return result


def collect(case, config, port):
    payload = dict(model=config["model"], messages=messages(case, config["control"]),
                   temperature=0, max_tokens=config["tokens"], stream=False)
    start = time.monotonic()
    try:
        response = runner.request(port, "chat/completions", payload)
        if response.get("model") != config["model"]:
            raise runner.ModelMismatch("Response model changed. Stopping run.")
        choice = response["choices"][0]
        text = choice["message"].get("content")
        stop = choice.get("finish_reason")
    except (OSError, http.client.HTTPException, LookupError, ValueError, TypeError,
            AttributeError, RecursionError) as exc:
        return dict(status="error", error=type(exc).__name__)
    elapsed = round(time.monotonic() - start, 4)
    if stop == "length":
        status = "truncated"
    elif not isinstance(text, str):
        status = "invalid"
    else:
        status = score(case, text)
    return dict(status=status, fields=field_results(case, text, status), seconds=elapsed)


def receipt(folder, case):
    return folder / (digest(case["id"]) + ".json")


def run(folder, cases, fingerprint, args):
    media = Path(__file__).parent
    sources = [*media.glob("*.py"), media.parent / "grading.py", media.parent / "runner.py"]
    config = dict(pack=fingerprint, model=args.model, control=args.control, tokens=args.tokens,
                  ids=[c["id"] for c in cases],
                  protocol=digest({str(p.relative_to(media.parent)): p.read_text() for p in sources}))
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = folder / "config.json"
        if path.exists() and json.loads(path.read_bytes()) != config:
            raise ValueError("Run configuration changed. Choose another name.")
        if not path.exists():
            runner.save(path, config)
        todo = [c for c in cases if not receipt(folder, c).exists()]
        if not todo:
            return
        if args.model not in {m["id"] for m in runner.request(args.port, "models")["data"]}:
            raise runner.ModelMismatch("Requested model not advertised.")
        errors = 0
        for case in todo:
            row = collect(case, config, args.port)
            runner.save(receipt(folder, case), dict(row, id=case["id"]))
            errors = errors + 1 if row["status"] == "error" else 0
            if errors == 3:
                raise RuntimeError("Three consecutive request errors. Stopping run.")


def report(folder, cases, fingerprint, group="kind"):
    config = json.loads((folder / "config.json").read_bytes())
    selected = [c for c in cases if c["id"] in config["ids"]]
    if config["pack"] != fingerprint or [c["id"] for c in selected] != config["ids"]:
        raise ValueError("Run does not match this pack.")
    groups = {}
    for kind in sorted({c[group] for c in selected}):
        fields = {}
        counts, times = Counter(), []
        for case in selected:
            if case[group] != kind:
                continue
            path = receipt(folder, case)
            if not path.exists():
                counts["missing"] += 1
                continue
            row = json.loads(path.read_bytes())
            if row["id"] != case["id"]:
                raise ValueError("Wrong receipt identity.")
            counts[row["status"]] += 1
            for key, outcome in row.get("fields", {}).items():
                fields.setdefault(key, Counter())[outcome] += 1
            if "seconds" in row:
                times.append(row["seconds"])
        groups[kind] = dict(planned=sum(counts.values()), strict=counts["pass"],
                            fenced=counts["fenced"], invalid=counts["invalid"],
                            wrong=counts["wrong"], truncated=counts["truncated"],
                            errors=counts["error"], missing=counts["missing"],
                            median_seconds=runner.median(times), fields=fields)
    return dict(config={k: v for k, v in config.items() if k != "ids"}, groups=groups)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plan", "check", "run", "report"), nargs="?", default="plan")
    packs = p.add_mutually_exclusive_group()
    packs.add_argument("--pack", type=Path)
    packs.add_argument("--files", action="store_true", help="Private Files document pack")
    p.add_argument("--group", choices=("kind", "source_group"))
    p.add_argument("--kind", choices=KINDS)
    p.add_argument("--control", choices=("full", "blind", "first", "reverse", "native"))
    p.add_argument("--name", help="Private run name")
    p.add_argument("--model")
    p.add_argument("--port", type=int)
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args(argv)
    if args.execute and args.mode != "run":
        p.error("--execute applies only to run")
    if args.execute or args.mode == "report":
        if not args.name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.name):
            p.error("provide a safe --name")
        folder = HOME / "runs" / args.name
    if args.execute and (not args.model or not args.port or not 1 <= args.port <= 65535 or args.tokens < 1):
        p.error("provide --model, a loopback --port and a positive token budget")
    if args.mode == "report" and (args.kind or args.control):
        p.error("report reads the selection and control from the named run")
    args.control = args.control or "full"
    if args.control in ("first", "reverse", "native"):
        if args.kind and args.kind != "video":
            p.error("first, reverse and native require video")
        args.kind = "video"
    path = args.pack or HOME / ("files/private.json" if args.files else "pilot.json")
    group = args.group or ("source_group" if args.files else "kind")
    cases, fingerprint = load_pack(path)
    if args.kind:
        cases = [c for c in cases if c["kind"] == args.kind]
    if not cases:
        p.error("no matching cases")
    if args.control == "reverse":
        cases = [dict(c, expected=c["reverse_expected"]) for c in cases]
    if args.mode == "check":
        for case in cases:
            if score(case, encode(case["expected"])) != "pass" or score(case, "{}") == "pass":
                raise ValueError("Reference or negative control failed.")
    if args.execute:
        mask = os.umask(0o077)
        try:
            run(folder, cases, fingerprint, args)
        finally:
            os.umask(mask)
    if args.execute or args.mode == "report":
        print(encode(report(folder, cases, fingerprint, group)))
    else:
        print(encode(dict(pack=fingerprint, control=args.control, execute=False,
                          checked=args.mode == "check", kinds=Counter(c[group] for c in cases))))


if __name__ == "__main__":
    main()
