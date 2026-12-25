"""Build and run the personal V7 workload benchmark. Offline by default."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re

from .data import COUNTS, PRIVATE, ROOT, build, encode, freeze, load
from .grading import AGENT, grade
from .runner import compare, config_for, report, run


def check(cases):
    controls = Counter()
    totals = Counter()
    for c in cases:
        ref = c["reference"]
        replies = [encode(x) for x in ref] if c["workflow"] in AGENT else [encode(ref)]
        if grade(c, replies)["status"] != "pass" or grade(c, ["{}"])["status"] == "pass":
            raise ValueError("reference or negative control failed for " + c["id"])
        if "script" in c:
            totals[c["family"]] += 1
            controls[c["family"]] += int(grade(c, [encode(c["script"])])["status"] == "pass")
        if c["workflow"] == "review":
            totals["Always approve"] += 1
            controls["Always approve"] += int(grade(c, ['{"clean":true}'])["status"] == "pass")
        if c["workflow"] == "debugging" and grade(c, [encode({"code": c["input"]})])["status"] == "pass":
            raise ValueError("unchanged bug passed " + c["id"])
    return dict(references_passed=len(cases), empty_objects_rejected=len(cases),
                controls={k: [controls[k], v] for k, v in sorted(totals.items())})


def main(argv=None):
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["build", "plan", "check", "run", "report", "compare"], nargs="?", default="plan")
    p.add_argument("--suite", type=Path, help="frozen pack (defaults to the only private V7 pack)")
    p.add_argument("--projects", type=Path, default=ROOT.parent, help="sibling app root for build")
    p.add_argument("--workflow", action="append", choices=COUNTS)
    p.add_argument("--origin", action="append", choices=["discovery", "archive", "app", "synthetic"])
    p.add_argument("--limit", type=int)
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--name", help="local result directory name")
    p.add_argument("--against", help="second recorded run name for compare")
    p.add_argument("--port", type=int)
    p.add_argument("--model")
    p.add_argument("--engine", help="deployment identity, including engine version and quant")
    p.add_argument("--thinking", choices=["off", "on", "default"], default="default")
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--group", choices=["workflow", "family", "origin"], default="workflow")
    p.add_argument("--execute", action="store_true", help="allow local inference in run mode only")
    args = p.parse_args(argv)
    if args.execute and args.mode != "run":
        p.error("--execute applies only to run")
    if args.mode == "build":
        path = freeze(build(args.projects, PRIVATE), PRIVATE)
        print(path)
        return
    packs = [args.suite] if args.suite else list(PRIVATE.glob("v7-*.json"))
    if len(packs) != 1:
        p.error("supply --suite for an existing pack or build one with the private inputs")
    path, = packs
    cases = load(path)
    if args.mode in ("check", "report", "compare") and (args.limit or args.workflow or args.origin):
        p.error("check and report use the full pack or the recorded run")
    if args.mode == "check":
        print(json.dumps(check(cases), indent=2))
        return
    if args.mode in ("report", "compare") or args.execute:
        if not args.name or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.name):
            p.error("provide a safe --name")
        folder = PRIVATE / "runs" / args.name
    if args.mode == "compare":
        if not args.against or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.against):
            p.error("provide a safe --against")
        print(json.dumps(compare(folder, folder.parent / args.against, cases, path, args.group), indent=2))
        return
    if args.mode == "report":
        print(json.dumps(report(folder, cases, path, args.group), indent=2))
        return
    if min(args.tokens, args.trials, args.limit if args.limit is not None else 1) < 1:
        p.error("limits, trials and token counts must be positive")
    selected = [c for c in cases if (not args.workflow or c["workflow"] in args.workflow)
                and (not args.origin or c["origin"] in args.origin)][:args.limit]
    if not selected:
        p.error("empty selection")
    print(encode(dict(suite=path.stem, execute=args.execute, trials=args.trials,
                      workflows=Counter(c["workflow"] for c in selected),
                      origins=Counter(c["origin"] for c in selected))))
    if args.execute:
        if not args.model or not args.engine or not args.port or not 1 <= args.port <= 65535:
            p.error("execution needs --model, --engine and loopback --port")
        run(folder, config_for(args, path, selected), selected, args.port)


if __name__ == "__main__":
    main()
