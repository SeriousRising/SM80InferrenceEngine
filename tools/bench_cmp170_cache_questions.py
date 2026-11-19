#!/usr/bin/env python3
"""Countercheck native group prefix caching with held-out document questions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from threading import Barrier, BrokenBarrierError
import time
from typing import NamedTuple
import uuid

if __package__:
    from . import bench_cmp170_groups as bench
else:
    import bench_cmp170_groups as bench


CORPUS_SHA = "7adeafe169dc4f3c1dadfe25ab1f91474be5920a6e5bc77e8c597e72a5074470"
QSA_SHA = "408de6b5136b7b7abf182c6ebded02260bfec4b4c8699015a75e16e76af51b20"
EXCERPT_CHARS = 320_000
STARTS = {"A": 0, "B": 334_138, "C": 667_266}
MARKERS = {"A": "Cedar", "B": "Basalt", "C": "Kestrel", "X": "Quartz"}
CHUNK = 80
CACHE_ENTRIES = 2
CAP = bench.REPEATED_CAP
SEED = 93
GROUP_FLAG = "--group-prefix-cache"
QUESTIONS = {
    "A": (
        (
            "Which work did the architecture assign to Bend, Rust, and CUDA?",
            "How does the native scheduler admit concurrent greedy requests and reclaim their slots when they finish?",
            "What numerical evidence distinguishes the wide and narrow projection kernels, and which matrix shapes were checked before choosing a default?",
        ),
        (
            "Why does PLE keep a standalone combine path?",
            "When can the pipeline overlap prompt work across ranks without sending the first generated token early?",
            "What evidence would show that the draft head is limiting decode throughput, and how would you distinguish its vocabulary projection from verification or peer transfers?",
        ),
    ),
    "B": (
        (
            "How is the NVFP4 MoE weight package checked?",
            "Why did the authors compare Triton and Marlin, and what weight formats and shapes did the comparison cover?",
            "What changes when prefill uses eighty rows instead of five, and how do the notes distinguish a kernel replay from a whole-server throughput measurement?",
        ),
        (
            "Where does a QSA layer get its candidate rows?",
            "Which pieces of the rank-one path compute logits, and where can rounding change a greedy decision?",
            "How would you use the separate profile of an eighty-row prefill step to choose the next optimization, and what evidence would you require before using it in serving?",
        ),
    ),
    "C": (
        (
            "When does automatic prompt-prefix reuse retain a snapshot?",
            "What did the project report say about the native two-rank stack's remaining limits at high concurrency?",
            "Which tensors and intermediate values does the NumPy layer-zero decode reference compare, and how are those checks different from a test of full serving throughput?",
        ),
        (
            "What did the TensorFold port borrow for shared-prefix groups?",
            "How does the worker and policy contract handle failed, rejected, or cancelled requests during their lifecycle?",
            "Why are lightly routed expert captures insufficient to represent longer prefill batches, and how could you construct a more representative input from the expert routing choices described in the notes?",
        ),
    ),
}


class Case(NamedTuple):
    name: str
    family: str
    visit: int
    marker: str
    reuse_from: str | None = None


CASES = (
    Case("A-first", "A", 0, "A"),
    Case("A-marker-mismatch", "A", 0, "X"),
    Case("A-changed", "A", 1, "A", "A-first"),
    Case("B-first", "B", 0, "B"),
    Case("B-changed", "B", 1, "B", "B-first"),
    Case("C-first", "C", 0, "C"),
    Case("C-changed", "C", 1, "C", "C-first"),
    Case("A-evicted", "A", 1, "A"),
)


def file_sha(path):
    result = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def load_document(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != CORPUS_SHA:
        raise bench.StreamError("Corpus SHA-256 does not match the frozen document")
    document = raw.decode("utf-8")
    if len(document) < max(STARTS.values()) + EXCERPT_CHARS:
        raise bench.StreamError("Corpus is shorter than the requested excerpts")
    return document


def bodies_for(case, document):
    start = STARTS[case.family]
    excerpt = document[start:start + EXCERPT_CHARS]
    return [
        {
            "model": bench.MODEL,
            "temperature": 0,
            "seed": SEED,
            "max_tokens": CAP,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{
                "role": "user",
                "content": (f"{MARKERS[case.marker]} project notes.\n{excerpt}\n\n"
                            f"{question} Write a detailed answer grounded in the notes, with at least 400 words."),
            }],
        }
        for question in QUESTIONS[case.family][case.visit]
    ]


def preflight(document, encode):
    started = time.monotonic()
    groups = []
    spans = {}
    prompts = {}
    by_name = {}
    layout = []
    retained = {}
    for case in CASES:
        bodies = bodies_for(case, document)
        start = time.monotonic()
        ids = [bench.validate_ids(encode(body)) for body in bodies]
        end = time.monotonic()
        spans[case.name] = start, end
        counts = list(map(len, ids))
        common = bench.common_prefix(ids)
        if len(set(counts)) != len(counts) or not CHUNK < common < min(counts):
            raise bench.StreamError(f"{case.name} needs distinct depths and a long shared prefix, got {counts}, LCP {common}")
        cut = (common - 1) // CHUNK * CHUNK
        excerpt_start = STARTS[case.family]
        key = bench.digest(ids[0][:cut + 1])
        hit = retained.pop(key, None)
        row = dict(
            case=case.name, family=case.family, marker=MARKERS[case.marker], visit=case.visit + 1,
            excerpt_chars=[excerpt_start, excerpt_start + EXCERPT_CHARS],
            questions=list(QUESTIONS[case.family][case.visit]), prompt_counts=counts,
            prompt_hashes=[bench.digest(values) for values in ids], hint=common, cut=cut,
            cut_key_hash=key, lookahead_id=ids[0][cut], planned_hit_source=hit,
            expected_on_cached=cut if hit else 0,
        )
        if case.reuse_from:
            prior = by_name[case.reuse_from]
            joint = bench.common_prefix(prompts[case.reuse_from] + ids)
            if joint <= prior["cut"]:
                raise bench.StreamError(f"{case.name} does not share the earlier cut and its lookahead")
            if set(row["prompt_hashes"]) & set(prior["prompt_hashes"]):
                raise bench.StreamError(f"{case.name} did not change every question")
            row["cross_visit_lcp"] = joint
        if hit != case.reuse_from:
            raise bench.StreamError(f"{case.name} does not match the planned two-entry cache order")
        if not hit and len(retained) == CACHE_ENTRIES:
            row["planned_eviction"] = retained.pop(next(iter(retained)))
        retained[key] = hit or case.name
        row["planned_retained_lru_to_mru"] = list(retained.values())

        for old, old_ids in prompts.items():
            if by_name[old]["marker"] != row["marker"]:
                lcp = bench.common_prefix([old_ids[0], ids[0]])
                if lcp >= CHUNK:
                    raise bench.StreamError(f"{old} and {case.name} share a full chunk despite different markers")
                layout.append([old, case.name, lcp])
        prompts[case.name] = ids
        by_name[case.name] = row
        groups.append((row, bodies))
    if by_name["A-evicted"]["prompt_hashes"] != by_name["A-changed"]["prompt_hashes"]:
        raise bench.StreamError("Eviction control must replay the exact A revisit")
    manifest = dict(corpus_sha256=CORPUS_SHA, chunk=CHUNK, cap=CAP, seed=SEED, cache_entries=CACHE_ENTRIES,
                    thinking=False, cross_marker_lcps=layout, groups=[r for r, _ in groups])
    return manifest, groups, spans, started


def offline_manifest(document, snapshot):
    from transformers import AutoTokenizer
    if __package__:
        from .tokenize_prompt import encode_chat
    else:
        from tokenize_prompt import encode_chat

    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    return preflight(document, lambda body: encode_chat(tok, body["messages"], body["chat_template_kwargs"]))[0]


def server_identity(args):
    state = json.loads(args.server_state.read_text())
    pid = state["pid"]
    proc = Path("/proc") / str(pid)
    argv = (proc / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
    cwd = (proc / "cwd").resolve(strict=True)
    tick = (proc / "stat").read_text().rsplit(")", 1)[1].split()[19]
    if argv != state["cmd"]:
        raise bench.StreamError("The running process differs from the recorded launch")
    if not args.log.samefile(proc / "fd/2"):
        raise bench.StreamError("The native log must be the running server's stderr file")
    required = {"--pp-split": "26", "--slots": "5", "--max-batch": "3",
                "--prefix-cache": str(CACHE_ENTRIES), "--prefill-chunk": str(CHUNK), "--mtp": "4",
                "--listen": args.url.removeprefix("http://")}
    for flag, value in required.items():
        if argv.count(flag) != 1 or argv[argv.index(flag) + 1] != value:
            raise bench.StreamError(f"Expected native server option {flag} {value}")
    if argv.count(GROUP_FLAG) != int(args.policy == "on") or "--mock-engine" in argv:
        raise bench.StreamError("Expected the requested group-cache policy on a native server")
    qsa = cwd / argv[argv.index("--qsa-kernels") + 1] / "manifest.json"
    qsa_hash = file_sha(qsa)
    if qsa_hash != QSA_SHA:
        raise bench.StreamError("QSA manifest differs from the selected parallel selector and stock scorer pack")
    return dict(pid=pid, start_ticks=tick, argv=argv, cwd=str(cwd),
                binary_sha256=file_sha(proc / "exe"), qsa_manifest_sha256=qsa_hash)


def clock_summary(branches):
    for branch in branches:
        times = [branch[key] for key in ("begin_s", "first_text_s", "last_text_s", "done_s")]
        if not all(math.isfinite(t) for t in times) or not 0 <= times[0] <= times[1] <= times[2] <= times[3]:
            raise bench.StreamError("Invalid per-client stream clock order")
    if min(branch["begin_s"] for branch in branches) != 0:
        raise bench.StreamError("The earliest completion POST must be the group clock origin")
    first = [b["first_text_s"] for b in branches]
    done = [b["done_s"] for b in branches]
    if min(first) <= 0:
        raise bench.StreamError("Expected a positive wait for first text")
    return dict(first_client_text_s=min(first), last_client_text_s=max(first),
                first_client_done_s=min(done), last_client_done_s=max(done))


def measure_group(args, row, bodies, log):
    barrier = Barrier(len(bodies), timeout=10)
    group_id = uuid.uuid4().hex

    def measure(index, body, count):
        stream_id = None

        def check_event(event):
            nonlocal stream_id
            current = event.get("id")
            if (not isinstance(current, str) or not re.fullmatch(r"chatcmpl-\d+", current)
                    or event.get("model") != bench.MODEL or (stream_id is not None and current != stream_id)):
                raise bench.StreamError(f"{row['case']} member {index} got inconsistent native stream identity")
            for choice in event["choices"]:
                if choice["delta"].keys() & {"reasoning_content", "tool_calls"}:
                    raise bench.StreamError(f"{row['case']} member {index} got a non-text stream delta")
            stream_id = current

        body = dict(body, start_group={"id": group_id, "count": len(bodies), "index": index},
                    shared_prefixes=[row["hint"]])
        arm = bench.read_stream(args.url, body, count, ready=barrier.wait, check_event=check_event)
        return arm, stream_id

    offset = log.tell()
    epoch_start = time.time()
    with ThreadPoolExecutor(len(bodies)) as pool:
        pending = [pool.submit(measure, i, body, count)
                   for i, (body, count) in enumerate(zip(bodies, row["prompt_counts"], strict=True))]
        results = [future.result() for future in pending]
    epoch_end = time.time()
    data = log.read()
    streams, stream_ids = zip(*results)
    if len(set(stream_ids)) != len(stream_ids):
        raise bench.StreamError(f"{row['case']} has duplicate native stream IDs")
    native = bench.native_ids(data, dict(zip(row["prompt_counts"], streams, strict=True)))
    reported = bench.native_group_prefill(data, row["hint"])
    if reported != (None, None) and reported != (row["hint"], row["cut"]):
        raise bench.StreamError(f"{row['case']} computed and logged group cuts differ")
    origin = min(arm.begin for arm in streams)
    branches = [
        dict(index=index, stream_id=stream_ids[index], prompt_tokens=count, prompt_hash=prompt_hash,
             ids=native[count], ids_hash=bench.digest(native[count]), text_hash=arm.text_hash,
             tokens=arm.tokens, cached=arm.cached, finish=arm.finish, begin_s=arm.begin - origin,
             first_text_s=arm.first - origin, last_text_s=arm.last - origin, done_s=arm.end - origin)
        for index, (count, prompt_hash, arm) in
        enumerate(zip(row["prompt_counts"], row["prompt_hashes"], streams, strict=True))
    ]
    return dict(case=row["case"], group_id=group_id, epoch_start=epoch_start, epoch_end=epoch_end,
                first_post_monotonic=origin, log_offsets=[offset, log.tell()],
                native_finish_order=list(native), native_reported_hint=reported[0],
                native_reported_cut=reported[1], branches=branches, **clock_summary(branches))


def run(args, document, frozen):
    identity = server_identity(args)
    args.base_url = args.url + "/v1"
    args.timeout = bench.TIMEOUT
    with args.log.open("rb") as log:
        startup = log.read()
        mode_marker = b"group prefix cache: on "
        if (b"sm80-serve request:" in startup or b"prefix cache:" in startup.replace(mode_marker, b"")
                or (mode_marker in startup) != (args.policy == "on")):
            raise bench.StreamError("Expected a fresh, unprimed server log for the requested policy")
        manifest, groups, spans, started = preflight(document, lambda body: bench.tokenize(args, body))
        if manifest != frozen:
            raise bench.StreamError("Live /tokenize preflight disagrees with the frozen prompt manifest")
        preflight_s = time.monotonic() - started
        if log.read():
            raise bench.StreamError("The native log changed during /tokenize preflight")
        rows = []
        seen_stream_ids = set()
        for row, bodies in groups:
            result = measure_group(args, row, bodies, log)
            ids = {branch["stream_id"] for branch in result["branches"]}
            if seen_stream_ids & ids:
                raise bench.StreamError("Native stream IDs were reused across groups")
            seen_stream_ids.update(ids)
            t0, t1 = spans[row["case"]]
            result["tokenize_s"] = t1 - t0
            result["preflight_to_post_s"] = result["first_post_monotonic"] - t1
            rows.append(result)
            print(f"{row['case']} cached={[b['cached'] for b in result['branches']]}", file=sys.stderr, flush=True)
    if server_identity(args) != identity:
        raise bench.StreamError("The native server identity changed during the run")
    return dict(policy=args.policy, server=identity, preflight_s=preflight_s, manifest=manifest, groups=rows)


def validate_receipt(receipt, policy):
    if receipt["policy"] != policy:
        raise bench.StreamError(f"Expected the {policy} receipt")
    groups = receipt["groups"]
    plan = receipt["manifest"]["groups"]
    names = [case.name for case in CASES]
    if [r["case"] for r in groups] != names or [r["case"] for r in plan] != names:
        raise bench.StreamError("Unexpected receipt group order")
    if not math.isfinite(receipt["preflight_s"]) or receipt["preflight_s"] < 0:
        raise bench.StreamError("Invalid arm preflight duration")
    previous_end = None
    for row, planned in zip(groups, plan, strict=True):
        branches = row["branches"]
        counts = [b["prompt_tokens"] for b in branches]
        if ([b["index"] for b in branches] != list(range(3)) or counts != planned["prompt_counts"]
                or [b["prompt_hash"] for b in branches] != planned["prompt_hashes"]
                or sorted(counts) != sorted(row["native_finish_order"])):
            raise bench.StreamError(f"{row['case']} member order or native join differs from the prompt plan")
        for branch in branches:
            ids = bench.validate_ids(branch["ids"])
            if (len(ids) != branch["tokens"] or not 1 <= len(ids) <= CAP
                    or branch["finish"] not in ("stop", "length")
                    or (branch["finish"] == "length" and len(ids) != CAP)
                    or bench.digest(ids) != branch["ids_hash"]):
                raise bench.StreamError(f"{row['case']} invalid native IDs, cap or finish")
        origin = row["first_post_monotonic"]
        clocks = clock_summary(branches)
        if (any(row[key] != value for key, value in clocks.items())
                or not math.isfinite(origin) or (previous_end is not None and origin < previous_end)
                or not 0 <= row["tokenize_s"] <= receipt["preflight_s"]
                or not 0 <= row["preflight_to_post_s"] < math.inf):
            raise bench.StreamError(f"{row['case']} invalid common clock or preflight timing")
        previous_end = origin + clocks["last_client_done_s"]


def compare(off, on):
    validate_receipt(off, "off")
    validate_receipt(on, "on")
    a, b = off["server"], on["server"]
    if ((a["pid"], a["start_ticks"]) == (b["pid"], b["start_ticks"])
            or on["server"]["argv"].count(GROUP_FLAG) != 1
            or a["argv"] != [arg for arg in b["argv"] if arg != GROUP_FLAG]
            or any(a[key] != b[key] for key in ("binary_sha256", "qsa_manifest_sha256", "cwd"))):
        raise bench.StreamError("Expected separate native processes with identical binaries and only the cache flag changed")
    if off["manifest"] != on["manifest"]:
        raise bench.StreamError("The two runs have different tokenized prompt manifests")
    metrics = ("first_client_text_s", "last_client_text_s", "first_client_done_s", "last_client_done_s")
    comparisons = []
    for ref, reuse, planned in zip(off["groups"], on["groups"], off["manifest"]["groups"], strict=True):
        expected = planned["expected_on_cached"]
        off_hits, on_hits = ([b["cached"] for b in group["branches"]] for group in (ref, reuse))
        cache_ok = off_hits == [0] * 3 and on_hits == [expected] * 3
        parity = all(all(x[key] == y[key] for key in ("ids", "text_hash", "finish", "tokens"))
                     for x, y in zip(ref["branches"], reuse["branches"], strict=True))
        faster = None
        if expected:
            faster = all(reuse[key] <= 0.5 * ref[key] for key in metrics[:2])
        comparisons.append(dict(case=ref["case"], expected_on_cached=expected, off_cached=off_hits,
                                on_cached=on_hits, cache_ok=cache_ok, exact_output_parity=parity,
                                half_wait_for_first_and_last_client=faster,
                                off={key: ref[key] for key in (*metrics, "tokenize_s")},
                                on={key: reuse[key] for key in (*metrics, "tokenize_s")}))
    passed = all(r["cache_ok"] and r["exact_output_parity"]
                 and r["half_wait_for_first_and_last_client"] is not False for r in comparisons)
    return dict(passed=passed, off_preflight_s=off["preflight_s"], on_preflight_s=on["preflight_s"],
                comparisons=comparisons)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="send requests (default is a dry run)")
    mode.add_argument("--offline-tokenizer", type=Path, help="print a prompt manifest using a local tokenizer snapshot")
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("OFF", "ON"), help="compare two saved receipts")
    parser.add_argument("--doc", type=Path, help="frozen UTF-8 corpus")
    parser.add_argument("--manifest", type=Path, help="offline prompt manifest for live parity")
    parser.add_argument("--url", default="http://127.0.0.1:18431")
    parser.add_argument("--server-state", type=Path, help="controller test.pid JSON with pid and cmd")
    parser.add_argument("--policy", choices=("off", "on"))
    parser.add_argument("--log", type=Path, help="fresh native server log")
    parser.add_argument("--out", type=Path, help="new private JSON receipt")
    args = parser.parse_args(argv)
    try:
        if args.compare:
            comparison = compare(*(json.loads(path.read_text()) for path in args.compare))
            print(json.dumps(comparison, indent=2, allow_nan=False))
            return 0 if comparison["passed"] else 1
        if args.execute:
            if any(getattr(args, key) is None for key in ("doc", "manifest", "server_state", "policy", "log", "out")):
                parser.error("--execute requires --doc, --manifest, --server-state, --policy, --log, and --out")
            if args.out.exists() or args.out.is_symlink():
                raise bench.StreamError(f"Receipt already exists at {args.out}")
            args.url = bench.normalize_base_url(args.url).removesuffix("/v1")
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.out.parent) as temp:
                receipt = run(args, load_document(args.doc), json.loads(args.manifest.read_text()))
                json.dump(receipt, temp, indent=2, allow_nan=False)
                temp.write("\n")
                temp.flush()
                args.out.hardlink_to(temp.name)
        elif args.offline_tokenizer:
            if args.doc is None:
                parser.error("--offline-tokenizer requires --doc")
            print(json.dumps(offline_manifest(load_document(args.doc), args.offline_tokenizer), indent=2))
        else:
            print(f"Dry run. No HTTP requests. Cap {CAP}, thinking off, chunk {CHUNK}, no completion warmup.")
            for case in CASES:
                start = STARTS[case.family]
                print(f"{case.name}: {MARKERS[case.marker]}, characters [{start}, {start + EXCERPT_CHARS})")
                for question in QUESTIONS[case.family][case.visit]:
                    print(f"  {question}")
    except (OSError, ValueError, KeyError, TypeError, IndexError, bench.client.HTTPException, BrokenBarrierError) as exc:
        parser.exit(1, f"Held-out group-cache check failed. {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
