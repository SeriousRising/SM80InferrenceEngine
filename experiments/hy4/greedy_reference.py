#!/usr/bin/env python3
"""Verify frozen Hy4 benchmark completions on the pinned production BF16 CPU target.

  python tools/bench_hy4.py --prepare cold-32 --profile A --tokenizer-dir TOK --output prompt.json
  python -m experiments.hy4.greedy_reference --prepared prompt.json --ids observed.json
  python -m experiments.hy4.greedy_reference --prepared prompt.json --run enriched.json \
    --checkpoint MODEL --tokenizer-dir TOK --output references.json --execute
  python -m experiments.hy4.greedy_reference --prepared prompt.json --stepwise \
    --checkpoint MODEL --tokenizer-dir TOK --output independent.json --execute

--ids accepts one JSON array of actual output IDs, or one object with output_ids and
optional finish_reason, completion_tokens, reference_key and ID digests. --run joins
one or more --prepared files to exact stream/trace IDs by benchmark reference_key.
Recreate each prepared record with its original --rep, --lane, --seed and --k.

The default prints a dry run. Execution authenticates the complete local release
once, then runs a single causal prefill of prompt + observed[:-1] per case. Row
len(prompt)-1+i predicts observed[i]. The FP32 head reads BF16 production hidden
states. A different prefill/stepwise GEMM shape can round differently. This
reference establishes emitted-ID agreement for the recorded teacher-forced shape.
With --stepwise, the pinned model runs the exact original prompt once, then one
of its own greedy tokens per call on the retained HF DynamicCache. Each call
uses its original Q-row head. The receipt records progress before each call and
its argmax afterwards. The final EOS or cap ends the chain.

--normal-served uses cold 64-row prefill chunks, a single FP32 vocabulary row
on the last chunk and each cached decode, and up to 512 cached inputs. Each
completed case is sealed in OUTPUT-stem.cases. Resume with the same output and
a fresh --receipt; completed cases are reused and unfinished cases replay.
--compiled-experts uses a CPU Numba unpacker for the same BF16 expert weights
under --normal-served. Keep its receipts separate from the serial oracle.

Only complete agreeing cases enter the bench_hy4 --reference JSON. Per-case
receipts include the observed IDs and all conditional argmax IDs, including on
divergence. Fragments carry case_receipts keyed like cases. Combine overlapping
keys only when their verified IDs agree and retain the source receipts.
A failed case returns a nonzero exit code. Use fresh output names.
Default eager budget is 512 input rows. Inspect the quadratic attention and full
logit tensor sizes in the dry run before setting an explicit larger --max-rows.
For larger inputs, execution also checks a memory floor for the eager tensors.
"""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))
from tools import bench_hy4 as bench
from tools.hy4_reference_identity import FULL, RELEASE_SHARDS_SHA256

EOS = 120025  # text_config.eos_token_id and the native scheduler's stop ID
METHOD = "cpu-bf16-production-causal-teacher-forced-argmax-v1"
STEPWISE = "cpu-bf16-production-hf-cached-prefill-q1-greedy-v1"
NORMAL = "cpu-bf16-production-hf-chunk64-terminal-q1-greedy-v1"
ERRORS = (ValueError, KeyError, TypeError, IndexError, OSError, RuntimeError, ImportError, MemoryError)
require = bench.require


@dataclass
class Prepared:
    record: dict
    cell: bench.Cell
    profile: str
    seed: int

    @classmethod
    def parse(cls, record):
        require(record["checkpoint"] == [bench.MODEL, bench.REVISION] and
                record["tokenizer"] == [bench.TOKENIZER, bench.TOKENIZER_REV], "wrong prepared model/tokenizer pins")
        ids = bench.token_ids(record["prompt_ids"])
        require(ids and bench.count(record["input_tokens"], "input_tokens") == len(ids), "wrong prepared input count")
        require(bench.ids_digest(ids) == record["prompt_ids_sha256"], "wrong prepared prompt ID digest")
        require(bench.reference_key(record) == record["reference_key"], "wrong prepared reference key")
        k = record["k"]
        require(type(k) is int and k in (0, 5), "invalid prepared k")
        spec = bench.digest(record["cell"])
        matches = [(p, c) for p in bench.PROFILES for c in bench.matrix(p, k) if bench.digest(asdict(c)) == spec]
        require(len(matches) == 1, "prepared cell does not identify a frozen benchmark cell and profile")
        profile, cell = matches[0]
        rep, lane = (bench.count(record[name], name) for name in ("rep", "lane"))
        require(cell.sampling == "greedy" and lane < cell.lanes, "expected a greedy cell and valid lane")
        params = record["parameters"]
        seed = bench.count(params["seed"], "generation seed") - rep * 16 - lane
        require(0 <= seed <= 2**31 and bench.digest(params) == bench.digest(bench.generation(cell, params["seed"])),
                "different frozen generation parameters")
        reserve = bench.verify_reserve(k, cell.max_tokens)
        context = bench.PROFILES[profile][0]
        require(bench.count(record["verify_reserve_tokens"], "verify reserve") == reserve and
                len(ids) + cell.max_tokens + reserve <= context, "invalid prompt/output reservation")
        if cell.depth:
            # A warm query can round the planned depth down to a 64-token cache block.
            depth = min(cell.depth, context - cell.max_tokens - reserve)
            require(0 <= depth - len(ids) < 64, "declared cell depth is inconsistent with prompt size")
        return cls(record, cell, profile, seed)

    def reproduce(self, codec):
        r = self.record
        prompt = bench.prepare(codec, self.cell, bench.PROFILES[self.profile][0], r["rep"], r["lane"], self.seed, r["k"])
        require(prompt.text == r["prompt"] and prompt.ids == r["prompt_ids"],
                "pinned benchmark preparation produced different text or token IDs")


def ending(ids, cap):
    require(0 < len(ids) <= cap, "empty completion or completion exceeds the frozen cap")
    if EOS in ids:
        require(ids.index(EOS) == len(ids)-1, "tokens after the first EOS")
        return "stop"
    require(len(ids) == cap, "incomplete continuation: neither EOS nor the full token cap")
    return "length"


def observed(case, sample, run, result):
    r = case.record
    require(isinstance(sample, dict), "expected an observation with output_ids")
    fields = ("response_id", "model", "reference_key", "input_tokens", "prompt_tokens", "completion_tokens", "prompt_sha256",
              "prompt_ids_sha256", "output_ids", "output_ids_sha256", "output_ids_source", "finish_reason", "content",
              "parameters", "matches_prompt_length", "matches_requested_answer", "error", "errors")
    result["observation"] = {k: sample[k] for k in fields if k in sample}
    require(not sample.get("error"), f"source observation failed: {sample.get('error')}")
    require(sample.get("matches_prompt_length", True) is True, "source observation reports a prompt length mismatch")
    require(sample.get("output_ids") is not None, "source observation has no complete exact output IDs")
    ids = bench.token_ids(sample["output_ids"])
    finish = ending(ids, case.cell.max_tokens)
    expected = {"reference_key": r["reference_key"], "prompt_ids_sha256": r["prompt_ids_sha256"],
                "input_tokens": len(r["prompt_ids"]), "prompt_tokens": len(r["prompt_ids"]),
                "completion_tokens": len(ids), "output_ids_sha256": bench.ids_digest(ids),
                "prompt_sha256": bench.sha(r["prompt"].encode()), "finish_reason": finish}
    for key, value in expected.items():
        if run is not None or key in sample:
            require(type(sample.get(key)) is type(value) and sample[key] == value, f"observation disagrees on {key}")
    if run is not None or "output_ids_source" in sample:
        require(sample.get("output_ids_source") in ("trace", "stream"), "missing exact stream/trace output IDs")
    if run is not None:
        require(sample["model"] == run["service"]["model"] and bench.reference_key(sample) == r["reference_key"],
                "wrong sample model or raw reference key")
        if sample["output_ids_source"] == "trace":
            traced = run.get("trace_sha256", "")
            require(isinstance(traced, str) and len(traced) == 64 and all(c in "0123456789abcdef" for c in traced),
                    "trace-derived IDs lack their source trace SHA-256")
    if run is not None or "parameters" in sample:
        # The frozen reference key can recur across greedy repetitions with different seeds.
        params = sample["parameters"]
        seed = bench.count(params["seed"], "observed generation seed")
        require(bench.digest(params) == bench.digest(bench.generation(case.cell, seed)), "raw sampling parameters differ")
    result.update(completion_tokens=len(ids), output_ids_sha256=expected["output_ids_sha256"], finish_reason=finish)
    return ids


def load_json(path, identity):
    identity["path"] = str(path)
    data = path.read_bytes()
    identity["sha256"] = bench.sha(data)

    def invalid(value):
        raise ValueError(f"invalid JSON constant {value}")

    return json.loads(data, parse_constant=invalid)


def index_run(run):
    service = run["service"]
    require(run["schema"] == bench.SCHEMA and service["checkpoint"] == [bench.MODEL, bench.REVISION] and
            service["tokenizer"] == [bench.TOKENIZER, bench.TOKENIZER_REV] and run["service_sha256"] == bench.digest(service),
            "wrong frozen service or raw run identity")
    indexed = defaultdict(list)
    for sample in bench.sample_iter(run):
        indexed[sample["reference_key"]].append(sample)
    return indexed


class CpuOracle:
    def __init__(self, checkpoint, threads, *, compiled_experts=False):
        os.environ["USE_HUB_KERNELS"] = "NO"
        os.environ["TORCH_COMPILE_DISABLE"] = "0"  # same production setup as reference_hy4.main
        import torch
        from tools import reference_hy4 as oracle
        from tools.hy4_reference_provenance import cpu_provenance
        from tools.hy4_reference_target import Target

        decode_expert = None
        if compiled_experts:
            from tools.hy4_reference_expert_decode import decode_bf16, numba
            decode_expert = decode_bf16
        torch.set_num_threads(threads)
        weights = oracle.Checkpoint(checkpoint, verify=True)
        with torch.device("cpu"):
            self.target = Target(weights, "bf16", "production", decode_expert=decode_expert)
        c = self.target.config
        require((c.num_hidden_layers, c.vocab_size, c.eos_token_id) == (42, bench.VOCAB, EOS), "wrong Hy4 target shape")
        self.proof = {"weight_provenance": weights.provenance, "checkpoint_revision": weights.revision,
                      "weight_evidence_sha256": bench.sha(weights.weight_evidence()), "shard_count": len(weights.shards),
                      "checkpoint_snapshot": oracle.snapshot_id(weights), "transformers_revision": oracle.TRANSFORMERS_SHA,
                      "math_version": oracle.MATH_VERSIONS["production"], "arithmetic": "bf16", "target_layers": 42,
                      "draft_layers": 0, "lm_head_compute_dtype": "float32",
                      "cpu_provenance": cpu_provenance("bf16", "production")}
        if compiled_experts:
            self.proof["expert_decode"] = {"implementation": "cpu-numba-group16-bf16-v1",
                                          "numba_version": numba.__version__}

    def logits(self, tokens):
        import torch
        with torch.inference_mode(), torch.device("cpu"), torch.autocast("cpu", enabled=False):
            state = self.target.run(self.target.begin(tokens), self.target.config.num_hidden_layers)
            return state.outputs["target.logits"].numpy()

    def scheduled(self):
        import torch
        from tools.hy4_reference_schedule import ScheduledTarget
        with torch.inference_mode(), torch.device("cpu"), torch.autocast("cpu", enabled=False):
            schedule = ScheduledTarget(self.target)

        def advance(prior, query, name):
            with torch.inference_mode(), torch.device("cpu"), torch.autocast("cpu", enabled=False):
                staged = schedule.stage(prior, query, name)
                retained = staged.retain(len(query))
                expected_prefix = ([] if prior is None else prior.state.tokens[0].tolist()) + query
                require(retained.state.tokens[0].tolist() == expected_prefix, "HF cache retained different input IDs")
                return retained, staged.outputs["target.logits"].numpy()

        return advance

    def normal(self):
        import torch
        from tools.hy4_reference_schedule import NormalTarget
        with torch.inference_mode(), torch.device("cpu"), torch.autocast("cpu", enabled=False):
            model = NormalTarget(self.target)

        def advance(prior, query, emit):
            with torch.inference_mode(), torch.device("cpu"), torch.autocast("cpu", enabled=False):
                state, hidden_sha, logits = model.advance(prior, query, emit)
                return state, hidden_sha, logits.numpy() if logits is not None else None

        return advance


def score(oracle, prompt, ids):
    import numpy as np
    tokens = prompt + ids[:-1]
    logits = oracle.logits(tokens)
    require(logits.shape == (1, len(tokens), bench.VOCAB) and logits.dtype == np.float32,
            "unexpected full target logits shape or precision")
    start = len(prompt)-1
    rows = logits[0, start:]
    require(np.isfinite(rows).all(), "nonfinite target logits at a scored position")
    winners = rows.argmax(axis=-1).tolist()
    result = {"forward_input_ids_sha256": bench.ids_digest(tokens), "full_logits_shape": list(logits.shape),
              "scored_rows_half_open": [start, len(tokens)], "scored_logits_dtype": "float32",
              "scored_logits_sha256_le_f32": hashlib.sha256(np.ascontiguousarray(rows, dtype="<f4")).hexdigest(),
              "teacher_conditioned_argmax_ids": winners}
    for i, (chosen, actual) in enumerate(zip(winners, ids, strict=True)):
        if chosen != actual:
            result["first_mismatch"] = {"completion_index": i, "logit_row": start+i, "observed_id": actual,
                                        "argmax_id": chosen, "observed_logit": float(rows[i, actual]),
                                        "argmax_logit": float(rows[i, chosen])}
            break
    return result


def generate(advance, prompt, cap, row, persist, *, normal=False):
    """The only inputs to the chain are the prepared prompt and its own past argmax IDs."""
    import numpy as np
    from tools.hy4_reference_schedule import NORMAL_CHUNK
    prior = None
    ids = row["generated_ids"] = []
    calls = row["calls"] = []
    chunk = NORMAL_CHUNK if normal else len(prompt)
    prefill_calls = (len(prompt) + chunk - 1) // chunk
    for i in range(prefill_calls + cap - 1):
        if i < prefill_calls:
            past = i * chunk
            query = prompt[past:past + chunk]
            name = f"prefill-{i}" if normal else "prefill"
        else:
            past = len(prompt) + len(ids) - 1
            query, name = [ids[-1]], f"decode-{len(ids)}"
        emit = i >= prefill_calls - 1
        call = {"name": name, "past_tokens": past, "query_ids": query, "query_rows": len(query),
                "absolute_logit_row": past + len(query) - 1 if emit else None, "started_at_utc": bench.utc()}
        if normal:
            call.update(query_ids_sha256=bench.ids_digest(query), head_rows=int(emit))
        calls.append(call)
        persist()
        if normal:
            prior, hidden_sha, logits = advance(prior, query, emit)
            call["hidden_sha256_le_bf16"] = hidden_sha
            if not emit:
                require(logits is None, "intermediate prefill chunk projected vocabulary logits")
                call["finished_at_utc"] = bench.utc()
                persist()
                continue
        else:
            prior, logits = advance(prior, query, name)
        require(logits.shape == (1, 1 if normal else len(query), bench.VOCAB) and logits.dtype == np.float32,
                "wrong scheduled target query head shape or precision")
        last = logits[0, -1]
        require(np.isfinite(last).all(), "nonfinite scheduled target logits at emission")
        chosen = int(last.argmax())
        ids.append(chosen)
        call.update(full_logits_shape=list(logits.shape), argmax_id=chosen, argmax_logit=float(last[chosen]),
                    last_row_sha256_le_f32=hashlib.sha256(np.ascontiguousarray(last, dtype="<f4")).hexdigest(),
                    finished_at_utc=bench.utc())
        row.update(completion_tokens=len(ids), output_ids_sha256=bench.ids_digest(ids))
        persist()
        if chosen == EOS:
            break
    row["finish_reason"] = ending(ids, cap)


def memory_available():
    """Linux host availability, clamped when this process has a cgroup-v2 limit."""
    info = Path("/proc/meminfo")
    require(info.exists(), "larger than 512 rows requires observable available memory")
    available = next((int(line.split()[1]) * 1024 for line in info.read_text().splitlines()
                      if line.startswith("MemAvailable:")), 0)
    cgroup = Path("/sys/fs/cgroup")
    membership = Path("/proc/self/cgroup").read_text().splitlines()
    for line in membership:
        if line.startswith("0::"):
            group = cgroup / line[3:].lstrip("/")
            # Include delegated parent limits and the namespace root limit.
            for directory in (group, *group.parents):
                if directory != cgroup and cgroup not in directory.parents:
                    break
                limit = directory / "memory.max"
                if limit.exists() and (value := limit.read_text().strip()) != "max":
                    current = int((directory / "memory.current").read_text())
                    available = min(available, max(0, int(value) - current))
    return available


def write_new(path, data, *, seal=False):
    """Make a complete new artifact visible without replacing evidence from an earlier run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(data)
            if seal:
                f.flush()
                os.fchmod(f.fileno(), 0o400)
                os.fsync(f.fileno())
            f.close()
            os.link(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def prepare_batch(args, report):
    dry = not args.execute
    pending = []
    require(args.max_rows > 0 and args.threads > 0, "row budget and CPU thread count must be positive")
    stepwise = args.stepwise or args.normal_served
    require(args.prepared and (args.run or args.ids or stepwise or dry),
            "supply --prepared and one of --ids, --run, --stepwise or --normal-served")
    require(not args.ids or len(args.prepared) == 1, "--ids pairs one sequence with one prepared record")
    source = args.run or args.ids
    manual = by_key = None
    if source:
        report["observation_source"] = {"kind": "benchmark run" if args.run else "supplied observation"}
        raw = load_json(source, report["observation_source"])
        if args.run:
            by_key = index_run(raw)
            report["observation_source"].update(run_id=raw.get("run_id"), service_sha256=raw["service_sha256"],
                                                trace_sha256=raw.get("trace_sha256"),
                                                run_errors=raw.get("errors"))
        else:
            manual = {"output_ids": raw} if isinstance(raw, list) else raw
    codec = None
    first_input = {}
    for path in args.prepared:
        row = {"prepared": {"path": str(path)}, "status": "invalid"}
        report["cases"].append(row)
        try:
            record = load_json(path, row["prepared"])
            case = Prepared.parse(record)
            key = record["reference_key"]
            row.update(reference_key=key, cell=case.cell.name, profile=case.profile, rep=record["rep"], lane=record["lane"],
                       prompt_ids_sha256=record["prompt_ids_sha256"], input_tokens=len(record["prompt_ids"]),
                       max_tokens=case.cell.max_tokens)
            ids = None
            if by_key is not None:
                matches = by_key.get(key, [])
                require(matches, "no exact raw sample for this reference key")
                for i, sample in enumerate(matches):
                    details = row if i == 0 else {}
                    if i:
                        row.setdefault("other_observations", []).append(details)
                    actual = observed(case, sample, raw, details)
                    require(ids is None or ids == actual, "conflicting exact raw completions for the same reference key")
                    ids = actual
            elif args.ids:
                ids = observed(case, manual, None, row)
            n = row["input_tokens"] + (len(ids) if ids is not None else case.cell.max_tokens) - 1
            if args.normal_served:
                from tools.hy4_reference_schedule import NORMAL_CHUNK, NORMAL_LIMIT
                require(not record.get("expected_cached_tokens") and not record.get("prime_ids"),
                        "normal reference requires an uncached prompt")
                require(n <= NORMAL_LIMIT, f"maximum cached prefix {n} exceeds the normal target limit {NORMAL_LIMIT}")
                prompt_rows = row["input_tokens"]
                chunks, tail = divmod(prompt_rows, NORMAL_CHUNK)
                row.update(max_cached_tokens=n, prefill_chunk_rows=[NORMAL_CHUNK]*chunks + ([tail] if tail else []),
                           decode_query_rows=1, generation_seed=record["parameters"]["seed"])
                n = min(prompt_rows, NORMAL_CHUNK)
            elif args.stepwise:
                from tools.hy4_reference_schedule import LIMIT
                require(n <= LIMIT, f"maximum cached prefix {n} exceeds the scheduled target limit {LIMIT}")
                row.update(max_cached_tokens=n, prefill_rows=row["input_tokens"], decode_query_rows=1)
                n = row["input_tokens"]
            columns = row["max_cached_tokens"] if args.normal_served else n
            head_rows = 1 if args.normal_served else n
            row.update(forward_rows=n, rows_are_upper_bound=ids is None and not stepwise,
                       full_fp32_logits_bytes=head_rows*bench.VOCAB*4,
                       one_64_head_fp32_attention_matrix_bytes=64*n*columns*4)
            # Pinned eager softmax with FP32 sinks has both its input and output live.
            floor = max(row["full_fp32_logits_bytes"], 2*64*n*(columns+1)*4)
            row["eager_tensor_memory_floor_bytes"] = floor
            require(n <= args.max_rows, f"{n} eager prefill rows exceed budget {args.max_rows}")
            if not dry:
                if n > 512:
                    row["available_memory_bytes"] = memory_available()
                    require(floor <= row["available_memory_bytes"], "eager tensor memory floor exceeds available memory")
                require(args.tokenizer_dir is not None, "execution requires the pinned --tokenizer-dir")
                if codec is None:
                    codec = bench.Codec(args.tokenizer_dir)
                case.reproduce(codec)
                row["pinned_prompt_reproduced"] = True
            if key in first_input:
                row.update(status="duplicate_input", same_reference_as=first_input[key])
                continue
            first_input[key] = str(path)
            if not dry:
                pending.append((record["prompt_ids"], ids, row))
            row["status"] = "planned"
        except ERRORS as err:
            row["error"] = str(err)
    return pending


def verify_batch(args, pending, report, receipt, oracle_factory=CpuOracle):
    bench.write_json(receipt, report)
    require(args.checkpoint is not None, "execution requires --checkpoint")
    names = ["reference_hy4.py", "reference_layer0.py", "hy4_reference_target.py", "hy4_reference_weights.py",
             "hy4_reference_identity.py", "hy4_reference_provenance.py"]
    if args.stepwise or args.normal_served:
        from tools.hy4_reference_schedule import CACHE_SOURCES
        names.append("hy4_reference_schedule.py")
        report["transformers_schedule_source_sha256"] = CACHE_SOURCES
    if args.compiled_experts:
        names.append("hy4_reference_expert_decode.py")
    report["source_sha256"] = {str(p.relative_to(ROOT)): bench.file_digest(p) for p in
                               [Path(__file__).resolve(), Path(bench.__file__).resolve(), *(ROOT / "tools" / n for n in names)]}
    report["checkpoint_directory"] = str(args.checkpoint.resolve())
    if args.normal_served:
        report["allowed_logical_cpus"] = sorted(os.sched_getaffinity(0))
        report["available_memory_bytes"] = memory_available()
        require(report["available_memory_bytes"] >= 4 * 1024**3, "normal inference requires 4 GiB of available host memory")
    bench.write_json(receipt, report)
    oracle = oracle_factory(args.checkpoint, args.threads, compiled_experts=args.compiled_experts)
    proof = report["oracle"] = oracle.proof
    require(proof["weight_provenance"] == FULL and proof["checkpoint_revision"] == bench.REVISION and
            proof["weight_evidence_sha256"] == RELEASE_SHARDS_SHA256 and proof["shard_count"] == 50,
            "publishing a reference requires authenticated bytes from all 50 pinned shards")
    report["authenticated_at_utc"] = bench.utc()
    bench.write_json(receipt, report)
    if args.normal_served:
        advance = oracle.normal()
        seals = args.output.with_suffix(".cases")
        identity = bench.digest([NORMAL, proof, report["source_sha256"], report["transformers_schedule_source_sha256"]])
        report.update(completed_case_directory=str(seals), case_oracle_sha256=identity)
    else:
        advance = oracle.scheduled() if args.stepwise else None
    for prompt, ids, row in pending:
        row.update(status="scoring", forward_started_at_utc=bench.utc())
        bench.write_json(receipt, report)
        try:
            if args.normal_served:
                path = seals / (row["reference_key"] + ".json")
                if path.exists():
                    pin = {}
                    saved = load_json(path, pin)
                    case = saved["case"]
                    require(saved["case_oracle_sha256"] == identity and saved["oracle"] == proof and
                            case["status"] == "verified" and case["reference_key"] == row["reference_key"] and
                            case["prepared"]["sha256"] == row["prepared"]["sha256"] and
                            case["output_ids_sha256"] == bench.ids_digest(bench.token_ids(case["generated_ids"])) and
                            case["finish_reason"] == ending(case["generated_ids"], row["max_tokens"]),
                            "existing completed case differs from the current oracle or prepared input")
                    row.update(case, case_receipt=pin)
                else:
                    generate(advance, prompt, row["max_tokens"], row, lambda: bench.write_json(receipt, report), normal=True)
                    row.update(status="verified", forward_finished_at_utc=bench.utc())
                    data = json.dumps({"method": NORMAL, "case_oracle_sha256": identity, "oracle": proof, "case": row},
                                      indent=2, allow_nan=False).encode() + b"\n"
                    write_new(path, data, seal=True)
                    row["case_receipt"] = {"path": str(path), "sha256": bench.sha(data)}
            elif args.stepwise:
                generate(advance, prompt, row["max_tokens"], row, lambda: bench.write_json(receipt, report))
            else:
                row.update(score(oracle, prompt, ids))
                require("first_mismatch" not in row, "observed completion diverges from the target")
            row["status"] = "verified"
        except ERRORS as err:
            row.update(status="failed", error=str(err))
        row.setdefault("forward_finished_at_utc", bench.utc())
        bench.write_json(receipt, report)


def execute(args, oracle_factory=None):
    dry = not args.execute
    stepwise = args.stepwise or args.normal_served
    report = {"schema": "hy4-greedy-verification-v1", "method": METHOD, "dry_run": dry, "status": "running",
              "comparison": "emitted IDs at previous rows in one teacher-conditioned CPU prefill",
              "forward_input": "fresh causal attention over the unpadded prompt and all but the final observed ID",
              "stepwise_decode_checked": False, "max_rows": args.max_rows, "cases": [], "errors": []}
    if stepwise:
        report.update(method=STEPWISE, comparison="independent greedy generation on the retained HF DynamicCache",
                      forward_input="unpadded prompt followed only by self-generated one-token queries",
                      stepwise_decode_checked=False, lm_head_schedule="original Q-row head, last query row at every call")
    if args.normal_served:
        from tools.hy4_reference_schedule import NORMAL_CHUNK, NORMAL_LIMIT
        report.update(method=NORMAL, prefill_chunk_size=NORMAL_CHUNK, max_cached_tokens=NORMAL_LIMIT,
                      lm_head_schedule="one FP32 row on the final prefill chunk and each cached decode")
    require(not args.compiled_experts or args.normal_served, "--compiled-experts requires --normal-served")
    if args.compiled_experts:
        report["compiled_experts"] = True
    receipt = None
    if not dry:
        require(args.output is not None, "execution requires --output")
        receipt = args.receipt or args.output.with_suffix(".receipt.json")
        inputs = {p.resolve() for p in [*args.prepared, args.ids, args.run] if p is not None}
        require(args.output.resolve() != receipt.resolve() and {receipt.resolve(), args.output.resolve()}.isdisjoint(inputs),
                "reference and receipt must be distinct from each other and from inputs")
        require(not args.output.exists(), f"reference already exists: {args.output}")
        report["started_at_utc"] = bench.utc()
        write_new(receipt, json.dumps(report).encode())

    try:
        pending = prepare_batch(args, report)
        if pending:
            verify_batch(args, pending, report, receipt, oracle_factory or CpuOracle)
    except ERRORS as err:
        report["errors"].append(str(err))
        for row in report["cases"]:
            if row["status"] == "planned":
                row["status"] = "not_scored"
    id_field = "generated_ids" if stepwise else "teacher_conditioned_argmax_ids"
    verified = {r["reference_key"]: r[id_field] for r in report["cases"] if r["status"] == "verified"}
    report["stepwise_decode_checked"] = stepwise and bool(verified)
    failed = bool(report["errors"] or any("error" in row for row in report["cases"]))
    report["status"] = ("failed" if not verified else "partial") if failed else ("planned" if dry else "verified")
    if dry:
        bench.write_json(None, report)
    else:
        report["completed_at_utc"] = bench.utc()
        bench.write_json(receipt, report)
        receipt_sha = bench.file_digest(receipt)
        ref_sha = None
        if verified and (not args.normal_served or not failed):
            case_receipts = ({r["reference_key"]: r["case_receipt"]["sha256"] for r in report["cases"]
                              if r["status"] == "verified"} if args.normal_served else dict.fromkeys(verified, receipt_sha))
            reference = {"schema": "hy4-greedy-reference-v1", "checkpoint": [bench.MODEL, bench.REVISION],
                         "tokenizer": [bench.TOKENIZER, bench.TOKENIZER_REV], "target_head": "native-bf16",
                         "source": f"{report['method']} (receipt SHA-256 {receipt_sha})", "receipt_sha256": receipt_sha,
                         "case_receipts": case_receipts,
                         "weight_evidence_sha256": RELEASE_SHARDS_SHA256, "cases": verified}
            data = (json.dumps(reference, indent=2) + "\n").encode()
            write_new(args.output, data)
            ref_sha = bench.sha(data)
        print(json.dumps({"status": report["status"], "verified_cases": len(verified), "receipt": str(receipt),
                          "receipt_sha256": receipt_sha, "reference": str(args.output) if ref_sha else None,
                          "reference_sha256": ref_sha}))
    return int(failed)


def main(argv=None, *, oracle_factory=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prepared", type=Path, nargs="+", default=[], help="bench_hy4 --prepare JSON records")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--ids", type=Path, help="JSON array or single observation object for one prepared record")
    source.add_argument("--run", type=Path, help="bench_hy4 raw/enriched JSON with exact output IDs")
    source.add_argument("--stepwise", action="store_true", help="generate from the prepared prompt with independent cached Q1 decode")
    source.add_argument("--normal-served", action="store_true", help="generate with cold 64-row chunks and last-row-only FP32 heads")
    p.add_argument("--compiled-experts", action="store_true", help="use the optional exact CPU Numba NVFP4 unpacker")
    p.add_argument("--checkpoint", type=Path, help="complete local 50-shard snapshot")
    p.add_argument("--tokenizer-dir", type=Path, help="pinned Tencent tokenizer and chat template")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--max-rows", type=int, default=512, help="maximum prompt + completion - 1 rows per forward")
    p.add_argument("--output", type=Path, help="new hy4-greedy-reference-v1 file for verified cases")
    p.add_argument("--receipt", type=Path, help="new receipt file (default: OUTPUT stem + .receipt.json)")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args(argv)
    if not args.prepared and not args.execute and not args.run and not args.ids and not args.compiled_experts:
        method = NORMAL if args.normal_served else STEPWISE if args.stepwise else METHOD
        print(json.dumps({"dry_run": True, "method": method, "max_rows": args.max_rows, "cases": []}))
        return 0
    try:
        return execute(args, oracle_factory)
    except ERRORS as err:
        print(f"Hy4 greedy reference: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
