"""Frozen workload, completion, and independent cached and teacher-forced CPU references."""

from contextlib import redirect_stdout, redirect_stderr
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.hy4 import greedy_reference as g

b = g.bench


class FixtureCodec:
    def __init__(self, directory):
        pass

    def render(self, text):
        return "user " + text + " assistant"

    def encode(self, rendered):
        return [120000, int(b.sha(rendered.encode())[:4], 16), *([31] * rendered.count("~")), 13]

    def filler(self, n):
        return "~" * n


class NumericalTarget:
    """Causal bigram logits, including a tie resolved to the smaller ID."""
    def __init__(self):
        self.proof = {"weight_provenance": g.FULL, "checkpoint_revision": b.REVISION,
                      "weight_evidence_sha256": g.RELEASE_SHARDS_SHA256, "shard_count": 50}
        self.calls = []
        self.cached_calls = []

    def logits(self, tokens):
        self.calls.append(tuple(tokens))
        out = np.zeros((1, len(tokens), b.VOCAB), dtype=np.float32)
        for i, token in enumerate(tokens):
            out[0, i, {13: 7, 7: 9, 9: g.EOS}.get(token, 21)] = 4
            if token == 13:
                out[0, i, 18] = 4
        return out

    def scheduled(self):
        def advance(prior, query, name):
            prefix = prior or []
            self.cached_calls.append((name, list(prefix), list(query)))
            return prefix + query, self.logits(query)
        return advance

    def normal(self):
        def advance(prior, query, emit):
            prefix = prior or []
            self.cached_calls.append((emit, list(prefix), list(query)))
            return prefix + query, b.ids_digest(query), self.logits(query[-1:]) if emit else None
        return advance


class GreedyReference(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.target = NumericalTarget()
        self.ids = [7, 9, g.EOS]
        self.prep = self.dir / "prepared.json"
        self.obs = self.dir / "ids.json"
        self.output = self.dir / "ref.json"
        self.receipt = self.dir / "ref.receipt.json"
        self.make_prepared(self.prep, 0)
        b.write_json(self.obs, self.ids)

    def make_prepared(self, path, rep, cell="decode-math-greedy"):
        with patch.object(b, "Codec", FixtureCodec):
            self.assertEqual(b.main(["--prepare", cell, "--profile", "A", "--rep", str(rep),
                                     "--tokenizer-dir", "fixture", "--output", str(path)]), 0)
        return b.read_json(path)

    def command(self, *extra, prepared=None, run=None, execute=True, stepwise=False, normal=False):
        source = (["--normal-served"] if normal else ["--stepwise"] if stepwise
                  else ["--run" if run else "--ids", str(run or self.obs)])
        args = ["--prepared", *map(str, prepared or [self.prep]), *source,
                "--checkpoint", "fixture", "--tokenizer-dir", "fixture", "--output", str(self.output), *extra]
        with (patch.object(b, "Codec", FixtureCodec), patch.object(g, "CpuOracle", return_value=self.target) as opened,
              redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO())):
            code = g.main(args + (["--execute"] if execute else []))
        return code, opened.call_count, json.loads(stdout.getvalue()) if stdout.getvalue() else None

    def sample(self, prepared, ids):
        return {"reference_key": prepared["reference_key"], "parameters": prepared["parameters"], "model": b.SERVED_ID,
                "prompt_sha256": b.sha(prepared["prompt"].encode()), "input_tokens": prepared["input_tokens"],
                "prompt_tokens": prepared["input_tokens"], "prompt_ids_sha256": prepared["prompt_ids_sha256"],
                "output_ids": ids, "output_ids_source": "trace", "output_ids_sha256": b.ids_digest(ids),
                "completion_tokens": len(ids), "finish_reason": "stop", "response_id": prepared["reference_key"][:12],
                "errors": ["answer failed the workload check"]}

    def raw(self, samples):
        service = {"checkpoint": [b.MODEL, b.REVISION], "tokenizer": [b.TOKENIZER, b.TOKENIZER_REV], "model": b.SERVED_ID}
        out = {"schema": b.SCHEMA, "service": service, "service_sha256": b.digest(service), "run_id": "cpu-test",
               "trace_sha256": "1"*64, "cells": [{"waves": [{"samples": samples}]}], "errors": []}
        path = self.dir / "raw.json"
        b.write_json(path, out)
        return path

    def test_cli_prepared_manual_and_benchmark_ingestion(self):
        prepared = b.read_json(self.prep)
        code, loads, result = self.command()
        self.assertEqual((code, loads, result["verified_cases"]), (0, 1, 1))
        self.assertEqual(self.target.calls, [tuple(prepared["prompt_ids"] + self.ids[:-1])])
        ref, receipt = b.read_json(self.output), b.read_json(self.receipt)
        self.assertEqual(ref["cases"], {b.reference_key(prepared): self.ids})
        self.assertEqual(ref["receipt_sha256"], b.file_digest(self.receipt))
        self.assertEqual(ref["case_receipts"][b.reference_key(prepared)], b.file_digest(self.receipt))
        self.assertEqual(result["reference_sha256"], b.file_digest(self.output))
        case, = receipt["cases"]
        self.assertEqual(case["full_logits_shape"], [1, 5, b.VOCAB])
        self.assertEqual(case["scored_rows_half_open"], [2, 5])
        self.assertEqual(case["teacher_conditioned_argmax_ids"], self.ids)
        self.assertTrue(case["pinned_prompt_reproduced"])
        self.assertFalse(receipt["stepwise_decode_checked"])
        raw = b.read_json(self.raw([self.sample(prepared, self.ids)]))
        b.enrich(raw, None, self.output)
        self.assertTrue(next(b.sample_iter(raw))["greedy_id_parity"])
        original = self.output.read_bytes(), self.receipt.read_bytes()
        self.assertEqual(self.command()[0], 1)
        self.assertEqual((self.output.read_bytes(), self.receipt.read_bytes()), original)

    def test_divergent_tail_retained_only_in_receipt(self):
        bad = [7, 8, g.EOS]
        b.write_json(self.obs, bad)
        self.assertEqual(self.command()[:2], (1, 1))
        self.assertFalse(self.output.exists())
        row, = b.read_json(self.receipt)["cases"]
        self.assertEqual(row["observation"]["output_ids"], bad)
        self.assertEqual(row["teacher_conditioned_argmax_ids"], [7, 9, 21])
        self.assertEqual(row["first_mismatch"], {"completion_index": 1, "logit_row": 3, "observed_id": 8,
                                                 "argmax_id": 9, "observed_logit": 0.0, "argmax_logit": 4.0})

    def test_independent_prefill_and_cached_q1_emit_own_argmax_until_eos(self):
        p = self.make_prepared(self.prep, 0, "cold-32")
        prompt = p["prompt_ids"]
        self.obs.unlink()
        self.assertEqual(self.command(stepwise=True, execute=False)[:2], (0, 0))
        self.assertEqual(self.command(stepwise=True)[:2], (0, 1))
        receipt = b.read_json(self.receipt)
        row, = receipt["cases"]
        self.assertEqual((row["generated_ids"], row["completion_tokens"], row["finish_reason"]), (self.ids, 3, "stop"))
        self.assertTrue(receipt["stepwise_decode_checked"])
        self.assertEqual(receipt["method"], g.STEPWISE)
        self.assertNotIn("observation_source", receipt)
        self.assertNotIn("teacher_conditioned_argmax_ids", row)
        self.assertEqual([(k, past, q) for k, past, q in self.target.cached_calls],
                         [("prefill", [], prompt), ("decode-1", prompt, [7]), ("decode-2", prompt + [7], [9])])
        self.assertEqual([c["absolute_logit_row"] for c in row["calls"]], [31, 32, 33])
        self.assertEqual([c["full_logits_shape"] for c in row["calls"]], [[1, 32, b.VOCAB], [1, 1, b.VOCAB], [1, 1, b.VOCAB]])
        self.assertEqual([c["argmax_id"] for c in row["calls"]], self.ids)
        self.assertEqual(b.read_json(self.output)["cases"], {p["reference_key"]: self.ids})

    def test_interrupted_decode_keeps_last_argmax_and_pending_call_without_publishing(self):
        p = self.make_prepared(self.prep, 0, "cold-32")
        normal = self.target.scheduled()

        def fail_second(prior, query, name):
            if prior is None:
                return normal(prior, query, name)
            progress = b.read_json(self.receipt)["cases"][0]
            self.assertEqual(progress["generated_ids"], [7])
            self.assertEqual(progress["calls"][0]["full_logits_shape"], [1, p["input_tokens"], b.VOCAB])
            self.assertEqual(progress["calls"][1]["query_ids"], [7])
            self.assertNotIn("argmax_id", progress["calls"][1])
            raise RuntimeError("read failed during decode")

        with patch.object(self.target, "scheduled", return_value=fail_second):
            self.assertEqual(self.command(stepwise=True)[:2], (1, 1))
        report = b.read_json(self.receipt)
        self.assertFalse(report["stepwise_decode_checked"] or self.output.exists())
        row, = report["cases"]
        self.assertEqual((row["status"], row["generated_ids"], row["completion_tokens"]), ("failed", [7], 1))
        self.assertNotIn("finish_reason", row)
        self.assertIn("read failed", row["error"])

    def test_normal_split_head_and_completed_case_survive_resume(self):
        def encode(codec, rendered):
            return [120000, int(b.sha(rendered.encode())[:4], 16), *([31] * 65), 13]

        with patch.object(FixtureCodec, "encode", encode):
            p0 = self.make_prepared(self.prep, 0)
            other = self.dir / "second.json"
            p1 = self.make_prepared(other, 1)
            inputs = [self.prep, other]
            _, loads, dry = self.command(normal=True, prepared=inputs, execute=False)
            self.assertEqual(loads, 0)
            self.assertEqual([r["prefill_chunk_rows"] for r in dry["cases"]], [[64, 4], [64, 4]])
            self.assertTrue(all(r["max_tokens"] == 192 and r["max_cached_tokens"] == 259 for r in dry["cases"]))
            advance = self.target.normal()

            def interrupt(prior, query, emit):
                if prior is None and query[1] == p1["prompt_ids"][1]:
                    raise KeyboardInterrupt
                return advance(prior, query, emit)

            with patch.object(self.target, "normal", return_value=interrupt), self.assertRaises(KeyboardInterrupt):
                self.command(normal=True, prepared=inputs)
            self.assertFalse(self.output.exists())
            seal = self.output.with_suffix(".cases") / (p0["reference_key"] + ".json")
            original = seal.read_bytes()
            self.assertEqual(seal.stat().st_mode & 0o777, 0o400)
            first = json.loads(original)["case"]
            self.assertEqual(first["generated_ids"], self.ids)
            self.assertEqual([(c["query_rows"], c["past_tokens"], c["head_rows"]) for c in first["calls"]],
                             [(64, 0, 0), (4, 64, 1), (1, 68, 1), (1, 69, 1)])
            self.assertEqual([c["query_ids"] for c in first["calls"][2:]], [[7], [9]])
            self.assertNotIn("last_row_sha256_le_f32", first["calls"][0])
            self.assertIsNone(first["calls"][0]["absolute_logit_row"])
            self.assertTrue(all(len(c["hidden_sha256_le_bf16"]) == 64 for c in first["calls"]))
            self.target.cached_calls.clear()
            code, loads, result = self.command("--receipt", str(self.dir / "retry.json"), normal=True, prepared=inputs)
        self.assertEqual((code, loads, result["verified_cases"]), (0, 1, 2))
        self.assertEqual(len(self.target.cached_calls), 4)
        self.assertEqual(seal.read_bytes(), original)
        reference = b.read_json(self.output)
        self.assertEqual(reference["cases"], {p0["reference_key"]: self.ids, p1["reference_key"]: self.ids})
        self.assertEqual(reference["case_receipts"][p0["reference_key"]], b.sha(original))

    def test_compiled_experts_require_normal_and_bind_distinct_resume_identity(self):
        code, loads, _ = self.command("--compiled-experts", execute=False)
        self.assertEqual((code, loads), (1, 0))
        code, loads, report = self.command("--compiled-experts", normal=True, execute=False)
        self.assertEqual((code, loads, report["compiled_experts"]), (0, 0, True))

        code, _, result = self.command("--compiled-experts", normal=True)
        self.assertEqual((code, result["verified_cases"]), (0, 1))
        saved = b.read_json(self.receipt)
        self.assertIn("tools/hy4_reference_expert_decode.py", saved["source_sha256"])
        self.output.unlink()
        code, _, result = self.command("--receipt", str(self.dir / "serial-receipt.json"), normal=True)
        self.assertEqual((code, result["verified_cases"]), (1, 0))
        self.assertFalse(self.output.exists())

    def test_stepwise_cap_and_nonfinite_query(self):
        calls = []
        logits = np.zeros((1, 1, b.VOCAB), dtype=np.float32)
        logits[0, 0, 3] = 4
        def advance(prior, query, name):
            calls.append(query.copy())
            return len(calls), np.broadcast_to(logits, (1, len(query), b.VOCAB))
        row = {}
        g.generate(advance, [11, 15], 3, row, lambda: None)
        self.assertEqual((row["generated_ids"], row["finish_reason"], calls), ([3, 3, 3], "length", [[11, 15], [3], [3]]))
        logits[0, 0, 7] = np.inf
        row = {}
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            g.generate(advance, [36], 1, row, lambda: None)
        self.assertFalse(row["generated_ids"])
        self.make_prepared(self.prep, 0, "cold-14000")
        self.assertEqual(self.command("--max-rows", "16000", stepwise=True)[:2], (1, 0))
        self.assertIn("scheduled target limit", b.read_json(self.receipt)["cases"][0]["error"])

    def test_keyed_batch_one_open_multiple_forwards_partial_reference(self):
        p0 = b.read_json(self.prep)
        other = self.dir / "second.json"
        p1 = self.make_prepared(other, 1)
        a, z = self.sample(p0, self.ids), self.sample(p1, [8, 9, g.EOS])
        raw_path = self.raw([z, a])
        before = raw_path.read_bytes()
        code, loads, result = self.command(prepared=[self.prep, other], run=raw_path)
        self.assertEqual((code, loads, result["status"], len(self.target.calls)), (1, 1, "partial", 2))
        self.assertEqual(raw_path.read_bytes(), before)
        self.assertEqual(b.read_json(self.output)["cases"], {p0["reference_key"]: self.ids})
        good, bad = b.read_json(self.receipt)["cases"]
        self.assertEqual(good["observation"]["errors"], a["errors"])
        self.assertEqual((good["status"], bad["status"]), ("verified", "failed"))
        self.assertEqual(bad["first_mismatch"]["completion_index"], 0)

    def test_prefixes_and_terminal_tokens_cannot_be_certified(self):
        self.assertEqual(g.ending([g.EOS], 1), "stop")
        self.assertEqual(g.ending([6, 7], 2), "length")
        for ids in ([], [7, 8], [g.EOS, 120002], [7, g.EOS, g.EOS], [7, 9, 2, g.EOS]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                g.ending(ids, 3)
        case = g.Prepared.parse(b.read_json(self.prep))
        for bad in ({"completion_tokens": 4}, {"finish_reason": "length"}, {"input_tokens": 5}, {"output_ids_source": "retokenized"},
                    {"output_ids_sha256": "0"*64}, {"reference_key": "wrong"}, {"output_ids": [True, g.EOS]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                g.observed(case, {"output_ids": self.ids, **bad}, None, {})

    def test_complete_length_case_with_no_eos(self):
        p = self.make_prepared(self.prep, 0, "cold-32")
        ids = [7] * p["parameters"]["max_tokens"]
        b.write_json(self.obs, {"reference_key": p["reference_key"], "output_ids": ids,
                                "finish_reason": "length", "completion_tokens": len(ids)})
        uniform = np.zeros(b.VOCAB, dtype=np.float32)
        uniform[7] = 1
        with patch.object(self.target, "logits", lambda tokens: np.broadcast_to(uniform, (1, len(tokens), len(uniform)))):
            self.assertEqual(self.command()[:2], (0, 1))
        receipt = b.read_json(self.receipt)["cases"][0]
        self.assertEqual((receipt["forward_rows"], receipt["scored_rows_half_open"]), (95, [31, 95]))
        self.assertEqual(b.read_json(self.output)["cases"][p["reference_key"]], ids)

    def test_prepared_tamper_and_retokenize_even_if_hashes_forged(self):
        original = b.read_json(self.prep)
        for field, wrong in (("input_tokens", 1), ("prompt_ids_sha256", "0"*64), ("reference_key", "1"*64),
                             ("checkpoint", [b.MODEL, "other"]), ("tokenizer", [b.TOKENIZER, "other"])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                g.Prepared.parse({**original, field: wrong})
        forged = copy.deepcopy(original)
        forged["prompt_ids"][1] += 1
        forged["prompt_ids_sha256"] = b.ids_digest(forged["prompt_ids"])
        forged["reference_key"] = b.reference_key(forged)
        b.write_json(self.prep, forged)
        self.assertEqual(self.command()[:2], (1, 0))
        self.assertFalse(self.output.exists())
        self.assertIn("different text or token IDs", b.read_json(self.receipt)["cases"][0]["error"])

    def test_bounded_dry_run_and_refusal_before_model_io(self):
        code, calls, report = self.command(execute=False)
        self.assertEqual((code, calls, report["cases"][0]["forward_rows"]), (0, 0, 5))
        self.assertFalse(self.output.exists() or self.receipt.exists())
        self.assertEqual(self.command("--max-rows", "4")[:2], (1, 0))
        self.assertIn("exceed budget", b.read_json(self.receipt)["cases"][0]["error"])

    def test_large_explicit_row_budget_still_checks_eager_memory(self):
        self.make_prepared(self.prep, 0, "cold-14000")
        with patch.object(g, "memory_available", return_value=1 << 20):
            self.assertEqual(self.command("--max-rows", "15000")[:2], (1, 0))
        row, = b.read_json(self.receipt)["cases"]
        self.assertGreater(row["eager_tensor_memory_floor_bytes"], 90_000_000_000)
        self.assertIn("exceeds available memory", row["error"])

    def test_manual_transport_failure_survives_in_receipt(self):
        broken = {"error": "stream ended before [DONE]", "output_ids": None}
        b.write_json(self.obs, broken)
        self.assertEqual(self.command()[:2], (1, 0))
        row, = b.read_json(self.receipt)["cases"]
        self.assertEqual(row["observation"], broken)
        self.assertIn(broken["error"], row["error"])
        self.assertEqual(b.read_json(self.obs), broken)
        self.assertFalse(self.output.exists())

    def test_raw_sample_requires_exact_counts_and_key(self):
        p = b.read_json(self.prep)
        good = self.sample(p, self.ids)
        run = b.read_json(self.raw([good]))
        for bad in ({"prompt_tokens": True}, {"prompt_tokens": 1}, {"output_ids_sha256": "wrong"},
                    {"output_ids_source": "retokenized"}, {"finish_reason": None},
                    {"model": "another"}, {"parameters": {**good["parameters"], "max_tokens": 1}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                g.observed(g.Prepared.parse(p), {**good, **bad}, run, {})
        with self.assertRaisesRegex(ValueError, "source trace SHA"):
            g.observed(g.Prepared.parse(p), good, {**run, "trace_sha256": None}, {})
        same_key = {**good, "parameters": {**good["parameters"], "seed": good["parameters"]["seed"] + 16}}
        self.assertEqual(b.reference_key(same_key), good["reference_key"])
        self.assertEqual(g.observed(g.Prepared.parse(p), same_key, run, {}), self.ids)
        for samples, error in (([{**good, "reference_key": "another"}], "no exact raw sample"),
                               ([good, self.sample(p, [8, 9, g.EOS])], "conflicting exact raw completions")):
            with self.subTest(count=len(samples)):
                code, loads, report = self.command(run=self.raw(samples), execute=False)
                self.assertEqual((code, loads), (1, 0))
                self.assertIn(error, report["cases"][0]["error"])
        other = self.dir / "equal-prepared.json"
        other.write_bytes(self.prep.read_bytes())
        repeat = self.raw([good, {**same_key, "response_id": "another-rep"}])
        self.assertEqual(self.command(run=repeat, prepared=[self.prep, other])[:2], (0, 1))
        row, duplicate = b.read_json(self.receipt)["cases"]
        self.assertEqual(len(self.target.calls), 1)
        self.assertEqual(row["other_observations"][0]["observation"]["response_id"], "another-rep")
        self.assertEqual((duplicate["status"], duplicate["same_reference_as"]), ("duplicate_input", str(self.prep)))

    def test_unverified_source_and_nonnumeric_or_incomplete_output(self):
        self.target.proof["weight_provenance"] = "observed-ranges-sha256-v1"
        self.assertEqual(self.command()[:2], (1, 1))
        self.assertFalse(self.target.calls or self.output.exists())
        self.assertIn("all 50", b.read_json(self.receipt)["errors"][0])
        class Broken:
            def __init__(self, matrix):
                self.matrix = matrix
            def logits(self, _):
                return self.matrix
        for matrix in (np.zeros((1, 1, 5), np.float32), np.zeros((1, 1, b.VOCAB), np.float16),
                       np.full((1, 1, b.VOCAB), np.nan, dtype=np.float32)):
            with self.subTest(shape=matrix.shape, dtype=matrix.dtype), self.assertRaises(ValueError):
                g.score(Broken(matrix), [13], [g.EOS])


@unittest.skipUnless(all(os.environ.get("HY4_GREEDY_" + name) for name in ("PREPARED", "IDS", "CHECKPOINT", "TOKENIZER")),
                     "requires an authenticated local checkpoint, tokenizer and known complete observed benchmark case")
class RealGreedyReference(unittest.TestCase):
    def test_real_prepared_case(self):
        """Set HY4_GREEDY_FIRST_MISMATCH to the known zero-based divergent index for a negative fixture."""
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "reference.json"
            args = [arg for opt, name in (("--prepared", "PREPARED"), ("--ids", "IDS"), ("--checkpoint", "CHECKPOINT"),
                                           ("--tokenizer-dir", "TOKENIZER")) for arg in (opt, os.environ["HY4_GREEDY_"+name])]
            divergence = os.environ.get("HY4_GREEDY_FIRST_MISMATCH")
            self.assertEqual(g.main([*args, "--execute", "--output", str(out)]), int(divergence is not None))
            report = b.read_json(out.with_suffix(".receipt.json"))
            row, = report["cases"]
            self.assertEqual(report["oracle"]["weight_evidence_sha256"], g.RELEASE_SHARDS_SHA256)
            self.assertEqual(len(row["teacher_conditioned_argmax_ids"]), row["completion_tokens"])
            if divergence is None:
                self.assertEqual(b.read_json(out)["cases"][row["reference_key"]], row["observation"]["output_ids"])
            else:
                self.assertFalse(out.exists())
                self.assertEqual(row["first_mismatch"]["completion_index"], int(divergence))


if __name__ == "__main__":
    unittest.main()
