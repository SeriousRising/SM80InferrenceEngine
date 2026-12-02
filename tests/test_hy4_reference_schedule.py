"""Stateful eager Hy4 CPU reference. The small model is entirely local."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from .test_reference_hy4_upstream import Fixture, HAS_HF, HAS_TORCH, pinned_cpu_imports
else:
    from test_reference_hy4_upstream import Fixture, HAS_HF, HAS_TORCH, pinned_cpu_imports


class SchedulePlan(unittest.TestCase):
    def test_default_dry_run_needs_no_model_or_device(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as d:
            root = Path(__file__).resolve().parents[1]
            dest = Path(d) / "absent"
            proc = subprocess.run([sys.executable, str(root / "tools/hy4_reference_schedule.py"),
                                   "--checkpoint", str(dest), "--output-dir", str(dest)],
                                  capture_output=True, text=True, check=True)
            plan = json.loads(proc.stdout)
            self.assertTrue(plan["dry_run"] and plan["verify_checkpoint"])
            self.assertFalse(dest.exists())
            calls = {v["name"]: v for v in plan["calls"]}
            self.assertEqual(calls["verify_a"]["query"], [42, 42, 71])
            self.assertEqual(calls["verify_b"]["query"], [42, 42, 89])
            for replay, query in (("replay_b", [42, 71, 71]), ("fork_b", [42, 89, 89])):
                self.assertEqual((calls[replay]["parent"], calls[replay]["retain_from_parent"], calls[replay]["query"]),
                                 ("verify_b", 1, query))
            self.assertEqual((calls["no_spec"]["parent"], calls["no_spec"]["query"]), ("bos", [42, 42]))


@unittest.skipUnless(HAS_TORCH and HAS_HF, "requires CPU PyTorch and the pinned Transformers Hy4 model")
class ScheduleReference(unittest.TestCase):
    def fixture(self):
        import torch
        from hy4_reference_target import Target
        from hy4_reference_schedule import ScheduledTarget
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        torch.manual_seed(72351)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        fixture = Fixture(Path(tmp.name))
        target = Target(fixture.write(), "bf16", "production")
        fixture.resident_bf16("production")
        return fixture, target, ScheduledTarget(target)

    @pinned_cpu_imports
    def test_normal_chunk_and_q1_against_resident_hf_with_full_ngram_history(self):
        import torch
        from transformers.cache_utils import DynamicCache
        from hy4_reference_schedule import NormalTarget
        from unittest.mock import patch

        with torch.inference_mode():
            f, target, _ = self.fixture()
            runner = NormalTarget(target)
            prompt = [4, 10, 0, 9] * 16 + [11, 7, 31]
            ref_cache = DynamicCache(config=f.model.config)
            ref_ids, prior = [], None
            query = prompt[:64]
            for i in range(4):
                emit = i > 0
                ref_ids.extend(query)
                ids = torch.tensor([query])
                ngrams = f.model.build_ngram_tokens(torch.tensor([ref_ids]), None)[:, -len(query):]
                hidden = f.model(input_ids=ids, ngram_tokens=ngrams, engram_mask=ids != 0,
                                 cache=ref_cache, use_cache=True).last_hidden_state
                with patch.object(target, "project_logits", wraps=target.project_logits) as head:
                    result, hidden_sha, logits = runner.advance(prior, query, emit)
                self.assertEqual(hidden_sha, hashlib.sha256(hidden.contiguous().view(torch.int16).numpy()
                                                           .astype("<i2", copy=False)).hexdigest())
                self.assertEqual(result.ngram_tail.tolist(), [ref_ids[-2:]])
                self.assertEqual(result.cache.get_seq_length(), len(ref_ids))
                if prior is not None:
                    self.assertIs(result.cache, prior.cache)
                prior = result
                if emit:
                    head.assert_called_once()
                    self.assertEqual(tuple(head.call_args.args[0].shape), (1, 1, 32))
                    expected = f.head(hidden[:, -1:].float())
                    torch.testing.assert_close(logits, expected, atol=0, rtol=0)
                    query = [int(expected.argmax())]
                else:
                    head.assert_not_called()
                    self.assertIsNone(logits)
                    query = prompt[64:]

    @pinned_cpu_imports
    def test_crop_and_fork_against_independently_loaded_full_hf_model(self):
        import torch
        from transformers.cache_utils import DynamicCache
        with torch.inference_mode():
            f, target, runner = self.fixture()
            # Run the resident, quantized fixture through HF's normal entry point.
            # This side owns a separate cache and raw token ledger. The sequence
            # crosses the fixture's sliding window (3) and sparse selection (4).
            def reference(prior, previous_ids, query, keep):
                cache = deepcopy(prior) if prior is not None else DynamicCache(config=f.model.config)
                cache.activate_past_recording()
                ids = torch.tensor([query])
                all_ids = torch.tensor([previous_ids + query])
                ngrams = f.model.build_ngram_tokens(all_ids, None)[:, len(previous_ids):]
                streams, selected, handles = {}, {}, []
                for i, layer in enumerate(f.model.layers):
                    handles.append(layer.register_forward_hook(lambda m, args, out, i=i: streams.update({i: out})))
                    idx = layer.self_attn.compressed_indexer
                    if idx is not None:
                        handles.append(idx.register_forward_hook(
                            lambda m, args, mask, i=i: selected.update({i: torch.where(mask[0, 0, keep - 1] == 0)[0]})))
                try:
                    hidden = f.model(input_ids=ids, ngram_tokens=ngrams, engram_mask=ids != 0, cache=cache,
                                     use_cache=True).last_hidden_state
                finally:
                    for handle in handles:
                        handle.remove()
                logits = f.head(hidden.float())
                cache.crop(keep - len(query))
                return cache, streams, selected, hidden, logits

            def check(prior, ref_cache, previous_ids, query, keep):
                run = runner.stage(prior, query, "fixture")
                branch = run.retain(keep)
                cache, streams, selected, hidden, logits = reference(ref_cache, previous_ids, query, keep)
                state = branch.state
                n = len(previous_ids)
                self.assertEqual(state.tokens.tolist(), [previous_ids + query[:keep]])
                for i, layer in enumerate(cache.layers):
                    torch.testing.assert_close(state.outputs[f"layer.{i}.streams"][:, n:], streams[i][:, :keep],
                                               rtol=0, atol=0)
                    for field in ("keys", "values", "indexer_keys", "indexer_position_ids"):
                        expected = getattr(layer, field, None)
                        if expected is not None:
                            torch.testing.assert_close(getattr(branch.cache.layers[i], field), expected, rtol=0, atol=0)
                    if i in selected:
                        self.assertTrue(torch.equal(state.history[i].selected, selected[i]))
                        self.assertTrue((selected[i] < n + keep).all())
                torch.testing.assert_close(state.outputs["target.hidden"][:, n:], hidden[:, :keep], atol=0, rtol=0)
                torch.testing.assert_close(state.outputs["target.logits"][:, n:], logits[:, :keep], atol=0, rtol=0)
                return branch, cache

            root, ref_root = check(None, None, [], [4, 10], 2)
            partial, ref_partial = check(root, ref_root, [4, 10], [9, 11, 17, 23], 1)
            a, _ = check(partial, ref_partial, [4, 10, 9], [11, 7, 7], 2)
            b, _ = check(partial, ref_partial, [4, 10, 9], [31, 17, 17], 2)
            self.assertEqual(root.state.tokens.tolist(), [[4, 10]])
            self.assertEqual(ref_partial.get_seq_length(), 3)
            self.assertEqual(partial.cache.get_seq_length(), 3)
            self.assertFalse(torch.equal(a.state.history[2].latent, b.state.history[2].latent))
            self.assertLess(a.state.history[2].selected.numel(), a.state.tokens.numel())
            terminal = runner.terminal(a)
            single = f.head(a.state.outputs["target.hidden"][:, -1:].float())
            torch.testing.assert_close(terminal.outputs["target.logits"][:, -1:], single, atol=0, rtol=0)

    @pinned_cpu_imports
    def test_fixed_shape_future_and_actual_invocation_heads(self):
        import torch
        from hy4_reference_schedule import _observe_mask, compare_prefix
        with torch.inference_mode():
            f, target, runner = self.fixture()
            x = runner.stage(None, [4, 10, 11], "x")
            y = runner.stage(None, [4, 31, 7], "y")
            diff = compare_prefix(x.retain(1).state, y.retain(1).state)
            self.assertEqual(diff["layer.0.streams"]["different"], 0)
            self.assertEqual(diff["history.0.selected"]["different"], 0)
            with self.assertRaisesRegex(ValueError, "future key"):
                _observe_mask(torch.zeros(1, 1, 2, 2), 0, 2)
            with self.assertRaisesRegex(ValueError, "mask value"):
                _observe_mask(torch.tensor([[[[0., -0.1], [0., 0.]]]]), 0, 2)
            self.assertFalse(torch.equal(x.outputs["target.logits"][:, -1], y.outputs["target.logits"][:, -1]))
            prefix = runner.stage(None, [4], "prefill").retain(1)
            verify = runner.stage(prefix, [10, 11, 7], "verify")
            joined = verify.retain(2).state
            torch.testing.assert_close(joined.outputs["target.logits"][:, :1], prefix.state.outputs["target.logits"],
                                       rtol=0, atol=0)
            torch.testing.assert_close(joined.outputs["target.logits"][:, 1:], verify.outputs["target.logits"][:, :2],
                                       rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "retained row count"):
                verify.retain(4)
            with self.assertRaisesRegex(ValueError, "short-prefix limit"):
                runner.stage(prefix, [1] * 128, "out_of_range")
            with self.assertRaisesRegex(ValueError, "integer text token"):
                runner.stage(prefix, [True], "invalid")

    @pinned_cpu_imports
    def test_q1_tree_observes_actual_masks_and_forks_the_full_cache(self):
        import torch
        from hy4_reference_q1 import Q1Tree, cache_digest, visibility
        with torch.inference_mode():
            _, _, runner = self.fixture()
            tree = Q1Tree(runner, bos=4)
            ids = (4, 31, 7, 11, 29)
            a = tree.get(ids)
            b = tree.get((*ids[:-1], 5))
            self.assertEqual([call["past"] for call in a.calls], list(range(len(ids))))
            self.assertTrue(all(call["head_rows"] == call["retained_query_rows"] == len(call["query"]) == 1
                                for call in a.calls))
            prefix = tree.get(ids[:-1])
            self.assertEqual(cache_digest(prefix.cache), tree.digests[ids[:-1]])
            self.assertNotEqual(cache_digest(a.cache), cache_digest(b.cache))
            for key in ("layer.0.streams", "target.hidden", "target.logits"):
                self.assertTrue(torch.equal(a.state.outputs[key][:, :-1], b.state.outputs[key][:, :-1]))
            masks = visibility(tree, ids)
            self.assertEqual(tuple(masks.shape), (5, runner.target.config.num_hidden_layers, 5))
            self.assertFalse(masks.transpose(0, 1).triu(1).any())
            for layer, history in a.state.history.items():
                self.assertTrue(torch.equal(masks[-1, layer].nonzero().flatten(), history.selected))

    @pinned_cpu_imports
    def test_q1_preserves_issued_checksum_and_rejects_changed_pending_anchor(self):
        import torch
        from safetensors.torch import save_file
        from hy4_reference_q1 import file_sha, publish_capture
        with tempfile.TemporaryDirectory() as td:
            path, candidate = Path(td) / "published", Path(td) / "candidate"
            tensor = {"x": torch.tensor([[-0., 1.]])}
            save_file(tensor, candidate, metadata={"schedule_pending_anchor": "17"})
            first = publish_capture(candidate, path)
            candidate.unlink()
            save_file(tensor, candidate, metadata={"schedule_pending_anchor": "17"})
            self.assertEqual(publish_capture(candidate, path), first)
            save_file(tensor, candidate, metadata={"schedule_pending_anchor": "18"})
            with self.assertRaisesRegex(ValueError, "different qualification"):
                publish_capture(candidate, path)
            self.assertEqual(file_sha(path), first)

    @pinned_cpu_imports
    def test_schedule_capture_restores_with_proof_and_explicit_last_row_head(self):
        import torch
        from safetensors import safe_open
        from hy4_reference_schedule import SCHEMA, resident_suite, save_case
        from reference_hy4 import restore
        with torch.inference_mode():
            f, target, runner = self.fixture()
            prefix = runner.stage(None, [4], "prefill").retain(1)
            accepted = runner.stage(prefix, [10, 11, 7], "verify").retain(2)
            state = runner.terminal(accepted)
            path = f.root / "published.safetensors"
            receipt = save_case(path, state, accepted.calls, "terminal_fixture", terminal=True)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), receipt["sha256"])
            with self.assertRaisesRegex(ValueError, "complete pinned release proof"):
                resident_suite({"terminal_fixture": receipt})
            fresh = restore(path, target.weights, "bf16", "production")
            self.assertTrue(torch.equal(fresh.outputs["target.logits"], state.outputs["target.logits"]))
            with safe_open(path, framework="pt") as capture:
                meta = capture.metadata()
                self.assertEqual(meta["schedule_schema"], SCHEMA)
                self.assertEqual(meta["schedule_terminal_head"], "q1-last-row")
                self.assertEqual((meta["weight_provenance"], meta["checkpoint_revision"]),
                                 ("observed-ranges-sha256-v1", "unverified"))
                calls = json.loads(meta["schedule_calls"])
                self.assertEqual([(c["past"], c["query"], c["head_rows"], c["retained_query_rows"]) for c in calls],
                                 [(0, [4], 1, 1), (1, [10, 11, 7], 3, 2)])
                self.assertEqual(capture.get_slice("history.2.latent").get_shape()[2], 3)
                self.assertEqual(capture.get_slice("target.logits").get_dtype(), "F32")
