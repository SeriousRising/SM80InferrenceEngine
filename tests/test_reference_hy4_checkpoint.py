"""Opt-in independent DFly2 replay of a real --trace --dfly oracle capture.

Set HY4_REFERENCE_CHECKPOINT (contains model-nonexpert-09.safetensors) and
HY4_REFERENCE_CAPTURE, with the pinned Tencent checkout on PYTHONPATH.
"""

import hashlib
import json
import os
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import unittest

from test_reference_hy4_upstream import HAS_ANGEL, ROOT, pinned_cpu_imports, tencent_modules

REAL = os.environ.get("HY4_REFERENCE_CHECKPOINT") and os.environ.get("HY4_REFERENCE_CAPTURE")


def production_capture():
    from safetensors import safe_open

    with safe_open(os.environ["HY4_REFERENCE_CAPTURE"], framework="numpy") as capture:
        return capture.metadata().get("math_contract", "hf-eager") == "production"


def capture_evidence(case, capture):
    """Classify the source claim independently of numerical parity on the supplied context."""
    pins = json.loads((ROOT / "runtime/src/package/hy4_pins.json").read_bytes())
    meta = capture.metadata()
    case.assertEqual(meta["transformers_revision"], "0522432a32b2e89b0020fe28e8ffed350992b561")
    case.assertEqual(meta["angelspec_revision"], "9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee")
    case.assertEqual(meta["checkpoint_metadata_revision"], pins["revision"])
    mode = meta.get("weight_provenance")
    key = "provenance.weight_evidence"
    if mode is None:
        case.assertNotIn(key, capture.keys())
        case.assertNotIn("weight_evidence_sha256", meta)
        return "historical-unverified"
    case.assertEqual(meta["math_version"], {"production": "hy4-serving-v1", "hf-eager": "hy4-hf-eager-v1"}[meta["math_contract"]])
    case.assertEqual(meta["format"], {"fp32": "hy4-reference-v1", "bf16": "hy4-reference-v2"}[meta["arithmetic"]])
    case.assertEqual(capture.get_slice(key).get_dtype(), "U8")
    case.assertEqual(len(capture.get_slice(key).get_shape()), 1)
    data = capture.get_tensor(key).numpy().tobytes()
    case.assertEqual(hashlib.sha256(data).hexdigest(), meta["weight_evidence_sha256"])
    if mode == "pinned-shards-sha256-v1":
        case.assertEqual(meta["checkpoint_revision"], pins["revision"])
        case.assertEqual(json.loads(data), pins["shards"])
        case.assertEqual(meta["weight_evidence_sha256"], "9c3c3c07b324c26d45097db2b16bc390b65c31126368043224c7a8c82f4bb9b6")
    else:
        case.assertEqual(mode, "observed-ranges-sha256-v1")
        case.assertEqual(meta["checkpoint_revision"], "unverified")
        case.assertTrue(json.loads(data))
    return mode


def max_bf16_ulp(left, right):
    import torch

    def ordered(t):
        bits = t.contiguous().view(torch.int16).int()
        return torch.where(bits < 0, -32768 - bits, bits)
    return int((ordered(left) - ordered(right)).abs().max())


@unittest.skipUnless(REAL, "requires a real --trace CPU capture and checkpoint")
class RealProjectionReplay(unittest.TestCase):
    def test_block_fp8_projections_matched_precision(self):
        import torch
        import torch.nn.functional as F
        from safetensors import safe_open

        torch.set_num_threads(3)
        root = Path(os.environ["HY4_REFERENCE_CHECKPOINT"])
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        metrics = {}
        with safe_open(os.environ["HY4_REFERENCE_CAPTURE"], framework="pt", device="cpu") as capture:
            provenance = capture_evidence(self, capture)
            policy = capture.metadata()["arithmetic"]
            dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[policy]
            tokens = capture.get_slice("tokens").get_shape()[1]
            layers = range(1, min(3, int(capture.metadata()["next_layer"])))
            if not layers:
                self.skipTest("requires a trace through the first block-FP8 layer")
            for layer, name in product(layers, ("q_b_proj", "o_proj", "linear_gate")):
                key = f"model.layers.{layer}.self_attn.{name}.weight"
                trace = f"layer.{layer}.{name}"
                with safe_open(root / index[key], framework="pt", device="cpu") as shard:
                    codes = shard.get_tensor(key).float()
                    scale = shard.get_tensor(key + "_scale_inv").repeat_interleave(128, 0).repeat_interleave(128, 1)
                    weight = codes * scale[:codes.shape[0], :codes.shape[1]]
                x = capture.get_tensor(trace + ".last_input")
                actual = capture.get_tensor(trace + ".last_output")
                self.assertEqual(x.dtype, dtype)
                self.assertEqual(actual.dtype, dtype)
                # The trace retains the last query. Other rows are independent, but a
                # one-row GEMV selects a different CPU reduction than the original GEMM.
                queries = x.expand(-1, tokens, -1).contiguous()
                fp = F.linear(queries.float(), weight)[:, -1:]
                bf = F.linear(queries.bfloat16(), weight.bfloat16())[:, -1:]
                expected = fp if policy == "fp32" else bf
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
                if tokens == 1:
                    # Both replay and oracle ran GEMV with the identical input shape.
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                metrics[trace] = {"elements": actual.numel(), "bit_differences": int((actual != expected).sum()),
                                  "max_abs": float((actual - expected).abs().max()),
                                  "bf16_vs_fp32_rounded_bit_differences": int((fp.bfloat16() != bf).sum())}
                if dtype == torch.bfloat16:
                    metrics[trace]["max_bf16_ulp"] = max_bf16_ulp(actual, expected)
                    self.assertLessEqual(metrics[trace]["max_bf16_ulp"], 1)
        print(json.dumps({"device": "cpu", "arithmetic": policy, "capture_weight_provenance": provenance,
                          "matched_projections": metrics}, sort_keys=True))

    @pinned_cpu_imports
    def test_index_pool_native_gain_at_2056_positions(self):
        import torch
        import torch.nn.functional as F
        from safetensors import safe_open
        from hy4_reference_target import Target
        from hy4_reference_weights import Checkpoint

        torch.set_num_threads(3)
        root = Path(os.environ["HY4_REFERENCE_CHECKPOINT"])
        weights = Checkpoint(root)
        key = "model.layers.0.self_attn.compressed_indexer."
        names = [name for name in weights.weight_map if name.endswith(".compressed_indexer.key_norm.weight")]
        self.assertEqual(len(names), 12)
        for name in names:
            with safe_open(root / weights.weight_map[name], framework="pt") as shard:
                gain = shard.get_tensor(name)
                self.assertEqual(gain.dtype, torch.float32)
                self.assertTrue((gain != gain.bfloat16().float()).any())
        with safe_open(root / weights.weight_map[key + "key_norm.weight"], framework="pt") as shard:
            gain = shard.get_tensor(key + "key_norm.weight")
            value = shard.get_tensor(key + "key_value_projection.weight")
            gate = shard.get_tensor(key + "key_gate_projection.weight")
            bias = shard.get_tensor(key + "intra_group_ape")
        keys = torch.randn(1, 2056, 128, generator=torch.Generator().manual_seed(2506)).bfloat16()
        grouped = keys.float().reshape(1, 514, 4, 128)
        pooled = (F.linear(grouped, value) * (F.linear(grouped, gate) + bias).softmax(2)).sum(2)
        normalized = pooled * (pooled.square().mean(-1, keepdim=True) + weights.config["text_config"]["rms_norm_eps"]).rsqrt()
        with torch.inference_mode():
            for contract, gamma in (("production", gain), ("hf-eager", gain.bfloat16())):
                idx = Target(weights, "bf16", contract).layer(0).self_attn.compressed_indexer
                torch.testing.assert_close(idx.key_norm.weight, gamma, atol=0, rtol=0)
                actual = idx.pool_groups(keys)
                expected = (gamma * normalized).bfloat16()
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        difference = (gain * normalized).bfloat16() != (gain.bfloat16() * normalized).bfloat16()
        self.assertGreater(int(difference.sum()), 0)
        print(json.dumps({"layer0_group_key_gain": {"positions": 2056, "elements": difference.numel(),
                                                   "differing_between_contracts": int(difference.sum())}}))


@unittest.skipUnless(HAS_ANGEL and REAL,
                     "requires real checkpoint, DFly capture and pinned Tencent/AngelSpec")
class RealDraftReplay(unittest.TestCase):
    @pinned_cpu_imports(compiled=production_capture)
    def test_real_dfly_against_tencent_on_identical_target_context(self):
        import torch
        import torch.nn.functional as F
        from angelspec.models.draft.mtp import _interleaved_to_split_rope
        from safetensors import safe_open

        torch.set_num_threads(3)
        root = Path(os.environ["HY4_REFERENCE_CHECKPOINT"])
        config = json.loads((root / "config.json").read_text())
        text = config["text_config"]
        dflash, mla, dspark = tencent_modules()
        levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
        metrics = {}

        with (torch.inference_mode(),
              safe_open(os.environ["HY4_REFERENCE_CAPTURE"], framework="pt", device="cpu") as capture,
              safe_open(root / "model-nonexpert-09.safetensors", framework="pt", device="cpu") as shard):
            if "dfly.logits" not in capture.keys():
                self.skipTest("requires a completed --dfly --trace capture")
            meta = capture.metadata()
            provenance = capture_evidence(self, capture)
            policy = meta["arithmetic"]
            dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[policy]

            def native_tensor(key):
                # Independent safetensors/PyTorch decoder of the 2-D drafter matrices.
                t = shard.get_tensor(key)
                if t.dtype == torch.uint8:
                    codes = torch.stack((t & 15, t >> 4), dim=-1).reshape(t.shape[0], -1, 16)
                    block = shard.get_tensor(key + "_scale").float().unsqueeze(-1)
                    t = (levels[codes.long()] * block * shard.get_tensor(key + "_scale_2")).flatten(1)
                elif t.dtype == torch.float8_e4m3fn:
                    scales = shard.get_tensor(key + "_scale_inv").repeat_interleave(128, 0).repeat_interleave(128, 1)
                    t = t.float() * scales[:t.shape[0], :t.shape[1]]
                return t.to(dtype)

            def load(module, prefix):
                data = {name: native_tensor(f"model.dfly_layers.{prefix}.{name}") for name in module.state_dict()}
                module.load_state_dict(data, strict=True, assign=True)
                return module.eval()

            def embed(ids):
                table = shard.get_slice("model.embed_tokens.weight")
                return torch.stack([table[int(i)].to(dtype) for i in ids.flatten()]).view(*ids.shape, -1)

            def check(key, actual):
                expected = capture.get_tensor(key)
                self.assertEqual(actual.dtype, expected.dtype)
                delta = (actual.float() - expected.float()).abs()
                metrics[key] = {"elements": actual.numel(), "bit_differences": int((actual != expected).sum()),
                                "max_abs": float(delta.max())}
                if actual.dtype == torch.bfloat16:
                    ulp = max_bf16_ulp(actual, expected)
                    metrics[key]["max_bf16_ulp"] = ulp
                    self.assertLessEqual(ulp, 1, key)
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

            ids = capture.get_tensor("dfly.block_ids")
            hsize, eps = text["hidden_size"], text["rms_norm_eps"]
            mrope = text["rope_parameters"]["deepseek_sparse_attention"]
            c = SimpleNamespace(hidden_size=hsize, num_attention_heads=text["num_attention_heads"],
                                q_lora_rank=text["q_lora_rank"], kv_lora_rank=text["kv_lora_rank"],
                                qk_nope_head_dim=text["qk_nope_head_dim"], qk_rope_head_dim=text["qk_rope_head_dim"],
                                v_head_dim=text["v_head_dim"], rms_norm_eps=eps, gated_mla=True, learnable_sink=True,
                                attn_post_proj_norm=True, rope_parameters=mrope, target_index_layer=config["dfly_target_index_layer"],
                                index_topk=None, dsa_backend="torch", max_position_embeddings=text["max_position_embeddings"])
            width, context = ids.shape[1], capture.get_tensor("tokens").shape[1]
            hidden = embed(ids)
            fusion = load(dflash.MTPFusion(hsize, "slot0", eps), "mtp_fusion")
            hidden = hidden + fusion(hidden[:, 0], capture.get_tensor("target.hidden")[:, -1], width)
            draft_pos = torch.arange(context, context + width)[None]
            ctx_pos = torch.arange(context)[None]
            for i, (kv, index) in enumerate(zip(config["dfly_target_kv_layers"], config["dfly_target_index_layer"])):
                c.intermediate_size = shard.get_slice(f"model.dfly_layers.{i}.mlp.gate_proj.weight").get_shape()[0]
                # Meta allocation keeps the real fixture to one expanded draft layer.
                with torch.device("meta"):
                    block = dflash.DFlashDecoderLayer(c, i, mla.Hy4DraftMLAAttention(c))
                block = load(block, i)
                block.self_attn.rotary_emb = mla.MRotaryEmbedding(c.qk_rope_head_dim, mrope)
                latent = capture.get_tensor(f"history.{kv}.latent").squeeze(1)
                rope = _interleaved_to_split_rope(capture.get_tensor(f"history.{kv}.rope").squeeze(1))
                history = torch.cat((latent, rope), -1)
                selected = capture.get_tensor(f"history.{index}.selected")
                keep = torch.zeros(context + width, dtype=torch.bool)
                keep[selected] = True
                mask = SimpleNamespace(mask_mod=lambda b, h, q, k: keep[k] | ((k >= context) & (k <= context + q)))
                hidden = block(hidden, None, draft_pos, ctx_pos, block_mask=mask, context_latent=history)
                check(f"dfly.layer.{i}.hidden", hidden)
                del block
            hidden = load(dflash.DFlashRMSNorm(hsize, eps), "final_norm")(hidden)
            check("dfly.hidden", hidden)
            correction_width = shard.get_slice("model.dfly_layers.hidden_correction.gate_proj.weight").get_shape()[0]
            correct = load(dflash.HiddenStatesCorrection(hsize, hsize, correction_width, eps), "hidden_correction")
            # Both vLLM's proposal loop and SGLang's use one previous token per step.
            # CPU BF16 GEMV rounds differently from correcting all five slots in one GEMM.
            prev = embed(capture.get_tensor("dfly.previous_ids"))
            corrected = torch.stack([correct(slot, token) for slot, token in zip(hidden[:, 1:].unbind(1), prev.unbind(1))], 1)
            check("dfly.corrected", corrected)
            confidence = load(dspark.AcceptRatePredictor(hsize), "confidence_head")
            check("dfly.confidence_logits", torch.stack([confidence(slot) for slot in corrected.unbind(1)], 1).float())
            # The public head is BF16 with FP32 logits. Use the same one-query GEMV shape as serving.
            head = shard.get_slice("lm_head.weight")
            rows = []
            for row in range(0, text["vocab_size"], 4096):
                weight = head[row:row + 4096].float()
                rows.append(torch.stack([F.linear(h.float(), weight) for h in corrected.unbind(1)], dim=1))
            logits = torch.cat(rows, -1)
            check("dfly.logits", logits)
            torch.testing.assert_close(logits.argmax(-1), capture.get_tensor("dfly.greedy_ids"))
        print(json.dumps({"arithmetic": policy, "math_contract": meta.get("math_contract", "hf-eager"),
                          "capture_weight_provenance": provenance,
                          "independent_dfly": metrics}, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
