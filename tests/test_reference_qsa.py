import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from reference_qsa import (
    QSAAttention,
    QSACache,
    QSAConfig,
    apply_rope,
    bf16_round,
    packed_selection,
    rope_cos_sin,
    select_blocks,
)

ROOT = Path("/home/charrison/Projects/SM80InferrenceEngine/.local")
CAPTURE = ROOT / "captures/layers0-3-20261101"
CHECKPOINT = ROOT / "model-layers0-3"

TINY = QSAConfig(
    hidden_size=16, num_heads=4, num_kv_heads=2, head_dim=8, rotary_dim=4, rope_theta=10000.0,
    index_heads=2, index_head_dim=8, index_topk=8, compress_ratio=4, rms_norm_eps=1e-6,
)


def tiny_attention(seed=3):
    rng = np.random.default_rng(seed)
    c = TINY
    weight = lambda *shape: rng.standard_normal(shape, dtype=np.float32) * 0.3  # noqa: E731
    return QSAAttention(c, {
        "qkv": weight(c.qkv_rows, c.hidden_size),
        "q_norm": weight(c.head_dim),
        "k_norm": weight(c.head_dim),
        "o_proj": weight(c.hidden_size, c.num_heads * c.head_dim),
        "index_qk": weight(c.index_rows, c.hidden_size),
        "index_q_norm": weight(c.index_head_dim),
        "index_k_norm": weight(c.index_head_dim),
    })


class SelectionTest(unittest.TestCase):
    def test_all_blocks_when_within_budget(self):
        self.assertEqual(select_blocks(np.array([3.0, 1.0, 2.0]), 4).tolist(), [0, 1, 2])

    def test_top_blocks_ascending_with_lower_index_ties(self):
        scores = np.array([1.0, 5.0, 2.0, 5.0, 5.0, 0.0])
        self.assertEqual(select_blocks(scores, 2).tolist(), [1, 3])
        self.assertEqual(select_blocks(scores, 4).tolist(), [1, 2, 3, 4])

    def test_packed_row_expands_blocks_then_causal_tail(self):
        row = packed_selection(np.array([0, 2], np.int32), position=13, config=TINY)
        self.assertEqual(len(row), TINY.selection_width + 1)
        self.assertEqual(row[:10].tolist(), [0, 1, 2, 3, 8, 9, 10, 11, 12, 13])
        self.assertEqual(row[-1], 10)
        self.assertTrue(np.all(row[10:-1] == -1))
        # A complete group leaves no tail.
        self.assertEqual(packed_selection(np.array([0], np.int32), 3, TINY)[-1], 4)

    def test_ring_covers_one_speculative_step(self):
        self.assertEqual(TINY.ring_rows, 8)

    def test_bf16_round_ties_to_even(self):
        values = np.array([1.0 + 2**-8, 1.0 + 3 * 2**-8, -2.5], np.float32)
        self.assertEqual(bf16_round(values).tolist(), [1.0, 1.0 + 2**-6, -2.5])


class AttentionTest(unittest.TestCase):
    def run_positions(self, attention, inputs, splits):
        cache = QSACache(attention.config)
        outputs = []
        start = 0
        for size in splits:
            outputs += [attention.token(inputs[p], p, cache) for p in range(start, start + size)]
            start += size
        return outputs, cache

    def test_step_split_does_not_change_results(self):
        attention = tiny_attention()
        inputs = np.random.default_rng(5).standard_normal((23, TINY.hidden_size), dtype=np.float32)
        whole, _ = self.run_positions(attention, inputs, [23])
        steps, _ = self.run_positions(attention, inputs, [7, 5, 5, 1, 5])
        for a, b in zip(whole, steps, strict=True):
            np.testing.assert_array_equal(a.selected, b.selected)
            np.testing.assert_array_equal(a.output, b.output)

    def test_compressed_keys_pool_the_group_then_norm_and_rope_at_its_first_position(self):
        attention = tiny_attention()
        c = TINY
        inputs = np.random.default_rng(7).standard_normal((8, c.hidden_size), dtype=np.float32)
        outputs, cache = self.run_positions(attention, inputs, [8])
        raw = np.stack([bf16_round(o.projected_qk[c.index_heads * c.index_head_dim :]) for o in outputs])
        pooled = bf16_round(raw[4:8].mean(axis=0))
        normed = pooled / np.sqrt(np.mean(pooled * pooled) + c.rms_norm_eps) * (1 + attention.tensors["index_k_norm"])
        cos, sin = rope_cos_sin(np.array([4]), c.rotary_dim, c.rope_theta)
        expected = apply_rope(normed[None], cos[0], sin[0], c.rotary_dim)[0]
        np.testing.assert_allclose(cache.compressed[1], bf16_round(expected), rtol=0, atol=1e-6)
        self.assertIsNone(outputs[6].compressed_key)

    def test_attention_over_budget_uses_only_the_top_blocks(self):
        attention = tiny_attention()
        c = TINY
        inputs = np.random.default_rng(11).standard_normal((30, c.hidden_size), dtype=np.float32)
        outputs, cache = self.run_positions(attention, inputs, [30])
        last = outputs[-1]
        visible = 30 // c.compress_ratio
        scores = np.maximum(cache.compressed[:visible] @ last.index_query.T, 0).sum(axis=1)
        top = np.sort(np.argsort(-scores, kind="stable")[: c.block_topk])
        tokens = np.concatenate([(top[:, None] * 4 + np.arange(4)).ravel(), [28, 29]])
        np.testing.assert_array_equal(last.selected[: last.selected[-1]], tokens)
        group = c.num_heads // c.num_kv_heads
        gate = 1 / (1 + np.exp(-last.output_gate.reshape(c.num_heads, c.head_dim)))
        for head in range(c.num_heads):
            keys = cache.key[tokens, head // group]
            logits = keys @ last.query[head] / math.sqrt(c.head_dim)
            weights = np.exp(logits - logits.max())
            expected = (weights / weights.sum()) @ cache.value[tokens, head // group] * gate[head]
            np.testing.assert_allclose(last.attn_output[head], expected, rtol=1e-5, atol=1e-6)


@unittest.skipUnless(CAPTURE.is_dir() and CHECKPOINT.is_dir(), "layers 0-3 capture or checkpoint missing")
class CaptureTest(unittest.TestCase):
    def test_reference_tracks_vllm_layer3(self):
        from compare_qsa import QSALayerReference, compare_capture

        report = compare_capture(CAPTURE, QSALayerReference.from_checkpoint(CHECKPOINT, 3))
        self.assertTrue(report["history_complete"])
        self.assertTrue(report["selection_exact"])
        self.assertEqual(report["router"]["mismatched_tokens"], 0)
        self.assertLess(report["envelope"]["attn_gated"]["max"], 0.02)
        self.assertLess(report["envelope"]["streams"]["max"], 0.02)


if __name__ == "__main__":
    unittest.main()
