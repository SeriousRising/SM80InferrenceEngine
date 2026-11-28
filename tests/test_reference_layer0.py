import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from reference_layer0 import (
    DecoderLayer,
    Layer0Config,
    Layer0Reference,
    NVFP4Expert,
    PLEConfig,
    PLEReference,
    RangeRequestState,
    RequestState,
    commit_range_state,
    dequantize_nvfp4,
    run_decode_step,
    run_decode_step_range,
    run_prefill_chunks,
)


class TinyExperts:
    def __init__(self, experts):
        self.experts = experts

    def get(self, expert_id):
        return self.experts[expert_id]


def make_tiny_layer(seed=20261101):
    rng = np.random.default_rng(seed)
    config = Layer0Config(
        hidden_size=16,
        hc_count=4,
        hc_lowrank=3,
        num_key_heads=2,
        num_value_heads=4,
        key_head_dim=3,
        value_head_dim=2,
        conv_kernel_size=4,
        num_experts=6,
        top_k=2,
        intermediate_size=16,
        rms_norm_eps=1e-6,
        output_gate_type="sigmoid",
    )

    def weight(shape, scale=0.08):
        return rng.standard_normal(shape, dtype=np.float32) * scale

    tensors = {}
    for role in ("attn", "mlp"):
        tensors[f"{role}_norm"] = weight((config.hc_count, config.hidden_size), 0.1)
        tensors[f"{role}_down"] = weight((config.hc_lowrank, config.hc_count * config.hidden_size))
        tensors[f"{role}_inject"] = weight((config.hc_count, config.hc_count * config.hidden_size))
        tensors[f"{role}_up"] = weight((config.hc_count * config.hidden_size, config.hc_lowrank))
    tensors.update(
        qkv=weight((config.conv_dim, config.hidden_size)),
        z=weight((config.value_dim, config.hidden_size)),
        a=weight((config.num_value_heads, config.hidden_size), 0.04),
        b=weight((config.num_value_heads, config.hidden_size), 0.04),
        conv=weight((config.conv_dim, config.conv_kernel_size)),
        dt_bias=weight((config.num_value_heads,), 0.1),
        A_log=rng.uniform(-2.0, -1.0, config.num_value_heads).astype(np.float32),
        gdn_norm=weight((config.value_head_dim,), 0.1) + 1.0,
        out=weight((config.hidden_size, config.value_dim)),
        router=weight((config.num_experts, config.hidden_size)),
        shared_gate=weight((config.intermediate_size, config.hidden_size)),
        shared_up=weight((config.intermediate_size, config.hidden_size)),
        shared_down=weight((config.hidden_size, config.intermediate_size)),
        shared_expert_gate=weight((1, config.hidden_size)),
    )
    experts = []
    scale_bytes = np.array([0x30, 0x38, 0x3C, 0x40], dtype=np.uint8)
    for _ in range(config.num_experts):
        experts.append(
            NVFP4Expert(
                w13_packed=rng.integers(0, 256, (2 * config.intermediate_size, config.hidden_size // 2), dtype=np.uint8),
                w13_scales=rng.choice(scale_bytes, (2 * config.intermediate_size, config.hidden_size // 16)),
                w13_gate_global_scale=0.125,
                w2_packed=rng.integers(0, 256, (config.hidden_size, config.intermediate_size // 2), dtype=np.uint8),
                w2_scales=rng.choice(scale_bytes, (config.hidden_size, config.intermediate_size // 16)),
                w2_global_scale=0.25,
            )
        )
    return Layer0Reference(config, tensors, TinyExperts(experts))


def make_state(layer, rng, position=7):
    config = layer.config
    return RequestState(
        conv_history=rng.standard_normal((config.conv_dim, config.conv_kernel_size - 1), dtype=np.float32) * 0.1,
        recurrent=rng.standard_normal((config.num_value_heads, config.value_head_dim, config.key_head_dim), dtype=np.float32) * 0.05,
        position=position,
        pending_block=rng.standard_normal(config.hidden_size, dtype=np.float32) * 0.05,
        pending_injection=rng.standard_normal(config.hc_count, dtype=np.float32) * 0.1,
    )


class ArrayTable:
    def __init__(self, rows):
        self.table = rows

    def rows(self, ids):
        return self.table[ids]


# Odd 63-bit multipliers like the checkpoint's, so the int64 products wrap.
TINY_MULTIPLIERS = np.array([0x5851F42D4C957F2D, 0x14057B7EF767814F, 0x2545F4914F6CDD1D], dtype=np.int64)
TINY_SIZES = np.array([11, 13, 17, 19], dtype=np.int64)
TINY_OFFSETS = np.array([0, 11, 24, 41], dtype=np.int64)
TINY_EOS = 7
GOLDEN_NGRAM_IDS = np.array([[1, 12, 36, 59], [6, 14, 33, 56], [0, 22, 35, 57], [5, 14, 26, 46]])


def make_tiny_ple(seed=20261102):
    rng = np.random.default_rng(seed)
    config = PLEConfig(
        hidden_size=16,
        hc_count=4,
        embed_dim=8,
        ngram_size=3,
        heads_per_ngram=2,
        conv_kernel_size=4,
        eos_token_id=TINY_EOS,
        rms_norm_eps=1e-6,
    )

    def weight(shape, scale=0.08):
        return rng.standard_normal(shape, dtype=np.float32) * scale

    tensors = {
        "key": weight((config.width, config.embed_dim), 0.3),
        "value": weight((config.hidden_size, config.embed_dim), 0.3),
        "norm_key": weight((config.width,), 0.1),
        "norm_query": weight((config.width,), 0.1),
        "norm_conv": weight((config.width,), 0.1),
        "conv": weight((config.width, config.conv_kernel_size), 0.3),
    }
    # FP8 bytes avoiding NaN encodings (0x7F/0xFF).
    table = rng.integers(0, 0x7E, (int(TINY_SIZES.sum()), config.head_dim), dtype=np.uint8)
    return PLEReference(config, tensors, TINY_MULTIPLIERS, TINY_SIZES, TINY_OFFSETS, 0.5, ArrayTable(table))


def walk_ngram_ids(ple, tokens, context):
    """Independent port of the CUDA path, ops/ple.py:24-113, for one request."""
    c = ple.config
    ids = np.empty((len(tokens), c.heads), dtype=np.int64)
    with np.errstate(over="ignore"):
        for position, token in enumerate(tokens):
            mixed = np.full(c.heads, np.int64(token) * ple.multipliers[0], dtype=np.int64)
            order = np.arange(c.heads) // c.heads_per_ngram + 2
            crossed = False
            for shift in range(1, c.context_len + 1):
                if position >= shift:
                    candidate = np.int64(tokens[position - shift])
                else:
                    candidate = np.int64(context[c.context_len - shift + position])
                if crossed:
                    candidate = np.int64(c.eos_token_id)
                crossed = crossed or candidate == c.eos_token_id
                mixed = np.where(order > shift, mixed ^ (candidate * ple.multipliers[shift]), mixed)
            ids[position] = np.remainder(mixed, ple.sizes) + ple.offsets
    return ids


def make_range_state(layers, rng, ple):
    states = [make_state(decoder.layer, rng) for decoder in layers]
    for state in states[1:]:
        state.pending_block = state.pending_injection = None
    return RangeRequestState(
        layers=states,
        ngram_context=rng.integers(0, 12, 2).astype(np.int64),
        ple_history=rng.standard_normal((ple.config.width, ple.config.state_len), dtype=np.float32) * 0.1,
    )


class ReferenceRangeTests(unittest.TestCase):
    def setUp(self):
        self.ple = make_tiny_ple()
        self.layers = [
            DecoderLayer(0, make_tiny_layer(1)),
            DecoderLayer(1, make_tiny_layer(2), self.ple),
            DecoderLayer(2, make_tiny_layer(3)),
        ]

    def test_ngram_ids_match_the_cuda_walk_including_eos_boundaries(self):
        rng = np.random.default_rng(5)
        for _ in range(200):
            tokens = rng.integers(0, 12, rng.integers(1, 6)).astype(np.int64)
            context = rng.integers(0, 12, 2).astype(np.int64)
            np.testing.assert_array_equal(
                self.ple.ngram_ids(tokens, context), walk_ngram_ids(self.ple, tokens, context)
            )

    def test_ngram_ids_golden_case(self):
        # Shared with runtime/src/executor/ple.rs; EOS (7) blocks older positions.
        ids = self.ple.ngram_ids(np.array([3, 7, 5, 9]), np.array([1, 2]))
        np.testing.assert_array_equal(ids, GOLDEN_NGRAM_IDS)

    def test_single_layer_range_matches_layer0_step(self):
        rng = np.random.default_rng(21)
        state = make_state(self.layers[0].layer, rng)
        tokens = rng.standard_normal((3, 4, 16), dtype=np.float32) * 0.3
        expected = run_decode_step(self.layers[0].layer, [tokens], [state])[0]
        actual = run_decode_step_range(
            self.layers[:1], [tokens], [np.array([1, 2, 3])],
            [RangeRequestState([state], np.array([0, 0]))],
        )[0][0]
        for name in vars(expected):
            np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))

    def test_speculative_tokens_match_sequential_decode_with_commit(self):
        rng = np.random.default_rng(22)
        initial = make_range_state(self.layers, rng, self.ple)
        streams = rng.standard_normal((5, 4, 16), dtype=np.float32) * 0.3
        tokens = np.array([3, 7, 5, 9, 4], dtype=np.int64)
        together = run_decode_step_range(self.layers, [streams], [tokens], [initial])
        state = initial
        for position in range(5):
            single = run_decode_step_range(
                self.layers, [streams[position : position + 1]], [tokens[position : position + 1]], [state]
            )
            for layer in range(3):
                for name, value in vars(single[layer][0]).items():
                    if value is not None:
                        np.testing.assert_array_equal(getattr(together[layer][0], name)[position], value[0], name)
            state = commit_range_state(self.layers, [output[0] for output in single], tokens[position:], state, 0)
            state.layers[0].pending_block = initial.layers[0].pending_block
            state.layers[0].pending_injection = initial.layers[0].pending_injection

    def test_rollback_matches_prefix_only_run(self):
        rng = np.random.default_rng(23)
        initial = make_range_state(self.layers, rng, self.ple)
        streams = rng.standard_normal((5, 4, 16), dtype=np.float32) * 0.3
        tokens = np.array([2, 4, 6, 8, 10], dtype=np.int64)
        full = run_decode_step_range(self.layers, [streams], [tokens], [initial])
        for accepted in range(5):
            prefix = run_decode_step_range(
                self.layers, [streams[: accepted + 1]], [tokens[: accepted + 1]], [initial]
            )
            committed = commit_range_state(self.layers, [layer[0] for layer in full], tokens, initial, accepted)
            expected = commit_range_state(self.layers, [layer[0] for layer in prefix], tokens, initial, accepted)
            np.testing.assert_array_equal(committed.ple_history, expected.ple_history)
            np.testing.assert_array_equal(
                committed.ngram_context, np.concatenate([initial.ngram_context, tokens[: accepted + 1]])[-2:]
            )
            for actual, wanted in zip(committed.layers, expected.layers):
                np.testing.assert_array_equal(actual.conv_history, wanted.conv_history)
                np.testing.assert_array_equal(actual.recurrent, wanted.recurrent)
                self.assertEqual(actual.position, wanted.position)

    def test_ple_changes_only_the_ple_layer_inputs(self):
        rng = np.random.default_rng(24)
        initial = make_range_state(self.layers, rng, self.ple)
        streams = rng.standard_normal((2, 4, 16), dtype=np.float32) * 0.3
        with_ple = run_decode_step_range(self.layers, [streams], [np.array([1, 2])], [initial])
        plain = [DecoderLayer(decoder.index, decoder.layer) for decoder in self.layers]
        without = run_decode_step_range(plain, [streams], [np.array([1, 2])], [initial])
        np.testing.assert_array_equal(with_ple[0][0].streams, without[0][0].streams)
        self.assertFalse(np.array_equal(with_ple[1][0].streams, without[1][0].streams))
        self.assertEqual(with_ple[1][0].ple_conv_states.shape, (2, 64, 9))


class ReferenceRangeQSATests(unittest.TestCase):
    """GDN layers 0-2 (PLE on 1) feeding a tiny QSA layer 3, as `--layers 0-3` runs them."""

    def setUp(self):
        from reference_qsa import QSACache, QSALayerReference
        from test_reference_qsa import tiny_attention

        self.ple = make_tiny_ple()
        moe = make_tiny_layer(4)
        qsa = QSALayerReference(moe.config, tiny_attention(), moe.tensors, moe.experts)
        self.layers = [
            DecoderLayer(0, make_tiny_layer(1)),
            DecoderLayer(1, make_tiny_layer(2), self.ple),
            DecoderLayer(2, make_tiny_layer(3)),
            DecoderLayer(3, qsa),
        ]
        rng = np.random.default_rng(25)
        self.initial = make_range_state(self.layers[:3], rng, self.ple)
        # 12 committed positions (3 compressed blocks), so a 5-token step exceeds the 2-block budget.
        cache = QSACache(qsa.qsa.config)
        for position in range(12):
            qsa.qsa.token(rng.standard_normal(16, dtype=np.float32), position, cache)
        for state in self.initial.layers:
            state.position = 11
        self.initial.layers.append(RequestState(None, None, 11, qsa_cache=cache))
        self.streams = rng.standard_normal((5, 4, 16), dtype=np.float32) * 0.3
        self.tokens = np.array([3, 7, 5, 9, 4], dtype=np.int64)

    def test_qsa_layer_outputs(self):
        output = run_decode_step_range(self.layers, [self.streams], [self.tokens], [self.initial])[3][0]
        np.testing.assert_array_equal(output.positions, np.arange(12, 17))
        self.assertIsNone(output.conv_states)
        self.assertEqual(output.attn_gated.shape, (5, 32))
        self.assertEqual(output.attn_output.shape, (5, 16))
        self.assertEqual(output.selected.shape, (5, 12))
        # Position 16 sees 4 blocks but keeps the top 2 plus its own open group.
        self.assertEqual(output.selected[-1, -1], 2 * 4 + 1)
        self.assertEqual(len(self.initial.layers[3].qsa_cache.key), 12, "the input cache must not be written")

    def test_speculative_tokens_match_sequential_decode_with_commit(self):
        together = run_decode_step_range(self.layers, [self.streams], [self.tokens], [self.initial])
        state = self.initial
        for position in range(5):
            single = run_decode_step_range(
                self.layers, [self.streams[position : position + 1]], [self.tokens[position : position + 1]], [state]
            )
            for layer in range(4):
                for name, value in vars(single[layer][0]).items():
                    if isinstance(value, np.ndarray):
                        np.testing.assert_array_equal(getattr(together[layer][0], name)[position], value[0], name)
            state = commit_range_state(self.layers, [output[0] for output in single], self.tokens[position:], state, 0)
            state.layers[0].pending_block = self.initial.layers[0].pending_block
            state.layers[0].pending_injection = self.initial.layers[0].pending_injection

    def test_rollback_then_next_token_matches_prefix_only_run(self):
        full = run_decode_step_range(self.layers, [self.streams], [self.tokens], [self.initial])
        following = self.streams[:1] * 0.5
        for accepted in range(4):
            prefix = run_decode_step_range(
                self.layers, [self.streams[: accepted + 1]], [self.tokens[: accepted + 1]], [self.initial]
            )
            after = []
            for outputs in (full, prefix):
                state = commit_range_state(self.layers, [layer[0] for layer in outputs], self.tokens, self.initial, accepted)
                next_step = run_decode_step_range(self.layers, [following], [self.tokens[:1]], [state])
                after.append(next_step[3][0])
            for name in ("streams", "attn_gated", "selected", "positions"):
                np.testing.assert_array_equal(getattr(after[0], name), getattr(after[1], name), name)


class ReferenceLayer0Tests(unittest.TestCase):
    def assert_array_equal(self, actual, expected):
        np.testing.assert_array_equal(actual, expected)

    def assert_output_equal(self, actual, expected):
        for name in vars(actual):
            self.assert_array_equal(getattr(actual, name), getattr(expected, name))

    def test_router_rounds_to_bf16_and_breaks_ties_toward_lower_expert_ids(self):
        layer = make_tiny_layer()
        layer.tensors["router"].fill(0.0)
        layer.tensors["router"][:, 0] = -10.0
        layer.tensors["router"][0, 0] = 1.0
        layer.tensors["router"][1, 0] = 1.002
        x = np.zeros(layer.config.hidden_size, dtype=np.float32)
        x[0] = 1.0
        _, indices, _, logits = layer._moe(x)
        self.assert_array_equal(indices, [0, 1])
        self.assertEqual(logits[0], 1.0)
        self.assertEqual(logits[1], 1.0)

    def test_router_teacher_force_uses_an_allowed_captured_tie_set(self):
        layer = make_tiny_layer()
        layer.tensors["router"].fill(0.0)
        rng = np.random.default_rng(10)
        state = make_state(layer, rng)
        tokens = rng.standard_normal(
            (1, layer.config.hc_count, layer.config.hidden_size), dtype=np.float32
        )
        natural = run_decode_step(layer, [tokens], [state])[0]
        forced_ids = np.array([[2, 1]], dtype=np.int32)
        forced = run_decode_step(
            layer, [tokens], [state], [forced_ids], [np.zeros((1, 6), dtype=np.float32)]
        )[0]
        self.assert_array_equal(natural.router_indices[0], [0, 1])
        self.assert_array_equal(forced.router_indices, forced_ids)
        self.assertFalse(np.array_equal(natural.pending_block, forced.pending_block))
        rejected = run_decode_step(
            layer,
            [tokens],
            [state],
            [forced_ids],
            [np.array([[3.0, 3.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)],
        )[0]
        self.assert_array_equal(rejected.router_indices, natural.router_indices)

    def test_speculative_tokens_match_sequential_decode(self):
        layer = make_tiny_layer()
        rng = np.random.default_rng(11)
        initial = make_state(layer, rng)
        tokens = rng.standard_normal((5, layer.config.hc_count, layer.config.hidden_size), dtype=np.float32) * 0.3
        together = run_decode_step(layer, [tokens], [initial])[0]
        state = initial
        separate = []
        for token in tokens:
            output = run_decode_step(layer, [token[None]], [state])[0]
            separate.append(output)
            final = output.final_state()
            state = RequestState(
                final.conv_history,
                final.recurrent,
                final.position,
                initial.pending_block,
                initial.pending_injection,
            )
        for name in vars(together):
            self.assert_array_equal(getattr(together, name), np.concatenate([getattr(item, name) for item in separate]))

    def test_rollback_matches_prefix_only_run(self):
        layer = make_tiny_layer()
        rng = np.random.default_rng(12)
        initial = make_state(layer, rng)
        tokens = rng.standard_normal((5, layer.config.hc_count, layer.config.hidden_size), dtype=np.float32) * 0.3
        full = run_decode_step(layer, [tokens], [initial])[0]
        for accepted in range(5):
            with self.subTest(accepted=accepted):
                prefix = run_decode_step(layer, [tokens[: accepted + 1]], [initial])[0]
                for name in ("streams", "pending_block", "pending_injection", "router_indices", "router_weights"):
                    self.assert_array_equal(getattr(full, name)[: accepted + 1], getattr(prefix, name))
                self.assert_array_equal(full.conv_states[accepted], prefix.conv_states[-1])
                self.assert_array_equal(full.recurrent_states[accepted], prefix.recurrent_states[-1])
                rollback = full.rollback_state(accepted)
                final = prefix.final_state()
                for name in vars(rollback):
                    self.assert_array_equal(getattr(rollback, name), getattr(final, name))

    def test_prefill_chunks_thread_state_like_sequential_decode(self):
        layer = make_tiny_layer()
        rng = np.random.default_rng(14)
        initial = make_state(layer, rng)
        tokens = rng.standard_normal((9, layer.config.hc_count, layer.config.hidden_size), dtype=np.float32) * 0.3
        chunks = run_prefill_chunks(layer, [tokens[:4], tokens[4:]], initial)
        self.assertEqual([len(chunk.positions) for chunk in chunks], [4, 5])
        self.assertEqual(int(chunks[1].positions[0]), int(chunks[0].positions[-1]) + 1)
        state, separate = initial, []
        for token in tokens:
            output = run_decode_step(layer, [token[None]], [state])[0]
            separate.append(output)
            final = output.final_state()
            state = RequestState(final.conv_history, final.recurrent, final.position,
                                 initial.pending_block, initial.pending_injection)
        joined = [chunks[0]] + [chunks[1]]
        for name in vars(separate[0]):
            self.assert_array_equal(
                np.concatenate([getattr(chunk, name) for chunk in joined]),
                np.concatenate([getattr(item, name) for item in separate]),
            )

    def test_batch_independence(self):
        layer = make_tiny_layer()
        rng = np.random.default_rng(13)
        states = [make_state(layer, rng, position=i + 2) for i in range(3)]
        inputs = [
            rng.standard_normal((length, layer.config.hc_count, layer.config.hidden_size), dtype=np.float32) * 0.3
            for length in (1, 3, 5)
        ]
        batch = run_decode_step(layer, inputs, states)
        for index in range(3):
            single = run_decode_step(layer, [inputs[index]], [states[index]])[0]
            self.assert_output_equal(batch[index], single)

    def test_nvfp4_hand_computed_example(self):
        packed = np.array([[0x6B] + [0x21] * 15], dtype=np.uint8)
        scales = np.array([[0x3C, 0x40]], dtype=np.uint8)
        actual = dequantize_nvfp4(packed, scales, 0.25)
        expected = np.full((1, 32), 0.25, dtype=np.float32)
        expected[0, 0] = -0.5625
        expected[0, 1] = 1.5
        expected[0, 2:16:2] = 0.1875
        expected[0, 3:16:2] = 0.375
        expected[0, 16::2] = 0.25
        expected[0, 17::2] = 0.5
        self.assert_array_equal(actual, expected)

    def test_moe_applies_independent_gate_and_up_global_scales(self):
        # Unequal gate/up global scales spanning the mtp.ref.qep ratio range
        # (0.3665 and 3.5657) must scale gate rows by w13_gate_global_scale and
        # up rows by w13_up_global_scale (not w13_gate_global_scale for both).
        for ratio in (0.3665, 3.5657):
            layer_eq = make_tiny_layer(seed=20261127)
            layer_uneq = make_tiny_layer(seed=20261127)
            # Zero shared expert so routed MoE output scales purely linearly in up_scale.
            for layer in (layer_eq, layer_uneq):
                for name in ("shared_gate", "shared_up", "shared_down"):
                    layer.tensors[name] = np.zeros_like(layer.tensors[name])
            for index, exp in enumerate(layer_uneq.experts.experts):
                layer_uneq.experts.experts[index] = NVFP4Expert(
                    w13_packed=exp.w13_packed,
                    w13_scales=exp.w13_scales,
                    w13_gate_global_scale=exp.w13_gate_global_scale,
                    w2_packed=exp.w2_packed,
                    w2_scales=exp.w2_scales,
                    w2_global_scale=exp.w2_global_scale,
                    w13_up_global_scale=exp.w13_gate_global_scale / ratio,
                )
            x = np.linspace(-0.5, 0.5, layer_eq.config.hidden_size, dtype=np.float32)
            out_eq, ids_eq, _, _ = layer_eq._moe(x)
            out_uneq, ids_uneq, _, _ = layer_uneq._moe(x)
            self.assert_array_equal(ids_eq, ids_uneq)
            # Since silu(gate) * (up / ratio) = (silu(gate) * up) / ratio, the
            # routed output must scale by exactly 1 / ratio.
            np.testing.assert_allclose(out_uneq, out_eq / np.float32(ratio), rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
