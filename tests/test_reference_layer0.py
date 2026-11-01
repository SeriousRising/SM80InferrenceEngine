import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from reference_layer0 import (
    Layer0Config,
    Layer0Reference,
    NVFP4Expert,
    RequestState,
    dequantize_nvfp4,
    run_decode_step,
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


class ReferenceLayer0Tests(unittest.TestCase):
    def assert_array_equal(self, actual, expected):
        np.testing.assert_array_equal(actual, expected)

    def assert_output_equal(self, actual, expected):
        for name in vars(actual):
            self.assert_array_equal(getattr(actual, name), getattr(expected, name))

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


if __name__ == "__main__":
    unittest.main()
