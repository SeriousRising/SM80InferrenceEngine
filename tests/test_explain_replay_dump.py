"""explain_replay_dump.py: worst-dump summaries and router verdicts on synthetic dumps."""

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import explain_replay_dump as explain  # noqa: E402
from reference_layer0 import bf16_ulp  # noqa: E402


def bf16_row(overrides=None):
    row = [-8.0] * 512
    for expert in range(10):
        row[expert] = -4.0
    row[10] = -4.0
    for expert, value in (overrides or {}).items():
        row[expert] = value
    return row


def router_record(native_logits, native_indices):
    return {
        "chunk": 8, "step": "decode_000002", "mode": "isolated", "layer": 36,
        "token": 4, "position": 41, "kind": "tie" if native_indices == list(range(1, 11)) else "mismatch",
        "captured_logits": bf16_row(), "native_logits": native_logits,
        "captured_indices": list(range(10)), "captured_weights": [0.1] * 10,
        "native_indices": native_indices, "native_weights": [0.1] * 10,
        "captured_cutoff": None, "native_cutoff": None,
        "native_moe_input": None, "captured_moe_input": None,
    }


def dump_document(records, entries=()):
    return {"format": explain.DUMP_FORMAT, "top": 16, "entries": list(entries), "router": records}


class RouterVerdictTest(unittest.TestCase):
    def test_one_step_at_the_cutoff_is_rounding(self):
        ulp = float(bf16_ulp(-4.0))
        # -4.0 - ulp is one representable step down; one step up is only
        # ulp/2 away, in the finer binade below 4.0.
        native = bf16_row({0: -4.0 - ulp, 10: -4.0 + ulp / 2})
        report = explain.analyze(dump_document([router_record(native, list(range(1, 11)))]))
        record = report["router"][0]
        self.assertEqual(record["only_native"], [10])
        self.assertEqual(record["only_captured"], [0])
        self.assertEqual(record["captured_cutoff"]["gap_bf16_steps"], 0.0)
        # Each side moved exactly one representable BF16 step (the +ulp side
        # crosses a binade boundary, which representable steps count as 1).
        self.assertAlmostEqual(record["logit_error_repr_steps"]["max"], 1.0)
        self.assertTrue(record["verdict"].startswith("cutoff-scale"))
        self.assertIn("not separated", record["upstream"])

    def test_row_wide_error_is_not_rounding(self):
        ulp = float(bf16_ulp(-8.0))
        native = bf16_row({100: -8.0 + 40 * ulp})
        report = explain.analyze(dump_document([router_record(native, list(range(10)))]))
        record = report["router"][0]
        self.assertGreater(record["logit_error_repr_steps"]["max"], explain.ROW_WIDE_STEPS)
        self.assertTrue(record["verdict"].startswith("row-wide"))

    def test_missing_native_logits_is_unknown(self):
        report = explain.analyze(dump_document([router_record(None, list(range(10)))]))
        self.assertTrue(report["router"][0]["verdict"].startswith("unknown"))


class OutputSummaryTest(unittest.TestCase):
    def test_worst_and_failing_counts(self):
        entries = [
            {"chunk": 0, "step": "prefill_000000", "mode": "isolated", "layer": 5,
             "output": "pending_block", "token": 2, "position": 2, "index": 7,
             "native": 0.5, "captured": 0.25, "reference": None, "abs_error": 0.25,
             "limit": 0.01, "bf16_steps": 32.0, "failing": True},
            {"chunk": 0, "step": "prefill_000000", "mode": "isolated", "layer": 5,
             "output": "pending_block", "token": 1, "position": 1, "index": 3,
             "native": 0.5, "captured": 0.49, "reference": None, "abs_error": 0.01,
             "limit": 0.01, "bf16_steps": 1.0, "failing": False},
        ]
        report = explain.analyze(dump_document([], entries))
        (output,) = report["outputs"]
        self.assertEqual((output["kept"], output["failing"]), (2, 1))
        self.assertEqual(output["worst"]["index"], 7)
        (outlier,) = report["moe_outliers"]
        self.assertFalse(outlier["router_record"])
        self.assertEqual(explain.analyze(dump_document([], entries), layer=6)["outputs"], [])

    def test_load_dump_rejects_other_formats_and_reads_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "worst.json"
            path.write_text(json.dumps({"format": "nope"}))
            with self.assertRaises(ValueError):
                explain.load_dump(Path(directory))
            path.write_text(json.dumps(dump_document([])))
            self.assertEqual(explain.load_dump(Path(directory))["router"], [])
            self.assertEqual(explain.main([directory]), 0)


def write_safetensors(path, tensors):
    header, payload, offset = {}, b"", 0
    for name, array in tensors.items():
        data = np.ascontiguousarray(array, dtype=np.float32).tobytes()
        header[name] = {"dtype": "F32", "shape": list(array.shape), "data_offsets": [offset, offset + len(data)]}
        payload += data
        offset += len(data)
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


def make_tiny_checkpoint(root: Path):
    """One linear-attention layer (hidden 16, 16 experts) plus a full-attention
    PLE layer the reference cannot build; only the router weight is nonzero."""
    text = {
        "hidden_size": 16, "hc_count": 4, "hc_lowrank": 3,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_key_head_dim": 3, "linear_value_head_dim": 2,
        "linear_conv_kernel_dim": 4, "num_experts": 16, "num_experts_per_tok": 10,
        "moe_intermediate_size": 16, "rms_norm_eps": 1e-6,
        "output_gate_type": "sigmoid", "ple_layer_ids": [2],
        "layer_types": ["linear_attention", "full_attention"],
        "eos_token_id": 0,
    }
    (root / "config.json").write_text(json.dumps({"text_config": text}))
    prefix = "model.language_model.layers.0."
    zeros = lambda *shape: np.zeros(shape, np.float32)  # noqa: E731
    tensors = {}
    for role in ("attn", "mlp"):
        hc = f"{prefix}{role}_hyper_connection."
        tensors[hc + "hc_norm.weight"] = zeros(4, 16)
        tensors[hc + "input_mix_weight_down.weight"] = zeros(3, 64)
        tensors[hc + "block_inject_weight.weight"] = zeros(4, 64)
        tensors[hc + "input_mix_weight_up.weight"] = zeros(64, 3)
    gdn = prefix + "linear_attn."
    tensors.update({
        gdn + "in_proj_qkv.weight": zeros(20, 16), gdn + "in_proj_z.weight": zeros(8, 16),
        gdn + "in_proj_b.weight": zeros(4, 16), gdn + "in_proj_a.weight": zeros(4, 16),
        gdn + "conv1d.weight": zeros(20, 4), gdn + "dt_bias": zeros(4),
        gdn + "A_log": zeros(4), gdn + "norm.weight": zeros(2),
        gdn + "out_proj.weight": zeros(16, 8),
    })
    router = np.zeros((16, 16), np.float32)
    router[:, 0] = (np.arange(16, dtype=np.float32) - 8) * 0.25
    mlp = prefix + "mlp."
    tensors.update({
        mlp + "gate.weight": router,
        mlp + "shared_expert.gate_proj.weight": zeros(16, 16),
        mlp + "shared_expert.up_proj.weight": zeros(16, 16),
        mlp + "shared_expert.down_proj.weight": zeros(16, 16),
        mlp + "shared_expert_gate.weight": zeros(1, 16),
    })
    write_safetensors(root / "dense.safetensors", tensors)
    write_safetensors(root / "layer-00000-experts-0000-0127.safetensors", {})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "dense.safetensors" for name in tensors}}))
    return router


def tiny_record(layer, native_logits, captured_logits):
    moe_input = [0.0] * 16
    moe_input[0] = 1.0
    return {
        "chunk": 0, "step": "prefill_000000", "mode": "isolated", "layer": layer,
        "token": 0, "position": 0, "kind": "mismatch",
        "captured_logits": captured_logits, "native_logits": native_logits,
        "captured_indices": list(range(10)), "captured_weights": [0.1] * 10,
        "native_indices": list(range(1, 11)), "native_weights": [0.1] * 10,
        "captured_cutoff": None, "native_cutoff": None,
        "native_moe_input": moe_input, "captured_moe_input": None,
    }


class CheckpointRecomputeTest(unittest.TestCase):
    def test_gemm_vs_upstream_and_unavailable_layer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            router = make_tiny_checkpoint(root)
            logits = router[:, 0].tolist()  # moe_input is e_0, so this is the GEMM row
            faithful = tiny_record(0, logits, [value + 2.0 for value in logits])
            bad_gemm = tiny_record(0, list(reversed(logits)), logits)
            unavailable = tiny_record(1, logits, logits)
            report = explain.analyze(
                dump_document([faithful, bad_gemm, unavailable]), checkpoint=root)
            by_upstream = [record["upstream"] for record in report["router"]]
            self.assertTrue(by_upstream[0].startswith("upstream of the router GEMM"), by_upstream)
            self.assertTrue(by_upstream[1].startswith("router GEMM"), by_upstream)
            self.assertTrue(
                by_upstream[2].startswith("not separated: reference unavailable"), by_upstream)
            recompute = report["router"][0]["gemm_recompute_repr_steps"]
            self.assertEqual(recompute["vs_native_max"], 0.0)
            self.assertGreater(recompute["vs_captured_max"], explain.ROW_WIDE_STEPS)

    def test_expert_contributions_uses_separate_gate_and_up_global_scales(self):
        from types import SimpleNamespace
        from reference_layer0 import _linear, _silu, dequantize_nvfp4

        # Construct a tiny expert with all-1.0 NVFP4 nibbles (code 2 -> 1.0) and FP8 scale 1.0 (0x38).
        # NVFP4 group size is 16, so both hidden_size and intermediate_size are 16 (8 packed bytes/row).
        packed_13 = np.full((32, 8), 0x22, dtype=np.uint8)  # 32 rows (16 gate + 16 up), K=16
        scales_13 = np.full((32, 1), 0x38, dtype=np.uint8)  # E4M3 1.0
        packed_2 = np.full((16, 8), 0x22, dtype=np.uint8)   # 16 rows, inter=16
        scales_2 = np.full((16, 1), 0x38, dtype=np.uint8)   # E4M3 1.0
        x = np.linspace(0.25, 1.0, 16, dtype=np.float32)

        gate_scale = np.float32(0.5)
        up_scale = np.float32(2.0)
        dual_expert = SimpleNamespace(
            w13_packed=packed_13,
            w13_scales=scales_13,
            w13_gate_global_scale=gate_scale,
            w13_up_global_scale=up_scale,
            w2_packed=packed_2,
            w2_scales=scales_2,
            w2_global_scale=np.float32(1.0),
        )
        legacy_expert = SimpleNamespace(
            w13_packed=packed_13,
            w13_scales=scales_13,
            w13_gate_global_scale=gate_scale,
            w13_up_global_scale=None,
            w2_packed=packed_2,
            w2_scales=scales_2,
            w2_global_scale=np.float32(1.0),
        )
        ref_dual = SimpleNamespace(experts={3: dual_expert})
        ref_legacy = SimpleNamespace(experts={3: legacy_expert})

        got_dual = explain._expert_contributions(ref_dual, x, [3], [0.75])[3]
        got_legacy = explain._expert_contributions(ref_legacy, x, [3], [0.75])[3]

        w_gate = dequantize_nvfp4(packed_13[:16], scales_13[:16], gate_scale)
        w_up = dequantize_nvfp4(packed_13[16:], scales_13[16:], up_scale)
        w_up_legacy = dequantize_nvfp4(packed_13[16:], scales_13[16:], gate_scale)
        w2 = dequantize_nvfp4(packed_2, scales_2, np.float32(1.0))
        expected_dual = 0.75 * _linear(_silu(_linear(x, w_gate)) * _linear(x, w_up), w2)
        expected_legacy = 0.75 * _linear(_silu(_linear(x, w_gate)) * _linear(x, w_up_legacy), w2)

        np.testing.assert_allclose(got_dual, expected_dual, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(got_legacy, expected_legacy, rtol=1e-6, atol=1e-6)
        # With up_scale = 4 * gate_scale, dual contribution must be 4x legacy contribution.
        np.testing.assert_allclose(got_dual, 4.0 * got_legacy, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
