import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_layer0
from reference_layer0 import RequestOutput, RequestState, run_decode_step
from test_reference_layer0 import make_state, make_tiny_layer


def _layer_arrays(layer, state, tokens, output, rng):
    token_count = tokens.shape[0]
    positions = np.arange(
        state.position + 1, state.position + token_count + 1, dtype=np.int64
    )
    return {
        "input_streams": tokens,
        "input_positions": np.repeat(positions[None], 3, axis=0),
        "input_pending_block": np.repeat(
            state.pending_block[None], token_count, axis=0
        ),
        "input_pending_injection": np.repeat(
            state.pending_injection[None], token_count, axis=0
        ),
        "output_streams": output.streams,
        "output_pending_block": output.pending_block,
        "output_pending_injection": output.pending_injection,
        "router_logits": rng.standard_normal(
            (token_count, layer.config.num_experts)
        ).astype(np.float32),
        "router_indices": output.router_indices,
        "router_weights": output.router_weights,
        "query_start_loc": np.array([0, token_count], dtype=np.int32),
    }


def _write_sidecar(directory, stem, kind, batch):
    sidecar = {
        "format": "sm80-layer0-capture/v1",
        "step": {"kind": kind, "index": 0},
        "batch": batch,
        "arrays": {},
    }
    (directory / f"{stem}.json").write_text(json.dumps(sidecar))


def write_fake_capture(directory, layer):
    rng = np.random.default_rng(91)
    state = make_state(layer, rng)
    tokens = (
        rng.standard_normal((2, layer.config.hc_count, layer.config.hidden_size))
        * 0.3
    ).astype(np.float32)
    output = run_decode_step(layer, [tokens], [state])[0]
    token_count = tokens.shape[0]
    initial_slot = token_count - 1
    arrays = _layer_arrays(layer, state, tokens, output, rng)
    conv_shape = (1, token_count, layer.config.conv_dim, 7)
    recurrent_shape = (1, token_count, *state.recurrent.shape)
    before_conv = rng.standard_normal(conv_shape, dtype=np.float32) * 0.2
    before_conv[0, 0, :, initial_slot : initial_slot + 3] = state.conv_history
    after_conv = rng.standard_normal(conv_shape, dtype=np.float32) * 0.2
    for token in range(token_count):
        after_conv[0, 0, :, token : token + 3] = output.conv_states[token]
    before_recurrent = rng.standard_normal(recurrent_shape, dtype=np.float32) * 0.2
    before_recurrent[0, initial_slot] = state.recurrent
    arrays.update(
        spec_query_start_loc=np.array([0, token_count], dtype=np.int32),
        spec_state_indices=np.arange(token_count, dtype=np.int32)[None],
        accepted_counts=np.array([token_count], dtype=np.int32),
        spec_gdn_conv_before=before_conv,
        spec_gdn_recurrent_before=before_recurrent,
        spec_gdn_conv_after=after_conv,
        spec_gdn_recurrent_after=output.recurrent_states[None].astype(np.float32),
    )
    np.savez(directory / "decode_000000.npz", **arrays)
    _write_sidecar(
        directory, "decode_000000", "decode", {"num_spec_decodes": 1}
    )
    return arrays


def write_fake_non_spec_capture(directory, layer):
    rng = np.random.default_rng(92)
    state = make_state(layer, rng)
    tokens = (
        rng.standard_normal((7, layer.config.hc_count, layer.config.hidden_size))
        * 0.3
    ).astype(np.float32)
    token_outputs = []
    current = state
    for token in tokens:
        token_output = run_decode_step(layer, [token[None]], [current])[0]
        token_outputs.append(token_output)
        final = token_output.final_state()
        current = RequestState(
            final.conv_history,
            final.recurrent,
            final.position,
            state.pending_block,
            state.pending_injection,
        )
    output = RequestOutput(
        **{
            name: np.concatenate(
                [getattr(token_output, name) for token_output in token_outputs]
            )
            for name in vars(token_outputs[0])
        }
    )
    token_count = tokens.shape[0]
    arrays = _layer_arrays(layer, state, tokens, output, rng)
    before_conv = rng.standard_normal(
        (1, layer.config.conv_dim, 7), dtype=np.float32
    )
    before_conv[0, :, :3] = state.conv_history
    after_conv = rng.standard_normal(
        (1, layer.config.conv_dim, 7), dtype=np.float32
    )
    after_conv[0, :, :3] = output.conv_states[-1]
    arrays.update(
        non_spec_query_start_loc=np.array([0, token_count], dtype=np.int32),
        non_spec_state_indices=np.array([1], dtype=np.int32),
        has_initial_state=np.array([True]),
        prefill_has_initial_state=np.array([True]),
        non_spec_gdn_conv_before=before_conv,
        non_spec_gdn_recurrent_before=state.recurrent[None].astype(np.float32),
        non_spec_gdn_conv_after=after_conv,
        non_spec_gdn_recurrent_after=output.recurrent_states[-1][None].astype(
            np.float32
        ),
    )
    np.savez(directory / "prefill_000000.npz", **arrays)
    _write_sidecar(directory, "prefill_000000", "prefill", {"num_prefills": 1})
    return arrays


class CompareLayer0Tests(unittest.TestCase):
    def run_cli(self, directory, layer):
        stdout = io.StringIO()
        with mock.patch.object(
            compare_layer0.Layer0Reference, "from_checkpoint", return_value=layer
        ), contextlib.redirect_stdout(stdout):
            status = compare_layer0.main([str(directory), "--checkpoint", "unused"])
        return status, stdout.getvalue()

    def test_identical_capture_passes(self):
        layer = make_tiny_layer()
        with tempfile.TemporaryDirectory() as temporary:
            write_fake_capture(Path(temporary), layer)
            status, output = self.run_cli(temporary, layer)
        self.assertEqual(status, 0)
        self.assertIn('"status": "PASS"', output)
        self.assertIn('"failed_checks": 0', output)
        self.assertIn('"router_exact_match_rate": 1.0', output)

    def test_non_spec_layout_passes(self):
        layer = make_tiny_layer()
        with tempfile.TemporaryDirectory() as temporary:
            write_fake_non_spec_capture(Path(temporary), layer)
            status, output = self.run_cli(temporary, layer)
        self.assertEqual(status, 0)
        self.assertIn('"status": "PASS"', output)

    def test_router_weights_follow_expert_ids_when_order_differs(self):
        layer = make_tiny_layer()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arrays = write_fake_capture(root, layer)
            permutation = np.arange(layer.config.top_k)[::-1]
            arrays["router_indices"] = arrays["router_indices"][:, permutation]
            arrays["router_weights"] = arrays["router_weights"][:, permutation]
            np.savez(root / "decode_000000.npz", **arrays)
            status, output = self.run_cli(temporary, layer)
        self.assertEqual(status, 0)
        report = json.loads(output)
        selection = report["steps"][0]["checks"][-2]
        self.assertFalse(selection["ordered_ids_match"])
        self.assertEqual(selection["exact_match_rate"], 1.0)

    def test_perturbed_capture_fails(self):
        layer = make_tiny_layer()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arrays = write_fake_capture(root, layer)
            arrays["output_streams"][0, 0, 0] += 0.1
            np.savez(root / "decode_000000.npz", **arrays)
            status, output = self.run_cli(temporary, layer)
        self.assertEqual(status, 1)
        self.assertIn('"status": "FAIL"', output)
        self.assertIn("layer_output", output)

    def test_perturbed_router_selection_fails_exact_gate(self):
        layer = make_tiny_layer()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arrays = write_fake_capture(root, layer)
            arrays["router_indices"][0, 0] = (
                arrays["router_indices"][0, 0] + 1
            ) % layer.config.num_experts
            np.savez(root / "decode_000000.npz", **arrays)
            status, output = self.run_cli(temporary, layer)
        self.assertEqual(status, 1)
        self.assertIn("router_selection", output)


if __name__ == "__main__":
    unittest.main()
