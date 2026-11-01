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
from reference_layer0 import run_decode_step
from test_reference_layer0 import make_state, make_tiny_layer


def write_fake_capture(directory, layer):
    rng = np.random.default_rng(91)
    state = make_state(layer, rng)
    tokens = (
        rng.standard_normal((2, layer.config.hc_count, layer.config.hidden_size))
        * 0.3
    ).astype(np.float32)
    output = run_decode_step(layer, [tokens], [state])[0]
    token_count = tokens.shape[0]
    arrays = {
        "input_streams": tokens,
        "input_positions": np.arange(
            state.position + 1, state.position + token_count + 1, dtype=np.int64
        ),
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
        "spec_query_start_loc": np.array([0, token_count], dtype=np.int32),
        "spec_state_indices": np.arange(token_count, dtype=np.int32)[None],
        "accepted_counts": np.array([token_count], dtype=np.int32),
        "spec_gdn_conv_before": np.repeat(
            state.conv_history[None, None], token_count, axis=1
        ).astype(np.float32),
        "spec_gdn_recurrent_before": np.repeat(
            state.recurrent[None, None], token_count, axis=1
        ).astype(np.float32),
        "spec_gdn_conv_after": output.conv_states[None].astype(np.float32),
        "spec_gdn_recurrent_after": output.recurrent_states[None].astype(np.float32),
    }
    np.savez(directory / "decode_000000.npz", **arrays)
    sidecar = {
        "format": "sm80-layer0-capture/v1",
        "step": {"kind": "decode", "index": 0},
        "batch": {"num_spec_decodes": 1},
        "arrays": {},
    }
    (directory / "decode_000000.json").write_text(json.dumps(sidecar))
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
