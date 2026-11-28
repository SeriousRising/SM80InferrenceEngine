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
        # Real captures pad query_start_loc to max_num_seqs+1 entries.
        "query_start_loc": np.concatenate(
            [[0, token_count], np.full(15, token_count)]
        ).astype(np.int32),
    }


def _write_sidecar(directory, stem, kind, batch, index=0):
    sidecar = {
        "format": "sm80-layer0-capture/v1",
        "step": {"kind": kind, "index": index},
        "batch": batch,
        "arrays": {},
    }
    if kind == "prefill":
        sidecar["prefill_chunk"] = {"index": index}
    (directory / f"{stem}.json").write_text(json.dumps(sidecar))


def _run_tokens(layer, state, tokens):
    token_outputs = []
    current = state
    for token in tokens:
        token_output = run_decode_step(layer, [token[None]], [current])[0]
        token_outputs.append(token_output)
        final = token_output.final_state()
        current = RequestState(
            final.conv_history, final.recurrent, final.position,
            state.pending_block, state.pending_injection,
        )
    output = RequestOutput(
        **{name: np.concatenate([getattr(item, name) for item in token_outputs])
           for name in vars(token_outputs[0])}
    )
    return output, current


def _write_non_spec_step(directory, stem, kind, index, layer, state, tokens, rng):
    output, following = _run_tokens(layer, state, tokens)
    token_count = tokens.shape[0]
    arrays = _layer_arrays(layer, state, tokens, output, rng)
    before_conv = rng.standard_normal((1, layer.config.conv_dim, 7), dtype=np.float32)
    before_conv[0, :, :3] = state.conv_history
    after_conv = rng.standard_normal((1, layer.config.conv_dim, 7), dtype=np.float32)
    after_conv[0, :, :3] = output.conv_states[-1]
    arrays.update(
        non_spec_query_start_loc=np.array([0, token_count], dtype=np.int32),
        non_spec_state_indices=np.array([1], dtype=np.int32),
        has_initial_state=np.array([True]),
        prefill_has_initial_state=np.array([True]),
        prefill_state_indices=np.array([1], dtype=np.int32),
        prefill_chunk_index=np.array(index if kind == "prefill" else -1, dtype=np.int64),
        num_tokens_per_request=np.array([token_count], dtype=np.int32),
        non_spec_gdn_conv_before=before_conv,
        non_spec_gdn_recurrent_before=state.recurrent[None].astype(np.float32),
        non_spec_gdn_conv_after=after_conv,
        non_spec_gdn_recurrent_after=output.recurrent_states[-1][None].astype(np.float32),
    )
    np.savez(directory / f"{stem}.npz", **arrays)
    _write_sidecar(directory, stem, kind, {"num_prefills": int(kind == "prefill")}, index)
    return following


def write_fake_two_chunk_capture(directory, layer, gap=0):
    """prefill_000000 (4 tokens) + prefill_000001 (3 tokens, state threaded)."""
    rng = np.random.default_rng(93)
    state = make_state(layer, rng)
    shape = (layer.config.hc_count, layer.config.hidden_size)
    first = (rng.standard_normal((4, *shape)) * 0.3).astype(np.float32)
    second = (rng.standard_normal((3, *shape)) * 0.3).astype(np.float32)
    state = _write_non_spec_step(directory, "prefill_000000", "prefill", 0, layer, state, first, rng)
    if gap:
        state = RequestState(state.conv_history, state.recurrent, state.position + gap,
                             state.pending_block, state.pending_injection)
    _write_non_spec_step(directory, "prefill_000001", "prefill", 1, layer, state, second, rng)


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

    def test_multi_layer_capture_still_compares_layer0(self):
        layer = make_tiny_layer()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            arrays = write_fake_capture(directory, layer)
            # Layers 1-3 add prefixed arrays and a "layers" sidecar entry; layer 0 must ignore them.
            garbage = {
                f"layer{index:02d}_{name}": np.full_like(value, np.nan, dtype=np.float32)
                for index in (1, 2, 3)
                for name, value in arrays.items()
            }
            np.savez(directory / "decode_000000.npz", **arrays, **garbage)
            sidecar = directory / "decode_000000.json"
            data = json.loads(sidecar.read_text())
            data["layers"] = {"0": "linear_attention", "3": "full_attention"}
            sidecar.write_text(json.dumps(data))
            status, output = self.run_cli(temporary, layer)
        self.assertEqual(status, 0)
        self.assertIn('"failed_checks": 0', output)

    def test_two_prefill_chunks_pass_in_execution_order(self):
        layer = make_tiny_layer()
        with tempfile.TemporaryDirectory() as temporary:
            write_fake_two_chunk_capture(Path(temporary), layer)
            status, output = self.run_cli(temporary, layer)
        self.assertEqual(status, 0)
        report = json.loads(output)
        self.assertEqual([step["step"] for step in report["steps"]],
                         ["prefill_000000", "prefill_000001"])
        self.assertEqual(report["summary"]["prefill_chunks"], 2)

    def test_prefill_chunk_position_gap_is_rejected(self):
        layer = make_tiny_layer()
        with tempfile.TemporaryDirectory() as temporary:
            write_fake_two_chunk_capture(Path(temporary), layer, gap=2)
            with self.assertRaisesRegex(ValueError, "not contiguous|missing prefill chunk"):
                compare_layer0.compare_capture(Path(temporary), layer)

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

    def test_prefill_outlier_stays_diagnostic_without_inflating_decode_envelope(self):
        layer = make_tiny_layer()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_fake_capture(root, layer)
            arrays = write_fake_non_spec_capture(root, layer)
            arrays["output_pending_block"][0, 0] += 0.5
            # The prefill must end where decode_000000 starts (position 8) to pass the chunk check.
            arrays["input_positions"] = arrays["input_positions"] - (arrays["input_positions"].max() - 7)
            np.savez(root / "prefill_000000.npz", **arrays)
            status, output = self.run_cli(temporary, layer)
        report = json.loads(output)
        self.assertEqual(status, 1)
        self.assertEqual(report["vllm_envelope_steps"], "decode")
        self.assertLess(report["vllm_envelope"]["pending_block"]["max"], 0.5)
        prefill = next(step for step in report["steps"] if step["kind"] == "prefill")
        pending = next(
            check for check in prefill["checks"] if check["name"].endswith(".hc_pending_block")
        )
        self.assertGreaterEqual(pending["max_abs"], 0.5)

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

    def _swap_first_router_expert(self, arrays, layer):
        selected = set(arrays["router_indices"][0].tolist())
        outsider = next(
            expert for expert in range(layer.config.num_experts) if expert not in selected
        )
        arrays["router_indices"][0, 0] = outsider

    def _cutoff_logits(self, layer, gap):
        row = np.full(layer.config.num_experts, -10.0, dtype=np.float32)
        top_k = layer.config.top_k
        row[:top_k] = 3.0 + np.arange(top_k, dtype=np.float32)
        row[top_k] = np.float32(3.0 - gap)
        return row

    def test_router_tie_requires_every_differing_expert_near_the_cutoff(self):
        layer = make_tiny_layer()
        top_k = layer.config.top_k
        actual = np.arange(top_k, dtype=np.int32)
        expected = actual.copy()
        expected[0] = top_k
        logits = self._cutoff_logits(layer, 2.0**-6)
        self.assertEqual(
            compare_layer0.router_set_cutoff(actual, expected, logits, top_k), "near_tie"
        )
        logits[0] = 4.5
        self.assertIsNone(compare_layer0.router_set_cutoff(actual, expected, logits, top_k))
        self.assertIsNone(
            compare_layer0.router_set_cutoff(actual[:1], expected[:1], logits, top_k)
        )

    def test_rounding_swap_layer36_boundaries(self):
        expected = np.arange(10, dtype=np.int32)
        actual = expected.copy()
        actual[0] = 10
        captured = np.full(512, -20.0, dtype=np.float32)
        captured[:10] = -5.0
        captured[10] = -5.0625
        native = captured.copy()
        native[0] = native[10] = -5.03125
        self.assertEqual(
            compare_layer0.router_set_cutoff(actual, expected, captured, 10, native),
            "rounding_swap",
        )

        three_step = captured.copy()
        three_step[10] = -5.09375
        three_step_native = native.copy()
        three_step_native[10] = -5.0625
        self.assertIsNone(
            compare_layer0.router_set_cutoff(
                actual, expected, three_step, 10, three_step_native
            )
        )

        two_step_native = native.copy()
        two_step_native[10] = -5.125
        self.assertIsNone(
            compare_layer0.router_set_cutoff(actual, expected, captured, 10, two_step_native)
        )

        row_outlier = native.copy()
        row_outlier[400] = 0.0
        self.assertIsNone(
            compare_layer0.router_set_cutoff(actual, expected, captured, 10, row_outlier)
        )

        far_actual = np.append(np.arange(1, 10, dtype=np.int32), 11)
        far_below = captured.copy()
        far_below[11] = -6.0
        self.assertIsNone(
            compare_layer0.router_set_cutoff(far_actual, expected, far_below, 10, far_below)
        )

    def test_router_mismatch_beyond_one_ulp_fails(self):
        layer = make_tiny_layer()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arrays = write_fake_capture(root, layer)
            self._swap_first_router_expert(arrays, layer)
            arrays["router_logits"][0] = self._cutoff_logits(layer, 2.0**-5)
            np.savez(root / "decode_000000.npz", **arrays)
            status, output = self.run_cli(temporary, layer)
        report = json.loads(output)
        self.assertEqual(status, 1)
        self.assertEqual(report["summary"]["router_mismatches"], 1)

    def _run_perturbed_exception(self, gap):
        layer = make_tiny_layer()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arrays = write_fake_capture(root, layer)
            self._swap_first_router_expert(arrays, layer)
            arrays["router_logits"][0] = self._cutoff_logits(layer, gap)
            arrays["output_pending_block"][0, 0] += 0.5
            np.savez(root / "decode_000000.npz", **arrays)
            status, output = self.run_cli(temporary, layer)
        report = json.loads(output)
        checks = {
            check["name"].rsplit(".", 1)[-1]: check for check in report["steps"][0]["checks"]
        }
        return status, report, checks

    def test_tie_teacher_force_matches_the_captured_expert_set(self):
        layer = make_tiny_layer()
        layer.tensors["router"].fill(0.0)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arrays = write_fake_capture(root, layer)
            captured_ids = arrays["router_indices"].copy()
            captured_ids[0, 0] = 2
            rng = np.random.default_rng(91)
            state = make_state(layer, rng)
            tokens = (
                rng.standard_normal((2, layer.config.hc_count, layer.config.hidden_size)) * 0.3
            ).astype(np.float32)
            forced = run_decode_step(layer, [tokens], [state], [captured_ids])[0]
            np.testing.assert_array_equal(forced.router_indices, captured_ids)
            arrays["router_indices"] = captured_ids
            arrays["output_pending_block"] = forced.pending_block
            arrays["router_weights"] = forced.router_weights
            arrays["router_logits"] = forced.router_logits
            np.savez(root / "decode_000000.npz", **arrays)
            status, output = self.run_cli(temporary, layer)
        report = json.loads(output)
        self.assertEqual(status, 0)
        self.assertEqual(report["summary"]["router_exact_match_rate"], 1.0)
        self.assertEqual(report["summary"]["router_tie_exceptions"], 0)
        self.assertEqual(report["summary"]["router_mismatches"], 0)

    def test_real_router_mismatch_keeps_moe_outputs_in_the_gates(self):
        status, report, checks = self._run_perturbed_exception(2.0**-5)
        self.assertEqual(status, 1)
        self.assertEqual(report["summary"]["router_mismatches"], 1)
        self.assertFalse(checks["hc_pending_block"]["pass"])
        self.assertEqual(checks["hc_pending_block"]["excluded_tokens"], 0)
        self.assertGreaterEqual(report["vllm_envelope"]["pending_block"]["max"], 0.5 - 1e-5)

    def test_excluded_tokens_must_still_be_finite(self):
        actual = np.zeros((2, 3), dtype=np.float32)
        actual[0, 1] = np.nan
        result = compare_layer0._numerical_check(
            "x", "hc_pending", actual, np.zeros_like(actual), excluded=[True, False]
        )
        self.assertFalse(result["pass"])
        self.assertEqual(result["excluded_tokens"], 1)
        self.assertEqual(result["elements"], 3)

    def test_missing_gdn_tensors_fails_never_passes_with_zero_checks(self):
        layer = make_tiny_layer()
        for batch in ({"num_spec_decodes": 1}, {"num_decodes": 1}, {}):
            with self.subTest(batch=batch), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                arrays = {
                    "input_positions": np.repeat(np.array([[0, 1]], dtype=np.int64), 3, axis=0),
                    "query_start_loc": np.array([0, 2], dtype=np.int32),
                }
                np.savez(root / "decode_000000.npz", **arrays)
                _write_sidecar(root, "decode_000000", "decode", batch, index=0)
                status, output = self.run_cli(root, layer)
                report = json.loads(output)
                self.assertEqual(status, 1)
                self.assertEqual(report["status"], "FAIL")
                self.assertFalse(report["steps"][0]["pass"])
                self.assertGreaterEqual(report["summary"]["failed_checks"], 1)
                self.assertEqual(report["summary"]["router_tokens"], 0)

    def test_mixed_valid_and_incomplete_step_fails(self):
        layer = make_tiny_layer()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prefill_arrays = write_fake_non_spec_capture(root, layer)
            next_pos = int(prefill_arrays["input_positions"][0, -1]) + 1
            incomplete_arrays = {
                "input_positions": np.repeat(
                    np.array([[next_pos, next_pos + 1]], dtype=np.int64), 3, axis=0
                ),
                "query_start_loc": np.array([0, 2], dtype=np.int32),
            }
            np.savez(root / "decode_000000.npz", **incomplete_arrays)
            _write_sidecar(root, "decode_000000", "decode", {"num_spec_decodes": 1}, index=0)
            status, output = self.run_cli(root, layer)
        report = json.loads(output)
        self.assertEqual(status, 1)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual([step["step"] for step in report["steps"]], ["prefill_000000", "decode_000000"])
        self.assertTrue(report["steps"][0]["pass"])
        self.assertFalse(report["steps"][1]["pass"])
        self.assertGreaterEqual(report["summary"]["failed_checks"], 1)
        self.assertTrue(
            any(
                not c["pass"] and c["name"].endswith(".spec.missing_group")
                for c in report["steps"][1]["checks"]
            )
        )

    def test_missing_one_of_two_declared_groups_fails(self):
        layer = make_tiny_layer()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_fake_non_spec_capture(root, layer)
            _write_sidecar(
                root,
                "prefill_000000",
                "prefill",
                {"num_prefills": 1, "num_spec_decodes": 1},
                index=0,
            )
            status, output = self.run_cli(root, layer)
        report = json.loads(output)
        self.assertEqual(status, 1)
        self.assertEqual(report["status"], "FAIL")
        self.assertFalse(report["steps"][0]["pass"])
        self.assertTrue(
            any(
                not c["pass"] and c["name"] == "prefill_000000.spec.missing_group"
                for c in report["steps"][0]["checks"]
            )
        )

    def test_missing_layer_and_qsa_tensors_in_range_step_fail(self):
        layer = make_tiny_layer()

        class FakeDecoder:
            def __init__(self, index, is_qsa=False):
                self.index = index
                self.is_qsa = is_qsa
                self.ple = None
                self.layer = layer

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arrays = write_fake_capture(root, layer)
            # Layer 0 is valid, layer 3 (QSA) has no layer03_* tensors at all.
            checks = compare_layer0.compare_range_step(
                [FakeDecoder(0, is_qsa=False), FakeDecoder(3, is_qsa=True)],
                arrays,
                "decode_000000",
                histories={},
            )
        self.assertTrue(checks)
        self.assertTrue(any(not c["pass"] and "layer03" in c["name"] for c in checks))

    def test_spec_capture_with_empty_non_spec_token_indices_passes(self):
        layer = make_tiny_layer()
        for batch in (
            {"num_prefills": 0, "num_decodes": 0, "num_spec_decodes": 1},
            {"num_spec_decodes": 1},
        ):
            with self.subTest(batch=batch), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                arrays = write_fake_capture(root, layer)
                arrays["non_spec_token_indices"] = np.empty(0, dtype=np.int32)
                np.savez(root / "decode_000000.npz", **arrays)
                _write_sidecar(root, "decode_000000", "decode", batch, index=0)
                status, output = self.run_cli(root, layer)
                report = json.loads(output)
                self.assertEqual(status, 0)
                self.assertEqual(report["status"], "PASS")
                self.assertEqual(report["summary"]["failed_checks"], 0)

    def test_non_spec_capture_with_empty_spec_token_indices_passes(self):
        layer = make_tiny_layer()
        for batch in (
            {"num_prefills": 1, "num_decodes": 0, "num_spec_decodes": 0},
            {"num_prefills": 1},
        ):
            with self.subTest(batch=batch), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                arrays = write_fake_non_spec_capture(root, layer)
                arrays["spec_token_indices"] = np.empty(0, dtype=np.int32)
                np.savez(root / "prefill_000000.npz", **arrays)
                _write_sidecar(root, "prefill_000000", "prefill", batch, index=0)
                status, output = self.run_cli(root, layer)
                report = json.loads(output)
                self.assertEqual(status, 0)
                self.assertEqual(report["status"], "PASS")
                self.assertEqual(report["summary"]["failed_checks"], 0)

    def test_compare_range_step_empty_tokens_records_failure_without_crashing(self):
        layer = make_tiny_layer()

        class FakeDecoder:
            def __init__(self, index, is_qsa=False):
                self.index = index
                self.is_qsa = is_qsa
                self.ple = None
                self.layer = layer

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arrays = write_fake_capture(root, layer)
            arrays["spec_query_start_loc"] = np.array([0, 0], dtype=np.int32)
            checks = compare_layer0.compare_range_step(
                [FakeDecoder(0, is_qsa=False), FakeDecoder(1, is_qsa=False), FakeDecoder(3, is_qsa=True)],
                arrays,
                "decode_000000",
                histories={},
            )
        self.assertEqual(len(checks), 1)
        self.assertFalse(checks[0]["pass"])
        self.assertTrue(checks[0]["name"].endswith(".spec.request_0.empty_tokens"))
        self.assertIn("zero tokens", checks[0]["error"])


class ModeSummaryTests(unittest.TestCase):
    def test_checks_split_into_isolated_and_chained(self):
        checks = [
            {"name": "decode_000000.spec.request_0.layer_output", "pass": True},
            {"name": "decode_000000.layer01.spec.request_0.layer_output", "pass": False},
            {"name": "decode_000000.chained.layer01.spec.request_0.layer_output", "pass": False},
            {"name": "decode_000000.chained.layer02.spec.request_0.gdn_conv", "pass": True},
        ]
        self.assertEqual(compare_layer0.check_mode(checks[0]["name"]), "isolated")
        self.assertEqual(compare_layer0.check_mode(checks[2]["name"]), "chained")
        self.assertEqual(
            compare_layer0.mode_summary(checks),
            {
                "isolated_checks": 2,
                "isolated_failed_checks": 1,
                "chained_checks": 2,
                "chained_failed_checks": 1,
            },
        )

    def test_layer_envelopes_keep_isolated_and_chained_separate(self):
        def check(name, value):
            return {
                "name": name,
                "pass": True,
                "max_abs": value,
                "abs_percentiles": {"p99": value / 2},
            }

        class Decoder:
            index = 1

        checks = [
            check("s.layer01.r.layer_output", 0.2),
            check("s.chained.layer01.r.layer_output", 0.9),
        ]
        envelopes = compare_layer0.layer_envelopes(checks, [object(), Decoder()])
        self.assertEqual(envelopes["layer01"]["isolated"]["streams"]["max"], 0.2)
        self.assertEqual(envelopes["layer01"]["chained"]["streams"]["max"], 0.9)
LONG_CAPTURE = Path(
    "/home/charrison/Projects/SM80InferrenceEngine/.local/captures/layers0-3-long-20261102"
)


@unittest.skipUnless(LONG_CAPTURE.is_dir(), "long-context capture missing")
class LongCaptureChunkTests(unittest.TestCase):
    """The real long capture lost its second prefill chunk (prefill ends at
    position 1616, decode_000000 starts at 2418); both Python tools must
    reject it by name instead of comparing against incomplete history."""

    def trimmed(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        keys = (
            "input_positions", "query_start_loc", "has_initial_state",
            "layer03_qsa_positions", "layer03_input_positions",
            "layer03_qsa_main_query_start_loc",
        )
        for stem in ("prefill_000000", "decode_000000"):
            with np.load(LONG_CAPTURE / f"{stem}.npz") as capture:
                arrays = {key: capture[key] for key in keys if key in capture.files}
            np.savez(directory / f"{stem}.npz", **arrays)
            (directory / f"{stem}.json").write_text(
                (LONG_CAPTURE / f"{stem}.json").read_text()
            )
        return directory

    def test_compare_layer0_chunk_check_names_missing_chunk(self):
        directory = self.trimmed()
        checker = compare_layer0._PrefillChunks()
        with self.assertRaisesRegex(ValueError, "missing prefill chunk prefill_000001"):
            for path, sidecar in compare_layer0.ordered_step_paths(directory):
                with np.load(path) as capture:
                    arrays = {name: capture[name] for name in capture.files}
                checker.check(path, sidecar, arrays)

    def test_compare_qsa_load_steps_names_missing_chunk(self):
        import compare_qsa

        with self.assertRaisesRegex(ValueError, "missing prefill chunk prefill_000001"):
            compare_qsa.load_steps(self.trimmed(), 3)


class Bf16UlpTests(unittest.TestCase):
    def test_ulp_follows_binade_and_floors_at_subnormal_spacing(self):
        values = np.array([16.0, -31.9, 1.5, 0.0, -0.0, 2.0**-128, 2.0**-126])
        expected = [0.125, 0.125, 2.0**-7, 2.0**-133, 2.0**-133, 2.0**-133, 2.0**-133]
        np.testing.assert_array_equal(compare_layer0.bf16_ulp(values), expected)

    def check(self, gate, actual, expected):
        with mock.patch.dict(compare_layer0.TOLERANCES, {gate: (0.0, 0.0)}):
            return compare_layer0._numerical_check(
                "x", gate, np.float32(actual), np.float32(expected)
            )

    def test_bf16_gate_passes_at_exactly_one_ulp_and_fails_above(self):
        result = self.check("gdn_conv", 16.125, 16.0)
        self.assertTrue(result["pass"])
        self.assertEqual(result["bf16_ulp_allowed"], 1)
        self.assertFalse(self.check("gdn_conv", 16.25, 16.0)["pass"])

    def test_power_of_two_uses_the_smaller_ulp_on_either_side(self):
        self.assertTrue(self.check("gdn_conv", 15.9375, 16.0)["pass"])
        self.assertFalse(self.check("gdn_conv", 15.875, 16.0)["pass"])

    def test_float32_gate_gets_no_ulp_allowance(self):
        self.assertFalse(self.check("gdn_recurrent", 16.125, 16.0)["pass"])
        self.assertFalse(self.check("router_weights", 0.5 + 2.0**-9, 0.5)["pass"])

    def test_zero_expected_allows_only_subnormal_spacing(self):
        self.assertTrue(self.check("layer_output", 0.0, 0.0)["pass"])
        self.assertFalse(self.check("layer_output", 1e-30, 0.0)["pass"])

    def test_router_cutoff_classifies_ties(self):
        row = np.array([3.0, 4.0, 3.0, -1.0], dtype=np.float32)
        self.assertEqual(compare_layer0.router_cutoff(row, 2), "tie")
        row[2] = 3.0 - 2.0**-6
        self.assertEqual(compare_layer0.router_cutoff(row, 2), "near_tie")
        row[2] = 3.0 - 2.0**-5
        self.assertIsNone(compare_layer0.router_cutoff(row, 2))


if __name__ == "__main__":
    unittest.main()


class LayerViewTests(unittest.TestCase):
    def test_layer_view_uses_only_its_prefix_and_step_arrays(self):
        from compare_layer0 import layer_view

        arrays = {
            "input_streams": np.zeros(1),
            "query_start_loc": np.array([0, 2]),
            "layer01_input_streams": np.ones(1),
            "layer02_input_streams": np.full(1, 2.0),
        }
        view = layer_view(arrays, 1)
        self.assertEqual(sorted(view), ["input_streams", "query_start_loc"])
        self.assertEqual(view["input_streams"][0], 1.0)
        self.assertIs(layer_view(arrays, 0), arrays)

    def test_ple_history_starts_at_the_accepted_offset(self):
        from compare_layer0 import _ple_inputs

        class Ple:
            class config:
                state_len = 9

        window = np.arange(13, dtype=np.float32)[None, None, :].repeat(2, axis=1)
        view = {
            "ple_input_ids": np.array([5, 6], np.int32),
            "ple_query_start_loc": np.array([0, 2, 2]),
            "ple_ngram_context": np.array([[1, 2], [7, 7]], np.int32),
            "ple_spec_conv_before": window,
            "ple_spec_conv_after": window + 100,
        }
        ids, context, history, after = _ple_inputs(view, "spec", 0, np.array([0, 1]), 3, Ple)
        np.testing.assert_array_equal(ids, [5, 6])
        np.testing.assert_array_equal(context, [1, 2])
        np.testing.assert_array_equal(history[0], np.arange(3, 12))
        np.testing.assert_array_equal(after[1, 0], np.arange(101, 110))
