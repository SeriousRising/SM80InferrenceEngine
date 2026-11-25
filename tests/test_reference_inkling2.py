import math
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))

from reference_inkling2 import (  # noqa: E402
    DSparkCache,
    Inkling2Cache,
    Inkling2Config,
    Inkling2Model,
    LoopConfig,
    VisitCache,
    _attention_residual,
    _dynamic_short_conv,
    _static_short_conv,
    apply_loop_cd_logits,
    apply_rope_neox,
    bf16_round,
    build_mini_inkling2_and_dspark,
    decode_fp8_e4m3,
    decode_ue8m0,
    dequantize_mxfp8,
    dequantize_nvfp4,
    export_parity_fixture,
    l2_clip,
    pack_dspark_to_dict,
    pack_inkling2_to_dict,
    softcapped_swiglu,
    unpack_dspark_from_dict,
    unpack_inkling2_from_dict,
)


class Inkling2PrimitivesTest(unittest.TestCase):
    def test_loop_schedule_mini_48_visits(self):
        cfg = Inkling2Config(
            hidden_size=2304,
            num_hidden_layers=24,
            n_layers_per_attn_res_block=6,
            loop_config=LoopConfig(core_start=6, core_end=18, num_passes=3, gate_rank=64),
        )
        sched = cfg.layer_schedule
        self.assertEqual(len(sched), 48)
        self.assertEqual(sched[:6], list(range(6)))
        self.assertEqual(sched[6:18], list(range(6, 18)))
        self.assertEqual(sched[18:30], list(range(6, 18)))
        self.assertEqual(sched[30:42], list(range(6, 18)))
        self.assertEqual(sched[42:], list(range(18, 24)))

    def test_nvfp4_and_mxfp8_dequantization(self):
        # NVFP4: low nibble 0x2 = 1.0, high nibble 0xa = -1.0; FP8 scale 0x38 = 1.0; scale2 = 0.25
        packed = np.full((2, 8), 0xA2, dtype=np.uint8)
        scales = np.full((2, 1), 0x38, dtype=np.uint8)
        deq = dequantize_nvfp4(packed, scales, 0.25)
        self.assertEqual(deq.shape, (2, 16))
        np.testing.assert_allclose(deq[:, 0::2], 0.25)
        np.testing.assert_allclose(deq[:, 1::2], -0.25)

        # UE8M0 edge cases: exp=0 -> 2^-127, exp=127 -> 1.0, exp=255 -> NaN
        ue = decode_ue8m0(np.array([0, 127, 128, 255], dtype=np.uint8))
        self.assertEqual(ue[0], np.float32(2.0**-127))
        self.assertEqual(ue[1], 1.0)
        self.assertEqual(ue[2], 2.0)
        self.assertTrue(np.isnan(ue[3]))

        # MXFP8: FP8 0x38 (=1.0) * UE8M0 129 (=4.0) -> 4.0
        w_fp8 = np.full((2, 32), 0x38, dtype=np.uint8)
        s_ue = np.full((2, 1), 129, dtype=np.uint8)
        mxfp8 = dequantize_mxfp8(w_fp8, s_ue)
        np.testing.assert_allclose(mxfp8, 4.0)

        # FP8 NaN encoding
        self.assertTrue(np.isnan(decode_fp8_e4m3(np.array([0x7F], dtype=np.uint8))[0]))
        self.assertTrue(np.isnan(decode_fp8_e4m3(np.array([0xFF], dtype=np.uint8))[0]))

    def test_l2_clip_and_softcapped_swiglu(self):
        x = np.array([[3.0, 4.0]], dtype=np.float32)  # norm = 5.0
        clipped = l2_clip(x, threshold=2.5)
        np.testing.assert_allclose(clipped, bf16_round(x * 0.5), atol=1e-5)
        unclipped = l2_clip(x, threshold=10.0)
        np.testing.assert_allclose(unclipped, bf16_round(x), atol=1e-6)

        gate = np.array([2.0, -3.0], dtype=np.float32)
        up = np.array([5.0, -10.0], dtype=np.float32)
        got = softcapped_swiglu(up, gate, gate_cap=4.0, up_cap=25.0)
        expected = bf16_round(
            np.tanh(gate / 4.0) * 4.0 * (1.0 / (1.0 + np.exp(-gate))) * np.tanh(up / 25.0) * 25.0
        )
        np.testing.assert_array_equal(got, expected)

    def test_short_conv_static_and_dynamic_lag_ordering(self):
        # Static: tap j=0 multiplies t-3, j=3 multiplies t.
        x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
        w = np.array([[0.0, 0.0, 0.0, 2.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        out = _static_short_conv(x, w, kernel_size=4, conv_idx=0, visit_cache=None, txn=None)
        # Channel 0: j=3 is current x[t] -> (2*x[t] + x[t]) / sqrt(5)
        np.testing.assert_allclose(out[:, 0], bf16_round((3.0 * x[:, 0]) / math.sqrt(5.0)))
        # Channel 1: j=0 is x[t-3] -> at t=3, x[0]=2.0, so (2.0 + 8.0) / sqrt(5)
        np.testing.assert_allclose(out[3, 1], bf16_round(10.0 / math.sqrt(5.0)))

        # Dynamic: lag=0 multiplies t, lag=3 multiplies t-3 (opposite of static!).
        static_w = np.zeros((4, 2), dtype=np.float32)
        static_w[0, 0] = 2.0  # lag=0 -> current x[t]
        static_w[3, 1] = 1.0  # lag=3 -> x[t-3]
        weight_proj = np.zeros((4, 2), dtype=np.float32)
        dyn_out = _dynamic_short_conv(
            x,
            dynamic_input=np.zeros((4, 2), dtype=np.float32),
            static_w=static_w,
            weight_proj=weight_proj,
            num_kv=1,
            kernel_size=4,
            conv_idx=0,
            visit_cache=None,
            txn=None,
        )
        np.testing.assert_allclose(dyn_out[:, 0], bf16_round((3.0 * x[:, 0]) / 3.0))
        np.testing.assert_allclose(dyn_out[3, 1], bf16_round(10.0 / 3.0))

    def test_attention_residual_and_rope_neox(self):
        b0 = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        p = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
        q = np.array([[10.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        res = _attention_residual([b0], p, q, normalize_values=True)
        self.assertEqual(res.shape, (1, 1, 4))
        self.assertGreater(res[0, 0, 0], res[0, 0, 1])

        # RoPE at offset=0 is identity
        v = bf16_round(np.array([[[1.0, 2.0, 3.0, 4.0]]], dtype=np.float32))
        np.testing.assert_array_equal(apply_rope_neox(v, offset=0, rope_theta=1e6), v)


class Inkling2LoopCDTest(unittest.TestCase):
    def _assert_bits(self, actual, expected):
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(np.array_equal(actual.view(np.uint32), expected.view(np.uint32)))

    def _assert_cache_bits(self, actual, expected):
        self.assertEqual(len(actual.visits), len(expected.visits))
        for i, (a, b) in enumerate(zip(actual.visits, expected.visits)):
            with self.subTest(visit=i):
                self.assertEqual(a.offset, b.offset)
                self._assert_bits(a.k, b.k)
                self._assert_bits(a.v, b.v)
                self.assertEqual(len(a.conv_states), len(b.conv_states))
                self.assertEqual(len(a.conv_states), 4)
                for state, baseline_state in zip(a.conv_states, b.conv_states):
                    self._assert_bits(state, baseline_state)

    def test_adaptive_strength(self):
        log2 = np.float32(np.log(2))
        z3 = np.array([
            [30, -30, -30, -30],
            [2, 0, 2, -2],
            [0, -log2, -log2, -2 * log2],
        ], dtype=np.float32)
        z1 = np.ones_like(z3)
        out = apply_loop_cd_logits(z3, z1)
        self._assert_bits(out[0], z3[0])
        self._assert_bits(out[1], np.array([2.5, -0.5, 2.5, -3.5], dtype=np.float32))
        row = z3[2].astype(np.float64)
        p1 = 1.0 / math.fsum(math.exp(logit) for logit in row)
        p2 = math.exp(-float(log2)) * p1
        strength = 0.5 * (1.0 - (p1 - p2))
        self._assert_bits(out[2], (row + strength * (row - 1.0)).astype(np.float32))

        singleton = np.array([[-0.0]], dtype=np.float32)
        self._assert_bits(apply_loop_cd_logits(singleton, np.full_like(singleton, np.nan)), singleton)
        empty_vocab = np.empty((2, 0), dtype=np.float32)
        self._assert_bits(apply_loop_cd_logits(empty_vocab, empty_vocab), empty_vocab)

    def test_adaptive_preserves_nonfinite_rows(self):
        z3 = np.array([[0.0, -0.0], [np.inf, 1.0], [-np.inf, -0.0], [-np.inf, -np.inf]], dtype=np.float32)
        z3.view(np.uint32)[0, 0] = 0x7FC0ABCD
        with np.errstate(invalid="raise", over="raise"):
            self._assert_bits(apply_loop_cd_logits(z3, np.ones_like(z3)), z3)

    def test_adaptive_contrasts_finite_logits_with_negative_infinity_in_row(self):
        z3 = np.array([[0.0, -np.inf, 0.0], [0.0, -np.inf, -1.0]], dtype=np.float32)
        omega = 0.5 * (1.0 - (1.0 - math.exp(-1.0)) / (1.0 + math.exp(-1.0)))
        expected = np.array(
            [[-0.5, -np.inf, -0.5], [-omega, -np.inf, -1.0 - 2.0 * omega]], dtype=np.float32
        )
        with np.errstate(invalid="raise", over="raise"):
            self._assert_bits(apply_loop_cd_logits(z3, np.ones_like(z3)), expected)

    def test_contrast_preserves_entries_with_nonfinite_logits(self):
        z3 = np.array([[-0.0, 2.0, 2.0, 1.0]], dtype=np.float32)
        z1 = np.array([[np.nan, np.inf, -np.inf, 0.0]], dtype=np.float32)
        expected = np.array([[-0.0, 2.0, 2.0, 1.5]], dtype=np.float32)
        with np.errstate(invalid="raise", over="raise"):
            self._assert_bits(apply_loop_cd_logits(z3[:, :3], z1[:, :3]), z3[:, :3])
            self._assert_bits(apply_loop_cd_logits(z3, z1), expected)

    def test_fixed_strength_preserves_protected_infinities(self):
        z3 = np.array([[np.inf, -np.inf, 0.0]], dtype=np.float32)
        z1 = np.array([[np.inf, -np.inf, 1.0]], dtype=np.float32)
        expected = np.array([[np.inf, -np.inf, -0.5]], dtype=np.float32)
        with np.errstate(invalid="raise", over="raise"):
            self._assert_bits(apply_loop_cd_logits(z3, z1, adaptive=False, control_ids=[0]), expected)

    def test_extreme_finite_logits_use_wide_intermediates(self):
        limit = np.finfo(np.float32).max
        z3 = np.array([[limit, -limit]], dtype=np.float32)
        with np.errstate(over="raise"):
            self._assert_bits(apply_loop_cd_logits(z3, -z3), z3)
            z3 = np.full((1, 2), 2e38, dtype=np.float32)
            out = apply_loop_cd_logits(z3, -z3, omega_max=0.1)
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(out, 2.4e38, rtol=1e-7, atol=0.0)

    def test_adaptive_contrast_preserves_small_softmax_tail(self):
        for gap, expected in ((50.0, [3.8574995e16, 3.8574995e16]), (120.0, [1.5335296e-14, -120.0])):
            with self.subTest(gap=gap):
                z3 = np.array([[0.0, -gap]], dtype=np.float32)
                z1 = np.full_like(z3, -2e38)
                out = apply_loop_cd_logits(z3, z1, omega_max=0.5)
                self.assertTrue(np.isfinite(out).all())
                np.testing.assert_allclose(out, [expected], rtol=1e-6, atol=0.0)

    def test_fixed_strength_preserves_controls_inactive_rows_and_inputs(self):
        z3 = np.array([[-0.0, 2.0, -0.0, -4.0], [-0.0, 1.0, 2.0, 3.0]], dtype=np.float32)
        z1 = np.array([[1.0, 1.0, 1.0, 1.0], [np.nan, 0.0, 0.0, 0.0]], dtype=np.float32)
        orig_z3, orig_z1 = z3.copy(), z1.copy()
        out = apply_loop_cd_logits(
            z3, z1, omega_max=0.25, adaptive=False, control_ids={0, 2, 4}, active_mask=[True, False]
        )
        self._assert_bits(out, np.array([[-0.0, 2.25, -0.0, -5.25], [-0.0, 1.0, 2.0, 3.0]], dtype=np.float32))
        self._assert_bits(z3, orig_z3)
        self._assert_bits(z1, orig_z1)
        self.assertFalse(np.shares_memory(out, z3))
        self.assertFalse(np.shares_memory(out, z1))

    def test_mixed_integer_control_ids(self):
        z3 = np.zeros((1, 4), dtype=np.float32)
        z1 = np.ones_like(z3)
        for controls, expected in (
            ([1, np.uint64(2), np.int32(0), np.uint64(2**64 - 1)], [0.0, 0.0, 0.0, -0.5]),
            ([np.int32(3)], [-0.5, -0.5, -0.5, 0.0]),
        ):
            with self.subTest(controls=controls):
                out = apply_loop_cd_logits(z3, z1, control_ids=controls)
                self._assert_bits(out, np.array([expected], dtype=np.float32))

    def test_off_zero_and_all_inactive_skip_coda(self):
        target, _ = build_mini_inkling2_and_dspark()
        tokens = [3, 5, 7]
        baseline_cache = Inkling2Cache.empty(target.config)
        baseline = target.step_prefill(tokens, baseline_cache)
        for kwargs in (
            dict(loop_cd_mode="off", loop_cd_omega=0.5),
            dict(loop_cd_mode="logits", loop_cd_omega=0.0),
            dict(loop_cd_mode="logits", loop_cd_omega=0.5, loop_cd_active_mask=[False] * 3),
        ):
            with self.subTest(**kwargs):
                cache = Inkling2Cache.empty(target.config)
                with patch.object(VisitCache, "clone") as clone, patch.object(target, "_run_coda_logits") as coda:
                    out = target.step_prefill(tokens, cache, **kwargs)
                clone.assert_not_called()
                coda.assert_not_called()
                self._assert_bits(out.logits, baseline.logits)
                self._assert_cache_bits(cache, baseline_cache)

    def test_uncached_prefill_with_and_without_coda_layers(self):
        tokens = [2, 5, 8]
        for layers in (4, 6):
            with self.subTest(layers=layers):
                target, _ = build_mini_inkling2_and_dspark(num_hidden_layers=layers, num_passes=2)
                first_pass = Inkling2Model(
                    replace(target.config, loop_config=replace(target.config.loop_config, num_passes=1)),
                    target.weights,
                )
                z1 = first_pass.step_prefill(tokens).logits
                z3 = target.step_prefill(tokens).logits
                guided = target.step_prefill(
                    tokens, loop_cd_mode="logits", loop_cd_omega=0.5, loop_cd_adaptive=False
                )
                self.assertFalse(np.array_equal(z3, z1))
                self._assert_bits(guided.logits, apply_loop_cd_logits(z3, z1, adaptive=False))

    def test_cached_sequence_with_mixed_verify_mask_and_rollback(self):
        target, _ = build_mini_inkling2_and_dspark(
            seed=11, num_hidden_layers=24, core_start=6, core_end=18, n_layers_per_attn_res_block=6
        )
        cfg = target.config
        first_pass = Inkling2Model(replace(cfg, loop_config=replace(cfg.loop_config, num_passes=1)), target.weights)
        baseline_cache = Inkling2Cache.empty(cfg)
        guided_cache = Inkling2Cache.empty(cfg)
        self.assertEqual(len(guided_cache.visits), 48)
        options = dict(loop_cd_mode="logits", loop_cd_omega=0.5, loop_cd_control_ids=[1, np.uint64(2), np.int32(0)])
        target.step_prefill([1, 2, 3, 4], baseline_cache)
        target.step_prefill([1, 2, 3, 4], guided_cache, **options)
        self._assert_cache_bits(guided_cache, baseline_cache)
        target.step_decode(5, baseline_cache)
        target.step_decode(5, guided_cache, **options)
        self._assert_cache_bits(guided_cache, baseline_cache)

        tokens = [6, 7, 8, 9]
        active_mask = [False, False, True, True]
        taps = [48, 42, 18, 1, 47]
        pre_step_visits = baseline_cache.clone().visits
        one_pass_cache = Inkling2Cache(pre_step_visits[:18] + pre_step_visits[42:])
        z1 = first_pass.step_prefill(tokens, one_pass_cache).logits
        baseline, baseline_txn = target.step_speculative_verify(tokens, baseline_cache, taps)
        with patch.object(VisitCache, "clone", autospec=True, side_effect=VisitCache.clone) as clone:
            guided, guided_txn = target.step_speculative_verify(
                tokens, guided_cache, taps, loop_cd_active_mask=active_mask, **options
            )
        self.assertEqual(clone.call_count, 6)
        for call, visit in zip(clone.call_args_list, guided_cache.visits[42:]):
            self.assertIs(call.args[0], visit)
        expected = apply_loop_cd_logits(
            baseline.logits, z1, control_ids=options["loop_cd_control_ids"], active_mask=active_mask
        )
        self._assert_bits(guided.logits[:2], baseline.logits[:2])
        self._assert_bits(guided.logits[2:], expected[2:])
        self.assertFalse(np.array_equal(guided.logits[2:], baseline.logits[2:]))
        self._assert_bits(guided.pre_norm, baseline.pre_norm)
        self._assert_bits(guided.normalized, baseline.normalized)
        self.assertEqual(len(guided.captures), len(taps))
        for a, b in zip(guided.captures, baseline.captures):
            self._assert_bits(a, b)
        self._assert_cache_bits(guided_cache, baseline_cache)

        self.assertEqual(guided_txn.num_tokens, baseline_txn.num_tokens)
        self.assertEqual(len(guided_txn.visits), 48)
        for a, b in zip(guided_txn.visits, baseline_txn.visits):
            self.assertEqual(a.prev_offset, b.prev_offset)
            for field in ("prev_k", "prev_v", "new_k", "new_v"):
                self._assert_bits(getattr(a, field), getattr(b, field))
            self.assertEqual(len(a.conv_windows), 4)
            for a_window, b_window in zip(a.conv_windows, b.conv_windows):
                self._assert_bits(a_window, b_window)

        target.rollback(baseline_cache, baseline_txn, accepted=2)
        target.rollback(guided_cache, guided_txn, accepted=2)
        self._assert_cache_bits(guided_cache, baseline_cache)
        target.step_decode(10, baseline_cache)
        target.step_decode(10, guided_cache, **options)
        self._assert_cache_bits(guided_cache, baseline_cache)

    def test_invalid_loop_cd_arguments_preserve_all_visit_caches(self):
        target, _ = build_mini_inkling2_and_dspark(
            num_hidden_layers=24, core_start=6, core_end=18, n_layers_per_attn_res_block=6
        )
        before = Inkling2Cache.empty(target.config)
        target.step_prefill([1, 2, 3, 4], before)
        self.assertEqual(len(before.visits), 48)
        z3 = np.zeros((2, 3), dtype=np.float32)

        for invalid_id in (1.0, True, np.bool_(True), -1, "1", np.timedelta64(1, "ns"), np.timedelta64(1, "s")):
            controls = [invalid_id]
            for omega, mask in ((0.5, None), (0.0, None), (0.5, [False, False])):
                with self.subTest(controls=controls, omega=omega, mask=mask):
                    cache = before.clone()
                    with self.assertRaisesRegex(ValueError, "control_ids"):
                        target.step_speculative_verify(
                            [5, 6], cache, loop_cd_mode="logits", loop_cd_control_ids=controls,
                            loop_cd_omega=omega, loop_cd_active_mask=mask,
                        )
                    self._assert_cache_bits(cache, before)
                    with self.assertRaisesRegex(ValueError, "control_ids"):
                        apply_loop_cd_logits(z3, z3, control_ids=controls, omega_max=omega, active_mask=mask)

        for omega in (1e39, True, np.bool_(False), -0.1, float("nan"), "0.5", None, np.timedelta64(1, "ns")):
            with self.subTest(omega=omega), np.errstate(invalid="raise", over="raise"):
                cache = before.clone()
                with self.assertRaisesRegex(ValueError, "loop_cd_omega"):
                    target.step_speculative_verify([5, 6], cache, loop_cd_mode="logits", loop_cd_omega=omega)
                self._assert_cache_bits(cache, before)
                with self.assertRaisesRegex(ValueError, "omega_max"):
                    apply_loop_cd_logits(z3, z3, omega_max=omega)

    def test_invalid_loop_cd_arguments(self):
        z3 = np.zeros((2, 3), dtype=np.float32)
        for malformed in (z3[0], z3[:, :2]):
            with self.assertRaisesRegex(ValueError, "matching 2D shapes"):
                apply_loop_cd_logits(z3, malformed)
        with self.assertRaisesRegex(ValueError, "matching 2D shapes"):
            apply_loop_cd_logits(z3[0], z3[0])
        with self.assertRaisesRegex(ValueError, "active_mask length"):
            apply_loop_cd_logits(z3, z3, active_mask=[True])

        target, _ = build_mini_inkling2_and_dspark()
        cache = Inkling2Cache.empty(target.config)
        with self.assertRaisesRegex(ValueError, "loop_cd_mode"):
            target.step_prefill([1], loop_cd_mode="bogus")
        for omega in (-0.5, float("nan"), float("inf")):
            with self.subTest(omega=omega):
                with self.assertRaisesRegex(ValueError, "omega_max"):
                    apply_loop_cd_logits(z3, z3, omega_max=omega)
                with self.assertRaisesRegex(ValueError, "loop_cd_omega"):
                    target.step_decode(1, cache, loop_cd_mode="logits", loop_cd_omega=omega)
        with self.assertRaisesRegex(ValueError, "loop_cd_active_mask length"):
            target.step_decode(1, cache, loop_cd_mode="logits", loop_cd_active_mask=[True, True])
        with self.assertRaisesRegex(ValueError, "loop_cd_active_mask length"):
            target.step_speculative_verify([1, 2], cache, loop_cd_mode="logits", loop_cd_active_mask=[False])
        for loop in (None, replace(target.config.loop_config, num_passes=1)):
            model = Inkling2Model(replace(target.config, loop_config=loop), target.weights)
            with self.assertRaisesRegex(ValueError, "at least two loop passes"):
                model.step_prefill([1], loop_cd_mode="logits")
        self.assertTrue(all(visit.offset == 0 for visit in cache.visits))


class Inkling2EndToEndTest(unittest.TestCase):
    def _assert_caches_close(self, c1: Inkling2Cache, c2: Inkling2Cache, atol: float = 1e-5):
        self.assertEqual(len(c1.visits), len(c2.visits))
        for v1, v2 in zip(c1.visits, c2.visits, strict=True):
            self.assertEqual(v1.offset, v2.offset)
            np.testing.assert_allclose(v1.k, v2.k, atol=atol, rtol=0)
            np.testing.assert_allclose(v1.v, v2.v, atol=atol, rtol=0)
            for s1, s2 in zip(v1.conv_states, v2.conv_states, strict=True):
                np.testing.assert_allclose(s1, s2, atol=atol, rtol=0)

    def test_prefill_chunked_sequential_and_speculative_rollback_all_accepted(self):
        target, dspark = build_mini_inkling2_and_dspark(seed=42)
        taps = list(dspark.config.target_layer_ids)
        # 10 prefill tokens + 8 verify tokens -> exercises SWA wrap (win=6), rel_extent (8), tau>1 (floor=4).
        prefill_tokens = [3, 17, 5, 29, 11, 0, 22, 8, 35, 14]
        verify_tokens = [6, 19, 2, 31, 9, 25, 12, 4]
        followup_token = 27

        # Full prefill
        full_cache = Inkling2Cache.empty(target.config)
        full_out = target.step_prefill(prefill_tokens, full_cache, capture_layer_ids=taps)
        self.assertEqual(full_out.logits.shape, (10, target.config.unpadded_vocab_size))
        self.assertEqual(len(full_out.captures), 4)
        self.assertTrue(np.all(np.isfinite(full_out.logits)))
        self.assertLessEqual(float(np.max(np.abs(full_out.logits))), target.config.final_logit_softcapping)

        # Chunked prefill [3, 4, 3]
        chunk_cache = Inkling2Cache.empty(target.config)
        chunk_outs = [
            target.step_prefill(prefill_tokens[:3], chunk_cache, capture_layer_ids=taps),
            target.step_prefill(prefill_tokens[3:7], chunk_cache, capture_layer_ids=taps),
            target.step_prefill(prefill_tokens[7:], chunk_cache, capture_layer_ids=taps),
        ]
        chunk_logits = np.concatenate([o.logits for o in chunk_outs], axis=0)
        np.testing.assert_allclose(chunk_logits, full_out.logits, atol=1e-5, rtol=0)
        for tap_idx in range(len(taps)):
            chunk_tap = np.concatenate([o.captures[tap_idx] for o in chunk_outs], axis=0)
            np.testing.assert_allclose(chunk_tap, full_out.captures[tap_idx], atol=1e-5, rtol=0)
        self._assert_caches_close(chunk_cache, full_cache)

        # Token-by-token decode
        seq_cache = Inkling2Cache.empty(target.config)
        seq_logits = []
        for tok in prefill_tokens:
            out = target.step_decode(tok, seq_cache)
            seq_logits.append(out.logits)
        np.testing.assert_allclose(np.concatenate(seq_logits, axis=0), full_out.logits, atol=1e-5, rtol=0)
        self._assert_caches_close(seq_cache, full_cache)

        # Speculative verify + rollback for every accepted in 0..=7
        verify_cache = full_cache.clone()
        verify_out, txn = target.step_speculative_verify(verify_tokens, verify_cache, capture_layer_ids=taps)
        self.assertEqual(verify_out.logits.shape, (8, target.config.unpadded_vocab_size))

        for accepted in range(len(verify_tokens)):
            rb_cache = verify_cache.clone()
            target.rollback(rb_cache, txn, accepted)

            # Ground truth: fresh prefix-only forward from full_cache
            prefix_cache = full_cache.clone()
            prefix_out = target.step_prefill(verify_tokens[: accepted + 1], prefix_cache, capture_layer_ids=taps)
            np.testing.assert_allclose(
                verify_out.logits[: accepted + 1], prefix_out.logits, atol=1e-5, rtol=0
            )
            self._assert_caches_close(rb_cache, prefix_cache)

            # Follow-up token decode must match identically after rollback
            rb_next = target.step_decode(followup_token, rb_cache)
            px_next = target.step_decode(followup_token, prefix_cache)
            np.testing.assert_allclose(rb_next.logits, px_next.logits, atol=1e-5, rtol=0)

    def test_dspark_drafting_does_not_cache_block_and_respects_swa(self):
        target, dspark = build_mini_inkling2_and_dspark(seed=99)
        taps = list(dspark.config.target_layer_ids)
        cache = Inkling2Cache.empty(target.config)
        out = target.step_prefill([1, 2, 3, 4, 5, 6, 7, 8], cache, capture_layer_ids=taps)
        hidden_taps = np.stack(out.captures, axis=1)  # [8, 4, H]

        d_cache = DSparkCache.empty(dspark.config)
        anchor = int(np.argmax(out.logits[-1]))
        draft = dspark.draft_block(anchor, hidden_taps, d_cache)
        self.assertEqual(draft.tokens.shape, (7,))
        self.assertEqual(draft.logits.shape, (7, dspark.config.unpadded_vocab_size))
        self.assertTrue(np.all(draft.tokens >= 0))
        self.assertTrue(np.all(draft.tokens < dspark.config.unpadded_vocab_size))
        # Persistent KV holds ONLY target context (8 tokens), truncated to window=6 on local layers [0, 2].
        for i, lc in enumerate(d_cache.layers):
            self.assertEqual(lc.offset, 8)
            if i in dspark.config.local_layer_ids:
                self.assertEqual(lc.k.shape[0], dspark.config.sliding_window_size)
            else:
                self.assertEqual(lc.k.shape[0], 8)

    def test_multi_block_core_and_npz_roundtrip(self):
        target, dspark = build_mini_inkling2_and_dspark(
            seed=11,
            num_hidden_layers=8,
            core_start=2,
            core_end=6,
            num_passes=3,
            n_layers_per_attn_res_block=2,
        )
        self.assertEqual(len(target.config.layer_schedule), 16)
        arrays = {}
        arrays.update(pack_inkling2_to_dict(target))
        arrays.update(pack_dspark_to_dict(dspark))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "roundtrip.npz"
            np.savez(p, **arrays)
            loaded = np.load(p)
            t2 = unpack_inkling2_from_dict(loaded)
            d2 = unpack_dspark_from_dict(loaded, target=t2)
        tokens = [2, 13, 7, 19, 4, 28, 10]
        o1 = target.step_prefill(tokens, Inkling2Cache.empty(target.config), capture_layer_ids=dspark.config.target_layer_ids)
        o2 = t2.step_prefill(tokens, Inkling2Cache.empty(t2.config), capture_layer_ids=d2.config.target_layer_ids)
        np.testing.assert_array_equal(o1.logits, o2.logits)
        dr1 = dspark.draft_block(5, np.stack(o1.captures, axis=1), DSparkCache.empty(dspark.config))
        dr2 = d2.draft_block(5, np.stack(o2.captures, axis=1), DSparkCache.empty(d2.config))
        np.testing.assert_array_equal(dr1.tokens, dr2.tokens)
        np.testing.assert_array_equal(dr1.logits, dr2.logits)

        # Partial block_size < cfg.block_size must match exact prefix of full block_size; block_size=1 returns empty.
        dr_partial = dspark.draft_block(
            5, np.stack(o1.captures, axis=1), DSparkCache.empty(dspark.config), block_size=4
        )
        np.testing.assert_array_equal(dr_partial.tokens, dr1.tokens[:3])
        np.testing.assert_allclose(dr_partial.logits, dr1.logits[:3], atol=0.0, rtol=0.0)
        dr_empty = dspark.draft_block(
            5, np.stack(o1.captures, axis=1), DSparkCache.empty(dspark.config), block_size=1
        )
        self.assertEqual(len(dr_empty.tokens), 0)

    def test_rollback_straddling_swa_window_wrap(self):
        target, _ = build_mini_inkling2_and_dspark(seed=19)
        # sliding_window_size = 6; prefill 4 tokens (unwrapped), then verify 5 tokens (straddling 6 -> 9).
        prefill = [1, 3, 5, 7]
        verify = [9, 11, 13, 15, 17]
        followup = 21
        for accepted in range(len(verify)):
            c_rb = Inkling2Cache.empty(target.config)
            target.step_prefill(prefill, c_rb)
            _, txn = target.step_speculative_verify(verify, c_rb)
            target.rollback(c_rb, txn, accepted=accepted)
            o_rb = target.step_decode(followup, c_rb)

            c_ref = Inkling2Cache.empty(target.config)
            target.step_prefill(prefill + verify[: accepted + 1], c_ref)
            o_ref = target.step_decode(followup, c_ref)
            np.testing.assert_allclose(o_rb.logits, o_ref.logits, atol=0.0, rtol=0.0)

    def test_export_parity_fixture_and_rust_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "parity.npz"
            arrays = export_parity_fixture(p, seed=42)
            self.assertTrue(p.is_file())
            self.assertIn("golden.prefill_logits", arrays)
            self.assertIn("golden.draft1_logits", arrays)
            self.assertIn("golden.rb7.followup_logits", arrays)

        # Also run Rust cross-language parity test portably when cargo is available.
        cargo_candidates = [REPO_ROOT / ".local/cargo/bin/cargo"]
        try:
            common_dir = subprocess.check_output(
                ["git", "rev-parse", "--git-common-dir"],
                cwd=REPO_ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            cargo_candidates.append(
                (REPO_ROOT / common_dir).resolve().parent / ".local/cargo/bin/cargo"
            )
        except Exception:
            pass
        local_cargo = next((c for c in cargo_candidates if c.is_file()), None)
        if local_cargo is not None:
            local_root = local_cargo.parents[2]
            env = os.environ.copy()
            env["RUSTUP_HOME"] = str(local_root / "rustup")
            env["CARGO_HOME"] = str(local_root / "cargo")
            env["PATH"] = f"{local_cargo.parent}:{env.get('PATH', '')}"
            proc = subprocess.run(
                [
                    str(local_cargo),
                    "test",
                    "--manifest-path",
                    str(REPO_ROOT / "runtime/Cargo.toml"),
                    "--offline",
                    "reference::inkling2::tests::",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=f"Rust parity failed:\n{proc.stdout}\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
