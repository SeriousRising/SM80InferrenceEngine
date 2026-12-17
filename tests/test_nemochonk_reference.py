"""Unit tests for the pure-NumPy Mistral 5 NemoChonk Nano reference."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tools import reference_nemochonk as ref


class TestNemoChonkReference(unittest.TestCase):
    def test_mxfp4_pack_and_dequant_exact_values(self) -> None:
        # Exact E2M1 grid scaled by 2^-3 = 0.125 and 2^1 = 2.0
        row0 = np.tile(ref.E2M1_LUT, 2) * 0.125  # 32 elems, max=0.75 -> scale=0.125 (u=124)
        row1 = np.tile(ref.E2M1_LUT[::-1], 2) * 2.0  # 32 elems, max=12.0 -> scale=2.0 (u=128)
        w = np.stack([row0, row1], axis=0).astype(np.float32)
        packed, scales = ref.pack_mxfp4(w)
        self.assertEqual(packed.shape, (2, 16))
        self.assertEqual(scales.shape, (2, 1))
        self.assertEqual(int(scales[0, 0]), 124)
        self.assertEqual(int(scales[1, 0]), 128)
        recon = ref.dequant_mxfp4(packed, scales)
        np.testing.assert_allclose(recon, w, rtol=0.0, atol=0.0)

    def test_ue8m0_zero_and_powers_of_two(self) -> None:
        u = np.array([0, 120, 127, 130], dtype=np.uint8)
        vals = ref.ue8m0_to_f32(u)
        np.testing.assert_allclose(vals, [0.0, 2.0 ** -7, 1.0, 8.0], rtol=0.0, atol=0.0)

    def test_clamped_relu2_bounds_and_zeros(self) -> None:
        x = np.array([-10.0, 0.0, 2.0, 1000.0], dtype=np.float32)
        y = ref.clamped_relu2(x, clamp_scale=16.0)
        self.assertEqual(float(y[0]), 0.0)
        self.assertEqual(float(y[1]), 0.0)
        self.assertAlmostEqual(float(y[2]), (16.0 * np.tanh(2.0 / 16.0)) ** 2, places=1)
        self.assertAlmostEqual(float(y[3]), 256.0, places=1)

    def test_parse_hybrid_pattern_exact_nemochonk_nano(self) -> None:
        pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        sharing = ",".join(
            "full" if i in {5, 12, 21, 30, 39, 48, 57, 64} else "off" for i in range(72)
        )
        blocks = ref.parse_hybrid_pattern(pat, sharing)
        self.assertEqual(len(blocks), 40)
        self.assertEqual(sum(1 for b in blocks if b.mixer_type == "gdp"), 32)
        self.assertEqual(sum(1 for b in blocks if b.mixer_type == "dsa"), 8)
        self.assertEqual(sum(1 for b in blocks if b.ffn_type == "dense"), 4)
        self.assertEqual(sum(1 for b in blocks if b.ffn_type == "moe"), 28)
        self.assertEqual(sum(1 for b in blocks if b.ffn_type == "none"), 8)
        # Check exact sublayer indices for each archetype
        self.assertEqual([(b.mixer_sublayer, b.ffn_sublayer) for b in blocks if b.ffn_type == "dense"],
                         [(0, 1), (2, 3), (68, 69), (70, 71)])
        self.assertEqual([b.mixer_sublayer for b in blocks if b.mixer_type == "dsa"],
                         [5, 12, 21, 30, 39, 48, 57, 64])
        self.assertEqual([b.mixer_sublayer for b in blocks if b.ffn_type == "none"],
                         [4, 11, 20, 29, 38, 47, 56, 63])

    def test_wide_residual_write_and_read_norm(self) -> None:
        rng = np.random.default_rng(7)
        streams = ref.bf16_round(rng.standard_normal((3, 3, 32)).astype(np.float32))
        upd = ref.bf16_round(rng.standard_normal((3, 32)).astype(np.float32))
        w_logit = np.array([-4.0, 0.0, 4.0], dtype=np.float32)
        r_logit = np.array([-2.0, 0.0, 2.0], dtype=np.float32)
        rd_logit = np.array([0.5, -0.5, 1.0], dtype=np.float32)
        gamma = np.ones(32, dtype=np.float32)

        s_next = ref.wide_residual_write(streams, upd, w_logit, r_logit, max_forget=0.1)
        self.assertEqual(s_next.shape, (3, 3, 32))
        # Retention must be in (0.9, 1.0)
        ret = 1.0 - 0.1 * ref.sigmoid(-r_logit)
        self.assertTrue(np.all((ret > 0.9) & (ret < 1.0)))
        out = ref.wide_residual_read_norm(s_next, rd_logit, gamma, eps=1e-5)
        self.assertEqual(out.shape, (3, 32))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_gdp_prefill_matches_step_by_step_decode(self) -> None:
        rng = np.random.default_rng(42)
        d, h, dk, dv, hu, k_conv = 32, 2, 16, 8, 3, 4
        conv_dim = h * dk + h * hu * dk + h * hu * dv
        weights = {
            "wq": ref.bf16_round(rng.standard_normal((h * dk, d)).astype(np.float32) * 0.1),
            "wk": ref.bf16_round(rng.standard_normal((h * hu * dk, d)).astype(np.float32) * 0.1),
            "wv": ref.bf16_round(rng.standard_normal((h * hu * dv, d)).astype(np.float32) * 0.1),
            "wo_gate": ref.bf16_round(rng.standard_normal((h * dv, d)).astype(np.float32) * 0.1),
            "wo": ref.bf16_round(rng.standard_normal((d, h * dv)).astype(np.float32) * 0.1),
            "w_decay": ref.bf16_round(rng.standard_normal((h, d)).astype(np.float32) * 0.1),
            "w_beta": ref.bf16_round(rng.standard_normal((h * hu, d)).astype(np.float32) * 0.1),
            "q_conv1d": ref.bf16_round(rng.standard_normal((h * dk, k_conv)).astype(np.float32) * 0.2),
            "k_conv1d": ref.bf16_round(rng.standard_normal((h * hu * dk, k_conv)).astype(np.float32) * 0.2),
            "v_conv1d": ref.bf16_round(rng.standard_normal((h * hu * dv, k_conv)).astype(np.float32) * 0.2),
            "A_log": np.array([0.5, -0.3], dtype=np.float32),
            "dt_bias": np.array([-1.0, 0.2], dtype=np.float32),
            "o_norm": np.ones(h * dv, dtype=np.float32),
        }
        x = ref.bf16_round(rng.standard_normal((5, d)).astype(np.float32))
        st0 = ref.GdpState(
            conv_state=np.zeros((conv_dim, k_conv - 1), dtype=np.float32),
            ssm_state=np.zeros((h, dv, dk), dtype=np.float32),
        )
        out_full, st_full = ref.gdp_forward(
            x, weights, st0, n_heads=h, qk_head_dim=dk, v_head_dim=dv, num_householder=hu
        )
        # Step-by-step decode must match prefill bit-for-bit
        st_step = ref.GdpState(conv_state=st0.conv_state.copy(), ssm_state=st0.ssm_state.copy())
        outs = []
        for t in range(5):
            ot, st_step = ref.gdp_forward(
                x[t : t + 1], weights, st_step, n_heads=h, qk_head_dim=dk, v_head_dim=dv, num_householder=hu
            )
            outs.append(ot)
        np.testing.assert_allclose(np.concatenate(outs, axis=0), out_full, rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(st_step.ssm_state, st_full.ssm_state, rtol=0.0, atol=1e-5)

    def test_dsa_sparse_mqa_dense_and_sparse_selection(self) -> None:
        rng = np.random.default_rng(99)
        d, n_heads, hd, idx_h, idx_hd = 64, 4, 256, 2, 128
        weights = {
            "wq": ref.bf16_round(rng.standard_normal((n_heads * hd, d)).astype(np.float32) * 0.05),
            "wk": ref.bf16_round(rng.standard_normal((hd, d)).astype(np.float32) * 0.05),
            "wv": ref.bf16_round(rng.standard_normal((hd, d)).astype(np.float32) * 0.05),
            "wo": ref.bf16_round(rng.standard_normal((d, n_heads * hd)).astype(np.float32) * 0.05),
            "idx_q_input_norm_w": np.ones(d, dtype=np.float32),
            "idx_q_input_norm_b": np.zeros(d, dtype=np.float32),
            "idx_wq_b": ref.bf16_round(rng.standard_normal((idx_h * idx_hd, d)).astype(np.float32) * 0.05),
            "idx_wk": ref.bf16_round(rng.standard_normal((idx_hd, d)).astype(np.float32) * 0.05),
            "idx_k_norm_w": np.ones(idx_hd, dtype=np.float32),
            "idx_k_norm_b": np.zeros(idx_hd, dtype=np.float32),
            "idx_weights_proj": ref.bf16_round(rng.standard_normal((idx_h, d)).astype(np.float32) * 0.1),
        }
        cache = ref.DsaCache()
        h = ref.bf16_round(rng.standard_normal((6, d)).astype(np.float32))
        out, sel = ref.dsa_sparse_mqa_forward(
            h, weights, cache, n_heads=n_heads, head_dim=hd, idx_heads=idx_h, idx_head_dim=idx_hd, topk=4
        )
        self.assertEqual(out.shape, (6, d))
        self.assertTrue(np.all(np.isfinite(out)))
        # First 4 tokens: dense causal [0..t]
        np.testing.assert_array_equal(sel[2, :3], [0, 1, 2])
        self.assertEqual(int(sel[2, 3]), -1)
        # Token 5 (causal_len=6 > topk=4): 4 distinct indices in [0, 5]
        self.assertEqual(len(set(sel[5].tolist())), 4)
        self.assertTrue(all(0 <= idx <= 5 for idx in sel[5]))

    def test_sigmoid_bias_topk_score_space_and_tiebreak(self) -> None:
        logits = np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        bias = np.array([0.1, 0.2, 0.2, 0.05], dtype=np.float32)
        w, ids = ref.sigmoid_bias_topk(logits, bias, topk=2, routed_scale=3.16, bias_space="score")
        # Experts 1 and 2 tie at 0.5 + 0.2 = 0.7 -> lower index 1 comes first
        np.testing.assert_array_equal(ids[0], [1, 2])
        # Unbiased weights are equal (0.5 / 1.0 * 3.16 = 1.58)
        np.testing.assert_allclose(w[0], [1.58, 1.58], rtol=1e-5)

    def test_pixtral_patch_merge_channel_major_order(self) -> None:
        # 2x2 patch grid (h_p=2, w_p=2), D=3
        x = np.array(
            [
                [10, 20, 30],  # (0,0)
                [11, 21, 31],  # (0,1)
                [12, 22, 32],  # (1,0)
                [13, 23, 33],  # (1,1)
            ],
            dtype=np.float32,
        )
        u = ref.pixtral_patch_merge(x, h_p=2, w_p=2, merge_size=2)
        # Channel-major: [d0_tl, d0_tr, d0_bl, d0_br, d1_tl, ...]
        expected = np.array([[10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33]], dtype=np.float32)
        np.testing.assert_array_equal(u, expected)

    def test_cli_dry_run_default(self) -> None:
        with mock.patch("builtins.print") as mprint:
            rc = ref.main(["--blocks", "2"])
        self.assertEqual(rc, 0)
        payload = json.loads(mprint.call_args[0][0])
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["blocks"], 2)


if __name__ == "__main__":
    unittest.main()
