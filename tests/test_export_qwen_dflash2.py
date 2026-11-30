import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

try:
    import torch
    from safetensors.torch import save_file
    import export_qwen_dflash2 as E
except ImportError:  # system python without torch; run with a torch environment
    torch = None

H, NH, NKV, HD, INTER, L, TAPS, GROUP, BLOCK, RANK, K, V, WIN = (
    32,
    4,
    2,
    8,
    48,
    2,
    2,
    4,
    4,
    8,
    4,
    50,
    6,
)
CONFIG = {
    "hidden_size": H,
    "num_attention_heads": NH,
    "num_key_value_heads": NKV,
    "head_dim": HD,
    "intermediate_size": INTER,
    "num_hidden_layers": L,
    "rms_norm_eps": 1e-6,
    "vocab_size": V,
    "is_causal": False,
    "sliding_window": WIN,
    "layer_types": ["sliding_attention", "full_attention"],
    "rope_parameters": {"rope_theta": 10000, "rope_type": "default"},
    "dflash_config": {
        "block_size": BLOCK,
        "conv_group_size": GROUP,
        "conv_kernel_size": TAPS,
        "mask_token_id": V - 1,
        "selector_rank": RANK,
        "selector_top_k": K,
        "target_layer_ids": [1, 2, 3],
    },
}


def make_weights(seed=0, dtype=None, config=CONFIG):
    g = torch.Generator().manual_seed(seed)
    w = {
        n: torch.randn(s, generator=g) * (0.3 if len(s) > 1 else 1.0)
        + (1.0 if len(s) == 1 else 0.0)
        for n, s in E.expected_shapes(config).items()
    }
    vocab_shape = (config["vocab_size"], config["hidden_size"])
    w["embed_tokens.weight"] = torch.randn(vocab_shape, generator=g)
    w["lm_head.weight"] = torch.randn(vocab_shape, generator=g)
    return {k: t.to(dtype) for k, t in w.items()} if dtype else w


# ---- independent per-request, per-row float64 reference (vLLM structure, python loops) ----
def r_rms(x, w):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6) * w


def r_rope(x, pos):  # x [heads, hd]
    half = HD // 2
    out = x.clone()
    for i in range(half):
        a = pos * 10000.0 ** (-2 * i / HD)
        out[:, i] = x[:, i] * math.cos(a) - x[:, i + half] * math.sin(a)
        out[:, i + half] = x[:, i + half] * math.cos(a) + x[:, i] * math.sin(a)
    return out


def r_conv(x, delta, base):  # x [S, H]; delta [S, taps, H/GROUP]; zero before block start
    out = torch.zeros_like(x)
    for s in range(x.shape[0]):
        for t in range(TAPS):
            if s - t < 0:
                continue
            for c in range(H):
                out[s, c] += (base[t, c] + delta[s, t, c // GROUP]) * x[s - t, c]
    return out


def r_project(w, feats, pos):
    x = torch.stack([r_rms(f @ w["fc.weight"].T, w["hidden_norm.weight"]) for f in feats])
    ks, vs = [], []
    for n in range(L):
        k = torch.stack(
            [
                r_rope(
                    r_rms(
                        (x[i] @ w[f"layers.{n}.self_attn.k_proj.weight"].T).view(NKV, HD),
                        w[f"layers.{n}.self_attn.k_norm.weight"],
                    ),
                    pos[i],
                )
                for i in range(len(pos))
            ]
        )
        ks.append(k)
        vs.append((x @ w[f"layers.{n}.self_attn.v_proj.weight"].T).view(-1, NKV, HD))
    return torch.stack(ks), torch.stack(vs)


def r_draft(w, anchor, pos, ck, cv):  # ck/cv [L, n, NKV, HD] unpadded; pos list of BLOCK ints
    n = ck.shape[1]
    cpos = [pos[0] - n + j for j in range(n)]
    ids = [anchor] + [V - 1] * (BLOCK - 1)
    res = w["embed_tokens.weight"][ids]
    h = torch.zeros_like(res)
    windows = [WIN, 0]
    for li in range(L):
        p = f"layers.{li}."
        res = res + h
        x = torch.stack([r_rms(r, w[p + "input_layernorm.weight"]) for r in res])
        co = (x @ w[p + "attention_conv.kernel_projection.weight"].T).view(BLOCK, 2, TAPS, -1)
        x = r_conv(x, co[:, 0], w[p + "attention_conv.base_kernel"][0])
        q = (x @ w[p + "self_attn.q_proj.weight"].T).view(BLOCK, NH, HD)
        k = (x @ w[p + "self_attn.k_proj.weight"].T).view(BLOCK, NKV, HD)
        v = (x @ w[p + "self_attn.v_proj.weight"].T).view(BLOCK, NKV, HD)
        q = torch.stack(
            [r_rope(r_rms(q[i], w[p + "self_attn.q_norm.weight"]), pos[i]) for i in range(BLOCK)]
        )
        k = torch.stack(
            [r_rope(r_rms(k[i], w[p + "self_attn.k_norm.weight"]), pos[i]) for i in range(BLOCK)]
        )
        keys = [(cpos[j], ck[li, j], cv[li, j]) for j in range(n)] + [
            (pos[j], k[j], v[j]) for j in range(BLOCK)
        ]
        att = torch.zeros(BLOCK, NH, HD, dtype=x.dtype)
        for i in range(BLOCK):
            vis = [
                (kp, kk, vv)
                for kp, kk, vv in keys
                if windows[li] == 0 or abs(kp - pos[i]) < windows[li]
            ]
            for hh in range(NH):
                sc = torch.stack(
                    [q[i, hh] @ kk[hh // (NH // NKV)] for _, kk, _ in vis]
                ) / math.sqrt(HD)
                pr = torch.softmax(sc, 0)
                att[i, hh] = sum(pr[j] * vis[j][2][hh // (NH // NKV)] for j in range(len(vis)))
        o = att.reshape(BLOCK, NH * HD) @ w[p + "self_attn.o_proj.weight"].T
        o = r_conv(o, co[:, 1], w[p + "attention_conv.base_kernel"][1])
        res = res + o
        x = torch.stack([r_rms(r, w[p + "post_attention_layernorm.weight"]) for r in res])
        co = (x @ w[p + "mlp_conv.kernel_projection.weight"].T).view(BLOCK, 2, TAPS, -1)
        x = r_conv(x, co[:, 0], w[p + "mlp_conv.base_kernel"][0])
        x = (
            torch.nn.functional.silu(x @ w[p + "mlp.gate_proj.weight"].T)
            * (x @ w[p + "mlp.up_proj.weight"].T)
        ) @ w[p + "mlp.down_proj.weight"].T
        h = r_conv(x, co[:, 1], w[p + "mlp_conv.base_kernel"][1])
    hid = torch.stack([r_rms(r, w["norm.weight"]) for r in (res + h)])[1:]
    out, prev = [], 0
    cands = []
    for s in range(BLOCK - 1):
        top = torch.topk(hid[s] @ w["lm_head.weight"].T, K)
        cands.append(top)
    hp = hid @ w["candidate_selector.hidden_projection.weight"].T
    for s in range(BLOCK - 1):
        vals, cid = cands[s]
        pid = anchor if s == 0 else int(cands[s - 1][1][prev])
        pred = w["candidate_selector.predecessor_codebook"][pid]
        sc = torch.stack(
            [
                vals[c] + (pred * hp[s]) @ w["candidate_selector.successor_codebook"][int(cid[c])]
                for c in range(K)
            ]
        )
        prev = int(sc.argmax())
        out.append(int(cid[prev]))
    return out


def padded_batch(w64, lens, T, seed=1):
    g = torch.Generator().manual_seed(seed)
    B = len(lens)
    keys = torch.randn(
        L, B, T, NKV, HD, generator=g, dtype=torch.float64
    )  # padding slots stay random garbage
    vals = torch.randn(L, B, T, NKV, HD, generator=g, dtype=torch.float64)
    valid = torch.zeros(B, T, dtype=torch.bool)
    for b, n in enumerate(lens):
        valid[b, :n] = True
    anchors = torch.tensor([3, 17, 41][:B])
    p0 = torch.tensor([lens[b] + [0, 5, 9][b] for b in range(B)])
    positions = p0[:, None] + torch.arange(BLOCK)
    return anchors, positions, keys, vals, valid


@unittest.skipIf(torch is None, "torch/safetensors not installed")
class DFlash2Export(unittest.TestCase):
    def setUp(self):
        self.w = {k: t.double() for k, t in make_weights().items()}
        self.mod = E.DFlash2Draft(self.w, E.module_config(CONFIG)).eval()

    def test_project_matches_reference(self):
        g = torch.Generator().manual_seed(5)
        feats = torch.randn(7, 3 * H, generator=g, dtype=torch.float64)
        pos = torch.tensor([0, 1, 2, 10, 11, 300, 301])
        k, v = self.mod.project(feats, pos)
        rk, rv = r_project(self.w, feats, pos.tolist())
        self.assertEqual(tuple(k.shape), (L, 7, NKV, HD))
        torch.testing.assert_close(k, rk, atol=1e-5, rtol=1e-5)  # float32 rope angles at pos 300
        torch.testing.assert_close(v, rv, atol=1e-5, rtol=1e-5)

    def test_forward_matches_reference_with_padding_and_swa(self):
        lens = [5, 12, 1]  # 12 > WIN exercises per-position window masks; T pads right with garbage
        a, p, k, v, valid = padded_batch(self.w, lens, T=14)
        out = self.mod(a, p, k, v, valid)
        self.assertEqual((out.dtype, tuple(out.shape)), (torch.int64, (3, BLOCK - 1)))
        for b, n in enumerate(lens):
            ref = r_draft(self.w, int(a[b]), p[b].tolist(), k[:, b, :n], v[:, b, :n])
            self.assertEqual(out[b].tolist(), ref, f"request {b}")

    def test_padding_and_batch_composition_do_not_change_rows(self):
        lens = [5, 12, 1]
        a, p, k, v, valid = padded_batch(self.w, lens, T=14)
        full = self.mod(a, p, k, v, valid)
        solo = self.mod(a[1:2], p[1:2], k[:, 1:2, :12], v[:, 1:2, :12], valid[1:2, :12])
        self.assertEqual(full[1].tolist(), solo[0].tolist())
        wide = self.mod(
            a,
            p,
            torch.nn.functional.pad(k, (0, 0, 0, 0, 0, 9)),
            torch.nn.functional.pad(v, (0, 0, 0, 0, 0, 9)),
            torch.nn.functional.pad(valid, (0, 9)),
        )
        self.assertTrue(torch.equal(full, wide))

    def test_grouped_ragged_scores_match_unpadded_requests(self):
        grouped = E.DFlash2Draft(self.w, E.module_config(CONFIG, grouped_attention=True))
        lens = [0, 12, 3]
        a, p, k, v, valid = padded_batch(self.w, lens, T=14)
        # Include future block keys on either side of the strict sliding-window boundary.
        p = p[:, :1] + torch.tensor([0, 1, WIN, WIN + 1])
        cand, scores = grouped.forward_scores(a, p, k, v, valid)
        ids = grouped(a, p, k, v, valid)
        for row, n in enumerate(lens):
            with self.subTest(row=row):
                r = slice(row, row + 1)
                args = a[r], p[r], k[:, r, :n], v[:, r, :n], valid[r, :n]
                solo_cand, solo_scores = self.mod.forward_scores(*args)
                self.assertTrue(torch.equal(cand[r], solo_cand))
                torch.testing.assert_close(scores[r], solo_scores)
                ref = r_draft(self.w, int(a[row]), p[row].tolist(), k[:, row, :n], v[:, row, :n])
                self.assertEqual(ids[row].tolist(), ref)

    def test_scores_shape_and_walk(self):
        a, p, k, v, valid = padded_batch(self.w, [4], T=4)
        cand, sc = self.mod.forward_scores(a, p, k, v, valid)
        self.assertEqual(
            (tuple(cand.shape), tuple(sc.shape)), ((1, BLOCK - 1, K), (1, BLOCK - 1, K, K))
        )
        prev, ids = 0, []
        for s in range(BLOCK - 1):
            prev = int(sc[0, s, prev].argmax())
            ids.append(int(cand[0, s, prev]))
        self.assertEqual(ids, self.mod(a, p, k, v, valid)[0].tolist())

    def test_shortlist_scores_match_full_head_with_excluded_logits_masked(self):
        support = [1, 4, 5, 9, 23, 28, 35, 40, 45]
        cfg = E.module_config(CONFIG)
        subset = E.DFlash2Draft(self.w, cfg, proposal_ids=torch.tensor(support)).eval()
        args = padded_batch(self.w, [4, 9], T=10)
        original = E.F.linear
        def mask_head(x, weight, bias=None):
            scores = original(x, weight, bias)
            if weight is self.mod.lm_head:
                excluded = torch.ones(V, dtype=torch.bool)
                excluded[support] = False
                scores[..., excluded] = -torch.inf
            return scores
        with patch.object(E.F, "linear", side_effect=mask_head):
            expected = self.mod.forward_scores(*args)
            expected_walk = self.mod(*args)
        scripted = torch.jit.script(subset)
        torch.testing.assert_close(scripted.forward_scores(*args), expected)
        self.assertTrue(torch.equal(scripted(*args), expected_walk))
        self.assertEqual(subset.lm_head.shape, (128, H))
        self.assertTrue(all(anchor not in support for anchor in args[0].tolist()))

    def test_proposal_vocab_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "ids.json"
            for invalid in ([], [0, 1], [2, 1, 4, 5], [0, 1, 1, 4], [0, 1, 2, V],
                            [-1, 1, 2, 3], [False, 1, 2, 3], {"ids": [0, 1, 2, 3]}):
                path.write_text(json.dumps(invalid))
                with self.subTest(ids=invalid), self.assertRaises(ValueError):
                    E.load_proposal_vocab(path, V, K)

    def test_explicit_causality_and_sliding_window_override(self):
        implicit = {k: v for k, v in CONFIG.items() if k != "is_causal"}
        with self.assertRaisesRegex(SystemExit, "explicit non-causal"):
            E.module_config(implicit)
        force = {
            **CONFIG,
            "layer_types": ["full_attention"] * L,
            "dflash_config": {**CONFIG["dflash_config"], "use_swa": True},
        }
        self.assertEqual(E.module_config(force)["windows"], [WIN] * L)

    def test_grouped_attention_requires_complete_query_groups(self):
        for nh, nkv in [(3, 2), (2, 4), (4, 0)]:
            config = {**CONFIG, "num_attention_heads": nh, "num_key_value_heads": nkv}
            with self.subTest(heads=nh, kv_heads=nkv), self.assertRaisesRegex(SystemExit, "ratio"):
                E.module_config(config, grouped_attention=True)

    def test_bf16_norm_rounds_after_the_learned_weight(self):
        gen = torch.Generator().manual_seed(2789)
        x = torch.randn(8, 128, generator=gen).bfloat16()
        weight = torch.randn(128, generator=gen).bfloat16()
        normalized = x.float() * (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        expected = (normalized * weight.float()).bfloat16()
        self.assertFalse(torch.equal(normalized.bfloat16() * weight, expected))
        self.assertTrue(torch.equal(E.rms(x, weight, 1e-6), expected))

    def test_bf16_weights_use_fp32_attention(self):
        # As in v16, the query projection is wider than the model and each KV head serves four heads.
        config = {**CONFIG, "num_attention_heads": 4 * NKV}
        w = make_weights(dtype=torch.bfloat16, config=config)
        a, p, k, v, valid = padded_batch(w, [3, 6], T=8)
        args = a, p, k.bfloat16(), v.bfloat16(), valid
        attention = torch.nn.functional.scaled_dot_product_attention

        def check_attention(q, k, v, attn_mask):
            self.assertEqual((q.dtype, k.dtype, v.dtype), (torch.float32,) * 3)
            self.assertEqual(tuple(q.shape), (2, heads, query_rows, HD))
            for cache in (k, v):
                self.assertEqual(tuple(cache.shape), (2, heads, 8 + BLOCK, HD))
                self.assertEqual(
                    cache.untyped_storage().nbytes(), cache.numel() * cache.element_size()
                )
            out = attention(q, k, v, attn_mask=attn_mask)
            scores = (q.double() @ k.double().transpose(-1, -2)) / math.sqrt(HD)
            weights = scores.masked_fill(~attn_mask, -torch.inf).softmax(dim=-1)
            torch.testing.assert_close(out, (weights @ v.double()).float(), atol=3e-6, rtol=2e-5)
            return out

        outputs = []
        for grouped, heads, query_rows in [(False, 4 * NKV, BLOCK), (True, NKV, 4 * BLOCK)]:
            mod = E.DFlash2Draft(w, E.module_config(config, grouped_attention=grouped))
            with patch.object(E.F, "scaled_dot_product_attention", side_effect=check_attention) as calls:
                outputs.append(mod.forward_scores(*args))
            self.assertEqual(calls.call_count, L)
        torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
        kk, vv = mod.project(torch.randn(3, 3 * H, dtype=torch.bfloat16), torch.arange(3))
        self.assertEqual((kk.dtype, vv.dtype), (torch.bfloat16,) * 2)

    def test_export_roundtrip_and_validation(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "drafter").mkdir()
            (d / "target").mkdir()
            w = make_weights()
            (d / "drafter" / "config.json").write_text(json.dumps(CONFIG))
            save_file(
                {k: t for k, t in w.items() if k not in ("embed_tokens.weight", "lm_head.weight")},
                d / "drafter" / "model.safetensors",
            )
            save_file(
                {"model.language_model.embed_tokens.weight": w["embed_tokens.weight"]},
                d / "target" / "model-1.safetensors",
            )
            save_file({"lm_head.weight": w["lm_head.weight"]}, d / "target" / "model-2.safetensors")
            out = d / "draft.pt"
            with self.assertRaisesRegex(SystemExit, "native Qwen v16 DFlash2 layout"):
                E.main(
                    [
                        "--drafter",
                        str(d / "drafter"),
                        "--target",
                        str(d / "target"),
                        "--output",
                        str(out),
                    ]
                )
            self.assertFalse(out.exists())
            E.export(d / "drafter", d / "target", out)
            extra = {"manifest.json": ""}
            loaded = torch.jit.load(str(out), _extra_files=extra)
            self.assertEqual(
                json.loads(extra["manifest.json"])["checkpoint_tensors"],
                len(E.expected_shapes(CONFIG)),
            )
            ref = E.DFlash2Draft(w, E.module_config(CONFIG)).eval()
            a, p, k, v, valid = padded_batch(w, [5, 12], T=13)
            k, v = k.float(), v.float()
            self.assertTrue(torch.equal(loaded(a, p, k, v, valid), ref(a, p, k, v, valid)))
            feats, pos = torch.randn(4, 3 * H), torch.arange(4)
            torch.testing.assert_close(loaded.project(feats, pos)[0], ref.project(feats, pos)[0])

            self.assertNotIn("grouped_attention", json.loads(extra["manifest.json"])["config"])
            grouped_file = d / "grouped.pt"
            E.export(d / "drafter", d / "target", grouped_file, grouped_attention=True)
            grouped = torch.jit.load(str(grouped_file), _extra_files=extra)
            self.assertTrue(json.loads(extra["manifest.json"])["config"]["grouped_attention"])
            args = a, p, k, v, valid
            self.assertTrue(torch.equal(grouped(*args), loaded(*args)))
            torch.testing.assert_close(grouped.forward_scores(*args), loaded.forward_scores(*args))
            torch.testing.assert_close(grouped.project(feats, pos), loaded.project(feats, pos))
            # a missing tensor is rejected
            bad = {
                k2: t
                for k2, t in w.items()
                if k2 not in ("embed_tokens.weight", "lm_head.weight", "norm.weight")
            }
            save_file(bad, d / "drafter" / "model.safetensors")
            with self.assertRaises(SystemExit):
                E.export(d / "drafter", d / "target", d / "x.pt")

    def test_real_checkpoint_layout_has_81_tensors(self):
        cfg = {
            **CONFIG,
            "hidden_size": 2560,
            "sliding_window": 2048,
            "layer_types": ["sliding_attention"] * 5,
            "num_hidden_layers": 5,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 7680,
            "vocab_size": 248320,
            "dflash_config": {
                **CONFIG["dflash_config"],
                "block_size": 8,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [5, 15, 25, 35, 45],
            },
        }
        E.validate_v16_config(cfg)
        invalid = {
            **cfg,
            "dflash_config": {**cfg["dflash_config"], "target_layer_ids": [6, 16, 26, 36, 46]},
        }
        with self.assertRaisesRegex(SystemExit, "native Qwen v16 DFlash2 layout"):
            E.validate_v16_config(invalid)
        shapes = E.expected_shapes(cfg)
        self.assertEqual(len(shapes), 81)
        self.assertEqual(shapes["fc.weight"], (2560, 12800))
        self.assertEqual(shapes["layers.4.attention_conv.kernel_projection.weight"], (640, 2560))


if __name__ == "__main__":
    unittest.main()
