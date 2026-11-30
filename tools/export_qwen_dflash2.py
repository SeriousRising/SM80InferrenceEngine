#!/usr/bin/env python3
"""Export the released Qwen DFlash2 drafter to a TorchScript module for native libtorch use.

Offline and CPU-only; no inference runs in production Python. The math follows vLLM's
`qwen3_dflash.py`, `qwen3_dflash2.py` and `dflash2/speculator.py`, with the target model's
`embed_tokens` and `lm_head` copied unchanged from its HF safetensor shards (no conversion).

Scripted module ABI (N context rows, B requests, T padded cache length, block = 8, steps = 7):
  project(features bf16[N, L*H_t], positions i64[N]) -> (K, V), each [L, N, kv_heads, head_dim]
      features are the runtime-captured, already mean-reduced target layers, concatenated.
  forward(anchors i64[B], positions i64[B, block], keys [L, B, T, kv, hd], values (same),
          valid bool[B, T]) -> draft ids i64[B, steps]
  forward_scores(...same...) -> (candidate ids i64[B, steps, k], scores f32[B, steps, k, k])
      scores[b, s, p, c]: edge from previous candidate p to candidate c, for sampled walks.
Cache rows: valid tokens left-aligned, padding right, contiguous positions ending at
positions[:, 0] - 1 (the anchor position); a row's position is derived from its valid rank.
Query block: [anchor token, mask token x steps] at `positions`, non-causal. Sliding window W
keeps keys with |key_pos - query_pos| < W (vLLM symmetrizes the non-causal window).

Limits: greedy (argmax) selector walk only, ties go to the lowest candidate index; sampled
drafting must use forward_scores. Norm scales the float32 result before rounding. Attention computes in float32 for BF16
weights and rounds the result before the output projection.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

FORMAT = "sm80-dflash2-torchscript/v1"
GCONV2_OP = "sm80_dflash2::gconv2"
GCONV2_SCHEMA = GCONV2_OP + "(Tensor x, Tensor delta, Tensor base, int group) -> Tensor"


def rms(x: Tensor, w: Tensor, eps: float) -> Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * w.float()).to(x.dtype)


def rope(x: Tensor, pos: Tensor, inv_freq: Tensor) -> Tensor:
    # neox layout; x [*, heads, hd], pos [*]. cos/sin are rounded to x's dtype like vLLM's cache.
    ang = pos.float().unsqueeze(-1) * inv_freq
    cos = torch.cos(ang).to(x.dtype).float().unsqueeze(-2)
    sin = torch.sin(ang).to(x.dtype).float().unsqueeze(-2)
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(x.dtype)


def gconv(x: Tensor, delta: Tensor, base: Tensor, group: int) -> Tensor:
    # x [B, S, H]; delta [B, S, taps, H/group]; base [taps, H]. Taps never cross the block start.
    b, s, h = x.shape
    taps = base.shape[0]
    xb = x.float().view(b, s, h // group, group)
    coef = base.float().view(1, 1, taps, h // group, group) + delta.float().unsqueeze(-1)
    out = coef[:, :, 0] * xb
    for tap in range(1, taps):
        shifted = F.pad(xb, (0, 0, 0, 0, tap, 0))[:, :s]
        out = out + coef[:, :, tap] * shifted
    return out.reshape(b, s, h).to(x.dtype)


class Layer(nn.Module):
    __constants__ = ["grouped_attention", "fused_gconv"]

    def __init__(self, w: dict, cfg: dict, window: int):
        super().__init__()
        self.nh, self.nkv, self.hd = cfg["heads"], cfg["kv_heads"], cfg["head_dim"]
        self.grouped_attention = cfg.get("grouped_attention", False)
        self.fused_gconv = cfg.get("fused_gconv", False)
        self.eps, self.group, self.window = cfg["eps"], cfg["group"], window
        self.taps = w["attention_conv.base_kernel"].shape[1]
        p = lambda n: nn.Parameter(w[n], requires_grad=False)
        self.in_ln, self.post_ln = p("input_layernorm.weight"), p("post_attention_layernorm.weight")
        self.q_norm, self.k_norm = p("self_attn.q_norm.weight"), p("self_attn.k_norm.weight")
        self.q_w, self.k_w = p("self_attn.q_proj.weight"), p("self_attn.k_proj.weight")
        self.v_w, self.o_w = p("self_attn.v_proj.weight"), p("self_attn.o_proj.weight")
        self.gate_w, self.up_w, self.down_w = (
            p("mlp.gate_proj.weight"),
            p("mlp.up_proj.weight"),
            p("mlp.down_proj.weight"),
        )
        self.a_proj, self.a_base = (
            p("attention_conv.kernel_projection.weight"),
            p("attention_conv.base_kernel"),
        )
        self.m_proj, self.m_base = p("mlp_conv.kernel_projection.weight"), p("mlp_conv.base_kernel")

    def convolve(self, x: Tensor, delta: Tensor, base: Tensor) -> Tensor:
        # TorchScript eliminates the constant branch before resolving its custom operator.
        if self.fused_gconv:
            if x.is_cuda:
                return torch.ops.sm80_dflash2.gconv2(x, delta, base, self.group)
        return gconv(x, delta, base, self.group)

    def kv(self, x: Tensor, inv_freq: Tensor, pos: Tensor) -> tuple[Tensor, Tensor]:
        # Context K/V from the normed fc output x [N, H]; pos [N].
        k = rms(F.linear(x, self.k_w).view(-1, self.nkv, self.hd), self.k_norm, self.eps)
        v = F.linear(x, self.v_w).view(-1, self.nkv, self.hd)
        return rope(k, pos, inv_freq), v

    def forward(
        self,
        h: Tensor,
        res: Tensor,
        pos: Tensor,
        inv_freq: Tensor,
        kc: Tensor,
        vc: Tensor,
        kpos: Tensor,
        kvalid: Tensor,
    ) -> tuple[Tensor, Tensor]:
        b, s, _ = h.shape
        res = res + h
        x = rms(res, self.in_ln, self.eps)
        coef = F.linear(x, self.a_proj).view(b, s, 2, self.taps, -1)
        x = self.convolve(x, coef[:, :, 0], self.a_base[0])
        q = rope(
            rms(F.linear(x, self.q_w).view(b, s, self.nh, self.hd), self.q_norm, self.eps),
            pos,
            inv_freq,
        )
        k = rope(
            rms(F.linear(x, self.k_w).view(b, s, self.nkv, self.hd), self.k_norm, self.eps),
            pos,
            inv_freq,
        )
        v = F.linear(x, self.v_w).view(b, s, self.nkv, self.hd)
        kk, vv = torch.cat([kc, k], 1), torch.cat([vc, v], 1)
        allpos = torch.cat([kpos, pos], 1)
        vis = torch.cat([kvalid, torch.ones_like(pos, dtype=torch.bool)], 1).unsqueeze(1)
        if self.window > 0:
            vis = vis & ((allpos.unsqueeze(1) - pos.unsqueeze(2)).abs() < self.window)
        rep = self.nh // self.nkv
        query = q.transpose(1, 2)
        keys = kk.transpose(1, 2)
        values = vv.transpose(1, 2)
        if query.dtype == torch.bfloat16 or query.dtype == torch.float16:
            query, keys, values = query.float(), keys.float(), values.float()
        if self.grouped_attention:
            # Each KV head serves rep query heads. Pack each head's entire block in order.
            query = query.reshape(b, self.nkv, rep * s, self.hd)
            if self.window > 0:
                vis = vis.repeat(1, rep, 1)
        else:
            keys = keys.repeat_interleave(rep, 1)
            values = values.repeat_interleave(rep, 1)
        a = F.scaled_dot_product_attention(
            query, keys, values, attn_mask=vis.unsqueeze(1)
        ).to(q.dtype)
        if self.grouped_attention:
            a = a.reshape(b, self.nh, s, self.hd)
        o = F.linear(a.transpose(1, 2).reshape(b, s, self.nh * self.hd), self.o_w)
        o = self.convolve(o, coef[:, :, 1], self.a_base[1])
        res = res + o
        x = rms(res, self.post_ln, self.eps)
        coef = F.linear(x, self.m_proj).view(b, s, 2, self.taps, -1)
        x = self.convolve(x, coef[:, :, 0], self.m_base[0])
        x = F.linear(F.silu(F.linear(x, self.gate_w)) * F.linear(x, self.up_w), self.down_w)
        return self.convolve(x, coef[:, :, 1], self.m_base[1]), res


class DFlash2Draft(nn.Module):
    __constants__ = ["restricted_vocab"]

    def __init__(self, w: dict, cfg: dict, proposal_ids: Tensor | None = None):
        super().__init__()
        self.eps, self.block, self.top_k = cfg["eps"], cfg["block"], cfg["top_k"]
        self.mask_id, self.embed_scale = cfg["mask_id"], cfg["embed_scale"]
        self.out_scale, self.softcap = cfg["output_multiplier"], cfg["softcap"]
        windows = cfg["windows"]
        self.layers = nn.ModuleList(
            [
                Layer(
                    {
                        k[len(f"layers.{i}.") :]: t
                        for k, t in w.items()
                        if k.startswith(f"layers.{i}.")
                    },
                    cfg,
                    windows[i],
                )
                for i in range(cfg["layers"])
            ]
        )
        p = lambda n: nn.Parameter(w[n], requires_grad=False)
        self.fc, self.hidden_norm, self.norm = (
            p("fc.weight"),
            p("hidden_norm.weight"),
            p("norm.weight"),
        )
        self.sel_proj = p("candidate_selector.hidden_projection.weight")
        self.pred_cb, self.succ_cb = (
            p("candidate_selector.predecessor_codebook"),
            p("candidate_selector.successor_codebook"),
        )
        self.embed = p("embed_tokens.weight")
        self.restricted_vocab = proposal_ids is not None
        self.register_buffer("proposal_ids", torch.empty(0, dtype=torch.long) if proposal_ids is None else proposal_ids)
        head = w["lm_head.weight"]
        if proposal_ids is not None:
            head = head.index_select(0, proposal_ids)
            head = F.pad(head, (0, 0, 0, -head.shape[0] % 128))
        self.lm_head = nn.Parameter(head, requires_grad=False)
        inv = 1.0 / (
            cfg["rope_theta"]
            ** (torch.arange(0, cfg["head_dim"], 2, dtype=torch.float32) / cfg["head_dim"])
        )
        self.register_buffer("inv_freq", inv)

    @torch.jit.export
    def project(self, features: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        x = rms(F.linear(features, self.fc), self.hidden_norm, self.eps)
        ks: list[Tensor] = []
        vs: list[Tensor] = []
        for layer in self.layers:
            k, v = layer.kv(x, self.inv_freq, positions)
            ks.append(k)
            vs.append(v)
        return torch.stack(ks), torch.stack(vs)

    @torch.jit.export
    def forward_scores(
        self, anchors: Tensor, positions: Tensor, keys: Tensor, values: Tensor, valid: Tensor
    ) -> tuple[Tensor, Tensor]:
        b = anchors.shape[0]
        ids = torch.full_like(positions, self.mask_id)
        ids[:, 0] = anchors
        res = F.embedding(ids, self.embed) * self.embed_scale
        h = torch.zeros_like(res)
        rank = valid.long().cumsum(1) - 1
        kpos = positions[:, :1] - valid.long().sum(1, keepdim=True) + rank
        i = 0
        for layer in self.layers:
            h, res = layer(h, res, positions, self.inv_freq, keys[i], values[i], kpos, valid)
            i += 1
        hid = rms(res + h, self.norm, self.eps)[:, 1:]
        logits = F.linear(hid, self.lm_head)
        if self.restricted_vocab:
            logits = logits[..., : self.proposal_ids.numel()]
        vals, cand = logits.topk(self.top_k, dim=-1)
        if self.restricted_vocab:
            cand = self.proposal_ids[cand]
        vals = vals.float() * self.out_scale
        if self.softcap > 0.0:
            vals = torch.tanh(vals / self.softcap) * self.softcap
        hp = F.linear(hid, self.sel_proj)
        pred_ids = torch.cat([anchors.view(b, 1, 1).expand(b, 1, self.top_k), cand[:, :-1]], 1)
        edge = torch.einsum(
            "blpr,blcr->blpc", self.pred_cb[pred_ids] * hp.unsqueeze(2), self.succ_cb[cand]
        )
        return cand, vals.unsqueeze(2) + edge

    def forward(
        self, anchors: Tensor, positions: Tensor, keys: Tensor, values: Tensor, valid: Tensor
    ) -> Tensor:
        cand, scores = self.forward_scores(anchors, positions, keys, values, valid)
        b, steps = cand.shape[0], cand.shape[1]
        rows = torch.arange(b, device=cand.device)
        prev = torch.zeros(b, dtype=torch.long, device=cand.device)
        out = torch.zeros(b, steps, dtype=torch.long, device=cand.device)
        for s in range(steps):
            idx = scores[rows, s, prev].argmax(-1)
            out[:, s] = cand[rows, s, idx]
            prev = idx
        return out


def expected_shapes(c: dict) -> dict:
    h, i, hd, nh, nkv = (
        c["hidden_size"],
        c["intermediate_size"],
        c["head_dim"],
        c["num_attention_heads"],
        c["num_key_value_heads"],
    )
    d = c["dflash_config"]
    taps, group, rank, v = (
        d["conv_kernel_size"],
        d["conv_group_size"],
        d["selector_rank"],
        c["vocab_size"],
    )
    fc_in = (c.get("target_hidden_size") or h) * len(d["target_layer_ids"])
    s = {
        "fc.weight": (h, fc_in),
        "hidden_norm.weight": (h,),
        "norm.weight": (h,),
        "candidate_selector.hidden_projection.weight": (rank, h),
        "candidate_selector.predecessor_codebook": (v, rank),
        "candidate_selector.successor_codebook": (v, rank),
    }
    for n in range(c["num_hidden_layers"]):
        for conv in ("attention_conv", "mlp_conv"):
            s[f"layers.{n}.{conv}.base_kernel"] = (2, taps, h)
            s[f"layers.{n}.{conv}.kernel_projection.weight"] = (2 * taps * (h // group), h)
        s.update(
            {
                f"layers.{n}.input_layernorm.weight": (h,),
                f"layers.{n}.post_attention_layernorm.weight": (h,),
                f"layers.{n}.self_attn.q_norm.weight": (hd,),
                f"layers.{n}.self_attn.k_norm.weight": (hd,),
                f"layers.{n}.self_attn.q_proj.weight": (nh * hd, h),
                f"layers.{n}.self_attn.k_proj.weight": (nkv * hd, h),
                f"layers.{n}.self_attn.v_proj.weight": (nkv * hd, h),
                f"layers.{n}.self_attn.o_proj.weight": (h, nh * hd),
                f"layers.{n}.mlp.gate_proj.weight": (i, h),
                f"layers.{n}.mlp.up_proj.weight": (i, h),
                f"layers.{n}.mlp.down_proj.weight": (h, i),
            }
        )
    return s


def module_config(c: dict, *, grouped_attention: bool = False, fused_gconv: bool = False) -> dict:
    d = c["dflash_config"]
    rp = c.get("rope_parameters") or {}
    if rp.get("rope_type", "default") != "default" or c.get("partial_rotary_factor", 1.0) != 1.0:
        raise SystemExit("only default full-head rope is implemented")
    causal = c.get("is_causal")
    if causal is None:
        causal = d.get("causal")
    if causal is not False or d.get("attention_sink_bias") or c.get("attention_bias"):
        raise SystemExit(
            "the native DFlash2 drafter requires explicit non-causal attention without biases"
        )
    if d.get("use_aux_hidden_state", True) is not True:
        raise SystemExit("drafter without aux hidden state is not implemented")
    types = c.get("layer_types") or [None] * c["num_hidden_layers"]
    width = d.get("swa_window_size", c.get("sliding_window")) or 0
    force_window = bool(d.get("use_swa")) and "sliding_attention" not in types
    sliding = [force_window or kind == "sliding_attention" for kind in types]
    if any(sliding) and width <= 0:
        raise SystemExit("sliding attention without a window size")
    windows = [width if use_window else 0 for use_window in sliding]
    cfg = {
        "layers": c["num_hidden_layers"],
        "heads": c["num_attention_heads"],
        "kv_heads": c["num_key_value_heads"],
        "head_dim": c["head_dim"],
        "eps": float(c["rms_norm_eps"]),
        "group": d["conv_group_size"],
        "block": d["block_size"],
        "top_k": d["selector_top_k"],
        "mask_id": d["mask_token_id"],
        "embed_scale": float(d.get("input_embedding_scale", 1.0)),
        "output_multiplier": float(d.get("output_multiplier", 1.0)),
        "softcap": float(d.get("final_logit_softcapping") or 0.0),
        "rope_theta": float(rp.get("rope_theta", c.get("rope_theta", 1000000))),
        "windows": windows,
    }
    if grouped_attention:
        nh, nkv = cfg["heads"], cfg["kv_heads"]
        if nkv <= 0 or nh < nkv or nh % nkv:
            raise SystemExit("grouped attention requires a positive integer ratio of query to KV heads")
        cfg["grouped_attention"] = True
    if fused_gconv:
        group = cfg["group"]
        if d["conv_kernel_size"] != 2 or group <= 0 or group & (group - 1) or c["hidden_size"] % group:
            raise SystemExit("fused gconv requires two taps and a power-of-two group dividing hidden_size")
        cfg["fused_gconv"] = True
    return cfg


def validate_v16_config(checkpoint: dict) -> None:
    """Verify the dimensions, taps and attention window hard-coded in the native bridge."""
    cfg = module_config(checkpoint)
    d = checkpoint["dflash_config"]
    actual = (
        checkpoint["hidden_size"],
        cfg["layers"],
        cfg["kv_heads"],
        cfg["head_dim"],
        checkpoint["vocab_size"],
        cfg["block"],
        list(d["target_layer_ids"]),
        cfg["windows"],
    )
    expected = (2560, 5, 8, 128, 248320, 8, [5, 15, 25, 35, 45], [2048] * 5)
    if actual != expected:
        raise SystemExit(
            f"checkpoint is incompatible with the native Qwen v16 DFlash2 layout: {actual}"
        )


def load_target(target: Path, vocab: int, hidden: int) -> dict:
    from safetensors import safe_open

    want = {
        "embed_tokens.weight": (
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
            "embed_tokens.weight",
        ),
        "lm_head.weight": ("lm_head.weight", "model.language_model.lm_head.weight"),
    }
    found: dict = {}
    for shard in sorted(target.glob("*.safetensors")):
        with safe_open(shard, "pt", device="cpu") as f:
            keys = set(f.keys())
            for out, names in want.items():
                for n in names:
                    if n in keys and out not in found:
                        found[out] = f.get_tensor(n)
    for out, names in want.items():
        if out not in found:
            raise SystemExit(f"target has no unquantized {names[0]} (looked for {names})")
        if tuple(found[out].shape) != (vocab, hidden):
            raise SystemExit(f"target {out} shape {tuple(found[out].shape)} != {(vocab, hidden)}")
    return found


def load_proposal_vocab(path: Path, vocab_size: int, top_k: int) -> tuple[Tensor, str]:
    raw = path.read_bytes()
    ids = json.loads(raw)
    if (not isinstance(ids, list) or len(ids) < top_k
            or any(type(i) is not int or not 0 <= i < vocab_size for i in ids)
            or any(a >= b for a, b in zip(ids, ids[1:]))):
        raise ValueError(f"proposal vocabulary must have at least {top_k} sorted, unique target IDs in range")
    return torch.tensor(ids, dtype=torch.long), hashlib.sha256(raw).hexdigest()


def check_fused_schema():
    actual = torch._C._dispatch_find_schema_or_throw(GCONV2_OP, "").schema()
    if str(actual) != GCONV2_SCHEMA:
        raise RuntimeError(f"incompatible operator schema {actual}, expected {GCONV2_SCHEMA}")


def check_serving_bridge(path: Path):
    import ctypes

    torch.ops.load_library(str(path))
    check_fused_schema()
    if torch.version.cuda and not torch._C._dispatch_has_kernel_for_dispatch_key(GCONV2_OP, "CUDA"):
        raise RuntimeError("the serving bridge is missing the CUDA implementation")
    library = ctypes.CDLL(str(path))
    for name in ("open", "append", "draft", "reset", "fork", "close"):
        getattr(library, f"sm80_dflash2_{name}")


def load_fused_bridge(output: Path):
    bridge = output.with_name("libsm80_dflash2.so").resolve()
    if not bridge.is_file():
        raise SystemExit(f"build {bridge} with --fused-gconv before exporting")
    # Operator registration is global. Validate this package even if another
    # bridge in the exporter process already registered the same schema.
    probe = "import runpy, sys; runpy.run_path(sys.argv[1])['check_serving_bridge'](sys.argv[2])"
    result = subprocess.run([sys.executable, "-c", probe, str(Path(__file__).resolve()), str(bridge)],
                            capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"cannot use {bridge} for {GCONV2_OP}: {result.stderr.strip()}")
    if not hasattr(torch.ops.sm80_dflash2, "gconv2"):
        torch.ops.load_library(str(bridge))
    check_fused_schema()


def export(
    drafter: Path,
    target: Path,
    output: Path,
    *,
    native_v16: bool = False,
    grouped_attention: bool = False,
    draft_vocab: Path | None = None,
    fused_gconv: bool = False,
) -> dict:
    from safetensors.torch import load_file

    c = json.loads((drafter / "config.json").read_text())
    if native_v16:
        validate_v16_config(c)
    cfg = module_config(c, grouped_attention=grouped_attention, fused_gconv=fused_gconv)
    if fused_gconv:
        load_fused_bridge(output)
    shapes = expected_shapes(c)
    w = load_file(str(drafter / "model.safetensors"))
    if set(w) != set(shapes):
        raise SystemExit(
            f"checkpoint tensors differ from the DFlash2 layout: missing {sorted(set(shapes) - set(w))[:5]}, "
            f"unexpected {sorted(set(w) - set(shapes))[:5]}"
        )
    for n, s in shapes.items():
        if tuple(w[n].shape) != s:
            raise SystemExit(f"{n}: shape {tuple(w[n].shape)} != {s}")
    w.update(load_target(target, c["vocab_size"], c["hidden_size"]))
    if (native_v16 or fused_gconv) and any(tensor.dtype != torch.bfloat16 for tensor in w.values()):
        raise SystemExit("native Qwen v16 export requires BF16 draft weights and target tables")
    mask_file = drafter / "mask_embedding.pt"
    if mask_file.exists():  # vLLM overrides embed[mask_token_id] with this tensor
        m = torch.load(mask_file, weights_only=True)
        m = (m["embedding"] if isinstance(m, dict) else m).reshape(-1)
        w["embed_tokens.weight"] = w["embed_tokens.weight"].clone()
        w["embed_tokens.weight"][c["dflash_config"]["mask_token_id"]] = m.to(
            w["embed_tokens.weight"].dtype
        )
    ids, support_sha256 = (None, None) if draft_vocab is None else load_proposal_vocab(
        draft_vocab, c["vocab_size"], cfg["top_k"]
    )
    module = torch.jit.script(DFlash2Draft(w, cfg, ids).eval())
    manifest = {
        "format": FORMAT,
        "config": cfg,
        "checkpoint_tensors": len(shapes),
        "source_config": c,
    }
    if fused_gconv:
        manifest["required_ops"] = [GCONV2_OP]
    if ids is not None:
        manifest["draft_vocab"] = {"sha256": support_sha256, "rows": ids.numel(),
                                  "padded_rows": module.lm_head.shape[0]}
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".pt", delete=False) as scratch:
        tmp = Path(scratch.name)
    try:
        torch.jit.save(module, str(tmp), _extra_files={"manifest.json": json.dumps(manifest)})
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drafter", type=Path, required=True)
    ap.add_argument("--target", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--fused-gconv", action="store_true",
        help="Use the native CUDA two-tap operator. Build its bridge beside the output file first.",
    )
    ap.add_argument("--draft-vocab", type=Path, help="Restrict draft-head rows to this JSON array of sorted target token IDs.")
    ap.add_argument(
        "--grouped-attention",
        action="store_true",
        help="Group query rows per KV head to avoid copying the cache for each query head.",
    )
    a = ap.parse_args(argv)
    m = export(
        a.drafter, a.target, a.output, native_v16=True, grouped_attention=a.grouped_attention,
        draft_vocab=a.draft_vocab,
        fused_gconv=a.fused_gconv,
    )
    print(f"wrote {a.output}: {m['checkpoint_tensors']} drafter tensors + target embed/lm_head")
    return 0


if __name__ == "__main__":
    sys.exit(main())
