#!/usr/bin/env python3
"""Compare the NumPy fixture to the installed, pinned Transformers PR 50903 on CPU.

Run with python -I so the repository's kernels package cannot shadow optional HF integrations.
"""

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

def check(hf, torch, x, ref, report):
    from tools.test_hy4_mla_reference import EPS, bf16, norm_bf16, rms, softmax, visibility
    import numpy as np

    def t(a, dtype=torch.bfloat16):
        return torch.from_numpy(a.copy()).to(dtype=dtype, device="cpu")
    def norm(weight, dtype):
        module = hf.HYV4FlashRMSNorm(len(weight), eps=float(EPS))
        module.weight = torch.nn.Parameter(t(weight, dtype))
        return module
    def fixed(arr):
        return lambda _: t(arr)[None]
    def compare(name, actual, expected):
        report.check(name, actual.float().numpy(), expected, .0001, .01, bf16=True)

    n, h = len(x.thw), x.heads
    layer = "indexed_attention" if h == 32 else "sliding_attention"
    rope = SimpleNamespace(mrope_section={layer: [12,10,10]})
    phase = t(x.thw.T, torch.float32)[:, None, :, None] * t(x.inv, torch.float32)
    cos, sin = [hf.HYV4FlashRotaryEmbedding.recomposition_frequencies(rope, arr, layer)
                for arr in (phase.cos(), phase.sin())]
    stages = {"cos": cos[0, :, :32].numpy(), "sin": sin[0, :, :32].numpy()}
    raw_q = t(x.raw_q).transpose(0,1)[None]
    qrot, krot = hf.apply_rotary_pos_emb(raw_q[..., 192:], t(x.raw_kv[:, 512:])[None,None], cos, sin)
    q = torch.cat((raw_q[..., :192], qrot), -1)
    latent = norm(x.norm, torch.bfloat16)(t(x.raw_kv[:, :512]))
    kv = torch.cat((latent, krot[0,0]), -1)
    compare("pinned_query_rope", q[0].transpose(0,1), ref["q"])
    compare("pinned_prepared_kv", kv, ref["kv"])
    stages.update(q=q[0].transpose(0,1).float().numpy(), kv=kv.float().numpy())

    w = t(x.weight.reshape(h*448, 512))
    state = SimpleNamespace(kv_b_proj=lambda z: torch.nn.functional.linear(z, w),
                            qk_nope_head_dim=192, qk_rope_head_dim=64, v_head_dim=256, num_key_value_groups=1,
                            sinks=t(x.sinks, torch.float32), training=False)
    key, val = hf.HYV4FlashAttention.expand_kv(state, latent[None,None], krot)
    expanded = torch.cat((key[..., :192], val), -1)[0].transpose(0,1)
    compare("pinned_expanded_kv", expanded, ref["expanded"])
    stages["expanded"] = expanded.float().numpy()
    base = visibility(np.arange(n), n, x.window)
    mask = torch.zeros((1,1,n,n), dtype=torch.bfloat16)
    mask.masked_fill_(~t(base, torch.bool), torch.finfo(torch.bfloat16).min)
    if x.index:
        a = x.index
        config = SimpleNamespace(index_kpool=4, index_n_heads=16, index_head_dim=128,
                                 index_topk=x.budget*4, qk_rope_head_dim=64, q_lora_rank=1,
                                 hidden_size=1, rms_norm_eps=float(EPS))
        idx = hf.HYV4FlashCompressedIndexer(config, layer_idx=0)
        # Supply the production projection outputs directly at this primitive boundary.
        for name, arr in (("token_key_projection", a["projected"]), ("query_projection", a["q"]),
                          ("head_weight_projection", a["head"])):
            getattr(idx, name).forward = fixed(arr)
        idx.token_key_norm = norm(a["token_norm"], torch.bfloat16)
        idx.key_norm = norm(a["norm"], torch.float32)
        idx.intra_group_ape.copy_(t(a["ape"], torch.float32))
        for k, name in (("w_value","key_value_projection"), ("w_gate","key_gate_projection")):
            getattr(idx, name).weight.copy_(t(a[k], torch.float32))
        normalized = idx.token_key_norm(t(a["projected"])[None])
        compare("pinned_index_token_norm", normalized[0], ref["token"])
        stages["token"] = normalized[0].float().numpy()
        pooled = idx.pool_groups(normalized)
        g = pooled.shape[1]
        gc, gs = cos[:, :4*g:4], sin[:, :4*g:4]
        grouped = pooled[:, :, None, 64:]
        rot, _ = hf.apply_rotary_pos_emb(grouped, grouped, gc, gs, unsqueeze_dim=2)
        group_keys = torch.cat((pooled[..., :64], rot.squeeze(2)), -1)[0]
        compare("pinned_group_key", group_keys, ref["pooled"])
        stages["pooled"] = group_keys.float().numpy()
        raw_iq = t(a["q"])[None]
        rotated, _ = hf.apply_rotary_pos_emb(raw_iq[..., 64:], raw_iq[..., 64:], cos, sin, unsqueeze_dim=2)
        iq = torch.cat((raw_iq[..., :64], rotated), -1)[0]
        compare("pinned_index_query_rope", iq, ref["iq"])
        stages["iq"] = iq.float().numpy()
        dummy = torch.zeros((1,n,1), dtype=torch.bfloat16)
        mask = idx(dummy, dummy, mask, (cos,sin), (gc,gs), cache=None, kv_length=n)
        expected = visibility(np.arange(n), n, groups=ref["groups"])
        report.check("pinned_visible_tokens", mask[0,0].eq(0).numpy(), expected, 0, 0)
        # 514 complete groups at the true sparse threshold. Check both gain dtypes
        # against the same pinned method on exactly the same projected token inputs.
        long_raw = bf16(np.random.default_rng(2056).standard_normal((2056,128), dtype=np.float32))
        long_keys = idx.token_key_norm(t(long_raw)[None])
        grouping = norm_bf16(long_raw, a["token_norm"]).reshape(-1,4,128)
        values = grouping @ a["w_value"].T
        gating = softmax(grouping @ a["w_gate"].T + a["ape"], axis=1)
        unit = rms((values * gating).sum(axis=1))
        trained = idx.pool_groups(long_keys)[0].float().numpy()
        report.check("checkpoint_fp32_gain_2056", trained, bf16(unit * a["norm"]), .0001, .01, bf16=True)
        idx.key_norm = norm(a["norm"], torch.bfloat16)
        hf_cast = idx.pool_groups(long_keys)[0].float().numpy()
        report.hf_cast("hf_bf16_gain_2056", hf_cast, bf16(unit * bf16(a["norm"])))
        report.gain_difference("checkpoint_fp32_gain_vs_hf_bf16_gain_2056", trained, hf_cast)
    output, _ = hf.eager_attention_forward(state, q, key, val, mask, scaling=1/16)
    result = output[0] * torch.sigmoid(t(x.gate))
    compare("pinned_eager_vs_numpy_eager", result, ref["eager"])
    report.drift("pinned_eager_vs_numpy_absorbed", result.float().numpy(), ref["absorbed"])
    return result.view(torch.int16).numpy().view(np.uint16), stages


def freeze_boundaries(hf, torch, np, source, dest):
    """Small direct upstream outputs for GEMV/GEMM transitions and genuine sparse selection."""
    from tools.test_hy4_mla_reference import MODEL_SHA256, restore_fixture, restore_references, visibility
    from tools._cuda_test_common import f32_to_bf16_bits_np
    out = {"format": "hy4-fidelity-boundaries-v1", "model_sha256": MODEL_SHA256,
           "base_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    def save(key, a, dtype):
        if torch.is_tensor(a):
            a = a.float().numpy()
        arr = np.ascontiguousarray(f32_to_bf16_bits_np(a) if dtype == "<u2" else a, dtype=dtype)
        out[key] = arr
        out[key+".sha256"] = hashlib.sha256(arr).hexdigest()
    def t(arr, dtype=torch.bfloat16):
        return torch.from_numpy(arr.copy()).to(dtype)
    with np.load(source, allow_pickle=False) as cap, torch.inference_mode():
        if str(cap["format"]) != "hy4-pinned-mla-v3" or str(cap["model_sha256"]) != MODEL_SHA256:
            raise ValueError("expected pinned v3 source")
        for h,p in ((32,"dsa32"),(64,"swa64")):
            x,_ = restore_fixture(cap,h,p)
            upstream = restore_references(cap,x,p,"pinned")
            independent = restore_references(cap,x,p)
            w = t(x.weight.reshape(h*448,512))
            state = SimpleNamespace(kv_b_proj=lambda z: torch.nn.functional.linear(z,w), qk_nope_head_dim=192,
                qk_rope_head_dim=64,v_head_dim=256,num_key_value_groups=1,sinks=t(x.sinks,torch.float32),training=False)
            for label,k,q in (("one",1,1),("three",3,3),("decode",len(x.thw),1)):
                kv = t(upstream["kv"][:k])
                key,val = hf.HYV4FlashAttention.expand_kv(state,kv[None,None,:,:512],kv[None,None,:,512:])
                ids = np.arange(k-q,k)
                groups = independent["groups"][ids] if x.index else None
                mask = visibility(ids,k,x.window,groups)
                additive = torch.zeros((1,1,q,k),dtype=torch.bfloat16).masked_fill(~t(mask,torch.bool),torch.finfo(torch.bfloat16).min)
                out_q,_ = hf.eager_attention_forward(state,t(upstream["q"][ids]).transpose(0,1)[None],key,val,additive,scaling=1/16)
                save(f"{p}.{label}.gated",out_q[0]*t(x.gate[ids]).sigmoid(),"<u2")
                if label != "decode":
                    save(f"{p}.{label}.expanded",torch.cat((key[...,:192],val),-1)[0].transpose(0,1),"<u2")
            if not x.index:
                continue
            a = x.index
            cfg = SimpleNamespace(index_kpool=4,index_n_heads=16,index_head_dim=128,index_topk=2048,
                                  qk_rope_head_dim=64,q_lora_rank=1,hidden_size=1,rms_norm_eps=1e-5)
            idx = hf.HYV4FlashCompressedIndexer(cfg,0)
            idx.token_key_norm.weight = torch.nn.Parameter(t(a["token_norm"]))
            idx.key_norm.weight = torch.nn.Parameter(t(a["norm"],torch.float32))
            idx.intra_group_ape.copy_(t(a["ape"],torch.float32))
            idx.key_value_projection.weight.copy_(t(a["w_value"],torch.float32))
            idx.key_gate_projection.weight.copy_(t(a["w_gate"],torch.float32))
            raw = t(np.random.default_rng(2056).standard_normal((2056,128),dtype="f4"))
            keys = idx.token_key_norm(raw[None])
            pooled = idx.pool_groups(keys)
            iq, head = t(a["q"][:9])[None], t(a["head"][:9])[None]
            past, g = 2047, 514
            pos = np.arange(past,2056)
            weights = head.float() * (16**-.5*128**-.5)
            scores = (weights.unsqueeze(-2) @ (iq.float() @ pooled.float().unsqueeze(1).transpose(-1,-2)).relu()).squeeze(-2)
            scores.masked_fill_(torch.arange(g) >= torch.from_numpy(pos//4)[:,None],-float("inf"))
            idx.query_projection.forward = lambda _: iq
            idx.head_weight_projection.forward = lambda _: head
            idx.token_key_projection.forward = lambda _: raw[None,-9:]
            additive = torch.zeros((1,1,9,2056),dtype=torch.bfloat16).masked_fill(
                ~t(visibility(pos,2056),torch.bool),torch.finfo(torch.bfloat16).min)
            cache = SimpleNamespace(update_indexer=lambda *_: keys, get_seq_length=lambda *_: 2056)
            def phase(n):
                return torch.ones(1,n,64), torch.zeros(1,n,64)
            dummy = torch.zeros(1,9,1,dtype=torch.bfloat16)
            mask = idx(dummy,dummy,additive,phase(9),phase(g),cache=cache,kv_length=2056)
            ids = np.full((9,512),-1,dtype="i4")
            for i,row in enumerate(mask[0,0]):
                visible = np.unique(np.flatnonzero(row.eq(0).numpy())//4)
                ids[i,:len(visible)] = visible
            for key,value,dtype in (("raw",raw,"<u2"),("token",keys[0],"<u2"),("native",pooled[0],"<u2"),
                                    ("iq",iq[0],"<u2"),("head",head[0],"<u2"),("scores",scores[0],"<f4"),
                                    ("groups",ids,"<i4")):
                save("long."+key,value,dtype)
            idx.key_norm.weight = torch.nn.Parameter(t(a["norm"]))
            save("long.cast",idx.pool_groups(keys)[0],"<u2")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("wb") as stream:
        np.savez_compressed(stream,**out)
    print(f"Saved {dest} sha256={hashlib.sha256(dest.read_bytes()).hexdigest()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="run the pinned CPU fixture")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--capture", type=Path, help="freeze all inputs, reference stages and pinned outputs in an NPZ")
    parser.add_argument("--fidelity-boundaries", type=Path, help="derive decode and 2056-token targets from this v3 capture")
    args = parser.parse_args()
    if not args.cpu:
        print("Dry run. Pass --cpu to execute the pinned CPU comparison.")
        return 0
    import torch
    import numpy as np
    from transformers.models.hy_v4_flash import modeling_hy_v4_flash as hf
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.test_hy4_mla_reference import MODEL_SHA256, capture_fixture, capture_references, fixture, oracle
    model_digest = hashlib.sha256(Path(inspect.getfile(hf)).read_bytes()).hexdigest()
    if model_digest != MODEL_SHA256:
        raise ValueError(f"expected PR 50903 model source {MODEL_SHA256}, got {model_digest}")
    from tools.test_hy4_mla import Report

    torch.set_num_threads(2)
    if args.fidelity_boundaries:
        if not args.capture or args.checkpoint:
            parser.error("--fidelity-boundaries reads its weights from the v3 archive and needs --capture")
        freeze_boundaries(hf,torch,np,args.fidelity_boundaries,args.capture)
        return 0
    weights = None
    if args.checkpoint:
        from tools.export_package import Checkpoint
        weights = Checkpoint(args.checkpoint)
    report = Report()
    capture = {"format": "hy4-pinned-mla-v3", "model_sha256": model_digest,
               "index_key_norm_gain": "checkpoint_fp32",
               "weights": "checkpoint" if weights else "seeded"}
    try:
        with torch.inference_mode():
            for h in (32,64):
                report.prefix = "dsa32" if h == 32 else "swa64"
                x = fixture(h, weights)
                layer = "indexed_attention" if h == 32 else "sliding_attention"
                rope = SimpleNamespace(head_dim=64, rope_parameters={
                    layer: {"rope_theta": 10_000_000 if h == 32 else 10_000},
                })
                inv, _ = hf.HYV4FlashRotaryEmbedding.compute_default_rope_parameters(rope, layer_type=layer)
                x.inv = inv.numpy()
                refs = oracle(x)
                outputs, stages = check(hf, torch, x, refs, report)
                if args.capture:
                    capture.update(capture_fixture(x, outputs, report.prefix))
                    capture.update(capture_references(x, refs, report.prefix))
                    capture.update(capture_references(x, stages, report.prefix, "pinned"))
    finally:
        if weights:
            weights.close()
    verdict = report.finish()
    result = dict(**verdict, device_executed=False, model_sha256=model_digest, index_key_norm_gain="checkpoint_fp32",
                  weights=str(args.checkpoint) if args.checkpoint else "seeded synthetic", checks=report.rows)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.capture:
        args.capture.parent.mkdir(parents=True, exist_ok=True)
        with args.capture.open("wb") as stream:
            np.savez_compressed(stream, **capture)
    for name, row in report.rows.items():
        if "exceeding_1ulp" in row:
            print(f"{name}  max_abs={row['max_abs']:.8g}  max_bf16_ulp={row['max_bf16_ulp']}  "
                  f"exceeding_1ulp={row['exceeding_1ulp']}/{row['elements']}")
    print(json.dumps(verdict))
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
