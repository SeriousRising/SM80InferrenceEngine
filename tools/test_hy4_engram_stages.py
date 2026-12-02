"""CPU replay of internal Engram stages and the following ordered iHC reduction.

A detailed Engram case comes from test_hy4_engram_fidelity.py --freeze --details.
An optional full-layer stage case supplies an independent all-row iHC and MoE boundary.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .hy4_reference_weights import Checkpoint
    from .test_hy4_engram_fidelity import checkpoint_inputs, input_digest
    from .test_hy4_engram_ihc import ordered_bf16_report
else:
    from hy4_reference_weights import Checkpoint
    from test_hy4_engram_fidelity import checkpoint_inputs, input_digest
    from test_hy4_engram_ihc import ordered_bf16_report


def read_case(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"detached SHA-256 mismatch for {path}")
    return json.loads(data)


def from_words(values, rows):
    return torch.tensor(values, dtype=torch.uint16).view(torch.bfloat16).reshape(rows, -1)


def f32(x):
    return x.float().numpy()


def bf(x):
    return torch.from_numpy(np.ascontiguousarray(x)).bfloat16()


def inverse(x, epsilon):
    """The ordered_hc.cu/ordered_math.cuh 32-lane square sum including both carries."""
    width = x.shape[-1]
    lanes = x.reshape(*x.shape[:-1], -1, 32)
    a, b, c = np.zeros((3, *lanes.shape[:-2], 32), dtype=np.float32)
    for i in range(lanes.shape[-2]):
        v = lanes[..., i, :]
        a += v * v
        if (i + 1) % 16 == 0:
            b += a
            a.fill(0)
            if (i + 1) % 256 == 0:
                c += b
                b.fill(0)
    sums = (a + b) + c
    columns = ((sums[..., :8] + sums[..., 8:16]) + sums[..., 16:24]) + sums[..., 24:]
    total = np.add.accumulate(columns, axis=-1)[..., -1:]
    return np.float32(1) / np.sqrt(total / np.float32(width) + np.float32(epsilon))


def ordered_hc(streams, source, prefix, group, norm_name):
    """Host evaluation of ordered_hc.cu for a complete M>1 prefill."""
    rows = len(streams)
    if rows < 2:
        raise ValueError("multirow ordered HC replay requires at least two rows")
    flat = f32(streams).reshape(rows, 4 * 3072)
    key = f"{prefix}.hc_{group}_layer.hc_pre.hc_"
    fn, base, scale = (source.raw(key + field) for field in ("fn", "base", "scale"))
    products = (flat[:, None, :] * fn[None]).reshape(rows, 8, -1, 4)
    part = np.add.accumulate(products, axis=2)[:, :, -1, :]
    dot = (part[..., 0] + part[..., 2]) + (part[..., 1] + part[..., 3])
    logits = ((dot * inverse(flat, 1e-5)) * np.repeat(scale, 4)) + base
    # ordered_hc.cu computes exp in FP64, rounds it to FP32, then divides in FP32.
    p = np.float32(1) / (np.float32(1) + np.exp(-logits.astype(np.float64)).astype(np.float32))
    pre, post = p[:, :4] + np.float32(1e-6), np.float32(2) * p[:, 4:] + np.float32(1e-6)
    weighted = pre[..., None] * flat.reshape(rows, 4, 3072)
    collapsed = bf(np.add.accumulate(weighted, axis=1)[:, -1])
    gain = torch.from_numpy(source.raw(f"{prefix}.{norm_name}.weight").copy()).view(torch.bfloat16)
    norm = bf(f32(collapsed) * inverse(f32(collapsed), 1e-5)) * gain
    return post, collapsed, norm


def compare(name, got, expected):
    if got.shape != expected.shape or got.dtype != expected.dtype:
        raise ValueError(f"shape or dtype mismatch for {name}")
    reports = []
    for row, (a, b) in enumerate(zip(got, expected, strict=True)):
        a, b = a.reshape(-1), b.reshape(-1)
        if a.dtype == torch.bfloat16:
            report = ordered_bf16_report(name, a, b)
            changed = a.view(torch.int16) != b.view(torch.int16)
        else:
            changed = a.view(torch.int32) != b.view(torch.int32)
            diff = (a - b).abs()
            different = torch.nonzero(changed).flatten()
            i = int(different[0]) if len(different) else None
            report = {"stage": name, "elements": a.numel(), "pass": bool(torch.isfinite(diff).all() and diff.max() <= 1e-5),
                      "max_abs": float(diff.max()), "first_mismatch": None if i is None else
                      {"index": i, "actual": float(a[i]), "expected": float(b[i])}}
        report.update(row=row, dtype=str(a.dtype), bit_differences=int(changed.sum()))
        reports.append(report)
        print(json.dumps(report), flush=True)
    return all(r["pass"] for r in reports)


def replay(case, checkpoint, layer_stages=None):
    rows = len(case["tokens"])
    d = case["detail"]
    w = checkpoint_inputs(checkpoint, case)
    if input_digest(w) != case["checkpoint_inputs_sha256"]:
        raise ValueError("selected checkpoint rows or trained weights changed")
    get = lambda key: from_words(case[key], rows)
    want = lambda key: from_words(d[key], rows)
    dims = (rows, 4, 3072)
    keys, streams = get("keys").reshape(dims), get("input").reshape(dims)
    passed = True

    def check(name, value):
        nonlocal passed
        passed &= compare(name, value.reshape(rows, -1), want(name))

    # These are the scalar stages inside the shipped fused gates and apply kernels.
    eps = np.finfo(np.float32).eps
    k = bf((f32(keys) * inverse(f32(keys), eps)) * f32(w.key_w))
    q = bf((f32(streams) * inverse(f32(streams), eps)) * f32(w.query_w))
    prod = k * q
    total = bf(np.add.accumulate(f32(prod), axis=-1)[..., -1])
    dot = bf(f32(total) / np.sqrt(np.float32(3072)))
    root = dot.abs().clamp_min(1e-6).sqrt() * dot.sign()
    gates = bf(np.float32(1) / (np.float32(1) + np.exp(-f32(root))))
    v = get("value")
    signal = bf(f32(v) * inverse(f32(v), eps)) * w.gamma
    branch = signal[:, None] * w.branch
    gated = gates[..., None] * signal[:, None]
    delta = (gated + branch).masked_fill(w.mask[:, None, None] == 0, 0)
    for name, value in (("key_norm", k), ("query_norm", q), ("products", prod), ("dot_sum", total),
                        ("scaled_dot", dot), ("signed_root", root), ("signal", signal), ("branch", branch),
                        ("gated_signal", gated), ("delta", delta)):
        check(name, value)
    passed &= compare("gates", gates, get("gates"))
    updated = (streams + delta).reshape(rows, -1)
    passed &= compare("updated", updated, get("updated"))
    source = Checkpoint(checkpoint)
    prefix = f"model.layers.{case['layer']}"
    post, collapsed, normalized = ordered_hc(updated, source, prefix, "attn", "input_layernorm")
    check("hc_collapsed", collapsed)
    check("attn_input", normalized)
    post = torch.from_numpy(post)
    passed &= compare("hc_post", post, torch.tensor(d["hc_post"], dtype=torch.float32).reshape(rows, 4))

    if layer_stages is not None:
        if (layer_stages["layer"] != case["layer"] or layer_stages["tokens"] != case["tokens"]
                or layer_stages["weight_evidence_sha256"] != d["weight_evidence_sha256"]):
            raise ValueError("full-layer checkpoint stage provenance differs")
        fields = layer_stages["fields"]
        def original(key):
            f = fields[key]
            if f["dtype"] == "BF16":
                return from_words(f["data"], rows)
            if f["dtype"] != "F32":
                raise ValueError(f"expected original FP32 stage {key}")
            return torch.tensor(f["data"], dtype=torch.float32).reshape(rows, -1)

        for name, actual in (("input", get("input")), ("engram.updated", get("updated")),
                             ("attn.post", torch.tensor(d["hc_post"]).reshape(rows,-1)),
                             ("attn.collapsed", want("hc_collapsed")), ("attn.input", want("attn_input"))):
            if not torch.equal(actual, original(name)):
                raise ValueError(f"full-layer eager {name} differs from detailed case")
        for group, hidden, label in (("attn", original("attn.normalized"), "attn.streams"),
                                     ("ffn", original("ffn.output"), "output")):
            if group == "ffn":
                post, collapsed, normalized = ordered_hc(updated, source, prefix, "mlp", "post_attention_layernorm")
                post = torch.from_numpy(post)
                for name, actual in (("ffn.post", post), ("ffn.collapsed", collapsed), ("ffn.input", normalized)):
                    passed &= compare(name, actual, original(name))
            # Inject the independently captured block result to isolate each HC residual.
            updated = ((post[...,None] * hidden.float()[:,None]) + updated.reshape(dims).float()).bfloat16().reshape(rows,-1)
            passed &= compare(label + ".on_eager_block", updated, original(label))
    return passed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--case", type=Path)
    p.add_argument("--case-sha256")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--layer-stages", type=Path)
    p.add_argument("--layer-stages-sha256")
    args = p.parse_args()
    if not args.cpu:
        print("Dry run. Supply --cpu to inspect the ordered Engram and iHC stages.")
        return
    if not (args.case and args.case_sha256 and args.checkpoint):
        p.error("supply a detailed case, its detached digest and a checkpoint")
    case = read_case(args.case, args.case_sha256)
    other = read_case(args.layer_stages, args.layer_stages_sha256) if args.layer_stages else None
    torch.set_num_threads(3)
    if not replay(case, args.checkpoint, other):
        raise SystemExit("Engram/iHC host arithmetic exceeds a stage tolerance")


if __name__ == "__main__":
    main()
