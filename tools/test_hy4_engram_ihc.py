"""Offline SM80 Engram and iHC pack build and numerical parity.

python tools/test_hy4_engram_ihc.py --build --nvcc /path/to/nvcc
python tools/test_hy4_engram_ihc.py --cpu --upstream
python tools/test_hy4_engram_ihc.py --run --device 0

Add --checkpoint DIR --layer 1 to also use trained weights and selected FP8 rows.
--upstream also executes the pinned Transformers forwards on the chosen device.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

if __package__:
    from ._cuda_test_common import Driver, bf16_max_ulp, parse_ptxas_v, verify_ptxas
else:
    from _cuda_test_common import Driver, bf16_max_ulp, parse_ptxas_v, verify_ptxas

ROOT = Path(__file__).resolve().parents[1]
H, HC, HEADS, HD = 3072, 4, 16, 96
WIDTH = HEADS * HD
EPS = 1e-5
HC_EPS = 1e-6
MODELING_SHA256 = "13b630dd4f268c306a50e9a65c8c80229891428e1e918cc0bfa3d67f7b3f9722"

# Grid X is the number of token rows. Remaining dimensions are fixed by the checkpoint.
PACK = {
    "engram": {
        "lookup": (HEADS, "codes:*u8 row_scales:*fp32 head_weights:*bf16 out:*bf16"),
        "project": (H // 64, "embeddings:*bf16 weight:*bf16 bias:*bf16 out:*bf16 row_stride:i32"),
        "gates": (HC, "keys:*bf16 streams:*bf16 key_weights:*bf16 query_weights:*bf16 gates:*bf16"),
        "apply": (1, "value:*bf16 pre_gamma:*bf16 branch_scales:*bf16 gates:*bf16 mask:*u8 streams:*bf16 out:*bf16"),
    },
    "ihc": {
        "pre": (1, "streams:*bf16 fn:*fp32 base:*fp32 scale:*fp32 post:*fp32 collapsed:*bf16"),
        "head": (1, "streams:*bf16 fn:*fp32 base:*fp32 scale:*fp32 collapsed:*bf16"),
        "rmsnorm": (1, "x:*bf16 weight:*bf16 out:*bf16 width:i32"),
        "post": (HC, "post:*fp32 block_out:*bf16 residual:*bf16 out:*bf16"),
    },
}


def build(out, nvcc):
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"format": "sm80-cuda-kernels/v1", "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
                "kernels": []}
    for group, entries in PACK.items():
        stem = f"hy4_{group}"
        source = ROOT / "kernels" / f"{stem}_cuda" / f"{stem}.cu"
        cubin = out / f"{stem}.cubin"
        result = subprocess.run([nvcc, "-std=c++17", "-O3", "-arch=sm_80", "-cubin", "-Xptxas=-v",
                                 str(source), "-o", str(cubin)], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        stats = parse_ptxas_v(result.stdout + result.stderr)
        verify_ptxas(stats, expected_names=[f"{stem}_{name}" for name in entries])
        digest = hashlib.sha256(cubin.read_bytes()).hexdigest()
        for name, (groups, abi) in entries.items():
            symbol = f"{stem}_{name}"
            args = [dict(zip(("name", "type"), param.split(":"))) for param in abi.split()]
            manifest["kernels"].append(dict(name=symbol, entry_symbol=symbol, cubin=cubin.name, sha256=digest,
                                             arguments=args, hidden_arguments=[], constexprs={}, num_warps=4,
                                             num_stages=1, shared_memory_bytes=0, grid=f"(M, {groups}, 1)",
                                             ptxas=stats[symbol]))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Built {len(manifest['kernels'])} SM80 entries in {out}")


def fixture(tokens):
    import torch
    gen = torch.Generator().manual_seed(1064 + tokens)

    def rand(*shape, scale=1.0, bias=0.0, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=gen) * scale + bias).to(dtype)

    codes = torch.randint(0, 256, (tokens, HEADS, HD), dtype=torch.uint8, generator=gen)
    codes[(codes & 127) == 127] = 1
    scales = torch.linspace(0.000001, 0.00461, steps=tokens * HEADS).view(tokens, HEADS)
    scales[0, 0] = 0  # A zero row must survive the affine RMSNorm.
    streams = rand(tokens, HC, H)
    streams[0, 0].zero_()  # Zero key/query dot gives a gate of exactly 0.5.
    streams[0, 1] *= 0.0005
    mask = torch.ones(tokens, dtype=torch.uint8)
    if tokens > 1:
        mask[1] = 0
    return SimpleNamespace(
        codes=codes, scales=scales, streams=streams, mask=mask, lookup_w=rand(HEADS, HD, bias=1),
        weights=rand(HC+1, H, WIDTH, scale=WIDTH**-0.5), biases=rand(HC+1, H, scale=0.19),
        key_w=rand(HC, H, bias=1), query_w=rand(HC, H, bias=1), gamma=rand(H, bias=1),
        branch=rand(HC, H, scale=0.55, bias=-0.35), norm=rand(H, bias=1),
        fn=rand(2*HC, HC*H, scale=(HC*H)**-0.5, dtype=torch.float32),
        base=rand(2*HC, dtype=torch.float32), hc_scale=torch.tensor([1.72, -0.53]),
        head_fn=rand(HC, HC*H, scale=(HC*H)**-0.5, dtype=torch.float32),
        head_base=rand(HC, dtype=torch.float32), head_scale=torch.tensor([1.19]),
    )


def checkpoint_fixture(path, layer, tokens):
    import numpy as np
    import torch
    if __package__:
        from .hy4_reference_weights import Checkpoint
    else:
        from hy4_reference_weights import Checkpoint

    source = Checkpoint(path, fetch_missing=False)
    if not source.pinned_metadata:
        raise ValueError("checkpoint metadata differs from the pinned Avifenesh release")
    cfg = source.config.get("text_config", source.config)
    prefix = f"model.layers.{layer}."
    memory = prefix + "engram_layer."
    table = memory + "multi_head_embedding.embedding.weight"
    sizes = np.array(cfg["engram_layer_head_vocab_sizes"][str(layer + 1)]).reshape(-1)
    lookup = source.raw(memory + "lookup_table")
    pad = cfg["engram_pad_id"]
    history = [pad, pad, *tokens]
    grams = np.array([[history[i+2], history[i+1], history[i]] for i in range(len(tokens))])
    bound = np.iinfo(np.int64).max // (int(lookup.max()) + 1) // 2
    rng = np.random.default_rng(cfg["engram_seed"] + 10007 * (layer + 1))
    factors = rng.integers(0, bound, 3, dtype=np.int64) * 2 + 1
    mixed = lookup[np.where(grams < len(lookup), grams, pad)].astype(np.int64) * factors
    bigram = mixed[:, 0] ^ mixed[:, 1]
    hashes = np.stack([bigram, bigram ^ mixed[:, 2]], axis=1).repeat(HEADS//2, axis=1)
    rows = hashes % sizes + np.r_[0, np.cumsum(sizes)[:-1]]
    if (source.info(table).shape != (int(sizes.sum()), HD) or source.info(table).dtype != "F8_E4M3"
            or source.info(table+"_scale").shape != (int(sizes.sum()),)
            or source.info(table+"_scale").dtype != "F32"):
        raise ValueError("unexpected Engram checkpoint row layout")

    def load(name):
        desc = source.info(name)
        tensor = torch.from_numpy(source.raw(name).copy())
        return tensor.view(torch.bfloat16) if desc.dtype == "BF16" else tensor

    def group(suffix, count=HC):
        return torch.stack([load(memory + suffix.format(i)) for i in range(count)])

    def selected(name):
        return torch.from_numpy(np.stack([source.raw(name, int(i)) for i in rows.flat]))

    case = fixture(len(grams))
    case.codes = selected(table).view(len(grams), HEADS, HD)
    case.scales = selected(table+"_scale").view(len(grams), HEADS)
    case.mask = torch.tensor([token not in (pad, source.config["image_token_id"], source.config["video_token_id"])
                              for token in tokens], dtype=torch.uint8)
    case.lookup_w = group("lookup_per_head_norms.{}.weight", HEADS)
    for attr, leaf in (("weights", "weight"), ("biases", "bias")):
        setattr(case, attr, torch.stack([load(memory+f"key_projs.{i}.{leaf}") for i in range(HC)]
                                         + [load(memory+f"value_proj.{leaf}")]))
    case.key_w, case.query_w = group("norm_key.{}.weight"), group("norm_query.{}.weight")
    case.gamma, case.branch = load(memory+"unified_pre_gamma"), group("unified_per_hc_scales.{}")
    case.norm = load(prefix+"input_layernorm.weight")
    hc = prefix+"hc_attn_layer.hc_pre.hc_"
    case.fn, case.base, case.hc_scale = [load(hc+k) for k in ("fn", "base", "scale")]
    case.head_fn, case.head_base, case.head_scale = [load("model.hc_head.hc_head_"+k) for k in ("fn", "base", "scale")]
    return case


def eager(c):
    import torch
    from torch.nn import functional as F
    raw = (c.codes.view(torch.float8_e4m3fn).float() * c.scales.unsqueeze(-1)).bfloat16()
    rows = torch.stack([F.rms_norm(raw[:, i], (HD,), c.lookup_w[i]) for i in range(HEADS)], 1).flatten(1)
    proj = [F.linear(rows, weight, bias) for weight, bias in zip(c.weights, c.biases)]
    keys, value = torch.stack(proj[:HC], 1), proj[HC]
    gates = []
    for h in range(HC):
        key = F.rms_norm(keys[:, h], (H,), c.key_w[h])
        query = F.rms_norm(c.streams[:, h], (H,), c.query_w[h])
        dot = (key * query).sum(-1) * H**-0.5
        gates.append((dot.abs().clamp_min(1e-6).sqrt() * dot.sign()).sigmoid())
    gates = torch.stack(gates, 1)
    signal = c.gamma * F.rms_norm(value, (H,))
    delta = gates[:, :, None] * signal[:, None] + c.branch * signal[:, None]
    streams = c.streams + delta.masked_fill(~c.mask.bool()[:, None, None], 0.0)
    flat = streams.flatten(1).float()
    inv = torch.rsqrt(flat.square().mean(-1, keepdim=True) + EPS)
    mixes = F.linear(flat, c.fn) * inv
    pre = torch.sigmoid(mixes[:, :HC] * c.hc_scale[0] + c.base[:HC]) + HC_EPS
    post = 2 * torch.sigmoid(mixes[:, HC:] * c.hc_scale[1] + c.base[HC:]) + HC_EPS
    collapsed = (pre.unsqueeze(-1) * streams).sum(1).bfloat16()
    norm = c.norm * (collapsed.float() * torch.rsqrt(collapsed.float().square().mean(-1, keepdim=True) + EPS)).bfloat16()
    injected = (post[:, :, None] * norm.float()[:, None] + streams.float()).bfloat16()
    head_mix = F.linear(flat, c.head_fn) * inv
    head_gate = torch.sigmoid(head_mix * c.head_scale + c.head_base) + HC_EPS
    head = (head_gate.unsqueeze(-1) * streams).sum(1).bfloat16()
    return SimpleNamespace(raw=raw, rows=rows, keys=keys, value=value, gates=gates, streams=streams,
                           post=post, collapsed=collapsed, norm=norm, injected=injected, head=head)


def check_cpu_contract(c, ref):
    import torch
    eps = torch.finfo(torch.float32).eps

    def rms(x):
        x = x.float()
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)

    rows = (rms(ref.raw) * c.lookup_w.float()).bfloat16().flatten(1)
    key = (rms(ref.keys) * c.key_w.float()).bfloat16()
    query = (rms(c.streams) * c.query_w.float()).bfloat16()
    products = (key.float() * query.float()).bfloat16()
    summed = products.float().sum(-1).bfloat16()
    dot = (summed.float() * H**-0.5).bfloat16()
    root = torch.sqrt(dot.abs().clamp_min(1e-6).float()).bfloat16()
    gates = torch.sigmoid(root.float() * dot.sign().float()).bfloat16()
    for name, actual, expected in (("lookup norm", rows, ref.rows), ("gates", gates, ref.gates)):
        if bf16_max_ulp(actual, expected, reject_nan=True) > 1:
            raise AssertionError(f"explicit FP32/BF16 {name} differs from torch by more than one BF16 ULP")
    signal = (rms(ref.value).bfloat16().float() * c.gamma.float()).bfloat16().unsqueeze(1)
    branch = (signal.float() * c.branch.float()).bfloat16()
    gated = (signal.float() * ref.gates.unsqueeze(-1).float()).bfloat16()
    delta = (branch.float() + gated.float()).bfloat16().masked_fill(~c.mask.bool()[:, None, None], 0)
    updated = (c.streams.float() + delta.float()).bfloat16()
    torch.testing.assert_close(updated, ref.streams, rtol=0.008, atol=2e-5)


def compare_upstream(c, ref):
    import torch
    from torch.nn import functional as F
    from transformers.models.hy_v4_flash import modeling_hy_v4_flash as hf
    if hashlib.sha256(Path(hf.__file__).read_bytes()).hexdigest() != MODELING_SHA256:
        raise ValueError("the upstream check requires Transformers commit 0522432a32b2e89b0020fe28e8ffed350992b561")
    # Substitute only the table access and checkpoint parameters. The pinned module executes
    # the real shape changes, norms, projections, gates, masking and residual arithmetic.
    norm = lambda w, d: lambda x: F.rms_norm(x, (d,), w)
    project = lambda h: lambda x: F.linear(x, c.weights[h], c.biases[h])
    memory = SimpleNamespace(
        hidden_size=H, hc_mult=HC, num_hash_heads=HEADS, fp8_embedding=False,
        hash_ngrams=lambda grams: grams, multi_head_embedding=lambda _: ref.raw.unsqueeze(0),
        lookup_per_head_norms=[norm(w, HD) for w in c.lookup_w], key_projs=[project(h) for h in range(HC)],
        norm_key=[norm(w, H) for w in c.key_w], norm_query=[norm(w, H) for w in c.query_w],
        value_proj=project(HC), unified_rmsnorm=norm(None, H), unified_pre_gamma=c.gamma,
        unified_per_hc_scales=lambda x: torch.stack([s * x for s in c.branch], dim=2),
    )
    x = c.streams.unsqueeze(0)
    delta = hf.HYV4FlashEngramLayer.forward(memory, x, None, c.mask.bool().unsqueeze(0))
    torch.testing.assert_close((x + delta)[0], ref.streams, rtol=0, atol=0)
    ihc = SimpleNamespace(hc_mult=HC, hc_post_magnitude=2, hc_eps=HC_EPS,
                          input_norm=hf.HYV4FlashUnweightedRMSNorm(eps=EPS), fn=c.fn, scale=c.hc_scale, base=c.base)
    post, collapsed = hf.HYV4FlashHyperConnection.forward(ihc, ref.streams.unsqueeze(0))
    torch.testing.assert_close(post[0], ref.post, rtol=0, atol=0)
    torch.testing.assert_close(collapsed[0], ref.collapsed, rtol=0, atol=0)
    ihc.hc_fn, ihc.hc_scale, ihc.hc_base, ihc.eps = c.head_fn, c.head_scale, c.head_base, HC_EPS
    head = hf.HYV4FlashHyperHead.forward(ihc, ref.streams.unsqueeze(0))
    torch.testing.assert_close(head[0], ref.head, rtol=0, atol=0)
    decoder_norm = SimpleNamespace(weight=c.norm, variance_epsilon=EPS)
    torch.testing.assert_close(hf.HYV4FlashRMSNorm.forward(decoder_norm, ref.collapsed), ref.norm, rtol=0, atol=0)


def ordered_bf16_report(name, actual, expected):
    """Count signed BF16 distances on the CPU, independently of the floating-point error check."""
    import torch
    if actual.dtype != torch.bfloat16 or expected.dtype != torch.bfloat16 or actual.shape != expected.shape:
        raise ValueError(f"ordered BF16 comparison requires matching BF16 tensors for {name}")
    a, e = (t.detach().cpu().contiguous() for t in (actual, expected))
    ab, eb = ((t.view(torch.int16).int() & 0xffff) for t in (a, e))

    def ordered(bits):
        magnitude = bits & 0x7fff
        return torch.where((bits & 0x8000) != 0, -magnitude, magnitude)

    ulp = (ordered(ab) - ordered(eb)).abs()
    finite = torch.isfinite(a) & torch.isfinite(e)
    absolute = (a.float() - e.float()).abs()
    over = finite & (ulp > 1)

    def number(tensor):
        value = float(tensor)
        return value if math.isfinite(value) else str(value)

    def first(selection):
        hits = selection.nonzero()
        if not len(hits):
            return None
        idx = tuple(hits[0].tolist())
        return {"index": list(idx), "actual": number(a[idx]), "expected": number(e[idx]),
                "actual_bits": f"0x{int(ab[idx]):04x}", "expected_bits": f"0x{int(eb[idx]):04x}",
                "ulp": int(ulp[idx]) if finite[idx] else None, "abs": number(absolute[idx])}

    return {"stage": name, "elements": a.numel(), "exact": int((finite & (ulp == 0)).sum()),
            "one_ulp": int((finite & (ulp == 1)).sum()), "over_one_ulp": int(over.sum()),
            "nonfinite": int((~finite).sum()), "max_ulp": int(ulp[finite].max()) if finite.any() else None,
            "max_abs": number(absolute.max()) if a.numel() else None, "first_mismatch": first(~finite | (ulp != 0)),
            "first_over_one_ulp": first(over), "pass": bool(finite.all() and not over.any())}


def check_ulp_counter():
    import torch
    def bits(words):
        return torch.tensor(words, dtype=torch.int32).short().view(torch.bfloat16)
    expected = bits([0x8000, 0x8001, 0x0001, 0x3f80, 0xbf81, 0xbf82])
    actual = bits([0x0000, 0x0001, 0x0000, 0x3f81, 0xbf80, 0xbf80])
    result = ordered_bf16_report("fixture", actual, expected)
    assert (result["exact"], result["one_ulp"], result["over_one_ulp"], result["max_ulp"]) == (1, 3, 2, 2)
    assert not result["pass"] and result["first_over_one_ulp"]["actual_bits"] == "0x0001"
    assert result["first_mismatch"]["index"] == [1] and result["max_abs"] == 0.015625
    assert not ordered_bf16_report("nonfinite", bits([0x7fc0]), bits([0x7fc0]))["pass"]


def check_device(c, ref, driver, functions, label):
    import torch
    tokens = c.mask.numel()
    stream = torch.cuda.current_stream().cuda_stream
    failures = []

    def launch(group, name, *args):
        entry = functions[f"hy4_{group}_{name}"]
        driver.launch_manifest(entry, (tokens, PACK[group][name][0], 1), args, stream)

    def close(name, actual, expected, rtol, atol):
        try:
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        except AssertionError as exc:
            failures.append(f"{name}: {exc}")

    def ulps(name, actual, expected, limit=1):
        if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
            failures.append(f"{name}: nonfinite BF16 value")
            return
        error = bf16_max_ulp(actual, expected)
        if error > limit:
            failures.append(f"{name}: {error} BF16 ULPs, limit {limit}")

    def ordered(stage, actual, expected, comparison="chained_bf16"):
        report = ordered_bf16_report(stage, actual, expected)
        print(json.dumps({"case": label, "comparison": comparison, **report}), flush=True)
        if not report["pass"]:
            failures.append(f"{comparison} {stage}: {report['over_one_ulp']} above one ULP, "
                            f"{report['nonfinite']} nonfinite, max_abs={report['max_abs']}, "
                            f"first={report['first_over_one_ulp'] or report['first_mismatch']}")

    rows = torch.empty_like(ref.rows)
    launch("engram", "lookup", c.codes, c.scales, c.lookup_w, rows)
    ulps("lookup norm", rows, ref.rows)
    def projections(input_rows):
        keys, value = torch.empty_like(ref.keys), torch.empty_like(ref.value)
        for i in range(HC):
            launch("engram", "project", input_rows, c.weights[i], c.biases[i], keys[:, i], HC*H)
        launch("engram", "project", input_rows, c.weights[HC], c.biases[HC], value, H)
        return keys, value

    keys, value = projections(ref.rows)
    close("key projections", keys, ref.keys, 0.008, 2e-5)
    close("value projection", value, ref.value, 0.008, 2e-5)
    gates = torch.empty_like(ref.gates)
    launch("engram", "gates", ref.keys, c.streams, c.key_w, c.query_w, gates)
    ulps("gates", gates, ref.gates)
    updated = c.streams.clone()
    launch("engram", "apply", ref.value, c.gamma, c.branch, ref.gates, c.mask, updated, updated)
    close("masked Engram residual", updated, ref.streams, 0.008, 2e-5)
    close("masked positions", updated[~c.mask.bool()], c.streams[~c.mask.bool()], 0, 0)
    post, collapsed = torch.empty_like(ref.post), torch.empty_like(ref.collapsed)
    launch("ihc", "pre", ref.streams, c.fn, c.base, c.hc_scale, post, collapsed)
    close("FP32 post gates", post, ref.post, 8e-6, 6e-6)
    close("BF16 collapsed streams", collapsed, ref.collapsed, 0.008, 2e-5)
    ordered("ihc.collapsed", collapsed, ref.collapsed, "isolated_bf16")
    norm = ref.collapsed.clone()
    launch("ihc", "rmsnorm", norm, c.norm, norm, H)
    ulps("sandwich RMSNorm", norm, ref.norm)
    final = ref.streams.clone()
    launch("ihc", "post", ref.post, ref.norm, final, final)
    ulps("post injection", final, ref.injected, 0)
    head = torch.empty_like(ref.head)
    launch("ihc", "head", ref.streams, c.head_fn, c.head_base, c.head_scale, head)
    close("final HC head", head, ref.head, 0.008, 2e-5)
    ordered("ihc.head", head, ref.head, "isolated_bf16")
    # Preserve the small FP32 projections and inverse RMS for CPU replay of a
    # reduction-order discrepancy. These are reference diagnostics only.
    flat = ref.streams.flatten(1).float()
    print(json.dumps({"case": label, "comparison": "isolated_fp32", "stage": "ihc.mix",
                      "linear": torch.nn.functional.linear(flat, c.fn).tolist(),
                      "head_linear": torch.nn.functional.linear(flat, c.head_fn).tolist(),
                      "inv_rms": torch.rsqrt(flat.square().mean(-1) + EPS).tolist(),
                      "post_actual": post.tolist(), "post_expected": ref.post.tolist()}), flush=True)
    # Repeat with every stage consuming the preceding native output, including in-place post.
    ordered("engram.lookup", rows, ref.rows)
    keys, value = projections(rows)
    ordered("engram.keys", keys, ref.keys)
    ordered("engram.value", value, ref.value)
    launch("engram", "gates", keys, c.streams, c.key_w, c.query_w, gates)
    ordered("engram.gates", gates, ref.gates)
    launch("engram", "apply", value, c.gamma, c.branch, gates, c.mask, c.streams, updated)
    ordered("engram.updated_streams", updated, ref.streams)
    launch("ihc", "head", updated, c.head_fn, c.head_base, c.head_scale, head)
    ordered("ihc.head", head, ref.head)
    launch("ihc", "pre", updated, c.fn, c.base, c.hc_scale, post, collapsed)
    ordered("ihc.collapsed", collapsed, ref.collapsed)
    post_error = (post - ref.post).abs().max().item()
    print(json.dumps({"case": label, "comparison": "chained_fp32", "stage": "ihc.post_gates",
                      "max_abs": post_error if math.isfinite(post_error) else str(post_error)}))
    launch("ihc", "rmsnorm", collapsed, c.norm, norm, H)
    ordered("ihc.sandwich_norm", norm, ref.norm)
    launch("ihc", "post", post, norm, updated, updated)
    ordered("ihc.post_injection", updated, ref.injected)
    expected = ref.injected.float()
    scale = expected.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
    error = (updated.float() - expected) / scale
    if not torch.isfinite(error).all() or error.abs().max() > 0.05 or error.square().mean(-1).sqrt().max() > 0.01:
        failures.append(f"chained per-stream relative-to-RMS errors: max={error.abs().max().item():.5g}, "
                        f"rms={error.square().mean(-1).sqrt().max().item():.5g}")
    torch.cuda.synchronize()
    return failures


def check(args, device):
    import torch
    check_ulp_counter()
    failures = []
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.set_device(device)
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise RuntimeError("--run expects an SM80 device")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.empty(1, device=device)  # Make the primary context current before the driver module load.
        driver = Driver()
        modules, functions = driver.load_modules(args.out)
    try:
        labels = ["synthetic 1 token", "synthetic 7 tokens"]
        if args.checkpoint:
            labels.append(f"checkpoint layer {args.layer}, {len(args.tokens)} tokens")
        with torch.inference_mode():
            for i, label in enumerate(labels):
                c = fixture((1, 7)[i]) if i < 2 else checkpoint_fixture(args.checkpoint, args.layer, args.tokens)
                c = SimpleNamespace(**{k: v.to(device) for k, v in vars(c).items()})
                ref = eager(c)
                for name, tensor in vars(ref).items():
                    if not torch.isfinite(tensor).all():
                        raise AssertionError(f"nonfinite {name}")
                if args.upstream:
                    compare_upstream(c, ref)
                if use_cuda:
                    problems = check_device(c, ref, driver, functions, label)
                    if problems:
                        failures.extend(f"{label}: {issue}" for issue in problems)
                        print(f"FAIL {label} on {device}: {len(problems)} numerical checks", flush=True)
                        continue
                else:
                    check_cpu_contract(c, ref)
                print(f"PASS {label} on {device}; reference=eager BF16"
                      + (" + pinned HF forwards" if args.upstream else "")
                      + ("; eight native kernels" if use_cuda else ""))
    finally:
        if use_cuda:
            driver.unload(modules)
    if failures:
        raise AssertionError("\n".join(failures))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build", action="store_true", help="offline cubin build; no GPU needed")
    p.add_argument("--cpu", action="store_true", help="run the CPU PyTorch reference checks")
    p.add_argument("--run", action="store_true", help="run native kernels against the BF16 reference on SM80")
    p.add_argument("--upstream", action="store_true", help="also call the installed, digest-checked HF model")
    p.add_argument("--out", type=Path, default=ROOT/".local/hy4-engram-ihc", help="combined native pack directory")
    p.add_argument("--nvcc", default=os.environ.get("NVCC") or shutil.which("nvcc"))
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--checkpoint", type=Path, help="offline checkpoint directory, including complete or cached selected rows")
    p.add_argument("--layer", type=int, default=1, choices=(1, 11, 21, 31))
    p.add_argument("--tokens", nargs="+", type=int, default=[120000,42,42], help="checkpoint fixture token IDs")
    args = p.parse_args()
    if any(t < 0 or t > 2**32 - 1 for t in args.tokens):
        p.error("checkpoint fixture token IDs must be unsigned 32-bit integers")
    if not any((args.build, args.cpu, args.run)):
        print("Dry run. Use --build, --cpu or --run. No kernels launched.")
        return
    if args.build:
        if not args.nvcc:
            p.error("--build requires nvcc on PATH, --nvcc or NVCC")
        build(args.out, args.nvcc)
    if args.cpu or args.run:
        import torch
        torch.set_num_threads(min(6, torch.get_num_threads()))
        if args.cpu:
            check(args, torch.device("cpu"))
        if args.run:
            check(args, torch.device("cuda", args.device))


if __name__ == "__main__":
    main()
