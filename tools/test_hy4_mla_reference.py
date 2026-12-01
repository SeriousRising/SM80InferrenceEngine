"""Independent NumPy oracle for the pinned HY4 eager BF16 operations and absorbed algebra."""

from dataclasses import dataclass
import hashlib
import numpy as np

from tools._cuda_test_common import bf16_bits_to_f32_np, f32_to_bf16_bits_np, f32_to_bf16_rn_np as bf16


EPS = np.float32(1e-5)
CHUNKS = (3, 6, 1, 11, 1, 1)
MODEL_SHA256 = "13b630dd4f268c306a50e9a65c8c80229891428e1e918cc0bfa3d67f7b3f9722"


def frequencies(thw, inv):
    angle = thw[:, 0:1].astype("f4") * inv
    for axis in (1, 2):
        channels = slice(axis, 30, 3)
        angle[:, channels] = thw[:, axis:axis+1].astype("f4") * inv[channels]
    return np.cos(angle), np.sin(angle)


def rotate(x, cos, sin):
    pair = x[..., -64:].reshape(*x.shape[:-1], 32, 2)
    shape = (x.shape[0],) + (1,) * (x.ndim - 2) + (32,)
    cos, sin = cos.reshape(shape), sin.reshape(shape)
    rotated = np.stack((pair[..., 0] * cos - pair[..., 1] * sin,
                        pair[..., 1] * cos + pair[..., 0] * sin), axis=-1)
    return np.concatenate((x[..., :-64], bf16(rotated.reshape(*x.shape[:-1], 64))), axis=-1)


def rms(x):
    return x / np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + EPS)


def norm_bf16(x, weight):
    # HYV4FlashRMSNorm casts to input dtype before the learned multiplication.
    return bf16(bf16(rms(x)) * weight)


def prepare(raw, weight, cos, sin):
    return np.concatenate((norm_bf16(raw[:, :512], weight), rotate(raw[:, 512:], cos, sin)), axis=-1)


def softmax(x, axis):
    weights = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return weights / weights.sum(axis=axis, keepdims=True)


def pool_keys(keys, w_value, w_gate, ape, norm, cos, sin):
    count = len(keys) // 4
    if not count:
        return np.empty((0, 128), dtype="f4")
    x = keys[:count*4].reshape(count, 4, 128)
    v, g = x @ w_value.T, x @ w_gate.T + ape
    pooled = (v * softmax(g, axis=1)).sum(axis=1)
    return rotate(bf16(rms(pooled) * norm), cos[:count*4:4], sin[:count*4:4])


def index_scores(query, head_weights, pooled, positions):
    dots = np.maximum(0, query @ pooled.T)
    weights = head_weights * np.float32(16**-0.5 * 128**-0.5)
    scores = (dots * weights[:, :, None]).sum(axis=1)
    return np.where(np.arange(len(pooled)) < positions[:, None] // 4, scores, -np.inf)


def select_groups(scores, positions, budget):
    out = np.full((len(positions), budget), -1, dtype=np.int32)
    for q, pos in enumerate(positions):
        own = pos // 4
        picked = np.argsort(-scores[q, :own], kind="stable")[:budget-1]
        out[q, :len(picked)] = np.sort(picked)
        out[q, len(picked)] = own
    return out


def visibility(positions, n_keys, window=0, groups=None):
    slots = np.arange(n_keys)
    mask = slots <= positions[:, None]
    if window:
        mask &= slots > positions[:, None] - window
    if groups is not None:
        # Full dense token mask, independent of the device's list expansion.
        mask &= np.stack([np.isin(slots // 4, recalled) for recalled in groups])
    return mask


def probabilities(logits, mask, sinks):
    logits = np.where(mask, logits, -np.inf)
    sink = np.broadcast_to(sinks[:, None, None], (*logits.shape[:-1], 1))
    return softmax(np.concatenate((logits, sink), axis=-1), -1)[..., :-1]


def gated(x, gate):
    result = bf16(x.transpose(1, 0, 2))
    return result if gate is None else bf16(result * bf16(1 / (1 + np.exp(-gate))))


def eager(query, kv, expanded, sinks, mask, gate):
    shared_rope = np.broadcast_to(kv[:, 512:], (expanded.shape[0], len(kv), 64))
    key = np.concatenate((expanded[:, :, :192], shared_rope), axis=-1)
    logits = bf16(bf16(query.transpose(1, 0, 2) @ key.transpose(0, 2, 1)) / 16)
    prob = bf16(probabilities(logits, mask, sinks))
    return gated(prob @ expanded[:, :, 192:], gate)


def absorbed(query, kv, weight, sinks, mask, gate):
    q = query.transpose(1, 0, 2)
    q_absorbed = q[:, :, :192] @ weight[:, :192, :]
    logits = (q_absorbed @ kv[:, :512].T + q[:, :, 192:] @ kv[:, 512:].T) / 16
    prob = probabilities(logits, mask, sinks)
    context = prob @ kv[:, :512]
    out = gated(context @ weight[:, 192:, :].transpose(0, 2, 1), gate)
    return q_absorbed.transpose(1, 0, 2), context.transpose(1, 0, 2), out


@dataclass
class Inputs:
    heads: int
    window: int
    budget: int
    thw: np.ndarray
    inv: np.ndarray
    raw_kv: np.ndarray
    norm: np.ndarray
    raw_q: np.ndarray
    weight: np.ndarray
    sinks: np.ndarray
    gate: np.ndarray
    index: dict


def fixture_sha256(x):
    """Bind a portable pinned-eager capture to the exact device/reference inputs."""
    digest = hashlib.sha256()
    arrays = {k: v for k, v in vars(x).items() if k != "index"}
    arrays.update({"index." + k: v for k, v in x.index.items()})
    for name, value in sorted(arrays.items()):
        a = np.ascontiguousarray(value)
        digest.update(f"{name} {a.dtype.str} {a.shape}\n".encode("ascii"))
        digest.update(a)
    return digest.hexdigest()


def capture_schema(h):
    n = sum(CHUNKS)
    schema = {
        "thw": ("<i4", (n,3)), "inv": ("<f4", (32,)), "raw_kv": ("<u2", (n,576)),
        "norm": ("<u2", (512,)), "raw_q": ("<u2", (n,h,256)), "weight": ("<u2", (h,448,512)),
        "sinks": ("<f4", (h,)), "gate": ("<u2", (n,h,256)),
    }
    if h == 32:
        schema.update({"index.projected": ("<u2", (n,128)), "index.q": ("<u2", (n,16,128)),
                       "index.head": ("<u2", (n,16)), "index.token_norm": ("<u2", (128,)),
                       "index.w_value": ("<f4", (128,128)), "index.w_gate": ("<f4", (128,128)),
                       "index.ape": ("<f4", (4,128)), "index.norm": ("<f4", (128,))})
    return schema


def capture_fixture(x, expected, prefix):
    values = {**vars(x), **{"index." + k: v for k, v in x.index.items()}}
    out = {prefix: expected, prefix + ".input_sha256": fixture_sha256(x),
           prefix + ".eager_sha256": hashlib.sha256(expected.tobytes()).hexdigest()}
    for key, (dtype, shape) in capture_schema(x.heads).items():
        a = f32_to_bf16_bits_np(values[key]) if dtype == "<u2" else values[key]
        if a.shape != shape:
            raise ValueError(f"invalid capture {key} dimensions")
        out[prefix + "." + key] = np.ascontiguousarray(a, dtype=dtype)
    return out


def restore_fixture(archive, h, prefix, checkpoint=None):
    fields, index = {}, {}
    for key, (dtype, shape) in capture_schema(h).items():
        a = archive[prefix + "." + key]
        if a.shape != shape or a.dtype != np.dtype(dtype):
            raise ValueError(f"invalid capture layout for {prefix}.{key}")
        value = bf16_bits_to_f32_np(a) if dtype == "<u2" else a
        if key.startswith("index."):
            index[key[6:]] = value
        else:
            fields[key] = value
    x = Inputs(heads=h, window=5 if h == 64 else 0, budget=3 if h == 32 else 0, index=index, **fields)
    if fixture_sha256(x) != str(archive[prefix + ".input_sha256"]):
        raise ValueError("pinned fixture input SHA-256 mismatch")
    expected = archive[prefix]
    if expected.dtype != np.uint16 or expected.shape != (sum(CHUNKS), h, 256):
        raise ValueError("invalid pinned eager BF16 output layout")
    if hashlib.sha256(expected.tobytes()).hexdigest() != str(archive[prefix + ".eager_sha256"]):
        raise ValueError("pinned eager output SHA-256 mismatch")
    if checkpoint is not None:
        if str(archive["weights"]) != "checkpoint":
            raise ValueError("seeded capture supplied for a checkpoint run")
        base = f"model.layers.{0 if h == 32 else 2}.self_attn."
        params = {"kv_b_proj.weight": x.weight.reshape(h*448,512), "kv_a_layernorm.weight": x.norm,
                  "learnable_sink_param": x.sinks}
        for key, name in [("w_value","key_value_projection.weight"), ("w_gate","key_gate_projection.weight"),
                          ("ape","intra_group_ape"), ("norm","key_norm.weight"), ("token_norm","token_key_norm.weight")]:
            if index:
                params["compressed_indexer." + name] = index[key]
        for name, tensor in params.items():
            source = checkpoint.tensor(base + name)
            bits = f32_to_bf16_bits_np(tensor) if source.dtype == "bf16" else tensor.astype("<f4", copy=False)
            if source.shape != tensor.shape or hashlib.sha256(source.read()).digest() != hashlib.sha256(bits).digest():
                raise ValueError(f"pinned fixture differs from checkpoint tensor {base}{name}")
    return x, bf16_bits_to_f32_np(expected)


def reference_schema(x, source="reference"):
    n, h = len(x.thw), x.heads
    fields = dict(cos=("<f4",(n,32)), sin=("<f4",(n,32)),
                  kv=("<u2",(n,576)), q=("<u2",(n,h,256)), expanded=("<u2",(n,h,448)),
                  eager=("<u2",(n,h,256)), absorbed=("<u2",(n,h,256)),
                  absorbed_q=("<f4",(n,h,512)), context=("<f4",(n,h,512)))
    if x.index:
        fields.update(token=("<u2",(n,128)), pooled=("<u2",(n//4,128)), iq=("<u2",(n,16,128)),
                      groups=("<i4",(n,x.budget)), scores=("<f4",(n,n//4)))
    if source == "pinned":
        return {k: v for k, v in fields.items() if k in ("cos", "sin", "q", "kv", "expanded", "token", "pooled", "iq")}
    return fields


def capture_references(x, refs, prefix, source="reference"):
    out = {}
    for k, (dtype, shape) in reference_schema(x, source).items():
        value = f32_to_bf16_bits_np(refs[k]) if dtype == "<u2" else refs[k]
        arr = np.ascontiguousarray(value, dtype=dtype)
        if arr.shape != shape:
            raise ValueError(f"invalid reference stage {k}")
        key = prefix + "." + source + "." + k
        out[key] = arr
        out[key + ".sha256"] = hashlib.sha256(arr).hexdigest()
    return out


def restore_references(archive, x, prefix, source="reference"):
    refs = {}
    for k, (dtype, shape) in reference_schema(x, source).items():
        key = prefix + "." + source + "." + k
        arr = archive[key]
        if arr.shape != shape or arr.dtype != np.dtype(dtype):
            raise ValueError(f"invalid captured reference stage {k}")
        if hashlib.sha256(arr).hexdigest() != str(archive[key + ".sha256"]):
            raise ValueError(f"captured reference SHA-256 mismatch for {k}")
        refs[k] = bf16_bits_to_f32_np(arr) if dtype == "<u2" else arr
    return refs


def fixture(heads, checkpoint=None):
    rng = np.random.default_rng(8160 + heads)
    n = sum(CHUNKS)
    def normal(shape, scale=1):
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)

    # Round activation inputs once; each float32 exactly represents a BF16 payload.
    layer = 0 if heads == 32 else 2
    prefix = f"model.layers.{layer}.self_attn."
    def weight(name, shape, dtype="bf16", scale=1, offset=0):
        if checkpoint is None:
            x = normal(shape, scale) + np.float32(offset)
            return bf16(x) if dtype == "bf16" else x
        from tools.export_package import expect
        source = checkpoint.tensor(prefix + name)
        expect(source, dtype, shape)
        x = np.frombuffer(source.read(), dtype="<u2" if dtype == "bf16" else "<f4").reshape(shape)
        return bf16_bits_to_f32_np(x) if dtype == "bf16" else x

    p = np.arange(n, dtype=np.int32)
    thw = np.column_stack((p + 17, (p * 3 + 7) % 29, (p * 5 + 1) % 37))
    theta = 10_000_000 if heads == 32 else 10_000
    inv = (1 / np.power(np.float32(theta), np.arange(32, dtype="f4") / 32)).astype("f4")
    index = {}
    if heads == 32:
        def iw(name, shape, *args, **kwargs):
            return weight("compressed_indexer." + name, shape, *args, **kwargs)
        index = dict(projected=bf16(normal((n, 128))), q=bf16(normal((n, 16, 128))),
                     head=bf16(normal((n, 16))), token_norm=iw("token_key_norm.weight", (128,), scale=.1, offset=1),
                     w_value=iw("key_value_projection.weight", (128,128), "f32", .08),
                     w_gate=iw("key_gate_projection.weight", (128,128), "f32", .12),
                     ape=iw("intra_group_ape", (4,128), "f32", .5),
                     norm=iw("key_norm.weight", (128,), "f32", .1, 1))
    return Inputs(heads, 5 if heads == 64 else 0, 3 if heads == 32 else 0, thw, inv,
                  bf16(normal((n, 576))), weight("kv_a_layernorm.weight", (512,), scale=.1, offset=1),
                  bf16(normal((n, heads, 256))),
                  weight("kv_b_proj.weight", (heads*448, 512), scale=.04).reshape(heads, 448, 512),
                  weight("learnable_sink_param", (heads,), "f32", 2), bf16(normal((n, heads, 256))), index)


def oracle(x):
    pos = np.arange(len(x.thw))
    cos, sin = frequencies(x.thw, x.inv)
    kv, q = prepare(x.raw_kv, x.norm, cos, sin), rotate(x.raw_q, cos, sin)
    ref = dict(cos=cos, sin=sin, kv=kv, q=q)
    groups = None
    if x.index:
        a = x.index
        token = norm_bf16(a["projected"], a["token_norm"])
        pooled = pool_keys(token, a["w_value"], a["w_gate"], a["ape"], a["norm"], cos, sin)
        iq = rotate(a["q"], cos, sin)
        scores = index_scores(iq, a["head"], pooled, pos)
        groups = select_groups(scores, pos, x.budget)
        ref.update(token=token, pooled=pooled, iq=iq, scores=scores, groups=groups)
    mask = visibility(pos, len(q), x.window, groups)
    expanded = bf16(kv[:, :512] @ x.weight.transpose(0, 2, 1))
    ref["expanded"] = expanded.transpose(1, 0, 2)
    ref["eager"] = eager(q, kv, expanded, x.sinks, mask, x.gate)
    ref["absorbed_q"], ref["context"], ref["absorbed"] = absorbed(q, kv, x.weight, x.sinks, mask, x.gate)
    return ref
