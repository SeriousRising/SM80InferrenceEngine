"""Portable operands, per-query masks and work counts for the Hy4 prefill gate."""

import hashlib
import numpy as np

from tools._cuda_test_common import bf16_bits_to_f32_np as floats, f32_to_bf16_bits_np as bits
from tools.test_hy4_mla_reference import select_groups, visibility

TRAINED = {"trained_l0_m3": (0, 3, 32), "trained_l2_m3": (0, 3, 64),
           "trained_l0_sparse": (2111, 7, 32)}

FORMAT = "hy4-prefill-fixture/v1"


def digest(arrays):
    h = hashlib.sha256()
    for key in sorted(arrays):
        a = np.asarray(arrays[key])
        h.update(f"{key} {a.dtype.str} {a.shape}\n".encode())
        h.update(np.ascontiguousarray(a).view(np.uint8))
    return h.hexdigest()


def compare(actual, expected, *, fp32=False):
    """One ordered ULP on every finite value. Signed zeros share an ordinal."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or actual.size == 0:
        raise ValueError(f"invalid comparison shapes {actual.shape}, {expected.shape}")
    if fp32:
        a, b = actual.astype("f4", copy=False), expected.astype("f4", copy=False)
        ab, bb, sign = a.view("u4"), b.view("u4"), 1 << 31
    else:
        if actual.dtype != np.uint16 or expected.dtype != np.uint16:
            raise ValueError("BF16 comparisons require original uint16 bits")
        ab, bb, sign = actual, expected, 1 << 15
        a, b = floats(ab), floats(bb)

    def ordered(raw):
        raw = raw.astype(np.int64)
        return np.where(raw & sign, sign - (raw & (sign - 1)), sign + raw)

    # Only the reference's causal IndexPool masks may contain minus infinity.
    masked = np.isneginf(b) if fp32 else np.zeros(b.shape, dtype=bool)
    bad = (~np.isfinite(a) | ~np.isfinite(b)) & ~(masked & np.isneginf(a))
    finite = np.isfinite(a) & np.isfinite(b)
    delta = np.where(finite, np.abs(ordered(ab) - ordered(bb)), 0)
    near = finite & (np.abs(b) <= 2.0**-10)
    i = np.unravel_index(np.argmax(delta), a.shape)
    return dict(passed=not bool(bad.any() or (delta > 1).any()), elements=int(b.size),
                dtype="fp32" if fp32 else "bf16", bit_mismatches=int((ab != bb).sum()),
                reference_masked=int(masked.sum()), unexpected_nonfinite_or_mask=int(bad.sum()),
                max_ordered_ulp=int(delta.max()), over_1ulp=int((delta > 1).sum()),
                near_zero_abs_threshold=2.0**-10, near_zero_elements=int(near.sum()),
                near_zero_max_ordered_ulp=int(delta[near].max(initial=0)),
                near_zero_over_1ulp=int(((delta > 1) & near).sum()),
                worst_index=list(map(int, i)), worst_actual_bits=int(ab[i]), worst_expected_bits=int(bb[i]))


def metrics(actual, expected):
    """Bound memory while preserving full-tensor ordered ULP, indices and signs."""
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or a.dtype != b.dtype or not a.size:
        raise ValueError("incompatible stage tensors")
    template = None
    fp32 = a.dtype == np.float32
    word = "u4" if fp32 else "u2"
    for start in range(0, a.size, 1 << 18):
        x, y = a.reshape(-1)[start:start+(1 << 18)], b.reshape(-1)[start:start+(1 << 18)]
        z = compare(x, y, fp32=fp32)
        if template is None:
            total = dict(z)
            for k in ("elements", "bit_mismatches", "reference_masked", "unexpected_nonfinite_or_mask",
                      "over_1ulp", "near_zero_elements", "near_zero_over_1ulp"):
                total[k] = 0
            total.update(max_ordered_ulp=-1, first_bit_mismatch=None)
            template = total
        total["passed"] &= z["passed"]
        for k in ("elements", "bit_mismatches", "reference_masked", "unexpected_nonfinite_or_mask",
                  "over_1ulp", "near_zero_elements", "near_zero_over_1ulp"):
            total[k] += z[k]
        total["near_zero_max_ordered_ulp"] = max(total["near_zero_max_ordered_ulp"],z["near_zero_max_ordered_ulp"])
        if total["first_bit_mismatch"] is None and z["bit_mismatches"]:
            loc = int(np.flatnonzero(x.view(word) != y.view(word))[0])
            total["first_bit_mismatch"] = dict(index=list(map(int,np.unravel_index(start+loc,a.shape))),
                                                actual_bits=int(x.view(word)[loc]), expected_bits=int(y.view(word)[loc]))
        if z["max_ordered_ulp"] > total["max_ordered_ulp"]:
            loc = start + z["worst_index"][0]
            total.update(max_ordered_ulp=z["max_ordered_ulp"], worst_index=list(map(int,np.unravel_index(loc,a.shape))),
                         worst_actual_bits=z["worst_actual_bits"], worst_expected_bits=z["worst_expected_bits"])
    return total


def physical(rows, past, page, pages=None):
    """Make unmapped slots NaNs. DSA pages are reversed and separated by two guard pages."""
    if pages is None:
        bank = np.full((512, rows.shape[1]), 0x7fc1, np.uint16)
        ids = np.arange(max(0, past - 512), past)
        bank[ids % 512] = rows[ids]
        return bank, 0
    stride = page * 3
    bank = np.full((max(1, len(pages)) * stride, rows.shape[1]), 0x7fc1, np.uint16)
    ids = np.arange(past)
    bank[pages[ids // page] * stride + ids % page] = rows[:past]
    return bank, stride


def pages_for(past):
    return np.arange((past + 63) // 64, dtype=np.int32)[::-1].copy()


def tiles(data):
    rows, heads, _ = data["q"].shape
    past = len(data["kv"]) - rows
    for start in range(0, rows, 16):
        positions = np.arange(past + start, past + min(start + 16, rows))
        if heads == 64:
            slots = np.arange(max(0, positions[0] + 1 - 512), positions[-1] + 1)
            mask = (positions[:, None] >= slots) & (slots > positions[:, None] - 512)
        else:
            lists = data["selected"][start:start + len(positions)]
            members = {}
            for r, groups in enumerate(lists):
                for g in groups[groups >= 0]:
                    members[int(g)] = members.get(int(g), 0) | (1 << r)
            groups = np.array(sorted(members))
            slots = (groups[:, None] * 4 + np.arange(4)).ravel()
            slots = slots[slots <= positions[-1]]
            masks = np.array([members[int(g)] for g in slots // 4])
            mask = ((masks & (1 << np.arange(len(positions))[:, None])) != 0) & (slots <= positions[:, None])
        yield start, slots, mask


def work(data):
    rows, heads, _ = data["q"].shape
    past = len(data["kv"]) - rows
    counts = [(len(s), int(mask.sum())) for _, s, mask in tiles(data)]
    tiles_per_head = sum((k + 15) // 16 for k, _ in counts)
    blocks = tiles_per_head * heads
    result = dict(past=past, queries=rows, heads=heads, attention_ctas=(rows + 15) // 16 * heads,
                  causal_query_key_pairs=sum(n for _, n in counts),
                  union_keys_per_query_tile=[k for k, _ in counts], key_tiles_per_head_per_pass=tiles_per_head,
                  projection_mma_flops=blocks * 2 * 16 * 512 * (192 + 448),
                  qk_mma_flops=blocks * 2 * 2 * 16 * 16 * 256,
                  pv_mma_flops=blocks * 2 * 16 * 16 * 256)
    if "iq" in data:
        groups = len(data["pooled"])
        own = (past + np.arange(rows)) // 4
        result.update(index_groups=groups, index_score_ctas=((rows + 3) // 4) * ((groups + 15) // 16),
                      index_live_scores=int(own.sum()), index_score_outputs=rows * groups,
                      index_mma_flops=int(((own + 15) // 16).sum()) * 2 * 16 * 16 * 128)
    return result


def index_reference(iq, head, pooled, positions):
    # Round once per signed head FMA like the scalar scorer. The integer fixtures
    # have exact dots. The separate trained-weight case also measures dot-order drift.
    dots = np.maximum(0, floats(iq) @ floats(pooled).T)
    weights = floats(head) * np.float32(1 / np.sqrt(16 * 128))
    scores = np.zeros((len(iq), len(pooled)), dtype="f4")
    for h in range(16):
        scores[:] = scores.astype("f8") + weights[:, h, None].astype("f8") * dots[:, h]
    scores[np.arange(len(pooled)) >= positions[:, None] // 4] = -np.inf
    return scores


def synthetic(past, rows, heads, seed):
    rng = np.random.default_rng(seed)
    end = past + rows
    data = dict(q=bits(rng.standard_normal((rows, heads, 256), dtype="f4") * .5),
                kv=bits(rng.standard_normal((end, 576), dtype="f4")),
                gate=bits(rng.standard_normal((rows, heads, 256), dtype="f4")),
                sinks=np.linspace(-3, 8, heads, dtype="f4"))
    # Train-independent, head-specific signed expansion. The small V channel
    # creates nonzero near-zero outputs in addition to ordinary cancellation.
    w = np.zeros((heads, 448, 512), dtype=np.uint16)
    for h in range(heads):
        d = np.arange(448)
        w[h, d, (d * 19 + h * 7) % 512] = bits(rng.choice([-.5, .25, 1.], len(d)))
        w[h, d, (d * 19 + h * 7 + 1) % 512] = bits(rng.choice([-.25, .5], len(d)))
        w[h, 192] = 0
        w[h, 192, h] = bits(2.0**-16)
    data["w"] = w
    if heads == 32:
        positions = past + np.arange(rows)
        if end > 2048:
            data["iq"] = bits(rng.integers(-5, 6, size=(rows, 16, 128)))
            data["pooled"] = bits(rng.integers(-5, 6, size=(end // 4, 128)))
            data["head"] = bits(rng.standard_normal((rows, 16), dtype="f4"))
            scores = index_reference(data["iq"], data["head"], data["pooled"], positions)
            data["scores"] = scores
        else:
            scores = np.zeros((rows, end // 4), dtype="f4")
        data["selected"] = select_groups(scores, positions, 512)
    return data


def logical_mask(data):
    rows, heads, _ = data["q"].shape
    end = len(data["kv"])
    return visibility(np.arange(end - rows, end), end, 512 if heads == 64 else 0, data.get("selected"))


def faithful_work(data):
    """Issued warp MMA counts include the 15 zero inner coordinates."""
    rows, heads, _ = data["q"].shape
    n = len(data["kv"])
    key_tiles = terms = 0
    for _, slots, _ in tiles(data):
        key_tiles += len(np.unique(slots // 16)) if heads == 64 else (len(slots) + 15) // 16
        terms += len(np.unique(slots // 2)) * 2
    visits = key_tiles * heads
    proj = 0 if n == 1 else visits * (2*192+448)//8 * 512
    qk = visits * 3 * 2 * 256
    pv = heads * terms * (256//8)
    idx = 0
    if "iq" in data:
        idx = int((((np.arange(n-rows,n)//4) + 15)//16).sum()) * 2 * 128
    return dict(past=n-rows,queries=rows,heads=heads,attention_ctas=(rows+15)//16*heads,
                visible_query_key_pairs=int(logical_mask(data).sum()),key_tiles_per_head_per_pass=key_tiles,
                attention_passes=3,projection_rank1_mma=proj,qk_rank1_mma=qk,pv_rank1_mma=pv,
                index_rank1_mma=idx,issued_tensor_flops=(proj+qk+pv+idx)*2*16*8*16,
                bos_projection_scalar_fmas=visits*(2*192+448)*512 if n==1 else 0)
