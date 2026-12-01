"""Replay the v1 A100 receipt at its reported worst coordinate using the frozen words."""

import numpy as np
from .fixture import bits, compare, floats, index_reference, tiles


def tc_step(total, products):
    # Diagnostic model, not a hardware specification. Align the eight exact
    # products and the carried FP32 accumulator, then truncate the group sum.
    # Instrumented v1 captures the actual hardware intermediate independently.
    x = products.astype("f8")
    peak = np.maximum(np.abs(total), np.max(np.abs(x),axis=-1))
    unit = np.ldexp(np.ones(peak.shape,dtype="f8"), np.frexp(peak)[1]-1-26)
    y = (np.trunc(total.astype("f8")/unit)+np.trunc(x/unit[...,None]).sum(-1))*unit
    nearest = y.astype("f4")
    return np.where(np.abs(nearest.astype("f8")) > np.abs(y), np.nextafter(nearest,np.float32(0)), nearest)


def tc_dot(products):
    total = np.zeros(products.shape[:-1],dtype="f4")
    for k in range(0,products.shape[-1],8):
        total = tc_step(total,products[...,k:k+8])
    return total


def modeled_expansion(z, w):
    # The original long cases have two dyadic weights per channel. Assemble
    # only nonzero K groups and retain their absolute order.
    result = np.empty((len(z),len(w)),dtype="u2")
    for d, matrix_row in enumerate(w):
        groups = np.unique(np.flatnonzero(matrix_row)//8)
        acc = np.zeros(len(z),dtype="f4")
        for group in groups:
            k = 8*group
            acc = tc_step(acc,z[:,k:k+8]*matrix_row[None,k:k+8])
        result[:,d] = bits(acc)
    return result


def online(scores, sink):
    def exp(x):
        return np.exp(np.asarray(x,dtype="f8")).astype("f4")
    m, den = np.float32(sink), np.float32(1)
    for i in range(0,len(scores),16):
        s = np.full(16,-np.inf,dtype="f4")
        tail = scores[i:i+16]
        s[:len(tail)] = tail
        nxt = max(m,s.max())
        x = exp(s-nxt)
        x = x[:8]+x[8:]
        for k in (4,2,1):
            x = x[:k]+x[k:]
        den = np.float32(np.float64(den)*exp(m-nxt)+x[0])
        m = nxt
    return bits(exp(scores-m)/den)


def witness(data, stages, receipt):
    physical = receipt["checks"]["prefill_vs_pinned_eager"]
    r,h,d = physical["worst_index"]
    q0,slots,visible = next((q,s,v) for q,s,v in tiles(data) if q <= r < q+len(v))
    kv = floats(data["kv"][slots])
    w = floats(data["w"][h])
    # At BOS the complete expansion is small. On the synthetic long operands
    # the first 192 channels and the observed value channel suffice.
    if len(slots)==1:
        cols = np.arange(448)
        ex = bits(tc_dot(w*kv[0,:512])).reshape(1,-1)
        value = ex[:,192+d]
    else:
        cols = np.r_[np.arange(192),192+d]
        ex = modeled_expansion(kv[:,:512], w[cols])
        value = ex[:,-1]
    key = np.concatenate((floats(ex[:,:192]),kv[:,512:]),axis=-1)
    sx = bits(floats(bits(tc_dot(key*floats(data["q"][r,h]))))*.0625)
    logits = floats(sx)
    live = visible[r-q0]
    logits[~live] = -np.inf
    probability = online(logits,data["sinks"][h])
    pv = bits(tc_dot(floats(probability)*floats(value)))
    gate = stages["sigmoid"][r,h,d]
    output = bits(floats(pv)*floats(gate)).item()
    expected = stages["gated"][r,h,d].item()
    ex_ref = stages["expansion"][slots,h][:,cols]
    def checked(a,b):
        return compare(np.asarray(a).reshape(-1),np.asarray(b).reshape(-1))
    result = dict(scope="host hypothesis at the original physical worst output; direct device trace is separate",
                  coordinate=[r,h,d],physical_actual=physical["worst_actual_bits"],
                  physical_expected=physical["worst_expected_bits"],modeled_actual=output,pinned_expected=expected,
                  reproduced=output==physical["worst_actual_bits"] and expected==physical["worst_expected_bits"],
                  expanded_key_and_value=checked(ex,ex_ref),
                  visible_scaled_qk=checked(sx[live],stages["scaled"][r,h,slots[live]]),
                  visible_probability=checked(probability[live],stages["probability"][r,h,slots[live]]),
                  pre_gate=dict(model=int(pv),pinned=int(stages["ungated"][r,h,d])),
                  gated_sigmoid_word=int(gate))
    if len(slots)==1:
        result.update(value_projection=dict(model=int(value[0]),pinned=int(stages["expansion"][0,h,192+d])),
                      normalized_probability=dict(model=int(probability[0]),pinned=int(stages["probability"][r,h,0])))
    if "iq" in data:
        n,rows=len(data["kv"]),len(data["q"])
        a=index_reference(data["iq"],data["head"],data["pooled"],np.arange(n-rows,n))
        old=compare(a,data["scores"],fp32=True)
        device=receipt["checks"]["index_vs_frozen"]
        keys=("bit_mismatches","over_1ulp","worst_actual_bits","worst_expected_bits","max_ordered_ulp","worst_index")
        result["old_head_fma_with_independent_dots"] = old
        result["same_index_distance_and_worst_words_as_device"] = all(old[k]==device[k] for k in keys)
    return result
