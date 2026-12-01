"""Run the optional prefill entries and the existing scalar comparator on identical operands."""

from contextlib import contextmanager

import numpy as np

from .fixture import compare, metrics, pages_for, physical, tiles
from .pack import abi
from tools.test_hy4_mla_device import Device
from tools.test_hy4_mla_reference import visibility


@contextmanager
def device(ordinal, pack, mla_pack, *, trace=False):
    expected = abi(trace)
    with Device(ordinal, mla_pack) as dev:
        modules, functions = dev.driver.load_modules(pack)
        try:
            if set(functions) != set(expected):
                raise ValueError("unexpected prefill entry set")
            for name, (spec, _) in functions.items():
                signature = " ".join(f"{a['name']}:{a['type']}" for a in spec["arguments"])
                if (spec["entry_symbol"], signature, spec["num_warps"], spec["shared_memory_bytes"],
                    spec.get("hidden_arguments", [])) != (name, expected[name][1], 4, 0, []):
                    raise ValueError(f"invalid device ABI for {name}")
            dev.functions.update(functions)
            yield dev
        finally:
            dev.driver.unload(modules)


def check(dev, data, *, stages=None, observed=None, scalar=True):
    rows, heads, width = data["q"].shape
    end = len(data["kv"])
    past = end - rows
    shape = (rows, heads, width)
    indexed = heads == 32
    pages = pages_for(past)
    physical_kv, stride = physical(data["kv"], past, 64, pages if indexed else None)
    pages_ptr = dev.write(pages, "i4")
    old = dev.write(physical_kv, "u2")
    staged = dev.write(data["kv"][past:], "u2")
    q, weights, gate = (dev.write(data[name], "u2") for name in ("q", "w", "gate"))
    sinks = dev.write(data["sinks"], "f4")
    checks = {}
    scores = eager_scores = selected = eager_selected = 0
    if "iq" in data:
        groups = end // 4
        prev, stride_groups = physical(data["pooled"], past // 4, 16, pages)
        iq, head = (dev.write(data[k], "u2") for k in ("iq", "head"))
        scores = dev.empty((rows, groups), "f4")
        eager_scores = dev.empty((rows, groups), "f4")
        dots = dev.empty((rows,16,groups),"f4",fill=0) if stages is not None else None
        dev.run("hy4_prefill_index_scores", ((rows + 3) // 4, (groups + 15) // 16),
                iq, head, dev.write(prev, "u2"), pages_ptr, dev.write(data["pooled"][past // 4:], "u2"),
                scores, past, rows, groups, stride_groups, *(() if dots is None else (dots,)))
        dev.run("hy4_index_scores", ((groups + 3) // 4, rows), iq, head,
                dev.write(data["pooled"], "u2"), eager_scores, past, groups)
        got = dev.read(scores, (rows, groups), "f4")
        if dots is not None:
            checks["stage_raw_dots"] = metrics(dev.read(dots, (rows,16,groups), "f4"), stages["raw_dots"])
        if observed is not None:
            observed["scores"] = got
        checks["index_vs_frozen"] = compare(got, data["scores"], fp32=True)
        eager_score_array = dev.read(eager_scores, (rows, groups), "f4")
        checks["index_vs_scalar"] = compare(got, eager_score_array, fp32=True)
        if observed is not None:
            checks["scalar_index_vs_pinned"] = metrics(eager_score_array, data["scores"])
    if indexed:
        def select(score_ptr):
            out = dev.empty((rows, 512), "i4")
            dev.run("hy4_index_select", (rows, 1), score_ptr, out, past, end // 4, 512)
            return out
        selected = select(scores)
        eager_selected = select(eager_scores)
        got = dev.read(selected, (rows, 512), "i4")
        if observed is not None:
            observed["selected"] = got
        mask = visibility(np.arange(past, end), end, groups=got)
        pinned = np.unpackbits(data["pinned_mask"], axis=1, count=end, bitorder="little")
        missing = int((mask != pinned).sum())
        checks["device_selection_vs_pinned_token_mask"] = dict(passed=missing == 0, mismatches=missing,
                                                               elements=int(mask.size))
        for name, wanted in (("frozen", data["selected"]), ("scalar", dev.read(eager_selected, (rows, 512), "i4"))):
            diff = int((got != wanted).sum())
            checks["selected_vs_" + name] = dict(passed=diff == 0, elements=int(got.size), mismatches=diff)

    # The resident path aliases Q and output. Keep an independent input for the scalar comparator.
    scalar_q = dev.write(data["q"], "u2")
    grid = ((rows + 15) // 16, heads)
    trace_args = []
    trace_layout = {}
    if stages is not None:
        trace_layout = dict(expansion=(grid[0],end,heads,448), scaled=(rows,heads,end),
                            probability=(rows,heads,end), ungated=shape, sigmoid=shape)
        trace_args = [dev.empty(dims, "u2", fill=0) for dims in trace_layout.values()]
    if indexed:
        dev.run("hy4_prefill_dsa", grid, q, old, pages_ptr, staged, selected, weights, sinks, gate, q,
                past, rows, stride, *trace_args)
    else:
        dev.run("hy4_prefill_swa", grid, q, old, staged, weights, sinks, gate, q, past, rows, *trace_args)
    got = dev.read(q, shape, "u2")

    if observed is not None:
        observed["gated"] = got
    checks["prefill_vs_pinned_eager"] = compare(got, data["expected"])
    if "archived" in data:
        checks["prefill_vs_archived_o_proj_input"] = compare(got, data["archived"])
    if stages is not None:
        for (key, dims), ptr in zip(trace_layout.items(), trace_args, strict=True):
            trace = dev.read(ptr, dims, "u2")
            if key == "expansion":
                for q0, slots, _ in tiles(data):
                    wanted = np.zeros_like(stages[key])
                    wanted[slots] = stages[key][slots]
                    checks[f"stage_expansion_qtile_{q0//16}"] = metrics(trace[q0//16], wanted)
            else:
                checks["stage_"+key] = metrics(trace, stages[key])
    if not scalar:
        return checks

    # Expand each reference row once. The original scalar kernels then evaluate
    # exactly the same eager equations for all queries, with their own selection.
    first = 0 if indexed else max(0, past + 1 - 512)
    capacity = end if indexed else 512
    scalar_old = dev.write(data["kv"][:past], "u2") if indexed else old
    expanded = dev.empty((end - first, heads, 448), "u2")
    scalar_out = dev.empty(shape, "u2")
    dev.run("hy4_mla_expand_kv", (end - first, heads), scalar_old, staged, weights, expanded, past, capacity, first)
    dev.run("hy4_mla_eager_attention", (rows, heads), scalar_q, scalar_old, staged, expanded, eager_selected,
            sinks, gate, scalar_out, past, capacity, first, 0 if indexed else 512, 512 if indexed else 0)
    scalar = dev.read(scalar_out, shape, "u2")
    if observed is not None:
        observed["scalar_gated"] = scalar
    checks["prefill_vs_scalar"] = compare(got, scalar)
    checks["scalar_vs_pinned_eager"] = compare(scalar, data["expected"])
    return checks
