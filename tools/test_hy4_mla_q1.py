#!/usr/bin/env python3
"""Compare staged verification with separately committed serial Q1 attention on frozen operands."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

# The archived W8 operands include layer-0 and layer-2 projections on real checkpoint inputs.
FIXTURE = "2c43ac11673522a2c3567d4c8932b4c479a45c91bee69fd672eb065bdd1ad935"
DIRECT_REFERENCE = "1836973400b7cafd156d3844bf961bc4a70d5322c7ff664187f77f7bcf01ad8e"
BASE_MANIFEST = "50d33d0f8ec2473e409812723c2b56de83c7be2ed5508f424200ba170dd97648"
ORDERED_MANIFEST = "a03c65ac3a07b09ed49fedde339af8afc7eecc34906a7cc16907483cc730199a"
STRICT_MANIFEST = "ba437643fad95e6630e56db6be961e503792f6ea82c911cf1512caedbc71a3f3"


@dataclass(frozen=True)
class Case:
    source: str
    origin: int
    skip_queries: int
    tickets: tuple[int, ...]


CASES = {
    "trained_dsa": Case("trained_l0_m3", 0, 1, (2,)),
    "trained_swa": Case("trained_l2_m3", 0, 1, (2,)),
    # Drop whole pages and quartets. The original absolute RoPE positions stay in the operands.
    "page_boundary": Case("dsa_paged", 2048, 2, (6, 3)),
    "trained_sparse": Case("trained_l0_sparse", 0, 0, (6, 1)),
    "wrapped_swa": Case("swa_wrap", 0, 13, (6,)),
}


def verified(path, expected):
    with path.open("rb") as source:
        got = hashlib.file_digest(source, "sha256").hexdigest()
    if got != expected:
        raise ValueError(f"{path}: SHA-256 {got}, expected {expected}")
    return got


def operands(archive, case):
    prefix = case.source + "/operands/"
    data = {k: archive[prefix + k] for k in ("q", "kv", "gate", "w", "sinks", "iq", "head", "pooled")
            if prefix + k in archive}
    before = len(data["kv"]) - len(data["q"])
    first = before + case.skip_queries
    end = first + sum(case.tickets)
    if case.origin % 4 or case.origin >= first or end > len(data["kv"]):
        raise ValueError("invalid frozen verification span")
    data["kv"] = data["kv"][case.origin:end]
    if "pooled" in data:
        data["pooled"] = data["pooled"][case.origin//4:end//4]
    for key in ("q", "gate", "iq", "head"):
        if key in data:
            data[key] = data[key][case.skip_queries:end-before]
    return data, first - case.origin


def bits_result(actual, expected):
    import numpy as np
    from kernels.hy4_prefill_cuda.fixture import metrics
    if actual.dtype == np.int32:
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise ValueError("incompatible selected-group rows")
        changed = int(np.count_nonzero(actual != expected))
        return dict(elements=int(actual.size), bit_mismatches=changed, exact=changed == 0)
    m = metrics(actual, expected)
    keys = ("elements", "bit_mismatches", "max_ordered_ulp", "over_1ulp", "unexpected_nonfinite_or_mask")
    return dict(**{k: m[k] for k in keys}, exact=m["bit_mismatches"] == m["unexpected_nonfinite_or_mask"] == 0)


def host_direct_scores(dev, data, pages, old, stride, fresh, past, first, rows, groups):
    """The peer's direct CPU ABI consumes logical group rows."""
    import numpy as np
    committed = np.arange(past//4)
    pool = np.concatenate((old[pages[committed//16]*stride + committed%16], fresh))
    out = np.empty((rows, groups), dtype="f4")
    dots = np.empty((16, groups), dtype="f4")
    for r in range(rows):
        args = (data["iq"][first+r], data["head"][first+r], pool, dots, out[r])
        dev.direct.dll.scores(past+r+1, groups, *(a.ctypes.data for a in args))
    return out


def index(dev, data, pages, past, rows, first, strict, host):
    import numpy as np
    from kernels.hy4_prefill_cuda.fixture import physical
    from tools.test_hy4_mla_reference import select_groups

    groups = (past + rows) // 4
    scores_ptr = 0
    scores = None
    if past + rows > 2048:
        old, stride = physical(data["pooled"], past//4, 16, pages)
        old_ptr = dev.write(old, "u2")
        pages_ptr = dev.write(pages[:(past+63)//64], "i4")
        fresh = data["pooled"][past//4:groups]
        new_ptr = dev.write(fresh, "u2") if len(fresh) else 0
        iq = dev.write(data["iq"][first:first+rows], "u2")
        head = dev.write(data["head"][first:first+rows], "u2")
        scores_ptr = dev.empty((rows, groups), "f4")
        if strict and host:
            scores = host_direct_scores(dev, data, pages, old, stride, fresh, past, first, rows, groups)
        elif strict:
            for r in range(rows):
                dev.run("hy4_direct_q1_scores", ((groups+3)//4, 1), iq + r*16*128*2,
                        head + r*16*2, old_ptr, pages_ptr, new_ptr, scores_ptr + r*groups*4,
                        past, past + r, groups, stride)
        else:
            dev.run("hy4_fidelity_index_scores", ((groups+3)//4, rows), iq, head,
                    old_ptr, pages_ptr, new_ptr, scores_ptr, past, groups, stride, 0)
        if scores is None:
            scores = dev.read(scores_ptr, (rows, groups), "f4")
    if host:
        dense = np.zeros((rows, groups), dtype="f4") if scores is None else scores
        selected = select_groups(dense, np.arange(past, past+rows), 512)
        return scores, selected, 0
    ptr = dev.empty((rows, 512), "i4")
    dev.run("hy4_index_select", (rows, 1), scores_ptr, ptr, past, groups, 512)
    return scores, dev.read(ptr, (rows, 512), "i4"), ptr


def token_slots(position, selected):
    import numpy as np
    if selected is None:
        return np.arange(max(0, position-511), position+1)
    if selected.shape != (512,) or selected.dtype != np.int32:
        raise ValueError("expected 512 signed group IDs from the selector")
    own = position // 4
    live = min(own, 511) + 1
    ids = selected[:live]
    if (ids[0] < 0 or ids[-1] != own or (np.diff(ids) <= 0).any() or (selected[live:] != -1).any()):
        raise ValueError(f"invalid physical group selection at position {position}")
    slots = (ids[:, None] * 4 + np.arange(4)).ravel()
    return slots[slots <= position]


def host_direct_attention(dev, slots, gathered, expansion, query, sinks, gate, context):
    """Restore absolute slots for the direct CPU ABI from the same compact gather as the GPU."""
    import numpy as np
    heads = len(query)
    full_kv = np.empty((context, 576), dtype="u2")
    full_kv[slots] = gathered
    full_expansion = np.empty((context, heads, 448), dtype="u2")
    full_expansion[slots] = expansion[slots]
    scaled = np.empty((heads, context), dtype="u2")
    probability = np.empty_like(scaled)
    ungated, sigmoid, gated = (np.empty_like(query) for _ in range(3))
    args = (slots.astype("i4"), query, full_kv, full_expansion, sinks, gate,
            scaled, probability, ungated, sigmoid, gated)
    dev.direct.dll.attention(context, heads, len(slots), *(a.ctypes.data for a in args))
    return gated


def ticket(dev, data, start, first, rows, weight, sinks, host_expansion, strict):
    """Run one immutable ticket. A serial ticket has a larger committed cut and one fresh row."""
    import numpy as np
    from kernels.hy4_prefill_cuda.fixture import physical, pages_for

    past = start + first
    heads = data["q"].shape[1]
    indexed = heads == 32
    host = host_expansion is not None
    pages = pages_for(len(data["kv"])) if indexed else None
    bank, stride = physical(data["kv"], past, 64, pages)
    staged = data["kv"][past:past+rows]
    if indexed:
        scores, ids, ids_ptr = index(dev, data, pages, past, rows, first, strict, host)
    else:
        scores, ids, ids_ptr = None, None, 0
    if not host:
        bank_ptr = dev.write(bank, "u2")
        page_ptr = dev.write(pages[:(past+63)//64], "i4") if indexed else 0
        stage_ptr = dev.write(staged, "u2")
    query = dev.write(data["q"][first:first+rows], "u2")
    gate = dev.write(data["gate"][first:first+rows], "u2")
    results = []
    for r in range(rows):
        pos = past + r
        selected = ids[r] if indexed else None
        slots = token_slots(pos, selected)
        n = len(slots)
        group_ptr = ids_ptr + r*512*4 if indexed and not host else 0
        with dev.scope():
            if host:
                gathered = np.empty((n, 576), dtype="u2")
                old = slots < past
                earlier = slots[old]
                loc = pages[earlier//64] * stride + earlier%64 if indexed else earlier%512
                gathered[old] = bank[loc]
                gathered[~old] = staged[slots[~old]-past]
                kv = dev.write(gathered, "u2")
                ex = dev.write(host_expansion[slots], "u2")
            else:
                kv = dev.empty((n, 576), "u2")
                dev.run("hy4_mla_gather", (n, 1), bank_ptr, page_ptr, stage_ptr, group_ptr, kv,
                        past, r, 0 if indexed else 512, stride)
                gathered = dev.read(kv, (n, 576), "u2")
                ex = dev.empty((n, heads, 448), "u2")
                dev.run("hy4_fidelity_expand_kv", (n, heads), kv, weight, ex, pos+1)
            offset = r*heads*256*2
            target = query + offset
            if strict and host:
                gated = host_direct_attention(dev, slots, gathered, host_expansion,
                                              dev.read(target, (heads, 256), "u2"), data["sinks"],
                                              data["gate"][first+r], pos+1)
            elif strict:
                dev.run("hy4_direct_q1_attention", (heads, 1), target, kv, ex, group_ptr, sinks,
                        gate + offset, target, n, pos+1)
            else:
                dev.run("hy4_fidelity_eager", (1, heads), target, kv, ex, sinks, gate + offset,
                        target, n, 1, pos+1)
            if not (strict and host):
                gated = dev.read(target, (heads, 256), "u2")
            computed = None if scores is None else scores[r]
            causal = computed is None or (np.isfinite(computed[:pos//4]).all()
                                           and np.isneginf(computed[pos//4:]).all())
            results.append(dict(gated=gated, selected=selected, scores=computed,
                                causal=bool(causal), gathered=bits_result(gathered, data["kv"][slots])))
    return results


def run_case(dev, archive, direct, case, strict, host):
    data, start = operands(archive, case)
    weight, sinks = dev.write(data["w"], "u2"), dev.write(data["sinks"], "f4")
    result = dict(source=case.source, origin=case.origin, past=start, tickets=case.tickets, rows=[])
    expanded = reference_expansion = None
    if host:
        # All verification plans have a nonempty prefix. This scalar pack's KV projection for
        # context > 1 is row-local, so evaluate each source token once for the entire host replay.
        n, heads = len(data["kv"]), data["q"].shape[1]
        ptr = dev.empty((n, heads, 448), "u2")
        dev.run("hy4_fidelity_expand_kv", (n, heads), dev.write(data["kv"], "u2"), weight, ptr, n)
        expanded = dev.read(ptr, (n, heads, 448), "u2")
        reference_expansion = archive[case.source + "/stages/expansion"][case.origin:case.origin+n]
        result["expanded_kv_vs_frozen"] = bits_result(expanded, reference_expansion)
    row = 0
    for count in case.tickets:
        with dev.scope():
            staged = ticket(dev, data, start, row, count, weight, sinks, expanded, strict)
        for candidate in staged:
            pos = start + row
            with dev.scope():
                serial, = ticket(dev, data, start, row, 1, weight, sinks, reference_expansion, strict)
            checks = dict(gated=bits_result(candidate["gated"], serial["gated"]),
                          staged_gather=candidate["gathered"], serial_gather=serial["gathered"])
            if serial["selected"] is not None:
                checks["selected"] = bits_result(candidate["selected"], serial["selected"])
            if serial["scores"] is not None:
                own = pos // 4
                checks["finite_scores"] = bits_result(candidate["scores"][:own], serial["scores"][:own])
            passed = candidate["causal"] and serial["causal"] and all(v["exact"] for v in checks.values())
            result["rows"].append(dict(position=pos, query_rows=1, context_rows=pos+1, passed=passed,
                                       causal_mask=candidate["causal"] and serial["causal"], checks=checks))
            row += 1
    result["passed"] = all(r["passed"] for r in result["rows"]) and result.get("expanded_kv_vs_frozen", {}).get("exact", True)
    # The direct upstream archive records the last physical row on the original history.
    # Retain this evidence separately from equivalence to the selected resident predictor.
    if direct is not None and case.source in ("trained_l0_sparse", "swa_wrap"):
        result["pinned_direct_q1_final_gated"] = bits_result(serial["gated"], direct[case.source + "/expected"][0])
        if serial["scores"] is not None:
            result["pinned_direct_q1_final_scores"] = bits_result(serial["scores"], direct[case.source + "/scores"][0])
            result["pinned_direct_q1_final_selected"] = bits_result(serial["selected"], direct[case.source + "/selected"][0])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--fixture", type=Path, help="frozen W8 prefill fixture.npz")
    parser.add_argument("--direct-reference", type=Path, help="W9 direct-q1.npz for pinned diagnostics")
    parser.add_argument("--packs", type=Path, help="parent of mla and mla_fidelity packs")
    parser.add_argument("--strict-q1", action="store_true", help="select direct-Q1 arithmetic and its pinned device pack")
    parser.add_argument("--case", choices=CASES, action="append", dest="cases")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    cases = args.cases or list(CASES)
    if not (args.cpu or args.execute):
        print(json.dumps(dict(dry_run=True, cases=cases, fixture_sha256=FIXTURE)))
        return 0
    if not args.fixture or (args.execute and not args.packs):
        parser.error("provide --fixture, and for device execution provide --packs")
    import numpy as np
    from kernels.hy4_mla_cuda.pack import FIDELITY_ABI
    from tools.test_hy4_mla_fidelity import Host
    verified(args.fixture, FIXTURE)
    report = dict(device_executed=args.execute, fixture_sha256=FIXTURE, cases={}, pack_manifests={},
                  predictor="strict_direct_q1" if args.strict_q1 else "resident_scalar_q1")
    with ExitStack() as stack:
        archive = stack.enter_context(np.load(args.fixture, allow_pickle=False))
        direct = None
        if args.direct_reference:
            report["direct_reference_sha256"] = verified(args.direct_reference, DIRECT_REFERENCE)
            direct = stack.enter_context(np.load(args.direct_reference, allow_pickle=False))
        if args.cpu:
            temp = stack.enter_context(tempfile.TemporaryDirectory())
            dev = Host(temp)
            if args.strict_q1:
                from kernels.hy4_prefill_cuda.direct_fixture import Host as DirectHost
                dev.direct = DirectHost(temp)
        else:
            from tools.test_hy4_mla_device import Device
            extra = [(args.packs/"mla_fidelity", FIDELITY_ABI)]
            hashes = {"mla": BASE_MANIFEST, "mla_fidelity": ORDERED_MANIFEST}
            if args.strict_q1:
                extra.append((args.packs/"direct_q1", {"hy4_direct_q1_scores", "hy4_direct_q1_attention"}))
                hashes["direct_q1"] = STRICT_MANIFEST
            for name, digest in hashes.items():
                report["pack_manifests"][name] = verified(args.packs/name/"manifest.json", digest)
            dev = stack.enter_context(Device(args.device, args.packs/"mla", extra))
        for name in cases:
            with dev.scope():
                result = run_case(dev, archive, direct, CASES[name], args.strict_q1, args.cpu)
            report["cases"][name] = result
            print(f"{name} positions {result['past']}..{result['rows'][-1]['position']} exact={result['passed']}", flush=True)
    report["matched_serial_bit_exact"] = all(case["passed"] for case in report["cases"].values())
    pinned = [stage["exact"] for case in report["cases"].values() for name, stage in case.items()
              if name.startswith("pinned_direct_q1_")]
    report["pinned_direct_q1_bit_exact"] = all(pinned) if pinned else None
    report["passed"] = report["matched_serial_bit_exact"] and not (args.strict_q1 and pinned and not all(pinned))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
