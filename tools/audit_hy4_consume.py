"""Recompute W12 consume timings and active work from the original trained 14K rounds."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

SAMPLED = "d38c04dd40a737a91db2e7f2be5d800d8474444312f795880647e5081c9f131b"
NORMAL = "0056dbc8fdebbbe465b6ab7936e8c6c9321d5a2a71a3be624c3bda3dc5616241"
SUMMARY = "a47907ed9d1ba98f4ec1d3e49d7c9f6845ef29fc5589a6db3579b7a040d57b21"
W12 = "ec13198315983a671b939939a1d4371bab30db42ffb9627e47956eeddf75db4d"


def read(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"unexpected artifact {path}")
    return json.loads(raw)


def aggregate(ticket):
    grouped = defaultdict(list)
    for rank in ticket["kv_diagnostic"]:
        if (rank["ticket"], rank["absolute_start"]) != (ticket["ticket"], ticket["past"]):
            raise ValueError("rank timing belongs to a different prefill ticket")
        for layer in rank["layers"]:
            indexed = layer["indexed"]
            heads = 32 if indexed else 64
            expected = ticket["past"]
            for slab in layer["slabs"]:
                start, rows, capacity = (slab[k] for k in ("absolute_start", "rows", "capacity"))
                visible = [4*min(511, p//4) + p%4 + 1 if indexed else min(512, p+1)
                           for p in range(start, start+rows)]
                stripe = min(heads, 65536//capacity)
                if (start != expected or capacity != min(start+rows, rows*2048 if indexed else 511+rows)
                        or slab["chronological_counts"] != visible or not slab["query_output_alias"]
                        or slab["head_stripes"] != (heads+stripe-1)//stripe):
                    raise ValueError("captured slab differs from resident W12 geometry")
                grouped[rank["rank"], "dsa" if indexed else "swa"].append(
                    dict(layer=layer["layer"], absolute_start=start, rows=rows, capacity=capacity,
                         visible=visible, heads=heads, stripe_heads=stripe, calls=slab["head_stripes"],
                         union=slab["union_len"], timing={key: slab[key] for key in
                                                        ("map_ms", "project_ms", "consume_ms")}))
                expected += rows
            if expected != ticket["past"]+ticket["rows"]:
                raise ValueError("incomplete layer")
    totals = []
    for (rank, kind), slabs in sorted(grouped.items()):
        pairs = sum(sum(s["visible"])*s["heads"] for s in slabs)
        timings = {key: sum(s["timing"][key] for s in slabs) for key in slabs[0]["timing"]}
        totals.append(dict(rank=rank, kind=kind, layers=len({s["layer"] for s in slabs}), slabs=slabs,
                           calls=sum(s["calls"] for s in slabs), ctas=sum(s["rows"]*s["heads"] for s in slabs),
                           head_pairs=pairs, qk_fma=pairs*256, pv_mul=pairs*256, pv_add=pairs*256,
                           logical_kv_payload_bytes=pairs*2*(192+64+256), **timings))
    return totals


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("original_run", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    normal, sampled = [read(args.original_run / f"trained/{arm}/14K-50/rounds.jsonl", pin)
                       for arm, pin in (("normal", NORMAL), ("sampled", SAMPLED))]
    summary = read(args.summary, SUMMARY)
    for field in ("output_ids", "prompt_ids_sha256", "reuse_kv_prefill_pack", "checkpoint_revision"):
        if normal[field] != sampled[field]:
            raise ValueError(f"sampled and normal traces differ at {field}")
    if sampled["reuse_kv_prefill_pack"]["cubin_sha256"] != W12:
        raise ValueError("incorrect consume baseline")
    out = []
    for point in summary["points"]:
        past, rows = point["past"], point["rows"]
        ordinary, captured = [next(r for r in source["prefill_forwards"]
                                   if (r["past"], r["rows"]) == (past, rows)) for source in (normal, sampled)]
        totals = aggregate(captured)
        total = sum(group["consume_ms"] for group in totals)
        if abs(total-point["sampled_leaf_ms"]["consume"]) > 1e-8:
            raise ValueError("consume total disagrees with the stage audit")
        out.append(dict(past=past, rows=rows, normal_wall_ms=ordinary["elapsed_ns"]/1e6,
                        sampled_wall_ms=captured["elapsed_ns"]/1e6, consume_ms=total, ranks=totals))
    print(json.dumps(dict(sampled_sha256=SAMPLED, normal_sha256=NORMAL, stage_audit_sha256=SUMMARY,
                          cubin_sha256=W12, symbol="hy4_reuse_consume", tickets=out), indent=2))


if __name__ == "__main__":
    main()
