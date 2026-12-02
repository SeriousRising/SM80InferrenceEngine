"""Pinned Hy4 text tensor inventory and logical work for the supported native splits.

Source bytes assume one read of each reachable weight per invocation. They are
independent of physical address traffic, scratch expansion, caching and rereads.
"""

import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import bench_hy4 as bench
from export_package import DTYPE_BYTES, SAFETENSORS_DTYPES
from hy4_package import (
    HEAD,
    PINS_PATH,
    Reference,
    native_storage,
    schema_digest,
    source_group,
)

HEADERS = ROOT / "tests/fixtures/hy4_pinned_headers.json.gz"
HEADER_DIGEST = "781ed2be3d81a7c4a648471aeb1afb53639fa1c0f36677eb4443a50febbb2145"
SPLIT = 22
DSA = (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)
GROUP, SELECTED, WINDOW = 4, 512, 512
KV_BYTES, INDEX_BYTES = (512 + 64) * 2, 128 * 2
POOL_WEIGHTS = {"key_value_projection.weight", "key_gate_projection.weight", "intra_group_ape", "key_norm.weight"}
SCORE_WEIGHTS = {"query_projection.weight", "head_weight_projection.weight"}
require = bench.require


def inventory(path=HEADERS):
    """Validate exact names, placements, dtypes, offsets, sizes and model config without accessing a shard."""
    with gzip.open(path, "rt") as f:
        fixture = json.load(f)
    pins = bench.read_json(PINS_PATH)
    headers = fixture["headers"]
    require(
        bench.digest(headers) == HEADER_DIGEST and set(headers) == set(pins["shards"]), "wrong pinned shard headers"
    )
    for filename, key in (("config.json", "config_sha256"), ("model.safetensors.index.json", "index_sha256")):
        require(bench.sha(fixture[filename].encode()) == pins[key], "metadata pin mismatch")
    weight_map = json.loads(fixture["model.safetensors.index.json"])["weight_map"]
    refs = defaultdict(list)
    counts, categories = Counter(), Counter()
    by_layer = [Counter() for _ in range(42)]
    seen = set()
    for filename, header in headers.items():
        start = 8 + len(header.encode("ascii"))
        end = start
        entries = json.loads(header)
        entries.pop("__metadata__", None)
        for name, data in sorted(entries.items(), key=lambda item: item[1]["data_offsets"][0]):
            lo, hi = data["data_offsets"]
            shape, dtype = tuple(data["shape"]), SAFETENSORS_DTYPES[data["dtype"]]
            size = hi - lo
            require(
                weight_map[name] == filename
                and name not in seen
                and end == start + lo
                and size == math.prod(shape) * DTYPE_BYTES[dtype],
                "invalid tensor extent or index",
            )
            seen.add(name)
            end = start + hi
            group = source_group(name)
            counts[group] += 1
            if group == "vision":
                categories["vision"] += size
                continue
            storage = native_storage(name, dtype)
            host = (
                group == "embedding"
                or storage in ("fp8-row", "fp8-row-scale")
                or name.endswith("engram_layer.lookup_table")
            )
            refs[group].append(
                Reference(name, "host" if host else "device", dtype, shape, storage, filename, start + lo, size)
            )
            if group == "dfly2":
                part = (
                    "correction"
                    if ".hidden_correction." in name
                    else "confidence"
                    if ".confidence_head." in name
                    else "backbone"
                )
                categories["draft_" + part] += size
            elif group == "head":
                categories["vocab_head" if name == HEAD else "final_norm_and_hc_head"] += size
            elif host:
                categories["host_embedding" if group == "embedding" else "host_engram"] += size
            else:
                layer = by_layer[int(group.split(".")[1])]
                if ".mlp.experts." in name:
                    require(shape[0] == 512 and size % 512 == 0, "invalid expert axis")
                    layer["per_expert"] += size // 512
                    categories["routed_experts"] += size
                else:
                    suffix = name.split("compressed_indexer.")[-1]
                    category = (
                        "pool_weights"
                        if suffix in POOL_WEIGHTS
                        else "score_weights"
                        if suffix in SCORE_WEIGHTS
                        else "always"
                    )
                    layer[category] += size
                    categories["layer_nonexpert"] += size
        require(end == pins["shards"][filename]["bytes"], "shard extent differs from pin")
    require(
        seen == weight_map.keys() and {k: schema_digest(v) for k, v in refs.items()} == pins["groups"],
        "reference package reachability or schema differs from frozen checkpoint",
    )
    return {
        "header_set_sha256": HEADER_DIGEST,
        "checkpoint": [pins["model"], pins["revision"]],
        "shards": len(headers),
        "tensors": len(seen),
        "tensor_count_by_group": dict(counts),
        "file_bytes": sum(s["bytes"] for s in pins["shards"].values()),
        "tensor_bytes": sum(categories.values()),
        "native_head_shape": list(next(r.shape for r in refs["head"] if r.name == HEAD)),
        "source_bytes": dict(categories),
        "layer_source_bytes": [dict(c) for c in by_layer],
    }


def visible_sparse(position):
    return min(position // GROUP, SELECTED - 1) * GROUP + position % GROUP + 1


def target_source(inv, counts, past=None, rows=None, *, split=SPLIT):
    """All-branch footprint when past is None (the independent audit's assumption)."""
    require(
        counts is None or (len(counts) == 41 and all(type(n) is int and 16 <= n <= 512 for n in counts)),
        "bad expert unions",
    )
    conditional = past is not None
    require(type(split) is int and split in (21, 22, 23), "invalid Hy4 target split")
    if conditional:
        require(type(past) is int and past >= 0 and type(rows) is int and rows > 0, "invalid target positions")
    ranks = [Counter(), Counter()]
    for i, sizes in enumerate(inv["layer_source_bytes"]):
        rank = ranks[int(i >= split)]
        rank["nonexpert"] += sizes["always"]
        if not conditional or past + rows > GROUP * SELECTED:
            rank["nonexpert"] += sizes.get("score_weights", 0)
        if not conditional or (past + rows) // GROUP > past // GROUP:
            rank["nonexpert"] += sizes.get("pool_weights", 0)
        if i and counts is not None:
            rank["experts"] += sizes["per_expert"] * counts[i - 1]
    ranks[1]["nonexpert"] += inv["source_bytes"]["final_norm_and_hc_head"] + inv["source_bytes"]["vocab_head"]
    return [
        dict(
            r,
            experts=r["experts"] if counts is not None else None,
            total=sum(r.values()) if counts is not None else None,
        )
        for r in ranks
    ]


def target_cache(past, rows, *, split=SPLIT):
    """Logical BF16 cache operands for the target. A read is counted per query, before cache/tile reuse."""
    require(
        type(past) is int and past >= 0 and type(rows) is int and rows > 0 and past + rows <= 1_048_576,
        "target positions exceed the model context",
    )
    require(type(split) is int and split in (21, 22, 23), "invalid Hy4 target split")
    positions = range(past, past + rows)
    groups = (past + rows) // GROUP
    new = groups - past // GROUP
    score = past + rows > GROUP * SELECTED
    scanned = sum(p // GROUP for p in positions) if score else 0
    ranks = []
    for lo, hi in ((0, split), (split, 42)):
        sparse = sum(lo <= i < hi for i in DSA)
        sliding = hi - lo - sparse
        ranks.append(
            {
                "latent_kv_read_per_query": KV_BYTES
                * (sparse * sum(map(visible_sparse, positions)) + sliding * sum(min(p + 1, WINDOW) for p in positions)),
                "latent_kv_write": (hi - lo) * rows * KV_BYTES,
                "index_token_key_write": sparse * rows * INDEX_BYTES,
                "index_pool_input": sparse * new * GROUP * INDEX_BYTES,
                "index_pooled_key_write": sparse * new * INDEX_BYTES,
                "index_scan_per_query": sparse * scanned * INDEX_BYTES,
                "index_scan_with_ideal_row_reuse": sparse * ((past + rows - 1) // GROUP if score else 0) * INDEX_BYTES,
                "score_write": sparse * rows * groups * 4 if score else 0,
                "selection_score_read_min": sparse * sum(p // GROUP for p in positions if p // GROUP >= SELECTED) * 4,
                "selected_group_ids_written": sparse * sum(min(p // GROUP + 1, SELECTED) for p in positions) * 4,
                "index_score_dot_flops": sparse * scanned * 2 * 16 * 128,
            }
        )
    return ranks


def draft_source(inv, proposals, anchor):
    """One complete resident proposal uses a six-row backbone and five sequential full BF16 vocabulary heads."""
    require(
        type(proposals) is int and proposals in (0, 5) and type(anchor) is int and anchor > 0,
        "expected zero or five actual DFly2 proposals",
    )
    src = inv["source_bytes"]
    calls = int(proposals != 0)
    block = (proposals + 1) * calls
    body, corrections, heads = (
        calls * src["draft_backbone"],
        proposals * src["draft_correction"],
        proposals * src["vocab_head"],
    )
    return {
        "backbone_calls": calls,
        "block_rows": block,
        "correction_calls": proposals,
        "head_calls": proposals,
        "backbone_bytes": body,
        "correction_bytes": corrections,
        "head_bytes": heads,
        "weight_source_bytes": body + corrections + heads,
        # Five draft layers reuse the last five target DSA snapshots. The current block is causal.
        "latent_kv_read_per_query": 5 * KV_BYTES * (block * visible_sparse(anchor - 1) + block * (block + 1) // 2),
        "latent_kv_write": 5 * block * KV_BYTES,
        "embedding_row_payload": proposals * 3072 * 2,
    }


def audit_example(inv):
    """Dimension check against math-audit.md section 4. These are hypothetical input dimensions."""
    src = inv["source_bytes"]
    ranks = target_source(inv, [16] * 41)
    draft = draft_source(inv, 5, 1)
    vocab, width = inv["native_head_shape"]
    w8 = vocab * (width + 4)
    return {
        "scope": "all-branch source weights only, hypothetical single-row 16-expert target at split 22",
        "arithmetic_reference": "math-audit.md, DFly2 head correction and short-context c1 k=0 decode",
        "rank_bytes": [r["total"] for r in ranks],
        "serial_ms_at_audit_1230_GB_s": sum(r["total"] for r in ranks) / 1.23e9,
        "five_sequential_draft_BF16_head_bytes": draft["weight_source_bytes"],
        "five_sequential_draft_W8_hypothetical_bytes": src["draft_backbone"] + 5 * (src["draft_correction"] + w8),
        "one_W8_head_negative_witness_bytes": src["draft_backbone"] + src["draft_correction"] + w8,
    }
