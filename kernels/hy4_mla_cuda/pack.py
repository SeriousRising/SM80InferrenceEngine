"""SM80 cubin ABI and offline builder for HY4 MLA and IndexPool."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from tools._cuda_test_common import parse_ptxas_v, verify_ptxas


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PACK = ROOT / ".local" / "hillclimb-hy4" / "mla"
SOURCES = {
    "mla": ROOT / "kernels" / "hy4_mla_cuda" / "mla.cu",
    "indexpool": ROOT / "kernels" / "hy4_indexer_cuda" / "indexpool.cu",
}

# Every grid has z=1. Q is the current chunk length, P its committed prefix length,
# H the head count, G the number of complete groups, B the group budget, C the cache capacity.
ABI = {
    "hy4_rope_frequencies": ("mla", "(Q,1,1)", "thw:*i32 inv_freq:*fp32 cosine:*fp32 sine:*fp32"),
    "hy4_text_frequencies": ("mla", "(rows,1,1)", "inv_freq:*fp32 cosine:*fp32 sine:*fp32 absolute:i32 step:i32"),
    "hy4_apply_rope": ("mla", "(Q,H,1)", "input:*bf16 cosine:*fp32 sine:*fp32 output:*bf16 dim:i32"),
    "hy4_mla_prepare_kv": ("mla", "(Q,1,1)",
                           "raw:*bf16 norm:*bf16 cosine:*fp32 sine:*fp32 chunk:*bf16 eps:fp32"),
    "hy4_mla_commit": ("mla", "(min(Q,C),1,1)", "chunk:*bf16 cache:*bf16 past:i32 length:i32 capacity:i32"),
    "hy4_mla_gather": ("mla", "(visible_tokens,1,1)",
        "old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 gathered:*bf16 past:i32 query_row:i32 window:i32 "
        "page_stride_rows:i32"),
    "hy4_mla_absorb_query": ("mla", "(Q,H,1)", "query:*bf16 kv_b:*bf16 absorbed:*fp32"),
    "hy4_mla_absorbed_attention": ("mla", "(Q,H,1)",
        "query:*bf16 absorbed:*fp32 cache:*bf16 chunk:*bf16 groups:*i32 sinks:*fp32 context:*fp32 "
        "past:i32 capacity:i32 window:i32 budget:i32"),
    "hy4_mla_project_value": ("mla", "(Q,H,1)", "context:*fp32 kv_b:*bf16 gate:*bf16 output:*bf16"),
    "hy4_mla_expand_kv": ("mla", "(P+Q-first,H,1)",
        "cache:*bf16 chunk:*bf16 kv_b:*bf16 expanded_kv:*bf16 past:i32 capacity:i32 first:i32"),
    "hy4_mla_eager_attention": ("mla", "(Q,H,1)",
        "query:*bf16 cache:*bf16 chunk:*bf16 expanded_kv:*bf16 groups:*i32 sinks:*fp32 gate:*bf16 output:*bf16 "
        "past:i32 capacity:i32 first:i32 window:i32 budget:i32"),
    "hy4_index_norm_keys": ("indexpool", "(Q,1,1)", "projected:*bf16 norm:*bf16 keys:*bf16 eps:fp32"),
    "hy4_index_pool": ("indexpool", "(new_complete_groups,1,1)",
        "keys:*bf16 w_value:*fp32 w_gate:*fp32 ape:*fp32 norm:*fp32 group_cos:*fp32 group_sin:*fp32 "
        "pooled:*bf16 eps:fp32"),
    "hy4_index_scores": ("indexpool", "(ceil(G/4),Q,1)",
        "query:*bf16 head_weights:*bf16 pooled:*bf16 scores:*fp32 past:i32 n_groups:i32"),
    "hy4_index_scores_paged": ("indexpool", "(ceil(G/4),Q,1)",
        "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 "
        "past:i32 n_groups:i32 page_stride_groups:i32 query_offset:i32"),
    "hy4_index_select": ("indexpool", "(Q,1,1)",
        "scores:*fp32 selected:*i32 past:i32 n_groups:i32 budget:i32"),
}

FIDELITY_ABI = {
    "hy4_fidelity_frequencies": ("fidelity", "(Q,1,1)", "thw:*i32 inv_freq:*fp32 cosine:*fp32 sine:*fp32 absolute:i32 step:i32"),
    "hy4_fidelity_prepare_kv": ("fidelity", "(Q,1,1)", ABI["hy4_mla_prepare_kv"][2]),
    "hy4_fidelity_index_norm": ("fidelity", "(Q,1,1)", ABI["hy4_index_norm_keys"][2]),
    "hy4_fidelity_index_pool": ("fidelity", "(new_complete_groups,1,1)", ABI["hy4_index_pool"][2]),
    "hy4_fidelity_index_scores": ("fidelity", "(ceil(G/4),Q,1)", ABI["hy4_index_scores_paged"][2]),
    "hy4_fidelity_expand_kv": ("fidelity", "(visible_tokens,H,1)",
        "gathered:*bf16 kv_b:*bf16 expanded_kv:*bf16 projection_rows:i32"),
    "hy4_fidelity_eager": ("fidelity", "(1,H,1)",
        "query:*bf16 gathered:*bf16 expanded_kv:*bf16 sinks:*fp32 gate:*bf16 output:*bf16 visible:i32 query_rows:i32 context_rows:i32"),
}


def check_attention_shape(heads, past, length, capacity, window, budget):
    """Validate a one-sequence launch before allocating buffers or calling cuLaunchKernel.

    budget=0 means a null group table. Tests may request a shorter sliding window or group budget.
    """
    if past < 0 or length <= 0 or past + length > 1_048_576:
        raise ValueError("invalid HY4 token span")
    if not 0 <= budget <= 512:
        raise ValueError("group budget must be in [0,512]")
    if heads == 64:
        if not 1 <= window <= 512 or capacity < window or budget:
            raise ValueError("SWA requires its window of cache rows and a null group table")
    elif heads == 32:
        if window or capacity < past + length:
            raise ValueError("DSA requires an unbounded-by-window logical prefix")
        if not budget and past + length > 2048:
            raise ValueError("DSA past 2048 tokens requires per-query group IDs")
    else:
        raise ValueError("HY4 attention has 32 DSA or 64 SWA heads")


def build(out=DEFAULT_PACK, nvcc=None):
    return _build_pack(out, nvcc, SOURCES, ABI)


def build_fidelity(out, nvcc=None):
    sources = {"fidelity": ROOT / "kernels" / "hy4_mla_cuda" / "fidelity.cu"}
    return _build_pack(out, nvcc, sources, FIDELITY_ABI)


def _build_pack(out, nvcc, sources, abi):
    compiler = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if not compiler:
        raise RuntimeError("set NVCC or pass --nvcc with the path to an offline CUDA toolkit")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    kernels = []
    for unit, source in sources.items():
        image = out / (unit + ".cubin")
        proc = subprocess.run([compiler, "-std=c++17", "-O3", "-arch=sm_80", "-Xptxas=-v",
                               "--cubin", str(source), "-o", str(image)], text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f"nvcc failed for {source.name}\n{proc.stdout}")
        entries = {name: entry for name, entry in abi.items() if entry[0] == unit}
        stats = parse_ptxas_v(proc.stdout)
        if set(stats) != set(entries):
            raise RuntimeError(f"unexpected ptxas entry set for {unit}: {set(stats) ^ set(entries)}")
        verify_ptxas(stats, expected_names=entries, max_smem_bytes=48 * 1024)
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        for name, (_, grid, signature) in entries.items():
            args = [dict(zip(("name", "type"), arg.split(":"), strict=True)) for arg in signature.split()]
            # The resident launcher binds M/B/N to the already computed positive grid dimensions.
            kernels.append(dict(name=name, entry_symbol=name, cubin=image.name, sha256=digest, grid="(M,B,N)",
                                logical_grid=grid,
                                num_warps=4, shared_memory_bytes=0, hidden_arguments=[], arguments=args,
                                ptxas=stats[name]))
    manifest = {"format": "sm80-cuda-kernels/v1", "target": {"backend": "cuda", "architecture": 80,
                "warp_size": 32}, "kernels": kernels}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
