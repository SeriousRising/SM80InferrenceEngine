#!/usr/bin/env python3
"""Measure one frozen Hy4 configuration. The default prints a plan without opening a connection.

On the service host, freeze the running native Hy4 process, then collect one leg:
  python3 tools/bench_hy4.py --freeze-pid PID --base-url http://127.0.0.1:18431/v1 --output .local/frozen.json
  python3 tools/bench_hy4.py --execute --service .local/frozen.json --pid PID --tokenizer-dir DIR --profile A --k 0 --leg control-before --output .local/before.json
Repeat with the candidate and restored control, using the same workload and seed.
Select a subset with --cells (comma-separated names from the dry run). Use a
separate, actually configured service for each k/profile. No service is launched.
Use --expect-verification to check the configured verifier before sending a prompt.
The choices are plain-q1 at k0 and batch, serial-q1 or independent-q1 at k5.
Write one offline Phase 2 wave using B-short, A-short, 1M-50 or 1M-99:
  python3 tools/bench_hy4.py --phase2-plan B-short --k 5 --tokenizer-dir DIR --output PLAN.json
  python3 tools/bench_hy4.py --phase2-execute PLAN.json --plan-sha256 SHA --pid PID --base-url http://127.0.0.1:18431/v1 --streams-dir NEW_DIR --timeout 3600
  python3 tools/bench_hy4.py --phase2-check PLAN.json --streams-dir LEG/short-capacity --process LEG/capture/process.json --trace LEG/rounds.jsonl --expect-verification serial-q1 --output CHECK.json
  python3 tools/bench_hy4.py --prepare decode-math-greedy --profile A --tokenizer-dir DIR --output .local/prompt.json
  python3 tools/bench_hy4.py --analyze .local/before.json --trace .local/rounds.jsonl --reference .local/oracle.json --metadata .local/measurements.json --output .local/before-checked.json
  python3 tools/bench_hy4.py --compare .local/before-checked.json .local/candidate-checked.json .local/after-checked.json
  python3 tools/bench_hy4.py --formats

Collection and offline prompt preparation need local tokenizers and jinja2.
"""

import argparse
import ast
from array import array
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
from pathlib import Path
import re
import signal
import socket
import statistics
import sys
import tempfile
import threading
import time
from urllib import parse, request
import uuid

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_chat
from bench_suite import summarize
import stage_hy4

ROOT = Path(__file__).resolve().parents[1]
MODEL, REVISION = stage_hy4.CHECKPOINT
TOKENIZER, TOKENIZER_REV = stage_hy4.UPSTREAM
SERVED_ID = "Hy4-flash-NVFP4"
DIRECT_Q1 = {
    "pack": "direct_q1",
    "manifest_sha256": "ba437643fad95e6630e56db6be961e503792f6ea82c911cf1512caedbc71a3f3",
    "cubin_sha256": "11fe50d2e78b7f6762870d4d35c6319cd473141010eea92c57b668d04e6e6301",
}
ORDERED_PREFILL = {
    "pack": "prefill_faithful",
    "manifest_sha256": "47afb7a6eaf8cb9b4c72a85e3042271fc1056ba32374b11860109ed5e2161771",
    "cubin_sha256": "d315dbef2bc46385ad65000f26b45296dc2b7e8f35dcdad0afc309cbc3df4d1f",
}
REUSE_KV_PREFILL = {
    "pack": "prefill_reuse_kv",
    "manifest_sha256": "1ace654eaab63b93b853e44ec9e7e39cb1ac87e709f47fc3958e7b137f530ff6",
    "cubin_sha256": "ec13198315983a671b939939a1d4371bab30db42ffb9627e47956eeddf75db4d",
}
ORDERED_PROJECTION = {
    "abi": "hy4-ordered-projection-prefill/v1", "architecture": "sm_80", "scope": "multirow_prefill",
    "manifest_sha256": "b8362e1362b62d17bc3387b1e5c751e02493b65e776bcc008bb6fa27305599b4",
    "cubin_sha256": "8cd86a0f21d96290b4fe8ee91b74c2ac788d61f6c1fc6f99063f5aee7d84f1bf",
    "source_sha256": "88a663bbd8f171e4b1f25d35061ecabcd3fdbc89c10f62159bec9100df710835",
}
Q1_EXPANSION = {
    "abi": "hy4-q1-expand-kv/v1", "architecture": "sm_80", "scope": "strict_q1", "entry": "hy4_q1_expand_kv_v1",
    "manifest_sha256": "5a119217b738297d0fa2e64ced15743e2b2b1ae0acd313d7c34ef8da691a00d7",
    "cubin_sha256": "fe1f37cf6f40bdce529933f1e3b2ab480133a5768d2995e7dc7404e9a19afd05",
    "source_sha256": "3611fd1a25490448bde6abb9ff13cb30ff87e1f7bb9f573b3200b959525f03de",
}
Q1_EXPANSION_RANGE_ABI = "hy4-q1-expand-kv-range/v3"
Q1_EXPANSION_RANGE_ADDITIONS = [[32, 65, 147], [32, 197, 209], [64, 65, 147], [64, 197, 209]]
Q1_EXPANSION_RANGE_INHERITED = [[32, 32, 64], [32, 2045, 2048], [64, 32, 64], [64, 511, 512]]
Q1_EXPANSION_FIXTURE = "1db012e1956928fb5651948e058c9643708f8450b2a549bdd8f4173227d46536"
Q1_EXPANSION_COMPONENT_PACKS = {
    "direct_q1": DIRECT_Q1["manifest_sha256"],
    "mla_fidelity": "a03c65ac3a07b09ed49fedde339af8afc7eecc34906a7cc16907483cc730199a",
    "mla": "50d33d0f8ec2473e409812723c2b56de83c7be2ed5508f424200ba170dd97648",
}
Q1_EXPANSION_COMPONENT_IMAGES = {
    "mla_fidelity/fidelity.cubin": "ece36336ef8e9aa64d251ac3408a02bf6a1665f917b2f47c2cfec36cdd4dc03f",
    "mla/mla.cubin": "1ae44b30665192f4c2d6fc9f4f7e9f5c5253f6ea15f2b26dec22c4d4c223a468",
}
Q1_EXPANSION_TIMED = (64, 65, 69, 76, 80, 81, 96, 97, 107, 128, 129, 138, 144, 145, 147, 197, 208, 209)
ORDERED_Q1_PROJECTION = {
    **ORDERED_PROJECTION, "abi": "hy4-ordered-projection-q1/v1", "scope": "singleton_target_verify",
    "symbol": "hy4_ordered_bf16_m1_v1",
}
ORDERED_Q1_TABLE = ROOT / "runtime/src/package/hy4_ordered_q1_shapes.json"
ORDERED_Q1_TABLE_SHA256 = "1c1d1eb6c7a652168c8f12e0b0925488de7564fe48d8f080b758610f36fb2e4b"
ORDERED_EXPERT = {
    "abi": "hy4-ordered-expert-prefill/v1", "architecture": "sm_80", "scope": "multirow_prefill",
    "entry": "hy4_ordered_expert_n64_v1", "qualified_rows": [36, 45, 64], "latent_width": 1536, "top_k": 16,
    "manifest_sha256": "44665c44c8edf5fca324e757a5fa89dee31be8c5fe84eaab3838e93a5f28126b",
    "cubin_sha256": "8088834fdfe5233a461653810816edea274a58f1613c802fccf416f1c6e9bfa6",
    "source_sha256": "c849e4331af7649c8406d6f8c150f264552d4f3c00d734c90e1536320095ac34",
}
ORDERED_EXPERT_W22 = {**ORDERED_EXPERT, "abi": "hy4-ordered-expert-prefill/v2",
                      "qualified_rows": [32, 36, 45, 48, 64]}
ORDERED_EXPERT_FLAGS = {"--hy4-ordered-expert-prefill": ORDERED_EXPERT,
                        "--hy4-ordered-expert-prefill-w22": ORDERED_EXPERT_W22}
ORDERED_EXPERT_FIELD = "ordered_expert_prefill"
ORDERED_EXPERT_DISPATCHES = "ordered_expert_prefill_dispatches"
PACK32_FLAG = "--hy4-ordered-expert-pack32-v1"
PACK32_FIELD = "ordered_expert_pack32"
PACK32_DISPATCHES = "ordered_expert_pack32_dispatches"
PACK32_FORWARDS = "target_forward_pack32_launches_by_rank"
PACK32 = {
    "abi": "hy4-ordered-expert-pack32/v1", "architecture": "sm_80", "scope": "singleton_target_verify",
    "entry": "hy4_singleton_expert_pack32_v1", "qualified_rows": [1], "latent_width": 1536, "top_k": 16,
    "manifest_sha256": "fdefbd4cb62ef351b6fa2dc4b043731304d2020b76c6bbcd596a4ef12f0cc411",
    "cubin_sha256": "a6e1ed12ceef87a797006d1c4d5b992ce346f9ab4743099a960a7617b3e36a14",
    "w9_fidelity_cubin_sha256": "dbce8f8abfb6ead37538328f5390380493734b2578d18d59ee4b2cbc2276811c",
    "source_commit": "900abe404158b8995d69b742ddd479c0dd47609c",
}
ORDERED_HEAD_FLAG = "--hy4-ordered-head-singleton-v1"
ORDERED_HEAD_FIELD = "ordered_head_singleton"
ORDERED_HEAD = {
    "abi": "hy4-fp32-head-singleton/v1", "architecture": "sm_80", "scope": "target_singleton",
    "entry": "hy4_ordered_fp32_head_singleton_v1", "rank": 1, "logical_mnk": [1, 120832, 3072],
    "manifest_sha256": "5774eb4018a1478e952c5f46560cad10f1e548ed91d6d2f0788748746d1f4be9",
    "cubin_sha256": "aa74be9aa079701374a146515c029b20ed06601b379f5de4988ad8aff327e839",
    "source_sha256": "c2c86968dfb41157974edb9f6f6513d68d0ed0dc119372c0148bc341f96a1195",
    "baseline_ptx_sha256": "4e90f5196bc6e309a850ce153f1db191c1808d793a2bae9aac44a22f57729256",
}
ORDERED_IHC_FIELD = "ordered_ihc"
ORDERED_IHC_FLAG = "--hy4-ordered-ihc-v1"
ORDERED_IHC = json.loads((ROOT / "runtime/src/package/hy4_ordered_ihc_v1.json").read_text())
PROPOSAL_HEAD_FIELD = "dfly_proposal_head"
PROPOSAL_HEAD_FLAG = "--hy4-dfly-proposal-head-v1"
PROPOSAL_PROOF_FLAG = "--hy4-dfly-proposal-head-qualification-sha256"
PROPOSAL_PROOF_FILE = "proposal-qualification.json"
PROPOSAL_HEAD = {
    **ORDERED_HEAD, "scope": "dfly2_proposal", "phase": "next_proposal", "projections_per_block": 5,
    "dfly_manifest_sha256": "5fee9a53ddb395a0cf070d6a9c3b6733c42ef0971883c976547653ea29812def",
    "dfly_cubin_sha256": "be85d3dda8664f2990dc6d6807f9f6d43669da7bf18d574f757d4c04cbdc6ad0",
    "extra_tensor_workspace_bytes_per_rank": [0, 0],
}
DFLY_KV_FIELD = "dfly_kv_projection"
DFLY_KV_FLAG = "--hy4-dfly-kv-v1"
DFLY_KV_LAUNCHES = "dfly_kv_launches"
DFLY_KV = {
    "abi": "hy4-dfly-kv/v1", "architecture": "sm_80", "entry": "dfly_kv_b_ordered_v1",
    "scope": "dfly2_kv_b_proj", "phase": "dfly_backbone", "rank": 1,
    "draft_layers": [0, 1, 2, 3, 4], "target_layers": [25, 29, 33, 37, 41],
    "dtype": "bf16", "layout": "contiguous_row_major", "qualified_rows": [7, 38, 39, 40],
    "n": 14336, "k": 512, "sampler_modes": ["greedy", "seeded_shortlist", "seeded_wide"],
    "extra_tensor_workspace_bytes_per_rank": [0, 0],
    "cubin_sha256": "ca1660ce14089689c9838daa9250aba54883b5792909c891ec0f1ef5393fd9bc",
    "component_verdict_sha256": "952cadd9e23aea012a3dcaac3dafdfefb93d415583313e34eadfd4a1f75e9b5f",
    "authenticated_handoff_sha256": "f618babd47af01afab060b55432171f93be4cba897522e571756ed0ccd196606",
    "dfly_manifest_sha256": PROPOSAL_HEAD["dfly_manifest_sha256"],
    "dfly_cubin_sha256": PROPOSAL_HEAD["dfly_cubin_sha256"],
}
DFLY_KV_FILES = {
    "project.cubin": DFLY_KV["cubin_sha256"],
    "component-verdict.json": DFLY_KV["component_verdict_sha256"],
    "handoff.json": DFLY_KV["authenticated_handoff_sha256"],
}
SINGLETON_SELECTIONS = (ORDERED_HEAD_FIELD, ORDERED_IHC_FIELD, PROPOSAL_HEAD_FIELD, PACK32_FIELD)
INDEX_SCORE_FIELD = "index_scores_v1"
INDEX_SCORE_FLAG = "--hy4-index-scores-v1"
INDEX_SCORES = json.loads((ROOT / "runtime/src/package/hy4_index_scores_v1.json").read_text())
INDEX_SCORE_LAYERS = (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)
INDEX_SCORE_CONTROLS = {
    "mla/indexpool.cubin": INDEX_SCORES["baseline_select_cubin_sha256"],
    "mla_fidelity/fidelity.cubin": INDEX_SCORES["baseline_pool_cubin_sha256"],
    "prefill_faithful/prefill-d315dbef2bc46385.cubin": INDEX_SCORES["baseline_score_cubin_sha256"],
}
PACKED_CONSUMER_FLAG = "--hy4-reuse-consume-packed"
PACKED_QUALIFICATION_FLAG = "--hy4-reuse-consume-packed-qualification-sha256"
PACKED_QUALIFICATION_FILE = "qualification.json"
PACKED_QUALIFICATION_SCHEMA = "hy4-packed-consumer-14k-qualification/v1"
PACKED_QUALIFICATION_CARDS = ["a8100439634227fcdd1af8dddf7e07c2", "f03b4a7910cd4acf47debe6a4d056cd8"]
PACKED_CONSUMER_FIELD = "reuse_consume_packed"
PACKED_CONSUMER_CALLS = "packed_consumer_launches_by_rank"
PACKED_CONSUMER_COVERAGE = "packed_consumer_coverage"
PACKED_CONSUMER_TICKETS = {(8128, 64): 8, (13952, 48): 16}
PACKED_CONSUMER = {
    "abi": "hy4-reuse-consume-packed/v1", "architecture": "sm_80",
    "entry": "hy4_reuse_consume_packed", "scope": "ordinary_w12_prefill",
    "manifest_sha256": "16e960b4c1e363599087a804a7e6d9be34721a643453b41c11117891349b087f",
    "cubin_sha256": "c642a4f1add3e76af71ac5b907f2b2198abd0d1e1b00e5853ebd62c33be9572f",
    "component_log_sha256": "729e9277a54e3a455034e32b3e0d0ec5f3a32ad7c35eacb2a0cac0216d13ee10",
    "handback_sha256": "b1a2b50747e7bc8abfc87f9f99c9d2ef148f07a27428fef9600909418d1d2f97",
    "control_manifest_sha256": REUSE_KV_PREFILL["manifest_sha256"],
    "control_cubin_sha256": REUSE_KV_PREFILL["cubin_sha256"],
    "geometry": [dict(past=past, rows=rows, heads=[32, 64]) for past, rows in PACKED_CONSUMER_TICKETS],
}
TARGET_SELECTIONS = {
    PACKED_CONSUMER_FIELD: (PACKED_CONSUMER, "packed.cubin", None),
    INDEX_SCORE_FIELD: (INDEX_SCORES, "candidate.cubin", None),
    ORDERED_IHC_FIELD: (ORDERED_IHC, "candidate.cubin", None),
    ORDERED_EXPERT_FIELD: (ORDERED_EXPERT, "ordered.cubin", None),
    PACK32_FIELD: (PACK32, "ordered.cubin", None),
    ORDERED_HEAD_FIELD: (ORDERED_HEAD, "head.cubin", None),
    "ordered_projection_prefill": (ORDERED_PROJECTION, "projection.cubin", "allowlist_sha256"),
    "q1_expand_kv": (Q1_EXPANSION, "project.cubin", "selection_sha256"),
    "ordered_projection_q1": (ORDERED_Q1_PROJECTION, "projection.cubin", "selection_sha256"),
}
GRAPH_FLAG = "--hy4-dfly-correction-graph"
GRAPH_FIELD = "dfly_correction_graph"
GRAPH_ACTIVE = "dfly_correction_graph_active"
CORRECTION_GRAPH = {"scope": "dfly2_hidden_correction", "rank": 1, "kernel_nodes": 11,
                    "dfly_manifest_sha256": PROPOSAL_HEAD["dfly_manifest_sha256"],
                    "dfly_cubin_sha256": PROPOSAL_HEAD["dfly_cubin_sha256"]}
TRACE_SELECTIONS = (*TARGET_SELECTIONS, PROPOSAL_HEAD_FIELD, GRAPH_FIELD, DFLY_KV_FIELD)
TARGET_PACK_FLAGS = {
    PACKED_CONSUMER_FIELD: (PACKED_CONSUMER_FLAG,),
    PACK32_FIELD: (PACK32_FLAG,),
    INDEX_SCORE_FIELD: (INDEX_SCORE_FLAG,),
    ORDERED_HEAD_FIELD: (ORDERED_HEAD_FLAG,),
    ORDERED_IHC_FIELD: (ORDERED_IHC_FLAG,),
    "ordered_projection_prefill": ("--hy4-ordered-projection-prefill", "--hy4-ordered-projection-allowlist"),
    "q1_expand_kv": ("--hy4-q1-expand-kv",),
    "ordered_projection_q1": ("--hy4-ordered-projection-q1-v1",),
}
NATIVE_SWITCHES = frozenset("""
    --execute --dry-run --hy4-tiled-prefill --hy4-ordered-prefill --hy4-reuse-kv-prefill
    --hy4-strict-q1 --hy4-fidelity --hy4-parallel-routed-upload --hy4-overlap-rank-host-verify
    --hy4-offset-routed-readers --hy4-dfly-correction-graph
    --hy4-nvtx --trace-experts --model-card-sampling --pp-pipeline --pp-pipeline-decode
    --pp-pipeline-mtp --no-pp-pipeline --pp-overlap-prefill
""".split())
NATIVE_VALUE_FLAGS = frozenset("""
    --profile --max-context --slots --max-batch --pp-split --prefill-chunk --prefill-dequant-cache-mib
    --prefix-cache --device0 --device1 --rank0-package --rank1-package --rank0-manifest-sha256
    --rank1-manifest-sha256 --dfly2-package --dfly2-manifest-sha256 --dfly2-cubin --dfly2-cubin-sha256
    --dfly2-arithmetic --round-trace --startup-trace --hy4-cuda-profile --hy4-cuda-profile-every --hy4-coarse-phases
    --instance-id --dfly-k --mtp --hy4-verify --checkpoint-dir --packs --kernels --cublaslt
    --tokenizer-dir --validate-request --listen --model --temperature --top-p --top-k
    --default-max-tokens --max-queued --thinking --hy4-rope-cache --hy4-rope-cache-sha256 --backend
""".split()).union(ORDERED_EXPERT_FLAGS, (flag for flags in TARGET_PACK_FLAGS.values() for flag in flags),
                   (PROPOSAL_HEAD_FLAG, PROPOSAL_PROOF_FLAG, DFLY_KV_FLAG, PACKED_QUALIFICATION_FLAG))
TOKENIZER_PINS = {
    "tokenizer.json": "2e3f3d22065c2be5765ce99ab2410411ae338b32ce809ea20dcdb61d00198e83",
    "tokenizer_config.json": "99454b593e1f893db010ab3d8968d32ff886e3711051e3e52243f0f6fc3b92dc",
    "chat_template.jinja": "63ddd5de294df36f10c8f2c8e5f7b2a9dc2011c8481335422f04554256aee4ad",
}
PROFILES = {"A": (262_144, 5, 3), "1M": (1_048_576, 1, 1), "B": (16_384, 16, 16)}
TEMPS = {"greedy": 0.0, "t09": 0.9, "t06": 0.6}
DOMAINS = ("json", "code", "math", "prose")
LEGS = ("control-before", "candidate", "control-after")
VERIFICATION_POLICIES = {0: ("plain-q1",), 5: ("batch", "serial-q1", "independent-q1")}
INDEXED_POLICIES = {"serial-q1": "serial_forward", "independent-q1": "independent_forward"}
SCHEMA = "hy4-bench-v1"
MIN_REPS = 6
VOCAB = 120_832
# W8 release receipt binds this ELF to backend.rs::run_rounds. It issued one
# target forward per lane and recorded its width. This release predates the selector.
LEGACY_BATCH_BUILD = {
    "elf_sha256": "c8ee4b6949e2ed218c25df5b5a4e7618a17d33802e0608159e295b1b386874e2",
    "source_manifest_sha256": "80eff148f9cb0fc5be9e5b54205b8dfe9ed0dc64d82a88dea2fc091d980e0461",
    "backend_rs_sha256": "c6cf038ad7b1c03fbbe0534f75d4300addc911424bef037e6cb8a8d452aa02c4",
}
PRE_INDEPENDENT_ELFS = {LEGACY_BATCH_BUILD["elf_sha256"],
                        "0e65fbb6597700d4ffd7549e8973c439b2ccfb895e4f90a0c2055b25831fbc2f"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode())


def ids_digest(ids):
    data = array("I", ids)
    require(data.itemsize == 4, "uint32 required for ID hashes")
    if sys.byteorder != "little":
        data.byteswap()
    return sha(data.tobytes())


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(path, value):
    if path is None:
        print(json.dumps(value, indent=2, allow_nan=False))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def service_url(url):
    url = bench_chat.normalize_base_url(url)
    parts = parse.urlsplit(url)
    require(parts.port and parts.path == "/v1" and parts.port not in (18420, 18421),
            "use an explicitly ported, dedicated Hy4 endpoint and /v1")
    return url


def verify_files(directory, expected):
    for name, expected_hash in expected.items():
        require(sha((directory / name).read_bytes()) == expected_hash, f"wrong pinned {name}")


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def native_launch_options(args):
    """Consume a value exactly once, even when its literal name starts with two dashes."""
    options = {}
    tokens = iter(args)
    for name in tokens:
        require(name in NATIVE_SWITCHES or name in NATIVE_VALUE_FLAGS, f"unsupported native launch option {name}")
        require(name not in options, f"ambiguous repeated launch flag {name}")
        if name in NATIVE_SWITCHES:
            options[name] = None
        else:
            value = next(tokens, None)
            require(isinstance(value, str) and value != "", f"missing launch value for {name}")
            options[name] = value
    return options


def serving_launch_options(argv):
    require(len(argv) >= 2 and argv[1] in ("hy4", "hy4-replay"), "expected a native Hy4 service")
    require(not any(arg in ("-h", "--help") for arg in argv[2:]), "native help exits before serving")
    options = native_launch_options(argv[2:])
    require(argv[1] == "hy4-replay" or "--backend" not in options, "--backend is a replay service option")
    require("--execute" in options and "--dry-run" not in options and "--validate-request" not in options,
            "expected an executing native Hy4 service")
    return options


def launch_shape(args):
    options = args if isinstance(args, dict) else native_launch_options(args)
    value = options.get

    draft_args = ("--dfly2-package", "--dfly2-manifest-sha256", "--dfly2-cubin", "--dfly2-cubin-sha256")
    enabled = [name in options for name in draft_args]
    require(all(enabled) or not any(enabled), "incomplete DFly2 launch artifacts")
    k = 5 if all(enabled) else 0
    for option in ("--dfly-k", "--mtp"):
        require(value(option) is None or int(value(option)) == k, "configured k disagrees with DFly2 artifacts")
    geometry = [value(name) for name in ("--max-context", "--slots", "--max-batch")]
    profile = value("--profile")
    for name, shape in PROFILES.items():
        if (profile is None or profile.upper() == name) and all(v is None or int(v) == n for v, n in zip(geometry, shape)):
            return k, shape
    raise ValueError("unsupported native Hy4 geometry")


def check_dfly2_arithmetic(k, arithmetic):
    allowed = (None,) if k == 0 else ("ordered", "tensor-core")
    require(arithmetic in allowed, f"invalid DFly2 arithmetic for k={k}")


def check_verification_policy(k, policy):
    require(policy in VERIFICATION_POLICIES.get(k, ()),
            f"invalid target verification policy for k={k}")


def launch_verification(k, option):
    if k == 0:
        require(option is None, "--hy4-verify requires k=5")
        return "plain-q1"
    policy = "batch" if option is None else option
    check_verification_policy(k, policy)
    return policy


def pack_artifacts(pins, basename):
    image, manifest = pins["cubin_sha256"], pins["manifest_sha256"]
    require(all(re.fullmatch("[0-9a-f]{64}", str(h)) for h in (image, manifest)),
            f"trusted release pins unavailable for {pins['pack']}")
    return {f"{pins['pack']}/manifest.json": manifest, f"{pins['pack']}/{basename}-{image[:16]}.cubin": image}


def direct_q1_artifacts():
    return pack_artifacts(DIRECT_Q1, "direct-q1")


def ordered_q1_projection_identity():
    raw = ORDERED_Q1_TABLE.read_bytes()
    require(sha(raw) == ORDERED_Q1_TABLE_SHA256, "ordered_projection_q1 table differs from the qualified release")
    return {**ORDERED_Q1_PROJECTION, "selection_sha256": ORDERED_Q1_TABLE_SHA256,
            "shapes": [{"m": 1, "n": n, "k": k, "fp8": bool(fp8)} for n, k, fp8 in json.loads(raw)],
            "extra_tensor_workspace_bytes_per_rank": [0, 0]}


def check_legacy_q1_ranges(ranges):
    require(isinstance(ranges, list) and ranges, "missing Q1 expansion ranges")
    previous = (0, 0)
    for row in ranges:
        require(isinstance(row, list) and len(row) == 3 and all(type(n) is int for n in row),
                "invalid Q1 expansion range")
        heads, lo, hi = row
        require((heads, lo) > previous and any(h == heads and a <= lo <= hi <= b
                                               for h, a, b in Q1_EXPANSION_RANGE_INHERITED),
                "invalid inherited Q1 expansion range")
        previous = heads, hi


def distinct_gpu_uuids(cards):
    pattern = r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
    return (isinstance(cards, list) and len(cards) == 2
            and all(isinstance(card, str) and re.fullmatch(pattern, card) for card in cards)
            and cards[0].lower() != cards[1].lower())


def check_q1_range_receipt(report, pins):
    """Screen the sealed measurement at freeze time. The operator verifies fixture words before sealing."""
    devices = report["devices"]
    require(report["format"] == Q1_EXPANSION_RANGE_ABI and report["fixture_sha256"] == Q1_EXPANSION_FIXTURE
            and all(report[key] is True for key in ("device_executed", "complete", "passed"))
            and report["artifacts_sha256"] == {**Q1_EXPANSION_COMPONENT_PACKS,
                                               "candidate": pins["manifest_sha256"], "candidate_cubin": pins["cubin_sha256"]}
            and devices.keys() == {"0", "1"}, "invalid measured Q1 component receipt")
    uuids = [device["uuid"] for device in devices.values()]
    require(distinct_gpu_uuids(uuids), "Q1 component receipt requires distinct GPU UUIDs")
    measured = {f"H{h}-{n}": (h, n) for h, lo, hi in Q1_EXPANSION_RANGE_ADDITIONS
                for n in range(lo, hi + 1)}
    measured.update({"H32-64": (32, 64), "H64-64": (64, 64)})
    scopes = {"expansion", "gather_expand_strict_q1"}
    for ordinal, device in devices.items():
        require(digest(device["resources"]) == digest(dict(static_shared=24832, local=0, registers=61, binary_version=80))
                and device["cases"].keys() == measured.keys(), f"wrong Q1 measurement coverage or resources on {ordinal}")
        for name, row in device["cases"].items():
            heads, visible = measured[name]
            shape = dict(heads=heads, visible=visible, context=visible, offset_in_ticket=0,
                         scalar_grid=[visible, heads, 1], candidate_grid=[(visible + 15) // 16, heads, 7])
            label = f"{ordinal}/{name}"
            require(all(digest(row[key]) == digest(value) for key, value in shape.items())
                    and row["passed"] is True and row["result_sha256"].keys() == {"scalar", "candidate"}
                    and re.fullmatch("[0-9a-f]{64}", row["result_sha256"]["scalar"])
                    and row["result_sha256"]["candidate"] == row["result_sha256"]["scalar"],
                    f"invalid Q1 measurement geometry or parity at {label}")
            if visible not in Q1_EXPANSION_TIMED:
                require("events" not in row, f"unexpected Q1 timing at {label}")
                continue
            require(row["events"].keys() == scopes, f"wrong Q1 timing scopes at {label}")
            for event in row["events"].values():
                pairs = event["pairs"]
                require(len(pairs) == 8, f"wrong Q1 timing sample count at {label}")
                arms = ("scalar", "candidate")
                for i, pair in enumerate(pairs):
                    order = ["candidate", "scalar"] if i % 2 else ["scalar", "candidate"]
                    require(pair["order"] == order and pair["ms"].keys() == set(arms)
                            and all(type(n) in (int, float) and math.isfinite(n) and n > 0 for n in pair["ms"].values()),
                            f"invalid Q1 timing sample at {label}")
                for arm in arms:
                    values = [pair["ms"][arm] for pair in pairs]
                    require(event[arm] == dict(min_ms=min(values), max_ms=max(values), median_ms=statistics.median(values)),
                            f"invalid Q1 timing summary at {label}")
                require(event["candidate"]["median_ms"] < event["scalar"]["median_ms"],
                        f"Q1 timing shows no candidate gain at {label}")


def selected_target_pack(field, directory, selection_path, artifacts):
    pins, image, selector = TARGET_SELECTIONS[field]
    for name, expected in (("manifest.json", pins["manifest_sha256"]), (image, pins["cubin_sha256"])):
        actual = file_digest(directory / name)
        require(actual == expected, f"{field} {name} differs from the pinned release")
        artifacts[f"{field}/{name}"] = actual
    identity = {"extra_tensor_workspace_bytes_per_rank": [0, 0], **pins}
    if selector is None:
        return identity
    if field == "ordered_projection_q1":
        identity = ordered_q1_projection_identity()
        artifacts[f"{field}/{selector}"] = identity[selector]
        return identity
    raw = selection_path.read_bytes()
    selection = json.loads(raw)
    pin = artifacts[f"{field}/{selector}"] = sha(raw)
    identity[selector] = pin
    if field == "q1_expand_kv" and selection["schema"] == Q1_EXPANSION_RANGE_ABI:
        receipt = (directory / "component.json").read_bytes()
        receipt_pin = sha(receipt)
        require(digest(selection) == digest(dict(schema=Q1_EXPANSION_RANGE_ABI, manifest_sha256=pins["manifest_sha256"],
                                                 ranges=Q1_EXPANSION_RANGE_ADDITIONS, component_receipt_sha256=receipt_pin)),
                "Q1 range selection pins differ")
        try:
            check_q1_range_receipt(json.loads(receipt), pins)
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError("invalid measured Q1 component receipt schema") from exc
        artifacts[f"{field}/component.json"] = receipt_pin
        identity["component_receipt_sha256"] = receipt_pin
        identity["visible_ranges_by_heads"] = sorted(Q1_EXPANSION_RANGE_INHERITED + Q1_EXPANSION_RANGE_ADDITIONS)
        return identity
    require(selection["schema"] == pins["abi"] and selection["manifest_sha256"] == pins["manifest_sha256"],
            f"{field} selection requires the pinned release")
    if field == "ordered_projection_prefill":
        identity["shapes"] = [dict(zip(("m", "n", "k", "fp8"), row, strict=True)) for row in sorted(selection["shapes"])]
    else:
        require(selection.keys() == {"schema", "manifest_sha256", "ranges"}, "invalid inherited Q1 expansion selector")
        check_legacy_q1_ranges(selection["ranges"])
        identity["visible_ranges_by_heads"] = selection["ranges"]
    return identity


def check_prefill_packs(service):
    artifacts = service.get("artifacts", {})
    if service.get("reuse_kv_prefill"):
        require(service.get("binary_sha256") not in PRE_INDEPENDENT_ELFS and service.get("ordered_prefill") is True,
                "reuse KV needs an ordered-prefill release that supports it")
        require(all(artifacts.get(k) == v for k, v in pack_artifacts(REUSE_KV_PREFILL, "reuse-kv").items()),
                "wrong reuse KV prefill pack pins")
    if service.get("ordered_prefill"):
        require(service.get("fidelity") is True and service.get("tiled_prefill") is False,
                "ordered prefill requires the ordered target and its own pack")
        require(all(artifacts.get(k) == v for k, v in pack_artifacts(ORDERED_PREFILL, "prefill").items()),
                "wrong ordered prefill pack pins")


def selected_proposal_head(directory, expected_sha, artifacts):
    raw = (directory / PROPOSAL_PROOF_FILE).read_bytes()
    pin = sha(raw)
    require(pin == expected_sha.lower(), "DFly2 proposal qualification differs from the native launch digest")
    proof = json.loads(raw)
    require(isinstance(proof, dict), "invalid dual-card DFly2 proposal qualification")
    required = {"schema": "hy4-dfly-proposal-head-qualification/v1", "physical_component_passed": True,
                "candidate_cubin_sha256": PROPOSAL_HEAD["cubin_sha256"],
                "baseline_ptx_sha256": PROPOSAL_HEAD["baseline_ptx_sha256"],
                "dfly_manifest_sha256": PROPOSAL_HEAD["dfly_manifest_sha256"],
                "dfly_cubin_sha256": PROPOSAL_HEAD["dfly_cubin_sha256"], "raw_words_per_card": 15 * VOCAB,
                "sampler_modes": ["greedy", "seeded_shortlist", "seeded_wide"]}
    cards = proof.get("card_uuids")
    require(all(type(proof.get(k)) is type(v) and proof[k] == v for k, v in required.items())
            and distinct_gpu_uuids(cards),
            "invalid dual-card DFly2 proposal qualification")
    for name, key in (("manifest.json", "manifest_sha256"), ("head.cubin", "cubin_sha256")):
        actual = file_digest(directory / name)
        require(actual == PROPOSAL_HEAD[key], f"DFly2 proposal {name} differs from the pinned release")
        artifacts[f"{PROPOSAL_HEAD_FIELD}/{name}"] = actual
    artifacts[f"{PROPOSAL_HEAD_FIELD}/{PROPOSAL_PROOF_FILE}"] = pin
    return {**PROPOSAL_HEAD, "qualification_sha256": pin}


def check_proposal_head(service):
    identity = service.get(PROPOSAL_HEAD_FIELD)
    files = {k.removeprefix(PROPOSAL_HEAD_FIELD + "/"): v for k, v in service.get("artifacts", {}).items()
             if k.startswith(PROPOSAL_HEAD_FIELD + "/")}
    if identity is None:
        require(not files, "frozen service has DFly2 proposal head files without selection")
        return
    pin = files.get(PROPOSAL_PROOF_FILE)
    require(isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin)
            and digest(identity) == digest({**PROPOSAL_HEAD, "qualification_sha256": pin})
            and files == {PROPOSAL_PROOF_FILE: pin, "manifest.json": PROPOSAL_HEAD["manifest_sha256"],
                          "head.cubin": PROPOSAL_HEAD["cubin_sha256"]}
            and service.get("k") == 5 and service.get("verification_policy") == "serial-q1"
            and service.get("fidelity") is True and service.get("strict_q1") is True
            and service.get("dfly2_arithmetic") == "ordered"
            and service.get("manifests", {}).get("dfly2") == PROPOSAL_HEAD["dfly_manifest_sha256"]
            and service.get("artifacts", {}).get("dfly2_cubin") == PROPOSAL_HEAD["dfly_cubin_sha256"],
            "invalid frozen DFly2 proposal head identity, qualification, or draft configuration")


def check_packed_qualification_geometry(geometry):
    require(isinstance(geometry, list) and geometry and all(
        isinstance(g, dict) and g.keys() == {"past", "rows", "heads"}
        and type(g["past"]) is int and 0 <= g["past"] < 13952 and g["past"] % 64 == 0
        and type(g["rows"]) is int and g["rows"] == 64 and (g["past"], g["rows"]) not in PACKED_CONSUMER_TICKETS
        and g["heads"] in ([32], [64], [32, 64]) and all(type(h) is int for h in g["heads"]) for g in geometry
    ) and all(a["past"] < b["past"] for a, b in zip(geometry, geometry[1:])),
            "invalid packed consumer qualification geometry")


def selected_packed_consumer(directory, pin, artifacts):
    field = PACKED_CONSUMER_FIELD
    identity = selected_target_pack(field, directory, None, artifacts)
    if pin is None:
        return identity
    raw = (directory / PACKED_QUALIFICATION_FILE).read_bytes()
    require(sha(raw) == pin, "packed consumer qualification differs from the native launch digest")
    proof = json.loads(raw)
    required = dict(schema=PACKED_QUALIFICATION_SCHEMA, physical_component_passed=True,
                    card_uuids=PACKED_QUALIFICATION_CARDS, control_cubin_sha256=identity["control_cubin_sha256"],
                    candidate_cubin_sha256=identity["cubin_sha256"])
    require(isinstance(proof, dict) and proof.keys() == required.keys() | {"archive_log_sha256s", "geometry"}
            and proof["physical_component_passed"] is True
            and all(proof[key] == val for key, val in required.items()), "invalid packed consumer qualification")
    logs = proof["archive_log_sha256s"]
    require(isinstance(logs, list) and logs and all(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) for x in logs)
            and logs == sorted(set(logs)), "invalid packed consumer acquisition hashes")
    check_packed_qualification_geometry(proof["geometry"])
    artifacts[f"{field}/{PACKED_QUALIFICATION_FILE}"] = pin
    return {**identity, "qualification_sha256": pin,
            "geometry": sorted(identity["geometry"] + proof["geometry"], key=lambda g: g["past"])}


def check_target_variant(service):
    check_proposal_head(service)
    artifacts = service.get("artifacts", {})
    kv = service.get(DFLY_KV_FIELD)
    kv_files = {k.removeprefix(DFLY_KV_FIELD + "/"): v for k, v in artifacts.items()
                if k.startswith(DFLY_KV_FIELD + "/")}
    if kv is None:
        require(not kv_files, "frozen service has DFly2 KV files without selection")
    else:
        require(digest(kv) == digest(DFLY_KV) and kv_files == DFLY_KV_FILES
                and service.get("k") == 5 and service.get("verification_policy") == "serial-q1"
                and service.get("strict_q1") is True and service.get("fidelity") is True
                and service.get("tiled_prefill") is False
                and service.get("dfly2_arithmetic") == "ordered"
                and service.get("manifests", {}).get("dfly2") == DFLY_KV["dfly_manifest_sha256"]
                and artifacts.get("dfly2_cubin") == DFLY_KV["dfly_cubin_sha256"],
                "invalid frozen DFly2 KV projection or draft pins")
    if service.get(GRAPH_FIELD) is not None:
        require(digest(service[GRAPH_FIELD]) == digest(CORRECTION_GRAPH) and service.get("k") == 5
                and service.get("verification_policy") == "serial-q1" and service.get("strict_q1") is True
                and service.get("dfly2_arithmetic") == "ordered"
                and service.get("manifests", {}).get("dfly2") == CORRECTION_GRAPH["dfly_manifest_sha256"]
                and artifacts.get("dfly2_cubin") == CORRECTION_GRAPH["dfly_cubin_sha256"],
                "invalid correction graph or ordered DFly2 draft identity")
    for field, (pins, image, selector) in TARGET_SELECTIONS.items():
        variant = service.get(field)
        if variant is None:
            require(not any(k.startswith(field + "/") for k in artifacts),
                    f"frozen service has {field} pack files without selection")
            continue
        if field == "ordered_projection_q1":
            require(digest(variant) == digest(ordered_q1_projection_identity()),
                    "invalid frozen ordered_projection_q1 shape table or release identity")
        if field == PACKED_CONSUMER_FIELD and isinstance(variant, dict):
            pin = variant.get("qualification_sha256")
            member = f"{field}/{PACKED_QUALIFICATION_FILE}"
            if pin is None:
                require(member not in artifacts, "unexpected packed consumer qualification")
            else:
                require(isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin) and artifacts.get(member) == pin
                        and service.get("pp_split", 22) == 22,
                        "invalid packed consumer qualification identity")
                geometry = variant.get("geometry")
                require(isinstance(geometry, list) and all(g in geometry for g in pins["geometry"]),
                        "missing packed consumer control geometry")
                check_packed_qualification_geometry([g for g in geometry if g not in pins["geometry"]])
                require(all(a["past"] < b["past"] for a, b in zip(geometry, geometry[1:])),
                        "ambiguous packed consumer qualification geometry")
                pins = {**pins, "qualification_sha256": pin, "geometry": geometry}
        if field == ORDERED_EXPERT_FIELD and isinstance(variant, dict) and variant.get("abi") == ORDERED_EXPERT_W22["abi"]:
            pins = ORDERED_EXPERT_W22
            chunk = service.get("ordered_expert_prefill_chunk")
            require(service.get("tiled_prefill") is False and type(chunk) is int and 1 < chunk <= service["max_context"],
                    "W22 ordered expert prefill requires ordered multirow serving")
        if field == "q1_expand_kv" and isinstance(variant, dict):
            component = variant.get("component_receipt_sha256")
            receipt_key = f"{field}/component.json"
            ranges = variant.get("visible_ranges_by_heads")
            if "component_receipt_sha256" in variant:
                require(isinstance(component, str) and re.fullmatch("[0-9a-f]{64}", component)
                        and artifacts.get(receipt_key) == component
                        and digest(ranges) == digest(sorted(Q1_EXPANSION_RANGE_INHERITED + Q1_EXPANSION_RANGE_ADDITIONS))
                        and digest(variant.get("extra_tensor_workspace_bytes_per_rank")) == digest([0, 0])
                        and all(artifacts.get(f"{name}/manifest.json") == pin
                                for name, pin in Q1_EXPANSION_COMPONENT_PACKS.items())
                        and all(artifacts.get(name) == pin for name, pin in Q1_EXPANSION_COMPONENT_IMAGES.items()),
                        "invalid frozen Q1 expansion component receipt or serving packs")
            else:
                require(receipt_key not in artifacts, "unexpected frozen Q1 expansion component receipt")
                check_legacy_q1_ranges(ranges)
        require(isinstance(variant, dict) and all(variant.get(key) == val for key, val in pins.items())
                and artifacts.get(f"{field}/manifest.json") == pins["manifest_sha256"]
                and artifacts.get(f"{field}/{image}") == pins["cubin_sha256"]
                and (variant == {"extra_tensor_workspace_bytes_per_rank": [0, 0], **pins} if selector is None
                     else re.fullmatch("[0-9a-f]{64}", str(variant.get(selector)))
                     and artifacts.get(f"{field}/{selector}") == variant[selector])
                and service.get("fidelity") is True
                and (field not in ("ordered_projection_q1", ORDERED_HEAD_FIELD, PACK32_FIELD)
                     or service.get("verification_policy") in ("plain-q1", "serial-q1"))
                and (field != PACK32_FIELD or (service.get("tiled_prefill") is False
                    and any(name.startswith("moe/") and name.endswith(".cubin")
                            and pin == PACK32["w9_fidelity_cubin_sha256"] for name, pin in artifacts.items())))
                and (field != "q1_expand_kv" or service.get("strict_q1") is True)
                and (field != PACKED_CONSUMER_FIELD or service.get("reuse_kv_prefill") is True)
                and (field != INDEX_SCORE_FIELD or (service.get("ordered_prefill") is True
                     and all(artifacts.get(name) == pin for name, pin in INDEX_SCORE_CONTROLS.items()))),
                f"invalid frozen {field} identity")
    require(("ordered_expert_prefill_chunk" in service) == needs_ordered_expert_forwards(service),
            "frozen prefill chunk lacks its W22 ordered expert selector")
    phases = service.get("rope_phase_cache")
    if phases is not None:
        require(isinstance(phases, dict) and set(phases) == {"sha256", "version"}
                and phases["version"] == "hy4-text-rope-cache/v1" and isinstance(phases["sha256"], str)
                and re.fullmatch("[0-9a-f]{64}", phases["sha256"])
                and service.get("fidelity") is True
                and service.get("artifacts", {}).get("rope_phase_cache") == phases["sha256"],
                "invalid ordered rotary phase-cache pin")
    if service.get("verification_policy") == "independent-q1" or service.get("strict_q1"):
        check_verification_policy(service["k"], service.get("verification_policy"))
        require(service.get("binary_sha256") not in PRE_INDEPENDENT_ELFS,
                "the frozen W8/W10 executable predates independent-q1 and strict Q1")
        require(service.get("fidelity") is True and service.get("tiled_prefill") is False
                and type(service.get("strict_q1")) is bool, "independent/strict Q1 requires frozen ordered target math")
    if service.get("strict_q1"):
        artifacts = service.get("artifacts", {})
        require(all(artifacts.get(key) == value for key, value in direct_q1_artifacts().items()),
                "wrong strict direct-Q1 mode or pack pins")
    elif service.get("verification_policy") == "independent-q1":
        require(not direct_q1_artifacts().keys() & service.get("artifacts", {}).keys(),
                "frozen non-strict Q1 unexpectedly reports a loaded direct pack")


def target_trace_contract(service):
    check_target_variant(service)
    required = {field: service[field] for field in TRACE_SELECTIONS if service.get(field) is not None}
    if GRAPH_FIELD in required:
        required[GRAPH_ACTIVE] = True
    if service.get("rope_phase_cache"):
        required["rope_phase_cache"] = service["rope_phase_cache"]
    if service.get(INDEX_SCORE_FIELD) is not None:
        required.update(ordered_prefill=True, ordered_prefill_pack=ORDERED_PREFILL)
    if service.get("reuse_kv_prefill"):
        check_prefill_packs(service)
        required.update(ordered_prefill=True, ordered_prefill_pack=ORDERED_PREFILL, reuse_kv_prefill=True,
                        reuse_kv_prefill_pack=REUSE_KV_PREFILL)
    if service.get("strict_q1") or service.get("verification_policy") == "independent-q1":
        required.update(strict_q1=service["strict_q1"], direct_q1_pack=DIRECT_Q1 if service["strict_q1"] else None)
    if required:
        required.update(target_math="hy4-serving-v1", arithmetic="ordered-fidelity", tiled_prefill=False,
                        verification_policy=service.get("verification_policy"))
    if service.get("pp_split", 22) != 22:
        required["pp_split"] = service["pp_split"]
    return required


def trace_has_contract(record, contract):
    return (record.get("rope_phase_cache") == contract.get("rope_phase_cache")
            and (GRAPH_ACTIVE in contract or record.get(GRAPH_ACTIVE, False) is False)
            and all(record.get(field) == contract.get(field) for field in TRACE_SELECTIONS)
            and type(record.get("pp_split", 22)) is int
            and record.get("pp_split", 22) == contract.get("pp_split", 22)
            and all(key in record and type(record[key]) is type(v) and record[key] == v for key, v in contract.items()))


def launch_split(args):
    options = args if isinstance(args, dict) else native_launch_options(args)
    value = options.get("--pp-split", "22")
    require(re.fullmatch(r"\+?0*2[123]", value), "invalid native Hy4 pipeline split")
    return int(value)


def launch_target_math(options):
    reuse = "--hy4-reuse-kv-prefill" in options
    ordered = reuse or "--hy4-ordered-prefill" in options
    strict = "--hy4-strict-q1" in options
    return dict(reuse_kv_prefill=reuse, ordered_prefill=ordered, strict_q1=strict,
                fidelity=ordered or strict or "--hy4-fidelity" in options,
                tiled_prefill="--hy4-tiled-prefill" in options)


def check_launch_target(options, service):
    require((GRAPH_FLAG in options) == (service.get(GRAPH_FIELD) is not None),
            "frozen correction graph selection disagrees with launch")
    proposal = service.get(PROPOSAL_HEAD_FIELD)
    require((PROPOSAL_HEAD_FLAG in options) == (PROPOSAL_PROOF_FLAG in options) == (proposal is not None),
            "frozen DFly2 proposal head disagrees with the native launch")
    if proposal is not None:
        require(options[PROPOSAL_PROOF_FLAG].lower() == proposal["qualification_sha256"]
                and options.get("--dfly2-manifest-sha256", "").lower() == proposal["dfly_manifest_sha256"]
                and options.get("--dfly2-cubin-sha256", "").lower() == proposal["dfly_cubin_sha256"],
                "frozen DFly2 proposal head proof or draft differs from the launch digest")
    check_dfly_kv_launch(options, service)
    for field, flags in TARGET_PACK_FLAGS.items():
        selected = service.get(field) is not None
        for flag in flags:
            require((flag in options) == selected, f"frozen {field} selection disagrees with launch flag {flag}")
    if PACKED_CONSUMER_FLAG in options:
        require(int(options.get("--prefill-chunk", 64)) == 64, "packed consumer requires a 64-row prefill chunk")
    require(options.get(PACKED_QUALIFICATION_FLAG) ==
            (service.get(PACKED_CONSUMER_FIELD) or {}).get("qualification_sha256"),
            "packed consumer qualification digest disagrees with the native launch")
    expert = launch_ordered_expert(options)
    selected = service.get(ORDERED_EXPERT_FIELD)
    require((expert is None and selected is None)
            or (expert is not None and selected is not None and selected["abi"] == ORDERED_EXPERT_FLAGS[expert]["abi"]),
            "frozen ordered expert prefill selection disagrees with launch selector")
    if needs_ordered_expert_forwards(service):
        require(service["ordered_expert_prefill_chunk"] == int(options.get("--prefill-chunk", 64)),
                "frozen W22 ordered expert prefill chunk disagrees with launch")
    for field, enabled in launch_target_math(options).items():
        require(service.get(field, False) is enabled, f"frozen {field} disagrees with the native launch")
    require(service.get("offset_routed_readers", False) is ("--hy4-offset-routed-readers" in options)
            and (not service.get("offset_routed_readers") or "--hy4-parallel-routed-upload" in options),
            "frozen offset routed readers disagree with the native launch")
    phase = service.get("rope_phase_cache")
    require(("--hy4-rope-cache" in options) == ("--hy4-rope-cache-sha256" in options) == (phase is not None),
            "frozen rope_phase_cache disagrees with the native launch")
    if phase is not None:
        require(options["--hy4-rope-cache-sha256"] == phase["sha256"],
                "frozen rope_phase_cache differs from the launch digest")
    if "dfly2_arithmetic" in service or "--dfly2-arithmetic" in options:
        expected = options.get("--dfly2-arithmetic", "ordered" if service["k"] else None)
        require(service.get("dfly2_arithmetic") == expected, "frozen DFly2 arithmetic disagrees with the native launch")


def check_dfly_kv_launch(options, service):
    selected = service.get(DFLY_KV_FIELD) is not None
    require((DFLY_KV_FLAG in options) == selected, "frozen DFly2 KV projection disagrees with launch")
    if selected:
        require("--pp-overlap-prefill" not in options
                and int(options.get("--prefix-cache", 0)) == 0
                and options.get("--dfly2-manifest-sha256") == DFLY_KV["dfly_manifest_sha256"]
                and options.get("--dfly2-cubin-sha256") == DFLY_KV["dfly_cubin_sha256"],
                "DFly2 KV projection requires the qualified cold strict serial draft launch")


def launch_ordered_expert(options):
    selected = ORDERED_EXPERT_FLAGS.keys() & options.keys()
    require(len(selected) <= 1, "choose one Hy4 ordered expert prefill selector")
    return next(iter(selected), None)


def record_singleton_selections(record, service, sample):
    """Keep an absent selection distinct from an explicit off or a different image."""
    for field in SINGLETON_SELECTIONS:
        expected = service.get(field)
        if field not in record:
            if expected is None:
                continue  # Older releases did not emit disabled selections.
            state = "missing"
        elif record[field] is None:
            state = "disabled"
        elif expected is not None and record[field] != expected:
            state = "changed"
        else:
            state = "selected"
        sample.setdefault("singleton_selector_states", {})[field] = state
        if state == "changed":
            raise ValueError(f"trace {field} identity changed from the frozen launch")
        if state == "disabled" and expected is not None:
            raise ValueError(f"trace {field} is disabled but the frozen launch selected it")
        if state == "selected" and expected is None:
            raise ValueError(f"trace {field} is selected but the frozen launch disabled it")


def comparable_argv(argv):
    result = [argv[1]]
    for name, value in native_launch_options(argv[2:]).items():
        result.append(name)
        if value is not None:
            result.append("<per-launch value>" if name in ("--round-trace", "--startup-trace", "--instance-id", "--hy4-coarse-phases") else value)
    return result


def process_info(pid, url, procfs=Path("/proc")):
    """Tie the listening socket, argv, package pins and executable to the same local process."""
    parts = parse.urlsplit(service_url(url))
    require(parts.hostname == "127.0.0.1", "native PID attestation requires its local IPv4 loopback listener")
    port = parts.port
    proc = procfs / str(pid)
    require((proc / "ns/net").samefile(procfs / "self/ns/net"), "PID listener is in a different network namespace")
    start = (proc / "stat").read_text().rsplit(")", 1)[1].split()[19]
    sockets = set()
    for fd in (proc / "fd").iterdir():
        try:
            sockets.add(str(fd.readlink()))
        except FileNotFoundError:
            continue
    require(any(fields[1] == f"0100007F:{port:04X}" and fields[3] == "0A"
                and f"socket:[{fields[9]}]" in sockets
                for line in (proc / "net/tcp").read_text().splitlines()[1:]
                if (fields := line.split())), "PID does not own the dedicated Hy4 listener")
    argv = (proc / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    options = serving_launch_options(argv)
    flag = options.get

    def path(name):
        value = flag(name)
        require(value is not None, f"missing launch flag {name}")
        target = Path(value)
        return proc / "root" / target.relative_to("/") if target.is_absolute() else proc / "cwd" / target

    pins = read_json(ROOT / "runtime/src/package/hy4_pins.json")
    require((pins["model"], pins["revision"]) == (MODEL, REVISION), "unexpected checkpoint pins")
    verify_files(path("--checkpoint-dir"), {"config.json": pins["config_sha256"],
                                             "model.safetensors.index.json": pins["index_sha256"]})
    verify_files(path("--tokenizer-dir"), TOKENIZER_PINS)
    math_mode = launch_target_math(options)
    ordered, reuse, fidelity = (math_mode[k] for k in ("ordered_prefill", "reuse_kv_prefill", "fidelity"))
    artifacts = {}
    selected = {}
    if GRAPH_FLAG in options:
        selected[GRAPH_FIELD] = CORRECTION_GRAPH.copy()
    if PROPOSAL_HEAD_FLAG in options or PROPOSAL_PROOF_FLAG in options:
        require(argv[1] == "hy4" and PROPOSAL_HEAD_FLAG in options and PROPOSAL_PROOF_FLAG in options,
                "native DFly2 proposal head requires its directory and detached qualification digest")
        selected[PROPOSAL_HEAD_FIELD] = selected_proposal_head(path(PROPOSAL_HEAD_FLAG), flag(PROPOSAL_PROOF_FLAG), artifacts)
    if DFLY_KV_FLAG in options:
        require(argv[1] == "hy4", "DFly2 KV projection requires native Hy4 serving")
        directory = path(DFLY_KV_FLAG)
        for name, expected in DFLY_KV_FILES.items():
            actual = file_digest(directory / name)
            require(actual == expected, f"DFly2 KV projection {name} differs from the qualified pin")
            artifacts[f"{DFLY_KV_FIELD}/{name}"] = actual
        selected[DFLY_KV_FIELD] = DFLY_KV.copy()
    if "--hy4-ordered-projection-prefill" in options or "--hy4-ordered-projection-allowlist" in options:
        selected["ordered_projection_prefill"] = selected_target_pack(
            "ordered_projection_prefill", path("--hy4-ordered-projection-prefill"),
            path("--hy4-ordered-projection-allowlist"), artifacts)
    expert_flag = launch_ordered_expert(options)
    if expert_flag:
        require(argv[1] == "hy4" and fidelity and "--hy4-tiled-prefill" not in options
                and int(flag("--prefill-chunk", 64)) > 1, "ordered expert prefill requires ordered multirow serving")
        selected[ORDERED_EXPERT_FIELD] = {
            **selected_target_pack(ORDERED_EXPERT_FIELD, path(expert_flag), None, artifacts),
            **ORDERED_EXPERT_FLAGS[expert_flag],
        }
    if "--hy4-q1-expand-kv" in options:
        require(argv[1] == "hy4" and math_mode["strict_q1"] and not math_mode["tiled_prefill"],
                "Q1 expansion requires native strict Q1 serving")
        directory = path("--hy4-q1-expand-kv")
        selected["q1_expand_kv"] = selected_target_pack("q1_expand_kv", directory, directory / "selection.json", artifacts)
    if "--hy4-ordered-projection-q1-v1" in options:
        selected["ordered_projection_q1"] = selected_target_pack(
            "ordered_projection_q1", path("--hy4-ordered-projection-q1-v1"),
            None, artifacts)
    if INDEX_SCORE_FLAG in options:
        require(argv[1] == "hy4" and ordered, "tiled index scores requires ordered Hy4 prefill")
        selected[INDEX_SCORE_FIELD] = selected_target_pack(
            INDEX_SCORE_FIELD, path(INDEX_SCORE_FLAG), None, artifacts)
    if ORDERED_HEAD_FLAG in options:
        require(argv[1] == "hy4" and fidelity, "ordered singleton head requires ordered Hy4 serving")
        selected[ORDERED_HEAD_FIELD] = selected_target_pack(
            ORDERED_HEAD_FIELD, path(ORDERED_HEAD_FLAG), None, artifacts)
    if PACK32_FLAG in options:
        require(argv[1] == "hy4" and fidelity and not math_mode["tiled_prefill"],
                "Pack32 requires an ordered native target")
        selected[PACK32_FIELD] = selected_target_pack(PACK32_FIELD, path(PACK32_FLAG), None, artifacts)
    if PACKED_CONSUMER_FLAG in options or PACKED_QUALIFICATION_FLAG in options:
        require(PACKED_CONSUMER_FLAG in options and argv[1] == "hy4" and reuse and int(flag("--prefill-chunk", 64)) == 64,
                "packed consumer requires native W12 prefill and a 64-row chunk")
        selected[PACKED_CONSUMER_FIELD] = selected_packed_consumer(
            path(PACKED_CONSUMER_FLAG), flag(PACKED_QUALIFICATION_FLAG), artifacts)
    if ORDERED_IHC_FLAG in options:
        require(argv[1] == "hy4" and fidelity and "--hy4-tiled-prefill" not in options,
                "ordered iHC requires an ordered native target")
        selected[ORDERED_IHC_FIELD] = selected_target_pack(
            ORDERED_IHC_FIELD, path(ORDERED_IHC_FLAG), None, artifacts)
    phase_cache = None
    if "--hy4-rope-cache" in options or "--hy4-rope-cache-sha256" in options:
        require(argv[1] == "hy4" and fidelity and "--hy4-rope-cache" in options and "--hy4-rope-cache-sha256" in options,
                "rotary phase cache requires ordered target math and a detached SHA-256")
        actual = file_digest(path("--hy4-rope-cache"))
        require(actual == flag("--hy4-rope-cache-sha256"), "rotary phase file differs from the launch digest")
        phase_cache = {"sha256": actual, "version": "hy4-text-rope-cache/v1"}
        artifacts["rope_phase_cache"] = actual
    if argv[1] == "hy4-replay":
        k, shape = 0, (int(flag("--max-context", 128)), 1, 1)
    else:
        k, shape = launch_shape(options)
        pack_option = next((name for name in reversed(options) if name in ("--packs", "--kernels")), "--packs")
        root = path(pack_option)
        packs = ["fp8", "engram_ihc", "mla", "moe"]
        if fidelity:
            packs.extend(("engram_fidelity", "mla_fidelity"))
        if "--hy4-strict-q1" in options:
            packs.append(DIRECT_Q1["pack"])
        if ordered:
            packs.append(ORDERED_PREFILL["pack"])
        if reuse:
            packs.append(REUSE_KV_PREFILL["pack"])
        if "--hy4-tiled-prefill" in options:
            packs.append("prefill")
        for pack in packs:
            directory = root / pack
            cubins = sorted(directory.glob("*.cubin"))
            require(cubins, f"no cubins in the resident {pack} pack")
            for artifact in [directory / "manifest.json", *cubins]:
                artifacts[str(artifact.relative_to(root))] = file_digest(artifact)
        if k:
            cubin = path("--dfly2-cubin")
            artifacts["dfly2_cubin"] = file_digest(cubin)
            require(artifacts["dfly2_cubin"] == flag("--dfly2-cubin-sha256"), "wrong pinned DFly2 cubin")
            # The native loader verifies the ELF and the entry ABI. Bind its exact manifest too.
            artifacts["dfly2_kernel_manifest"] = file_digest(cubin.with_name("manifest.json"))
        if "--cublaslt" in options:
            artifacts["cublaslt"] = file_digest(path("--cublaslt"))
    draft_math = flag("--dfly2-arithmetic", "ordered" if k else None)
    check_dfly2_arithmetic(k, draft_math)
    verification_policy = launch_verification(k, flag("--hy4-verify"))
    devices = [int(flag("--device0", 0)), int(flag("--device1", 1))]
    require(min(devices) >= 0 and len(set(devices)) == 2, "invalid native CUDA device mapping")
    split = launch_split(options)
    spans = {"rank0": f"0-{split - 1}", "rank1": f"{split}-41", "dfly2": "0-4"}
    parts = ("rank0", "rank1", "dfly2") if k else ("rank0", "rank1")
    manifests = {}
    for part in parts:
        expected = flag(f"--{part}-manifest-sha256")
        require(isinstance(expected, str) and re.fullmatch("[0-9a-f]{64}", expected),
                f"missing trusted {part} manifest digest")
        header = hashlib.sha256()
        model_ok = shape_ok = False
        with path(f"--{part}-package").open("rb") as f:
            magic = f.readline(64)
            require(magic == b"sm80-exec/v2\n", f"invalid {part} package header")
            header.update(magic)
            for line in f:
                header.update(line)
                model_ok |= line == f"model {MODEL}@{REVISION}\n".encode()
                shape_line = f"shape hy4_flash {part} {spans[part]}".encode()
                shape_ok |= line == shape_line + b" native\n" or (
                    part == "rank1" and line == shape_line + b" native+w8-head\n")
                if line == b"end\n":
                    break
            else:
                raise ValueError(f"incomplete {part} manifest")
        require(model_ok and shape_ok and header.hexdigest() == expected, f"wrong {part} package")
        manifests[part] = expected
    epoch = f"{(procfs / 'sys/kernel/random/boot_id').read_text().strip()}/{pid}/{start}"
    instance = {"instance_id": flag("--instance-id", epoch), "process_epoch": epoch, "launch_argv_sha256": digest(argv[1:])}
    # Trace destinations and instance names often change on restart. Preserve the exact argv
    # hash in the run and retain instrumentation flags in the comparable configuration.
    frozen = {"name": f"sm80-serve {argv[1]}", "base_url": url, "provider": "sm80-native",
              "model": flag("--model", SERVED_ID), "checkpoint": [MODEL, REVISION],
              "tokenizer": [TOKENIZER, TOKENIZER_REV], "binary_sha256": file_digest(proc / "exe"),
              "argv_sha256": digest(comparable_argv(argv)), "manifests": manifests, "artifacts": artifacts,
              "round_trace": "--round-trace" in options, "trace_experts": "--trace-experts" in options,
              "startup_trace": "--startup-trace" in options,
              "tiled_prefill": "--hy4-tiled-prefill" in options,
              "ordered_prefill": ordered,
              "strict_q1": "--hy4-strict-q1" in options,
              "fidelity": fidelity,
              "nvtx": "--hy4-nvtx" in options, "device_ordinals": devices,
              "sampling_launch_options": {"model_card_sampling": "--model-card-sampling" in options,
                                          **{key: flag("--"+key.replace("_","-")) for key in ("temperature","top_p","top_k")}},
              "dfly2_arithmetic": draft_math, "verification_policy": verification_policy,
              "hardware_id": sha(Path("/etc/machine-id").read_bytes()), "k": k,
              "max_context": int(shape[0]), "slots": int(shape[1]), "max_batch": int(shape[2])}
    if reuse or frozen["binary_sha256"] not in PRE_INDEPENDENT_ELFS:
        frozen["reuse_kv_prefill"] = reuse
    if phase_cache is not None:
        frozen["rope_phase_cache"] = phase_cache
    if "--hy4-parallel-routed-upload" in options:
        frozen["parallel_routed_upload"] = True
    if "--hy4-offset-routed-readers" in options:
        require("--hy4-parallel-routed-upload" in options, "offset routed readers require parallel routed upload")
        frozen["offset_routed_readers"] = True
    if split != 22:
        frozen["pp_split"] = split
    frozen.update(selected)
    if needs_ordered_expert_forwards(frozen):
        frozen["ordered_expert_prefill_chunk"] = int(flag("--prefill-chunk", 64))
    check_target_variant(frozen)
    check_dfly_kv_launch(options, frozen)
    dequant_cache = int(flag("--prefill-dequant-cache-mib", 0))
    require(dequant_cache >= 0, "negative prefill dequant cache budget")
    if dequant_cache:
        frozen["prefill_dequant_cache_mib"] = dequant_cache
    return frozen, instance


def validate_service(frozen, k):
    service_url(frozen["base_url"])
    require(frozen["model"] in (MODEL, SERVED_ID) and "hy4" in frozen["name"].lower()
            and isinstance(frozen["provider"], str) and frozen["provider"], "expected named Hy4 model/provider")
    require(frozen["checkpoint"] == [MODEL, REVISION] and frozen["tokenizer"] == [TOKENIZER, TOKENIZER_REV],
            "frozen checkpoint or tokenizer revision differs")
    require(type(k) is int and k in (0, 5) and type(frozen["k"]) is int and frozen["k"] == k,
            "requested k differs from the frozen service")
    split = frozen.get("pp_split", 22)
    require(type(split) is int and split in (21, 22, 23), "invalid frozen Hy4 pipeline split")
    parts = {"rank0", "rank1"} | ({"dfly2"} if k else set())
    require(set(frozen["manifests"]) == parts, "frozen manifest set differs from requested k")
    for v in [frozen[key] for key in ("binary_sha256", "argv_sha256", "hardware_id")] + list(frozen["manifests"].values()):
        require(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v), "invalid frozen SHA-256")
    for field in ("max_context", "slots", "max_batch"):
        require(type(frozen[field]) is int and frozen[field] > 0, f"invalid frozen {field}")
    for field in ("fidelity", "tiled_prefill", "ordered_prefill", "reuse_kv_prefill", "strict_q1", "nvtx", "startup_trace"):
        if field in frozen:
            require(type(frozen[field]) is bool, f"invalid frozen {field}")
    require(type(frozen.get("offset_routed_readers", False)) is bool
            and (not frozen.get("offset_routed_readers") or frozen.get("parallel_routed_upload") is True),
            "frozen offset routed readers require parallel routed upload")
    if "device_ordinals" in frozen:
        devices = frozen["device_ordinals"]
        require(isinstance(devices, list) and len(devices) == 2 and
                all(type(d) is int and d >= 0 for d in devices) and devices[0] != devices[1],
                "invalid frozen CUDA device mapping")
    require(not (frozen.get("fidelity") and frozen.get("tiled_prefill")),
            "ordered fidelity and tiled prefill are incompatible")
    check_target_variant(frozen)
    check_prefill_packs(frozen)
    if "dfly2_arithmetic" in frozen:
        check_dfly2_arithmetic(k, frozen["dfly2_arithmetic"])
    if "verification_policy" in frozen:
        check_verification_policy(k, frozen["verification_policy"])


def opener():
    # An ambient proxy or redirect would bypass the checked listener.
    return request.build_opener(request.ProxyHandler({}), bench_chat.NoRedirects())


def attest(frozen, pid, timeout, *, require_http_instance=False):
    validate_service(frozen, frozen["k"])
    instance = None
    observed = frozen
    if pid is not None:
        observed, instance = process_info(pid, frozen["base_url"])
        # Older freezes already include the complete comparable argv digest. Recover
        # the explicit arithmetic settings from that same launch when its digest matches.
        modes = {key: observed[key] for key in ("fidelity", "dfly2_arithmetic", "nvtx", "device_ordinals",
                                                 "sampling_launch_options", "verification_policy")}
        if observed.get("strict_q1") is False:
            modes["strict_q1"] = False
        if observed.get("ordered_prefill") is False:
            modes["ordered_prefill"] = False
        if observed.get("reuse_kv_prefill") is False:
            modes["reuse_kv_prefill"] = False
        if observed.get("startup_trace") is False:
            modes["startup_trace"] = False
        require(observed == {**modes, **frozen}, "running process differs from frozen service")
    with opener().open(frozen["base_url"] + "/models", timeout=timeout) as reply:
        listing = json.load(reply)["data"]
    require(isinstance(listing, list) and len(listing) == 1 and listing[0].get("id") == frozen["model"]
            and listing[0].get("owned_by") == frozen["provider"], "wrong live model/provider")
    if pid is None:
        entry = listing[0]
        require(digest(entry.get("hy4_benchmark")) == digest(frozen),
                "model listing lacks frozen pins and k. Supply --pid locally.")
        instance = {"instance_id": entry.get("instance_id")}
    elif require_http_instance or "instance_id" in listing[0]:
        require(listing[0].get("instance_id") == instance["instance_id"], "PID and HTTP instance identities disagree")
    require(isinstance(instance["instance_id"], str) and instance["instance_id"], "missing live service instance ID")
    return observed, instance


@dataclass(frozen=True)
class Cell:
    name: str
    kind: str
    domain: str = "prose"
    sampling: str = "greedy"
    depth: int = 0
    lanes: int = 1
    fraction: float = 0.0
    max_tokens: int = 192


def verify_reserve(k, max_tokens):
    # Keep the actual server admission contract in runtime/src/serve/engine.rs:mtp_context_reserve.
    return k - 1 if k and max_tokens > 1 else 0


def matrix(profile, k=0):
    cells = []
    if profile == "A":
        for domain in DOMAINS:
            for mode in TEMPS:
                cells.append(Cell(f"decode-{domain}-{mode}", "decode", domain, mode))
    if profile == "B":
        for lanes, label in [(1, "c1"), (4, "c1-to-c4"), (8, "c8"), (16, "c16")]:
            for mode in TEMPS:
                cells.append(Cell(f"{label}-{mode}", "transition" if lanes == 4 else "concurrent",
                                  sampling=mode, lanes=lanes))
    context, slots, _ = PROFILES[profile]
    if profile == "B":
        for pct in (50, 99):
            cells.append(Cell(f"needle-{context}-{pct}", "needle", depth=context, fraction=pct / 100, max_tokens=32))
    if profile != "B":
        depths = (14_000, 114_000, 174_000, 244_000, context) if profile == "A" else (524_288, context)
        for depth in depths:
            cells.append(Cell(f"deep-{depth}", "deep", depth=depth))
            for pct in (50, 99):
                cells.append(Cell(f"needle-{depth}-{pct}", "needle", depth=depth, fraction=pct / 100, max_tokens=32))
        cache_depths = sorted({32, 52, 81_000, *depths}) if profile == "A" else depths
        for depth in cache_depths:
            for kind in ("cold", "warm"):
                cells.append(Cell(f"{kind}-{depth}", kind, depth=depth, max_tokens=64))
    cells.append(Cell(f"capacity-{context}x{slots}", "capacity", depth=context,
                      lanes=slots, fraction=.5, max_tokens=32))
    # The full-capacity cache pair needs an aligned input and a 64-token tail even at k=5.
    return [replace(c, max_tokens=c.max_tokens-verify_reserve(k, c.max_tokens))
            if c.kind in ("cold", "warm") and c.depth == context else c for c in cells]


SITES = ("Alder Creek", "North Ridge", "Cedar Spit", "Fern Basin", "South Inlet", "Oak Meadow", "Fir Gap")
NOTES = (
    " At {site}, survey {i} recorded {a} mm of rain. The observer checked gauge {b} before copying the reading.",
    " Log {i} from {site} shows the wind fell from {a} to {b} knots after the tide turned.",
    " In trial {i} the {site} sensor wrote {a} packets to its buffer. Only {b} were ready when the reader woke.",
    " Entry {i} assigns {a} samples collected near {site} to tray {b}. Two labels were rewritten after the crossing.",
    " Route {i} passes {site} at kilometer {a}. The crew photographed a second trail marker {b} meters beyond the fork.",
    " Test {i} at {site} compares a direct sum with one taken in batches of {b}. The final checksum is {a}.",
)


def field_note(i):
    value = (i*1103515245 + 12345) & 0x7fffffff
    return NOTES[(value >> 8) % len(NOTES)].format(i=i, site=SITES[value % len(SITES)],
                                                   a=value % 149, b=1+(value >> 16) % 37)


class Codec:
    def __init__(self, directory):
        verify_files(directory, TOKENIZER_PINS)
        from jinja2 import Environment
        from tokenizers import Tokenizer
        self.bpe = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.template = Environment(trim_blocks=True, lstrip_blocks=True).from_string(
            (directory / "chat_template.jinja").read_text())
        self.notes = []
        self.note_ends = [0]

    def render(self, text):
        return self.template.render(messages=[{"role": "user", "content": text}], tools=[],
                                    reasoning_effort="no_think", add_generation_prompt=True)

    def encode(self, text):
        return self.bpe.encode(text, add_special_tokens=False).ids

    def token_position(self, rendered, char_offset):
        return self.bpe.encode(rendered, add_special_tokens=False).char_to_token(char_offset)

    def filler(self, n):
        # Size varying, numbered records once. The final template is always re-encoded
        # after choosing a cut, including any merges at the two new boundaries.
        while self.note_ends[-1] < n:
            note = field_note(len(self.notes))
            self.notes.append(note)
            self.note_ends.append(self.note_ends[-1] + len(self.encode(note)))
        end = bisect_right(self.note_ends, n)-1
        return "".join(self.notes[:end]) + " x" * (n - self.note_ends[end])


def corpus(domain, n):
    if domain == "json":
        obj = [{"id": n+i, "square": (n+i)**2} for i in range(8)]
        return (f"Return only a JSON array of eight objects, in ascending order from {n} through {n+7}. "
                'Give each object the keys "id" and "square" with integer values for the number and its square.', obj)
    if domain == "math":
        values = [(n+i)*(n+i+1)//2 for i in range(14)]
        return (f"Compute triangular numbers T({n}) through T({n+13}), inclusive, where T(j)=j*(j+1)/2. "
                "Reply with just the fourteen integers separated by commas.", values)
    if domain == "code":
        values = [(n+i, (n+i)**2) for i in range(12)]
        return (f"Write a Python function named lookup with no arguments. Return a literal dict mapping "
                f"each integer {n} through {n+11} to its square. Only the function, with no markdown.", dict(values))
    start, end = ("At first light", "the lamp went out")
    return (f'Write a 45 to 80 word story about a harbor. Begin "{start}" and end "{end}." '
            f'Mention buoy {n} and a gull. Give just the story.', [start, end + ".", str(n), "gull"])


def answer_ok(kind, expected, text):
    text = text.strip()
    try:
        if kind == "json":
            return json.dumps(json.loads(text), sort_keys=True) == json.dumps(expected, sort_keys=True)
        if kind == "math":
            return re.fullmatch(r"\d+(?:\s*,\s*\d+)*", text) is not None and [int(v) for v in text.split(",")] == expected
        if kind == "code":
            tree = ast.parse(text).body
            if len(tree) != 1 or not isinstance(fn := tree[0], ast.FunctionDef) or fn.name != "lookup":
                return False
            if fn.decorator_list or any((fn.args.posonlyargs, fn.args.args, fn.args.kwonlyargs, fn.args.vararg, fn.args.kwarg)):
                return False
            return (len(fn.body) == 1 and isinstance(fn.body[0], ast.Return)
                    and ast.literal_eval(fn.body[0].value) == {int(k): v for k, v in expected.items()})
        if kind == "prose":
            words = text.split()
            return (45 <= len(words) <= 80 and text.startswith(expected[0]) and text.endswith(expected[1])
                    and re.search(r"\bbuoy\s+" + expected[2] + r"\b", text, re.I) is not None
                    and re.search(r"\bgull\b", text, re.I) is not None and len(set(words)) >= 25)
        return text == expected
    except (ValueError, TypeError, SyntaxError, RecursionError):
        return False


@dataclass
class Prompt:
    text: str
    ids: list
    answer_kind: str
    expected: object
    needle_token: int | None = None
    expected_cached: int | None = 0
    prime: object = None


def fit(codec, before, after, target):
    count = target - len(codec.encode(codec.render(before + after)))
    for _ in range(8):
        require(count >= 0, "requested depth cannot fit the template and task")
        text = before + codec.filler(count) + after
        ids = codec.encode(codec.render(text))
        if len(ids) == target:
            return text, ids
        count += target - len(ids)
    raise ValueError(f"cannot construct exact {target}-token prompt")


def prefix_length(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def prepare(codec, cell, context, rep, lane, seed, k=0):
    key = digest([seed, cell.name, rep, lane])
    task_key = digest([seed, rep, lane])
    n = 3 + int(task_key[:5], 16) % 28
    # The nonce comes before all shared prose. A cold hit is still rejected using measured usage.
    header = str(int(key[:8], 16) % 900 + 100) if cell.depth == 32 else key[:10] + "\n"
    max_input = context - cell.max_tokens - verify_reserve(k, cell.max_tokens)
    if cell.kind in ("decode", "concurrent", "transition", "deep"):
        domain = DOMAINS[lane % 4] if cell.kind in ("concurrent", "transition") else cell.domain
        task, expected = corpus(domain, n)
        if cell.depth:
            text, ids = fit(codec, header, "\n\n" + task, min(cell.depth, max_input))
        else:
            text = header + task
            ids = codec.encode(codec.render(text))
        return Prompt(text, ids, domain, expected)

    size = min(cell.depth, max_input)
    if cell.kind in ("needle", "capacity"):
        code = "HY-" + key[12:24].upper()
        marker = "\nThe recovery code is " + code + "."
        # At full context the marker position includes the chat template and the output reservation.
        intro_len = len(codec.encode(codec.render(header).split(header)[0] + header))
        before = header + codec.filler(max(0, round(size*cell.fraction) - intro_len))
        text, ids = fit(codec, before + marker, "\nReply with only the recovery code.", size)
        rendered = codec.render(text)
        pos = codec.token_position(rendered, rendered.index(code))
        require(pos is not None and abs(pos / size - cell.fraction) < .01, "needle outside its planned token position")
        return Prompt(text, ids, "exact", code, needle_token=pos)

    if cell.kind == "cold":
        text, ids = fit(codec, header, "\nSay OAK.", size)
        return Prompt(text, ids, "exact", "OAK")

    # Leave exactly one uncached 64-token tail at long lengths with a 64-token fine-cut cache.
    if size >= 128:
        size -= size % 64
        prefix_size = size - 64
        rendered_header = codec.render(header)
        offset = len(codec.encode(rendered_header[:rendered_header.index(header)] + header))
        header += codec.filler(prefix_size + 3 - offset)
    warm_text, warm = fit(codec, header + " Blue", "\nSay ELM.", size)
    prime_text, prime = fit(codec, header + " Gold", "\nSay OAK.", size)
    shared = prefix_length(warm, prime)
    if size >= 128:
        require(shared // 64 * 64 == size - 64, "prime and query do not share the exact cache block boundary")
        expected_cached = size - 64
    else:
        expected_cached = None  # Sub-block prompts can only count as hits when the server reports one.
    prompt = Prompt(warm_text, warm, "exact", "ELM", expected_cached=expected_cached,
                    prime=Prompt(prime_text, prime, "exact", "OAK"))
    return prompt


def generation(cell, seed):
    return {"temperature": TEMPS[cell.sampling], "top_p": 1.0, "top_k": -1, "seed": seed,
            "chat_template_kwargs": {"reasoning_effort": "no_think"}, "max_tokens": cell.max_tokens,
            "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True}


PHASE2_CASES = {"B-short": "B", "A-short": "A", "1M-50": "1M", "1M-99": "1M"}


def short_slot_prompt(profile, lane):
    code = f"HY-{profile}-{lane+1:02d}-731"
    return code, f"{code}\nRepeat the code on the first line exactly. Output only that code."


def phase2_plan(case, k, codec, seed):
    """Materialize exactly one wave. The short check uses one distinct answer per native bank."""
    profile = PHASE2_CASES[case]
    context, slots, batch = PROFILES[profile]
    if profile == "1M":
        cell, = choose_cells(profile, f"needle-{context}-{case.split('-')[1]}", k)
    else:
        cell = Cell(f"phase2-{case}", "slot-smoke", lanes=slots, max_tokens=32)
    requests = []
    for lane in range(cell.lanes):
        if profile == "1M":
            p = prepare(codec, cell, context, 0, lane, seed, k)
        else:
            code, text = short_slot_prompt(profile, lane)
            p = Prompt(text, codec.encode(codec.render(text)), "exact", code)
        params = generation(cell, seed + lane)
        body = wire_body(SERVED_ID, p.text, params)
        requests.append({"lane": lane, "body": body, "request_sha256": sha(wire_bytes(body)),
                         "input_tokens": len(p.ids), "prompt_ids_sha256": ids_digest(p.ids),
                         "expected_answer": p.expected, "needle_token_index": p.needle_token})
    return {"schema": "hy4-phase2-plan-v1", "dry_run": True, "case": case, "profile": profile, "k": k,
            "seed": seed, "checkpoint": [MODEL, REVISION], "tokenizer": [TOKENIZER, TOKENIZER_REV],
            "geometry": {"max_context": context, "slots": slots, "max_batch": batch},
            "barrier_parties": cell.lanes, "required_simultaneously_resident_slots": cell.lanes,
            "verify_reserve_tokens": verify_reserve(k, cell.max_tokens),
            "requests": requests}


def token_ids(value):
    require(isinstance(value, list) and all(type(v) is int and 0 <= v < VOCAB for v in value),
            "invalid model token IDs")
    return value


def count(value, label):
    require(type(value) is int and value >= 0, f"invalid or missing {label}")
    return value


def completion_length_ok(result, cap):
    return result["completion_tokens"] <= cap and (result["finish_reason"] != "length" or result["completion_tokens"] == cap)


def stream(lines, model, first_content=lambda: None, *, finished=lambda: None):
    response_id = finish = usage = None
    content, ids = [], []
    have_ids = False
    first_at = None
    for event in bench_chat.sse_events(lines):
        if event == "[DONE]":
            finished()
            require(finish in ("stop", "length") and first_at is not None, "incomplete or empty completion")
            require(isinstance(usage, dict), "missing final token usage")
            prompt_n = count(usage.get("prompt_tokens"), "prompt_tokens")
            output_n = count(usage.get("completion_tokens"), "completion_tokens")
            require(output_n > 0 and count(usage.get("total_tokens"), "total_tokens") == prompt_n+output_n,
                    "inconsistent token usage")
            details = usage.get("prompt_tokens_details")
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
            if cached is not None:
                require(count(cached, "cached_tokens") <= prompt_n, "cached_tokens exceed prompt_tokens")
            if have_ids:
                require(len(ids) == output_n, "partial stream token IDs")
            return {"response_id": response_id, "content": "".join(content), "finish_reason": finish,
                    "prompt_tokens": prompt_n, "completion_tokens": output_n, "cached_tokens": cached,
                    "first_content_at": first_at, "output_ids": ids if have_ids else None}
        chunk = json.loads(event)
        require(isinstance(chunk, dict) and "error" not in chunk, "stream error")
        require(chunk.get("model") == model, "wrong model in stream")
        require(isinstance(chunk.get("id"), str) and chunk["id"] and response_id in (None, chunk["id"]),
                "missing or changed response ID")
        response_id = chunk["id"]
        choices = chunk.get("choices")
        require(isinstance(choices, list) and len(choices) <= 1, "invalid choices")
        if choices:
            choice = choices[0]
            require(isinstance(choice, dict) and type(choice.get("index")) is int and choice["index"] == 0
                    and finish is None, "unexpected choice or data after finish")
            delta = choice.get("delta")
            require(isinstance(delta, dict) and delta.get("role") in (None, "assistant")
                    and not any(delta.get(k) for k in ("reasoning_content", "reasoning", "tool_calls", "refusal")),
                    "unexpected delta in no_think text benchmark")
            value = delta.get("content")
            require(value is None or isinstance(value, str), "invalid content delta")
            if value:
                if first_at is None:
                    first_at = time.perf_counter()
                    first_content()
                content.append(value)
            batch_ids = choice.get("token_ids", delta.get("token_ids"))
            if batch_ids is not None:
                have_ids = True
                ids.extend(token_ids(batch_ids))
            finish = choice.get("finish_reason")
            require(finish in (None, "stop", "length"), "unexpected finish reason")
        if chunk.get("usage") is not None:
            require(usage is None and finish is not None, "duplicate or premature final usage")
            usage = chunk["usage"]
    raise ValueError("stream ended before [DONE]")


def checked_residency(resident, input_tokens, slots):
    require(isinstance(resident, dict), "missing full-prompt residency")
    slot = count(resident.get("slot"), "resident slot")
    start = count(resident.get("start_ns"), "residency start_ns")
    end = count(resident.get("end_ns"), "residency end_ns")
    require(slot < slots and start < end and count(resident.get("prompt_tokens"), "resident prompt tokens") == input_tokens,
            "invalid full-prompt residency interval")
    return resident


def residency_overlap(intervals, requested):
    """The process clock starts at trace open. Intervals are half-open and belong to one attested instance."""
    result = {"measured_intervals": len(intervals), "slots": sorted({r["slot"] for r in intervals}),
              "peak_simultaneously_resident_slots": None, "common_overlap_ns": None, "all_full_prompts_overlap": None}
    if not intervals or any(r.get("clock") != "monotonic_ns_since_trace_open" for r in intervals):
        return result
    events = sorted((t, delta, r["slot"]) for r in intervals for t, delta in ((r["start_ns"], 1), (r["end_ns"], -1)))
    active = set()
    peak = 0
    for _, delta, slot in events:
        if delta < 0:
            active.remove(slot)
        else:
            require(slot not in active, "overlapping full-prompt intervals on the same slot")
            active.add(slot)
            peak = max(peak, len(active))
    result["peak_simultaneously_resident_slots"] = peak
    if len(intervals) == requested:
        result["common_overlap_ns"] = max(0, min(r["end_ns"] for r in intervals) - max(r["start_ns"] for r in intervals))
        result["all_full_prompts_overlap"] = len(result["slots"]) == requested and result["common_overlap_ns"] > 0
    return result


def phase2_identity(plan, process, expected_policy):
    service, instance, argv = process["frozen"], process["instance"], process["argv"]
    validate_service(service, plan["k"])
    options = serving_launch_options(argv)
    check_launch_target(options, service)
    require(launch_split(options) == service.get("pp_split", 22), "frozen pipeline split differs from argv")
    require(plan.get("schema") == "hy4-phase2-plan-v1" and plan["case"] in PHASE2_CASES
            and PHASE2_CASES[plan["case"]] == plan["profile"] and plan["dry_run"] is True
            and plan["checkpoint"] == service["checkpoint"] and plan["tokenizer"] == service["tokenizer"],
            "wrong Phase 2 plan or process pins")
    geometry = tuple(service[key] for key in ("max_context", "slots", "max_batch"))
    require(geometry == PROFILES[plan["profile"]] and launch_shape(options) == (plan["k"], geometry)
            and plan["geometry"] == {key: service[key] for key in ("max_context", "slots", "max_batch")},
            "Phase 2 profile differs from the frozen process")
    require(service["provider"] == "sm80-native" and service["name"] == "sm80-serve hy4" and argv[1] == "hy4"
            and service.get("argv_sha256") == digest(comparable_argv(argv))
            and service["model"] == SERVED_ID and instance.get("launch_argv_sha256") == digest(argv[1:])
            and re.fullmatch(r"[^/]+/[1-9][0-9]*/[0-9]+", str(instance.get("process_epoch", "")))
            and isinstance(instance.get("instance_id"), str) and instance["instance_id"], "invalid native process identity")
    policy = launch_verification(plan["k"], options.get("--hy4-verify"))
    require(service.get("verification_policy") == policy and expected_policy in (None, policy)
            and plan.get("expected_verification_policy") in (None, policy),
            "frozen process selects a different verification policy")
    requested = PROFILES[plan["profile"]][1]
    cases = plan["requests"]
    require(plan["barrier_parties"] == plan["required_simultaneously_resident_slots"] == requested
            and [c["lane"] for c in cases] == list(range(requested))
            and len({c["prompt_ids_sha256"] for c in cases}) == requested, "invalid frozen lane plan")
    for case in cases:
        require(sha(wire_bytes(case["body"])) == case["request_sha256"] and case["body"]["model"] == service["model"],
                "changed planned request")
        cell = Cell("slot-smoke", "slot-smoke", lanes=requested, max_tokens=32)
        params = generation(cell, plan["seed"] + case["lane"])
        reserve = verify_reserve(plan["k"], cell.max_tokens)
        require(plan["verify_reserve_tokens"] == reserve and type(case["input_tokens"]) is int and
                0 < case["input_tokens"] <= service["max_context"] - cell.max_tokens - reserve, "invalid Phase 2 headroom")
        if plan["profile"] != "1M":
            answer, prompt = short_slot_prompt(plan["profile"], case["lane"])
        else:
            pct = int(plan["case"].split("-")[1])
            name = f"needle-{service['max_context']}-{pct}"
            answer = "HY-" + digest([plan["seed"], name, 0, 0])[12:24].upper()
            prompt = case["body"]["messages"][0]["content"]
            require(isinstance(prompt, str) and prompt.count(answer) == 1 and
                    case["input_tokens"] + cell.max_tokens + reserve == service["max_context"] and
                    type(case["needle_token_index"]) is int and abs(case["needle_token_index"] / case["input_tokens"] - pct/100) < .01,
                    "full-context needle, measured position or headroom differs from the plan")
        require(case["expected_answer"] == answer and case["body"] == wire_body(service["model"], prompt, params),
                "unexpected Phase 2 body or answer")
    return service, instance, policy, requested


def phase2_check(plan_path, directory, process_path, trace_path, expected_policy):
    plan = read_json(plan_path)
    service, instance, policy, requested = phase2_identity(plan, read_json(process_path), expected_policy)
    barrier_path = directory / "barrier.json"
    barrier = read_json(barrier_path)
    require(barrier["parties"] == requested and barrier["plan_sha256"] == file_digest(plan_path)
            and barrier["instance_id"] == instance["instance_id"], "barrier belongs to another plan or instance")
    submissions = {v["lane"]: v for v in barrier["submissions"]}
    require(len(submissions) == len(barrier["submissions"]) and submissions.keys() <= set(range(requested)),
            "duplicate or unknown lane in barrier receipt")
    released = barrier.get("released_monotonic_ns")
    lanes, samples = [], {}
    for case in plan["requests"]:
        i = case["lane"]
        row = {"lane": i, "expected_answer": case["expected_answer"], "completed_stream": False, "submitted": False,
               "planned_request_sha256": case["request_sha256"], "prompt_ids_sha256": case["prompt_ids_sha256"],
               "prompt_verified": False, "exact_answer": None, "cached_tokens": None, "cold_qualified": None,
               "trace_joined": False, "errors": []}
        lanes.append(row)
        receipt = {}
        receipt_matches_lane = False
        try:
            path = directory / f"lane-{i:02d}.json"
            receipt = read_json(path)
            row["receipt_sha256"] = file_digest(path)
            require(receipt["lane"] == i and receipt["request"] == case["body"]
                    and receipt["expected"] == case["expected_answer"], "captured request differs from planned lane")
            receipt_matches_lane = True
            prompt = token_ids(receipt["prompt_ids"])
            require(len(prompt) == case["input_tokens"] and
                    ids_digest(prompt) == receipt["prompt_ids_sha256"] == case["prompt_ids_sha256"],
                    "captured native prompt IDs differ from frozen lane")
            row["prompt_verified"] = True
        except (OSError, KeyError, TypeError, ValueError) as exc:
            row["errors"].append(str(exc))
        try:
            sub = submissions[i]
            start = receipt.get("client_start_monotonic_ns") if receipt_matches_lane else None
            require(type(released) is int and type(start) is int and type(sub["start_ns"]) is int
                    and 0 < released <= start == sub["start_ns"],
                    "missing submission after barrier release")
            row.update(submitted=True, start_ns=start)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            row["errors"].append(str(exc))
        try:
            path = directory / f"lane-{i:02d}.sse"
            with path.open("rb") as f:
                result = stream(f, service["model"])
            result.pop("first_content_at")  # Replaying an SSE file cannot measure first-token time.
            row.update(completed_stream=True, stream_sha256=file_digest(path), **result)
            row["output_text_sha256"] = sha(result["content"].encode())
            row["output_ids_sha256"] = ids_digest(result["output_ids"]) if result["output_ids"] is not None else None
            row["exact_answer"] = answer_ok("exact", case["expected_answer"], result["content"])
            if row["prompt_verified"] and result["prompt_tokens"] == case["input_tokens"] and result["cached_tokens"] is not None:
                row["cold_qualified"] = result["cached_tokens"] == 0
            if row["cold_qualified"] is not True:
                row["errors"].append("cold lane has reused or unmeasured cache")
            require(completion_length_ok(result, case["body"]["max_tokens"]), "unexpected completion length")
            require(row["prompt_tokens"] == case["input_tokens"], "wrong prompt usage")
            require(row["output_ids"] is not None, "missing generated IDs in stream")
            recorded = receipt.get("response") if receipt_matches_lane else None
            require(isinstance(recorded, dict) and all(recorded.get(key) == value for key, value in result.items()),
                    "lane receipt differs from raw stream")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            row["errors"].append(str(exc))
        if row["completed_stream"]:
            try:
                sub = submissions[i]
                end = receipt.get("client_end_monotonic_ns") if row["submitted"] else None
                require(type(end) is int and type(sub["end_ns"]) is int and row["start_ns"] < end == sub["end_ns"]
                        and row["response_id"] == sub["response_id"], "completion differs from barrier receipt")
                row["end_ns"] = end
            except (KeyError, TypeError, ValueError) as exc:
                row["errors"].append(str(exc))
            samples.setdefault(row["response_id"], []).append((case, row))
    joined, groups = set(), {}
    trace_hash = hashlib.sha256()
    for_trace = {**instance, "service": service, "service_sha256": digest(service)}
    target_contract = target_trace_contract(service)
    if "fidelity" in service:
        target_contract.update(target_math="hy4-serving-v1", arithmetic="ordered-fidelity" if service["fidelity"] else "native")
    if "dfly2_arithmetic" in service:
        target_contract["dfly2_arithmetic"] = service["dfly2_arithmetic"]
    if service.get("ordered_prefill"):
        target_contract.update(ordered_prefill=True, ordered_prefill_pack=ORDERED_PREFILL)
    with trace_path.open("rb") as f:
        for line in f:
            trace_hash.update(line)
            record = json.loads(line)
            rid = record.get("response_id")
            if rid not in samples:
                continue
            require(rid not in joined, "duplicate response ID in round trace")
            joined.add(rid)
            for case, row in samples[rid]:
                try:
                    require(len(samples[rid]) == 1 and row["prompt_verified"] and row["output_ids"] is not None,
                            "ambiguous response ID or missing verified prompt/output IDs")
                    require(record.get("verification_policy") == policy and record.get("seed") == case["body"]["seed"]
                            and record.get("checkpoint_revision") == REVISION, "trace seed, revision or verifier differs")
                    record_singleton_selections(record, service, row)
                    for field, state in row.get("singleton_selector_states", {}).items():
                        require(state != "missing", f"request trace is missing selected {field}")
                    _, trace = decode_trace(record, {**row, "input_tokens": case["input_tokens"]}, for_trace)
                    require(trace is not None, "missing request round accounting")
                    require(trace_has_contract(record, target_contract), "missing request target arithmetic or direct pack state")
                    for field in ("ordered_prefill", "strict_q1", "reuse_kv_prefill", "tiled_prefill"):
                        if field in record or service.get(field):
                            require(record.get(field) is service.get(field, False),
                                    f"request trace {field} differs from the frozen launch")
                    for mode, pack in (("ordered_prefill", "ordered_prefill_pack"),
                                       ("strict_q1", "direct_q1_pack"), ("reuse_kv_prefill", "reuse_kv_prefill_pack")):
                        if not service.get(mode):
                            require(record.get(pack) is None, f"request trace reports {pack} with {mode} disabled")
                    dispatches = checked_ordered_expert_dispatches(record, {**row, "input_tokens": case["input_tokens"]}, service)
                    if dispatches is not None:
                        row[ORDERED_EXPERT_DISPATCHES] = dispatches
                    if needs_ordered_expert_forwards(service):
                        row["prefill_forwards"] = record["prefill_forwards"]
                    for step in record["rounds"]:
                        if step.get("group_timing") is not None:
                            join_group(groups, rid, step)
                    row.update(trace_joined=True, trace=trace)
                    row["residency"] = checked_residency(record.get("residency"), case["input_tokens"], service["slots"])
                except (TypeError, KeyError, ValueError) as exc:
                    row["errors"].append(str(exc))
    finish_groups(groups)
    for rid in samples.keys() - joined:
        for _, row in samples[rid]:
            row["errors"].append("no matching request in the native trace")
    spans = [r["residency"] for r in lanes if r.get("residency")]
    issues = []
    try:
        overlap = residency_overlap(spans, requested)
    except ValueError as exc:
        issues.append(str(exc))
        overlap = {**residency_overlap([], requested), "measured_intervals": len(spans), "slots": sorted({r["slot"] for r in spans})}
    client_common = (max(0, min(r["end_ns"] for r in lanes) - max(r["start_ns"] for r in lanes))
                     if len(samples) == requested and all("end_ns" in r for r in lanes) else None)
    cold_flags = [r["cold_qualified"] for r in lanes]
    cold_cache = {"zero_cache_lanes": cold_flags.count(True), "reused_cache_lanes": cold_flags.count(False),
                  "unmeasured_cache_lanes": cold_flags.count(None),
                  "all_lanes_cold": False if False in cold_flags else None if None in cold_flags else True}
    passed = (not issues and cold_cache["all_lanes_cold"] is True and
              client_common is not None and client_common > 0 and overlap["all_full_prompts_overlap"] is True and
              all(not r["errors"] and r["exact_answer"] is True and r["submitted"] and r["trace_joined"] for r in lanes))
    return {"schema": "hy4-phase2-check-v1", "case": plan["case"], "profile": plan["profile"], "k": plan["k"],
            "full_context_exercised": plan["profile"] == "1M" and passed,
            "requested_prompt_tokens_by_lane": [c["input_tokens"] for c in plan["requests"]],
            "needle_token_indices": [c["needle_token_index"] for c in plan["requests"]],
            "verification_policy": policy, **instance, "service_sha256": digest(service), "process_sha256": file_digest(process_path),
            **({INDEX_SCORE_FIELD: service[INDEX_SCORE_FIELD]} if service.get(INDEX_SCORE_FIELD) else {}),
            **{field: service.get(field) for field in SINGLETON_SELECTIONS
               if field in service or any(field in lane.get("singleton_selector_states", {}) for lane in lanes)},
            "plan_sha256": file_digest(plan_path), "barrier_sha256": file_digest(barrier_path), "trace_sha256": trace_hash.hexdigest(),
            "barrier_parties": requested, "barrier_released_monotonic_ns": released, "submitted": sum(r["submitted"] for r in lanes),
            "common_client_in_flight_ns": client_common, "cold_cache": cold_cache,
            "completed_streams": sum(r["completed_stream"] for r in lanes), "exact_answers": sum(r["exact_answer"] is True for r in lanes),
            "trace_joins": sum(r["trace_joined"] for r in lanes), "decode_groups": groups, "residency": overlap, "lanes": lanes, "errors": issues,
            "smoke_passed": passed, "scheduled_waves": 1,
            "completed_waves": int(all(r["submitted"] and r["completed_stream"] for r in lanes)),
            "ceiling_95_qualified": False}


def wire_body(model, prompt, params):
    return {**params, "model": model, "messages": [{"role": "user", "content": prompt}]}


def wire_bytes(body):
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()


def phase2_process(args):
    url = service_url(args.base_url)
    parts = parse.urlsplit(url)
    require(parts.scheme == "http" and parts.hostname == "127.0.0.1", "Phase 2 needs the native loopback HTTP listener")
    require(not (args.process and args.service), "select a prior PID capture or a frozen service")
    prior = read_json(args.process) if args.process else None
    frozen = prior["frozen"] if prior else (read_json(args.service) if args.service else process_info(args.pid, url)[0])
    require(frozen["base_url"] == url and frozen["name"] == "sm80-serve hy4" and frozen["provider"] == "sm80-native"
            and frozen["model"] == SERVED_ID, "wrong frozen Hy4 listener, provider or model")
    observed, identity = attest(frozen, args.pid, min(args.timeout, 10), require_http_instance=True)
    proc = Path("/proc") / str(args.pid)
    argv = (proc / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    options = serving_launch_options(argv)
    require(digest(argv[1:]) == identity["launch_argv_sha256"], "executing PID argv differs from attestation")
    if prior:
        require(prior["instance"] == identity and prior["argv"] == argv, "running process differs from prior epoch or argv")
    trace = None
    if "--round-trace" in options:
        name = Path(options["--round-trace"])
        trace = (proc / "root" / name.relative_to("/") if name.is_absolute() else proc / "cwd" / name).resolve(strict=True)
    if args.trace:
        require(trace and args.trace.samefile(trace), "--trace differs from the native PID's round log")
    return {"frozen": observed, "instance": identity, "argv": argv}, trace


class Phase2Transport:
    """Close every in-flight client socket on the wave deadline or operator interruption."""
    def __init__(self, url, timeout):
        self.port = parse.urlsplit(url).port
        self.deadline = time.monotonic() + timeout
        self.sockets = set()
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.reason = None

    def cancel(self, reason):
        with self.lock:
            if self.reason is None:
                self.reason = reason
            self.stopped.set()
            sockets = tuple(self.sockets)
        for sock in sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # An already-finished response can close while cancellation is delivered.

    @contextmanager
    def post(self, path, data, client_id, accept, *, before_send=lambda: None):
        remaining = self.deadline - time.monotonic()
        require(remaining > 0 and not self.stopped.is_set(), self.reason or "wave deadline expired")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=remaining)
        sock = None
        try:
            conn.connect()
            sock = conn.sock
            with self.lock:
                require(not self.stopped.is_set(), self.reason)
                self.sockets.add(sock)
            before_send()
            conn.request("POST", path, data, {"Content-Type": "application/json", "Accept": accept, "X-Request-Id": client_id})
            with conn.getresponse() as reply:
                require(reply.status == 200, f"{path} returned HTTP {reply.status}")
                require(reply.headers.get_content_type() == accept, f"{path} returned the wrong content type")
                yield reply
        finally:
            with self.lock:
                self.sockets.discard(sock)
            conn.close()


def capture_sse_lines(reply, raw, *, received=lambda: None):
    pending = bytearray()
    while chunk := reply.read1(65536):
        received()
        raw.write(chunk)  # Preserve all received bytes, including an unterminated last frame.
        pending.extend(chunk)
        start = 0
        while (end := pending.find(b"\n", start)) >= 0:
            yield bytes(pending[start:end+1])
            start = end+1
        del pending[:start]
    if pending:
        yield bytes(pending)


def collect_phase2_rounds(source, offset, destination, responses, wait):
    found = set()
    deadline = time.monotonic() + wait
    info = {"source": str(source) if source else None, "start_byte": offset, "end_byte": offset,
            "source_segment_sha256": None, "matching_records": 0, "incomplete_tail_bytes": 0}
    with destination.open("xb") as dst:
        if source is None:
            return info
        h = hashlib.sha256()
        with source.open("rb") as src:
            src.seek(offset)
            while True:
                at = src.tell()
                line = src.readline()
                if line.endswith(b"\n"):
                    h.update(line)
                    info["end_byte"] = src.tell()
                    record = json.loads(line)
                    if record.get("response_id") in responses:
                        dst.write(line)
                        found.add(record["response_id"])
                        info["matching_records"] += 1
                    continue
                info["incomplete_tail_bytes"] = len(line)
                if found == responses or time.monotonic() >= deadline:
                    break
                src.seek(at)
                time.sleep(min(.05, max(0, deadline-time.monotonic())))
        info["source_segment_sha256"] = h.hexdigest()
    return info


def phase2_execute(args):
    require(args.pid and args.base_url and args.streams_dir and re.fullmatch("[a-f0-9]{64}", args.plan_sha256 or ""),
            "--phase2-execute needs --plan-sha256, --pid, --base-url and a new --streams-dir")
    data = args.phase2_execute.read_bytes()
    require(sha(data) == args.plan_sha256, "frozen Phase 2 plan SHA-256 differs")
    plan = json.loads(data)
    process, source = phase2_process(args)
    svc, instance, _, n = phase2_identity(plan, process, args.expect_verification)
    require(args.k is None or args.k == plan["k"], "requested k differs from the frozen plan")
    require(args.profile is None or args.profile == plan["profile"], "requested profile differs from the frozen plan")
    destination = args.streams_dir
    destination.mkdir(parents=True, exist_ok=False)
    materialized, captured_process = destination / "plan.json", destination / "process.json"
    materialized.write_bytes(data)
    write_json(captured_process, process)
    transport = Phase2Transport(svc["base_url"], args.timeout)
    barrier_data = {"parties": n, "instance_id": instance["instance_id"], "plan_sha256": args.plan_sha256,
                    "started_at_utc": utc(), "released_monotonic_ns": None, "submissions": []}
    rows = [{"lane": c["lane"], "expected": c["expected_answer"], "request": c["body"], "state": "planned",
             "request_sha256": c["request_sha256"], "client_id": uuid.uuid4().hex} for c in plan["requests"]]
    packets = [wire_bytes(r["request"]) for r in rows]
    barrier_path = destination / "barrier.json"

    def save_lane(r):
        write_json(destination / f"lane-{r['lane']:02d}.json", r)

    def release():
        barrier_data.update(released_monotonic_ns=time.monotonic_ns(), released_at_utc=utc())
        write_json(barrier_path, barrier_data)

    gate = threading.Barrier(n, action=release)
    def cancel(reason):
        transport.cancel(reason)
        gate.abort()

    failures = (ValueError, TypeError, KeyError, OSError, http.client.HTTPException, threading.BrokenBarrierError)
    def tokenize_lane(r):
        try:
            i = r["lane"]
            with transport.post("/tokenize", packets[i], r["client_id"], "application/json") as reply:
                ids = token_ids(json.load(reply)["tokens"])
            r.update(prompt_ids=ids, prompt_ids_sha256=ids_digest(ids))
            require(len(ids) == plan["requests"][i]["input_tokens"] and r["prompt_ids_sha256"] == plan["requests"][i]["prompt_ids_sha256"],
                    "native /tokenize IDs differ from frozen lane")
            r["state"] = "tokenized"
        except failures as exc:
            r.update(state="tokenization_failed", error=str(exc) or type(exc).__name__)
            cancel("a lane failed native prompt verification")
        finally:
            save_lane(r)

    def complete_lane(r):
        try:
            i = r["lane"]
            gate.wait(timeout=max(.001, transport.deadline - time.monotonic()))
            with (destination / f"lane-{i:02d}.sse").open("xb", buffering=0) as raw:
                r.update(client_start_monotonic_ns=time.monotonic_ns(), started_at_utc=utc(), state="submitted")
                with transport.post("/v1/chat/completions", packets[i], r["client_id"], "text/event-stream") as reply:
                    response = stream(capture_sse_lines(reply, raw), svc["model"])
            r.update(response=response, state="completed", exact_answer=answer_ok("exact", r["expected"], response["content"]))
        except failures as exc:
            r.update(state="incomplete", error=transport.reason or str(exc) or type(exc).__name__)
        finally:
            if "client_start_monotonic_ns" in r:
                r.update(client_end_monotonic_ns=time.monotonic_ns(), completed_at_utc=utc())
            save_lane(r)

    offset = source.stat().st_size if source else 0
    for row in rows:
        save_lane(row)
    write_json(barrier_path, barrier_data)
    errors = []
    timer = threading.Timer(args.timeout, cancel, ("wave deadline expired",))
    timer.daemon = True
    timer.start()
    pool = ThreadPoolExecutor(max_workers=n)
    old_term = None
    if threading.current_thread() is threading.main_thread():
        def interrupt(signum, frame):
            raise KeyboardInterrupt
        old_term = signal.signal(signal.SIGTERM, interrupt)
    try:
        list(pool.map(tokenize_lane, rows))
        if not transport.stopped.is_set():
            require(phase2_process(args)[0] == process, "Hy4 process changed during tokenization")
            list(pool.map(complete_lane, rows))
    except KeyboardInterrupt:
        cancel("client interrupted")
    except failures as exc:
        errors.append(str(exc))
        cancel("phase 2 wave aborted")
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        timer.cancel()
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)
    if transport.reason:
        errors.append(transport.reason)
    try:
        require(phase2_process(args)[0] == process, "Hy4 process changed during the wave")
    except failures as exc:
        errors.append(f"final process attestation: {exc}")
    barrier_data.update(completed_at_utc=utc(), client_abort_reason=transport.reason, server_work_cancellation_confirmed=None,
                        errors=errors, submissions=[{"lane": r["lane"], "start_ns": r.get("client_start_monotonic_ns"),
                                                    "end_ns": r.get("client_end_monotonic_ns"),
                                                    "response_id": r.get("response", {}).get("response_id")} for r in rows])
    write_json(barrier_path, barrier_data)
    trace = destination / "rounds.jsonl"
    ids = {r["response"]["response_id"] for r in rows if r.get("response")}
    try:
        origin = collect_phase2_rounds(source, offset, trace, ids, 0 if transport.stopped.is_set() else args.trace_wait)
        write_json(destination / "trace-source.json", origin)
    except (OSError, ValueError) as exc:
        barrier_data["errors"].append(f"native trace capture: {exc}")
        write_json(barrier_path, barrier_data)
        trace.touch(exist_ok=True)
    result = phase2_check(materialized, destination, captured_process, trace, args.expect_verification)
    write_json(destination / "summary.json", result)
    return int(not result["smoke_passed"])


def prepare_request(frozen, prompt, params, lane):
    encoded = wire_bytes(wire_body(frozen["model"], prompt.text, params))
    client_id = uuid.uuid4().hex
    req = request.Request(frozen["base_url"] + "/chat/completions", data=encoded,
                          headers={"Content-Type": "application/json", "Accept": "text/event-stream",
                                   "X-Request-Id": client_id})
    sample = {"client_id": client_id, "lane": lane, "parameters": params, "model": frozen["model"],
              "request_sha256": sha(encoded), "prompt_sha256": sha(prompt.text.encode()),
              "prompt_ids_sha256": ids_digest(prompt.ids), "input_tokens": len(prompt.ids),
              "verify_reserve_tokens": verify_reserve(frozen["k"], params["max_tokens"]),
              "needle_token_index": prompt.needle_token, "expected_cached_tokens": prompt.expected_cached,
              "max_shared_tokens": (prefix_length(prompt.ids, prompt.prime.ids) if prompt.prime else 0),
              "answer_kind": prompt.answer_kind, "expected_answer": prompt.expected, "errors": []}
    sample["reference_key"] = reference_key(sample)
    return req, sample


def send(prepared, timeout, first_content=lambda: None):
    req, sample = prepared
    sample["started_at_utc"] = utc()
    start = time.perf_counter()
    try:
        with opener().open(req, timeout=timeout) as reply:
            require(reply.headers.get_content_type() == "text/event-stream", "expected text/event-stream")
            result = stream(reply, sample["model"], first_content)
        end = time.perf_counter()
        sample.update(result)
        first = sample.pop("first_content_at")
        sample["first_content_seconds"] = first - start
        sample["output_ids_sha256"] = ids_digest(result["output_ids"]) if result["output_ids"] is not None else None
        sample["output_ids_sha16"] = sample["output_ids_sha256"][:16] if sample["output_ids_sha256"] else None
        sample["output_ids_source"] = "stream" if result["output_ids"] is not None else None
        sample["output_text_sha256"] = sha(result["content"].encode())
        if result["prompt_tokens"] != sample["input_tokens"]:
            sample["errors"].append("server prompt usage disagrees with pinned tokenizer")
        if not completion_length_ok(result, sample["parameters"]["max_tokens"]):
            sample["errors"].append("unexpected completion length")
        if not answer_ok(sample["answer_kind"], sample["expected_answer"], result["content"]):
            sample["errors"].append("answer failed the workload check")
        cached, expected = result["cached_tokens"], sample["expected_cached_tokens"]
        if cached is None:
            sample["errors"].append("missing cached_tokens")
        elif expected is not None and cached != expected:
            sample["errors"].append(f"expected {expected} cached tokens, observed {cached}")
        elif expected is None and not 0 < cached <= sample["max_shared_tokens"]:
            sample["errors"].append(f"sub-block warm prompt requires a proven prefix hit, observed {cached} cached tokens")
        sample["uncached_prompt_tokens"] = None if cached is None else result["prompt_tokens"] - cached
        # SSE may coalesce many tokens into the first text event. This is bench_suite's
        # client-side convention, never a device decode rate or an exact token TTFT.
        sample["stream_decode_estimate_tok_s"] = (
            (result["completion_tokens"]-1)/(end-first) if result["completion_tokens"] > 1 and end > first else None)
        sample["prompt_to_first_content_tok_s"] = (
            sample["uncached_prompt_tokens"] / (first-start)
            if cached is not None and first > start else None)
    except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException) as exc:
        end = time.perf_counter()
        sample["errors"].append(str(exc))
    sample.update(completed_at_utc=utc(), elapsed_seconds=end-start, start_clock=start, end_clock=end)
    if "completion_tokens" in sample and end > start:
        sample["end_to_end_tok_s"] = sample["completion_tokens"] / (end-start)
    return sample


def wave(frozen, codec, cell, rep, seed, timeout, context):
    calls, primes = [], []
    for lane in range(cell.lanes):
        prompt = prepare(codec, cell, context, rep, lane, seed, frozen["k"])
        require(len(prompt.ids) + cell.max_tokens + verify_reserve(frozen["k"], cell.max_tokens) <= frozen["max_context"],
                "prompt plus generation and verify headroom exceeds service capacity")
        params = generation(cell, seed + rep*16 + lane)
        if prompt.prime is not None:
            primes.append(prepare_request(frozen, prompt.prime, params, lane))
        calls.append(prepare_request(frozen, prompt, params, lane))
    prime_results = [send(p, timeout) for p in primes]
    errors = ["cache prime failed"] if any(p["errors"] for p in prime_results) else []
    samples = []
    if not errors:
        with ThreadPoolExecutor(cell.lanes) as pool:
            if cell.kind == "transition":
                ready = threading.Event()

                def leader():
                    try:
                        return send(calls[0], timeout, ready.set)
                    finally:
                        ready.set()

                first = pool.submit(leader)
                ready.wait()
                futures = [first] + [pool.submit(send, c, timeout) for c in calls[1:]]
            else:
                gate = threading.Barrier(cell.lanes)

                def together(c):
                    gate.wait()
                    return send(c, timeout)

                futures = [pool.submit(together, c) for c in calls]
            samples = [f.result() for f in futures]
    wall = aggregate = None
    if samples:
        begin = min(s["start_clock"] for s in samples)
        wall = max(s["end_clock"] for s in samples) - begin
        if cell.lanes > 1 and max(s["start_clock"] for s in samples) >= min(s["end_clock"] for s in samples):
            errors.append("requested client streams did not overlap")
        if cell.kind == "transition":
            head = samples[0]
            first_at = head.get("first_content_seconds")
            if first_at is None or any(s["start_clock"] < head["start_clock"] + first_at for s in samples[1:]):
                errors.append("followers started outside the live c1 to c4 transition")
        if not errors and not any(s["errors"] for s in samples) and wall > 0:
            aggregate = sum(s["completion_tokens"] for s in samples) / wall
        for s in samples:
            s["start_offset_seconds"] = s.pop("start_clock") - begin
            s["end_offset_seconds"] = s.pop("end_clock") - begin
    for s in prime_results:
        s.pop("start_clock")
        s.pop("end_clock")
    return {"repetition": rep, "primes": prime_results, "samples": samples, "wall_seconds": wall,
            "aggregate_end_to_end_tok_s": aggregate, "errors": errors}


def timed(value):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0, "expected a positive finite measurement")
    return value


def expert_sets(layers, rows):
    if layers is None:
        return None
    require(isinstance(layers, list) and len(layers) == 41, "expected expert IDs for layers 1..41")
    result = []
    for layer in layers:
        require(isinstance(layer, list) and all(type(e) is int and 0 <= e < 512 for e in layer),
                "invalid per-layer distinct expert IDs")
        distinct = set(layer)
        require(len(layer) == len(distinct) and 16 <= len(distinct) <= min(rows * 16, 512),
                "invalid per-layer distinct expert IDs")
        result.append(distinct)
    return result


def target_forwards(r, policy, rows, emitted, whole):
    widths = r.get("target_forward_rows")
    actual = r.get("verification_policy")
    if actual == "plain-q1":
        require(policy is not None and not r["proposed_ids"] and r.get("accepted") in (0, None)
                and emitted == rows == 1, "plain-q1 requires one target token and no proposals")
    else:
        require(actual in (None, policy), "round verification policy differs from request")
        if actual is not None:
            require(r["proposed_ids"], "speculative target verification requires recorded proposals")
    if widths is not None:
        require(actual is not None, "target forward widths lack their round verification policy")
        require(isinstance(widths, list) and widths and all(type(w) is int and w > 0 for w in widths)
                and sum(widths) == rows, "target forward widths differ from measured verify rows")
        if actual == "serial-q1":
            require(widths == [1] * emitted, "serial-q1 must execute one Q1 forward per emitted token")
        else:
            require(widths == [rows] and (actual in ("batch", "independent-q1") or rows == 1),
                    "wrong single-forward verify shape")
    if r.get("target_forward_count") is not None:
        n = r["target_forward_count"]
        require(type(n) is int and 1 <= n <= rows and (widths is None or n == len(widths)),
                "target forward count differs from measured widths")
    captured = r.get("target_forward_expert_ids_by_layer")
    if captured is None:
        return widths, None, whole
    require(widths is not None and isinstance(captured, list) and len(captured) == len(widths),
            "expert IDs do not match the target forwards")
    forwards = [expert_sets(layers, w) for layers, w in zip(captured, widths)]
    if whole is not None:
        require(all(used <= union for f in forwards if f is not None for used, union in zip(f, whole)),
                "forward expert IDs disagree with round union")
    if all(f is not None for f in forwards):
        combined = [set.union(*sets) for sets in zip(*forwards)]
        require(whole is None or combined == whole, "forward expert IDs disagree with round union")
        whole = combined
    return widths, [list(map(len, f)) if f is not None else None for f in forwards], whole


def checked_index_score_dispatches(row, service, sample=None):
    """Bind the actual score launches to each committed prefill ticket and rank."""
    selected = service.get(INDEX_SCORE_FIELD)
    require(row.get(INDEX_SCORE_FIELD) == selected, "trace index score release differs from frozen launch")
    forwards = row.get("prefill_forwards", [])
    require(isinstance(forwards, list) and all(isinstance(step, dict) for step in forwards),
            "invalid prefill forwards")
    recorded = [step for step in forwards if "index_scores_by_rank" in step]
    if not recorded and selected is None:
        return None  # Historical archives did not record the scorer.
    require(len(recorded) == len(forwards) and "prefill_forwards" in row, "missing prefill score counters")
    split = service.get("pp_split", 22)
    dsa0 = sum(layer < split for layer in INDEX_SCORE_LAYERS)
    totals = [{"w8": 0, "candidate": 0} for _ in range(2)]
    sample = sample or {}
    prompt_end = sample.get("input_tokens")
    previous_ticket, previous_end = 0, sample.get("cached_tokens")
    for step in recorded:
        past, rows, ticket = step["past"], step["rows"], step["ticket"]
        require(type(past) is int and past >= 0 and type(rows) is int and rows > 0
                and past + rows <= (prompt_end or 1048576) and type(ticket) is int and ticket > previous_ticket
                and (previous_end is None or past == previous_end), "invalid prefill score ticket geometry")
        previous_ticket, previous_end = ticket, past + rows
        groups = previous_end // 4
        score = service.get("ordered_prefill") is True and rows > 1 and previous_end > 2048
        candidate = bool(selected and score and past % 64 == 0
                         and (rows == 64 and selected["p64_group_range"][0] <= groups <= selected["p64_group_range"][1]
                              or [rows, groups] in selected["tail_rows_groups"]))
        counts = step["index_scores_by_rank"]
        require(isinstance(counts, list) and len(counts) == 2, "invalid index score rank counters")
        for rank, layers in enumerate((dsa0, len(INDEX_SCORE_LAYERS) - dsa0)):
            chosen = candidate and layers * 16 == selected["pooled_page_strides_by_rank"][rank]
            expected = {"w8": layers if score and not chosen else 0, "candidate": layers if chosen else 0}
            observed = counts[rank]
            require(isinstance(observed, dict) and all(type(value) is int for value in observed.values())
                    and observed == expected, f"unexpected prefill scorer at {past}+{rows} on rank {rank}")
            for key in expected:
                totals[rank][key] += observed[key]
    require(prompt_end is None or previous_end == prompt_end,
            "prefill score tickets do not cover the prompt suffix")
    return totals


def checked_pack32_dispatches(row, service):
    selected = service.get(PACK32_FIELD) is not None
    rounds = row.get("rounds") or []
    if not selected and PACK32_DISPATCHES not in row and not any(PACK32_FORWARDS in r for r in rounds):
        return None  # Older executables omit disabled selectors.
    if selected:
        require(isinstance(row.get("rounds"), list)
                and row.get("verification_policy") in ("plain-q1", "serial-q1"),
                "Pack32 requires actual plain or serial target forwards")
    split = service.get("pp_split", 22)
    per_forward = [3 * (split - 1), 3 * (42 - split)] if selected else [0, 0]
    totals = [0, 0]
    for r in rounds:
        counts = r.get(PACK32_FORWARDS)
        if not selected and counts is None:
            continue
        widths = r.get("target_forward_rows")
        require(isinstance(widths, list) and (not selected or all(type(w) is int and w == 1 for w in widths)),
                "invalid Pack32 target widths")
        require(digest(counts) == digest([per_forward] * len(widths)),
                "Pack32 launches differ from the actual per-rank target forwards")
        totals = [total + len(widths) * launches for total, launches in zip(totals, per_forward)]
    require(digest(row.get(PACK32_DISPATCHES, [0, 0] if not selected else None)) == digest(totals),
            "Pack32 request launch totals differ from the target forwards")
    return totals


def packed_consume_stripes(past, rows, heads):
    for first in range(0, rows, 32):
        count = min(rows - first, 32)
        end = past + first + count
        cap = min(end, count * 2048 if heads == 32 else 511 + count)
        stride = min(end, 2048 if heads == 32 else 512)
        stripe = min(heads, 65536 // cap)
        for start in range(0, heads, stripe):
            yield first, count, cap, stride, start, min(stripe, heads - start)


def packed_consumer_counts(past, rows, split, selection=PACKED_CONSUMER):
    heads = next((g["heads"] for g in selection["geometry"] if (g["past"], g["rows"]) == (past, rows)), [])
    dsa = sum(1 for _ in packed_consume_stripes(past, rows, 32)) if 32 in heads else 0
    swa = sum(1 for _ in packed_consume_stripes(past, rows, 64)) if 64 in heads else 0
    left = sum(layer < split for layer in INDEX_SCORE_LAYERS)
    return [swa * (layers - indexed) + dsa * indexed
            for layers, indexed in ((split, left), (42 - split, len(INDEX_SCORE_LAYERS) - left))]


def checked_packed_consumer_dispatches(row, service, sample):
    selected = service.get(PACKED_CONSUMER_FIELD)
    require(digest(row.get(PACKED_CONSUMER_FIELD)) == digest(selected),
            "trace packed consumer selection differs from frozen launch")
    forwards = row.get("prefill_forwards", [])
    require(isinstance(forwards, list) and all(isinstance(step, dict) for step in forwards),
            "invalid packed consumer tickets")
    present = any(PACKED_CONSUMER_CALLS in step for step in forwards)
    if selected is None and not present:
        return None
    split = service.get("pp_split", 22)
    previous, end, total = 0, sample.get("cached_tokens"), [0, 0]
    if selected is not None:
        require("prefill_forwards" in row and type(end) is int and end >= 0
                and (sample.get("input_tokens") is None or end <= sample["input_tokens"]),
                "missing packed consumer prompt suffix evidence")
    for step in forwards:
        past, rows, ticket = (step.get(key) for key in ("past", "rows", "ticket"))
        require(type(past) is int and past >= 0 and (end is None or past == end)
                and type(rows) is int and 0 < rows <= (64 if selected else 1048576)
                and type(ticket) is int and ticket > previous, "invalid packed consumer ticket geometry")
        previous, end = ticket, past + rows
        expected = packed_consumer_counts(past, rows, split, selected) if selected else [0, 0]
        require(digest(step.get(PACKED_CONSUMER_CALLS)) == digest(expected),
                f"wrong packed consumer launch counts at {past}+{rows}")
        total = [a + b for a, b in zip(total, expected)]
    require(sample.get("input_tokens") is None or end == sample["input_tokens"],
            "packed consumer tickets do not cover the prompt suffix")
    if selected is not None and "prefill_step_rows" in row:
        require(row["prefill_step_rows"] == [step["rows"] for step in forwards],
                "packed consumer tickets differ from request step widths")
    return total


def checked_dfly_kv_launches(row, service, sample):
    selected = service.get(DFLY_KV_FIELD)
    require(digest(row.get(DFLY_KV_FIELD)) == digest(selected),
            "trace DFly2 KV projection differs from frozen launch")
    if selected is None:
        require(DFLY_KV_LAUNCHES not in row, "unexpected DFly2 KV launches without selection")
        return None
    prompt = sample.get("input_tokens", sample.get("prompt_tokens"))
    sampling = row.get("sampling")
    first = row.get("prefill_proposal_count")
    require(type(prompt) is int and prompt > 0 and sample.get("cached_tokens") == 0
            and isinstance(sampling, dict) and type(first) is int and first in (0, 5)
            and isinstance(row.get("rounds"), list), "missing DFly2 KV proposal geometry or sampling")
    temperature, top_k, top_p, seed = (sampling.get(key) for key in
                                       ("temperature", "top_k_resolved", "top_p", "seed"))
    presence, frequency = sampling.get("presence_penalty"), sampling.get("frequency_penalty")
    require(all(type(value) in (int, float) for value in
                (temperature, top_p, presence, frequency, sampling.get("repetition_penalty")))
            and type(top_k) is int and type(seed) is int, "invalid DFly2 KV sampler evidence")
    qualified = (sampling["repetition_penalty"] == 1 and presence == frequency == 0
                 and (math.copysign(1, presence) > 0 or math.copysign(1, frequency) > 0)
                 and ((temperature, top_k, top_p) == (0, VOCAB, 1)
                      or (temperature, top_k, top_p, seed) in (
                          (0.800000011920929, 20, 0.949999988079071, 6),
                          (0.8999999761581421, VOCAB, 1, 713))))
    positions = [prompt] if first else []
    for step in row["rounds"]:
        prompt += len(step["emitted_ids"])
        count = step.get("next_proposal_count")
        require(type(count) is int and count in (0, 5), "missing DFly2 KV continuation geometry")
        if count:
            positions.append(prompt)
    widths = [min(position, 2048) + 6 for position in positions]
    expected = [[width, 5 if qualified and width in DFLY_KV["qualified_rows"] else 0] for width in widths]
    require(digest(row.get(DFLY_KV_LAUNCHES)) == digest(expected),
            "DFly2 KV dispatches differ from the qualified proposal geometry")
    return expected


def decode_trace(row, s, run, *, allow_incomplete_packed=False):
    """Only the linear DFly2 verify path. Group-wide and process-wide counters cannot populate these fields."""
    require(row.get("schema") == "hy4-rounds-v1" and row.get("instance_id") == run["instance_id"]
            and row.get("response_id") == s["response_id"] and row.get("prompt_ids_sha256") == s["prompt_ids_sha256"]
            and type(row.get("k")) is int and row["k"] == run["service"]["k"], "trace provenance or k mismatch")
    ids = token_ids(row["output_ids"])
    require(len(ids) == s["completion_tokens"] and (s["output_ids"] is None or s["output_ids"] == ids),
            "trace completion IDs disagree with stream usage or IDs")
    policy = row.get("verification_policy")
    if policy is not None:
        check_verification_policy(row["k"], policy)
        require(run["service"].get("verification_policy", policy) == policy,
                "trace verification policy differs from frozen launch")
    service = run["service"]
    require(row.get(ORDERED_EXPERT_FIELD) == service.get(ORDERED_EXPERT_FIELD),
            "trace ordered_expert_prefill differs from frozen launch")
    observed_split = row.get("pp_split", 22)
    require(type(observed_split) is int and observed_split == service.get("pp_split", 22),
            "trace pipeline split differs from frozen launch")
    if policy == "independent-q1":
        require(service.get("verification_policy") == policy, "independent-q1 needs a matching frozen verifier")
    reported_contract = target_trace_contract(service)
    for key in ("rope_phase_cache", *TRACE_SELECTIONS):
        reported_contract.setdefault(key, None)
    packed_selected = service.get(PACKED_CONSUMER_FIELD) is not None
    tickets = row.get("prefill_forwards")
    has_packed_counters = isinstance(tickets, list) and any(
        isinstance(step, dict) and PACKED_CONSUMER_CALLS in step for step in tickets)
    packed_coverage = allow_incomplete_packed and (
        packed_selected or PACKED_CONSUMER_FIELD in row or has_packed_counters)
    for key, value in reported_contract.items():
        if packed_coverage and key == PACKED_CONSUMER_FIELD:
            continue
        if key == GRAPH_ACTIVE and key in row:
            require(type(row[key]) is bool, "trace correction graph activation must be boolean")
        elif key in row:
            require(digest(row[key]) == digest(value), f"trace {key} differs from frozen target mode")
    require(GRAPH_FIELD in service or row.get(GRAPH_ACTIVE, False) is False,
            "unexpected active correction graph in an eager trace")
    if (service.get("q1_expand_kv") or {}).get("component_receipt_sha256"):
        require("q1_expand_kv" in row, "trace is missing the measured Q1 expansion selection")
    source_bound = (re.fullmatch(r"[^/]+/[1-9][0-9]*/[0-9]+", str(run.get("process_epoch", "")))
                    and re.fullmatch("[0-9a-f]{64}", str(run.get("launch_argv_sha256", "")))
                    and service.get("provider") == "sm80-native"
                    and service.get("name") == "sm80-serve hy4"
                    and service.get("binary_sha256") == LEGACY_BATCH_BUILD["elf_sha256"]
                    and run.get("service_sha256") == digest(service))
    if source_bound:
        require(policy is None, "legacy batch executable predates the trace verification policy")
        require(service.get("verification_policy") in (None, "batch" if row["k"] else "plain-q1"),
                "legacy batch executable disagrees with frozen verification policy")
    score_dispatches = checked_index_score_dispatches(row, service, s)
    pack32_dispatches = checked_pack32_dispatches(row, service)
    dfly_kv_launches = checked_dfly_kv_launches(row, service, s)
    coverage = {}
    try:
        packed_consumer_dispatches = checked_packed_consumer_dispatches(row, service, s)
    except ValueError as exc:
        if not packed_coverage:
            raise
        packed_consumer_dispatches = None
        coverage[PACKED_CONSUMER_COVERAGE] = {"state": "insufficient", "reason": str(exc)}
    else:
        if packed_coverage and packed_consumer_dispatches is not None:
            state = "baseline"
            if packed_selected:
                state = "selected" if any(packed_consumer_dispatches) else "fallback"
            coverage[PACKED_CONSUMER_COVERAGE] = {"state": state, "launches_by_rank": packed_consumer_dispatches}
    if row.get("rounds") is None:
        return ids, None
    prefix = token_ids(row["prefill_output_ids"])
    require(len(prefix) <= 1 and row.get("expert_scope") == "request", "unsupported prefill or expert accounting")
    emitted, rounds = prefix.copy(), []
    prefill_proposals = row.get("prefill_proposal_count")
    if prefill_proposals is not None:
        require(type(prefill_proposals) is int and prefill_proposals in (0, row["k"]), "invalid prefill proposal count")
    for index, r in enumerate(row["rounds"]):
        proposed, committed = token_ids(r["proposed_ids"]), token_ids(r["emitted_ids"])
        accepted = r.get("accepted")
        require(type(r["index"]) is int and r["index"] == index and len(proposed) <= row["k"]
                and 0 < len(committed) <= len(proposed)+1, "invalid draft round accounting")
        prepared = r.get("next_proposal_count")
        if prepared is not None:
            require(type(prepared) is int and prepared in (0, row["k"]), "invalid next proposal count")
        if accepted is not None:
            require(count(accepted, "accepted proposals") <= len(proposed)
                    and accepted <= len(committed) <= accepted+1 and committed[:accepted] == proposed[:accepted],
                    "invalid accepted draft prefix")
            if len(committed) == accepted:
                require(index == len(row["rounds"])-1, "nonterminal round has no target token")
        rows = count(r["verify_rows"], "verify_rows")
        require(1 <= rows <= len(proposed)+1 and len(committed) <= rows,
                "wrong verify width for the linear DFly2 trace")
        # Each of the 41 MoE layers records the actual expert IDs used by this request
        # across all target-verify rows. L0 is dense. DFly2's dense layers are excluded.
        widths, forward_counts, whole = target_forwards(r, policy, rows, len(committed),
                                                       expert_sets(r.get("expert_ids_by_layer"), rows))
        unions = list(map(len, whole)) if whole is not None else None
        group = r.get("group_timing")
        if group is not None:
            members = group["response_ids"]
            require(isinstance(group["group_id"], str) and group["group_id"] and isinstance(members, list)
                    and all(isinstance(v, str) and v for v in members) and len(members) == len(set(members))
                    and len(members) > 1 and row["response_id"] in members, "invalid grouped round identity")
            timed(group["elapsed_ms"])
            require(group.get("expert_batch", "unspecified") in ("separate", "fused", "unspecified"),
                    "unknown expert batch scope")
            if policy in INDEXED_POLICIES:
                require(len(members) == 2 and group.get("expert_batch") == "separate",
                        f"{policy} pair must identify two separate expert dispatches")
        rounds.append({"index": index, "proposed": len(proposed), "accepted": accepted,
                       "verification_policy": r.get("verification_policy"), "target_forward_rows": widths,
                       "target_forward_count": r.get("target_forward_count"),
                       "source_bound_verification_policy": ("batch" if proposed else "plain-q1") if source_bound else None,
                       "target_forward_expert_counts_by_layer": forward_counts,
                       **({PACK32_FORWARDS: r[PACK32_FORWARDS]} if PACK32_FORWARDS in r else {}),
                       "next_proposal_count": prepared,
                       "emitted": len(committed), "elapsed_ms": timed(r["elapsed_ms"]) if r.get("elapsed_ms") is not None else None,
                       "group_id": group["group_id"] if group is not None else None,
                       "verify_rows": rows, "distinct_experts_L1_L41": unions,
                       "E_eff": statistics.mean(unions) if unions is not None else None})
        emitted.extend(committed)
    require(emitted == ids, "rounds do not account for the complete emitted ID sequence")
    return ids, {"rounds": rounds, "verification_policy": policy, "prefill_output_tokens": len(prefix), **coverage,
                 **({DFLY_KV_LAUNCHES: dfly_kv_launches} if dfly_kv_launches is not None else {}),
                 **({"index_scores_by_rank": score_dispatches} if score_dispatches is not None else {}),
                 **({PACK32_DISPATCHES: pack32_dispatches} if pack32_dispatches is not None else {}),
                 **({PACKED_CONSUMER_CALLS: packed_consumer_dispatches} if packed_consumer_dispatches is not None else {}),
                 "source_bound_verification_build": LEGACY_BATCH_BUILD if source_bound else None,
                 "prefill_proposal_count": prefill_proposals,
                 "round_count": len(rounds), "mean_accepted_proposals": mean_field(rounds, "accepted"),
                 "mean_emitted_per_round": mean_field(rounds, "emitted"),
                 "mean_round_ms": mean_field(rounds, "elapsed_ms"),
                 "mean_E_eff": mean_field(rounds, "E_eff")}


def mean_field(rows, name):
    values = [row[name] for row in rows]
    return statistics.mean(values) if values and all(v is not None for v in values) else None


def sample_iter(run, primes=False):
    for cell in run["cells"]:
        for w in cell["waves"]:
            yield from w["samples"]
            if primes:
                yield from w["primes"]


def reference_key(s):
    return digest([s["prompt_ids_sha256"], s["parameters"]["max_tokens"],
                   s["parameters"]["chat_template_kwargs"]])


def join_group(groups, rid, r):
    """A paired wall time does not establish a shared MoE weight read."""
    info = r["group_timing"]
    gid, members, elapsed = info["group_id"], sorted(info["response_ids"]), info["elapsed_ms"]
    expert_batch = info.get("expert_batch", "unspecified")
    if gid not in groups:
        groups[gid] = {"response_ids": members, "elapsed_ms": elapsed, "seen": set(),
                       "expert_batch": expert_batch, "policies": {},
                       "unions": [set() for _ in range(41)] if expert_batch == "fused" else None}
    group = groups[gid]
    require(group["response_ids"] == members and group["elapsed_ms"] == elapsed and rid not in group["seen"],
            "inconsistent or duplicate grouped verify step")
    require(group["expert_batch"] == expert_batch, "inconsistent expert batch scope")
    group["policies"][rid] = r.get("verification_policy")
    policies = set(group["policies"].values())
    require("independent-q1" not in policies or policies == {"independent-q1"},
            "independent-q1 cannot share its native verify group with a fallback lane")
    group["seen"].add(rid)
    layers = r.get("expert_ids_by_layer")
    if layers is None:
        group["unions"] = None
    elif group["unions"] is not None:
        for union, experts in zip(group["unions"], layers, strict=True):
            union.update(experts)
    # Discard the temporary sets as soon as all peers have arrived.
    if group["seen"] == set(members) and group["unions"] is not None:
        group["distinct_experts_L1_L41"] = [len(u) for u in group["unions"]]
        group["unions"] = None


def finish_groups(groups):
    for group in groups.values():
        group["complete"] = group.pop("seen") == set(group["response_ids"])
        group.pop("unions")
        counts = group.get("distinct_experts_L1_L41")
        group["E_eff"] = statistics.mean(counts) if counts is not None else None


def needs_ordered_expert_forwards(service):
    return (service.get(ORDERED_EXPERT_FIELD) or {}).get("abi") == ORDERED_EXPERT_W22["abi"]


def checked_ordered_expert_dispatches(row, sample, service):
    selected = service.get(ORDERED_EXPERT_FIELD)
    if ORDERED_EXPERT_DISPATCHES not in row:
        require(selected is None, "trace selected ordered experts without dispatch evidence")
        return None
    dispatches = row[ORDERED_EXPERT_DISPATCHES]
    require(isinstance(dispatches, list) and (selected is not None or not dispatches),
            "invalid ordered expert dispatch evidence")
    split = service.get("pp_split", 22)
    rank_launches = (3 * (split - 1), 3 * (42 - split))
    last, attributed = 0, 0
    for entry in dispatches:
        require(isinstance(entry, dict) and set(entry) == {"rows", "launches_by_rank"},
                "invalid ordered expert dispatch row")
        width, counts = entry["rows"], entry["launches_by_rank"]
        require(type(width) is int and width > last and width in selected["qualified_rows"]
                and isinstance(counts, list) and len(counts) == 2
                and all(type(n) is int and n > 0 and n % unit == 0 for n, unit in zip(counts, rank_launches))
                and counts[0] // rank_launches[0] == counts[1] // rank_launches[1],
                "wrong ordered expert dispatch width or rank count")
        last = width
        attributed += width * (counts[0] // rank_launches[0])
    if attributed:
        available = sample["input_tokens"] - (sample.get("cached_tokens") or 0)
        require(attributed <= available, "ordered expert dispatches exceed uncached prompt rows")
    if needs_ordered_expert_forwards(service):
        forwards = row.get("prefill_forwards")
        require(isinstance(forwards, list), "missing ordered expert dispatch ticket evidence")
        past = sample.get("cached_tokens")
        require(past is None or type(past) is int and 0 <= past <= sample["input_tokens"],
                "invalid ordered expert dispatch cached prefix")
        expected = {}
        for forward in forwards:
            require(isinstance(forward, dict), "invalid ordered expert dispatch ticket")
            start, width = forward.get("past"), forward.get("rows")
            require(type(start) is int and start >= 0 and (past is None or start == past)
                    and type(width) is int and 0 < width <= service["ordered_expert_prefill_chunk"]
                    and start + width <= sample["input_tokens"], "invalid ordered expert dispatch ticket span")
            past = start + width
            counts = list(rank_launches) if width in selected["qualified_rows"] else [0, 0]
            observed = forward.get("launches_by_rank")
            require(observed == counts and all(type(n) is int for n in observed),
                    "wrong ordered expert dispatch ticket rank count")
            if counts[0]:
                expected[width] = [a + b for a, b in zip(expected.get(width, [0, 0]), counts)]
        if "prefill_step_rows" in row:
            require(digest(row["prefill_step_rows"]) == digest([forward["rows"] for forward in forwards]),
                    "ordered expert dispatch tickets differ from request step widths")
        require(past == sample["input_tokens"], "ordered expert dispatch tickets do not cover the prompt suffix")
        require(dispatches == [{"rows": w, "launches_by_rank": c} for w, c in sorted(expected.items())],
                "ordered expert dispatches differ from ticket counts")
    return dispatches


def enrich(run, trace_path, reference_path):
    samples = list(sample_iter(run))
    if trace_path:
        by_id = {s["response_id"]: s for s in samples if "response_id" in s}
        old_parity = {}
        target_contract = target_trace_contract(run["service"])
        for s in samples:
            for field in ("trace", "residency", "traced_decode_tok_s", "mean_round_ms", "mean_E_eff", "mean_accepted_proposals",
                          "execution_sampling", "sampling_trace_sha256", "target_mode_trace_sha256",
                          "target_mode_complete", "singleton_selector_states", ORDERED_EXPERT_DISPATCHES,
                          "prefill_forwards"):
                s.pop(field, None)
            if s.get("output_ids_source") == "trace":
                if run.get("reference_sha256") and s.get("greedy_id_parity") is not None:
                    old_parity[s["response_id"]] = (s["output_ids_sha256"], s["greedy_id_parity"])
                s.update(output_ids=None, output_ids_sha256=None, output_ids_sha16=None,
                         output_ids_source=None, greedy_id_parity=None)
        seen, groups = set(), {}
        run.pop("trace_conditions", None)
        trace_hash = hashlib.sha256()
        with trace_path.open("rb") as f:
            for line in f:
                trace_hash.update(line)
                row = json.loads(line)
                rid = row["response_id"]
                if rid not in by_id:
                    continue  # Other runs and unmeasured cache primes can share the log.
                require(rid not in seen, "duplicate response ID in trace")
                s = by_id[rid]
                record_singleton_selections(row, run["service"], s)
                ids, summary = decode_trace(row, s, run, allow_incomplete_packed=True)
                dispatches = checked_ordered_expert_dispatches(row, s, run["service"])
                if dispatches is not None:
                    s[ORDERED_EXPERT_DISPATCHES] = dispatches
                if needs_ordered_expert_forwards(run["service"]):
                    s["prefill_forwards"] = row["prefill_forwards"]
                if isinstance(row.get("sampling"), dict):
                    s["execution_sampling"] = row["sampling"]
                for r in row.get("rounds") or ():
                    if r.get("group_timing") is not None:
                        join_group(groups, rid, r)
                s.update(output_ids=ids, output_ids_sha256=ids_digest(ids), trace=summary)
                s["output_ids_sha16"] = s["output_ids_sha256"][:16]
                if rid in old_parity and old_parity[rid][0] == s["output_ids_sha256"]:
                    s["greedy_id_parity"] = old_parity[rid][1]
                if s.get("output_ids_source") is None:
                    s["output_ids_source"] = "trace"
                if "residency" in row:
                    s["residency"] = checked_residency(row["residency"], s["input_tokens"], run["service"]["slots"])
                seen.add(rid)
                if "seed" in row:
                    require(type(row["seed"]) is int and row["seed"] == s["parameters"]["seed"], "trace seed mismatch")
                if "checkpoint_revision" in row:
                    require(row["checkpoint_revision"] == REVISION, "trace checkpoint mismatch")
                conditions = {k: row[k] for k in ("timing_scope", "routing_capture_in_timing", "target_math",
                                                   "arithmetic", "tiled_prefill", "ordered_prefill", "ordered_prefill_pack",
                                                   "reuse_kv_prefill", "reuse_kv_prefill_pack", "strict_q1", "direct_q1_pack",
                                                   "dfly2_arithmetic", "nvtx_enabled", "verification_policy",
                                                   "rope_phase_cache", "pp_split", GRAPH_ACTIVE, *TRACE_SELECTIONS) if k in row}
                if "strict_q1" in conditions or "direct_q1_pack" in conditions:
                    strict = run["service"].get("strict_q1", False)
                    require(("strict_q1" not in conditions or conditions["strict_q1"] is strict)
                            and ("direct_q1_pack" not in conditions or conditions["direct_q1_pack"] == (DIRECT_Q1 if strict else None)),
                            "trace direct-Q1 mode or pins differ from frozen launch")
                if not run["service"].get("reuse_kv_prefill"):
                    require(conditions.get("reuse_kv_prefill", False) is False and conditions.get("reuse_kv_prefill_pack") is None,
                            "trace reuse KV mode or pack differs from frozen launch")
                if "ordered_prefill" not in target_contract and (
                        run["service"].get("ordered_prefill") or "ordered_prefill" in conditions or "ordered_prefill_pack" in conditions):
                    enabled = run["service"].get("ordered_prefill", False)
                    require(conditions.get("ordered_prefill") is enabled, "trace ordered_prefill differs from frozen launch")
                    require(conditions.get("ordered_prefill_pack") == (ORDERED_PREFILL if enabled else None),
                            "trace ordered prefill pins differ from frozen launch")
                    if enabled:
                        require(conditions.get("arithmetic") == "ordered-fidelity" and conditions.get("tiled_prefill") is False,
                                "ordered prefill trace requires explicit ordered target arithmetic")
                if "nvtx_enabled" in conditions:
                    enabled = conditions["nvtx_enabled"]
                    require(type(enabled) is bool and ("nvtx" not in run["service"] or enabled is run["service"]["nvtx"]),
                            "trace nvtx_enabled differs from frozen launch")
                if "dfly2_arithmetic" in conditions:
                    draft_math = conditions["dfly2_arithmetic"]
                    check_dfly2_arithmetic(row["k"], draft_math)
                    if "dfly2_arithmetic" in run["service"]:
                        require(draft_math == run["service"]["dfly2_arithmetic"],
                                "trace dfly2_arithmetic differs from frozen launch")
                if "arithmetic" in conditions:
                    require(conditions["arithmetic"] in ("native", "ordered-fidelity"), "unknown trace arithmetic")
                    if "fidelity" in run["service"]:
                        expected = "ordered-fidelity" if run["service"]["fidelity"] else "native"
                        require(conditions["arithmetic"] == expected, "trace arithmetic differs from frozen launch")
                if "tiled_prefill" in conditions:
                    tiled = conditions["tiled_prefill"]
                    require(type(tiled) is bool and ("tiled_prefill" not in run["service"]
                            or tiled is run["service"]["tiled_prefill"]), "trace tiled_prefill differs from frozen launch")
                    require(not tiled or conditions.get("arithmetic") != "ordered-fidelity",
                            "ordered fidelity and tiled prefill are incompatible")
                common = run.setdefault("trace_conditions", conditions.copy())
                # Missing optional mode keys on one request leave its own attestation incomplete.
                # Conflicting values are rejected when each trace joins its frozen service.
                if target_contract:
                    s["target_mode_complete"] = trace_has_contract(conditions, target_contract)
                require({k: v for k, v in common.items() if k not in target_contract}
                        == {k: v for k, v in conditions.items() if k not in target_contract},
                        "trace instrumentation or target math changed during the run")
                common.update(conditions)
                if "routing_capture_in_timing" in conditions and "trace_experts" in run["service"]:
                    require(conditions["routing_capture_in_timing"] is run["service"]["trace_experts"],
                            "trace routing capture differs from frozen launch")
        finish_groups(groups)
        run["decode_groups"] = groups
        run["trace_sha256"] = trace_hash.hexdigest()
        run["trace_source"] = {"file": str(trace_path), "sha256": run["trace_sha256"], "join_key": "response_id"}
        for s in samples:
            if "execution_sampling" in s:
                s["sampling_trace_sha256"] = run["trace_sha256"]
            if s.get("target_mode_complete") is True:
                s["target_mode_trace_sha256"] = run["trace_sha256"]
    if reference_path:
        oracle = read_json(reference_path)
        require(oracle["schema"] == "hy4-greedy-reference-v1" and oracle["checkpoint"] == [MODEL, REVISION]
                and oracle["tokenizer"] == [TOKENIZER, TOKENIZER_REV] and oracle["target_head"] == "native-bf16"
                and isinstance(oracle["source"], str) and oracle["source"], "wrong greedy reference identity")
        for s in samples:
            if s["parameters"]["temperature"] != 0:
                continue
            known = oracle["cases"].get(reference_key(s))
            s["greedy_id_parity"] = (token_ids(known) == s.get("output_ids")
                                     if known is not None and s.get("output_ids") is not None else None)
        run["reference_sha256"] = sha(reference_path.read_bytes())


METADATA_UNITS = {"cold_start_seconds": "s", "warm_start_seconds": "s", "idle_vram_bytes": "bytes/rank",
                  "post_long_peak_vram_bytes": "bytes/rank", "stream_detok_ms": "ms"}


def workload_digest(run, name):
    samples = [[s.get("response_id"), s["request_sha256"], s.get("output_ids_sha256"), s.get("cached_tokens")]
               for c in run["cells"] if c["spec"]["name"] == name for w in c["waves"] for s in w["samples"]]
    return digest([run["run_id"], run["service_sha256"], name, run.get("trace_sha256"), samples])


def forward_evidence(run, cell, document, policy):
    """Match observed lane/ticket widths and both ranks to the workload's counter report."""
    field = INDEXED_POLICIES[policy] + "_coverage"
    if not any(r.get("verification_policy") == policy for wave in cell["waves"] for s in wave["samples"]
               for r in (s.get("trace") or {}).get("rounds", [])):
        return None
    if not isinstance(document, dict) or any(document.get(key) != run.get(key)
                                             for key in ("run_id", "service_sha256", "trace_sha256")):
        return False
    if policy == "independent-q1":
        modes = document.get("service_modes") or {}
        strict = run["service"].get("strict_q1")
        if (document.get("schema") != "hy4-ceilings-v1" or modes.get("verification_policy") != policy
                or modes.get("strict_q1") is not strict or modes.get("fidelity") is not True or modes.get("tiled_prefill") is not False
                or "direct_q1_pack" not in modes or modes["direct_q1_pack"] != (DIRECT_Q1 if strict else None)):
            return False
        if run["service"].get("reuse_kv_prefill") and (modes.get("reuse_kv_prefill") is not True
                or modes.get("reuse_kv_prefill_pack") != REUSE_KV_PREFILL or modes.get("ordered_prefill_pack") != ORDERED_PREFILL):
            return False
    source = document.get("physical_source")
    if not isinstance(source, dict) or source.get("clock_domain") != "common-monotonic-ns" or not source.get("collector"):
        return False
    raw = source.get("raw_sources")
    if not raw or not isinstance(raw, list) or not all(
            isinstance(ref, dict) and ref.get("file") and re.fullmatch("[a-f0-9]{64}", str(ref.get("sha256", "")))
            for ref in [source, *raw]):
        return False
    physical = document.get("physical_windows")
    windows = physical.get(cell["spec"]["name"]) if isinstance(physical, dict) else None
    if not isinstance(windows, list) or len(windows) != len(cell["waves"]):
        return False
    by_rep = {}
    for window in windows:
        rep = window.get("repetition") if isinstance(window, dict) else None
        if type(rep) is not int or rep in by_rep or window.get("missing") != []:
            return False
        by_rep[rep] = window
    counters = ("dram_read_bytes", "dram_write_bytes", "l2_read_bytes", "l2_write_bytes")
    for wave in cell["waves"]:
        window = by_rep.get(wave["repetition"])
        if window is None or not isinstance(window.get(field), list):
            return False
        if any(not r.get("target_forward_rows") for s in wave["samples"]
               for r in (s.get("trace") or {}).get("rounds", []) if r.get("verification_policy") == policy):
            return False
        expected = {(s["response_id"], r["index"], i, rank, width)
                    for s in wave["samples"] for r in (s.get("trace") or {}).get("rounds", [])
                    if r.get("verification_policy") == policy
                    for i, width in enumerate(r.get("target_forward_rows") or ()) for rank in (0, 1)}
        seen = set()
        for record in window[field]:
            if not isinstance(record, dict):
                return False
            captured = record.get("counter_bytes")
            events = record.get("linked_gpu_events")
            key = tuple(record.get(f) for f in ("response_id", "round_index", "target_forward_index", "rank", "target_forward_rows"))
            if (not isinstance(key[0], str) or any(type(v) is not int for v in key[1:]) or key not in expected or key in seen
                    or type(events) is not int or events < 1 or type(record.get("events_with_all_counters")) is not int
                    or record["events_with_all_counters"] != events
                    or not isinstance(captured, dict) or any(type(captured.get(k)) is not int or captured[k] < 0 for k in counters)):
                return False
            seen.add(key)
        if seen != expected:
            return False
    return True


def serial_forward_evidence(run, cell, document):
    return forward_evidence(run, cell, document, "serial-q1")


def physical_source_matches(report, directory):
    source = report["physical_source"]
    try:
        manifest = directory / source["report_relative_file"]
        if file_digest(manifest) != source["sha256"]:
            return False
        return all(file_digest(manifest.parent / r["file"]) == r["sha256"] for r in source["raw_sources"])
    except (KeyError, OSError, TypeError):
        return False


def read_metadata(run, path):
    meta = read_json(path)
    require(meta["schema"] == "hy4-measurements-v1" and meta["service_sha256"] == digest(run["service"])
            and meta["run_id"] == run["run_id"], "external measurements belong to another run/configuration")
    sources, physical_verified = {}, {}

    def observation(ref):
        artifact = path.parent / ref["file"]
        if artifact not in sources:
            raw = artifact.read_bytes()
            sources[artifact] = sha(raw), json.loads(raw)
        actual, value = sources[artifact]
        require(actual == ref["sha256"] and ref.get("method") and str(ref["pointer"]).startswith("/"),
                "external measurement source digest, method or JSON pointer missing")
        for key in ref["pointer"][1:].split("/"):
            key = key.replace("~1", "/").replace("~0", "~")
            value = value[int(key)] if isinstance(value, list) else value[key]
        return {**ref, "value": value}

    measurements = {}
    for name, ref in meta.get("measurements", {}).items():
        require(name in METADATA_UNITS and ref["unit"] == METADATA_UNITS[name], "unknown metadata field or unit")
        result = observation(ref)
        value = result["value"]
        if ref["unit"] == "bytes/rank":
            require(isinstance(value, list) and len(value) == 2 and all(type(n) is int and n > 0 for n in value),
                    "expected positive measured bytes for both GPU ranks")
        else:
            timed(value)
        measurements[name] = result
    run["measurements"] = measurements
    # These must be workload-specific rates or latency floors already derived by a hardware tool.
    # A scalar HBM bandwidth or an assumed expert count is not an application tok/s ceiling.
    ceilings = {}
    cells = {c["spec"]["name"]: c for c in run["cells"]}
    for name, entry in meta.get("ceilings", {}).items():
        require(name in {c["spec"]["name"] for c in run["cells"]} | {"cold_start_seconds", "warm_start_seconds"},
                "ceiling for unknown workload")
        require(entry["metric"] in ("aggregate_end_to_end_tok_s", "first_content_seconds",
                                    "prompt_to_first_content_tok_s", "traced_decode_tok_s",
                                    "cold_start_seconds", "warm_start_seconds"), "unsupported calibrated metric")
        require((name == entry["metric"]) if name in METADATA_UNITS else entry["metric"] not in METADATA_UNITS,
                "startup ceiling must match the startup observation")
        unit = "s" if entry["metric"].endswith("seconds") else "tok/s"
        data = {k: observation(entry[k]) for k in ("peak", "sustained_175w")}
        for regime, r in data.items():
            calibration = r["value"]
            require(isinstance(calibration, dict) and calibration.get("workload_sha256") == workload_digest(run, name)
                    and calibration.get("regime") == regime and calibration.get("metric") == entry["metric"]
                    and calibration.get("unit") == r["unit"] == unit and calibration.get("method"),
                    "calibration does not identify this observed workload, metric and regime")
            if regime == "sustained_175w":
                require(calibration.get("power_limit_w") == 175, "missing 175 W sustained calibration")
            if name in cells and entry["metric"] in ("aggregate_end_to_end_tok_s", "traced_decode_tok_s"):
                report_path = path.parent / r["file"]
                document = sources[report_path][1]
                for policy, prefix in INDEXED_POLICIES.items():
                    evidence = forward_evidence(run, cells[name], document, policy)
                    if policy == "independent-q1" and evidence:
                        if report_path not in physical_verified:
                            physical_verified[report_path] = physical_source_matches(document, report_path.parent)
                        evidence = physical_verified[report_path]
                    r[prefix + "_evidence"] = evidence
            r["value"] = timed(calibration["value"])
        peak, sustained = data["peak"]["value"], data["sustained_175w"]["value"]
        require(peak <= sustained if unit == "s" else peak >= sustained, "peak and sustained calibrations disagree")
        ceilings[name] = {**data, "metric": entry["metric"], "workload_sha256": workload_digest(run, name)}
    run["measured_ceilings"] = ceilings
    run["metadata_sha256"] = sha(path.read_bytes())


def six(values, expected):
    if len(values) != expected or expected < MIN_REPS or any(v is None for v in values):
        return None
    return summarize(values)


def measured_sampling(sample, run):
    """The HTTP request records intent. Only the joined execution policy records the support actually used."""
    policy = sample.get("execution_sampling")
    if not (isinstance(policy, dict) and run.get("trace_sha256") and sample.get("sampling_trace_sha256") == run["trace_sha256"]):
        return None, "request-linked effective target sampling policy"
    expected = sample["parameters"]
    k = policy.get("target_top_k_effective")
    if type(k) is not int or not 1 <= k <= VOCAB:
        return None, "valid effective target top_k"
    if type(expected.get("top_k")) is not int or expected["top_k"] != -1 or k != VOCAB:
        return False, "sampled target did not use the full 120832-token vocabulary for top_k=-1"
    if type(policy.get("top_k_resolved")) is not int:
        return None, "observed resolved top_k"
    if policy["top_k_resolved"] != VOCAB:
        return False, "effective target top_k disagrees with the resolved request"
    for field, default in (("temperature", None), ("top_p", None), ("repetition_penalty", 1.0),
                           ("presence_penalty", 0.0), ("frequency_penalty", 0.0)):
        value = policy.get(field)
        if type(value) not in (float, int) or not math.isfinite(value):
            return None, f"observed target {field}"
        requested = expected.get(field, default)
        if type(requested) not in (float, int) or not math.isfinite(requested):
            return None, f"requested target {field}"
        if not math.isclose(value, requested, rel_tol=1e-6, abs_tol=1e-8):
            return False, f"effective target {field} differs from the request"
    if type(policy.get("seed")) is not int:
        return None, "observed target seed"
    if policy["seed"] != expected["seed"]:
        return False, "effective target seed differs from the request"
    return True, None


def summarize_run(run):
    require(run.get("schema") == SCHEMA, "unsupported benchmark receipt")
    reps = run["repetitions"]
    errors = list(run["errors"])
    if not run.get("profile_matches"):
        errors.append("actual launch differs from the selected qualification profile")
    if [c["spec"] for c in run["cells"]] != run["planned_cells"]:
        errors.append("planned cells missing or reordered")
    all_requests = list(sample_iter(run, primes=True))
    for field in ("client_id", "response_id"):
        seen = [s[field] for s in all_requests if s.get(field)]
        if len(seen) != len(set(seen)):
            errors.append(f"duplicate {field}")
    summary = {}
    for cell in run["cells"]:
        spec, waves = cell["spec"], cell["waves"]
        issues, missing = set(), set()
        service = run["service"]
        packed_selected = service.get(PACKED_CONSUMER_FIELD) is not None
        packed = packed_selected or any(PACKED_CONSUMER_COVERAGE in (s.get("trace") or {})
                                        for w in waves for s in w["samples"])
        packed_states = dict.fromkeys(("selected", "fallback", "insufficient") if packed_selected
                                     else ("baseline", "insufficient"), 0)
        target_contract = target_trace_contract(service)
        sampled = spec["sampling"] != "greedy"
        sampling_states, target_ks, draft_ks = [], set(), set()
        policies, source_policies, forward_histogram = set(), set(), Counter()
        cell_group_ids = set()
        users = {i: [] for i in range(spec["lanes"])}
        if [w["repetition"] for w in waves] != list(range(reps)) or reps < MIN_REPS:
            issues.add("incomplete independent repetitions")
        for w in waves:
            issues.update(w["errors"])
            if [s["lane"] for s in w["samples"]] != list(users):
                issues.add("incomplete client wave")
            if spec["kind"] == "capacity" and spec["lanes"] > 1:
                residents = [s.get("residency") for s in w["samples"]]
                if len(residents) != spec["lanes"] or not all(residents):
                    missing.add("overlapping full-prompt residency on distinct server slots")
                else:
                    try:
                        overlap = residency_overlap(residents, spec["lanes"])
                        if overlap["all_full_prompts_overlap"] is None:
                            missing.add("common native full-prompt residency clock")
                        elif not overlap["all_full_prompts_overlap"]:
                            issues.add("full prompts were not simultaneously resident")
                    except ValueError as exc:
                        issues.add(str(exc))
            for s in w["samples"]:
                issues.update(s["errors"])
                users[s["lane"]].append(s)
                if ORDERED_EXPERT_DISPATCHES in s or s.get("trace") is not None:
                    try:
                        checked_ordered_expert_dispatches(s, s, service)
                    except ValueError as exc:
                        issues.add(str(exc))
                elif service.get(ORDERED_EXPERT_FIELD) is not None:
                    missing.add("request-linked ordered expert dispatch counts")
                if service.get(INDEX_SCORE_FIELD) is not None and "index_scores_by_rank" not in (s.get("trace") or {}):
                    missing.add("request-linked IndexPool scorer dispatch counts")
                if trace := s.get("trace"):
                    try:
                        checked_pack32_dispatches(trace, service)
                    except ValueError as exc:
                        issues.add(str(exc))
                elif service.get(PACK32_FIELD) is not None:
                    missing.add("request-linked Pack32 launch counts")
                if packed:
                    coverage = (s.get("trace") or {}).get(PACKED_CONSUMER_COVERAGE) or {
                        "state": "insufficient", "reason": "missing request-linked packed consumer evidence"}
                    s[PACKED_CONSUMER_COVERAGE] = coverage
                    packed_states[coverage["state"]] += 1
                if target_contract and (s.get("target_mode_complete") is not True or not run.get("trace_sha256")
                        or s.get("target_mode_trace_sha256") != run["trace_sha256"]):
                    missing.add("request-linked verification policy, target arithmetic and enabled pack pins")
                    for field, state in s.get("singleton_selector_states", {}).items():
                        if state == "missing":
                            missing.add(f"request trace is missing selected {field}")
                if sampled:
                    verified, reason = measured_sampling(s, run)
                    canonical = {"temperature": TEMPS[spec["sampling"]], "top_p":1.0, "repetition_penalty":1.0,
                                 "presence_penalty":0.0, "frequency_penalty":0.0}
                    if any(s["parameters"].get(key, val) != val for key,val in canonical.items()):
                        verified, reason = False, "wire parameters differ from the requested workload sampling policy"
                    sampling_states.append(verified)
                    if reason:
                        (missing if verified is None else issues).add(reason)
                    policy = s.get("execution_sampling") or {}
                    if run["service"]["k"] and policy:
                        q = policy.get("draft_top_k_effective")
                        trace = s.get("trace") or {}
                        skipped = trace.get("prefill_proposal_count") == 0 and all(
                            r.get("next_proposal_count") == 0 and r["proposed"] == 0 for r in trace.get("rounds", []))
                        if not skipped and (type(q) is not int or not 1 <= q <= VOCAB):
                            missing.add("observed DFly2 draft top_k")
                        elif skipped and q is not None:
                            issues.add("trace reports a DFly2 width for a skipped proposal")
                    elif policy.get("draft_top_k_effective") is not None:
                        issues.add("plain target trace unexpectedly reports DFly2 sampling")
                    for field, values in (("target_top_k_effective", target_ks), ("draft_top_k_effective", draft_ks)):
                        if type(policy.get(field)) is int:
                            values.add(policy[field])
                if s.get("output_ids") is None:
                    missing.add("actual generated token IDs")
                if spec["sampling"] == "greedy" and s.get("greedy_id_parity") is not True:
                    if s.get("greedy_id_parity") is False:
                        issues.add("greedy IDs differ from pinned reference")
                    else:
                        missing.add("pinned greedy ID reference")
                if spec["kind"] in ("decode", "deep", "transition", "concurrent"):
                    trace = s.get("trace")
                    if not trace or not trace["rounds"]:
                        missing.add("per-request decode rounds, acceptance and expert unions")
                    elif run["service"]["k"] == 5 and not any(r["proposed"] for r in trace["rounds"]):
                        issues.add("DFly2 proposed no tokens in a decode sample")
                    else:
                        rounds = trace["rounds"]
                        if trace["mean_round_ms"] is not None:
                            s["traced_decode_tok_s"] = 1000 * sum(r["emitted"] for r in rounds) / sum(r["elapsed_ms"] for r in rounds)
                        s["mean_round_ms"] = trace["mean_round_ms"]
                        s["mean_E_eff"] = trace["mean_E_eff"]
                        s["mean_accepted_proposals"] = trace["mean_accepted_proposals"]
                        missing.update(field for field in ("mean_E_eff", "mean_accepted_proposals")
                                       if s[field] is None)
                        for r in rounds:
                            policy = r.get("verification_policy")
                            widths = r.get("target_forward_rows")
                            if policy is not None:
                                policies.add(policy)
                            if r.get("source_bound_verification_policy"):
                                source_policies.add(r["source_bound_verification_policy"])
                            if widths:
                                forward_histogram.update(widths)
                            if ((run["service"].get("verification_policy") or trace.get("verification_policy"))
                                    and not (widths or r.get("source_bound_verification_policy"))):
                                missing.add("request-linked target forward widths and verification policy")
                            if policy == "serial-q1" and widths and len(widths) > 1:
                                captured = r.get("target_forward_expert_counts_by_layer")
                                if captured is None or any(f is None for f in captured):
                                    missing.add("per-forward routed expert unions for serial-q1")
                            if service.get("verification_policy") == "independent-q1":
                                if not policy or not widths or r.get("target_forward_count") != 1:
                                    missing.add("one measured target ticket per independent or fallback round")
                                if policy == "independent-q1" and not r.get("distinct_experts_L1_L41"):
                                    missing.add("routed expert unions for the independent target ticket")
                            gid = r.get("group_id")
                            if gid:
                                cell_group_ids.add(gid)
                                group = run.get("decode_groups", {}).get(gid, {})
                                if not group.get("complete") or not set(group["response_ids"]) <= {
                                        lane.get("response_id") for lane in w["samples"]}:
                                    missing.add("all members of the same measured verify group")
                                if group.get("expert_batch") == "fused" and group.get("E_eff") is None:
                                    missing.add("group expert unions")
                            if r["elapsed_ms"] is None and (spec["lanes"] == 1 or gid is None):
                                missing.add("individual or shared decode-round elapsed time")
        user_metrics = ("end_to_end_tok_s", "stream_decode_estimate_tok_s", "first_content_seconds",
                        "prompt_to_first_content_tok_s", "traced_decode_tok_s", "mean_round_ms",
                        "mean_E_eff", "mean_accepted_proposals")
        per_user = [{k: six([s.get(k) if not s["errors"] else None for s in samples], reps) for k in user_metrics}
                    for samples in users.values()]
        agg = six([w["aggregate_end_to_end_tok_s"] for w in waves], reps)
        if agg is None:
            issues.add("incomplete aggregate measurements")
        if packed and packed_states["selected" if packed_selected else "baseline"] != reps * spec["lanes"]:
            if packed_states["insufficient"]:
                missing.add("request-linked packed consumer launch counts")
            if packed_states.get("fallback"):
                missing.add("selected packed consumer dispatch in every measured request")
            agg = None
            per_user = [dict.fromkeys(user_metrics) for _ in users]
        summary[spec["name"]] = {"scheduled_waves": reps, "observed_waves": len(waves),
                                 **({PACKED_CONSUMER_COVERAGE: packed_states} if packed else {}),
                                 "workload_sha256": workload_digest(run, spec["name"]),
                                 "observed_verify_groups": len(cell_group_ids),
                                 "observed_verification_policies": sorted(policies),
                                 "source_bound_verification_policies": sorted(source_policies),
                                 "observed_target_forwards_by_row_count": dict(sorted(forward_histogram.items())),
                                 "completed_streams": sum("completion_tokens" in s for ss in users.values() for s in ss),
                                 "aggregate_end_to_end_tok_s": agg, "per_user": per_user,
                                 "model_card_sampling": {"required": sampled, "requested_top_k": -1 if sampled else None,
                                     "requested_temperature":TEMPS[spec["sampling"]],
                                     "model_card_default_temperature":0.9,
                                     "target_top_k_observed": sorted(target_ks), "draft_top_k_observed": sorted(draft_ks),
                                     "trace_sha256": run.get("trace_sha256") if sampled else None,
                                     "target_policy_qualified": all(x is True for x in sampling_states)
                                         if sampled and len(sampling_states) == reps*spec["lanes"] else None},
                                 "errors": sorted(issues), "missing": sorted(missing),
                                 "measurement_qualified": not issues and not missing}
    run["summary"] = summary
    run["measurement_qualified"] = bool(summary and not errors and len(summary) == len(run["planned_cells"])
                                        and all(c["measurement_qualified"] for c in summary.values()))
    run["run_errors"] = errors
    run["missing_external_measurements"] = sorted(METADATA_UNITS.keys() - run.get("measurements", {}).keys())
    run["startup_workload_sha256"] = {name: workload_digest(run, name)
                                     for name in ("cold_start_seconds", "warm_start_seconds")}
    run["ceiling_percent"] = {}
    run["missing_ceiling_evidence"] = {}
    for name, proof in run.get("measured_ceilings", {}).items():
        if proof.get("workload_sha256") != workload_digest(run, name):
            continue
        metric = proof["metric"]
        if name in METADATA_UNITS:
            observed = run.get("measurements", {}).get(name, {}).get("value")
        else:
            cell = summary[name]
            policies = [p for p in INDEXED_POLICIES if p in cell["observed_verification_policies"]
                        and not all(proof[t].get(INDEXED_POLICIES[p] + "_evidence") is True for t in ("peak", "sustained_175w"))]
            if metric in ("aggregate_end_to_end_tok_s", "traced_decode_tok_s") and policies:
                run["missing_ceiling_evidence"][name] = "per-forward physical counter coverage for both ranks of each " + ", ".join(
                    "serial Q1" if p == "serial-q1" else "independent Q1 ticket" for p in policies)
                continue
            val = cell.get(metric) if metric == "aggregate_end_to_end_tok_s" else (
                cell["per_user"][0][metric] if len(cell["per_user"]) == 1 else None)
            observed = val["median"] if val and cell["measurement_qualified"] else None
        if observed and not errors:
            pct = {t: 100*(proof[t]["value"]/observed if metric.endswith("seconds") else observed/proof[t]["value"])
                   for t in ("peak", "sustained_175w")}
            run["ceiling_percent"][name] = {"metric": metric, **pct}
    required_ceilings = {"cold_start_seconds": "cold_start_seconds", "warm_start_seconds": "warm_start_seconds"}
    for c in run["planned_cells"]:
        if c["kind"] in ("decode", "deep"):
            required_ceilings[c["name"]] = "traced_decode_tok_s"
        elif c["kind"] in ("concurrent", "transition"):
            required_ceilings[c["name"]] = "aggregate_end_to_end_tok_s"
        elif c["kind"] == "cold":
            required_ceilings[c["name"]] = "prompt_to_first_content_tok_s"
        elif c["kind"] == "warm":
            required_ceilings[c["name"]] = "first_content_seconds"
    measured = run["ceiling_percent"]
    run["missing_measured_ceilings"] = [name for name, metric in required_ceilings.items()
                                        if measured.get(name, {}).get("metric") != metric]
    run["ceiling_95_qualified"] = bool(run["measurement_qualified"] and not run["missing_external_measurements"]
        and not run["missing_measured_ceilings"]
        and run["planned_cells"] == [asdict(c) for c in matrix(run["profile"], run["service"]["k"])]
        and all(95 <= v["sustained_175w"] <= 100 and v["peak"] <= 100 for v in measured.values()))
    return run


def choose_cells(profile, selected, k=0):
    available = matrix(profile, k)
    if not selected:
        return available
    names = selected.split(",")
    cells = [c for c in available if c.name in names]
    require(len(names) == len(cells), "unknown or duplicate cell for this profile")
    return cells


def collect(args):
    require(args.service and args.tokenizer_dir and args.output and args.profile and args.k is not None and args.leg,
            "--execute needs --service, --tokenizer-dir, --output, --profile, --k and --leg")
    require(not args.output.exists(), "measurement output already exists")
    frozen = read_json(args.service)
    validate_service(frozen, args.k)
    if args.expect_verification and "verification_policy" in frozen:
        require(frozen["verification_policy"] == args.expect_verification, "expected verifier differs from frozen service")
    require(not args.base_url or service_url(args.base_url) == frozen["base_url"], "URL differs from frozen service")
    cells = choose_cells(args.profile, args.cells, args.k)
    context, slots, batch = PROFILES[args.profile]
    exact_profile = (frozen["max_context"], frozen["slots"], frozen["max_batch"]) == (context, slots, batch)
    require(exact_profile or args.cells, "full profile requires the matching context, slots and batch size")
    codec = Codec(args.tokenizer_dir)
    frozen, instance = attest(frozen, args.pid, args.timeout)
    if args.expect_verification:
        require(frozen.get("verification_policy") == args.expect_verification, "expected verifier lacks matching service attestation")
    run = {"schema": SCHEMA, "run_id": uuid.uuid4().hex, "service": frozen, **instance,
           "git": bench_chat.git_state(), "harness_sha256": sha(Path(__file__).read_bytes()), "leg": args.leg,
           "profile": args.profile, "profile_matches": exact_profile, "seed": args.seed, "repetitions": args.repetitions,
           "service_sha256": digest(frozen),
           "planned_cells": [asdict(c) for c in cells], "started_at_utc": utc(), "completed_at_utc": None,
           "cells": [], "errors": [], "measurement_qualified": False, "ceiling_95_qualified": False}
    started = time.perf_counter()
    write_json(args.output, run)
    try:
        for cell in cells:
            result = {"spec": asdict(cell), "waves": []}
            run["cells"].append(result)
            for rep in range(args.repetitions):
                w = wave(frozen, codec, cell, rep, args.seed, args.timeout, context)
                result["waves"].append(w)
                if w["errors"] or any(s["errors"] for s in w["samples"]):
                    break
            write_json(args.output, run)
            if any("wrong model in stream" in s["errors"] for w in result["waves"] for s in w["primes"] + w["samples"]):
                raise ValueError("stopped after stream identity changed")
        require(attest(frozen, args.pid, args.timeout) == (frozen, instance), "service instance changed during collection")
    except (ValueError, OSError, RuntimeError, KeyError, IndexError, http.client.HTTPException) as exc:
        run["errors"].append(str(exc))
    run["completed_at_utc"] = utc()
    run["elapsed_seconds"] = time.perf_counter() - started
    summarize_run(run)
    write_json(args.output, run)
    # Raw measurements can be collected before an offline trace or oracle is available.
    return int(bool(run["errors"] or any(c["errors"] for c in run["summary"].values())))


def compare(runs):
    require(len(runs) == 3 and [r["leg"] for r in runs] == list(LEGS), "expected control-before, candidate, control-after")
    for r in runs:
        summarize_run(r)
        require(r["completed_at_utc"] and r["measurement_qualified"], "a flanking leg has incomplete evidence")
    first, cand, last = runs
    require(len({r["run_id"] for r in runs}) == 3, "reused measurement leg")
    for a, b in zip(runs, runs[1:]):
        require(datetime.fromisoformat(a["completed_at_utc"]) <= datetime.fromisoformat(b["started_at_utc"]),
                "flanks are out of order or overlap")
    require(first["service"] == last["service"], "control service pins changed between flanks")
    require(first.get("trace_conditions", {}) == last.get("trace_conditions", {}),
            "control trace conditions changed between flanks")
    for name, cell in first["summary"].items():
        if cell["model_card_sampling"]["required"]:
            require(name in last["summary"] and cell["model_card_sampling"]["draft_top_k_observed"]
                    == last["summary"][name]["model_card_sampling"]["draft_top_k_observed"],
                    "control draft sampling support changed between flanks")
    for r in runs[1:]:
        require(all(r[f] == first[f] for f in ("planned_cells", "seed", "profile", "repetitions", "harness_sha256")),
                "workload, sampling, repetitions or harness changed between flanks")
        require(all(r["service"][f] == first["service"][f] for f in
                    ("k", "provider", "model", "hardware_id", "checkpoint", "tokenizer", "slots", "max_context", "max_batch")),
                "incomparable model, hardware, k or serving profile")
        require(r.get("reference_sha256") == first.get("reference_sha256"), "greedy oracle changed between flanks")
        require(all(r["service"].get(f) == first["service"].get(f) for f in ("round_trace", "trace_experts", "nvtx", "device_ordinals", "startup_trace")),
                "trace instrumentation changed between flanks")
        require(all(r.get("trace_conditions", {}).get(f) == first.get("trace_conditions", {}).get(f)
                    for f in ("timing_scope", "routing_capture_in_timing", "nvtx_enabled")), "round timing scope changed between flanks")

    def workload(r):
        return [(s["request_sha256"], s["prompt_ids_sha256"], s["lane"], s["cached_tokens"])
                for s in sample_iter(r, primes=True)]

    expected = workload(first)
    require(all(workload(r) == expected for r in runs[1:]), "request content, order, seeds or cache hits changed")
    clients = [s["client_id"] for r in runs for s in sample_iter(r, primes=True)]
    require(len(set(clients)) == len(clients), "requests reused between flanks")
    responses = [(r.get("process_epoch", r["instance_id"]), s["response_id"]) for r in runs for s in sample_iter(r, primes=True)]
    require(len(set(responses)) == len(responses), "server responses reused between flanks")
    def flanked(values):
        if any(v is None for v in values):
            return None
        a, b, c = values
        return {"control_before": a, "candidate": b, "control_after": c,
                "change_vs_before_pct": 100*(b/a-1) if a else None,
                "change_vs_after_pct": 100*(b/c-1) if c else None}

    deltas = {}
    for name in first["summary"]:
        summary = [r["summary"][name] for r in runs]
        users = [{metric: flanked([u[metric]["median"] if u[metric] else None for u in lanes])
                  for metric in lanes[0]} for lanes in zip(*(s["per_user"] for s in summary), strict=True)]
        deltas[name] = {"aggregate_end_to_end_tok_s": flanked([s["aggregate_end_to_end_tok_s"]["median"] for s in summary]),
                        "per_user": users}
    measurements = {}
    for field, unit in METADATA_UNITS.items():
        refs = [r.get("measurements", {}).get(field) for r in runs]
        if not all(refs) or len({p["method"] for p in refs}) != 1:
            continue
        values = [p["value"] for p in refs]
        measurements[field] = ([flanked(v) for v in zip(*values, strict=True)] if unit == "bytes/rank" else flanked(values))
    return {"schema": "hy4-flanks-v1", "run_ids": [r["run_id"] for r in runs], "profile": first["profile"],
            "k": first["service"]["k"], "comparable": True, "cells": deltas, "measurements": measurements,
            "ceiling_percent": {r["leg"]: r["ceiling_percent"] for r in runs},
            "leg_ceiling_95_qualified": {r["leg"]: r["ceiling_95_qualified"] for r in runs}}


FORMATS = """Hy4 service
  --freeze-pid reads a native process on this host, its bound socket, binary,
  checkpoint config/index, tokenizer bytes, argv and trusted package manifests.
  Use that frozen JSON with --service and the live --pid when collecting.
  Alternatively a dedicated benchmark service may expose that identical frozen
  object under data[0].hy4_benchmark and a stable data[0].instance_id at /v1/models.
  The normal native model listing needs --pid. k is a server setting.
  PID freezes record tiled_prefill, ordered_prefill and effective ordered target fidelity.
  --hy4-ordered-prefill pins the W8 release and uses both ordered prefill entries at M>1.
  Request traces can attest target arithmetic ("native" or "ordered-fidelity") and
  tiled_prefill independently. dfly2_arithmetic is null at k=0 and defaults to
  "ordered" at k=5. The draft option --dfly2-arithmetic tensor-core is independent
  of target fidelity. The frozen modes identify the launch configuration.
  DFly2 requires --dfly2-package, --dfly2-manifest-sha256, --dfly2-cubin and
  --dfly2-cubin-sha256. The freeze also hashes the adjacent kernel manifest.json.
  --dfly-k or --mtp must agree with the artifact set when supplied. The original
  hy4-replay diagnostic has a 128-token limit. A selected short cell can run there
  with its actual geometry recorded.

Workloads
  Each process runs one k (0 or 5) and profile. A = 262144 x 5 (max batch 3),
  B = 16384 x 16, 1M = 1048576 x 1. Domain seeds, lane prompts and generation
  parameters are deterministic across flanks. K-labelled intermediate depths use
  decimal token counts except 512K = 524288. The template is included in every count.
  Full depths reserve the requested completion cap and the four extra verify
  positions at k=5. Full cache cells have a 60-token output cap at k=5, 64 at k=0.
  Long warm prompts round down
  to a 64-token boundary, use a different suffix from the unmeasured cold prime
  and require exactly 64 uncached tokens. Short warm prompts require a reported
  positive hit within the actual common prefix. Each repetition is one client wave.
  c1-to-c4 adds three streams only after the leader's first text. Overlap is
  observed at the client. Server-slot residency needs the matching device trace.
  The first-content time includes HTTP/prefill/detokenization. The stream decode
  estimate uses (completion_tokens - 1)/(DONE - first content), which is approximate
  for coalesced SSE. The traced decode rate counts emitted decode IDs per trace time.
  Generated ID SHA-256 uses little-endian uint32 bytes. SHA16 is its first 16 hex digits.
  output_text_sha256 uses UTF-8. Prose checks cover length, opening, ending and required
  details. Pinned greedy parity compares the actual token sequences in all domains.

--trace FILE, one JSON object per request per line
  {"schema":"hy4-rounds-v1","instance_id":"...","response_id":"...",
   "prompt_ids_sha256":"...","k":5,"output_ids":[...],"prefill_output_ids":[...],
   "expert_scope":"request","rounds":[{"index":0,"verify_rows":6,
   "proposed_ids":[...],"accepted":3,"emitted_ids":[...],"elapsed_ms":...,
   "expert_ids_by_layer":[[...], ...]}]}
  Associate the server's actual streaming response ID and prompt-ID digest. The
  sampling object reports top_k_resolved, target_top_k_effective and
  draft_top_k_effective independently, plus effective temperature, top_p,
  penalties and seed. The HTTP body retains the requested -1. Sampled full-width
  rows require a measured target width of 120832. Earlier traces retain their
  throughput observations and omit this qualification.
  The 41 arrays contain the union of actually routed expert IDs in L1 through L41 over
  this request's verify rows. Keep the original trace as evidence. E_eff is the
  arithmetic mean of those 41 counts within a round. elapsed_ms is the actual
  duration of the complete decode round, including draft, verify and commit.
  The request and each round record verification_policy (plain-q1, batch,
  serial-q1 or independent-q1). target_forward_rows records one width per executed forward for
  that lane. Its sum is verify_rows. A serial-q1 rejection can use just one
  forward. Five matches plus the bonus use six distinct Q1 forwards. Optional
  target_forward_expert_ids_by_layer records the 41 layer sets per forward.
  Whole-round expert unions and shared timings retain their original scope.
  An independent-q1 lane submits one ordered target ticket for one to six rows.
  Operator shapes and weight passes require separate physical evidence. strict_q1
  identifies an independently enabled arithmetic mode and direct_q1_pack binds
  its manifest and cubin digests. A disabled strict mode carries an explicit null pack.
  reuse_kv_prefill enables an ordered KV-reuse path for true multirow prefill.
  ordered_prefill_pack and reuse_kv_prefill_pack identify both loaded images.
  The launch configuration and the request's actual kernel activity have separate evidence.
  Historical W8 receipts tied to its frozen process and release ELF can
  identify one forward per lane from the archived implementation and verify_rows.
  The separate source_bound_verification_policy field records that provenance.
  If elapsed_ms, accepted or expert_ids_by_layer is unavailable, omit it. Its
  metric remains null. An IDs-only trace can omit rounds and prefill_output_ids.
  The final round may be cut
  at the output limit. Accepted proposals, target/bonus IDs and prefill are distinct.
  For a measured pair/group, use round.group_timing with group_id, response_ids
  and elapsed_ms. Omit individual elapsed_ms unless actually measured. A group
  duration appears once under decode_groups. expert_batch="separate" describes
  independently dispatched requests. Only expert_batch="fused" on a genuinely
  shared MoE launch permits combining the members' expert sets.
  A multi-slot capacity check also needs a residency object per request with slot,
  prompt_tokens, start_ns, end_ns and clock="monotonic_ns_since_trace_open". It describes
  the interval the entire prefilled prompt was resident on its assigned slot.
  Unrecognized trace formats cannot qualify. No global counter or SSE chunk count is substituted.

--reference FILE
  {"schema":"hy4-greedy-reference-v1","checkpoint":["repo","revision"],
   "tokenizer":["repo","revision"],"target_head":"native-bf16","source":"oracle build or capture",
   "cases":{"<reference key>":[actual generated IDs including any EOS counted in usage]}}
  reference_key is recorded on every sample. --prepare CELL --profile PROFILE
  --rep INDEX --lane INDEX --tokenizer-dir DIR reproduces exact model input IDs offline.
  Supply independently generated greedy
  IDs from the pinned native-BF16 reference for the exact prompt IDs and output cap.

--metadata FILE
  {"schema":"hy4-measurements-v1","service_sha256":"...","run_id":"...",
   "measurements":{"cold_start_seconds":{"file":"startup.json","sha256":"...",
   "pointer":"/cold/seconds","unit":"s","method":"observed I/O state and readiness probe"}},
   "ceilings":{"decode-json-greedy":{"metric":"traced_decode_tok_s",
   "peak":{"file":"...","sha256":"...","pointer":"/...","unit":"tok/s","method":"..."},
   "sustained_175w":{"file":"...","sha256":"...","pointer":"/...","unit":"tok/s","method":"..."}}}}
  Metadata names and units: cold_start_seconds, warm_start_seconds (s), idle_vram_bytes,
  post_long_peak_vram_bytes (two-element arrays, bytes/rank), stream_detok_ms (ms).
  A ceiling pointer locates a calibration record containing value, unit, method,
  metric, regime (peak or sustained_175w), and workload_sha256 from the measured
  cell summary or startup_workload_sha256. A sustained record also needs
  power_limit_w = 175. Bind the calibration after joining the actual trace.
  For serial Q1 decode, both referenced reports must contain physical_windows
  for that cell with serial_forward_coverage for every observed forward and
  rank, matched CUDA launches and complete physical byte counters. The report
  also identifies the run, service, trace and original counter export digests. Partial
  coverage retains the measured request rates and omits the ceiling percentage.
  Point to actual tool output. Each ceiling must measure or derive the floor for
  this exact workload and observed routing, bytes/shape, device grouping, and power.
  Never supply raw GB/s as tok/s. The client cannot independently calibrate hardware.
  A per-leg receipt is never whole-campaign 95% qualification.
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--freeze-pid", type=bench_chat.positive_int)
    mode.add_argument("--analyze", type=Path, metavar="RAW_JSON")
    mode.add_argument("--compare", type=Path, nargs=3, metavar=("BEFORE", "CANDIDATE", "AFTER"))
    mode.add_argument("--formats", action="store_true")
    mode.add_argument("--prepare", metavar="CELL", help="emit one exact prompt for a CPU-side reference capture")
    mode.add_argument("--phase2-plan", choices=PHASE2_CASES, help="write one frozen Phase 2 request wave offline")
    mode.add_argument("--phase2-execute", type=Path, metavar="PLAN_JSON", help="submit one prepared wave to the attested native process")
    mode.add_argument("--phase2-check", type=Path, metavar="PLAN_JSON", help="check a captured Phase 2 wave offline")
    parser.add_argument("--plan-sha256", help="detached digest of the prepared Phase 2 requests")
    parser.add_argument("--trace-wait", type=bench_chat.positive_float, default=10,
                        help="seconds to wait for native round records after a Phase 2 wave")
    parser.add_argument("--streams-dir", type=Path, help="directory containing barrier.json and per-lane SSE/JSON receipts")
    parser.add_argument("--process", type=Path, help="native PID attestation capture/process.json")
    parser.add_argument("--base-url", help="explicit dedicated loopback /v1 URL for --freeze-pid")
    parser.add_argument("--service", type=Path, help="frozen Hy4 service JSON")
    parser.add_argument("--pid", type=bench_chat.positive_int)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--k", type=int, choices=(0, 5))
    parser.add_argument("--expect-verification", choices=(*VERIFICATION_POLICIES[0], *VERIFICATION_POLICIES[5]),
                        help="require this attested service verifier before prompts, or select it in the dry plan")
    parser.add_argument("--leg", choices=LEGS)
    parser.add_argument("--cells")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--rep", type=int, default=0, help="zero-based repetition for --prepare")
    parser.add_argument("--lane", type=int, default=0, help="zero-based user for --prepare")
    parser.add_argument("--repetitions", type=int, help="minimum six for measurements, one for a Phase 2 smoke")
    parser.add_argument("--timeout", type=bench_chat.positive_float, default=600)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.expect_verification:
            require(args.execute or not any((args.freeze_pid, args.analyze, args.compare, args.formats, args.prepare)),
                    "--expect-verification applies to collection and dry plans")
            if args.k is not None:
                check_verification_policy(args.k, args.expect_verification)
        require(0 <= args.seed <= 2**31, "expected a benchmark seed between 0 and 2**31")
        if args.phase2_check or args.phase2_plan or args.phase2_execute:
            require(args.repetitions in (None, 1), "a Phase 2 smoke is exactly one wave")
        else:
            args.repetitions = MIN_REPS if args.repetitions is None else args.repetitions
            require(args.repetitions >= MIN_REPS, "need at least six independent repetitions")
        if args.formats:
            print(FORMATS)
        elif args.phase2_execute:
            require(not any((args.cells, args.leg, args.reference, args.metadata, args.output, args.tokenizer_dir)),
                    "the Phase 2 plan selects the workload; --streams-dir holds its receipts")
            return phase2_execute(args)
        elif args.phase2_check:
            require(args.streams_dir and args.process and args.trace, "--phase2-check needs --streams-dir, --process and --trace")
            if args.output:
                inputs = [args.phase2_check, args.process, args.trace, args.streams_dir / "barrier.json",
                          *args.streams_dir.glob("lane-*.sse"), *args.streams_dir.glob("lane-*.json")]
                require(args.output.resolve() not in {p.resolve() for p in inputs}, "preserve the original Phase 2 receipts")
            result = phase2_check(args.phase2_check, args.streams_dir, args.process, args.trace, args.expect_verification)
            write_json(args.output, result)
            return int(not result["smoke_passed"])
        elif args.phase2_plan:
            require(args.tokenizer_dir and args.k is not None, "--phase2-plan needs --tokenizer-dir and --k")
            require(not any((args.pid, args.base_url, args.service, args.cells, args.profile, args.leg)),
                    "Phase 2 plans use the profile and wave named by --phase2-plan")
            plan = phase2_plan(args.phase2_plan, args.k, Codec(args.tokenizer_dir), args.seed)
            if args.expect_verification:
                plan["expected_verification_policy"] = args.expect_verification
            write_json(args.output, plan)
        elif args.prepare:
            require(args.profile and args.tokenizer_dir, "--prepare needs --profile and --tokenizer-dir")
            k = args.k or 0
            cell, = choose_cells(args.profile, args.prepare, k)
            require(0 <= args.lane < cell.lanes and 0 <= args.rep < args.repetitions, "lane or repetition out of range")
            prompt = prepare(Codec(args.tokenizer_dir), cell, PROFILES[args.profile][0], args.rep, args.lane, args.seed, k)
            params = generation(cell, args.seed + args.rep*16 + args.lane)
            ref_key = reference_key({"prompt_ids_sha256": ids_digest(prompt.ids), "parameters": params})
            output = {"checkpoint": [MODEL, REVISION], "tokenizer": [TOKENIZER, TOKENIZER_REV],
                      "cell": asdict(cell), "rep": args.rep, "lane": args.lane, "parameters": params,
                      "k": k, "verify_reserve_tokens": verify_reserve(k, cell.max_tokens),
                      "reference_key": ref_key, "prompt_ids_sha256": ids_digest(prompt.ids),
                      "input_tokens": len(prompt.ids), "prompt_ids": prompt.ids, "prompt": prompt.text,
                      "needle_token_index": prompt.needle_token, "expected_cached_tokens": prompt.expected_cached}
            if prompt.prime:
                output.update(prime=prompt.prime.text, prime_ids=prompt.prime.ids)
            write_json(args.output, output)
        elif args.freeze_pid:
            require(args.base_url, "--freeze-pid needs --base-url")
            frozen, _ = process_info(args.freeze_pid, service_url(args.base_url))
            validate_service(frozen, frozen["k"])
            write_json(args.output, frozen)
        elif args.analyze:
            run = read_json(args.analyze)
            require(run.get("schema") == SCHEMA and run.get("completed_at_utc"), "incomplete raw Hy4 receipt")
            validate_service(run["service"], run["service"]["k"])
            require(run["service_sha256"] == digest(run["service"]), "frozen service digest differs")
            require(not args.output or args.output.resolve() != args.analyze.resolve(), "preserve the original raw receipt")
            enrich(run, args.trace, args.reference)
            if args.metadata:
                read_metadata(run, args.metadata)
            write_json(args.output, summarize_run(run))
            return int(not run["measurement_qualified"])
        elif args.compare:
            write_json(args.output, compare([read_json(p) for p in args.compare]))
        elif args.execute:
            require(not any((args.trace, args.reference, args.metadata)), "use --analyze for offline evidence")
            return collect(args)
        else:
            require(not args.cells or args.profile, "select a profile with --cells")
            ks = [k for k, policies in VERIFICATION_POLICIES.items() if (args.k is None or args.k == k)
                  and (not args.expect_verification or args.expect_verification in policies)]
            plan = {p: [asdict(c) for c in choose_cells(p, args.cells, ks[0])]
                    for p in ([args.profile] if args.profile else PROFILES)}
            write_json(args.output, {"dry_run": True, "checkpoint": [MODEL, REVISION],
                                     "tokenizer": [TOKENIZER, TOKENIZER_REV], "profiles": PROFILES,
                                     "k": ks, "temperatures": TEMPS,
                                     "verification_policies_by_k": {k: [args.expect_verification] if args.expect_verification
                                                                    else list(VERIFICATION_POLICIES[k]) for k in ks},
                                     "headroom": "Full contexts reserve max_tokens plus 4 verify positions at k=5. Full cold/warm cells use 60 output tokens at k=5 and 64 at k=0.",
                                     "repetitions": args.repetitions, "seed": args.seed, "cells": plan})
    except (KeyError, IndexError, ValueError, TypeError, OSError, ImportError,
            http.client.HTTPException) as exc:
        print(f"Hy4 benchmark: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
