"""Qualify the host twin of the SM80 fidelity router against real eager cases or every layer of a pinned archive."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent


class HostRouter:
    def __init__(self, directory):
        path = Path(directory) / "router.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-shared", "-fPIC",
                        str(HERE / "router_host.cpp"), "-o", str(path)], check=True)
        self.lib = ctypes.CDLL(str(path))
        ptr = ctypes.c_void_p
        self.lib.hy4_router_cpu.argtypes = [ptr, ptr, ptr, ctypes.c_int, ptr, ptr, ptr]
        self.lib.hy4_router_cpu.restype = None
        self.lib.hy4_route_logits_cpu.argtypes = [ptr] * 5
        self.lib.hy4_route_logits_cpu.restype = None

    def project(self, x, gate, bias):
        if (x.dtype != np.uint16 or x.shape[1:] != (3072,) or gate.dtype != np.float32
                or gate.shape != (512, 3072) or bias.shape != (512,)):
            raise ValueError("unexpected Hy4 router source dimensions")
        rows = len(x)
        x = np.ascontiguousarray(x)
        gate = np.ascontiguousarray(gate.view(np.uint32) >> 16, dtype=np.uint16)
        bias = np.ascontiguousarray(bias, dtype=np.float32)
        logits = np.empty((rows, 512), dtype=np.float32)
        ids = np.empty((rows, 16), dtype=np.int32)
        weights = np.empty((rows, 16), dtype=np.float32)
        self.lib.hy4_router_cpu(x.ctypes.data, gate.ctypes.data, bias.ctypes.data, rows,
                                logits.ctypes.data, ids.ctypes.data, weights.ctypes.data)
        return logits, ids, weights

    def select(self, logits, bias):
        logits = np.ascontiguousarray(logits, dtype=np.float32)
        bias = np.ascontiguousarray(bias, dtype=np.float32)
        if logits.shape != (512,) or bias.shape != (512,):
            raise ValueError("expected 512 router logits and biases")
        order, ids = (np.empty(16, dtype=np.int32) for _ in range(2))
        weights = np.empty(16, dtype=np.float32)
        self.lib.hy4_route_logits_cpu(logits.ctypes.data, bias.ctypes.data, order.ctypes.data, ids.ctypes.data, weights.ctypes.data)
        return order, ids, weights



def old_weights(logits, bias):
    # CPU model of the old SM80 expf and rank-dependent shuffle normalizer. Device
    # receipts can give exact observed weights when distinguishing expf from ATen.
    score = np.float32(1.) / (np.float32(1.) + np.exp(-logits.astype(np.float64)).astype(np.float32))
    rank = np.argsort(-(score + bias), kind="stable", axis=-1)[:, :16]
    original = np.take_along_axis(score, rank, axis=1)
    denom = original.copy()
    for off in (8, 4, 2, 1):
        denom += denom[:, np.arange(16) ^ off]
    weights = (original / (denom + np.float32(1e-20))) * np.float32(3.998)
    order = np.argsort(rank, axis=-1)
    return np.take_along_axis(rank, order, axis=1).astype(np.int32), np.take_along_axis(weights, order, axis=1)


def check(case, checkpoint, router, control=False, receipt=(), eager_order=None):
    from checkpoint_case import residual_outputs, residual_streams, values
    from tools._cuda_test_common import f32_to_bf16_rn_np as bf16

    rows, layer = len(case["tokens"]), case["layer"]
    prefix = f"model.layers.{layer}.mlp."
    gate = checkpoint.tensor(prefix + "gate.weight")
    bias = checkpoint.tensor(prefix + "gate.e_score_correction_bias")
    x = np.asarray(case["input"], dtype=np.uint16).reshape(rows, -1)
    logits, ids, weights = router.project(x, gate, bias)
    cases = [("fixed", logits, ids, weights)]
    if eager_order is not None:
        positional_ids = np.stack([router.select(row, bias)[0] for row in logits])
        if not np.array_equal(positional_ids, eager_order):
            raise ValueError(f"layer {layer} positional ATen top-k IDs differ")
    if control:
        wide = (values(case, "input").astype(np.float64) @ gate.astype(np.float64).T).astype(np.float32)
        cases += [("fp64_control", wide, *old_weights(wide, bias)),
                  ("eager_logits_with_rank_normalization", values(case, "logits"), *old_weights(values(case, "logits"), bias))]
    for record in receipt:
        if record.get("layer") == layer and record.get("tokens") == case["tokens"] and "native_weights" in record:
            for key in ("native_weights", "native_weights_with_eager_logits"):
                cases.append(("device_" + key, None, values(case, "ids"), np.asarray(record[key], dtype=np.float32).reshape(rows, 16)))
    expected_ids = values(case, "ids")
    for policy, actual_logits, chosen, coeff in cases:
        stats = {}
        if actual_logits is not None:
            stats["logits"] = metric(actual_logits, values(case, "logits"))
        stats["ids"] = dict(elements=expected_ids.size, different=int(np.count_nonzero(chosen != expected_ids)))
        stats["weights"] = metric(coeff, values(case, "weights"))
        if stats["ids"]["different"] == 0:
            down = values(case, "routed_down").reshape(rows, 16, -1)
            red = np.zeros((rows, 1536), dtype=np.float32)
            for j in range(16):
                red = bf16(red + bf16(down[:, j] * coeff[:, j:j + 1]))
            for name, actual in residual_outputs(case, checkpoint, red).items():
                stats[name] = metric(actual, values(case, name))
        print(json.dumps(dict(layer=layer, tokens=case["tokens"], policy=policy, archive_sha256=case.get("archive_sha256"),
                              metrics=stats)), flush=True)
        if policy == "fixed" and any(s["different"] for s in stats.values()):
            raise ValueError(f"layer {layer} fixed CPU router or residual differs from the trained eager capture")


    if "ffn_post" in case:
        for record in receipt:
            if (record.get("layer") != layer or record.get("tokens") != case["tokens"]
                    or "output_bf16_patch" not in record):
                continue
            output_words = np.asarray(case["output"], dtype=np.uint16).copy()
            seen = set()
            for index, word in record["output_bf16_patch"]:
                if index in seen or not 0 <= index < len(output_words) or not 0 <= word <= 65535:
                    raise ValueError("invalid device BF16 output patch")
                seen.add(index)
                output_words[index] = word
            block = (output_words.astype(np.uint32) << 16).view(np.float32).reshape(rows, -1)
            stats = dict(output=metric(block, values(case, "output")),
                         layer_streams=metric(residual_streams(case, block), values(case, "layer_streams")))
            print(json.dumps(dict(layer=layer, tokens=case["tokens"], policy="device_output",
                                  scope=record["scope"], math=record["math"], metrics=stats)), flush=True)


def metric(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid comparison operands")
    from tools._cuda_test_common import f32_to_bf16_bits_np
    def ordered(x):
        bits = f32_to_bf16_bits_np(x).astype(np.int32)
        return np.where(bits & 0x8000, -(bits & 0x7fff), bits)
    delta = np.abs(ordered(a) - ordered(b))
    bad = np.argwhere(delta > 1)
    first = None
    if len(bad):
        idx = tuple(bad[0])
        first = dict(index=list(map(int, idx)), actual=float(a[idx]), expected=float(b[idx]))
    return dict(elements=a.size, different=int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32))),
                over_one_bf16_ulp=int(len(bad)), max_bf16_ulp=int(delta.max()), max_abs=float(np.max(np.abs(a - b))), first_over_one=first)



def verify_logical_rows(case, checkpoint, router, sizes):
    """Rebatch the same trained rows and compare with the pinned full FP32 ATen router."""
    import torch
    from torch.nn import functional as F
    prefix = f"model.layers.{case['layer']}.mlp."
    gate = checkpoint.tensor(prefix + "gate.weight")
    bias = checkpoint.tensor(prefix + "gate.e_score_correction_bias")
    source = np.asarray(case["input"], dtype=np.uint16).reshape(len(case["tokens"]), 3072)
    for rows in sizes:
        words = source[np.arange(rows) % len(source)]
        logits, ids, weights = router.project(words, gate, bias)
        x = torch.from_numpy(words).view(torch.bfloat16).float()
        expected_logits = F.linear(x, torch.from_numpy(gate))
        scores = expected_logits.sigmoid()
        unsorted = (scores + torch.from_numpy(bias)).topk(16, dim=-1, sorted=False).indices
        original = scores.gather(1, unsorted)
        expected_weights = original / (original.sum(dim=-1, keepdim=True) + 1e-20) * 3.998
        ordered_ids, order = unsorted.sort(dim=-1)
        stats = dict(logits=metric(logits, expected_logits.numpy()),
                     weights=metric(weights, expected_weights.gather(1, order).numpy()),
                     ids=dict(elements=ids.size, different=int(np.count_nonzero(ids != ordered_ids.numpy()))))
        print(json.dumps(dict(policy="logical_batch_router", layer=case["layer"], logical_rows=rows, metrics=stats)), flush=True)
        if any(v["different"] for v in stats.values()):
            raise ValueError(f"trained FP32 router differs at logical M={rows}")

def archive_layers(path, pin, checkpoint, router, args):
    import torch
    from safetensors import safe_open
    from checkpoint_case import instrument
    from tools.hy4_reference_target import Target
    from tools.hy4_reference_weights import TRANSFORMERS_SHA
    if hashlib.sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("frozen production archive digest mismatch")
    with safe_open(path, framework="pt", device="cpu") as cap:
        meta = cap.metadata()
        if (meta.get("math_version") != "hy4-serving-v1" or meta.get("arithmetic") != "bf16" or
                meta.get("checkpoint_metadata_revision") != checkpoint.metadata_revision or meta.get("transformers_revision") != TRANSFORMERS_SHA):
            raise ValueError("expected pinned production BF16 target archive")
        tokens = cap.get_tensor("tokens")[0].tolist()
        target = Target(checkpoint, "bf16")
        cases = [{} for _ in range(42)]
        for layer in range(1, 42):
            instrument(target, layer, cases[layer], residual=True)
        def on_layer(layer, state):
            names = ["streams"] + (["router_logits", "expert_ids", "expert_weights"] if layer else [])
            for name in names:
                key = f"layer.{layer}.{name}"
                actual, wanted = state.outputs[key], cap.get_tensor(key)
                if actual.shape != wanted.shape or actual.dtype != wanted.dtype or not torch.equal(
                        actual.contiguous().view(torch.uint8), wanted.contiguous().view(torch.uint8)):
                    raise ValueError(f"eager {key} differs from the archived prefix")
            if layer:
                case = cases[layer]
                case.update(tokens=tokens, layer=layer, archive_sha256=pin)
                check(case, checkpoint, router, control=args.control, eager_order=cap.get_tensor(f"layer.{layer}.expert_ids").numpy())
                case.clear()
        with torch.inference_mode():
            target.run(target.begin(tokens), 42, trace=True, on_layer=on_layer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--archive", type=Path)
    group.add_argument("--case", nargs="+", type=Path)
    parser.add_argument("--archive-sha256")
    parser.add_argument("--verify-checkpoint", action="store_true")
    parser.add_argument("--control", action="store_true", help="also replay the former FP64 dot and rank-based reduction")
    parser.add_argument("--device-receipt", type=Path, help="replay the isolated SM80 weights emitted by the checkpoint gate")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--logical-rows", type=int, nargs="+", help="compare repeated trained case rows with ATen at these batch sizes")
    args = parser.parse_args()
    if bool(args.archive) != bool(args.archive_sha256) or (args.device_receipt and not args.case) or args.threads < 1:
        parser.error("archive mode requires a digest, device-receipt mode requires cases, and threads must be positive")
    if args.logical_rows and (not args.case or min(args.logical_rows) <= 0):
        parser.error("--logical-rows requires positive sizes and --case")
    import torch
    from transformers.models.hy_v4_flash import modeling_hy_v4_flash  # load the pinned wheel first
    sys.path[:0] = [str(HERE), str(HERE.parents[1])]
    from tools.hy4_reference_weights import Checkpoint
    torch.set_num_threads(args.threads)
    checkpoint = Checkpoint(args.checkpoint, verify=args.verify_checkpoint)
    if not checkpoint.pinned_metadata:
        raise ValueError("expected the pinned Hy4 checkpoint")
    with tempfile.TemporaryDirectory() as directory:
        router = HostRouter(directory)
        if args.archive:
            archive_layers(args.archive, args.archive_sha256, checkpoint, router, args)
        else:
            receipt = []
            if args.device_receipt:
                receipt = [json.loads(line) for line in args.device_receipt.read_text().splitlines() if line.startswith("{")]
            for path in args.case:
                raw = path.read_bytes()
                case = json.loads(raw)
                print(json.dumps(dict(case=str(path), sha256=hashlib.sha256(raw).hexdigest())))
                check(case, checkpoint, router, args.control, receipt)
                if args.logical_rows:
                    verify_logical_rows(case, checkpoint, router, args.logical_rows)


if __name__ == "__main__":
    main()
