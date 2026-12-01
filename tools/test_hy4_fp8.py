#!/usr/bin/env python3
"""CPU and SM80 parity for Hy4 block-FP8 weights. The default is a dry run.

Build with python3 kernels/hy4_fp8_marlin/build.py. Use --cpu for the portable
decoder check, --execute for CUDA, and --execute --checkpoint DIR --bench for
event timings on actual q_b_proj, o_proj and linear_gate tensors.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernels.hy4_fp8_marlin.build import DEFAULT_OUT, DEQUANT, GEMM, GEMV, ORDERED, SOURCE
from tools._cuda_test_common import Driver

SYNTHETIC_MNK = ((1, 1, 1), (1, 7, 9), (1, 137, 389), (1, 128, 256),
                 (5, 33, 129), (17, 131, 257), (16, 128, 256))
PROJECTIONS = ("q_b_proj", "o_proj", "linear_gate")


def ceil_div(x, y):
    return (x + y - 1) // y


@contextmanager
def host_decoder():
    """Exercise the CUDA source's portable scalar decoder with the system C++ compiler."""
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "host_check.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-shared", "-fPIC",
                        str(SOURCE / "host_check.cpp"), "-o", str(lib)], check=True)
        probe = ctypes.CDLL(str(lib))
        fn = probe.hy4_host_dequant
        fn.restype = None
        fn.argtypes = [np.ctypeslib.ndpointer(dtype, ndim=2, flags="C_CONTIGUOUS")
                       for dtype in (np.uint8, np.float32, np.uint16)] + [ctypes.c_int] * 2

        def decode(q, scales):
            n, k = q.shape
            if min(n, k) < 1 or scales.shape != (ceil_div(n, 128), ceil_div(k, 128)):
                raise ValueError("expected one F32 scale per 128 x 128 weight tile")
            out = np.empty((n, k), dtype=np.uint16)
            fn(q, scales, out, n, k)
            return out

        dot = probe.hy4_host_ordered
        dot.restype = None
        dot.argtypes = [np.ctypeslib.ndpointer(dtype, ndim=2, flags="C_CONTIGUOUS")
                        for dtype in (np.float32, np.uint16, np.uint16)] + [ctypes.c_int] * 3

        def ordered(x, weights):
            m, k = x.shape
            n = weights.shape[0]
            if min(m, n, k) < 1 or weights.shape[1] != k:
                raise ValueError("invalid BF16 operands for ordered dot")
            y = np.empty((m, n), dtype=np.uint16)
            dot(x, weights, y, m, n, k)
            return y

        yield decode, ordered


def exhaustive_fixture():
    import numpy as np

    # The final 17 x 19 tile also contains every byte. Halfway cases distinguish
    # RN-even from truncation. Large/small scales catch reassociation with a bias.
    scales = np.array([
        [1.0, 1 + 1 / 256, 1 + 3 / 256, .1037, -.0603, 1.337],
        [0.0, -0.0, np.finfo(np.float32).smallest_subnormal, 2.0**-133, 1.7e-38, 1.31e36],
        [-7.013, np.finfo(np.float32).max, -np.inf, np.inf, np.nan, .01673],
    ], dtype=np.float32)
    row = np.arange(2 * 128 + 17, dtype=np.uint32)[:, None]
    col = np.arange(5 * 128 + 19, dtype=np.uint32)[None, :]
    return (19 * row + col).astype(np.uint8), scales


def torch_weights(q, scales):
    """The pinned checkpoint reconstruction before the caller's compute-dtype cast."""
    import torch

    codes = torch.from_numpy(q) if q.flags.writeable else torch.from_numpy(q.copy())
    scale = torch.from_numpy(scales.copy())
    n, k = q.shape
    if scale.shape != (ceil_div(n, 128), ceil_div(k, 128)):
        raise ValueError(f"incorrect block-scale grid for {q.shape}")
    out = torch.empty((n, k), dtype=torch.float32)
    column_groups = torch.arange(k) // 128
    for row in range(0, n, 128):
        tile = codes[row:row + 128].view(torch.float8_e4m3fn).float()
        out[row:row + 128] = tile * scale[row // 128, column_groups]
    return out


def bits(tensor):
    import numpy as np
    import torch

    return tensor.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def compare_bits(actual, expected):
    """Count all differing BF16 bits. Only paired NaN payloads are equivalent."""
    import numpy as np

    if actual.shape != expected.shape or actual.dtype != np.uint16 or expected.dtype != np.uint16:
        raise ValueError("BF16 bit arrays must have identical shapes and uint16 dtype")
    a, b = actual.ravel(), expected.ravel()
    total = nan_differences = max_ulp = nonfinite_mismatches = 0
    max_abs = 0.
    examples = []
    first_semantic = None
    for begin in range(0, a.size, 1 << 20):
        x, y = a[begin:begin + (1 << 20)], b[begin:begin + (1 << 20)]
        bad = np.flatnonzero(x != y)
        if not bad.size:
            continue
        total += bad.size
        ax, by = x[bad].astype(np.int32), y[bad].astype(np.int32)
        xm, ym = ax & 0x7fff, by & 0x7fff
        nan_pair = (xm > 0x7f80) & (ym > 0x7f80)
        nan_differences += int(nan_pair.sum())
        def example(i):
            return {"index": [int(v) for v in np.unravel_index(begin + bad[i], actual.shape)],
                    "actual_bits": hex(int(ax[i])), "expected_bits": hex(int(by[i]))}
        examples.extend(example(i) for i in range(min(len(bad), 64 - len(examples))))
        if first_semantic is None and (~nan_pair).any():
            first_semantic = example(np.flatnonzero(~nan_pair)[0])
        finite = (xm < 0x7f80) & (ym < 0x7f80)
        nonfinite_mismatches += int((~finite & ~nan_pair).sum())
        if finite.any():
            xord = np.where(ax & 0x8000, -xm, xm)
            yord = np.where(by & 0x8000, -ym, ym)
            max_ulp = max(max_ulp, int(np.abs(xord - yord)[finite].max()))
            xf = (ax[finite].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            yf = (by[finite].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            max_abs = max(max_abs, float(np.abs(xf - yf).max()))
    return {"elements": int(a.size), "bit_mismatches": int(total),
            "nan_payload_differences": nan_differences, "mismatches": int(total) - nan_differences,
            "max_finite_bf16_ulp": max_ulp, "max_finite_abs_error": max_abs,
            "nonfinite_mismatches": nonfinite_mismatches,
            "first_mismatch": first_semantic, "first_bit_mismatch": examples[0] if examples else None,
            "mismatch_examples": examples, "omitted_mismatches": int(total) - len(examples)}


def require_equal(result, label):
    if result["mismatches"]:
        raise AssertionError(f"{label}: {result}")


def ring_size(weight_bytes, l2_bytes):
    if min(weight_bytes, l2_bytes) <= 0:
        raise ValueError("weight and measured L2 sizes must be positive")
    return max(2, ceil_div(4 * l2_bytes, weight_bytes))


def launch(driver, functions, name, q, scales, out, stream, x=None):
    n, k = q.shape
    if name == DEQUANT:
        grid = (ceil_div(k, 128), ceil_div(n, 32), 1)
        args = [q, scales, out, n, k]
    elif name == GEMV:
        if x.shape != (1, k):
            raise ValueError("hy4_fp8_gemv takes one BF16 activation row")
        grid = (ceil_div(n, 4), 1, 1)
        args = [x, q, scales, out, n, k]
    elif name in (GEMM, ORDERED):
        m = x.shape[0]
        grid = (ceil_div(n, 8), m, 1) if name == ORDERED else (ceil_div(n, 32), ceil_div(m, 16), 1)
        args = [x, q, scales, out, m, n, k]
    else:
        raise ValueError(name)
    return driver.prepare_launch(functions[name], grid, (128, 1, 1), 0, args,
                                 ctypes.c_void_p(stream.cuda_stream))


def device_result(driver, functions, name, q, scales, shape, x=None):
    import torch

    first = None
    for pad, poison in [(4, 0x7fc5), (1, 0x7fc1)]:
        # Identical inputs run twice, once with aligned and once with offset output.
        guard = torch.full((pad + math.prod(shape) + 1,), poison, dtype=torch.int16, device=q.device)
        out = guard[pad:-1].view(torch.bfloat16).reshape(shape)
        call = launch(driver, functions, name, q, scales, out, torch.cuda.current_stream(), x)
        call()
        actual = bits(out)
        if first is not None and not (first == actual).all():
            raise AssertionError(f"{name} changed bits on identical input")
        if not (guard[:pad] == poison).all().item() or guard[-1].item() != poison:
            raise AssertionError(f"{name} wrote outside the output")
        first = actual
    return first


def synthetic_device(driver, functions, device):
    import numpy as np
    import torch
    import torch.nn.functional as F

    raw, scales = exhaustive_fixture()
    reference = torch_weights(raw, scales).bfloat16()
    # Use an unaligned Q base in addition to odd row strides.
    q = torch.empty(raw.size + 1, dtype=torch.uint8, device=device)[1:].view(raw.shape)
    q.copy_(torch.from_numpy(raw))
    s = torch.from_numpy(scales).to(device)
    result = compare_bits(device_result(driver, functions, DEQUANT, q, s, q.shape), bits(reference))
    require_equal(result, "exhaustive CUDA dequant")
    report = {"exhaustive_dequant": result, "gemm": []}
    # K=1 isolates every code and scale, including NaN and overflow, in its own dot product.
    raw = np.tile(np.arange(256, dtype=np.uint8), scales.size).reshape(-1, 1)
    scales = np.repeat(scales.ravel(), 2).reshape(-1, 1)
    w = torch_weights(raw, scales).bfloat16().to(device)
    q, s = torch.from_numpy(raw).to(device), torch.from_numpy(scales).to(device)
    for name, values in [(GEMV, [1.]), (GEMM, [1., -1., 2.**120, 0.]), (ORDERED, [1., -1.])]:
        a = torch.tensor(values, dtype=torch.bfloat16, device=device).reshape(-1, 1)
        expected = bits(F.linear(a, w))
        measured = device_result(driver, functions, name, q, s, expected.shape, a)
        report["gemm"].append({"kernel": name, "fixture": "exhaustive_single_product",
                               "mnk": [len(values), q.shape[0], 1],
                               "torch_bf16": compare_bits(measured, expected)})
    rng = np.random.default_rng(91219)
    for m, n, k in SYNTHETIC_MNK:
        raw = rng.integers(0, 256, (n, k), dtype=np.uint8)
        raw[(raw & 127) == 127] ^= 1
        scales = rng.uniform(.0073, .517, (ceil_div(n, 128), ceil_div(k, 128))).astype(np.float32)
        w = torch_weights(raw, scales).bfloat16().to(device)
        q, s = torch.from_numpy(raw).to(device), torch.from_numpy(scales).to(device)
        entries = [GEMV, GEMM, ORDERED] if m == 1 else [GEMM, ORDERED]
        x = torch.zeros((m, k), dtype=torch.bfloat16)
        # Isolate k=127/128 and the last column, then exercise all M/N fragment lanes.
        probes = [0, min(k - 1, 1), min(k - 1, 127), min(k - 1, 128), k - 1]
        for offset in sorted(set(probes)):
            x.zero_()
            rows = torch.arange(m)
            x[rows, (offset + rows) % k] = torch.where(rows % 2 == 0, 1., -1.).bfloat16()
            a = x.to(device)
            expected = bits(F.linear(a, w))
            for name in entries:
                measured = device_result(driver, functions, name, q, s, (m, n), a)
                require_equal(compare_bits(measured, expected), f"{name} one-hot {(m, n, k, offset)}")
        # Quantized integer activations and integer weights keep each partial sum
        # exactly representable in FP32, so even a reduction-order difference cannot hide an error.
        integer_q = torch.from_numpy(rng.integers(-4, 5, (n, k), dtype=np.int16)).float()
        qi = integer_q.to(torch.float8_e4m3fn).view(torch.uint8).to(device)
        si = torch.ones_like(s)
        a = torch.from_numpy(rng.integers(-4, 5, (m, k), dtype=np.int16)).bfloat16().to(device)
        expected = bits(F.linear(a, integer_q.bfloat16().to(device)))
        for name in entries:
            measured = device_result(driver, functions, name, qi, si, (m, n), a)
            require_equal(compare_bits(measured, expected), f"{name} integral dot {(m, n, k)}")
        a = torch.from_numpy(rng.standard_normal((m, k), dtype=np.float32)).bfloat16().to(device)
        expected = bits(F.linear(a, w))
        for name in entries:
            measured = device_result(driver, functions, name, q, s, (m, n), a)
            report["gemm"].append({"kernel": name, "mnk": [m, n, k],
                                   "torch_bf16": compare_bits(measured, expected)})
    return report


def time_projection(driver, functions, q, scales, x, w, samples, l2, capture_y):
    """Time one graph of disjoint checkpoint-weight addresses per traversal."""
    import torch
    import torch.nn.functional as F

    n, k = q.shape
    count = ring_size(q.nbytes, l2)
    weights = [q] + [q.clone() for _ in range(count - 1)]
    blocks = [scales] + [scales.clone() for _ in range(count - 1)]
    stream = torch.cuda.Stream(device=q.device)
    expected_y = bits(F.linear(x, w))
    expected_w = bits(w)
    records = []
    for name in (GEMV, GEMM, ORDERED, DEQUANT):
        shape = (n, k) if name == DEQUANT else (1, n)
        outputs = [torch.full(shape, float("nan"), device=q.device, dtype=torch.bfloat16)
                   for _ in range(count)]
        calls = [launch(driver, functions, name, wi, si, yi, stream, x)
                 for wi, si, yi in zip(weights, blocks, outputs, strict=True)]
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for call in calls:
                call()
        for _ in range(4):
            graph.replay()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        usec = []
        for _ in range(samples):
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            usec.append(1000 * start.elapsed_time(end) / count)
        if any(not math.isfinite(t) or t <= 0 for t in usec):
            raise RuntimeError(f"{name}: invalid CUDA event samples {usec}")
        expected = expected_w if name == DEQUANT else expected_y
        parity = compare_bits(bits(outputs[0]), expected)
        if name == DEQUANT:
            require_equal(parity, "timed dequant")
        for out in outputs[1:]:
            if not torch.equal(out.view(torch.int16), outputs[0].view(torch.int16)):
                raise AssertionError(f"{name}: checkpoint copies produced different outputs")
        logical = q.nbytes + scales.nbytes + outputs[0].nbytes + (0 if name == DEQUANT else x.nbytes)
        median = statistics.median(usec)
        records.append({"kernel": name, "weight_ring_slots": count,
                        "distinct_weight_bytes": count * q.nbytes, "l2_bytes": l2,
                        "logical_bytes_per_call": logical, "cuda_event_us_per_call": usec,
                        "median_us": median, "min_us": min(usec), "max_us": max(usec),
                        "logical_GB_per_s": logical / (median * 1000), "torch_bf16": parity})
        if capture_y is not None and name != DEQUANT:
            records[-1]["capture_bf16"] = compare_bits(bits(outputs[0]), bits(capture_y))
        del graph, calls, outputs, out
    return records


def capture_projection(path, checkpoint, layer, projection, n, k):
    import torch
    from safetensors import safe_open
    from tools.hy4_reference_weights import REVISION, TRANSFORMERS_SHA
    from tools.reference_hy4 import snapshot_id

    with safe_open(path, framework="pt", device="cpu") as trace:
        meta = trace.metadata() or {}
        expected = {"format": "hy4-reference-v2", "arithmetic": "bf16", "checkpoint_revision": REVISION,
                    "transformers_revision": TRANSFORMERS_SHA, "snapshot": snapshot_id(checkpoint)}
        if any(meta.get(key) != value for key, value in expected.items()):
            raise ValueError("capture must be a matching pinned BF16 reference trace")
        prefix = f"layer.{layer}.{projection}"
        if not {prefix + ".last_input", prefix + ".last_output"}.issubset(trace.keys()):
            raise ValueError(f"{prefix} operands missing from trace; capture this layer with --trace")
        x = trace.get_tensor(prefix + ".last_input")
        y = trace.get_tensor(prefix + ".last_output")
    if (x.shape != (1, 1, k) or y.shape != (1, 1, n) or
            x.dtype != torch.bfloat16 or y.dtype != torch.bfloat16):
        raise ValueError(f"invalid BF16 capture tensors for {prefix}")
    return x.reshape(1, k), y.reshape(1, n)


def real_projections(args, host, host_ordered, driver, functions, device, l2):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from tools.hy4_reference_weights import Checkpoint, REVISION

    checkpoint = Checkpoint(args.checkpoint, fetch_missing=args.fetch_missing)
    if not checkpoint.pinned_metadata:
        raise ValueError(f"expected checkpoint metadata from revision {REVISION}")
    for layer in args.layers:
        for proj in PROJECTIONS:
            key = f"model.layers.{layer}.self_attn.{proj}.weight"
            info = checkpoint.info(key)
            if info.dtype != "F8_E4M3" or checkpoint.info(key + "_scale_inv").dtype != "F32":
                raise ValueError(f"{key} must be block E4M3FN + F32")
            raw, scales = checkpoint.raw(key), checkpoint.raw(key + "_scale_inv")
            n, k = raw.shape
            full = torch_weights(raw, scales)
            w = full.bfloat16()
            replay_weight = torch.from_numpy(checkpoint.tensor(key))
            if not torch.equal(full.view(torch.int32), replay_weight.view(torch.int32)):
                raise AssertionError(f"{key}: Torch FP32 reconstruction differs from the pinned loader")
            del full
            host_weight = host(raw, scales)
            parity = compare_bits(host_weight, bits(w))
            require_equal(parity, f"{key} CPU decode")
            capture_y = None
            if args.capture:
                a, capture_y = capture_projection(args.capture, checkpoint, layer, proj, n, k)
            else:
                a = torch.randn(1, k, generator=torch.Generator().manual_seed(8139)).bfloat16()
            # Both replay policies receive the same BF16 input to isolate weight and dot precision.
            eager = F.linear(a.float(), replay_weight).bfloat16()
            cpu_y = F.linear(a, w)
            record = {"tensor": key, "shard": info.shard, "checkpoint_revision": REVISION,
                      "nk": [n, k], "scale_shape": list(scales.shape),
                      "q_sha256": hashlib.sha256(raw).hexdigest(),
                      "scale_sha256": hashlib.sha256(scales).hexdigest(),
                      "fp32_weights_bit_exact_to_replay_loader": True,
                      "activation_source": "bf16-reference-trace" if args.capture else "torch-seed-8139",
                      "activation_sha256": hashlib.sha256(bits(a)).hexdigest(),
                      "host_dequant": parity, "cpu_bf16_vs_fp32_eager_rounded": compare_bits(bits(cpu_y), bits(eager))}
            if capture_y is not None:
                record["capture_output_sha256"] = hashlib.sha256(bits(capture_y)).hexdigest()
                record["cpu_bf16_vs_capture"] = compare_bits(bits(cpu_y), bits(capture_y))
                ordered = host_ordered(a.float().numpy(), host_weight)
                record["portable_ordered_vs_capture"] = compare_bits(ordered, bits(capture_y))
            del host_weight
            del replay_weight
            if driver is not None:
                q = torch.from_numpy(np.array(raw)).to(device)
                s = torch.from_numpy(np.array(scales)).to(device)
                a, w = a.to(device), w.to(device)
                parity = compare_bits(device_result(driver, functions, DEQUANT, q, s, (n, k)), bits(w))
                require_equal(parity, f"{key} CUDA decode")
                record["device_dequant"] = parity
                expected = bits(F.linear(a, w))
                native_w = torch.empty_like(w)
                launch(driver, functions, DEQUANT, q, s, native_w, torch.cuda.current_stream())()
                fallback = bits(F.linear(a, native_w))
                record["native_dequant_then_cuda_linear"] = {"torch_bf16": compare_bits(fallback, expected)}
                if capture_y is not None:
                    record["native_dequant_then_cuda_linear"]["capture_bf16"] = compare_bits(fallback, bits(capture_y))
                del native_w
                record["gemm"] = []
                for name in (GEMV, GEMM, ORDERED):
                    measured = device_result(driver, functions, name, q, s, (1, n), a)
                    record["gemm"].append({"kernel": name, "torch_bf16": compare_bits(measured, expected),
                                           "cpu_torch_bf16": compare_bits(measured, bits(cpu_y)),
                                           "cpu_fp32_eager_rounded": compare_bits(measured, bits(eager))})
                    if capture_y is not None:
                        record["gemm"][-1]["capture_bf16"] = compare_bits(measured, bits(capture_y))
                if args.bench:
                    record["timings"] = time_projection(driver, functions, q, s, a, w, args.samples, l2, capture_y)
            print(f"checked {key} {n} x {k}", file=sys.stderr, flush=True)
            yield record


def capture_gate(projections, kernel, on_device, bench, expected_count):
    checks = []
    timed = []
    complete = len({p["tensor"] for p in projections}) == len(projections) == expected_count > 0
    for p in projections:
        if on_device:
            primary = [row["capture_bf16"] for row in p["gemm"] if row["kernel"] == kernel]
            timed_primary = [row["capture_bf16"] for row in p.get("timings", []) if row["kernel"] == kernel]
            complete &= len(primary) == 1 and (not bench or len(timed_primary) == 1)
            checks.extend(primary)
            timed.extend(timed_primary)
        else:
            checks.append(p["portable_ordered_vs_capture"])
    mismatches = sum(row["bit_mismatches"] for row in checks)
    timed_mismatches = sum(row["bit_mismatches"] for row in timed)
    return {"kernel": kernel if on_device else "portable-ordered", "required_bf16_bit_mismatches": 0,
            "expected_projections": expected_count, "checked_projections": len(checks),
            "timed_projections": len(timed), "checked_output_elements": sum(row["elements"] for row in checks),
            "bit_mismatches": mismatches, "timed_bit_mismatches": timed_mismatches,
            "passed": complete and mismatches == 0 and timed_mismatches == 0}


def exact_gate(results, expected_count):
    mismatches = sum(row["bit_mismatches"] for row in results)
    return {"checked": len(results), "expected": expected_count, "bit_mismatches": mismatches,
            "passed": len(results) == expected_count > 0 and mismatches == 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu", action="store_true")
    mode.add_argument("--execute", action="store_true", help="run on the selected SM80 GPU")
    parser.add_argument("--kernels", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--capture", type=Path, help="use actual last-token operands from a BF16 reference trace")
    parser.add_argument("--stage-kernel", choices=(ORDERED, GEMV, GEMM), default=ORDERED,
                        help="device entry gated bit-for-bit against --capture (default: ordered dot)")
    parser.add_argument("--fetch-missing", action="store_true", help="cache missing pinned ranges in DIR")
    parser.add_argument("--layers", nargs="+", type=int, default=[1, 2], help="block-FP8 text layers")
    parser.add_argument("--bench", action="store_true", help="benchmark real checkpoint projections")
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--json", type=Path, help="also write the complete report here")
    args = parser.parse_args()
    if args.bench and (not args.execute or not args.checkpoint or args.samples < 1):
        parser.error("--bench requires --execute, --checkpoint DIR and a positive sample count")
    if (args.fetch_missing or args.capture) and not args.checkpoint:
        parser.error("--fetch-missing and --capture each require --checkpoint DIR")
    if len(args.layers) != len(set(args.layers)):
        parser.error("--layers must identify distinct checkpoint layers")
    if not args.cpu and not args.execute:
        print("Dry run. Use --cpu for host parity or --execute for the SM80 kernels.")
        return 0

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.set_flush_denormal(False)
    report = {"mode": "sm80" if args.execute else "cpu", "torch_version": str(torch.__version__),
              "cuda_version": torch.version.cuda, "torch_deterministic_algorithms": True}
    driver = functions = device = l2 = None
    modules = []
    try:
        if args.execute:
            torch.cuda.set_device(args.device)
            device = torch.device("cuda", args.device)
            if torch.cuda.get_device_capability(device) != (8, 0):
                raise RuntimeError("this pack targets SM80")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            torch.empty(1, device=device)  # Make Torch's primary context current for the driver API.
            driver = Driver()
            modules, functions = driver.load_modules(args.kernels)
            l2 = driver.device_attribute(args.device, 38)  # CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE
            report.update(device=torch.cuda.get_device_name(device), device_ordinal=args.device,
                          l2_bytes=l2, cubin_sha256=functions[GEMM][0]["sha256"],
                          cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
                          allow_bf16_reduced_precision_reduction=False)
        with host_decoder() as (host, host_ordered):
            q, s = exhaustive_fixture()
            report["host_exhaustive"] = compare_bits(host(q, s), bits(torch_weights(q, s).bfloat16()))
            require_equal(report["host_exhaustive"], "exhaustive CPU decode")
            if args.execute:
                report["synthetic_device"] = synthetic_device(driver, functions, device)
            if args.checkpoint:
                report["checkpoint"] = []
                report["checkpoint"].extend(real_projections(args, host, host_ordered, driver, functions, device, l2))
    except (AssertionError, OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if driver is not None:
            driver.unload(modules)
    comparisons = list(report.get("synthetic_device", {}).get("gemm", []))
    for projection in report.get("checkpoint", []):
        comparisons.extend(projection.get("gemm", []))
        comparisons.extend(projection.get("timings", []))
    matches = all(row["torch_bf16"]["mismatches"] == 0 for row in comparisons)
    bit_exact = all(row["torch_bf16"]["bit_mismatches"] == 0 for row in comparisons)
    products_match = all(row["torch_bf16"]["mismatches"] == 0 for row in comparisons
                         if row.get("fixture") == "exhaustive_single_product")
    report["device_gemm_matches_torch_bf16"] = matches if comparisons else None
    report["device_gemm_bit_exact_to_torch_bf16"] = bit_exact if comparisons else None
    report["device_single_product_matches"] = products_match if comparisons else None
    projections = report.get("checkpoint", [])
    expected_count = len(PROJECTIONS) * len(args.layers)
    if "host_exhaustive" in report:
        report["host_exhaustive_dequant_gate"] = exact_gate([report["host_exhaustive"]], 1)
    if args.execute:
        exhaustive = report.get("synthetic_device", {}).get("exhaustive_dequant")
        report["device_exhaustive_dequant_gate"] = exact_gate([exhaustive] if exhaustive else [], 1)
        report["cuda_torch_per_entry"] = {}
        for name in (GEMV, GEMM, ORDERED):
            values = [row["torch_bf16"] for row in comparisons if row["kernel"] == name]
            count = 1 + sum(name != GEMV or m == 1 for m, _, _ in SYNTHETIC_MNK)
            if args.checkpoint:
                count += expected_count * (2 if args.bench else 1)
            report["cuda_torch_per_entry"][name] = exact_gate(values, count)
    report["stage_gate"] = None
    if args.checkpoint:
        report["host_checkpoint_dequant_gate"] = exact_gate([p["host_dequant"] for p in projections], expected_count)
    if args.capture:
        report["stage_gate"] = capture_gate(projections, args.stage_kernel, args.execute, args.bench, expected_count)
        report["stage_gate"]["capture"] = str(args.capture)
        report["host_torch_vs_capture_gate"] = exact_gate(
            [p["cpu_bf16_vs_capture"] for p in projections], expected_count)
        report["portable_ordered_vs_capture_gate"] = exact_gate(
            [p["portable_ordered_vs_capture"] for p in projections], expected_count)
    if args.execute and args.checkpoint:
        report["device_checkpoint_dequant_gate"] = exact_gate([p["device_dequant"] for p in projections], expected_count)
        report["native_dequant_then_cuda_linear_gate"] = exact_gate(
            [p["native_dequant_then_cuda_linear"]["torch_bf16"] for p in projections], expected_count)
        if args.capture:
            report["native_dequant_then_cuda_linear_vs_capture_gate"] = exact_gate(
                [p["native_dequant_then_cuda_linear"]["capture_bf16"] for p in projections], expected_count)
    # All independent fidelity gates retain their own zero threshold. The ordered
    # kernel can reproduce a frozen stage exactly while a local BLAS oracle differs.
    report["passed"] = ("error" not in report and bit_exact and products_match and
                        all(value["passed"] for value in report.get("cuda_torch_per_entry", {}).values()) and
                        all(value["passed"] for name, value in report.items() if name.endswith("_gate") and value))
    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.json.parent,
                                         delete=False) as tmp:
            try:
                tmp.write(data)
                tmp.close()
                os.replace(tmp.name, args.json)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    print(data, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
