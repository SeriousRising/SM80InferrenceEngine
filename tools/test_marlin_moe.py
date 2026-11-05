#!/usr/bin/env python3
"""SM80 Marlin MoE preprocessing and M=1..5/40/80 checks in the serving image."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

E, TOPK, K, N = 512, 10, 2560, 640
MAX_PAIRS = 800
MAX_PADDED = MAX_PAIRS + E * 7
MAX_BLOCKS = MAX_PADDED // 8


class DeviceChecks:
    def __init__(self):
        self.failures = []

    @contextmanager
    def case(self, label, required=True):
        try:
            yield
        except AssertionError as error:
            message = f"{label}: {error}"
            if required:
                self.failures.append(message)
            print(f"{'FAIL' if required else 'DIAGNOSTIC FAIL'} {message}", flush=True)

    def finish(self):
        assert not self.failures, f"{len(self.failures)} device checks failed:\n" + "\n".join(self.failures)


def check_close(checks, label, actual, expected, required=True):
    with checks.case(label, required=required):
        for value in (actual, expected):
            assert bool(torch.isfinite(value).all()), "non-finite comparison input"
            assert bool(torch.count_nonzero(value)), "trivial comparison input"
        delta = (actual.float() - expected.float()).abs()
        tolerance = 0.02 + 0.02 * expected.float().abs()
        detail = (f"max_abs={delta.max().item():.6g}, "
                  f"failing={int((delta > tolerance).sum())}/{delta.numel()}")
        assert bool((delta <= tolerance).all()), detail
        print(f"{'PASS' if required else 'DIAGNOSTIC PASS'} {label}: {detail}", flush=True)


class Driver:
    def __init__(self):
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.lib.cuInit(0)
        self.lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p
        ]
        self.lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint]
        self.lib.cuFuncGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p
        ]
        self.lib.cuDeviceGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int
        ]
        self.lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            *([ctypes.c_uint] * 7),  # grid xyz, block xyz, shared bytes
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]

    @staticmethod
    def check(result):
        if result:
            raise RuntimeError(f"CUDA driver error {result}")

    def modules(self, directory):
        modules = {}
        functions = {}
        manifest = json.loads((directory / "manifest.json").read_text())
        for spec in manifest["kernels"]:
            if spec["cubin"] not in modules:
                image = (directory / spec["cubin"]).read_bytes()
                assert hashlib.sha256(image).hexdigest() == spec["sha256"]
                module = ctypes.c_void_p()
                self.check(self.lib.cuModuleLoadData(ctypes.byref(module), image))
                modules[spec["cubin"]] = module
            function = ctypes.c_void_p()
            self.check(self.lib.cuModuleGetFunction(
                ctypes.byref(function), modules[spec["cubin"]], spec["entry_symbol"].encode()
            ))
            functions[spec["name"]] = (spec, function)
        return manifest["kernels"], functions

    def attribute(self, device, attribute):
        value = ctypes.c_int()
        self.check(self.lib.cuDeviceGetAttribute(ctypes.byref(value), attribute, device))
        return value.value

    def registers(self, function):
        value = ctypes.c_int()
        self.check(self.lib.cuFuncGetAttribute(ctypes.byref(value), 4, function))
        return value.value

    def launch(self, entry, grid, block, shared, arguments, stream):
        spec, function = entry
        assert len(arguments) == len(spec["arguments"])
        values = []
        for value, argument in zip(arguments, spec["arguments"], strict=True):
            if argument["type"].startswith("*"):
                pointer = value.data_ptr() if isinstance(value, torch.Tensor) else int(value)
                values.append(ctypes.c_uint64(pointer))
            else:
                assert argument["type"] == "i32"
                values.append(ctypes.c_int32(int(value)))
        pointers = (ctypes.c_void_p * len(values))(*[ctypes.addressof(value) for value in values])
        self.check(self.lib.cuLaunchKernel(
            function, *grid, *block, shared, stream, pointers, None
        ))


def launch(driver, functions, name, grid, block, shared, arguments, stream):
    driver.launch(functions[name], grid, (block, 1, 1), shared, arguments, stream)


def repack(driver, functions, weight, scales, global_scale, size_n, size_k, sms, stream):
    experts = weight.shape[0]
    weight_out = torch.empty_like(weight)
    scales_out = torch.empty_like(scales)
    global_out = torch.empty(experts, dtype=torch.float32, device=weight.device)
    max_scaled = torch.zeros(1, dtype=torch.int32, device=weight.device)
    words = size_n * size_k // 8
    launch(driver, functions, "marlin_repack_nvfp4", (sms, experts, 1), 256, 4096,
           [weight, weight_out, size_k, size_n, words, words], stream)
    launch(driver, functions, "marlin_zero_i32", (1, 1, 1), 256, 0,
           [max_scaled, 1], stream)
    launch(driver, functions, "marlin_nvfp4_scale_reduce",
           ((scales.numel() + 255) // 256, 1, 1), 256, 0,
           [scales, max_scaled, scales.numel()], stream)
    launch(driver, functions, "marlin_nvfp4_process_scales",
           ((size_n * size_k // 16 + 255) // 256, experts, 1), 256, 0,
           [scales, scales_out, max_scaled, size_k // 16, size_n], stream)
    launch(driver, functions, "marlin_nvfp4_process_global_scales", (2, 1, 1), 256, 0,
           [global_scale, global_out, max_scaled, experts, global_scale.shape[1]], stream)
    return weight_out, scales_out, global_out, max_scaled


def check_preprocessing(driver, functions, sms, stream, device):
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
        prepare_nvfp4_moe_layer_for_marlin,
    )

    experts = 2
    torch.manual_seed(20261102)
    w13 = torch.randint(256, (experts, 2 * N, K // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(256, (experts, K, N // 2), dtype=torch.uint8, device=device)
    s13 = torch.randint(0x30, 0x38, (experts, 2 * N, K // 16), dtype=torch.uint8, device=device)
    s2 = torch.randint(0x30, 0x38, (experts, K, N // 16), dtype=torch.uint8, device=device)
    g13 = torch.rand(experts, 2, dtype=torch.float32, device=device) * 0.2 + 0.1
    g2 = torch.rand(experts, dtype=torch.float32, device=device) * 0.2 + 0.1
    ours13 = repack(driver, functions, w13, s13.view(torch.uint8), g13, 2 * N, K, sms, stream)
    ours2 = repack(driver, functions, w2, s2.view(torch.uint8), g2.view(-1, 1), K, N, sms, stream)
    layer = SimpleNamespace(
        num_experts=experts, hidden_size=K, intermediate_size_per_partition=N,
        params_dtype=torch.bfloat16,
    )
    expected = prepare_nvfp4_moe_layer_for_marlin(
        layer, w13, s13.view(torch.float8_e4m3fn), g13[:, 0].contiguous(),
        w2, s2.view(torch.float8_e4m3fn), g2, True,
    )
    torch.cuda.synchronize()
    for index, (actual, reference) in enumerate(zip((*ours13[:3], *ours2[:3]), expected, strict=True)):
        if index % 3 == 0:
            actual = actual.view(torch.int32)
        elif index % 3 == 1:
            actual = actual.view(torch.uint8)
            reference = reference.view(torch.uint8)
        # Shapes differ from upstream ([E,2N,K/2] vs [E,K/16,4N]); memory order is what must match.
        assert torch.equal(actual.flatten(), reference.flatten()), f"preprocessing tensor {index} differs"
    print("PASS preprocessing: byte-exact weights/scales and exact global scales", flush=True)


def choose(driver, functions, prob_m, prob_n, prob_k, top_k, sms, max_shared):
    best = None
    best_count = 0
    for name, thread_k, thread_n in (
        ("marlin_nvfp4_m8_k128_n128_t256", 128, 128),
        ("marlin_nvfp4_m8_k64_n128_t128", 64, 128),
        ("marlin_nvfp4_m8_k128_n64_t128", 128, 64),
    ):
        spec, function = functions[name]
        if prob_k % thread_k or prob_n % thread_n:
            continue
        threads = spec["constexprs"]["THREADS"]
        registers = driver.registers(function)
        cache = spec["shared_memory_bytes"]
        reg_size = max(registers, 1) * threads * 4
        allow = max(1, min(255 * 1024 // reg_size, max_shared // (cache + 1536), 4))
        work = prob_n // thread_n * prob_m * top_k * 4
        if work < sms * allow:
            allow = max(work // sms, 1)
        if allow > best_count:
            shared = max_shared // allow - 1024 if allow > 1 else max_shared
            if cache <= shared:
                best_count = allow
                best = (name, shared)
    assert best is not None
    driver.check(driver.lib.cuFuncSetAttribute(functions[best[0]][1], 8, max_shared))
    return best[0], sms * best_count, best[1]


def align_reference(ids, tokens):
    """Transcription of the pre-RR serial marlin_moe_align8 (thread 0 did
    the prefix sum, the full sentinel fill and the cursor scatter). The
    parallel kernel must reproduce every element Marlin reads: sorted ids
    and expert ids up to the padded total, plus the total itself."""
    pairs = tokens * TOPK
    counts = [0] * E
    for expert in ids:
        if 0 <= expert < E:
            counts[expert] += 1
    offsets = [0] * (E + 1)
    for expert in range(E):
        offsets[expert + 1] = offsets[expert] + (counts[expert] + 7) // 8 * 8
    total = offsets[E]
    sorted_ids = [pairs] * total
    expert_ids = [-1] * (total // 8)
    for expert in range(E):
        for index in range(offsets[expert], offsets[expert + 1], 8):
            expert_ids[index // 8] = expert
    cursors = offsets[:-1]
    for pair, expert in enumerate(ids):
        if 0 <= expert < E:
            sorted_ids[cursors[expert]] = pair
            cursors[expert] += 1
    return sorted_ids, expert_ids, total


def check_align(driver, functions, stream, device, kernel="marlin_moe_align8"):
    poison = -777
    cases = []
    for tokens in range(1, 6):
        pairs = tokens * TOPK
        cases.append((f"M={tokens} spread", tokens,
                      [(pair * 37 + pair // 10 * 11) % E for pair in range(pairs)]))
        cases.append((f"M={tokens} shared", tokens,
                      [(pair * 37 + pair // 10 * 11) % 64 for pair in range(pairs)]))
    # More pairs than the 256-thread block: exercises multi-round pair loops and ranks.
    for tokens in (25, 26, 40, 51, 52, 79, 80):
        pairs = tokens * TOPK
        cases.append((f"M={tokens} spread", tokens,
                      [(pair * 37 + pair // 10 * 11) % E for pair in range(pairs)]))
        cases.append((f"M={tokens} shared", tokens,
                      [(pair * 37 + pair // 10 * 11) % 16 for pair in range(pairs)]))
    cases.append(("all one expert", 80, [511] * 800))
    cases.append(("adjacent packed experts", 80, [p % 2 for p in range(800)]))
    cases.append(("one expert per warp", 80, [p // 32 for p in range(800)]))
    cases.append(("invalid only", 80, [-1] * 800))
    generator = torch.Generator().manual_seed(20261105)
    for tokens in (1, 5, 40, 80):
        ids = torch.stack([torch.randperm(E, generator=generator)[:TOPK] for _ in range(tokens)]).flatten().tolist()
        cases.append((f"M={tokens} seeded distinct top10", tokens, ids))
    cases.append(("descending experts", 3, [E - 1 - pair for pair in range(30)]))
    cases.append(("invalid ids skipped", 2,
                  [-1, 512, 70000, 3, -5] + [pair % E for pair in range(15)]))
    cases.append(("expert 0 only, partial block", 1, [0] * 10))
    for label, tokens, ids_host in cases:
        ids = torch.tensor(ids_host, dtype=torch.int32, device=device)
        sorted_ids = torch.full((MAX_PADDED,), poison, dtype=torch.int32, device=device)
        expert_ids = torch.full((MAX_BLOCKS,), poison, dtype=torch.int32, device=device)
        padded = torch.full((1,), poison, dtype=torch.int32, device=device)
        launch(driver, functions, kernel, (1, 1, 1), 256, 0,
               [ids, sorted_ids, expert_ids, padded, tokens, MAX_PADDED, MAX_BLOCKS], stream)
        torch.cuda.synchronize()
        expected_sorted, expected_experts, expected_total = align_reference(ids_host, tokens)
        total = int(padded.item())
        assert total == expected_total, f"{label}: padded {total} != {expected_total}"
        actual_sorted = sorted_ids[:total].tolist()
        actual_experts = expert_ids[: total // 8].tolist()
        assert actual_sorted == expected_sorted, f"{label}: sorted ids differ from the serial kernel"
        assert actual_experts == expected_experts, f"{label}: expert ids differ from the serial kernel"
        # Past the padded total the parallel kernel writes nothing (Marlin
        # never reads there); the poison must survive untouched.
        assert bool((sorted_ids[total:] == poison).all()), f"{label}: sorted tail written"
        assert bool((expert_ids[total // 8:] == poison).all()), f"{label}: expert tail written"
        print(f"PASS {kernel} {label}: total={total} bit-identical to the serial kernel", flush=True)

    tokens = 5
    ids = torch.tensor([(pair * 37 + pair // 10 * 11) % E for pair in range(tokens * TOPK)],
                       dtype=torch.int32, device=device)
    sorted_ids = torch.empty(MAX_PADDED, dtype=torch.int32, device=device)
    expert_ids = torch.empty(MAX_BLOCKS, dtype=torch.int32, device=device)
    padded = torch.zeros(1, dtype=torch.int32, device=device)
    for _ in range(20):
        launch(driver, functions, kernel, (1, 1, 1), 256, 0,
               [ids, sorted_ids, expert_ids, padded, tokens, MAX_PADDED, MAX_BLOCKS], stream)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    repetitions = 200
    start.record()
    for _ in range(repetitions):
        launch(driver, functions, kernel, (1, 1, 1), 256, 0,
               [ids, sorted_ids, expert_ids, padded, tokens, MAX_PADDED, MAX_BLOCKS], stream)
    end.record()
    torch.cuda.synchronize()
    print(f"INFO {kernel} timing: {start.elapsed_time(end) / repetitions * 1000:.1f} us/launch "
          f"(mean of {repetitions}, launch overhead included)",
          flush=True)


def check_decode_dequant(driver, stream, device):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        cubin = root / "dequant.cubin"
        subprocess.run([os.environ.get("NVCC", "nvcc"), "-std=c++17", "-O3", "-arch=sm_80",
                        "-cubin", str(ROOT / "kernels/marlin_moe/decode_dequant_test.cu"),
                        "-o", str(cubin)], check=True)
        (root / "manifest.json").write_text(json.dumps({"kernels": [{
            "name": "check_decode_dequant", "entry_symbol": "check_decode_dequant",
            "cubin": cubin.name, "sha256": hashlib.sha256(cubin.read_bytes()).hexdigest(),
            "arguments": [{"name": "output", "type": "*i32"}],
        }]}))
        _, functions = driver.modules(root)
        output = torch.empty((120 * 256, 2), dtype=torch.int32, device=device)
        launch(driver, functions, "check_decode_dequant", (240, 1, 1), 128, 0, [output], stream)
        torch.cuda.synchronize()
        assert torch.equal(output[:, 0], output[:, 1]), "BF16/legacy dequant bits differ"
        print("PASS BF16/legacy dequant: all 30,720 code-pair/scale combinations, including signed zero",
              flush=True)


def check_decode(driver, functions, stream, tokens, modulus, x, ids, weights,
                 marlin13, marlin2, sorted_ids, expert_ids, padded,
                 marlin_act, marlin_out, reference_act, reference_out, reference_down, checks):
    pairs = tokens * TOPK
    fused_act = torch.full_like(marlin_act, float("nan"))
    fused_out = torch.full_like(marlin_out, float("nan"))
    isolated_out = torch.full_like(marlin_out, float("nan"))

    def projection(name, source, target, packed, tiles):
        launch(driver, functions, name, (tiles, pairs, 1), 128, 0,
               [source, packed[0], packed[1], packed[2], sorted_ids, expert_ids,
                padded, weights, target, tokens], stream)

    def run():
        projection("marlin_decode_w13", x, fused_act, marlin13, 10)
        projection("marlin_decode_w2", fused_act, fused_out, marlin2, 40)
        projection("marlin_decode_w2", marlin_act, isolated_out, marlin2, 40)
        torch.cuda.synchronize()
        for value in (fused_act, fused_out, isolated_out):
            assert bool(torch.isfinite(value).all()), f"M={tokens} fused non-finite output"
            assert bool(torch.count_nonzero(value)), f"M={tokens} fused trivial output"

    run()
    # W2 must see the same BF16 activation on both sides, as in the Marlin gate.
    triton_from_fused = reference_down(fused_act)
    torch.cuda.synchronize()
    comparisons = [("act/marlin", fused_act, marlin_act),
                   ("act/triton", fused_act, reference_act),
                   ("w2-isolated/marlin", isolated_out, marlin_out),
                   ("w2-isolated/triton", fused_out, triton_from_fused),
                   ("chain/marlin", fused_out, marlin_out)]
    for label, actual, expected in comparisons:
        check_close(checks, f"M={tokens} modulus={modulus} fused {label}", actual, expected)
    # Triton omits the BF16 gate/up boundaries. Report both chains at the same
    # tolerance without treating this different contract as a fused-only gate.
    for label, actual in (("marlin", marlin_out), ("fused", fused_out)):
        check_close(checks, f"M={tokens} modulus={modulus} {label} chain/triton",
                    actual, reference_out, required=False)
    saved = [v.clone() for v in (fused_act, fused_out, isolated_out)]
    for v in (fused_act, fused_out, isolated_out):
        v.fill_(float("nan"))
    run()
    for actual, expected in zip((fused_act, fused_out, isolated_out), saved, strict=True):
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), "fused repeat bits differ"
    # Poisoned absent blocks must retire without touching pair-major outputs.
    no_work = torch.zeros_like(padded)
    saved_out = fused_out.clone()
    launch(driver, functions, "marlin_decode_w2", (40, pairs, 1), 128, 0,
           [fused_act, marlin2[0], marlin2[1], marlin2[2], sorted_ids, expert_ids,
            no_work, weights, fused_out, tokens], stream)
    torch.cuda.synchronize()
    assert torch.equal(saved_out.view(torch.int16), fused_out.view(torch.int16))
    print(f"PASS M={tokens} modulus={modulus} fused repeat bits and empty-grid retirement", flush=True)


def check_moe(driver, functions, sms, max_shared, stream, device, decode_fused=False):
    from kernels.layer0 import moe

    torch.manual_seed(20261103)
    w13 = torch.randint(256, (E, 2 * N, K // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(256, (E, K, N // 2), dtype=torch.uint8, device=device)
    s13 = torch.randint(0x30, 0x38, (E, 2 * N, K // 16), dtype=torch.uint8, device=device)
    s2 = torch.randint(0x30, 0x38, (E, K, N // 16), dtype=torch.uint8, device=device)
    g13 = torch.rand(E, 2, dtype=torch.float32, device=device) * 0.2 + 0.1
    g2 = torch.rand(E, dtype=torch.float32, device=device) * 0.2 + 0.1
    marlin13 = repack(driver, functions, w13, s13, g13, 2 * N, K, sms, stream)
    marlin2 = repack(driver, functions, w2, s2, g2.view(-1, 1), K, N, sms, stream)
    sorted_ids = torch.empty(MAX_PADDED, dtype=torch.int32, device=device)
    expert_ids = torch.empty(MAX_BLOCKS, dtype=torch.int32, device=device)
    padded = torch.zeros(1, dtype=torch.int32, device=device)
    locks = torch.zeros(sms * 4, dtype=torch.int32, device=device)
    c_tmp = torch.empty(min(2 * N * MAX_PADDED, sms * 4 * 8 * 256 * 2),
                        dtype=torch.float32, device=device)
    dummy_sorted = torch.zeros(1, dtype=torch.int32, device=device)
    dummy_blocks = torch.zeros(1, dtype=torch.int32, device=device)
    dummy_count = torch.zeros(1, dtype=torch.int32, device=device)

    # Last case shares experts across tokens (37 is odd, so a token's 10 ids stay distinct mod 64).
    cases = [(t, E) for t in (*range(1, 6), 40, 80)] + [(5, 64), (80, 64)]
    if decode_fused:
        assert all(name in functions for name in ("marlin_decode_w13", "marlin_decode_w2")), "rebuild marlin_moe"
        cases += [(t, 10) for t in range(1, 6)]
    checks = DeviceChecks()
    for tokens, modulus in cases:
        with checks.case(f"M={tokens} modulus={modulus}"):
            pairs = tokens * TOPK
            x = (torch.rand(tokens, K, dtype=torch.float32, device=device) * 0.5 - 0.25).to(torch.bfloat16)
            ids = ((torch.arange(pairs, dtype=torch.int64, device=device) * 37
                    + torch.arange(pairs, dtype=torch.int64, device=device) // 10 * 11) % modulus).to(torch.int32)
            weights = torch.rand(pairs, dtype=torch.float32, device=device) * 0.9 + 0.05
            reference_act = torch.empty(pairs, N, dtype=torch.bfloat16, device=device)
            assert torch.isfinite(x).all() and torch.count_nonzero(x) > 0
            assert torch.isfinite(weights).all() and bool((weights > 0).all())
            moe.nvfp4_gate_up_kernel[(pairs * (N // 32),)](
                x, w13, s13, g13, ids, reference_act, dummy_sorted, dummy_blocks, dummy_count,
                tokens, K=K, N=N, TOPK=TOPK, GSTRIDE=2, BLOCK_N=32, BLOCK_K=128,
                num_warps=4, num_stages=3,
            )

            def reference_down(source):
                target = torch.empty(pairs, K, dtype=torch.bfloat16, device=device)
                moe.nvfp4_down_kernel[(pairs * (K // 32),)](
                    source, w2, s2, g2, weights, ids, target,
                    dummy_sorted, dummy_blocks, dummy_count, tokens,
                    K=K, N=N, TOPK=TOPK, BLOCK_N=32, BLOCK_K=128,
                    num_warps=4, num_stages=3,
                )
                return target

            reference_out = reference_down(reference_act)

            launch(driver, functions, "marlin_moe_align8", (1, 1, 1), 256, 0,
                   [ids, sorted_ids, expert_ids, padded, tokens, MAX_PADDED, MAX_BLOCKS], stream)
            gate_up = torch.empty(pairs, 2 * N, dtype=torch.bfloat16, device=device)
            act = torch.empty(pairs, N, dtype=torch.bfloat16, device=device)
            out = torch.empty(pairs, K, dtype=torch.bfloat16, device=device)
            name, grid, shared = choose(driver, functions, tokens, 2 * N, K, TOPK, sms, max_shared)
            launch(driver, functions, name, (grid, 1, 1),
                   functions[name][0]["num_warps"] * 32, shared,
                   [x, marlin13[0], gate_up, c_tmp, marlin13[0], marlin13[2], marlin13[1],
                    marlin13[2], marlin13[0], sorted_ids, expert_ids, padded, weights,
                    TOPK, 0, tokens, 2 * N, K, locks, 0, 0, 1], stream)
            moe.silu_and_mul_kernel[(pairs,)](gate_up, act, N=N, BLOCK_N=1024,
                                              num_warps=4, num_stages=2)
            name, grid, shared = choose(driver, functions, pairs, K, N, 1, sms, max_shared)
            chained = torch.empty_like(out)
            # Gate down on the reference activation so each projection is checked on its own;
            # the chained output (Marlin act -> Marlin down) is reported, since act rounding
            # differences amplify where the 640-term sums cancel.
            for source, target in ((reference_act, out), (act, chained)):
                launch(driver, functions, name, (grid, 1, 1),
                       functions[name][0]["num_warps"] * 32, shared,
                       [source, marlin2[0], target, c_tmp, marlin2[0], marlin2[2], marlin2[1],
                        marlin2[2], marlin2[0], sorted_ids, expert_ids, padded, weights,
                        1, 1, pairs, K, N, locks, 0, 0, 1], stream)
            torch.cuda.synchronize()
            for label, value in (("reference act", reference_act), ("reference out", reference_out),
                                 ("gate_up", gate_up), ("act", act), ("out", out), ("chained", chained)):
                assert bool(torch.isfinite(value).all()), f"M={tokens} {label}: non-finite"
                assert bool(torch.count_nonzero(value)), f"M={tokens} {label}: trivial zeros"
            baseline = [value.clone() for value in (gate_up, act, chained)]
            launch(driver, functions, "marlin_moe_align8_warp", (1, 1, 1), 256, 0,
                   [ids, sorted_ids, expert_ids, padded, tokens, MAX_PADDED, MAX_BLOCKS], stream)
            name13, grid13, shared13 = choose(driver, functions, tokens, 2 * N, K, TOPK, sms, max_shared)
            for value in (gate_up, act, chained):
                value.fill_(float("nan"))
            launch(driver, functions, name13, (grid13, 1, 1),
                   functions[name13][0]["num_warps"] * 32, shared13,
                   [x, marlin13[0], gate_up, c_tmp, marlin13[0], marlin13[2], marlin13[1],
                    marlin13[2], marlin13[0], sorted_ids, expert_ids, padded, weights,
                    TOPK, 0, tokens, 2 * N, K, locks, 0, 0, 1], stream)
            moe.silu_and_mul_kernel[(pairs,)](gate_up, act, N=N, BLOCK_N=1024, num_warps=4, num_stages=2)
            launch(driver, functions, name, (grid, 1, 1),
                   functions[name][0]["num_warps"] * 32, shared,
                   [act, marlin2[0], chained, c_tmp, marlin2[0], marlin2[2], marlin2[1],
                    marlin2[2], marlin2[0], sorted_ids, expert_ids, padded, weights,
                    1, 1, pairs, K, N, locks, 0, 0, 1], stream)
            torch.cuda.synchronize()
            for label, actual, expected in zip(("gate_up", "act", "chained"), (gate_up, act, chained), baseline):
                assert bool(torch.isfinite(actual).all()), f"M={tokens} warp {label}: non-finite"
                assert bool(torch.count_nonzero(actual)), f"M={tokens} warp {label}: trivial zeros"
                assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), f"M={tokens} warp {label}: bits differ"
            print(f"PASS M={tokens} modulus={modulus} warp alignment preserves Marlin chain bits", flush=True)
            if decode_fused and tokens <= 5:
                check_decode(driver, functions, stream, tokens, modulus, x, ids, weights,
                             marlin13, marlin2, sorted_ids, expert_ids, padded,
                             act, chained, reference_act, reference_out, reference_down, checks)
            drift = (chained.float() - reference_out.float()).abs()
            print(f"INFO M={tokens} chained down: max_abs={drift.max().item():.6g} "
                  f"mean_abs={drift.mean().item():.4g} mean|ref|={reference_out.float().abs().mean().item():.4g}", flush=True)
            for label, actual, expected in (("act", act, reference_act), ("down", out, reference_out)):
                check_close(checks, f"M={tokens} modulus={modulus} {label}", actual, expected)
    checks.finish()


def main():
    global torch
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, default=ROOT / "build/kernels/marlin_moe")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--decode-fused", action="store_true", help="also gate the opt-in M<=5 CUDA chain")
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    torch.cuda.init()
    assert torch.cuda.get_device_capability(args.device) == (8, 0)
    driver = Driver()
    _, functions = driver.modules(args.kernels)
    sms = driver.attribute(args.device, 16)
    max_shared = driver.attribute(args.device, 97)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    if args.decode_fused:
        check_decode_dequant(driver, stream, args.device)
    check_preprocessing(driver, functions, sms, stream, args.device)
    check_align(driver, functions, stream, args.device)
    check_align(driver, functions, stream, args.device, "marlin_moe_align8_warp")
    check_moe(driver, functions, sms, max_shared, stream, args.device, args.decode_fused)
    print("PASS Marlin MoE projection gates M=1..5/40/80 and enabled fused chain/Marlin gates; "
          "full-chain/Triton comparisons are diagnostic", flush=True)


if __name__ == "__main__":
    main()
