#!/usr/bin/env python3
"""SM80 raw-CUDA router_top10 + zero-copy split/MoE kernel verification.

Default mode is a dry run that requires no GPU, writes no files, and prints
the planned verification matrix. Pass --execute --kernels DIR on an SM80 GPU
host to compile/load router_top10.cubin and verify bit-exact ids (<= 1e-6
weights) plus zero-copy strided SiLU, reduce, and split kernels across
M = 1, 5, 20, 40, 80 and tie-break edge cases. Alignment checks cover
8-, 16-, 32-, and 64-row blocks up to M = 4096, plus bit-exact fused
router_top10_align8_fused_e512_k10 verification across M = 0..16.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.router_cuda import (
    ALIGN_FAST_KERNELS,
    CUBIN_NAME,
    FUSED_ROUTER_ALIGN8_KERNEL,
    KERNEL_CONFIGS,
    SOURCE_FILE,
)

TEST_MS = (1, 5, 20, 40, 80)
ALIGN256_TEST_MS = (1, 5, 80, 160, 256)
ALIGN_FAST_TEST_MS = (0, 1, 5, 40, 80, 256, 512, 1024, 2048, 3072, 4096)
FUSED_ROUTER_ALIGN8_TEST_MS = tuple(range(17))
LEGACY_ALIGN_FAST_BLOCKS = (8, 16, 32)
FUSED_MLP_STRIDE = 1800
ODD_STRIDE = 1793
EXPERTS = 512
TOPK = 10
WEIGHT_TOL = 1e-6


def reference_marlin_align8_python(topk_ids: list[int]) -> tuple[list[int], list[int], int]:
    return reference_marlin_align_python(topk_ids, 8)


def reference_marlin_align_python(
    topk_ids: list[int], block_size: int
) -> tuple[list[int], list[int], int]:
    """Stable Marlin MoE alignment with unbounded output capacity."""
    pairs = len(topk_ids)
    by_expert: list[list[int]] = [[] for _ in range(EXPERTS)]
    for pair, expert in enumerate(topk_ids):
        if 0 <= expert < EXPERTS:
            by_expert[expert].append(pair)
    sorted_ids: list[int] = []
    expert_ids: list[int] = []
    for expert, members in enumerate(by_expert):
        if not members:
            continue
        blocks = (len(members) + block_size - 1) // block_size
        sorted_ids.extend(members)
        sorted_ids.extend([pairs] * (blocks * block_size - len(members)))
        expert_ids.extend([expert] * blocks)
    return sorted_ids, expert_ids, len(sorted_ids)


def align_fast_inputs(tokens: int) -> dict[str, list[int]]:
    pairs = tokens * TOPK
    rng = random.Random(42 + tokens)
    uniform = [rng.randrange(EXPERTS) for _ in range(pairs)]
    zipf = rng.choices(range(EXPERTS), weights=[rank**-1.2 for rank in range(1, EXPERTS + 1)], k=pairs)
    invalid = (-1, EXPERTS, 65536, 65536 + EXPERTS - 1, -65536, -(1 << 31), (1 << 31) - 1)
    mixed = uniform.copy()
    for pair in range(0, pairs, 3):
        mixed[pair] = invalid[pair // 3 % len(invalid)]
    return {
        "uniform": uniform,
        "zipf": zipf,
        "one_expert": [EXPERTS - 1] * pairs,
        "mixed_oob": mixed,
        "all_oob": [invalid[pair % len(invalid)] for pair in range(pairs)],
    }


def reference_router_top10_python(logits_row: list[float]) -> tuple[list[int], list[float]]:
    """Exact pure-Python reference matching Triton router_top10_kernel semantics."""
    assert len(logits_row) == EXPERTS
    max_val = max(logits_row)
    exps = [math.exp(v - max_val) for v in logits_row]
    total = sum(exps)
    if not math.isfinite(total) or not (total > 0.0):
        return list(range(TOPK)), [float("nan")] * TOPK
    probs = [e / total for e in exps]
    selected = [False] * EXPERTS
    ids: list[int] = []
    picked: list[float] = []
    for _ in range(TOPK):
        best_val = -1.0
        best_idx = EXPERTS
        for idx, p in enumerate(probs):
            if not selected[idx] and p > best_val:
                best_val = p
                best_idx = idx
        selected[best_idx] = True
        ids.append(best_idx)
        picked.append(best_val)
    picked_sum = sum(picked)
    if not math.isfinite(picked_sum) or not (picked_sum > 0.0):
        return list(range(TOPK)), [float("nan")] * TOPK
    weights = [p / picked_sum for p in picked]
    return ids, weights


def dry_run_plan(kernels_dir: Path | None) -> dict[str, Any]:
    return {
        "mode": "dry-run",
        "source": str(SOURCE_FILE),
        "cubin": CUBIN_NAME,
        "kernels_dir": str(kernels_dir) if kernels_dir is not None else None,
        "kernels": [name for name, *_ in KERNEL_CONFIGS],
        "m_values": list(TEST_MS),
        "align256_m_values": list(ALIGN256_TEST_MS),
        "align_fast_m_values": list(ALIGN_FAST_TEST_MS),
        "align_fast_block_sizes": list(ALIGN_FAST_KERNELS),
        "fused_router_align8_m_values": list(FUSED_ROUTER_ALIGN8_TEST_MS),
        "strides": {
            "router_top10_cuda": [EXPERTS, FUSED_MLP_STRIDE, ODD_STRIDE],
            FUSED_ROUTER_ALIGN8_KERNEL: [EXPERTS, FUSED_MLP_STRIDE, ODD_STRIDE],
            "silu_and_mul_strided_bf16": [1280, FUSED_MLP_STRIDE, ODD_STRIDE],
            "moe_reduce_shared_gate_strided_bf16": [1, FUSED_MLP_STRIDE, ODD_STRIDE],
        },
        "tie_cases": [
            "all_zeros",
            "twelve_way_cross_lane_tie",
            "intra_lane_stride32_tie",
            "large_positive_and_underflow_tail_tie",
        ],
        "non_finite_cases": [
            "single_nan_lane0",
            "single_nan",
            "single_pos_inf",
            "all_neg_inf",
        ],
        "weight_tolerance": WEIGHT_TOL,
    }


class Driver:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.check(self.lib.cuInit(0))
        self.lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self.lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            *([ctypes.c_uint] * 7),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]

    @staticmethod
    def check(result: int) -> None:
        if result:
            raise RuntimeError(f"CUDA driver error {result}")

    def load_pack(self, directory: Path) -> dict[str, tuple[dict[str, Any], ctypes.c_void_p]]:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != "sm80-cuda-kernels/v1":
            raise RuntimeError(f"unexpected manifest format: {manifest.get('format')}")
        digests: dict[str, str] = {}
        modules: dict[str, ctypes.c_void_p] = {}
        functions: dict[str, tuple[dict[str, Any], ctypes.c_void_p]] = {}
        for spec in manifest["kernels"]:
            cubin_name = spec["cubin"]
            if cubin_name not in modules:
                image = (directory / cubin_name).read_bytes()
                actual = hashlib.sha256(image).hexdigest()
                digests[cubin_name] = actual
                if actual != spec["sha256"]:
                    raise RuntimeError(f"SHA-256 mismatch for {spec['name']} ({cubin_name})")
                module = ctypes.c_void_p()
                buf = ctypes.create_string_buffer(image)
                self.check(self.lib.cuModuleLoadData(ctypes.byref(module), buf))
                modules[cubin_name] = module
            elif digests[cubin_name] != spec["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch for {spec['name']} ({cubin_name})")
            fn = ctypes.c_void_p()
            self.check(
                self.lib.cuModuleGetFunction(
                    ctypes.byref(fn), modules[cubin_name], spec["entry_symbol"].encode()
                )
            )
            functions[spec["name"]] = (spec, fn)
        return functions

    def launch(
        self,
        entry: tuple[dict[str, Any], ctypes.c_void_p],
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        shared: int,
        arguments: list[Any],
        stream: int,
    ) -> None:
        import torch

        spec, fn = entry
        assert len(arguments) == len(spec["arguments"])
        values = []
        for value, arg in zip(arguments, spec["arguments"], strict=True):
            if arg["type"].startswith("*"):
                ptr = value.data_ptr() if isinstance(value, torch.Tensor) else int(value)
                values.append(ctypes.c_uint64(ptr))
            elif arg["type"] == "i32":
                values.append(ctypes.c_int32(int(value)))
            else:
                raise RuntimeError(f"unsupported arg type {arg['type']}")
        pointers = (ctypes.c_void_p * len(values))(*[ctypes.addressof(v) for v in values])
        self.check(self.lib.cuLaunchKernel(fn, *grid, *block, shared, stream, pointers, None))


def execute_device_checks(kernels_dir: Path) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("--execute requires a CUDA GPU")
    device = torch.device("cuda")
    torch.cuda.init()
    stream = torch.cuda.current_stream(device).cuda_stream

    driver = Driver()
    functions = driver.load_pack(kernels_dir)

    def reference_router_torch(logits_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits_f32 = logits_bf16.float()
        probs = torch.softmax(logits_f32, dim=-1)
        m = probs.shape[0]
        ids_out = torch.empty((m, TOPK), dtype=torch.int32, device=device)
        weights_out = torch.empty((m, TOPK), dtype=torch.float32, device=device)
        # Exact tie-breaking: lower expert index wins.
        selected = torch.zeros_like(probs, dtype=torch.bool)
        arange = torch.arange(EXPERTS, device=device, dtype=torch.int32)[None, :]
        picked_probs = torch.empty((m, TOPK), dtype=torch.float32, device=device)
        for rank in range(TOPK):
            cand = torch.where(selected, torch.full_like(probs, -1.0), probs)
            best = cand.max(dim=-1, keepdim=True).values
            expert = torch.where(cand == best, arange, torch.full_like(arange, EXPERTS)).min(dim=-1).values
            selected.scatter_(1, expert[:, None].long(), True)
            ids_out[:, rank] = expert
            picked_probs[:, rank] = probs.gather(1, expert[:, None].long()).squeeze(1)
        weights_out.copy_(picked_probs / picked_probs.sum(dim=-1, keepdim=True))
        return ids_out, weights_out

    def run_router_cuda(tensor: torch.Tensor, stride: int, m: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids = torch.empty((m, TOPK), dtype=torch.int32, device=device)
        weights = torch.empty((m, TOPK), dtype=torch.float32, device=device)
        driver.launch(
            functions["router_top10_cuda"],
            ((m + 3) // 4, 1, 1),
            (128, 1, 1),
            0,
            [tensor, ids, weights, stride, m],
            stream,
        )
        torch.cuda.synchronize(device)
        return ids, weights

    gen = torch.Generator(device=device)
    gen.manual_seed(20261119)
    max_weight_diff = 0.0

    # 1. Random inputs across M = 1, 5, 20, 40, 80 (both contiguous and strided 1793).
    for m in TEST_MS:
        logits = torch.randn((m, EXPERTS), dtype=torch.bfloat16, device=device, generator=gen) * 3.0
        ref_ids, ref_w = reference_router_torch(logits)
        got_ids, got_w = run_router_cuda(logits, EXPERTS, m)
        assert torch.equal(got_ids, ref_ids), f"M={m} contiguous ids mismatch"
        diff = (got_w - ref_w).abs().max().item()
        max_weight_diff = max(max_weight_diff, diff)
        assert diff <= WEIGHT_TOL, f"M={m} contiguous weight diff {diff}"

        for stride in (FUSED_MLP_STRIDE, ODD_STRIDE):
            fused = torch.randn((m, stride), dtype=torch.bfloat16, device=device, generator=gen)
            fused[:, :EXPERTS] = logits
            got_ids_s, got_w_s = run_router_cuda(fused, stride, m)
            assert torch.equal(got_ids_s, ref_ids), f"M={m} stride={stride} ids mismatch"
            diff_s = (got_w_s - ref_w).abs().max().item()
            max_weight_diff = max(max_weight_diff, diff_s)
            assert diff_s <= WEIGHT_TOL, f"M={m} stride={stride} weight diff {diff_s}"

    # 2. Tie-break edge cases (4 rows packed together).
    tie_logits = torch.full((4, EXPERTS), -2.0, dtype=torch.bfloat16, device=device)
    tie_logits[0].zero_()
    for idx in (3, 7, 19, 35, 67, 100, 131, 200, 300, 400, 450, 511):
        tie_logits[1, idx] = 5.0
    for k in range(16):
        tie_logits[2, 5 + 32 * k] = 4.0
    tie_logits[3].fill_(-100.0)
    tie_logits[3, 257] = 100.0
    ref_ids, ref_w = reference_router_torch(tie_logits)
    got_ids, got_w = run_router_cuda(tie_logits, EXPERTS, 4)
    assert torch.equal(got_ids, ref_ids), f"tie ids mismatch: {got_ids} vs {ref_ids}"
    diff_t = (got_w - ref_w).abs().max().item()
    max_weight_diff = max(max_weight_diff, diff_t)
    assert diff_t <= WEIGHT_TOL, f"tie weight diff {diff_t}"

    # 2b. Non-finite edge cases: NaN (at index 0 and mid-row), +Inf, and all -Inf.
    # Must emit safe in-bounds expert IDs (0..9, all < 512) and NaN weights.
    non_finite = torch.randn((4, EXPERTS), dtype=torch.bfloat16, device=device, generator=gen)
    non_finite[0, 0] = float("nan")
    non_finite[1, 17] = float("nan")
    non_finite[2, 300] = float("inf")
    non_finite[3].fill_(float("-inf"))
    expected_nf_ids = (
        torch.arange(TOPK, dtype=torch.int32, device=device).unsqueeze(0).expand(4, TOPK)
    )
    for stride in (EXPERTS, FUSED_MLP_STRIDE, ODD_STRIDE):
        if stride == EXPERTS:
            inp_nf = non_finite
        else:
            inp_nf = torch.randn((4, stride), dtype=torch.bfloat16, device=device, generator=gen)
            inp_nf[:, :EXPERTS] = non_finite
        got_ids_nf, got_w_nf = run_router_cuda(inp_nf, stride, 4)
        assert ((got_ids_nf >= 0) & (got_ids_nf < EXPERTS)).all(), (
            f"non-finite stride={stride} out-of-bounds ids: {got_ids_nf}"
        )
        assert torch.equal(got_ids_nf, expected_nf_ids), (
            f"non-finite stride={stride} expected ids 0..9, got {got_ids_nf}"
        )
        assert torch.isnan(got_w_nf).all(), (
            f"non-finite stride={stride} expected NaN weights, got {got_w_nf}"
        )

    # 3. Strided silu_and_mul, moe_reduce_shared_gate, split_ba, split_hc_down.
    for m in TEST_MS:
        out_silu = torch.empty((m, 640), dtype=torch.bfloat16, device=device)
        for stride in (1280, FUSED_MLP_STRIDE, ODD_STRIDE):
            offset = 0 if stride == 1280 else 512
            src_silu = torch.randn((m, stride), dtype=torch.bfloat16, device=device, generator=gen)
            driver.launch(
                functions["silu_and_mul_strided_bf16"],
                (m, 5, 1),
                (128, 1, 1),
                0,
                [src_silu.data_ptr() + offset * 2, out_silu, stride, m],
                stream,
            )
            gate = src_silu[:, offset : offset + 640].float()
            up = src_silu[:, offset + 640 : offset + 1280].float()
            ref_silu = (gate * torch.sigmoid(gate) * up).to(torch.bfloat16)
            torch.cuda.synchronize(device)
            assert torch.allclose(out_silu.float(), ref_silu.float(), atol=1e-2, rtol=1e-2), (
                f"silu M={m} stride={stride}"
            )

        partial = torch.randn((m, TOPK, 2560), dtype=torch.bfloat16, device=device, generator=gen)
        shared = torch.randn((m, 2560), dtype=torch.bfloat16, device=device, generator=gen)
        out_red = torch.empty((m, 2560), dtype=torch.bfloat16, device=device)
        ref_acc = torch.zeros((m, 2560), dtype=torch.float32, device=device)
        for rank in range(TOPK):
            ref_acc = ref_acc + partial[:, rank, :].float()
        for stride in (1, FUSED_MLP_STRIDE, ODD_STRIDE):
            offset = 0 if stride == 1 else 1792
            gate_buf = torch.randn((m, stride), dtype=torch.bfloat16, device=device, generator=gen)
            driver.launch(
                functions["moe_reduce_shared_gate_strided_bf16"],
                (m, 10, 1),
                (128, 1, 1),
                0,
                [partial, shared, gate_buf.data_ptr() + offset * 2, out_red, stride, m],
                stream,
            )
            ref_red = (
                ref_acc + shared.float() * torch.sigmoid(gate_buf[:, offset : offset + 1].float())
            ).to(torch.bfloat16)
            torch.cuda.synchronize(device)
            assert torch.allclose(out_red.float(), ref_red.float(), atol=1e-2, rtol=1e-2), (
                f"reduce M={m} stride={stride}"
            )

        ba = torch.randn((m, 96), dtype=torch.bfloat16, device=device, generator=gen)
        a_out = torch.empty((m, 48), dtype=torch.bfloat16, device=device)
        b_out = torch.empty((m, 48), dtype=torch.bfloat16, device=device)
        driver.launch(
            functions["split_ba_bf16"],
            ((m + 3) // 4, 1, 1),
            (128, 1, 1),
            0,
            [ba, a_out, b_out, m],
            stream,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(a_out, ba[:, 48:96]), f"split_ba a M={m}"
        assert torch.equal(b_out, ba[:, 0:48]), f"split_ba b M={m}"

        down = torch.randn((m, 336), dtype=torch.bfloat16, device=device, generator=gen)
        lowrank = torch.empty((m, 320), dtype=torch.bfloat16, device=device)
        injection = torch.empty((m, 4), dtype=torch.bfloat16, device=device)
        driver.launch(
            functions["split_hc_down_bf16"],
            (m, 1, 1),
            (128, 1, 1),
            0,
            [down, lowrank, injection, m],
            stream,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(lowrank, down[:, :320]), f"split_hc_down lowrank M={m}"
        assert torch.equal(injection, down[:, 320:324]), f"split_hc_down injection M={m}"

    # 4. marlin_moe_align8_chunk256 exact parity vs CPU reference across M = 1, 5, 80, 160, 256.
    if "marlin_moe_align8_chunk256" in functions:
        for m in ALIGN256_TEST_MS:
            pairs = m * TOPK
            max_padded = pairs + EXPERTS * 7
            max_blocks = max_padded // 8
            patterns = [
                torch.randint(0, EXPERTS, (pairs,), dtype=torch.int32, device=device, generator=gen),
                torch.full((pairs,), EXPERTS - 1, dtype=torch.int32, device=device),
                (torch.arange(pairs, dtype=torch.int32, device=device) % 4),
            ]
            for p_idx, topk_ids in enumerate(patterns):
                ref_sorted, ref_experts, ref_total = reference_marlin_align8_python(
                    topk_ids.cpu().tolist()
                )
                sorted_ids = torch.full((max_padded,), -777, dtype=torch.int32, device=device)
                expert_ids = torch.full((max_blocks,), -777, dtype=torch.int32, device=device)
                total_buf = torch.full((1,), -777, dtype=torch.int32, device=device)
                driver.launch(
                    functions["marlin_moe_align8_chunk256"],
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    [topk_ids, sorted_ids, expert_ids, total_buf, m, max_padded, max_blocks],
                    stream,
                )
                torch.cuda.synchronize(device)
                got_total = int(total_buf.item())
                assert got_total == ref_total, (
                    f"align8_chunk256 M={m} pat={p_idx} total {got_total} != {ref_total}"
                )
                assert sorted_ids[:got_total].cpu().tolist() == ref_sorted, (
                    f"align8_chunk256 M={m} pat={p_idx} sorted_ids mismatch"
                )
                assert expert_ids[: got_total // 8].cpu().tolist() == ref_experts, (
                    f"align8_chunk256 M={m} pat={p_idx} expert_ids mismatch"
                )

    fast_present = {block: name for block, name in ALIGN_FAST_KERNELS.items() if name in functions}
    legacy_fast_blocks = set(LEGACY_ALIGN_FAST_BLOCKS)
    all_fast_blocks = set(ALIGN_FAST_KERNELS)
    if fast_present and set(fast_present) not in (legacy_fast_blocks, all_fast_blocks):
        missing = sorted(set(ALIGN_FAST_KERNELS.values()) - set(fast_present.values()))
        raise AssertionError(
            f"incomplete fast MoE align kernel set in router_cuda: missing {missing}"
        )

    align_fast_cases = 0
    align_fast_tested_ms: set[int] = set()
    guard = -777
    if fast_present:
        max_tokens_by_block = {
            block: int(functions[name][0]["constexprs"]["MAX_TOKENS"])
            for block, name in fast_present.items()
        }
        max_supported = max(max_tokens_by_block.values())
        for m in ALIGN_FAST_TEST_MS:
            if m > max_supported:
                continue
            for pattern, ids in align_fast_inputs(m).items():
                topk_ids = torch.tensor(ids, dtype=torch.int32, device=device)
                for block_size, name in fast_present.items():
                    if m > max_tokens_by_block[block_size]:
                        continue
                    align_fast_tested_ms.add(m)
                    ref_sorted, ref_experts, ref_total = reference_marlin_align_python(ids, block_size)
                    spec, _ = functions[name]
                    for exact in (True, False):
                        max_padded = ref_total if exact else len(ids) + EXPERTS * (block_size - 1)
                        max_blocks = len(ref_experts) if exact else max_padded // block_size + 1
                        # Exercise scalar head/tail as well as aligned int4 stores.
                        head = int(exact)
                        sorted_buf = torch.full((head + max_padded + 1,), guard, dtype=torch.int32, device=device)
                        expert_ids = torch.full((max_blocks + 1,), guard, dtype=torch.int32, device=device)
                        total_buf = torch.full((1,), guard, dtype=torch.int32, device=device)
                        driver.launch(
                            functions[name],
                            (1, 1, 1),
                            (spec["num_warps"] * 32, 1, 1),
                            spec["shared_memory_bytes"],
                            [topk_ids, sorted_buf[head:], expert_ids, total_buf, m, max_padded, max_blocks],
                            stream,
                        )
                        torch.cuda.synchronize(device)
                        case = f"{name} M={m} {pattern} exact_capacity={exact}"
                        assert total_buf.item() == ref_total, f"{case} total mismatch"
                        assert sorted_buf.cpu().tolist() == (
                            [guard] * head + ref_sorted + [guard] * (max_padded - ref_total + 1)
                        ), f"{case} sorted ids or guard mismatch"
                        assert expert_ids.cpu().tolist() == (
                            ref_experts + [-1] * (max_blocks - len(ref_experts)) + [guard]
                        ), f"{case} expert ids, unused sentinel, or guard mismatch"
                        align_fast_cases += 1

    fused_cases = 0
    fused_present = FUSED_ROUTER_ALIGN8_KERNEL in functions
    if fused_present:
        fused_spec, _ = functions[FUSED_ROUTER_ALIGN8_KERNEL]
        align8_name = ALIGN_FAST_KERNELS[8]
        assert align8_name in functions, (
            f"{FUSED_ROUTER_ALIGN8_KERNEL} requires {align8_name} in the same pack"
        )
        align8_spec, _ = functions[align8_name]

        def check_fused_parity(
            label: str, logits_in: torch.Tensor, stride: int, m: int
        ) -> None:
            nonlocal fused_cases
            if m == 0:
                max_padded = 0
                max_blocks = 4
                ids_buf = torch.empty((0, TOPK), dtype=torch.int32, device=device)
                w_buf = torch.empty((0, TOPK), dtype=torch.float32, device=device)
                sorted_buf = torch.full((2,), guard, dtype=torch.int32, device=device)
                expert_buf = torch.full((max_blocks + 1,), guard, dtype=torch.int32, device=device)
                total_buf = torch.full((1,), guard, dtype=torch.int32, device=device)
                driver.launch(
                    functions[FUSED_ROUTER_ALIGN8_KERNEL],
                    (1, 1, 1),
                    (fused_spec["num_warps"] * 32, 1, 1),
                    fused_spec["shared_memory_bytes"],
                    [
                        logits_in,
                        ids_buf,
                        w_buf,
                        sorted_buf[1:],
                        expert_buf,
                        total_buf,
                        stride,
                        0,
                        max_padded,
                        max_blocks,
                    ],
                    stream,
                )
                torch.cuda.synchronize(device)
                assert total_buf.item() == 0, f"{label} M=0 total mismatch"
                assert sorted_buf.cpu().tolist() == [guard, guard], f"{label} M=0 sorted guard mismatch"
                assert expert_buf.cpu().tolist() == [-1] * max_blocks + [guard], (
                    f"{label} M=0 expert_ids mismatch"
                )
                fused_cases += 1
                return

            ref_ids, ref_w = run_router_cuda(logits_in, stride, m)
            pairs = m * TOPK
            ref_max_padded = pairs + EXPERTS * 7
            ref_max_blocks = ref_max_padded // 8 + 1
            ref_sorted = torch.full((ref_max_padded,), guard, dtype=torch.int32, device=device)
            ref_experts = torch.full((ref_max_blocks,), guard, dtype=torch.int32, device=device)
            ref_total_buf = torch.full((1,), guard, dtype=torch.int32, device=device)
            driver.launch(
                functions[align8_name],
                (1, 1, 1),
                (align8_spec["num_warps"] * 32, 1, 1),
                align8_spec["shared_memory_bytes"],
                [ref_ids, ref_sorted, ref_experts, ref_total_buf, m, ref_max_padded, ref_max_blocks],
                stream,
            )
            torch.cuda.synchronize(device)
            ref_total = int(ref_total_buf.item())
            ref_m_blocks = ref_total // 8

            for exact in (True, False):
                max_padded = ref_total if exact else ref_max_padded
                max_blocks = ref_m_blocks if exact else ref_max_blocks
                head = int(exact)
                got_ids = torch.full((m, TOPK), guard, dtype=torch.int32, device=device)
                got_w = torch.full((m, TOPK), -123.0, dtype=torch.float32, device=device)
                got_sorted = torch.full((head + max_padded + 1,), guard, dtype=torch.int32, device=device)
                got_experts = torch.full((max_blocks + 1,), guard, dtype=torch.int32, device=device)
                got_total = torch.full((1,), guard, dtype=torch.int32, device=device)
                driver.launch(
                    functions[FUSED_ROUTER_ALIGN8_KERNEL],
                    (1, 1, 1),
                    (fused_spec["num_warps"] * 32, 1, 1),
                    fused_spec["shared_memory_bytes"],
                    [
                        logits_in,
                        got_ids,
                        got_w,
                        got_sorted[head:],
                        got_experts,
                        got_total,
                        stride,
                        m,
                        max_padded,
                        max_blocks,
                    ],
                    stream,
                )
                torch.cuda.synchronize(device)
                case = f"{FUSED_ROUTER_ALIGN8_KERNEL} {label} M={m} stride={stride} exact={exact}"
                assert torch.equal(got_ids, ref_ids), f"{case} topk_ids mismatch"
                assert torch.equal(got_w.view(torch.int32), ref_w.view(torch.int32)), (
                    f"{case} topk_weights bit-exact mismatch"
                )
                assert int(got_total.item()) == ref_total, f"{case} total_tokens_post_pad mismatch"
                assert torch.equal(got_sorted[:head], torch.full((head,), guard, dtype=torch.int32, device=device)), (
                    f"{case} sorted_token_ids leading guard overwritten"
                )
                assert torch.equal(got_sorted[head : head + ref_total], ref_sorted[:ref_total]), (
                    f"{case} sorted_token_ids mismatch"
                )
                assert torch.equal(
                    got_sorted[head + ref_total :],
                    torch.full((max_padded - ref_total + 1,), guard, dtype=torch.int32, device=device),
                ), f"{case} sorted_token_ids trailing guard overwritten"
                assert torch.equal(got_experts[:ref_m_blocks], ref_experts[:ref_m_blocks]), (
                    f"{case} expert_ids mismatch"
                )
                assert torch.equal(
                    got_experts[ref_m_blocks:max_blocks],
                    torch.full((max_blocks - ref_m_blocks,), -1, dtype=torch.int32, device=device),
                ), f"{case} expert_ids unused tail not -1"
                assert int(got_experts[max_blocks].item()) == guard, (
                    f"{case} expert_ids trailing guard overwritten"
                )
                fused_cases += 1

        for m in FUSED_ROUTER_ALIGN8_TEST_MS:
            if m == 0:
                empty_logits = torch.empty((0, EXPERTS), dtype=torch.bfloat16, device=device)
                check_fused_parity("empty", empty_logits, EXPERTS, 0)
                continue
            logits = torch.randn((m, EXPERTS), dtype=torch.bfloat16, device=device, generator=gen) * 3.0
            check_fused_parity("random", logits, EXPERTS, m)
            for stride in (FUSED_MLP_STRIDE, ODD_STRIDE):
                strided = torch.randn((m, stride), dtype=torch.bfloat16, device=device, generator=gen)
                strided[:, :EXPERTS] = logits
                check_fused_parity("random", strided, stride, m)

        # Duplicate experts across tokens (M=9 -> count=9 spans 2 M=8 blocks; M=16 -> count=16 fills 2 M=8 blocks).
        base_row = torch.randn((1, EXPERTS), dtype=torch.bfloat16, device=device, generator=gen) * 3.0
        for dup_m in (9, 16):
            dup_logits = base_row.expand(dup_m, EXPERTS).contiguous()
            check_fused_parity("duplicate_experts", dup_logits, EXPERTS, dup_m)
            dup_strided = torch.randn((dup_m, ODD_STRIDE), dtype=torch.bfloat16, device=device, generator=gen)
            dup_strided[:, :EXPERTS] = dup_logits
            check_fused_parity("duplicate_experts", dup_strided, ODD_STRIDE, dup_m)

        # Tied logits and NaN/Inf logits (contiguous and strided).
        for label, edge_logits in (("ties", tie_logits), ("non_finite", non_finite)):
            check_fused_parity(label, edge_logits, EXPERTS, edge_logits.shape[0])
            for stride in (FUSED_MLP_STRIDE, ODD_STRIDE):
                edge_strided = torch.randn(
                    (edge_logits.shape[0], stride), dtype=torch.bfloat16, device=device, generator=gen
                )
                edge_strided[:, :EXPERTS] = edge_logits
                check_fused_parity(label, edge_strided, stride, edge_logits.shape[0])

        # Mixed finite + tied + non-finite packed into M=16.
        mixed16 = torch.randn((16, EXPERTS), dtype=torch.bfloat16, device=device, generator=gen) * 2.5
        mixed16[0:4] = tie_logits
        mixed16[4:8] = non_finite
        mixed16[8:12] = base_row
        check_fused_parity("mixed16", mixed16, EXPERTS, 16)

    return {
        "mode": "execute",
        "status": "PASS",
        "m_values": list(TEST_MS),
        "align256_m_values": list(ALIGN256_TEST_MS),
        "align_fast_m_values": sorted(align_fast_tested_ms),
        "align_fast_block_sizes": sorted(fast_present),
        "align_fast_cases": align_fast_cases,
        "fused_router_align8_m_values": list(FUSED_ROUTER_ALIGN8_TEST_MS) if fused_present else [],
        "fused_router_align8_cases": fused_cases,
        "max_router_weight_diff": max_weight_diff,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, help="directory built by build_kernels.py --set router_cuda")
    parser.add_argument("--execute", action="store_true", help="run live SM80 CUDA device checks (default: dry run)")
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps(dry_run_plan(args.kernels), indent=2, sort_keys=True))
        return 0
    if args.kernels is None:
        parser.error("--execute requires --kernels DIR")
    result = execute_device_checks(args.kernels)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
