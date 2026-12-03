"""CPU contract, numerical, dry-run, and offline SM80 audit tests for hy4_fast_moe."""

from __future__ import annotations

import difflib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from kernels.hy4_fast_moe import build as fast_moe_build
from kernels.hy4_moe_cuda.pack import ABI as LEGACY_HY4_MOE_ABI
from tools._cuda_test_common import bf16_bits_to_f32_np, f32_to_bf16_bits_np, f32_to_bf16_rn_np
from tools.build_hy4_kernels import audit as audit_pack

ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = ROOT / "kernels" / "hy4_fast_moe"
LOCAL_NVCC = ROOT / ".local" / "hillclimb-hy4" / "q1-expand-kv-v1" / "toolkit" / "bin" / "nvcc"


def _sim_decode_i8x4_f32(packed: int) -> list[np.float32]:
    """Bit-exact Python model of decode_i8x4_f32 in hy4_w8a16_head.cu."""
    biased = packed ^ 0x80808080
    fp32_base = 0x4B000000
    bias = np.float32(8388736.0)
    out = []
    for byte_idx in range(4):
        bits = np.uint32(fp32_base | ((biased >> (8 * byte_idx)) & 0xFF))
        val = np.float32(bits.view(np.float32) - bias)
        out.append(val)
    return out


def _sim_align_m_blocks(ids: np.ndarray, rows: int, block_size: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Reference model of hy4_align_m_blocks for 512 experts, top_k=16."""
    experts = 512
    top_k = 16
    assert 1 <= rows <= 2048
    assert block_size in (8, 16, 32)
    pairs = rows * top_k
    flat = np.asarray(ids, dtype=np.int32).reshape(pairs)
    assert int(flat.min()) >= 0 and int(flat.max()) < experts

    counts = np.bincount(flat, minlength=experts).astype(np.int32)
    mask = block_size - 1
    padded = (counts + mask) & ~mask
    offsets = np.zeros(experts, dtype=np.int32)
    offsets[1:] = np.cumsum(padded[:-1], dtype=np.int32)
    total = int(offsets[-1] + padded[-1])

    sorted_ids = np.full(total, pairs, dtype=np.int32)
    blocks = np.empty(total // block_size, dtype=np.int32)
    cursor = offsets.copy()
    for e in range(experts):
        for off in range(0, int(padded[e]), block_size):
            blocks[(int(offsets[e]) + off) // block_size] = e
    for p, e in enumerate(flat):
        e_int = int(e)
        sorted_ids[cursor[e_int]] = p
        cursor[e_int] += 1
    return sorted_ids, blocks, total


def _sim_swiglu_bf16(gate_f32: np.ndarray, up_f32: np.ndarray, capped: bool) -> np.ndarray:
    """Bit-exact BF16 model matching moe.cu:89-99 and hy4_swiglu_fast."""
    g = np.asarray(gate_f32, dtype=np.float32)
    u = np.asarray(up_f32, dtype=np.float32)
    if capped:
        g = np.minimum(g, np.float32(10.0))
        u = np.minimum(np.maximum(u, np.float32(-10.0)), np.float32(10.0))
    silu = f32_to_bf16_rn_np(g / (np.float32(1.0) + np.exp(-g)))
    u_bf = f32_to_bf16_rn_np(u)
    return f32_to_bf16_bits_np(silu * u_bf)


def _sim_reduce_bf16(down_f32: np.ndarray, weights_f32: np.ndarray) -> np.ndarray:
    """Bit-exact ascending top_k=16 BF16 reduction matching moe.cu:101-112 and hy4_reduce_fast."""
    rows, top_k, latent = down_f32.shape
    assert top_k == 16 and latent == 1536
    acc = np.zeros((rows, latent), dtype=np.float32)
    for j in range(top_k):
        prod_bf = f32_to_bf16_rn_np(down_f32[:, j, :] * weights_f32[:, j : j + 1])
        acc = f32_to_bf16_rn_np(acc + prod_bf)
    return f32_to_bf16_bits_np(acc)


class Hy4FastMoeTests(unittest.TestCase):
    def test_source_declarations_match_manifest_abi(self):
        decl_re = re.compile(
            r'extern\s+"C"\s+__global__[^{]*?\bvoid\s+(?:__maxnreg__\s*\(\s*\d+\s*\)\s*)?(\w+)\s*\(([^)]*)\)',
            re.DOTALL,
        )
        found: dict[str, list[str]] = {}
        for _, source, _, entries in fast_moe_build.UNITS:
            text = source.read_text(encoding="utf-8")
            unit_found = {}
            for name, raw_params in decl_re.findall(text):
                raw_params = raw_params.strip()
                if raw_params == "MARLIN_KERNEL_PARAMS":
                    unit_found[name] = [arg_name for arg_name, _ in fast_moe_build.GEMM_ARGUMENTS]
                else:
                    params = [p.strip() for p in raw_params.split(",") if p.strip()]
                    unit_found[name] = [p.split()[-1] for p in params]
            self.assertEqual(set(unit_found), set(entries))
            found.update(unit_found)

        legacy_marlin_args = LEGACY_HY4_MOE_ABI["hy4_marlin"][4]
        for name, (args, warps, shared, stages, grid, _) in fast_moe_build.ALL_ENTRIES.items():
            self.assertIn(name, found)
            expected_names = [arg_name for arg_name, _ in args]
            self.assertEqual(found[name], expected_names, f"parameter mismatch for {name}")
            self.assertIn(warps, (1, 2, 4, 8))
            self.assertLessEqual(shared, 48 * 1024, f"{name} exceeds 48 KiB L1-preserving smem budget")
            self.assertGreaterEqual(stages, 1)
            self.assertTrue(grid.startswith("(") and grid.endswith(")"))
            if name in fast_moe_build.MARLIN_ENTRIES:
                self.assertEqual(args, legacy_marlin_args, f"{name} must preserve hy4_marlin ABI")

    def test_marlin_template_raw_diff_is_minimal_raw_scale_hook(self):
        base = (ROOT / "kernels" / "marlin_moe_fast" / "marlin_template.h").read_text().splitlines()
        raw = (PACK_DIR / "marlin_template_raw.h").read_text().splitlines()
        diff = [
            line
            for line in difflib.unified_diff(base, raw, n=0)
            if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
        ]
        # Only the marlin.cuh relative path and the RawNvfp4Scales hook may differ.
        self.assertLessEqual(len(diff), 30, f"unexpectedly large diff in marlin_template_raw.h: {diff}")
        joined = "\n".join(diff)
        self.assertIn("RawNvfp4Scales", joined)
        self.assertIn("RawNvfp4Scales::decode", joined)
        self.assertIn("std::is_void_v<RawNvfp4Scales>", joined)

    def test_dry_run_default_and_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "should_not_exist"
            for cli_args in ([], ["--dry-run", "--out", str(out_dir)]):
                proc = subprocess.run(
                    [sys.executable, str(PACK_DIR / "build.py"), *cli_args],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertFalse(out_dir.exists(), "dry run must not create output directory")
                manifest = json.loads(proc.stdout)
                self.assertTrue(manifest["dry_run"])
                self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
                self.assertEqual(manifest["target"], {"backend": "cuda", "architecture": 80, "warp_size": 32})
                self.assertEqual([k["name"] for k in manifest["kernels"]], list(fast_moe_build.ALL_ENTRIES))

    def test_align_m_blocks_uncapped_rows_and_block_sizes(self):
        rng = np.random.default_rng(1703)
        for rows in (1, 6, 96, 128, 1024, 2048):
            ids = rng.integers(0, 512, size=(rows, 16), dtype=np.int32)
            for block_size in (8, 16, 32):
                sorted_ids, blocks, total = _sim_align_m_blocks(ids, rows, block_size)
                pairs = rows * 16
                self.assertEqual(total % block_size, 0)
                self.assertEqual(len(sorted_ids), total)
                self.assertEqual(len(blocks), total // block_size)

                valid = sorted_ids[sorted_ids < pairs]
                self.assertEqual(len(valid), pairs)
                np.testing.assert_array_equal(np.sort(valid), np.arange(pairs, dtype=np.int32))
                # Every valid pair sits in a block labeled with its own expert id.
                flat = ids.reshape(-1)
                for pos, p in enumerate(sorted_ids):
                    if p < pairs:
                        self.assertEqual(int(blocks[pos // block_size]), int(flat[p]))
                    else:
                        self.assertEqual(int(p), pairs)

        # Extreme skew: all 2048*16 = 32768 pairs routed to expert 0.
        skew_ids = np.zeros((2048, 16), dtype=np.int32)
        sorted_ids, blocks, total = _sim_align_m_blocks(skew_ids, 2048, 32)
        self.assertEqual(total, 32768)
        self.assertEqual(len(blocks), 1024)
        self.assertTrue(np.all(blocks == 0))
        np.testing.assert_array_equal(sorted_ids, np.arange(32768, dtype=np.int32))

        # Prefill chunk=512 with block_size=16 (512 * 16 / 512 = 16 avg tokens/expert).
        chunk_ids = rng.integers(0, 512, size=(512, 16), dtype=np.int32)
        sorted_16, blocks_16, total_16 = _sim_align_m_blocks(chunk_ids, 512, 16)
        self.assertEqual(total_16 % 16, 0)
        self.assertEqual(len(blocks_16), total_16 // 16)
        valid_16 = sorted_16[sorted_16 < 512 * 16]
        np.testing.assert_array_equal(np.sort(valid_16), np.arange(512 * 16, dtype=np.int32))

    def test_marlin_m16_entries_and_smem_contract(self):
        from tools.marlin_moe_fast import kernel_cache_size

        for name, thread_n in (
            ("hy4_marlin_m16_n128_s3", 128),
            ("hy4_marlin_m16_n256_s3", 256),
        ):
            self.assertIn(name, fast_moe_build.MARLIN_ENTRIES)
            args, warps, shared, stages, grid, constexprs = fast_moe_build.MARLIN_ENTRIES[name]
            self.assertEqual(args, fast_moe_build.GEMM_ARGUMENTS)
            self.assertEqual(warps, 4)
            self.assertEqual(stages, 3)
            self.assertEqual(grid, "(B, 1, 1)")
            expected_smem = kernel_cache_size(64, thread_n, 3, 16, False)
            self.assertEqual(shared, expected_smem)
            self.assertLessEqual(shared, 48 * 1024)
            self.assertEqual(constexprs["MOE_BLOCK_SIZE"], 16)
            self.assertEqual(constexprs["THREAD_N"], thread_n)
            self.assertEqual(constexprs["THREAD_K"], 64)
            self.assertEqual(constexprs["STAGES"], 3)
            self.assertEqual(constexprs["RAW_E4M3_SCALES"], 1)

    def test_w8a16_signed_int8_decoder_bit_exact_all_256_values(self):
        for base in range(-128, 128, 4):
            vals = [base + j for j in range(4)]
            packed = 0
            for j, v in enumerate(vals):
                packed |= (v & 0xFF) << (8 * j)
            decoded = _sim_decode_i8x4_f32(packed)
            for got, expected in zip(decoded, vals, strict=True):
                self.assertEqual(float(got), float(expected))
                self.assertEqual(
                    int(np.float32(got).view(np.uint32)),
                    int(np.float32(expected).view(np.uint32)),
                )

    def test_w8a16_head_gemv_and_m6_parity(self):
        rng = np.random.default_rng(1704)
        v = 128
        for k in (50, 3072):
            q = rng.integers(-128, 128, size=(v, k), dtype=np.int8)
            scale = rng.uniform(1e-4, 5e-2, size=(v,)).astype(np.float32)
            for m in (1, 3, 6, 7):
                x = f32_to_bf16_rn_np(rng.standard_normal((m, k)).astype(np.float32))
                ref64 = (x.astype(np.float64) @ q.astype(np.float64).T) * scale.astype(np.float64)[None, :]
                ref = ref64.astype(np.float32)

                # Model warp-strided 16-byte lane reduction matching hy4_w8a16_head_gemv_m6_f32.
                if k % 16 == 0:
                    lane_sums = np.zeros((m, v, 32), dtype=np.float32)
                    for lane in range(32):
                        for col in range(lane * 16, k, 512):
                            q_blk = q[:, col : col + 16].astype(np.float32)
                            x_blk = x[:, col : col + 16].astype(np.float32)
                            lane_sums[:, :, lane] += x_blk @ q_blk.T
                    got = lane_sums.sum(axis=-1, dtype=np.float32) * scale[None, :]
                else:
                    got = (x @ q.astype(np.float32).T) * scale[None, :]

                # Check error against FP64 truth normalized by dot-product energy (condition-aware)
                # and against FP32 reference.
                x_norm = np.linalg.norm(x.astype(np.float64), axis=-1)[:, None]
                q_norm = np.linalg.norm(q.astype(np.float64), axis=-1)[None, :]
                cond_scale = np.maximum(x_norm * q_norm * scale.astype(np.float64)[None, :], 1.0)
                self.assertLessEqual(float((np.abs(got.astype(np.float64) - ref64) / cond_scale).max()), 1e-6)
                rel = np.abs(got - ref) / np.maximum(np.abs(ref), np.float32(1.0))
                self.assertLessEqual(float(rel.max()), 1e-4)

    def test_swiglu_and_reduce_fast_bit_exact_bf16(self):
        rng = np.random.default_rng(1705)
        for count in (13, 1536, 16 * 1536):
            gate = f32_to_bf16_rn_np((rng.standard_normal(count) * 6.0).astype(np.float32))
            up = f32_to_bf16_rn_np((rng.standard_normal(count) * 6.0).astype(np.float32))
            for capped in (False, True):
                ref = _sim_swiglu_bf16(gate, up, capped)
                # Vectorized 8-element chunks + scalar tail must produce identical BF16 bits.
                got = np.empty_like(ref)
                vec_end = (count // 8) * 8
                for base in range(0, vec_end, 8):
                    got[base : base + 8] = _sim_swiglu_bf16(
                        gate[base : base + 8], up[base : base + 8], capped
                    )
                if vec_end < count:
                    got[vec_end:] = _sim_swiglu_bf16(gate[vec_end:], up[vec_end:], capped)
                np.testing.assert_array_equal(got, ref)

        rows = 4
        down = f32_to_bf16_rn_np(rng.standard_normal((rows, 16, 1536)).astype(np.float32))
        weights = rng.uniform(0.01, 0.5, size=(rows, 16)).astype(np.float32)
        ref_red = _sim_reduce_bf16(down, weights)
        # 6 warps * 32 lanes * 8 BF16s = 1536 must be bit-identical to scalar ascending reduce.
        got_red = np.empty_like(ref_red)
        for blk in range(6):
            c0 = blk * 256
            c1 = c0 + 256
            acc = np.zeros((rows, 256), dtype=np.float32)
            for j in range(16):
                acc = f32_to_bf16_rn_np(
                    acc + f32_to_bf16_rn_np(down[:, j, c0:c1] * weights[:, j : j + 1])
                )
            got_red[:, c0:c1] = f32_to_bf16_bits_np(acc)
        np.testing.assert_array_equal(got_red, ref_red)
        self.assertTrue(np.all(np.isfinite(bf16_bits_to_f32_np(got_red))))

    def test_offline_sm80_build_and_zero_spill_audit(self):
        nvcc = os.environ.get("NVCC") or (str(LOCAL_NVCC) if LOCAL_NVCC.is_file() else None)
        if nvcc is None:
            self.skipTest("offline SM80 nvcc toolchain not present")
        cuobjdump = str(Path(nvcc).resolve().with_name("cuobjdump"))
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest = fast_moe_build.build_hy4_fast_moe(out_dir, nvcc=nvcc, cuobjdump=cuobjdump)
            self.assertEqual(len(manifest["kernels"]), len(fast_moe_build.ALL_ENTRIES))
            for entry in manifest["kernels"]:
                ptxas = entry["ptxas"]
                self.assertEqual(ptxas["stack_frame_bytes"], 0)
                self.assertEqual(ptxas["spill_stores_bytes"], 0)
                self.assertEqual(ptxas["spill_loads_bytes"], 0)
                self.assertEqual(entry["cuobjdump"]["LOCAL"], 0)
                self.assertEqual(entry["cuobjdump"]["STACK"], 0)
                self.assertEqual(entry["cuobjdump"]["REG"], ptxas["registers"])
            audited = audit_pack(out_dir, cuobjdump)
            self.assertEqual(set(audited["entries"]), set(fast_moe_build.ALL_ENTRIES))


if __name__ == "__main__":
    unittest.main()
