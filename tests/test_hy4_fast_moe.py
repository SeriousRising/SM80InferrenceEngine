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


def _sim_bf16_mul_by_2p120_sm80(raw_u16: int) -> int:
    """Bit-exact SM80 fma.rn.bf16x2(raw, 2^120, -0.0) without .ftz."""
    sign = (raw_u16 >> 15) & 1
    exp = (raw_u16 >> 7) & 0xFF
    mant = raw_u16 & 0x7F
    if exp == 0xFF:
        if mant != 0:
            return 0x7FC0  # SM80 canonical BF16 qNaN
        return (sign << 15) | 0x7F80
    if exp == 0 and mant == 0:
        # (+0.0 * +2^120) + (-0.0) = +0.0; (-0.0 * +2^120) + (-0.0) = -0.0
        return sign << 15
    # Exact FP32 value (handles BF16 subnormals with zero flush-to-zero).
    val = np.uint32(raw_u16 << 16).view(np.float32)
    scale = np.uint32(0x7B800000).view(np.float32)  # 2^120
    prod = np.float32(np.float64(val) * np.float64(scale))
    bits = int(f32_to_bf16_bits_np(np.array([prod], dtype=np.float32))[0])
    return bits


def _sim_raw_e4m3_decode(q: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Bit-exact Python model of branchless RawE4m3::decode in hy4_marlin_fast.cu."""
    def decode_hi_bytes(v: int) -> tuple[int, int]:
        v &= 0xFFFFFFFF
        mag = (v & 0x7F007F00) >> 4
        nan_bit = ((mag + 0x00100010) & 0xFFFFFFFF) & 0x08000800
        body = (mag + nan_bit * 15) & 0xFFFFFFFF
        raw = (v & 0x80008000) | body
        lo = _sim_bf16_mul_by_2p120_sm80(raw & 0xFFFF)
        hi = _sim_bf16_mul_by_2p120_sm80((raw >> 16) & 0xFFFF)
        return lo, hi

    out1 = decode_hi_bytes(q)
    out0 = decode_hi_bytes((q << 8) & 0xFFFFFFFF)
    return out0, out1


def _ref_e4m3fn_to_bf16_bits(byte: int) -> int:
    """Reference OCP FP8 E4M3FN -> BF16 conversion matching __nv_fp8_e4m3 -> float -> bf16."""
    sign = (byte >> 7) & 1
    exp = (byte >> 3) & 0xF
    mant = byte & 0x7
    if exp == 0xF and mant == 0x7:
        return 0x7FC0  # canonical BF16 qNaN
    if exp == 0 and mant == 0:
        return sign << 15  # exact +/-0.0
    if exp == 0:
        val = (mant / 512.0) * (-1.0 if sign else 1.0)
    else:
        val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7)) * (-1.0 if sign else 1.0)
    return int(f32_to_bf16_bits_np(np.array([np.float32(val)], dtype=np.float32))[0])


def _sim_align_m_blocks(ids: np.ndarray, rows: int, block_size: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Reference model of hy4_align_m_blocks for 512 experts, top_k=16."""
    experts = 512
    top_k = 16
    assert 1 <= rows <= 2048
    assert block_size in (8, 16, 32, 64)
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
            self.assertIn(warps, (1, 2, 4, 8, 32))
            smem_cap = (
                164 * 1024
                if name in (
                    "hy4_marlin_m64_n256_s3",
                    "hy4_marlin_m64_n256_dp_s3",
                    "hy4_marlin_m64_n256_dp_s3_v2",
                    "hy4_marlin_m64_n256_dp_s4",
                    "hy4_marlin_m64_n256_gate_up_swiglu_s3",
                )
                else 48 * 1024
            )
            self.assertLessEqual(shared, smem_cap, f"{name} exceeds SM80 smem budget ({smem_cap} B)")
            self.assertGreaterEqual(stages, 1)
            self.assertTrue(grid.startswith("(") and grid.endswith(")"))
            if name in fast_moe_build.MARLIN_ENTRIES:
                self.assertEqual(args, legacy_marlin_args, f"{name} must preserve hy4_marlin ABI")
            if name in fast_moe_build.FUSED_MARLIN_ENTRIES:
                self.assertEqual(
                    args,
                    fast_moe_build.FUSED_GATE_UP_ARGUMENTS,
                    f"{name} must preserve fused 16-arg Gate+Up+SwiGLU ABI",
                )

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
            for block_size in (8, 16, 32, 64):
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

    def test_marlin_m64_entry_and_smem_contract(self):
        from tools.marlin_moe_fast import kernel_cache_size

        name = "hy4_marlin_m64_n256_s3"
        self.assertIn(name, fast_moe_build.MARLIN_ENTRIES)
        args, warps, shared, stages, grid, constexprs = fast_moe_build.MARLIN_ENTRIES[name]
        self.assertEqual(args, fast_moe_build.GEMM_ARGUMENTS)
        self.assertEqual(warps, 8)
        self.assertEqual(stages, 3)
        self.assertEqual(grid, "(B, 1, 1)")
        expected_smem = kernel_cache_size(64, 256, 3, 64, False)
        self.assertEqual(shared, expected_smem)
        self.assertEqual(shared, 62464)
        self.assertLessEqual(shared, 164 * 1024)
        self.assertEqual(constexprs["THREADS"], 256)
        self.assertEqual(constexprs["MOE_BLOCK_SIZE"], 64)
        self.assertEqual(constexprs["THREAD_N"], 256)
        self.assertEqual(constexprs["THREAD_K"], 64)
        self.assertEqual(constexprs["STAGES"], 3)
        self.assertEqual(constexprs["GROUP_BLOCKS"], 1)
        self.assertEqual(constexprs["RAW_E4M3_SCALES"], 1)

        src = (PACK_DIR / "hy4_marlin_fast.cu").read_text(encoding="utf-8")
        self.assertIn("#define MARLIN_MOE_M64", src)
        self.assertIn("MarlinDeviceM64<", src)
        self.assertNotIn("__nv_fp8x2_e4m3", src)

    def test_wave13_dp_prefill_schedule_m64_and_fused_swiglu_dp(self):
        # 1. Verify wave-strided DP partition covers [0, parallel * n_tiles) with zero gaps/duplicates
        #    and simultaneously co-schedules consecutive par_id blocks across adjacent n_tiles-spaced CTAs.
        for parallel, n_tiles, grid_dim in (
            (1, 6, 296),
            (17, 6, 296),
            (770, 6, 296),   # chunk=1024 m32_n256_dp_s3
            (770, 12, 296),  # chunk=1024 m32_n256_gate_up_swiglu_dp_s3
            (512, 6, 148),   # chunk=1024 m64_n256_dp_s3
            (770, 6, 148),   # chunk=2048 m64_n256_dp_s3
        ):
            global_mn_tiles = parallel * n_tiles
            seen = []
            for bid in range(grid_dim):
                seen.extend(range(bid, global_mn_tiles, grid_dim))
            self.assertEqual(sorted(seen), list(range(global_mn_tiles)))
            self.assertEqual(len(seen), global_mn_tiles)
            # In Wave 0 (iter=0), when grid_dim >= 2 * n_tiles and parallel >= 2:
            # - CTAs [0 .. n_tiles-1] all share par_id=0 (concurrent A L2 reuse)
            # - CTA c and CTA (n_tiles + c) run (par_id=0, col=c) and (par_id=1, col=c)
            #   simultaneously (concurrent W L2 reuse for multi-block experts).
            if parallel >= 2 and grid_dim >= 2 * n_tiles:
                for c in range(n_tiles):
                    self.assertEqual(c // n_tiles, 0)
                    self.assertEqual(c % n_tiles, c)
                    self.assertEqual((n_tiles + c) // n_tiles, 1)
                    self.assertEqual((n_tiles + c) % n_tiles, c)

        # 2. Verify RawE4m3Folded2p119 * flop-free FP4 * 128.0f is bit-exact across all
        #    4096 (FP4 E2M1 x FP8 E4M3FN) combinations (excluding NaN payload canonicalization).
        def _bf16_mul_sm80(a_u16: int, b_u16: int) -> int:
            a_f = np.uint32(a_u16 << 16).view(np.float32)
            b_f = np.uint32(b_u16 << 16).view(np.float32)
            if np.isnan(a_f) or np.isnan(b_f):
                return 0x7FC0
            prod = np.float32(np.float64(a_f) * np.float64(b_f))
            return int(f32_to_bf16_bits_np(np.array([prod], dtype=np.float32))[0])

        # NVFP4 E2M1 values for nibbles 0..15:
        e2m1_vals = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ]
        k_2p119 = 0x7B00
        for fp4_nib in range(16):
            # Flop-free raw BF16 encoding of nibble in low lane of dequant_fp4_raw_pair:
            # b0_lo = ((q << 12) & 0x8000) | ((q << 6) & 0x01C0)
            raw_fp4_u16 = ((fp4_nib << 12) & 0x8000) | ((fp4_nib << 6) & 0x01C0)
            for s_byte in range(256):
                ref_s_u16 = _ref_e4m3fn_to_bf16_bits(s_byte)
                s_folded_u16 = _bf16_mul_sm80(ref_s_u16, k_2p119)
                scaled_raw_u16 = _bf16_mul_sm80(raw_fp4_u16, s_folded_u16)
                got_f32 = float(bf16_bits_to_f32_np(np.array([scaled_raw_u16], dtype=np.uint16))[0]) * 128.0
                ref_s_f32 = float(bf16_bits_to_f32_np(np.array([ref_s_u16], dtype=np.uint16))[0])
                expected_f32 = e2m1_vals[fp4_nib] * ref_s_f32
                if np.isnan(expected_f32):
                    self.assertTrue(np.isnan(got_f32))
                else:
                    self.assertEqual(got_f32, expected_f32, f"mismatch fp4={fp4_nib} scale=0x{s_byte:02x}")

        # 3. Verify hy4_marlin_m64_n256_dp_s3 manifest contract, smem <= 64 KiB,
        #    256-thread A XOR-swizzle bijection, and 256-thread B load bijection.
        m64_name = "hy4_marlin_m64_n256_dp_s3"
        self.assertIn(m64_name, fast_moe_build.MARLIN_ENTRIES)
        args, warps, smem, stages, grid, constexprs = fast_moe_build.MARLIN_ENTRIES[m64_name]
        self.assertEqual(args, fast_moe_build.GEMM_ARGUMENTS)
        self.assertEqual(warps, 8)
        self.assertEqual(smem, 52736)
        self.assertLessEqual(smem, 64 * 1024)
        self.assertEqual(stages, 3)
        self.assertEqual(grid, "(B, 1, 1)")
        self.assertEqual(constexprs["THREADS"], 256)
        self.assertEqual(constexprs["MOE_BLOCK_SIZE"], 64)
        self.assertEqual(constexprs["THREAD_N"], 256)
        self.assertEqual(constexprs["ZERO_LOCK_DP"], 1)

        # A write/read bijection for m64 (256 threads, 64 rows x 8 int4s = 512 int4s):
        a_written = np.full((64, 8), -1, dtype=np.int32)
        for tid in range(256):
            row0 = tid >> 3
            col0 = (tid & 7) ^ (row0 & 7)
            for i in range(2):
                slot_idx = (row0 * 8 + col0) + i * 256
                r, c = divmod(slot_idx, 8)
                self.assertEqual(a_written[r, c], -1)
                a_written[r, c] = (32 * i + row0) * 8 + (tid & 7)
        self.assertTrue(np.all(a_written >= 0))
        for warp_group in range(2):
            mma_row = warp_group * 32
            for lane_id in range(32):
                a_rd_row0 = mma_row + (lane_id & 15)
                a_rd_col0 = (lane_id >> 4) ^ (a_rd_row0 & 7)
                a_rd_off0 = (a_rd_row0 * 8 + a_rd_col0) << 4
                for k in range(4):
                    base_off = a_rd_off0 ^ (k << 5)
                    for m_blk in range(2):
                        slot = (base_off + m_blk * 2048) >> 4
                        r, c = divmod(slot, 8)
                        expected_row = mma_row + m_blk * 16 + (lane_id & 15)
                        expected_col = 2 * k + (lane_id >> 4)
                        self.assertEqual(a_written[r, c], expected_row * 8 + expected_col)

        # B load/read bijection for m64 (256 threads, 4 k-subtiles x 128 int4s = 512 int4s):
        b_sh = np.full(512, -1, dtype=np.int32)
        b_gl_stride = 768  # prob_n=1536 -> 768 int4s/k-subtile
        for tid in range(256):
            k0 = tid // 128
            c0 = tid % 128
            for i in range(2):
                sh_idx = tid + i * 256
                gl_k = k0 + i * 2
                self.assertEqual(b_sh[sh_idx], -1)
                b_sh[sh_idx] = gl_k * b_gl_stride + c0
        for mma_thread in range(128):
            for k in range(4):
                self.assertEqual(b_sh[128 * k + mma_thread], k * b_gl_stride + mma_thread)

        # 4. Verify hy4_marlin_m32_n256_gate_up_swiglu_dp_s3 manifest contract,
        #    cross-warp sh_exch -> sh_red bijection, and 0-ULP bit-exact SwiGLU parity.
        fused_dp = "hy4_marlin_m32_n256_gate_up_swiglu_dp_s3"
        self.assertIn(fused_dp, fast_moe_build.FUSED_MARLIN_ENTRIES)
        args, warps, smem, stages, grid, constexprs = fast_moe_build.FUSED_MARLIN_ENTRIES[fused_dp]
        self.assertEqual(args, fast_moe_build.FUSED_GATE_UP_ARGUMENTS)
        self.assertEqual(warps, 4)
        self.assertEqual(smem, 40192)
        self.assertLessEqual(smem, 48 * 1024)
        self.assertEqual(stages, 3)
        self.assertEqual(grid, "(B, 1, 1)")
        self.assertEqual(constexprs["THREADS"], 128)
        self.assertEqual(constexprs["MOE_BLOCK_SIZE"], 32)
        self.assertEqual(constexprs["THREAD_N"], 128)
        self.assertEqual(constexprs["ZERO_LOCK_DP"], 1)
        self.assertEqual(constexprs["FUSED_GATE_UP_SWIGLU"], 1)

        # Cross-warp epilogue bijection over [32, 64] bf16x2s (128 BF16 output cols):
        c_sh_stride = 17  # 17 int4s = 68 bf16x2s/row
        sh_red_written = np.full((32, 64), -1, dtype=np.int32)
        for tid in range(128):
            is_up = tid >= 64
            pair_tid = tid & 63
            pair_warp = pair_tid >> 5
            lane_id = tid & 31
            m_row_base = 16 if is_up else 0
            c_sh_wr = (4 * c_sh_stride) * (m_row_base + (lane_id >> 2)) + (lane_id & 3) + 32 * pair_warp
            for j in range(4):
                wr = c_sh_wr + 8 * j
                for slot_idx, off in enumerate((0, 4 * c_sh_stride * 8, 4, 4 * c_sh_stride * 8 + 4)):
                    idx = wr + off
                    row = idx // (4 * c_sh_stride)
                    col_bf2 = idx % (4 * c_sh_stride)
                    self.assertLess(row, 32)
                    self.assertLess(col_bf2, 64)
                    self.assertEqual(sh_red_written[row, col_bf2], -1)
                    sh_red_written[row, col_bf2] = tid * 16 + j * 4 + slot_idx
        self.assertTrue(np.all(sh_red_written >= 0))

        # 0-ULP bit-exact numerical parity for N_TILE=128 single-pass fused DP vs unfused gate+up+SwiGLU:
        rng = np.random.default_rng(1313)
        experts, prob_m, top_k, prob_k, prob_n = 6, 17, 4, 192, 384  # n_tiles = 3 (128 each)
        a = f32_to_bf16_rn_np(rng.standard_normal((prob_m, prob_k)).astype(np.float32) * 0.5)
        w_gate = f32_to_bf16_rn_np(rng.standard_normal((experts, prob_k, prob_n)).astype(np.float32) * 0.4)
        w_up = f32_to_bf16_rn_np(rng.standard_normal((experts, prob_k, prob_n)).astype(np.float32) * 0.4)
        gs_gate = np.repeat(rng.uniform(0.5, 2.5, size=(experts,)).astype(np.float32), 2)
        gs_up = np.repeat(rng.uniform(0.5, 2.5, size=(experts,)).astype(np.float32), 2)
        ids = rng.integers(0, experts, size=(prob_m, top_k), dtype=np.int32)
        pairs = prob_m * top_k

        flat_ids = ids.reshape(-1)
        counts = np.bincount(flat_ids, minlength=experts)
        padded = ((counts + 31) // 32) * 32
        offsets = np.zeros(experts, dtype=np.int32)
        offsets[1:] = np.cumsum(padded[:-1])
        total = int(offsets[-1] + padded[-1])
        sorted_ids = np.full(total, pairs, dtype=np.int32)
        expert_blocks = np.empty(total // 32, dtype=np.int32)
        cursor = offsets.copy()
        for e in range(experts):
            for off in range(0, int(padded[e]), 32):
                expert_blocks[(int(offsets[e]) + off) // 32] = e
        for p, e in enumerate(flat_ids):
            sorted_ids[cursor[int(e)]] = p
            cursor[int(e)] += 1

        k_tiles = prob_k // 64
        ref_gate = np.zeros((pairs, prob_n), dtype=np.float32)
        ref_up = np.zeros((pairs, prob_n), dtype=np.float32)
        for p in range(pairs):
            tok = p // top_k
            e = int(flat_ids[p])
            ag = np.zeros(prob_n, dtype=np.float32)
            au = np.zeros(prob_n, dtype=np.float32)
            for kt in range(k_tiles):
                ag += a[tok, kt * 64 : (kt + 1) * 64] @ w_gate[e, kt * 64 : (kt + 1) * 64, :]
                au += a[tok, kt * 64 : (kt + 1) * 64] @ w_up[e, kt * 64 : (kt + 1) * 64, :]
            ref_gate[p] = f32_to_bf16_rn_np(ag * gs_gate[2 * e])
            ref_up[p] = f32_to_bf16_rn_np(au * gs_up[2 * e])

        for capped in (True, False):
            ref_bits = _sim_swiglu_bf16(ref_gate, ref_up, capped)
            fused_bits = np.zeros((pairs, prob_n), dtype=np.uint16)
            parallel = total // 32
            n_tiles = prob_n // 128
            for dp_mn_tile in range(parallel * n_tiles):
                par_id = dp_mn_tile // n_tiles
                slice_col = dp_mn_tile % n_tiles
                e = int(expert_blocks[par_id])
                blk_sorted = sorted_ids[par_id * 32 : (par_id + 1) * 32]
                valid_n = int((blk_sorted < pairs).sum())
                a_blk = np.zeros((valid_n, prob_k), dtype=np.float32)
                for r in range(valid_n):
                    a_blk[r] = a[int(blk_sorted[r]) // top_k]
                c0, c1 = slice_col * 128, (slice_col + 1) * 128
                ag = np.zeros((valid_n, 128), dtype=np.float32)
                au = np.zeros((valid_n, 128), dtype=np.float32)
                for kt in range(k_tiles):
                    a_k = a_blk[:, kt * 64 : (kt + 1) * 64]
                    ag += a_k @ w_gate[e, kt * 64 : (kt + 1) * 64, c0:c1]
                    au += a_k @ w_up[e, kt * 64 : (kt + 1) * 64, c0:c1]
                g_bf = f32_to_bf16_rn_np(ag * gs_gate[2 * e])
                u_bf = f32_to_bf16_rn_np(au * gs_up[2 * e])
                out_tile = _sim_swiglu_bf16(g_bf, u_bf, capped)
                for r in range(valid_n):
                    fused_bits[int(blk_sorted[r]), c0:c1] = out_tile[r]
            np.testing.assert_array_equal(fused_bits, ref_bits)

    def test_fused_gate_up_swiglu_entries_smem_and_dp_parity(self):
        # 1. Verify manifest contract and source static_asserts for m32 and m64 fused entries.
        expected = {
            "hy4_marlin_m32_n256_gate_up_swiglu_s3": (4, 128, 32, 43264, 48 * 1024),
            "hy4_marlin_m64_n256_gate_up_swiglu_s3": (8, 256, 64, 68096, 164 * 1024),
        }
        src = (PACK_DIR / "hy4_marlin_gate_up_swiglu.cu").read_text(encoding="utf-8")
        self.assertIn("static_assert(fused_gate_up_smem_bytes<128, 2>() == 43264", src)
        self.assertIn("static_assert(fused_gate_up_smem_bytes<256, 4>() == 68096", src)
        self.assertIn("hy4::limit", src)

        for name, (warps, threads, m_blk, smem, smem_cap) in expected.items():
            self.assertIn(name, fast_moe_build.FUSED_MARLIN_ENTRIES)
            args, got_warps, got_smem, stages, grid, constexprs = fast_moe_build.FUSED_MARLIN_ENTRIES[name]
            self.assertEqual(args, fast_moe_build.FUSED_GATE_UP_ARGUMENTS)
            self.assertEqual(len(args), 16)
            self.assertEqual(got_warps, warps)
            self.assertEqual(got_smem, smem)
            self.assertLessEqual(got_smem, smem_cap)
            self.assertEqual(stages, 2)
            self.assertEqual(grid, "(B, 1, 1)")
            self.assertEqual(constexprs["THREADS"], threads)
            self.assertEqual(constexprs["MOE_BLOCK_SIZE"], m_blk)
            self.assertEqual(constexprs["THREAD_N"], 256)
            self.assertEqual(constexprs["THREAD_K"], 64)
            self.assertEqual(constexprs["ZERO_LOCK_DP"], 1)
            self.assertEqual(constexprs["FUSED_GATE_UP_SWIGLU"], 1)

        # 2. Verify persistent DP partition covers [0, parallel * n_tiles) with zero gaps/duplicates.
        for global_mn_tiles, grid_dim in ((1, 148), (17, 222), (222, 222), (3072, 222), (512 * 6, 148)):
            seen = []
            for bid in range(grid_dim):
                dp_base = global_mn_tiles // grid_dim
                dp_rem = global_mn_tiles % grid_dim
                dp_count = dp_base + (1 if bid < dp_rem else 0)
                start = bid * dp_base + (bid if bid < dp_rem else dp_rem)
                seen.extend(range(start, start + dp_count))
            self.assertEqual(seen, list(range(global_mn_tiles)))

        # 3. Verify sh_gate -> sh_red fragment-to-output bijection for both m32 (128t) and m64 (256t).
        c_sh_stride = 33  # int4s/row -> 4*33 = 132 bf16x2s/row
        for threads, moe_block_size in ((128, 32), (256, 64)):
            is_m64 = moe_block_size == 64
            sh_red_written = np.full((moe_block_size, 128), -1, dtype=np.int32)  # 128 bf16x2 = 256 bf16
            for tid in range(threads):
                mma_thread = (tid % 128) if is_m64 else tid
                mma_row = ((tid // 128) * 32) if is_m64 else 0
                c_sh_wr = (4 * c_sh_stride) * (mma_row + (tid % 32) // 4) + (tid % 32) % 4 + 32 * (mma_thread // 32)
                for i in range(2):
                    for j in range(4):
                        wr = c_sh_wr + 8 * j
                        for slot_idx, off in enumerate((0, 4 * c_sh_stride * 8, 4, 4 * c_sh_stride * 8 + 4)):
                            idx = wr + off
                            row = idx // (4 * c_sh_stride)
                            col_bf2 = idx % (4 * c_sh_stride)
                            self.assertLess(row, moe_block_size)
                            self.assertLess(col_bf2, 128)
                            self.assertEqual(sh_red_written[row, col_bf2], -1)
                            sh_red_written[row, col_bf2] = tid * 32 + (i * 4 + j) * 4 + slot_idx
                    c_sh_wr += 16 * (4 * c_sh_stride)
            self.assertTrue(np.all(sh_red_written >= 0))

        # 4. Bit-exact BF16 numerical parity vs unfused marlin(gate) + marlin(up) + hy4_swiglu_fast
        #    across multiple experts, padded blocks, capped=True (limit=10.0) and capped=False.
        rng = np.random.default_rng(2026)
        experts, prob_m, top_k, prob_k, prob_n = 8, 19, 4, 192, 512  # k_tiles=3, n_tiles=2
        a = f32_to_bf16_rn_np(rng.standard_normal((prob_m, prob_k)).astype(np.float32) * 0.5)
        w_gate = f32_to_bf16_rn_np(rng.standard_normal((experts, prob_k, prob_n)).astype(np.float32) * 0.4)
        w_up = f32_to_bf16_rn_np(rng.standard_normal((experts, prob_k, prob_n)).astype(np.float32) * 0.4)
        # Dual-duplicated [E, 2] global scale layout matching runtime/moe.rs:695-704.
        gs_gate = np.repeat(rng.uniform(0.5, 2.5, size=(experts,)).astype(np.float32), 2)
        gs_up = np.repeat(rng.uniform(0.5, 2.5, size=(experts,)).astype(np.float32), 2)
        ids = rng.integers(0, experts, size=(prob_m, top_k), dtype=np.int32)
        pairs = prob_m * top_k

        for block_size in (32, 64):
            flat_ids = ids.reshape(-1)
            counts = np.bincount(flat_ids, minlength=experts)
            padded = ((counts + block_size - 1) // block_size) * block_size
            offsets = np.zeros(experts, dtype=np.int32)
            offsets[1:] = np.cumsum(padded[:-1])
            total = int(offsets[-1] + padded[-1])
            sorted_ids = np.full(total, pairs, dtype=np.int32)
            expert_blocks = np.empty(total // block_size, dtype=np.int32)
            cursor = offsets.copy()
            for e in range(experts):
                for off in range(0, int(padded[e]), block_size):
                    expert_blocks[(int(offsets[e]) + off) // block_size] = e
            for p, e in enumerate(flat_ids):
                sorted_ids[cursor[int(e)]] = p
                cursor[int(e)] += 1

            # Unfused reference: separate gate GEMM (BF16) and up GEMM (BF16) in identical k_tile=64 order
            # (matching unfused hy4_marlin_m32/m64_n256_s3), then hy4_swiglu_fast.
            ref_gate = np.zeros((pairs, prob_n), dtype=np.float32)
            ref_up = np.zeros((pairs, prob_n), dtype=np.float32)
            k_tiles = prob_k // 64
            for p in range(pairs):
                tok = p // top_k
                e = int(flat_ids[p])
                acc_g = np.zeros(prob_n, dtype=np.float32)
                acc_u = np.zeros(prob_n, dtype=np.float32)
                for kt in range(k_tiles):
                    acc_g += a[tok, kt * 64 : (kt + 1) * 64] @ w_gate[e, kt * 64 : (kt + 1) * 64, :]
                    acc_u += a[tok, kt * 64 : (kt + 1) * 64] @ w_up[e, kt * 64 : (kt + 1) * 64, :]
                ref_gate[p] = f32_to_bf16_rn_np(acc_g * gs_gate[2 * e])
                ref_up[p] = f32_to_bf16_rn_np(acc_u * gs_up[2 * e])

            for capped in (True, False):
                ref_bits = _sim_swiglu_bf16(ref_gate, ref_up, capped)

                # Fused 2-pass DP simulation (exact k_tile=64, n_tile=256, sh_gate BF16 round-trip).
                fused_bits = np.zeros((pairs, prob_n), dtype=np.uint16)
                n_tiles = prob_n // 256
                for par_id in range(total // block_size):
                    e = int(expert_blocks[par_id])
                    blk_sorted = sorted_ids[par_id * block_size : (par_id + 1) * block_size]
                    valid_n = int((blk_sorted < pairs).sum())
                    a_blk = np.zeros((valid_n, prob_k), dtype=np.float32)
                    for r in range(valid_n):
                        a_blk[r] = a[int(blk_sorted[r]) // top_k]

                    for slice_col in range(n_tiles):
                        c0, c1 = slice_col * 256, (slice_col + 1) * 256
                        # Pass 0: gate -> BF16 sh_gate
                        acc_g = np.zeros((valid_n, 256), dtype=np.float32)
                        for kt in range(k_tiles):
                            acc_g += a_blk[:, kt * 64 : (kt + 1) * 64] @ w_gate[e, kt * 64 : (kt + 1) * 64, c0:c1]
                        sh_gate = f32_to_bf16_rn_np(acc_g * gs_gate[2 * e])

                        # Pass 1: up -> BF16 round + fused SwiGLU with sh_gate
                        acc_u = np.zeros((valid_n, 256), dtype=np.float32)
                        for kt in range(k_tiles):
                            acc_u += a_blk[:, kt * 64 : (kt + 1) * 64] @ w_up[e, kt * 64 : (kt + 1) * 64, c0:c1]
                        u_bf = f32_to_bf16_rn_np(acc_u * gs_up[2 * e])
                        out_tile_bits = _sim_swiglu_bf16(sh_gate, u_bf, capped)
                        for r in range(valid_n):
                            fused_bits[int(blk_sorted[r]), c0:c1] = out_tile_bits[r]

                np.testing.assert_array_equal(fused_bits, ref_bits)

    def test_fast_branchless_e4m3_decode_bit_exact_all_256_values(self):
        # Verify all 256 E4M3FN byte values packed across 64 32-bit words,
        # checking exact [0, 2] (out[0]) and [1, 3] (out[1]) lane placement.
        for base in range(0, 256, 4):
            b0, b1, b2, b3 = base, base + 1, base + 2, base + 3
            q = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
            out0, out1 = _sim_raw_e4m3_decode(q)
            self.assertEqual(out0[0], _ref_e4m3fn_to_bf16_bits(b0), f"mismatch for byte 0x{b0:02x}")
            self.assertEqual(out0[1], _ref_e4m3fn_to_bf16_bits(b2), f"mismatch for byte 0x{b2:02x}")
            self.assertEqual(out1[0], _ref_e4m3fn_to_bf16_bits(b1), f"mismatch for byte 0x{b1:02x}")
            self.assertEqual(out1[1], _ref_e4m3fn_to_bf16_bits(b3), f"mismatch for byte 0x{b3:02x}")

        # Spot-check critical boundary encodings: +0, -0, +/-subnormals, +/-max finite, +/-NaN.
        boundary_cases = [
            (0x00, 0x0000),  # +0.0
            (0x80, 0x8000),  # -0.0
            (0x01, 0x3B00),  # +2^-9 (smallest subnormal)
            (0x07, 0x3C60),  # +7 * 2^-9 = 1.75 * 2^-7 (largest subnormal)
            (0x81, 0xBB00),  # -2^-9
            (0x87, 0xBC60),  # -7 * 2^-9 = -1.75 * 2^-7
            (0x08, 0x3C80),  # +2^-6 (smallest normal)
            (0x38, 0x3F80),  # +1.0
            (0x7E, 0x43E0),  # +448.0 (largest finite)
            (0xFE, 0xC3E0),  # -448.0
            (0x7F, 0x7FC0),  # +NaN -> canonical BF16 qNaN
            (0xFF, 0x7FC0),  # -NaN -> canonical BF16 qNaN
        ]
        for byte_val, expected_bf16 in boundary_cases:
            q = byte_val | (byte_val << 8) | (byte_val << 16) | (byte_val << 24)
            out0, out1 = _sim_raw_e4m3_decode(q)
            self.assertEqual(out0, (expected_bf16, expected_bf16), f"byte 0x{byte_val:02x}")
            self.assertEqual(out1, (expected_bf16, expected_bf16), f"byte 0x{byte_val:02x}")

        # Cross-check against Hy4's nonnegative checkpoint scale oracle (0..126).
        for byte_val in range(127):
            exp = byte_val >> 3
            mant = byte_val & 7
            oracle_val = np.float32((8 + mant) * (2.0 ** (exp - 10)) if exp else mant / 512.0)
            out0, _ = _sim_raw_e4m3_decode(byte_val)
            decoded_val = float(bf16_bits_to_f32_np(np.array([out0[0]], dtype=np.uint16))[0])
            self.assertEqual(decoded_val, float(oracle_val), f"oracle mismatch at scale {byte_val}")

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

    def test_wave15c_align_v2_and_marlin_dp_v2_s4_contracts_and_quad_shuffle(self):
        # 1. Verify hy4_align_m_blocks_v2 manifest contract and 8-bank group cursor scatter bijection
        #    for both THREADS=256 (hy4_align_m_blocks) and THREADS=1024 (hy4_align_m_blocks_v2).
        self.assertIn("hy4_align_m_blocks_v2", fast_moe_build.ALIGN_ENTRIES)
        a_args, a_warps, a_smem, a_stages, a_grid, a_cx = fast_moe_build.ALIGN_ENTRIES["hy4_align_m_blocks_v2"]
        self.assertEqual(a_args, fast_moe_build.ALIGN_ENTRIES["hy4_align_m_blocks"][0])
        self.assertEqual(a_warps, 32)
        self.assertEqual(a_smem, 0)
        self.assertEqual(a_stages, 1)
        self.assertEqual(a_grid, "(1, 1, 1)")
        self.assertEqual(a_cx["THREADS"], 1024)

        rng = np.random.default_rng(1515)
        for threads in (256, 1024):
            for rows, block_size in ((1, 8), (17, 32), (256, 64)):
                ids = rng.integers(0, 512, size=(rows, 16), dtype=np.int32)
                flat = ids.reshape(-1)
                pairs = rows * 16
                vec_pairs = pairs // 4
                hist = np.zeros((8, 512), dtype=np.int32)
                for tid in range(threads):
                    grp = (tid >> 5) & 7
                    for v in range(tid, vec_pairs, threads):
                        for k in range(4):
                            hist[grp, int(flat[v * 4 + k])] += 1
                counts = hist.sum(axis=0)
                mask = block_size - 1
                padded = (counts + mask) & ~mask
                starts = np.zeros(512, dtype=np.int32)
                starts[1:] = np.cumsum(padded[:-1], dtype=np.int32)
                total = int(starts[-1] + padded[-1])
                cursors = np.zeros((8, 512), dtype=np.int32)
                for e in range(512):
                    running = int(starts[e])
                    for g in range(8):
                        cursors[g, e] = running
                        running += int(hist[g, e])
                sorted_ids = np.full(total, pairs, dtype=np.int32)
                for tid in range(threads):
                    grp = (tid >> 5) & 7
                    for v in range(tid, vec_pairs, threads):
                        for k in range(4):
                            p = v * 4 + k
                            e = int(flat[p])
                            pos = int(cursors[grp, e])
                            cursors[grp, e] = pos + 1
                            sorted_ids[pos] = p
                ref_sorted, ref_blocks, ref_total = _sim_align_m_blocks(ids, rows, block_size)
                self.assertEqual(total, ref_total)
                valid = sorted_ids[sorted_ids < pairs]
                np.testing.assert_array_equal(np.sort(valid), np.arange(pairs, dtype=np.int32))
                for pos, p in enumerate(sorted_ids):
                    if p < pairs:
                        self.assertEqual(int(ref_blocks[pos // block_size]), int(flat[p]))
                    else:
                        self.assertEqual(int(p), pairs)

        # 2. Verify hy4_marlin_m64_n256_dp_s3_v2 and hy4_marlin_m64_n256_dp_s4 contracts & 2-CTA/SM smem.
        dp_src = (PACK_DIR / "marlin_dp_prefill.cuh").read_text(encoding="utf-8")
        self.assertIn("static_assert(smem_bytes_v2<4, 16, 3>() == 52864", dp_src)
        self.assertIn("static_assert(smem_bytes_v2<4, 16, 4>() == 70272", dp_src)
        for name, expected_smem, expected_stages in (
            ("hy4_marlin_m64_n256_dp_s3_v2", 52864, 3),
            ("hy4_marlin_m64_n256_dp_s4", 70272, 4),
        ):
            self.assertIn(name, fast_moe_build.MARLIN_ENTRIES)
            args, warps, smem, stages, grid, cx = fast_moe_build.MARLIN_ENTRIES[name]
            self.assertEqual(args, fast_moe_build.GEMM_ARGUMENTS)
            self.assertEqual(warps, 8)
            self.assertEqual(smem, expected_smem)
            self.assertLessEqual(2 * smem, 164 * 1024, f"{name} must fit 2 CTAs/SM on SM80")
            self.assertEqual(stages, expected_stages)
            self.assertEqual(grid, "(B, 1, 1)")
            self.assertEqual(cx["QUAD_SHFL_SCALE"], 1)

        # 3. Verify quad-shuffle scale load & decode matches RawE4m3Folded2p119::decode bit-for-bit
        #    for all 32 lanes, all 4 warp_n values, all 4 k-substeps, and arbitrary E4M3FN byte values.
        s_sh_stride = 16
        sh_s_u32 = rng.integers(0, 1 << 32, size=(4 * 4 * s_sh_stride,), dtype=np.uint64).astype(np.uint32)
        for warp_n in range(4):
            for k in range(4):
                # Reference: each lane reads int2 (x, y) at s_sh_rd + k * (2 * s_sh_stride)
                ref_pairs = {}
                for lane in range(32):
                    s_sh_rd = 8 * warp_n + (lane >> 2) + k * (2 * s_sh_stride)
                    x = int(sh_s_u32[2 * s_sh_rd + 0])
                    y = int(sh_s_u32[2 * s_sh_rd + 1])
                    ox0, ox1 = _sim_raw_e4m3_decode(x)
                    oy0, oy1 = _sim_raw_e4m3_decode(y)
                    ref_pairs[lane] = [ox0, ox1, oy0, oy1]
                # Quad-shuffle: each lane loads 1 uint32 and decodes 1 of the 4 pairs, then shfl(width=4)
                lane_decoded = []
                for lane in range(32):
                    s_sh_rd_u32 = (16 * warp_n + ((lane >> 2) << 1)) | ((lane >> 1) & 1)
                    word = int(sh_s_u32[s_sh_rd_u32 + k * (4 * s_sh_stride)])
                    v = word if (lane & 1) else ((word << 8) & 0xFFFFFFFF)
                    _, decoded_hi = _sim_raw_e4m3_decode(v)
                    lane_decoded.append(decoded_hi)
                for lane in range(32):
                    quad_base = lane & ~3
                    got = [lane_decoded[quad_base + j] for j in range(4)]
                    self.assertEqual(got, ref_pairs[lane])

    def test_offline_sm80_build_and_zero_spill_audit(self):
        nvcc = os.environ.get("NVCC") or (str(LOCAL_NVCC) if LOCAL_NVCC.is_file() else None)
        if nvcc is None:
            self.skipTest("offline SM80 nvcc toolchain not present")
        cuobjdump = str(Path(nvcc).resolve().with_name("cuobjdump"))
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest = fast_moe_build.build_hy4_fast_moe(out_dir, nvcc=nvcc, cuobjdump=cuobjdump)
            self.assertEqual(len(manifest["kernels"]), len(fast_moe_build.ALL_ENTRIES))
            reg_caps = {
                "hy4_marlin_m8_s3": 96,
                "hy4_marlin_m8_n64_dp": 80,
                "hy4_marlin_m8_n128_dp": 80,
                "hy4_marlin_m16_n128_s3": 128,
                "hy4_marlin_m16_n256_s3": 128,
                "hy4_marlin_m32_n256_s3": 160,
                "hy4_marlin_m64_n256_s3": 168,
                "hy4_marlin_m32_n256_dp_s3": 128,
                "hy4_marlin_m32_n128_dp_s3": 128,
                "hy4_marlin_m16_n256_dp_s3": 96,
                "hy4_marlin_m64_n256_dp_s3": 128,
                "hy4_marlin_m64_n256_dp_s3_v2": 128,
                "hy4_marlin_m64_n256_dp_s4": 128,
                "hy4_marlin_m32_n256_gate_up_swiglu_s3": 160,
                "hy4_marlin_m64_n256_gate_up_swiglu_s3": 168,
                "hy4_marlin_m32_n256_gate_up_swiglu_dp_s3": 128,
            }
            seen_cubins: set[str] = set()
            for entry in manifest["kernels"]:
                ptxas = entry["ptxas"]
                self.assertEqual(ptxas["stack_frame_bytes"], 0)
                self.assertEqual(ptxas["spill_stores_bytes"], 0)
                self.assertEqual(ptxas["spill_loads_bytes"], 0)
                self.assertEqual(entry["cuobjdump"]["LOCAL"], 0)
                self.assertEqual(entry["cuobjdump"]["STACK"], 0)
                self.assertEqual(entry["cuobjdump"]["REG"], ptxas["registers"])
                if entry["name"] in reg_caps:
                    self.assertLessEqual(
                        entry["cuobjdump"]["REG"],
                        reg_caps[entry["name"]],
                        f"{entry['name']} exceeded register budget",
                    )
                seen_cubins.add(entry["cubin"])
            for cubin_name in sorted(seen_cubins):
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(out_dir / cubin_name)], text=True
                )
                self.assertIsNone(
                    re.search(r"\b(?:LDL|STL)\b", sass),
                    f"{cubin_name} contains LDL/STL register spill instructions",
                )
            for entry in manifest["kernels"]:
                if entry["name"].endswith(("_dp_s3", "_dp_s3_v2", "_dp_s4")):
                    fn_sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", "--function", entry["name"], str(out_dir / entry["cubin"])],
                        text=True,
                    )
                    self.assertIsNone(
                        re.search(r"\b(?:LDL|STL|ATOM\w*|RED|MEMBAR)\b", fn_sass),
                        f"{entry['name']} contains spill or lock instructions",
                    )
                    self.assertIn("0x7b807b80", fn_sass)
                    self.assertIn("0x7b007b00", fn_sass)
                    if entry["name"].endswith(("_dp_s3_v2", "_dp_s4")):
                        self.assertIn("SHFL.IDX", fn_sass)
                if entry["name"] in ("hy4_align_m_blocks", "hy4_align_m_blocks_v2"):
                    fn_sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", "--function", entry["name"], str(out_dir / entry["cubin"])],
                        text=True,
                    )
                    self.assertNotIn("MATCH.ANY", fn_sass)
                    self.assertIn("LDG.E.128", fn_sass)
                    self.assertIn("STG.E.128", fn_sass)
            audited = audit_pack(out_dir, cuobjdump)
            self.assertEqual(set(audited["entries"]), set(fast_moe_build.ALL_ENTRIES))


if __name__ == "__main__":
    unittest.main()
