import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools import build_kernels, marlin_moe, marlin_moe_fast, test_marlin_moe_fast

ROOT = Path(__file__).resolve().parents[1]

CPP17_SHIM_HEADER = r'''
#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __restrict__ __restrict

struct dim3_shim { int x, y, z; };
struct int4 { int32_t x, y, z, w; };
struct float2 { float x, y; };

struct __nv_bfloat16 {
  uint16_t raw;
};

struct __nv_bfloat162 {
  __nv_bfloat16 x;
  __nv_bfloat16 y;
};

using nv_bfloat16 = __nv_bfloat16;
using nv_bfloat162 = __nv_bfloat162;

static inline float __int_as_float(int32_t v) {
  float f;
  std::memcpy(&f, &v, sizeof(f));
  return f;
}

static inline uint32_t __float_as_uint(float f) {
  uint32_t v;
  std::memcpy(&v, &f, sizeof(v));
  return v;
}

static inline float __uint_as_float(uint32_t v) {
  float f;
  std::memcpy(&f, &v, sizeof(f));
  return f;
}

static inline float __bfloat162float(__nv_bfloat16 h) {
  uint32_t bits = static_cast<uint32_t>(h.raw) << 16;
  return __uint_as_float(bits);
}

static inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t bits = __float_as_uint(f);
  uint32_t abs_bits = bits & 0x7fffffffu;
  if (abs_bits > 0x7f800000u) {
    return __nv_bfloat16{0x7fc0u};
  }
  if (abs_bits == 0x7f800000u) {
    return __nv_bfloat16{static_cast<uint16_t>(bits >> 16)};
  }
  uint32_t rounding = 0x7fffu + ((bits >> 16) & 1u);
  uint32_t rounded = (bits + rounding) >> 16;
  return __nv_bfloat16{static_cast<uint16_t>(rounded)};
}

static inline float2 __bfloat1622float2(__nv_bfloat162 h2) {
  return float2{__bfloat162float(h2.x), __bfloat162float(h2.y)};
}

static inline __nv_bfloat162 __halves2bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) {
  return __nv_bfloat162{a, b};
}

static inline __nv_bfloat162 __hmul2(__nv_bfloat162 a, __nv_bfloat162 b) {
  return __nv_bfloat162{
      __float2bfloat16_rn(__bfloat162float(a.x) * __bfloat162float(b.x)),
      __float2bfloat16_rn(__bfloat162float(a.y) * __bfloat162float(b.y))};
}

class Cpp17Barrier {
 public:
  explicit Cpp17Barrier(int count) : threshold_(count), count_(count), generation_(0) {}
  void arrive_and_wait() {
    std::unique_lock<std::mutex> lock(mu_);
    int gen = generation_;
    if (--count_ == 0) {
      ++generation_;
      count_ = threshold_;
      cv_.notify_all();
    } else {
      cv_.wait(lock, [this, gen] { return gen != generation_; });
    }
  }
 private:
  std::mutex mu_;
  std::condition_variable cv_;
  int threshold_;
  int count_;
  int generation_;
};

thread_local dim3_shim threadIdx{0, 0, 0};
thread_local dim3_shim blockIdx{0, 0, 0};
dim3_shim blockDim{256, 1, 1};

Cpp17Barrier* g_block_barrier = nullptr;
static inline void __trap() { std::abort(); }
static inline void __syncthreads() { g_block_barrier->arrive_and_wait(); }

unsigned __match_any_sync(unsigned mask, int value);
int __shfl_up_sync(unsigned mask, int value, int delta);
static inline int __popc(unsigned x) { return __builtin_popcount(x); }
static inline int __ffs(unsigned x) { return __builtin_ffs(x); }

namespace marlin {
static constexpr int div_ceil(int a, int b) { return (a + b - 1) / b; }
}  // namespace marlin

template <typename Fn>
static void launch_grid(dim3_shim grid, dim3_shim block, Fn&& fn) {
  assert(block.y == 1 && block.z == 1 && (block.x % 32 == 0) && block.x <= 1024);
  blockDim = block;
  Cpp17Barrier blk_bar(block.x);
  g_block_barrier = &blk_bar;
  for (int bz = 0; bz < grid.z; ++bz) {
    for (int by = 0; by < grid.y; ++by) {
      for (int bx = 0; bx < grid.x; ++bx) {
        std::vector<std::thread> threads;
        threads.reserve(block.x);
        for (int tx = 0; tx < block.x; ++tx) {
          threads.emplace_back([&, bx, by, bz, tx]() {
            blockIdx = dim3_shim{bx, by, bz};
            threadIdx = dim3_shim{tx, 0, 0};
            fn();
          });
        }
        for (auto& th : threads) th.join();
      }
    }
  }
}
'''


def simulate_part1_part2_coverage(
    parallel: int,
    n_tiles: int,
    k_tiles: int,
    grid_dim: int,
) -> tuple[list[tuple[int, int, int, int]], int, int]:
    """Exact Python model of the contiguous part1 + two-tile SK part2 partition
    in kernels/marlin_moe_fast/marlin_template.h.

    Returns (segments, fast_block_reads, stock_block_reads) where each segment
    is (par_id, slice_col, k_start, k_end).
    """
    global_mn_tiles = parallel * n_tiles
    part2_mn_tiles = global_mn_tiles
    part1_mn_iters_init = 0
    if global_mn_tiles > grid_dim:
        part2_mn_tiles = global_mn_tiles % grid_dim
        if part2_mn_tiles * 3 <= grid_dim:
            part2_mn_tiles += grid_dim
        part1_mn_iters_init = (global_mn_tiles - part2_mn_tiles) // grid_dim

    iters = (k_tiles * part2_mn_tiles + grid_dim - 1) // grid_dim if part2_mn_tiles > 0 else 0

    segments: list[tuple[int, int, int, int]] = []
    fast_reads = 0
    stock_reads = 0

    for cta in range(grid_dim):
        # Fast contiguous part1 + par_id != block_id guard.
        block_id = -1
        stock_block_id = -1
        for step in range(part1_mn_iters_init):
            tile_fast = cta * part1_mn_iters_init + step
            par_id = tile_fast // n_tiles
            slice_col = tile_fast % n_tiles
            if par_id != block_id:
                fast_reads += 1
                block_id = par_id
            segments.append((par_id, slice_col, 0, k_tiles))

            # Count what stock strided part1 without guard would have done.
            tile_stock = cta + step * grid_dim
            stock_reads += 1
            stock_block_id = tile_stock // n_tiles
        _ = stock_block_id

        # Part2 (two-tile split-K), identical tile indices to stock.
        if part2_mn_tiles == 0:
            continue
        slice_col_par = (iters * cta) // k_tiles
        slice_row = (iters * cta) % k_tiles
        base = global_mn_tiles - part2_mn_tiles
        slice_col = (slice_col_par + base) % n_tiles
        par_id = (slice_col_par + base) // n_tiles
        if par_id < parallel and par_id != block_id:
            fast_reads += 1
            block_id = par_id
        if par_id < parallel:
            stock_reads += 1

        while True:
            slice_iters = iters * (cta + 1) - (k_tiles * slice_col_par + slice_row)
            if slice_iters < 0 or slice_col_par >= part2_mn_tiles:
                break
            if slice_row + slice_iters > k_tiles:
                slice_iters = k_tiles - slice_row
            if slice_iters == 0:
                break
            if slice_col == n_tiles:
                slice_col = 0
                par_id += 1
                if par_id < parallel and par_id != block_id:
                    fast_reads += 1
                    block_id = par_id
                if par_id < parallel:
                    stock_reads += 1
            segments.append((par_id, slice_col, slice_row, slice_row + slice_iters))
            slice_row = 0
            slice_col_par += 1
            slice_col += 1

    return segments, fast_reads, stock_reads


class MarlinMoeFastPackTest(unittest.TestCase):
    def test_kernel_cache_size_matches_vllm_formula_for_s3_and_s4(self):
        # s4 must match stock marlin_moe byte-for-byte.
        self.assertEqual(marlin_moe_fast.kernel_cache_size(128, 128, 4), 57_600)
        self.assertEqual(marlin_moe_fast.kernel_cache_size(64, 128, 4), 28_928)
        self.assertEqual(marlin_moe_fast.kernel_cache_size(128, 64, 4), 37_120)
        # s3 drops smem by 25% of staged buffers (~43.2 KB for k128_n128_t256_s3).
        self.assertEqual(marlin_moe_fast.kernel_cache_size(128, 128, 3), 43_264)
        self.assertEqual(marlin_moe_fast.kernel_cache_size(64, 128, 3), 21_760)
        self.assertEqual(marlin_moe_fast.kernel_cache_size(64, 64, 3), 14_080)
        # Wave D10a: ZERO_LOCK_DP m8 kernels trim A staging to moe_block_size = 8 rows,
        # use 1-byte FP8 scales, and offset sh_new by 128 B (matching marlin_template.h).
        self.assertEqual(marlin_moe_fast.kernel_cache_size(64, 64, 3, 8, True), 10_112)
        self.assertEqual(marlin_moe_fast.kernel_cache_size(64, 128, 3, 8, True), 17_024)
        self.assertEqual(marlin_moe_fast.kernel_cache_size(128, 64, 3), 27_904)
        self.assertEqual(marlin_moe_fast.kernel_cache_size(64, 256, 3), 37_120)

        # m16 reserves 256 bytes of metadata, 16 BF16 rows per stage and one byte per scale.
        self.assertEqual(marlin_moe_fast.kernel_cache_size(64, 256, 3, 16), 34_048)
        self.assertEqual(marlin_moe_fast.kernel_cache_size(64, 128, 3, 16), 20_224)

        # m32 doubles the metadata, the BF16 rows per stage and the reduction rows.
        # In int4 units from marlin_template.h: sh_new 32, max(sh_b 768, sh_red 544) 768,
        # sh_s 96, sh_a 3 * 32 * 8 = 768.
        self.assertEqual(marlin_moe_fast.kernel_cache_size(64, 128, 3, 32), (32 + 768 + 96 + 768) * 16)
        self.assertEqual(marlin_moe_fast.kernel_cache_size(64, 256, 3, 32), 40_448)

        self.assertEqual(marlin_moe_fast.kernel_cache_size(64, 128, 3, 64), 44_544)
        self.assertEqual(marlin_moe_fast.kernel_cache_size(64, 256, 3, 64), 62_464)

    def test_build_marlin_moe_fast_and_build_kernels_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_nvcc = tmp_path / "fake_nvcc.sh"
            fake_nvcc.write_text(
                "#!/bin/sh\n"
                "out=''\n"
                "while [ $# -gt 0 ]; do\n"
                "  if [ \"$1\" = '-o' ]; then out=\"$2\"; shift 2; continue; fi\n"
                "  shift\n"
                "done\n"
                "printf 'FAKE_SM80_CUBIN_MARLIN_MOE_FAST' > \"$out\"\n",
                encoding="utf-8",
            )
            fake_nvcc.chmod(fake_nvcc.stat().st_mode | stat.S_IEXEC)

            out_dir = tmp_path / "marlin_moe_fast"
            manifest = marlin_moe_fast.build_marlin_fast(out_dir, nvcc=str(fake_nvcc))

            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                manifest["target"],
                {"backend": "cuda", "architecture": 80, "warp_size": 32},
            )
            cubin_bytes = (out_dir / marlin_moe_fast.CUBIN_NAME).read_bytes()
            expected_sha = hashlib.sha256(cubin_bytes).hexdigest()
            self.assertEqual(len(manifest["kernels"]), 28)
            expected_gemm_names = [
                "marlin_nvfp4_fast_m8_k64_n128_t128_s3",
                "marlin_nvfp4_fast_m8_k128_n128_t256_s3",
                "marlin_nvfp4_fast_m8_k128_n64_t128_s3",
                "marlin_nvfp4_fast_m8_k64_n256_t256_s3",
                "marlin_nvfp4_fast_m8_k64_n256_t128_s3",
                "marlin_nvfp4_fast_m8_k64_n128_t128_s4",
                "marlin_nvfp4_fast_m8_k128_n128_t256_s4",
                "marlin_nvfp4_fast_m16_k64_n256_t128_s3",
                "marlin_nvfp4_fast_m16_k64_n128_t128_s3",
                "marlin_nvfp4_fast_m32_k64_n128_t128_s3",
                "marlin_nvfp4_fast_m32_k64_n256_t128_s3",
                "marlin_nvfp4_fast_m64_k64_n128_t128_s3",
                "marlin_nvfp4_fast_m64_k64_n256_t256_s3",
                "marlin_nvfp4_fast_m8_k64_n128_t128_s3_swiglu",
                "marlin_nvfp4_fast_m8_k64_n256_t128_s3_swiglu",
                "marlin_nvfp4_fast_m16_k64_n256_t128_s3_swiglu",
                "marlin_nvfp4_fast_m16_k64_n128_t128_s3_swiglu",
                "marlin_nvfp4_fast_m32_k64_n128_t128_s3_swiglu",
                "marlin_nvfp4_fast_m32_k64_n256_t128_s3_swiglu",
                "marlin_nvfp4_fast_m64_k64_n128_t128_s3_swiglu",
                "marlin_nvfp4_fast_m64_k64_n256_t256_s3_swiglu",
                "marlin_nvfp4_fast_m8_k64_n128_t64_s3",
                "marlin_nvfp4_fast_m8_k64_n128_t64_s3_swiglu",
                "marlin_nvfp4_fast_m8_k64_n64_t32_s3",
                "marlin_nvfp4_fast_m8_k64_n64_t32_s3_swiglu",
                "marlin_nvfp4_fast_m8_k128_n128_t128_s3_dp_swiglu",
            ]
            expected_repack_names = [
                "marlin_repack_nvfp4_interleaved",
                "marlin_nvfp4_process_scales_interleaved",
            ]
            self.assertEqual(
                [k["name"] for k in manifest["kernels"]],
                expected_gemm_names + expected_repack_names,
            )
            dp_names = {name for name, *_ in marlin_moe_fast.M8_DP_GEMM_CONFIGS}
            for kernel, (_, tk, tn, threads, stages, shared) in zip(
                manifest["kernels"][:26],
                marlin_moe_fast.GEMM_CONFIGS
                + marlin_moe_fast.M16_GEMM_CONFIGS
                + marlin_moe_fast.M32_GEMM_CONFIGS
                + marlin_moe_fast.M64_GEMM_CONFIGS
                + marlin_moe_fast.SWIGLU_GEMM_CONFIGS
                + marlin_moe_fast.M8_DP_GEMM_CONFIGS,
                strict=True,
            ):
                self.assertEqual(kernel["entry_symbol"], kernel["name"])
                self.assertEqual(kernel["arguments"], marlin_moe.arguments(marlin_moe.GEMM_ARGUMENTS))
                self.assertEqual(kernel["hidden_arguments"], [])
                self.assertEqual(kernel["num_warps"], threads // 32)
                self.assertEqual(kernel["num_stages"], stages)
                self.assertEqual(kernel["shared_memory_bytes"], shared)
                self.assertEqual(
                    kernel["constexprs"],
                    {
                        "MOE_BLOCK_SIZE": next(m for m in (8, 16, 32, 64) if f"_m{m}_" in kernel["name"]),
                        "THREAD_K": tk,
                        "THREAD_N": tn,
                        "THREADS": threads,
                        "STAGES": stages,
                        "GROUP_BLOCKS": 1,
                        "dual_w13_global_scale": 1,
                        **({"FUSE_SWIGLU": 1} if kernel["name"].endswith("_swiglu") else {}),
                        **({"ZERO_LOCK_DP": 1} if kernel["name"] in dp_names else {}),
                    },
                )
                self.assertEqual(kernel["cubin"], marlin_moe_fast.CUBIN_NAME)
                self.assertEqual(kernel["sha256"], expected_sha)

            # Verify interleaved repack entries match stock marlin_moe preprocess ABI.
            stock_prep = {name: (args, warps, shared) for name, args, warps, shared in marlin_moe.PREPROCESS_CONFIGS}
            for kernel, base_name in zip(
                manifest["kernels"][26:],
                ("marlin_repack_nvfp4", "marlin_nvfp4_process_scales"),
                strict=True,
            ):
                expected_args, expected_warps, expected_shared = stock_prep[base_name]
                self.assertEqual(kernel["entry_symbol"], kernel["name"])
                self.assertEqual(kernel["arguments"], marlin_moe.arguments(expected_args))
                self.assertEqual(kernel["hidden_arguments"], [])
                self.assertEqual(kernel["constexprs"], {})
                self.assertEqual(kernel["num_warps"], expected_warps)
                self.assertEqual(kernel["num_stages"], 4)
                self.assertEqual(kernel["shared_memory_bytes"], expected_shared)
                self.assertEqual(kernel["grid"], "(1, 1, 1)")
                self.assertEqual(kernel["cubin"], marlin_moe_fast.CUBIN_NAME)
                self.assertEqual(kernel["sha256"], expected_sha)

            # Verify tools/build_kernels.py --set marlin_moe_fast dispatches properly.
            self.assertIn("marlin_moe_fast", build_kernels.KERNEL_SETS)
            out_dir2 = tmp_path / "via_build_kernels"
            env = {**os.environ, "NVCC": str(fake_nvcc)}
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "build_kernels.py"),
                    "--set",
                    "marlin_moe_fast",
                    "--out",
                    str(out_dir2),
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("wrote 28 kernels", proc.stdout)
            saved = json.loads((out_dir2 / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, manifest)

            # Verify marlin_moe manifest also declares dual_w13_global_scale=1 on all GEMMs
            # and marlin_nvfp4_process_global_scales.
            stock_dir = tmp_path / "marlin_moe"
            stock_manifest = marlin_moe.build_marlin(stock_dir, nvcc=str(fake_nvcc))
            stock_by_name = {k["name"]: k for k in stock_manifest["kernels"]}
            for name, *_ in marlin_moe.GEMM_CONFIGS:
                self.assertEqual(stock_by_name[name]["constexprs"]["dual_w13_global_scale"], 1)
            self.assertEqual(
                stock_by_name["marlin_nvfp4_process_global_scales"]["constexprs"],
                {"dual_w13_global_scale": 1},
            )
            self.assertEqual(stock_by_name["marlin_repack_nvfp4"]["constexprs"], {})

    @unittest.skipUnless(os.environ.get("NVCC"), "set NVCC to compile for SM80 and read ptxas -v")
    def test_sm80_build_has_no_spills_or_stack_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = marlin_moe_fast.build_marlin_fast(Path(tmp))
        self.assertEqual(len(manifest["kernels"]), 28)
        for kernel in manifest["kernels"]:
            stats = kernel["ptxas"]
            self.assertEqual(
                (stats["stack_frame_bytes"], stats["spill_stores_bytes"], stats["spill_loads_bytes"]),
                (0, 0, 0), kernel["name"])
            if kernel["name"] in {name for name, *_ in marlin_moe_fast.INTERLEAVED_REPACK_CONFIGS}:
                continue
            # A 128-thread CTA fits four per SM at 128 registers and three at 168.
            # Zero-lock DP t64/t32 CTAs stay <= 128 registers (8 / 16 CTAs/SM register limit).
            if "_m64_" in kernel["name"]:
                reg_cap = 168 if kernel["name"].endswith("_swiglu") else (
                    174 if kernel["num_warps"] == 4 else 176
                )
                self.assertLessEqual(stats["registers"], reg_cap, kernel["name"])
                self.assertLessEqual(stats["smem_bytes"] + kernel["shared_memory_bytes"], 166_912)
            elif kernel["constexprs"].get("ZERO_LOCK_DP") == 1:
                self.assertLessEqual(stats["registers"], 128, kernel["name"])
            elif kernel["name"].endswith("_swiglu"):
                self.assertLessEqual(stats["registers"], 168 if "_m32_" in kernel["name"] else 128)
            if "_m32_" in kernel["name"]:
                self.assertLessEqual(stats["smem_bytes"] + kernel["shared_memory_bytes"], 99 * 1024)

    @unittest.skipUnless(shutil.which("g++"), "requires a C++17 compiler")
    def test_swiglu_fragment_reshuffle_matches_standalone(self):
        # Run BOTH production write_result implementations (marlin_moe_fast and stock marlin_moe)
        # AND marlin_nvfp4_process_global_scales from repack.cu on synthetic SM80 MMA fragments
        # with UNEQUAL gate/up global scales spanning the mtp.ref.qep ratio range (0.3665..3.5657).
        # Exercises all tile shapes (m8/m16/m32/m64, n64/n128/n256), standard half-split w13
        # (including tiles straddling prob_n/2), and fused SwiGLU.
        fast_template = (ROOT / "kernels/marlin_moe_fast/marlin_template.h").read_text()
        fast_write_result = fast_template.split("  auto write_result = ", 1)[1].split("\n  };", 1)[0]
        reducer = fast_template.split("  auto global_reduce_fp32 = ", 1)[1].split("\n  };", 1)[0]
        stock_template = (ROOT / "kernels/marlin_moe/marlin_template.h").read_text()
        stock_write_result = stock_template.split("  auto write_result = ", 1)[1].split("\n  };", 1)[0]
        repack_src = (ROOT / "kernels/marlin_moe/repack.cu").read_text()
        scale_factor_fn = (
            "static float sm80_nvfp4_scale_factor("
            + repack_src.split("__device__ inline float sm80_nvfp4_scale_factor(", 1)[1].split("\n}", 1)[0]
            + "\n}"
        )
        process_global_fn = (
            "static void marlin_nvfp4_process_global_scales("
            + repack_src.split("marlin_nvfp4_process_global_scales(", 1)[1].split("\n}", 1)[0]
            + "\n}"
        )
        simulator = r'''
#include "shim.hpp"
#include "MARLIN_KERNEL_HEADER"
#include <random>
#ifndef __CUDA_ARCH__
#define __expf(x) std::exp(x)
#endif

struct TestType {
  int id;
  constexpr int size_bits() const { return id == 1 ? 4 : 8; }
  constexpr bool operator==(TestType x) const { return id == x.id; }
};
namespace vllm { constexpr TestType kFE2M1f{1}, kFE4M3fn{2}, kFE8M0fnu{3}; }
struct Cdtype {
  static auto float2num(float f) { return __float2bfloat16_rn(f); }
  static auto nums2num2(nv_bfloat16 a, nv_bfloat16 b) { return __halves2bfloat162(a, b); }
  static auto num2num2(nv_bfloat16 a) { return __halves2bfloat162(a, a); }
};
static nv_bfloat162 __hadd2(nv_bfloat162 a, nv_bfloat162 b) {
  return {Cdtype::float2num(__bfloat162float(a.x) + __bfloat162float(b.x)),
          Cdtype::float2num(__bfloat162float(a.y) + __bfloat162float(b.y))};
}
static void atomicAdd(nv_bfloat162*, nv_bfloat162) { std::abort(); }
using marlin::div_ceil;

SCALE_FACTOR_FN
PROCESS_GLOBAL_FN

float partials[5][64][256];

#define MARLIN_MMA_ACTIVE_THREADS active_mma_threads
#define MARLIN_MMA_M_BLOCKS warp_m_blocks
#define MARLIN_MMA_ROW(row) (mma_row + (row))
#define MARLIN_MMA_THREAD mma_thread
#define MARLIN_MMA_WRITER (tid < active_mma_threads)

template<int moe_block_size, int thread_n_blocks, bool fuse_swiglu, bool nvfp4,
         int threads_override = 0, bool zero_lock_dp = false>
void simulate(int4* C, int prob_n, const int* sh_block_sorted_ids, int block_num_valid_tokens,
              int slice_col, bool has_bias, int slice_count, float global_scale_gate_f32,
              float global_scale_up_f32, bool has_caps_arg) {
  using scalar_t = nv_bfloat16;
  using c_scalar_t = nv_bfloat16;
  using c_scalar_t2 = nv_bfloat162;
  using FragS = nv_bfloat162[1];
  constexpr bool m_block_size_8 = moe_block_size == 8;
  constexpr bool m64 = moe_block_size == 64;
  constexpr int threads = threads_override > 0 ? threads_override : (m64 ? thread_n_blocks * 16 : 128);
  constexpr int thread_m_blocks = moe_block_size < 16 ? 1 : moe_block_size / 16;
  constexpr int warp_m_blocks = m64 ? 2 : thread_m_blocks;
  constexpr int tb_n_warps = thread_n_blocks / 4;
  constexpr int active_mma_threads = m64 ? threads : 32 * tb_n_warps;
  constexpr bool is_a_8bit = false, has_zp = false, dequant_skip_flop = false;
  constexpr auto b_type = nvfp4 ? vllm::kFE2M1f : vllm::kFE4M3fn;
  constexpr auto s_type = nvfp4 ? vllm::kFE4M3fn : vllm::kFE8M0fnu;
  constexpr int group_blocks = nvfp4 ? 1 : 2, locks_off = 0;
  constexpr bool mul_topk_weights = false, use_atomic_add = false;
  const bool has_caps = fuse_swiglu && has_caps_arg;
  const float gate_cap = has_caps ? 3.25f : 0.0f;
  const float up_cap = has_caps ? 9.75f : 0.0f;
  const float global_scale_buf[2] = {global_scale_gate_f32, global_scale_up_f32};
  const float* global_scale_ptr = global_scale_buf;
  const int expert_id = 0;
  constexpr int sh_red_size = (2 * thread_n_blocks + 1) * 16 * thread_m_blocks, sh_b_size = sh_red_size;
  int4 sh_red[sh_red_size], sh_bias[thread_n_blocks * 2];
  c_scalar_t2* sh_block_topk_weights = nullptr;
  int4 C_tmp[16 * thread_m_blocks * (thread_n_blocks * 16) / 4];
  std::memset(C_tmp, 0xff, sizeof(C_tmp));  // FP32 NaN, fresh for each launch
  auto* bias = reinterpret_cast<nv_bfloat16*>(sh_bias);
  for (int col = 0; col < thread_n_blocks * 16; ++col) {
    bias[col] = Cdtype::float2num((col - 32) / 16.f);
  }
  launch_grid({1, 1, 1}, {threads, 1, 1}, [&] {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int mma_thread = m64 ? tid % (threads / 2) : tid;
    const int mma_row = m64 ? tid / (threads / 2) * 32 : 0;
    const int bias_sh_rd = (warp % tb_n_warps) * 8 + (m_block_size_8 ? lane / 8 : lane % 4);
    FragS frag_s[2][4]{}, frag_bias[2][4]{};
    for (int group = 0; group < 2; ++group) {
      std::memcpy(frag_bias[group], &sh_bias[bias_sh_rd + 4 * group], sizeof(int4));
    }
    float frag_c[warp_m_blocks][4][2][4]{};
    auto global_reduce_fp32 = REDUCER;
    for (int slice = 0; slice < slice_count; ++slice) {
      for (int i = 0; i < warp_m_blocks; ++i) {
        for (int j = 0; j < 4; ++j) {
          for (int half = 0; half < (m_block_size_8 ? 1 : 2); ++half) {
            for (int elem = 0; elem < 4; ++elem) {
              int row = m_block_size_8 ? 2 * (lane % 4) + elem % 2 : mma_row + 16 * i + lane / 4 + 8 * (elem / 2);
              int col = (mma_thread / 32) * 64 + 16 * j + (m_block_size_8 ? lane / 4 + 8 * (elem / 2)
                                                             : 2 * (lane % 4) + 8 * half + elem % 2);
              frag_c[i][j][half][elem] = partials[slice][row][col];
            }
          }
        }
      }
      if (slice_count > 1) global_reduce_fp32(slice == 0, slice + 1 == slice_count);
    }
    __syncthreads();  // All lanes have finished reading sh_red before it is reused.
    auto sync_tb = [&]() { __syncthreads(); };
    auto write_result = WRITE_RESULT;
    write_result(true);
  });
}

template<int thread_n_blocks, int threads = 128>
void simulate_stock(int4* C, int prob_n, const int* sh_block_sorted_ids, int block_num_valid_tokens,
                    int slice_col, float global_scale_gate_f32, float global_scale_up_f32) {
  using scalar_t = nv_bfloat16;
  using c_scalar_t = nv_bfloat16;
  using c_scalar_t2 = nv_bfloat162;
  using FragS = nv_bfloat162[1];
  constexpr bool m_block_size_8 = true;
  constexpr int thread_m_blocks = 1;
  constexpr int tb_n_warps = thread_n_blocks / 4;
  constexpr bool is_a_8bit = false, has_zp = false, dequant_skip_flop = false;
  constexpr auto b_type = vllm::kFE2M1f;
  constexpr auto s_type = vllm::kFE4M3fn;
  constexpr int group_blocks = 1;
  constexpr bool mul_topk_weights = false, use_atomic_add = false, has_bias = false;
  constexpr int slice_count = 1;
  constexpr int sh_red_size = (2 * thread_n_blocks + 1) * 16;
  int4 sh_red[sh_red_size];
  c_scalar_t2* sh_block_topk_weights = nullptr;
  launch_grid({1, 1, 1}, {threads, 1, 1}, [&] {
    const int tid = threadIdx.x, lane = tid % 32;
    FragS frag_s[2][4]{}, frag_bias[2][4]{};
    float frag_c[1][4][2][4]{};
    if (tid / 32 < tb_n_warps) {
      for (int j = 0; j < 4; ++j) {
        for (int elem = 0; elem < 4; ++elem) {
          int row = 2 * (lane % 4) + elem % 2;
          int col = (tid / 32) * 64 + 16 * j + lane / 4 + 8 * (elem / 2);
          frag_c[0][j][0][elem] = partials[0][row][col];
        }
      }
    }
    auto write_result = STOCK_WRITE_RESULT;
    write_result(true);
  });
}

template<int rows, int nblocks, bool nvfp4 = true, int threads_override = 0, bool zero_lock_dp = false>
void check(int slices, float gate_scale, float up_scale) {
  constexpr int tile_n = nblocks * 16, n = 3 * tile_n, inter = n / 2;
  int sorted[rows];
  for (int i = 0; i < rows; ++i) sorted[i] = (rows - 1 - i) * 2;
  for (int valid : {0, 1, rows / 2 + 1, rows - 1, rows}) {
    for (bool bias : {false, true}) {
      constexpr uint16_t poison = 0x7fc1;
      // Non-fused w13: slice_col=1 spans [tile_n, 2*tile_n) which STRADDLES n/2 = 1.5*tile_n!
      std::vector<uint16_t> raw(rows * 2 * n, poison);
      simulate<rows, nblocks, false, nvfp4, threads_override, zero_lock_dp>(reinterpret_cast<int4*>(raw.data()), n, sorted, valid, 1, bias, slices, gate_scale, up_scale, false);
      for (int row = 0; row < rows * 2; ++row) {
        int tile_row = rows - 1 - row / 2;
        for (int col = 0; col < n; ++col) {
          uint16_t expected = poison;
          if (row % 2 == 0 && tile_row < valid && col >= tile_n && col < 2 * tile_n) {
            int c = col - tile_n;
            float x = partials[0][tile_row][c];
            for (int slice = 1; slice < slices; ++slice) x += partials[slice][tile_row][c];
            float gs = (col < inter) ? gate_scale : up_scale;
            auto y = Cdtype::float2num(nvfp4 ? x * gs : x);
            if (bias) {
              int p = (c & ~63) + (c & 32) + ((c & 6) << 2) + ((c & 24) >> 2) + (c & 1);
              y = Cdtype::float2num(__bfloat162float(y) + (p - 32) / 16.f);
            }
            expected = y.raw;
          }
          assert(raw[row * n + col] == expected);
        }
      }
      // Fused SwiGLU: interleaved [g0, u0, g1, u1, ...] so even columns use gate_scale, odd use up_scale.
      if constexpr (nblocks >= 8 || zero_lock_dp) {
        for (bool has_caps : {true, false}) {
          std::vector<uint16_t> got(rows * 2 * inter, poison);
          simulate<rows, nblocks, true, nvfp4, threads_override, zero_lock_dp>(reinterpret_cast<int4*>(got.data()), n, sorted, valid, 1, bias, slices, gate_scale, up_scale, has_caps);
          for (int row = 0; row < rows * 2; ++row) {
            int tile_row = rows - 1 - row / 2;
            for (int col = 0; col < inter; ++col) {
              uint16_t expected = poison;
              if (row % 2 == 0 && tile_row < valid && col >= tile_n / 2 && col < tile_n) {
                int c0 = 2 * col - tile_n;
                int c1 = c0 + 1;
                float xg = partials[0][tile_row][c0];
                float xu = partials[0][tile_row][c1];
                for (int slice = 1; slice < slices; ++slice) {
                  xg += partials[slice][tile_row][c0];
                  xu += partials[slice][tile_row][c1];
                }
                auto yg = Cdtype::float2num(nvfp4 ? xg * gate_scale : xg);
                auto yu = Cdtype::float2num(nvfp4 ? xu * up_scale : xu);
                if (bias) {
                  auto perm = [](int c) { return (c & ~63) + (c & 32) + ((c & 6) << 2) + ((c & 24) >> 2) + (c & 1); };
                  yg = Cdtype::float2num(__bfloat162float(yg) + (perm(c0) - 32) / 16.f);
                  yu = Cdtype::float2num(__bfloat162float(yu) + (perm(c1) - 32) / 16.f);
                }
                const float g = __bfloat162float(yg);
                const float u = __bfloat162float(yu);
                const float y = has_caps
                    ? sm80_moe::softcapped_swiglu_scalar(g, u, 3.25f, 9.75f)
                    : (g / (1.0f + std::exp(-g))) * u;
                expected = Cdtype::float2num(y).raw;
              }
              assert(got[row * inter + col] == expected);
            }
          }
        }
      }
    }
  }
}

template<int nblocks, int threads = 128>
void check_stock(float gate_scale, float up_scale) {
  constexpr int rows = 8, tile_n = nblocks * 16, n = 3 * tile_n, inter = n / 2;
  int sorted[rows];
  for (int i = 0; i < rows; ++i) sorted[i] = (rows - 1 - i) * 2;
  constexpr uint16_t poison = 0x7fc1;
  for (int valid : {1, 5, 8}) {
    std::vector<uint16_t> raw(rows * 2 * n, poison);
    simulate_stock<nblocks, threads>(reinterpret_cast<int4*>(raw.data()), n, sorted, valid, 1, gate_scale, up_scale);
    for (int row = 0; row < rows * 2; ++row) {
      int tile_row = rows - 1 - row / 2;
      for (int col = 0; col < n; ++col) {
        uint16_t expected = poison;
        if (row % 2 == 0 && tile_row < valid && col >= tile_n && col < 2 * tile_n) {
          float gs = (col < inter) ? gate_scale : up_scale;
          expected = Cdtype::float2num(partials[0][tile_row][col - tile_n] * gs).raw;
        }
        assert(raw[row * n + col] == expected);
      }
    }
  }
}

int main() {
  // 1. Verify marlin_nvfp4_process_global_scales for both input_stride=2 (w13) and input_stride=1 (w2).
  {
    const uint32_t max_scaled = __float_as_uint(1024.0f);
    const float sf = sm80_nvfp4_scale_factor(&max_scaled);
    const float w13_in[4] = {0.125f, 0.125f / 0.3665f, 0.375f, 0.375f / 3.5657f};
    float w13_out[4] = {};
    launch_grid({1, 1, 1}, {32, 1, 1}, [&] {
      marlin_nvfp4_process_global_scales(w13_in, w13_out, &max_scaled, 2, 2);
    });
    for (int i = 0; i < 4; ++i) {
      assert(w13_out[i] == w13_in[i] * exp2f(119.0f) / sf);
    }
    const float w2_in[2] = {0.25f, 0.5f};
    float w2_out[4] = {};
    launch_grid({1, 1, 1}, {32, 1, 1}, [&] {
      marlin_nvfp4_process_global_scales(w2_in, w2_out, &max_scaled, 2, 1);
    });
    for (int e = 0; e < 2; ++e) {
      const float expected = w2_in[e] * exp2f(119.0f) / sf;
      assert(w2_out[2 * e + 0] == expected);
      assert(w2_out[2 * e + 1] == expected);
    }
  }

  std::mt19937 rng(29);
  std::uniform_real_distribution<float> values(-12.0f, 12.0f);
  for (auto& slice : partials) {
    for (auto& row : slice) {
      for (float& value : row) value = values(rng);
    }
  }
  // 2. Test marlin_moe_fast write_result with unequal gate/up scales across all tile shapes.
  for (int slices : {1, 2, 3, 5}) {
    check<8, 4>(slices, 0.3665f, 1.0f);
    check<8, 8>(slices, 0.3665f, 1.0f); check<8, 16>(slices, 3.5657f, 1.0f);
    check<16, 8>(slices, 3.5657f, 1.0f); check<16, 16>(slices, 0.3665f, 1.0f);
    check<32, 8>(slices, 0.3665f, 1.0f);
    check<32, 16>(slices, 3.5657f, 1.0f);
    check<32, 16, false>(slices, 0.6875f, 1.875f);
  }
  for (int slices : {1, 3}) {
    check<64, 8>(slices, 0.3665f, 1.0f); check<64, 16>(slices, 3.5657f, 1.0f);
    check<64, 8, false>(slices, 0.6875f, 1.875f); check<64, 16, false>(slices, 1.125f, 0.3125f);
  }
  // 2b. Wave D1 (Q41): Persistent zero-lock DP m8 write_result for threads=64 (n128)
  //     and threads=32 (n64), covering both standard W13 (straddling n/2) and fused SwiGLU
  //     across unequal gate/up scales (0.3665..3.5657).
  check<8, 8, true, 64, true>(1, 0.3665f, 1.0f);
  check<8, 8, true, 64, true>(1, 3.5657f, 1.0f);
  check<8, 4, true, 32, true>(1, 0.3665f, 1.0f);
  check<8, 4, true, 32, true>(1, 3.5657f, 1.0f);
  check<8, 8, true, 128, true>(1, 0.3665f, 1.0f);
  check<8, 8, true, 128, true>(1, 3.5657f, 1.0f);
  // 3. Test stock marlin_moe m8 write_result across all 3 stock GEMMs:
  //    n64/t128 (nblocks=4, threads=128), n128/t128 (nblocks=8, threads=128),
  //    and n128/t256 (nblocks=8, threads=256).
  check_stock<4, 128>(0.3665f, 1.0f);
  check_stock<4, 128>(3.5657f, 1.0f);
  check_stock<8, 128>(0.3665f, 1.0f);
  check_stock<8, 128>(3.5657f, 1.0f);
  check_stock<8, 256>(0.3665f, 1.0f);
  check_stock<8, 256>(3.5657f, 1.0f);
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "shim.hpp").write_text(CPP17_SHIM_HEADER)
            source = simulator.replace("MARLIN_KERNEL_HEADER", str(ROOT / "kernels/marlin_moe_fast/kernel.h"))
            source = source.replace("SCALE_FACTOR_FN", scale_factor_fn)
            source = source.replace("PROCESS_GLOBAL_FN", process_global_fn)
            source = source.replace("REDUCER", reducer + "\n  }")
            source = source.replace("STOCK_WRITE_RESULT", stock_write_result + "\n  }")
            (path / "test.cpp").write_text(source.replace("WRITE_RESULT", fast_write_result + "\n  }"))
            subprocess.run(["g++", "-std=c++17", "-O2", "-fno-strict-aliasing", "-pthread",
                            "test.cpp", "-o", "test"], cwd=path, check=True, timeout=60)
            subprocess.run(["./test"], cwd=path, check=True, timeout=60)

    def test_test_marlin_moe_fast_default_dry_run_writes_no_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "test_marlin_moe_fast.py")],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["mode"], "dry-run")
            self.assertEqual(payload["stock_baseline"], "marlin_nvfp4_m8_k64_n128_t128")
            self.assertEqual(len(payload["variants"]), 7)
            self.assertEqual(payload["m32_variants"], [
                {"name": "marlin_nvfp4_fast_m32_k64_n128_t128_s3", "shared_memory_bytes": 26_624},
                {"name": "marlin_nvfp4_fast_m32_k64_n256_t128_s3", "shared_memory_bytes": 40_448},
            ])
            self.assertEqual([s["m"] for s in payload["bench_shapes"]], [5, 20, 40, 80])
            self.assertEqual(len(payload["m8_dp_variants"]), 5)
            self.assertEqual([s["m"] for s in payload["m8_dp_bench_shapes"]], [1, 7])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_skewed_routing_hits_target_active_expert_counts(self):
        for m_val, target in test_marlin_moe_fast.BENCH_SHAPES:
            ids = test_marlin_moe_fast.skewed_topk_ids(m_val, target)
            self.assertEqual(len(ids), m_val * 10)
            self.assertEqual(len(set(ids)), target)
            # Every token's top-10 IDs are distinct and in-range.
            for row in range(m_val):
                token_ids = ids[row * 10 : (row + 1) * 10]
                self.assertEqual(len(set(token_ids)), 10)
                self.assertTrue(all(0 <= idx < 512 for idx in token_ids))

    def test_driver_load_pack_verifies_sha256_on_every_kernel_entry(self):
        class FakeLib:
            def cuModuleLoadData(self, _mod_ptr, _buf):
                return 0

            def cuModuleGetFunction(self, _fn_ptr, _mod, _sym):
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp)
            cubin_bytes = b"FAKE_SM80_CUBIN_MARLIN_MOE_FAST"
            (pack_dir / marlin_moe_fast.CUBIN_NAME).write_bytes(cubin_bytes)
            digest = hashlib.sha256(cubin_bytes).hexdigest()
            manifest = marlin_moe_fast.manifest_for_digest(digest)
            manifest["kernels"][3]["sha256"] = "0" * 64
            (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            driver = test_marlin_moe_fast.Driver.__new__(test_marlin_moe_fast.Driver)
            driver.lib = FakeLib()
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                driver.load_pack(pack_dir)

    def test_contiguous_part1_and_part2_cover_every_tile_exactly_once(self):
        cases = [
            # (parallel, n_tiles, k_tiles, grid_dim)
            (0, 10, 40, 296),       # empty
            (1, 5, 40, 296),        # global_mn_tiles << gridDim.x (part1 == 0)
            (10, 10, 40, 296),      # global_mn_tiles < gridDim.x (part1 == 0)
            (29, 10, 40, 296),      # 290 < 296 (part1 == 0)
            (30, 10, 40, 296),      # 300 > 296, rem=4, 4*3<=296 -> part1 == 0
            (40, 10, 40, 296),      # 400 > 296, rem=104, 104*3>296 -> part1 == 1
            (59, 10, 40, 296),      # 590 == 2*296 - 2
            (60, 10, 40, 296),      # 600 > 2*296 -> part1 == 1
            (46, 10, 40, 296),      # c1 w13 n128
            (46, 20, 10, 296),      # c1 w2 n128
            (46, 10, 10, 296),      # c1 w2 n256
            (215, 10, 40, 296),     # c16 w13 n128
            (215, 20, 10, 296),     # c16 w2 n128
            (215, 10, 10, 222),     # c16 w2 n256 (3 CTAs/SM)
            (390, 10, 40, 296),     # prefill M=80 w13 n128
            (390, 20, 10, 296),     # prefill M=80 w2 n128
            (390, 5, 40, 222),      # prefill M=80 w13 n256
            (390, 20, 5, 222),      # prefill M=80 w2 k128
        ]
        for parallel, n_tiles, k_tiles, grid_dim in cases:
            segments, fast_reads, stock_reads = simulate_part1_part2_coverage(
                parallel, n_tiles, k_tiles, grid_dim
            )
            covered: dict[tuple[int, int], list[tuple[int, int]]] = {}
            for par_id, slice_col, ks, ke in segments:
                self.assertTrue(0 <= par_id < parallel)
                self.assertTrue(0 <= slice_col < n_tiles)
                self.assertTrue(0 <= ks < ke <= k_tiles)
                covered.setdefault((par_id, slice_col), []).append((ks, ke))

            self.assertEqual(
                len(covered),
                parallel * n_tiles,
                msg=f"tile count mismatch for {(parallel, n_tiles, k_tiles, grid_dim)}",
            )
            for key, ranges in covered.items():
                ranges.sort()
                cursor = 0
                for ks, ke in ranges:
                    self.assertEqual(
                        ks,
                        cursor,
                        msg=f"gap or overlap on tile {key} for {(parallel, n_tiles, k_tiles, grid_dim)}: {ranges}",
                    )
                    cursor = ke
                self.assertEqual(cursor, k_tiles)
            self.assertLessEqual(fast_reads, stock_reads)

        # Quantify the read_moe_block_data reduction on c16 w2 (215 experts, n_tiles=20, grid=296).
        _, fast_reads, stock_reads = simulate_part1_part2_coverage(215, 20, 10, 296)
        self.assertLess(fast_reads, stock_reads // 4)

    def test_zero_lock_dp_partition_covers_every_tile_once_with_a_reuse(self):
        cases = [
            # (parallel, n_tiles, grid_dim)
            (0, 20, 200),     # empty
            (1, 20, 200),     # M=1 single expert W13 n64 (20 < 200)
            (10, 20, 200),    # M=1 MTP Layer 48 W13 n64 (200 == 200)
            (10, 40, 400),    # M=1 MTP Layer 48 W2 n64 (400 == 400)
            (55, 10, 444),    # M=7 c1 target W13 n128 (550 > 444)
            (55, 20, 444),    # M=7 c1 target W2 n128 (1100 > 444)
            (70, 10, 444),    # M=7 spread W13 n128 (700 > 444)
            (80, 20, 444),    # M=8 spread W2 n128 (1600 > 444)
            (10, 10, 1),      # grid_dim == 1
        ]
        for parallel, n_tiles, grid_dim in cases:
            global_mn_tiles = parallel * n_tiles
            dp_base = global_mn_tiles // grid_dim
            dp_rem = global_mn_tiles % grid_dim
            seen: list[tuple[int, int]] = []
            dp_reads = 0
            strided_reads = 0
            for bid in range(grid_dim):
                dp_count = dp_base + (1 if bid < dp_rem else 0)
                start = bid * dp_base + (bid if bid < dp_rem else dp_rem)
                block_id = -1
                for tile in range(start, start + dp_count):
                    par_id = tile // n_tiles
                    slice_col = tile % n_tiles
                    if par_id != block_id:
                        dp_reads += 1
                        block_id = par_id
                    seen.append((par_id, slice_col))
                s_block_id = -1
                for tile in range(bid, global_mn_tiles, grid_dim):
                    par_id = tile // n_tiles
                    if par_id != s_block_id:
                        strided_reads += 1
                        s_block_id = par_id
            expected = [(p, c) for p in range(parallel) for c in range(n_tiles)]
            self.assertEqual(seen, expected, msg=f"case {(parallel, n_tiles, grid_dim)}")
            self.assertLessEqual(dp_reads, strided_reads)
        # Verify M=7 W2 (55 experts, n_tiles=20, grid=444) significantly reduces block reads vs strided.
        global_mn_tiles = 55 * 20
        dp_base, dp_rem = divmod(global_mn_tiles, 444)
        dp_reads = sum(
            len({t // 20 for t in range(b * dp_base + min(b, dp_rem), b * dp_base + min(b, dp_rem) + dp_base + (b < dp_rem))})
            for b in range(444)
        )
        self.assertLess(dp_reads, global_mn_tiles // 2)

    def test_interleaved_repack_mapping_and_scale_permutation(self):
        # Verify the exact half-interleave mapping for Qwen W13 (size_n = 1280, groups = 160).
        size_n = 1280
        half = size_n >> 1
        mapped = [
            ((size_n >> 1) + (n >> 1)) if (n & 1) else (n >> 1)
            for n in range(size_n)
        ]
        # Bijection over [0, size_n), alternating [gate_j, up_j] = [j, half + j].
        self.assertEqual(sorted(mapped), list(range(size_n)))
        for j in range(half):
            self.assertEqual(mapped[2 * j], j)
            self.assertEqual(mapped[2 * j + 1], half + j)

        # Verify bit-identical equivalence between:
        #   (A) pre-interleaving input columns [g0, u0, g1, u1, ...] then standard scale permutation
        #   (B) marlin_nvfp4_process_scales_interleaved directly on [g0..g639 | u0..u639]
        groups = 160
        orig_scales = [[(n * 131 + g * 17) & 0xFF for g in range(groups)] for n in range(size_n)]
        interleaved_scales = [orig_scales[mapped[n]] for n in range(size_n)]

        def standard_scale_fetch(table, index):
            lane4 = index & 3
            permuted_index = (index & ~3) | ((lane4 & 1) << 1) | ((lane4 & 2) >> 1)
            group = permuted_index // size_n
            within = permuted_index % size_n
            local = within % 64
            scale_perm = (local // 8) + 8 * (local % 8)
            source_within = (within // 64) * 64 + scale_perm
            source_n = source_within % size_n
            source_group_row = (group * size_n + source_within) // size_n
            return table[source_n][source_group_row]

        def interleaved_scale_fetch(table, index):
            lane4 = index & 3
            permuted_index = (index & ~3) | ((lane4 & 1) << 1) | ((lane4 & 2) >> 1)
            group = permuted_index // size_n
            within = permuted_index % size_n
            local = within % 64
            scale_perm = (local // 8) + 8 * (local % 8)
            source_within = (within // 64) * 64 + scale_perm
            source_n = source_within % size_n
            source_group_row = (group * size_n + source_within) // size_n
            src_n = ((size_n >> 1) + (source_n >> 1)) if (source_n & 1) else (source_n >> 1)
            return table[src_n][source_group_row]

        # Check all entries of group 0, group 1, and last group (plus stride boundaries).
        for group_idx in (0, 1, 79, groups - 1):
            base = group_idx * size_n
            for offset in range(size_n):
                idx = base + offset
                self.assertEqual(
                    interleaved_scale_fetch(orig_scales, idx),
                    standard_scale_fetch(interleaved_scales, idx),
                )

        # Verify source file defines both symbols with odd size_n guards.
        cu_src = (ROOT / "kernels" / "marlin_moe_fast" / "marlin_moe_fast.cu").read_text(encoding="utf-8")
        self.assertIn("extern \"C\" __global__ void marlin_repack_nvfp4_interleaved(", cu_src)
        self.assertIn("extern \"C\" __global__ void marlin_nvfp4_process_scales_interleaved(", cu_src)
        self.assertGreaterEqual(cu_src.count("if (size_n & 1) return;"), 2)


if __name__ == "__main__":
    unittest.main()
