"""CPU unit tests and C++17 host-compiled parity tests for Inkling-2-Mini MoE SM80 CUDA kernels (Unit I4)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from tools import inkling_moe_cuda, reference_inkling2 as ref, test_inkling_moe_cuda

ROOT = Path(__file__).resolve().parents[1]

ALIGN_PTXAS_RESOURCES = {
    "marlin_moe_align8_fast_e128_k8": (46, 8_992),
    "marlin_moe_align16_fast_e128_k8": (46, 8_992),
    "marlin_moe_align32_fast_e128_k8": (46, 8_992),
    "marlin_moe_align64_fast_e128_k8": (46, 8_992),
    "router_sigmoid_top8_align8_m64_e128_k8_cuda": (41, 11_028),
    "router_sigmoid_top8_align16_m64_e128_k8_cuda": (41, 11_028),
    "router_sigmoid_top8_align8_m64_fast_e128_k8_cuda": (48, 11_028),
    "router_sigmoid_top8_align16_m64_fast_e128_k8_cuda": (48, 11_028),
}
PTXAS_RECORD = """\
ptxas info    : Compiling entry function '{name}' for 'sm_80'
ptxas info    : Function properties for {name}
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used {registers} registers, {smem_bytes} bytes smem
"""

SAMPLE_PTXAS_OUTPUT = """\
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'marlin_mxfp8_m8_k128_n128_t256' for 'sm_80'
ptxas info    : Function properties for marlin_mxfp8_m8_k128_n128_t256
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 96 registers, 0 bytes smem, 448 bytes cmem[0]
ptxas info    : Compiling entry function 'marlin_mxfp8_m8_k64_n128_t128' for 'sm_80'
ptxas info    : Function properties for marlin_mxfp8_m8_k64_n128_t128
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 88 registers, 0 bytes smem, 448 bytes cmem[0]
ptxas info    : Compiling entry function 'marlin_mxfp8_m8_k128_n64_t128' for 'sm_80'
ptxas info    : Function properties for marlin_mxfp8_m8_k128_n64_t128
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 84 registers, 0 bytes smem, 448 bytes cmem[0]
ptxas info    : Compiling entry function 'marlin_repack_mxfp8' for 'sm_80'
ptxas info    : Function properties for marlin_repack_mxfp8
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, 0 bytes smem, 384 bytes cmem[0]
ptxas info    : Compiling entry function 'marlin_mxfp8_process_scales' for 'sm_80'
ptxas info    : Function properties for marlin_mxfp8_process_scales
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 24 registers, 0 bytes smem, 376 bytes cmem[0]
ptxas info    : Compiling entry function 'marlin_moe_align8_e128_k8' for 'sm_80'
ptxas info    : Function properties for marlin_moe_align8_e128_k8
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 31 registers, 18976 bytes smem, 400 bytes cmem[0]
ptxas info    : Compiling entry function 'router_sigmoid_top8_bf16_cuda' for 'sm_80'
ptxas info    : Function properties for router_sigmoid_top8_bf16_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, 0 bytes smem, 400 bytes cmem[0]
ptxas info    : Compiling entry function 'router_sigmoid_top8_f32_cuda' for 'sm_80'
ptxas info    : Function properties for router_sigmoid_top8_f32_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, 0 bytes smem, 400 bytes cmem[0]
ptxas info    : Compiling entry function 'softcapped_swiglu_interleaved_cuda' for 'sm_80'
ptxas info    : Function properties for softcapped_swiglu_interleaved_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 28 registers, 0 bytes smem, 388 bytes cmem[0]
ptxas info    : Compiling entry function 'moe_reduce_top8_bf16_cuda' for 'sm_80'
ptxas info    : Function properties for moe_reduce_top8_bf16_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 26 registers, 0 bytes smem, 384 bytes cmem[0]
""" + "".join(
    PTXAS_RECORD.format(name=name, registers=registers, smem_bytes=smem_bytes)
    for name, (registers, smem_bytes) in ALIGN_PTXAS_RESOURCES.items()
)

# Minimal C++17 barrier + CUDA intrinsic shims (compiled with g++ -std=c++17 -O2 -pthread).
CPP17_SHIM_HEADER = r'''
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#define __global__
#define __launch_bounds__(threads)
#define __device__
#define __forceinline__ inline
#define __host__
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

static inline int32_t __float_as_int(float f) {
  int32_t v;
  std::memcpy(&v, &f, sizeof(v));
  return v;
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

using std::isfinite;
using std::min;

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
dim3_shim gridDim{1, 1, 1};

Cpp17Barrier* g_block_barrier = nullptr;
Cpp17Barrier* g_warp_barriers[32] = {nullptr};
std::array<uint32_t, 1024> g_warp_u32;
std::array<int32_t, 1024> g_warp_i32;
std::array<float, 1024> g_warp_f32;
alignas(16) int4 g_dynamic_smem[4096];

static inline void __trap() { std::abort(); }
static inline void __syncthreads() { g_block_barrier->arrive_and_wait(); }
static inline void __syncwarp() { g_warp_barriers[threadIdx.x / 32]->arrive_and_wait(); }
static inline int4 make_int4(int x, int y, int z, int w) { return {x, y, z, w}; }

static inline unsigned atomicAdd(uint32_t* p, unsigned x) {
  return __atomic_fetch_add(p, x, __ATOMIC_RELAXED);
}

static inline int __popc(unsigned x) { return __builtin_popcount(x); }
static inline int __ffs(unsigned x) { return x == 0 ? 0 : (__builtin_ctz(x) + 1); }

static inline unsigned __match_any_sync(unsigned mask, int value) {
  assert(mask == 0xffffffffu);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  g_warp_i32[tid] = value;
  g_warp_barriers[warp]->arrive_and_wait();
  unsigned peers = 0u;
  const int base = warp << 5;
  for (int lane = 0; lane < 32; ++lane) {
    if (g_warp_i32[base + lane] == value) peers |= (1u << lane);
  }
  g_warp_barriers[warp]->arrive_and_wait();
  return peers;
}

static inline int __shfl_up_sync(unsigned mask, int value, int delta) {
  assert(mask == 0xffffffffu);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  g_warp_i32[tid] = value;
  g_warp_barriers[warp]->arrive_and_wait();
  int res = (tid & 31) >= delta ? g_warp_i32[tid - delta] : value;
  g_warp_barriers[warp]->arrive_and_wait();
  return res;
}

static inline float __shfl_xor_sync(unsigned mask, float value, int lane_mask) {
  assert(mask == 0xffffffffu);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  g_warp_f32[tid] = value;
  g_warp_barriers[warp]->arrive_and_wait();
  float res = g_warp_f32[tid ^ lane_mask];
  g_warp_barriers[warp]->arrive_and_wait();
  return res;
}

static inline int32_t __shfl_xor_sync(unsigned mask, int32_t value, int lane_mask) {
  assert(mask == 0xffffffffu);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  g_warp_i32[tid] = value;
  g_warp_barriers[warp]->arrive_and_wait();
  int32_t res = g_warp_i32[tid ^ lane_mask];
  g_warp_barriers[warp]->arrive_and_wait();
  return res;
}

static inline int __any_sync(unsigned mask, int predicate) {
  assert(mask == 0xffffffffu);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  g_warp_u32[tid] = predicate ? 1u : 0u;
  g_warp_barriers[warp]->arrive_and_wait();
  const int base = warp << 5;
  int any = 0;
  for (int lane = 0; lane < 32; ++lane) {
    if (g_warp_u32[base + lane]) any = 1;
  }
  g_warp_barriers[warp]->arrive_and_wait();
  return any;
}

namespace marlin {
static constexpr int div_ceil(int a, int b) { return (a + b - 1) / b; }
static inline void cp_async1_ca_pred(void* smem_ptr, const void* glob_ptr, bool pred = true) {
  if (pred) {
    *reinterpret_cast<uint32_t*>(smem_ptr) = *reinterpret_cast<const uint32_t*>(glob_ptr);
  }
}
static inline void cp_async_fence() {}
template <int n>
static inline void cp_async_wait() {}
}  // namespace marlin

template <typename Fn>
static void launch_grid(dim3_shim grid, dim3_shim block, Fn&& fn) {
  assert(block.y == 1 && block.z == 1 && (block.x % 32 == 0) && block.x <= 1024);
  gridDim = grid;
  blockDim = block;
  Cpp17Barrier blk_bar(block.x);
  std::vector<std::unique_ptr<Cpp17Barrier>> wbars;
  int nwarps = block.x / 32;
  for (int w = 0; w < nwarps; ++w) {
    wbars.push_back(std::make_unique<Cpp17Barrier>(32));
    g_warp_barriers[w] = wbars.back().get();
  }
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


def _extract_repack_source_for_host() -> str:
    src = (ROOT / "kernels" / "inkling_moe_cuda" / "repack_mxfp8.cu").read_text(encoding="utf-8")
    src = src.replace('#include "marlin.cuh"', "")
    src = src.replace("extern __shared__ int4 sh[];", "int4* sh = g_dynamic_smem;")
    return src.replace("../marlin_moe_fast/kernel.h", str(ROOT / "kernels/marlin_moe_fast/kernel.h"))


def _extract_inkling_moe_source_for_host() -> str:
    src = (ROOT / "kernels" / "inkling_moe_cuda" / "inkling_moe.cu").read_text(encoding="utf-8")
    src = src.replace("#include <cuda_bf16.h>", "")
    return src.replace("../marlin_moe_fast/kernel.h", str(ROOT / "kernels/marlin_moe_fast/kernel.h"))


def _validate_rust_grid_grammar(grid_text: str) -> None:
    """Validate grid string matches runtime/src/executor/grid.rs grammar."""
    text = grid_text.strip()
    assert text.startswith("(") and text.endswith(")"), f"invalid grid: {grid_text}"
    pos = 1

    def skip_ws() -> None:
        nonlocal pos
        while pos < len(text) and text[pos].isspace():
            pos += 1

    def parse_expr() -> int:
        nonlocal pos
        val = parse_primary()
        while True:
            skip_ws()
            if pos < len(text) and text[pos] == "*":
                pos += 1
                val *= parse_primary()
            else:
                return val

    def parse_primary() -> int:
        nonlocal pos
        skip_ws()
        if text.startswith("cdiv", pos):
            pos += 4
            skip_ws()
            assert text[pos] == "(", f"expected ( in {grid_text}"
            pos += 1
            num = parse_expr()
            skip_ws()
            assert text[pos] == ",", f"expected , in {grid_text}"
            pos += 1
            den = parse_expr()
            skip_ws()
            assert text[pos] == ")", f"expected ) in {grid_text}"
            pos += 1
            assert den > 0
            return (num + den - 1) // den
        if pos < len(text) and text[pos] in ("M", "B", "N"):
            pos += 1
            return 1
        start = pos
        while pos < len(text) and text[pos].isdigit():
            pos += 1
        assert pos > start, f"unexpected token at {pos} in {grid_text}"
        val = int(text[start:pos])
        assert val > 0
        return val

    for idx in range(3):
        val = parse_expr()
        assert val > 0
        skip_ws()
        if idx < 2:
            assert text[pos] == ",", f"expected comma {idx} in {grid_text}"
            pos += 1
    assert text[pos] == ")" and pos + 1 == len(text), f"trailing text in {grid_text}"


class InklingMoeCudaPackTest(unittest.TestCase):
    def test_build_inkling_moe_cuda_and_manifest_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            invocations_log = tmp_path / "nvcc_calls.log"
            fake_nvcc = tmp_path / "fake_nvcc.sh"
            fake_nvcc.write_text(
                "#!/bin/sh\n"
                f"printf '%s\\n' \"$*\" >> {invocations_log}\n"
                "out=''\n"
                "src=''\n"
                "while [ $# -gt 0 ]; do\n"
                "  if [ \"$1\" = '-o' ]; then out=\"$2\"; shift 2; continue; fi\n"
                "  src=\"$1\"\n"
                "  shift\n"
                "done\n"
                "printf 'FAKE_SM80_CUBIN:%s' \"$(basename \"$src\")\" > \"$out\"\n"
                "cat >&2 <<'EOF'\n"
                + SAMPLE_PTXAS_OUTPUT
                + "EOF\n",
                encoding="utf-8",
            )
            fake_nvcc.chmod(fake_nvcc.stat().st_mode | stat.S_IEXEC)

            out_dir = tmp_path / "inkling_moe_cuda"
            manifest = inkling_moe_cuda.build_inkling_moe_cuda(out_dir, nvcc=str(fake_nvcc))

            # Verify nvcc flags included -I kernels/marlin_moe, -arch=sm_80, -cubin, --ptxas-options=-v
            calls = invocations_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(calls), 3)
            for call in calls:
                self.assertIn("-arch=sm_80", call)
                self.assertIn("-cubin", call)
                self.assertIn("--ptxas-options=-v", call)
                include = "marlin_moe_fast" if "marlin_mxfp8.cu " in (call + " ") else "marlin_moe"
                self.assertIn(f"-I{ROOT / 'kernels' / include}", call.split())

            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                manifest["target"],
                {"backend": "cuda", "architecture": 80, "warp_size": 32},
            )
            expected_names = [
                "marlin_mxfp8_m8_k128_n128_t256",
                "marlin_mxfp8_m8_k64_n128_t128",
                "marlin_mxfp8_m8_k128_n64_t128",
                "marlin_mxfp8_m8_k64_n256_t128_s3",
                "marlin_mxfp8_m8_k64_n128_t128_s3",
                "marlin_mxfp8_m16_k64_n256_t128_s3",
                "marlin_mxfp8_m16_k64_n128_t128_s3",
                "marlin_mxfp8_m32_k64_n128_t128_s3",
                "marlin_mxfp8_m32_k64_n256_t128_s3",
                "marlin_mxfp8_m64_k64_n128_t128_s3",
                "marlin_mxfp8_m64_k64_n256_t256_s3",
                "marlin_mxfp8_m8_k64_n128_t128_swiglu",
                "marlin_mxfp8_m8_k64_n256_t128_s3_swiglu",
                "marlin_mxfp8_m8_k64_n128_t128_s3_swiglu",
                "marlin_mxfp8_m16_k64_n256_t128_s3_swiglu",
                "marlin_mxfp8_m16_k64_n128_t128_s3_swiglu",
                "marlin_mxfp8_m32_k64_n128_t128_s3_swiglu",
                "marlin_mxfp8_m32_k64_n256_t128_s3_swiglu",
                "marlin_mxfp8_m64_k64_n128_t128_s3_swiglu",
                "marlin_mxfp8_m64_k64_n256_t256_s3_swiglu",
                "marlin_repack_mxfp8",
                "marlin_mxfp8_process_scales",
                "marlin_moe_align8_e128_k8",
                "marlin_moe_align16_e128_k8",
                "marlin_moe_align32_e128_k8",
                "marlin_moe_align8_fast_e128_k8",
                "marlin_moe_align16_fast_e128_k8",
                "marlin_moe_align32_fast_e128_k8",
                "marlin_moe_align64_fast_e128_k8",
                "router_sigmoid_top8_bf16_cuda",
                "router_sigmoid_top8_f32_cuda",
                "softcapped_swiglu_interleaved_cuda",
                "moe_reduce_top8_bf16_cuda",
                "router_sigmoid_top8_align8_e128_k8_cuda",
                "router_sigmoid_top8_align16_e128_k8_cuda",
                "router_sigmoid_top8_align8_m64_e128_k8_cuda",
                "router_sigmoid_top8_align16_m64_e128_k8_cuda",
                "router_sigmoid_top8_align8_m64_fast_e128_k8_cuda",
                "router_sigmoid_top8_align16_m64_fast_e128_k8_cuda",
            ]
            self.assertEqual([k["name"] for k in manifest["kernels"]], expected_names)

            saved = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, manifest)

            sample_ptxas = inkling_moe_cuda.parse_ptxas_v(SAMPLE_PTXAS_OUTPUT)
            for kernel in manifest["kernels"]:
                fast_align = kernel["name"] in ALIGN_PTXAS_RESOURCES
                self.assertEqual(kernel["entry_symbol"], kernel["name"])
                self.assertEqual(kernel["hidden_arguments"], [])
                _validate_rust_grid_grammar(kernel["grid"])
                cubin_bytes = (out_dir / kernel["cubin"]).read_bytes()
                self.assertEqual(kernel["sha256"], hashlib.sha256(cubin_bytes).hexdigest())
                if kernel["name"] in sample_ptxas:
                    self.assertEqual(kernel["ptxas"]["spill_stores_bytes"], 0)
                    self.assertEqual(kernel["ptxas"]["spill_loads_bytes"], 0)
                if kernel["name"].startswith("marlin_mxfp8_m"):
                    self.assertEqual(kernel["arguments"], inkling_moe_cuda.arguments(inkling_moe_cuda.GEMM_ARGUMENTS))
                    self.assertEqual(kernel["constexprs"].get("FUSE_SWIGLU", 0), int(kernel["name"].endswith("_swiglu")))
                    self.assertEqual(kernel["constexprs"]["GROUP_BLOCKS"], 2)
                    block_size = next(m for m in (8, 16, 32, 64) if f"_m{m}_" in kernel["name"])
                    self.assertEqual(kernel["constexprs"]["MOE_BLOCK_SIZE"], block_size)
                    self.assertEqual(kernel["constexprs"]["STAGES"], 3 if "_s3" in kernel["name"] else 4)
                if kernel["name"].startswith("router_sigmoid_top8_align"):
                    self.assertEqual([arg["name"] for arg in kernel["arguments"]], [
                        "logits", "bias", "topk_ids", "topk_weights", "sorted_token_ids",
                        "expert_ids", "total_tokens_post_pad", "route_scale", "logits_stride",
                        "tokens", "max_num_tokens_padded", "max_num_m_blocks",
                    ])
                    warps = 32 if "_m64_e128_" in kernel["name"] else 8
                    self.assertEqual((kernel["num_warps"], kernel["shared_memory_bytes"]), (warps, 0))
                    self.assertEqual(kernel["constexprs"]["MAX_TOKENS"], 64 if "_m64_" in kernel["name"] else 16)
                if kernel["name"].startswith("marlin_moe_align"):
                    block_size = next(m for m in (8, 16, 32, 64) if f"align{m}_" in kernel["name"])
                    self.assertEqual(kernel["constexprs"]["MOE_BLOCK_SIZE"], block_size)
                    self.assertEqual(kernel["constexprs"]["MAX_TOKENS"], 1024)
                    self.assertEqual((kernel["num_warps"], kernel["shared_memory_bytes"]), (32 if fast_align else 8, 0))

    def test_fast_alignment_static_shared_memory_budgets(self):
        with mock.patch.object(inkling_moe_cuda.subprocess, "run") as run:
            for name, (registers, budget) in ALIGN_PTXAS_RESOURCES.items():
                with self.subTest(kernel=name):
                    source = Path("repack_mxfp8.cu" if name.startswith("marlin_") else "inkling_moe.cu")
                    run.return_value = subprocess.CompletedProcess([], 0, "", SAMPLE_PTXAS_OUTPUT)
                    stats = inkling_moe_cuda.compile_cubin("nvcc", source, Path("unused.cubin"))
                    self.assertEqual(stats[name]["smem_bytes"], budget)

                    at_budget = PTXAS_RECORD.format(name=name, registers=registers, smem_bytes=budget)
                    over_budget = PTXAS_RECORD.format(name=name, registers=registers, smem_bytes=budget + 1)
                    run.return_value.stderr = SAMPLE_PTXAS_OUTPUT.replace(at_budget, over_budget)
                    with self.assertRaisesRegex(
                        RuntimeError, rf"{name}: expected smem_bytes <= {budget} from ptxas, got {budget + 1}$"
                    ):
                        inkling_moe_cuda.compile_cubin("nvcc", source, Path("unused.cubin"))

    @unittest.skipUnless(os.environ.get("NVCC"), "set NVCC to compile for SM80 and read ptxas -v")
    def test_sm80_build_has_no_spills_or_stack_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = inkling_moe_cuda.build_inkling_moe_cuda(Path(tmp))
        self.assertEqual(len(manifest["kernels"]), 39)
        for kernel in manifest["kernels"]:
            stats = kernel["ptxas"]
            self.assertEqual(
                (stats["stack_frame_bytes"], stats["spill_stores_bytes"], stats["spill_loads_bytes"]),
                (0, 0, 0), kernel["name"])
            if "_m64_fast_e128_k8_cuda" in kernel["name"]:
                self.assertLessEqual(stats["smem_bytes"], 11_028)
            if kernel["name"].startswith("marlin_moe_align"):
                self.assertLessEqual(stats["smem_bytes"], 24 * 1024)
                self.assertEqual(kernel["shared_memory_bytes"], 0)
            if kernel["name"].startswith(("marlin_mxfp8_m32_", "marlin_mxfp8_m64_")):
                self.assertLessEqual(stats["smem_bytes"] + kernel["shared_memory_bytes"], 99 * 1024)

    def test_mxfp8_shared_memory_bounds_match_marlin_template(self):
        sm80_optin_smem = 166_912
        expected = {
            "marlin_mxfp8_m8_k128_n128_t256": 77_952,
            "marlin_mxfp8_m8_k64_n128_t128": 39_040,
            "marlin_mxfp8_m8_k128_n64_t128": 44_160,
            "marlin_mxfp8_m8_k64_n256_t128_s3": 54_912,
            "marlin_mxfp8_m8_k64_n128_t128_s3": 29_568,
            "marlin_mxfp8_m16_k64_n256_t128_s3": 57_088,
            "marlin_mxfp8_m16_k64_n128_t128_s3": 31_744,
            "marlin_mxfp8_m32_k64_n128_t128_s3": 38_144,
            "marlin_mxfp8_m32_k64_n256_t128_s3": 63_488,
            "marlin_mxfp8_m64_k64_n128_t128_s3": 50_944,
            "marlin_mxfp8_m64_k64_n256_t256_s3": 76_288,
        }
        for name, tk, tn, threads, stages, moe_block_size in inkling_moe_cuda.MXFP8_GEMM_CONFIGS:
            shared = inkling_moe_cuda.kernel_cache_size_mxfp8(tk, tn, stages, moe_block_size)
            self.assertEqual(shared, expected[name])
            # Re-derive in int4 units directly from marlin_template.h formulas:
            thread_n_blocks = tn // 16
            thread_k_blocks = tk // 16
            group_blocks = 2
            pack_factor = 4
            sh_new = moe_block_size // 4 + moe_block_size // 4 + moe_block_size // 2
            b_sh_stride = ((thread_n_blocks * 16) * 16 // pack_factor) // 4
            b_sh_stage = b_sh_stride * thread_k_blocks
            sh_b_size = stages * b_sh_stage
            thread_m_blocks = max(1, moe_block_size // 16)
            sh_red_size = (2 * thread_n_blocks + 1) * 16 * thread_m_blocks
            sh_bias_size = thread_n_blocks * 16 // 8
            sh_b_red_bias = max(sh_b_size, sh_red_size, min(sh_b_size, sh_red_size) + sh_bias_size)
            s_sh_stride = (16 * thread_n_blocks) // 16  # is_8bit_scale = true
            s_tb_groups = thread_k_blocks // group_blocks
            sh_s_size = stages * s_tb_groups * s_sh_stride
            a_sh_stride = (16 * thread_k_blocks) // 8
            # Stage offsets step by moe_block_size. The last stage holds a full a_sh_stage.
            sh_a_size = ((stages - 1) * moe_block_size + 16 * thread_m_blocks) * a_sh_stride
            total_bytes = (sh_new + sh_b_red_bias + sh_s_size + sh_a_size) * 16
            self.assertEqual(shared, total_bytes)
            # Every Inkling-2-Mini MoE shape (w13: 2304x2304, w2: 2304x1152) is divisible by tile.
            self.assertEqual(2304 % tn, 0)
            self.assertEqual(2304 % tk, 0)
            self.assertEqual(1152 % tk, 0)
            # Fits >= 2 CTAs/SM in SM80 163 KiB dynamic smem.
            self.assertGreaterEqual(sm80_optin_smem // (shared + 1536), 2)
            if threads == 128 and tn <= 128 and moe_block_size < 64:
                self.assertLess(shared, 48 * 1024)

    def test_dry_run_default_writes_no_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "test_inkling_moe_cuda.py")],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["mode"], "dry-run")
            self.assertEqual(len(payload["kernels"]), 39)
            self.assertEqual(payload["parity_m_values"], [1, 5, 8, 16, 32, 65, 80, 256, 512, 513, 777, 1024])
            self.assertTrue({0, 1, 31, 63, 64, 65, 512, 1024}.issubset(payload["align_m_values"]))
            self.assertEqual(payload["align_block_sizes"], [8, 16, 32, 64])
            self.assertIn("marlin_mxfp8_m8_k64_n128_t128_s3_swiglu", payload["mxfp8_shared_memory_bytes"])
            self.assertEqual(payload["shapes"]["E"], 128)
            self.assertEqual(payload["shapes"]["TOPK"], 8)
            self.assertEqual(payload["shapes"]["w13"], [2304, 2304])
            self.assertEqual(payload["shapes"]["w2"], [2304, 1152])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_nvfp4_pack_discovery_and_cli_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ink = root / "inkling_moe_cuda"
            fast = root / "marlin_moe_fast"
            stock = root / "marlin_moe"
            final = root / "marlin_moe-final"
            resolve = test_inkling_moe_cuda.resolve_nvfp4_packs
            self.assertIsNone(resolve(ink, None, None))
            with self.assertRaisesRegex(FileNotFoundError, "NVFP4 fused parity"):
                resolve(ink, None, fast)
            fast.mkdir()
            (fast / "manifest.json").touch()
            with self.assertRaisesRegex(FileNotFoundError, "marlin_moe/manifest.json"):
                resolve(ink, None, None)
            for directory in (stock, final):
                directory.mkdir()
                (directory / "manifest.json").touch()
                self.assertEqual(resolve(ink, None, None), (directory, fast))

            renamed = fast.rename(root / "custom-fast")
            self.assertEqual(resolve(ink, stock, renamed), (stock, renamed))
            with self.assertRaisesRegex(FileNotFoundError, "marlin_moe_fast/manifest.json"):
                resolve(ink, stock, None)
            with mock.patch.object(test_inkling_moe_cuda, "execute_device_checks",
                                   return_value={}) as execute, mock.patch("builtins.print"):
                test_inkling_moe_cuda.main(["--execute", "--device", "3", "--kernels", str(ink),
                                            "--marlin-kernels", str(stock),
                                            "--marlin-fast-kernels", str(renamed),
                                            "--router-m64-1warp-kernels", str(root / "archive")])
                execute.assert_called_once_with(ink, device_idx=3, marlin_kernels=stock,
                                                marlin_fast_kernels=renamed,
                                                router_m64_1warp_kernels=root / "archive")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires CPU PyTorch tensors")
    def test_nvfp4_launch_pairs_match_grids_and_repoison_scratch(self):
        import torch
        from tools import marlin_moe_fast

        fast = {entry["name"]: (entry, entry["name"])
                for entry in marlin_moe_fast.manifest_for_digest("test")["kernels"]}
        prep = {name: name for name in ("marlin_zero_i32", "marlin_repack_nvfp4", "marlin_nvfp4_scale_reduce",
                                        "marlin_nvfp4_process_scales", "marlin_nvfp4_process_global_scales")}
        driver = mock.Mock()
        driver.load_pack.side_effect = [prep, fast]
        launches = []
        stream = 123

        def launch(entry, grid, block, shared, args, cuda_stream):
            self.assertEqual(cuda_stream, stream)
            if entry == "marlin_nvfp4_process_global_scales":
                src, dst, _, experts, stride = args
                self.assertEqual((experts, stride), (2, 1))
                dst.copy_(src)
            elif entry == "standalone":
                raw, out, *_ = args
                out.copy_(raw[:, ::2])
            elif isinstance(entry, tuple):
                spec, name = entry
                arg = dict(zip((a["name"] for a in spec["arguments"]), args, strict=True))
                self.assertEqual(arg["global_scale"].tolist(), [0.125, 0.375])
                self.assertEqual(arg["use_fp32_reduce"], 1)
                self.assertTrue(arg["C_tmp"].isnan().all())
                self.assertTrue(arg["C"].isnan().all())
                tile = spec["constexprs"]
                tiles = (arg["num_tokens_past_padded"].item() // tile["MOE_BLOCK_SIZE"]
                         * (arg["prob_n"] // tile["THREAD_N"]))
                slices, rem = divmod(grid[0], tiles)
                self.assertEqual(rem, 0)
                # global_reduce_fp32 stores one tb_m x tb_n FP32 tile per lock slot.
                self.assertGreaterEqual(
                    arg["C_tmp"].numel(), grid[0] * max(16, tile["MOE_BLOCK_SIZE"]) * tile["THREAD_N"])
                if slices > 1:
                    arg["C_tmp"][0] = 13
                arg["C"].fill_(0.5)
                launches.append((name, slices, grid, block, shared))

        driver.launch.side_effect = launch
        result = test_inkling_moe_cuda.check_nvfp4_fused(
            driver, ("stock", "fast"), "standalone", "cpu", stream, 74, np.random.default_rng(5))
        self.assertEqual(set(result), {
            f"marlin_nvfp4_fast_m{m}_k64_n{n}_t{n if m == 64 else 128}_s3_swiglu"
            for m in (8, 16, 32, 64) for n in (128, 256)
        })
        self.assertEqual(len(launches), 32)
        for reference, candidate in zip(launches[::2], launches[1::2], strict=True):
            self.assertEqual(candidate, (reference[0] + "_swiglu", *reference[1:]))
        for name, cases in result.items():
            for slices in (1, 2):
                self.assertEqual(cases[f"slices_{slices}"]["max_ulp"], 0)
                self.assertIn((name, slices), [row[:2] for row in launches])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires CPU PyTorch tensors")
    def test_fused_gate_rejects_missing_partial_and_one_ulp(self):
        import torch

        scratch = torch.empty(1)
        raw, expected, candidate = torch.empty(3, 1, dtype=torch.bfloat16)
        locks = torch.empty(1, dtype=torch.int32)

        def reference(stream):
            scratch.fill_(1)
            raw.fill_(1)
            expected.fill_(1)

        def missing_partial(stream):
            candidate.copy_(expected)

        def off_by_one(stream):
            scratch.fill_(1)
            candidate.copy_(expected)
            candidate.view(torch.int16).add_(1)

        for launch, error in [(missing_partial, "partial writes"), (off_by_one, "max_ulp=1,")]:
            with self.assertRaisesRegex(AssertionError, error):
                test_inkling_moe_cuda.check_fused_w13(
                    "test", reference, launch, 123, locks, scratch, raw, expected, candidate, split_k=True)

    def test_driver_load_pack_verifies_sha256_on_every_kernel_entry(self):
        class FakeLib:
            def cuModuleLoadData(self, _mod_ptr, _buf):
                return 0

            def cuModuleGetFunction(self, _fn_ptr, _mod, _sym):
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp)
            digests = {}
            for cubin_name in (
                inkling_moe_cuda.MARLIN_MXFP8_CUBIN,
                inkling_moe_cuda.REPACK_MXFP8_CUBIN,
                inkling_moe_cuda.INKLING_MOE_CUBIN,
            ):
                data = f"FAKE_{cubin_name}".encode()
                (pack_dir / cubin_name).write_bytes(data)
                digests[cubin_name] = hashlib.sha256(data).hexdigest()
            manifest = inkling_moe_cuda.manifest_for_digests(digests)
            # Corrupt only the second kernel sharing marlin_mxfp8.cubin.
            manifest["kernels"][1]["sha256"] = "0" * 64
            (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            driver = test_inkling_moe_cuda.Driver.__new__(test_inkling_moe_cuda.Driver)
            driver.lib = FakeLib()
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                driver.load_pack(pack_dir)

    def test_cuda_source_and_dequant_h_mxfp8_invariants(self):
        mxfp8_cu = (ROOT / "kernels" / "inkling_moe_cuda" / "marlin_mxfp8.cu").read_text(encoding="utf-8")
        inkling_cu = (ROOT / "kernels" / "inkling_moe_cuda" / "inkling_moe.cu").read_text(encoding="utf-8")
        dequant_h = (ROOT / "kernels" / "marlin_moe_fast" / "dequant.h").read_text(encoding="utf-8")
        template_h = (ROOT / "kernels" / "marlin_moe_fast" / "marlin_template.h").read_text(encoding="utf-8")

        # Verify marlin_mxfp8.cu template arguments and instantiations.
        self.assertIn("vllm::kBFloat16.id(), vllm::kFE4M3fn.id(), vllm::kBFloat16.id()", mxfp8_cu)
        self.assertIn("vllm::kFE8M0fnu.id(), threads, m_blocks, n_blocks, k_blocks, m8,", mxfp8_cu)
        for name, *_ in inkling_moe_cuda.MXFP8_GEMM_CONFIGS + inkling_moe_cuda.MXFP8_SWIGLU_CONFIGS:
            self.assertIn(f"({name},", mxfp8_cu)

        # Verify dequant.h and marlin_template.h support SM80 MXFP8 + UE8M0 with dequant_skip_flop=false.
        self.assertIn("dequant<nv_bfloat162, vllm::kFE4M3fn.id(), false>", dequant_h)
        self.assertIn("dequant_fp8_scales<nv_bfloat162, vllm::kFE8M0fnu.id()>", dequant_h)
        self.assertIn("b_type == vllm::kFE4M3fn && s_type == vllm::kFE8M0fnu", template_h)
        self.assertIn("(b_type == vllm::kFE4M3fn && !(s_type == vllm::kFE8M0fnu))", template_h)

        # Verify all extern "C" symbols exist in inkling_moe.cu.
        for sym in (
            "router_sigmoid_top8_bf16_cuda",
            "router_sigmoid_top8_f32_cuda",
            "softcapped_swiglu_interleaved_cuda",
            "moe_reduce_top8_bf16_cuda",
        ):
            self.assertIn(f'extern "C" __global__ void {sym}(', inkling_cu)


@unittest.skipUnless(shutil.which("g++"), "g++ is needed for C++17 host parity checks")
class InklingMoeCudaCpp17HostParityTest(unittest.TestCase):
    def test_cpp17_host_repack_mxfp8_scales_and_dequant_roundtrip(self):
        """Compile real repack_mxfp8.cu kernels with g++ -std=c++17 -O2 and verify:
        1. Exhaustive FP8 E4M3 (all 254 finite codes) & UE8M0 (1..254) dequant.h bit-exactness.
        2. Exact byte parity of marlin_repack_mxfp8 & marlin_mxfp8_process_scales vs Python ref.
        3. Exact Marlin warp/lane unpack + dequant + scale reconstruction vs reference_inkling2.dequantize_mxfp8.
        """
        rng = np.random.default_rng(20261121)
        # Test small multi-expert shape AND real Inkling-2-Mini w2 shape (1x2304x1152).
        shapes = [
            (2, 128, 128),
            (1, 2304, 1152),
        ]

        cpp_main = r'''
#include "cpp17_shim.hpp"
#include "repack_body.inc"
#include <cstdio>
#include <fstream>

// Exact transcription of kernels/marlin_moe/dequant.h lines 359-398 and 553-565.
static inline void host_dequant_fp8_e4m3_to_bf16(int q, nv_bfloat162* frag_b) {
  constexpr int FP8_EXPONENT = 4, BF16_EXPONENT = 8;
  constexpr int RIGHT_SHIFT = BF16_EXPONENT - FP8_EXPONENT;
  constexpr int MASK = 0x7F007F00;
  int Out1 = (q & 0x80008000) | ((q & MASK) >> RIGHT_SHIFT);
  q <<= 8;
  int Out2 = (q & 0x80008000) | ((q & MASK) >> RIGHT_SHIFT);
  std::memcpy(&frag_b[1], &Out1, sizeof(nv_bfloat162));
  std::memcpy(&frag_b[0], &Out2, sizeof(nv_bfloat162));

  constexpr int BIAS_OFFSET = (1 << (BF16_EXPONENT - 1)) - (1 << (FP8_EXPONENT - 1));
  constexpr uint32_t BIAS = (BIAS_OFFSET + 127) << 23;
  float bias_f;
  std::memcpy(&bias_f, &BIAS, sizeof(float));
  nv_bfloat16 bias_bf = __float2bfloat16_rn(bias_f);
  nv_bfloat162 bias_reg{bias_bf, bias_bf};
  frag_b[1] = __hmul2(frag_b[1], bias_reg);
  frag_b[0] = __hmul2(frag_b[0], bias_reg);
}

static inline void host_dequant_ue8m0_scales(int q, nv_bfloat162* frag_s) {
  // Exact C++17 expression from dequant.h:558-564 (0xFF00FF00 is unsigned int!).
  int Out1 = (q & 0xFF00FF00) >> 1;
  q <<= 7;
  int Out2 = q & 0x7F807F80;
  std::memcpy(&frag_s[1], &Out1, sizeof(nv_bfloat162));
  std::memcpy(&frag_s[0], &Out2, sizeof(nv_bfloat162));
}

static void read_bin(const std::string& path, void* dst, size_t nbytes) {
  std::ifstream f(path, std::ios::binary);
  assert(f.good());
  f.read(reinterpret_cast<char*>(dst), nbytes);
  assert(f.good());
}

static void write_bin(const std::string& path, const void* src, size_t nbytes) {
  std::ofstream f(path, std::ios::binary);
  assert(f.good());
  f.write(reinterpret_cast<const char*>(src), nbytes);
  assert(f.good());
}

int main(int argc, char** argv) {
  assert(argc == 2);
  std::string dir = argv[1];

  // 1. Exhaustive FP8 E4M3 dequant check (all 256 byte codes -> BF16).
  uint16_t fp8_table_bf16[256];
  for (int base = 0; base < 256; base += 4) {
    // Pack order for dequant: byte0 -> frag[0].x, byte2 -> frag[0].y, byte1 -> frag[1].x, byte3 -> frag[1].y
    int q = ((base + 0) << 0) | ((base + 2) << 8) | ((base + 1) << 16) | ((base + 3) << 24);
    nv_bfloat162 fb[2];
    host_dequant_fp8_e4m3_to_bf16(q, fb);
    fp8_table_bf16[base + 0] = fb[0].x.raw;
    fp8_table_bf16[base + 1] = fb[0].y.raw;
    fp8_table_bf16[base + 2] = fb[1].x.raw;
    fp8_table_bf16[base + 3] = fb[1].y.raw;
  }
  write_bin(dir + "/fp8_dequant.bin", fp8_table_bf16, sizeof(fp8_table_bf16));

  // 2. Exhaustive UE8M0 scale dequant check (all 256 byte codes -> BF16).
  uint16_t ue8m0_table_bf16[256];
  for (int base = 0; base < 256; base += 4) {
    int q = ((base + 0) << 0) | ((base + 2) << 8) | ((base + 1) << 16) | ((base + 3) << 24);
    nv_bfloat162 fs[2];
    host_dequant_ue8m0_scales(q, fs);
    ue8m0_table_bf16[base + 0] = fs[0].x.raw;
    ue8m0_table_bf16[base + 1] = fs[0].y.raw;
    ue8m0_table_bf16[base + 2] = fs[1].x.raw;
    ue8m0_table_bf16[base + 3] = fs[1].y.raw;
  }
  write_bin(dir + "/ue8m0_dequant.bin", ue8m0_table_bf16, sizeof(ue8m0_table_bf16));

  // 3. Run real marlin_repack_mxfp8 + marlin_mxfp8_process_scales + full Marlin unpack simulation.
  const int shapes[2][3] = {{2, 128, 128}, {1, 2304, 1152}};
  for (int s_idx = 0; s_idx < 2; ++s_idx) {
    const int E = shapes[s_idx][0];
    const int N = shapes[s_idx][1];
    const int K = shapes[s_idx][2];
    const int G = K / 32;
    const size_t w_bytes = static_cast<size_t>(E) * N * K;
    const size_t s_bytes = static_cast<size_t>(E) * N * G;
    std::vector<uint8_t> w_in(w_bytes), w_out(w_bytes, 0);
    std::vector<uint8_t> s_in(s_bytes), s_out(s_bytes, 0);
    read_bin(dir + "/w_in_" + std::to_string(s_idx) + ".bin", w_in.data(), w_bytes);
    read_bin(dir + "/s_in_" + std::to_string(s_idx) + ".bin", s_in.data(), s_bytes);

    const int words_per_expert = (N * K) / 4;
    launch_grid(dim3_shim{4, E, 1}, dim3_shim{256, 1, 1}, [&]() {
      marlin_repack_mxfp8(
          reinterpret_cast<const uint32_t*>(w_in.data()),
          reinterpret_cast<uint32_t*>(w_out.data()),
          K, N, words_per_expert, words_per_expert);
    });
    launch_grid(dim3_shim{(G * N + 255) / 256, E, 1}, dim3_shim{256, 1, 1}, [&]() {
      marlin_mxfp8_process_scales(s_in.data(), s_out.data(), G, N);
    });
    write_bin(dir + "/w_out_" + std::to_string(s_idx) + ".bin", w_out.data(), w_bytes);
    write_bin(dir + "/s_out_" + std::to_string(s_idx) + ".bin", s_out.data(), s_bytes);

    // Reconstruct dequantized BF16 [E, N, K] using Marlin's exact dequant + scale indexing!
    if (s_idx == 0) {
      std::vector<uint16_t> recon(w_bytes, 0);
      const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_out.data());
      const int k_tiles = K / 16;
      const int n_tiles = N / 64;
      for (int e = 0; e < E; ++e) {
        const uint32_t* we = w32 + static_cast<size_t>(e) * words_per_expert;
        const uint8_t* se = s_out.data() + static_cast<size_t>(e) * G * N;
        for (int kt = 0; kt < k_tiles; ++kt) {
          const int g = kt / 2;  // group_blocks = 2 (group_size = 32)
          for (int nt = 0; nt < n_tiles; ++nt) {
            const int tile_off = (kt * n_tiles + nt) * 256;
            for (int lane = 0; lane < 32; ++lane) {
              // Matches marlin_template.h fetch_scales_to_registers:
              // s_sh_rd = 8 * warp_n + lane / 4 (in int2 units -> 8 bytes per group of 4 lanes)
              const int s_byte_off = g * N + nt * 64 + (lane / 4) * 8;
              int sq0, sq1;
              std::memcpy(&sq0, se + s_byte_off + 0, 4);
              std::memcpy(&sq1, se + s_byte_off + 4, 4);
              nv_bfloat162 frag_s[4];
              host_dequant_ue8m0_scales(sq0, &frag_s[0]);
              host_dequant_ue8m0_scales(sq1, &frag_s[2]);

              const int tc_col = lane / 4;
              const int tc_row = (lane % 4) * 2;
              for (int j = 0; j < 4; ++j) {
                int bq0 = static_cast<int>(we[tile_off + lane * 8 + j * 2 + 0]);
                int bq1 = static_cast<int>(we[tile_off + lane * 8 + j * 2 + 1]);
                nv_bfloat162 fb0[2], fb1[2];
                host_dequant_fp8_e4m3_to_bf16(bq0, fb0);
                host_dequant_fp8_e4m3_to_bf16(bq1, fb1);
                // scale(fb0, frag_s[j].x), scale(fb1, frag_s[j].y)
                nv_bfloat162 s0{frag_s[j].x, frag_s[j].x};
                nv_bfloat162 s1{frag_s[j].y, frag_s[j].y};
                fb0[0] = __hmul2(fb0[0], s0);
                fb0[1] = __hmul2(fb0[1], s0);
                fb1[0] = __hmul2(fb1[0], s1);
                fb1[1] = __hmul2(fb1[1], s1);

                const int col0 = nt * 64 + j * 16 + tc_col;
                const int col1 = col0 + 8;
                const int k0 = kt * 16 + tc_row;
                const size_t base0 = (static_cast<size_t>(e) * N + col0) * K;
                const size_t base1 = (static_cast<size_t>(e) * N + col1) * K;
                recon[base0 + k0 + 0] = fb0[0].x.raw;
                recon[base0 + k0 + 1] = fb0[0].y.raw;
                recon[base0 + k0 + 8] = fb0[1].x.raw;
                recon[base0 + k0 + 9] = fb0[1].y.raw;
                recon[base1 + k0 + 0] = fb1[0].x.raw;
                recon[base1 + k0 + 1] = fb1[0].y.raw;
                recon[base1 + k0 + 8] = fb1[1].x.raw;
                recon[base1 + k0 + 9] = fb1[1].y.raw;
              }
            }
          }
        }
      }
      write_bin(dir + "/recon_0.bin", recon.data(), recon.size() * sizeof(uint16_t));
    }
  }
  return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cpp17_shim.hpp").write_text(CPP17_SHIM_HEADER, encoding="utf-8")
            (root / "repack_body.inc").write_text(_extract_repack_source_for_host(), encoding="utf-8")
            (root / "test_repack.cpp").write_text(cpp_main, encoding="utf-8")

            inputs = []
            for idx, (e_cnt, n_dim, k_dim) in enumerate(shapes):
                w = rng.integers(0, 256, size=(e_cnt, n_dim, k_dim), dtype=np.uint8)
                w = np.where((w & 0x7F) == 0x7F, np.uint8(0x7E), w)
                # Use normal UE8M0 exponents across both < 128 and >= 128 (testing MSB sign-bit safety!).
                s = rng.integers(100, 155, size=(e_cnt, n_dim, k_dim // 32), dtype=np.uint8)
                (root / f"w_in_{idx}.bin").write_bytes(w.tobytes())
                (root / f"s_in_{idx}.bin").write_bytes(s.tobytes())
                inputs.append((w, s))

            comp = subprocess.run(
                [
                    "g++", "-std=c++17", "-O2", "-pthread",
                    str(root / "test_repack.cpp"), "-o", str(root / "test_repack"),
                ],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(comp.returncode, 0, comp.stdout + comp.stderr)
            run = subprocess.run(
                [str(root / "test_repack"), str(root)],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

            # 1. Exhaustive FP8 E4M3 dequant verification (all 254 finite values exact!).
            fp8_bf16 = np.frombuffer((root / "fp8_dequant.bin").read_bytes(), dtype=np.uint16)
            fp8_f32 = ref.bf16_to_float32(fp8_bf16)
            ref_fp8 = ref.decode_fp8_e4m3(np.arange(256, dtype=np.uint8))
            for code in range(256):
                if (code & 0x7F) == 0x7F:
                    continue  # FP8 NaN encoding
                self.assertEqual(
                    float(fp8_f32[code]),
                    float(ref_fp8[code]),
                    msg=f"FP8 E4M3 code 0x{code:02x} mismatch",
                )
                # Also verify sign bit of -0.0 (0x80) vs +0.0 (0x00).
                self.assertEqual(
                    int(fp8_bf16[code] >> 15),
                    int(code >> 7),
                    msg=f"FP8 E4M3 sign bit mismatch for 0x{code:02x}",
                )

            # 2. Exhaustive UE8M0 scale dequant verification (all 254 normal exponents 1..254 exact,
            #    specifically confirming codes 128..254 remain POSITIVE via unsigned shift!).
            ue8m0_bf16 = np.frombuffer((root / "ue8m0_dequant.bin").read_bytes(), dtype=np.uint16)
            ue8m0_f32 = ref.bf16_to_float32(ue8m0_bf16)
            ref_ue8m0 = ref.decode_ue8m0(np.arange(256, dtype=np.uint8))
            self.assertEqual(float(ue8m0_f32[0]), 0.0)  # documented dequant.h:556 behavior for 2^-127
            for code in range(1, 255):
                self.assertEqual(
                    float(ue8m0_f32[code]),
                    float(ref_ue8m0[code]),
                    msg=f"UE8M0 code {code} mismatch: got {ue8m0_f32[code]} vs {ref_ue8m0[code]}",
                )
                self.assertGreater(float(ue8m0_f32[code]), 0.0, msg=f"UE8M0 code {code} sign flipped!")

            # 3. Byte-exact parity of repack + scale permute for both shapes.
            for idx, (w, s) in enumerate(inputs):
                got_w = np.frombuffer((root / f"w_out_{idx}.bin").read_bytes(), dtype=np.uint8)
                ref_w = test_inkling_moe_cuda.reference_repack_mxfp8(w).reshape(-1)
                self.assertTrue(np.array_equal(got_w, ref_w), msg=f"repack_mxfp8 shape {idx} differs")

                got_s = np.frombuffer((root / f"s_out_{idx}.bin").read_bytes(), dtype=np.uint8)
                ref_s = test_inkling_moe_cuda.reference_process_mxfp8_scales(s).reshape(-1)
                self.assertTrue(np.array_equal(got_s, ref_s), msg=f"process_scales shape {idx} differs")

            # 4. Exact Marlin tile reconstruction parity vs reference_inkling2.dequantize_mxfp8!
            w0, s0 = inputs[0]
            recon_u16 = np.frombuffer((root / "recon_0.bin").read_bytes(), dtype=np.uint16).reshape(w0.shape)
            recon_f32 = ref.bf16_to_float32(recon_u16)
            for e in range(w0.shape[0]):
                expected_f32 = ref.bf16_round(ref.dequantize_mxfp8(w0[e], s0[e]))
                self.assertTrue(
                    np.array_equal(recon_f32[e], expected_f32),
                    msg=f"Marlin MXFP8 tile reconstruction mismatch for expert {e}",
                )

    def test_cpp17_host_align_e128_k8_parity(self):
        """Exercise all three aligners with skewed, invalid, and randomly distributed expert IDs."""
        cpp_main = r'''
#include "cpp17_shim.hpp"
#include "repack_body.inc"
#include <iostream>
#include <random>

int main(int argc, char** argv) {
  constexpr int experts = 128;
  constexpr int topk = 8;
  constexpr int poison = -777;
  std::mt19937 rng(20261121);
  int cases = 0;
  const auto aligner = [](int block) {
    return block == 8 ? marlin_moe_align8_e128_k8
         : block == 16 ? marlin_moe_align16_e128_k8 : marlin_moe_align32_e128_k8;
  };
  if (argc > 1) {
    // One token past the limit must trap before any write.
    constexpr int tokens = 1025;
    std::vector<int32_t> ids(tokens * topk, 0), sorted(tokens * topk + experts * 31), expert_out(sorted.size() / 8);
    int32_t total = poison;
    launch_grid(dim3_shim{1, 1, 1}, dim3_shim{256, 1, 1}, [&]() {
      aligner(std::atoi(argv[1]))(
          ids.data(), sorted.data(), expert_out.data(), &total, tokens, sorted.size(), expert_out.size());
    });
    return 0;
  }

  for (int tokens : {0, 1, 3, 4, 5, 8, 16, 32, 33, 64, 80, 128, 255, 256, 257, 384, 512, 513, 777, 1024}) {
    for (int pattern = 0; pattern < 6; ++pattern) {
      const int pairs = tokens * topk;
      std::vector<int32_t> ids(pairs);
      for (int p = 0; p < pairs; ++p) {
        if (pattern == 0) ids[p] = static_cast<int32_t>(rng() % experts);
        else if (pattern == 1) ids[p] = experts - 1;
        else if (pattern == 2) ids[p] = p % 4;
        else if (pattern == 3) ids[p] = (p / 32) % experts;
        else if (pattern == 4) {
          const int bad[4] = {-1, 128, 70000, -5};
          ids[p] = (p % 7 < 4) ? bad[p % 7] : ((p * 37) % experts);
        } else {
          ids[p] = -1;
        }
      }

      std::array<std::vector<int32_t>, experts> by_expert;
      for (int p = 0; p < pairs; ++p) {
        if (ids[p] >= 0 && ids[p] < experts) by_expert[ids[p]].push_back(p);
      }
      for (int block : {8, 16, 32}) {
        const int capacity = pairs + experts * (block - 1);
        std::vector<int32_t> sorted(capacity, poison);
        std::vector<int32_t> expert_out(capacity / block, poison);
        std::vector<int32_t> expected_sorted, expected_experts;
        for (int e = 0; e < experts; ++e) {
          for (int p : by_expert[e]) expected_sorted.push_back(p);
          const int blocks = (static_cast<int>(by_expert[e].size()) + block - 1) / block;
          expected_sorted.resize(expected_sorted.size() + blocks * block - by_expert[e].size(), pairs);
          for (int b = 0; b < blocks; ++b) expected_experts.push_back(e);
        }

        int32_t total = poison;
        launch_grid(dim3_shim{1, 1, 1}, dim3_shim{256, 1, 1}, [&]() {
          aligner(block)(
              ids.data(), sorted.data(), expert_out.data(), &total,
              tokens, capacity, capacity / block);
        });
        assert(total == static_cast<int32_t>(expected_sorted.size()));
        assert(std::equal(expected_sorted.begin(), expected_sorted.end(), sorted.begin()));
        assert(std::equal(expected_experts.begin(), expected_experts.end(), expert_out.begin()));
        assert(std::all_of(sorted.begin() + total, sorted.end(), [](int x) { return x == poison; }));
        assert(std::all_of(expert_out.begin() + total / block, expert_out.end(), [](int x) { return x == poison; }));
        ++cases;
      }
    }
  }
  std::cout << "PASS " << cases << " alignment layouts\n";
  return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cpp17_shim.hpp").write_text(CPP17_SHIM_HEADER, encoding="utf-8")
            (root / "repack_body.inc").write_text(_extract_repack_source_for_host(), encoding="utf-8")
            (root / "test_align.cpp").write_text(cpp_main, encoding="utf-8")
            comp = subprocess.run(
                [
                    "g++", "-std=c++17", "-O2", "-pthread",
                    str(root / "test_align.cpp"), "-o", str(root / "test_align"),
                ],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(comp.returncode, 0, comp.stdout + comp.stderr)
            run = subprocess.run(
                [str(root / "test_align")], capture_output=True, text=True, timeout=120
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual(run.stdout.strip(), "PASS 360 alignment layouts")
            for block in ("8", "16", "32"):
                trapped = subprocess.run([str(root / "test_align"), block], capture_output=True, timeout=120)
                self.assertEqual(trapped.returncode, -signal.SIGABRT, block)

    def test_cpp17_host_router_align_m64_fast_differential(self):
        cpp_main = r'''
constexpr int stride = 193;
constexpr int experts = 128;
constexpr int topk = 8;
constexpr int poison = -777;
constexpr float route_scale = 6.375f;

struct Outputs {
  std::array<int32_t, 64 * topk + 1> ids;
  std::array<float, 64 * topk + 1> weights;
  alignas(16) std::array<int32_t, 64 * topk + experts * 15 + 4> sorted;
  std::array<int32_t, 64 + experts + 1> blocks;
  int32_t total;

  Outputs() : total(poison) {
    ids.fill(poison);
    weights.fill(poison);
    sorted.fill(poison);
    blocks.fill(poison);
  }

  void check(const Outputs& ref) const {
    assert(ids == ref.ids);
    assert(std::memcmp(weights.data(), ref.weights.data(), weights.size() * sizeof(float)) == 0);
    assert(sorted == ref.sorted);
    assert(blocks == ref.blocks);
    assert(total == ref.total);
  }
};

void reference_router(const __nv_bfloat16* logits, const float* bias, int m, Outputs& ref) {
  for (int row = 0; row < m; ++row) {
    std::array<float, experts> scores, biased;
    std::array<int, experts> order;
    bool finite = true;
    for (int e = 0; e < experts; ++e) {
      const float x = __bfloat162float(logits[row * stride + e]);
      scores[e] = 1.0f / (1.0f + expf(-x));
      biased[e] = scores[e] + bias[e];
      order[e] = e;
      finite &= isfinite(x) && isfinite(biased[e]);
    }
    if (finite) {
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return biased[a] > biased[b];
      });
    }
    float sum = 0;
    for (int rank = 0; rank < topk; ++rank) sum += scores[order[rank]];
    for (int rank = 0; rank < topk; ++rank) {
      const int pair = row * topk + rank;
      ref.ids[pair] = order[rank];
      ref.weights[pair] = finite ? (scores[order[rank]] / (sum + 1e-20f)) * route_scale
                                 : __int_as_float(0x7fc00000);
    }
  }
}

void reference_align(int pairs, int tile, int offset, int max_blocks, Outputs& ref) {
  int pos = 0;
  for (int expert = 0; expert < experts; ++expert) {
    const int start = pos;
    for (int pair = 0; pair < pairs; ++pair) {
      if (ref.ids[pair] == expert) ref.sorted[offset + pos++] = pair;
    }
    while (pos % tile) ref.sorted[offset + pos++] = pairs;
    for (int i = start; i < pos; i += tile) ref.blocks[i / tile] = expert;
  }
  ref.total = pos;
  std::fill(ref.blocks.begin() + pos / tile, ref.blocks.begin() + max_blocks, -1);
}

int main() {
  std::array<__nv_bfloat16, 64 * stride> logits;
  std::array<float, experts> bias{};
  for (int row = 0; row < 64; ++row) {
    for (int e = 0; e < stride; ++e) {
      float x = row == 0 ? 0.0f : ((row * 37 + e * 13 + row * e * 3) % 257 - 128) / 16.0f;
      logits[row * stride + e] = __float2bfloat16_rn(e < experts ? x : INFINITY);
    }
  }
  logits[stride + 33] = __float2bfloat16_rn(NAN);
  logits[2 * stride + 9] = __float2bfloat16_rn(-INFINITY);

  int parity_cases = 0;
  int trap_cases = 0;
  for (int tile : {8, 16}) {
    const auto kernel = tile == 8 ? router_sigmoid_top8_align8_m64_fast_e128_k8_cuda
                                  : router_sigmoid_top8_align16_m64_fast_e128_k8_cuda;
    auto launch = [&](int m, int capacity, int max_blocks, int offset, int threads, bool trap) {
      Outputs got;
      std::atomic<int> trapped{0};
      launch_grid({1, 1, 1}, {threads, 1, 1}, [&]() {
        try {
          kernel(logits.data(), bias.data(), got.ids.data(), got.weights.data(),
                 got.sorted.data() + offset, got.blocks.data(), &got.total,
                 route_scale, stride, m, capacity, max_blocks);
        } catch (const CudaTrap&) {
          ++trapped;
        }
      });
      assert(trapped == (trap ? threads : 0));
      if (trap) {
        got.check(Outputs{});
        ++trap_cases;
      }
      return got;
    };

    constexpr int m_values[] = {0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 56, 63, 64};
    for (int i = 0; i < 13; ++i) {
      const int m = m_values[i], offset = i % 4;
      Outputs ref;
      reference_router(logits.data(), bias.data(), m, ref);
      if (m) {
        for (int rank = 0; rank < topk; ++rank) assert(ref.ids[rank] == rank);
      }
      const int max_blocks = m == 64 ? 64 + experts : 145;
      reference_align(m * topk, tile, offset, max_blocks, ref);
      launch(m, ref.total, max_blocks, offset, 256, false).check(ref);
      ++parity_cases;
      if (m == 64) {
        launch(m, ref.total - 1, max_blocks, offset, 256, true);
        launch(m, ref.total, ref.total / tile - 1, offset, 256, true);
        std::fill(ref.blocks.begin() + ref.total / tile, ref.blocks.end(), poison);
        launch(m, ref.total, ref.total / tile, offset, 256, false).check(ref);
        ++parity_cases;
      }
    }
    launch(-1, 0, 0, 0, 256, true);
    launch(65, 0, 0, 0, 256, true);
    launch(1, 0, 0, 0, 128, true);
    launch(0, -1, 0, 0, 256, true);
    launch(0, 0, -1, 0, 256, true);

    // The router emits distinct experts per row. Exercise 512 equal IDs at the aligner boundary.
    Outputs ref;
    std::fill_n(ref.ids.begin(), 512, 127);
    Outputs got = ref;
    reference_align(512, tile, 3, 128, ref);
    launch_grid({1, 1, 1}, {256, 1, 1}, [&]() {
      if (tile == 8) {
        align_m64_fast<8>(got.ids.data(), got.sorted.data() + 3, got.blocks.data(),
                          &got.total, 512, 512, 128);
      } else {
        align_m64_fast<16>(got.ids.data(), got.sorted.data() + 3, got.blocks.data(),
                           &got.total, 512, 512, 128);
      }
    });
    got.check(ref);
    ++parity_cases;
  }
  std::cout << parity_cases << " parity cases, " << trap_cases << " trap cases\n";
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "router_align_m64_fast.cpp"
            executable = source.with_suffix("")
            source.write_text(
                CPP17_SHIM_HEADER + "\n#include <iostream>\n"
                "struct CudaTrap {};\n#define __trap() throw CudaTrap{}\n"
                + _extract_inkling_moe_source_for_host() + cpp_main,
                encoding="utf-8",
            )
            comp = subprocess.run(
                ["g++", "-std=c++17", "-O2", "-pthread", "-fno-pie", "-no-pie",
                 "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                 str(source), "-o", str(executable)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(comp.returncode, 0, comp.stdout + comp.stderr)
            run = subprocess.run([str(executable)], capture_output=True, text=True, timeout=240)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual(run.stdout.strip(), "30 parity cases, 14 trap cases")

    def test_cpp17_host_align64_checks_capacity_and_fills_unused_experts(self):
        cpp_main = r'''
#include "cpp17_shim.hpp"
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

static int __shfl_sync(unsigned mask, int value, int lane) {
  assert(mask == 0xffffffffu);
  const int warp_base = threadIdx.x & ~31;
  g_warp_i32[threadIdx.x] = value;
  __syncwarp();
  const int result = g_warp_i32[warp_base + lane];
  __syncwarp();
  return result;
}
#define __CUDACC__
#include "repack_body.inc"

int main(int argc, char** argv) {
  assert(argc == 7);
  const int tokens = std::atoi(argv[1]);
  const int max_padded = std::atoi(argv[2]);
  const int max_blocks = std::atoi(argv[3]);
  const int threads = std::atoi(argv[4]);
  const int expert_period = std::atoi(argv[5]);
  struct Outputs {
    int32_t sorted[16256], experts[1028], total;
  };
  const int fd = open(argv[6], O_RDWR);
  assert(fd >= 0);
  auto* out = static_cast<Outputs*>(mmap(nullptr, sizeof(Outputs), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
  assert(out != MAP_FAILED);
  close(fd);

  alignas(16) int32_t ids[1025 * 8];
  for (int p = 0; p < std::max(tokens, 0) * 8; ++p) ids[p] = p % expert_period;
  launch_grid({1, 1, 1}, {threads, 1, 1}, [&]() {
    marlin_moe_align64_fast_e128_k8(ids, out->sorted, out->experts, &out->total,
                                  tokens, max_padded, max_blocks);
  });
  munmap(out, sizeof(Outputs));
}
'''
        sorted_size, expert_size, poison = 16256, 1028, 99
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cpp17_shim.hpp").write_text(CPP17_SHIM_HEADER, encoding="utf-8")
            (root / "repack_body.inc").write_text(_extract_repack_source_for_host(), encoding="utf-8")
            (root / "test_align64.cpp").write_text(cpp_main, encoding="utf-8")
            executable = root / "test_align64"
            comp = subprocess.run(
                ["g++", "-std=c++17", "-O2", "-pthread", str(root / "test_align64.cpp"), "-o", str(executable)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(comp.returncode, 0, comp.stdout + comp.stderr)

            def run(tokens, padded, blocks, threads=1024, period=1):
                outputs = root / "outputs.bin"
                np.full(sorted_size + expert_size + 1, poison, dtype=np.int32).tofile(outputs)
                args = [tokens, padded, blocks, threads, period]
                result = subprocess.run([executable, *map(str, args), outputs], capture_output=True, timeout=30)
                return result, np.fromfile(outputs, dtype=np.int32)

            for tokens in (0, 1, 63, 64, 65, 768, 1024):
                with self.subTest(tokens=tokens):
                    period = 1 if tokens <= 1 else 128
                    blocks = 1025 if tokens == 0 else sorted_size // 64
                    result, out = run(tokens, sorted_size, blocks, period=period)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    sorted_ids, experts, total = test_inkling_moe_cuda.reference_align_e128_k8(
                        [p % period for p in range(tokens * 8)], 64,
                    )
                    self.assertEqual(out[-1], total)
                    np.testing.assert_array_equal(out[:total], sorted_ids)
                    np.testing.assert_array_equal(out[total:sorted_size], poison)
                    np.testing.assert_array_equal(out[sorted_size:sorted_size + len(experts)], experts)
                    np.testing.assert_array_equal(out[sorted_size + len(experts):sorted_size + blocks], -1)
                    np.testing.assert_array_equal(out[sorted_size + blocks:-1], poison)

            for name, args in {
                "padded capacity": (1, 8, 1),
                "expert capacity": (1, 64, 0),
                "negative padded capacity": (0, -1, 1),
                "negative expert capacity": (0, 0, -1),
                "negative tokens": (-1, 64, 1),
                "too many tokens": (1025, sorted_size, expert_size),
                "wrong thread count": (1, 64, 1, 256),
            }.items():
                with self.subTest(invalid=name):
                    result, out = run(*args)
                    self.assertEqual(result.returncode, -signal.SIGABRT, result.stderr)
                    np.testing.assert_array_equal(out, poison)

    def test_cpp17_host_router_swiglu_and_reduce_parity(self):
        """Compile real inkling_moe.cu with g++ -std=c++17 -O2 and verify exact parity vs reference_inkling2."""
        rng = np.random.default_rng(20261121)

        # Router test tensors: 11 tokens (5 random, 4 tie/negative-bias, 2 extra) + 5 non-finite cases.
        m_rand = 9
        stride_strided = 193
        logits_f32 = (rng.standard_normal((m_rand, 128)) * 3.0).astype(np.float32)
        logits_strided = np.full((m_rand, stride_strided), 999.0, dtype=np.float32)
        logits_strided[:, :128] = logits_f32
        logits_bf16_u16 = test_inkling_moe_cuda.float32_to_bf16_u16(logits_strided)
        bias_f32 = (rng.standard_normal(128) * 0.75).astype(np.float32)

        # Tie & negative-bias rows (4 rows).
        tie_logits = np.full((4, 128), -4.0, dtype=np.float32)
        tie_logits[0] = 0.0  # all equal
        for idx in (3, 7, 19, 35, 67, 99, 100, 111, 120, 127):
            tie_logits[1, idx] = 5.0  # 10-way cross-lane tie -> lowest 8
        for k in range(4):
            tie_logits[2, 5 + 32 * k] = 3.0  # intra-lane stride-32 tie
            tie_logits[2, 9 + 32 * k] = 3.0
        tie_logits[3] = -100.0  # extreme negative logits -> sigmoid=0, denom=1e-20
        neg_bias = np.full(128, -12.5, dtype=np.float32)

        # Non-finite rows (5 rows): NaN lane 0, NaN mid, +Inf, -Inf, finite row with NaN bias.
        nf_logits = np.zeros((4, 128), dtype=np.float32)
        nf_logits[0, 0] = np.nan
        nf_logits[1, 65] = np.nan
        nf_logits[2, 31] = np.inf
        nf_logits[3, 127] = -np.inf
        zero_bias = np.zeros(128, dtype=np.float32)

        # SoftcappedSwiGLU tensors: even (rows=5, inter=1152) and odd (rows=3, inter=17).
        swiglu_even_f32 = ref.bf16_round((rng.standard_normal((5, 2 * 1152)) * 8.0).astype(np.float32))
        swiglu_even_f32[0, 0:6] = ref.bf16_round(np.array([-100.0, 50.0, 100.0, -50.0, 0.0, 0.0], dtype=np.float32))
        swiglu_even_u16 = test_inkling_moe_cuda.float32_to_bf16_u16(swiglu_even_f32)

        swiglu_odd_f32 = ref.bf16_round((rng.standard_normal((3, 2 * 17)) * 5.0).astype(np.float32))
        swiglu_odd_u16 = test_inkling_moe_cuda.float32_to_bf16_u16(swiglu_odd_f32)

        # MoE reduce tensors: even (tokens=4, H=2304) and odd (tokens=3, H=19).
        red_even_f32 = ref.bf16_round((rng.standard_normal((4, 8, 2304)) * 0.5).astype(np.float32))
        red_even_u16 = test_inkling_moe_cuda.float32_to_bf16_u16(red_even_f32)
        red_even_w = (rng.random((4, 8)).astype(np.float32) * 2.0 + 0.1)

        red_odd_f32 = ref.bf16_round((rng.standard_normal((3, 8, 19)) * 0.5).astype(np.float32))
        red_odd_u16 = test_inkling_moe_cuda.float32_to_bf16_u16(red_odd_f32)
        red_odd_w = (rng.random((3, 8)).astype(np.float32) * 2.0 + 0.1)

        cpp_main = r'''
#include "cpp17_shim.hpp"
#include "inkling_moe_body.inc"
#include "repack_body.inc"
#include <fstream>
#include <string>

static void read_bin(const std::string& path, void* dst, size_t nbytes) {
  std::ifstream f(path, std::ios::binary);
  assert(f.good());
  f.read(reinterpret_cast<char*>(dst), nbytes);
  assert(f.good());
}

static void write_bin(const std::string& path, const void* src, size_t nbytes) {
  std::ofstream f(path, std::ios::binary);
  assert(f.good());
  f.write(reinterpret_cast<const char*>(src), nbytes);
  assert(f.good());
}

int main(int argc, char** argv) {
  assert(argc == 2);
  std::string dir = argv[1];

  // 1. Router F32 & BF16 strided (M=9, stride=193).
  constexpr int M = 9, STRIDE = 193;
  std::vector<float> logits_f32(M * STRIDE), bias(128);
  std::vector<__nv_bfloat16> logits_bf16(M * STRIDE);
  read_bin(dir + "/logits_f32.bin", logits_f32.data(), logits_f32.size() * 4);
  read_bin(dir + "/logits_bf16.bin", logits_bf16.data(), logits_bf16.size() * 2);
  read_bin(dir + "/bias.bin", bias.data(), bias.size() * 4);

  std::vector<int32_t> ids_f32(M * 8), ids_bf16(M * 8);
  std::vector<float> w_f32(M * 8), w_bf16(M * 8);
  launch_grid(dim3_shim{(M + 3) / 4, 1, 1}, dim3_shim{128, 1, 1}, [&]() {
    router_sigmoid_top8_f32_cuda(
        logits_f32.data(), bias.data(), ids_f32.data(), w_f32.data(), 8.0f, STRIDE, M);
  });
  launch_grid(dim3_shim{(M + 3) / 4, 1, 1}, dim3_shim{128, 1, 1}, [&]() {
    router_sigmoid_top8_bf16_cuda(
        logits_bf16.data(), bias.data(), ids_bf16.data(), w_bf16.data(), 8.0f, STRIDE, M);
  });
  write_bin(dir + "/out_ids_f32.bin", ids_f32.data(), ids_f32.size() * 4);
  write_bin(dir + "/out_w_f32.bin", w_f32.data(), w_f32.size() * 4);
  write_bin(dir + "/out_ids_bf16.bin", ids_bf16.data(), ids_bf16.size() * 4);
  write_bin(dir + "/out_w_bf16.bin", w_bf16.data(), w_bf16.size() * 4);

  // 2. Router tie & negative-bias (M=4, stride=128).
  std::vector<float> tie_logits(4 * 128), neg_bias(128);
  read_bin(dir + "/tie_logits.bin", tie_logits.data(), tie_logits.size() * 4);
  read_bin(dir + "/neg_bias.bin", neg_bias.data(), neg_bias.size() * 4);
  std::vector<int32_t> tie_ids(4 * 8);
  std::vector<float> tie_w(4 * 8);
  launch_grid(dim3_shim{1, 1, 1}, dim3_shim{128, 1, 1}, [&]() {
    router_sigmoid_top8_f32_cuda(
        tie_logits.data(), neg_bias.data(), tie_ids.data(), tie_w.data(), 8.0f, 128, 4);
  });
  write_bin(dir + "/out_tie_ids.bin", tie_ids.data(), tie_ids.size() * 4);
  write_bin(dir + "/out_tie_w.bin", tie_w.data(), tie_w.size() * 4);

  // 3. Router non-finite (M=4, stride=128) + non-finite bias + non-finite scale.
  std::vector<float> nf_logits(4 * 128), zero_bias(128, 0.0f);
  read_bin(dir + "/nf_logits.bin", nf_logits.data(), nf_logits.size() * 4);
  std::vector<int32_t> nf_ids(4 * 8);
  std::vector<float> nf_w(4 * 8);
  launch_grid(dim3_shim{1, 1, 1}, dim3_shim{128, 1, 1}, [&]() {
    router_sigmoid_top8_f32_cuda(
        nf_logits.data(), zero_bias.data(), nf_ids.data(), nf_w.data(), 8.0f, 128, 4);
  });
  write_bin(dir + "/out_nf_ids.bin", nf_ids.data(), nf_ids.size() * 4);
  write_bin(dir + "/out_nf_w.bin", nf_w.data(), nf_w.size() * 4);

  std::vector<float> clean_row(128, 0.25f);
  std::vector<float> bad_bias(128, 0.0f);
  bad_bias[63] = __int_as_float(0x7fc00000);
  std::vector<int32_t> nb_ids(8);
  std::vector<float> nb_w(8);
  launch_grid(dim3_shim{1, 1, 1}, dim3_shim{128, 1, 1}, [&]() {
    router_sigmoid_top8_f32_cuda(
        clean_row.data(), bad_bias.data(), nb_ids.data(), nb_w.data(), 8.0f, 128, 1);
  });
  for (int i = 0; i < 8; ++i) {
    assert(nb_ids[i] == i);
    assert(std::isnan(nb_w[i]));
  }
  launch_grid(dim3_shim{1, 1, 1}, dim3_shim{128, 1, 1}, [&]() {
    router_sigmoid_top8_f32_cuda(
        clean_row.data(), zero_bias.data(), nb_ids.data(), nb_w.data(), INFINITY, 128, 1);
  });
  for (int i = 0; i < 8; ++i) {
    assert(nb_ids[i] == i);
    assert(std::isnan(nb_w[i]));
  }

  // Exercise the same warp router and both align paths, including the second
  // token per warp. Compare every byte, including NaN payloads and poison tails.
  std::vector<__nv_bfloat16> routed_logits(16 * STRIDE);
  for (int t = 0; t < 16; ++t) {
    for (int e = 0; e < 128; ++e) {
      float x = t % 5 == 0 ? 0.0f : static_cast<float>((t * 31 + e * 17) % 251);
      if (t % 5 == 1 && e == 19) x = NAN;
      if (t % 5 == 2 && e == 65) x = INFINITY;
      if (t % 5 == 3 && e == 97) x = -INFINITY;
      routed_logits[t * STRIDE + e] = __float2bfloat16_rn(x / 32.0f);
    }
  }
  for (int m : {0, 1, 4, 8, 9, 16}) {
    std::vector<int> ref_ids(129, -1);
    std::vector<float> ref_weights(129, -1);
    launch_grid({(m + 3) / 4, 1, 1}, {128, 1, 1}, [&]() {
      router_sigmoid_top8_bf16_cuda(routed_logits.data(), zero_bias.data(),
          ref_ids.data(), ref_weights.data(), 8.0f, STRIDE, m);
    });
    for (int block : {8, 16}) {
      int capacity = m * 8 + 128 * (block - 1);
      std::vector<int> ids(129, -1), sorted(capacity, -1), experts(capacity / block, -1);
      std::vector<int> ref_sorted = sorted, ref_experts = experts;
      std::vector<float> weights(129, -1);
      int total = -1, ref_total = -2;
      launch_grid({1, 1, 1}, {256, 1, 1}, [&]() {
        auto align = block == 8 ? marlin_moe_align8_e128_k8 : marlin_moe_align16_e128_k8;
        align(ref_ids.data(), ref_sorted.data(), ref_experts.data(), &ref_total,
              m, capacity, capacity / block);
      });
      launch_grid({1, 1, 1}, {256, 1, 1}, [&]() {
        auto fused = block == 8 ? router_sigmoid_top8_align8_e128_k8_cuda
                                : router_sigmoid_top8_align16_e128_k8_cuda;
        fused(routed_logits.data(), zero_bias.data(), ids.data(), weights.data(),
              sorted.data(), experts.data(), &total, 8.0f, STRIDE, m, capacity, capacity / block);
      });
      assert(ids == ref_ids && total == ref_total && sorted == ref_sorted && experts == ref_experts);
      assert(std::memcmp(weights.data(), ref_weights.data(), weights.size() * sizeof(float)) == 0);
    }
  }

  // 4. SoftcappedSwiGLU even (5, 1152) and odd (3, 17).
  std::vector<__nv_bfloat16> sw_even_in(5 * 2 * 1152), sw_even_out(5 * 1152);
  read_bin(dir + "/sw_even_in.bin", sw_even_in.data(), sw_even_in.size() * 2);
  launch_grid(dim3_shim{5, (1152 + 255) / 256, 1}, dim3_shim{128, 1, 1}, [&]() {
    softcapped_swiglu_interleaved_cuda(
        sw_even_in.data(), sw_even_out.data(), 5, 1152, 4.0f, 25.0f);
  });
  write_bin(dir + "/sw_even_out.bin", sw_even_out.data(), sw_even_out.size() * 2);

  std::vector<__nv_bfloat16> sw_odd_in(3 * 2 * 17), sw_odd_out(3 * 17);
  read_bin(dir + "/sw_odd_in.bin", sw_odd_in.data(), sw_odd_in.size() * 2);
  launch_grid(dim3_shim{3, (17 + 255) / 256, 1}, dim3_shim{128, 1, 1}, [&]() {
    softcapped_swiglu_interleaved_cuda(
        sw_odd_in.data(), sw_odd_out.data(), 3, 17, 4.0f, 25.0f);
  });
  write_bin(dir + "/sw_odd_out.bin", sw_odd_out.data(), sw_odd_out.size() * 2);

  // 5. MoE reduce top-8 even (4, 2304) and odd (3, 19), both apply_weights=0 and 1.
  std::vector<__nv_bfloat16> red_even_in(4 * 8 * 2304);
  std::vector<__nv_bfloat16> red_even_out0(4 * 2304), red_even_out1(4 * 2304);
  std::vector<float> red_even_w(4 * 8);
  read_bin(dir + "/red_even_in.bin", red_even_in.data(), red_even_in.size() * 2);
  read_bin(dir + "/red_even_w.bin", red_even_w.data(), red_even_w.size() * 4);
  launch_grid(dim3_shim{4, (2304 + 255) / 256, 1}, dim3_shim{128, 1, 1}, [&]() {
    moe_reduce_top8_bf16_cuda(red_even_in.data(), nullptr, red_even_out0.data(), 4, 2304, 0);
  });
  launch_grid(dim3_shim{4, (2304 + 255) / 256, 1}, dim3_shim{128, 1, 1}, [&]() {
    moe_reduce_top8_bf16_cuda(red_even_in.data(), red_even_w.data(), red_even_out1.data(), 4, 2304, 1);
  });
  write_bin(dir + "/red_even_out0.bin", red_even_out0.data(), red_even_out0.size() * 2);
  write_bin(dir + "/red_even_out1.bin", red_even_out1.data(), red_even_out1.size() * 2);

  std::vector<__nv_bfloat16> red_odd_in(3 * 8 * 19);
  std::vector<__nv_bfloat16> red_odd_out0(3 * 19), red_odd_out1(3 * 19);
  std::vector<float> red_odd_w(3 * 8);
  read_bin(dir + "/red_odd_in.bin", red_odd_in.data(), red_odd_in.size() * 2);
  read_bin(dir + "/red_odd_w.bin", red_odd_w.data(), red_odd_w.size() * 4);
  launch_grid(dim3_shim{3, (19 + 255) / 256, 1}, dim3_shim{128, 1, 1}, [&]() {
    moe_reduce_top8_bf16_cuda(red_odd_in.data(), nullptr, red_odd_out0.data(), 3, 19, 0);
  });
  launch_grid(dim3_shim{3, (19 + 255) / 256, 1}, dim3_shim{128, 1, 1}, [&]() {
    moe_reduce_top8_bf16_cuda(red_odd_in.data(), red_odd_w.data(), red_odd_out1.data(), 3, 19, 1);
  });
  write_bin(dir + "/red_odd_out0.bin", red_odd_out0.data(), red_odd_out0.size() * 2);
  write_bin(dir + "/red_odd_out1.bin", red_odd_out1.data(), red_odd_out1.size() * 2);

  return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cpp17_shim.hpp").write_text(CPP17_SHIM_HEADER, encoding="utf-8")
            (root / "repack_body.inc").write_text(_extract_repack_source_for_host(), encoding="utf-8")
            (root / "inkling_moe_body.inc").write_text(_extract_inkling_moe_source_for_host(), encoding="utf-8")
            (root / "test_inkling_moe.cpp").write_text(cpp_main, encoding="utf-8")

            (root / "logits_f32.bin").write_bytes(logits_strided.tobytes())
            (root / "logits_bf16.bin").write_bytes(logits_bf16_u16.tobytes())
            (root / "bias.bin").write_bytes(bias_f32.tobytes())
            (root / "tie_logits.bin").write_bytes(tie_logits.tobytes())
            (root / "neg_bias.bin").write_bytes(neg_bias.tobytes())
            (root / "nf_logits.bin").write_bytes(nf_logits.tobytes())
            (root / "sw_even_in.bin").write_bytes(swiglu_even_u16.tobytes())
            (root / "sw_odd_in.bin").write_bytes(swiglu_odd_u16.tobytes())
            (root / "red_even_in.bin").write_bytes(red_even_u16.tobytes())
            (root / "red_even_w.bin").write_bytes(red_even_w.tobytes())
            (root / "red_odd_in.bin").write_bytes(red_odd_u16.tobytes())
            (root / "red_odd_w.bin").write_bytes(red_odd_w.tobytes())

            comp = subprocess.run(
                [
                    "g++", "-std=c++17", "-O2", "-pthread",
                    str(root / "test_inkling_moe.cpp"), "-o", str(root / "test_inkling_moe"),
                ],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(comp.returncode, 0, comp.stdout + comp.stderr)
            run = subprocess.run(
                [str(root / "test_inkling_moe"), str(root)],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

            # 1. Verify router F32 and BF16 parity against reference_inkling2.
            ref_ids_f32, ref_w_f32 = test_inkling_moe_cuda.reference_router_sigmoid_top8(logits_f32, bias_f32, 8.0)
            got_ids_f32 = np.frombuffer((root / "out_ids_f32.bin").read_bytes(), dtype=np.int32).reshape(m_rand, 8)
            got_w_f32 = np.frombuffer((root / "out_w_f32.bin").read_bytes(), dtype=np.float32).reshape(m_rand, 8)
            self.assertTrue(np.array_equal(got_ids_f32, ref_ids_f32))
            self.assertLessEqual(float(np.max(np.abs(got_w_f32 - ref_w_f32))), 1e-6)

            logits_bf16_f32 = ref.bf16_to_float32(logits_bf16_u16[:, :128])
            ref_ids_bf16, ref_w_bf16 = test_inkling_moe_cuda.reference_router_sigmoid_top8(logits_bf16_f32, bias_f32, 8.0)
            got_ids_bf16 = np.frombuffer((root / "out_ids_bf16.bin").read_bytes(), dtype=np.int32).reshape(m_rand, 8)
            got_w_bf16 = np.frombuffer((root / "out_w_bf16.bin").read_bytes(), dtype=np.float32).reshape(m_rand, 8)
            self.assertTrue(np.array_equal(got_ids_bf16, ref_ids_bf16))
            self.assertLessEqual(float(np.max(np.abs(got_w_bf16 - ref_w_bf16))), 1e-6)

            # 2. Verify tie-breaking + negative biased scores.
            ref_tie_ids, ref_tie_w = test_inkling_moe_cuda.reference_router_sigmoid_top8(tie_logits, neg_bias, 8.0)
            got_tie_ids = np.frombuffer((root / "out_tie_ids.bin").read_bytes(), dtype=np.int32).reshape(4, 8)
            got_tie_w = np.frombuffer((root / "out_tie_w.bin").read_bytes(), dtype=np.float32).reshape(4, 8)
            self.assertTrue(np.array_equal(got_tie_ids, ref_tie_ids))
            self.assertEqual(got_tie_ids[0].tolist(), list(range(8)))
            self.assertEqual(got_tie_ids[1].tolist(), [3, 7, 19, 35, 67, 99, 100, 111])
            self.assertEqual(got_tie_ids[2].tolist(), [5, 9, 37, 41, 69, 73, 101, 105])
            self.assertEqual(got_tie_ids[3].tolist(), list(range(8)))
            self.assertLessEqual(float(np.max(np.abs(got_tie_w - ref_tie_w))), 1e-6)

            # 3. Verify non-finite guard emits 0..7 and quiet NaN weights.
            got_nf_ids = np.frombuffer((root / "out_nf_ids.bin").read_bytes(), dtype=np.int32).reshape(4, 8)
            got_nf_w = np.frombuffer((root / "out_nf_w.bin").read_bytes(), dtype=np.float32).reshape(4, 8)
            for row in range(4):
                self.assertEqual(got_nf_ids[row].tolist(), list(range(8)))
                self.assertTrue(bool(np.isnan(got_nf_w[row]).all()))

            # 4. Verify SoftcappedSwiGLU interleaved parity (even 1152 + odd 17).
            for label, fname, src_f32, shape in (
                ("even_1152", "sw_even_out.bin", swiglu_even_f32, (5, 1152)),
                ("odd_17", "sw_odd_out.bin", swiglu_odd_f32, (3, 17)),
            ):
                ref_sw = test_inkling_moe_cuda.reference_softcapped_swiglu_interleaved(src_f32, 4.0, 25.0)
                got_sw_u16 = np.frombuffer((root / fname).read_bytes(), dtype=np.uint16).reshape(shape)
                got_sw = ref.bf16_to_float32(got_sw_u16)
                ref_sw_u16 = test_inkling_moe_cuda.float32_to_bf16_u16(ref_sw)
                # Allow at most 1 BF16 ULP for libm tanh/exp differences.
                ulp_diff = np.abs(got_sw_u16.astype(np.int32) - ref_sw_u16.astype(np.int32))
                self.assertLessEqual(int(ulp_diff.max()), 1, msg=f"swiglu {label} exceeded 1 BF16 ULP")
                self.assertTrue(np.allclose(got_sw, ref_sw, atol=1e-2, rtol=1e-2), msg=f"swiglu {label}")

            # 5. Verify MoE reduce top-8 parity (even 2304 + odd 19, unweighted & weighted).
            for label, fn0, fn1, src_f32, w_arr, shape in (
                ("even_2304", "red_even_out0.bin", "red_even_out1.bin", red_even_f32, red_even_w, (4, 2304)),
                ("odd_19", "red_odd_out0.bin", "red_odd_out1.bin", red_odd_f32, red_odd_w, (3, 19)),
            ):
                ref0 = test_inkling_moe_cuda.reference_moe_reduce_top8(src_f32, None, False)
                got0_u16 = np.frombuffer((root / fn0).read_bytes(), dtype=np.uint16).reshape(shape)
                ref0_u16 = test_inkling_moe_cuda.float32_to_bf16_u16(ref0)
                self.assertTrue(np.array_equal(got0_u16, ref0_u16), msg=f"reduce unweighted {label} not bit-exact")

                ref1 = test_inkling_moe_cuda.reference_moe_reduce_top8(src_f32, w_arr, True)
                got1_u16 = np.frombuffer((root / fn1).read_bytes(), dtype=np.uint16).reshape(shape)
                ref1_u16 = test_inkling_moe_cuda.float32_to_bf16_u16(ref1)
                ulp_diff = np.abs(got1_u16.astype(np.int32) - ref1_u16.astype(np.int32))
                self.assertLessEqual(int(ulp_diff.max()), 1, msg=f"reduce weighted {label} exceeded 1 BF16 ULP")


if __name__ == "__main__":
    unittest.main()
