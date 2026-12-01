import hashlib
from itertools import groupby
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools import build_kernels, router_cuda, test_router_cuda

ROOT = Path(__file__).resolve().parents[1]

CPU_KERNEL_HARNESS = r'''
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(x)
#define __shared__ static

struct __nv_bfloat16 {
  uint16_t raw;
};
struct __nv_bfloat162 {
  __nv_bfloat16 x, y;
};
struct float2 {
  float x, y;
};
struct uint2 {
  uint32_t x, y;
};
struct uint4 {
  uint32_t x, y, z, w;
};
struct int4 {
  int32_t x, y, z, w;
};

static inline int4 make_int4(int32_t x, int32_t y, int32_t z, int32_t w) {
  return int4{x, y, z, w};
}
static inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  return {x, y, z, w};
}
static inline float __bfloat162float(__nv_bfloat16 v) {
  uint32_t bits = static_cast<uint32_t>(v.raw) << 16;
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}
static inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return __nv_bfloat16{static_cast<uint16_t>(0x7fc0u)};
  }
  uint32_t lsb = (bits >> 16) & 1u;
  uint32_t rounding_bias = 0x7fffu + lsb;
  return __nv_bfloat16{static_cast<uint16_t>((bits + rounding_bias) >> 16)};
}
static inline float2 __bfloat1622float2(__nv_bfloat162 v) {
  return float2{__bfloat162float(v.x), __bfloat162float(v.y)};
}
static inline __nv_bfloat162 __halves2bfloat162(__nv_bfloat16 x, __nv_bfloat16 y) {
  return __nv_bfloat162{x, y};
}
static inline __nv_bfloat162 __floats2bfloat162_rn(float x, float y) {
  return {__float2bfloat16_rn(x), __float2bfloat16_rn(y)};
}
static inline float __int_as_float(int32_t v) {
  float out;
  std::memcpy(&out, &v, sizeof(out));
  return out;
}
static inline int min(int a, int b) { return a < b ? a : b; }
#define __expf(x) std::exp(x)
static inline int __clz(int x) { return std::countl_zero(static_cast<uint32_t>(x)); }

struct Dim3 {
  int x, y, z;
};
thread_local Dim3 threadIdx{0, 0, 0};
thread_local Dim3 blockIdx{0, 0, 0};
Dim3 blockDim{1, 1, 1};

void __trap() { std::abort(); }

static std::barrier<>* g_block_barrier = nullptr;
static std::vector<std::barrier<>*> g_warp_barriers;
static std::array<uint32_t, 1024> g_exchange;

static void init_sync(int threads) {
  delete g_block_barrier;
  for (auto* b : g_warp_barriers) delete b;
  g_warp_barriers.clear();
  blockDim = Dim3{threads, 1, 1};
  g_block_barrier = new std::barrier<>(threads);
  for (int w = 0; w < threads / 32; ++w) {
    g_warp_barriers.push_back(new std::barrier<>(32));
  }
}

void __syncthreads() { g_block_barrier->arrive_and_wait(); }
void __syncwarp() { g_warp_barriers[threadIdx.x / 32]->arrive_and_wait(); }
int __popc(unsigned x) { return std::popcount(x); }
int __ffs(unsigned x) { return x == 0 ? 0 : (std::countr_zero(x) + 1); }

unsigned __match_any_sync(unsigned mask, int value) {
  assert(mask == 0xffffffffu);
  g_exchange[threadIdx.x] = static_cast<uint32_t>(value);
  __syncwarp();
  unsigned peers = 0;
  const int base = (threadIdx.x / 32) * 32;
  for (int l = 0; l < 32; ++l) {
    if (static_cast<int>(g_exchange[base + l]) == value) peers |= (1u << l);
  }
  __syncwarp();
  return peers;
}

int __shfl_up_sync(unsigned mask, int value, int delta) {
  assert(mask == 0xffffffffu);
  g_exchange[threadIdx.x] = static_cast<uint32_t>(value);
  __syncwarp();
  int res = (threadIdx.x % 32 >= delta) ? static_cast<int>(g_exchange[threadIdx.x - delta]) : value;
  __syncwarp();
  return res;
}

float __shfl_xor_sync(unsigned mask, float value, int lane_mask) {
  assert(mask == 0xffffffffu);
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  g_exchange[threadIdx.x] = bits;
  __syncwarp();
  const int base = (threadIdx.x / 32) * 32;
  const int src = base + ((threadIdx.x % 32) ^ lane_mask);
  float res;
  std::memcpy(&res, &g_exchange[src], sizeof(res));
  __syncwarp();
  return res;
}

int32_t __shfl_xor_sync(unsigned mask, int32_t value, int lane_mask) {
  assert(mask == 0xffffffffu);
  g_exchange[threadIdx.x] = static_cast<uint32_t>(value);
  __syncwarp();
  const int base = (threadIdx.x / 32) * 32;
  const int src = base + ((threadIdx.x % 32) ^ lane_mask);
  int32_t res = static_cast<int32_t>(g_exchange[src]);
  __syncwarp();
  return res;
}

uint32_t __shfl_xor_sync(unsigned mask, uint32_t value, int lane_mask) {
  assert(mask == 0xffffffffu);
  g_exchange[threadIdx.x] = value;
  __syncwarp();
  const int base = (threadIdx.x / 32) * 32;
  const int src = base + ((threadIdx.x % 32) ^ lane_mask);
  uint32_t res = g_exchange[src];
  __syncwarp();
  return res;
}

uint32_t __shfl_sync(unsigned mask, uint32_t value, int src_lane) {
  assert(mask == 0xffffffffu);
  g_exchange[threadIdx.x] = value;
  __syncwarp();
  const int base = (threadIdx.x / 32) * 32;
  uint32_t res = g_exchange[base + (src_lane & 31)];
  __syncwarp();
  return res;
}

float __shfl_sync(unsigned mask, float value, int src_lane) {
  return std::bit_cast<float>(__shfl_sync(mask, std::bit_cast<uint32_t>(value), src_lane));
}

int32_t __shfl_sync(unsigned mask, int32_t value, int src_lane) {
  assert(mask == 0xffffffffu);
  g_exchange[threadIdx.x] = static_cast<uint32_t>(value);
  __syncwarp();
  const int base = (threadIdx.x / 32) * 32;
  int32_t res = static_cast<int32_t>(g_exchange[base + (src_lane & 31)]);
  __syncwarp();
  return res;
}

unsigned atomicAdd(uint32_t* p, unsigned x) {
  return std::atomic_ref<uint32_t>(*p).fetch_add(x);
}

unsigned __ballot_sync(unsigned mask, int predicate) {
  assert(mask == 0xffffffffu);
  g_exchange[threadIdx.x] = predicate ? 1u : 0u;
  __syncwarp();
  unsigned bits = 0u;
  const int base = (threadIdx.x / 32) * 32;
  for (int l = 0; l < 32; ++l) {
    if (g_exchange[base + l]) bits |= (1u << l);
  }
  __syncwarp();
  return bits;
}

#define asm(...) throw std::logic_error("PTX instruction in CPU harness")
#include "router_kernels.inc"
#undef asm

template <typename Fn>
static void run_cta(int threads, int bx, Fn fn) {
  init_sync(threads);
  std::vector<std::thread> pool;
  pool.reserve(threads);
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      threadIdx = Dim3{t, 0, 0};
      blockIdx = Dim3{bx, 0, 0};
      fn();
    });
  }
  for (auto& th : pool) th.join();
}

static void ref_align(const std::vector<int32_t>& ids, int block_size,
                      std::vector<int32_t>& out_sorted,
                      std::vector<int32_t>& out_experts) {
  const int pairs = static_cast<int>(ids.size());
  std::array<std::vector<int32_t>, 512> by_expert;
  for (int p = 0; p < pairs; ++p) {
    if (ids[p] >= 0 && ids[p] < 512) by_expert[ids[p]].push_back(p);
  }
  out_sorted.clear();
  out_experts.clear();
  for (int e = 0; e < 512; ++e) {
    if (by_expert[e].empty()) continue;
    int blocks = (static_cast<int>(by_expert[e].size()) + block_size - 1) / block_size;
    for (int p : by_expert[e]) out_sorted.push_back(p);
    out_sorted.resize(out_sorted.size() + blocks * block_size - by_expert[e].size(), pairs);
    for (int b = 0; b < blocks; ++b) out_experts.push_back(e);
  }
}

static uint32_t f2u(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

int main() {
  constexpr int guard = -777;
  std::mt19937 rng(20261126);
  int align_cases = 0;

  // 1. Fast align {8,16,32,64} up to M=4096 (single-pass <=2048 + 2-pass 2049..=4096).
  for (int tokens : {0, 1, 5, 256, 1024, 2048, 2049, 3072, 4096}) {
    const int pairs = tokens * 10;
    for (int pat = 0; pat < 3; ++pat) {
      std::vector<int32_t> ids(pairs);
      for (int p = 0; p < pairs; ++p) {
        if (pat == 0) ids[p] = static_cast<int32_t>(rng() % 512);
        else if (pat == 1) ids[p] = 511;
        else ids[p] = (p % 3 == 0) ? -1 : static_cast<int32_t>((p * 37) % 512);
      }
      for (int bs : {8, 16, 32, 64}) {
        std::vector<int32_t> ref_sorted, ref_experts;
        ref_align(ids, bs, ref_sorted, ref_experts);
        int ref_total = static_cast<int>(ref_sorted.size());
        int ref_blocks = static_cast<int>(ref_experts.size());
        int max_padded = ref_total + bs;
        int max_blocks = ref_blocks + 3;
        int head = (pat == 1) ? 1 : 0;  // test misaligned pointer too
        std::vector<int32_t> sorted(head + max_padded + 1, guard);
        std::vector<int32_t> experts(max_blocks + 1, guard);
        int32_t total = guard;
        run_cta(1024, 0, [&] {
          if (bs == 8) marlin_moe_align8_fast_e512_k10(ids.data(), sorted.data() + head, experts.data(), &total, tokens, max_padded, max_blocks);
          else if (bs == 16) marlin_moe_align16_fast_e512_k10(ids.data(), sorted.data() + head, experts.data(), &total, tokens, max_padded, max_blocks);
          else if (bs == 32) marlin_moe_align32_fast_e512_k10(ids.data(), sorted.data() + head, experts.data(), &total, tokens, max_padded, max_blocks);
          else marlin_moe_align64_fast_e512_k10(ids.data(), sorted.data() + head, experts.data(), &total, tokens, max_padded, max_blocks);
        });
        assert(total == ref_total);
        for (int i = 0; i < head; ++i) assert(sorted[i] == guard);
        for (int i = 0; i < ref_total; ++i) assert(sorted[head + i] == ref_sorted[i]);
        for (int i = head + ref_total; i < static_cast<int>(sorted.size()); ++i) assert(sorted[i] == guard);
        for (int i = 0; i < ref_blocks; ++i) assert(experts[i] == ref_experts[i]);
        for (int i = ref_blocks; i < max_blocks; ++i) assert(experts[i] == -1);
        assert(experts[max_blocks] == guard);
        ++align_cases;
      }
    }
  }

  // 2. Fused router_top10_align8_fused_e512_k10 bit-exact parity vs router_top10_cuda + align8_fast across M=0..16.
  int fused_cases = 0;
  auto check_fused = [&](const std::vector<__nv_bfloat16>& logits, int stride, int tokens, bool exact, bool null_ids) {
    const int pairs = tokens * 10;
    std::vector<int32_t> ref_ids(pairs, guard);
    std::vector<float> ref_w(pairs, -99.0f);
    if (tokens > 0) {
      int grid_x = (tokens + 3) / 4;
      for (int bx = 0; bx < grid_x; ++bx) {
        run_cta(128, bx, [&] {
          router_top10_cuda(logits.data(), ref_ids.data(), ref_w.data(), stride, tokens);
        });
      }
    }
    int ref_cap = pairs + 512 * 7;
    int ref_bcap = ref_cap / 8 + 4;
    std::vector<int32_t> ref_sorted(ref_cap, guard);
    std::vector<int32_t> ref_experts(ref_bcap, guard);
    int32_t ref_total = guard;
    run_cta(1024, 0, [&] {
      marlin_moe_align8_fast_e512_k10(ref_ids.data(), ref_sorted.data(), ref_experts.data(), &ref_total, tokens, ref_cap, ref_bcap);
    });
    int ref_blocks = ref_total / 8;

    int max_padded = exact ? ref_total : ref_cap;
    int max_blocks = exact ? (tokens == 0 ? 4 : ref_blocks) : ref_bcap;
    int head = exact ? 1 : 0;
    std::vector<int32_t> got_ids(pairs, guard);
    std::vector<float> got_w(pairs, -99.0f);
    std::vector<int32_t> got_sorted(head + max_padded + 1, guard);
    std::vector<int32_t> got_experts(max_blocks + 1, guard);
    int32_t got_total = guard;
    run_cta(512, 0, [&] {
      router_top10_align8_fused_e512_k10(
          logits.data(),
          null_ids ? nullptr : got_ids.data(),
          got_w.data(),
          got_sorted.data() + head,
          got_experts.data(),
          &got_total,
          stride,
          tokens,
          max_padded,
          max_blocks);
    });

    assert(got_total == ref_total);
    if (!null_ids) {
      for (int i = 0; i < pairs; ++i) assert(got_ids[i] == ref_ids[i]);
    }
    for (int i = 0; i < pairs; ++i) assert(f2u(got_w[i]) == f2u(ref_w[i]));
    for (int i = 0; i < head; ++i) assert(got_sorted[i] == guard);
    for (int i = 0; i < ref_total; ++i) assert(got_sorted[head + i] == ref_sorted[i]);
    for (int i = head + ref_total; i < static_cast<int>(got_sorted.size()); ++i) assert(got_sorted[i] == guard);
    for (int i = 0; i < ref_blocks; ++i) assert(got_experts[i] == ref_experts[i]);
    for (int i = ref_blocks; i < max_blocks; ++i) assert(got_experts[i] == -1);
    assert(got_experts[max_blocks] == guard);
    ++fused_cases;
  };

  std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
  for (int m = 0; m <= 16; ++m) {
    for (int stride : {512, 1793}) {
      std::vector<__nv_bfloat16> logits(static_cast<size_t>(m) * stride);
      for (auto& x : logits) x = __float2bfloat16_rn(dist(rng));
      check_fused(logits, stride, m, true, false);
      check_fused(logits, stride, m, false, m == 5);
    }
  }

  // Duplicate experts (M=9 and M=16 identical rows -> spans 2 M=8 blocks).
  std::vector<__nv_bfloat16> base_row(512);
  for (auto& x : base_row) x = __float2bfloat16_rn(dist(rng));
  for (int m : {9, 16}) {
    std::vector<__nv_bfloat16> dup(static_cast<size_t>(m) * 512);
    for (int t = 0; t < m; ++t) std::copy(base_row.begin(), base_row.end(), dup.begin() + t * 512);
    check_fused(dup, 512, m, true, false);
    check_fused(dup, 512, m, false, false);
  }

  // Ties + NaN + Inf + all -Inf packed into M=8 with stride=1800.
  std::vector<__nv_bfloat16> edge(8 * 1800, __float2bfloat16_rn(-2.0f));
  // Row 0: all zeros
  for (int c = 0; c < 512; ++c) edge[0 * 1800 + c] = __float2bfloat16_rn(0.0f);
  // Row 1: 12-way cross-lane tie
  for (int idx : {3, 7, 19, 35, 67, 100, 131, 200, 300, 400, 450, 511})
    edge[1 * 1800 + idx] = __float2bfloat16_rn(5.0f);
  // Row 2: intra-lane stride-32 tie
  for (int k = 0; k < 16; ++k) edge[2 * 1800 + 5 + 32 * k] = __float2bfloat16_rn(4.0f);
  // Row 3: large positive + underflow tail tie
  for (int c = 0; c < 512; ++c) edge[3 * 1800 + c] = __float2bfloat16_rn(-100.0f);
  edge[3 * 1800 + 257] = __float2bfloat16_rn(100.0f);
  // Row 4: NaN at lane 0
  edge[4 * 1800 + 0] = __nv_bfloat16{0x7fc0u};
  // Row 5: NaN mid-row
  edge[5 * 1800 + 17] = __nv_bfloat16{0x7fc0u};
  // Row 6: +Inf
  edge[6 * 1800 + 300] = __nv_bfloat16{0x7f80u};
  // Row 7: all -Inf
  for (int c = 0; c < 512; ++c) edge[7 * 1800 + c] = __nv_bfloat16{0xff80u};
  check_fused(edge, 1800, 8, true, false);
  check_fused(edge, 1800, 8, false, false);

  // 3. Wave D9 router_top10_align8_m8_v2_e512_k10 parity vs router_top10_cuda + align8_fast across M=0..8.
  int v2_cases = 0;
  float v2_max_w_diff = 0.0f;
  auto check_v2 = [&](const std::vector<__nv_bfloat16>& logits, int stride, int tokens, bool exact, bool null_ids) {
    const int pairs = tokens * 10;
    std::vector<int32_t> ref_ids(pairs, guard);
    std::vector<float> ref_w(pairs, -99.0f);
    if (tokens > 0) {
      int grid_x = (tokens + 3) / 4;
      for (int bx = 0; bx < grid_x; ++bx) {
        run_cta(128, bx, [&] {
          router_top10_cuda(logits.data(), ref_ids.data(), ref_w.data(), stride, tokens);
        });
      }
    }
    int ref_cap = pairs + 512 * 7;
    int ref_bcap = ref_cap / 8 + 4;
    std::vector<int32_t> ref_sorted(ref_cap, guard);
    std::vector<int32_t> ref_experts(ref_bcap, guard);
    int32_t ref_total = guard;
    run_cta(1024, 0, [&] {
      marlin_moe_align8_fast_e512_k10(ref_ids.data(), ref_sorted.data(), ref_experts.data(), &ref_total, tokens, ref_cap, ref_bcap);
    });
    int ref_blocks = ref_total / 8;

    int max_padded = exact ? ref_total : ref_cap;
    int max_blocks = exact ? (tokens == 0 ? 4 : ref_blocks) : ref_bcap;
    int head = exact ? 1 : 0;
    std::vector<int32_t> got_ids(pairs, guard);
    std::vector<float> got_w(pairs, -99.0f);
    std::vector<int32_t> got_sorted(head + max_padded + 1, guard);
    std::vector<int32_t> got_experts(max_blocks + 1, guard);
    int32_t got_total = guard;
    run_cta(512, 0, [&] {
      router_top10_align8_m8_v2_e512_k10(
          logits.data(),
          null_ids ? nullptr : got_ids.data(),
          got_w.data(),
          got_sorted.data() + head,
          got_experts.data(),
          &got_total,
          stride,
          tokens,
          max_padded,
          max_blocks);
    });

    assert(got_total == ref_total);
    if (!null_ids) {
      for (int i = 0; i < pairs; ++i) assert(got_ids[i] == ref_ids[i]);
    }
    for (int i = 0; i < pairs; ++i) {
      if (std::isnan(ref_w[i])) {
        assert(std::isnan(got_w[i]));
      } else {
        float diff = std::fabs(got_w[i] - ref_w[i]);
        if (diff > v2_max_w_diff) v2_max_w_diff = diff;
        assert(diff <= 1e-6f);
      }
    }
    for (int i = 0; i < head; ++i) assert(got_sorted[i] == guard);
    for (int i = 0; i < ref_total; ++i) assert(got_sorted[head + i] == ref_sorted[i]);
    for (int i = head + ref_total; i < static_cast<int>(got_sorted.size()); ++i) assert(got_sorted[i] == guard);
    for (int i = 0; i < ref_blocks; ++i) assert(got_experts[i] == ref_experts[i]);
    // Zero writes past num_unique (ref_blocks): unused tail keeps guard intact!
    for (int i = ref_blocks; i <= max_blocks; ++i) assert(got_experts[i] == guard);
    ++v2_cases;
  };

  for (int m = 0; m <= 8; ++m) {
    for (int stride : {512, 1800, 1793}) {
      std::vector<__nv_bfloat16> logits(static_cast<size_t>(m) * stride);
      for (auto& x : logits) x = __float2bfloat16_rn(dist(rng));
      check_v2(logits, stride, m, true, false);
      check_v2(logits, stride, m, false, m == 7);
    }
  }

  // All 8 tokens hitting the exact same 10 experts (full m8 blocks, count=8).
  {
    std::vector<__nv_bfloat16> same8(8 * 512);
    for (int t = 0; t < 8; ++t) std::copy(base_row.begin(), base_row.end(), same8.begin() + t * 512);
    check_v2(same8, 512, 8, true, false);
    check_v2(same8, 512, 8, false, false);
  }

  // All 8 tokens hitting 80 completely disjoint experts (num_unique=80, total=640).
  {
    std::vector<__nv_bfloat16> disj8(8 * 512, __float2bfloat16_rn(-5.0f));
    for (int t = 0; t < 8; ++t) {
      for (int k = 0; k < 10; ++k) {
        disj8[t * 512 + t * 60 + k * 3] = __float2bfloat16_rn(4.0f - 0.1f * k);
      }
    }
    check_v2(disj8, 512, 8, true, false);
    check_v2(disj8, 512, 8, false, false);
  }

  // -0.0 / +0.0 tie canonicalization + partial -Inf + ties + NaN/+Inf/all--Inf.
  {
    std::vector<__nv_bfloat16> signed_zero(2 * 512, __float2bfloat16_rn(-3.0f));
    for (int c = 0; c < 512; ++c) {
      signed_zero[c] = (c & 1) ? __nv_bfloat16{0x8000u} : __nv_bfloat16{0x0000u};
    }
    // Row 1: 3 finite experts + 509 -Inf experts.
    for (int c = 0; c < 512; ++c) signed_zero[512 + c] = __nv_bfloat16{0xff80u};
    signed_zero[512 + 400] = __float2bfloat16_rn(2.0f);
    signed_zero[512 + 17] = __float2bfloat16_rn(1.0f);
    signed_zero[512 + 511] = __float2bfloat16_rn(-1.0f);
    check_v2(signed_zero, 512, 2, true, false);
    check_v2(signed_zero, 512, 2, false, false);
  }
  check_v2(edge, 1800, 8, true, false);
  check_v2(edge, 1800, 8, false, false);

  // 3b. Wave V5B router_top10_align8_m64_v2_e512_k10 parity across M=0..64.
  int m64_v2_cases = 0;
  auto check_m64_v2 = [&](const std::vector<__nv_bfloat16>& logits, int stride, int tokens, bool exact, bool null_ids) {
    const int pairs = tokens * 10;
    std::vector<int32_t> ref_ids(pairs, guard);
    std::vector<float> ref_w(pairs, -99.0f);
    if (tokens > 0) {
      int grid_x = (tokens + 3) / 4;
      for (int bx = 0; bx < grid_x; ++bx) {
        run_cta(128, bx, [&] {
          router_top10_cuda(logits.data(), ref_ids.data(), ref_w.data(), stride, tokens);
        });
      }
    }
    int ref_cap = pairs + 512 * 7;
    int ref_bcap = ref_cap / 8 + 4;
    std::vector<int32_t> ref_sorted(ref_cap, guard);
    std::vector<int32_t> ref_experts(ref_bcap, guard);
    int32_t ref_total = guard;
    run_cta(1024, 0, [&] {
      marlin_moe_align8_fast_e512_k10(ref_ids.data(), ref_sorted.data(), ref_experts.data(), &ref_total, tokens, ref_cap, ref_bcap);
    });
    int ref_blocks = ref_total / 8;

    int max_padded = exact ? ref_total : ref_cap;
    int max_blocks = exact ? (tokens == 0 ? 4 : ref_blocks) : ref_bcap;
    int head = exact ? 1 : 0;
    std::vector<int32_t> got_ids(pairs, guard);
    std::vector<float> got_w(pairs, -99.0f);
    std::vector<int32_t> got_sorted(head + max_padded + 1, guard);
    std::vector<int32_t> got_experts(max_blocks + 1, guard);
    int32_t got_total = guard;
    run_cta(1024, 0, [&] {
      router_top10_align8_m64_v2_e512_k10(
          logits.data(),
          null_ids ? nullptr : got_ids.data(),
          got_w.data(),
          got_sorted.data() + head,
          got_experts.data(),
          &got_total,
          stride,
          tokens,
          max_padded,
          max_blocks);
    });

    assert(got_total == ref_total);
    if (!null_ids) {
      for (int i = 0; i < pairs; ++i) assert(got_ids[i] == ref_ids[i]);
    }
    for (int i = 0; i < pairs; ++i) {
      if (std::isnan(ref_w[i])) {
        assert(std::isnan(got_w[i]));
      } else {
        float diff = std::fabs(got_w[i] - ref_w[i]);
        assert(diff <= 1e-6f);
      }
    }
    for (int i = 0; i < head; ++i) assert(got_sorted[i] == guard);
    for (int i = 0; i < ref_total; ++i) assert(got_sorted[head + i] == ref_sorted[i]);
    for (int i = head + ref_total; i < static_cast<int>(got_sorted.size()); ++i) assert(got_sorted[i] == guard);
    for (int i = 0; i < ref_blocks; ++i) assert(got_experts[i] == ref_experts[i]);
    for (int i = ref_blocks; i <= max_blocks; ++i) assert(got_experts[i] == guard);
    ++m64_v2_cases;
  };

  for (int m : {0, 1, 5, 8, 9, 16, 32, 40, 64}) {
    for (int stride : {512, 1800, 1793}) {
      std::vector<__nv_bfloat16> logits(static_cast<size_t>(m) * stride);
      for (auto& x : logits) x = __float2bfloat16_rn(dist(rng));
      check_m64_v2(logits, stride, m, true, false);
      check_m64_v2(logits, stride, m, false, m == 40);
    }
  }
  {
    std::vector<__nv_bfloat16> base_row(512);
    for (auto& x : base_row) x = __float2bfloat16_rn(dist(rng));
    std::vector<__nv_bfloat16> same64(64 * 512);
    for (int t = 0; t < 64; ++t) {
      std::copy(base_row.begin(), base_row.end(), same64.begin() + t * 512);
    }
    check_m64_v2(same64, 512, 64, true, false);
    check_m64_v2(same64, 512, 64, false, false);
  }
  check_m64_v2(edge, 1800, 8, true, false);
  assert(m64_v2_cases > 0);

  // 4. Wave D9 vectorized uint4 moe_reduce_shared_gate_strided_bf16_v2 bit-exact parity vs v1.
  int reduce_v2_cases = 0;
  for (int m : {1, 5, 7, 8}) {
    std::vector<__nv_bfloat16> partial(static_cast<size_t>(m) * 10 * 2560);
    std::vector<__nv_bfloat16> shared(static_cast<size_t>(m) * 2560);
    for (auto& x : partial) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : shared) x = __float2bfloat16_rn(dist(rng));
    for (int stride : {1, 1800, 1793}) {
      std::vector<__nv_bfloat16> gate(static_cast<size_t>(m) * stride);
      for (auto& x : gate) x = __float2bfloat16_rn(dist(rng));
      std::vector<__nv_bfloat16> out_v1(static_cast<size_t>(m) * 2560, __nv_bfloat16{0xdead});
      std::vector<__nv_bfloat16> out_v2(static_cast<size_t>(m) * 2560, __nv_bfloat16{0xbeef});
      for (int bx = 0; bx < m; ++bx) {
        for (int by = 0; by < 10; ++by) {
          init_sync(128);
          for (int t = 0; t < 128; ++t) {
            threadIdx = Dim3{t, 0, 0};
            blockIdx = Dim3{bx, by, 0};
            moe_reduce_shared_gate_strided_bf16(
                partial.data(), shared.data(), gate.data(), out_v1.data(), stride, m);
          }
          init_sync(32);
          for (int t = 0; t < 32; ++t) {
            threadIdx = Dim3{t, 0, 0};
            blockIdx = Dim3{bx, by, 0};
            moe_reduce_shared_gate_strided_bf16_v2(
                partial.data(), shared.data(), gate.data(), out_v2.data(), stride, m);
          }
        }
      }
      for (size_t i = 0; i < out_v1.size(); ++i) {
        assert(out_v1[i].raw == out_v2[i].raw);
      }
      ++reduce_v2_cases;
    }
  }

  // 5. Wave V3: marlin_moe_align32_fast3072_e512_k10 single-pass parity up to M=3072.
  int align3072_cases = 0;
  for (int tokens : {0, 1, 2048, 2049, 3071, 3072}) {
    const int pairs = tokens * 10;
    std::vector<int32_t> ids(pairs);
    for (int p = 0; p < pairs; ++p) ids[p] = static_cast<int32_t>(rng() % 512);
    std::vector<int32_t> ref_sorted, ref_experts;
    ref_align(ids, 32, ref_sorted, ref_experts);
    int ref_total = static_cast<int>(ref_sorted.size());
    int ref_blocks = static_cast<int>(ref_experts.size());
    int max_padded = ref_total + 32;
    int max_blocks = ref_blocks + 3;
    std::vector<int32_t> sorted(max_padded + 1, guard);
    std::vector<int32_t> experts(max_blocks + 1, guard);
    int32_t total = guard;
    run_cta(1024, 0, [&] {
      marlin_moe_align32_fast3072_e512_k10(
          ids.data(), sorted.data(), experts.data(), &total, tokens, max_padded, max_blocks);
    });
    assert(total == ref_total);
    for (int i = 0; i < ref_total; ++i) assert(sorted[i] == ref_sorted[i]);
    for (int i = 0; i < ref_blocks; ++i) assert(experts[i] == ref_experts[i]);
    for (int i = ref_blocks; i < max_blocks; ++i) assert(experts[i] == -1);
    ++align3072_cases;
  }

  // 6. Wave V3: ple_short_conv_prefill_cuda bit-exact parity vs reference (including in-place alias).
  int ple_conv_cases = 0;
  {
    const std::vector<int> seq_lens = {1, 9, 10, 13};
    const int total_t = 33;
    std::vector<int32_t> query_starts = {0, 1, 10, 20, 33};
    std::vector<int32_t> token_request;
    for (size_t r = 0; r < seq_lens.size(); ++r) {
      for (int k = 0; k < seq_lens[r]; ++k) token_request.push_back(static_cast<int32_t>(r));
    }
    std::vector<int32_t> state_indices = {1, 2, 3, 4};
    constexpr int C = 10240;
    std::vector<__nv_bfloat16> x_in(static_cast<size_t>(total_t) * C);
    std::vector<__nv_bfloat16> state(static_cast<size_t>(5) * C * 9);
    std::vector<__nv_bfloat16> w(static_cast<size_t>(C) * 4);
    std::vector<__nv_bfloat16> res(static_cast<size_t>(total_t) * C);
    std::vector<__nv_bfloat16> outer(static_cast<size_t>(total_t) * C);
    for (auto& v : x_in) v = __float2bfloat16_rn(dist(rng) * 0.25f);
    for (auto& v : state) v = __float2bfloat16_rn(dist(rng) * 0.25f);
    for (auto& v : w) v = __float2bfloat16_rn(dist(rng) * 0.25f);
    for (auto& v : res) v = __float2bfloat16_rn(dist(rng) * 0.25f);
    for (auto& v : outer) v = __float2bfloat16_rn(dist(rng) * 0.25f);

    std::vector<__nv_bfloat16> ref_out(static_cast<size_t>(total_t) * C);
    for (int t = 0; t < total_t; ++t) {
      int r = token_request[t];
      int qs = query_starts[r];
      int j = t - qs;
      int sid = state_indices[r];
      for (int c = 0; c < C; ++c) {
        float acc = 0.0f;
        for (int k = 0; k < 4; ++k) {
          int h = j + 3 * k;
          float tap = (h <= 8)
              ? __bfloat162float(state[(static_cast<size_t>(sid) * C + c) * 9 + h])
              : __bfloat162float(x_in[static_cast<size_t>(qs + h - 9) * C + c]);
          acc += __bfloat162float(w[static_cast<size_t>(c) * 4 + k]) * tap;
        }
        float conv = __bfloat162float(__float2bfloat16_rn(acc));
        float co = __bfloat162float(__float2bfloat16_rn(conv / (1.0f + std::exp(-conv))));
        float ple = __bfloat162float(__float2bfloat16_rn(__bfloat162float(res[static_cast<size_t>(t) * C + c]) + co));
        ref_out[static_cast<size_t>(t) * C + c] =
            __float2bfloat16_rn(__bfloat162float(outer[static_cast<size_t>(t) * C + c]) + ple);
      }
    }

    std::vector<__nv_bfloat16> got_out = outer;  // in-place outer_residual == out alias
    const int grid_x = (total_t + 7) / 8;
    for (int bx = 0; bx < grid_x; ++bx) {
      for (int by = 0; by < 20; ++by) {
        init_sync(128);
        for (int t = 0; t < 128; ++t) {
          threadIdx = Dim3{t, 0, 0};
          blockIdx = Dim3{bx, by, 0};
          ple_short_conv_prefill_cuda(
              x_in.data(), state.data(), w.data(), res.data(),
              got_out.data(), got_out.data(),
              state_indices.data(), token_request.data(), query_starts.data(), total_t);
        }
      }
    }
    for (size_t i = 0; i < ref_out.size(); ++i) {
      assert(got_out[i].raw == ref_out[i].raw);
    }
    ++ple_conv_cases;
  }

  // 7. Wave V3 (Astra A13): Exhaustive 65,536 BF16 pattern round-trip + per-bw + LLM normal test.
  int pp_pack_cases = 0;
  auto check_pp_pack = [&](const std::vector<__nv_bfloat16>& src, bool expect_compress) {
    assert(src.size() % 128 == 0);
    const int num_blocks = static_cast<int>(src.size() / 128);
    const uint32_t raw_bytes = static_cast<uint32_t>(num_blocks) * 256u;
    const uint32_t data_base = 16u + (((static_cast<uint32_t>(num_blocks) * 4u) + 7u) & ~7u);
    const uint32_t max_packed = data_base + static_cast<uint32_t>(num_blocks) * 264u;
    std::vector<uint8_t> packed(max_packed, 0xaa);
    uint32_t* meta = reinterpret_cast<uint32_t*>(packed.data());
    meta[0] = data_base;
    meta[1] = static_cast<uint32_t>(num_blocks);
    meta[2] = raw_bytes;
    meta[3] = data_base;

    const int grid_x = (num_blocks + 3) / 4;
    for (int bx = 0; bx < grid_x; ++bx) {
      run_cta(128, bx, [&] {
        bf16_pp_pack_cuda(src.data(), packed.data(), num_blocks, static_cast<int32_t>(max_packed));
      });
    }
    const uint32_t packed_bytes = meta[0];
    assert(packed_bytes > data_base && packed_bytes <= max_packed);
    if (expect_compress) {
      assert(packed_bytes < raw_bytes);
    }

    std::vector<__nv_bfloat16> dst(src.size(), __nv_bfloat16{0xdead});
    for (int bx = 0; bx < grid_x; ++bx) {
      run_cta(128, bx, [&] {
        bf16_pp_unpack_cuda(packed.data(), dst.data(), num_blocks);
      });
    }
    for (size_t i = 0; i < src.size(); ++i) {
      assert(dst[i].raw == src[i].raw);
    }
    ++pp_pack_cases;
  };

  // 7a. All 65,536 BF16 bit patterns in sequential order (covers bw=0..1, NaNs, Infs, +/-0, subnormals).
  {
    std::vector<__nv_bfloat16> all(65536);
    for (int i = 0; i < 65536; ++i) all[i] = __nv_bfloat16{static_cast<uint16_t>(i)};
    check_pp_pack(all, true);
    // 7b. Shuffled all 65,536 patterns (exercises bw=8 literal fallback on wide-span blocks).
    std::shuffle(all.begin(), all.end(), rng);
    check_pp_pack(all, false);
  }
  // 7c. Explicit per-bit-width coverage for bw = 0, 1, 2, 3, 4, 5, 6, 7, 8 + realistic normal activations.
  {
    std::vector<__nv_bfloat16> per_bw(9 * 128);
    const uint32_t spans[9] = {0, 1, 3, 7, 15, 31, 63, 127, 255};
    for (int b = 0; b < 9; ++b) {
      for (int i = 0; i < 128; ++i) {
        uint32_t exp = (b == 8) ? ((i == 0) ? 0u : 255u) : (100u + (i == 127 ? spans[b] : (i % (spans[b] + 1u))));
        uint32_t sign = (i & 1u);
        uint32_t mant = static_cast<uint32_t>(i & 0x7fu);
        per_bw[b * 128 + i] = __nv_bfloat16{static_cast<uint16_t>((sign << 15) | (exp << 7) | mant)};
      }
    }
    check_pp_pack(per_bw, true);

    std::normal_distribution<float> ndist(0.0f, 0.5f);
    std::vector<__nv_bfloat16> llm(4 * 10240);
    for (auto& v : llm) v = __float2bfloat16_rn(ndist(rng));
    check_pp_pack(llm, true);
  }

  std::cout << "PASS align=" << align_cases << " fused=" << fused_cases
            << " v2=" << v2_cases << " reduce_v2=" << reduce_v2_cases
            << " align3072=" << align3072_cases << " ple=" << ple_conv_cases
            << " pp_pack=" << pp_pack_cases << "\n";
  return 0;
}
'''


class RouterCudaBuildAndDryRunTest(unittest.TestCase):
    def test_build_router_cuda_and_manifest_schema(self):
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
                "printf 'FAKE_SM80_CUBIN_ROUTER_CUDA' > \"$out\"\n",
                encoding="utf-8",
            )
            fake_nvcc.chmod(fake_nvcc.stat().st_mode | stat.S_IEXEC)

            out_dir = tmp_path / "router_cuda"
            manifest = router_cuda.build_router_cuda(out_dir, nvcc=str(fake_nvcc))

            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                manifest["target"],
                {"backend": "cuda", "architecture": 80, "warp_size": 32},
            )
            cubin_bytes = (out_dir / router_cuda.CUBIN_NAME).read_bytes()
            expected_sha = hashlib.sha256(cubin_bytes).hexdigest()
            self.assertEqual(len(manifest["kernels"]), 24)
            names = [k["name"] for k in manifest["kernels"]]
            self.assertEqual(
                names,
                [
                    "router_top10_cuda",
                    "silu_and_mul_strided_bf16",
                    "moe_reduce_shared_gate_strided_bf16",
                    "split_ba_bf16",
                    "split_hc_down_bf16",
                    "marlin_moe_align8_chunk256",
                    "marlin_moe_align8_fast_e512_k10",
                    "marlin_moe_align16_fast_e512_k10",
                    "marlin_moe_align32_fast_e512_k10",
                    "marlin_moe_align64_fast_e512_k10",
                    "router_top10_align8_fused_e512_k10",
                    "router_top10_align8_m8_v2_e512_k10",
                    "moe_reduce_shared_gate_strided_bf16_v2",
                    "moe_reduce_shared_gate_strided_bf16_v3",
                    "embed_broadcast_ple_fp8_lut_cuda",
                    "marlin_moe_align32_fast3072_e512_k10",
                    "ple_short_conv_prefill_cuda",
                    "bf16_pp_pack_cuda",
                    "bf16_pp_unpack_cuda",
                    "router_top10_align8_m64_v2_e512_k10",
                    "silu_and_mul_strided_bf16_v2",
                    "moe_reduce_shared_gate_strided_bf16_v4",
                    "ple_gate_cuda",
                    "ple_short_conv_decode_k8_cuda",
                ],
            )
            test_router_cuda.check_w3b_manifest_abi(manifest)
            legacy_align = manifest["kernels"][5]
            for index, kernel in enumerate(manifest["kernels"]):
                self.assertEqual(kernel["entry_symbol"], kernel["name"])
                self.assertEqual(kernel["hidden_arguments"], [])
                expected_warps = 4
                if index == 5:
                    expected_warps = 8
                elif 6 <= index <= 9:
                    expected_warps = 32
                    self.assertEqual(kernel["arguments"], legacy_align["arguments"])
                    self.assertEqual(kernel["grid"], "(1, 1, 1)")
                    self.assertEqual(
                        kernel["constexprs"],
                        {
                            "EXPERTS": 512,
                            "MAX_TOKENS": 4096,
                            "MOE_BLOCK_SIZE": (8, 16, 32, 64)[index - 6],
                        },
                    )
                elif index == 10:
                    expected_warps = 16
                    self.assertEqual(
                        kernel["arguments"],
                        router_cuda.arguments(router_cuda.FUSED_ROUTER_ALIGN8_ARGS),
                    )
                    self.assertEqual(kernel["grid"], "(1, 1, 1)")
                    self.assertEqual(
                        kernel["constexprs"],
                        {"EXPERTS": 512, "MAX_TOKENS": 16, "MOE_BLOCK_SIZE": 8, "TOPK": 10},
                    )
                elif index == 11:
                    expected_warps = 16
                    self.assertEqual(
                        kernel["arguments"],
                        router_cuda.arguments(router_cuda.FUSED_ROUTER_ALIGN8_ARGS),
                    )
                    self.assertEqual(kernel["grid"], "(1, 1, 1)")
                    self.assertEqual(
                        kernel["constexprs"],
                        {"EXPERTS": 512, "MAX_TOKENS": 8, "MOE_BLOCK_SIZE": 8, "TOPK": 10},
                    )
                elif index == 12:
                    expected_warps = 1
                    self.assertEqual(kernel["arguments"], manifest["kernels"][2]["arguments"])
                    self.assertEqual(kernel["grid"], "(M, 10, 1)")
                    self.assertEqual(
                        kernel["constexprs"],
                        {"H": 2560, "TOPK": 10, "BLOCK_H": 256, "VEC_WIDTH": 8},
                    )
                elif index == 13:
                    expected_warps = 4
                    self.assertEqual(kernel["arguments"], manifest["kernels"][2]["arguments"])
                    self.assertEqual(kernel["grid"], "(cdiv(M, 2), 5, 1)")
                    self.assertEqual(
                        kernel["constexprs"],
                        {"H": 2560, "TOPK": 10, "VEC_WIDTH": 8},
                    )
                elif index == 14:
                    expected_warps = 2
                    self.assertEqual(kernel["grid"], "(M, 5, 1)")
                    self.assertEqual(
                        kernel["constexprs"],
                        {"H": 2560, "HC_STREAMS": 4, "PLE_EMBED": 2560},
                    )
                elif index == 15:
                    expected_warps = 32
                    self.assertEqual(kernel["arguments"], legacy_align["arguments"])
                    self.assertEqual(kernel["grid"], "(1, 1, 1)")
                    self.assertEqual(
                        kernel["constexprs"],
                        {"EXPERTS": 512, "MAX_TOKENS": 3072, "MOE_BLOCK_SIZE": 32},
                    )
                elif index == 16:
                    expected_warps = 4
                    self.assertEqual(kernel["grid"], "(cdiv(M, 8), 20, 1)")
                    self.assertEqual(
                        kernel["constexprs"],
                        {"C": 10240, "DILATION": 3, "KERNEL_SIZE": 4, "STATE_LEN": 9, "TILE_T": 8},
                    )
                elif index in (17, 18):
                    expected_warps = 4
                    self.assertEqual(kernel["grid"], "(cdiv(M, 4), 1, 1)")
                    self.assertEqual(kernel["constexprs"], {"BLOCK_ELEMS": 128})
                elif index == 19:
                    expected_warps = 32
                    self.assertEqual(
                        kernel["arguments"],
                        router_cuda.arguments(router_cuda.FUSED_ROUTER_ALIGN8_ARGS),
                    )
                    self.assertEqual(kernel["grid"], "(1, 1, 1)")
                    self.assertEqual(
                        kernel["constexprs"],
                        {"EXPERTS": 512, "MAX_TOKENS": 64, "MOE_BLOCK_SIZE": 8, "TOPK": 10},
                    )
                elif index in (20, 21):
                    expected_warps = 5
                self.assertEqual(kernel["num_warps"], expected_warps)
                self.assertEqual(kernel["shared_memory_bytes"], 0)
                self.assertEqual(kernel["cubin"], router_cuda.CUBIN_NAME)
                self.assertEqual(kernel["sha256"], expected_sha)

            # Verify tools/build_kernels.py --set router_cuda dispatches to build_router_cuda.
            self.assertIn("router_cuda", build_kernels.KERNEL_SETS)
            out_dir2 = tmp_path / "via_build_kernels"
            env = {**os.environ, "NVCC": str(fake_nvcc)}
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "build_kernels.py"),
                    "--set",
                    "router_cuda",
                    "--out",
                    str(out_dir2),
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("wrote 24 kernels", proc.stdout)
            saved = json.loads((out_dir2 / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, manifest)

    def test_test_router_cuda_default_dry_run_writes_no_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "test_router_cuda.py")],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["mode"], "dry-run")
            self.assertEqual(payload["m_values"], [1, 5, 20, 40, 80])
            self.assertEqual(payload["align256_m_values"], [1, 5, 80, 160, 256])
            self.assertEqual(
                payload["align_fast_m_values"],
                [0, 1, 5, 40, 80, 256, 512, 1024, 2048, 3072, 4096],
            )
            self.assertEqual(payload["align_fast_block_sizes"], [8, 16, 32, 64])
            self.assertEqual(payload["fused_router_align8_m_values"], list(range(17)))
            self.assertEqual(payload["router_align_v2_m_values"], [0, 1, 2, 5, 7, 8])
            self.assertEqual(payload["router_align_m64_v2_m_values"], [0, 1, 5, 8, 9, 16, 32, 40, 64])
            self.assertEqual(payload["moe_reduce_v2_m_values"], [1, 2, 5, 7, 8, 20, 40, 80])
            self.assertTrue(payload["ptxas_spill_check"])
            self.assertEqual(len(payload["kernels"]), 24)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_reference_marlin_align8_python_handles_up_to_256_tokens(self):
        for m in test_router_cuda.ALIGN256_TEST_MS:
            pairs = m * 10
            ids = [(p * 37 + 13) % 512 for p in range(pairs)]
            sorted_ids, expert_ids, total = test_router_cuda.reference_marlin_align8_python(ids)
            self.assertEqual(total, len(sorted_ids))
            self.assertEqual(total % 8, 0)
            self.assertEqual(len(expert_ids), total // 8)
            self.assertLessEqual(total, pairs + 512 * 7)
            real = [p for p in sorted_ids if p < pairs]
            self.assertEqual(sorted(real), list(range(pairs)))
            # Within every expert block, pairs must be strictly ascending (stable).
            for block_idx, expert in enumerate(expert_ids):
                chunk = sorted_ids[block_idx * 8 : (block_idx + 1) * 8]
                live = [p for p in chunk if p < pairs]
                self.assertEqual(live, sorted(live))
                self.assertTrue(all(ids[p] == expert for p in live))

    def test_fast_alignment_reference_stable_order_and_padding(self):
        for m in test_router_cuda.ALIGN_FAST_TEST_MS:
            for pattern, ids in test_router_cuda.align_fast_inputs(m).items():
                pairs = len(ids)
                ordered = sorted(
                    (expert, pair) for pair, expert in enumerate(ids) if 0 <= expert < 512
                )
                for block_size in (8, 16, 32, 64):
                    with self.subTest(m=m, pattern=pattern, block_size=block_size):
                        sorted_ids, expert_ids, total = test_router_cuda.reference_marlin_align_python(
                            ids, block_size
                        )
                        self.assertEqual(len(sorted_ids), total)
                        self.assertEqual(len(expert_ids) * block_size, total)
                        cursor = 0
                        expected_experts = []
                        for expert, group in groupby(ordered, key=lambda entry: entry[0]):
                            members = [pair for _, pair in group]
                            padding = -len(members) % block_size
                            length = len(members) + padding
                            self.assertEqual(
                                sorted_ids[cursor : cursor + length], members + [pairs] * padding
                            )
                            expected_experts.extend([expert] * (length // block_size))
                            cursor += length
                        self.assertEqual(cursor, total)
                        self.assertEqual(expected_experts, expert_ids)

    def test_reference_router_top10_exact_tie_breaking(self):
        # All zeros -> lowest 10 indices, uniform 0.1 weights.
        ids, weights = test_router_cuda.reference_router_top10_python([0.0] * 512)
        self.assertEqual(ids, list(range(10)))
        for w in weights:
            self.assertAlmostEqual(w, 0.1, places=7)

        # 12-way tie across warp lanes -> lowest 10 tied indices in ascending order.
        row = [-2.0] * 512
        tied = [3, 7, 19, 35, 67, 100, 131, 200, 300, 400, 450, 511]
        for idx in tied:
            row[idx] = 5.0
        ids, weights = test_router_cuda.reference_router_top10_python(row)
        self.assertEqual(ids, tied[:10])
        for w in weights:
            self.assertAlmostEqual(w, 0.1, places=7)

        # Intra-lane stride-32 tie -> lowest 10 slots in that lane.
        row2 = [-5.0] * 512
        lane_tied = [5 + 32 * k for k in range(16)]
        for idx in lane_tied:
            row2[idx] = 4.0
        ids, weights = test_router_cuda.reference_router_top10_python(row2)
        self.assertEqual(ids, lane_tied[:10])
        self.assertAlmostEqual(sum(weights), 1.0, places=7)

    def test_reference_router_top10_non_finite_cases(self):
        # Single NaN at index 0, single NaN mid-row, +Inf, and all -Inf must
        # return in-bounds expert IDs (0..9, all < 512) and NaN weights.
        nan_first = [0.0] * 512
        nan_first[0] = float("nan")
        nan_mid = [1.0] * 512
        nan_mid[17] = float("nan")
        pos_inf = [0.0] * 512
        pos_inf[300] = float("inf")
        all_neg_inf = [float("-inf")] * 512

        for label, row in [
            ("nan_first", nan_first),
            ("nan_mid", nan_mid),
            ("pos_inf", pos_inf),
            ("all_neg_inf", all_neg_inf),
        ]:
            ids, weights = test_router_cuda.reference_router_top10_python(row)
            self.assertEqual(ids, list(range(10)), msg=label)
            self.assertTrue(all(0 <= idx < 512 for idx in ids), msg=label)
            self.assertTrue(all(math.isnan(w) for w in weights), msg=label)

    def test_driver_load_pack_verifies_sha256_on_every_kernel_entry(self):
        class FakeLib:
            def cuModuleLoadData(self, _mod_ptr, _buf):
                return 0

            def cuModuleGetFunction(self, _fn_ptr, _mod, _sym):
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp)
            cubin_bytes = b"FAKE_SM80_CUBIN_ROUTER_CUDA"
            (pack_dir / router_cuda.CUBIN_NAME).write_bytes(cubin_bytes)
            digest = hashlib.sha256(cubin_bytes).hexdigest()
            manifest = router_cuda.manifest_for_digest(digest)
            # Corrupt only the second kernel entry's sha256 while sharing the same cubin.
            manifest["kernels"][1]["sha256"] = "0" * 64
            (pack_dir / "manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            driver = test_router_cuda.Driver.__new__(test_router_cuda.Driver)
            driver.lib = FakeLib()
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                driver.load_pack(pack_dir)

    @unittest.skipUnless(shutil.which("g++"), "g++ is needed for the CPU CUDA-body check")
    def test_fast_align_4096_and_fused_router_align8_cpu_parity(self):
        source = (ROOT / "kernels/router_cuda/router_top10.cu").read_text(encoding="utf-8")
        # Strip CUDA-only header include; shim provides __nv_bfloat16 and warp intrinsics.
        stripped = source.replace("#include <cuda_bf16.h>", "// cuda_bf16.h shimmed")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "router_kernels.inc").write_text(stripped, encoding="utf-8")
            (root / "check.cpp").write_text(CPU_KERNEL_HARNESS, encoding="utf-8")
            compiled = subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-O2",
                    "-fno-strict-aliasing",
                    "-pthread",
                    str(root / "check.cpp"),
                    "-o",
                    str(root / "check"),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
            result = subprocess.run(
                [str(root / "check")],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(
                result.stdout.strip(),
                "PASS align=108 fused=74 v2=62 reduce_v2=12 align3072=6 ple=1 pp_pack=4",
            )


if __name__ == "__main__":
    unittest.main()
