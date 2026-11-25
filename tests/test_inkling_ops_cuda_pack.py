"""CPU unit tests & g++-compiled host parity tests for Unit I6 (Inkling-2 & DSpark SM80 CUDA kernels).

Compiles the ACTUAL CUDA source files:
  - kernels/inkling_ops_cuda/inkling_ops.cu
  - kernels/inkling_ops_cuda/lm_topk_softcap.cu
  - kernels/inkling_ops_cuda/bf16_gemm_skinny.cu
  - kernels/inkling_ops_cuda/attn_residual_smallm.cu
  - kernels/inkling_ops_cuda/bf16_gemm_tc_reg.cu
  - kernels/inkling_ops_cuda/loop_cd.cu
directly with `g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread` against a minimal
CUDA runtime / warp-shuffle / CTA-barrier host simulator, then verifies numerical
parity of EVERY single kernel against tools/reference_inkling2.py.
"""

from __future__ import annotations

import ctypes
import hashlib
from itertools import combinations
import json
import math
import mmap
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools import inkling_ops_cuda, reference_inkling2 as ref, test_inkling_ops_cuda

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Mock CUDA headers & C++17 host CTA/warp simulator (compiled into shared lib)
# ---------------------------------------------------------------------------

MOCK_CUDA_RUNTIME_H = r"""
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <pthread.h>
#include <thread>
#include <vector>

#ifndef __global__
#define __global__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#ifndef __shared__
#define __shared__ static
#endif

struct dim3 {
  unsigned int x, y, z;
  constexpr dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1)
      : x(x_), y(y_), z(z_) {}
};

struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) uint2 { uint32_t x, y; };

struct alignas(16) uint4 {
  uint32_t x, y, z, w;
};

inline thread_local dim3 threadIdx{0, 0, 0};
inline thread_local dim3 blockIdx{0, 0, 0};
inline thread_local dim3 blockDim{1, 1, 1};
inline thread_local dim3 gridDim{1, 1, 1};

struct CudaSimState {
  static constexpr int MAX_WARPS = 18;

  const unsigned int worker_count;
  pthread_barrier_t cta_barrier;
  pthread_barrier_t half_cta_barrier;
  pthread_barrier_t start_barrier;
  pthread_barrier_t done_barrier;
  pthread_barrier_t warp_barriers[MAX_WARPS];
  pthread_barrier_t octet_barriers[MAX_WARPS * 4];
  uint64_t warp_shfl[MAX_WARPS][32];

  std::function<void()> current_fn;
  dim3 cur_grid{1, 1, 1};
  dim3 cur_block;
  bool stop = false;
  bool initialized = false;
  std::vector<std::thread> workers;

  explicit CudaSimState(unsigned int count) : worker_count(count), cur_block(count, 1, 1) {}

  void init() {
    if (initialized) return;
    initialized = true;
    pthread_barrier_init(&cta_barrier, nullptr, worker_count);
    pthread_barrier_init(&half_cta_barrier, nullptr, worker_count / 2);
    pthread_barrier_init(&start_barrier, nullptr, worker_count + 1);
    pthread_barrier_init(&done_barrier, nullptr, worker_count + 1);
    for (unsigned int w = 0; w < worker_count / 32; ++w) {
      pthread_barrier_init(&warp_barriers[w], nullptr, 32);
    }
    for (unsigned int o = 0; o < worker_count / 8; ++o) {
      pthread_barrier_init(&octet_barriers[o], nullptr, 8);
    }
    workers.reserve(worker_count);
    for (unsigned int t = 0; t < worker_count; ++t) {
      workers.emplace_back([this, t]() {
        for (;;) {
          pthread_barrier_wait(&start_barrier);
          if (stop) break;
          blockDim = cur_block;
          gridDim = cur_grid;
          threadIdx = dim3(static_cast<unsigned int>(t), 0, 0);
          for (unsigned int bz = 0; bz < cur_grid.z; ++bz) {
            for (unsigned int by = 0; by < cur_grid.y; ++by) {
              for (unsigned int bx = 0; bx < cur_grid.x; ++bx) {
                blockIdx = dim3(bx, by, bz);
                if (threadIdx.x < blockDim.x) current_fn();
                pthread_barrier_wait(&cta_barrier);
              }
            }
          }
          pthread_barrier_wait(&done_barrier);
        }
      });
    }
  }

  ~CudaSimState() {
    if (!initialized) return;
    stop = true;
    pthread_barrier_wait(&start_barrier);
    for (auto& w : workers) w.join();
    pthread_barrier_destroy(&cta_barrier);
    pthread_barrier_destroy(&half_cta_barrier);
    pthread_barrier_destroy(&start_barrier);
    pthread_barrier_destroy(&done_barrier);
    for (unsigned int w = 0; w < worker_count / 32; ++w) {
      pthread_barrier_destroy(&warp_barriers[w]);
    }
    for (unsigned int o = 0; o < worker_count / 8; ++o) {
      pthread_barrier_destroy(&octet_barriers[o]);
    }
  }

  void run_parallel(dim3 grid, std::function<void()> fn, unsigned threads = 256) {
    init();
    cur_grid = grid;
    cur_block = dim3(threads, 1, 1);
    current_fn = std::move(fn);
    pthread_barrier_wait(&start_barrier);
    pthread_barrier_wait(&done_barrier);
  }

  void run_serial(dim3 grid, std::function<void()> fn, unsigned threads = 256) {
    blockDim = dim3(threads, 1, 1);
    gridDim = grid;
    for (unsigned int bz = 0; bz < grid.z; ++bz) {
      for (unsigned int by = 0; by < grid.y; ++by) {
        for (unsigned int bx = 0; bx < grid.x; ++bx) {
          blockIdx = dim3(bx, by, bz);
          for (unsigned int tx = 0; tx < threads; ++tx) {
            threadIdx = dim3(tx, 0, 0);
            fn();
          }
        }
      }
    }
  }
};

inline CudaSimState& sim_state(unsigned int threads = blockDim.x) {
  static CudaSimState legacy(256), smallm(576);
  return threads == 576 ? smallm : legacy;
}

inline void __syncthreads() {
  auto& sim = sim_state();
  pthread_barrier_wait(blockDim.x == sim.worker_count ? &sim.cta_barrier : &sim.half_cta_barrier);
}

inline void __syncwarp() {
  pthread_barrier_wait(&sim_state().warp_barriers[threadIdx.x / 32]);
}

template <typename T>
inline T __shfl_xor_sync(uint32_t mask, T val, int lane_mask) {
  auto& st = sim_state();
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  uint64_t bits = 0;
  std::memcpy(&bits, &val, sizeof(T));
  st.warp_shfl[warp_id][lane_id] = bits;
  auto* barrier = mask == 0xffffffffu ? &st.warp_barriers[warp_id] : &st.octet_barriers[tid / 8];
  if (mask != 0xffffffffu && (mask != (0xffu << (lane_id & 24)) || lane_mask >= 8)) {
    std::abort();
  }
  pthread_barrier_wait(barrier);
  const uint64_t other = st.warp_shfl[warp_id][lane_id ^ lane_mask];
  pthread_barrier_wait(barrier);
  T out{};
  std::memcpy(&out, &other, sizeof(T));
  return out;
}

inline uint32_t __float_as_uint(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fadd_rn(float a, float b) { return a + b; }

inline float __uint_as_float(uint32_t u) {
  float v = 0.0f;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}

// Emulate the PTX m16n8k16 instruction at its register boundary. The kernel
// still owns the fragment loads, register ordering and accumulator stores.
inline void host_gate_mma(float (&acc)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                          uint32_t a3, uint32_t b0, uint32_t b1) {
  struct Operands { uint32_t a[4], b[2]; };
  static Operands fragments[8][32];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  auto& regs = fragments[warp];
  regs[lane] = {{a0, a1, a2, a3}, {b0, b1}};
  auto* barrier = &sim_state().warp_barriers[warp];
  pthread_barrier_wait(barrier);
  for (int i = 0; i < 4; ++i) {
    const int m = lane / 4 + 8 * (i / 2);
    const int n = 2 * (lane % 4) + i % 2;
    for (int k = 0; k < 16; ++k) {
      const int pair_lane = (k % 8) / 2;
      const uint32_t a = regs[(m % 8) * 4 + pair_lane].a[(k / 8) * 2 + m / 8];
      const uint32_t b = regs[n * 4 + pair_lane].b[k / 8];
      const int shift = (k % 2) * 16;
      acc[i] += __uint_as_float((a >> shift) << 16) * __uint_as_float((b >> shift) << 16);
    }
  }
  pthread_barrier_wait(barrier);
}
#define INKLING_HOST_MMA host_gate_mma

template <typename T>
inline T __ldg(const T* p) { return *p; }

inline float rsqrtf(float x) {
  return 1.0f / std::sqrt(x);
}
"""

MOCK_CUDA_BF16_H = r"""
#pragma once
#include <cstdint>
#include <cstring>

struct __nv_bfloat16 {
  uint16_t raw;
};

inline uint16_t __bfloat16_as_ushort(__nv_bfloat16 x) { return x.raw; }

inline float __bfloat162float(__nv_bfloat16 x) {
  const uint32_t u = static_cast<uint32_t>(x.raw) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline __nv_bfloat16 __float2bfloat16_rn(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  const uint32_t abs_bits = bits & 0x7FFFFFFFu;
  if (abs_bits > 0x7F800000u) {
    return __nv_bfloat16{0x7FC0u};
  }
  if (abs_bits == 0x7F800000u) {
    return __nv_bfloat16{static_cast<uint16_t>(bits >> 16)};
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  const uint32_t rounded = bits + 0x7FFFu + lsb;
  return __nv_bfloat16{static_cast<uint16_t>(rounded >> 16)};
}
"""

HOST_DISPATCH_CPP = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {
void attn_residual_cuda(const float*, const float*, const float*, float*,
                        int32_t, int32_t, int32_t, int32_t, int32_t);
void dual_rmsnorm_concat_bf16_cuda(const float*, const float*, __nv_bfloat16*,
                                   int32_t, int32_t, float);
void message_gate_apply_cuda(const float*, const float*, const float*, const float*,
                             float*, int32_t, int32_t);
void message_gate_fused_cuda(const float*, const float*, const __nv_bfloat16*,
                             const __nv_bfloat16*, const __nv_bfloat16*, float*,
                             int32_t, int32_t, int32_t, float);
void rmsnorm_f32_to_bf16_cuda(const float*, const __nv_bfloat16*, __nv_bfloat16*,
                              int32_t, int32_t, float);
void rmsnorm_bf16_to_bf16_cuda(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*,
                               int32_t, int32_t, float);
void bf16_to_f32_cuda(const __nv_bfloat16*, float*, int32_t);
void residual_add_f32_to_bf16_cuda(const float*, const float*, __nv_bfloat16*, int32_t);
void static_sconv4_cuda(const __nv_bfloat16*, const __nv_bfloat16*, float*, float*,
                        __nv_bfloat16*, const int32_t*, const int32_t*,
                        int32_t, int32_t, int32_t, int32_t);
void dynamic_sconv4_cuda(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*,
                         float*, float*, __nv_bfloat16*, const int32_t*, const int32_t*,
                         int32_t, int32_t, int32_t, int32_t, int32_t);
void sconv4_commit_cuda(const float*, float*, const int32_t*, const int32_t*,
                        int32_t, int32_t, int32_t);
void dflare_mix_norm_cuda(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*,
                          __nv_bfloat16*, int32_t, int32_t, int32_t, float);
void fused_add_rmsnorm_bf16_cuda(const __nv_bfloat16*, const __nv_bfloat16*,
                                 const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*,
                                 int32_t, int32_t, int32_t, float);
void silu_mul_bf16_cuda(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int32_t);
void dspark_markov_rnn_step_cuda(const __nv_bfloat16*, const __nv_bfloat16*,
                                 __nv_bfloat16*, __nv_bfloat16*, int32_t, int32_t);
void dspark_add_bias_softcap_bf16_cuda(const __nv_bfloat16*, const __nv_bfloat16*,
                                       __nv_bfloat16*, int32_t, int32_t, int32_t, float);
void lm_topk_softcap_f32_split_cuda(const float*, uint64_t*, int32_t*,
                                    int32_t, int32_t, float);
void lm_topk_softcap_f32_merge_cuda(const uint64_t*, const int32_t*, float*, int32_t*,
                                    int32_t*, const int32_t*, int32_t, int32_t, int32_t);
void lm_topk_softcap_bf16_split_cuda(const uint16_t*, uint64_t*, int32_t*,
                                     int32_t, int32_t, float);
void lm_topk_softcap_bf16_merge_cuda(const uint64_t*, const int32_t*, float*, int32_t*,
                                     int32_t*, const int32_t*, int32_t, int32_t, int32_t);
void unpack_qrsg_bf16_cuda(const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*,
                           __nv_bfloat16*, __nv_bfloat16*,
                           int32_t, int32_t, int32_t, int32_t, int32_t);
void unpack_kv_bf16_cuda(const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*,
                         int32_t, int32_t, int32_t);
void message_gate_apply_fg_cuda(const float*, const float*, const float*, float*,
                                int32_t, int32_t);
void static_sconv4_epilogue_cuda(const __nv_bfloat16*, const __nv_bfloat16*, float*, float*,
                                 const float*, float*, __nv_bfloat16*,
                                 const int32_t*, const int32_t*,
                                 int32_t, int32_t, int32_t, int32_t, int32_t);

static inline unsigned int cdiv_u(int32_t a, int32_t b) {
  return static_cast<unsigned int>((a + b - 1) / b);
}

void run_attn_residual(const float* blocks, const float* partial, const float* queries,
                       float* out, int32_t M, int32_t H, int32_t nb, int32_t nq, int32_t nv) {
  sim_state().run_parallel(dim3(static_cast<unsigned int>(M), 1, 1), [=]() {
    attn_residual_cuda(blocks, partial, queries, out, M, H, nb, nq, nv);
  });
}

void run_dual_rmsnorm_concat(const float* h, const float* m, uint16_t* out,
                             int32_t M, int32_t H, float eps) {
  sim_state().run_parallel(dim3(static_cast<unsigned int>(M), 1, 1), [=]() {
    dual_rmsnorm_concat_bf16_cuda(h, m, reinterpret_cast<__nv_bfloat16*>(out), M, H, eps);
  });
}

void run_message_gate_apply(const float* h, const float* m, const float* fp, const float* gp,
                            float* out, int32_t M, int32_t H) {
  sim_state().run_serial(dim3(static_cast<unsigned int>(M), cdiv_u(H, 256), 1), [=]() {
    message_gate_apply_cuda(h, m, fp, gp, out, M, H);
  });
}

void run_message_gate_fused(const float* h, const float* m, const uint16_t* dw,
                            const uint16_t* fw, const uint16_t* gw, float* out,
                            int32_t M, int32_t H, int32_t rank, float eps) {
  sim_state().run_parallel(dim3(static_cast<unsigned int>(M), 1, 1), [=]() {
    message_gate_fused_cuda(h, m,
                            reinterpret_cast<const __nv_bfloat16*>(dw),
                            reinterpret_cast<const __nv_bfloat16*>(fw),
                            reinterpret_cast<const __nv_bfloat16*>(gw),
                            out, M, H, rank, eps);
  });
}

void run_rmsnorm_f32_to_bf16(const float* x, const uint16_t* w, uint16_t* out,
                             int32_t M, int32_t H, float eps) {
  sim_state().run_parallel(dim3(static_cast<unsigned int>(M), 1, 1), [=]() {
    rmsnorm_f32_to_bf16_cuda(x, reinterpret_cast<const __nv_bfloat16*>(w),
                             reinterpret_cast<__nv_bfloat16*>(out), M, H, eps);
  });
}

void run_rmsnorm_bf16_to_bf16(const uint16_t* x, const uint16_t* w, uint16_t* out,
                              int32_t M, int32_t H, float eps) {
  sim_state().run_parallel(dim3(static_cast<unsigned int>(M), 1, 1), [=]() {
    rmsnorm_bf16_to_bf16_cuda(reinterpret_cast<const __nv_bfloat16*>(x),
                              reinterpret_cast<const __nv_bfloat16*>(w),
                              reinterpret_cast<__nv_bfloat16*>(out), M, H, eps);
  });
}

void run_bf16_to_f32(const uint16_t* x, float* out, int32_t N) {
  sim_state().run_serial(dim3(cdiv_u(N, 256), 1, 1), [=]() {
    bf16_to_f32_cuda(reinterpret_cast<const __nv_bfloat16*>(x), out, N);
  });
}

void run_residual_add_f32_to_bf16(const float* a, const float* b, uint16_t* out, int32_t N) {
  sim_state().run_serial(dim3(cdiv_u(N, 256), 1, 1), [=]() {
    residual_add_f32_to_bf16_cuda(a, b, reinterpret_cast<__nv_bfloat16*>(out), N);
  });
}

void run_static_sconv4(const uint16_t* x, const uint16_t* w, float* st, float* win,
                       uint16_t* out, const int32_t* slots, const int32_t* starts,
                       int32_t B, int32_t C, int32_t win_stride, int32_t rec) {
  sim_state().run_serial(dim3(static_cast<unsigned int>(B), cdiv_u(C, 256), 1), [=]() {
    static_sconv4_cuda(reinterpret_cast<const __nv_bfloat16*>(x),
                       reinterpret_cast<const __nv_bfloat16*>(w),
                       st, win, reinterpret_cast<__nv_bfloat16*>(out),
                       slots, starts, B, C, win_stride, rec);
  });
}

void run_dynamic_sconv4(const uint16_t* x, const uint16_t* sw, const uint16_t* dyn,
                        float* st, float* win, uint16_t* out, const int32_t* slots,
                        const int32_t* starts, int32_t B, int32_t C, int32_t hd,
                        int32_t win_stride, int32_t rec) {
  sim_state().run_serial(dim3(static_cast<unsigned int>(B), cdiv_u(C, 256), 1), [=]() {
    dynamic_sconv4_cuda(reinterpret_cast<const __nv_bfloat16*>(x),
                        reinterpret_cast<const __nv_bfloat16*>(sw),
                        reinterpret_cast<const __nv_bfloat16*>(dyn),
                        st, win, reinterpret_cast<__nv_bfloat16*>(out),
                        slots, starts, B, C, hd, win_stride, rec);
  });
}

void run_sconv4_commit(const float* win, float* st, const int32_t* slots,
                       const int32_t* acc, int32_t B, int32_t C, int32_t win_stride) {
  sim_state().run_serial(dim3(static_cast<unsigned int>(B), cdiv_u(C, 256), 1), [=]() {
    sconv4_commit_cuda(win, st, slots, acc, B, C, win_stride);
  });
}

void run_dflare_mix_norm(const uint16_t* taps, const uint16_t* fw, const uint16_t* nw,
                         uint16_t* out, int32_t M, int32_t H, int32_t row_idx, float eps) {
  sim_state().run_parallel(dim3(static_cast<unsigned int>(M), 1, 1), [=]() {
    dflare_mix_norm_cuda(reinterpret_cast<const __nv_bfloat16*>(taps),
                         reinterpret_cast<const __nv_bfloat16*>(fw),
                         reinterpret_cast<const __nv_bfloat16*>(nw),
                         reinterpret_cast<__nv_bfloat16*>(out), M, H, row_idx, eps);
  });
}

void run_fused_add_rmsnorm(const uint16_t* x, const uint16_t* res, const uint16_t* w,
                           uint16_t* res_out, uint16_t* norm_out,
                           int32_t M, int32_t H, int32_t has_res, float eps) {
  sim_state().run_parallel(dim3(static_cast<unsigned int>(M), 1, 1), [=]() {
    fused_add_rmsnorm_bf16_cuda(reinterpret_cast<const __nv_bfloat16*>(x),
                                reinterpret_cast<const __nv_bfloat16*>(res),
                                reinterpret_cast<const __nv_bfloat16*>(w),
                                reinterpret_cast<__nv_bfloat16*>(res_out),
                                reinterpret_cast<__nv_bfloat16*>(norm_out),
                                M, H, has_res, eps);
  });
}

void run_silu_mul_bf16(const uint16_t* g, const uint16_t* u, uint16_t* out, int32_t N) {
  sim_state().run_serial(dim3(cdiv_u(N, 256), 1, 1), [=]() {
    silu_mul_bf16_cuda(reinterpret_cast<const __nv_bfloat16*>(g),
                       reinterpret_cast<const __nv_bfloat16*>(u),
                       reinterpret_cast<__nv_bfloat16*>(out), N);
  });
}

void run_markov_rnn_step(const uint16_t* st_in, const uint16_t* raw, uint16_t* st_out,
                         uint16_t* lat_out, int32_t B, int32_t rank) {
  sim_state().run_serial(dim3(static_cast<unsigned int>(B), cdiv_u(rank, 256), 1), [=]() {
    dspark_markov_rnn_step_cuda(reinterpret_cast<const __nv_bfloat16*>(st_in),
                                reinterpret_cast<const __nv_bfloat16*>(raw),
                                reinterpret_cast<__nv_bfloat16*>(st_out),
                                reinterpret_cast<__nv_bfloat16*>(lat_out), B, rank);
  });
}

void run_dspark_add_bias_softcap(const uint16_t* base, const uint16_t* bias, uint16_t* out,
                                 int32_t B, int32_t V_stride, int32_t V_active, float cap) {
  sim_state().run_serial(dim3(static_cast<unsigned int>(B), cdiv_u(V_active, 256), 1), [=]() {
    dspark_add_bias_softcap_bf16_cuda(reinterpret_cast<const __nv_bfloat16*>(base),
                                      reinterpret_cast<const __nv_bfloat16*>(bias),
                                      reinterpret_cast<__nv_bfloat16*>(out),
                                      B, V_stride, V_active, cap);
  });
}

void run_topk_f32(const float* logits, uint64_t* part_keys, int32_t* part_nan,
                  float* out_logits, int32_t* out_ids, int32_t* out_argmax,
                  const int32_t* map_ptr, int32_t M, int32_t splits,
                  int32_t V_stride, int32_t V_active, float cap, int32_t mapped) {
  sim_state().run_parallel(
      dim3(static_cast<unsigned int>(splits), static_cast<unsigned int>(M), 1), [=]() {
        lm_topk_softcap_f32_split_cuda(logits, part_keys, part_nan, V_stride, V_active, cap);
      });
  sim_state().run_parallel(dim3(static_cast<unsigned int>(M), 1, 1), [=]() {
    lm_topk_softcap_f32_merge_cuda(part_keys, part_nan, out_logits, out_ids, out_argmax,
                                   map_ptr, splits, V_active, mapped);
  });
}

void run_topk_bf16(const uint16_t* logits, uint64_t* part_keys, int32_t* part_nan,
                   float* out_logits, int32_t* out_ids, int32_t* out_argmax,
                   const int32_t* map_ptr, int32_t M, int32_t splits,
                   int32_t V_stride, int32_t V_active, float cap, int32_t mapped) {
  sim_state().run_parallel(
      dim3(static_cast<unsigned int>(splits), static_cast<unsigned int>(M), 1), [=]() {
        lm_topk_softcap_bf16_split_cuda(logits, part_keys, part_nan, V_stride, V_active, cap);
      });
  sim_state().run_parallel(dim3(static_cast<unsigned int>(M), 1, 1), [=]() {
    lm_topk_softcap_bf16_merge_cuda(part_keys, part_nan, out_logits, out_ids, out_argmax,
                                    map_ptr, splits, V_active, mapped);
  });
}

void run_unpack_qrsg(const uint16_t* packed, uint16_t* q, uint16_t* r, uint16_t* s, uint16_t* g,
                     int32_t M, int32_t qd, int32_t rd, int32_t sd, int32_t gd) {
  const int32_t total = qd + rd + sd + gd;
  sim_state().run_serial(dim3(static_cast<unsigned int>(M), cdiv_u(total, 2048), 1), [=]() {
    unpack_qrsg_bf16_cuda(reinterpret_cast<const __nv_bfloat16*>(packed),
                          reinterpret_cast<__nv_bfloat16*>(q),
                          reinterpret_cast<__nv_bfloat16*>(r),
                          reinterpret_cast<__nv_bfloat16*>(s),
                          reinterpret_cast<__nv_bfloat16*>(g),
                          M, qd, rd, sd, gd);
  });
}

void run_unpack_kv(const uint16_t* packed, uint16_t* k, uint16_t* v,
                   int32_t M, int32_t kd, int32_t vd) {
  const int32_t total = kd + vd;
  sim_state().run_serial(dim3(static_cast<unsigned int>(M), cdiv_u(total, 2048), 1), [=]() {
    unpack_kv_bf16_cuda(reinterpret_cast<const __nv_bfloat16*>(packed),
                        reinterpret_cast<__nv_bfloat16*>(k),
                        reinterpret_cast<__nv_bfloat16*>(v),
                        M, kd, vd);
  });
}

void run_message_gate_apply_fg(const float* h, const float* m, const float* fg,
                               float* out, int32_t M, int32_t H) {
  sim_state().run_serial(dim3(static_cast<unsigned int>(M), cdiv_u(H, 256), 1), [=]() {
    message_gate_apply_fg_cuda(h, m, fg, out, M, H);
  });
}

void run_static_sconv4_epilogue(const uint16_t* x, const uint16_t* w, float* st, float* win,
                                const float* res_in, float* res_out, uint16_t* xb_out,
                                const int32_t* slots, const int32_t* starts,
                                int32_t B, int32_t C, int32_t win_stride,
                                int32_t rec, int32_t mode) {
  sim_state().run_serial(dim3(static_cast<unsigned int>(B), cdiv_u(C, 256), 1), [=]() {
    static_sconv4_epilogue_cuda(reinterpret_cast<const __nv_bfloat16*>(x),
                                reinterpret_cast<const __nv_bfloat16*>(w),
                                st, win, res_in, res_out,
                                reinterpret_cast<__nv_bfloat16*>(xb_out),
                                slots, starts, B, C, win_stride, rec, mode);
  });
}

} // extern "C"
"""


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    rounded = ref.bf16_round(arr).astype(np.float32)
    return np.ascontiguousarray((rounded.view(np.uint32) >> np.uint32(16)).astype(np.uint16))


def _bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    return ref.bf16_to_float32(arr)


def _ptr(arr: np.ndarray | None) -> ctypes.c_void_p:
    if arr is None:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(arr.ctypes.data)


def _sample_ptxas_for_cubin(cubin_name: str) -> str:
    lines = ["ptxas info    : 0 bytes gmem"]
    for name, cubin, _, _, _, _, _ in inkling_ops_cuda.KERNEL_CONFIGS:
        if cubin != cubin_name:
            continue
        smem = 16932 if name == "message_gate_fused_cuda" else (612 if name == "attn_residual_cuda" else 108)
        if cubin == inkling_ops_cuda.SKINNY_CUBIN_NAME:
            _, smem = inkling_ops_cuda.IK54_RESOURCE_LIMITS[name]
        if cubin == inkling_ops_cuda.TC_REG_CUBIN_NAME:
            smem = 0
        lines.extend(
            [
                f"ptxas info    : Compiling entry function '{name}' for 'sm_80'",
                f"ptxas info    : Function properties for {name}",
                "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads",
                f"ptxas info    : Used 32 registers, {smem} bytes smem, 392 bytes cmem[0]",
            ]
        )
    return "\n".join(lines) + "\n"


def _validate_rust_grid_syntax(grid: str) -> None:
    """Validate the pack grid variables and operators."""
    assert grid.startswith("(") and grid.endswith(")"), f"bad grid parens: {grid}"
    inner = grid[1:-1]
    tokens = re.findall(r"[A-Za-z_]+|\d+|[^\s]", inner)
    for tok in tokens:
        if tok in ("cdiv", "M", "B", "N", "(", ")", ",", "*"):
            continue
        assert tok.isdigit() and int(tok) > 0, f"invalid grid token {tok!r} in {grid}"


def _cuda_entries(path: Path) -> set[str]:
    data = path.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", data, 18)[0] != 190:
        raise AssertionError(f"{path.name} is not little-endian ELF64 EM_CUDA")
    section_offset = struct.unpack_from("<Q", data, 40)[0]
    section_size, section_count = struct.unpack_from("<HH", data, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, section_offset + i * section_size)
                for i in range(section_count)]
    entries = set()
    for _, kind, _, _, offset, size, link, _, _, entry_size in sections:
        if kind != 2:  # SHT_SYMTAB
            continue
        strtab_start, strtab_size = sections[link][4:6]
        strings = data[strtab_start:strtab_start + strtab_size]
        for pos in range(offset, offset + size, entry_size):
            name, info, other, index, start, length = struct.unpack_from("<IBBHQQ", data, pos)
            if other & 0x10:  # STO_CUDA_ENTRY
                _, _, flags, _, code_offset, code_size, *_ = sections[index]
                if ((info & 0xf) != 2 or (flags & 0x4) == 0 or length == 0 or
                        start + length > code_size or code_offset + code_size > len(data)):
                    raise AssertionError(f"{path.name} has an invalid CUDA entry symbol")
                entries.add(strings[name:strings.index(b"\0", name)].decode())
    return entries


class InklingOpsCudaBuildAndManifestTest(unittest.TestCase):
    def test_build_manifest_schema_sha256_and_grid_grammar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for cubin in inkling_ops_cuda.CUBIN_SOURCES:
                (tmp_path / f"{cubin}.ptxas").write_text(_sample_ptxas_for_cubin(cubin), encoding="utf-8")

            fake_nvcc = tmp_path / "fake_nvcc.sh"
            fake_nvcc.write_text(
                "#!/bin/sh\n"
                "out=''\n"
                "src=''\n"
                "while [ $# -gt 0 ]; do\n"
                "  if [ \"$1\" = '-o' ]; then out=\"$2\"; shift 2; continue; fi\n"
                "  src=\"$1\"; shift\n"
                "done\n"
                "name=${src##*/}\n"
                "cubin=${name%.cu}.cubin\n"
                "printf 'FAKE_SM80_CUBIN_%s' \"$name\" > \"$out\"\n"
                f"cat '{tmp_path}'/\"$cubin.ptxas\" >&2\n",
                encoding="utf-8",
            )
            fake_nvcc.chmod(fake_nvcc.stat().st_mode | stat.S_IEXEC)

            out_dir = tmp_path / "inkling_ops_cuda"
            manifest = inkling_ops_cuda.build_inkling_ops_cuda(out_dir, nvcc=str(fake_nvcc))

            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                manifest["target"],
                {"backend": "cuda", "architecture": 80, "warp_size": 32},
            )
            digests = {cubin: hashlib.sha256((out_dir / cubin).read_bytes()).hexdigest()
                       for cubin in inkling_ops_cuda.CUBIN_SOURCES}
            self.assertEqual(len(set(digests.values())), 6)
            self.assertEqual(len(manifest["kernels"]), 79)
            seen_names = set()
            warps_by_kernel = {
                "static_sconv4_moe_epilogue_cuda": 2, "static_sconv4_epilogue_64_cuda": 2,
                "static_kv_sconv4_cuda": 2, "sconv4_advance_state_dual_cuda": 2,
                "router_gemm_bf16_cuda": 4, "static_sconv4_moe_epilogue_w16_cuda": 1,
                "moe_reduce_top8_vec8_bf16_cuda": 4,
                "static_sconv4_moe_epilogue_vec8_cuda": 1, "static_sconv4_moe_epilogue_tiled_cuda": 1,
                "sconv4_advance_state_moe_cuda": 1,
                "static_sconv4_epilogue_vec8_cuda": 1, "static_kv_sconv4_strided_vec8_cuda": 1,
                "sconv4_advance_state_dual_strided_cuda": 2,
                **dict.fromkeys(inkling_ops_cuda.IK55_LEGACY, 18),
            }
            warps_by_kernel.update(dict.fromkeys(inkling_ops_cuda.SKINNY_LAYOUTS, 4))
            warps_by_kernel.update(dict.fromkeys(inkling_ops_cuda.TC_REG_LAYOUTS, 1))
            for kernel in manifest["kernels"]:
                name = kernel["name"]
                self.assertNotIn(name, seen_names)
                seen_names.add(name)
                self.assertEqual(kernel["entry_symbol"], name)
                self.assertEqual(kernel["hidden_arguments"], [])
                self.assertEqual(kernel["num_warps"], warps_by_kernel.get(name, 8))
                if name in inkling_ops_cuda.FIR_IK43_LEGACY:
                    self.assertEqual(kernel["ptxas"], manifest["ptxas"][name])
                self.assertEqual(kernel["shared_memory_bytes"], 0)
                self.assertEqual(kernel["sha256"], digests[kernel["cubin"]])
                _validate_rust_grid_syntax(kernel["grid"])
                self.assertEqual(kernel["ptxas"]["stack_frame_bytes"], 0)
                self.assertEqual(kernel["ptxas"]["spill_stores_bytes"], 0)
                self.assertEqual(kernel["ptxas"]["spill_loads_bytes"], 0)
                self.assertLessEqual(kernel["ptxas"]["smem_bytes"], 48 * 1024)
                for k, v in kernel["constexprs"].items():
                    self.assertIsInstance(k, str)
                    self.assertIsInstance(v, int)
                    self.assertGreaterEqual(v, 0)

            saved = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, manifest)

            # Verify every manifest kernel symbol exists as `extern "C" __global__ void ... <name>(` in its .cu file.
            sources = {cubin: path.read_text(encoding="utf-8")
                       for cubin, path in inkling_ops_cuda.CUBIN_SOURCES.items()}
            for name, cubin, args, *_ in inkling_ops_cuda.KERNEL_CONFIGS:
                src = sources[cubin]
                m = re.search(rf'extern\s+"C"\s+__global__\s+void\b[^{{]*\b{re.escape(name)}\s*\(([^)]*)\)', src)
                self.assertIsNotNone(m, f"missing kernel definition for {name} in {cubin}")
                param_list = [p.strip() for p in m.group(1).split(",") if p.strip()]
                self.assertEqual(
                    len(param_list),
                    len(args),
                    f"argument count mismatch for {name}: cu={len(param_list)} vs manifest={len(args)}",
                )

    def test_real_sm80_resources(self) -> None:
        nvcc = os.environ.get("NVCC") or shutil.which("nvcc")
        if not nvcc:
            self.skipTest("nvcc unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            manifest = inkling_ops_cuda.build_inkling_ops_cuda(Path(tmp), nvcc=nvcc)
            self.assertEqual(len(list(Path(tmp).glob("*.cubin"))), 6)
            for cubin in inkling_ops_cuda.CUBIN_SOURCES:
                expected = {k["entry_symbol"] for k in manifest["kernels"] if k["cubin"] == cubin}
                self.assertEqual(_cuda_entries(Path(tmp) / cubin), expected, cubin)
            if shutil.which("size"):
                sections = subprocess.check_output(
                    ["size", "-A", Path(tmp) / inkling_ops_cuda.OPS_CUBIN_NAME], text=True)
                sizes = {name: int(size) for name, size in
                         re.findall(r"^\.text\.(\w+)\s+(\d+)\s", sections, re.MULTILINE)}
                for group, _ in test_inkling_ops_cuda.IK21_CHECKS:
                    for name in group["kernels"]:
                        self.assertLess(sizes[name], 32 * 1024, name)
        self.assertEqual(len(manifest["kernels"]), 79)
        self.assertEqual(set(manifest["ptxas"]), {k["name"] for k in manifest["kernels"]})
        for kernel in manifest["kernels"]:
            stats = kernel["ptxas"]
            self.assertGreater(stats["registers"], 0, kernel["name"])
            self.assertEqual((stats["stack_frame_bytes"], stats["spill_stores_bytes"],
                              stats["spill_loads_bytes"]), (0, 0, 0), kernel["name"])
        self.assertLessEqual(manifest["ptxas"]["message_gate_up_apply_tc_cuda"]["smem_bytes"],
                             16 * 1024)
        self.assertLessEqual(manifest["ptxas"]["dspark_markov_head_argmax_split_cuda"]["registers"], 64)
        self.assertEqual(manifest["ptxas"]["router_gemm_bf16_cuda"]["smem_bytes"], 256)
        for name in ("static_sconv4_moe_epilogue_w16_cuda", "moe_reduce_top8_vec8_bf16_cuda"):
            self.assertEqual(manifest["ptxas"][name]["smem_bytes"], 0)
        for name in test_inkling_ops_cuda.ATTENTION_IK34["kernels"]:
            stats = manifest["ptxas"][name]
            self.assertLessEqual(stats["registers"], 80, name)
            self.assertLessEqual(stats["smem_bytes"], 47616, name)
        for name, (max_regs, max_smem) in inkling_ops_cuda.RESOURCE_LIMITS.items():
            self.assertLessEqual(manifest["ptxas"][name]["registers"], max_regs, name)
            self.assertLessEqual(manifest["ptxas"][name]["smem_bytes"], max_smem, name)

    def test_lc2_legacy_cubins_match_baseline(self) -> None:
        nvcc = os.environ.get("NVCC") or shutil.which("nvcc")
        if not nvcc or not shutil.which("git"):
            self.skipTest("nvcc and git are required")
        base = "40b584aa72fe2b889aa5c2185ce4f5b107575883"
        if subprocess.run(["git", "cat-file", "-e", f"{base}^{{commit}}"], cwd=ROOT,
                          capture_output=True).returncode:
            self.skipTest(f"baseline {base} is unavailable")
        legacy = ("inkling_ops.cubin", "lm_topk_softcap.cubin", "bf16_gemm_skinny.cubin",
                  "attn_residual_smallm.cubin", "bf16_gemm_tc_reg.cubin")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            baseline, sources = {}, {}
            for cubin in legacy:
                source = inkling_ops_cuda.CUBIN_SOURCES[cubin]
                snapshot = folder / source.name
                snapshot.write_bytes(subprocess.check_output(
                    ["git", "show", f"{base}:{source.relative_to(ROOT)}"], cwd=ROOT,
                ))
                binary = folder / cubin
                inkling_ops_cuda.compile_cubin(nvcc, snapshot, binary)
                baseline[cubin] = hashlib.sha256(binary.read_bytes()).hexdigest()
                # NVCC can embed source paths, so build both versions at the same path.
                shutil.copyfile(source, snapshot)
                sources[cubin] = snapshot
            with patch.dict(inkling_ops_cuda.CUBIN_SOURCES, sources):
                manifest = inkling_ops_cuda.build_inkling_ops_cuda(folder / "pack", nvcc=nvcc)
            self.assertEqual({k["cubin"]: k["sha256"] for k in manifest["kernels"]
                              if k["cubin"] in legacy}, baseline)

    def test_ik61_sm80_instructions(self) -> None:
        nvcc = os.environ.get("NVCC") or shutil.which("nvcc")
        cuobjdump = shutil.which("cuobjdump")
        if not nvcc or not cuobjdump or not shutil.which("nvdisasm"):
            self.skipTest("nvcc, cuobjdump and nvdisasm are required")
        name = inkling_ops_cuda.TC_REG_CUBIN_NAME
        with tempfile.TemporaryDirectory() as tmp:
            cubin = Path(tmp) / name
            inkling_ops_cuda.compile_cubin(nvcc, inkling_ops_cuda.CUBIN_SOURCES[name], cubin)
            sass = subprocess.check_output([cuobjdump, "--dump-sass", cubin], text=True)
        parts = re.split(r"Function\s*:\s*(\w+)", sass)
        functions = dict(zip(parts[1::2], parts[2::2]))
        self.assertEqual(set(functions), set(inkling_ops_cuda.TC_REG_LAYOUTS))
        for kernel, body in functions.items():
            with self.subTest(kernel=kernel):
                self.assertIn("HMMA.16816.F32.BF16", body)
                self.assertRegex(body, r"\bLDG\.E\.128\b")
                self.assertIn("SHFL.BFLY", body)
                self.assertNotRegex(body, r"\b(?:BAR|BAR\.[A-Z.]+)\s")

    def test_ik34_sm80_fir_contraction(self) -> None:
        nvcc = os.environ.get("NVCC") or shutil.which("nvcc")
        if not nvcc:
            self.skipTest("nvcc unavailable")
        cuda_path = os.pathsep.join([str(Path(nvcc).parent), os.environ.get("PATH", "")])
        cuobjdump = shutil.which("cuobjdump", path=cuda_path)
        if not cuobjdump or not (shutil.which("nvdisasm", path=cuda_path) or os.environ.get("NVDISASM_PATH")):
            self.skipTest("cuobjdump and nvdisasm are required")
        if "release 12.9," not in subprocess.check_output([nvcc, "--version"], text=True):
            self.skipTest("instruction shape is checked against the CUDA 12.9 SM80 baseline")
        with tempfile.TemporaryDirectory() as tmp:
            source = inkling_ops_cuda.OPS_SOURCE_FILE
            cubin, ptx = Path(tmp) / "ops.cubin", Path(tmp) / "ops.ptx"
            inkling_ops_cuda.compile_cubin(nvcc, source, cubin)
            subprocess.run([nvcc, "-std=c++17", "--expt-relaxed-constexpr", "-O3", "-arch=sm_80",
                            "-ptx", str(source), "-o", str(ptx)], check=True)
            sass = subprocess.check_output([cuobjdump, "--dump-sass", cubin], text=True,
                                           env={**os.environ, "PATH": cuda_path})
            ptx_text = ptx.read_text()

        def weight_registers(body: str, load: str, reg: str, addr: str,
                             offsets: tuple[str, ...], widen: str) -> list[str]:
            # A single channel's four adjacent BF16 loads identify the taps by weight offset.
            loads = "\n".join(
                rf"{load} ({reg}), \[{address}{offset}\]"
                for address, offset in zip((rf"(?P<base>{addr})", r"(?P=base)", r"(?P=base)", r"(?P=base)"),
                                           ("", *offsets))
            )
            row = re.search(loads, body)
            self.assertIsNotNone(row, "missing four adjacent FIR weights")
            regs = []
            for raw in row.group(1, 3, 4, 5):
                widened = re.search(widen.format(raw=raw), body[row.end():])
                self.assertIsNotNone(widened, f"missing BF16 widening for {raw}")
                regs.append(widened[1])
            return regs

        def check_chains(body: str, weights: list[str], ops: tuple[str, ...],
                         scales: list[str]) -> None:
            mul, fma, add, bf16 = ops
            instructions = [(op, args.replace(".reuse", "").split(", "))
                            for op, args in re.findall(r"^([\w.]+) (.+)$", body, re.MULTILINE)
                            if op in ops]
            scale_sites = [i for i, (op, args) in enumerate(instructions)
                           if op == mul and any(s in args[1:] for s in scales)]
            self.assertGreaterEqual(len(scale_sites), 2, "expected both tokens of a pair")
            for i in scale_sites:
                chain = instructions[i - 5:i + 2]
                self.assertEqual([op for op, _ in chain], [mul, fma, fma, fma, add, mul, bf16])
                first, tap0, tap2, tap3, summed, scaled, rounded = [args for _, args in chain]
                for prod, weight in zip((first, tap0, tap2, tap3), (1, 0, 2, 3)):
                    self.assertIn(weights[weight], prod[1:3])
                xt, = set(tap3[1:3]) - {weights[3]}
                self.assertEqual([tap0[3], tap2[3], tap3[3]], [first[0], tap0[0], tap2[0]])
                self.assertCountEqual(summed[1:], [tap3[0], xt])
                self.assertIn(summed[0], scaled[1:])
                self.assertEqual(rounded[-1], scaled[0])

        for name in test_inkling_ops_cuda.FIR_IK34["kernels"][:2]:
            with self.subTest(kernel=name, assembly="PTX"):
                body = ptx_text.split(f".visible .entry {name}(", 1)[1].split(".visible .entry ", 1)[0]
                body = "\n".join(re.findall(r"^\s*(?:\{\s*)?([\w.]+[ \t]+[^;\n]+);", body, re.MULTILINE))
                body = "\n".join(" ".join(line.split()) for line in body.splitlines())
                weights = weight_registers(body, r"ld\.global\.u16", r"%rs\d+", r"%rd\d+",
                                           (r"\+2", r"\+4", r"\+6"), r"mov\.b32 (%f\d+), {{0,{raw}}}")
                scales = re.findall(r"mov\.f32 (%f\d+), 0f40A00000\nrsqrt\.approx\.f32 (%f\d+), \1", body)
                check_chains(body, weights, ("mul.rn.f32", "fma.rn.f32", "add.rn.f32", "cvt.rn.bf16.f32"),
                             [scale for _, scale in scales])
            with self.subTest(kernel=name, assembly="SASS"):
                body = sass.split(f"Function : {name}\n", 1)[1].split("Function : ", 1)[0]
                body = "\n".join(re.findall(r"/\*[\da-f]+\*/\s+(?:@!?P\d+\s+)?([^;\n]+?)\s*;", body))
                weights = weight_registers(body, r"LDG\.E\.U16", r"R\d+", r"R\d+\.64",
                                           (r"\+0x2", r"\+0x4", r"\+0x6"), r"PRMT (R\d+), RZ, 0x5410, {raw}\b")
                self.assertNotIn("MUFU.RSQ", body)
                check_chains(body, weights, ("FMUL", "FFMA", "FADD", "F2FP.BF16.PACK_AB"),
                             ["0.44721359014511108398"])

    def test_ik7_launch_contracts(self) -> None:
        expected_grids = {
            "attn_residual_fast_cuda": "(M, 1, 1)",
            "attn_residual_rmsnorm_bf16_cuda": "(M, 1, 1)",
            "static_sconv4_par_cuda": "(M, cdiv(N, 256), 1)",
            "static_sconv4_epilogue_par_cuda": "(M, cdiv(N, 256), 1)",
            "dynamic_sconv4_par_cuda": "(M, cdiv(N, 256), 1)",
            "sconv4_advance_state_cuda": "(B, cdiv(N, 256), 1)",
            "sconv4_commit_batched_cuda": "(B, cdiv(N, 256), M)",
            "dspark_pack_rnn_in_cuda": "(B, cdiv(N, 256), 1)",
            "dspark_markov_rnn_step_aug_cuda": "(B, cdiv(N, 256), 1)",
        }
        planned = [name for group, _ in test_inkling_ops_cuda.IK7_CHECKS for name in group["kernels"]]
        self.assertCountEqual(planned, expected_grids)
        configs = {cfg[0]: cfg for cfg in inkling_ops_cuda.KERNEL_CONFIGS}
        self.assertEqual(configs["attn_residual_cuda"][2], configs["attn_residual_fast_cuda"][2])
        self.assertEqual(configs["sconv4_commit_batched_cuda"][2][0], ("pool_ptrs_bytes", "*u8"))
        source = inkling_ops_cuda.OPS_SOURCE_FILE.read_text()
        cuda_types = {"*fp32": "float*", "*bf16": "__nv_bfloat16*", "*i32": "int32_t*",
                      "*u8": "uint8_t*", "fp32": "float", "i32": "int32_t"}
        for name, grid in expected_grids.items():
            with self.subTest(kernel=name):
                _, _, args, warps, dynamic_smem, actual_grid, _ = configs[name]
                self.assertEqual((warps, dynamic_smem, actual_grid), (8, 0, grid))
                signature = source.split(f" {name}(", 1)[1].split(")", 1)[0]
                params = [p.replace("__restrict__", "").replace("const ", "").split()
                          for p in signature.split(",")]
                self.assertEqual(params, [[cuda_types[t], arg] for arg, t in args])

    def test_ik26_launch_contracts(self) -> None:
        expected = {
            "dspark_markov_head_argmax_split_cuda": (
                inkling_ops_cuda.TOPK_SOURCE_FILE, "(64, cdiv(M, 4), 1)",
                "const uint16_t* base_ptr, const uint16_t* latent_aug_ptr, "
                "const uint16_t* fold_weight_aug_ptr, uint64_t* part_keys_ptr, "
                "int32_t* part_nan_ptr, int32_t B, int32_t V_stride, int32_t V_active, "
                "int32_t rank_aug, float cap"),
            "dspark_gather_taps_cuda": (
                inkling_ops_cuda.OPS_SOURCE_FILE, "(M, cdiv(N, 2048), 1)",
                "const __nv_bfloat16* src_ptr, __nv_bfloat16* dst_ptr, "
                "const int32_t* src_rows_ptr, const int32_t* dst_rows_ptr, int32_t num_rows, "
                "int32_t row_elems, int32_t src_limit, int32_t dst_limit, int32_t use_dst_rows"),
        }
        planned = [name for group, _ in test_inkling_ops_cuda.IK26_CHECKS for name in group["kernels"]]
        self.assertCountEqual(planned, expected)
        configs = {cfg[0]: cfg for cfg in inkling_ops_cuda.KERNEL_CONFIGS}
        cuda_types = {"*bf16": {"uint16_t*", "__nv_bfloat16*"}, "*u64": {"uint64_t*"},
                      "*i32": {"int32_t*"}, "i32": {"int32_t"}, "fp32": {"float"}}
        for name, (source, grid, signature) in expected.items():
            with self.subTest(kernel=name):
                _, _, args, warps, dynamic_smem, actual_grid, _ = configs[name]
                self.assertEqual((warps, dynamic_smem, actual_grid), (8, 0, grid))
                actual = source.read_text().split(f" {name}(", 1)[1].split(")", 1)[0]
                self.assertEqual(" ".join(actual.replace("__restrict__", "").split()), signature)
                params = [p.replace("const ", "").split() for p in signature.split(", ")]
                self.assertEqual([arg for _, arg in params], [arg for arg, _ in args])
                for (kind, _), (_, manifest_type) in zip(params, args):
                    self.assertIn(kind, cuda_types[manifest_type])

    def test_ik30_launch_contracts(self) -> None:
        from tools.inkling_moe_cuda import INKLING_MOE_CONFIGS

        router = "router_gemm_bf16_cuda"
        fused = "static_sconv4_moe_epilogue_w16_cuda"
        reduce = "moe_reduce_top8_vec8_bf16_cuda"
        planned = [name for group, _ in test_inkling_ops_cuda.IK30_CHECKS for name in group["kernels"]]
        self.assertCountEqual(planned, (router, fused, reduce))
        configs = {cfg[0]: cfg for cfg in inkling_ops_cuda.KERNEL_CONFIGS}
        legacy_reduce_args = next(cfg[1] for cfg in INKLING_MOE_CONFIGS if cfg[0] == "moe_reduce_top8_bf16_cuda")
        expected = {
            router: (4, "(N, 1, 1)", [("x_ptr", "*bf16"), ("w_ptr", "*bf16"), ("out_ptr", "*bf16"),
                                       ("M", "i32"), ("N", "i32"), ("K", "i32")]),
            fused: (1, "(B, cdiv(N, 16), 1)",
                    [("moe_partial_ptr", "*bf16"), ("topk_weights_ptr", "*fp32")]
                    + configs["static_sconv4_epilogue_cuda"][2][1:-1]
                    + [("apply_weights", "i32"), ("epilogue_mode", "i32")]),
            reduce: (4, "(M, cdiv(N, 1024), 1)", legacy_reduce_args),
        }
        for name, (warps, grid, args) in expected.items():
            with self.subTest(kernel=name):
                self.assertEqual(configs[name][1:6], (inkling_ops_cuda.OPS_CUBIN_NAME, args, warps, 0, grid))

    def test_ik38_launch_contracts(self) -> None:
        configs = {name: config for name, *config in inkling_ops_cuda.KERNEL_CONFIGS}
        for name, legacy in inkling_ops_cuda.NORM_VEC4_LEGACY.items():
            with self.subTest(name=name):
                self.assertEqual(configs[name], configs[legacy])

    def test_ik34_launch_contracts(self) -> None:
        configs = {cfg[0]: cfg for cfg in inkling_ops_cuda.KERNEL_CONFIGS}
        vec, tiled, advance = test_inkling_ops_cuda.FIR_IK34["kernels"]
        seq_grid, tile_grid = "(B, cdiv(N, 16), 1)", "(M, cdiv(N, 16), 1)"
        fir_args = configs["static_sconv4_moe_epilogue_w16_cuda"][2]
        advance_args = fir_args[:2] + fir_args[3:4] + fir_args[8:12] + fir_args[14:15]
        for name, grid, args in ((vec, seq_grid, fir_args), (tiled, tile_grid, fir_args),
                                 (advance, seq_grid, advance_args)):
            self.assertEqual(configs[name][1:6], (inkling_ops_cuda.OPS_CUBIN_NAME, args, 1, 0, grid))
        self.assertEqual(configs[tiled][-1]["TILE_T"], 32)
        for name in test_inkling_ops_cuda.ATTENTION_IK34["kernels"]:
            self.assertEqual(configs[name][1:6], configs[name.replace("_v3_cuda", "_cuda")][1:6])
            self.assertEqual(configs[name][-1]["MAX_STATES"], 8)

    def test_ik47_launch_contracts(self) -> None:
        configs = {cfg[0]: cfg for cfg in inkling_ops_cuda.KERNEL_CONFIGS}
        checks = [name for group, _ in test_inkling_ops_cuda.IK47_CHECKS for name in group["kernels"]]
        self.assertCountEqual(checks, inkling_ops_cuda.IK47_RESOURCE_LIMITS)
        for name, legacy in zip(test_inkling_ops_cuda.ATTENTION_IK47["kernels"],
                                ("attn_residual_fast_cuda", "attn_residual_rmsnorm_bf16_cuda")):
            self.assertEqual(configs[name][1:6], configs[legacy][1:6])
        fused, advance = test_inkling_ops_cuda.FIR_IK47["kernels"]
        fir_args = configs["static_sconv4_moe_epilogue_w16_cuda"][2]
        self.assertEqual(configs[fused][1:6], (inkling_ops_cuda.OPS_CUBIN_NAME,
                         fir_args[:4] + fir_args[5:12] + fir_args[14:], 8, 0, "(cdiv(M, 8), cdiv(N, 64), 1)"))
        self.assertEqual(configs[fused][-1]["TILE_T"], 8)
        self.assertEqual(configs[advance][1:6], (inkling_ops_cuda.OPS_CUBIN_NAME,
                         configs["sconv4_advance_state_moe_cuda"][2], 8, 0, "(B, cdiv(N, 64), 1)"))

    def test_ik54_launch_contracts(self) -> None:
        configs = {cfg[0]: cfg[1:] for cfg in inkling_ops_cuda.KERNEL_CONFIGS}
        shapes = [
            ("bf16_gemm_skinny_bf16_cuda", "*bf16", "(cdiv(N, 4), 1, 1)", False),
            ("bf16_gemm_skinny_f32_cuda", "*fp32", "(cdiv(N, 4), 1, 1)", False),
            ("bf16_gemm_skinny_batched_smalln_bf16_cuda", "*bf16", "(N, B, 1)", True),
            ("bf16_gemm_skinny_batched_k64_f32_cuda", "*fp32", "(cdiv(N, 16), B, 1)", True),
        ]
        self.assertCountEqual(inkling_ops_cuda.IK54_RESOURCE_LIMITS, (name for name, *_ in shapes))
        for name, out, grid, batched in shapes:
            with self.subTest(kernel=name):
                args = [("x_ptr", "*bf16"), ("w_ptr", "*bf16"), ("out_ptr", out),
                        ("M", "i32"), ("N", "i32"), ("K", "i32")]
                if batched:
                    args += [("batch_count", "i32"), ("x_stride", "i64"),
                             ("w_stride", "i64"), ("out_stride", "i64")]
                self.assertEqual(configs[name], ("bf16_gemm_skinny.cubin", args, 4, 0, grid, {}))

                registers, smem = inkling_ops_cuda.IK54_RESOURCE_LIMITS[name]
                for stats in ({"registers": registers + 1, "smem_bytes": smem},
                              {"registers": registers, "smem_bytes": smem + 1}):
                    with self.assertRaisesRegex(RuntimeError, name):
                        inkling_ops_cuda.verify_ptxas_stats({name: stats})

    def test_builder_execute_flag(self) -> None:
        build_dir = Path("build")
        manifest = {"kernels": []}
        with (patch.object(inkling_ops_cuda, "build_inkling_ops_cuda", return_value=manifest),
              patch.object(inkling_ops_cuda, "run_skinny_gpu_parity") as execute_ik54,
              patch.object(inkling_ops_cuda, "execute_ik55") as execute_ik55,
              patch.object(inkling_ops_cuda, "execute_loop_cd") as execute_lc2,
              patch("builtins.print")):
            inkling_ops_cuda.main(["--out", str(build_dir)])
            execute_ik54.assert_not_called()
            execute_ik55.assert_not_called()
            execute_lc2.assert_not_called()
            inkling_ops_cuda.main(["--build-dir", str(build_dir), "--execute", "--device", "2"])
            execute_ik54.assert_called_once_with(build_dir, 2)
            execute_ik55.assert_called_once_with(build_dir, 2)
            execute_lc2.assert_called_once_with(build_dir, 2, nvcc=None)

    def test_ik61_launch_contracts(self) -> None:
        configs = {cfg[0]: cfg[1:] for cfg in inkling_ops_cuda.KERNEL_CONFIGS}
        for suffix, out in (("bf16", "*bf16"), ("f32", "*fp32")):
            name = f"bf16_gemm_tc_reg_{suffix}_cuda"
            args = [("x_ptr", "*bf16"), ("w_ptr", "*bf16"), ("out_ptr", out),
                    ("M", "i32"), ("N", "i32"), ("K", "i32")]
            self.assertEqual(configs[name], ("bf16_gemm_tc_reg.cubin", args, 1, 0, "(cdiv(N, 8), 1, 1)", {}))
            self.assertEqual(inkling_ops_cuda.IK61_RESOURCE_LIMITS[name], (64, 0))

    def test_ik55_launch_contracts(self) -> None:
        configs = {cfg[0]: cfg for cfg in inkling_ops_cuda.KERNEL_CONFIGS}
        for name, legacy in inkling_ops_cuda.IK55_LEGACY.items():
            _, cubin, args, warps, shared, grid, limits = configs[name]
            self.assertEqual((cubin, args, warps, shared, grid),
                             ("attn_residual_smallm.cubin", configs[legacy][2], 18, 0, "(M, 1, 1)"))
            self.assertEqual(limits, {"H": 2304, "FAST_STATES": 5, "FAST_QUERIES": 3,
                                      "MAX_STATES": 16, "MAX_QUERIES": 4})

    def test_loop_cd_launch_contracts(self) -> None:
        configs = {cfg[0]: cfg[1:] for cfg in inkling_ops_cuda.KERNEL_CONFIGS}
        shape = [("M", "i32"), ("V_stride", "i32"), ("V_active", "i32")]
        stats = [("z3_ptr", "*fp32"), ("row_active_mask_ptr", "*u8"), ("part_stats_ptr", "*fp32"),
                 ("splits", "i32"), *shape, ("cap", "fp32")]
        apply = [("z3_ptr", "*fp32"), ("z1_ptr", "*fp32"), ("control_mask_bits_ptr", "*u32"),
                 ("row_active_mask_ptr", "*u8"), ("part_stats_ptr", "*fp32"), ("omega_max", "fp32"),
                 ("adaptive", "i32"), ("cap", "fp32"), ("splits", "i32"), *shape]
        for name, args in (("loop_cd_logits_stats_split_f32_cuda", stats),
                           ("loop_cd_logits_apply_f32_cuda", apply)):
            self.assertEqual(configs[name], ("loop_cd.cubin", args, 8, 0, "(64, M, 1)",
                                            {"MAX_SPLITS": 64, "VOCAB": 201024, "UNPADDED_VOCAB": 200058}))
            self.assertEqual(inkling_ops_cuda.RESOURCE_LIMITS[name], (48, 512))

    def test_ptxas_verifier_rejects_spills_smem_and_missing(self) -> None:
        combined = "".join(_sample_ptxas_for_cubin(c) for c in inkling_ops_cuda.CUBIN_SOURCES)
        parsed = inkling_ops_cuda.parse_ptxas_v(combined)
        inkling_ops_cuda.verify_ptxas_stats(parsed, require_all_kernels=True)

        spilled = combined.replace(
            "0 bytes spill stores, 0 bytes spill loads",
            "8 bytes spill stores, 8 bytes spill loads",
            1,
        )
        with self.assertRaisesRegex(RuntimeError, "non-zero register spills"):
            inkling_ops_cuda.verify_ptxas_stats(inkling_ops_cuda.parse_ptxas_v(spilled))

        oversized = combined.replace("16932 bytes smem", "65536 bytes smem", 1)
        with self.assertRaisesRegex(RuntimeError, "static shared memory"):
            inkling_ops_cuda.verify_ptxas_stats(inkling_ops_cuda.parse_ptxas_v(oversized))

        name = "dual_rmsnorm_concat_vec4_cuda"
        with self.assertRaisesRegex(RuntimeError, "register count exceeds 48"):
            inkling_ops_cuda.verify_ptxas_stats({name: {**parsed[name], "registers": 49}})

        for name in inkling_ops_cuda.IK55_LEGACY:
            for excess in (dict(registers=114), dict(smem_bytes=2049)):
                with self.subTest(kernel=name, excess=excess):
                    with self.assertRaisesRegex(RuntimeError, "exceeds 113 registers or 2048 B"):
                        inkling_ops_cuda.verify_ptxas_stats({name: {**parsed[name], **excess}})

        subset = dict(parsed)
        subset.pop("attn_residual_cuda")
        with self.assertRaisesRegex(RuntimeError, "missing ptxas -v stats"):
            inkling_ops_cuda.verify_ptxas_stats(subset, require_all_kernels=True)

    def test_test_inkling_ops_cuda_default_dry_run_writes_no_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "test_inkling_ops_cuda.py")],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["mode"], "dry-run")
            self.assertEqual(len(payload["kernels"]), 79)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_driver_load_pack_verifies_sha256_on_every_kernel_entry(self) -> None:
        class FakeLib:
            def __init__(self) -> None:
                self.load_calls = 0

            def cuModuleLoadData(self, _mod_ptr, _buf):
                self.load_calls += 1
                return 0

            def cuModuleGetFunction(self, _fn_ptr, _mod, _sym):
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp)
            digests = {}
            for cubin in inkling_ops_cuda.CUBIN_SOURCES:
                raw = cubin.encode()
                (pack_dir / cubin).write_bytes(raw)
                digests[cubin] = hashlib.sha256(raw).hexdigest()
            manifest = inkling_ops_cuda.manifest_for_digests(digests)
            # First kernel entry mismatch must fail BEFORE cuModuleLoadData is called.
            bad_first = json.loads(json.dumps(manifest))
            bad_first["kernels"][0]["sha256"] = "0" * 64
            (pack_dir / "manifest.json").write_text(json.dumps(bad_first), encoding="utf-8")
            driver = test_inkling_ops_cuda.Driver.__new__(test_inkling_ops_cuda.Driver)
            driver.lib = FakeLib()
            driver._modules = []
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                driver.load_pack(pack_dir)
            self.assertEqual(driver.lib.load_calls, 0)

            # Later kernel entry in same cubin must also be checked.
            manifest["kernels"][3]["sha256"] = "0" * 64
            (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            driver = test_inkling_ops_cuda.Driver.__new__(test_inkling_ops_cuda.Driver)
            driver.lib = FakeLib()
            driver._modules = []
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                driver.load_pack(pack_dir)

    def test_driver_enforces_kernel_launch_contract(self) -> None:
        name = "static_kv_sconv4_cuda"
        raw = b"test cubin"
        digest = hashlib.sha256(raw).hexdigest()
        manifest = inkling_ops_cuda.manifest_for_digests(
            {cubin: digest for _, cubin, *_ in inkling_ops_cuda.KERNEL_CONFIGS})
        entries = manifest["kernels"]
        self.assertEqual(len(entries), 79)
        last = entries[-1]
        lib = Mock()
        lib.cuModuleLoadData.return_value = 0
        lib.cuModuleGetFunction.return_value = 0
        lib.cuLaunchKernel.return_value = 0
        with tempfile.TemporaryDirectory() as tmp, patch.object(ctypes, "CDLL", return_value=lib):
            pack = Path(tmp)
            for cubin in {entry["cubin"] for entry in entries}:
                (pack / cubin).write_bytes(raw)
            path = pack / "manifest.json"
            driver = test_inkling_ops_cuda.Driver()
            for change, error in (
                ({"entry_symbol": name}, "entry_symbol"),
                ({"arguments": last["arguments"][::-1]}, "arguments"),
                ({"num_warps": last["num_warps"] + 1}, "num_warps"),
                ({"shared_memory_bytes": last["shared_memory_bytes"] + 1}, "shared_memory_bytes"),
                ({"sha256": "0" * 64}, "SHA-256 mismatch"),
                (entries[0], "duplicate kernel"),
                ({"name": "unknown_cuda"}, "unknown kernel"),
            ):
                with self.subTest(error=error), patch.dict(last, change):
                    path.write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(RuntimeError, error):
                        driver.load_pack(pack)
                    lib.cuModuleLoadData.assert_not_called()
                    lib.cuModuleGetFunction.assert_not_called()
                    lib.cuLaunchKernel.assert_not_called()

            with self.subTest(error="missing final kernel"):
                missing_name = last["name"]
                path.write_text(json.dumps({**manifest, "kernels": entries[:-1]}))
                with self.assertRaisesRegex(RuntimeError, f"missing kernels in manifest: {missing_name}"):
                    driver.load_pack(pack)
                lib.cuModuleLoadData.assert_not_called()
                lib.cuModuleGetFunction.assert_not_called()
                lib.cuLaunchKernel.assert_not_called()

            path.write_text(json.dumps(manifest))
            fn = driver.load_pack(pack)[name]
            self.assertEqual(lib.cuModuleLoadData.call_count, len(inkling_ops_cuda.CUBIN_SOURCES))
            self.assertEqual(lib.cuModuleGetFunction.call_count, len(entries))
            grid, stream = (1, 1, 1), ctypes.c_void_p()
            for block in ((256, 1, 1), (32, 2, 1), (64, 1, 2)):
                with self.subTest(block=block):
                    with self.assertRaisesRegex(RuntimeError, "block"):
                        driver.launch(fn, grid, block, stream)
                    lib.cuLaunchKernel.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "shared"):
                driver.launch(fn, grid, (64, 1, 1), stream, shared_mem=4096)
            lib.cuLaunchKernel.assert_not_called()
            driver.launch(fn, grid, (64, 1, 1), stream)
            lib.cuLaunchKernel.assert_called_once()


def _host_wrappers(source: Path, cubin: str) -> str:
    """Compile calls with manifest argument types against the actual CUDA definitions."""
    groups = [g for g, _ in test_inkling_ops_cuda.IK7_CHECKS]
    groups.extend([test_inkling_ops_cuda.ARGMAX_IK17, test_inkling_ops_cuda.GATE_IK17])
    groups.extend(g for g, _ in test_inkling_ops_cuda.IK21_CHECKS)
    groups.extend(g for g, _ in test_inkling_ops_cuda.IK26_CHECKS)
    groups.extend(g for g, _ in test_inkling_ops_cuda.IK30_CHECKS)
    groups.extend(g for g, _ in test_inkling_ops_cuda.IK34_CHECKS)
    groups.extend(g for g, _ in test_inkling_ops_cuda.IK47_CHECKS)
    groups.append(test_inkling_ops_cuda.GATES_IK38)
    names = {name for group in groups for name in group["kernels"]}
    warp_fir = set(test_inkling_ops_cuda.FIR_IK34["kernels"])
    names.update(["attn_residual_cuda", "rmsnorm_f32_to_bf16_cuda", "dspark_add_bias_softcap_bf16_cuda"])
    names.update(["message_gate_apply_fg_cuda", "dual_rmsnorm_concat_bf16_cuda",
                  "static_sconv4_cuda", "static_sconv4_epilogue_cuda",
                  "static_sconv4_epilogue_par_vec4_cuda"])
    names.update(inkling_ops_cuda.IK55_LEGACY)
    names.update(cfg[0] for cfg in inkling_ops_cuda.KERNEL_CONFIGS if cfg[0].startswith("lm_topk_"))
    names.update(inkling_ops_cuda.GEMM_LAYOUTS)
    names.update((inkling_ops_cuda.LOOP_CD_STATS, inkling_ops_cuda.LOOP_CD_APPLY))
    types = {"*fp32": "float*", "*bf16": "__nv_bfloat16*", "*i32": "int32_t*",
             "*u8": "uint8_t*", "*u32": "uint32_t*", "*u64": "uint64_t*",
             "i32": "int32_t", "i64": "int64_t", "fp32": "float"}
    if cubin == inkling_ops_cuda.TOPK_CUBIN_NAME:
        types["*bf16"] = "uint16_t*"
    wrappers = [f'#include "{source}"']
    if cubin == inkling_ops_cuda.LOOP_CD_CUBIN_NAME:
        wrappers.append(r'''
extern "C" void sim_loop_cd_scalar_softcap(const float* input, float* output, int size, float cap) {
  for (int i = 0; i < size; ++i) {
    output[i] = cap > 0.0f ? cap * tanhf(input[i] / cap) : input[i];
  }
}
''')
    if cubin == inkling_ops_cuda.TC_REG_CUBIN_NAME:
        wrappers.append(r'''
extern "C" void sim_ik61_transpose(const uint4* input, uint4* output) {
  sim_state(32).run_parallel(dim3(1), [=]() {
    const int lane = threadIdx.x;
    output[lane] = transpose_words(input[lane], lane & 3);
  }, 32);
}
''')
    for name, pack, args, warps, *_ in inkling_ops_cuda.KERNEL_CONFIGS:
        if name in names and pack == cubin:
            params = ", ".join(f"{types[t]} {a}" for a, t in args)
            passed = ", ".join(a for a, _ in args)
            parallel = (pack in (inkling_ops_cuda.TOPK_CUBIN_NAME, inkling_ops_cuda.SKINNY_CUBIN_NAME,
                                 inkling_ops_cuda.TC_REG_CUBIN_NAME, inkling_ops_cuda.LOOP_CD_CUBIN_NAME)
                        or name in warp_fir
                        or name.startswith(("attn_", "rmsnorm_"))
                        or name in test_inkling_ops_cuda.FIR_IK47["kernels"]
                        or name in inkling_ops_cuda.NORM_VEC4_LEGACY
                        or name in {"message_gate_up_apply_tc_cuda", "dual_rmsnorm_concat_bf16_cuda",
                                    "batched_dual_rmsnorm_concat_bf16_cuda", "message_gate_apply_fg_rmsnorm_bf16_cuda",
                                    "router_gemm_bf16_cuda"})
            mode = "parallel" if parallel else "serial"
            wrappers.append(
                f'extern "C" void sim_{name}(int gx, int gy, int gz, {params}) {{'
                f'  sim_state({32 * warps}).run_{mode}(dim3(gx, gy, gz), [=]() {{ {name}({passed}); }}, {32 * warps});'
                f'}}'
            )
    return "\n".join(wrappers)


class HostParity:
    def __init__(self, lib: ctypes.CDLL) -> None:
        self.lib = lib

    @staticmethod
    def upload(array: np.ndarray) -> np.ndarray:
        return array.copy(order="C")

    @staticmethod
    def download(array: np.ndarray) -> np.ndarray:
        return array

    @staticmethod
    def address(array: np.ndarray) -> int:
        return array.ctypes.data

    def launch(self, name: str, grid: tuple, *args) -> None:
        wide_strides = name in inkling_ops_cuda.SKINNY_LAYOUTS and inkling_ops_cuda.SKINNY_LAYOUTS[name][2]
        packed = [
            ctypes.c_int64(a) if wide_strides and i >= 7 else
            ctypes.c_int32(a) if isinstance(a, int) else
            ctypes.c_float(a) if isinstance(a, float) else _ptr(a)
            for i, a in enumerate(args)
        ]
        getattr(self.lib, "sim_" + name)(*grid, *packed)


class InklingOpsCudaHostParityTest(unittest.TestCase):
    """Compile the actual .cu files with g++ and test EVERY kernel against reference_inkling2.py."""

    _tmp_ctx: tempfile.TemporaryDirectory[str]
    _lib: ctypes.CDLL

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_ctx = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmp_ctx.name)
        inc = tmp / "mock_cuda"
        inc.mkdir()
        (inc / "cuda_runtime.h").write_text(MOCK_CUDA_RUNTIME_H, encoding="utf-8")
        (inc / "cuda_bf16.h").write_text(MOCK_CUDA_BF16_H, encoding="utf-8")
        dispatch_cpp = tmp / "dispatch.cpp"
        dispatch_cpp.write_text(HOST_DISPATCH_CPP, encoding="utf-8")

        disp_obj = tmp / "dispatch.o"
        so_path = tmp / "libinkling_ops_host.so"

        common_flags = [
            "g++",
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            "-Wno-unknown-pragmas",
            f"-I{inc}",
        ]
        # Compile each .cu as its own C++17 translation unit (catches any syntax/warning/ABI issues).
        objects = []
        for cubin, source in inkling_ops_cuda.CUBIN_SOURCES.items():
            wrapper = tmp / f"{source.stem}_sim.cpp"
            wrapper.write_text(_host_wrappers(source, cubin))
            obj = wrapper.with_suffix(".o")
            subprocess.run([*common_flags, "-c", str(wrapper), "-o", str(obj)], check=True)
            objects.append(str(obj))
            if cubin == inkling_ops_cuda.LOOP_CD_CUBIN_NAME:
                margin_so = tmp / "loop_cd_margin.so"
                subprocess.run(
                    [*common_flags, "-DLOOP_CD_TEST_MARGIN", "-shared", str(wrapper), "-o", str(margin_so)],
                    check=True,
                )
                cls._margin_lib = ctypes.CDLL(str(margin_so))
        subprocess.run(
            [*common_flags, "-c", str(dispatch_cpp), "-o", str(disp_obj)],
            check=True,
        )
        subprocess.run(
            ["g++", "-shared", "-pthread", *objects, str(disp_obj), "-o", str(so_path)],
            check=True,
        )
        cls._lib = ctypes.CDLL(str(so_path))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_ctx.cleanup()

    def test_loop_cd_host_parity(self) -> None:
        def scalar_softcap(raw: np.ndarray, cap: float) -> np.ndarray:
            values = np.ascontiguousarray(raw)
            result = np.empty_like(values)
            self._lib.sim_loop_cd_scalar_softcap(_ptr(values), _ptr(result), values.size, ctypes.c_float(cap))
            return result

        io = HostParity(self._lib)
        margin_io = HostParity(self._margin_lib)
        for case in inkling_ops_cuda.LOOP_CD_CASES:
            with self.subTest(case=case["case"], splits=case["splits"]):
                metrics = inkling_ops_cuda.check_loop_cd_logits(
                    io, **case, margin_io=margin_io, host_softcap=scalar_softcap,
                )
                if case in inkling_ops_cuda.LOOP_CD_PRECISION_CASES:
                    self.assertLessEqual(metrics["margin_max_ulp"], 1)
                    self.assertLessEqual(metrics["omega_max_ulp"], 1)
                    print(f"LoopCD {case['case']}, {case['active']} logits, {case['splits']} splits, {metrics}")

    def test_loop_cd_launch_guards(self) -> None:
        io = HostParity(self._lib)
        inkling_ops_cuda.check_loop_cd_guards(io)

    def test_ik54_skinny_gemm_exact_parity(self) -> None:
        io = HostParity(self._lib)
        for name, case in inkling_ops_cuda.skinny_parity_cases():
            with self.subTest(kernel=name, **case):
                inkling_ops_cuda.check_skinny_gemm(io, name, sample_model=True, **case)

    def test_ik61_xor_transpose_all_lane_elements(self) -> None:
        words = np.arange(8 * 32, dtype=np.uint16).reshape(8, 4, 4, 2)
        actual = np.zeros_like(words)
        self._lib.sim_ik61_transpose(_ptr(words), _ptr(actual))
        # The lane and register axes swap within each group of four lanes.
        np.testing.assert_array_equal(actual, words.transpose(0, 2, 1, 3))

    def test_ik61_mma_fragments_cover_every_coordinate(self) -> None:
        io = HostParity(self._lib)
        basis = np.eye(16, dtype=np.float32)
        a = np.arange(1, 257, dtype=np.float32).reshape(16, 16)
        b = np.arange(1, 129, dtype=np.float32).reshape(8, 16)
        # Select each A element as an output across two calls, then each B element in one call.
        for x, w, expected in ((a, basis[:8], a[:, :8]), (a, basis[8:], a[:, 8:]),
                               (basis, b, b.T)):
            y = np.full((16, 8), np.nan, dtype=np.float32)
            io.launch("bf16_gemm_tc_reg_f32_cuda", (1, 1, 1),
                      _f32_to_bf16_u16(x), _f32_to_bf16_u16(w), y, 16, 8, 16)
            np.testing.assert_array_equal(y, expected)

    def test_ik61_gemm_exact_parity(self) -> None:
        io = HostParity(self._lib)
        for name, case in inkling_ops_cuda.tc_reg_parity_cases():
            with self.subTest(kernel=name, case=case):
                inkling_ops_cuda.check_skinny_gemm(io, name, sample_model=True, **case)
        for name in inkling_ops_cuda.TC_REG_LAYOUTS:
            inkling_ops_cuda.check_skinny_guards(io, name)

    def test_ik54_invalid_shapes_leave_output_untouched(self) -> None:
        io = HostParity(self._lib)
        for name in inkling_ops_cuda.SKINNY_LAYOUTS:
            with self.subTest(kernel=name):
                inkling_ops_cuda.check_skinny_guards(io, name)

    def test_ik54_batch_strides_above_u32(self) -> None:
        io = HostParity(self._lib)
        xs, ws, ys = (1 << 32) + 8, (1 << 32) + 16, (1 << 32) + 3
        for name, (output_type, _, batched) in inkling_ops_cuda.SKINNY_LAYOUTS.items():
            if not batched:
                continue
            dtype = np.dtype(np.uint16 if output_type == "bf16" else np.float32)
            with (self.subTest(kernel=name),
                  mmap.mmap(-1, 2 * (xs + 1)) as x_map,
                  mmap.mmap(-1, 2 * (ws + 1)) as w_map,
                  mmap.mmap(-1, dtype.itemsize * (ys + 1)) as y_map):
                x = np.ndarray(xs + 1, np.uint16, buffer=x_map)
                w = np.ndarray(ws + 1, np.uint16, buffer=w_map)
                out = np.ndarray(ys + 1, dtype, buffer=y_map)
                x[0], x[xs] = 0x3f80, 0x4000  # 1, 2
                w[0], w[ws] = 0x4040, 0x4080  # 3, 4
                out[3], out[ys] = 1000, 1000
                io.launch(name, (1, 2, 1), x, w, out, 1, 1, 1, 2, xs, ws, ys)
                expected = [0x4040, 0x4100] if output_type == "bf16" else [3.0, 8.0]
                np.testing.assert_array_equal(out[[0, ys]], expected)
                self.assertEqual(out[3], 1000)

    def test_ik54_smalln_uses_pairwise_warp_fold(self) -> None:
        io = HostParity(self._lib)
        x = np.full(1024, 0x3f80, np.uint16)
        w = np.zeros_like(x)
        w[::256] = [0x4b80, 0x3f80, 0xcb80, 0x3f80]  # 2**24, 1, -2**24, 1
        out = np.zeros(1, np.uint16)
        io.launch("bf16_gemm_skinny_batched_smalln_bf16_cuda", (1, 1, 1),
                  x, w, out, 1, 1, 1024, 1, 0, 0, 0)
        self.assertEqual(out[0], 0x3f80)

    def test_wave5_kernel_parity(self) -> None:
        io = HostParity(self._lib)
        for group, check in test_inkling_ops_cuda.IK21_CHECKS:
            for case in group["cases"]:
                with self.subTest(group=group["group"], case=case):
                    self.assertCountEqual(check(io, case), group["kernels"])

    def test_ik30_kernel_parity(self) -> None:
        io = HostParity(self._lib)
        for group, check in test_inkling_ops_cuda.IK30_CHECKS:
            for case in group["cases"]:
                with self.subTest(group=group["group"], case=case):
                    check(io, case)

    def test_ik38_kernel_parity(self) -> None:
        io = HostParity(self._lib)
        for case in test_inkling_ops_cuda.GATES_IK38["cases"]:
            with self.subTest(case=case):
                test_inkling_ops_cuda.check_ik38_gates(io, case)

    def test_ik38_invalid_arguments(self) -> None:
        test_inkling_ops_cuda.check_ik38_invalid(HostParity(self._lib))

    def test_ik34_kernel_parity(self) -> None:
        io = HostParity(self._lib)
        for group, check in test_inkling_ops_cuda.IK34_CHECKS:
            for case in group["cases"]:
                if not case.get("gpu_only"):
                    with self.subTest(group=group["group"], case=case):
                        check(io, case)

    def test_ik34_fir_cancellation(self) -> None:
        # The C++17 legacy expressions do not model nvcc's implicit contraction.
        test_inkling_ops_cuda.check_ik34_fir_cancellation(HostParity(self._lib), compare_legacy=False)

    def test_ik47_kernel_parity(self) -> None:
        io = HostParity(self._lib)
        attention = test_inkling_ops_cuda.check_ik47_attention
        fir = test_inkling_ops_cuda.check_ik47_fir
        for h, nb, nq, pad in ((2304, 0, 1, 0), (2304, 7, 4, 0), (2308, 7, 3, 1), (2304, 15, 2, 0)):
            with self.subTest(h=h, nb=nb, nq=nq):
                attention(io, dict(m=1, h=h, nb=nb, nq=nq, normalize=1, pad=pad))
        for case in test_inkling_ops_cuda.FIR_IK47["cases"][1:]:
            with self.subTest(case=case):
                fir(io, case)

    def test_ik55_kernel_parity(self) -> None:
        io = HostParity(self._lib)
        for case in inkling_ops_cuda.IK55_CASES:
            with self.subTest(**case):
                inkling_ops_cuda.check_ik55_attention(io, **case)

    def test_ik55_invalid_shapes_leave_output_untouched(self) -> None:
        io = HostParity(self._lib)
        for fused, name in enumerate(inkling_ops_cuda.IK55_LEGACY):
            sentinel = np.full(8, 42, dtype=np.uint16 if fused else np.float32)
            out = io.upload(sentinel)
            inputs = (None,) * (4 if fused else 3)
            for dims in ((0, 2304, 0, 1), (1, 0, 0, 1), (1, 2304, -1, 1),
                         (1, 2304, 16, 1), (1, 2304, 0, 0), (1, 2304, 0, 5)):
                with self.subTest(kernel=name, dims=dims):
                    args = (*dims, 1, 1e-6) if fused else (*dims, 1)
                    io.launch(name, (1, 1, 1), *inputs, out, *args)
                    np.testing.assert_array_equal(io.download(out), sentinel)

    def test_ik55_nonfinite_softmax_matches_v3(self) -> None:
        io = HostParity(self._lib)
        for h in (2304, 512):
            partial = io.upload(np.ones(h, np.float32))
            queries = np.zeros((3, h), np.float32)
            queries[:, 0] = (np.inf, -np.inf, np.nan)
            inputs = (None, partial, io.upload(queries))
            for fused, (name, legacy) in enumerate(inkling_ops_cuda.IK55_LEGACY.items()):
                with self.subTest(h=h, kernel=name):
                    args = (*inputs, io.upload(np.full(3 * h, 0x3f80, np.uint16))) if fused else inputs
                    dims = (1, h, 0, 3, 0, 1e-6) if fused else (1, h, 0, 3, 0)
                    for kernel in (name, legacy):
                        out = io.upload(np.zeros(3 * h, np.uint16 if fused else np.float32))
                        io.launch(kernel, (1, 1, 1), *args, out, *dims)
                        values = io.download(out)
                        if fused:
                            values = ref.bf16_to_float32(values)
                        self.assertTrue(np.isnan(values).all(), kernel)

    def test_ik55_finite_cancellation(self) -> None:
        io = HostParity(self._lib)
        for h, indices in ((2304, (0, 1, 2, 3)), (2304, (0, 1, 4, 5)),
                           (833, (0, 576, 256, 832))):
            ones = np.ones(h, np.float32)
            partial = io.upload(ones)
            gamma = io.upload(np.full(h, 0x3f80, np.uint16))
            for positive in combinations(indices, 2):
                queries = np.zeros(h, np.float32)
                queries[list(indices)] = -2e38
                queries[list(positive)] = 2e38
                inputs = (None, partial, io.upload(queries))
                for fused, (name, legacy) in enumerate(inkling_ops_cuda.IK55_LEGACY.items()):
                    args = (*inputs, gamma) if fused else inputs
                    dims = (1, h, 0, 1, 0, 1e-6) if fused else (1, h, 0, 1, 0)
                    # v3's reduction order also overflows for some other sign permutations.
                    kernels = (legacy, name) if positive == indices[:2] else (name,)
                    for kernel in kernels:
                        with self.subTest(h=h, indices=indices, positive=positive, kernel=kernel):
                            sentinel = np.full(h, 0x7fc0 if fused else np.nan,
                                               dtype=np.uint16 if fused else np.float32)
                            out = io.upload(sentinel)
                            io.launch(kernel, (1, 1, 1), *args, out, *dims)
                            values = io.download(out)
                            np.testing.assert_array_equal(
                                ref.bf16_to_float32(values) if fused else values, ones)

    def test_ik55_two_state_exact_cancellation(self) -> None:
        io = HostParity(self._lib)
        eps = 0.03125
        for h, terms in ((2304, (2**30, -2**30 + 128, -128)),
                         (3, (2**30, -128, -2**30 + 128))):
            row = np.ones((1, h), np.float32)
            queries = np.zeros((1, h), np.float32)
            queries[0, :3] = terms
            expected = ref._attention_residual([row], -row, queries, False)[0]
            gamma = np.ones_like(row)
            inputs = (row, -row, queries)
            dims = (1, h, 1, 1, 0)
            np.testing.assert_array_equal(expected, np.zeros_like(row))
            for fused, kernels in enumerate(inkling_ops_cuda.IK55_LEGACY.items()):
                target = ref.bf16_round(ref.rms_norm(expected, gamma, eps)) if fused else expected
                for kernel in kernels:
                    with self.subTest(h=h, kernel=kernel):
                        if fused:
                            out = np.full_like(row, 0x7fc0, dtype=np.uint16)
                            io.launch(kernel, (1, 1, 1), *inputs, _f32_to_bf16_u16(gamma),
                                      out, *dims, eps)
                            values = ref.bf16_to_float32(out)
                        else:
                            values = np.full_like(row, np.nan)
                            io.launch(kernel, (1, 1, 1), *inputs, values, *dims)
                        np.testing.assert_array_equal(values, target)

    def test_ik30_weighted_reduction_rounds_each_fma_once(self) -> None:
        values = np.array([[[-1.0], [1.5], [-1.0], [0], [0], [0], [0], [0]]], np.float32)
        weights = np.array([[2**-55, 1.0 + 2**-23, 1.5 + 2**-22, 0, 0, 0, 0, 0]], np.float32)
        bits = test_inkling_ops_cuda._bf16_bits(values)
        reduced = test_inkling_ops_cuda._ik30_moe_oracle(bits, weights)
        np.testing.assert_array_equal(reduced, [[0xb400]])

    def test_ik30_invalid_shapes_leave_output_untouched(self) -> None:
        test_inkling_ops_cuda.check_ik30_invalid(HostParity(self._lib))

    def test_wave5_zero_blocks_uses_only_partial(self) -> None:
        io = HostParity(self._lib)
        h = 2304
        partial = np.ones(h, np.float32)
        partial[::2] = -1
        queries = np.ones(h, np.float32)
        gamma = test_inkling_ops_cuda._bf16_bits(queries)
        poison = np.full(2, np.nan, np.float32)[1:]
        self.assertNotEqual(poison.ctypes.data % 16, 0)
        fast, fused = test_inkling_ops_cuda.ATTENTION_IK21["kernels"]
        for label, blocks in (("nullptr", None), ("misaligned NaN", poison)):
            with self.subTest(blocks=label):
                out = np.full(h, np.nan, np.float32)
                norm_out = np.full(h, 0x7fc0, np.uint16)
                io.launch(fast, (1, 1, 1), blocks, partial, queries, out, 1, h, 0, 1, 0)
                io.launch(fused, (1, 1, 1), blocks, partial, queries, gamma, norm_out,
                          1, h, 0, 1, 0, 1e-6)
                np.testing.assert_array_equal(out, partial)
                np.testing.assert_array_equal(norm_out, test_inkling_ops_cuda._bf16_bits(partial))

    def test_gate_invalid_shapes_and_strides(self) -> None:
        io = HostParity(self._lib)
        x = np.ones(8, np.float32)
        w = np.ones(8, np.uint16)
        dual, gate = test_inkling_ops_cuda.GATES_IK21["kernels"]
        for m, h, b, hs, ws in ((0, 1, 1, 0, 0), (1, 0, 1, 0, 0), (1, 2, 0, 0, 0),
                                (1, 1, 1, -1, 0), (1, 1, 1, 0, -1)):
            out = np.full(8, 0xbeef, np.uint16)
            if ws >= 0:
                io.launch(dual, (2, 2, 1), x, x, out, m, h, b, hs, 1e-6)
            io.launch(gate, (2, 2, 1), x, x, x, w, out, m, h, b, hs, ws, 1e-6)
            np.testing.assert_array_equal(out, 0xbeef)

    def test_ik17_argmax_kernel_parity(self) -> None:
        io = HostParity(self._lib)
        for dtype in ("f32", "bf16"):
            for active, splits, cap in ((8201, 1, 0.0), (71, 3, 30.0), (19, 4, 30.0)):
                case = dict(dtype=dtype, v_active=active, v_stride=active + 8, splits=splits, cap=cap)
                with self.subTest(case=case):
                    test_inkling_ops_cuda.check_greedy_argmax(io, case, compare_topk=(active == 71))

    def test_ik17_merge_large_split_count(self) -> None:
        io = HostParity(self._lib)
        active, splits = 512, 97
        vocab = np.arange(active, dtype=np.int32)[::-1].copy()
        keys = np.zeros((2, splits), np.uint64)
        keys[:, -1] = (0xff80 << 32) | (0xffffffff - 317)
        nans = np.full((2, splits), active, np.int32)
        nans[1, [32, 96]] = [56, 23]
        for dtype in ("f32", "bf16"):
            out = np.full(2, -1, np.int32)
            io.launch(f"lm_argmax_softcap_{dtype}_merge_cuda", (2, 1, 1),
                      keys, nans, out, vocab, splits, active, 1)
            np.testing.assert_array_equal(out, vocab[[317, 23]])

    def test_ik17_invalid_argmax_shapes_do_not_read_stale_scratch_or_oob_map(self) -> None:
        io = HostParity(self._lib)
        splits = 4
        # Oversized map where indices >= 4 hold poison -999 so any stale lookup fails loudly.
        vocab = np.array([100, 101, 102, 103] + [-999] * 32, dtype=np.int32)
        stale_key = (np.uint64(0xFF80) << np.uint64(32)) | np.uint64(0xFFFFFFFF - 19)
        f32_buf = np.zeros(16, dtype=np.float32)
        bf16_buf = np.zeros(16, dtype=np.uint16)
        for dtype in ("f32", "bf16"):
            for active, stride, expected in ((0, 0, 0), (-1, 0, 0), (4, 3, 100)):
                keys = np.full((2, splits), stale_key, dtype=np.uint64)
                nans = np.full((2, splits), 19, dtype=np.int32)
                out = np.full(2, -7, dtype=np.int32)
                if dtype == "f32":
                    io.launch("lm_argmax_softcap_f32_split_cuda", (splits, 2, 1),
                              f32_buf, keys, nans, stride, active, 30.0)
                else:
                    io.launch("dspark_add_bias_softcap_argmax_bf16_split_cuda", (splits, 2, 1),
                              bf16_buf, bf16_buf, keys, nans, stride, active, 30.0)
                np.testing.assert_array_equal(keys, np.zeros_like(keys))
                expected_nan = active if active > 0 else 0
                np.testing.assert_array_equal(nans, np.full_like(nans, expected_nan))
                io.launch(f"lm_argmax_softcap_{dtype}_merge_cuda", (2, 1, 1),
                          keys, nans, out, vocab, splits, active, 1)
                np.testing.assert_array_equal(out, [expected, expected])
            # Also guard merge called standalone with stale winner >= active or negative nan.
            keys = np.full((2, splits), stale_key, dtype=np.uint64)
            nans = np.array([[-5, 19, 19, 19], [19, 19, 19, 19]], dtype=np.int32)
            out = np.full(2, -7, dtype=np.int32)
            io.launch(f"lm_argmax_softcap_{dtype}_merge_cuda", (2, 1, 1),
                      keys, nans, out, vocab, splits, 4, 1)
            np.testing.assert_array_equal(out, [100, 100])

    def test_ik26_markov_head_parity(self) -> None:
        io = HostParity(self._lib)
        for b, active, splits, rank_aug, cap, fold_offset in (
                (1, 331, 32, 264, 30.0, 0), (3, 331, 64, 257, 30.0, 0), (4, 97, 128, 264, 0.0, 0),
                (5, 331, 3, 264, 30.0, 1), (8, 61, 216, 257, 0.0, 0), (14, 331, 5, 264, 30.0, 0)):
            case = dict(b=b, v_active=active, v_stride=active + 5, splits=splits,
                        rank_aug=rank_aug, cap=cap, fold_offset=fold_offset)
            with self.subTest(case=case):
                self.assertCountEqual(test_inkling_ops_cuda.check_ik26_markov_head(io, case),
                                      test_inkling_ops_cuda.MARKOV_IK26["kernels"])

    def test_ik26_markov_head_invalid_shapes_write_sentinels_below_b_only(self) -> None:
        test_inkling_ops_cuda.check_ik26_markov_invalid(HostParity(self._lib))

    def test_ik26_markov_head_signed_cancellation(self) -> None:
        test_inkling_ops_cuda.check_ik26_markov_cancellation(HostParity(self._lib))

    def test_ik26_markov_head_late_xor_cancellation(self) -> None:
        u = 2.0**-24
        active, rank_aug = 9, test_inkling_ops_cuda.MARKOV_RANK + 1
        case = dict(b=1, v_active=active, v_stride=active, splits=active, rank_aug=rank_aug, cap=0.0)
        latent = test_inkling_ops_cuda._bf16_bits(np.ones((1, rank_aug), np.float32))
        fold = np.zeros((active, rank_aug), np.float32)
        # Lanes 0 and 1 each lose seven half-ULPs in the FMAs and four more
        # in the XOR adds before their opposite partials cancel at offset 1.
        fold[0, :16] = u
        fold[0, [0, 8]] = [1 + 2.0**-7, -(1 + 2.0**-7)]
        for offset in (16, 8, 4, 2):
            fold[0, [8 * offset, 8 * (offset + 1)]] = u
        fold[1, -1] = 1
        fold_bits = test_inkling_ops_cuda._bf16_bits(fold)

        dot = test_inkling_ops_cuda._markov_dot_warp_f32(latent, fold_bits, active)
        fp64 = test_inkling_ops_cuda._markov_dot(latent, fold_bits, active)
        self.assertEqual(dot[0, 0].view(np.uint32), 0)
        self.assertEqual(fp64[0, 0] - dot[0, 0], 22 * u)
        # One logit per split checks each BF16 dot's key bit-for-bit against the warp oracle.
        self.assertCountEqual(
            test_inkling_ops_cuda.check_ik26_markov_head(
                HostParity(self._lib), case, fp64_fixture=(latent, fold_bits),
            ),
            test_inkling_ops_cuda.MARKOV_IK26["kernels"],
        )

    def test_ik26_gather_taps_parity(self) -> None:
        io = HostParity(self._lib)
        for case in test_inkling_ops_cuda.TAPS_IK26["cases"]:
            with self.subTest(case=case):
                self.assertCountEqual(test_inkling_ops_cuda.check_ik26_gather_taps(io, case),
                                      test_inkling_ops_cuda.TAPS_IK26["kernels"])

    def test_ik26_gather_taps_rejects_noop_launcher_in_every_case(self) -> None:
        io = HostParity(self._lib)
        with patch.object(io, "launch"):
            for case in test_inkling_ops_cuda.TAPS_IK26["cases"]:
                with self.subTest(case=case), self.assertRaises(AssertionError):
                    test_inkling_ops_cuda.check_ik26_gather_taps(io, case)

    def test_ik17_gate_mma_lanes_and_aliases(self) -> None:
        io = HostParity(self._lib)
        for m in (1, 4, 8, 15, 16, 32):
            for rank in (19, 64):
                with self.subTest(m=m, rank=rank):
                    test_inkling_ops_cuda.check_gate_up_apply(io, dict(m=m, h=37, rank=rank))

    def test_ik7_kernel_parity(self) -> None:
        io = HostParity(self._lib)
        for group, check in test_inkling_ops_cuda.IK7_CHECKS:
            for case in group["cases"]:
                with self.subTest(group=group["group"], case=case):
                    check(io, case)

    def test_attn_residual_cuda_parity(self) -> None:
        rng = np.random.default_rng(101)
        fn = self._lib.run_attn_residual
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        for m, h, nb, nq, nv in [
            (1, 2304, 0, 1, 1),
            (2, 2304, 1, 1, 1),
            (3, 2304, 4, 3, 1),
            (2, 2304, 2, 4, 1),
            (2, 2304, 8, 3, 0),
            (2, 300, 3, 4, 1),  # non-multiple of 256
        ]:
            blocks = rng.normal(0.0, 0.8, size=(nb, m, h)).astype(np.float32) if nb > 0 else None
            partial = rng.normal(0.0, 0.8, size=(m, h)).astype(np.float32)
            queries = rng.normal(0.0, 0.5, size=(nq, h)).astype(np.float32)
            out = np.zeros((nq, m, h), dtype=np.float32)

            fn(_ptr(blocks), _ptr(partial), _ptr(queries), _ptr(out), m, h, nb, nq, nv)

            exp = np.swapaxes(
                ref._attention_residual(
                    [blocks[i] for i in range(nb)] if blocks is not None else [],
                    partial,
                    queries,
                    bool(nv),
                    1e-6,
                ),
                0,
                1,
            )
            max_err = float(np.max(np.abs(out - exp)))
            self.assertLess(max_err, 5e-6, f"attn_residual failed for {(m, h, nb, nq, nv)}: {max_err}")

        # Verify zero-copy multi-token (M=4, Q=4) chaining: attn_residual_cuda[q] -> message_gate_fused_cuda.
        fn_fused = self._lib.run_message_gate_fused
        fn_fused.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        ]
        m_ch, h_ch, rank_ch = 4, 512, 32
        blocks_ch = rng.normal(0.0, 0.7, size=(3, m_ch, h_ch)).astype(np.float32)
        partial_ch = rng.normal(0.0, 0.7, size=(m_ch, h_ch)).astype(np.float32)
        queries_ch = rng.normal(0.0, 0.5, size=(4, h_ch)).astype(np.float32)
        msg_out = np.zeros((4, m_ch, h_ch), dtype=np.float32)
        fn(_ptr(blocks_ch), _ptr(partial_ch), _ptr(queries_ch), _ptr(msg_out), m_ch, h_ch, 3, 4, 1)
        hidden_ch = rng.normal(0.0, 0.7, size=(m_ch, h_ch)).astype(np.float32)
        dw = ref.bf16_round(rng.normal(0.0, 0.05, size=(rank_ch, 2 * h_ch)).astype(np.float32))
        fw = ref.bf16_round(rng.normal(0.0, 0.05, size=(h_ch, rank_ch)).astype(np.float32))
        gw = ref.bf16_round(rng.normal(0.0, 0.05, size=(h_ch, rank_ch)).astype(np.float32))
        dw_u16 = _f32_to_bf16_u16(dw)
        fw_u16 = _f32_to_bf16_u16(fw)
        gw_u16 = _f32_to_bf16_u16(gw)
        exp_ar = ref._attention_residual([blocks_ch[i] for i in range(3)], partial_ch, queries_ch, True, 1e-6)
        for q_idx in range(4):
            chained_out = np.zeros((m_ch, h_ch), dtype=np.float32)
            fn_fused(
                _ptr(hidden_ch), _ptr(msg_out[q_idx]),
                _ptr(dw_u16), _ptr(fw_u16), _ptr(gw_u16),
                _ptr(chained_out), m_ch, h_ch, rank_ch, 1e-6,
            )
            exp_mg = ref._message_gate(hidden_ch, exp_ar[:, q_idx, :], ref.MessageGateWeights(dw, fw, gw), 1e-6)
            self.assertLess(float(np.max(np.abs(chained_out - exp_mg))), 5e-4)

    def test_message_gate_split_and_fused_parity(self) -> None:
        rng = np.random.default_rng(102)
        fn_cat = self._lib.run_dual_rmsnorm_concat
        fn_cat.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        ]
        fn_app = self._lib.run_message_gate_apply
        fn_app.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ]
        fn_fused = self._lib.run_message_gate_fused
        fn_fused.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        ]

        for m, h, rank in [(1, 2304, 64), (4, 2304, 64), (2, 512, 32)]:
            hidden = rng.normal(0.0, 0.8, size=(m, h)).astype(np.float32)
            message = rng.normal(0.0, 0.8, size=(m, h)).astype(np.float32)
            down_w = ref.bf16_round(rng.normal(0.0, 0.05, size=(rank, 2 * h)).astype(np.float32))
            forget_w = ref.bf16_round(rng.normal(0.0, 0.05, size=(h, rank)).astype(np.float32))
            gain_w = ref.bf16_round(rng.normal(0.0, 0.05, size=(h, rank)).astype(np.float32))

            exp = ref._message_gate(
                hidden, message, ref.MessageGateWeights(down_w, forget_w, gain_w), 1e-6
            )

            # Split path
            cat_u16 = np.zeros((m, 2 * h), dtype=np.uint16)
            fn_cat(_ptr(hidden), _ptr(message), _ptr(cat_u16), m, h, 1e-6)
            cat_f32 = _bf16_u16_to_f32(cat_u16)
            gate = ref.linear_bf16(cat_f32, down_w).astype(np.float32)
            forget_pre = np.ascontiguousarray(ref._matmul_f32(gate, forget_w.T))
            gain_pre = np.ascontiguousarray(ref._matmul_f32(gate, gain_w.T))
            out_split = np.zeros((m, h), dtype=np.float32)
            fn_app(_ptr(hidden), _ptr(message), _ptr(forget_pre), _ptr(gain_pre), _ptr(out_split), m, h)

            # Fused path
            out_fused = np.zeros((m, h), dtype=np.float32)
            dw_u16 = _f32_to_bf16_u16(down_w)
            fw_u16 = _f32_to_bf16_u16(forget_w)
            gw_u16 = _f32_to_bf16_u16(gain_w)
            fn_fused(
                _ptr(hidden), _ptr(message), _ptr(dw_u16), _ptr(fw_u16), _ptr(gw_u16),
                _ptr(out_fused), m, h, rank, 1e-6,
            )

            self.assertLess(float(np.max(np.abs(out_split - exp))), 1e-5)
            self.assertLess(float(np.max(np.abs(out_fused - exp))), 5e-4)

    def test_rmsnorm_cast_and_residual_utils_parity(self) -> None:
        rng = np.random.default_rng(103)
        fn_n1 = self._lib.run_rmsnorm_f32_to_bf16
        fn_n1.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_float]
        fn_n2 = self._lib.run_rmsnorm_bf16_to_bf16
        fn_n2.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_float]
        fn_c = self._lib.run_bf16_to_f32
        fn_c.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
        fn_r = self._lib.run_residual_add_f32_to_bf16
        fn_r.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]

        for m, h in [(3, 2304), (2, 3000)]:  # tests both fast H<=2304 path and general H>2304 fallback
            x_f32 = rng.normal(0.0, 1.0, size=(m, h)).astype(np.float32)
            b_f32 = rng.normal(0.0, 1.0, size=(m, h)).astype(np.float32)
            w_f32 = ref.bf16_round(rng.normal(1.0, 0.2, size=(h,)).astype(np.float32))
            x_u16 = _f32_to_bf16_u16(x_f32)
            w_u16 = _f32_to_bf16_u16(w_f32)

            out_n1 = np.zeros((m, h), dtype=np.uint16)
            out_n2 = np.zeros((m, h), dtype=np.uint16)
            out_f32 = np.zeros((m, h), dtype=np.float32)
            out_res = np.zeros((m, h), dtype=np.uint16)

            fn_n1(_ptr(x_f32), _ptr(w_u16), _ptr(out_n1), m, h, 1e-6)
            fn_n2(_ptr(x_u16), _ptr(w_u16), _ptr(out_n2), m, h, 1e-6)
            fn_c(_ptr(x_u16), _ptr(out_f32), m * h)
            fn_r(_ptr(x_f32), _ptr(b_f32), _ptr(out_res), m * h)

            exp_n1 = ref.bf16_round(ref.rms_norm(x_f32, w_f32, 1e-6))
            exp_n2 = ref.bf16_round(ref.rms_norm(_bf16_u16_to_f32(x_u16), w_f32, 1e-6))
            exp_res = ref.bf16_round(x_f32 + b_f32)

            # Bit-exact or within 1 BF16 ULP from FP32 sum_sq reduction order
            self.assertLessEqual(float(np.max(np.abs(_bf16_u16_to_f32(out_n1) - exp_n1))), 1e-2)
            self.assertLessEqual(float(np.max(np.abs(_bf16_u16_to_f32(out_n2) - exp_n2))), 1e-2)
            self.assertTrue(np.array_equal(out_f32, _bf16_u16_to_f32(x_u16)))
            self.assertTrue(np.array_equal(_bf16_u16_to_f32(out_res), exp_res))

    def test_static_and_dynamic_sconv4_and_speculative_rollback_parity(self) -> None:
        rng = np.random.default_rng(104)
        fn_st = self._lib.run_static_sconv4
        fn_st.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        fn_dy = self._lib.run_dynamic_sconv4
        fn_dy.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        fn_cm = self._lib.run_sconv4_commit
        fn_cm.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]

        # Static sconv4: batched mixed lengths + speculative verify (len=8) + rollback for ALL accepted in 0..7
        max_slots = 6
        win_stride = 3 + 8
        b = 4
        c = 2304
        slots = np.array([4, 0, 5, 2], dtype=np.int32)
        seq_lens = [8, 8, 8, 8]
        starts = np.zeros(b + 1, dtype=np.int32)
        starts[1:] = np.cumsum(seq_lens)
        total_m = int(starts[-1])

        init_state = rng.normal(0.0, 0.5, size=(max_slots, 3, c)).astype(np.float32)
        state = init_state.copy()
        win = np.zeros((max_slots, win_stride, c), dtype=np.float32)
        x_f32 = ref.bf16_round(rng.normal(0.0, 0.6, size=(total_m, c)).astype(np.float32))
        w_f32 = ref.bf16_round(rng.normal(0.0, 0.3, size=(c, 4)).astype(np.float32))
        x_u16 = _f32_to_bf16_u16(x_f32)
        w_u16 = _f32_to_bf16_u16(w_f32)
        out_u16 = np.zeros((total_m, c), dtype=np.uint16)

        fn_st(_ptr(x_u16), _ptr(w_u16), _ptr(state), _ptr(win), _ptr(out_u16), _ptr(slots), _ptr(starts), b, c, win_stride, 1)

        out_f32 = _bf16_u16_to_f32(out_u16)
        for bi in range(b):
            sl = int(slots[bi])
            vc = ref.VisitCache(True, 1024, 4, c, c)
            vc.conv_states[0] = init_state[sl].copy()
            txn = ref.VisitTransaction(0, None, None)
            exp_o = ref._static_short_conv(x_f32[starts[bi] : starts[bi + 1]], w_f32, 4, 0, vc, txn)
            self.assertLessEqual(float(np.max(np.abs(out_f32[starts[bi] : starts[bi + 1]] - exp_o))), 1e-2)
            self.assertTrue(np.array_equal(state[sl], vc.conv_states[0]))
            self.assertTrue(np.array_equal(win[sl, :11], txn.conv_windows[0]))

        # Test rollback for every accepted in 0..7 and verify next-token decode matches sequential decode!
        for acc in range(8):
            acc_arr = np.full(b, acc, dtype=np.int32)
            fn_cm(_ptr(win), _ptr(state), _ptr(slots), _ptr(acc_arr), b, c, win_stride)
            keep = acc + 1
            for bi in range(b):
                sl = int(slots[bi])
                vc_seq = ref.VisitCache(True, 1024, 4, c, c)
                vc_seq.conv_states[0] = init_state[sl].copy()
                ref._static_short_conv(x_f32[starts[bi] : starts[bi] + keep], w_f32, 4, 0, vc_seq, None)
                self.assertTrue(np.array_equal(state[sl], vc_seq.conv_states[0]))

        # Dynamic sconv4: C=1024, head_dim=128, exact lag ordering + rollback
        c_kv = 1024
        hd = 128
        num_kv = c_kv // hd
        seq_lens_dy = [1, 3, 5, 8]
        starts_dy = np.zeros(b + 1, dtype=np.int32)
        starts_dy[1:] = np.cumsum(seq_lens_dy)
        total_dy = int(starts_dy[-1])

        init_dy = rng.normal(0.0, 0.5, size=(max_slots, 3, c_kv)).astype(np.float32)
        state_dy = init_dy.copy()
        win_dy = np.zeros((max_slots, win_stride, c_kv), dtype=np.float32)
        x_dy = ref.bf16_round(rng.normal(0.0, 0.6, size=(total_dy, c_kv)).astype(np.float32))
        sw_dy = ref.bf16_round(rng.normal(0.0, 0.3, size=(4, c_kv)).astype(np.float32))
        dyn_in = ref.bf16_round(rng.normal(0.0, 0.5, size=(total_dy, 2304)).astype(np.float32))
        wproj = ref.bf16_round(rng.normal(0.0, 0.05, size=(num_kv * 4, 2304)).astype(np.float32))
        dyn_proj = ref.linear_bf16(dyn_in, wproj).reshape(total_dy, num_kv, 4)

        x_dy_u16 = _f32_to_bf16_u16(x_dy)
        sw_dy_u16 = _f32_to_bf16_u16(sw_dy)
        dyn_u16 = _f32_to_bf16_u16(dyn_proj)
        out_dy_u16 = np.zeros((total_dy, c_kv), dtype=np.uint16)

        fn_dy(
            _ptr(x_dy_u16), _ptr(sw_dy_u16), _ptr(dyn_u16), _ptr(state_dy), _ptr(win_dy),
            _ptr(out_dy_u16), _ptr(slots), _ptr(starts_dy), b, c_kv, hd, win_stride, 1,
        )
        out_dy_f32 = _bf16_u16_to_f32(out_dy_u16)
        for bi in range(b):
            sl = int(slots[bi])
            vc = ref.VisitCache(False, 0, 4, c_kv, 2304)
            vc.conv_states[0] = init_dy[sl].copy()
            txn = ref.VisitTransaction(0, None, None)
            exp_o = ref._dynamic_short_conv(
                x_dy[starts_dy[bi] : starts_dy[bi + 1]],
                dyn_in[starts_dy[bi] : starts_dy[bi + 1]],
                sw_dy, wproj, num_kv, 4, 0, vc, txn,
            )
            self.assertLessEqual(float(np.max(np.abs(out_dy_f32[starts_dy[bi] : starts_dy[bi + 1]] - exp_o))), 1e-2)
            self.assertTrue(np.array_equal(state_dy[sl], vc.conv_states[0]))
            # Verify lag ordering sensitivity: lag=0 must match t, lag=3 must match t-3
            self.assertTrue(np.array_equal(win_dy[sl, : 3 + seq_lens_dy[bi]], txn.conv_windows[0]))

        # Dynamic sconv4 speculative rollback across all accepted in 0..7 for seq_lens_dy[3]==8.
        for acc in range(8):
            acc_arr = np.array([0, min(acc, 2), min(acc, 4), acc], dtype=np.int32)
            fn_cm(_ptr(win_dy), _ptr(state_dy), _ptr(slots), _ptr(acc_arr), b, c_kv, win_stride)
            for bi in range(b):
                sl = int(slots[bi])
                keep = int(acc_arr[bi]) + 1
                ctx = np.concatenate([init_dy[sl], x_dy[starts_dy[bi] : starts_dy[bi + 1]]], axis=0)
                self.assertTrue(np.array_equal(state_dy[sl], ctx[keep : keep + 3]))

    def test_dspark_helpers_parity(self) -> None:
        rng = np.random.default_rng(105)

        # 1. dflare_mix_norm_cuda
        fn_df = self._lib.run_dflare_mix_norm
        fn_df.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        ]
        m, h = 4, 2304
        taps = ref.bf16_round(rng.normal(0.0, 0.7, size=(m, 4, h)).astype(np.float32))
        fuse_w = ref.bf16_round(rng.normal(0.0, 0.5, size=(4, 4)).astype(np.float32))
        norm_w = ref.bf16_round(rng.normal(1.0, 0.2, size=(h,)).astype(np.float32))
        taps_u16, fuse_u16, nw_u16 = _f32_to_bf16_u16(taps), _f32_to_bf16_u16(fuse_w), _f32_to_bf16_u16(norm_w)
        for row_idx in range(4):
            out_u16 = np.zeros((m, h), dtype=np.uint16)
            fn_df(_ptr(taps_u16), _ptr(fuse_u16), _ptr(nw_u16), _ptr(out_u16), m, h, row_idx, 1e-6)
            alpha = ref.bf16_round(ref.softmax_f32(fuse_w, axis=-1))[row_idx]
            mixed = sum(taps[:, i, :] * alpha[i] for i in range(4))
            exp = ref.bf16_round(ref.rms_norm(mixed, norm_w, 1e-6))
            self.assertLessEqual(float(np.max(np.abs(_bf16_u16_to_f32(out_u16) - exp))), 1e-2)

        # 2. fused_add_rmsnorm_bf16_cuda (both has_residual=0 and 1, including in-place res_out == res)
        fn_far = self._lib.run_fused_add_rmsnorm
        fn_far.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        ]
        x = ref.bf16_round(rng.normal(0.0, 0.7, size=(m, h)).astype(np.float32))
        r = ref.bf16_round(rng.normal(0.0, 0.7, size=(m, h)).astype(np.float32))
        x_u16, r_u16 = _f32_to_bf16_u16(x), _f32_to_bf16_u16(r)
        for has_res in (0, 1):
            ro_u16 = np.zeros((m, h), dtype=np.uint16)
            no_u16 = np.zeros((m, h), dtype=np.uint16)
            fn_far(_ptr(x_u16), _ptr(r_u16 if has_res else None), _ptr(nw_u16), _ptr(ro_u16), _ptr(no_u16), m, h, has_res, 1e-6)
            summed = x + r if has_res else x
            self.assertTrue(np.array_equal(_bf16_u16_to_f32(ro_u16), ref.bf16_round(summed)))
            self.assertLessEqual(
                float(np.max(np.abs(_bf16_u16_to_f32(no_u16) - ref.bf16_round(ref.rms_norm(summed, norm_w, 1e-6))))),
                1e-2,
            )
        # In-place residual update: res_out_ptr == res_ptr.
        r_inplace = r_u16.copy()
        no_inplace = np.zeros((m, h), dtype=np.uint16)
        fn_far(_ptr(x_u16), _ptr(r_inplace), _ptr(nw_u16), _ptr(r_inplace), _ptr(no_inplace), m, h, 1, 1e-6)
        self.assertTrue(np.array_equal(_bf16_u16_to_f32(r_inplace), ref.bf16_round(x + r)))
        self.assertLessEqual(
            float(np.max(np.abs(_bf16_u16_to_f32(no_inplace) - ref.bf16_round(ref.rms_norm(x + r, norm_w, 1e-6))))),
            1e-2,
        )

        # 3. silu_mul_bf16_cuda
        fn_sm = self._lib.run_silu_mul_bf16
        fn_sm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
        n_mlp = 2 * 9216
        g = ref.bf16_round(rng.normal(0.0, 2.0, size=(n_mlp,)).astype(np.float32))
        u = ref.bf16_round(rng.normal(0.0, 2.0, size=(n_mlp,)).astype(np.float32))
        g_u16, u_u16 = _f32_to_bf16_u16(g), _f32_to_bf16_u16(u)
        sm_out = np.zeros((n_mlp,), dtype=np.uint16)
        fn_sm(_ptr(g_u16), _ptr(u_u16), _ptr(sm_out), n_mlp)
        self.assertTrue(np.array_equal(_bf16_u16_to_f32(sm_out), ref.bf16_round(ref.silu_f32(g) * u)))

        # 4. dspark_markov_rnn_step_cuda (7-step recurrence, bit-exact BF16 including in-place state update)
        fn_mk = self._lib.run_markov_rnn_step
        fn_mk.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32,
        ]
        b_mk, rank = 3, 256
        st_ref = np.zeros((b_mk, rank), dtype=np.float32)
        st_u16 = np.zeros((b_mk, rank), dtype=np.uint16)
        lat_u16 = np.zeros((b_mk, rank), dtype=np.uint16)
        for _step in range(7):
            raw_f = ref.bf16_round(rng.normal(0.0, 1.5, size=(b_mk, 3 * rank)).astype(np.float32))
            raw_u16 = _f32_to_bf16_u16(raw_f)
            fn_mk(_ptr(st_u16), _ptr(raw_u16), _ptr(st_u16), _ptr(lat_u16), b_mk, rank)
            st_ref, lat_ref = test_inkling_ops_cuda.reference_markov_rnn_step(st_ref, raw_f)
            self.assertTrue(np.array_equal(_bf16_u16_to_f32(st_u16), st_ref))
            self.assertTrue(np.array_equal(_bf16_u16_to_f32(lat_u16), lat_ref))

        # 5. dspark_add_bias_softcap_bf16_cuda (full 201024 stride, 200058 active, untouched padding)
        fn_sc = self._lib.run_dspark_add_bias_softcap
        fn_sc.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        ]
        v_stride, v_active = 201024, 200058
        base = ref.bf16_round(rng.normal(0.0, 15.0, size=(2, v_stride)).astype(np.float32))
        bias = ref.bf16_round(rng.normal(0.0, 5.0, size=(2, v_stride)).astype(np.float32))
        base_u16, bias_u16 = _f32_to_bf16_u16(base), _f32_to_bf16_u16(bias)
        sc_out = np.full((2, v_stride), 0xBEEF, dtype=np.uint16)
        fn_sc(_ptr(base_u16), _ptr(bias_u16), _ptr(sc_out), 2, v_stride, v_active, 30.0)
        exp_sum = ref.bf16_round(base[:, :v_active] + bias[:, :v_active])
        exp_sc = ref.bf16_round(np.float32(30.0) * np.tanh(exp_sum / np.float32(30.0)))
        self.assertTrue(np.array_equal(_bf16_u16_to_f32(sc_out[:, :v_active]), exp_sc))
        # Padding columns must remain untouched.
        self.assertTrue(np.all(sc_out[:, v_active:] == 0xBEEF))

    def test_lm_topk_softcap_f32_and_bf16_parity(self) -> None:
        rng = np.random.default_rng(106)
        fn_f32 = self._lib.run_topk_f32
        fn_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_float, ctypes.c_int32,
        ]
        fn_bf16 = self._lib.run_topk_bf16
        fn_bf16.argtypes = fn_f32.argtypes

        def check_case(
            is_bf16: bool,
            raw: np.ndarray,
            v_active: int,
            splits: int,
            cap: float,
            mapped: int,
            label: str,
        ) -> None:
            m, v_stride = raw.shape
            part_keys = np.zeros(m * splits * 64, dtype=np.uint64)
            part_nan = np.zeros(m * splits, dtype=np.int32)
            out_logits = np.zeros((m, 64), dtype=np.float32)
            out_ids = np.zeros((m, 64), dtype=np.int32)
            out_argmax = np.zeros(m, dtype=np.int32)
            id_map = (np.arange(v_active, dtype=np.int32) * 3 + 7).copy()

            if is_bf16:
                in_buf = _f32_to_bf16_u16(raw)
                fn_bf16(
                    _ptr(in_buf), _ptr(part_keys), _ptr(part_nan),
                    _ptr(out_logits), _ptr(out_ids), _ptr(out_argmax), _ptr(id_map),
                    m, splits, v_stride, v_active, cap, mapped,
                )
            else:
                in_buf = np.ascontiguousarray(raw, dtype=np.float32)
                fn_f32(
                    _ptr(in_buf), _ptr(part_keys), _ptr(part_nan),
                    _ptr(out_logits), _ptr(out_ids), _ptr(out_argmax), _ptr(id_map),
                    m, splits, v_stride, v_active, cap, mapped,
                )

            for r in range(m):
                exp_vals, exp_ids, exp_am = test_inkling_ops_cuda.reference_softcap_topk_row(
                    raw[r], v_active=v_active, cap=cap, bf16_mode=is_bf16
                )
                if math.isnan(exp_vals[0]):
                    self.assertTrue(math.isnan(float(out_logits[r, 0])), f"{label} row {r}: expected NaN")
                    self.assertEqual(int(out_ids[r, 0]), exp_ids[0], f"{label} row {r}: nan id")
                    exp_mapped = int(id_map[exp_am]) if mapped else exp_am
                    self.assertEqual(int(out_argmax[r]), exp_mapped, f"{label} row {r}: nan argmax")
                else:
                    self.assertEqual(out_ids[r].tolist(), exp_ids, f"{label} row {r}: ids")
                    if cap == 0.0 or is_bf16:
                        self.assertEqual(out_logits[r].tolist(), exp_vals, f"{label} row {r}: logits")
                    else:
                        np.testing.assert_allclose(
                            out_logits[r],
                            np.array(exp_vals, dtype=np.float32),
                            atol=5e-6,
                            rtol=1e-6,
                            err_msg=f"{label} row {r}: logits",
                        )
                    exp_mapped = int(id_map[exp_am]) if mapped else exp_am
                    self.assertEqual(int(out_argmax[r]), exp_mapped, f"{label} row {r}: argmax")

        # 1. Exhaustive edge cases (ties, -0.0, saturation ties > 300.0, NaNs, poisoned padding, mapped/unmapped, nocap)
        v_stride, v_active, splits = 4200, 4050, 2
        raw = rng.normal(0.0, 12.0, size=(5, v_stride)).astype(np.float32)
        # Poison padding columns [v_active..v_stride) with +inf and NaN
        raw[:, v_active:] = np.float32("inf")
        raw[0, v_active] = np.float32("nan")
        # Row 1: saturation ties (350.0 and 500.0 both saturate to 30.0 -> lower index 123 must beat 3900!)
        raw[1, :v_active] = np.float32(-0.0)
        raw[1, 3900] = np.float32(500.0)
        raw[1, 123] = np.float32(350.0)
        raw[1, 2000] = np.float32(0.0)
        # Row 2: NaN at multiple positions -> lowest index 77 must win
        raw[2, 3500] = np.float32("nan")
        raw[2, 77] = np.float32("nan")
        # Row 3: all -inf (tests minimum non-NaN FP32 order key 0x007FFFFF != 0)
        raw[3, :v_active] = np.float32("-inf")
        # Row 4: large negative/positive finite + exact tie across splits
        raw[4, 50] = np.float32(15.0)
        raw[4, 3000] = np.float32(15.0)

        check_case(False, raw, v_active, splits, 30.0, 0, "f32_edges_cap30")
        check_case(False, raw, v_active, splits, 0.0, 1, "f32_edges_nocap_mapped")
        check_case(True, raw, v_active, splits, 30.0, 1, "bf16_edges_cap30_mapped")
        check_case(True, raw, v_active, splits, 0.0, 0, "bf16_edges_nocap")

        # 2. Full Inkling-2-Mini vocabulary shape (V_stride=201024, V_active=200058, splits=64)!
        full_raw = rng.normal(0.0, 10.0, size=(1, 201024)).astype(np.float32)
        full_raw[0, 200058:] = np.float32("inf")
        full_raw[0, 200058] = np.float32("nan")
        full_raw[0, 199999] = np.float32(450.0)
        full_raw[0, 1024] = np.float32(320.0)  # saturates to 30.0, lower id wins!
        check_case(False, full_raw, 200058, 64, 30.0, 0, "f32_full_201024")
        check_case(True, full_raw, 200058, 64, 30.0, 0, "bf16_full_201024")

    def test_ik3_unpack_fg_apply_and_sconv4_epilogue_bit_exact_parity(self) -> None:
        rng = np.random.default_rng(107)

        # 1. unpack_qrsg_bf16_cuda (both 16-byte aligned Inkling-2 shape and unaligned fallback)
        fn_qrsg = self._lib.run_unpack_qrsg
        fn_qrsg.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        for m, qd, rd, sd, gd in [(1, 3072, 384, 24, 3072), (6, 3072, 384, 24, 3072), (3, 13, 7, 5, 11)]:
            packed = rng.integers(0, 65536, size=(m, qd + rd + sd + gd), dtype=np.uint16)
            q = np.zeros((m, qd), dtype=np.uint16)
            r = np.zeros((m, rd), dtype=np.uint16)
            s = np.zeros((m, sd), dtype=np.uint16)
            g = np.zeros((m, gd), dtype=np.uint16)
            fn_qrsg(_ptr(packed), _ptr(q), _ptr(r), _ptr(s), _ptr(g), m, qd, rd, sd, gd)
            self.assertTrue(np.array_equal(q, packed[:, :qd]))
            self.assertTrue(np.array_equal(r, packed[:, qd : qd + rd]))
            self.assertTrue(np.array_equal(s, packed[:, qd + rd : qd + rd + sd]))
            self.assertTrue(np.array_equal(g, packed[:, qd + rd + sd :]))

        # 2. unpack_kv_bf16_cuda (aligned 1024+1024 and unaligned fallback)
        fn_kv = self._lib.run_unpack_kv
        fn_kv.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        for m, kd, vd in [(1, 1024, 1024), (8, 1024, 1024), (3, 19, 13)]:
            packed = rng.integers(0, 65536, size=(m, kd + vd), dtype=np.uint16)
            k = np.zeros((m, kd), dtype=np.uint16)
            v = np.zeros((m, vd), dtype=np.uint16)
            fn_kv(_ptr(packed), _ptr(k), _ptr(v), m, kd, vd)
            self.assertTrue(np.array_equal(k, packed[:, :kd]))
            self.assertTrue(np.array_equal(v, packed[:, kd:]))

        # 3. message_gate_apply_fg_cuda bit-exact vs message_gate_apply_cuda
        fn_app = self._lib.run_message_gate_apply
        fn_app.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ]
        fn_fg = self._lib.run_message_gate_apply_fg
        fn_fg.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32,
        ]
        for m, h in [(1, 2304), (8, 2304), (5, 300)]:
            hidden = rng.normal(0.0, 0.8, size=(m, h)).astype(np.float32)
            msg = rng.normal(0.0, 0.8, size=(m, h)).astype(np.float32)
            fg = rng.normal(0.0, 1.2, size=(m, 2 * h)).astype(np.float32)
            f_sep = np.ascontiguousarray(fg[:, :h])
            g_sep = np.ascontiguousarray(fg[:, h:])
            out_ref = np.zeros((m, h), dtype=np.float32)
            out_fg = np.zeros((m, h), dtype=np.float32)
            fn_app(_ptr(hidden), _ptr(msg), _ptr(f_sep), _ptr(g_sep), _ptr(out_ref), m, h)
            fn_fg(_ptr(hidden), _ptr(msg), _ptr(fg), _ptr(out_fg), m, h)
            self.assertTrue(np.array_equal(out_fg.view(np.uint32), out_ref.view(np.uint32)))

        # 4. static_sconv4_epilogue_cuda modes 1, 2, 3 bit-exact vs multi-kernel pipeline
        #    for both record_window=0 and record_window=1 + sconv4_commit_cuda rollback!
        fn_st = self._lib.run_static_sconv4
        fn_st.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        fn_b2f = self._lib.run_bf16_to_f32
        fn_b2f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
        fn_res = self._lib.run_residual_add_f32_to_bf16
        fn_res.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
        fn_cm = self._lib.run_sconv4_commit
        fn_cm.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        fn_epi = self._lib.run_static_sconv4_epilogue
        fn_epi.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]

        max_slots, win_stride, b, c = 6, 11, 4, 2304
        slots = np.array([3, 0, 5, 1], dtype=np.int32)
        seq_lens = [1, 3, 5, 8]
        starts = np.zeros(b + 1, dtype=np.int32)
        starts[1:] = np.cumsum(seq_lens)
        total_m = int(starts[-1])
        init_state = rng.normal(0.0, 0.5, size=(max_slots, 3, c)).astype(np.float32)
        x_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.6, size=(total_m, c)).astype(np.float32))
        w_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(c, 4)).astype(np.float32))
        res_in = rng.normal(0.0, 0.8, size=(total_m, c)).astype(np.float32)
        zeros = np.zeros((total_m, c), dtype=np.float32)
        twenties = np.full((total_m, c), 20.0, dtype=np.float32)

        for record_window in (0, 1):
            for mode in (1, 2, 3):
                # Multi-kernel reference path
                st_ref = init_state.copy()
                win_ref = np.zeros((max_slots, win_stride, c), dtype=np.float32)
                y_u16 = np.zeros((total_m, c), dtype=np.uint16)
                fn_st(_ptr(x_u16), _ptr(w_u16), _ptr(st_ref), _ptr(win_ref), _ptr(y_u16),
                      _ptr(slots), _ptr(starts), b, c, win_stride, record_window)
                y_f32 = np.zeros((total_m, c), dtype=np.float32)
                fn_b2f(_ptr(y_u16), _ptr(y_f32), total_m * c)

                res_out_ref = np.zeros((total_m, c), dtype=np.float32)
                xb_out_ref = np.zeros((total_m, c), dtype=np.uint16)
                if mode == 1:
                    res_out_ref[:] = y_f32
                elif mode == 2:
                    fn_app(_ptr(res_in), _ptr(y_f32), _ptr(zeros), _ptr(twenties), _ptr(res_out_ref), total_m, c)
                else:
                    fn_res(_ptr(res_in), _ptr(y_f32), _ptr(xb_out_ref), total_m * c)
                    fn_b2f(_ptr(xb_out_ref), _ptr(res_out_ref), total_m * c)

                # Fused epilogue path
                st_epi = init_state.copy()
                win_epi = np.zeros((max_slots, win_stride, c), dtype=np.float32)
                res_out_epi = np.zeros((total_m, c), dtype=np.float32)
                xb_out_epi = np.full((total_m, c), 0xBEEF, dtype=np.uint16)
                fn_epi(_ptr(x_u16), _ptr(w_u16), _ptr(st_epi), _ptr(win_epi),
                       _ptr(res_in), _ptr(res_out_epi), _ptr(xb_out_epi),
                       _ptr(slots), _ptr(starts), b, c, win_stride, record_window, mode)

                self.assertTrue(np.array_equal(st_epi.view(np.uint32), st_ref.view(np.uint32)))
                self.assertTrue(np.array_equal(win_epi.view(np.uint32), win_ref.view(np.uint32)))
                self.assertTrue(np.array_equal(res_out_epi.view(np.uint32), res_out_ref.view(np.uint32)))
                if mode == 3:
                    self.assertTrue(np.array_equal(xb_out_epi, xb_out_ref))
                else:
                    self.assertTrue(np.all(xb_out_epi == 0xBEEF))

                # Verify sconv4_commit_cuda rollback matches bit-exact when record_window=1.
                if record_window == 1:
                    acc_arr = np.array([0, 2, 3, 6], dtype=np.int32)
                    fn_cm(_ptr(win_ref), _ptr(st_ref), _ptr(slots), _ptr(acc_arr), b, c, win_stride)
                    fn_cm(_ptr(win_epi), _ptr(st_epi), _ptr(slots), _ptr(acc_arr), b, c, win_stride)
                    self.assertTrue(np.array_equal(st_epi.view(np.uint32), st_ref.view(np.uint32)))


if __name__ == "__main__":
    unittest.main()
