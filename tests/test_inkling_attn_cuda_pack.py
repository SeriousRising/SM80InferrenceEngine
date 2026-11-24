import ctypes
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from tools import inkling_attn_cuda, test_inkling_attn_cuda
from tools.reference_inkling2 import bf16_round

ROOT = Path(__file__).resolve().parents[1]
PRE_IK33_BASELINE = "297175c46768f375ebf060d82b19651a60e6d20d"
PRE_IK50_BASELINE = "ec2b42794439115909c585322aa9be9a3b62a178"
PRE_IK37_BASELINE = "eecb3103d8f6e506dd7b47628311a964b5818e7d"
IK37_KERNELS = {
    test_inkling_attn_cuda.SWA_BM20_TC_KERNEL: ("inkling_swa_prefill_bm20_cuda", 3),
    test_inkling_attn_cuda.SWA_BM20_TC_SPLIT_KERNEL: ("inkling_swa_prefill_bm20_split_cuda", 3),
    test_inkling_attn_cuda.FAST_MERGE_KERNEL: ("inkling_global_attn_merge_cuda", 8),
}

IK50_KERNELS = {
    inkling_attn_cuda.SWA_BM20_FAST_KERNEL: ("inkling_swa_prefill_bm20_split_cuda", 3),
    inkling_attn_cuda.GLOBAL_BM20_FAST_KERNEL: ("inkling_global_prefill_bm20_weighted_cuda", 3),
}

SAMPLE_PTXAS_BY_CUBIN = {
    inkling_attn_cuda.QKV_PREP_CUBIN: """\
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'inkling_qkv_prep_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_qkv_prep_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, 0 bytes smem, 448 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_qkv_prep_packed_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_qkv_prep_packed_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, 0 bytes smem, 496 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_rel_logits_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_rel_logits_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 24 registers, 64 bytes smem, 368 bytes cmem[0]
""",
    inkling_attn_cuda.REL_ATTN_CUBIN: """\
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'inkling_swa_attn_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_swa_attn_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, 19440 bytes smem, 440 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_global_attn_split_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_global_attn_split_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, 19440 bytes smem, 448 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_global_attn_merge_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_global_attn_merge_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, 0 bytes smem, 392 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_global_attn_merge_fast_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_global_attn_merge_fast_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, 0 bytes smem, 396 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_swa_prefill_bm5_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_swa_prefill_bm5_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 96 registers, 26592 bytes smem, 464 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_global_prefill_bm5_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_global_prefill_bm5_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 96 registers, 26592 bytes smem, 472 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_swa_attn_split_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_swa_attn_split_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 96 registers, 20720 bytes smem, 460 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_swa_prefill_bm5_split_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_swa_prefill_bm5_split_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 110 registers, 27872 bytes smem, 476 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_swa_prefill_bm20_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_swa_prefill_bm20_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 167 registers, used 1 barriers, 37104 bytes smem, 464 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_global_prefill_bm20_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_global_prefill_bm20_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 166 registers, used 1 barriers, 38128 bytes smem, 472 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_global_prefill_bm20_weighted_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_global_prefill_bm20_weighted_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 166 registers, used 1 barriers, 38128 bytes smem, 472 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_swa_prefill_bm20_split_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_swa_prefill_bm20_split_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 160 registers, used 1 barriers, 37104 bytes smem, 476 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_swa_prefill_bm20_tc_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_swa_prefill_bm20_tc_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 160 registers, used 1 barriers, 38128 bytes smem, 464 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_swa_prefill_bm20_tc_split_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_swa_prefill_bm20_tc_split_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 168 registers, used 1 barriers, 38128 bytes smem, 476 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_swa_prefill_bm20_split_fast_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_swa_prefill_bm20_split_fast_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 161 registers, used 1 barriers, 43248 bytes smem, 476 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_global_prefill_bm20_fast_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_global_prefill_bm20_fast_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 158 registers, used 1 barriers, 472 bytes cmem[0]
ptxas info    : Compiling entry function 'inkling_global_prefill_bm80_cuda' for 'sm_80'
ptxas info    : Function properties for inkling_global_prefill_bm80_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 240 registers, used 1 barriers, 472 bytes cmem[0]
""",
    inkling_attn_cuda.DSPARK_ATTN_CUBIN: """\
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'dspark_ctx_kv_rope_cache_cuda' for 'sm_80'
ptxas info    : Function properties for dspark_ctx_kv_rope_cache_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 36 registers, 0 bytes smem, 424 bytes cmem[0]
ptxas info    : Compiling entry function 'dspark_bidir_block_attn_cuda' for 'sm_80'
ptxas info    : Function properties for dspark_bidir_block_attn_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 72 registers, 23936 bytes smem, 464 bytes cmem[0]
""",
}

# Minimal CUDA compatibility headers for `g++ -x c++ -std=c++17 -fsyntax-only` checking
# of the actual `.cu` sources when `nvcc` is not present locally.
CUDA_RUNTIME_STUB = r"""
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__
#define __restrict__
#define __launch_bounds__(...)
#define __align__(n) __attribute__((aligned(n)))

using std::max;
using std::min;

struct dim3_stub { unsigned int x, y, z; };
extern dim3_stub blockIdx;
extern dim3_stub threadIdx;
extern dim3_stub blockDim;
extern dim3_stub gridDim;

struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };

inline float2 make_float2(float x, float y) { return {x, y}; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

inline void __syncthreads() {}
inline void __syncwarp() {}
inline float __shfl_xor_sync(unsigned, float v, int) { return v; }
template <typename T> inline T __shfl_sync(unsigned, T v, int) { return v; }
inline size_t __cvta_generic_to_shared(const void* p) { return reinterpret_cast<size_t>(p); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline void sincosf(float a, float* s, float* c) { *s = std::sin(a); *c = std::cos(a); }
template <typename T> inline T __ldg(const T* ptr) { return *ptr; }
"""

CUDA_BF16_STUB = r"""
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cstring>

struct __nv_bfloat16 { uint16_t raw; };
struct __nv_bfloat162 { uint16_t x; uint16_t y; };

inline float __bfloat162float(__nv_bfloat16 x) {
    uint32_t bits = uint32_t(x.raw) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(bits));
    return result;
}
inline __nv_bfloat16 __float2bfloat16_rn(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    if (std::isnan(x)) return {0x7fc0};
    return {uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16)};
}
inline float2 __bfloat1622float2(__nv_bfloat162 x) {
    return {__bfloat162float({x.x}), __bfloat162float({x.y})};
}
inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
    return {__float2bfloat16_rn(a).raw, __float2bfloat16_rn(b).raw};
}
inline __nv_bfloat162 __halves2bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) { return {a.raw, b.raw}; }
inline __nv_bfloat16 __low2bfloat16(__nv_bfloat162 x) { return {x.x}; }
inline __nv_bfloat16 __high2bfloat16(__nv_bfloat162 x) { return {x.y}; }
"""

# Standalone C++17 host implementation mirroring the exact math, rounding, tiling,
# XOR-swizzle indexing, online exp2f/LOG2E softmax, split-K merge, and NeoX RoPE
# of all 9 CUDA kernels in `kernels/inkling_attn_cuda/`.
HOST_MATH_HARNESS_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr int HEADS = 24;
constexpr int KV_HEADS = 8;
constexpr int GQA = 3;
constexpr int D = 128;
constexpr int D_REL = 16;
constexpr int BN = 32;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2 = 0.6931471805599453f;
constexpr float L2_CLIP_EPS = 1.0e-6f;
constexpr float NORM_FLOOR = 1.0e-20f;

// Exact IEEE-754 float32 -> BF16 round-to-nearest-even.
inline uint16_t float_to_bf16_rn(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC0u;  // canonical quiet NaN
    }
    if ((bits & 0x7FFFFFFFu) == 0x7F800000u) {
        return static_cast<uint16_t>(bits >> 16);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounded = bits + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

inline float bf16_to_float(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float bf16_round_f32(float v) {
    return bf16_to_float(float_to_bf16_rn(v));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline int swiz_col_d128(int row, int col) {
    int chunk = col >> 3;
    int sub = col & 7;
    return ((chunk ^ (row & 7)) << 3) | sub;
}

template <typename T>
std::vector<T> read_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::cerr << "failed to open " << path << "\n";
        std::exit(2);
    }
    std::streamsize sz = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<T> data(static_cast<size_t>(sz) / sizeof(T));
    if (sz > 0) {
        f.read(reinterpret_cast<char*>(data.data()), sz);
    }
    return data;
}

template <typename T>
void write_bin(const std::string& path, const std::vector<T>& data) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "failed to write " << path << "\n";
        std::exit(2);
    }
    if (!data.empty()) {
        f.write(reinterpret_cast<const char*>(data.data()),
                static_cast<std::streamsize>(data.size() * sizeof(T)));
    }
}

void run_qkv_prep(const std::string& dir,
                  int M, int num_slots, int stride, int /*sliding_window*/,
                  int is_sliding, int n_floor, float alpha,
                  float qk_thresh, float rel_thresh, float eps, int use_vnorm) {
    auto q_in = read_bin<uint16_t>(dir + "/q_in.bin");
    auto r_in = read_bin<uint16_t>(dir + "/r_in.bin");
    auto k_in = read_bin<uint16_t>(dir + "/k_in.bin");
    auto v_in = read_bin<uint16_t>(dir + "/v_in.bin");
    auto q_scale = read_bin<uint16_t>(dir + "/q_scale.bin");
    auto rel_scale = read_bin<uint16_t>(dir + "/rel_scale.bin");
    auto rel_proj = read_bin<uint16_t>(dir + "/rel_proj.bin");
    auto slots = read_bin<int32_t>(dir + "/slot_ids.bin");
    auto positions = read_bin<int32_t>(dir + "/positions.bin");

    std::vector<uint16_t> q_out(M * HEADS * D, 0);
    std::vector<uint16_t> r_out(M * HEADS * D_REL, 0);
    std::vector<uint16_t> k_cache(static_cast<size_t>(num_slots) * stride * KV_HEADS * D, 0);
    std::vector<uint16_t> v_cache(static_cast<size_t>(num_slots) * stride * KV_HEADS * D, 0);
    if (std::ifstream(dir + "/k.bin")) k_cache = read_bin<uint16_t>(dir + "/k.bin");
    if (std::ifstream(dir + "/v.bin")) v_cache = read_bin<uint16_t>(dir + "/v.bin");
    std::vector<uint16_t> rel_logits(M * HEADS * 1024, 0);

    for (int tok = 0; tok < M; ++tok) {
        int32_t slot = slots[tok];
        int32_t pos = positions[tok];
        bool apply_tau = (is_sliding == 0) && (n_floor > 0);
        float tau = 1.0f;
        if (apply_tau) {
            float pos_1 = (pos >= 0) ? static_cast<float>(pos + 1) : 1.0f;
            float ratio = std::fmax(pos_1 / static_cast<float>(n_floor), 1.0f);
            tau = 1.0f + alpha * std::log(ratio);
        }

        for (int h = 0; h < HEADS; ++h) {
            float qv[D];
            float q_sq = 0.0f;
            for (int d = 0; d < D; ++d) {
                int64_t off = (static_cast<int64_t>(tok) * HEADS + h) * D + d;
                qv[d] = bf16_to_float(q_in[off]) * bf16_to_float(q_scale[h * D + d]);
                q_sq += qv[d] * qv[d];
            }
            float q_fac = std::fmin(qk_thresh / (std::sqrt(q_sq) + L2_CLIP_EPS), 1.0f);
            for (int d = 0; d < D; ++d) {
                int64_t off = (static_cast<int64_t>(tok) * HEADS + h) * D + d;
                uint16_t qb = float_to_bf16_rn(qv[d] * q_fac);
                if (apply_tau) {
                    qb = float_to_bf16_rn(bf16_to_float(qb) * tau);
                }
                q_out[off] = qb;
            }

            float rv[D_REL];
            float r_sq = 0.0f;
            for (int d = 0; d < D_REL; ++d) {
                int64_t off = (static_cast<int64_t>(tok) * HEADS + h) * D_REL + d;
                rv[d] = bf16_to_float(r_in[off]) * bf16_to_float(rel_scale[h * D_REL + d]);
                r_sq += rv[d] * rv[d];
            }
            float r_fac = std::fmin(rel_thresh / (std::sqrt(r_sq) + L2_CLIP_EPS), 1.0f);
            for (int d = 0; d < D_REL; ++d) {
                int64_t off = (static_cast<int64_t>(tok) * HEADS + h) * D_REL + d;
                uint16_t rb = float_to_bf16_rn(rv[d] * r_fac);
                if (apply_tau) {
                    rb = float_to_bf16_rn(bf16_to_float(rb) * tau);
                }
                r_out[off] = rb;
            }

            // inkling_rel_logits_cuda
            for (int col = 0; col < 1024; ++col) {
                float acc = 0.0f;
                for (int d = 0; d < D_REL; ++d) {
                    int64_t roff = (static_cast<int64_t>(tok) * HEADS + h) * D_REL + d;
                    acc += bf16_to_float(r_out[roff]) * bf16_to_float(rel_proj[d * 1024 + col]);
                }
                rel_logits[(static_cast<int64_t>(tok) * HEADS + h) * 1024 + col] = float_to_bf16_rn(acc);
            }
        }

        if (slot < 0 || pos < 0) continue;
        int cpos = (is_sliding != 0) ? (pos % stride) : pos;
        if (cpos < 0 || cpos >= stride) continue;

        for (int kh = 0; kh < KV_HEADS; ++kh) {
            float kv[D];
            float k_sq = 0.0f;
            for (int d = 0; d < D; ++d) {
                int64_t off = (static_cast<int64_t>(tok) * KV_HEADS + kh) * D + d;
                kv[d] = bf16_to_float(k_in[off]);
                k_sq += kv[d] * kv[d];
            }
            float k_fac = std::fmin(qk_thresh / (std::sqrt(k_sq) + L2_CLIP_EPS), 1.0f);
            int64_t dst = ((static_cast<int64_t>(slot) * stride + cpos) * KV_HEADS + kh) * D;
            for (int d = 0; d < D; ++d) {
                k_cache[dst + d] = float_to_bf16_rn(kv[d] * k_fac);
            }

            float vv[D];
            float v_sq = 0.0f;
            for (int d = 0; d < D; ++d) {
                int64_t off = (static_cast<int64_t>(tok) * KV_HEADS + kh) * D + d;
                vv[d] = bf16_to_float(v_in[off]);
                v_sq += vv[d] * vv[d];
            }
            if (use_vnorm != 0) {
                float inv_rms = 1.0f / std::sqrt(v_sq * (1.0f / static_cast<float>(D)) + eps);
                for (int d = 0; d < D; ++d) {
                    v_cache[dst + d] = float_to_bf16_rn(vv[d] * inv_rms);
                }
            } else {
                for (int d = 0; d < D; ++d) {
                    int64_t off = (static_cast<int64_t>(tok) * KV_HEADS + kh) * D + d;
                    v_cache[dst + d] = v_in[off];
                }
            }
        }
    }

    write_bin(dir + "/q_out.bin", q_out);
    write_bin(dir + "/r_out.bin", r_out);
    write_bin(dir + "/k_cache_out.bin", k_cache);
    write_bin(dir + "/v_cache_out.bin", v_cache);
    write_bin(dir + "/rel_logits_out.bin", rel_logits);
}

void run_inkling_attn(const std::string& dir,
                      int M, int stride, int sliding_window, int rel_extent,
                      int is_swa, int num_splits, float scale) {
    auto q = read_bin<uint16_t>(dir + "/q.bin");
    auto r = read_bin<uint16_t>(dir + "/r.bin");
    auto rel_proj = read_bin<uint16_t>(dir + "/rel_proj.bin");
    auto sinks = read_bin<uint16_t>(dir + "/sink_logits.bin");
    auto gate = read_bin<uint16_t>(dir + "/gate_attn.bin");
    auto k_cache = read_bin<uint16_t>(dir + "/k_cache.bin");
    auto v_cache = read_bin<uint16_t>(dir + "/v_cache.bin");
    auto slots = read_bin<int32_t>(dir + "/slot_ids.bin");
    auto positions = read_bin<int32_t>(dir + "/positions.bin");

    int eff_splits = is_swa ? 1 : std::max(1, num_splits);
    std::vector<float> partial_o(static_cast<size_t>(M) * eff_splits * HEADS * D, 0.0f);
    std::vector<float> partial_m(static_cast<size_t>(M) * eff_splits * HEADS, -std::numeric_limits<float>::infinity());
    std::vector<float> partial_l(static_cast<size_t>(M) * eff_splits * HEADS, 0.0f);
    std::vector<uint16_t> out(static_cast<size_t>(M) * HEADS * D, 0);

    for (int row = 0; row < M; ++row) {
        int32_t slot = slots[row];
        int32_t pos = positions[row];
        int32_t k_start = 0, k_end = 0;
        if (slot >= 0 && pos >= 0 && stride > 0) {
            if (is_swa) {
                k_end = pos + 1;
                k_start = (k_end > sliding_window) ? (k_end - sliding_window) : 0;
            } else {
                k_end = std::min(pos + 1, stride);
                k_start = 0;
            }
        }
        int32_t num_keys = std::max(0, k_end - k_start);
        int32_t num_tiles = (num_keys + BN - 1) / BN;

        for (int kv_head = 0; kv_head < KV_HEADS; ++kv_head) {
            for (int split = 0; split < eff_splits; ++split) {
                int32_t tile_start = is_swa ? 0 : static_cast<int32_t>((static_cast<int64_t>(split) * num_tiles) / eff_splits);
                int32_t tile_end = is_swa ? num_tiles : static_cast<int32_t>((static_cast<int64_t>(split + 1) * num_tiles) / eff_splits);

                float row_max[GQA];
                float row_norm[GQA];
                float o_acc[GQA][D];
                std::memset(o_acc, 0, sizeof(o_acc));
                for (int g = 0; g < GQA; ++g) {
                    if (is_swa || split == 0) {
                        int head = kv_head * GQA + g;
                        row_max[g] = bf16_to_float(sinks[row * HEADS + head]) * LOG2E;
                        row_norm[g] = 1.0f;
                    } else {
                        row_max[g] = -std::numeric_limits<float>::infinity();
                        row_norm[g] = 0.0f;
                    }
                }

                // Simulate tiled XOR-swizzled s_k / s_v + online softmax in exp2f/LOG2E + BF16 P.
                uint16_t s_k[BN * D];
                uint16_t s_v[BN * D];
                for (int32_t tile = tile_start; tile < tile_end; ++tile) {
                    int32_t tile_k0 = k_start + tile * BN;
                    std::memset(s_k, 0, sizeof(s_k));
                    std::memset(s_v, 0, sizeof(s_v));
                    for (int r_i = 0; r_i < BN; ++r_i) {
                        int32_t k_pos = tile_k0 + r_i;
                        if (slot >= 0 && k_pos >= 0 && k_pos < k_end) {
                            int32_t cpos = is_swa ? (k_pos % stride) : k_pos;
                            if (cpos >= 0 && cpos < stride) {
                                int64_t base = ((static_cast<int64_t>(slot) * stride + cpos) * KV_HEADS + kv_head) * D;
                                for (int d = 0; d < D; ++d) {
                                    int sc = swiz_col_d128(r_i, d);
                                    s_k[r_i * D + sc] = k_cache[base + d];
                                    s_v[r_i * D + sc] = v_cache[base + d];
                                }
                            }
                        }
                    }

                    int32_t tile_dist_min = pos - (tile_k0 + BN - 1);
                    int32_t tile_dist_max = pos - tile_k0;
                    bool tile_has_rel = (rel_extent > 0) && (tile_dist_min < rel_extent) && (tile_dist_max >= 0);

                    for (int g = 0; g < GQA; ++g) {
                        int head = kv_head * GQA + g;
                        float scores[BN];
                        float tile_max = -std::numeric_limits<float>::infinity();
                        for (int j = 0; j < BN; ++j) {
                            int32_t k_pos = tile_k0 + j;
                            bool valid_col = (k_pos < k_end);
                            if (!valid_col) {
                                scores[j] = -std::numeric_limits<float>::infinity();
                                continue;
                            }
                            // 4-warp partial dot sums
                            float w_dot[4] = {0, 0, 0, 0};
                            for (int w = 0; w < 4; ++w) {
                                for (int dl = 0; dl < 32; ++dl) {
                                    int d = w * 32 + dl;
                                    float qv = bf16_to_float(q[(static_cast<int64_t>(row) * HEADS + head) * D + d]);
                                    float kv = bf16_to_float(s_k[j * D + swiz_col_d128(j, d)]);
                                    w_dot[w] += qv * kv;
                                }
                            }
                            float dot = (w_dot[0] + w_dot[1]) + (w_dot[2] + w_dot[3]);
                            float rel_bias = 0.0f;
                            if (tile_has_rel) {
                                int32_t dist = pos - k_pos;
                                if (dist >= 0 && dist < rel_extent) {
                                    float racc = 0.0f;
                                    for (int d = 0; d < D_REL; ++d) {
                                        float rv = bf16_to_float(r[(static_cast<int64_t>(row) * HEADS + head) * D_REL + d]);
                                        float pv = bf16_to_float(rel_proj[static_cast<int64_t>(d) * rel_extent + dist]);
                                        racc += rv * pv;
                                    }
                                    rel_bias = bf16_round_f32(racc);
                                }
                            }
                            scores[j] = (dot * scale + rel_bias) * LOG2E;
                            tile_max = std::fmax(tile_max, scores[j]);
                        }

                        float next_max = std::fmax(row_max[g], tile_max);
                        bool finite_max = std::isfinite(next_max);
                        float alpha = (row_norm[g] > 0.0f && finite_max) ? std::exp2(row_max[g] - next_max) : 0.0f;
                        float probs_bf16[BN];
                        float tile_sum = 0.0f;
                        for (int j = 0; j < BN; ++j) {
                            bool valid_col = (tile_k0 + j < k_end);
                            float p = (valid_col && finite_max) ? std::exp2(scores[j] - next_max) : 0.0f;
                            tile_sum += p;
                            probs_bf16[j] = bf16_round_f32(p);
                        }
                        row_norm[g] = row_norm[g] * alpha + tile_sum;
                        row_max[g] = next_max;

                        for (int d = 0; d < D; ++d) {
                            float acc = o_acc[g][d] * alpha;
                            for (int j = 0; j < BN; ++j) {
                                acc += probs_bf16[j] * bf16_to_float(s_v[j * D + swiz_col_d128(j, d)]);
                            }
                            o_acc[g][d] = acc;
                        }
                    }
                }

                if (is_swa) {
                    for (int g = 0; g < GQA; ++g) {
                        int head = kv_head * GQA + g;
                        float inv_l = (row_norm[g] > 0.0f) ? (1.0f / std::fmax(row_norm[g], NORM_FLOOR)) : 0.0f;
                        int64_t out_row = (static_cast<int64_t>(row) * HEADS + head) * D;
                        for (int d = 0; d < D; ++d) {
                            float ob = bf16_round_f32(o_acc[g][d] * inv_l);
                            float gv = bf16_to_float(gate[out_row + d]);
                            out[out_row + d] = float_to_bf16_rn(ob * sigmoid_f32(gv));
                        }
                    }
                } else {
                    int64_t p_base = (static_cast<int64_t>(row) * eff_splits + split) * HEADS;
                    for (int g = 0; g < GQA; ++g) {
                        int head = kv_head * GQA + g;
                        for (int d = 0; d < D; ++d) {
                            partial_o[(p_base + head) * D + d] = o_acc[g][d];
                        }
                        float m_nat = (row_norm[g] > 0.0f && std::isfinite(row_max[g]))
                                          ? (row_max[g] * LN2)
                                          : -std::numeric_limits<float>::infinity();
                        partial_m[p_base + head] = m_nat;
                        partial_l[p_base + head] = row_norm[g];
                    }
                }
            }
        }
    }

    if (!is_swa) {
        // inkling_global_attn_merge_cuda
        for (int row = 0; row < M; ++row) {
            for (int head = 0; head < HEADS; ++head) {
                float m_global = -std::numeric_limits<float>::infinity();
                for (int s = 0; s < eff_splits; ++s) {
                    int64_t idx = (static_cast<int64_t>(row) * eff_splits + s) * HEADS + head;
                    if (partial_l[idx] > 0.0f && partial_m[idx] > m_global) {
                        m_global = partial_m[idx];
                    }
                }
                float acc[D];
                std::memset(acc, 0, sizeof(acc));
                float l_global = 0.0f;
                if (std::isfinite(m_global)) {
                    for (int s = 0; s < eff_splits; ++s) {
                        int64_t idx = (static_cast<int64_t>(row) * eff_splits + s) * HEADS + head;
                        float l_s = partial_l[idx];
                        if (l_s > 0.0f) {
                            float w = std::exp(partial_m[idx] - m_global);
                            l_global += l_s * w;
                            for (int d = 0; d < D; ++d) {
                                acc[d] += partial_o[idx * D + d] * w;
                            }
                        }
                    }
                }
                float inv_l = (l_global > 0.0f) ? (1.0f / std::fmax(l_global, NORM_FLOOR)) : 0.0f;
                int64_t out_row = (static_cast<int64_t>(row) * HEADS + head) * D;
                for (int d = 0; d < D; ++d) {
                    float ob = bf16_round_f32(acc[d] * inv_l);
                    float gv = bf16_to_float(gate[out_row + d]);
                    out[out_row + d] = float_to_bf16_rn(ob * sigmoid_f32(gv));
                }
            }
        }
    }

    write_bin(dir + "/out.bin", out);
}

// Exact PTX warp-level simulators for SM80 ldmatrix.m8n8.x4(.trans) and
// mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 so BM5 row mapping
// (r0 = 0..7 and r1 = 8..14) is verified down to every lane and fragment register.
inline uint32_t pack_bf162(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

void ldmatrix_x4_sim(
    const uint16_t* const addr[32],
    uint32_t r0[32],
    uint32_t r1[32],
    uint32_t r2[32],
    uint32_t r3[32]
) {
    for (int lane = 0; lane < 32; ++lane) {
        int g = lane >> 2;
        int t = lane & 3;
        r0[lane] = pack_bf162(addr[0 * 8 + g][2 * t], addr[0 * 8 + g][2 * t + 1]);
        r1[lane] = pack_bf162(addr[1 * 8 + g][2 * t], addr[1 * 8 + g][2 * t + 1]);
        r2[lane] = pack_bf162(addr[2 * 8 + g][2 * t], addr[2 * 8 + g][2 * t + 1]);
        r3[lane] = pack_bf162(addr[3 * 8 + g][2 * t], addr[3 * 8 + g][2 * t + 1]);
    }
}

void ldmatrix_x4_trans_sim(
    const uint16_t* const addr[32],
    uint32_t r0[32],
    uint32_t r1[32],
    uint32_t r2[32],
    uint32_t r3[32]
) {
    for (int lane = 0; lane < 32; ++lane) {
        int g = lane >> 2;
        int t = lane & 3;
        r0[lane] = pack_bf162(addr[0 * 8 + 2 * t][g], addr[0 * 8 + 2 * t + 1][g]);
        r1[lane] = pack_bf162(addr[1 * 8 + 2 * t][g], addr[1 * 8 + 2 * t + 1][g]);
        r2[lane] = pack_bf162(addr[2 * 8 + 2 * t][g], addr[2 * 8 + 2 * t + 1][g]);
        r3[lane] = pack_bf162(addr[3 * 8 + 2 * t][g], addr[3 * 8 + 2 * t + 1][g]);
    }
}

void mma_m16n8k16_bf16_sim(
    float d[32][4],
    const uint32_t a[32][4],
    const uint32_t b0[32],
    const uint32_t b1[32]
) {
    float A[16][16];
    float B[16][8];
    for (int lane = 0; lane < 32; ++lane) {
        int g = lane >> 2;
        int t = lane & 3;
        A[g][2 * t] = bf16_to_float(static_cast<uint16_t>(a[lane][0] & 0xFFFFu));
        A[g][2 * t + 1] = bf16_to_float(static_cast<uint16_t>(a[lane][0] >> 16));
        A[g + 8][2 * t] = bf16_to_float(static_cast<uint16_t>(a[lane][1] & 0xFFFFu));
        A[g + 8][2 * t + 1] = bf16_to_float(static_cast<uint16_t>(a[lane][1] >> 16));
        A[g][8 + 2 * t] = bf16_to_float(static_cast<uint16_t>(a[lane][2] & 0xFFFFu));
        A[g][8 + 2 * t + 1] = bf16_to_float(static_cast<uint16_t>(a[lane][2] >> 16));
        A[g + 8][8 + 2 * t] = bf16_to_float(static_cast<uint16_t>(a[lane][3] & 0xFFFFu));
        A[g + 8][8 + 2 * t + 1] = bf16_to_float(static_cast<uint16_t>(a[lane][3] >> 16));

        B[2 * t][g] = bf16_to_float(static_cast<uint16_t>(b0[lane] & 0xFFFFu));
        B[2 * t + 1][g] = bf16_to_float(static_cast<uint16_t>(b0[lane] >> 16));
        B[8 + 2 * t][g] = bf16_to_float(static_cast<uint16_t>(b1[lane] & 0xFFFFu));
        B[8 + 2 * t + 1][g] = bf16_to_float(static_cast<uint16_t>(b1[lane] >> 16));
    }
    for (int lane = 0; lane < 32; ++lane) {
        int g = lane >> 2;
        int t = lane & 3;
        float acc0 = d[lane][0];
        float acc1 = d[lane][1];
        float acc2 = d[lane][2];
        float acc3 = d[lane][3];
        for (int k = 0; k < 16; ++k) {
            acc0 += A[g][k] * B[k][2 * t];
            acc1 += A[g][k] * B[k][2 * t + 1];
            acc2 += A[g + 8][k] * B[k][2 * t];
            acc3 += A[g + 8][k] * B[k][2 * t + 1];
        }
        d[lane][0] = acc0;
        d[lane][1] = acc1;
        d[lane][2] = acc2;
        d[lane][3] = acc3;
    }
}

void run_inkling_attn_bm5(const std::string& dir,
                          int M, int num_groups, int stride, int sliding_window, int rel_extent,
                          int is_swa, int num_splits, float scale) {
    constexpr int BM_Q = 5;
    constexpr int BM_ROWS = BM_Q * GQA;
    constexpr int NUM_WARPS = 4;
    constexpr int D_PER_WARP = D / NUM_WARPS;
    constexpr int P_STRIDE = 40;

    auto q = read_bin<uint16_t>(dir + "/q.bin");
    auto r = read_bin<uint16_t>(dir + "/r.bin");
    auto rel_proj = read_bin<uint16_t>(dir + "/rel_proj.bin");
    auto sinks = read_bin<uint16_t>(dir + "/sink_logits.bin");
    auto gate = read_bin<uint16_t>(dir + "/gate_attn.bin");
    auto k_cache = read_bin<uint16_t>(dir + "/k_cache.bin");
    auto v_cache = read_bin<uint16_t>(dir + "/v_cache.bin");
    auto slots = read_bin<int32_t>(dir + "/slot_ids.bin");
    auto positions = read_bin<int32_t>(dir + "/positions.bin");
    auto group_starts = read_bin<int32_t>(dir + "/group_starts.bin");
    auto group_lens = read_bin<int32_t>(dir + "/group_lens.bin");

    int eff_splits = is_swa ? 1 : std::max(1, num_splits);
    int eff_win = (sliding_window > 0) ? sliding_window : 1024;
    int eff_rel_extent = (rel_extent > 0) ? rel_extent : 0;

    std::vector<float> partial_o(static_cast<size_t>(M) * eff_splits * HEADS * D, 0.0f);
    std::vector<float> partial_m(static_cast<size_t>(M) * eff_splits * HEADS, -std::numeric_limits<float>::infinity());
    std::vector<float> partial_l(static_cast<size_t>(M) * eff_splits * HEADS, 0.0f);
    std::vector<uint16_t> out(static_cast<size_t>(M) * HEADS * D, 0);

    for (int grp = 0; grp < num_groups; ++grp) {
        int32_t q_start = group_starts[grp];
        int32_t raw_q_len = group_lens[grp];
        int32_t q_len = std::max(0, std::min(BM_Q, raw_q_len));
        if (q_len == 0) continue;
        int active_rows = q_len * GQA;
        int32_t slot = slots[q_start];

        int32_t s_q_pos[BM_Q];
        int32_t s_q_k_start[BM_Q];
        int32_t s_q_k_end[BM_Q];
        for (int qi = 0; qi < BM_Q; ++qi) {
            s_q_pos[qi] = -1;
            s_q_k_start[qi] = 0;
            s_q_k_end[qi] = 0;
            if (qi < q_len) {
                int32_t row_i = q_start + qi;
                int32_t slot_i = slots[row_i];
                int32_t pos_i = positions[row_i];
                s_q_pos[qi] = pos_i;
                if (slot_i >= 0 && pos_i >= 0 && stride > 0) {
                    if (is_swa) {
                        int32_t ke_i = pos_i + 1;
                        int32_t ks_i = (ke_i > eff_win) ? (ke_i - eff_win) : 0;
                        s_q_k_start[qi] = ks_i;
                        s_q_k_end[qi] = ke_i;
                    } else {
                        s_q_k_start[qi] = 0;
                        s_q_k_end[qi] = std::min(pos_i + 1, stride);
                    }
                }
            }
        }
        int32_t group_k_start = 0, group_k_end = 0;
        bool any_keys = false;
        for (int qi = 0; qi < q_len; ++qi) {
            if (s_q_k_end[qi] > s_q_k_start[qi]) {
                if (!any_keys) {
                    group_k_start = s_q_k_start[qi];
                    group_k_end = s_q_k_end[qi];
                    any_keys = true;
                } else {
                    group_k_start = std::min(group_k_start, s_q_k_start[qi]);
                    group_k_end = std::max(group_k_end, s_q_k_end[qi]);
                }
            }
        }
        int32_t num_keys = std::max(0, group_k_end - group_k_start);
        int32_t num_tiles = (num_keys + BN - 1) / BN;

        for (int kv_head = 0; kv_head < KV_HEADS; ++kv_head) {
            for (int split = 0; split < eff_splits; ++split) {
                int32_t tile_start = is_swa ? 0 : static_cast<int32_t>((static_cast<int64_t>(split) * num_tiles) / eff_splits);
                int32_t tile_end = is_swa ? num_tiles : static_cast<int32_t>((static_cast<int64_t>(split + 1) * num_tiles) / eff_splits);

                // Per-warp, per-lane o_acc[warp][nt][lane][4]
                float o_acc[NUM_WARPS][4][32][4];
                std::memset(o_acc, 0, sizeof(o_acc));

                float s_row_max[16];
                float s_row_norm[16];
                float s_alpha[16];
                float s_r[BM_ROWS][D_REL];
                uint16_t s_p[16][P_STRIDE];
                float s_scores[NUM_WARPS][BM_ROWS][BN];
                std::memset(s_p, 0, sizeof(s_p));
                std::memset(s_r, 0, sizeof(s_r));

                for (int rg = 0; rg < 16; ++rg) {
                    s_row_max[rg] = -std::numeric_limits<float>::infinity();
                    s_row_norm[rg] = 0.0f;
                    s_alpha[rg] = 0.0f;
                }
                for (int rg = 0; rg < active_rows; ++rg) {
                    int qi = rg / GQA;
                    int head = kv_head * GQA + (rg % GQA);
                    int32_t row = q_start + qi;
                    if (is_swa || split == 0) {
                        s_row_max[rg] = bf16_to_float(sinks[static_cast<int64_t>(row) * HEADS + head]) * LOG2E;
                        s_row_norm[rg] = 1.0f;
                    }
                    for (int d = 0; d < D_REL; ++d) {
                        s_r[rg][d] = bf16_to_float(r[(static_cast<int64_t>(row) * HEADS + head) * D_REL + d]);
                    }
                }

                if (tile_start < tile_end) {
                    // Load q_reg[warp][kt][lane][4] identically to inkling_rel_attn_bm5_impl
                    uint32_t q_reg[NUM_WARPS][2][32][4];
                    for (int w = 0; w < NUM_WARPS; ++w) {
                        for (int lane = 0; lane < 32; ++lane) {
                            int g_id = lane >> 2;
                            int tid_g = lane & 3;
                            int r0 = g_id;
                            int r1 = g_id + 8;
                            bool has_r0 = (r0 < active_rows);
                            bool has_r1 = (r1 < active_rows);
                            int64_t q_row0_base = has_r0 ? ((static_cast<int64_t>(q_start + (r0 / GQA)) * HEADS + (kv_head * GQA + (r0 % GQA))) * D) : 0;
                            int64_t q_row1_base = has_r1 ? ((static_cast<int64_t>(q_start + (r1 / GQA)) * HEADS + (kv_head * GQA + (r1 % GQA))) * D) : 0;
                            for (int kt = 0; kt < 2; ++kt) {
                                int k_col0 = w * D_PER_WARP + kt * 16 + 2 * tid_g;
                                int k_col1 = k_col0 + 8;
                                q_reg[w][kt][lane][0] = has_r0 ? pack_bf162(q[q_row0_base + k_col0], q[q_row0_base + k_col0 + 1]) : 0u;
                                q_reg[w][kt][lane][1] = has_r1 ? pack_bf162(q[q_row1_base + k_col0], q[q_row1_base + k_col0 + 1]) : 0u;
                                q_reg[w][kt][lane][2] = has_r0 ? pack_bf162(q[q_row0_base + k_col1], q[q_row0_base + k_col1 + 1]) : 0u;
                                q_reg[w][kt][lane][3] = has_r1 ? pack_bf162(q[q_row1_base + k_col1], q[q_row1_base + k_col1 + 1]) : 0u;
                            }
                        }
                    }

                    uint16_t s_k[BN * D];
                    uint16_t s_v[BN * D];
                    for (int32_t tile = tile_start; tile < tile_end; ++tile) {
                        int32_t tile_k0 = group_k_start + tile * BN;
                        std::memset(s_k, 0, sizeof(s_k));
                        std::memset(s_v, 0, sizeof(s_v));
                        for (int r_i = 0; r_i < BN; ++r_i) {
                            int32_t k_pos = tile_k0 + r_i;
                            if (slot >= 0 && k_pos >= group_k_start && k_pos < group_k_end) {
                                int32_t cpos = is_swa ? (k_pos % stride) : k_pos;
                                if (cpos >= 0 && cpos < stride) {
                                    int64_t base = ((static_cast<int64_t>(slot) * stride + cpos) * KV_HEADS + kv_head) * D;
                                    for (int d = 0; d < D; ++d) {
                                        int sc = swiz_col_d128(r_i, d);
                                        s_k[r_i * D + sc] = k_cache[base + d];
                                        s_v[r_i * D + sc] = v_cache[base + d];
                                    }
                                }
                            }
                        }

                        // 1. Q @ K^T via exact ldmatrix_x4 + mma_m16n8k16_bf16
                        for (int w = 0; w < NUM_WARPS; ++w) {
                            float s_acc[4][32][4];
                            std::memset(s_acc, 0, sizeof(s_acc));
                            for (int kt = 0; kt < 2; ++kt) {
                                int d_chunk_base = (w * D_PER_WARP + kt * 16) >> 3;
                                for (int nt_pair = 0; nt_pair < 2; ++nt_pair) {
                                    const uint16_t* k_addr[32];
                                    for (int lane = 0; lane < 32; ++lane) {
                                        int ld_mat = lane >> 3;
                                        int ld_row = lane & 7;
                                        int k_chunk = d_chunk_base + (ld_mat & 1);
                                        int k_row = nt_pair * 16 + ((ld_mat >> 1) * 8) + ld_row;
                                        int swiz_chunk = k_chunk ^ (k_row & 7);
                                        k_addr[lane] = s_k + k_row * D + swiz_chunk * 8;
                                    }
                                    uint32_t b0_0[32], b1_0[32], b0_1[32], b1_1[32];
                                    ldmatrix_x4_sim(k_addr, b0_0, b1_0, b0_1, b1_1);
                                    mma_m16n8k16_bf16_sim(s_acc[nt_pair * 2 + 0], q_reg[w][kt], b0_0, b1_0);
                                    mma_m16n8k16_bf16_sim(s_acc[nt_pair * 2 + 1], q_reg[w][kt], b0_1, b1_1);
                                }
                            }
                            for (int lane = 0; lane < 32; ++lane) {
                                int g_id = lane >> 2;
                                int tid_g = lane & 3;
                                int r0 = g_id;
                                int r1 = g_id + 8;
                                for (int nt = 0; nt < 4; ++nt) {
                                    int col_pair = nt * 4 + tid_g;
                                    if (r0 < active_rows) {
                                        int swiz0 = col_pair ^ ((r0 & 3) << 2);
                                        s_scores[w][r0][swiz0 * 2] = s_acc[nt][lane][0];
                                        s_scores[w][r0][swiz0 * 2 + 1] = s_acc[nt][lane][1];
                                    }
                                    if (r1 < active_rows) {
                                        int swiz1 = col_pair ^ ((r1 & 3) << 2);
                                        s_scores[w][r1][swiz1 * 2] = s_acc[nt][lane][2];
                                        s_scores[w][r1][swiz1 * 2 + 1] = s_acc[nt][lane][3];
                                    }
                                }
                            }
                        }

                        // 2. Softmax across active_rows (warp-striped rg = w + 4 * slot_w)
                        for (int rg = 0; rg < active_rows; ++rg) {
                            int qi = rg / GQA;
                            int32_t q_pos = s_q_pos[qi];
                            int32_t q_ks = s_q_k_start[qi];
                            int32_t q_ke = s_q_k_end[qi];
                            int32_t tile_dist_min = q_pos - (tile_k0 + BN - 1);
                            int32_t tile_dist_max = q_pos - tile_k0;
                            bool tile_has_rel = (eff_rel_extent > 0) && (tile_dist_min < eff_rel_extent) && (tile_dist_max >= 0);

                            float scores[BN];
                            float tile_max = -std::numeric_limits<float>::infinity();
                            for (int lane = 0; lane < BN; ++lane) {
                                int32_t k_pos = tile_k0 + lane;
                                bool valid_col = (k_pos >= q_ks) && (k_pos < q_ke);
                                int col_pair = lane >> 1;
                                int col_sub = lane & 1;
                                int swiz_c = ((col_pair ^ ((rg & 3) << 2)) << 1) | col_sub;
                                float dot = (s_scores[0][rg][swiz_c] + s_scores[1][rg][swiz_c]) +
                                            (s_scores[2][rg][swiz_c] + s_scores[3][rg][swiz_c]);
                                float rel_bias = 0.0f;
                                if (tile_has_rel) {
                                    int32_t dist = q_pos - k_pos;
                                    if (valid_col && dist >= 0 && dist < eff_rel_extent) {
                                        float racc = 0.0f;
                                        for (int d = 0; d < D_REL; ++d) {
                                            racc += s_r[rg][d] * bf16_to_float(rel_proj[static_cast<int64_t>(d) * eff_rel_extent + dist]);
                                        }
                                        rel_bias = bf16_round_f32(racc);
                                    }
                                }
                                scores[lane] = valid_col ? ((dot * scale + rel_bias) * LOG2E) : -std::numeric_limits<float>::infinity();
                                tile_max = std::fmax(tile_max, scores[lane]);
                            }
                            float next_max = std::fmax(s_row_max[rg], tile_max);
                            bool finite_max = std::isfinite(next_max);
                            float alpha = (s_row_norm[rg] > 0.0f && finite_max) ? std::exp2(s_row_max[rg] - next_max) : 0.0f;
                            float tile_sum = 0.0f;
                            for (int lane = 0; lane < BN; ++lane) {
                                int32_t k_pos = tile_k0 + lane;
                                bool valid_col = (k_pos >= q_ks) && (k_pos < q_ke);
                                float p = (valid_col && finite_max) ? std::exp2(scores[lane] - next_max) : 0.0f;
                                tile_sum += p;
                                s_p[rg][lane] = float_to_bf16_rn(p);
                            }
                            s_row_norm[rg] = s_row_norm[rg] * alpha + tile_sum;
                            s_row_max[rg] = next_max;
                            s_alpha[rg] = alpha;
                        }

                        // 3. Rescale O + P @ V via exact ldmatrix_x4 + ldmatrix_x4_trans + mma_m16n8k16_bf16
                        for (int w = 0; w < NUM_WARPS; ++w) {
                            for (int lane = 0; lane < 32; ++lane) {
                                int r0 = lane >> 2;
                                int r1 = r0 + 8;
                                float a0 = (r0 < active_rows) ? s_alpha[r0] : 0.0f;
                                float a1 = (r1 < active_rows) ? s_alpha[r1] : 0.0f;
                                for (int nt = 0; nt < 4; ++nt) {
                                    o_acc[w][nt][lane][0] *= a0;
                                    o_acc[w][nt][lane][1] *= a0;
                                    o_acc[w][nt][lane][2] *= a1;
                                    o_acc[w][nt][lane][3] *= a1;
                                }
                            }
                            for (int kt = 0; kt < 2; ++kt) {
                                int k0 = kt * 16;
                                const uint16_t* p_addr[32];
                                for (int lane = 0; lane < 32; ++lane) {
                                    int ld_mat = lane >> 3;
                                    int ld_row = lane & 7;
                                    int p_row = (ld_mat & 1) * 8 + ld_row;
                                    int p_col = k0 + ((ld_mat >> 1) * 8);
                                    p_addr[lane] = &s_p[p_row][p_col];
                                }
                                uint32_t pr0[32], pr1[32], pr2[32], pr3[32];
                                ldmatrix_x4_sim(p_addr, pr0, pr1, pr2, pr3);
                                uint32_t p_reg[32][4];
                                for (int lane = 0; lane < 32; ++lane) {
                                    p_reg[lane][0] = pr0[lane];
                                    p_reg[lane][1] = pr1[lane];
                                    p_reg[lane][2] = pr2[lane];
                                    p_reg[lane][3] = pr3[lane];
                                }

                                for (int nt_pair = 0; nt_pair < 2; ++nt_pair) {
                                    int d_chunk_base = (w * D_PER_WARP + nt_pair * 16) >> 3;
                                    const uint16_t* v_addr[32];
                                    for (int lane = 0; lane < 32; ++lane) {
                                        int ld_mat = lane >> 3;
                                        int ld_row = lane & 7;
                                        int v_row = k0 + (ld_mat & 1) * 8 + ld_row;
                                        int v_chunk = d_chunk_base + (ld_mat >> 1);
                                        int swiz_chunk = v_chunk ^ (v_row & 7);
                                        v_addr[lane] = s_v + v_row * D + swiz_chunk * 8;
                                    }
                                    uint32_t vb0_0[32], vb1_0[32], vb0_1[32], vb1_1[32];
                                    ldmatrix_x4_trans_sim(v_addr, vb0_0, vb1_0, vb0_1, vb1_1);
                                    mma_m16n8k16_bf16_sim(o_acc[w][nt_pair * 2 + 0], p_reg, vb0_0, vb1_0);
                                    mma_m16n8k16_bf16_sim(o_acc[w][nt_pair * 2 + 1], p_reg, vb0_1, vb1_1);
                                }
                            }
                        }
                    }
                }

                // Epilogue: unpack exact MMA D-fragment layout from (w, nt, lane)
                for (int w = 0; w < NUM_WARPS; ++w) {
                    for (int lane = 0; lane < 32; ++lane) {
                        int r0 = lane >> 2;
                        int r1 = r0 + 8;
                        int tid_g = lane & 3;
                        if (is_swa) {
                            if (r0 < active_rows) {
                                int head0 = kv_head * GQA + (r0 % GQA);
                                int32_t row0 = q_start + (r0 / GQA);
                                float inv_l0 = (s_row_norm[r0] > 0.0f) ? (1.0f / std::fmax(s_row_norm[r0], NORM_FLOOR)) : 0.0f;
                                int64_t out_row0 = (static_cast<int64_t>(row0) * HEADS + head0) * D;
                                for (int nt = 0; nt < 4; ++nt) {
                                    int d = w * D_PER_WARP + nt * 8 + 2 * tid_g;
                                    out[out_row0 + d] = float_to_bf16_rn(bf16_round_f32(o_acc[w][nt][lane][0] * inv_l0) * sigmoid_f32(bf16_to_float(gate[out_row0 + d])));
                                    out[out_row0 + d + 1] = float_to_bf16_rn(bf16_round_f32(o_acc[w][nt][lane][1] * inv_l0) * sigmoid_f32(bf16_to_float(gate[out_row0 + d + 1])));
                                }
                            }
                            if (r1 < active_rows) {
                                int head1 = kv_head * GQA + (r1 % GQA);
                                int32_t row1 = q_start + (r1 / GQA);
                                float inv_l1 = (s_row_norm[r1] > 0.0f) ? (1.0f / std::fmax(s_row_norm[r1], NORM_FLOOR)) : 0.0f;
                                int64_t out_row1 = (static_cast<int64_t>(row1) * HEADS + head1) * D;
                                for (int nt = 0; nt < 4; ++nt) {
                                    int d = w * D_PER_WARP + nt * 8 + 2 * tid_g;
                                    out[out_row1 + d] = float_to_bf16_rn(bf16_round_f32(o_acc[w][nt][lane][2] * inv_l1) * sigmoid_f32(bf16_to_float(gate[out_row1 + d])));
                                    out[out_row1 + d + 1] = float_to_bf16_rn(bf16_round_f32(o_acc[w][nt][lane][3] * inv_l1) * sigmoid_f32(bf16_to_float(gate[out_row1 + d + 1])));
                                }
                            }
                        } else {
                            if (r0 < active_rows) {
                                int head0 = kv_head * GQA + (r0 % GQA);
                                int32_t row0 = q_start + (r0 / GQA);
                                int64_t p_row0 = ((static_cast<int64_t>(row0) * eff_splits + split) * HEADS + head0) * D;
                                for (int nt = 0; nt < 4; ++nt) {
                                    int d = w * D_PER_WARP + nt * 8 + 2 * tid_g;
                                    partial_o[p_row0 + d] = o_acc[w][nt][lane][0];
                                    partial_o[p_row0 + d + 1] = o_acc[w][nt][lane][1];
                                }
                            }
                            if (r1 < active_rows) {
                                int head1 = kv_head * GQA + (r1 % GQA);
                                int32_t row1 = q_start + (r1 / GQA);
                                int64_t p_row1 = ((static_cast<int64_t>(row1) * eff_splits + split) * HEADS + head1) * D;
                                for (int nt = 0; nt < 4; ++nt) {
                                    int d = w * D_PER_WARP + nt * 8 + 2 * tid_g;
                                    partial_o[p_row1 + d] = o_acc[w][nt][lane][2];
                                    partial_o[p_row1 + d + 1] = o_acc[w][nt][lane][3];
                                }
                            }
                        }
                    }
                }
                if (!is_swa) {
                    for (int rg = 0; rg < active_rows; ++rg) {
                        int head = kv_head * GQA + (rg % GQA);
                        int32_t row = q_start + (rg / GQA);
                        int64_t p_idx = (static_cast<int64_t>(row) * eff_splits + split) * HEADS + head;
                        float norm = s_row_norm[rg];
                        float m_log2 = s_row_max[rg];
                        partial_m[p_idx] = (norm > 0.0f && std::isfinite(m_log2)) ? (m_log2 * LN2) : -std::numeric_limits<float>::infinity();
                        partial_l[p_idx] = norm;
                    }
                }
            }
        }
    }

    if (!is_swa) {
        // Exact inkling_global_attn_merge_cuda consumer over the shared partial_O/m/l buffers
        for (int row = 0; row < M; ++row) {
            for (int head = 0; head < HEADS; ++head) {
                float m_global = -std::numeric_limits<float>::infinity();
                for (int s = 0; s < eff_splits; ++s) {
                    int64_t idx = (static_cast<int64_t>(row) * eff_splits + s) * HEADS + head;
                    if (partial_l[idx] > 0.0f && partial_m[idx] > m_global) {
                        m_global = partial_m[idx];
                    }
                }
                float acc[D];
                std::memset(acc, 0, sizeof(acc));
                float l_global = 0.0f;
                if (std::isfinite(m_global)) {
                    for (int s = 0; s < eff_splits; ++s) {
                        int64_t idx = (static_cast<int64_t>(row) * eff_splits + s) * HEADS + head;
                        float l_s = partial_l[idx];
                        if (l_s > 0.0f) {
                            float w = std::exp(partial_m[idx] - m_global);
                            l_global += l_s * w;
                            for (int d = 0; d < D; ++d) {
                                acc[d] += partial_o[idx * D + d] * w;
                            }
                        }
                    }
                }
                float inv_l = (l_global > 0.0f) ? (1.0f / std::fmax(l_global, NORM_FLOOR)) : 0.0f;
                int64_t out_row = (static_cast<int64_t>(row) * HEADS + head) * D;
                for (int d = 0; d < D; ++d) {
                    float ob = bf16_round_f32(acc[d] * inv_l);
                    float gv = bf16_to_float(gate[out_row + d]);
                    out[out_row + d] = float_to_bf16_rn(ob * sigmoid_f32(gv));
                }
            }
        }
    }

    write_bin(dir + "/out.bin", out);
}

void rmsnorm_neox_rope_row(const uint16_t* src, const uint16_t* w, int32_t pos,
                           float rope_theta, float eps, uint16_t* dst) {
    float sq = 0.0f;
    for (int d = 0; d < D; ++d) {
        float x = bf16_to_float(src[d]);
        sq += x * x;
    }
    float inv_rms = 1.0f / std::sqrt(sq * (1.0f / static_cast<float>(D)) + eps);
    float normed[D];
    for (int d = 0; d < D; ++d) {
        normed[d] = bf16_round_f32(bf16_to_float(src[d]) * inv_rms * bf16_to_float(w[d]));
    }
    for (int i = 0; i < D / 2; ++i) {
        float exponent = static_cast<float>(i) * (2.0f / static_cast<float>(D));
        float inv_freq = 1.0f / std::pow(rope_theta, exponent);
        float angle = static_cast<float>(pos) * inv_freq;
        float c = std::cos(angle);
        float s = std::sin(angle);
        float x0 = normed[i];
        float x1 = normed[i + D / 2];
        dst[i] = float_to_bf16_rn(x0 * c - x1 * s);
        dst[i + D / 2] = float_to_bf16_rn(x0 * s + x1 * c);
    }
}

void run_dspark(const std::string& dir,
                int B, int m_ctx, int num_slots, int stride, int sliding_window,
                int is_sliding, int block_len, float rope_theta, float eps, float scale) {
    auto k_ctx_in = read_bin<uint16_t>(dir + "/k_ctx_in.bin");
    auto v_ctx_in = read_bin<uint16_t>(dir + "/v_ctx_in.bin");
    auto k_norm_ctx_w = read_bin<uint16_t>(dir + "/k_norm_ctx_w.bin");
    auto ctx_slots = read_bin<int32_t>(dir + "/ctx_slot_ids.bin");
    auto ctx_pos = read_bin<int32_t>(dir + "/ctx_positions.bin");

    auto q_in = read_bin<uint16_t>(dir + "/q_in.bin");
    auto bk_in = read_bin<uint16_t>(dir + "/block_k_in.bin");
    auto bv_in = read_bin<uint16_t>(dir + "/block_v_in.bin");
    auto q_norm_w = read_bin<uint16_t>(dir + "/q_norm_w.bin");
    auto k_norm_w = read_bin<uint16_t>(dir + "/k_norm_w.bin");
    auto req_slots = read_bin<int32_t>(dir + "/req_slot_ids.bin");
    auto ctx_kv_lens = read_bin<int32_t>(dir + "/ctx_kv_lens.bin");

    std::vector<uint16_t> k_cache(static_cast<size_t>(num_slots) * stride * KV_HEADS * D, 0);
    std::vector<uint16_t> v_cache(static_cast<size_t>(num_slots) * stride * KV_HEADS * D, 0);

    // 1. dspark_ctx_kv_rope_cache_cuda
    for (int tok = 0; tok < m_ctx; ++tok) {
        int32_t slot = ctx_slots[tok];
        int32_t pos = ctx_pos[tok];
        if (slot < 0 || pos < 0) continue;
        int32_t cpos = is_sliding ? (pos % sliding_window) : pos;
        if (cpos < 0 || cpos >= stride) continue;
        for (int kh = 0; kh < KV_HEADS; ++kh) {
            int64_t src = (static_cast<int64_t>(tok) * KV_HEADS + kh) * D;
            int64_t dst = ((static_cast<int64_t>(slot) * stride + cpos) * KV_HEADS + kh) * D;
            rmsnorm_neox_rope_row(&k_ctx_in[src], k_norm_ctx_w.data(), pos, rope_theta, eps, &k_cache[dst]);
            std::memcpy(&v_cache[dst], &v_ctx_in[src], D * sizeof(uint16_t));
        }
    }

    // 2. dspark_bidir_block_attn_cuda
    std::vector<uint16_t> out(static_cast<size_t>(B) * block_len * HEADS * D, 0);
    for (int req = 0; req < B; ++req) {
        int32_t slot = req_slots[req];
        int32_t block_offset = std::max(0, ctx_kv_lens[req]);
        int32_t k_start = 0, k_end = 0;
        if (slot >= 0 && block_offset > 0 && stride > 0) {
            if (is_sliding) {
                k_end = block_offset;
                k_start = (k_end > sliding_window) ? (k_end - sliding_window) : 0;
            } else {
                k_end = std::min(block_offset, stride);
                k_start = 0;
            }
        }
        int32_t num_ctx_keys = std::max(0, k_end - k_start);
        int32_t num_ctx_tiles = (num_ctx_keys + BN - 1) / BN;

        for (int kv_head = 0; kv_head < KV_HEADS; ++kv_head) {
            // Prepare normed+roped Q [block_len, GQA, D] and block_k [block_len, D]
            std::vector<uint16_t> q_roped(block_len * GQA * D, 0);
            std::vector<uint16_t> bk_roped(block_len * D, 0);
            for (int t = 0; t < block_len; ++t) {
                for (int g = 0; g < GQA; ++g) {
                    int head = kv_head * GQA + g;
                    int64_t q_off = ((static_cast<int64_t>(req) * block_len + t) * HEADS + head) * D;
                    rmsnorm_neox_rope_row(&q_in[q_off], q_norm_w.data(), block_offset + t,
                                          rope_theta, eps, &q_roped[(t * GQA + g) * D]);
                }
                int64_t bk_off = ((static_cast<int64_t>(req) * block_len + t) * KV_HEADS + kv_head) * D;
                rmsnorm_neox_rope_row(&bk_in[bk_off], k_norm_w.data(), block_offset + t,
                                      rope_theta, eps, &bk_roped[t * D]);
            }

            std::vector<float> row_max(block_len * GQA, -std::numeric_limits<float>::infinity());
            std::vector<float> row_norm(block_len * GQA, 0.0f);
            std::vector<float> o_acc(block_len * GQA * D, 0.0f);

            auto process_tile = [&](const uint16_t* s_k, const uint16_t* s_v, int valid_count) {
                for (int r_idx = 0; r_idx < block_len * GQA; ++r_idx) {
                    float scores[BN];
                    float tile_max = -std::numeric_limits<float>::infinity();
                    for (int j = 0; j < BN; ++j) {
                        if (j >= valid_count) {
                            scores[j] = -std::numeric_limits<float>::infinity();
                            continue;
                        }
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) {
                            dot += bf16_to_float(q_roped[r_idx * D + d]) *
                                   bf16_to_float(s_k[j * D + swiz_col_d128(j, d)]);
                        }
                        scores[j] = dot * scale * LOG2E;
                        tile_max = std::fmax(tile_max, scores[j]);
                    }
                    float next_max = std::fmax(row_max[r_idx], tile_max);
                    bool finite_max = std::isfinite(next_max);
                    float alpha = (row_norm[r_idx] > 0.0f && finite_max)
                                      ? std::exp2(row_max[r_idx] - next_max)
                                      : 0.0f;
                    float probs_bf16[BN];
                    float tile_sum = 0.0f;
                    for (int j = 0; j < BN; ++j) {
                        float p = (j < valid_count && finite_max) ? std::exp2(scores[j] - next_max) : 0.0f;
                        tile_sum += p;
                        probs_bf16[j] = bf16_round_f32(p);
                    }
                    row_norm[r_idx] = row_norm[r_idx] * alpha + tile_sum;
                    row_max[r_idx] = next_max;
                    for (int d = 0; d < D; ++d) {
                        float acc = o_acc[r_idx * D + d] * alpha;
                        for (int j = 0; j < BN; ++j) {
                            acc += probs_bf16[j] * bf16_to_float(s_v[j * D + swiz_col_d128(j, d)]);
                        }
                        o_acc[r_idx * D + d] = acc;
                    }
                }
            };

            uint16_t s_k[BN * D];
            uint16_t s_v[BN * D];
            for (int32_t tile = 0; tile < num_ctx_tiles; ++tile) {
                int32_t tile_k0 = k_start + tile * BN;
                int32_t valid_count = std::min(BN, k_end - tile_k0);
                std::memset(s_k, 0, sizeof(s_k));
                std::memset(s_v, 0, sizeof(s_v));
                for (int r_i = 0; r_i < valid_count; ++r_i) {
                    int32_t k_pos = tile_k0 + r_i;
                    int32_t cpos = is_sliding ? (k_pos % sliding_window) : k_pos;
                    int64_t base = ((static_cast<int64_t>(slot) * stride + cpos) * KV_HEADS + kv_head) * D;
                    for (int d = 0; d < D; ++d) {
                        int sc = swiz_col_d128(r_i, d);
                        s_k[r_i * D + sc] = k_cache[base + d];
                        s_v[r_i * D + sc] = v_cache[base + d];
                    }
                }
                process_tile(s_k, s_v, valid_count);
            }

            // Final block KV tile (bidirectional, unmasked)
            std::memset(s_k, 0, sizeof(s_k));
            std::memset(s_v, 0, sizeof(s_v));
            for (int t = 0; t < block_len; ++t) {
                int64_t bv_off = ((static_cast<int64_t>(req) * block_len + t) * KV_HEADS + kv_head) * D;
                for (int d = 0; d < D; ++d) {
                    int sc = swiz_col_d128(t, d);
                    s_k[t * D + sc] = bk_roped[t * D + d];
                    s_v[t * D + sc] = bv_in[bv_off + d];
                }
            }
            process_tile(s_k, s_v, block_len);

            for (int t = 0; t < block_len; ++t) {
                for (int g = 0; g < GQA; ++g) {
                    int r_idx = t * GQA + g;
                    int head = kv_head * GQA + g;
                    float inv_l = (row_norm[r_idx] > 0.0f) ? (1.0f / std::fmax(row_norm[r_idx], NORM_FLOOR)) : 0.0f;
                    int64_t out_off = ((static_cast<int64_t>(req) * block_len + t) * HEADS + head) * D;
                    for (int d = 0; d < D; ++d) {
                        out[out_off + d] = float_to_bf16_rn(o_acc[r_idx * D + d] * inv_l);
                    }
                }
            }
        }
    }

    write_bin(dir + "/k_cache_out.bin", k_cache);
    write_bin(dir + "/v_cache_out.bin", v_cache);
    write_bin(dir + "/out.bin", out);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    std::string mode = argv[1];
    std::string dir = argv[2];
    if (mode == "qkv_prep") {
        run_qkv_prep(
            dir,
            std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]),
            std::stoi(argv[6]), std::stoi(argv[7]), std::stoi(argv[8]),
            std::stof(argv[9]), std::stof(argv[10]), std::stof(argv[11]),
            std::stof(argv[12]), std::stoi(argv[13])
        );
    } else if (mode == "inkling_attn") {
        run_inkling_attn(
            dir,
            std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]),
            std::stoi(argv[6]), std::stoi(argv[7]), std::stoi(argv[8]),
            std::stof(argv[9])
        );
    } else if (mode == "inkling_attn_bm5") {
        run_inkling_attn_bm5(
            dir,
            std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]),
            std::stoi(argv[6]), std::stoi(argv[7]), std::stoi(argv[8]),
            std::stoi(argv[9]), std::stof(argv[10])
        );
    } else if (mode == "dspark") {
        run_dspark(
            dir,
            std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]),
            std::stoi(argv[6]), std::stoi(argv[7]), std::stoi(argv[8]),
            std::stoi(argv[9]), std::stof(argv[10]), std::stof(argv[11]),
            std::stof(argv[12])
        );
    } else {
        std::cerr << "unknown mode: " << mode << "\n";
        return 2;
    }
    return 0;
}
"""


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    rounded = bf16_round(arr)
    return (np.ascontiguousarray(rounded, dtype=np.float32).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_f32(raw: np.ndarray) -> np.ndarray:
    return (np.asarray(raw, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _max_bf16_ulp(a: np.ndarray, b: np.ndarray) -> int:
    """Maximum BF16 ULP distance between two BF16-rounded float32 arrays."""
    ua = _f32_to_bf16_u16(a).astype(np.int32)
    ub = _f32_to_bf16_u16(b).astype(np.int32)
    # Map IEEE sign-magnitude uint16 to signed monotonic order (handles -0 == +0).
    def _ordered(u: np.ndarray) -> np.ndarray:
        return np.where((u & 0x8000) != 0, 0x8000 - u, u)

    return int(np.max(np.abs(_ordered(ua) - _ordered(ub))))


def _validate_grid_grammar(grid_str: str) -> None:
    """Mirror `runtime/src/executor/grid.rs::Grid::parse` grammar check."""
    text = grid_str.strip()
    if not (text.startswith("(") and text.endswith(")")):
        raise AssertionError(f"grid must be parenthesized 3-tuple: {grid_str}")
    parts = [p.strip() for p in text[1:-1].split(",")]
    if len(parts) != 3:
        raise AssertionError(f"grid must have 3 dims: {grid_str}")
    token_re = re.compile(r"^(?:[MBN]|[1-9]\d*)(?:\s*\*\s*(?:[MBN]|[1-9]\d*))*$")
    for p in parts:
        if not token_re.match(p):
            raise AssertionError(f"invalid grid dim expression '{p}' in {grid_str}")


# Run the CUDA entry points on the host by replacing the PTX instructions with the
# existing fragment simulators. A warp runs until a CTA barrier. Copies complete
# immediately, so this checks addressing, math and barrier participation, not DMA timing.
BM20_HOST_INTRINSICS = r"""
uintptr_t shared_base;

uint32_t smem_u32(const void* p) {
    const auto addr = reinterpret_cast<uintptr_t>(p);
    if (!shared_base) shared_base = addr & ~uintptr_t(UINT32_MAX);
    assert(addr >= shared_base && addr - shared_base <= UINT32_MAX);
    return static_cast<uint32_t>(addr - shared_base);
}

void cp_async_cg_16_zfill(uint32_t dst, const void* src, bool valid) {
    void* ptr = reinterpret_cast<void*>(shared_base + dst);
    if (valid) std::memcpy(ptr, src, 16);
    else std::memset(ptr, 0, 16);
}
void cp_async_commit() {}
template<int N> void cp_async_wait() {}

enum class Stop { load, load_trans, mma, shuffle, warp_barrier, barrier, done };
ucontext_t scheduler, lanes[256];
char stacks[256][32768];
Stop stopped;
void pause_lane(Stop reason) {
    stopped = reason;
    swapcontext(&lanes[threadIdx.x], &scheduler);
}
void __syncthreads() { pause_lane(Stop::barrier); }
void __syncwarp() { pause_lane(Stop::warp_barrier); }

uint16_t reference_rel_bias(const __nv_bfloat16* r, const __nv_bfloat16* proj,
                            int extent, int64_t dist) {
    if (dist < 0 || dist >= extent) return 0;
    double sum = 0;
    for (int d = 0; d < D_REL; ++d) {
        sum += double(__bfloat162float(r[d])) * __bfloat162float(proj[d * extent + dist]);
    }
    return __float2bfloat16_rn(static_cast<float>(sum)).raw;
}

template<bool Trans>
void load_matrix(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t addr) {
    static const uint16_t* addrs[32];
    static uint32_t regs[4][32];
    const int lane = threadIdx.x % 32;
    addrs[lane] = reinterpret_cast<const uint16_t*>(shared_base + addr);
    if (lane == 31) {
        (Trans ? ::ldmatrix_x4_trans_sim : ::ldmatrix_x4_sim)(addrs, regs[0], regs[1], regs[2], regs[3]);
    }
    pause_lane(Trans ? Stop::load_trans : Stop::load);
    a = regs[0][lane]; b = regs[1][lane]; c = regs[2][lane]; d = regs[3][lane];
}
#define ldmatrix_x4 load_matrix<false>
#define ldmatrix_x4_trans load_matrix<true>

void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    static float accum[32][4];
    static uint32_t left[32][4], right0[32], right1[32];
    const int lane = threadIdx.x % 32;
    std::memcpy(accum[lane], d, sizeof(d));
    std::memcpy(left[lane], a, sizeof(a));
    right0[lane] = b0;
    right1[lane] = b1;
    if (lane == 31) ::mma_m16n8k16_bf16_sim(accum, left, right0, right1);
    pause_lane(Stop::mma);
    std::memcpy(d, accum[lane], sizeof(d));
}

float __shfl_xor_sync(unsigned mask, float value, int offset) {
    assert(mask == UINT32_MAX);
    static float input[32], result[32];
    const int lane = threadIdx.x % 32;
    input[lane] = value;
    if (lane == 31) {
        for (int i = 0; i < 32; ++i) result[i] = input[i ^ offset];
    }
    pause_lane(Stop::shuffle);
    return result[lane];
}

template <typename T>
T __shfl_sync(unsigned mask, T value, int src_lane) {
    assert(mask == UINT32_MAX);
    static T input[32], result;
    const int lane = threadIdx.x % 32;
    input[lane] = value;
    if (lane == 31) result = input[src_lane];
    pause_lane(Stop::shuffle);
    return result;
}

std::function<void()> kernel;
void run_lane() { kernel(); stopped = Stop::done; }
void run_block(std::function<void()> fn, unsigned threads = 128) {
    kernel = std::move(fn);
    blockDim.x = threads;
    for (unsigned i = 0; i < threads; ++i) {
        getcontext(&lanes[i]);
        lanes[i].uc_stack.ss_sp = stacks[i];
        lanes[i].uc_stack.ss_size = sizeof(stacks[i]);
        lanes[i].uc_stack.ss_flags = 0;
        lanes[i].uc_link = &scheduler;
        makecontext(&lanes[i], run_lane, 0);
    }
    Stop block_stop = Stop::barrier;
    do {
        for (unsigned warp = 0; warp < threads / 32; ++warp) {
            Stop warp_stop = Stop::barrier;
            do {
                for (unsigned lane = 0; lane < 32; ++lane) {
                    threadIdx.x = warp * 32 + lane;
                    swapcontext(&scheduler, &lanes[threadIdx.x]);
                    if (lane == 0) warp_stop = stopped;
                    else assert(stopped == warp_stop);
                }
            } while (warp_stop != Stop::barrier && warp_stop != Stop::done);
            if (warp == 0) block_stop = warp_stop;
            else assert(warp_stop == block_stop);
        }
    } while (block_stop != Stop::done);
}
"""

BM20_HOST_MAIN = r"""
dim3_stub threadIdx{}, blockIdx{}, blockDim{128, 1, 1}, gridDim{};

void merge_outputs(const std::vector<float>& o, const std::vector<float>& m,
                   const std::vector<float>& l, const std::vector<__nv_bfloat16>& gate,
                   std::vector<__nv_bfloat16>& out, int splits, bool fast) {
    for (unsigned row = 0; row < gate.size() / (24 * 128); ++row) {
        for (unsigned head_block = 0; head_block < 6; ++head_block) {
            blockIdx = {row, head_block, 0};
            if (fast) {
                device::run_block([&] { device::inkling_global_attn_merge_fast_cuda(
                    o.data(), m.data(), l.data(), gate.data(), out.data(), splits); });
            } else {
                for (threadIdx.x = 0; threadIdx.x < 128; ++threadIdx.x) {
                    device::inkling_global_attn_merge_cuda(o.data(), m.data(), l.data(), gate.data(), out.data(), splits);
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    using device::run_block;
    assert(argc >= 5 && argc <= 8);
    const std::string dir = argv[1];
    const int mode = std::stoi(argv[2]);
    const bool weighted = mode == 3 || mode == 8;
    const bool tc = mode == 4 || mode == 5;
    const bool swa = mode == 1 || mode == 2 || mode == 7 || tc;
    const bool split_out = mode != 1 && mode != 4;
    const int splits = std::stoi(argv[3]), stride = std::stoi(argv[4]);
    const int width = argc >= 6 ? std::stoi(argv[5]) : 20;
    const int window = argc >= 7 ? std::stoi(argv[6]) : 1024;
    const int rel_extent = argc == 8 ? std::stoi(argv[7]) : (weighted ? window : 1024);
    auto read_bf = [&](const char* name) { return read_bin<__nv_bfloat16>(dir + "/" + name + ".bin"); };
    if (mode == 6) {
        auto o = read_bin<float>(dir + "/o.bin"), m = read_bin<float>(dir + "/m.bin"),
             l = read_bin<float>(dir + "/l.bin");
        auto gate = read_bf("gate");
        std::vector<__nv_bfloat16> legacy(gate.size(), {0x7fc0}), fast = legacy;
        merge_outputs(o, m, l, gate, legacy, splits, false);
        merge_outputs(o, m, l, gate, fast, splits, true);
        write_bin(dir + "/legacy.bin", legacy);
        write_bin(dir + "/fast.bin", fast);
        return 0;
    }
    auto q = read_bf("q"), r = read_bf("r"), proj = read_bf("rel_proj"), sink = read_bf("sink");
    auto k = read_bf("k"), v = read_bf("v"), gate = read_bf("gate");
    auto slots = read_bin<int>(dir + "/slots.bin"), pos = read_bin<int>(dir + "/pos.bin");
    auto starts = read_bin<int>(dir + "/starts.bin"), lens = read_bin<int>(dir + "/lens.bin");
    gridDim.x = static_cast<unsigned>(starts.size());
    std::vector<__nv_bfloat16> out(q.size(), {0x7fc0});
    std::vector<float> o(q.size() * splits, NAN), m(sink.size() * splits, NAN), l(m.size(), NAN);
    const float scale = 1.0f / std::sqrt(128.0f);
    // A nonzero KV head exercises the actual 24-head and slot strides.
    const unsigned kh = 3;
    for (unsigned grp = 0; grp < starts.size(); ++grp) {
        for (int split = 0; split < splits; ++split) {
            if (swa && split_out) {
                blockIdx = {grp, static_cast<unsigned>(split), kh};
                if (width == 1) {
                    run_block([&] { device::inkling_swa_attn_split_cuda(
                        q.data(), r.data(), proj.data(), sink.data(), k.data(), v.data(), slots.data(),
                        pos.data(), o.data(), m.data(), l.data(), stride, window, 1024, splits, scale); });
                } else {
                    assert(width == 5 || width == 20);
                    auto fn = width == 5 ? device::inkling_swa_prefill_bm5_split_cuda
                             : mode == 7 ? device::inkling_swa_prefill_bm20_split_fast_cuda
                             : tc ? device::inkling_swa_prefill_bm20_tc_split_cuda
                                  : device::inkling_swa_prefill_bm20_split_cuda;
                    run_block([&] { fn(
                        q.data(), r.data(), proj.data(), sink.data(), k.data(), v.data(), slots.data(),
                        pos.data(), starts.data(), lens.data(), o.data(), m.data(), l.data(),
                        stride, window, rel_extent, splits, scale); });
                }
            } else if (swa && width == 1) {
                blockIdx = {grp, kh, 0};
                run_block([&] { device::inkling_swa_attn_cuda(
                    q.data(), r.data(), proj.data(), sink.data(), gate.data(), k.data(), v.data(),
                    slots.data(), pos.data(), out.data(), stride, window, 1024, scale); });
            } else if (swa && width == 5) {
                blockIdx = {grp, kh, 0};
                run_block([&] { device::inkling_swa_prefill_bm5_cuda(
                    q.data(), r.data(), proj.data(), sink.data(), gate.data(), k.data(), v.data(),
                    slots.data(), pos.data(), starts.data(), lens.data(), out.data(),
                    stride, window, 1024, scale); });
            } else if (swa) {
                blockIdx = {grp, kh, 0};
                auto fn = tc ? device::inkling_swa_prefill_bm20_tc_cuda : device::inkling_swa_prefill_bm20_cuda;
                run_block([&] { fn(
                    q.data(), r.data(), proj.data(), sink.data(), gate.data(), k.data(), v.data(),
                    slots.data(), pos.data(), starts.data(), lens.data(), out.data(), stride, window, 1024, scale); });
            } else {
                blockIdx = {grp, static_cast<unsigned>(split), kh};
                assert(width == 20 || width == 80);
                auto fn = mode == 8 ? device::inkling_global_prefill_bm20_fast_cuda
                                   : weighted ? device::inkling_global_prefill_bm20_weighted_cuda
                                   : width == 80 ? device::inkling_global_prefill_bm80_cuda
                                                 : device::inkling_global_prefill_bm20_cuda;
                run_block([&] { fn(
                    q.data(), r.data(), proj.data(), sink.data(), k.data(), v.data(), slots.data(),
                    pos.data(), starts.data(), lens.data(), o.data(), m.data(), l.data(),
                    stride, rel_extent, splits, scale);
                }, width == 80 ? 256 : 128);
                if (weighted && grp == 0 && split == 0 && starts.size() > 1) {
                    assert(std::isnan(l[starts.front() * splits * 24 + kh * 3]));
                    assert(!std::isnan(l[starts.back() * splits * 24 + kh * 3]));
                }
            }
        }
    }
    if (split_out) {
        merge_outputs(o, m, l, gate, out, splits, tc);
        write_bin(dir + "/m.bin", m);
        write_bin(dir + "/l.bin", l);
        write_bin(dir + "/o.bin", o);
    }
    write_bin(dir + "/out.bin", out);
}
"""


class InklingAttnCudaPackTest(unittest.TestCase):
    _host_bin_dir: tempfile.TemporaryDirectory[str] | None = None
    _host_bin: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._host_bin_dir = tempfile.TemporaryDirectory()
        tmp = Path(cls._host_bin_dir.name)
        src = tmp / "host_harness.cpp"
        bin_path = tmp / "host_harness"
        src.write_text(HOST_MATH_HARNESS_CPP, encoding="utf-8")
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-o", str(bin_path), str(src)],
            check=True,
            capture_output=True,
            text=True,
        )
        cls._host_bin = bin_path

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._host_bin_dir is not None:
            cls._host_bin_dir.cleanup()

    def test_build_inkling_attn_cuda_manifest_schema_and_ptxas_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_nvcc = tmp_path / "fake_nvcc.sh"
            qkv_log = tmp_path / "qkv.ptxas"
            rel_log = tmp_path / "rel.ptxas"
            dsp_log = tmp_path / "dsp.ptxas"
            qkv_log.write_text(SAMPLE_PTXAS_BY_CUBIN[inkling_attn_cuda.QKV_PREP_CUBIN], encoding="utf-8")
            rel_log.write_text(SAMPLE_PTXAS_BY_CUBIN[inkling_attn_cuda.REL_ATTN_CUBIN], encoding="utf-8")
            dsp_log.write_text(SAMPLE_PTXAS_BY_CUBIN[inkling_attn_cuda.DSPARK_ATTN_CUBIN], encoding="utf-8")
            fake_nvcc.write_text(
                "#!/bin/sh\n"
                "out=''\n"
                "while [ $# -gt 0 ]; do\n"
                "  if [ \"$1\" = '-o' ]; then out=\"$2\"; shift 2; continue; fi\n"
                "  shift\n"
                "done\n"
                "base=$(basename \"$out\")\n"
                "printf 'FAKE_SM80_CUBIN_%s' \"$base\" > \"$out\"\n"
                "case \"$base\" in\n"
                f"  {inkling_attn_cuda.QKV_PREP_CUBIN}) cat '{qkv_log}' >&2 ;;\n"
                f"  {inkling_attn_cuda.REL_ATTN_CUBIN}) cat '{rel_log}' >&2 ;;\n"
                f"  {inkling_attn_cuda.DSPARK_ATTN_CUBIN}) cat '{dsp_log}' >&2 ;;\n"
                "esac\n",
                encoding="utf-8",
            )
            fake_nvcc.chmod(fake_nvcc.stat().st_mode | stat.S_IEXEC)

            out_dir = tmp_path / "inkling_attn_cuda"
            manifest = inkling_attn_cuda.build_inkling_attn_cuda(out_dir, nvcc=str(fake_nvcc))

            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                manifest["target"],
                {"backend": "cuda", "architecture": 80, "warp_size": 32},
            )
            self.assertEqual(len(manifest["kernels"]), 22)
            expected_names = [
                "inkling_qkv_prep_cuda",
                "inkling_qkv_prep_packed_cuda",
                "inkling_rel_logits_cuda",
                "inkling_swa_attn_cuda",
                "inkling_global_attn_split_cuda",
                "inkling_global_attn_merge_cuda",
                "inkling_global_attn_merge_fast_cuda",
                "inkling_swa_prefill_bm5_cuda",
                "inkling_global_prefill_bm5_cuda",
                "inkling_swa_prefill_bm20_cuda",
                "inkling_global_prefill_bm20_cuda",
                "inkling_swa_prefill_bm20_tc_cuda",
                "inkling_global_prefill_bm20_weighted_cuda",
                inkling_attn_cuda.GLOBAL_BM20_FAST_KERNEL,
                "inkling_global_prefill_bm80_cuda",
                "inkling_swa_attn_split_cuda",
                "inkling_swa_prefill_bm5_split_cuda",
                "inkling_swa_prefill_bm20_split_cuda",
                "inkling_swa_prefill_bm20_tc_split_cuda",
                inkling_attn_cuda.SWA_BM20_FAST_KERNEL,
                "dspark_ctx_kv_rope_cache_cuda",
                "dspark_bidir_block_attn_cuda",
            ]
            self.assertEqual([k["name"] for k in manifest["kernels"]], expected_names)

            kernels = {k["name"]: k for k in manifest["kernels"]}
            for name, (legacy, _) in IK37_KERNELS.items():
                for field in ("arguments", "grid", "constexprs", "cubin", "num_warps", "shared_memory_bytes"):
                    self.assertEqual(kernels[name][field], kernels[legacy][field], (name, field))
            for name, (legacy, _) in IK50_KERNELS.items():
                for field in ("arguments", "grid", "constexprs", "cubin", "num_warps"):
                    self.assertEqual(kernels[name][field], kernels[legacy][field], (name, field))
            for kind in ("swa", "global"):
                bm5 = kernels[f"inkling_{kind}_prefill_bm5_cuda"]
                bm20 = kernels[f"inkling_{kind}_prefill_bm20_cuda"]
                self.assertEqual(bm20["arguments"], bm5["arguments"])
                self.assertEqual(bm20["grid"], bm5["grid"])
                self.assertEqual(bm20["constexprs"], dict(bm5["constexprs"], BM_Q=20))

            for swa_name, global_name, stride_arg in (
                ("inkling_swa_attn_split_cuda", "inkling_global_attn_split_cuda", 11),
                ("inkling_swa_prefill_bm5_split_cuda", "inkling_global_prefill_bm5_cuda", 13),
                ("inkling_swa_prefill_bm20_split_cuda", "inkling_global_prefill_bm20_cuda", 13),
            ):
                swa, global_attn = kernels[swa_name], kernels[global_name]
                args = global_attn["arguments"].copy()
                self.assertEqual(args[stride_arg], {"name": "kv_cache_slot_stride", "type": "i32"})
                args.insert(stride_arg + 1, {"name": "sliding_window_size", "type": "i32"})
                self.assertEqual(swa["arguments"], args)
                self.assertEqual(swa["grid"], "(M, N, 8)")
                self.assertEqual(swa["constexprs"], dict(
                    global_attn["constexprs"], SLIDING_WINDOW=1024, SWA_RING_USES_SLOT_STRIDE=1,
                ))
                self.assertLessEqual(swa["ptxas"]["smem_bytes"], inkling_attn_cuda.STATIC_SMEM_BUDGETS[swa_name])

            bm80 = kernels["inkling_global_prefill_bm80_cuda"]
            bm20 = kernels["inkling_global_prefill_bm20_cuda"]
            weighted = kernels["inkling_global_prefill_bm20_weighted_cuda"]
            for field in ("arguments", "grid", "constexprs", "cubin"):
                self.assertEqual(weighted[field], bm20[field])
            self.assertEqual(bm80["arguments"], bm20["arguments"])
            self.assertEqual(bm80["grid"], bm20["grid"])
            self.assertEqual(bm80["constexprs"], dict(bm20["constexprs"], BM_Q=80))
            self.assertEqual(bm80["ptxas"]["smem_bytes"], 0)

            dynamic_smem = {
                bm80["name"]: 92_800,
                inkling_attn_cuda.GLOBAL_BM20_FAST_KERNEL: 54_512,
            }
            for kernel in manifest["kernels"]:
                cubin_path = out_dir / kernel["cubin"]
                self.assertTrue(cubin_path.is_file())
                expected_sha = hashlib.sha256(cubin_path.read_bytes()).hexdigest()
                self.assertEqual(kernel["entry_symbol"], kernel["name"])
                self.assertEqual(kernel["hidden_arguments"], [])
                self.assertEqual(kernel["num_warps"], 8 if kernel is bm80 else 4)
                self.assertEqual(kernel["shared_memory_bytes"], dynamic_smem.get(kernel["name"], 0))
                self.assertEqual(kernel["sha256"], expected_sha)
                _validate_grid_grammar(kernel["grid"])
                self.assertEqual(kernel["ptxas"]["stack_frame_bytes"], 0)
                self.assertEqual(kernel["ptxas"]["spill_stores_bytes"], 0)
                self.assertEqual(kernel["ptxas"]["spill_loads_bytes"], 0)
                self.assertLessEqual(kernel["ptxas"]["smem_bytes"], 48 * 1024)

            # Verify CLI entrypoint writes identical manifest.json.
            out_dir2 = tmp_path / "cli_out"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "inkling_attn_cuda.py"),
                    "--out",
                    str(out_dir2),
                    "--nvcc",
                    str(fake_nvcc),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("wrote 22 kernels", proc.stdout)
            saved = json.loads((out_dir2 / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, manifest)

    def test_packed_qkv_prep_manifest_schema(self) -> None:
        cubin = inkling_attn_cuda.QKV_PREP_CUBIN
        stats = inkling_attn_cuda.parse_ptxas_v(SAMPLE_PTXAS_BY_CUBIN[cubin])
        manifest = inkling_attn_cuda.manifest_for_digests(
            {name: "0" * 64 for name, _ in inkling_attn_cuda.CUBIN_SOURCES}, stats,
        )
        packed = {kernel["name"]: kernel for kernel in manifest["kernels"]}["inkling_qkv_prep_packed_cuda"]
        self.assertEqual(packed["cubin"], cubin)
        self.assertEqual(packed["grid"], "(M, 13, 1)")
        self.assertEqual(packed["num_warps"] * manifest["target"]["warp_size"], 128)
        self.assertEqual(packed["shared_memory_bytes"], 0)
        self.assertEqual(packed["ptxas"]["smem_bytes"], 0)
        self.assertEqual(packed["ptxas"]["registers"], 32)
        self.assertEqual(
            [(arg["name"], arg["type"]) for arg in packed["arguments"]],
            [
                ("packed_qrsg_ptr", "*bf16"),
                ("k_in_ptr", "*bf16"),
                ("v_in_ptr", "*bf16"),
                ("q_scale_ptr", "*bf16"),
                ("rel_scale_ptr", "*bf16"),
                ("slot_ids_ptr", "*i32"),
                ("positions_ptr", "*i32"),
                ("q_out_ptr", "*bf16"),
                ("r_out_ptr", "*bf16"),
                ("sink_out_ptr", "*bf16"),
                ("gate_out_ptr", "*bf16"),
                ("k_cache_ptr", "*bf16"),
                ("v_cache_ptr", "*bf16"),
                ("M", "i32"),
                ("kv_cache_slot_stride", "i32"),
                ("sliding_window_size", "i32"),
                ("is_sliding", "i32"),
                ("log_scaling_n_floor", "i32"),
                ("log_scaling_alpha", "fp32"),
                ("qk_clip_thresh", "fp32"),
                ("rel_clip_thresh", "fp32"),
                ("rms_norm_eps", "fp32"),
                ("use_value_norm", "i32"),
            ],
        )

    @unittest.skipUnless(os.environ.get("NVCC"), "set NVCC to compile the SM80 pack")
    def test_nvcc_build_has_no_spills_or_stack_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = inkling_attn_cuda.build_inkling_attn_cuda(Path(tmp))
        stats = manifest["ptxas"]
        self.assertEqual(len(stats), 22)
        self.assertEqual(set(stats), {kernel["name"] for kernel in manifest["kernels"]})
        for name, info in stats.items():
            with self.subTest(kernel=name):
                self.assertGreater(info["registers"], 0)
                self.assertEqual(info["stack_frame_bytes"], 0)
                self.assertEqual(info["spill_stores_bytes"], 0)
                self.assertEqual(info["spill_loads_bytes"], 0)
                self.assertLessEqual(info["smem_bytes"], inkling_attn_cuda.STATIC_SMEM_BUDGETS[name])
        self.assertEqual(stats["inkling_swa_attn_split_cuda"]["smem_bytes"], 20_720)
        self.assertEqual(stats["inkling_swa_prefill_bm5_split_cuda"]["smem_bytes"], 27_872)
        for kind in ("swa", "global"):
            name = f"inkling_{kind}_prefill_bm20_cuda"
            self.assertEqual(stats[name]["smem_bytes"], inkling_attn_cuda.STATIC_SMEM_BUDGETS[name])
            self.assertLessEqual(stats[name]["registers"], 168)
        self.assertLessEqual(stats["inkling_swa_prefill_bm20_split_cuda"]["registers"], 168)
        weighted = stats["inkling_global_prefill_bm20_weighted_cuda"]
        self.assertLessEqual(weighted["registers"], 168)
        self.assertLessEqual(weighted["smem_bytes"], 38_912)
        self.assertLessEqual(stats["inkling_global_prefill_bm80_cuda"]["registers"], 255)
        for kernel in manifest["kernels"]:
            name = kernel["name"]
            if name in IK50_KERNELS:
                self.assertLessEqual(stats[name]["registers"], 168)
                total_smem = stats[name]["smem_bytes"] + kernel["shared_memory_bytes"]
                self.assertLessEqual(total_smem, 54_000 if name == inkling_attn_cuda.SWA_BM20_FAST_KERNEL else 55_296)

        for name in (test_inkling_attn_cuda.SWA_BM20_TC_KERNEL, test_inkling_attn_cuda.SWA_BM20_TC_SPLIT_KERNEL):
            self.assertLessEqual(stats[name]["registers"], 168)
            self.assertLessEqual(stats[name]["smem_bytes"], 38_912)

    @unittest.skipUnless(os.environ.get("NVCC"), "set NVCC to compile the SM80 pack")
    def test_nvcc_preserves_legacy_kernel_text_sections(self) -> None:
        def text_sections(cubin: Path) -> dict[str, bytes]:
            report = subprocess.check_output(["readelf", "-SW", str(cubin)], text=True, stderr=subprocess.PIPE)
            image = cubin.read_bytes()
            sections = {}
            for name, offset, size in re.findall(r"\]\s+((?:\.text\.)\S+)\s+PROGBITS\s+\w+\s+(\w+)\s+(\w+)", report):
                start = int(offset, 16)
                sections[name] = image[start:start + int(size, 16)]
            return sections

        nvcc = os.environ["NVCC"]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            inkling_attn_cuda.build_inkling_attn_cuda(d, nvcc=nvcc)
            for commit, count, added_names in (
                (PRE_IK50_BASELINE, 20, set(IK50_KERNELS)),
                (PRE_IK37_BASELINE, 16, set(IK37_KERNELS) | set(IK50_KERNELS)),
                (PRE_IK33_BASELINE, 15, set(IK37_KERNELS) | set(IK50_KERNELS) | {
                    test_inkling_attn_cuda.BM20_WEIGHTED_KERNEL,
                }),
            ):
                with self.subTest(baseline=commit):
                    baseline = subprocess.run(
                        ["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=ROOT, capture_output=True,
                    )
                    if baseline.returncode:
                        self.skipTest(f"baseline commit {commit} is unavailable in this checkout")
                    added_sections = {
                        inkling_attn_cuda.QKV_PREP_CUBIN:
                            {".text.inkling_qkv_prep_packed_cuda"} if commit != PRE_IK50_BASELINE else set(),
                        inkling_attn_cuda.REL_ATTN_CUBIN: {f".text.{name}" for name in added_names},
                    }
                    compared = 0
                    for cubin, source in inkling_attn_cuda.CUBIN_SOURCES:
                        old_source = d / source.name
                        old_source.write_bytes(subprocess.check_output(
                            ["git", "show", f"{commit}:{source.relative_to(ROOT)}"], cwd=ROOT,
                        ))
                        old_cubin = d / f"baseline-{cubin}"
                        inkling_attn_cuda.compile_cubin(nvcc, old_source, old_cubin)
                        before, after = text_sections(old_cubin), text_sections(d / cubin)
                        self.assertEqual(set(after), set(before) | added_sections.get(cubin, set()))
                        for name, old_text in before.items():
                            self.assertTrue(old_text and after[name] == old_text, f"{cubin}: {name} changed")
                        compared += len(before)
                    self.assertEqual(compared, count)

    def test_ptxas_verifier_rejects_spills_and_oversized_smem(self) -> None:
        combined = "\n".join(SAMPLE_PTXAS_BY_CUBIN.values())
        parsed = inkling_attn_cuda.parse_ptxas_v(combined)
        inkling_attn_cuda.verify_ptxas_stats(parsed, require_all_kernels=True)

        spilled = combined.replace(
            "0 bytes spill stores, 0 bytes spill loads",
            "32 bytes spill stores, 32 bytes spill loads",
            1,
        )
        with self.assertRaisesRegex(RuntimeError, "non-zero register spills"):
            inkling_attn_cuda.verify_ptxas_stats(inkling_attn_cuda.parse_ptxas_v(spilled))

        oversized = combined.replace("23936 bytes smem", "65536 bytes smem")
        with self.assertRaisesRegex(RuntimeError, "static shared memory"):
            inkling_attn_cuda.verify_ptxas_stats(inkling_attn_cuda.parse_ptxas_v(oversized))

        with self.assertRaisesRegex(RuntimeError, "missing ptxas -v stats"):
            inkling_attn_cuda.verify_ptxas_stats({}, require_all_kernels=True)

        for name in (test_inkling_attn_cuda.SWA_BM20_TC_KERNEL, test_inkling_attn_cuda.SWA_BM20_TC_SPLIT_KERNEL):
            with self.assertRaisesRegex(RuntimeError, "register count between 1 and 168"):
                inkling_attn_cuda.verify_ptxas_stats({name: dict(parsed[name], registers=169)})
            with self.assertRaisesRegex(RuntimeError, "static shared memory"):
                inkling_attn_cuda.verify_ptxas_stats({name: dict(parsed[name], smem_bytes=38_913)})

    def test_driver_load_pack_verifies_sha256_across_all_cubins(self) -> None:
        class FakeLib:
            def cuModuleLoadData(self, _mod_ptr, _buf):
                return 0

            def cuModuleGetFunction(self, _fn_ptr, _mod, _sym):
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp)
            digests = {}
            for cubin_name, _ in inkling_attn_cuda.CUBIN_SOURCES:
                raw = f"FAKE_CUBIN_{cubin_name}".encode()
                (pack_dir / cubin_name).write_bytes(raw)
                digests[cubin_name] = hashlib.sha256(raw).hexdigest()
            manifest = inkling_attn_cuda.manifest_for_digests(digests)
            # Tamper second kernel sharing inkling_rel_attn.cubin
            manifest["kernels"][3]["sha256"] = "0" * 64
            (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            driver = test_inkling_attn_cuda.Driver.__new__(test_inkling_attn_cuda.Driver)
            driver.lib = FakeLib()
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                driver.load_pack(pack_dir)

    def test_driver_rejects_invalid_pack_metadata_before_loading_cuda_modules(self) -> None:
        bm80 = "inkling_global_prefill_bm80_cuda"
        bm20 = "inkling_swa_prefill_bm20_split_cuda"
        cases = (
            (bm80, "num_warps", 4),
            (bm80, "shared_memory_bytes", 0),
            (bm80, "shared_memory_bytes", 92_799),
            (bm80, "shared_memory_bytes", 99 * 1024 + 1),
            (bm80, "arguments", []),
            (bm80, "entry_symbol", bm20),
            (bm20, "num_warps", 8),
            (bm20, "shared_memory_bytes", 1),
        )
        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp)
            digests = {}
            for cubin_name, _ in inkling_attn_cuda.CUBIN_SOURCES:
                raw = cubin_name.encode()
                (pack_dir / cubin_name).write_bytes(raw)
                digests[cubin_name] = hashlib.sha256(raw).hexdigest()

            driver = test_inkling_attn_cuda.Driver.__new__(test_inkling_attn_cuda.Driver)
            driver.lib = Mock()
            driver.lib.cuModuleLoadData.return_value = 0
            driver.lib.cuModuleGetFunction.return_value = 0
            for name, field, value in cases:
                with self.subTest(name=name, field=field, value=value):
                    manifest = inkling_attn_cuda.manifest_for_digests(digests)
                    spec = next(spec for spec in manifest["kernels"] if spec["name"] == name)
                    spec[field] = value
                    (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                    with self.assertRaisesRegex(RuntimeError, f"{name}.*{field}"):
                        driver.load_pack(pack_dir)
                    self.assertEqual(driver.lib.mock_calls, [])

    def test_driver_rejects_invalid_loaded_kernel_launch_geometry(self) -> None:
        bm80 = "inkling_global_prefill_bm80_cuda"
        bm20 = "inkling_swa_prefill_bm20_split_cuda"
        lib = Mock()
        lib.cuInit.return_value = 0
        lib.cuModuleLoadData.return_value = 0
        lib.cuFuncSetAttribute.return_value = 0
        lib.cuLaunchKernel.return_value = 0
        handles = iter((1, 2))

        def get_function(fn_ptr, _module, _symbol):
            ctypes.cast(fn_ptr, ctypes.POINTER(ctypes.c_void_p))[0] = next(handles)
            return 0

        lib.cuModuleGetFunction.side_effect = get_function
        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp)
            digests = {}
            for cubin_name, _ in inkling_attn_cuda.CUBIN_SOURCES:
                raw = cubin_name.encode()
                (pack_dir / cubin_name).write_bytes(raw)
                digests[cubin_name] = hashlib.sha256(raw).hexdigest()
            manifest = inkling_attn_cuda.manifest_for_digests(digests)
            manifest["kernels"] = [spec for spec in manifest["kernels"] if spec["name"] in (bm80, bm20)]
            (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(ctypes, "CDLL", return_value=lib):
                driver = test_inkling_attn_cuda.Driver()
                entries = driver.load_pack(pack_dir)

        cases = (
            (bm80, (64, 1, 1), 92_800),
            (bm80, (256, 1, 1), 128),
            (bm80, (256, 1, 1), 92_799),
            (bm80, (256, 1, 1), 92_801),
            (bm20, (64, 1, 1), 0),
            (bm20, (128, 1, 1), 128),
        )
        lib.reset_mock()
        with patch.dict(sys.modules, {"torch": Mock(Tensor=type(None))}):
            for name, block, shared in cases:
                with self.subTest(name=name, block=block, shared=shared):
                    entry = entries[name]
                    args = [0] * len(entry[0]["arguments"])
                    with self.assertRaisesRegex(RuntimeError, f"{name}.*expected block"):
                        driver.launch(entry, (4, 1, 8), block, shared, args, 0)
        self.assertEqual(lib.mock_calls, [])

    def test_driver_opts_in_before_the_first_large_shared_memory_launch(self) -> None:
        calls = []

        class FakeLib:
            def cuFuncSetAttribute(self, fn, attr, shared):
                calls.append(("attribute", fn.value, attr, shared))
                return 0

            def cuLaunchKernel(self, fn, gx, gy, gz, bx, by, bz, shared, stream, args, extra):
                calls.append(("launch", fn.value, shared))
                return 0

        driver = test_inkling_attn_cuda.Driver.__new__(test_inkling_attn_cuda.Driver)
        driver.lib = FakeLib()
        driver._launch_geometry = {1: ((256, 1, 1), 92_800)}
        driver._opted_in_smem = {}
        entry = {"name": "inkling_global_prefill_bm80_cuda", "arguments": []}, ctypes.c_void_p(1)
        with patch.dict(sys.modules, {"torch": object()}):
            for _ in range(2):
                driver.launch(entry, (4, 1, 8), (256, 1, 1), 92_800, [], 0)
        self.assertEqual(calls, [
            ("attribute", 1, 8, 92_800), ("launch", 1, 92_800), ("launch", 1, 92_800),
        ])

    def test_default_dry_run_exits_zero_and_writes_no_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "test_inkling_attn_cuda.py")],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["mode"], "dry-run")
            self.assertEqual(len(payload["kernels"]), 22)
            self.assertEqual(payload["fast_merge_splits"], [*range(1, 33), 33, 64])
            self.assertEqual(set(payload["bm20_fast"]["kernels"]), set(IK50_KERNELS))
            self.assertEqual(payload["bm20_fast"]["max_abs_err"], 3.91e-3)
            self.assertEqual(payload["bm20_fast"]["timed_global_contexts"], [32768, 65536, 124928])
            self.assertIn("cancellation_keys", payload["swa_bm20_tc"]["cases"])
            self.assertIn("int32_max_position", payload["swa_bm20_tc"]["cases"])
            self.assertIn("noncontiguous_positions", payload["swa_bm20_tc"]["cases"])
            self.assertEqual(payload["geometry"]["BM_Q"], 5)
            self.assertIn("bm5_prefill_matrix", payload)
            split_cases = payload["swa_split_bench_matrix"]
            self.assertEqual(len(split_cases), 20)
            self.assertEqual({c["T"] for c in split_cases}, {1, 4, 8, 256})
            self.assertEqual({c["max_position"] for c in split_cases}, {1023, 4095})
            self.assertTrue(all(c["ring_strides"] == [1024, 1280] for c in split_cases))
            cases = payload["bm20_prefill_matrix"]
            self.assertEqual([c["group_lengths"] for c in cases], [[1, 5], [6, 13], [19, 20], [3, 10], [3, 5]])
            self.assertEqual(cases[-2]["case"], "noncontiguous_positions")
            self.assertEqual(cases[-1]["position_range"][-1], 2**31 - 1)
            self.assertTrue(all(c["global_splits"] == [1, 4, 16] for c in cases))
            weighted_cases = payload["bm20_weighted_prefill_matrix"]
            self.assertTrue(all(c["global_splits"] == [1, 2, 3, 4, 6, 8, 16] for c in weighted_cases))
            self.assertTrue(all(c["rel_extents"] == [0, 1024] for c in weighted_cases))
            self.assertEqual(weighted_cases[-1]["case"], "cancellation_keys")
            bm80_cases = payload["bm80_prefill_matrix"]
            self.assertEqual([c["group_lengths"] for c in bm80_cases[:6]], [[1], [5], [17], [40], [79], [80]])
            self.assertEqual(bm80_cases[6]["slots"], [0, 33, 113])
            self.assertEqual(bm80_cases[7]["group_lengths"], [80, 80, 80, 16])
            self.assertGreater(bm80_cases[7]["position_range"][0], 8192)
            self.assertEqual(bm80_cases[8]["position_range"][-1], 2**31 - 1)
            self.assertEqual(payload["static_smem_budgets_bytes"]["inkling_swa_prefill_bm20_cuda"], 37_104)
            self.assertEqual(payload["static_smem_budgets_bytes"]["inkling_global_prefill_bm20_cuda"], 38_128)
            starts, lens = inkling_attn_cuda.build_prefill_groups([0, 256, 256, 277], 20)
            self.assertEqual(lens, [20] * 12 + [16, 20, 1])
            self.assertEqual(starts[-3:], [240, 256, 276])
            self.assertEqual(payload["static_smem_budgets_bytes"]["inkling_swa_prefill_bm5_cuda"], 26_592)
            self.assertEqual(payload["static_smem_budgets_bytes"]["inkling_global_prefill_bm5_cuda"], 26_592)
            self.assertEqual(payload["test_T_values"], [1, 4, 8, 256])
            self.assertEqual(payload["dist_boundaries"], [0, 1, 1023, 1024])
            self.assertIn(8192, payload["global_boundary_positions"])
            self.assertIn(9000, payload["global_boundary_positions"])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_cuda_sources_syntax_check_with_gxx_and_abi_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inc = Path(tmp)
            (inc / "cuda_runtime.h").write_text(CUDA_RUNTIME_STUB, encoding="utf-8")
            (inc / "cuda_bf16.h").write_text(CUDA_BF16_STUB, encoding="utf-8")

            for _cubin_name, src_path in inkling_attn_cuda.CUBIN_SOURCES:
                proc = subprocess.run(
                    [
                        "g++",
                        "-x",
                        "c++",
                        "-std=c++17",
                        "-fsyntax-only",
                        "-Wall",
                        "-Wextra",
                        "-Wno-unknown-pragmas",
                        "-I",
                        str(inc),
                        str(src_path),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    msg=f"g++ syntax check failed for {src_path.name}:\n{proc.stderr}",
                )
                self.assertEqual(
                    proc.stderr.strip(),
                    "",
                    msg=f"g++ warnings in {src_path.name}:\n{proc.stderr}",
                )

        # Verify PTX primitives, alignas(16) on all __shared__, and exact ABI parameter counts.
        rel_src = inkling_attn_cuda.REL_ATTN_SOURCE.read_text(encoding="utf-8")
        dspark_src = inkling_attn_cuda.DSPARK_ATTN_SOURCE.read_text(encoding="utf-8")
        prep_src = inkling_attn_cuda.QKV_PREP_SOURCE.read_text(encoding="utf-8")

        for name, src in (("rel_attn", rel_src), ("dspark_attn", dspark_src)):
            self.assertIn("cp.async.cg.shared.global [%0], [%1], 16, %2;", src, msg=name)
            self.assertIn("cp.async.commit_group;", src, msg=name)
            self.assertIn("cp.async.wait_group %0;", src, msg=name)
            self.assertIn(': "memory"', src, msg=name)
            self.assertIn("ldmatrix.sync.aligned.m8n8.x4.shared.b16", src, msg=name)
            self.assertIn("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16", src, msg=name)
            self.assertIn("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", src, msg=name)

        all_sources = {
            inkling_attn_cuda.QKV_PREP_CUBIN: prep_src,
            inkling_attn_cuda.REL_ATTN_CUBIN: rel_src,
            inkling_attn_cuda.DSPARK_ATTN_CUBIN: dspark_src,
        }
        for cubin_name, src in all_sources.items():
            for line in src.splitlines():
                stripped = line.strip()
                if "__shared__" in stripped and not stripped.startswith("//"):
                    alignment = "__align__(16)" if stripped.startswith("extern ") else "alignas(16)"
                    self.assertIn(alignment, stripped, msg=f"{cubin_name}: {stripped}")

        # Verify every manifest kernel symbol exists in its .cu file with the exact arg count.
        for name, cubin_name, args, *_ in inkling_attn_cuda.KERNEL_CONFIGS:
            src = all_sources[cubin_name]
            m = re.search(
                rf'extern "C" __global__ __launch_bounds__\([^)]+\) void {re.escape(name)}\(([^)]*)\)',
                src,
                flags=re.DOTALL,
            )
            self.assertIsNotNone(m, msg=f"entry symbol {name} not found in {cubin_name}")
            cu_params = [p.strip() for p in m.group(1).split(",") if p.strip()]
            self.assertEqual(
                len(cu_params),
                len(args),
                msg=f"{name}: CUDA param count {len(cu_params)} != manifest {len(args)}",
            )
            if name in (
                "inkling_swa_attn_split_cuda", "inkling_swa_prefill_bm5_split_cuda",
                "inkling_swa_prefill_bm20_split_cuda", "inkling_global_prefill_bm80_cuda",
                "inkling_global_prefill_bm20_weighted_cuda",
            ):
                types = {
                    "*bf16": "const __nv_bfloat16* __restrict__",
                    "*fp32": "float* __restrict__",
                    "*i32": "const int32_t* __restrict__",
                    "i32": "int32_t",
                    "fp32": "float",
                }
                self.assertEqual(cu_params, [f"{types[kind]} {arg}" for arg, kind in args])
            variant = (IK37_KERNELS | IK50_KERNELS).get(name)
            if variant:
                legacy, ctas = variant
                self.assertRegex(m.group(0), rf"__launch_bounds__\(BLOCK_THREADS, {ctas}\)")
                legacy_params = re.search(rf"void {legacy}\(([^)]*)\)", src).group(1)
                self.assertEqual(m.group(1), legacy_params)

    def test_xor_swizzle_zero_bank_conflicts_for_d128(self) -> None:
        # 1. cp.async.cg 8-lane groups (8 chunks x 16 B = 128 B = 32 banks) on D=128 (16 chunks/row).
        for r in range(32):
            for half in (0, 8):
                banks = []
                for c in range(half, half + 8):
                    swiz_c = c ^ (r & 7)
                    start_bank = (swiz_c * 4) % 32
                    banks.extend((start_bank + b) % 32 for b in range(4))
                self.assertEqual(len(set(banks)), 32, msg=f"cp.async bank conflict at r={r}, half={half}")

        # 2. ldmatrix.x4 / ldmatrix.x4.trans: 8 consecutive rows, fixed chunk c -> 32 distinct banks.
        for base_row in range(0, 32, 8):
            for c in range(16):
                banks = []
                for ld_row in range(8):
                    r = base_row + ld_row
                    swiz_c = c ^ (r & 7)
                    start_bank = (swiz_c * 4) % 32
                    banks.extend((start_bank + b) % 32 for b in range(4))
                self.assertEqual(len(set(banks)), 32, msg=f"ldmatrix bank conflict at base={base_row}, c={c}")

        # 3. s_scores[4][GQA=3][32] store (r0 in 0..2) and read (lane 0..31) -> 0 bank conflicts.
        for nt in range(4):
            write_banks = []
            for r0 in range(3):
                for tid_g in range(4):
                    col_pair = nt * 4 + tid_g
                    swiz0 = col_pair ^ ((r0 & 3) << 2)
                    write_banks.extend([(swiz0 * 2) % 32, (swiz0 * 2 + 1) % 32])
            self.assertEqual(len(set(write_banks)), 24)
        for g in range(3):
            read_banks = [(((lane >> 1) ^ ((g & 3) << 2)) << 1) | (lane & 1) for lane in range(32)]
            self.assertEqual(len(set(read_banks)), 32)

        # 4. BM5 s_scores[4][15][32]: half-warp 64-bit stores for r0 in 0..7 and r1 in 8..14,
        #    and full-warp reads for rg in 0..14 -> 0 bank conflicts.
        for nt in range(4):
            for half_rows in (range(0, 4), range(4, 8), range(8, 12), range(12, 15)):
                write_banks = []
                for r in half_rows:
                    for tid_g in range(4):
                        col_pair = nt * 4 + tid_g
                        swiz = col_pair ^ ((r & 3) << 2)
                        write_banks.extend([(swiz * 2) % 32, (swiz * 2 + 1) % 32])
                self.assertEqual(len(set(write_banks)), len(half_rows) * 8)
        for rg in range(15):
            read_banks = [(((lane >> 1) ^ ((rg & 3) << 2)) << 1) | (lane & 1) for lane in range(32)]
            self.assertEqual(len(set(read_banks)), 32)

    def _run_host_bin(self, args: list[str]) -> None:
        assert self._host_bin is not None
        subprocess.run([str(self._host_bin), *args], check=True, capture_output=True, text=True)

    def test_host_cpp_qkv_prep_and_rel_logits_exact_parity(self) -> None:
        rng = np.random.default_rng(101)
        for label, is_sliding, stride, positions, use_vnorm in (
            ("swa_wrap_vnorm1", True, 1024, np.array([0, 1, 1023, 1024, 1025, 2050], dtype=np.int32), True),
            ("global_tau_gt_8192", False, 12000, np.array([0, 8191, 8192, 8193, 11500], dtype=np.int32), True),
            ("swa_vnorm0", True, 1024, np.array([5, 1029], dtype=np.int32), False),
        ):
            m = int(positions.shape[0])
            num_slots = 2
            slots = np.arange(m, dtype=np.int32) % num_slots
            # Large std=3.0 guarantees L2 clipping actively triggers on Q, R, and K.
            q_in = bf16_round(rng.standard_normal((m, 24, 128), dtype=np.float32) * 3.0)
            r_in = bf16_round(rng.standard_normal((m, 24, 16), dtype=np.float32) * 3.0)
            k_in = bf16_round(rng.standard_normal((m, 8, 128), dtype=np.float32) * 3.0)
            v_in = bf16_round(rng.standard_normal((m, 8, 128), dtype=np.float32) * 1.5)
            q_scale = bf16_round(1.0 + rng.standard_normal((24, 128), dtype=np.float32) * 0.4)
            rel_scale = bf16_round(1.0 + rng.standard_normal((24, 16), dtype=np.float32) * 0.4)
            rel_proj = bf16_round(rng.standard_normal((16, 1024), dtype=np.float32) * 0.25)

            k_cache_init = np.zeros((num_slots, stride, 8, 128), dtype=np.float32)
            v_cache_init = np.zeros((num_slots, stride, 8, 128), dtype=np.float32)
            ref_q, ref_r, ref_kc, ref_vc = test_inkling_attn_cuda.reference_qkv_prep(
                q_in, r_in, k_in, v_in, q_scale, rel_scale, slots, positions,
                k_cache_init, v_cache_init,
                sliding_window_size=1024,
                is_sliding=is_sliding,
                use_value_norm=use_vnorm,
            )
            ref_rl = bf16_round((ref_r.astype(np.float64) @ rel_proj.astype(np.float64)).astype(np.float32))

            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                _f32_to_bf16_u16(q_in).tofile(d / "q_in.bin")
                _f32_to_bf16_u16(r_in).tofile(d / "r_in.bin")
                _f32_to_bf16_u16(k_in).tofile(d / "k_in.bin")
                _f32_to_bf16_u16(v_in).tofile(d / "v_in.bin")
                _f32_to_bf16_u16(q_scale).tofile(d / "q_scale.bin")
                _f32_to_bf16_u16(rel_scale).tofile(d / "rel_scale.bin")
                _f32_to_bf16_u16(rel_proj).tofile(d / "rel_proj.bin")
                slots.tofile(d / "slot_ids.bin")
                positions.tofile(d / "positions.bin")

                self._run_host_bin([
                    "qkv_prep", str(d),
                    str(m), str(num_slots), str(stride), "1024",
                    "1" if is_sliding else "0",
                    str(inkling_attn_cuda.LOG_SCALING_N_FLOOR),
                    repr(inkling_attn_cuda.LOG_SCALING_ALPHA),
                    repr(inkling_attn_cuda.QK_L2_CLIP_THRESHOLD),
                    repr(inkling_attn_cuda.REL_L2_CLIP_THRESHOLD),
                    repr(inkling_attn_cuda.RMS_NORM_EPS),
                    "1" if use_vnorm else "0",
                ])

                got_q = _bf16_u16_to_f32(np.fromfile(d / "q_out.bin", dtype=np.uint16)).reshape(ref_q.shape)
                got_r = _bf16_u16_to_f32(np.fromfile(d / "r_out.bin", dtype=np.uint16)).reshape(ref_r.shape)
                got_kc = _bf16_u16_to_f32(np.fromfile(d / "k_cache_out.bin", dtype=np.uint16)).reshape(ref_kc.shape)
                got_vc = _bf16_u16_to_f32(np.fromfile(d / "v_cache_out.bin", dtype=np.uint16)).reshape(ref_vc.shape)
                got_rl = _bf16_u16_to_f32(np.fromfile(d / "rel_logits_out.bin", dtype=np.uint16)).reshape(ref_rl.shape)

                self.assertLessEqual(_max_bf16_ulp(got_q, ref_q), 1, msg=f"{label} Q ULP")
                self.assertLessEqual(_max_bf16_ulp(got_r, ref_r), 1, msg=f"{label} R ULP")
                self.assertLessEqual(_max_bf16_ulp(got_kc, ref_kc), 1, msg=f"{label} K cache ULP")
                self.assertLessEqual(_max_bf16_ulp(got_vc, ref_vc), 1, msg=f"{label} V cache ULP")
                np.testing.assert_allclose(got_rl, ref_rl, rtol=1e-2, atol=2e-3)
                self.assertLess(float(np.mean(np.abs(got_q - ref_q))), 1e-4, msg=f"{label} Q mean")
                self.assertLess(float(np.mean(np.abs(got_r - ref_r))), 1e-4, msg=f"{label} R mean")
                self.assertLess(float(np.mean(np.abs(got_kc - ref_kc))), 1e-4, msg=f"{label} K mean")
                self.assertLess(float(np.mean(np.abs(got_vc - ref_vc))), 1e-4, msg=f"{label} V mean")
                self.assertLess(float(np.mean(np.abs(got_rl - ref_rl))), 1e-4, msg=f"{label} rel_logits mean")

    def test_host_cpp_swa_attn_ring_wrap_dist_and_sink_parity(self) -> None:
        rng = np.random.default_rng(202)
        num_slots = 2
        k_cache = bf16_round(rng.standard_normal((num_slots, 1024, 8, 128), dtype=np.float32) * 0.3)
        v_cache = bf16_round(rng.standard_normal((num_slots, 1024, 8, 128), dtype=np.float32) * 0.3)
        rel_proj = bf16_round(rng.standard_normal((16, 1024), dtype=np.float32) * 0.25)

        positions = np.array([0, 1, 31, 32, 1023, 1024, 1025, 1350], dtype=np.int32)
        m = int(positions.shape[0])
        slots = np.arange(m, dtype=np.int32) % num_slots
        q = bf16_round(rng.standard_normal((m, 24, 128), dtype=np.float32) * 0.35)
        r = bf16_round(rng.standard_normal((m, 24, 16), dtype=np.float32) * 0.35)
        sinks = bf16_round(rng.standard_normal((m, 24), dtype=np.float32) * 1.5)
        # Stress extreme sink dominance (row 0) and extreme sink suppression (row 1).
        sinks[0, :] = bf16_round(np.full((24,), 12.0, dtype=np.float32))
        sinks[1, :] = bf16_round(np.full((24,), -12.0, dtype=np.float32))
        gate = bf16_round(rng.standard_normal((m, 24, 128), dtype=np.float32) * 0.8)
        scale = 1.0 / math.sqrt(128.0)

        ref = test_inkling_attn_cuda.reference_inkling_attn(
            q, r, rel_proj, sinks, gate, k_cache, v_cache, slots, positions,
            is_sliding=True, sliding_window_size=1024, rel_extent=1024, scale=scale,
        )

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _f32_to_bf16_u16(q).tofile(d / "q.bin")
            _f32_to_bf16_u16(r).tofile(d / "r.bin")
            _f32_to_bf16_u16(rel_proj).tofile(d / "rel_proj.bin")
            _f32_to_bf16_u16(sinks).tofile(d / "sink_logits.bin")
            _f32_to_bf16_u16(gate).tofile(d / "gate_attn.bin")
            _f32_to_bf16_u16(k_cache).tofile(d / "k_cache.bin")
            _f32_to_bf16_u16(v_cache).tofile(d / "v_cache.bin")
            slots.tofile(d / "slot_ids.bin")
            positions.tofile(d / "positions.bin")

            self._run_host_bin([
                "inkling_attn", str(d),
                str(m), "1024", "1024", "1024", "1", "1", repr(scale),
            ])
            got = _bf16_u16_to_f32(np.fromfile(d / "out.bin", dtype=np.uint16)).reshape(ref.shape)
            max_err = float(np.max(np.abs(got - ref)))
            mean_err = float(np.mean(np.abs(got - ref)))
            self.assertLess(max_err, 3e-3, msg=f"SWA attention max_err={max_err}")
            self.assertLess(mean_err, 1e-4, msg=f"SWA attention mean_err={mean_err}")
            # Verify sink dominance on row 0 drives output near 0.
            self.assertLess(float(np.max(np.abs(got[0]))), 5e-4)

    def test_host_cpp_global_split_k_and_dist_1024_boundary_parity(self) -> None:
        rng = np.random.default_rng(303)
        stride = 1300
        k_cache = bf16_round(rng.standard_normal((1, stride, 8, 128), dtype=np.float32) * 0.3)
        v_cache = bf16_round(rng.standard_normal((1, stride, 8, 128), dtype=np.float32) * 0.3)
        rel_proj = bf16_round(rng.standard_normal((16, 1024), dtype=np.float32) * 0.3)

        # Covers dist=0, 1, 1023 (in-band) and dist=1024+ (out-of-band, zero rel_bias),
        # plus empty splits when num_splits > num_tiles (pos=0 has only 1 tile!).
        positions = np.array([0, 1, 1023, 1024, 1055, 1299], dtype=np.int32)
        m = int(positions.shape[0])
        slots = np.zeros((m,), dtype=np.int32)
        q = bf16_round(rng.standard_normal((m, 24, 128), dtype=np.float32) * 0.35)
        r = bf16_round(rng.standard_normal((m, 24, 16), dtype=np.float32) * 0.35)
        sinks = bf16_round(rng.standard_normal((m, 24), dtype=np.float32) * 1.5)
        gate = bf16_round(rng.standard_normal((m, 24, 128), dtype=np.float32) * 0.8)
        scale = 1.0 / math.sqrt(128.0)

        ref = test_inkling_attn_cuda.reference_inkling_attn(
            q, r, rel_proj, sinks, gate, k_cache, v_cache, slots, positions,
            is_sliding=False, sliding_window_size=0, rel_extent=1024, scale=scale,
        )

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _f32_to_bf16_u16(q).tofile(d / "q.bin")
            _f32_to_bf16_u16(r).tofile(d / "r.bin")
            _f32_to_bf16_u16(rel_proj).tofile(d / "rel_proj.bin")
            _f32_to_bf16_u16(sinks).tofile(d / "sink_logits.bin")
            _f32_to_bf16_u16(gate).tofile(d / "gate_attn.bin")
            _f32_to_bf16_u16(k_cache).tofile(d / "k_cache.bin")
            _f32_to_bf16_u16(v_cache).tofile(d / "v_cache.bin")
            slots.tofile(d / "slot_ids.bin")
            positions.tofile(d / "positions.bin")

            got_by_split = {}
            for splits in (1, 2, 4, 8, 16):
                self._run_host_bin([
                    "inkling_attn", str(d),
                    str(m), str(stride), "0", "1024", "0", str(splits), repr(scale),
                ])
                got = _bf16_u16_to_f32(np.fromfile(d / "out.bin", dtype=np.uint16)).reshape(ref.shape)
                max_err = float(np.max(np.abs(got - ref)))
                mean_err = float(np.mean(np.abs(got - ref)))
                self.assertLess(max_err, 3e-3, msg=f"Global splits={splits} max_err={max_err}")
                self.assertLess(mean_err, 1e-4, msg=f"Global splits={splits} mean_err={mean_err}")
                got_by_split[splits] = got

            # Verify split-K invariance across split counts.
            for splits in (2, 4, 8, 16):
                diff = float(np.max(np.abs(got_by_split[splits] - got_by_split[1])))
                self.assertLess(diff, 2e-3, msg=f"split-K drift splits={splits} vs 1: {diff}")

    def test_host_cpp_dspark_rope_and_bidirectional_block_attn_parity(self) -> None:
        rng = np.random.default_rng(404)
        scale = 1.0 / math.sqrt(128.0)

        for label, is_sliding, stride, ctx_lens, block_len in (
            ("swa_ring_wrap_b3_len8", True, 1024, np.array([0, 35, 1150], dtype=np.int32), 8),
            ("global_b3_len8", False, 1200, np.array([0, 41, 1100], dtype=np.int32), 8),
            ("swa_partial_block_len4", True, 1024, np.array([1024, 1025], dtype=np.int32), 4),
        ):
            batch = int(ctx_lens.shape[0])
            req_slots = np.arange(batch, dtype=np.int32)
            k_norm_ctx_w = bf16_round(1.0 + rng.standard_normal((128,), dtype=np.float32) * 0.1)
            q_norm_w = bf16_round(1.0 + rng.standard_normal((128,), dtype=np.float32) * 0.1)
            k_norm_w = bf16_round(1.0 + rng.standard_normal((128,), dtype=np.float32) * 0.1)

            ctx_slots_l, ctx_pos_l = [], []
            for req in range(batch):
                clen = int(ctx_lens[req])
                start = max(0, clen - 1024) if is_sliding else 0
                for p in range(start, clen):
                    ctx_slots_l.append(req)
                    ctx_pos_l.append(p)
            m_ctx = len(ctx_slots_l)
            ctx_slots = np.array(ctx_slots_l, dtype=np.int32)
            ctx_pos = np.array(ctx_pos_l, dtype=np.int32)
            k_ctx_in = bf16_round(rng.standard_normal((m_ctx, 8, 128), dtype=np.float32) * 0.4)
            v_ctx_in = bf16_round(rng.standard_normal((m_ctx, 8, 128), dtype=np.float32) * 0.4)

            q_in = bf16_round(rng.standard_normal((batch, block_len, 24, 128), dtype=np.float32) * 0.4)
            bk_in = bf16_round(rng.standard_normal((batch, block_len, 8, 128), dtype=np.float32) * 0.4)
            bv_in = bf16_round(rng.standard_normal((batch, block_len, 8, 128), dtype=np.float32) * 0.4)

            kc_init = np.zeros((batch, stride, 8, 128), dtype=np.float32)
            vc_init = np.zeros((batch, stride, 8, 128), dtype=np.float32)
            ref_kc, ref_vc = test_inkling_attn_cuda.reference_dspark_ctx_kv_cache(
                k_ctx_in, v_ctx_in, k_norm_ctx_w, ctx_slots, ctx_pos, kc_init, vc_init,
                is_sliding=is_sliding, sliding_window_size=1024,
                rope_theta=inkling_attn_cuda.DSPARK_ROPE_THETA,
                rms_norm_eps=inkling_attn_cuda.RMS_NORM_EPS,
            )
            ref_out = test_inkling_attn_cuda.reference_dspark_bidir_block_attn(
                q_in, bk_in, bv_in, q_norm_w, k_norm_w, ref_kc, ref_vc,
                req_slots, ctx_lens,
                is_sliding=is_sliding, sliding_window_size=1024,
                rope_theta=inkling_attn_cuda.DSPARK_ROPE_THETA,
                rms_norm_eps=inkling_attn_cuda.RMS_NORM_EPS,
                scale=scale,
            )

            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                _f32_to_bf16_u16(k_ctx_in).tofile(d / "k_ctx_in.bin")
                _f32_to_bf16_u16(v_ctx_in).tofile(d / "v_ctx_in.bin")
                _f32_to_bf16_u16(k_norm_ctx_w).tofile(d / "k_norm_ctx_w.bin")
                ctx_slots.tofile(d / "ctx_slot_ids.bin")
                ctx_pos.tofile(d / "ctx_positions.bin")
                _f32_to_bf16_u16(q_in).tofile(d / "q_in.bin")
                _f32_to_bf16_u16(bk_in).tofile(d / "block_k_in.bin")
                _f32_to_bf16_u16(bv_in).tofile(d / "block_v_in.bin")
                _f32_to_bf16_u16(q_norm_w).tofile(d / "q_norm_w.bin")
                _f32_to_bf16_u16(k_norm_w).tofile(d / "k_norm_w.bin")
                req_slots.tofile(d / "req_slot_ids.bin")
                ctx_lens.tofile(d / "ctx_kv_lens.bin")

                self._run_host_bin([
                    "dspark", str(d),
                    str(batch), str(m_ctx), str(batch), str(stride), "1024",
                    "1" if is_sliding else "0", str(block_len),
                    repr(inkling_attn_cuda.DSPARK_ROPE_THETA),
                    repr(inkling_attn_cuda.RMS_NORM_EPS),
                    repr(scale),
                ])

                got_kc = _bf16_u16_to_f32(np.fromfile(d / "k_cache_out.bin", dtype=np.uint16)).reshape(ref_kc.shape)
                got_vc = _bf16_u16_to_f32(np.fromfile(d / "v_cache_out.bin", dtype=np.uint16)).reshape(ref_vc.shape)
                got_out = _bf16_u16_to_f32(np.fromfile(d / "out.bin", dtype=np.uint16)).reshape(ref_out.shape)

                kc_diff = np.abs(got_kc - ref_kc)
                self.assertLessEqual(float(np.max(kc_diff)), 0.02, msg=f"{label} K cache max")
                self.assertLess(float(np.mean(kc_diff)), 1e-5, msg=f"{label} K cache mean")
                self.assertLess(float(np.mean(kc_diff > 2e-3)), 1e-4, msg=f"{label} K cache tail")
                self.assertEqual(float(np.max(np.abs(got_vc - ref_vc))), 0.0, msg=f"{label} V cache")
                self.assertLessEqual(float(np.max(np.abs(got_out - ref_out))), 4e-3, msg=f"{label} bidir attn")
                self.assertLess(float(np.mean(np.abs(got_out - ref_out))), 1e-4, msg=f"{label} bidir attn mean")

                # Bidirectional verification: mutating the LAST block token's V must change token 0's output!
                if block_len == 8 and label == "swa_ring_wrap_b3_len8":
                    bv_mut = bv_in.copy()
                    bv_mut[0, block_len - 1] += np.float32(5.0)
                    _f32_to_bf16_u16(bv_mut).tofile(d / "block_v_in.bin")
                    self._run_host_bin([
                        "dspark", str(d),
                        str(batch), str(m_ctx), str(batch), str(stride), "1024",
                        "1", str(block_len),
                        repr(inkling_attn_cuda.DSPARK_ROPE_THETA),
                        repr(inkling_attn_cuda.RMS_NORM_EPS),
                        repr(scale),
                    ])
                    got_mut = _bf16_u16_to_f32(np.fromfile(d / "out.bin", dtype=np.uint16)).reshape(ref_out.shape)
                    delta_t0 = float(np.max(np.abs(got_mut[0, 0] - got_out[0, 0])))
                    self.assertGreater(delta_t0, 0.1, msg="DSpark attention must be bidirectional (token 0 sees token 7)")

    def test_global_attn_splits_helper(self) -> None:
        self.assertEqual(inkling_attn_cuda.global_attn_splits(1, 63, 74), 1)
        self.assertGreaterEqual(inkling_attn_cuda.global_attn_splits(1, 8192, 74), 16)
        self.assertLessEqual(inkling_attn_cuda.global_attn_splits(1, 131072, 74), inkling_attn_cuda.MAX_SPLITS)
        self.assertGreaterEqual(inkling_attn_cuda.global_attn_splits(256, 8192, 74), 1)

    def test_swa_attn_splits_helper(self) -> None:
        select = inkling_attn_cuda.swa_attn_splits
        for sm, crowded in ((72, 9), (74, 10), (108, 14)):
            with self.subTest(sm=sm):
                for pos in (-1, 0, 191, 192, 223):
                    self.assertEqual(select(1, pos, 1024, sm), 1)
                self.assertEqual(select(1, 224, 1024, sm), 2)
                self.assertEqual(select(1, 511, 1024, sm), 4)
                for count in (0, 1, 2):
                    self.assertEqual(select(count, 1023, 1024, sm), 8)
                self.assertEqual(select(1, 4095, 1024, sm), 8)
                self.assertEqual(select(1, 4095, 192, sm), 1)
                self.assertEqual(select(1, 4095, 0, sm), 1)
                self.assertEqual(select(1, 2**31 - 1, 4096, sm), 16)
                self.assertGreater(select(crowded - 1, 1023, 1024, sm), 1)
                self.assertEqual(select(crowded, 1023, 1024, sm), 1)
        self.assertEqual(select(14, 1023, 1024, 74), 1)

    def test_wave5_swa_split_heuristics(self) -> None:
        bm20 = inkling_attn_cuda.swa_bm20_attn_splits
        fast = inkling_attn_cuda.swa_fast_attn_splits
        self.assertEqual(bm20(13, 1023), 2)
        self.assertEqual(bm20(13, 1023, sm_count=108), 3)
        self.assertEqual(bm20(13, 575, sm_count=74), 2)
        self.assertEqual(bm20(13, 575, sm_count=108), 3)
        self.assertEqual(bm20(13, 383, sm_count=108), 2)
        self.assertEqual(bm20(13, 223), 1)
        self.assertEqual(bm20(19, 1023), 1)
        self.assertEqual(bm20(1, 2**31 - 1, 4096, 108), 21)
        self.assertEqual(bm20(1, 1023, sm_count=0), 1)
        self.assertEqual(fast(1, 31, 1024, 74), 1)
        self.assertEqual(fast(1, 32, 1024, 74), 2)
        self.assertEqual(fast(1, 63, 1024, 74), 2)
        self.assertEqual(fast(2, 95, 1024, 108), 3)
        self.assertEqual(fast(3, 95, 1024, 108), 1)
        self.assertEqual(fast(1, 223, 1024, 108), 1)
        self.assertEqual(fast(10, 1023, 1024, 74), 1)
        self.assertEqual(fast(1, 2**31 - 1, 0, 74), 1)

    def test_build_bm5_groups_and_splits_helpers(self) -> None:
        self.assertEqual(inkling_attn_cuda.build_bm5_groups([]), ([], []))
        self.assertEqual(inkling_attn_cuda.build_bm5_groups([0]), ([], []))
        self.assertEqual(inkling_attn_cuda.build_bm5_groups([0, 0]), ([], []))
        self.assertEqual(inkling_attn_cuda.build_bm5_groups([0, 1]), ([0], [1]))
        self.assertEqual(inkling_attn_cuda.build_bm5_groups([0, 5]), ([0], [5]))
        self.assertEqual(inkling_attn_cuda.build_bm5_groups([0, 7]), ([0, 5], [5, 2]))
        # Multi-slot batch with empty sequence: never crosses a sequence boundary.
        g_starts, g_lens = inkling_attn_cuda.build_bm5_groups([0, 7, 7, 13, 14])
        self.assertEqual(g_starts, [0, 5, 7, 12, 13])
        self.assertEqual(g_lens, [5, 2, 5, 1, 1])
        self.assertTrue(all(1 <= ln <= inkling_attn_cuda.BM_Q for ln in g_lens))

        with self.assertRaises(ValueError):
            inkling_attn_cuda.build_bm5_groups([-1, 4])
        with self.assertRaises(ValueError):
            inkling_attn_cuda.build_bm5_groups([0, 5, 3])

        # BM5 global splits: 256 tokens -> 52 groups.
        g256, _ = inkling_attn_cuda.build_bm5_groups([0, 256])
        self.assertEqual(len(g256), 52)
        self.assertEqual(inkling_attn_cuda.bm5_global_attn_splits(1, 63, 74), 1)
        self.assertGreaterEqual(inkling_attn_cuda.bm5_global_attn_splits(1, 8192, 74), 16)
        s_124k = inkling_attn_cuda.bm5_global_attn_splits(len(g256), 124_000, 74)
        self.assertGreaterEqual(s_124k, 1)
        self.assertLessEqual(s_124k, inkling_attn_cuda.MAX_SPLITS)

    def _build_host_attention(self, d: Path, *, verify_rel_bias: bool = False) -> Path:
        # Compile the real kernel bodies with simulated CUDA intrinsics and optional bias assertions.
        cuda = inkling_attn_cuda.REL_ATTN_SOURCE.read_text()
        first = cuda.index("__device__ __forceinline__ uint32_t smem_u32(")
        last = cuda.index("__device__ __forceinline__ float warp_reduce_max(")
        runtime = CUDA_RUNTIME_STUB.replace("#define __shared__", "#define __shared__ static")
        (d / "cuda_runtime.h").write_text(runtime)
        (d / "cuda_bf16.h").write_text(CUDA_BF16_STUB)
        prefix = r"""
#include <cassert>
#include <functional>
#include <ucontext.h>
#include <math.h>
#define main bm5_harness_main
#include "host_harness.cpp"
#undef main
#include "cuda_runtime.h"
#include "cuda_bf16.h"
namespace device {
"""
        source = (prefix + cuda[:first] + BM20_HOST_INTRINSICS + cuda[last:]
                  + "alignas(16) uint8_t dyn_smem[92800];\n"
                  + f"namespace {{ alignas(16) unsigned char bm20_dynamic_smem[{inkling_attn_cuda.BM20_FAST_DYNAMIC_SMEM_BYTES}]; }}\n"
                  + "}\n" + BM20_HOST_MAIN)
        source = source.replace("__shared__ alignas(16)", "alignas(16) __shared__")
        source = source.replace("extern __shared__ __align__(16)", "extern __align__(16)")
        # Match the legacy cubin's contracted denominator update on any host CPU.
        source = source.replace("l_global += l_s * w;", "l_global = fmaf(l_s, w, l_global);")
        if verify_rel_bias:
            kernel = source.index("void inkling_rel_attn_bm20_impl(")
            lookup = source.index("const float score_log2 =", kernel)
            source = source[:lookup] + r"""
                        const int64_t row = q_start + qi;
                        const int head = kv_head * GQA + r % GQA;
                        const uint16_t expected = valid_col ? reference_rel_bias(
                            r_ptr + (row * HEADS + head) * D_REL, rel_proj_ptr, eff_rel_extent,
                            static_cast<int64_t>(positions_ptr[row]) - k_pos
                        ) : 0;
                        assert(__float2bfloat16_rn(rel_bias).raw == expected);
                        """ + source[lookup:]
            store = source.index("__floats2bfloat162_rn(bias[2], bias[3]);", kernel)
            store = source.index("\n", store)
            source = source[:store] + r"""
                    for (int row : {r0, r1}) {
                        for (int u : {out_u, out_u + 1}) {
                            const int64_t q = q_start + warp_q0 + row / GQA;
                            const int head = kv_head * GQA + row % GQA;
                            const uint16_t expected = row < warp_active_rows ? reference_rel_bias(
                                r_ptr + (q * HEADS + head) * D_REL, rel_proj_ptr, eff_rel_extent,
                                static_cast<int64_t>(positions_ptr[q_start + warp_q0]) - tile_k0 - 31 + u
                            ) : 0;
                            assert(s_rel_w[row][u].raw == expected);
                        }
                    }""" + source[store:]
            kernel = source.index("void inkling_global_prefill_bm80_cuda(")
            lookup = source.index("const float score = valid", kernel)
            source = source[:lookup] + r"""
                        const int64_t row = q_start + qi;
                        const uint16_t expected = valid ? reference_rel_bias(
                            r_ptr + (row * HEADS + head) * D_REL, rel_proj_ptr, eff_rel_extent,
                            static_cast<int64_t>(positions_ptr[row]) - pos
                        ) : 0;
                        assert(__float2bfloat16_rn(bias).raw == expected);
                        """ + source[lookup:]
        (d / "host_bm20.cpp").write_text(source)
        exe = d / "host_bm20"
        sanitize = ["-fsanitize=signed-integer-overflow", "-fno-sanitize-recover=signed-integer-overflow"]
        subprocess.run([
            "g++", "-std=c++17", "-O2", "-fno-strict-aliasing", *(sanitize if verify_rel_bias else []), "-I", str(d),
            "-I", self._host_bin_dir.name, str(d / "host_bm20.cpp"), "-o", str(exe),
        ], check=True)
        return exe

    def test_bm20_weighted_partition_covers_each_tile_exactly_once(self) -> None:
        cuda = inkling_attn_cuda.REL_ATTN_SOURCE.read_text()
        start = cuda.index("__device__ __forceinline__ int32_t bm20_weighted_tile_boundary(")
        end = cuda.index("\n}\n", start) + 3
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            src, exe = d / "partition.cpp", d / "partition"
            src.write_text(
                "#include <cassert>\n#include <cstdint>\n#include <initializer_list>\n"
                "#define __device__\n#define __forceinline__\n" + cuda[start:end] + r"""
int expected(int split, int splits, int tiles, int first_rel) {
    const int64_t cut = int64_t{first_rel} * 4;
    const int64_t total = cut + int64_t{tiles - first_rel} * 9;
    const __int128 target = static_cast<__int128>(split) * total / splits;
    return target <= cut ? int(target / 4) : first_rel + int((target - cut) / 9);
}

int main() {
    for (int tiles = 0; tiles <= 96; ++tiles) {
        for (int first_rel = 0; first_rel <= tiles; ++first_rel) {
            for (int splits = 1; splits <= 40; ++splits) {
                int previous = bm20_weighted_tile_boundary(0, splits, tiles, first_rel);
                assert(previous == 0);
                for (int split = 1; split <= splits; ++split) {
                    const int next = bm20_weighted_tile_boundary(split, splits, tiles, first_rel);
                    assert(previous <= next && next <= tiles);
                    assert(next == expected(split, splits, tiles, first_rel));
                    previous = next;
                }
                assert(previous == tiles);
            }
        }
    }
    for (int tiles : {0, 1, INT32_MAX / 2, INT32_MAX - 1, INT32_MAX}) {
        for (int first_rel : {0, tiles / 2, tiles}) {
            for (int splits : {1, 16, INT32_MAX / 2, INT32_MAX - 1, INT32_MAX}) {
                for (int split : {0, 1, splits / 2, splits - 1, splits}) {
                    assert(bm20_weighted_tile_boundary(split, splits, tiles, first_rel) ==
                           expected(split, splits, tiles, first_rel));
                }
            }
        }
    }
}
""",
            )
            subprocess.run([
                "g++", "-std=c++17", "-O2", "-fsanitize=signed-integer-overflow",
                "-fno-sanitize-recover=signed-integer-overflow", str(src), "-o", str(exe),
            ], check=True)
            subprocess.run([str(exe)], check=True)

    def test_bm20_weighted_host_split_partials_and_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            exe = self._build_host_attention(d, verify_rel_bias=True)
            splits_to_test = test_inkling_attn_cuda.BM20_WEIGHTED_SPLITS
            heads = slice(9, 12)
            for cancellation in (False, True):
                if cancellation:
                    q, r, proj, sink, gate, k, v = test_inkling_attn_cuda.bm20_weighted_cancellation_inputs()
                    pos = np.array([1056], dtype=np.int32)
                else:
                    pos = np.array([0, 2, 1, 2047, 2052, 2046, *range(2053, 2070), 2**31 - 2, 2**31 - 1],
                                   dtype=np.int32)
                    q = gate = np.zeros((len(pos), 24, 128), dtype=np.float32)
                    r = np.zeros((len(pos), 24, 16), dtype=np.float32)
                    proj = np.zeros((16, 1024), dtype=np.float32)
                    sink = np.zeros((len(pos), 24), dtype=np.float32)
                    sink[:3] = test_inkling_attn_cuda.EMPTY_SPLIT_SINK
                    k = np.zeros((1, 2100, 8, 128), dtype=np.float32)
                    v = np.ones_like(k)
                stride = k.shape[1]
                slots = np.zeros_like(pos)
                starts, lens = inkling_attn_cuda.build_prefill_groups([0, len(pos)] if cancellation else [0, 3, len(pos)], 20)
                for name, data in (("q", q), ("r", r), ("rel_proj", proj), ("sink", sink), ("gate", gate), ("k", k), ("v", v)):
                    _f32_to_bf16_u16(data).tofile(d / f"{name}.bin")
                for name, data in (("starts", starts), ("lens", lens), ("pos", pos), ("slots", slots)):
                    np.asarray(data, dtype=np.int32).tofile(d / f"{name}.bin")

                for extent in test_inkling_attn_cuda.BM20_WEIGHTED_REL_EXTENTS:
                    ref = test_inkling_attn_cuda.reference_inkling_attn(
                        q[:, heads], r[:, heads], proj, sink[:, heads], gate[:, heads],
                        k[:, :, 3:4], v[:, :, 3:4], slots, pos, is_sliding=False, rel_extent=extent,
                    )
                    for splits in splits_to_test:
                        with self.subTest(cancellation=cancellation, extent=extent, splits=splits):
                            subprocess.run([str(exe), str(d), "3", str(splits), str(stride), "20", str(extent)], check=True)
                            out = _bf16_u16_to_f32(np.fromfile(d / "out.bin", dtype=np.uint16)).reshape(q.shape)
                            np.testing.assert_allclose(out[:, heads], ref, rtol=0, atol=2e-4 if cancellation else 4e-3)
                            if cancellation:
                                continue
                            shape = (len(pos), splits, 24)
                            norms = np.fromfile(d / "l.bin", np.float32).reshape(shape)[:, :, heads]
                            if splits > 1:
                                maxima = np.fromfile(d / "m.bin", np.float32).reshape(shape)
                                partials = np.fromfile(d / "o.bin", np.float32).reshape(*shape, 128)
                                np.testing.assert_array_equal(maxima[:3, 0, heads], sink[:3, heads])
                                np.testing.assert_array_equal(norms[:3, 0], 1.0)
                                np.testing.assert_array_equal(partials[:3, 0, heads], 0.0)
                            for start, length in zip(starts[1:], lens[1:]):
                                positions = pos[start:start + length].astype(np.int64)
                                key_ends = np.minimum(positions + 1, stride)
                                tiles = (int(key_ends.max()) + 31) // 32
                                first_rel = min(tiles, max(0, int(positions.min()) - (extent - 1)) // 32) if extent else tiles
                                weight = np.cumsum([0, *([4] * first_rel), *([9] * (tiles - first_rel))])
                                targets = np.arange(splits + 1) * weight[-1] // splits
                                cuts = 32 * (np.searchsorted(weight, targets, side="right") - 1)
                                expected = np.diff(np.minimum(key_ends[:, None], cuts), axis=1)
                                expected[:, 0] += 1  # All logits equal zero, including the sink.
                                np.testing.assert_array_equal(norms[start:start + length], np.repeat(expected[..., None], 3, axis=2))

    def test_bm20_cuda_host_fragment_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            exe = self._build_host_attention(d, verify_rel_bias=True)
            rng = np.random.default_rng(820)
            def random_bf16(*shape):
                return bf16_round(rng.standard_normal(shape, dtype=np.float32) * 0.5)

            # Fixed-point operands keep all 16 product terms and their partial sums exact in FP32.
            proj = np.round(random_bf16(16, 1024) * 64) / 64
            proj[0, 1023] = 10.0  # Make the last in-band key observable.
            for swa in (True, False):
                stride = 1024 if swa else 1042
                k = random_bf16(2, stride, 8, 128)
                v = random_bf16(2, stride, 8, 128)
                for name, data in (("k", k), ("v", v), ("rel_proj", proj)):
                    _f32_to_bf16_u16(data).tofile(d / f"{name}.bin")
                cases = list(test_inkling_attn_cuda.bm20_prefill_cases())
                cases.append((
                    "int32_max_noncontiguous", [0, 2, 5], np.array([0, 0, 1, 1, 1], dtype=np.int32),
                    np.array([0, 1, 2**31 - 1, 2**31 - 3, 2**31 - 2], dtype=np.int32),
                ))
                for label, boundaries, slots, pos in cases:
                    starts, lens = inkling_attn_cuda.build_prefill_groups(boundaries, 20)
                    n = len(pos)
                    q = random_bf16(n, 24, 128)
                    r = np.round(random_bf16(n, 24, 16) * 64) / 64
                    r[:, :, 0] = 1.0
                    sink, gate = random_bf16(n, 24), random_bf16(n, 24, 128)
                    sink[::5, :] = 8
                    # A stray slot inside the second group must produce sink-only
                    # output. Keep the actual group tail active in every case.
                    wrong_slot_row = starts[1] + 1
                    slots[wrong_slot_row] = slots[0]
                    ref_slots = slots.copy()
                    ref_slots[wrong_slot_row] = -1
                    # The host CTA covers KV head 3 and all three of its GQA heads.
                    heads = slice(9, 12)
                    ref = test_inkling_attn_cuda.reference_inkling_attn(
                        q[:, heads], r[:, heads], proj, sink[:, heads], gate[:, heads],
                        k[:, :, 3:4], v[:, :, 3:4], ref_slots, pos, is_sliding=swa,
                    )
                    for name, data in (("q", q), ("r", r), ("sink", sink), ("gate", gate)):
                        _f32_to_bf16_u16(data).tofile(d / f"{name}.bin")
                    for name, data in (("starts", starts), ("lens", lens), ("slots", slots), ("pos", pos)):
                        np.asarray(data, dtype=np.int32).tofile(d / f"{name}.bin")

                    variants = ([(1, 1), (7, 1), (7, 4), (7, 16)] if swa
                                else [(mode, splits) for mode in (0, 8) for splits in (1, 4, 16)])
                    for mode, splits in variants:
                        with self.subTest(swa=swa, mode=mode, case=label, splits=splits):
                            subprocess.run(
                                [str(exe), str(d), str(mode), str(splits), str(stride), "20", "1024"], check=True,
                            )
                            out = _bf16_u16_to_f32(np.fromfile(d / "out.bin", dtype=np.uint16))
                            actual = out.reshape(n, 24, 128)[:, heads]
                            limit = test_inkling_attn_cuda.BM20_FAST_ORACLE_ATOL if mode >= 7 else 4e-3
                            np.testing.assert_allclose(actual, ref, rtol=0, atol=limit, equal_nan=False)
                            if mode != 1:
                                shape = (n, splits, 24)
                                m = np.fromfile(d / "m.bin", np.float32).reshape(shape)[:, :, heads]
                                l = np.fromfile(d / "l.bin", np.float32).reshape(shape)[:, :, heads]
                                o = np.fromfile(d / "o.bin", np.float32).reshape(*shape, 128)[:, :, heads]
                                self.assertTrue(np.isfinite(l).all() and (l >= 0).all())
                                self.assertTrue(np.isfinite(m[l > 0]).all() and np.isfinite(o).all())
                                if mode >= 7:
                                    np.testing.assert_array_equal(m[wrong_slot_row, 0], sink[wrong_slot_row, heads])
                                else:
                                    np.testing.assert_allclose(m[wrong_slot_row, 0], sink[wrong_slot_row, heads], atol=1e-6)
                                np.testing.assert_array_equal(l[wrong_slot_row, 0], 1)
                                np.testing.assert_array_equal(l[wrong_slot_row, 1:], 0)
                                self.assertTrue(np.isneginf(m[l == 0]).all())
                                np.testing.assert_array_equal(o[l == 0], 0)

    def test_bm20_split_recovers_after_negative_score_overflow(self) -> None:
        pos, (q, r, proj, sink, gate, k, v) = test_inkling_attn_cuda.bm20_negative_score_overflow_inputs()
        slots = np.zeros_like(pos)
        heads = slice(9, 12)
        splits = 2
        shape = (len(pos), splits, 24)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            exe = self._build_host_attention(d)
            for name, data in (("q", q), ("r", r), ("rel_proj", proj), ("sink", sink),
                               ("gate", gate), ("k", k), ("v", v)):
                _f32_to_bf16_u16(data).tofile(d / f"{name}.bin")
            for name, data in (("slots", slots), ("pos", pos), ("starts", [0]), ("lens", [len(pos)])):
                np.asarray(data, dtype=np.int32).tofile(d / f"{name}.bin")

            for is_swa, extent, modes in ((True, 0, (2, 7)), (True, 1024, (2, 7)), (False, 0, (3, 8))):
                with np.errstate(over="ignore"):
                    ref = test_inkling_attn_cuda.reference_inkling_attn(
                        q[:, heads], r[:, heads], proj, sink[:, heads], gate[:, heads],
                        k[:, :, 3:4], v[:, :, 3:4], slots, pos, is_sliding=is_swa, rel_extent=extent,
                    )
                for mode in modes:
                    with self.subTest(is_swa=is_swa, extent=extent, mode=mode):
                        subprocess.run(
                            [str(exe), str(d), str(mode), str(splits), str(k.shape[1]),
                             "20", "1024", str(extent)], check=True,
                        )
                        out = _bf16_u16_to_f32(np.fromfile(d / "out.bin", dtype=np.uint16)).reshape(q.shape)
                        o = np.fromfile(d / "o.bin", np.float32).reshape(*shape, 128)
                        m = np.fromfile(d / "m.bin", np.float32).reshape(shape)
                        l = np.fromfile(d / "l.bin", np.float32).reshape(shape)
                        test_inkling_attn_cuda.assert_bm20_overflow_recovery(
                            out[:, heads], ref, o[:, :, heads], m[:, :, heads], l[:, :, heads],
                        )

    def test_bm80_cuda_host_fragment_and_merge_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            exe = self._build_host_attention(d, verify_rel_bias=True)
            rng = np.random.default_rng(822)

            def random_bf16(*shape):
                return bf16_round(rng.standard_normal(shape, dtype=np.float32) * 0.5)

            stride = 1067
            heads = slice(9, 12)
            k, v = (random_bf16(2, stride, 8, 128) for _ in range(2))
            proj = np.round(random_bf16(16, 1024) * 64) / 64
            proj[0, 1023] = 10.0
            for name, data in (("k", k), ("v", v), ("rel_proj", proj)):
                _f32_to_bf16_u16(data).tofile(d / f"{name}.bin")

            lengths = [*test_inkling_attn_cuda.BM80_GROUP_LENGTHS, 11]
            boundaries = np.cumsum([0, *lengths]).tolist()
            starts, lens = inkling_attn_cuda.build_prefill_groups(boundaries, 80)
            rows = boundaries[-1]
            slots = np.repeat(np.arange(len(lengths), dtype=np.int32) % 2, lengths)
            pos = np.concatenate((
                *(np.arange(length, dtype=np.int32) + (0 if length <= 5 else 1010) for length in lengths[:-1]),
                np.array([1033, 1030, 1032, 1036, 1040, *range(2**31 - 5, 2**31), 1023], dtype=np.int32),
            ))
            # Validate both a mismatched slot in a live group and a negative position.
            invalid = [starts[4] + 31, starts[4] + 60]
            slots[invalid[0]] ^= 1
            pos[invalid[1]] = -1
            ref_slots = slots.copy()
            ref_slots[invalid] = -1
            q = random_bf16(rows, 24, 128)
            r = np.round(random_bf16(rows, 24, 16) * 64) / 64
            r[:, :, 0] = 1.0
            sink, gate = random_bf16(rows, 24), random_bf16(rows, 24, 128)
            sink[::5, :] = 8.0
            ref = test_inkling_attn_cuda.reference_inkling_attn(
                q[:, heads], r[:, heads], proj, sink[:, heads], gate[:, heads],
                k[:, :, 3:4], v[:, :, 3:4], ref_slots, pos, is_sliding=False,
            )
            for name, data in (("q", q), ("r", r), ("sink", sink), ("gate", gate)):
                _f32_to_bf16_u16(data).tofile(d / f"{name}.bin")
            for name, data in (("starts", starts), ("lens", lens), ("slots", slots), ("pos", pos)):
                np.asarray(data, dtype=np.int32).tofile(d / f"{name}.bin")
            for splits in (1, 4, 16):
                with self.subTest(splits=splits):
                    subprocess.run([str(exe), str(d), "0", str(splits), str(stride), "80"], check=True)
                    out = _bf16_u16_to_f32(np.fromfile(d / "out.bin", dtype=np.uint16))
                    np.testing.assert_allclose(out.reshape(q.shape)[:, heads], ref, rtol=0, atol=4e-3)
                    shape = (rows, splits, 24)
                    m = np.fromfile(d / "m.bin", np.float32).reshape(shape)[:, :, heads]
                    l = np.fromfile(d / "l.bin", np.float32).reshape(shape)[:, :, heads]
                    o = np.fromfile(d / "o.bin", np.float32).reshape(*shape, 128)[:, :, heads]
                    self.assertTrue(np.isfinite(l).all() and (l >= 0).all())
                    self.assertTrue(np.isfinite(m[l > 0]).all() and np.isfinite(o).all())
                    np.testing.assert_allclose(m[invalid, 0], sink[invalid, heads], atol=1e-6)
                    np.testing.assert_array_equal(l[invalid, 0], 1)
                    np.testing.assert_array_equal(l[invalid, 1:], 0)
                    self.assertTrue(np.isneginf(m[l == 0]).all())
                    np.testing.assert_array_equal(o[l == 0], 0)

    def test_swa_split_cuda_host_fragment_and_merge_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            exe = self._build_host_attention(d)
            rng = np.random.default_rng(814)

            def random_bf16(shape, std, mean=0.0):
                return bf16_round(rng.normal(mean, std, shape).astype(np.float32))

            proj = random_bf16((16, 1024), 0.3)
            proj[0, 1023] = 2.5
            # The 19- and 20-query groups exercise all four BM20 warps.
            cases = [
                (i % 2, list(range(first, first + t)))
                for i, first in enumerate((0, 511, 1023, 2560, 2**31 - 8))
                for t in (1, 4, 5, 8)
            ] + [
                (0, list(range(1279, 1279 + 19))),
                (1, [2**31 - 19, 2**31 - 20, *range(2**31 - 18, 2**31)]),
                (-1, [1023, 1024]), (0, [-1, -1]), (1, [2560, -1, 2562, 2563]),
            ]
            slots = np.asarray([slot for slot, seq in cases for _ in seq], dtype=np.int32)
            pos = np.asarray([p for _, seq in cases for p in seq], dtype=np.int32)
            boundaries = np.cumsum([0, *(len(seq) for _, seq in cases)]).tolist()
            rows = pos.size
            q = random_bf16((rows, 24, 128), 0.35)
            r = random_bf16((rows, 24, 16), 0.35)
            r[:, :, 0] = 1.0
            sink = random_bf16((rows, 24), 1.5)
            gate = np.zeros_like(q)
            for name, data in (("q", q), ("r", r), ("rel_proj", proj), ("sink", sink), ("gate", gate)):
                _f32_to_bf16_u16(data).tofile(d / f"{name}.bin")
            pos.tofile(d / "pos.bin")
            slots.tofile(d / "slots.bin")

            heads = slice(9, 12)
            invalid = (pos < 0) | (slots < 0)
            first_tile = (pos >= 0) & (pos < 8)
            launches = [(1, 8, False), (5, 8, False), (20, 8, False)]
            launches.extend((20, splits, False) for splits in test_inkling_attn_cuda.BM20_SPLITS)
            launches.append((20, 16, True))
            for stride, window in ((1024, 0), (1280, 1009), (1280, 1024)):
                k = random_bf16((2, stride, 8, 128), 0.35)
                v = random_bf16(k.shape, 0.09, mean=0.75)
                _f32_to_bf16_u16(k).tofile(d / "k.bin")
                _f32_to_bf16_u16(v).tofile(d / "v.bin")
                ref = test_inkling_attn_cuda.reference_inkling_attn(
                    q[:, heads], r[:, heads], proj, sink[:, heads], gate[:, heads],
                    k[:, :, 3:4], v[:, :, 3:4], slots, pos,
                    is_sliding=True, sliding_window_size=window,
                )
                for width, splits, tc in launches:
                    with self.subTest(stride=stride, window=window, width=width, splits=splits, tc=tc):
                        starts, lens = (
                            (range(rows), [1] * rows) if width == 1
                            else inkling_attn_cuda.build_prefill_groups(boundaries, width)
                        )
                        np.asarray(starts, dtype=np.int32).tofile(d / "starts.bin")
                        np.asarray(lens, dtype=np.int32).tofile(d / "lens.bin")
                        outputs = []
                        for mode, count in ((4, 1), (5, splits)) if tc else ((1, 1), (2, splits)):
                            subprocess.run(
                                [str(exe), str(d), str(mode), str(count), str(stride), str(width), str(window)],
                                check=True,
                            )
                            raw = np.fromfile(d / "out.bin", dtype=np.uint16)
                            outputs.append(_bf16_u16_to_f32(raw).reshape(rows, 24, 128)[:, heads])
                        direct, merged = outputs
                        self.assertTrue(np.isfinite(merged).all() and np.isfinite(direct).all())
                        test_inkling_attn_cuda.assert_swa_split_parity(merged, ref, direct)
                        self.assertLessEqual(_max_bf16_ulp(merged, direct), 1)
                        self.assertLessEqual(_max_bf16_ulp(merged, ref), 1)
                        np.testing.assert_array_equal(merged[invalid], 0)

                        shape = (rows, splits, 24)
                        m = np.fromfile(d / "m.bin", np.float32).reshape(shape)[:, :, heads]
                        l = np.fromfile(d / "l.bin", np.float32).reshape(shape)[:, :, heads]
                        o = np.fromfile(d / "o.bin", np.float32).reshape(*shape, 128)[:, :, heads]
                        self.assertTrue(np.isfinite(l).all() and (l >= 0).all())
                        # Floor partitioning assigns a one-tile sequence to the last split.
                        sink_only = invalid | ((splits > 1) & first_tile)
                        if width == inkling_attn_cuda.BM_Q:
                            sink_only = np.zeros(rows, dtype=bool)
                            effective_window = window or inkling_attn_cuda.SLIDING_WINDOW
                            bn = inkling_attn_cuda.BN
                            log2e = np.float32(1.4426950408889634)
                            ln2 = np.float32(0.6931471805599453)
                            for start, length in zip(starts, lens, strict=True):
                                group = slice(start, start + length)
                                group_slot = slots[start]
                                valid = (
                                    (group_slot >= 0) & (slots[group] == group_slot) & (pos[group] >= 0)
                                )
                                key_positions = pos[group][valid]
                                num_tiles = 0
                                if key_positions.size:
                                    key_start = max(0, int(key_positions.min()) + 1 - effective_window)
                                    key_end = int(key_positions.max()) + 1
                                    num_tiles = (key_end - key_start + bn - 1) // bn

                                # Split 0 starts at tile 0 and ends at floor(num_tiles / splits).
                                tile_end = num_tiles // splits
                                sink_f32 = sink[group, heads]
                                actual_m = m[group, 0]
                                if tile_end == 0:
                                    sink_only[group] = True
                                    np.testing.assert_array_equal(
                                        actual_m.view(np.uint32), sink_f32.view(np.uint32),
                                    )
                                else:
                                    sink_only[group] = ~valid
                                    round_trip = (sink_f32[~valid] * log2e) * ln2
                                    np.testing.assert_array_equal(
                                        actual_m[~valid].view(np.uint32), round_trip.view(np.uint32),
                                    )
                        else:
                            np.testing.assert_array_equal(m[sink_only, 0], sink[sink_only, heads])
                        np.testing.assert_array_equal(l[sink_only, 0], 1)
                        np.testing.assert_array_equal(o[sink_only, 0], 0)
                        np.testing.assert_array_equal(l[pos == 0, 1:-1], 0)
                        np.testing.assert_array_equal(l[invalid, 1:], 0)
                        self.assertTrue(np.isneginf(m[l == 0]).all())
                        np.testing.assert_array_equal(o[l == 0], 0)

    def test_assert_swa_split_parity_retains_oracle_floor_when_unsplit_delta_exceeds_floor(self) -> None:
        ref = np.asarray([0.0], dtype=np.float32)
        direct = np.asarray([-(2.0 ** -14)], dtype=np.float32)
        split = np.asarray([5.0 * (2.0 ** -15)], dtype=np.float32)
        split_error, unsplit_delta = test_inkling_attn_cuda.assert_swa_split_parity(split, ref, direct)
        self.assertAlmostEqual(split_error, 5.0 * (2.0 ** -15))
        self.assertGreater(unsplit_delta, test_inkling_attn_cuda.SWA_SPLIT_ORACLE_ATOL)

    def test_swa_split_preserves_signed_value_cancellation_residual(self) -> None:
        window = inkling_attn_cuda.SLIDING_WINDOW
        heads = slice(9, 12)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            exe = self._build_host_attention(d)
            for name, data in (("starts", [0]), ("lens", [1]), ("slots", [0])):
                np.asarray(data, dtype=np.int32).tofile(d / f"{name}.bin")

            for stride, widths in (
                (window, (1, inkling_attn_cuda.BM_Q, inkling_attn_cuda.BM20_Q)),
                (test_inkling_attn_cuda.SWA_CHUNK_RING_STRIDE, (inkling_attn_cuda.BM20_Q,)),
            ):
                for position, dominant_key, dominant_logit in test_inkling_attn_cuda.SWA_SPLIT_CANCELLATION_CASES:
                    pos = np.asarray([position], dtype=np.int32)
                    pos.tofile(d / "pos.bin")
                    splits = 8 if position < 2 else inkling_attn_cuda.swa_attn_splits(1, position, window, 74)
                    q, r, proj, sink, gate, k, v = test_inkling_attn_cuda.swa_split_cancellation_inputs(
                        position, dominant_key=dominant_key, dominant_logit=dominant_logit, stride=stride,
                    )
                    for name, data in (
                        ("q", q), ("r", r), ("rel_proj", proj), ("sink", sink),
                        ("gate", gate), ("k", k), ("v", v),
                    ):
                        _f32_to_bf16_u16(data).tofile(d / f"{name}.bin")
                    ref = test_inkling_attn_cuda.reference_inkling_attn(
                        q[:, heads], r[:, heads], proj, sink[:, heads], gate[:, heads],
                        k[:, :, 3:4], v[:, :, 3:4], [0], pos, is_sliding=True,
                    )
                    variants = [(width, False) for width in widths]
                    if inkling_attn_cuda.BM20_Q in widths:
                        variants.append((inkling_attn_cuda.BM20_Q, True))
                    for width, tc in variants:
                        with self.subTest(
                            position=position, dominant_key=dominant_key, dominant_logit=dominant_logit,
                            width=width, stride=stride, splits=splits, tc=tc,
                        ):
                            outputs = []
                            for mode, count in ((4, 1), (5, splits)) if tc else ((1, 1), (2, splits)):
                                subprocess.run(
                                    [str(exe), str(d), str(mode), str(count), str(stride), str(width)],
                                    check=True,
                                )
                                raw = np.fromfile(d / "out.bin", dtype=np.uint16)
                                outputs.append(_bf16_u16_to_f32(raw).reshape(q.shape)[:, heads])
                            direct, merged = outputs
                            test_inkling_attn_cuda.assert_swa_split_parity(merged, ref, direct)

    def test_fast_merge_matches_legacy_bit_for_bit(self) -> None:
        rng = np.random.default_rng(3702)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            exe = self._build_host_attention(d)
            for splits in test_inkling_attn_cuda.FAST_MERGE_SPLITS:
                with self.subTest(splits=splits):
                    o, m, l, gate = test_inkling_attn_cuda.fast_merge_inputs(rng, splits)
                    for name, data in (("o", o), ("m", m), ("l", l), ("gate", _f32_to_bf16_u16(gate))):
                        data.tofile(d / f"{name}.bin")
                    subprocess.run([str(exe), str(d), "6", str(splits), "0"], check=True)
                    before, after = (np.fromfile(d / f"{name}.bin", dtype=np.uint16).reshape(gate.shape)
                                     for name in ("legacy", "fast"))
                    np.testing.assert_array_equal(after, before)
                    self.assertTrue(np.isfinite(_bf16_u16_to_f32(after)).all())
                    np.testing.assert_array_equal(after[1, 1::2], 0)
                    if splits >= 2:
                        np.testing.assert_array_equal(after[0, 0], 0x3F00)
                        np.testing.assert_array_equal(after[0, 2], 0)

    def test_swa_chunk_matches_sequential_at_both_wrap_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            exe = self._build_host_attention(d)
            window = inkling_attn_cuda.SLIDING_WINDOW
            wide = test_inkling_attn_cuda.SWA_CHUNK_RING_STRIDE
            projection = np.zeros((16, 1024), dtype=np.float32)
            projection[0, window - 1] = 16
            for name, data in (
                ("rel_proj", projection),
                ("q_scale", np.ones((24, 128), dtype=np.float32)),
                ("rel_scale", np.ones((24, 16), dtype=np.float32)),
            ):
                _f32_to_bf16_u16(data).tofile(d / f"{name}.bin")
            for start in test_inkling_attn_cuda.SWA_CHUNK_STARTS:
                for stride, width, sequential_run in (
                    (window, 1, True),
                    (wide, 1, False),
                    (wide, 5, False),
                    (wide, 20, False),
                    (window, 1, False),
                ):
                    with self.subTest(start=start, stride=stride, width=width, sequential=sequential_run):
                        positions, initial_v = test_inkling_attn_cuda.swa_chunk_wrap_inputs(start, stride)
                        _f32_to_bf16_u16(initial_v).tofile(d / "v.bin")
                        np.zeros_like(initial_v, dtype=np.uint16).tofile(d / "k.bin")
                        chunks = np.split(positions, len(positions)) if sequential_run else [positions]
                        outputs = []
                        for pos in chunks:
                            m = len(pos)
                            q = np.zeros((m, 24, 128), dtype=np.float32)
                            r = np.zeros((m, 24, 16), dtype=np.float32)
                            r[:, :, 0] = 1
                            k = np.zeros((m, 8, 128), dtype=np.float32)
                            for name, data in (
                                ("q_in", q), ("r_in", r), ("k_in", k), ("v_in", k - 1),
                                ("sink", np.zeros((m, 24), dtype=np.float32)), ("gate", q),
                            ):
                                _f32_to_bf16_u16(data).tofile(d / f"{name}.bin")
                            slots = np.zeros(m, dtype=np.int32)
                            pos.tofile(d / "positions.bin")
                            slots.tofile(d / "slot_ids.bin")
                            self._run_host_bin([
                                "qkv_prep", str(d), str(m), "1", str(stride), str(window),
                                "1", "0", "0", "8", "8", "1e-5", "0",
                            ])
                            for dest, src in (("q", "q_out"), ("r", "r_out"), ("k", "k_cache_out"), ("v", "v_cache_out")):
                                (d / f"{src}.bin").replace(d / f"{dest}.bin")
                            starts, lens = (
                                (range(m), [1] * m)
                                if width == 1
                                else inkling_attn_cuda.build_prefill_groups([0, m], width)
                            )
                            for name, data in (("slots", slots), ("pos", pos), ("starts", starts), ("lens", lens)):
                                np.asarray(data, dtype=np.int32).tofile(d / f"{name}.bin")
                            subprocess.run([str(exe), str(d), "1", "1", str(stride), str(width)], check=True)
                            raw = np.fromfile(d / "out.bin", dtype=np.uint16).reshape(m, 24, 128)
                            outputs.append(_bf16_u16_to_f32(raw[:, 9:12]))
                        actual = np.concatenate(outputs)
                        if sequential_run:
                            np.testing.assert_array_equal(actual, 0.5)
                            sequential = actual
                        elif stride == window:
                            # The next token overwrites the oldest visible row for each earlier query.
                            np.testing.assert_array_equal(actual[:-1], -0.5)
                            np.testing.assert_array_equal(actual[-1:], 0.5)
                        else:
                            np.testing.assert_array_equal(actual, sequential)

    def test_host_cpp_bm5_swa_prefill_mma_fragment_parity(self) -> None:
        rng = np.random.default_rng(505)
        num_slots = 3
        k_cache = bf16_round(rng.standard_normal((num_slots, 1024, 8, 128), dtype=np.float32) * 0.3)
        v_cache = bf16_round(rng.standard_normal((num_slots, 1024, 8, 128), dtype=np.float32) * 0.3)
        rel_proj = bf16_round(rng.standard_normal((16, 1024), dtype=np.float32) * 0.25)
        scale = 1.0 / math.sqrt(128.0)

        cases = [
            # Every q_len = 1..5 with causal intra-group positions (100..104)
            (f"qlen_{ql}_causal", [0, ql], np.zeros((ql,), dtype=np.int32), np.arange(100, 100 + ql, dtype=np.int32))
            for ql in range(1, 6)
        ] + [
            # SWA ring wrap crossing 1023 -> 1024 within one BM5 group
            (
                "swa_ring_wrap_cross_1024",
                [0, 5],
                np.zeros((5,), dtype=np.int32),
                np.array([1022, 1023, 1024, 1025, 1026], dtype=np.int32),
            ),
            # Wide position span inside a group -> exercises empty tiles for earlier queries (pos=0)
            (
                "swa_empty_tile_for_early_query",
                [0, 5],
                np.zeros((5,), dtype=np.int32),
                np.array([0, 31, 32, 1023, 1350], dtype=np.int32),
            ),
            # Multi-slot batch: 3 distinct slots with lengths 7, 3, 5 (groups never cross slots)
            (
                "multi_slot_3seqs",
                [0, 7, 10, 15],
                np.array([0] * 7 + [1] * 3 + [2] * 5, dtype=np.int32),
                np.array([98, 99, 100, 101, 102, 103, 104, 0, 1, 2, 1022, 1023, 1024, 1025, 1026], dtype=np.int32),
            ),
        ]

        for label, seq_starts, slots, positions in cases:
            m = int(positions.shape[0])
            g_starts, g_lens = inkling_attn_cuda.build_bm5_groups(seq_starts)
            q = bf16_round(rng.standard_normal((m, 24, 128), dtype=np.float32) * 0.35)
            r = bf16_round(rng.standard_normal((m, 24, 16), dtype=np.float32) * 0.35)
            sinks = bf16_round(rng.standard_normal((m, 24), dtype=np.float32) * 1.5)
            if m >= 5 and label == "qlen_5_causal":
                # Stress sink dominance on row 3 (maps to MMA r1 in 8..14!)
                sinks[3, :] = bf16_round(np.full((24,), 12.0, dtype=np.float32))
                sinks[4, :] = bf16_round(np.full((24,), -12.0, dtype=np.float32))
            gate = bf16_round(rng.standard_normal((m, 24, 128), dtype=np.float32) * 0.8)

            ref = test_inkling_attn_cuda.reference_inkling_attn(
                q, r, rel_proj, sinks, gate, k_cache, v_cache, slots, positions,
                is_sliding=True, sliding_window_size=1024, rel_extent=1024, scale=scale,
            )

            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                _f32_to_bf16_u16(q).tofile(d / "q.bin")
                _f32_to_bf16_u16(r).tofile(d / "r.bin")
                _f32_to_bf16_u16(rel_proj).tofile(d / "rel_proj.bin")
                _f32_to_bf16_u16(sinks).tofile(d / "sink_logits.bin")
                _f32_to_bf16_u16(gate).tofile(d / "gate_attn.bin")
                _f32_to_bf16_u16(k_cache).tofile(d / "k_cache.bin")
                _f32_to_bf16_u16(v_cache).tofile(d / "v_cache.bin")
                slots.tofile(d / "slot_ids.bin")
                positions.tofile(d / "positions.bin")
                np.array(g_starts, dtype=np.int32).tofile(d / "group_starts.bin")
                np.array(g_lens, dtype=np.int32).tofile(d / "group_lens.bin")

                self._run_host_bin([
                    "inkling_attn_bm5", str(d),
                    str(m), str(len(g_starts)), "1024", "1024", "1024", "1", "1", repr(scale),
                ])
                got = _bf16_u16_to_f32(np.fromfile(d / "out.bin", dtype=np.uint16)).reshape(ref.shape)
                max_err = float(np.max(np.abs(got - ref)))
                mean_err = float(np.mean(np.abs(got - ref)))
                self.assertLess(max_err, 3e-3, msg=f"BM5 SWA {label} max_err={max_err}")
                self.assertLess(mean_err, 1e-4, msg=f"BM5 SWA {label} mean_err={mean_err}")
                if label == "qlen_5_causal":
                    # Row 3 (r1 = 9..11) sink dominance must drive output near 0.
                    self.assertLess(float(np.max(np.abs(got[3]))), 5e-4)

    def test_host_cpp_bm5_global_prefill_split_k_and_merge_parity(self) -> None:
        rng = np.random.default_rng(606)
        num_slots = 2
        stride = 1300
        k_cache = bf16_round(rng.standard_normal((num_slots, stride, 8, 128), dtype=np.float32) * 0.3)
        v_cache = bf16_round(rng.standard_normal((num_slots, stride, 8, 128), dtype=np.float32) * 0.3)
        rel_proj = bf16_round(rng.standard_normal((16, 1024), dtype=np.float32) * 0.3)
        scale = 1.0 / math.sqrt(128.0)

        cases = [
            (
                "causal_bm5_100_104",
                [0, 5],
                np.zeros((5,), dtype=np.int32),
                np.array([100, 101, 102, 103, 104], dtype=np.int32),
                (1, 2, 4, 8),
            ),
            (
                "dist1024_and_empty_splits",
                [0, 6],
                np.zeros((6,), dtype=np.int32),
                np.array([0, 1, 1023, 1024, 1055, 1299], dtype=np.int32),
                (1, 2, 4, 8, 16),
            ),
            (
                "multi_slot_global",
                [0, 7, 12],
                np.array([0] * 7 + [1] * 5, dtype=np.int32),
                np.array([0, 1, 31, 32, 100, 101, 102, 1022, 1023, 1024, 1025, 1299], dtype=np.int32),
                (1, 4, 8),
            ),
        ]

        for label, seq_starts, slots, positions, split_counts in cases:
            m = int(positions.shape[0])
            g_starts, g_lens = inkling_attn_cuda.build_bm5_groups(seq_starts)
            q = bf16_round(rng.standard_normal((m, 24, 128), dtype=np.float32) * 0.35)
            r = bf16_round(rng.standard_normal((m, 24, 16), dtype=np.float32) * 0.35)
            sinks = bf16_round(rng.standard_normal((m, 24), dtype=np.float32) * 1.5)
            gate = bf16_round(rng.standard_normal((m, 24, 128), dtype=np.float32) * 0.8)

            ref = test_inkling_attn_cuda.reference_inkling_attn(
                q, r, rel_proj, sinks, gate, k_cache, v_cache, slots, positions,
                is_sliding=False, sliding_window_size=0, rel_extent=1024, scale=scale,
            )

            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                _f32_to_bf16_u16(q).tofile(d / "q.bin")
                _f32_to_bf16_u16(r).tofile(d / "r.bin")
                _f32_to_bf16_u16(rel_proj).tofile(d / "rel_proj.bin")
                _f32_to_bf16_u16(sinks).tofile(d / "sink_logits.bin")
                _f32_to_bf16_u16(gate).tofile(d / "gate_attn.bin")
                _f32_to_bf16_u16(k_cache).tofile(d / "k_cache.bin")
                _f32_to_bf16_u16(v_cache).tofile(d / "v_cache.bin")
                slots.tofile(d / "slot_ids.bin")
                positions.tofile(d / "positions.bin")
                np.array(g_starts, dtype=np.int32).tofile(d / "group_starts.bin")
                np.array(g_lens, dtype=np.int32).tofile(d / "group_lens.bin")

                got_by_split = {}
                for splits in split_counts:
                    self._run_host_bin([
                        "inkling_attn_bm5", str(d),
                        str(m), str(len(g_starts)), str(stride), "0", "1024", "0", str(splits), repr(scale),
                    ])
                    got = _bf16_u16_to_f32(np.fromfile(d / "out.bin", dtype=np.uint16)).reshape(ref.shape)
                    max_err = float(np.max(np.abs(got - ref)))
                    mean_err = float(np.mean(np.abs(got - ref)))
                    self.assertLess(max_err, 3e-3, msg=f"BM5 Global {label} splits={splits} max_err={max_err}")
                    self.assertLess(mean_err, 1e-4, msg=f"BM5 Global {label} splits={splits} mean_err={mean_err}")
                    got_by_split[splits] = got

                for splits in split_counts[1:]:
                    diff = float(np.max(np.abs(got_by_split[splits] - got_by_split[1])))
                    self.assertLess(diff, 2e-3, msg=f"BM5 split-K drift {label} splits={splits} vs 1: {diff}")


if __name__ == "__main__":
    unittest.main()
