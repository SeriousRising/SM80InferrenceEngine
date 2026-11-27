// SPDX-License-Identifier: Apache-2.0
// Raw SM80 CUDA Hyper-Connections kernel pack (Wave Q5c).
//
// Five entry points in one SM80 cubin (`hc_cuda.cubin`), zero PyTorch headers,
// 0 B stack frame / register spills:
//   1. hc_combine_norm_cuda: fused residual stream combine + Gemma RMSNorm
//      (H = 2560, HC = 4, vectorized 16B uint4 loads/stores, 256 threads/CTA,
//       exact IEEE combine/norm rounding for <= 1 ULP parity).
//   2. hc_down_bf16_fused_cuda: single-launch fused BF16 hc_down GEMM +
//      lowrank SiLU(x/4) + injection extract (1 <= M <= 16, K % 64 == 0,
//      Grid=(N, 1, 1), Block=(128, 1, 1), 5-deep LDG.E.128 ring pipeline).
//   3. hc_down_w8a16_fused_cuda: single-launch fused W8A16 hc_down GEMM +
//      lowrank SiLU(x/4) + injection extract (int8 [N, K] + FP32 scales[N],
//      Grid=(N, 1, 1), Block=(128, 1, 1), 5x upfront LDG.E.128 MLP, 0 I2F).
//   4. hc_up_gated_mix_bf16_cuda: fused BF16 hc_up (K=320, N=10240) +
//      hc_gated_mix_chunks (Grid=(320, 1, 1), Block=(128, 1, 1), 8 cols/CTA,
//      5-deep LDG.E.128 ring pipeline overlapped with s_lowrank load).
//   5. hc_up_gated_mix_w8a16_cuda: fused W8A16 hc_up + hc_gated_mix_chunks
//      (Grid=(320, 1, 1), Block=(128, 1, 1), 8 cols/CTA, 5x upfront LDG.E.128
//      MLP overlapped with s_lowrank load, 0 I2F).

#include <cuda_bf16.h>
#include <cstdint>
#include <math.h>

namespace {

constexpr int HC_H = 2560;
constexpr int HC_STREAMS = 4;
constexpr int HC_R = 320;
constexpr int HC_MAX_M = 16;
constexpr int HC_DOWN_OUT_COLS = HC_R + HC_STREAMS;  // 324
constexpr int HC_UP_N_TILE = 8;
constexpr int HC_R_VEC8 = HC_R / 8;                  // 40 uint4 (8 BF16 each)

__device__ __forceinline__ float sigmoid_f32(float x) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float pair_sum_sq(uint32_t pair) {
  const float lo = __uint_as_float(pair << 16);
  const float hi = __uint_as_float(pair & 0xffff0000u);
  // BF16 * BF16 has <= 16 mantissa bits, so lo*lo and hi*hi are exact in FP32.
  return __fmaf_rn(hi, hi, lo * lo);
}

__device__ __forceinline__ float vec_sum_sq(uint4 v) {
  return (pair_sum_sq(v.x) + pair_sum_sq(v.y)) +
         (pair_sum_sq(v.z) + pair_sum_sq(v.w));
}

__device__ __forceinline__ uint32_t combine_pair_bf16(
    uint32_t s_pair, uint32_t b_pair, float inj_w) {
  const float s0 = __uint_as_float(s_pair << 16);
  const float s1 = __uint_as_float(s_pair & 0xffff0000u);
  const float b0 = __uint_as_float(b_pair << 16);
  const float b1 = __uint_as_float(b_pair & 0xffff0000u);
  // Explicit separate mul + add avoids FMA divergence from eager PyTorch/Triton,
  // preventing 1-ULP combined diffs from amplifying to 2-ULP normalized diffs.
  return pack_bf16x2_rn(
      __fadd_rn(s0, __fmul_rn(inj_w, b0)),
      __fadd_rn(s1, __fmul_rn(inj_w, b1)));
}

__device__ __forceinline__ uint4 combine_vec_bf16(
    uint4 s_vec, uint4 b_vec, float inj_w) {
  return make_uint4(
      combine_pair_bf16(s_vec.x, b_vec.x, inj_w),
      combine_pair_bf16(s_vec.y, b_vec.y, inj_w),
      combine_pair_bf16(s_vec.z, b_vec.z, inj_w),
      combine_pair_bf16(s_vec.w, b_vec.w, inj_w));
}

__device__ __forceinline__ uint32_t norm_pair_bf16(
    uint32_t c_pair, uint32_t w_pair, float scale) {
  const float c0 = __uint_as_float(c_pair << 16);
  const float c1 = __uint_as_float(c_pair & 0xffff0000u);
  const float w0 = __uint_as_float(w_pair << 16);
  const float w1 = __uint_as_float(w_pair & 0xffff0000u);
  return pack_bf16x2_rn(
      __fmul_rn(__fmul_rn(c0, scale), __fadd_rn(1.0f, w0)),
      __fmul_rn(__fmul_rn(c1, scale), __fadd_rn(1.0f, w1)));
}

__device__ __forceinline__ uint4 norm_vec_bf16(
    uint4 c_vec, uint4 w_vec, float scale) {
  return make_uint4(
      norm_pair_bf16(c_vec.x, w_vec.x, scale),
      norm_pair_bf16(c_vec.y, w_vec.y, scale),
      norm_pair_bf16(c_vec.z, w_vec.z, scale),
      norm_pair_bf16(c_vec.w, w_vec.w, scale));
}

// Exact signed int8x4 -> FP32x4 via IEEE-754 biased mantissa insertion.
// Uses PRMT + FSUB on SM80's 64-wide INT32/FP32 pipes (zero XU/I2F ops).
// Explicit __fsub_rn prevents reassociation with downstream FMAs.
__device__ __forceinline__ void unpack_s8x4_f32(
    uint32_t packed, float& f0, float& f1, float& f2, float& f3) {
  const uint32_t biased = packed ^ 0x80808080u;
  constexpr float kBias = 8388736.0f;  // 2^23 + 128
  f0 = __fsub_rn(__uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7650u)), kBias);
  f1 = __fsub_rn(__uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7651u)), kBias);
  f2 = __fsub_rn(__uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7652u)), kBias);
  f3 = __fsub_rn(__uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7653u)), kBias);
}

__device__ __forceinline__ void unpack_bf16x8_f32(
    uint4 v,
    float& f0,
    float& f1,
    float& f2,
    float& f3,
    float& f4,
    float& f5,
    float& f6,
    float& f7) {
  f0 = __uint_as_float(v.x << 16);
  f1 = __uint_as_float(v.x & 0xffff0000u);
  f2 = __uint_as_float(v.y << 16);
  f3 = __uint_as_float(v.y & 0xffff0000u);
  f4 = __uint_as_float(v.z << 16);
  f5 = __uint_as_float(v.z & 0xffff0000u);
  f6 = __uint_as_float(v.w << 16);
  f7 = __uint_as_float(v.w & 0xffff0000u);
}

__device__ __forceinline__ float dot8_bf16_f32(
    float acc,
    uint4 xv,
    float w0,
    float w1,
    float w2,
    float w3,
    float w4,
    float w5,
    float w6,
    float w7) {
  acc = __fmaf_rn(__uint_as_float(xv.x << 16), w0, acc);
  acc = __fmaf_rn(__uint_as_float(xv.x & 0xffff0000u), w1, acc);
  acc = __fmaf_rn(__uint_as_float(xv.y << 16), w2, acc);
  acc = __fmaf_rn(__uint_as_float(xv.y & 0xffff0000u), w3, acc);
  acc = __fmaf_rn(__uint_as_float(xv.z << 16), w4, acc);
  acc = __fmaf_rn(__uint_as_float(xv.z & 0xffff0000u), w5, acc);
  acc = __fmaf_rn(__uint_as_float(xv.w << 16), w6, acc);
  acc = __fmaf_rn(__uint_as_float(xv.w & 0xffff0000u), w7, acc);
  return acc;
}

template <int M_CAP, bool M_EXACT>
__device__ __forceinline__ void accumulate_bf16_chunk_gmem(
    float (&acc)[M_CAP],
    const uint4* __restrict__ x4,
    int64_t x_chunks,
    int32_t m,
    int chunk,
    uint4 wv) {
  float w0, w1, w2, w3, w4, w5, w6, w7;
  unpack_bf16x8_f32(wv, w0, w1, w2, w3, w4, w5, w6, w7);
#pragma unroll
  for (int r = 0; r < M_CAP; ++r) {
    if (M_EXACT || r < m) {
      const uint4 xv = __ldg(x4 + static_cast<int64_t>(r) * x_chunks + chunk);
      acc[r] = dot8_bf16_f32(acc[r], xv, w0, w1, w2, w3, w4, w5, w6, w7);
    }
  }
}

template <int M_CAP, bool M_EXACT>
__device__ __forceinline__ void accumulate_w8_chunk_gmem(
    float (&acc)[M_CAP],
    const uint4* __restrict__ x4,
    int64_t x_chunks,
    int32_t m,
    int w_chunk,
    uint4 wq) {
  float w0, w1, w2, w3, w4, w5, w6, w7;
  const int64_t x_col0 = static_cast<int64_t>(w_chunk) * 2;
  unpack_s8x4_f32(wq.x, w0, w1, w2, w3);
  unpack_s8x4_f32(wq.y, w4, w5, w6, w7);
#pragma unroll
  for (int r = 0; r < M_CAP; ++r) {
    if (M_EXACT || r < m) {
      const uint4 xv = __ldg(x4 + static_cast<int64_t>(r) * x_chunks + x_col0);
      acc[r] = dot8_bf16_f32(acc[r], xv, w0, w1, w2, w3, w4, w5, w6, w7);
    }
  }

  const int64_t x_col1 = x_col0 + 1;
  unpack_s8x4_f32(wq.z, w0, w1, w2, w3);
  unpack_s8x4_f32(wq.w, w4, w5, w6, w7);
#pragma unroll
  for (int r = 0; r < M_CAP; ++r) {
    if (M_EXACT || r < m) {
      const uint4 xv = __ldg(x4 + static_cast<int64_t>(r) * x_chunks + x_col1);
      acc[r] = dot8_bf16_f32(acc[r], xv, w0, w1, w2, w3, w4, w5, w6, w7);
    }
  }
}

template <int M_CAP, bool M_EXACT, bool W8A16>
__device__ __forceinline__ void reduce_and_store_hc_down(
    const float (&acc)[M_CAP],
    const float* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ lowrank_out,
    __nv_bfloat16* __restrict__ injection_out,
    int32_t m,
    int col,
    float (&s_reduce)[4][HC_MAX_M]) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

#pragma unroll
  for (int r = 0; r < M_CAP; ++r) {
    if (M_EXACT || r < m) {
      float v = acc[r];
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
      }
      if (lane == 0) {
        s_reduce[warp][r] = v;
      }
    }
  }
  __syncthreads();

  if (tid < m) {
    float sum = (s_reduce[0][tid] + s_reduce[1][tid]) +
                (s_reduce[2][tid] + s_reduce[3][tid]);
    if constexpr (W8A16) {
      sum *= __ldg(w_scales + col);
    }
    const __nv_bfloat16 projected = __float2bfloat16_rn(sum);
    if (col < HC_R) {
      const float scaled = __bfloat162float(projected) * 0.25f;
      lowrank_out[static_cast<int64_t>(tid) * HC_R + col] =
          __float2bfloat16_rn(scaled * sigmoid_f32(scaled));
    } else if (injection_out != nullptr) {
      injection_out[static_cast<int64_t>(tid) * HC_STREAMS + (col - HC_R)] =
          projected;
    }
  }
}

template <int M_CAP, bool M_EXACT>
__device__ __forceinline__ void run_hc_down_bf16_fused(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ lowrank_out,
    __nv_bfloat16* __restrict__ injection_out,
    int32_t m,
    int32_t k,
    int col,
    float (&s_reduce)[4][HC_MAX_M]) {
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t x_chunks = static_cast<int64_t>(k >> 3);
  const uint4* x4 = reinterpret_cast<const uint4*>(x);
  const uint4* w4 =
      reinterpret_cast<const uint4*>(w + static_cast<int64_t>(col) * k);

  float acc[M_CAP];
#pragma unroll
  for (int r = 0; r < M_CAP; ++r) {
    acc[r] = 0.0f;
  }

  if (k == HC_STREAMS * HC_H) {
    // K = 10240 -> 1280 uint4 chunks -> 10 exact uint4 loads/thread.
    // 5-deep ring buffer keeps 5 HBM LDG.E.128 loads in flight continuously.
    uint4 w0 = w4[tid];
    uint4 w1 = w4[tid + 128];
    uint4 w2 = w4[tid + 256];
    uint4 w3 = w4[tid + 384];
    uint4 w4v = w4[tid + 512];

    accumulate_bf16_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, tid, w0);
    w0 = w4[tid + 640];
    accumulate_bf16_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, tid + 128, w1);
    w1 = w4[tid + 768];
    accumulate_bf16_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, tid + 256, w2);
    w2 = w4[tid + 896];
    accumulate_bf16_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, tid + 384, w3);
    w3 = w4[tid + 1024];
    accumulate_bf16_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, tid + 512, w4v);
    w4v = w4[tid + 1152];

    accumulate_bf16_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, tid + 640, w0);
    accumulate_bf16_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, tid + 768, w1);
    accumulate_bf16_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, tid + 896, w2);
    accumulate_bf16_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, tid + 1024, w3);
    accumulate_bf16_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, tid + 1152, w4v);
  } else {
    const int chunks_w = k >> 3;
    const int chunks_4 = chunks_w & ~511;
    for (int c = tid; c < chunks_4; c += 512) {
      const uint4 w0 = w4[c];
      const uint4 w1 = w4[c + 128];
      const uint4 w2 = w4[c + 256];
      const uint4 w3 = w4[c + 384];
      accumulate_bf16_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, c, w0);
      accumulate_bf16_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, c + 128, w1);
      accumulate_bf16_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, c + 256, w2);
      accumulate_bf16_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, c + 384, w3);
    }
    for (int c = chunks_4 + tid; c < chunks_w; c += 128) {
      const uint4 wv = w4[c];
      accumulate_bf16_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, c, wv);
    }
  }

  reduce_and_store_hc_down<M_CAP, M_EXACT, false>(
      acc, nullptr, lowrank_out, injection_out, m, col, s_reduce);
}

template <int M_CAP, bool M_EXACT>
__device__ __forceinline__ void run_hc_down_w8a16_fused(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q,
    const float* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ lowrank_out,
    __nv_bfloat16* __restrict__ injection_out,
    int32_t m,
    int32_t k,
    int col,
    float (&s_reduce)[4][HC_MAX_M]) {
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t x_chunks = static_cast<int64_t>(k >> 3);
  const uint4* x4 = reinterpret_cast<const uint4*>(x);
  const uint4* w4 =
      reinterpret_cast<const uint4*>(w_q + static_cast<int64_t>(col) * k);

  float acc[M_CAP];
#pragma unroll
  for (int r = 0; r < M_CAP; ++r) {
    acc[r] = 0.0f;
  }

  if (k == HC_STREAMS * HC_H) {
    // K = 10240 -> 640 uint4 chunks -> 5 exact uint4 loads/thread.
    // Issue all 5 HBM LDG.E.128 weight loads upfront for 5x MLP per thread.
    const uint4 wq0 = w4[tid];
    const uint4 wq1 = w4[tid + 128];
    const uint4 wq2 = w4[tid + 256];
    const uint4 wq3 = w4[tid + 384];
    const uint4 wq4 = w4[tid + 512];

    accumulate_w8_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, tid, wq0);
    accumulate_w8_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, tid + 128, wq1);
    accumulate_w8_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, tid + 256, wq2);
    accumulate_w8_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, tid + 384, wq3);
    accumulate_w8_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, tid + 512, wq4);
  } else {
    const int chunks_w = k >> 4;
    const int chunks_4 = chunks_w & ~511;
    for (int c = tid; c < chunks_4; c += 512) {
      const uint4 wq0 = w4[c];
      const uint4 wq1 = w4[c + 128];
      const uint4 wq2 = w4[c + 256];
      const uint4 wq3 = w4[c + 384];
      accumulate_w8_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, c, wq0);
      accumulate_w8_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, c + 128, wq1);
      accumulate_w8_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, c + 256, wq2);
      accumulate_w8_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, c + 384, wq3);
    }
    for (int c = chunks_4 + tid; c < chunks_w; c += 128) {
      const uint4 wq = w4[c];
      accumulate_w8_chunk_gmem<M_CAP, M_EXACT>(acc, x4, x_chunks, m, c, wq);
    }
  }

  reduce_and_store_hc_down<M_CAP, M_EXACT, true>(
      acc, w_scales, lowrank_out, injection_out, m, col, s_reduce);
}

template <int M_CAP, bool M_EXACT>
__device__ __forceinline__ void accumulate_bf16_chunk_smem(
    float (&gate)[M_CAP],
    const uint4* s_lowrank4,
    int32_t m,
    int x_col,
    uint4 wv) {
  float w0, w1, w2, w3, w4, w5, w6, w7;
  unpack_bf16x8_f32(wv, w0, w1, w2, w3, w4, w5, w6, w7);
#pragma unroll
  for (int r = 0; r < M_CAP; ++r) {
    if (M_EXACT || r < m) {
      const uint4 xv = s_lowrank4[r * HC_R_VEC8 + x_col];
      gate[r] = dot8_bf16_f32(gate[r], xv, w0, w1, w2, w3, w4, w5, w6, w7);
    }
  }
}

template <int M_CAP, bool M_EXACT>
__device__ __forceinline__ void accumulate_w8_chunk_smem(
    float (&gate)[M_CAP],
    const uint4* s_lowrank4,
    int32_t m,
    int w_chunk,
    uint4 wq) {
  float w0, w1, w2, w3, w4, w5, w6, w7;
  const int x_col0 = w_chunk * 2;
  unpack_s8x4_f32(wq.x, w0, w1, w2, w3);
  unpack_s8x4_f32(wq.y, w4, w5, w6, w7);
#pragma unroll
  for (int r = 0; r < M_CAP; ++r) {
    if (M_EXACT || r < m) {
      const uint4 xv = s_lowrank4[r * HC_R_VEC8 + x_col0];
      gate[r] = dot8_bf16_f32(gate[r], xv, w0, w1, w2, w3, w4, w5, w6, w7);
    }
  }

  const int x_col1 = x_col0 + 1;
  unpack_s8x4_f32(wq.z, w0, w1, w2, w3);
  unpack_s8x4_f32(wq.w, w4, w5, w6, w7);
#pragma unroll
  for (int r = 0; r < M_CAP; ++r) {
    if (M_EXACT || r < m) {
      const uint4 xv = s_lowrank4[r * HC_R_VEC8 + x_col1];
      gate[r] = dot8_bf16_f32(gate[r], xv, w0, w1, w2, w3, w4, w5, w6, w7);
    }
  }
}

template <int M_CAP, bool M_EXACT, bool W8A16>
__device__ __forceinline__ void reduce_hc_up_stream_to_smem(
    float (&gate)[M_CAP],
    const float* __restrict__ w_up_scales,
    const __nv_bfloat16* __restrict__ normed,
    float (&s_mix)[HC_STREAMS][HC_MAX_M][HC_UP_N_TILE],
    int32_t m,
    int s,
    int g,
    int t,
    int h_col,
    int w_row) {
#pragma unroll
  for (int r = 0; r < M_CAP; ++r) {
    if (M_EXACT || r < m) {
      float v = gate[r];
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      gate[r] = v;
    }
  }

  if (t == 0) {
    float scale = 1.0f;
    if constexpr (W8A16) {
      scale = __ldg(w_up_scales + w_row);
    }
#pragma unroll
    for (int r = 0; r < M_CAP; ++r) {
      if (M_EXACT || r < m) {
        float gv = gate[r];
        if constexpr (W8A16) {
          gv *= scale;
        }
        // Round gate to BF16 before sigmoid to match exact hc_gated_mix_chunks.
        const float g_bf16 = __bfloat162float(__float2bfloat16_rn(gv));
        const float n_val = __bfloat162float(
            __ldg(normed + (static_cast<int64_t>(r) * HC_STREAMS + s) * HC_H + h_col));
        s_mix[s][r][g] = sigmoid_f32(g_bf16) * n_val;
      }
    }
  }
}

template <int M_CAP, bool M_EXACT>
__device__ __forceinline__ void run_hc_up_bf16_stream(
    const uint4* s_lowrank4,
    const uint4* __restrict__ wr,
    const __nv_bfloat16* __restrict__ normed,
    float (&s_mix)[HC_STREAMS][HC_MAX_M][HC_UP_N_TILE],
    int32_t m,
    int s,
    int g,
    int t,
    int h_col,
    int w_row,
    uint4 w0,
    uint4 w1,
    uint4 w2,
    uint4 w3,
    uint4 w4) {
  float gate[M_CAP];
#pragma unroll
  for (int r = 0; r < M_CAP; ++r) {
    gate[r] = 0.0f;
  }

  // 5-deep ring pipeline across all 10 BF16 uint4 chunks (40 per row / 4 lanes).
  accumulate_bf16_chunk_smem<M_CAP, M_EXACT>(gate, s_lowrank4, m, t, w0);
  w0 = wr[t + 20];
  accumulate_bf16_chunk_smem<M_CAP, M_EXACT>(gate, s_lowrank4, m, t + 4, w1);
  w1 = wr[t + 24];
  accumulate_bf16_chunk_smem<M_CAP, M_EXACT>(gate, s_lowrank4, m, t + 8, w2);
  w2 = wr[t + 28];
  accumulate_bf16_chunk_smem<M_CAP, M_EXACT>(gate, s_lowrank4, m, t + 12, w3);
  w3 = wr[t + 32];
  accumulate_bf16_chunk_smem<M_CAP, M_EXACT>(gate, s_lowrank4, m, t + 16, w4);
  w4 = wr[t + 36];

  accumulate_bf16_chunk_smem<M_CAP, M_EXACT>(gate, s_lowrank4, m, t + 20, w0);
  accumulate_bf16_chunk_smem<M_CAP, M_EXACT>(gate, s_lowrank4, m, t + 24, w1);
  accumulate_bf16_chunk_smem<M_CAP, M_EXACT>(gate, s_lowrank4, m, t + 28, w2);
  accumulate_bf16_chunk_smem<M_CAP, M_EXACT>(gate, s_lowrank4, m, t + 32, w3);
  accumulate_bf16_chunk_smem<M_CAP, M_EXACT>(gate, s_lowrank4, m, t + 36, w4);

  reduce_hc_up_stream_to_smem<M_CAP, M_EXACT, false>(
      gate, nullptr, normed, s_mix, m, s, g, t, h_col, w_row);
}

template <int M_CAP, bool M_EXACT>
__device__ __forceinline__ void run_hc_up_w8a16_stream(
    const uint4* s_lowrank4,
    const float* __restrict__ w_up_scales,
    const __nv_bfloat16* __restrict__ normed,
    float (&s_mix)[HC_STREAMS][HC_MAX_M][HC_UP_N_TILE],
    int32_t m,
    int s,
    int g,
    int t,
    int h_col,
    int w_row,
    uint4 wq0,
    uint4 wq1,
    uint4 wq2,
    uint4 wq3,
    uint4 wq4) {
  float gate[M_CAP];
#pragma unroll
  for (int r = 0; r < M_CAP; ++r) {
    gate[r] = 0.0f;
  }

  accumulate_w8_chunk_smem<M_CAP, M_EXACT>(gate, s_lowrank4, m, t, wq0);
  accumulate_w8_chunk_smem<M_CAP, M_EXACT>(gate, s_lowrank4, m, t + 4, wq1);
  accumulate_w8_chunk_smem<M_CAP, M_EXACT>(gate, s_lowrank4, m, t + 8, wq2);
  accumulate_w8_chunk_smem<M_CAP, M_EXACT>(gate, s_lowrank4, m, t + 12, wq3);
  accumulate_w8_chunk_smem<M_CAP, M_EXACT>(gate, s_lowrank4, m, t + 16, wq4);

  reduce_hc_up_stream_to_smem<M_CAP, M_EXACT, true>(
      gate, w_up_scales, normed, s_mix, m, s, g, t, h_col, w_row);
}

}  // namespace

// 1. Fused HC stream combine + Gemma RMSNorm.
// Grid: (tokens, 4, 1), Block: (256, 1, 1).
// Each CTA handles one (token, stream) row of H = 2560 BF16 (320 uint4 vectors).
extern "C" __global__ __launch_bounds__(256) void hc_combine_norm_cuda(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ block,
    const __nv_bfloat16* __restrict__ injection,
    const int32_t* __restrict__ has_pending,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ combined_out,
    __nv_bfloat16* __restrict__ normed_out,
    int32_t combine,
    float eps,
    int32_t tokens) {
  if (tokens <= 0) {
    return;
  }
  const int token = static_cast<int>(blockIdx.x);
  const int stream = static_cast<int>(blockIdx.y);
  if (token >= tokens || stream >= HC_STREAMS) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  constexpr int VEC_PER_ROW = HC_H / 8;  // 320
  const int64_t row_vec =
      static_cast<int64_t>(token * HC_STREAMS + stream) * VEC_PER_ROW;
  const uint4* streams4 = reinterpret_cast<const uint4*>(streams) + row_vec;
  const uint4* weight4 =
      reinterpret_cast<const uint4*>(weight) + static_cast<int64_t>(stream) * VEC_PER_ROW;
  uint4* normed4 = reinterpret_cast<uint4*>(normed_out) + row_vec;

  uint4 c0 = streams4[tid];
  uint4 c1 = (tid < 64) ? streams4[tid + 256] : make_uint4(0u, 0u, 0u, 0u);

  if (combine != 0) {
    if (has_pending[token] != 0) {
      const float inj =
          __bfloat162float(injection[static_cast<int64_t>(token) * HC_STREAMS + stream]);
      const float inj_w = __fmul_rn(2.0f, sigmoid_f32(inj * 0.25f));
      const uint4* block4 =
          reinterpret_cast<const uint4*>(block) + static_cast<int64_t>(token) * VEC_PER_ROW;
      c0 = combine_vec_bf16(c0, block4[tid], inj_w);
      if (tid < 64) {
        c1 = combine_vec_bf16(c1, block4[tid + 256], inj_w);
      }
    }
    uint4* combined4 = reinterpret_cast<uint4*>(combined_out) + row_vec;
    combined4[tid] = c0;
    if (tid < 64) {
      combined4[tid + 256] = c1;
    }
  }

  float sq = vec_sum_sq(c0);
  if (tid < 64) {
    sq += vec_sum_sq(c1);
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, offset);
  }

  __shared__ float warp_sums[8];
  if (lane == 0) {
    warp_sums[warp] = sq;
  }
  __syncthreads();

  const float total_sq =
      ((warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3])) +
      ((warp_sums[4] + warp_sums[5]) + (warp_sums[6] + warp_sums[7]));
  const float mean_sq = __fadd_rn(__fdiv_rn(total_sq, static_cast<float>(HC_H)), eps);
  const float scale = __fdiv_rn(1.0f, sqrtf(mean_sq));

  normed4[tid] = norm_vec_bf16(c0, weight4[tid], scale);
  if (tid < 64) {
    normed4[tid + 256] = norm_vec_bf16(c1, weight4[tid + 256], scale);
  }
}

// 2. Single-launch fused BF16 hc_down GEMM + lowrank SiLU(x/4) + injection extract.
// X[M, K] @ W[N, K]^T -> lowrank_out[M, 320], injection_out[M, 4] (when n > 320).
// Grid: (N, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void hc_down_bf16_fused_cuda(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ lowrank_out,
    __nv_bfloat16* __restrict__ injection_out,
    int32_t m,
    int32_t n,
    int32_t k) {
  if (m <= 0 || m > HC_MAX_M || n <= 0 || k <= 0 || (k & 63) != 0) {
    return;
  }
  const int col = static_cast<int>(blockIdx.x);
  if (col >= n || col >= HC_DOWN_OUT_COLS) {
    return;
  }

  __shared__ float s_reduce[4][HC_MAX_M];
  if (m == 1) {
    run_hc_down_bf16_fused<1, true>(
        x, w, lowrank_out, injection_out, m, k, col, s_reduce);
  } else if (m == 5) {
    run_hc_down_bf16_fused<5, true>(
        x, w, lowrank_out, injection_out, m, k, col, s_reduce);
  } else if (m <= 4) {
    run_hc_down_bf16_fused<4, false>(
        x, w, lowrank_out, injection_out, m, k, col, s_reduce);
  } else if (m <= 8) {
    run_hc_down_bf16_fused<8, false>(
        x, w, lowrank_out, injection_out, m, k, col, s_reduce);
  } else {
    run_hc_down_bf16_fused<16, false>(
        x, w, lowrank_out, injection_out, m, k, col, s_reduce);
  }
}

// 3. Single-launch fused W8A16 hc_down GEMM + lowrank SiLU(x/4) + injection extract.
// X[M, K] @ (W_q[N, K] * scales[N])^T -> lowrank_out[M, 320], injection_out[M, 4].
// Grid: (N, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void hc_down_w8a16_fused_cuda(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q,
    const float* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ lowrank_out,
    __nv_bfloat16* __restrict__ injection_out,
    int32_t m,
    int32_t n,
    int32_t k) {
  if (m <= 0 || m > HC_MAX_M || n <= 0 || k <= 0 || (k & 63) != 0) {
    return;
  }
  const int col = static_cast<int>(blockIdx.x);
  if (col >= n || col >= HC_DOWN_OUT_COLS) {
    return;
  }

  __shared__ float s_reduce[4][HC_MAX_M];
  if (m == 1) {
    run_hc_down_w8a16_fused<1, true>(
        x, w_q, w_scales, lowrank_out, injection_out, m, k, col, s_reduce);
  } else if (m == 5) {
    run_hc_down_w8a16_fused<5, true>(
        x, w_q, w_scales, lowrank_out, injection_out, m, k, col, s_reduce);
  } else if (m <= 4) {
    run_hc_down_w8a16_fused<4, false>(
        x, w_q, w_scales, lowrank_out, injection_out, m, k, col, s_reduce);
  } else if (m <= 8) {
    run_hc_down_w8a16_fused<8, false>(
        x, w_q, w_scales, lowrank_out, injection_out, m, k, col, s_reduce);
  } else {
    run_hc_down_w8a16_fused<16, false>(
        x, w_q, w_scales, lowrank_out, injection_out, m, k, col, s_reduce);
  }
}

// 4. Fused BF16 hc_up (lowrank[M, 320] @ W_up[10240, 320]^T) + hc_gated_mix_chunks.
// Grid: (cdiv(2560, 8), 1, 1) = (320, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void hc_up_gated_mix_bf16_cuda(
    const __nv_bfloat16* __restrict__ lowrank,
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ out,
    int32_t m) {
  if (m <= 0 || m > HC_MAX_M) {
    return;
  }
  const int h0 = static_cast<int>(blockIdx.x) * HC_UP_N_TILE;
  if (h0 >= HC_H) {
    return;
  }

  alignas(16) __shared__ __nv_bfloat16 s_lowrank[HC_MAX_M][HC_R];
  alignas(16) __shared__ float s_mix[HC_STREAMS][HC_MAX_M][HC_UP_N_TILE];

  const int tid = static_cast<int>(threadIdx.x);
  const uint4* lowrank4 = reinterpret_cast<const uint4*>(lowrank);
  uint4* s_lowrank4 = reinterpret_cast<uint4*>(&s_lowrank[0][0]);
  const int total_vecs = m * HC_R_VEC8;
  for (int idx = tid; idx < total_vecs; idx += 128) {
    s_lowrank4[idx] = __ldg(lowrank4 + idx);
  }

  const int s = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int h_col = h0 + g;
  const int w_row = s * HC_H + h_col;
  const uint4* wr =
      reinterpret_cast<const uint4*>(w_up + static_cast<int64_t>(w_row) * HC_R);

  // Issue first 5 HBM weight loads before __syncthreads() to hide smem barrier.
  const uint4 w0 = wr[t];
  const uint4 w1 = wr[t + 4];
  const uint4 w2 = wr[t + 8];
  const uint4 w3 = wr[t + 12];
  const uint4 w4 = wr[t + 16];
  __syncthreads();

  if (m == 1) {
    run_hc_up_bf16_stream<1, true>(
        s_lowrank4, wr, normed, s_mix, m, s, g, t, h_col, w_row, w0, w1, w2, w3, w4);
  } else if (m == 5) {
    run_hc_up_bf16_stream<5, true>(
        s_lowrank4, wr, normed, s_mix, m, s, g, t, h_col, w_row, w0, w1, w2, w3, w4);
  } else if (m <= 4) {
    run_hc_up_bf16_stream<4, false>(
        s_lowrank4, wr, normed, s_mix, m, s, g, t, h_col, w_row, w0, w1, w2, w3, w4);
  } else if (m <= 8) {
    run_hc_up_bf16_stream<8, false>(
        s_lowrank4, wr, normed, s_mix, m, s, g, t, h_col, w_row, w0, w1, w2, w3, w4);
  } else {
    run_hc_up_bf16_stream<16, false>(
        s_lowrank4, wr, normed, s_mix, m, s, g, t, h_col, w_row, w0, w1, w2, w3, w4);
  }

  __syncthreads();
  const int total_out = m * HC_UP_N_TILE;
  if (tid < total_out) {
    const int r = tid >> 3;
    const int g_out = tid & 7;
    const float sum =
        (s_mix[0][r][g_out] + s_mix[1][r][g_out]) +
        (s_mix[2][r][g_out] + s_mix[3][r][g_out]);
    out[static_cast<int64_t>(r) * HC_H + h0 + g_out] =
        __float2bfloat16_rn(sum * 0.25f);
  }
}

// 5. Fused W8A16 hc_up (lowrank[M, 320] @ (W_up_q[10240, 320] * scales)^T) + hc_gated_mix_chunks.
// Grid: (cdiv(2560, 8), 1, 1) = (320, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void hc_up_gated_mix_w8a16_cuda(
    const __nv_bfloat16* __restrict__ lowrank,
    const int8_t* __restrict__ w_up_q,
    const float* __restrict__ w_up_scales,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ out,
    int32_t m) {
  if (m <= 0 || m > HC_MAX_M) {
    return;
  }
  const int h0 = static_cast<int>(blockIdx.x) * HC_UP_N_TILE;
  if (h0 >= HC_H) {
    return;
  }

  alignas(16) __shared__ __nv_bfloat16 s_lowrank[HC_MAX_M][HC_R];
  alignas(16) __shared__ float s_mix[HC_STREAMS][HC_MAX_M][HC_UP_N_TILE];

  const int tid = static_cast<int>(threadIdx.x);
  const uint4* lowrank4 = reinterpret_cast<const uint4*>(lowrank);
  uint4* s_lowrank4 = reinterpret_cast<uint4*>(&s_lowrank[0][0]);
  const int total_vecs = m * HC_R_VEC8;
  for (int idx = tid; idx < total_vecs; idx += 128) {
    s_lowrank4[idx] = __ldg(lowrank4 + idx);
  }

  const int s = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int h_col = h0 + g;
  const int w_row = s * HC_H + h_col;
  const uint4* wr =
      reinterpret_cast<const uint4*>(w_up_q + static_cast<int64_t>(w_row) * HC_R);

  // Issue all 5 HBM LDG.E.128 weight loads upfront before __syncthreads().
  const uint4 wq0 = wr[t];
  const uint4 wq1 = wr[t + 4];
  const uint4 wq2 = wr[t + 8];
  const uint4 wq3 = wr[t + 12];
  const uint4 wq4 = wr[t + 16];
  __syncthreads();

  if (m == 1) {
    run_hc_up_w8a16_stream<1, true>(
        s_lowrank4, w_up_scales, normed, s_mix, m, s, g, t, h_col, w_row, wq0, wq1, wq2, wq3, wq4);
  } else if (m == 5) {
    run_hc_up_w8a16_stream<5, true>(
        s_lowrank4, w_up_scales, normed, s_mix, m, s, g, t, h_col, w_row, wq0, wq1, wq2, wq3, wq4);
  } else if (m <= 4) {
    run_hc_up_w8a16_stream<4, false>(
        s_lowrank4, w_up_scales, normed, s_mix, m, s, g, t, h_col, w_row, wq0, wq1, wq2, wq3, wq4);
  } else if (m <= 8) {
    run_hc_up_w8a16_stream<8, false>(
        s_lowrank4, w_up_scales, normed, s_mix, m, s, g, t, h_col, w_row, wq0, wq1, wq2, wq3, wq4);
  } else {
    run_hc_up_w8a16_stream<16, false>(
        s_lowrank4, w_up_scales, normed, s_mix, m, s, g, t, h_col, w_row, wq0, wq1, wq2, wq3, wq4);
  }

  __syncthreads();
  const int total_out = m * HC_UP_N_TILE;
  if (tid < total_out) {
    const int r = tid >> 3;
    const int g_out = tid & 7;
    const float sum =
        (s_mix[0][r][g_out] + s_mix[1][r][g_out]) +
        (s_mix[2][r][g_out] + s_mix[3][r][g_out]);
    out[static_cast<int64_t>(r) * HC_H + h0 + g_out] =
        __float2bfloat16_rn(sum * 0.25f);
  }
}
