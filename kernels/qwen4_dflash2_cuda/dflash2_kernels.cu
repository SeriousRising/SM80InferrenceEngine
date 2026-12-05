// SPDX-License-Identifier: Apache-2.0
// Pure SM80 CUDA kernel pack for RadixArk/Qwen4-35B-A3B-Dflash2 (DFlash2DraftModel).
//
// Thirteen entry points in one SM80 cubin (`qwen4_dflash2.cubin`), zero PyTorch headers,
// 0 B stack frame / 0 B local spills, <= 48 KiB static shared memory:
//   1. dflash2_hc_combine_mean_2048_cuda
//   2. dflash2_rmsnorm_2048_cuda
//   3. dflash2_add_rmsnorm_2048_cuda
//   4. dflash2_gconv_prepare_2048_cuda
//   5. dflash2_gconv_finish_2048_cuda
//   6. dflash2_gconv_finish_add_rmsnorm_2048_cuda
//   7. dflash2_k_norm_rope_ring_write_cuda
//   8. dflash2_qk_norm_rope_block_cuda
//   9. dflash2_attn_causal_swa_split_cuda
//  10. dflash2_attn_causal_swa_merge_cuda
//  11. dflash2_silu_mul_6144_cuda
//  12. dflash2_embed_block_2048_cuda
//  13. dflash2_selector_walk_cuda
//
// Memory layouts:
//   - k_ring, v_ring: [slot, layer_idx, pos % 2048, kv_head(0..1), d(0..127)] BF16
//   - kv_in (Kernel 7): [rows, 2 * KV_HEADS * D] = [rows, 512] BF16 ([K(256), V(256)])
//   - qkv_in_out / qkv_block (Kernels 8, 9): [rows, (16 + 2 + 2) * 128] = [rows, 2560] BF16
//       ([Q(2048), K(256), V(256)])
//   - coef (Kernels 4, 5, 6): [batch, 8, 2(side), 2(tap), 128(group)] = [batch * 8, 512] BF16
//   - base_side0 / base_side1: [2(tap), 2048(channel)] BF16 (slices of base_kernel[2, 2, 2048])
//   - partial_out (Kernels 9, 10): [batch, 8, 16, splits, 128] F32
//   - partial_lse (Kernels 9, 10): [batch, 8, 16, splits] F32 (-INFINITY if split empty)
//   - gate_up (Kernel 11): [rows, 2 * 6144] BF16 ([gate(6144), up(6144)])

#include <cuda_bf16.h>
#include <cstdint>
#include <math.h>

namespace {

constexpr int DFLASH2_H = 2048;
constexpr int DFLASH2_HC = 4;
constexpr int DFLASH2_INTER = 6144;
constexpr int DFLASH2_Q_HEADS = 16;
constexpr int DFLASH2_KV_HEADS = 2;
constexpr int DFLASH2_GQA_GROUP = DFLASH2_Q_HEADS / DFLASH2_KV_HEADS;  // 8
constexpr int DFLASH2_D = 128;
constexpr int DFLASH2_ROPE_HALF = DFLASH2_D / 2;  // 64
constexpr int DFLASH2_WINDOW = 2048;
constexpr int DFLASH2_BLOCK = 8;
constexpr int DFLASH2_STEPS = 7;
constexpr int DFLASH2_CONV_GROUP = 16;
constexpr int DFLASH2_CONV_NUM_GROUPS = DFLASH2_H / DFLASH2_CONV_GROUP;  // 128
constexpr int DFLASH2_CONV_TAPS = 2;
constexpr int DFLASH2_MAX_SPLITS = 16;
constexpr int DFLASH2_RANK = 256;
constexpr int DFLASH2_TOPK = 16;

constexpr float DFLASH2_RMS_EPS = 1e-6f;
constexpr float DFLASH2_ATTN_SCALE = 0.08838834764831845f;  // 1.0f / sqrtf(128.0f)
constexpr double DFLASH2_INV_TWO_PI = 0.15915494309189533577;
constexpr double DFLASH2_TWO_PI = 6.28318530717958647692;

// Exact FP64 NeoX RoPE inverse frequencies: 10_000_000.0 ** (-2 * i / 128) for i = 0..63.
__constant__ double kRopeInvFreq[DFLASH2_ROPE_HALF] = {
    1.00000000000000000e+00, 7.77365030238775789e-01, 6.04296390238132863e-01,
    4.69758881670649164e-01, 3.65174127254837722e-01, 2.83873596475875456e-01,
    2.20673406908458991e-01, 1.71543789634287902e-01, 1.33352143216332403e-01,
    1.03663292843769794e-01, 8.05842187761481865e-02, 6.26433536656885587e-02,
    4.86967525165863113e-02, 3.78551524925863012e-02, 2.94272717620928173e-02,
    2.28757320031839559e-02, 1.77827941003892293e-02, 1.38237222735789964e-02,
    1.07460782832131743e-02, 8.35362546957826163e-03, 6.49381631576211298e-03,
    5.04806571666747105e-03, 3.92418975848453627e-03, 3.05052789026702539e-03,
    2.37137370566165538e-03, 1.84342299240911056e-03, 1.43301257023696268e-03,
    1.11397385999480246e-03, 8.65964323360065387e-04, 6.73170382414498242e-04,
    5.23299114681494734e-04, 4.06794432108304740e-04, 3.16227766016837939e-04,
    2.45824406892019762e-04, 1.91095297497044048e-04, 1.48550801717277505e-04,
    1.15478198468945822e-04, 8.97687132447314224e-05, 6.97830584859866353e-05,
    5.42469093701132573e-05, 4.21696503428582224e-05, 3.27812115139345850e-05,
    2.54829674797934641e-05, 1.98095677855033870e-05, 1.53992652605949185e-05,
    1.19708503049572999e-05, 9.30572040929699043e-06, 7.23394162736674728e-06,
    5.62341325190349121e-06, 4.37144481261108992e-06, 3.39820832894255927e-06,
    2.64164832038609264e-06, 2.05352502645714607e-06, 1.59633854428794220e-06,
    1.24093776075171953e-06, 9.64661619911199141e-07, 7.49894209332455848e-07,
    5.82941534713607427e-07, 4.53158363760081793e-07, 3.52269465147310129e-07,
    2.73841963426436139e-07, 2.12875166179637264e-07, 1.65481709994318135e-07,
    1.28639694493697462e-07,
};

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits_rn(float x) {
  const __nv_bfloat16 h = __float2bfloat16_rn(x);
  return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  }
  return v;
}

__device__ __forceinline__ float pair_sum_sq(uint32_t pair) {
  const float lo = __uint_as_float(pair << 16);
  const float hi = __uint_as_float(pair & 0xffff0000u);
  return __fmaf_rn(hi, hi, lo * lo);
}

__device__ __forceinline__ float vec_sum_sq(uint4 v) {
  return (pair_sum_sq(v.x) + pair_sum_sq(v.y)) +
         (pair_sum_sq(v.z) + pair_sum_sq(v.w));
}

// Matches kernels/hc_cuda/hc_cuda.cu::combine_pair_bf16 bit-for-bit:
// separate IEEE mul + add (no FMA) before round-to-nearest-even BF16.
__device__ __forceinline__ uint32_t combine_pair_bf16(
    uint32_t s_pair, uint32_t b_pair, float inj_w) {
  const float s0 = __uint_as_float(s_pair << 16);
  const float s1 = __uint_as_float(s_pair & 0xffff0000u);
  const float b0 = __uint_as_float(b_pair << 16);
  const float b1 = __uint_as_float(b_pair & 0xffff0000u);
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

__device__ __forceinline__ uint32_t add_pair_bf16(uint32_t a_pair, uint32_t b_pair) {
  const float a0 = __uint_as_float(a_pair << 16);
  const float a1 = __uint_as_float(a_pair & 0xffff0000u);
  const float b0 = __uint_as_float(b_pair << 16);
  const float b1 = __uint_as_float(b_pair & 0xffff0000u);
  return pack_bf16x2_rn(__fadd_rn(a0, b0), __fadd_rn(a1, b1));
}

__device__ __forceinline__ uint4 add_vec_bf16(uint4 a_vec, uint4 b_vec) {
  return make_uint4(
      add_pair_bf16(a_vec.x, b_vec.x),
      add_pair_bf16(a_vec.y, b_vec.y),
      add_pair_bf16(a_vec.z, b_vec.z),
      add_pair_bf16(a_vec.w, b_vec.w));
}

__device__ __forceinline__ uint32_t blend_pair_bf16(
    uint32_t r_p, uint32_t g_p, uint32_t f_p) {
  const float r0 = __uint_as_float(r_p << 16);
  const float r1 = __uint_as_float(r_p & 0xffff0000u);
  const float g0 = __uint_as_float(g_p << 16);
  const float g1 = __uint_as_float(g_p & 0xffff0000u);
  const float f0 = __uint_as_float(f_p << 16);
  const float f1 = __uint_as_float(f_p & 0xffff0000u);
  return pack_bf16x2_rn(__fadd_rn(r0, __fmul_rn(g0, f0)), __fadd_rn(r1, __fmul_rn(g1, f1)));
}

// Gemma unit-offset RMSNorm pair multiply: bf16_rn((x * scale) * (1.0f + w)).
__device__ __forceinline__ uint32_t gemma_norm_pair_bf16(
    uint32_t x_pair, uint32_t w_pair, float scale) {
  const float x0 = __uint_as_float(x_pair << 16);
  const float x1 = __uint_as_float(x_pair & 0xffff0000u);
  const float w0 = __fadd_rn(1.0f, __uint_as_float(w_pair << 16));
  const float w1 = __fadd_rn(1.0f, __uint_as_float(w_pair & 0xffff0000u));
  return pack_bf16x2_rn(
      __fmul_rn(__fmul_rn(x0, scale), w0),
      __fmul_rn(__fmul_rn(x1, scale), w1));
}

__device__ __forceinline__ uint4 gemma_norm_vec_bf16(
    uint4 x_vec, uint4 w_vec, float scale) {
  return make_uint4(
      gemma_norm_pair_bf16(x_vec.x, w_vec.x, scale),
      gemma_norm_pair_bf16(x_vec.y, w_vec.y, scale),
      gemma_norm_pair_bf16(x_vec.z, w_vec.z, scale),
      gemma_norm_pair_bf16(x_vec.w, w_vec.w, scale));
}

// Plain RMSNorm pair multiply: bf16_rn((x * scale) * w).
__device__ __forceinline__ uint32_t plain_norm_pair_bf16(
    uint32_t x_pair, uint32_t w_pair, float scale) {
  const float x0 = __uint_as_float(x_pair << 16);
  const float x1 = __uint_as_float(x_pair & 0xffff0000u);
  const float w0 = __uint_as_float(w_pair << 16);
  const float w1 = __uint_as_float(w_pair & 0xffff0000u);
  return pack_bf16x2_rn(
      __fmul_rn(__fmul_rn(x0, scale), w0),
      __fmul_rn(__fmul_rn(x1, scale), w1));
}

__device__ __forceinline__ uint4 plain_norm_vec_bf16(
    uint4 x_vec, uint4 w_vec, float scale) {
  return make_uint4(
      plain_norm_pair_bf16(x_vec.x, w_vec.x, scale),
      plain_norm_pair_bf16(x_vec.y, w_vec.y, scale),
      plain_norm_pair_bf16(x_vec.z, w_vec.z, scale),
      plain_norm_pair_bf16(x_vec.w, w_vec.w, scale));
}

__device__ __forceinline__ uint32_t gconv_pair_bf16(
    uint32_t x0_pair,
    uint32_t b0_pair,
    float d0,
    bool has_prev,
    uint32_t x1_pair,
    uint32_t b1_pair,
    float d1) {
  const float x0_lo = __uint_as_float(x0_pair << 16);
  const float x0_hi = __uint_as_float(x0_pair & 0xffff0000u);
  const float b0_lo = __uint_as_float(b0_pair << 16);
  const float b0_hi = __uint_as_float(b0_pair & 0xffff0000u);
  float acc_lo = __fmul_rn(__fadd_rn(b0_lo, d0), x0_lo);
  float acc_hi = __fmul_rn(__fadd_rn(b0_hi, d0), x0_hi);
  if (has_prev) {
    const float x1_lo = __uint_as_float(x1_pair << 16);
    const float x1_hi = __uint_as_float(x1_pair & 0xffff0000u);
    const float b1_lo = __uint_as_float(b1_pair << 16);
    const float b1_hi = __uint_as_float(b1_pair & 0xffff0000u);
    acc_lo = __fadd_rn(acc_lo, __fmul_rn(__fadd_rn(b1_lo, d1), x1_lo));
    acc_hi = __fadd_rn(acc_hi, __fmul_rn(__fadd_rn(b1_hi, d1), x1_hi));
  }
  return pack_bf16x2_rn(acc_lo, acc_hi);
}

__device__ __forceinline__ uint4 gconv_vec_bf16(
    uint4 x0_vec,
    uint4 b0_vec,
    float d0,
    bool has_prev,
    uint4 x1_vec,
    uint4 b1_vec,
    float d1) {
  return make_uint4(
      gconv_pair_bf16(x0_vec.x, b0_vec.x, d0, has_prev, x1_vec.x, b1_vec.x, d1),
      gconv_pair_bf16(x0_vec.y, b0_vec.y, d0, has_prev, x1_vec.y, b1_vec.y, d1),
      gconv_pair_bf16(x0_vec.z, b0_vec.z, d0, has_prev, x1_vec.z, b1_vec.z, d1),
      gconv_pair_bf16(x0_vec.w, b0_vec.w, d0, has_prev, x1_vec.w, b1_vec.w, d1));
}

__device__ __forceinline__ void rope_cos_sin(int32_t pos, int pair_idx, float& c, float& s) {
  const double angle = static_cast<double>(pos) * kRopeInvFreq[pair_idx];
  const double k = rint(angle * DFLASH2_INV_TWO_PI);
  const float reduced = static_cast<float>(angle - k * DFLASH2_TWO_PI);
  __sincosf(reduced, &s, &c);
}

__device__ __forceinline__ float block_reduce_sum_8warps(
    float val, float (&s_warp)[8], int warp, int lane) {
  val = warp_reduce_sum(val);
  if (lane == 0) {
    s_warp[warp] = val;
  }
  __syncthreads();
  return ((s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3])) +
         ((s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]));
}

__device__ __forceinline__ uint32_t mean4_pair_bf16(
    uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  const float lo = ((__uint_as_float(a << 16) + __uint_as_float(b << 16)) +
                    (__uint_as_float(c << 16) + __uint_as_float(d << 16))) *
                   0.25f;
  const float hi = ((__uint_as_float(a & 0xffff0000u) + __uint_as_float(b & 0xffff0000u)) +
                    (__uint_as_float(c & 0xffff0000u) + __uint_as_float(d & 0xffff0000u))) *
                   0.25f;
  return pack_bf16x2_rn(lo, hi);
}

__device__ __forceinline__ uint32_t silu_mul_pair_bf16(uint32_t g_pair, uint32_t u_pair) {
  const float g0 = __uint_as_float(g_pair << 16);
  const float g1 = __uint_as_float(g_pair & 0xffff0000u);
  const float u0 = __uint_as_float(u_pair << 16);
  const float u1 = __uint_as_float(u_pair & 0xffff0000u);
  const float y0 = __fmul_rn(__fmul_rn(g0, sigmoid_f32(g0)), u0);
  const float y1 = __fmul_rn(__fmul_rn(g1, sigmoid_f32(g1)), u1);
  return pack_bf16x2_rn(y0, y1);
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. dflash2_hc_combine_mean_2048_cuda
//    Grid: (rows, 1, 1), Block: (256, 1, 1) [num_warps = 8]
//    Combines 4 HC streams with pending block using exact hc_combine formula:
//      inj_w[c] = 2.0 * sigmoid(pending_injection[r, c] / 4.0)
//      s_c[h]   = bf16(f32(streams_b[r, c, h]) + inj_w[c] * f32(pending_block[r, h]))
//    then writes mean(s_0..s_3) to taps_out[(r * num_taps + tap_idx) * 2048 + h].
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dflash2_hc_combine_mean_2048_cuda(
    const uint16_t* __restrict__ streams_b,
    const uint16_t* __restrict__ pending_block,
    const uint16_t* __restrict__ pending_injection,
    uint16_t* __restrict__ taps_out,
    uint32_t tap_idx,
    uint32_t num_taps,
    uint32_t rows) {
  const uint32_t r = blockIdx.x;
  if (r >= rows || tap_idx >= num_taps) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int VEC_PER_ROW = DFLASH2_H / 8;  // 256

  const uint4* streams4 = reinterpret_cast<const uint4*>(streams_b);
  const int64_t stream_base = static_cast<int64_t>(r) * DFLASH2_HC * VEC_PER_ROW + tid;

  const bool has_pending = (pending_block != nullptr && pending_injection != nullptr);
  __shared__ float s_w[DFLASH2_HC];
  if (has_pending && tid < DFLASH2_HC) {
    const int64_t inj_base = static_cast<int64_t>(r) * DFLASH2_HC;
    s_w[tid] = __fmul_rn(
        2.0f, sigmoid_f32(bf16_bits_to_f32(pending_injection[inj_base + tid]) * 0.25f));
  }
  __syncthreads();

  uint4 s0 = streams4[stream_base + 0 * VEC_PER_ROW];
  uint4 s1 = streams4[stream_base + 1 * VEC_PER_ROW];
  uint4 s2 = streams4[stream_base + 2 * VEC_PER_ROW];
  uint4 s3 = streams4[stream_base + 3 * VEC_PER_ROW];

  if (has_pending) {
    const uint4 b_vec = reinterpret_cast<const uint4*>(pending_block)[static_cast<int64_t>(r) * VEC_PER_ROW + tid];
    s0 = combine_vec_bf16(s0, b_vec, s_w[0]);
    s1 = combine_vec_bf16(s1, b_vec, s_w[1]);
    s2 = combine_vec_bf16(s2, b_vec, s_w[2]);
    s3 = combine_vec_bf16(s3, b_vec, s_w[3]);
  }

  const uint4 out_vec = make_uint4(
      mean4_pair_bf16(s0.x, s1.x, s2.x, s3.x),
      mean4_pair_bf16(s0.y, s1.y, s2.y, s3.y),
      mean4_pair_bf16(s0.z, s1.z, s2.z, s3.z),
      mean4_pair_bf16(s0.w, s1.w, s2.w, s3.w));
  const int64_t out_row = static_cast<int64_t>(r) * static_cast<int64_t>(num_taps) + tap_idx;
  reinterpret_cast<uint4*>(taps_out)[out_row * VEC_PER_ROW + tid] = out_vec;
}

// ---------------------------------------------------------------------------
// 2. dflash2_rmsnorm_2048_cuda
//    Grid: (rows, 1, 1), Block: (256, 1, 1) [num_warps = 8]
//    Plain RMSNorm (eps = 1e-6), FP32 variance and FP32 weight multiply before BF16 round.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dflash2_rmsnorm_2048_cuda(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    uint32_t rows) {
  const uint32_t r = blockIdx.x;
  if (r >= rows) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  constexpr int VEC_PER_ROW = DFLASH2_H / 8;

  const int64_t off = static_cast<int64_t>(r) * VEC_PER_ROW + tid;
  const uint4 x_vec = reinterpret_cast<const uint4*>(x)[off];
  const uint4 w_vec = reinterpret_cast<const uint4*>(w)[tid];

  __shared__ float s_warp[8];
  const float total_sq = block_reduce_sum_8warps(vec_sum_sq(x_vec), s_warp, warp, lane);
  const float scale = rsqrtf(__fadd_rn(__fmul_rn(total_sq, 1.0f / static_cast<float>(DFLASH2_H)), DFLASH2_RMS_EPS));

  reinterpret_cast<uint4*>(out)[off] = plain_norm_vec_bf16(x_vec, w_vec, scale);
}

// ---------------------------------------------------------------------------
// 3. dflash2_add_rmsnorm_2048_cuda
//    Grid: (rows, 1, 1), Block: (256, 1, 1) [num_warps = 8]
//    In-place residual += h (BF16), then plain RMSNorm(residual, w) -> out.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dflash2_add_rmsnorm_2048_cuda(
    const uint16_t* __restrict__ h,
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    uint32_t rows) {
  const uint32_t r = blockIdx.x;
  if (r >= rows) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  constexpr int VEC_PER_ROW = DFLASH2_H / 8;

  const int64_t off = static_cast<int64_t>(r) * VEC_PER_ROW + tid;
  const uint4 h_vec = reinterpret_cast<const uint4*>(h)[off];
  uint4* res4 = reinterpret_cast<uint4*>(residual);
  const uint4 res_new = add_vec_bf16(res4[off], h_vec);
  res4[off] = res_new;

  const uint4 w_vec = reinterpret_cast<const uint4*>(w)[tid];
  __shared__ float s_warp[8];
  const float total_sq = block_reduce_sum_8warps(vec_sum_sq(res_new), s_warp, warp, lane);
  const float scale = rsqrtf(__fadd_rn(__fmul_rn(total_sq, 1.0f / static_cast<float>(DFLASH2_H)), DFLASH2_RMS_EPS));

  reinterpret_cast<uint4*>(out)[off] = plain_norm_vec_bf16(res_new, w_vec, scale);
}

// ---------------------------------------------------------------------------
// 4. dflash2_gconv_prepare_2048_cuda
//    Grid: (batch, 8, 1), Block: (256, 1, 1) [num_warps = 8]
//    DFlashGroupedConv side = 0 (input). coef is [batch, 8, 2, 2, 128] BF16.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dflash2_gconv_prepare_2048_cuda(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ coef,
    const uint16_t* __restrict__ base_side0,
    uint16_t* __restrict__ out,
    uint32_t batch) {
  const uint32_t b = blockIdx.x;
  const uint32_t s = blockIdx.y;
  if (b >= batch || s >= DFLASH2_BLOCK) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int grp = tid >> 1;  // 8 channels per thread, group = 16 -> all 8 in same group
  constexpr int VEC_PER_ROW = DFLASH2_H / 8;

  const int64_t row = static_cast<int64_t>(b) * DFLASH2_BLOCK + s;
  const int64_t coef_base = row * (2 * DFLASH2_CONV_TAPS * DFLASH2_CONV_NUM_GROUPS);  // side = 0
  const float d0 = bf16_bits_to_f32(coef[coef_base + grp]);
  const float d1 = bf16_bits_to_f32(coef[coef_base + DFLASH2_CONV_NUM_GROUPS + grp]);

  const uint4* x4 = reinterpret_cast<const uint4*>(x);
  const uint4* base4 = reinterpret_cast<const uint4*>(base_side0);
  const uint4 x0_vec = x4[row * VEC_PER_ROW + tid];
  const uint4 b0_vec = base4[tid];
  const bool has_prev = (s > 0u);
  const uint4 x1_vec = has_prev ? x4[(row - 1) * VEC_PER_ROW + tid] : make_uint4(0u, 0u, 0u, 0u);
  const uint4 b1_vec = has_prev ? base4[VEC_PER_ROW + tid] : make_uint4(0u, 0u, 0u, 0u);

  reinterpret_cast<uint4*>(out)[row * VEC_PER_ROW + tid] =
      gconv_vec_bf16(x0_vec, b0_vec, d0, has_prev, x1_vec, b1_vec, d1);
}

// ---------------------------------------------------------------------------
// 5. dflash2_gconv_finish_2048_cuda
//    Grid: (batch, 8, 1), Block: (256, 1, 1) [num_warps = 8]
//    DFlashGroupedConv side = 1 (output). coef is [batch, 8, 2, 2, 128] BF16.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dflash2_gconv_finish_2048_cuda(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ coef,
    const uint16_t* __restrict__ base_side1,
    uint16_t* __restrict__ out,
    uint32_t batch) {
  const uint32_t b = blockIdx.x;
  const uint32_t s = blockIdx.y;
  if (b >= batch || s >= DFLASH2_BLOCK) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int grp = tid >> 1;
  constexpr int VEC_PER_ROW = DFLASH2_H / 8;

  const int64_t row = static_cast<int64_t>(b) * DFLASH2_BLOCK + s;
  const int64_t coef_base =
      row * (2 * DFLASH2_CONV_TAPS * DFLASH2_CONV_NUM_GROUPS) +
      (DFLASH2_CONV_TAPS * DFLASH2_CONV_NUM_GROUPS);  // side = 1 (+256)
  const float d0 = bf16_bits_to_f32(coef[coef_base + grp]);
  const float d1 = bf16_bits_to_f32(coef[coef_base + DFLASH2_CONV_NUM_GROUPS + grp]);

  const uint4* x4 = reinterpret_cast<const uint4*>(x);
  const uint4* base4 = reinterpret_cast<const uint4*>(base_side1);
  const uint4 x0_vec = x4[row * VEC_PER_ROW + tid];
  const uint4 b0_vec = base4[tid];
  const bool has_prev = (s > 0u);
  const uint4 x1_vec = has_prev ? x4[(row - 1) * VEC_PER_ROW + tid] : make_uint4(0u, 0u, 0u, 0u);
  const uint4 b1_vec = has_prev ? base4[VEC_PER_ROW + tid] : make_uint4(0u, 0u, 0u, 0u);

  reinterpret_cast<uint4*>(out)[row * VEC_PER_ROW + tid] =
      gconv_vec_bf16(x0_vec, b0_vec, d0, has_prev, x1_vec, b1_vec, d1);
}

// ---------------------------------------------------------------------------
// 6. dflash2_gconv_finish_add_rmsnorm_2048_cuda
//    Grid: (batch, 8, 1), Block: (256, 1, 1) [num_warps = 8]
//    Fuses gconv_finish(side=1) + in-place residual add + plain RMSNorm(w).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dflash2_gconv_finish_add_rmsnorm_2048_cuda(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ coef,
    const uint16_t* __restrict__ base_side1,
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    uint32_t batch) {
  const uint32_t b = blockIdx.x;
  const uint32_t s = blockIdx.y;
  if (b >= batch || s >= DFLASH2_BLOCK) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = tid >> 1;
  constexpr int VEC_PER_ROW = DFLASH2_H / 8;

  const int64_t row = static_cast<int64_t>(b) * DFLASH2_BLOCK + s;
  const int64_t coef_base =
      row * (2 * DFLASH2_CONV_TAPS * DFLASH2_CONV_NUM_GROUPS) +
      (DFLASH2_CONV_TAPS * DFLASH2_CONV_NUM_GROUPS);  // side = 1
  const float d0 = bf16_bits_to_f32(coef[coef_base + grp]);
  const float d1 = bf16_bits_to_f32(coef[coef_base + DFLASH2_CONV_NUM_GROUPS + grp]);

  const uint4* x4 = reinterpret_cast<const uint4*>(x);
  const uint4* base4 = reinterpret_cast<const uint4*>(base_side1);
  const uint4 x0_vec = x4[row * VEC_PER_ROW + tid];
  const uint4 b0_vec = base4[tid];
  const bool has_prev = (s > 0u);
  const uint4 x1_vec = has_prev ? x4[(row - 1) * VEC_PER_ROW + tid] : make_uint4(0u, 0u, 0u, 0u);
  const uint4 b1_vec = has_prev ? base4[VEC_PER_ROW + tid] : make_uint4(0u, 0u, 0u, 0u);

  const uint4 conv_vec = gconv_vec_bf16(x0_vec, b0_vec, d0, has_prev, x1_vec, b1_vec, d1);

  const int64_t off = row * VEC_PER_ROW + tid;
  uint4* res4 = reinterpret_cast<uint4*>(residual);
  const uint4 res_new = add_vec_bf16(res4[off], conv_vec);
  res4[off] = res_new;

  const uint4 w_vec = reinterpret_cast<const uint4*>(w)[tid];
  __shared__ float s_warp[8];
  const float total_sq = block_reduce_sum_8warps(vec_sum_sq(res_new), s_warp, warp, lane);
  const float scale = rsqrtf(__fadd_rn(__fmul_rn(total_sq, 1.0f / static_cast<float>(DFLASH2_H)), DFLASH2_RMS_EPS));

  reinterpret_cast<uint4*>(out)[off] = plain_norm_vec_bf16(res_new, w_vec, scale);
}

// ---------------------------------------------------------------------------
// 7. dflash2_k_norm_rope_ring_write_cuda
//    Grid: (rows, 1, 1), Block: (64, 1, 1) [num_warps = 2]
//    Applies K RMSNorm + NeoX RoPE to kv_in[r, 0..255] and writes K and raw V
//    into ring cache [slot, layer_idx, pos % 2048, kv_head, 128].
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64) void dflash2_k_norm_rope_ring_write_cuda(
    const uint16_t* __restrict__ kv_in,
    const uint16_t* __restrict__ k_norm_w,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    uint16_t* __restrict__ k_ring,
    uint16_t* __restrict__ v_ring,
    uint32_t layer_idx,
    uint32_t num_layers,
    uint32_t rows) {
  const uint32_t r = blockIdx.x;
  if (r >= rows || layer_idx >= num_layers) {
    return;
  }
  const int32_t slot = slots[r];
  const int32_t pos = positions[r];
  if (slot < 0 || pos < 0) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int kv_head = tid >> 5;  // warp 0 -> head 0, warp 1 -> head 1
  const int lane = tid & 31;

  const int64_t kv_row_base = static_cast<int64_t>(r) * (2 * DFLASH2_KV_HEADS * DFLASH2_D);
  const uint16_t* k_src = kv_in + kv_row_base + kv_head * DFLASH2_D;
  const uint16_t* v_src = kv_in + kv_row_base + (DFLASH2_KV_HEADS + kv_head) * DFLASH2_D;

  const float x0 = bf16_bits_to_f32(k_src[lane]);
  const float x1 = bf16_bits_to_f32(k_src[lane + 32]);
  const float x2 = bf16_bits_to_f32(k_src[lane + 64]);
  const float x3 = bf16_bits_to_f32(k_src[lane + 96]);

  const float sq = warp_reduce_sum(
      __fmaf_rn(x0, x0, __fmaf_rn(x1, x1, __fmaf_rn(x2, x2, x3 * x3))));
  const float inv = rsqrtf(__fadd_rn(__fmul_rn(sq, 1.0f / static_cast<float>(DFLASH2_D)), DFLASH2_RMS_EPS));

  const float y0 = __fmul_rn(__fmul_rn(x0, inv), bf16_bits_to_f32(k_norm_w[lane]));
  const float y1 = __fmul_rn(__fmul_rn(x1, inv), bf16_bits_to_f32(k_norm_w[lane + 32]));
  const float y2 = __fmul_rn(__fmul_rn(x2, inv), bf16_bits_to_f32(k_norm_w[lane + 64]));
  const float y3 = __fmul_rn(__fmul_rn(x3, inv), bf16_bits_to_f32(k_norm_w[lane + 96]));

  float c0, s0, c1, s1;
  rope_cos_sin(pos, lane, c0, s0);
  rope_cos_sin(pos, lane + 32, c1, s1);

  const float r0 = __fadd_rn(__fmul_rn(y0, c0), __fmul_rn(-y2, s0));
  const float r2 = __fadd_rn(__fmul_rn(y2, c0), __fmul_rn(y0, s0));
  const float r1 = __fadd_rn(__fmul_rn(y1, c1), __fmul_rn(-y3, s1));
  const float r3 = __fadd_rn(__fmul_rn(y3, c1), __fmul_rn(y1, s1));

  const int32_t ring_pos = pos & (DFLASH2_WINDOW - 1);
  const int64_t ring_off =
      (((static_cast<int64_t>(slot) * static_cast<int64_t>(num_layers) + layer_idx) * DFLASH2_WINDOW +
        ring_pos) *
           DFLASH2_KV_HEADS +
       kv_head) *
      DFLASH2_D;

  uint16_t* k_dst = k_ring + ring_off;
  uint16_t* v_dst = v_ring + ring_off;

  k_dst[lane] = f32_to_bf16_bits_rn(r0);
  k_dst[lane + 32] = f32_to_bf16_bits_rn(r1);
  k_dst[lane + 64] = f32_to_bf16_bits_rn(r2);
  k_dst[lane + 96] = f32_to_bf16_bits_rn(r3);

  v_dst[lane] = v_src[lane];
  v_dst[lane + 32] = v_src[lane + 32];
  v_dst[lane + 64] = v_src[lane + 64];
  v_dst[lane + 96] = v_src[lane + 96];
}

// ---------------------------------------------------------------------------
// 8. dflash2_qk_norm_rope_block_cuda
//    Grid: (rows, 18, 1), Block: (128, 1, 1) [num_warps = 4]
//    In-place QK RMSNorm + NeoX RoPE on qkv_in_out[rows, (16 + 2 + 2) * 128].
//    blockIdx.y in 0..15 -> Q heads, 16..17 -> K heads; V untouched.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void dflash2_qk_norm_rope_block_cuda(
    uint16_t* __restrict__ qkv_in_out,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    uint32_t rows) {
  const uint32_t r = blockIdx.x;
  const uint32_t head = blockIdx.y;
  if (r >= rows || head >= (DFLASH2_Q_HEADS + DFLASH2_KV_HEADS)) {
    return;
  }
  const int32_t pos = positions[r];
  if (pos < 0) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  constexpr int QKV_STRIDE = (DFLASH2_Q_HEADS + 2 * DFLASH2_KV_HEADS) * DFLASH2_D;  // 2560
  uint16_t* head_ptr = qkv_in_out + static_cast<int64_t>(r) * QKV_STRIDE + static_cast<int64_t>(head) * DFLASH2_D;
  const uint16_t* norm_w = (head < DFLASH2_Q_HEADS) ? q_norm_w : k_norm_w;

  const float x = bf16_bits_to_f32(head_ptr[tid]);
  const float w_sq = warp_reduce_sum(x * x);

  __shared__ float s_warp[4];
  __shared__ float s_y[DFLASH2_D];
  if (lane == 0) {
    s_warp[warp] = w_sq;
  }
  __syncthreads();

  const float total_sq = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
  const float inv = rsqrtf(__fadd_rn(__fmul_rn(total_sq, 1.0f / static_cast<float>(DFLASH2_D)), DFLASH2_RMS_EPS));
  s_y[tid] = __fmul_rn(__fmul_rn(x, inv), bf16_bits_to_f32(norm_w[tid]));
  __syncthreads();

  const int pair = tid & (DFLASH2_ROPE_HALF - 1);
  const bool is_hi = (tid >= DFLASH2_ROPE_HALF);
  const float lo = s_y[pair];
  const float hi = s_y[pair + DFLASH2_ROPE_HALF];

  float c, s;
  rope_cos_sin(pos, pair, c, s);
  const float rotated = is_hi
                            ? __fadd_rn(__fmul_rn(hi, c), __fmul_rn(lo, s))
                            : __fadd_rn(__fmul_rn(lo, c), __fmul_rn(-hi, s));
  head_ptr[tid] = f32_to_bf16_bits_rn(rotated);
}

// ---------------------------------------------------------------------------
// 9. dflash2_attn_causal_swa_split_cuda
//    Grid: (batch * 2 * splits, 8, 1), Block: (256, 1, 1) [num_warps = 8]
//    Causal sliding-window (WINDOW=2048) GQA attention split stage.
//    Each CTA processes 1 (b, kv_head, split) x 1 query slot s in 0..7 across
//    all 8 Q heads belonging to kv_head (1 warp per Q head, 4 D-elems per lane).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dflash2_attn_causal_swa_split_cuda(
    const uint16_t* __restrict__ qkv_block,
    const uint16_t* __restrict__ k_ring,
    const uint16_t* __restrict__ v_ring,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ anchor_positions,
    const int32_t* __restrict__ ctx_lens,
    uint32_t layer_idx,
    uint32_t num_layers,
    uint32_t splits,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    uint32_t batch) {
  if (splits == 0u || splits > DFLASH2_MAX_SPLITS || layer_idx >= num_layers) {
    return;
  }
  const uint32_t s = blockIdx.y;
  if (s >= DFLASH2_BLOCK) {
    return;
  }
  const uint32_t bx = blockIdx.x;
  const uint32_t split = bx % splits;
  const uint32_t bk = bx / splits;
  const uint32_t kv_head = bk & 1u;
  const uint32_t b = bk >> 1;
  if (b >= batch) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;       // 0..7 -> Q head offset within GQA group
  const int lane = tid & 31;       // 0..31 -> 4 contiguous elements d = lane*4 .. +3
  const uint32_t q_head = kv_head * DFLASH2_GQA_GROUP + static_cast<uint32_t>(warp);

  const int64_t lse_idx =
      ((static_cast<int64_t>(b) * DFLASH2_BLOCK + s) * DFLASH2_Q_HEADS + q_head) *
          static_cast<int64_t>(splits) +
      split;
  float* out_ptr = partial_out + lse_idx * DFLASH2_D + lane * 4;

  const int32_t slot = slots[b];
  const int32_t anchor_pos = anchor_positions[b];
  const int32_t ctx_len = ctx_lens[b] > 0 ? ctx_lens[b] : 0;

  if (slot < 0 || anchor_pos < 0) {
    if (lane == 0) {
      partial_lse[lse_idx] = -INFINITY;
    }
    out_ptr[0] = 0.0f;
    out_ptr[1] = 0.0f;
    out_ptr[2] = 0.0f;
    out_ptr[3] = 0.0f;
    return;
  }

  const int32_t q_pos = anchor_pos + static_cast<int32_t>(s);
  int32_t min_ctx_pos = anchor_pos - ctx_len;
  const int32_t win_floor = q_pos - (DFLASH2_WINDOW - 1);
  if (win_floor > min_ctx_pos) {
    min_ctx_pos = win_floor;
  }
  if (min_ctx_pos < 0) {
    min_ctx_pos = 0;
  }
  const int32_t vis_ctx = (anchor_pos > min_ctx_pos) ? (anchor_pos - min_ctx_pos) : 0;
  const int32_t total_vis = vis_ctx + static_cast<int32_t>(s) + 1;

  const int32_t chunk = (total_vis + static_cast<int32_t>(splits) - 1) / static_cast<int32_t>(splits);
  const int32_t k_start = static_cast<int32_t>(split) * chunk;
  const int32_t k_end = (k_start + chunk < total_vis) ? (k_start + chunk) : total_vis;

  if (k_start >= k_end) {
    if (lane == 0) {
      partial_lse[lse_idx] = -INFINITY;
    }
    out_ptr[0] = 0.0f;
    out_ptr[1] = 0.0f;
    out_ptr[2] = 0.0f;
    out_ptr[3] = 0.0f;
    return;
  }

  constexpr int QKV_STRIDE = (DFLASH2_Q_HEADS + 2 * DFLASH2_KV_HEADS) * DFLASH2_D;  // 2560
  const int64_t q_row = static_cast<int64_t>(b) * DFLASH2_BLOCK + s;
  const uint2 q_raw = reinterpret_cast<const uint2*>(
      qkv_block + q_row * QKV_STRIDE + static_cast<int64_t>(q_head) * DFLASH2_D)[lane];
  const float q0 = __uint_as_float(q_raw.x << 16);
  const float q1 = __uint_as_float(q_raw.x & 0xffff0000u);
  const float q2 = __uint_as_float(q_raw.y << 16);
  const float q3 = __uint_as_float(q_raw.y & 0xffff0000u);

  const int64_t ring_layer_base =
      (static_cast<int64_t>(slot) * static_cast<int64_t>(num_layers) + layer_idx) * DFLASH2_WINDOW;
  const int64_t block_row_base = static_cast<int64_t>(b) * DFLASH2_BLOCK;
  const int64_t k_block_off = static_cast<int64_t>(DFLASH2_Q_HEADS + kv_head) * DFLASH2_D;
  const int64_t v_block_off = static_cast<int64_t>(DFLASH2_Q_HEADS + DFLASH2_KV_HEADS + kv_head) * DFLASH2_D;

  float m_i = -INFINITY;
  float l_i = 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

  for (int32_t idx = k_start; idx < k_end; ++idx) {
    const uint16_t* k_ptr;
    const uint16_t* v_ptr;
    if (idx < vis_ctx) {
      const int32_t k_pos = min_ctx_pos + idx;
      const int32_t ring_pos = k_pos & (DFLASH2_WINDOW - 1);
      const int64_t off = ((ring_layer_base + ring_pos) * DFLASH2_KV_HEADS + kv_head) * DFLASH2_D;
      k_ptr = k_ring + off;
      v_ptr = v_ring + off;
    } else {
      const int32_t j = idx - vis_ctx;
      const int64_t k_row = block_row_base + j;
      k_ptr = qkv_block + k_row * QKV_STRIDE + k_block_off;
      v_ptr = qkv_block + k_row * QKV_STRIDE + v_block_off;
    }

    const uint2 k_raw = __ldg(reinterpret_cast<const uint2*>(k_ptr) + lane);
    const uint2 v_raw = __ldg(reinterpret_cast<const uint2*>(v_ptr) + lane);

    const float k0 = __uint_as_float(k_raw.x << 16);
    const float k1 = __uint_as_float(k_raw.x & 0xffff0000u);
    const float k2 = __uint_as_float(k_raw.y << 16);
    const float k3 = __uint_as_float(k_raw.y & 0xffff0000u);

    const float v0 = __uint_as_float(v_raw.x << 16);
    const float v1 = __uint_as_float(v_raw.x & 0xffff0000u);
    const float v2 = __uint_as_float(v_raw.y << 16);
    const float v3 = __uint_as_float(v_raw.y & 0xffff0000u);

    const float dot = warp_reduce_sum(
        __fmaf_rn(q0, k0, __fmaf_rn(q1, k1, __fmaf_rn(q2, k2, q3 * k3))));
    const float score = dot * DFLASH2_ATTN_SCALE;

    const float m_new = fmaxf(m_i, score);
    const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
    const float p = expf(score - m_new);

    l_i = __fmaf_rn(l_i, alpha, p);
    acc0 = __fmaf_rn(acc0, alpha, p * v0);
    acc1 = __fmaf_rn(acc1, alpha, p * v1);
    acc2 = __fmaf_rn(acc2, alpha, p * v2);
    acc3 = __fmaf_rn(acc3, alpha, p * v3);
    m_i = m_new;
  }

  const float inv_l = __fdiv_rn(1.0f, l_i);
  if (lane == 0) {
    partial_lse[lse_idx] = m_i + logf(l_i);
  }
  out_ptr[0] = acc0 * inv_l;
  out_ptr[1] = acc1 * inv_l;
  out_ptr[2] = acc2 * inv_l;
  out_ptr[3] = acc3 * inv_l;
}

// ---------------------------------------------------------------------------
// 10. dflash2_attn_causal_swa_merge_cuda
//     Grid: (batch * 8, 16, 1), Block: (128, 1, 1) [num_warps = 4]
//     Merges split partial outputs and LSEs into [batch * 8, 16 * 128] BF16.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void dflash2_attn_causal_swa_merge_cuda(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_lse,
    uint16_t* __restrict__ out,
    uint32_t splits,
    uint32_t batch) {
  const uint32_t row = blockIdx.x;
  const uint32_t q_head = blockIdx.y;
  if (row >= batch * DFLASH2_BLOCK || q_head >= DFLASH2_Q_HEADS ||
      splits == 0u || splits > DFLASH2_MAX_SPLITS) {
    return;
  }

  const int d = static_cast<int>(threadIdx.x);
  const int64_t lse_base =
      (static_cast<int64_t>(row) * DFLASH2_Q_HEADS + q_head) * static_cast<int64_t>(splits);

  __shared__ float s_lse[DFLASH2_MAX_SPLITS];
  __shared__ float s_w[DFLASH2_MAX_SPLITS];
  __shared__ float s_inv_sum;

  if (d < static_cast<int>(splits)) {
    s_lse[d] = partial_lse[lse_base + d];
  }
  __syncthreads();

  if (d == 0) {
    float m_global = -INFINITY;
    for (uint32_t p = 0; p < splits; ++p) {
      m_global = fmaxf(m_global, s_lse[p]);
    }
    if (m_global == -INFINITY) {
      for (uint32_t p = 0; p < splits; ++p) {
        s_w[p] = 0.0f;
      }
      s_inv_sum = 0.0f;
    } else {
      float sum_w = 0.0f;
      for (uint32_t p = 0; p < splits; ++p) {
        const float w = (s_lse[p] == -INFINITY) ? 0.0f : expf(s_lse[p] - m_global);
        s_w[p] = w;
        sum_w += w;
      }
      s_inv_sum = (sum_w > 0.0f) ? __fdiv_rn(1.0f, sum_w) : 0.0f;
    }
  }
  __syncthreads();

  float acc = 0.0f;
  for (uint32_t p = 0; p < splits; ++p) {
    const float w = s_w[p];
    if (w != 0.0f) {
      acc = __fmaf_rn(w, partial_out[(lse_base + p) * DFLASH2_D + d], acc);
    }
  }
  const int64_t out_idx =
      static_cast<int64_t>(row) * (DFLASH2_Q_HEADS * DFLASH2_D) +
      static_cast<int64_t>(q_head) * DFLASH2_D + d;
  out[out_idx] = f32_to_bf16_bits_rn(acc * s_inv_sum);
}

// ---------------------------------------------------------------------------
// 11. dflash2_silu_mul_6144_cuda
//     Grid: (rows, 3, 1), Block: (256, 1, 1) [num_warps = 8]
//     gate_up is [rows, 12288] BF16 ([gate(6144), up(6144)]), out is [rows, 6144] BF16.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dflash2_silu_mul_6144_cuda(
    const uint16_t* __restrict__ gate_up,
    uint16_t* __restrict__ out,
    uint32_t rows) {
  const uint32_t r = blockIdx.x;
  const uint32_t chunk = blockIdx.y;
  if (r >= rows || chunk >= 3u) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int VEC_PER_INTER = DFLASH2_INTER / 8;     // 768
  constexpr int VEC_PER_CHUNK = 256;                   // 2048 elements

  const int64_t vec_col = static_cast<int64_t>(chunk) * VEC_PER_CHUNK + tid;
  const uint4* gu4 = reinterpret_cast<const uint4*>(gate_up);
  const int64_t gu_row = static_cast<int64_t>(r) * (2 * VEC_PER_INTER);
  const uint4 g_vec = gu4[gu_row + vec_col];
  const uint4 u_vec = gu4[gu_row + VEC_PER_INTER + vec_col];

  reinterpret_cast<uint4*>(out)[static_cast<int64_t>(r) * VEC_PER_INTER + vec_col] = make_uint4(
      silu_mul_pair_bf16(g_vec.x, u_vec.x),
      silu_mul_pair_bf16(g_vec.y, u_vec.y),
      silu_mul_pair_bf16(g_vec.z, u_vec.z),
      silu_mul_pair_bf16(g_vec.w, u_vec.w));
}

// ---------------------------------------------------------------------------
// 12. dflash2_embed_block_2048_cuda
//     Grid: (batch, 8, 1), Block: (256, 1, 1) [num_warps = 8]
//     Fills block embeddings: slot 0 from anchors[b], slots 1..7 from mask_token_id.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dflash2_embed_block_2048_cuda(
    const uint16_t* __restrict__ embed_table,
    const int32_t* __restrict__ anchors,
    uint16_t* __restrict__ out,
    uint32_t mask_token_id,
    uint32_t batch) {
  const uint32_t b = blockIdx.x;
  const uint32_t s = blockIdx.y;
  if (b >= batch || s >= DFLASH2_BLOCK) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int VEC_PER_ROW = DFLASH2_H / 8;

  const int32_t tok_id = (s == 0u) ? anchors[b] : static_cast<int32_t>(mask_token_id);
  const int64_t out_off = (static_cast<int64_t>(b) * DFLASH2_BLOCK + s) * VEC_PER_ROW + tid;
  if (tok_id < 0) {
    reinterpret_cast<uint4*>(out)[out_off] = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const int64_t src_off = static_cast<int64_t>(tok_id) * VEC_PER_ROW + tid;
  reinterpret_cast<uint4*>(out)[out_off] = reinterpret_cast<const uint4*>(embed_table)[src_off];
}

// ---------------------------------------------------------------------------
// 13. dflash2_selector_walk_cuda
//     Grid: (batch, 1, 1), Block: (256, 1, 1) [num_warps = 8]
//     Fused CandidateSelector scoring + 7-step greedy/sampled path walk.
//     Matches SGLang CandidateSelector.build_lattice + sample_path exactly.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dflash2_selector_walk_cuda(
    const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb,
    const uint16_t* __restrict__ hp,
    const int32_t* __restrict__ anchors,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary_vals,
    const float* __restrict__ uniforms,
    const float* __restrict__ temperatures,
    const uint8_t* __restrict__ greedy_mask,
    int32_t* __restrict__ draft_tokens_out,
    float* __restrict__ q_rows_out,
    uint32_t batch) {
  const uint32_t b = blockIdx.x;
  if (b >= batch) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..7 -> 2 candidates per warp (16 total)
  const int lane = tid & 31;  // 0..31 -> 8 rank dims per lane (256 total)

  __shared__ float s_pred_hp[DFLASH2_RANK];
  __shared__ float s_scores[DFLASH2_TOPK];
  __shared__ int32_t s_pred_id;

  const float temp = temperatures[b];
  const bool is_greedy = (greedy_mask[b] != 0u) || (temp <= 0.0f);
  const float inv_temp = is_greedy ? 1.0f : __fdiv_rn(1.0f, temp);

  if (tid == 0) {
    s_pred_id = anchors[b];
  }
  __syncthreads();

  for (int step = 0; step < DFLASH2_STEPS; ++step) {
    const int32_t pred_id = s_pred_id;
    const int64_t step_idx = static_cast<int64_t>(b) * DFLASH2_STEPS + step;

    const float p_val = bf16_bits_to_f32(pred_cb[static_cast<int64_t>(pred_id) * DFLASH2_RANK + tid]);
    const float h_val = bf16_bits_to_f32(hp[step_idx * DFLASH2_RANK + tid]);
    s_pred_hp[tid] = p_val * h_val;
    __syncthreads();

    const int64_t cand_base = step_idx * DFLASH2_TOPK;
    const int r0 = lane * 8;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int c = warp * 2 + sub;
      const int32_t cid = cand_ids[cand_base + c];
      const uint4 sv = reinterpret_cast<const uint4*>(
          succ_cb + static_cast<int64_t>(cid) * DFLASH2_RANK)[lane];
      float dot = 0.0f;
      dot = __fmaf_rn(s_pred_hp[r0 + 0], __uint_as_float(sv.x << 16), dot);
      dot = __fmaf_rn(s_pred_hp[r0 + 1], __uint_as_float(sv.x & 0xffff0000u), dot);
      dot = __fmaf_rn(s_pred_hp[r0 + 2], __uint_as_float(sv.y << 16), dot);
      dot = __fmaf_rn(s_pred_hp[r0 + 3], __uint_as_float(sv.y & 0xffff0000u), dot);
      dot = __fmaf_rn(s_pred_hp[r0 + 4], __uint_as_float(sv.z << 16), dot);
      dot = __fmaf_rn(s_pred_hp[r0 + 5], __uint_as_float(sv.z & 0xffff0000u), dot);
      dot = __fmaf_rn(s_pred_hp[r0 + 6], __uint_as_float(sv.w << 16), dot);
      dot = __fmaf_rn(s_pred_hp[r0 + 7], __uint_as_float(sv.w & 0xffff0000u), dot);
      dot = warp_reduce_sum(dot);
      if (lane == 0) {
        s_scores[c] = unary_vals[cand_base + c] + dot;
      }
    }
    __syncthreads();

    if (tid == 0) {
      float* q_row = q_rows_out + cand_base;
      int chosen = 0;
      if (is_greedy) {
        float best = s_scores[0];
        for (int c = 1; c < DFLASH2_TOPK; ++c) {
          if (s_scores[c] > best) {
            best = s_scores[c];
            chosen = c;
          }
        }
        for (int c = 0; c < DFLASH2_TOPK; ++c) {
          q_row[c] = (c == chosen) ? 1.0f : 0.0f;
        }
      } else {
        float max_s = s_scores[0] * inv_temp;
        for (int c = 1; c < DFLASH2_TOPK; ++c) {
          max_s = fmaxf(max_s, s_scores[c] * inv_temp);
        }
        float sum_e = 0.0f;
        for (int c = 0; c < DFLASH2_TOPK; ++c) {
          const float e = expf(s_scores[c] * inv_temp - max_s);
          s_scores[c] = e;
          sum_e += e;
        }
        const float inv_sum = __fdiv_rn(1.0f, sum_e);
        const float u = uniforms[step_idx];
        float cdf = 0.0f;
        for (int c = 0; c < DFLASH2_TOPK; ++c) {
          const float p = s_scores[c] * inv_sum;
          q_row[c] = p;
          cdf += p;
          if (u >= cdf) {
            chosen += 1;
          }
        }
        if (chosen >= DFLASH2_TOPK) {
          chosen = DFLASH2_TOPK - 1;
        }
      }
      const int32_t tok = cand_ids[cand_base + chosen];
      draft_tokens_out[step_idx] = tok;
      s_pred_id = tok;
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 14. dflash2_mtp_fusion_prep_2048_cuda
//     Grid: (batch, 1, 1), Block: (256, 1, 1) [num_warps = 8]
//     Prepares [batch, 4096] BF16 = concat(RMSNorm(res_buf[b*8], enorm),
//     RMSNorm(prev_hidden[slots[b]], hnorm)) for DFly2 slot-0 MTPFusion.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dflash2_mtp_fusion_prep_2048_cuda(
    const uint16_t* __restrict__ res_buf,
    const uint16_t* __restrict__ prev_hidden,
    const int32_t* __restrict__ slots,
    const uint16_t* __restrict__ enorm_w,
    const uint16_t* __restrict__ hnorm_w,
    uint16_t* __restrict__ out_4096,
    uint32_t batch) {
  const uint32_t b = blockIdx.x;
  if (b >= batch) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int VEC_PER_ROW = DFLASH2_H / 8;  // 256
  uint4* out4 = reinterpret_cast<uint4*>(out_4096);
  const int64_t out_base = static_cast<int64_t>(b) * (2 * VEC_PER_ROW);
  const int32_t slot = slots[b];
  if (slot < 0) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    out4[out_base + tid] = zero4;
    out4[out_base + VEC_PER_ROW + tid] = zero4;
    return;
  }
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint4* res4 = reinterpret_cast<const uint4*>(res_buf);
  const uint4* hid4 = reinterpret_cast<const uint4*>(prev_hidden);

  const uint4 e_vec = res4[static_cast<int64_t>(b) * DFLASH2_BLOCK * VEC_PER_ROW + tid];
  const uint4 ew_vec = reinterpret_cast<const uint4*>(enorm_w)[tid];
  __shared__ float s_warp[8];
  const float e_sq = block_reduce_sum_8warps(vec_sum_sq(e_vec), s_warp, warp, lane);
  const float e_scale =
      rsqrtf(__fadd_rn(__fmul_rn(e_sq, 1.0f / static_cast<float>(DFLASH2_H)), DFLASH2_RMS_EPS));

  out4[out_base + tid] = plain_norm_vec_bf16(e_vec, ew_vec, e_scale);

  const uint4 h_vec = hid4[static_cast<int64_t>(slot) * VEC_PER_ROW + tid];
  const uint4 hw_vec = reinterpret_cast<const uint4*>(hnorm_w)[tid];
  __syncthreads();
  const float h_sq = block_reduce_sum_8warps(vec_sum_sq(h_vec), s_warp, warp, lane);
  const float h_scale =
      rsqrtf(__fadd_rn(__fmul_rn(h_sq, 1.0f / static_cast<float>(DFLASH2_H)), DFLASH2_RMS_EPS));
  out4[out_base + VEC_PER_ROW + tid] = plain_norm_vec_bf16(h_vec, hw_vec, h_scale);
}

// ---------------------------------------------------------------------------
// 15. dflash2_mtp_fusion_apply_2048_cuda
//     Grid: (batch, 1, 1), Block: (256, 1, 1) [num_warps = 8]
//     In-place res_buf[b*8] += gate * fused[b] when ctx_lens[b] >= min_ctx.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dflash2_mtp_fusion_apply_2048_cuda(
    const uint16_t* __restrict__ fused,
    const uint16_t* __restrict__ gate,
    const int32_t* __restrict__ ctx_lens,
    uint32_t min_ctx,
    uint16_t* __restrict__ res_buf,
    uint32_t batch) {
  const uint32_t b = blockIdx.x;
  if (b >= batch) {
    return;
  }
  const int32_t ctx_len = ctx_lens[b];
  if (ctx_len < 0 || static_cast<uint32_t>(ctx_len) < min_ctx) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int VEC_PER_ROW = DFLASH2_H / 8;

  const uint4 f_vec = reinterpret_cast<const uint4*>(fused)[static_cast<int64_t>(b) * VEC_PER_ROW + tid];
  const uint4 g_vec = reinterpret_cast<const uint4*>(gate)[tid];
  uint4* res4 = reinterpret_cast<uint4*>(res_buf);
  const int64_t r_off = static_cast<int64_t>(b) * DFLASH2_BLOCK * VEC_PER_ROW + tid;
  const uint4 r_vec = res4[r_off];

  res4[r_off] = make_uint4(
      blend_pair_bf16(r_vec.x, g_vec.x, f_vec.x),
      blend_pair_bf16(r_vec.y, g_vec.y, f_vec.y),
      blend_pair_bf16(r_vec.z, g_vec.z, f_vec.z),
      blend_pair_bf16(r_vec.w, g_vec.w, f_vec.w));
}

// ---------------------------------------------------------------------------
// 16. dflash2_gconv_finish_add_gemma_rmsnorm_2048_cuda
//     Grid: (batch, 8, 1), Block: (256, 1, 1) [num_warps = 8]
//     Fuses gconv_finish(side=1) + in-place residual add + Gemma RMSNorm(1 + w).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dflash2_gconv_finish_add_gemma_rmsnorm_2048_cuda(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ coef,
    const uint16_t* __restrict__ base_side1,
    uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    uint32_t batch) {
  const uint32_t b = blockIdx.x;
  const uint32_t s = blockIdx.y;
  if (b >= batch || s >= DFLASH2_BLOCK) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = tid >> 1;
  constexpr int VEC_PER_ROW = DFLASH2_H / 8;

  const int64_t row = static_cast<int64_t>(b) * DFLASH2_BLOCK + s;
  const int64_t coef_base =
      row * (2 * DFLASH2_CONV_TAPS * DFLASH2_CONV_NUM_GROUPS) +
      (DFLASH2_CONV_TAPS * DFLASH2_CONV_NUM_GROUPS);
  const float d0 = bf16_bits_to_f32(coef[coef_base + grp]);
  const float d1 = bf16_bits_to_f32(coef[coef_base + DFLASH2_CONV_NUM_GROUPS + grp]);

  const uint4* x4 = reinterpret_cast<const uint4*>(x);
  const uint4* base4 = reinterpret_cast<const uint4*>(base_side1);
  const uint4 x0_vec = x4[row * VEC_PER_ROW + tid];
  const uint4 b0_vec = base4[tid];
  const bool has_prev = (s > 0u);
  const uint4 x1_vec = has_prev ? x4[(row - 1) * VEC_PER_ROW + tid] : make_uint4(0u, 0u, 0u, 0u);
  const uint4 b1_vec = has_prev ? base4[VEC_PER_ROW + tid] : make_uint4(0u, 0u, 0u, 0u);

  const uint4 conv_vec = gconv_vec_bf16(x0_vec, b0_vec, d0, has_prev, x1_vec, b1_vec, d1);

  const int64_t off = row * VEC_PER_ROW + tid;
  uint4* res4 = reinterpret_cast<uint4*>(residual);
  const uint4 res_new = add_vec_bf16(res4[off], conv_vec);
  res4[off] = res_new;

  const uint4 w_vec = reinterpret_cast<const uint4*>(w)[tid];
  __shared__ float s_warp[8];
  const float total_sq = block_reduce_sum_8warps(vec_sum_sq(res_new), s_warp, warp, lane);
  const float scale =
      rsqrtf(__fadd_rn(__fmul_rn(total_sq, 1.0f / static_cast<float>(DFLASH2_H)), DFLASH2_RMS_EPS));

  reinterpret_cast<uint4*>(out)[off] = gemma_norm_vec_bf16(res_new, w_vec, scale);
}

// ---------------------------------------------------------------------------
// 17. dflash2_qsa_q_norm_rope_block_cuda
//     Grid: (rows, 16, 1), Block: (256, 1, 1) [num_warps = 8]
//     In-place Gemma Q RMSNorm (D=256) + partial NeoX RoPE (rotary_dim=64) on
//     qg_in_out[rows, 16, 2, 256] BF16 (sub=0 is Q, sub=1 is gate untouched).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dflash2_qsa_q_norm_rope_block_cuda(
    uint16_t* __restrict__ qg_in_out,
    const uint16_t* __restrict__ q_norm_w,
    const int32_t* __restrict__ positions,
    uint32_t rows) {
  constexpr int QSA_D = 256;
  constexpr int QSA_ROTARY = 64;
  constexpr int QSA_ROPE_HALF = QSA_ROTARY / 2;  // 32

  const uint32_t r = blockIdx.x;
  const uint32_t head = blockIdx.y;
  if (r >= rows || head >= DFLASH2_Q_HEADS) {
    return;
  }
  const int32_t pos = positions[r];
  if (pos < 0) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int64_t q_base =
      (static_cast<int64_t>(r) * DFLASH2_Q_HEADS + head) * (2 * QSA_D);
  uint16_t* q_ptr = qg_in_out + q_base;

  const float x = bf16_bits_to_f32(q_ptr[tid]);
  __shared__ float s_warp[8];
  __shared__ float s_rot[QSA_ROTARY];
  const float total_sq = block_reduce_sum_8warps(x * x, s_warp, warp, lane);
  const float inv =
      rsqrtf(__fadd_rn(__fmul_rn(total_sq, 1.0f / static_cast<float>(QSA_D)), DFLASH2_RMS_EPS));
  const float y = __fmul_rn(__fmul_rn(x, inv), __fadd_rn(1.0f, bf16_bits_to_f32(q_norm_w[tid])));

  if (tid < QSA_ROTARY) {
    s_rot[tid] = y;
  }
  __syncthreads();

  if (tid < QSA_ROTARY) {
    const int pair = tid & (QSA_ROPE_HALF - 1);
    const bool is_hi = (tid >= QSA_ROPE_HALF);
    const float lo = s_rot[pair];
    const float hi = s_rot[pair + QSA_ROPE_HALF];
    float c, s;
    // rotary_dim=64 inv_freq[pair] = theta^(-2*pair/64) = theta^(-2*(2*pair)/128) = kRopeInvFreq[2*pair].
    rope_cos_sin(pos, 2 * pair, c, s);
    const float rotated = is_hi
                              ? __fadd_rn(__fmul_rn(hi, c), __fmul_rn(lo, s))
                              : __fadd_rn(__fmul_rn(lo, c), __fmul_rn(-hi, s));
    q_ptr[tid] = f32_to_bf16_bits_rn(rotated);
  } else {
    q_ptr[tid] = f32_to_bf16_bits_rn(y);
  }
}

// ---------------------------------------------------------------------------
// 18. dflash2_qsa_sparse_attn_split_cuda
//     Grid: (batch * 2 * splits, 8, 1), Block: (256, 1, 1) [num_warps = 8]
//     Zero-KV-cache DFly2 sparse cross-attention reading target QSA K/V caches
//     ([slots, max_context, 2, 256] BF16) at top-2052 indexer picks.
//     1 warp per Q head (8 Q heads per KV head), 32 lanes x 8 D-elems = 256.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2) void dflash2_qsa_sparse_attn_split_cuda(
    const uint16_t* __restrict__ qg_block,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ slot_sel,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ anchor_positions,
    const int32_t* __restrict__ ctx_lens,
    uint32_t layer_idx,
    uint32_t num_layers,
    uint32_t max_context,
    uint32_t min_ctx,
    uint32_t splits,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    uint32_t batch) {
  constexpr int QSA_D = 256;
  constexpr int QSA_SEL_STRIDE = 2052;
  constexpr float QSA_ATTN_SCALE = 0.0625f;  // 1.0f / sqrtf(256.0f)

  if (splits == 0u || splits > DFLASH2_MAX_SPLITS || layer_idx >= num_layers) {
    return;
  }
  const uint32_t s = blockIdx.y;
  if (s >= DFLASH2_BLOCK) {
    return;
  }
  const uint32_t bx = blockIdx.x;
  const uint32_t split = bx % splits;
  const uint32_t bk = bx / splits;
  const uint32_t kv_head = bk & 1u;
  const uint32_t b = bk >> 1;
  if (b >= batch) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint32_t q_head = kv_head * DFLASH2_GQA_GROUP + static_cast<uint32_t>(warp);

  const int64_t lse_idx =
      ((static_cast<int64_t>(b) * DFLASH2_BLOCK + s) * DFLASH2_Q_HEADS + q_head) *
          static_cast<int64_t>(splits) +
      split;
  float* out_ptr = partial_out + lse_idx * QSA_D + lane * 8;

  const int32_t slot = slots[b];
  const int32_t anchor_pos = anchor_positions[b];
  const int32_t ctx_len = ctx_lens[b];

  const int32_t* sel_row =
      (slot >= 0)
          ? (slot_sel +
             (static_cast<int64_t>(slot) * static_cast<int64_t>(num_layers) + layer_idx) *
                 QSA_SEL_STRIDE)
          : nullptr;
  // Target QSA selectors write valid token indices into sel_row[0..QSA_SEL_STRIDE-1)
  // and store the valid entry count in sel_row[QSA_SEL_STRIDE - 1] (index 2051).
  const int32_t raw_count = (sel_row != nullptr) ? __ldg(sel_row + (QSA_SEL_STRIDE - 1)) : 0;
  const int32_t sel_count =
      (raw_count <= 0) ? 0
                       : ((raw_count >= QSA_SEL_STRIDE) ? (QSA_SEL_STRIDE - 1) : raw_count);

  if (slot < 0 || anchor_pos <= 0 || ctx_len < 0 || static_cast<uint32_t>(ctx_len) < min_ctx ||
      sel_count == 0) {
    if (lane == 0) {
      partial_lse[lse_idx] = -INFINITY;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      out_ptr[i] = 0.0f;
    }
    return;
  }

  const int32_t chunk = (sel_count + static_cast<int32_t>(splits) - 1) / static_cast<int32_t>(splits);
  const int32_t idx_start = static_cast<int32_t>(split) * chunk;
  const int32_t idx_end = (idx_start + chunk < sel_count) ? (idx_start + chunk) : sel_count;

  const int64_t q_row = static_cast<int64_t>(b) * DFLASH2_BLOCK + s;
  const int64_t q_off = (q_row * DFLASH2_Q_HEADS + q_head) * (2 * QSA_D);
  const uint4 q_raw = reinterpret_cast<const uint4*>(qg_block + q_off)[lane];

  const int64_t slot_kv_base = static_cast<int64_t>(slot) * static_cast<int64_t>(max_context);

  float m_i = -INFINITY;
  float l_i = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

  for (int32_t idx = idx_start; idx < idx_end; ++idx) {
    const int32_t k_pos = __ldg(sel_row + idx);
    if (k_pos < 0 || k_pos >= anchor_pos || static_cast<uint32_t>(k_pos) >= max_context) {
      continue;
    }
    const int64_t kv_off =
        ((slot_kv_base + static_cast<int64_t>(k_pos)) * DFLASH2_KV_HEADS + kv_head) * QSA_D;
    const uint4 k_raw = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_off) + lane);

    float dot = __fmaf_rn(__uint_as_float(q_raw.x << 16), __uint_as_float(k_raw.x << 16), 0.0f);
    dot = __fmaf_rn(__uint_as_float(q_raw.x & 0xffff0000u), __uint_as_float(k_raw.x & 0xffff0000u), dot);
    dot = __fmaf_rn(__uint_as_float(q_raw.y << 16), __uint_as_float(k_raw.y << 16), dot);
    dot = __fmaf_rn(__uint_as_float(q_raw.y & 0xffff0000u), __uint_as_float(k_raw.y & 0xffff0000u), dot);
    dot = __fmaf_rn(__uint_as_float(q_raw.z << 16), __uint_as_float(k_raw.z << 16), dot);
    dot = __fmaf_rn(__uint_as_float(q_raw.z & 0xffff0000u), __uint_as_float(k_raw.z & 0xffff0000u), dot);
    dot = __fmaf_rn(__uint_as_float(q_raw.w << 16), __uint_as_float(k_raw.w << 16), dot);
    dot = __fmaf_rn(__uint_as_float(q_raw.w & 0xffff0000u), __uint_as_float(k_raw.w & 0xffff0000u), dot);
    const float score = warp_reduce_sum(dot) * QSA_ATTN_SCALE;

    const float m_new = fmaxf(m_i, score);
    const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
    const float p = expf(score - m_new);

    const uint4 v_raw = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_off) + lane);
    l_i = __fmaf_rn(l_i, alpha, p);
    a0 = __fmaf_rn(a0, alpha, p * __uint_as_float(v_raw.x << 16));
    a1 = __fmaf_rn(a1, alpha, p * __uint_as_float(v_raw.x & 0xffff0000u));
    a2 = __fmaf_rn(a2, alpha, p * __uint_as_float(v_raw.y << 16));
    a3 = __fmaf_rn(a3, alpha, p * __uint_as_float(v_raw.y & 0xffff0000u));
    a4 = __fmaf_rn(a4, alpha, p * __uint_as_float(v_raw.z << 16));
    a5 = __fmaf_rn(a5, alpha, p * __uint_as_float(v_raw.z & 0xffff0000u));
    a6 = __fmaf_rn(a6, alpha, p * __uint_as_float(v_raw.w << 16));
    a7 = __fmaf_rn(a7, alpha, p * __uint_as_float(v_raw.w & 0xffff0000u));
    m_i = m_new;
  }

  if (l_i == 0.0f) {
    if (lane == 0) {
      partial_lse[lse_idx] = -INFINITY;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      out_ptr[i] = 0.0f;
    }
    return;
  }

  const float inv_l = __fdiv_rn(1.0f, l_i);
  if (lane == 0) {
    partial_lse[lse_idx] = m_i + logf(l_i);
  }
  out_ptr[0] = a0 * inv_l;
  out_ptr[1] = a1 * inv_l;
  out_ptr[2] = a2 * inv_l;
  out_ptr[3] = a3 * inv_l;
  out_ptr[4] = a4 * inv_l;
  out_ptr[5] = a5 * inv_l;
  out_ptr[6] = a6 * inv_l;
  out_ptr[7] = a7 * inv_l;
}

// ---------------------------------------------------------------------------
// 19. dflash2_qsa_sparse_attn_merge_gate_cuda
//     Grid: (batch * 8, 16, 1), Block: (256, 1, 1) [num_warps = 8]
//     Merges split partial outputs [batch*8, 16, splits, 256] and multiplies
//     by sigmoid(qg_block[row, q_head, 1, d]) into out[batch*8, 16*256] BF16.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dflash2_qsa_sparse_attn_merge_gate_cuda(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_lse,
    const uint16_t* __restrict__ qg_block,
    uint16_t* __restrict__ out,
    uint32_t splits,
    uint32_t batch) {
  constexpr int QSA_D = 256;

  const uint32_t row = blockIdx.x;
  const uint32_t q_head = blockIdx.y;
  if (row >= batch * DFLASH2_BLOCK || q_head >= DFLASH2_Q_HEADS ||
      splits == 0u || splits > DFLASH2_MAX_SPLITS) {
    return;
  }

  const int d = static_cast<int>(threadIdx.x);
  const int64_t lse_base =
      (static_cast<int64_t>(row) * DFLASH2_Q_HEADS + q_head) * static_cast<int64_t>(splits);

  __shared__ float s_lse[DFLASH2_MAX_SPLITS];
  __shared__ float s_w[DFLASH2_MAX_SPLITS];
  __shared__ float s_inv_sum;

  if (d < static_cast<int>(splits)) {
    s_lse[d] = partial_lse[lse_base + d];
  }
  __syncthreads();

  if (d == 0) {
    float m_global = -INFINITY;
    for (uint32_t p = 0; p < splits; ++p) {
      m_global = fmaxf(m_global, s_lse[p]);
    }
    if (m_global == -INFINITY) {
      for (uint32_t p = 0; p < splits; ++p) {
        s_w[p] = 0.0f;
      }
      s_inv_sum = 0.0f;
    } else {
      float sum_w = 0.0f;
      for (uint32_t p = 0; p < splits; ++p) {
        const float w = (s_lse[p] == -INFINITY) ? 0.0f : expf(s_lse[p] - m_global);
        s_w[p] = w;
        sum_w += w;
      }
      s_inv_sum = (sum_w > 0.0f) ? __fdiv_rn(1.0f, sum_w) : 0.0f;
    }
  }
  __syncthreads();

  float acc = 0.0f;
  for (uint32_t p = 0; p < splits; ++p) {
    const float w = s_w[p];
    if (w != 0.0f) {
      acc = __fmaf_rn(w, partial_out[(lse_base + p) * QSA_D + d], acc);
    }
  }
  const int64_t gate_idx =
      (static_cast<int64_t>(row) * DFLASH2_Q_HEADS + q_head) * (2 * QSA_D) + QSA_D + d;
  const float gate = sigmoid_f32(bf16_bits_to_f32(qg_block[gate_idx]));
  const int64_t out_idx =
      static_cast<int64_t>(row) * (DFLASH2_Q_HEADS * QSA_D) +
      static_cast<int64_t>(q_head) * QSA_D + d;
  out[out_idx] = f32_to_bf16_bits_rn(__fmul_rn(__fmul_rn(acc, s_inv_sum), gate));
}
