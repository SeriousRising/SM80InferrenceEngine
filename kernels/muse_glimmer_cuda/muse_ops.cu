// SPDX-License-Identifier: Apache-2.0
// Native SM80 CUDA kernels for Muse Glimmer 1.5 30B NVFP4 + DFlash-2.
//
// Twenty-five `extern "C" __global__` entry points in one SM80 cubin:
//   1.  mg_nvfp4_embed_lookup           - NVFP4 token embedding lookup (+ optional weightless RMSNorm)
//   2.  mg_gemma_rmsnorm                - Gemma RMSNorm: (x / rms) * (1 + w)
//   3.  mg_plain_rmsnorm                - Plain RMSNorm: (x / rms) * w (or weightless if w == nullptr)
//   4.  mg_post_norm_residual_add       - Fused Gemma post-norm + in-place residual add
//   5.  mg_post_norm_res_pre_norm       - Fused Gemma post-norm + residual add + pre-norm (Gemma/plain)
//   6.  mg_qk_norm_rope_kv_write        - Split QKVG, weightless QK-norm, optional NEOX RoPE, KV ring/linear write
//   7.  mg_gqa_gated_decode_split       - Split-KV GQA decode (Hq=32, Hkv=2, D=128, group=16, SWA/full)
//   8.  mg_gqa_gated_decode_merge       - Split-KV merge + fused sigmoid(gate) epilogue -> BF16
//   9.  mg_gqa_gated_prefill            - SM80 BF16 Tensor-Core FlashAttention-2 (Br=32, Bc=32, D=128) + gate
//   10. mg_nvfp4_dequant_bf16_2d        - Vectorized NVFP4 -> BF16 1D persistent / 2D dequantizer
//   11. mg_nvfp4_gemv_bf16              - NVFP4 GEMV/small-batch GEMM (M=1 FP32 dot, M=2..16 pure FP16 HMMA)
//   12. mg_nvfp4_lm_head_argmax_m1      - High-bandwidth sh_x M=1 NVFP4 LM-head fused argmax (592 partials)
//   13. mg_argmax_reduce_592            - Final reduction of partial (val, idx) argmax pairs
//   14. mg_bf16_logits_softcap_and_argmax - out_mult + tanh softcap + argmax (+ optional FP32 logits write)
//   15. mg_bf16_logits_softcap_top16    - Exact deterministic top-16 per row with FP32 out_mult + softcap
//   16. mg_swiglu_bf16                  - Vectorized BF16 SiLU(gate) * up
//   17. mg_concat_5_taps                - Concatenate 5 [M, H] BF16 hidden taps -> [M, 5*H]
//   18. mg_scatter_vision               - Scatter vision embeddings into text embedding positions
//   19. mg_dflash_grouped_conv          - DFlash-2 grouped conv (K_taps=2, block_size=16 zero-pad)
//   20. mg_dflash_qk_norm_rope_kv_ctx   - DFlash-2 context K plain-RMSNorm + NEOX RoPE + KV cache write
//   21. mg_dflash_qk_norm_rope_blk      - DFlash-2 block QKV split + QK plain-RMSNorm + NEOX RoPE
//   22. mg_dflash_bidir_attn            - DFlash-2 context (SWA/ring) + bidirectional block attention
//   23. mg_dflash_cand_scores           - DFlash-2 CandidateSelector bilinear transition scores [L, K, K]
//   24. mg_dflash_cand_walk_greedy      - DFlash-2 CandidateSelector greedy walk -> block_ids[0..L]
//   25. mg_add_bf16                     - Vectorized BF16 elementwise add
//
// CUDA 12.0+ compatible (NO <cuda_fp8.h>, NO SM90+ PTX), 0 B stack frame,
// 0 B local spills, <= 48 KiB static SMEM per kernel.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

// ============================================================================
// Constants & Bit-Level Conversion Helpers
// ============================================================================

constexpr double MG_INV_TWO_PI = 0.15915494309189533577;
constexpr double MG_TWO_PI = 6.28318530717958647692;
constexpr float MG_LOG2E = 1.44269504088896340736f;
constexpr float MG_LN2 = 0.69314718055994530942f;

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
  return __bfloat162float(x);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
  return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float bf16_lo_f32(uint32_t pair) {
  return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float bf16_hi_f32(uint32_t pair) {
  return __uint_as_float(pair & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float4 load_bf16x4_f32(const __nv_bfloat16* ptr) {
  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
  return make_float4(
      bf16_lo_f32(raw.x),
      bf16_hi_f32(raw.x),
      bf16_lo_f32(raw.y),
      bf16_hi_f32(raw.y));
}

__device__ __forceinline__ void store_f32x4_bf16(
    __nv_bfloat16* ptr, float a, float b, float c, float d) {
  uint2 raw;
  raw.x = pack_bf16x2_rn(a, b);
  raw.y = pack_bf16x2_rn(c, d);
  *reinterpret_cast<uint2*>(ptr) = raw;
}

__device__ __forceinline__ bool is_aligned_16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ bool is_aligned_8(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float mg_ex2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float apply_logit_softcap(float raw, float out_mult, float softcap) {
  float v = raw * out_mult;
  if (softcap > 0.0f) {
    v = softcap * tanhf(v / softcap);
  }
  return v;
}

__device__ __forceinline__ int wrap_ring_pos(int pos, int ring_len) {
  if ((ring_len & (ring_len - 1)) == 0) {
    return pos & (ring_len - 1);
  }
  int r = pos % ring_len;
  if (r < 0) r += ring_len;
  return r;
}

__device__ __forceinline__ void rope_cos_sin_f64(
    int pos, int pair_idx, int rope_dim, float rope_theta, float& c_out, float& s_out) {
  const double inv_freq =
      exp2((-2.0 * static_cast<double>(pair_idx) / static_cast<double>(rope_dim)) *
           log2(static_cast<double>(rope_theta)));
  const double angle = static_cast<double>(pos) * inv_freq;
  const double k_turns = rint(angle * MG_INV_TWO_PI);
  const float reduced = static_cast<float>(angle - k_turns * MG_TWO_PI);
  __sincosf(reduced, &s_out, &c_out);
}

// ============================================================================
// Warp & Block Reductions
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float block_reduce_sum(
    float val, float* s_warp, int warp_id, int lane, int n_warps) {
  val = warp_reduce_sum(val);
  if (lane == 0) {
    s_warp[warp_id] = val;
  }
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < n_warps) ? s_warp[lane] : 0.0f;
    v = warp_reduce_sum(v);
    if (lane == 0) {
      s_warp[0] = v;
    }
  }
  __syncthreads();
  return s_warp[0];
}

__device__ __forceinline__ void warp_reduce_argmax(float& val, int32_t& idx) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, val, off);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
    if (ov > val || (ov == val && oi < idx)) {
      val = ov;
      idx = oi;
    }
  }
}

// ============================================================================
// BF16 Vector Elementwise Helpers
// ============================================================================

__device__ __forceinline__ float pair_sum_sq(uint32_t pair) {
  const float a = bf16_lo_f32(pair);
  const float b = bf16_hi_f32(pair);
  return fmaf(b, b, a * a);
}

__device__ __forceinline__ float vec8_sum_sq(uint4 v) {
  return (pair_sum_sq(v.x) + pair_sum_sq(v.y)) +
         (pair_sum_sq(v.z) + pair_sum_sq(v.w));
}

__device__ __forceinline__ uint32_t norm_pair_bf16(
    uint32_t x_pair, uint32_t w_pair, float inv_rms, float w_offset) {
  const float x0 = bf16_lo_f32(x_pair);
  const float x1 = bf16_hi_f32(x_pair);
  const float w0 = w_offset + bf16_lo_f32(w_pair);
  const float w1 = w_offset + bf16_hi_f32(w_pair);
  return pack_bf16x2_rn((x0 * inv_rms) * w0, (x1 * inv_rms) * w1);
}

__device__ __forceinline__ uint32_t norm_pair_bf16_weightless(
    uint32_t x_pair, float inv_rms) {
  const float x0 = bf16_lo_f32(x_pair);
  const float x1 = bf16_hi_f32(x_pair);
  return pack_bf16x2_rn(x0 * inv_rms, x1 * inv_rms);
}

__device__ __forceinline__ uint32_t add_pair_bf16(uint32_t a_pair, uint32_t b_pair) {
  return pack_bf16x2_rn(
      bf16_lo_f32(a_pair) + bf16_lo_f32(b_pair),
      bf16_hi_f32(a_pair) + bf16_hi_f32(b_pair));
}

__device__ __forceinline__ uint32_t swiglu_pair_bf16(uint32_t g_pair, uint32_t u_pair) {
  const float g0 = bf16_lo_f32(g_pair);
  const float g1 = bf16_hi_f32(g_pair);
  const float u0 = bf16_lo_f32(u_pair);
  const float u1 = bf16_hi_f32(u_pair);
  return pack_bf16x2_rn(silu_f32(g0) * u0, silu_f32(g1) * u1);
}

// ============================================================================
// Branchless SM80 FP8 E4M3FN & FP4 E2M1 Decoders (NO <cuda_fp8.h>)
// ============================================================================

// Bit-exact branchless FP8 E4M3FN x2 (bytes 0 and 2) -> FP16 x2 * 2^-8.
__device__ __forceinline__ uint32_t fp8x2_to_f16x2_m8(uint32_t u01) {
  uint32_t s = (u01 << 8) & 0x80008000u;
  uint32_t m = u01 << 7;
  uint32_t res;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(res) : "r"(m), "r"(0x3F803F80u), "r"(s));
  return res;
}

__device__ __forceinline__ __half2 fp8x2_to_h2_m8(uint32_t u01) {
  const uint32_t u = fp8x2_to_f16x2_m8(u01);
  return *reinterpret_cast<const __half2*>(&u);
}

__device__ __forceinline__ float fp8_e4m3_to_f32_m8(uint8_t b) {
  const uint32_t u = fp8x2_to_f16x2_m8(static_cast<uint32_t>(b));
  const __half h = *reinterpret_cast<const __half*>(&u);
  return __half2float(h);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
  return fp8_e4m3_to_f32_m8(b) * 256.0f;
}

// 2 packed FP8 E4M3FN scale bytes (bits 0..7 and 8..15) -> float2(s0*2^-8, s1*2^-8).
__device__ __forceinline__ float2 fp8_u16_to_f2_m8(uint32_t s2) {
  const uint32_t pk = (s2 & 0xFFu) | ((s2 & 0xFF00u) << 8);
  return __half22float2(fp8x2_to_h2_m8(pk));
}

// 2 packed FP8 E4M3FN scale bytes (bits 0..15) -> half2(s0*2^7, s1*2^7).
__device__ __forceinline__ __half2 fp8_u16_to_h2_x128(uint32_t s2) {
  const uint32_t pk = (s2 & 0xFFu) | ((s2 & 0xFF00u) << 8);
  return __hmul2(fp8x2_to_h2_m8(pk), __float2half2_rn(32768.0f));
}

// Bit-exact branchless SM80 LOP3-SHIFT FP4 E2M1 -> FP16 x2 * 2^-14.
// Extracts nibbles at bits 0..3 and 16..19 when called as (w << 9, w << 12).
__device__ __forceinline__ uint32_t lop3_e2m1_u32(uint32_t a_mag, uint32_t b_sign) {
  uint32_t s = b_sign & 0x80008000u;
  uint32_t res;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(res) : "r"(a_mag), "r"(0x0E000E00u), "r"(s));
  return res;
}

__device__ __forceinline__ __half2 lop3_e2m1_pair(uint32_t a_mag, uint32_t b_sign) {
  const uint32_t res = lop3_e2m1_u32(a_mag, b_sign);
  return *reinterpret_cast<const __half2*>(&res);
}

__device__ __forceinline__ float e2m1_nibble_to_f32(uint32_t nib) {
  const uint32_t n = nib & 0xFu;
  const uint32_t u = lop3_e2m1_u32(n << 9, n << 12);
  const __half h = *reinterpret_cast<const __half*>(&u);
  return __half2float(h) * 16384.0f;
}

__device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, __half2 sc) {
  const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), sc);
  return *reinterpret_cast<const uint32_t*>(&r);
}

// Permute 8 consecutive BF16s (uint4 v) into 4 half2s: (x0,x4),(x1,x5),(x2,x6),(x3,x7).
__device__ __forceinline__ uint4 bf16x8_to_perm4_h2_u4(uint4 v) {
  const __half2 h0 = __floats2half2_rn(bf16_lo_f32(v.x), bf16_lo_f32(v.z));
  const __half2 h1 = __floats2half2_rn(bf16_hi_f32(v.x), bf16_hi_f32(v.z));
  const __half2 h2 = __floats2half2_rn(bf16_lo_f32(v.y), bf16_lo_f32(v.w));
  const __half2 h3 = __floats2half2_rn(bf16_hi_f32(v.y), bf16_hi_f32(v.w));
  return make_uint4(
      *reinterpret_cast<const uint32_t*>(&h0),
      *reinterpret_cast<const uint32_t*>(&h1),
      *reinterpret_cast<const uint32_t*>(&h2),
      *reinterpret_cast<const uint32_t*>(&h3));
}

// Pure FP32 8-element NVFP4 dot helper: w4 has 8 nibbles (n0..n7), x8 has 8 BF16s (x0..x7).
// Returns sum_{i=0..7} (e2m1(n_i) * 2^-14) * float(x_i).
__device__ __forceinline__ float dot8_nvfp4_f32(uint32_t w4, uint4 x8) {
  const float2 a04 = __half22float2(lop3_e2m1_pair(w4 << 9, w4 << 12));
  const float2 a15 = __half22float2(lop3_e2m1_pair(w4 << 5, w4 << 8));
  const float2 a26 = __half22float2(lop3_e2m1_pair(w4 << 1, w4 << 4));
  const float2 a37 = __half22float2(lop3_e2m1_pair(w4 >> 3, w4));
  float s = a04.x * bf16_lo_f32(x8.x);
  s = fmaf(a15.x, bf16_hi_f32(x8.x), s);
  s = fmaf(a26.x, bf16_lo_f32(x8.y), s);
  s = fmaf(a37.x, bf16_hi_f32(x8.y), s);
  s = fmaf(a04.y, bf16_lo_f32(x8.z), s);
  s = fmaf(a15.y, bf16_hi_f32(x8.z), s);
  s = fmaf(a26.y, bf16_lo_f32(x8.w), s);
  s = fmaf(a37.y, bf16_hi_f32(x8.w), s);
  return s;
}

// Pure FP32 16-element NVFP4 group dot helper (scale = fp8 * 2^-8, total scale = 2^-22).
__device__ __forceinline__ float dot16_nvfp4_f32(
    uint32_t w_lo, uint32_t w_hi, uint4 x_lo, uint4 x_hi, float sc_m8) {
  return (dot8_nvfp4_f32(w_lo, x_lo) + dot8_nvfp4_f32(w_hi, x_hi)) * sc_m8;
}

template <bool Aligned32>
__device__ __forceinline__ uint4 ldg_nvfp4_u4_t(
    const uint8_t* row_ptr, int b32, int k16) {
  if constexpr (Aligned32) {
    return __ldg(reinterpret_cast<const uint4*>(row_ptr) + b32);
  } else {
    const int b16 = b32 * 2;
    const uint2* p2 = reinterpret_cast<const uint2*>(row_ptr);
    const uint2 lo = (b16 < k16) ? __ldg(&p2[b16]) : make_uint2(0u, 0u);
    const uint2 hi = (b16 + 1 < k16) ? __ldg(&p2[b16 + 1]) : make_uint2(0u, 0u);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
  }
}

template <bool Aligned32>
__device__ __forceinline__ uint32_t ldg_nvfp4_s2_t(
    const uint8_t* s_row, int b32, int k16) {
  if constexpr (Aligned32) {
    return static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s_row) + b32));
  } else {
    const int b16 = b32 * 2;
    const uint32_t s0 = (b16 < k16) ? static_cast<uint32_t>(__ldg(&s_row[b16])) : 0u;
    const uint32_t s1 = (b16 + 1 < k16) ? static_cast<uint32_t>(__ldg(&s_row[b16 + 1])) : 0u;
    return s0 | (s1 << 8);
  }
}

// ============================================================================
// SM80 Tensor-Core PTX Primitives & Swizzle Helpers
// ============================================================================

__device__ __forceinline__ uint32_t mg_smem_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ int mg_swz32_bf16_c8(int r, int c8) {
  return c8 ^ ((r >> 1) & 3);
}

__device__ __forceinline__ int mg_swz128_bf16_c8(int r, int c8) {
  return c8 ^ (r & 7);
}

__device__ __forceinline__ void mg_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr)
      : "memory");
}

__device__ __forceinline__ void mg_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr)
      : "memory");
}

__device__ __forceinline__ void mg_mma_m16n8k16_bf16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mg_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// 1-shuffle (lane ^ 4) 2x2 register remap from 100%-coalesced 128-byte load layout
// to mma.sync.m16n8k16 A-fragment layout.
__device__ __forceinline__ void swap_128b_to_mma(
    uint4 w_even, uint4 w_odd, int kc_hi, uint4& h0, uint4& h1) {
  const uint4 send = kc_hi ? w_even : w_odd;
  uint4 recv;
  recv.x = __shfl_xor_sync(0xffffffffu, send.x, 4);
  recv.y = __shfl_xor_sync(0xffffffffu, send.y, 4);
  recv.z = __shfl_xor_sync(0xffffffffu, send.z, 4);
  recv.w = __shfl_xor_sync(0xffffffffu, send.w, 4);
  h0 = kc_hi ? recv : w_even;
  h1 = kc_hi ? w_odd : recv;
}

__device__ __forceinline__ void swap_scale_to_mma(
    uint32_t s_even, uint32_t s_odd, int kc_hi, uint32_t& sh0, uint32_t& sh1) {
  const uint32_t send = kc_hi ? s_even : s_odd;
  const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 4);
  sh0 = kc_hi ? recv : s_even;
  sh1 = kc_hi ? s_odd : recv;
}

// Pure FP16 HMMA NVFP4 chunk128 (matches qwen38_gemm_fp8_nvfp4.cu).
__device__ __forceinline__ void nvfp4_mma_f16_chunk128_ldg(
    float (&acc)[4],
    uint4 w_lo,
    uint32_t s_lo,
    uint4 w_hi,
    uint32_t s_hi,
    const __nv_bfloat16* __restrict__ xm,
    int tm,
    int K,
    int k_chunk,
    int lane) {
  const int g = lane >> 2;
  const int t = lane & 3;
  const __half2 slo_pair = fp8_u16_to_h2_x128(s_lo);
  const __half2 shi_pair = fp8_u16_to_h2_x128(s_hi);

  const uint32_t lo_w[4] = {w_lo.x, w_lo.y, w_lo.z, w_lo.w};
  const uint32_t hi_w[4] = {w_hi.x, w_hi.y, w_hi.z, w_hi.w};
  const int gk0 = k_chunk + (t << 5);
  const __nv_bfloat16* x_row = xm + static_cast<size_t>(g) * K;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int gk = gk0 + (q << 3);
    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
    if (g < tm && gk + 8 <= K) {
      xv = bf16x8_to_perm4_h2_u4(__ldg(reinterpret_cast<const uint4*>(x_row + gk)));
    }
    const __half2 sc_lo = (q < 2) ? __low2half2(slo_pair) : __high2half2(slo_pair);
    const __half2 sc_hi = (q < 2) ? __low2half2(shi_pair) : __high2half2(shi_pair);
    const uint32_t ul = lo_w[q];
    const uint32_t uh = hi_w[q];

    const uint32_t a0 = hmul2_u32(lop3_e2m1_u32(ul << 9, ul << 12), sc_lo);
    const uint32_t a1 = hmul2_u32(lop3_e2m1_u32(uh << 9, uh << 12), sc_hi);
    const uint32_t a2 = hmul2_u32(lop3_e2m1_u32(ul << 5, ul << 8),  sc_lo);
    const uint32_t a3 = hmul2_u32(lop3_e2m1_u32(uh << 5, uh << 8),  sc_hi);
    mg_mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3],
                        a0, a1, a2, a3, xv.x, xv.y,
                        acc[0], acc[1], acc[2], acc[3]);

    const uint32_t b0 = hmul2_u32(lop3_e2m1_u32(ul << 1, ul << 4),  sc_lo);
    const uint32_t b1 = hmul2_u32(lop3_e2m1_u32(uh << 1, uh << 4),  sc_hi);
    const uint32_t b2 = hmul2_u32(lop3_e2m1_u32(ul >> 3, ul),       sc_lo);
    const uint32_t b3 = hmul2_u32(lop3_e2m1_u32(uh >> 3, uh),       sc_hi);
    mg_mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3],
                        b0, b1, b2, b3, xv.z, xv.w,
                        acc[0], acc[1], acc[2], acc[3]);
  }
}

template <bool Aligned32>
__device__ __forceinline__ void nvfp4_load128_and_mma_f16_ldg(
    float (&acc)[4],
    const uint8_t* __restrict__ w_mat,
    const uint8_t* __restrict__ s_mat,
    int r_lo_base,
    int r_hi_base,
    int N,
    int K,
    size_t w_row_bytes,
    int k16,
    int k32_ceil,
    int n_chunks128,
    int c2,
    const __nv_bfloat16* __restrict__ xm,
    int tm,
    int lane) {
  const int rg = lane >> 3;
  const int kc = lane & 7;
  const int kc_hi = kc >> 2;
  const int b_abs = c2 * 8 + kc;
  const bool v_col = (b_abs < k32_ceil);

  const int rle = r_lo_base + rg * 2;
  const int rlo = rle + 1;
  const int rhe = r_hi_base + rg * 2;
  const int rho = rhe + 1;

  uint4 wle = make_uint4(0u, 0u, 0u, 0u), wlo = make_uint4(0u, 0u, 0u, 0u);
  uint4 whe = make_uint4(0u, 0u, 0u, 0u), who = make_uint4(0u, 0u, 0u, 0u);
  uint32_t sle = 0u, slo = 0u, she = 0u, sho = 0u;

  if (v_col) {
    if (rle < N) {
      wle = ldg_nvfp4_u4_t<Aligned32>(w_mat + static_cast<size_t>(rle) * w_row_bytes, b_abs, k16);
      sle = ldg_nvfp4_s2_t<Aligned32>(s_mat + static_cast<size_t>(rle) * k16, b_abs, k16);
    }
    if (rlo < N) {
      wlo = ldg_nvfp4_u4_t<Aligned32>(w_mat + static_cast<size_t>(rlo) * w_row_bytes, b_abs, k16);
      slo = ldg_nvfp4_s2_t<Aligned32>(s_mat + static_cast<size_t>(rlo) * k16, b_abs, k16);
    }
    if (rhe < N) {
      whe = ldg_nvfp4_u4_t<Aligned32>(w_mat + static_cast<size_t>(rhe) * w_row_bytes, b_abs, k16);
      she = ldg_nvfp4_s2_t<Aligned32>(s_mat + static_cast<size_t>(rhe) * k16, b_abs, k16);
    }
    if (rho < N) {
      who = ldg_nvfp4_u4_t<Aligned32>(w_mat + static_cast<size_t>(rho) * w_row_bytes, b_abs, k16);
      sho = ldg_nvfp4_s2_t<Aligned32>(s_mat + static_cast<size_t>(rho) * k16, b_abs, k16);
    }
  }

  uint4 wl0, wl1, wh0, wh1;
  uint32_t sl0, sl1, sh0, sh1;
  swap_128b_to_mma(wle, wlo, kc_hi, wl0, wl1);
  swap_128b_to_mma(whe, who, kc_hi, wh0, wh1);
  swap_scale_to_mma(sle, slo, kc_hi, sl0, sl1);
  swap_scale_to_mma(she, sho, kc_hi, sh0, sh1);

  nvfp4_mma_f16_chunk128_ldg(acc, wl0, sl0, wh0, sh0, xm, tm, K, c2 * 256, lane);
  if (c2 * 2 + 1 < n_chunks128) {
    nvfp4_mma_f16_chunk128_ldg(acc, wl1, sl1, wh1, sh1, xm, tm, K, c2 * 256 + 128, lane);
  }
}

template <bool Aligned32>
__device__ __forceinline__ void mg_nvfp4_gemv_bf16_impl(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    float global_scale,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ sh_red,
    int M,
    int N,
    int K) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int k16 = K >> 4;
  const int k32_ceil = (k16 + 1) >> 1;
  const size_t w_row_bytes = static_cast<size_t>(K >> 1);

  if (M == 1) {
    // M=1: Pure FP32 dot product, 0 B SMEM used, 0 barriers, full L1 cache for X.
    // 2 rows/warp (+ 1-row tail) with contiguous persistent warp partitioning.
    const float sc_out = global_scale * 4194304.0f;  // 2^14 (e2m1) * 2^8 (fp8)
    const int total_warps = static_cast<int>(gridDim.x) * 4;
    const int global_warp = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int r_begin = static_cast<int>((static_cast<int64_t>(global_warp) * N) / total_warps);
    const int r_end = static_cast<int>((static_cast<int64_t>(global_warp + 1) * N) / total_warps);
    const uint4* xv = reinterpret_cast<const uint4*>(x);

    int r0 = r_begin;
    for (; r0 + 1 < r_end; r0 += 2) {
      const uint8_t* wv0 = w_packed + static_cast<size_t>(r0) * w_row_bytes;
      const uint8_t* wv1 = wv0 + w_row_bytes;
      const uint8_t* sv0 = w_scale + static_cast<size_t>(r0) * k16;
      const uint8_t* sv1 = sv0 + k16;

      float f0 = 0.0f, f1 = 0.0f;
      for (int b = lane; b < k32_ceil; b += 32) {
        const uint4 w0 = ldg_nvfp4_u4_t<Aligned32>(wv0, b, k16);
        const uint4 w1 = ldg_nvfp4_u4_t<Aligned32>(wv1, b, k16);
        const float2 fs0 = fp8_u16_to_f2_m8(ldg_nvfp4_s2_t<Aligned32>(sv0, b, k16));
        const float2 fs1 = fp8_u16_to_f2_m8(ldg_nvfp4_s2_t<Aligned32>(sv1, b, k16));

        const uint4 x0 = __ldg(&xv[b * 4 + 0]);
        const uint4 x1 = __ldg(&xv[b * 4 + 1]);
        f0 += dot16_nvfp4_f32(w0.x, w0.y, x0, x1, fs0.x);
        f1 += dot16_nvfp4_f32(w1.x, w1.y, x0, x1, fs1.x);

        if (Aligned32 || (b * 2 + 1 < k16)) {
          const uint4 x2 = __ldg(&xv[b * 4 + 2]);
          const uint4 x3 = __ldg(&xv[b * 4 + 3]);
          f0 += dot16_nvfp4_f32(w0.z, w0.w, x2, x3, fs0.y);
          f1 += dot16_nvfp4_f32(w1.z, w1.w, x2, x3, fs1.y);
        }
      }
      f0 = warp_reduce_sum(f0);
      f1 = warp_reduce_sum(f1);
      if (lane == 0) {
        out[static_cast<size_t>(r0)] = f32_to_bf16(f0 * sc_out);
        out[static_cast<size_t>(r0 + 1)] = f32_to_bf16(f1 * sc_out);
      }
    }
    if (r0 < r_end) {
      const uint8_t* wv0 = w_packed + static_cast<size_t>(r0) * w_row_bytes;
      const uint8_t* sv0 = w_scale + static_cast<size_t>(r0) * k16;
      float f0 = 0.0f;
      for (int b = lane; b < k32_ceil; b += 32) {
        const uint4 w0 = ldg_nvfp4_u4_t<Aligned32>(wv0, b, k16);
        const float2 fs0 = fp8_u16_to_f2_m8(ldg_nvfp4_s2_t<Aligned32>(sv0, b, k16));
        const uint4 x0 = __ldg(&xv[b * 4 + 0]);
        const uint4 x1 = __ldg(&xv[b * 4 + 1]);
        f0 += dot16_nvfp4_f32(w0.x, w0.y, x0, x1, fs0.x);
        if (Aligned32 || (b * 2 + 1 < k16)) {
          const uint4 x2 = __ldg(&xv[b * 4 + 2]);
          const uint4 x3 = __ldg(&xv[b * 4 + 3]);
          f0 += dot16_nvfp4_f32(w0.z, w0.w, x2, x3, fs0.y);
        }
      }
      f0 = warp_reduce_sum(f0);
      if (lane == 0) {
        out[static_cast<size_t>(r0)] = f32_to_bf16(f0 * sc_out);
      }
    }
    return;
  }

  // M >= 2 (supports M=2..16+ in chunks of 8): Pure FP16 HMMA, N_TILE=16, 4 K-warps.
  const float sc_out = global_scale * 128.0f;
  const int n_chunks128 = (k32_ceil + 3) >> 2;
  const int n_c256 = (k32_ceil + 7) >> 3;
  const int stride_cta = static_cast<int>(gridDim.x) * 16;

  for (int m_base = 0; m_base < M; m_base += 8) {
    const int tm = (M - m_base < 8) ? (M - m_base) : 8;
    const __nv_bfloat16* xm = x + static_cast<size_t>(m_base) * K;
    __nv_bfloat16* om = out + static_cast<size_t>(m_base) * N;

    for (int r_cta = static_cast<int>(blockIdx.x) * 16; r_cta < N; r_cta += stride_cta) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int c2 = warp_id; c2 < n_c256; c2 += 4) {
        nvfp4_load128_and_mma_f16_ldg<Aligned32>(
            acc, w_packed, w_scale, r_cta, r_cta + 8,
            N, K, w_row_bytes, k16, k32_ceil, n_chunks128, c2, xm, tm, lane);
      }

      const int g = lane >> 2;
      const int t = lane & 3;
      sh_red[(warp_id * 8 + 2 * t) * 20 + g] = acc[0];
      sh_red[(warp_id * 8 + 2 * t + 1) * 20 + g] = acc[1];
      sh_red[(warp_id * 8 + 2 * t) * 20 + g + 8] = acc[2];
      sh_red[(warp_id * 8 + 2 * t + 1) * 20 + g + 8] = acc[3];
      __syncthreads();

      const int m_loc = tid >> 4;
      const int n_loc = tid & 15;
      const int gn = r_cta + n_loc;
      if (m_loc < tm && gn < N) {
        const float sum =
            (sh_red[(0 * 8 + m_loc) * 20 + n_loc] + sh_red[(1 * 8 + m_loc) * 20 + n_loc]) +
            (sh_red[(2 * 8 + m_loc) * 20 + n_loc] + sh_red[(3 * 8 + m_loc) * 20 + n_loc]);
        om[static_cast<size_t>(m_loc) * N + gn] = f32_to_bf16(sum * sc_out);
      }
      if (r_cta + stride_cta < N || m_base + 8 < M) {
        __syncthreads();
      }
    }
  }
}

// Register-resident warp top-16 insertion helper (lanes 0..15 hold sorted descending top-16).
__device__ __forceinline__ void warp_top16_insert_batch(
    float& rv, int32_t& ri, float v, int32_t idx, bool valid, int lane) {
  float tv = __shfl_sync(0xffffffffu, rv, 15);
  int32_t ti = __shfl_sync(0xffffffffu, ri, 15);
  const bool cand = valid && (v > tv || (v == tv && idx < ti));
  uint32_t mask = __ballot_sync(0xffffffffu, cand);
  while (mask != 0u) {
    const int src_lane = __ffs(mask) - 1;
    mask &= (mask - 1u);
    const float cv = __shfl_sync(0xffffffffu, v, src_lane);
    const int32_t ci = __shfl_sync(0xffffffffu, idx, src_lane);
    tv = __shfl_sync(0xffffffffu, rv, 15);
    ti = __shfl_sync(0xffffffffu, ri, 15);
    if (cv > tv || (cv == tv && ci < ti)) {
      const bool beats = (lane < 16) && (cv > rv || (cv == rv && ci < ri));
      const int pos = __ffs(__ballot_sync(0xffffffffu, beats)) - 1;
      const float prev_v = __shfl_up_sync(0xffffffffu, rv, 1);
      const int32_t prev_i = __shfl_up_sync(0xffffffffu, ri, 1);
      if (lane == pos) {
        rv = cv;
        ri = ci;
      } else if (lane > pos && lane < 16) {
        rv = prev_v;
        ri = prev_i;
      }
    }
  }
}

// ============================================================================
// Shared Memory Layouts for Attention Kernels
// ============================================================================

struct alignas(16) MgGqaDecodeSmem {
  uint2 sh_k[32][32];  // 8,192 B (32 KV rows x 128 BF16)
  uint2 sh_v[32][32];  // 8,192 B (32 KV rows x 128 BF16)
};  // 16,384 B <= 48 KiB

static_assert(sizeof(MgGqaDecodeSmem) <= 48 * 1024, "MgGqaDecodeSmem must fit in 48 KiB");

struct alignas(16) MgGqaPrefillSmem {
  __nv_bfloat16 sh_kv[32 * 128];   //  8,192 B (Q stage -> K -> V -> gate/out)
  float sh_s[2][3][16 * 32];       // 12,288 B (D-split partials from wd=1,2,3)
  __nv_bfloat16 sh_p[32 * 32];     //  2,048 B (XOR-swizzled BF16 softmax weights P)
  float sh_alpha[32];              //    128 B (exp2(m_old - m_new) per Q row)
  float sh_inv_l[32];              //    128 B (final 1 / l_i per Q row)
};  // 22,784 B <= 48 KiB

static_assert(sizeof(MgGqaPrefillSmem) <= 48 * 1024, "MgGqaPrefillSmem must fit in 48 KiB");

// Shared RMSNorm implementation (supports weightless when w == nullptr, and safe in-place).
__device__ __forceinline__ void mg_rmsnorm_impl(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int M,
    int H,
    float eps,
    float w_offset) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M || H <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int n_warps = bdim >> 5;

  const __nv_bfloat16* x_row = x + static_cast<size_t>(m) * H;
  __nv_bfloat16* o_row = out + static_cast<size_t>(m) * H;

  __shared__ float s_warp[16];

  const bool has_w = (w != nullptr);
  const bool use_vec8 =
      ((H & 7) == 0) && is_aligned_16(x_row) && is_aligned_16(o_row) && (!has_w || is_aligned_16(w));

  if (use_vec8) {
    const int n_vec = H >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x_row);
    uint4* ov = reinterpret_cast<uint4*>(o_row);

    float ss = 0.0f;
    for (int i = tid; i < n_vec; i += bdim) {
      ss += vec8_sum_sq(xv[i]);
    }
    const float total_ss = block_reduce_sum(ss, s_warp, warp_id, lane, n_warps);
    const float inv_rms = rsqrtf(total_ss / static_cast<float>(H) + eps);

    if (has_w) {
      const uint4* wv = reinterpret_cast<const uint4*>(w);
      for (int i = tid; i < n_vec; i += bdim) {
        const uint4 x8 = xv[i];
        const uint4 w8 = __ldg(&wv[i]);
        ov[i] = make_uint4(
            norm_pair_bf16(x8.x, w8.x, inv_rms, w_offset),
            norm_pair_bf16(x8.y, w8.y, inv_rms, w_offset),
            norm_pair_bf16(x8.z, w8.z, inv_rms, w_offset),
            norm_pair_bf16(x8.w, w8.w, inv_rms, w_offset));
      }
    } else {
      for (int i = tid; i < n_vec; i += bdim) {
        const uint4 x8 = xv[i];
        ov[i] = make_uint4(
            norm_pair_bf16_weightless(x8.x, inv_rms),
            norm_pair_bf16_weightless(x8.y, inv_rms),
            norm_pair_bf16_weightless(x8.z, inv_rms),
            norm_pair_bf16_weightless(x8.w, inv_rms));
      }
    }
  } else {
    float ss = 0.0f;
    for (int h = tid; h < H; h += bdim) {
      const float v = bf16_to_f32(x_row[h]);
      ss = fmaf(v, v, ss);
    }
    const float total_ss = block_reduce_sum(ss, s_warp, warp_id, lane, n_warps);
    const float inv_rms = rsqrtf(total_ss / static_cast<float>(H) + eps);

    for (int h = tid; h < H; h += bdim) {
      const float v = bf16_to_f32(x_row[h]);
      const float wt = has_w ? (w_offset + bf16_to_f32(w[h])) : 1.0f;
      o_row[h] = f32_to_bf16((v * inv_rms) * wt);
    }
  }
}

}  // namespace

// ============================================================================
// 1. mg_nvfp4_embed_lookup
//    Grid: (M, 1, 1), Block: (256, 1, 1) [supports blockDim 32..512]
// ============================================================================
extern "C" __global__ __launch_bounds__(512)
void mg_nvfp4_embed_lookup(
    const int32_t* __restrict__ ids,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    float global_scale,
    __nv_bfloat16* __restrict__ out,
    int M,
    int H,
    int apply_rms_norm,
    float eps) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M || H <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int n_warps = bdim >> 5;

  const int32_t tok_id = ids[m];
  __nv_bfloat16* out_row = out + static_cast<size_t>(m) * H;
  if (tok_id < 0) {
    for (int h = tid; h < H; h += bdim) {
      out_row[h] = f32_to_bf16(0.0f);
    }
    return;
  }

  const size_t w_row_bytes = static_cast<size_t>(H >> 1);
  const size_t k16 = static_cast<size_t>(H >> 4);
  const uint8_t* w_row = w_packed + static_cast<size_t>(tok_id) * w_row_bytes;
  const uint8_t* s_row = w_scale + static_cast<size_t>(tok_id) * k16;

  __shared__ float s_warp[16];

  const bool use_vec16 = ((H & 15) == 0) && is_aligned_8(w_row) && is_aligned_16(out_row);
  float gs_eff = global_scale * 16384.0f;

  if (apply_rms_norm != 0) {
    float ss = 0.0f;
    if (use_vec16) {
      const uint2* w2 = reinterpret_cast<const uint2*>(w_row);
      for (size_t blk = static_cast<size_t>(tid); blk < k16; blk += static_cast<size_t>(bdim)) {
        const uint2 w8 = __ldg(&w2[blk]);
        const float sc = fp8_e4m3_to_f32(__ldg(&s_row[blk])) * gs_eff;

        const float2 a04 = __half22float2(lop3_e2m1_pair(w8.x << 9, w8.x << 12));
        const float2 a15 = __half22float2(lop3_e2m1_pair(w8.x << 5, w8.x << 8));
        const float2 a26 = __half22float2(lop3_e2m1_pair(w8.x << 1, w8.x << 4));
        const float2 a37 = __half22float2(lop3_e2m1_pair(w8.x >> 3, w8.x));

        const float2 b04 = __half22float2(lop3_e2m1_pair(w8.y << 9, w8.y << 12));
        const float2 b15 = __half22float2(lop3_e2m1_pair(w8.y << 5, w8.y << 8));
        const float2 b26 = __half22float2(lop3_e2m1_pair(w8.y << 1, w8.y << 4));
        const float2 b37 = __half22float2(lop3_e2m1_pair(w8.y >> 3, w8.y));

        float sq = a04.x * a04.x;
        sq = fmaf(a04.y, a04.y, sq);
        sq = fmaf(a15.x, a15.x, sq);
        sq = fmaf(a15.y, a15.y, sq);
        sq = fmaf(a26.x, a26.x, sq);
        sq = fmaf(a26.y, a26.y, sq);
        sq = fmaf(a37.x, a37.x, sq);
        sq = fmaf(a37.y, a37.y, sq);
        sq = fmaf(b04.x, b04.x, sq);
        sq = fmaf(b04.y, b04.y, sq);
        sq = fmaf(b15.x, b15.x, sq);
        sq = fmaf(b15.y, b15.y, sq);
        sq = fmaf(b26.x, b26.x, sq);
        sq = fmaf(b26.y, b26.y, sq);
        sq = fmaf(b37.x, b37.x, sq);
        sq = fmaf(b37.y, b37.y, sq);
        ss = fmaf(sq, sc * sc, ss);
      }
    } else {
      for (int h = tid; h < H; h += bdim) {
        const uint8_t b = __ldg(&w_row[h >> 1]);
        const uint32_t nib = (h & 1) ? (b >> 4) : (b & 0xFu);
        const float sc = fp8_e4m3_to_f32(__ldg(&s_row[h >> 4])) * global_scale;
        const float v = e2m1_nibble_to_f32(nib) * sc;
        ss = fmaf(v, v, ss);
      }
    }
    const float total_ss = block_reduce_sum(ss, s_warp, warp_id, lane, n_warps);
    const float inv_rms = rsqrtf(total_ss / static_cast<float>(H) + eps);
    gs_eff *= inv_rms;
    global_scale *= inv_rms;
  }

  if (use_vec16) {
    const uint2* w2 = reinterpret_cast<const uint2*>(w_row);
    uint4* out4 = reinterpret_cast<uint4*>(out_row);
    for (size_t blk = static_cast<size_t>(tid); blk < k16; blk += static_cast<size_t>(bdim)) {
      const uint2 w8 = __ldg(&w2[blk]);
      const float sc = fp8_e4m3_to_f32(__ldg(&s_row[blk])) * gs_eff;

      const float2 a04 = __half22float2(lop3_e2m1_pair(w8.x << 9, w8.x << 12));
      const float2 a15 = __half22float2(lop3_e2m1_pair(w8.x << 5, w8.x << 8));
      const float2 a26 = __half22float2(lop3_e2m1_pair(w8.x << 1, w8.x << 4));
      const float2 a37 = __half22float2(lop3_e2m1_pair(w8.x >> 3, w8.x));

      const float2 b04 = __half22float2(lop3_e2m1_pair(w8.y << 9, w8.y << 12));
      const float2 b15 = __half22float2(lop3_e2m1_pair(w8.y << 5, w8.y << 8));
      const float2 b26 = __half22float2(lop3_e2m1_pair(w8.y << 1, w8.y << 4));
      const float2 b37 = __half22float2(lop3_e2m1_pair(w8.y >> 3, w8.y));

      uint4 o0, o1;
      o0.x = pack_bf16x2_rn(a04.x * sc, a15.x * sc);
      o0.y = pack_bf16x2_rn(a26.x * sc, a37.x * sc);
      o0.z = pack_bf16x2_rn(a04.y * sc, a15.y * sc);
      o0.w = pack_bf16x2_rn(a26.y * sc, a37.y * sc);

      o1.x = pack_bf16x2_rn(b04.x * sc, b15.x * sc);
      o1.y = pack_bf16x2_rn(b26.x * sc, b37.x * sc);
      o1.z = pack_bf16x2_rn(b04.y * sc, b15.y * sc);
      o1.w = pack_bf16x2_rn(b26.y * sc, b37.y * sc);

      out4[blk * 2 + 0] = o0;
      out4[blk * 2 + 1] = o1;
    }
  } else {
    for (int h = tid; h < H; h += bdim) {
      const uint8_t b = __ldg(&w_row[h >> 1]);
      const uint32_t nib = (h & 1) ? (b >> 4) : (b & 0xFu);
      const float sc = fp8_e4m3_to_f32(__ldg(&s_row[h >> 4])) * global_scale;
      out_row[h] = f32_to_bf16(e2m1_nibble_to_f32(nib) * sc);
    }
  }
}

// ============================================================================
// 2. mg_gemma_rmsnorm
//    Grid: (M, 1, 1), Block: (256, 1, 1) [supports blockDim 32..512]
// ============================================================================
extern "C" __global__ __launch_bounds__(512)
void mg_gemma_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int M,
    int H,
    float eps) {
  mg_rmsnorm_impl(x, w, out, M, H, eps, 1.0f);
}

// ============================================================================
// 3. mg_plain_rmsnorm
//    Grid: (M, 1, 1), Block: (256, 1, 1) [supports blockDim 32..512]
// ============================================================================
extern "C" __global__ __launch_bounds__(512)
void mg_plain_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int M,
    int H,
    float eps) {
  mg_rmsnorm_impl(x, w, out, M, H, eps, 0.0f);
}

// ============================================================================
// 4. mg_post_norm_residual_add
//    Grid: (M, 1, 1), Block: (256, 1, 1) [supports blockDim 32..512]
//    residual = bf16(residual + bf16(gemma_rmsnorm(sublayer, w_post, eps_post)))
// ============================================================================
extern "C" __global__ __launch_bounds__(512)
void mg_post_norm_residual_add(
    const __nv_bfloat16* __restrict__ sublayer,
    const __nv_bfloat16* __restrict__ w_post,
    __nv_bfloat16* __restrict__ residual,
    int M,
    int H,
    float eps_post) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M || H <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int n_warps = bdim >> 5;

  const __nv_bfloat16* sub_row = sublayer + static_cast<size_t>(m) * H;
  __nv_bfloat16* res_row = residual + static_cast<size_t>(m) * H;

  __shared__ float s_warp[16];

  const bool has_w = (w_post != nullptr);
  const bool use_vec8 =
      ((H & 7) == 0) && is_aligned_16(sub_row) && is_aligned_16(res_row) &&
      (!has_w || is_aligned_16(w_post));

  if (use_vec8) {
    const int n_vec = H >> 3;
    const uint4* sv = reinterpret_cast<const uint4*>(sub_row);
    uint4* rv = reinterpret_cast<uint4*>(res_row);

    float ss = 0.0f;
    for (int i = tid; i < n_vec; i += bdim) {
      ss += vec8_sum_sq(sv[i]);
    }
    const float total_ss = block_reduce_sum(ss, s_warp, warp_id, lane, n_warps);
    const float inv_rms = rsqrtf(total_ss / static_cast<float>(H) + eps_post);

    if (has_w) {
      const uint4* wv = reinterpret_cast<const uint4*>(w_post);
      for (int i = tid; i < n_vec; i += bdim) {
        const uint4 s8 = sv[i];
        const uint4 w8 = __ldg(&wv[i]);
        const uint4 r8 = rv[i];
        rv[i] = make_uint4(
            add_pair_bf16(r8.x, norm_pair_bf16(s8.x, w8.x, inv_rms, 1.0f)),
            add_pair_bf16(r8.y, norm_pair_bf16(s8.y, w8.y, inv_rms, 1.0f)),
            add_pair_bf16(r8.z, norm_pair_bf16(s8.z, w8.z, inv_rms, 1.0f)),
            add_pair_bf16(r8.w, norm_pair_bf16(s8.w, w8.w, inv_rms, 1.0f)));
      }
    } else {
      for (int i = tid; i < n_vec; i += bdim) {
        const uint4 s8 = sv[i];
        const uint4 r8 = rv[i];
        rv[i] = make_uint4(
            add_pair_bf16(r8.x, norm_pair_bf16_weightless(s8.x, inv_rms)),
            add_pair_bf16(r8.y, norm_pair_bf16_weightless(s8.y, inv_rms)),
            add_pair_bf16(r8.z, norm_pair_bf16_weightless(s8.z, inv_rms)),
            add_pair_bf16(r8.w, norm_pair_bf16_weightless(s8.w, inv_rms)));
      }
    }
  } else {
    float ss = 0.0f;
    for (int h = tid; h < H; h += bdim) {
      const float v = bf16_to_f32(sub_row[h]);
      ss = fmaf(v, v, ss);
    }
    const float total_ss = block_reduce_sum(ss, s_warp, warp_id, lane, n_warps);
    const float inv_rms = rsqrtf(total_ss / static_cast<float>(H) + eps_post);

    for (int h = tid; h < H; h += bdim) {
      const float v = bf16_to_f32(sub_row[h]);
      const float wt = has_w ? (1.0f + bf16_to_f32(w_post[h])) : 1.0f;
      const __nv_bfloat16 normed = f32_to_bf16((v * inv_rms) * wt);
      res_row[h] = f32_to_bf16(bf16_to_f32(res_row[h]) + bf16_to_f32(normed));
    }
  }
}

// ============================================================================
// 5. mg_post_norm_res_pre_norm
//    Grid: (M, 1, 1), Block: (256, 1, 1) [supports blockDim 32..512]
//    residual = bf16(residual + bf16(gemma_rmsnorm(sublayer, w_post, eps_post)))
//    out_norm = rmsnorm(residual, w_pre, eps_pre, pre_is_gemma)
// ============================================================================
extern "C" __global__ __launch_bounds__(512)
void mg_post_norm_res_pre_norm(
    const __nv_bfloat16* __restrict__ sublayer,
    const __nv_bfloat16* __restrict__ w_post,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ w_pre,
    __nv_bfloat16* __restrict__ out_norm,
    int M,
    int H,
    float eps_post,
    float eps_pre,
    int pre_is_gemma) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M || H <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int n_warps = bdim >> 5;
  const float pre_offset = (pre_is_gemma != 0) ? 1.0f : 0.0f;

  const __nv_bfloat16* sub_row = sublayer + static_cast<size_t>(m) * H;
  __nv_bfloat16* res_row = residual + static_cast<size_t>(m) * H;
  __nv_bfloat16* out_row = out_norm + static_cast<size_t>(m) * H;

  __shared__ float s_warp1[16];
  __shared__ float s_warp2[16];

  const bool has_wp = (w_post != nullptr);
  const bool has_wpre = (w_pre != nullptr);
  const bool use_vec8 =
      ((H & 7) == 0) && is_aligned_16(sub_row) && is_aligned_16(res_row) &&
      is_aligned_16(out_row) && (!has_wp || is_aligned_16(w_post)) &&
      (!has_wpre || is_aligned_16(w_pre));

  if (use_vec8) {
    const int n_vec = H >> 3;
    const uint4* sv = reinterpret_cast<const uint4*>(sub_row);
    uint4* rv = reinterpret_cast<uint4*>(res_row);
    uint4* ov = reinterpret_cast<uint4*>(out_row);

    // Register-resident fast path when each thread owns <= 2 uint4s (e.g. H=6656, bdim=512 -> n_vec=832 <= 1024):
    // eliminates the 2nd read of sub_row AND the 2nd read of res_row!
    if (n_vec <= bdim * 2) {
      const int i0 = tid;
      const int i1 = tid + bdim;
      const bool v0 = (i0 < n_vec);
      const bool v1 = (i1 < n_vec);
      const uint4 s0 = v0 ? sv[i0] : make_uint4(0u, 0u, 0u, 0u);
      const uint4 s1 = v1 ? sv[i1] : make_uint4(0u, 0u, 0u, 0u);

      float ss_post = (v0 ? vec8_sum_sq(s0) : 0.0f) + (v1 ? vec8_sum_sq(s1) : 0.0f);
      const float total_ss_post = block_reduce_sum(ss_post, s_warp1, warp_id, lane, n_warps);
      const float inv_rms_post = rsqrtf(total_ss_post / static_cast<float>(H) + eps_post);

      uint4 nr0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 nr1 = make_uint4(0u, 0u, 0u, 0u);
      float ss_pre = 0.0f;
      if (has_wp) {
        const uint4* wpv = reinterpret_cast<const uint4*>(w_post);
        if (v0) {
          const uint4 w8 = __ldg(&wpv[i0]);
          const uint4 r8 = rv[i0];
          nr0 = make_uint4(
              add_pair_bf16(r8.x, norm_pair_bf16(s0.x, w8.x, inv_rms_post, 1.0f)),
              add_pair_bf16(r8.y, norm_pair_bf16(s0.y, w8.y, inv_rms_post, 1.0f)),
              add_pair_bf16(r8.z, norm_pair_bf16(s0.z, w8.z, inv_rms_post, 1.0f)),
              add_pair_bf16(r8.w, norm_pair_bf16(s0.w, w8.w, inv_rms_post, 1.0f)));
          rv[i0] = nr0;
          ss_pre += vec8_sum_sq(nr0);
        }
        if (v1) {
          const uint4 w8 = __ldg(&wpv[i1]);
          const uint4 r8 = rv[i1];
          nr1 = make_uint4(
              add_pair_bf16(r8.x, norm_pair_bf16(s1.x, w8.x, inv_rms_post, 1.0f)),
              add_pair_bf16(r8.y, norm_pair_bf16(s1.y, w8.y, inv_rms_post, 1.0f)),
              add_pair_bf16(r8.z, norm_pair_bf16(s1.z, w8.z, inv_rms_post, 1.0f)),
              add_pair_bf16(r8.w, norm_pair_bf16(s1.w, w8.w, inv_rms_post, 1.0f)));
          rv[i1] = nr1;
          ss_pre += vec8_sum_sq(nr1);
        }
      } else {
        if (v0) {
          const uint4 r8 = rv[i0];
          nr0 = make_uint4(
              add_pair_bf16(r8.x, norm_pair_bf16_weightless(s0.x, inv_rms_post)),
              add_pair_bf16(r8.y, norm_pair_bf16_weightless(s0.y, inv_rms_post)),
              add_pair_bf16(r8.z, norm_pair_bf16_weightless(s0.z, inv_rms_post)),
              add_pair_bf16(r8.w, norm_pair_bf16_weightless(s0.w, inv_rms_post)));
          rv[i0] = nr0;
          ss_pre += vec8_sum_sq(nr0);
        }
        if (v1) {
          const uint4 r8 = rv[i1];
          nr1 = make_uint4(
              add_pair_bf16(r8.x, norm_pair_bf16_weightless(s1.x, inv_rms_post)),
              add_pair_bf16(r8.y, norm_pair_bf16_weightless(s1.y, inv_rms_post)),
              add_pair_bf16(r8.z, norm_pair_bf16_weightless(s1.z, inv_rms_post)),
              add_pair_bf16(r8.w, norm_pair_bf16_weightless(s1.w, inv_rms_post)));
          rv[i1] = nr1;
          ss_pre += vec8_sum_sq(nr1);
        }
      }

      const float total_ss_pre = block_reduce_sum(ss_pre, s_warp2, warp_id, lane, n_warps);
      const float inv_rms_pre = rsqrtf(total_ss_pre / static_cast<float>(H) + eps_pre);

      if (has_wpre) {
        const uint4* wprev = reinterpret_cast<const uint4*>(w_pre);
        if (v0) {
          const uint4 w8 = __ldg(&wprev[i0]);
          ov[i0] = make_uint4(
              norm_pair_bf16(nr0.x, w8.x, inv_rms_pre, pre_offset),
              norm_pair_bf16(nr0.y, w8.y, inv_rms_pre, pre_offset),
              norm_pair_bf16(nr0.z, w8.z, inv_rms_pre, pre_offset),
              norm_pair_bf16(nr0.w, w8.w, inv_rms_pre, pre_offset));
        }
        if (v1) {
          const uint4 w8 = __ldg(&wprev[i1]);
          ov[i1] = make_uint4(
              norm_pair_bf16(nr1.x, w8.x, inv_rms_pre, pre_offset),
              norm_pair_bf16(nr1.y, w8.y, inv_rms_pre, pre_offset),
              norm_pair_bf16(nr1.z, w8.z, inv_rms_pre, pre_offset),
              norm_pair_bf16(nr1.w, w8.w, inv_rms_pre, pre_offset));
        }
      } else {
        if (v0) {
          ov[i0] = make_uint4(
              norm_pair_bf16_weightless(nr0.x, inv_rms_pre),
              norm_pair_bf16_weightless(nr0.y, inv_rms_pre),
              norm_pair_bf16_weightless(nr0.z, inv_rms_pre),
              norm_pair_bf16_weightless(nr0.w, inv_rms_pre));
        }
        if (v1) {
          ov[i1] = make_uint4(
              norm_pair_bf16_weightless(nr1.x, inv_rms_pre),
              norm_pair_bf16_weightless(nr1.y, inv_rms_pre),
              norm_pair_bf16_weightless(nr1.z, inv_rms_pre),
              norm_pair_bf16_weightless(nr1.w, inv_rms_pre));
        }
      }
      return;
    }

    float ss_post = 0.0f;
    for (int i = tid; i < n_vec; i += bdim) {
      ss_post += vec8_sum_sq(sv[i]);
    }
    const float total_ss_post = block_reduce_sum(ss_post, s_warp1, warp_id, lane, n_warps);
    const float inv_rms_post = rsqrtf(total_ss_post / static_cast<float>(H) + eps_post);

    float ss_pre = 0.0f;
    if (has_wp) {
      const uint4* wpv = reinterpret_cast<const uint4*>(w_post);
      for (int i = tid; i < n_vec; i += bdim) {
        const uint4 s8 = sv[i];
        const uint4 w8 = __ldg(&wpv[i]);
        const uint4 r8 = rv[i];
        const uint4 nr = make_uint4(
            add_pair_bf16(r8.x, norm_pair_bf16(s8.x, w8.x, inv_rms_post, 1.0f)),
            add_pair_bf16(r8.y, norm_pair_bf16(s8.y, w8.y, inv_rms_post, 1.0f)),
            add_pair_bf16(r8.z, norm_pair_bf16(s8.z, w8.z, inv_rms_post, 1.0f)),
            add_pair_bf16(r8.w, norm_pair_bf16(s8.w, w8.w, inv_rms_post, 1.0f)));
        rv[i] = nr;
        ss_pre += vec8_sum_sq(nr);
      }
    } else {
      for (int i = tid; i < n_vec; i += bdim) {
        const uint4 s8 = sv[i];
        const uint4 r8 = rv[i];
        const uint4 nr = make_uint4(
            add_pair_bf16(r8.x, norm_pair_bf16_weightless(s8.x, inv_rms_post)),
            add_pair_bf16(r8.y, norm_pair_bf16_weightless(s8.y, inv_rms_post)),
            add_pair_bf16(r8.z, norm_pair_bf16_weightless(s8.z, inv_rms_post)),
            add_pair_bf16(r8.w, norm_pair_bf16_weightless(s8.w, inv_rms_post)));
        rv[i] = nr;
        ss_pre += vec8_sum_sq(nr);
      }
    }

    const float total_ss_pre = block_reduce_sum(ss_pre, s_warp2, warp_id, lane, n_warps);
    const float inv_rms_pre = rsqrtf(total_ss_pre / static_cast<float>(H) + eps_pre);

    if (has_wpre) {
      const uint4* wprev = reinterpret_cast<const uint4*>(w_pre);
      for (int i = tid; i < n_vec; i += bdim) {
        const uint4 nr = rv[i];
        const uint4 w8 = __ldg(&wprev[i]);
        ov[i] = make_uint4(
            norm_pair_bf16(nr.x, w8.x, inv_rms_pre, pre_offset),
            norm_pair_bf16(nr.y, w8.y, inv_rms_pre, pre_offset),
            norm_pair_bf16(nr.z, w8.z, inv_rms_pre, pre_offset),
            norm_pair_bf16(nr.w, w8.w, inv_rms_pre, pre_offset));
      }
    } else {
      for (int i = tid; i < n_vec; i += bdim) {
        const uint4 nr = rv[i];
        ov[i] = make_uint4(
            norm_pair_bf16_weightless(nr.x, inv_rms_pre),
            norm_pair_bf16_weightless(nr.y, inv_rms_pre),
            norm_pair_bf16_weightless(nr.z, inv_rms_pre),
            norm_pair_bf16_weightless(nr.w, inv_rms_pre));
      }
    }
  } else {
    float ss_post = 0.0f;
    for (int h = tid; h < H; h += bdim) {
      const float v = bf16_to_f32(sub_row[h]);
      ss_post = fmaf(v, v, ss_post);
    }
    const float total_ss_post = block_reduce_sum(ss_post, s_warp1, warp_id, lane, n_warps);
    const float inv_rms_post = rsqrtf(total_ss_post / static_cast<float>(H) + eps_post);

    float ss_pre = 0.0f;
    for (int h = tid; h < H; h += bdim) {
      const float v = bf16_to_f32(sub_row[h]);
      const float wp = has_wp ? (1.0f + bf16_to_f32(w_post[h])) : 1.0f;
      const __nv_bfloat16 normed = f32_to_bf16((v * inv_rms_post) * wp);
      const __nv_bfloat16 nr = f32_to_bf16(bf16_to_f32(res_row[h]) + bf16_to_f32(normed));
      res_row[h] = nr;
      const float nrf = bf16_to_f32(nr);
      ss_pre = fmaf(nrf, nrf, ss_pre);
    }
    const float total_ss_pre = block_reduce_sum(ss_pre, s_warp2, warp_id, lane, n_warps);
    const float inv_rms_pre = rsqrtf(total_ss_pre / static_cast<float>(H) + eps_pre);

    for (int h = tid; h < H; h += bdim) {
      const float nrf = bf16_to_f32(res_row[h]);
      const float wpr = has_wpre ? (pre_offset + bf16_to_f32(w_pre[h])) : 1.0f;
      out_row[h] = f32_to_bf16((nrf * inv_rms_pre) * wpr);
    }
  }
}

// ============================================================================
// 6. mg_qk_norm_rope_kv_write
//    Grid: (M, Hq + Hkv, 1), Block: (128, 1, 1)
//    qkvg layout per token: [Q (Hq*D), K (Hkv*D), V (Hkv*D), Gate (Hq*D)].
//    Applies weightless RMSNorm to Q and K, NEOX half-split RoPE when
//    (is_local != 0 && rope_theta > 0), copies Gate -> gate_out and V -> v_cache.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void mg_qk_norm_rope_kv_write(
    const __nv_bfloat16* __restrict__ qkvg,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    int M,
    int Hq,
    int Hkv,
    int D,
    int is_local,
    float rope_theta,
    int kv_ring_len,
    float eps) {
  const int m = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (m >= M || head >= (Hq + Hkv) || D <= 0 || D > 128) return;

  const int base_pos = (d_pos != nullptr) ? d_pos[0] : 0;
  const int pos = base_pos + m;
  const int warp_id = d >> 5;
  const int lane = d & 31;
  const int n_warps = static_cast<int>(blockDim.x) >> 5;

  const size_t q_dim = static_cast<size_t>(Hq) * D;
  const size_t kv_dim = static_cast<size_t>(Hkv) * D;
  const size_t row_stride = 2 * q_dim + 2 * kv_dim;
  const __nv_bfloat16* row_in = qkvg + static_cast<size_t>(m) * row_stride;

  const bool is_q = (head < Hq);
  const __nv_bfloat16* src_ptr;
  __nv_bfloat16* dst_ptr;

  if (is_q) {
    src_ptr = row_in + static_cast<size_t>(head) * D;
    const size_t q_off = (static_cast<size_t>(m) * Hq + head) * D;
    dst_ptr = q_out + q_off;
    if (gate_out != nullptr && d < D) {
      const __nv_bfloat16* g_src = row_in + q_dim + 2 * kv_dim + static_cast<size_t>(head) * D;
      gate_out[q_off + d] = g_src[d];
    }
  } else {
    const int kvh = head - Hq;
    const int slot = (kv_ring_len > 0) ? wrap_ring_pos(pos, kv_ring_len) : pos;
    if (slot < 0) return;
    src_ptr = row_in + q_dim + static_cast<size_t>(kvh) * D;
    const __nv_bfloat16* v_src = row_in + q_dim + kv_dim + static_cast<size_t>(kvh) * D;
    const size_t kv_dst_off = (static_cast<size_t>(slot) * Hkv + kvh) * D;
    dst_ptr = k_cache + kv_dst_off;
    if (d < D) {
      v_cache[kv_dst_off + d] = v_src[d];
    }
  }

  const float x_val = (d < D) ? bf16_to_f32(src_ptr[d]) : 0.0f;

  __shared__ float s_warp[4];
  __shared__ float s_y[128];

  const float total_sq = block_reduce_sum(x_val * x_val, s_warp, warp_id, lane, n_warps);
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(D) + eps);
  const float y_val = x_val * inv_rms;

  if (is_local != 0 && rope_theta > 0.0f) {
    if (d < D) {
      s_y[d] = y_val;
    }
    __syncthreads();
    if (d < D) {
      const int half = D >> 1;
      const bool is_hi = (d >= half);
      const int j = is_hi ? (d - half) : d;
      const float lo = s_y[j];
      const float hi = s_y[j + half];
      float c_val, s_val;
      rope_cos_sin_f64(pos, j, D, rope_theta, c_val, s_val);
      const float rot = is_hi ? (hi * c_val + lo * s_val) : (lo * c_val - hi * s_val);
      dst_ptr[d] = f32_to_bf16(rot);
    }
  } else if (d < D) {
    dst_ptr[d] = f32_to_bf16(y_val);
  }
}

// ============================================================================
// 7. mg_gqa_gated_decode_split
//    Grid: (Hkv, num_splits, M), Block: (256, 1, 1)
//    Splits visible KV range across num_splits for token m and KV head kvh,
//    processing all group = Hq/Hkv Q heads sharing kvh in a single KV pass
//    (for group <= 16, 2 Q heads per warp sharing each SMEM K/V tile).
//    Partial layout:
//      partial_m, partial_l: [M, Hq, num_splits]
//      partial_o:            [M, Hq, num_splits, D]
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void mg_gqa_gated_decode_split(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const int32_t* __restrict__ d_pos,
    int M,
    int Hq,
    int Hkv,
    int D,
    int num_splits,
    float scale,
    int sliding_window,
    int kv_ring_len) {
  const int kvh = static_cast<int>(blockIdx.x);
  const int split = static_cast<int>(blockIdx.y);
  const int m = static_cast<int>(blockIdx.z);
  if (kvh >= Hkv || split >= num_splits || m >= M || Hq <= 0 || Hkv <= 0 || D <= 0 || num_splits <= 0) {
    return;
  }

  const int group = Hq / Hkv;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;  // 0..7
  const int lane = tid & 31;     // 0..31

  const int base_pos = (d_pos != nullptr) ? d_pos[0] : 0;
  const int q_pos = base_pos + m;
  const int k_end_all = (q_pos + 1 > 0) ? (q_pos + 1) : 0;

  int k_start_all = 0;
  if (sliding_window > 0) {
    const int sw_start = q_pos + 1 - sliding_window;
    if (sw_start > k_start_all) k_start_all = sw_start;
  }
  if (kv_ring_len > 0) {
    const int ring_floor = k_end_all - kv_ring_len;
    if (ring_floor > k_start_all) k_start_all = ring_floor;
  }

  const int total_keys = (k_end_all > k_start_all) ? (k_end_all - k_start_all) : 0;
  const int chunk = (total_keys + num_splits - 1) / num_splits;
  const int s_begin = k_start_all + split * chunk;
  int s_end = s_begin + chunk;
  if (s_end > k_end_all) s_end = k_end_all;

  // Handle empty splits cleanly: partial_m = -INFINITY, partial_l = 0, partial_o = 0.
  if (total_keys <= 0 || s_begin >= s_end) {
    for (int g = warp_id; g < group; g += 8) {
      const int qh = kvh * group + g;
      const size_t split_idx =
          (static_cast<size_t>(m) * Hq + qh) * static_cast<size_t>(num_splits) + split;
      if (lane == 0) {
        partial_m[split_idx] = -INFINITY;
        partial_l[split_idx] = 0.0f;
      }
      float* o_dst = partial_o + split_idx * D;
      for (int d = lane; d < D; d += 32) {
        o_dst[d] = 0.0f;
      }
    }
    return;
  }

  // Fast path for D == 128 (target Muse Glimmer 1.5: Hq=32, Hkv=2, group=16, D=128).
  if (D == 128) {
    __shared__ MgGqaDecodeSmem smem;
    constexpr int KV_TILE = 32;

    for (int g_base = 0; g_base < group; g_base += 16) {
      const int g0 = g_base + warp_id;
      const int g1 = g_base + warp_id + 8;
      const bool act0 = (g0 < group);
      const bool act1 = (g1 < group);
      const int qh0 = kvh * group + g0;
      const int qh1 = kvh * group + g1;

      float q0_0 = 0.0f, q0_1 = 0.0f, q0_2 = 0.0f, q0_3 = 0.0f;
      float q1_0 = 0.0f, q1_1 = 0.0f, q1_2 = 0.0f, q1_3 = 0.0f;
      if (act0) {
        const float4 qv = load_bf16x4_f32(
            q + (static_cast<size_t>(m) * Hq + qh0) * 128 + lane * 4);
        q0_0 = qv.x * scale;
        q0_1 = qv.y * scale;
        q0_2 = qv.z * scale;
        q0_3 = qv.w * scale;
      }
      if (act1) {
        const float4 qv = load_bf16x4_f32(
            q + (static_cast<size_t>(m) * Hq + qh1) * 128 + lane * 4);
        q1_0 = qv.x * scale;
        q1_1 = qv.y * scale;
        q1_2 = qv.z * scale;
        q1_3 = qv.w * scale;
      }

      float m0 = -INFINITY, l0 = 0.0f;
      float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
      float m1 = -INFINITY, l1 = 0.0f;
      float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

      for (int k0 = s_begin; k0 < s_end; k0 += KV_TILE) {
        const int tile_n = (s_end - k0 < KV_TILE) ? (s_end - k0) : KV_TILE;
        const int total_vecs = tile_n * 16;  // 16 uint4s = 128 BF16s per row
        for (int i = tid; i < total_vecs; i += 256) {
          const int r = i >> 4;
          const int c = i & 15;
          const int k_pos = k0 + r;
          const int slot = (kv_ring_len > 0) ? wrap_ring_pos(k_pos, kv_ring_len) : k_pos;
          const size_t kv_row = (static_cast<size_t>(slot) * Hkv + kvh) * 128;
          reinterpret_cast<uint4*>(smem.sh_k[r])[c] =
              __ldg(reinterpret_cast<const uint4*>(k_cache + kv_row) + c);
          reinterpret_cast<uint4*>(smem.sh_v[r])[c] =
              __ldg(reinterpret_cast<const uint4*>(v_cache + kv_row) + c);
        }
        __syncthreads();

        if (act0 || act1) {
          for (int r = 0; r < tile_n; ++r) {
            const uint2 kv = smem.sh_k[r][lane];
            const float k_0 = bf16_lo_f32(kv.x);
            const float k_1 = bf16_hi_f32(kv.x);
            const float k_2 = bf16_lo_f32(kv.y);
            const float k_3 = bf16_hi_f32(kv.y);

            const uint2 vv = smem.sh_v[r][lane];
            const float v_0 = bf16_lo_f32(vv.x);
            const float v_1 = bf16_hi_f32(vv.x);
            const float v_2 = bf16_lo_f32(vv.y);
            const float v_3 = bf16_hi_f32(vv.y);

            if (act0) {
              const float dot0 = fmaf(q0_0, k_0, fmaf(q0_1, k_1, fmaf(q0_2, k_2, q0_3 * k_3)));
              const float sc0 = warp_reduce_sum(dot0);
              const float mn0 = fmaxf(m0, sc0);
              const float al0 = (m0 == -INFINITY) ? 0.0f : expf(m0 - mn0);
              const float p0 = expf(sc0 - mn0);
              l0 = fmaf(l0, al0, p0);
              a0_0 = fmaf(a0_0, al0, p0 * v_0);
              a0_1 = fmaf(a0_1, al0, p0 * v_1);
              a0_2 = fmaf(a0_2, al0, p0 * v_2);
              a0_3 = fmaf(a0_3, al0, p0 * v_3);
              m0 = mn0;
            }
            if (act1) {
              const float dot1 = fmaf(q1_0, k_0, fmaf(q1_1, k_1, fmaf(q1_2, k_2, q1_3 * k_3)));
              const float sc1 = warp_reduce_sum(dot1);
              const float mn1 = fmaxf(m1, sc1);
              const float al1 = (m1 == -INFINITY) ? 0.0f : expf(m1 - mn1);
              const float p1 = expf(sc1 - mn1);
              l1 = fmaf(l1, al1, p1);
              a1_0 = fmaf(a1_0, al1, p1 * v_0);
              a1_1 = fmaf(a1_1, al1, p1 * v_1);
              a1_2 = fmaf(a1_2, al1, p1 * v_2);
              a1_3 = fmaf(a1_3, al1, p1 * v_3);
              m1 = mn1;
            }
          }
        }
        __syncthreads();
      }

      if (act0) {
        const size_t idx0 =
            (static_cast<size_t>(m) * Hq + qh0) * static_cast<size_t>(num_splits) + split;
        if (lane == 0) {
          partial_m[idx0] = m0;
          partial_l[idx0] = l0;
        }
        *reinterpret_cast<float4*>(partial_o + idx0 * 128 + lane * 4) =
            make_float4(a0_0, a0_1, a0_2, a0_3);
      }
      if (act1) {
        const size_t idx1 =
            (static_cast<size_t>(m) * Hq + qh1) * static_cast<size_t>(num_splits) + split;
        if (lane == 0) {
          partial_m[idx1] = m1;
          partial_l[idx1] = l1;
        }
        *reinterpret_cast<float4*>(partial_o + idx1 * 128 + lane * 4) =
            make_float4(a1_0, a1_1, a1_2, a1_3);
      }
    }
    return;
  }

  // General fallback for arbitrary D != 128 (scalar-safe, 0 local arrays).
  for (int g = warp_id; g < group; g += 8) {
    const int qh = kvh * group + g;
    const __nv_bfloat16* q_row = q + (static_cast<size_t>(m) * Hq + qh) * D;
    const size_t split_idx =
        (static_cast<size_t>(m) * Hq + qh) * static_cast<size_t>(num_splits) + split;
    float* o_dst = partial_o + split_idx * D;

    for (int d = lane; d < D; d += 32) {
      o_dst[d] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    for (int k_pos = s_begin; k_pos < s_end; ++k_pos) {
      const int slot = (kv_ring_len > 0) ? wrap_ring_pos(k_pos, kv_ring_len) : k_pos;
      const size_t kv_row = (static_cast<size_t>(slot) * Hkv + kvh) * D;
      float dot = 0.0f;
      for (int d = lane; d < D; d += 32) {
        dot = fmaf(bf16_to_f32(q_row[d]), bf16_to_f32(k_cache[kv_row + d]), dot);
      }
      const float sc = warp_reduce_sum(dot) * scale;
      const float m_new = fmaxf(m_i, sc);
      const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
      const float p = expf(sc - m_new);
      l_i = fmaf(l_i, alpha, p);
      for (int d = lane; d < D; d += 32) {
        o_dst[d] = fmaf(o_dst[d], alpha, p * bf16_to_f32(v_cache[kv_row + d]));
      }
      m_i = m_new;
    }
    if (lane == 0) {
      partial_m[split_idx] = m_i;
      partial_l[split_idx] = l_i;
    }
  }
}

// ============================================================================
// 8. mg_gqa_gated_decode_merge
//    Grid: (Hq, M, 1), Block: (128, 1, 1)
//    Merges partial_o / partial_m / partial_l across num_splits (skipping
//    l == 0.0f splits) and applies fused sigmoid(gate) epilogue -> BF16 out.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void mg_gqa_gated_decode_merge(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int M,
    int Hq,
    int D,
    int num_splits) {
  const int qh = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  if (qh >= Hq || m >= M || D <= 0 || num_splits <= 0) return;

  const size_t head_base = static_cast<size_t>(m) * Hq + qh;
  const size_t split_base = head_base * static_cast<size_t>(num_splits);
  const float* m_row = partial_m + split_base;
  const float* l_row = partial_l + split_base;

  float m_global = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    const float ls = l_row[s];
    const float ms = m_row[s];
    if (ls > 0.0f && ms > m_global) {
      m_global = ms;
    }
  }

  for (int d = tid; d < D; d += bdim) {
    const size_t out_idx = head_base * D + d;
    if (m_global == -INFINITY) {
      out[out_idx] = f32_to_bf16(0.0f);
      continue;
    }

    const float* o_col = partial_o + split_base * D + d;
    float denom = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      const float ls = l_row[s];
      const float ms = m_row[s];
      if (ls > 0.0f && ms > -INFINITY) {
        const float w = expf(ms - m_global);
        denom = fmaf(w, ls, denom);
        acc = fmaf(w, o_col[static_cast<size_t>(s) * D], acc);
      }
    }

    const float o_val = (denom > 0.0f) ? (acc / denom) : 0.0f;
    const float g_val = (gate != nullptr) ? sigmoid_f32(bf16_to_f32(gate[out_idx])) : 1.0f;
    out[out_idx] = f32_to_bf16(o_val * g_val);
  }
}

// ============================================================================
// 9. mg_gqa_gated_prefill
//    Grid: (ceil(M/32), Hq, 1), Block: (256, 1, 1) [2 Q-warps x 4 D-warps]
//    SM80 BF16 Tensor-Core FlashAttention-2 (mma.m16n8k16 + ldmatrix.x4/.trans)
//    for D=128, causal (k <= pos_base + t), optional sliding_window > 0,
//    optional KV ring buffer (kv_ring_len > 0), and fused sigmoid(gate).
//    Static SMEM: 22,784 B (<= 48 KiB), 0 B stack, 0 B spills.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void mg_gqa_gated_prefill(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int pos_base,
    int M,
    int Hq,
    int Hkv,
    int D,
    float scale,
    int sliding_window,
    int kv_ring_len) {
  const int q_tile = static_cast<int>(blockIdx.x);
  const int qh = static_cast<int>(blockIdx.y);
  if (qh >= Hq || M <= 0 || Hq <= 0 || Hkv <= 0 || D != 128) return;

  constexpr int BR = 32;
  constexpr int BC = 32;
  const int t0 = q_tile * BR;
  if (t0 >= M) return;

  const int group_sz = Hq / Hkv;
  const int kvh = qh / group_sz;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;   // 0..7
  const int lane = tid & 31;      // 0..31
  const int wq = warp_id >> 2;    // 0..1 -> 16 Q rows [wq*16 .. wq*16+15]
  const int wd = warp_id & 3;     // 0..3 -> 32 D cols [wd*32 .. wd*32+31]
  const int group = lane >> 2;    // 0..7
  const int tid_in_g = lane & 3;  // 0..3
  const int ld_mat = lane >> 3;   // 0..3
  const int ld_row = lane & 7;    // 0..7

  const int last_t = (t0 + BR - 1 < M) ? (t0 + BR - 1) : (M - 1);
  const int q_pos_min = pos_base + t0;
  const int q_pos_max = pos_base + last_t;

  if (q_pos_max < 0) {
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tid;
      const int r = idx >> 4;
      const int c8 = idx & 15;
      if (t0 + r < M) {
        const size_t out_row = (static_cast<size_t>(t0 + r) * Hq + qh) * 128;
        *reinterpret_cast<uint4*>(out + out_row + c8 * 8) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }

  int k_min = 0;
  if (sliding_window > 0) {
    const int sw_min = q_pos_min + 1 - sliding_window;
    if (sw_min > k_min) k_min = sw_min;
  }
  const int k_max = q_pos_max;
  const float scale_log2e = scale * MG_LOG2E;

  __shared__ MgGqaPrefillSmem smem;

  // Step 0: Stage Q[32, 128] into sh_kv, then load into warp-resident q_frag[2][4] regs.
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 256 + tid;
    const int r = idx >> 4;
    const int c8 = idx & 15;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    if (t0 + r < M) {
      const size_t q_row = (static_cast<size_t>(t0 + r) * Hq + qh) * 128;
      qv = __ldg(reinterpret_cast<const uint4*>(q + q_row) + c8);
    }
    *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = qv;
  }
  __syncthreads();

  uint32_t q_frag[2][4];
  {
    const int a_row = wq * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int a_c8 = wd * 4 + kt * 2 + (ld_mat >> 1);
      mg_ldmatrix_x4(
          q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
          mg_smem_u32(&smem.sh_kv[a_row * 128 + mg_swz128_bf16_c8(a_row, a_c8) * 8]));
    }
  }
  __syncthreads();

  // Initialize O accumulator: 16 Q rows x 32 D cols (4 N-tiles of 8 cols = 16 FP32 regs).
  float o_acc[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    o_acc[nt][0] = 0.0f;
    o_acc[nt][1] = 0.0f;
    o_acc[nt][2] = 0.0f;
    o_acc[nt][3] = 0.0f;
  }

  // Online softmax state (log2-scaled domain, owned by wd == 0 warps).
  float m_i0 = -INFINITY;
  float m_i1 = -INFINITY;
  float l_i0 = 0.0f;
  float l_i1 = 0.0f;

  // Main KV tile loop over [k_min, k_max].
  for (int k0 = k_min; k0 <= k_max; k0 += BC) {
    const int tile_n = (k_max - k0 + 1 < BC) ? (k_max - k0 + 1) : BC;
    const bool sw_full = (sliding_window <= 0) || (k0 >= q_pos_max + 1 - sliding_window);
    const bool full_valid = (tile_n == BC) && (k0 + BC - 1 <= q_pos_min) && sw_full;

    // Step 1: Load K[tile_n, 128] into sh_kv (all 256 threads, 2 uint4s/thread).
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tid;
      const int r = idx >> 4;
      const int c8 = idx & 15;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      if (r < tile_n) {
        const int k_pos = k0 + r;
        const int slot = (kv_ring_len > 0) ? wrap_ring_pos(k_pos, kv_ring_len) : k_pos;
        const size_t kv_row = (static_cast<size_t>(slot) * Hkv + kvh) * 128;
        kv = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_row) + c8);
      }
      *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = kv;
    }
    __syncthreads();

    // Step 2: S_wd[16, 32] = Q_reg[16, 32] @ K[32, 32]^T across all 8 warps.
    float s_acc[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int b_c8 = wd * 4 + kt * 2 + (ld_mat & 1);
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int b_row = np * 16 + (ld_mat >> 1) * 8 + ld_row;
        uint32_t b0_0, b1_0, b0_1, b1_1;
        mg_ldmatrix_x4(
            b0_0, b1_0, b0_1, b1_1,
            mg_smem_u32(&smem.sh_kv[b_row * 128 + mg_swz128_bf16_c8(b_row, b_c8) * 8]));
        mg_mma_m16n8k16_bf16(s_acc[np * 2 + 0], q_frag[kt], b0_0, b1_0);
        mg_mma_m16n8k16_bf16(s_acc[np * 2 + 1], q_frag[kt], b0_1, b1_1);
      }
    }

    if (wd > 0) {
      float* s_dst = smem.sh_s[wq][wd - 1];
      const int lr0 = group;
      const int lr1 = group + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int sc = (nt ^ (lr0 & 3)) * 8 + tid_in_g * 2;
        *reinterpret_cast<float2*>(&s_dst[lr0 * BC + sc]) =
            make_float2(s_acc[nt][0], s_acc[nt][1]);
        *reinterpret_cast<float2*>(&s_dst[lr1 * BC + sc]) =
            make_float2(s_acc[nt][2], s_acc[nt][3]);
      }
    }
    __syncthreads();

    // Step 3 (OVERLAPPED):
    //   - wd == 0 (2 warps): reduce D-partials, causal + SWA mask, online softmax -> sh_p, sh_alpha.
    //   - wd > 0  (6 warps): cooperatively load V[tile_n, 128] into sh_kv.
    if (wd == 0) {
      const int lr0 = group;
      const int lr1 = group + 8;
      const int r0 = wq * 16 + lr0;
      const int r1 = wq * 16 + lr1;
      const int q_pos0 = pos_base + t0 + r0;
      const int q_pos1 = pos_base + t0 + r1;
      int k_lo0 = 0;
      int k_lo1 = 0;
      if (sliding_window > 0) {
        const int sw0 = q_pos0 + 1 - sliding_window;
        const int sw1 = q_pos1 + 1 - sliding_window;
        if (sw0 > k_lo0) k_lo0 = sw0;
        if (sw1 > k_lo1) k_lo1 = sw1;
      }

#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int sc = (nt ^ (lr0 & 3)) * 8 + tid_in_g * 2;
#pragma unroll
        for (int slot = 0; slot < 3; ++slot) {
          const float2 p0 = *reinterpret_cast<const float2*>(&smem.sh_s[wq][slot][lr0 * BC + sc]);
          const float2 p1 = *reinterpret_cast<const float2*>(&smem.sh_s[wq][slot][lr1 * BC + sc]);
          s_acc[nt][0] += p0.x;
          s_acc[nt][1] += p0.y;
          s_acc[nt][2] += p1.x;
          s_acc[nt][3] += p1.y;
        }
        if (full_valid) {
          s_acc[nt][0] *= scale_log2e;
          s_acc[nt][1] *= scale_log2e;
          s_acc[nt][2] *= scale_log2e;
          s_acc[nt][3] *= scale_log2e;
        } else {
          const int col0 = nt * 8 + tid_in_g * 2;
          const int col1 = col0 + 1;
          const int kpos0 = k0 + col0;
          const int kpos1 = k0 + col1;
          s_acc[nt][0] = (col0 < tile_n && kpos0 <= q_pos0 && kpos0 >= k_lo0)
                             ? (s_acc[nt][0] * scale_log2e)
                             : -INFINITY;
          s_acc[nt][1] = (col1 < tile_n && kpos1 <= q_pos0 && kpos1 >= k_lo0)
                             ? (s_acc[nt][1] * scale_log2e)
                             : -INFINITY;
          s_acc[nt][2] = (col0 < tile_n && kpos0 <= q_pos1 && kpos0 >= k_lo1)
                             ? (s_acc[nt][2] * scale_log2e)
                             : -INFINITY;
          s_acc[nt][3] = (col1 < tile_n && kpos1 <= q_pos1 && kpos1 >= k_lo1)
                             ? (s_acc[nt][3] * scale_log2e)
                             : -INFINITY;
        }
      }

      float rm0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                        fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
      float rm1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                        fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

      const float m_new0 = fmaxf(m_i0, rm0);
      const float m_new1 = fmaxf(m_i1, rm1);
      const float alpha0 = (m_i0 > -1e30f && m_new0 > -1e30f) ? exp2f(m_i0 - m_new0) : 0.0f;
      const float alpha1 = (m_i1 > -1e30f && m_new1 > -1e30f) ? exp2f(m_i1 - m_new1) : 0.0f;
      const float m_sub0 = (m_new0 > -1e30f) ? m_new0 : 0.0f;
      const float m_sub1 = (m_new1 > -1e30f) ? m_new1 : 0.0f;

      float ps0 = 0.0f;
      float ps1 = 0.0f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        float p00, p01, p10, p11;
        if (full_valid) {
          p00 = exp2f(s_acc[nt][0] - m_new0);
          p01 = exp2f(s_acc[nt][1] - m_new0);
          p10 = exp2f(s_acc[nt][2] - m_new1);
          p11 = exp2f(s_acc[nt][3] - m_new1);
        } else {
          p00 = (s_acc[nt][0] > -1e30f) ? exp2f(s_acc[nt][0] - m_sub0) : 0.0f;
          p01 = (s_acc[nt][1] > -1e30f) ? exp2f(s_acc[nt][1] - m_sub0) : 0.0f;
          p10 = (s_acc[nt][2] > -1e30f) ? exp2f(s_acc[nt][2] - m_sub1) : 0.0f;
          p11 = (s_acc[nt][3] > -1e30f) ? exp2f(s_acc[nt][3] - m_sub1) : 0.0f;
        }
        ps0 += p00 + p01;
        ps1 += p10 + p11;
        const int pc0 = mg_swz32_bf16_c8(r0, nt) * 8 + tid_in_g * 2;
        const int pc1 = mg_swz32_bf16_c8(r1, nt) * 8 + tid_in_g * 2;
        *reinterpret_cast<__nv_bfloat162*>(&smem.sh_p[r0 * BC + pc0]) =
            __floats2bfloat162_rn(p00, p01);
        *reinterpret_cast<__nv_bfloat162*>(&smem.sh_p[r1 * BC + pc1]) =
            __floats2bfloat162_rn(p10, p11);
      }

      ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
      ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
      ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
      ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
      l_i0 = fmaf(l_i0, alpha0, ps0);
      l_i1 = fmaf(l_i1, alpha1, ps1);
      m_i0 = m_new0;
      m_i1 = m_new1;

      if (tid_in_g == 0) {
        smem.sh_alpha[r0] = alpha0;
        smem.sh_alpha[r1] = alpha1;
      }
    } else {
      const int v_warp = wq * 3 + (wd - 1);  // 0..5
      const int v_tid = v_warp * 32 + lane;  // 0..191
      for (int idx = v_tid; idx < 512; idx += 192) {
        const int r = idx >> 4;
        const int c8 = idx & 15;
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (r < tile_n) {
          const int k_pos = k0 + r;
          const int slot = (kv_ring_len > 0) ? wrap_ring_pos(k_pos, kv_ring_len) : k_pos;
          const size_t kv_row = (static_cast<size_t>(slot) * Hkv + kvh) * 128;
          vv = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_row) + c8);
        }
        *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = vv;
      }
    }
    __syncthreads();

    // Step 4: Rescale o_acc and accumulate O[16, 32] += P[16, 32] @ V[32, 32] (all 8 warps).
    {
      const float a0 = smem.sh_alpha[wq * 16 + group];
      const float a1 = smem.sh_alpha[wq * 16 + group + 8];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        o_acc[nt][0] *= a0;
        o_acc[nt][1] *= a0;
        o_acc[nt][2] *= a1;
        o_acc[nt][3] *= a1;
      }
    }

    const int p_row = wq * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int p_c8 = kt * 2 + (ld_mat >> 1);
      uint32_t a_f[4];
      mg_ldmatrix_x4(
          a_f[0], a_f[1], a_f[2], a_f[3],
          mg_smem_u32(&smem.sh_p[p_row * BC + mg_swz32_bf16_c8(p_row, p_c8) * 8]));

      const int v_row = kt * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int v_c8 = wd * 4 + np * 2 + (ld_mat >> 1);
        uint32_t b0_0, b1_0, b0_1, b1_1;
        mg_ldmatrix_x4_trans(
            b0_0, b1_0, b0_1, b1_1,
            mg_smem_u32(&smem.sh_kv[v_row * 128 + mg_swz128_bf16_c8(v_row, v_c8) * 8]));
        mg_mma_m16n8k16_bf16(o_acc[np * 2 + 0], a_f, b0_0, b1_0);
        mg_mma_m16n8k16_bf16(o_acc[np * 2 + 1], a_f, b0_1, b1_1);
      }
    }
    __syncthreads();
  }

  // Step 5: Final normalization + fused sigmoid(gate) epilogue via sh_kv -> coalesced uint4 out.
  if (wd == 0 && tid_in_g == 0) {
    smem.sh_inv_l[wq * 16 + group] = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
    smem.sh_inv_l[wq * 16 + group + 8] = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
  }
  if (gate != nullptr) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tid;
      const int r = idx >> 4;
      const int c8 = idx & 15;
      uint4 gv = make_uint4(0u, 0u, 0u, 0u);
      if (t0 + r < M) {
        const size_t g_row = (static_cast<size_t>(t0 + r) * Hq + qh) * 128;
        gv = __ldg(reinterpret_cast<const uint4*>(gate + g_row) + c8);
      }
      *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = gv;
    }
  }
  __syncthreads();

  {
    const int r0 = wq * 16 + group;
    const int r1 = r0 + 8;
    const float inv_l0 = smem.sh_inv_l[r0];
    const float inv_l1 = smem.sh_inv_l[r1];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c8 = wd * 4 + nt;
      const int sc0 = mg_swz128_bf16_c8(r0, c8) * 8 + tid_in_g * 2;
      const int sc1 = mg_swz128_bf16_c8(r1, c8) * 8 + tid_in_g * 2;
      float v00 = o_acc[nt][0] * inv_l0;
      float v01 = o_acc[nt][1] * inv_l0;
      float v10 = o_acc[nt][2] * inv_l1;
      float v11 = o_acc[nt][3] * inv_l1;
      if (gate != nullptr) {
        const uint32_t gp0 = *reinterpret_cast<const uint32_t*>(&smem.sh_kv[r0 * 128 + sc0]);
        const uint32_t gp1 = *reinterpret_cast<const uint32_t*>(&smem.sh_kv[r1 * 128 + sc1]);
        v00 *= sigmoid_f32(bf16_lo_f32(gp0));
        v01 *= sigmoid_f32(bf16_hi_f32(gp0));
        v10 *= sigmoid_f32(bf16_lo_f32(gp1));
        v11 *= sigmoid_f32(bf16_hi_f32(gp1));
      }
      *reinterpret_cast<uint32_t*>(&smem.sh_kv[r0 * 128 + sc0]) = pack_bf16x2_rn(v00, v01);
      *reinterpret_cast<uint32_t*>(&smem.sh_kv[r1 * 128 + sc1]) = pack_bf16x2_rn(v10, v11);
    }
  }
  __syncthreads();

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 256 + tid;
    const int r = idx >> 4;
    const int c8 = idx & 15;
    if (t0 + r < M) {
      const size_t out_row = (static_cast<size_t>(t0 + r) * Hq + qh) * 128;
      const uint4 ov =
          *reinterpret_cast<const uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]);
      *reinterpret_cast<uint4*>(out + out_row + c8 * 8) = ov;
    }
  }
}

// ============================================================================
// 10. mg_nvfp4_dequant_bf16_2d
//     Grid: (min(1184, ceil((N*K/8)/256)), 1, 1), Block: (256, 1, 1)
//     (Also supports legacy 2D grid (ceil((K/16)/256), N, 1).)
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void mg_nvfp4_dequant_bf16_2d(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    float global_scale,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K) {
  if (N <= 0 || K <= 0) return;
  uint4* out4 = reinterpret_cast<uint4*>(out);

  if (gridDim.y == 1) {
    const size_t k8 = static_cast<size_t>(K >> 3);  // even since K % 16 == 0
    const size_t total8 = static_cast<size_t>(N) * k8;
    const size_t stride = static_cast<size_t>(gridDim.x) * 256;
    const uint32_t* w1 = reinterpret_cast<const uint32_t*>(w_packed);
    const float gs16384 = global_scale * 16384.0f;

    for (size_t idx = static_cast<size_t>(blockIdx.x) * 256 + static_cast<size_t>(threadIdx.x);
         idx < total8;
         idx += stride) {
      const uint32_t w4 = __ldg(&w1[idx]);
      const float sc = fp8_e4m3_to_f32(__ldg(&w_scale[idx >> 1])) * gs16384;

      const float2 a04 = __half22float2(lop3_e2m1_pair(w4 << 9, w4 << 12));
      const float2 a15 = __half22float2(lop3_e2m1_pair(w4 << 5, w4 << 8));
      const float2 a26 = __half22float2(lop3_e2m1_pair(w4 << 1, w4 << 4));
      const float2 a37 = __half22float2(lop3_e2m1_pair(w4 >> 3, w4));

      uint4 o0;
      o0.x = pack_bf16x2_rn(a04.x * sc, a15.x * sc);
      o0.y = pack_bf16x2_rn(a26.x * sc, a37.x * sc);
      o0.z = pack_bf16x2_rn(a04.y * sc, a15.y * sc);
      o0.w = pack_bf16x2_rn(a26.y * sc, a37.y * sc);
      out4[idx] = o0;
    }
    return;
  }

  // 2D grid path: 16 weights/thread.
  const size_t k16 = static_cast<size_t>(K >> 4);
  const int row = static_cast<int>(blockIdx.y);
  const int blk = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (row >= N || static_cast<size_t>(blk) >= k16) return;

  const size_t blk_off = static_cast<size_t>(row) * k16 + static_cast<size_t>(blk);
  const uint2 w8 = __ldg(reinterpret_cast<const uint2*>(w_packed) + blk_off);
  const float sc = fp8_e4m3_to_f32(__ldg(&w_scale[blk_off])) * global_scale * 16384.0f;

  const float2 a04 = __half22float2(lop3_e2m1_pair(w8.x << 9, w8.x << 12));
  const float2 a15 = __half22float2(lop3_e2m1_pair(w8.x << 5, w8.x << 8));
  const float2 a26 = __half22float2(lop3_e2m1_pair(w8.x << 1, w8.x << 4));
  const float2 a37 = __half22float2(lop3_e2m1_pair(w8.x >> 3, w8.x));

  const float2 b04 = __half22float2(lop3_e2m1_pair(w8.y << 9, w8.y << 12));
  const float2 b15 = __half22float2(lop3_e2m1_pair(w8.y << 5, w8.y << 8));
  const float2 b26 = __half22float2(lop3_e2m1_pair(w8.y << 1, w8.y << 4));
  const float2 b37 = __half22float2(lop3_e2m1_pair(w8.y >> 3, w8.y));

  uint4 o0, o1;
  o0.x = pack_bf16x2_rn(a04.x * sc, a15.x * sc);
  o0.y = pack_bf16x2_rn(a26.x * sc, a37.x * sc);
  o0.z = pack_bf16x2_rn(a04.y * sc, a15.y * sc);
  o0.w = pack_bf16x2_rn(a26.y * sc, a37.y * sc);

  o1.x = pack_bf16x2_rn(b04.x * sc, b15.x * sc);
  o1.y = pack_bf16x2_rn(b26.x * sc, b37.x * sc);
  o1.z = pack_bf16x2_rn(b04.y * sc, b15.y * sc);
  o1.w = pack_bf16x2_rn(b26.y * sc, b37.y * sc);

  out4[blk_off * 2 + 0] = o0;
  out4[blk_off * 2 + 1] = o1;
}

// ============================================================================
// 11. mg_nvfp4_gemv_bf16
//     Grid: (min(592, ceil(N/4)), 1, 1) or (ceil(N/4), 1, 1), Block: (128, 1, 1)
//     Supports M = 1..16+ cleanly. Static SMEM: 2,560 B.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void mg_nvfp4_gemv_bf16(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    float global_scale,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N,
    int K) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  __shared__ float sh_red[4 * 8 * 20];  // 2,560 B
  if ((K & 31) == 0) {
    mg_nvfp4_gemv_bf16_impl<true>(x, w_packed, w_scale, global_scale, out, sh_red, M, N, K);
  } else {
    mg_nvfp4_gemv_bf16_impl<false>(x, w_packed, w_scale, global_scale, out, sh_red, M, N, K);
  }
}

template <bool Aligned32, bool UseShx>
__device__ __forceinline__ void mg_lm_head_argmax_m1_impl(
    const uint4* __restrict__ sh_x,
    const uint4* __restrict__ xv_global,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    float global_scale,
    float* __restrict__ sh_bv,
    int32_t* __restrict__ sh_bi,
    int V,
    int K) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const int k16 = K >> 4;
  const int k32_ceil = (k16 + 1) >> 1;
  const size_t w_row_bytes = static_cast<size_t>(K >> 1);
  const float sc_out = global_scale * 4194304.0f;

  const int total_warps = static_cast<int>(gridDim.x) * 4;
  const int global_warp = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const int r_begin = static_cast<int>((static_cast<int64_t>(global_warp) * V) / total_warps);
  const int r_end = static_cast<int>((static_cast<int64_t>(global_warp + 1) * V) / total_warps);

  float best_v = -INFINITY;
  int32_t best_i = V;

  int r0 = r_begin;
  for (; r0 + 3 < r_end; r0 += 4) {
    const uint8_t* wv0 = w_packed + static_cast<size_t>(r0) * w_row_bytes;
    const uint8_t* wv1 = wv0 + w_row_bytes;
    const uint8_t* wv2 = wv1 + w_row_bytes;
    const uint8_t* wv3 = wv2 + w_row_bytes;
    const uint8_t* sv0 = w_scale + static_cast<size_t>(r0) * k16;
    const uint8_t* sv1 = sv0 + k16;
    const uint8_t* sv2 = sv1 + k16;
    const uint8_t* sv3 = sv2 + k16;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    for (int b = lane; b < k32_ceil; b += 32) {
      const uint4 w0 = ldg_nvfp4_u4_t<Aligned32>(wv0, b, k16);
      const uint4 w1 = ldg_nvfp4_u4_t<Aligned32>(wv1, b, k16);
      const uint4 w2 = ldg_nvfp4_u4_t<Aligned32>(wv2, b, k16);
      const uint4 w3 = ldg_nvfp4_u4_t<Aligned32>(wv3, b, k16);
      const float2 fs0 = fp8_u16_to_f2_m8(ldg_nvfp4_s2_t<Aligned32>(sv0, b, k16));
      const float2 fs1 = fp8_u16_to_f2_m8(ldg_nvfp4_s2_t<Aligned32>(sv1, b, k16));
      const float2 fs2 = fp8_u16_to_f2_m8(ldg_nvfp4_s2_t<Aligned32>(sv2, b, k16));
      const float2 fs3 = fp8_u16_to_f2_m8(ldg_nvfp4_s2_t<Aligned32>(sv3, b, k16));

      const uint4 x0 = UseShx ? sh_x[b * 4 + 0] : __ldg(&xv_global[b * 4 + 0]);
      const uint4 x1 = UseShx ? sh_x[b * 4 + 1] : __ldg(&xv_global[b * 4 + 1]);
      f0 += dot16_nvfp4_f32(w0.x, w0.y, x0, x1, fs0.x);
      f1 += dot16_nvfp4_f32(w1.x, w1.y, x0, x1, fs1.x);
      f2 += dot16_nvfp4_f32(w2.x, w2.y, x0, x1, fs2.x);
      f3 += dot16_nvfp4_f32(w3.x, w3.y, x0, x1, fs3.x);

      if (Aligned32 || (b * 2 + 1 < k16)) {
        const uint4 x2 = UseShx ? sh_x[b * 4 + 2] : __ldg(&xv_global[b * 4 + 2]);
        const uint4 x3 = UseShx ? sh_x[b * 4 + 3] : __ldg(&xv_global[b * 4 + 3]);
        f0 += dot16_nvfp4_f32(w0.z, w0.w, x2, x3, fs0.y);
        f1 += dot16_nvfp4_f32(w1.z, w1.w, x2, x3, fs1.y);
        f2 += dot16_nvfp4_f32(w2.z, w2.w, x2, x3, fs2.y);
        f3 += dot16_nvfp4_f32(w3.z, w3.w, x2, x3, fs3.y);
      }
    }
    f0 = warp_reduce_sum(f0) * sc_out;
    f1 = warp_reduce_sum(f1) * sc_out;
    f2 = warp_reduce_sum(f2) * sc_out;
    f3 = warp_reduce_sum(f3) * sc_out;
    if (lane == 0) {
      if (f0 > best_v || (f0 == best_v && r0 < best_i)) { best_v = f0; best_i = r0; }
      if (f1 > best_v || (f1 == best_v && (r0 + 1) < best_i)) { best_v = f1; best_i = r0 + 1; }
      if (f2 > best_v || (f2 == best_v && (r0 + 2) < best_i)) { best_v = f2; best_i = r0 + 2; }
      if (f3 > best_v || (f3 == best_v && (r0 + 3) < best_i)) { best_v = f3; best_i = r0 + 3; }
    }
  }

  for (; r0 < r_end; ++r0) {
    const uint8_t* wv0 = w_packed + static_cast<size_t>(r0) * w_row_bytes;
    const uint8_t* sv0 = w_scale + static_cast<size_t>(r0) * k16;
    float f0 = 0.0f;
    for (int b = lane; b < k32_ceil; b += 32) {
      const uint4 w0 = ldg_nvfp4_u4_t<Aligned32>(wv0, b, k16);
      const float2 fs0 = fp8_u16_to_f2_m8(ldg_nvfp4_s2_t<Aligned32>(sv0, b, k16));
      const uint4 x0 = UseShx ? sh_x[b * 4 + 0] : __ldg(&xv_global[b * 4 + 0]);
      const uint4 x1 = UseShx ? sh_x[b * 4 + 1] : __ldg(&xv_global[b * 4 + 1]);
      f0 += dot16_nvfp4_f32(w0.x, w0.y, x0, x1, fs0.x);
      if (Aligned32 || (b * 2 + 1 < k16)) {
        const uint4 x2 = UseShx ? sh_x[b * 4 + 2] : __ldg(&xv_global[b * 4 + 2]);
        const uint4 x3 = UseShx ? sh_x[b * 4 + 3] : __ldg(&xv_global[b * 4 + 3]);
        f0 += dot16_nvfp4_f32(w0.z, w0.w, x2, x3, fs0.y);
      }
    }
    f0 = warp_reduce_sum(f0) * sc_out;
    if (lane == 0) {
      if (f0 > best_v || (f0 == best_v && r0 < best_i)) { best_v = f0; best_i = r0; }
    }
  }

  if (lane == 0) {
    sh_bv[warp_id] = best_v;
    sh_bi[warp_id] = best_i;
  }
}

// ============================================================================
// 12. mg_nvfp4_lm_head_argmax_m1
//     Grid: (592, 1, 1), Block: (128, 1, 1)
//     High-bandwidth sh_x M=1 fused NVFP4 LM-head argmax -> writes gridDim.x
//     partials into part_val[blockIdx.x], part_idx[blockIdx.x].
//     4-row interleaved dot product reuses sh_x 4x per weight load.
//     Static SMEM: 16,416 B (supports K <= 8192 in sh_x, incl. K=6656).
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void mg_nvfp4_lm_head_argmax_m1(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    float global_scale,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    int V,
    int K) {
  const int tid = static_cast<int>(threadIdx.x);

  if (V <= 0 || K <= 0) {
    if (tid == 0) {
      part_val[blockIdx.x] = -INFINITY;
      part_idx[blockIdx.x] = 0;
    }
    return;
  }

  constexpr int SHX_MAX_U4 = 1024;  // 1024 uint4 = 8192 BF16 (16,384 B)
  __shared__ __align__(16) uint4 sh_x[SHX_MAX_U4];
  __shared__ float sh_bv[4];
  __shared__ int32_t sh_bi[4];

  const int k8 = K >> 3;
  const bool aligned32 = ((K & 31) == 0);
  const bool use_shx = (k8 <= SHX_MAX_U4);
  const uint4* xv_global = reinterpret_cast<const uint4*>(x);

  if (use_shx) {
    for (int i = tid; i < k8; i += 128) {
      sh_x[i] = __ldg(&xv_global[i]);
    }
    __syncthreads();
    if (aligned32) {
      mg_lm_head_argmax_m1_impl<true, true>(sh_x, xv_global, w_packed, w_scale, global_scale, sh_bv, sh_bi, V, K);
    } else {
      mg_lm_head_argmax_m1_impl<false, true>(sh_x, xv_global, w_packed, w_scale, global_scale, sh_bv, sh_bi, V, K);
    }
  } else {
    if (aligned32) {
      mg_lm_head_argmax_m1_impl<true, false>(sh_x, xv_global, w_packed, w_scale, global_scale, sh_bv, sh_bi, V, K);
    } else {
      mg_lm_head_argmax_m1_impl<false, false>(sh_x, xv_global, w_packed, w_scale, global_scale, sh_bv, sh_bi, V, K);
    }
  }
  __syncthreads();

  if (tid == 0) {
    float bv = sh_bv[0];
    int32_t bi = sh_bi[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (sh_bv[w] > bv || (sh_bv[w] == bv && sh_bi[w] < bi)) {
        bv = sh_bv[w];
        bi = sh_bi[w];
      }
    }
    part_val[blockIdx.x] = bv;
    part_idx[blockIdx.x] = bi;
  }
}

// ============================================================================
// 13. mg_argmax_reduce_592
//     Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void mg_argmax_reduce_592(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int32_t* __restrict__ out_tok,
    int num_parts) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (num_parts <= 0) {
    if (tid == 0) out_tok[0] = 0;
    return;
  }

  float best_v = -INFINITY;
  int32_t best_i = 0x7fffffff;
  for (int i = tid; i < num_parts; i += 256) {
    const float v = part_val[i];
    const int32_t idx = part_idx[i];
    if (v > best_v || (v == best_v && idx < best_i)) {
      best_v = v;
      best_i = idx;
    }
  }

  warp_reduce_argmax(best_v, best_i);

  __shared__ float sh_v[8];
  __shared__ int32_t sh_i[8];
  if (lane == 0) {
    sh_v[warp_id] = best_v;
    sh_i[warp_id] = best_i;
  }
  __syncthreads();

  if (tid == 0) {
    float bv = sh_v[0];
    int32_t bi = sh_i[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) {
        bv = sh_v[w];
        bi = sh_i[w];
      }
    }
    out_tok[0] = bi;
  }
}

// ============================================================================
// 14. mg_bf16_logits_softcap_and_argmax
//     Grid: (M, 1, 1), Block: (512, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(512)
void mg_bf16_logits_softcap_and_argmax(
    const __nv_bfloat16* __restrict__ raw_bf16,
    float* __restrict__ out_f32,
    int32_t* __restrict__ out_argmax,
    int M,
    int V,
    int stride_v,
    float out_mult,
    float softcap,
    int write_f32) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M || V <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const __nv_bfloat16* row_in = raw_bf16 + static_cast<size_t>(m) * stride_v;
  const bool do_write = (write_f32 != 0 && out_f32 != nullptr);
  float* row_out = do_write ? (out_f32 + static_cast<size_t>(m) * V) : nullptr;
  const bool out_vec4 = do_write && is_aligned_16(row_out);

  float best_v = -INFINITY;
  int32_t best_i = V;

  const int v_vec = is_aligned_16(row_in) ? (V >> 3) : 0;
  const int v_tail = v_vec << 3;
  const uint4* in4 = reinterpret_cast<const uint4*>(row_in);

  // Fast greedy-only path: when !do_write and out_mult > 0, softcap(out_mult * x) is strictly
  // monotone increasing in x, so raw BF16 argmax is 100% exact with ZERO tanhf calls!
  if (!do_write && out_mult > 0.0f) {
    for (int i = tid; i < v_vec; i += 512) {
      const uint4 raw8 = __ldg(&in4[i]);
      const int base = i << 3;
      const float f0 = bf16_lo_f32(raw8.x);
      const float f1 = bf16_hi_f32(raw8.x);
      const float f2 = bf16_lo_f32(raw8.y);
      const float f3 = bf16_hi_f32(raw8.y);
      const float f4 = bf16_lo_f32(raw8.z);
      const float f5 = bf16_hi_f32(raw8.z);
      const float f6 = bf16_lo_f32(raw8.w);
      const float f7 = bf16_hi_f32(raw8.w);
      if (f0 > best_v || (f0 == best_v && (base + 0) < best_i)) { best_v = f0; best_i = base + 0; }
      if (f1 > best_v || (f1 == best_v && (base + 1) < best_i)) { best_v = f1; best_i = base + 1; }
      if (f2 > best_v || (f2 == best_v && (base + 2) < best_i)) { best_v = f2; best_i = base + 2; }
      if (f3 > best_v || (f3 == best_v && (base + 3) < best_i)) { best_v = f3; best_i = base + 3; }
      if (f4 > best_v || (f4 == best_v && (base + 4) < best_i)) { best_v = f4; best_i = base + 4; }
      if (f5 > best_v || (f5 == best_v && (base + 5) < best_i)) { best_v = f5; best_i = base + 5; }
      if (f6 > best_v || (f6 == best_v && (base + 6) < best_i)) { best_v = f6; best_i = base + 6; }
      if (f7 > best_v || (f7 == best_v && (base + 7) < best_i)) { best_v = f7; best_i = base + 7; }
    }
    for (int idx = v_tail + tid; idx < V; idx += 512) {
      const float f = bf16_to_f32(row_in[idx]);
      if (f > best_v || (f == best_v && idx < best_i)) {
        best_v = f;
        best_i = idx;
      }
    }
  } else {
  for (int i = tid; i < v_vec; i += 512) {
    const uint4 raw8 = __ldg(&in4[i]);
    const int base = i << 3;
    const float f0 = apply_logit_softcap(bf16_lo_f32(raw8.x), out_mult, softcap);
    const float f1 = apply_logit_softcap(bf16_hi_f32(raw8.x), out_mult, softcap);
    const float f2 = apply_logit_softcap(bf16_lo_f32(raw8.y), out_mult, softcap);
    const float f3 = apply_logit_softcap(bf16_hi_f32(raw8.y), out_mult, softcap);
    const float f4 = apply_logit_softcap(bf16_lo_f32(raw8.z), out_mult, softcap);
    const float f5 = apply_logit_softcap(bf16_hi_f32(raw8.z), out_mult, softcap);
    const float f6 = apply_logit_softcap(bf16_lo_f32(raw8.w), out_mult, softcap);
    const float f7 = apply_logit_softcap(bf16_hi_f32(raw8.w), out_mult, softcap);

    if (out_vec4) {
      *reinterpret_cast<float4*>(row_out + base + 0) = make_float4(f0, f1, f2, f3);
      *reinterpret_cast<float4*>(row_out + base + 4) = make_float4(f4, f5, f6, f7);
    } else if (do_write) {
      row_out[base + 0] = f0;
      row_out[base + 1] = f1;
      row_out[base + 2] = f2;
      row_out[base + 3] = f3;
      row_out[base + 4] = f4;
      row_out[base + 5] = f5;
      row_out[base + 6] = f6;
      row_out[base + 7] = f7;
    }

    if (f0 > best_v || (f0 == best_v && (base + 0) < best_i)) { best_v = f0; best_i = base + 0; }
    if (f1 > best_v || (f1 == best_v && (base + 1) < best_i)) { best_v = f1; best_i = base + 1; }
    if (f2 > best_v || (f2 == best_v && (base + 2) < best_i)) { best_v = f2; best_i = base + 2; }
    if (f3 > best_v || (f3 == best_v && (base + 3) < best_i)) { best_v = f3; best_i = base + 3; }
    if (f4 > best_v || (f4 == best_v && (base + 4) < best_i)) { best_v = f4; best_i = base + 4; }
    if (f5 > best_v || (f5 == best_v && (base + 5) < best_i)) { best_v = f5; best_i = base + 5; }
    if (f6 > best_v || (f6 == best_v && (base + 6) < best_i)) { best_v = f6; best_i = base + 6; }
    if (f7 > best_v || (f7 == best_v && (base + 7) < best_i)) { best_v = f7; best_i = base + 7; }
  }

  for (int idx = v_tail + tid; idx < V; idx += 512) {
    const float f = apply_logit_softcap(bf16_to_f32(row_in[idx]), out_mult, softcap);
    if (do_write) {
      row_out[idx] = f;
    }
    if (f > best_v || (f == best_v && idx < best_i)) {
      best_v = f;
      best_i = idx;
    }
  }
  }

  warp_reduce_argmax(best_v, best_i);

  __shared__ float sh_v[16];
  __shared__ int32_t sh_i[16];
  if (lane == 0) {
    sh_v[warp_id] = best_v;
    sh_i[warp_id] = best_i;
  }
  __syncthreads();

  if (tid == 0 && out_argmax != nullptr) {
    float bv = sh_v[0];
    int32_t bi = sh_i[0];
#pragma unroll
    for (int w = 1; w < 16; ++w) {
      if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) {
        bv = sh_v[w];
        bi = sh_i[w];
      }
    }
    out_argmax[m] = (bi < V) ? bi : 0;
  }
}

// ============================================================================
// 15. mg_bf16_logits_softcap_top16
//     Grid: (L, 1, 1), Block: (512, 1, 1)
//     Exact deterministic top-16 per row (descending by value, smaller vocab
//     id wins ties) with FP32 out_mult + softcap. Register-resident warp
//     top-16 -> 2 KiB SMEM final merge (0 B stack, 0 B local spills).
// ============================================================================
extern "C" __global__ __launch_bounds__(512)
void mg_bf16_logits_softcap_top16(
    const __nv_bfloat16* __restrict__ raw_bf16,
    int32_t* __restrict__ top_ids,
    float* __restrict__ top_vals,
    int M_start,
    int L,
    int V,
    int stride_v,
    float out_mult,
    float softcap) {
  const int e = static_cast<int>(blockIdx.x);
  if (e >= L || V <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;  // 0..15
  const int lane = tid & 31;     // 0..31

  const __nv_bfloat16* row_in =
      raw_bf16 + static_cast<size_t>(M_start + e) * static_cast<size_t>(stride_v);

  // Lanes 0..15 of each warp hold that warp's sorted descending top-16.
  float rv = -INFINITY;
  int32_t ri = 0x7fffffff;

  for (int base = 0; base < V; base += 512) {
    const int idx = base + tid;
    const bool valid = (idx < V);
    const float v = valid ? apply_logit_softcap(bf16_to_f32(row_in[idx]), out_mult, softcap)
                          : -INFINITY;
    warp_top16_insert_batch(rv, ri, v, idx, valid, lane);
  }

  __shared__ float sh_val[256];     // 16 warps x 16 entries = 1,024 B
  __shared__ int32_t sh_idx[256];   // 16 warps x 16 entries = 1,024 B

  if (lane < 16) {
    sh_val[warp_id * 16 + lane] = rv;
    sh_idx[warp_id * 16 + lane] = ri;
  }
  __syncthreads();

  // Warp 0 merges all 256 per-warp top-16 candidates into the exact global top-16.
  if (warp_id == 0) {
    rv = -INFINITY;
    ri = 0x7fffffff;
#pragma unroll
    for (int base = 0; base < 256; base += 32) {
      const float v = sh_val[base + lane];
      const int32_t idx = sh_idx[base + lane];
      const bool valid = (idx != 0x7fffffff);
      warp_top16_insert_batch(rv, ri, v, idx, valid, lane);
    }
    if (lane < 16) {
      const size_t out_off = static_cast<size_t>(e) * 16 + lane;
      top_ids[out_off] = (lane < V) ? ri : 0;
      top_vals[out_off] = (lane < V) ? rv : -INFINITY;
    }
  }
}

// ============================================================================
// 16. mg_swiglu_bf16
//     Grid: (min(1184, ceil(count/256)), 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void mg_swiglu_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* out,
    int count) {
  if (count <= 0) return;

  const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);

  if (((count & 7) == 0) && is_aligned_16(gate) && is_aligned_16(up) && is_aligned_16(out)) {
    const int n_vec = count >> 3;
    const uint4* gv = reinterpret_cast<const uint4*>(gate);
    const uint4* uv = reinterpret_cast<const uint4*>(up);
    uint4* ov = reinterpret_cast<uint4*>(out);
    for (int i = tid; i < n_vec; i += stride) {
      const uint4 g8 = gv[i];
      const uint4 u8 = uv[i];
      ov[i] = make_uint4(
          swiglu_pair_bf16(g8.x, u8.x),
          swiglu_pair_bf16(g8.y, u8.y),
          swiglu_pair_bf16(g8.z, u8.z),
          swiglu_pair_bf16(g8.w, u8.w));
    }
  } else {
    for (int i = tid; i < count; i += stride) {
      out[i] = f32_to_bf16(silu_f32(bf16_to_f32(gate[i])) * bf16_to_f32(up[i]));
    }
  }
}

// ============================================================================
// 17. mg_concat_5_taps
//     Grid: (M, 5, 1) [also supports (M, 1, 1)], Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void mg_concat_5_taps(
    const __nv_bfloat16* __restrict__ t0,
    const __nv_bfloat16* __restrict__ t1,
    const __nv_bfloat16* __restrict__ t2,
    const __nv_bfloat16* __restrict__ t3,
    const __nv_bfloat16* __restrict__ t4,
    __nv_bfloat16* __restrict__ out,
    int M,
    int H) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M || H <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);

  const int tap_start = (gridDim.y >= 5u) ? static_cast<int>(blockIdx.y) : 0;
  const int tap_end = (gridDim.y >= 5u) ? (tap_start + 1) : 5;
  if (tap_start >= 5) return;

  for (int tap = tap_start; tap < tap_end; ++tap) {
    const __nv_bfloat16* base =
        (tap == 0) ? t0 : (tap == 1) ? t1 : (tap == 2) ? t2 : (tap == 3) ? t3 : t4;
    const __nv_bfloat16* src = base + static_cast<size_t>(m) * H;
    __nv_bfloat16* dst = out + (static_cast<size_t>(m) * 5 + tap) * H;

    if (((H & 7) == 0) && is_aligned_16(src) && is_aligned_16(dst)) {
      const uint4* s4 = reinterpret_cast<const uint4*>(src);
      uint4* d4 = reinterpret_cast<uint4*>(dst);
      const int n_vec = H >> 3;
      for (int i = tid; i < n_vec; i += bdim) {
        d4[i] = s4[i];
      }
    } else {
      for (int h = tid; h < H; h += bdim) {
        dst[h] = src[h];
      }
    }
  }
}

// ============================================================================
// 18. mg_scatter_vision
//     Grid: (num_patches, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void mg_scatter_vision(
    const __nv_bfloat16* __restrict__ vis_embeds,
    const int32_t* __restrict__ patch_positions,
    __nv_bfloat16* __restrict__ text_embeds,
    int num_patches,
    int H) {
  const int p = static_cast<int>(blockIdx.x);
  if (p >= num_patches || H <= 0) return;

  const int32_t dst_pos = patch_positions[p];
  if (dst_pos < 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);

  const __nv_bfloat16* src = vis_embeds + static_cast<size_t>(p) * H;
  __nv_bfloat16* dst = text_embeds + static_cast<size_t>(dst_pos) * H;

  if (((H & 7) == 0) && is_aligned_16(src) && is_aligned_16(dst)) {
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    const int n_vec = H >> 3;
    for (int i = tid; i < n_vec; i += bdim) {
      d4[i] = s4[i];
    }
  } else {
    for (int h = tid; h < H; h += bdim) {
      dst[h] = src[h];
    }
  }
}

// ============================================================================
// 19. mg_dflash_grouped_conv
//     Grid: (T, ceil(H/256), 1), Block: (256, 1, 1)
//     K_taps=2, block_size=16 (zero-pad at t % 16 == 0).
//     base_kernel: [2, 2, H], delta: [T, 2, 2, H / group_size].
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void mg_dflash_grouped_conv(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ delta,
    __nv_bfloat16* __restrict__ out,
    int T,
    int H,
    int side,
    int group_size) {
  const int t = static_cast<int>(blockIdx.x);
  const int c = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) +
                static_cast<int>(threadIdx.x);
  if (t >= T || c >= H || group_size <= 0) return;

  const int side_c = (side != 0) ? 1 : 0;
  const int num_groups = H / group_size;
  const int grp = c / group_size;
  const bool has_prev = ((t & 15) >= 1);

  const size_t base0_off = (static_cast<size_t>(side_c) * 2 + 0) * H + c;
  const size_t delta0_off =
      ((static_cast<size_t>(t) * 2 + side_c) * 2 + 0) * num_groups + grp;

  const float w0 = bf16_to_f32(base_kernel[base0_off]) + bf16_to_f32(delta[delta0_off]);
  float acc = w0 * bf16_to_f32(x[static_cast<size_t>(t) * H + c]);

  if (has_prev) {
    const size_t base1_off = (static_cast<size_t>(side_c) * 2 + 1) * H + c;
    const size_t delta1_off =
        ((static_cast<size_t>(t) * 2 + side_c) * 2 + 1) * num_groups + grp;
    const float w1 = bf16_to_f32(base_kernel[base1_off]) + bf16_to_f32(delta[delta1_off]);
    acc = fmaf(w1, bf16_to_f32(x[static_cast<size_t>(t - 1) * H + c]), acc);
  }

  out[static_cast<size_t>(t) * H + c] = f32_to_bf16(acc);
}

// ============================================================================
// 20. mg_dflash_qk_norm_rope_kv_ctx
//     Grid: (M, Hkv, 1), Block: (128, 1, 1)
//     Commits context K (plain RMSNorm with w_k_norm + full NEOX RoPE) and raw V
//     into DFlash-2 KV cache (ring if kv_ring_len > 0 else linear).
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void mg_dflash_qk_norm_rope_kv_ctx(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ w_k_norm,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    int M,
    int Hkv,
    int D,
    float rope_theta,
    int kv_ring_len,
    float eps) {
  const int m = static_cast<int>(blockIdx.x);
  const int kvh = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (m >= M || kvh >= Hkv || D <= 0 || D > 128) return;

  const int base_pos = (d_pos != nullptr) ? d_pos[0] : 0;
  const int pos = base_pos + m;
  const int slot = (kv_ring_len > 0) ? wrap_ring_pos(pos, kv_ring_len) : pos;
  if (slot < 0) return;

  const int warp_id = d >> 5;
  const int lane = d & 31;
  const int n_warps = static_cast<int>(blockDim.x) >> 5;

  const size_t in_off = (static_cast<size_t>(m) * Hkv + kvh) * D;
  const size_t dst_off = (static_cast<size_t>(slot) * Hkv + kvh) * D;

  if (d < D) {
    v_cache[dst_off + d] = v_in[in_off + d];
  }

  const float x_val = (d < D) ? bf16_to_f32(k_in[in_off + d]) : 0.0f;

  __shared__ float s_warp[4];
  __shared__ float s_y[128];

  const float total_sq = block_reduce_sum(x_val * x_val, s_warp, warp_id, lane, n_warps);
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(D) + eps);
  const float wt = (d < D && w_k_norm != nullptr) ? bf16_to_f32(w_k_norm[d]) : 1.0f;
  const float y_val = (x_val * inv_rms) * wt;

  if (rope_theta > 0.0f) {
    if (d < D) {
      s_y[d] = y_val;
    }
    __syncthreads();
    if (d < D) {
      const int half = D >> 1;
      const bool is_hi = (d >= half);
      const int j = is_hi ? (d - half) : d;
      const float lo = s_y[j];
      const float hi = s_y[j + half];
      float c_val, s_val;
      rope_cos_sin_f64(pos, j, D, rope_theta, c_val, s_val);
      const float rot = is_hi ? (hi * c_val + lo * s_val) : (lo * c_val - hi * s_val);
      k_cache[dst_off + d] = f32_to_bf16(rot);
    }
  } else if (d < D) {
    k_cache[dst_off + d] = f32_to_bf16(y_val);
  }
}

// ============================================================================
// 21. mg_dflash_qk_norm_rope_blk
//     Grid: (M, Hq + Hkv, 1), Block: (128, 1, 1)
//     Splits fused qkv [M, (Hq + 2*Hkv)*D], applies plain RMSNorm + full NEOX
//     RoPE to Q and K, and copies raw V -> v_blk.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void mg_dflash_qk_norm_rope_blk(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ w_q_norm,
    const __nv_bfloat16* __restrict__ w_k_norm,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_blk,
    __nv_bfloat16* __restrict__ v_blk,
    const int32_t* __restrict__ d_pos,
    int M,
    int Hq,
    int Hkv,
    int D,
    float rope_theta,
    float eps) {
  const int m = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (m >= M || head >= (Hq + Hkv) || D <= 0 || D > 128) return;

  const int base_pos = (d_pos != nullptr) ? d_pos[0] : 0;
  const int pos = base_pos + m;
  const int warp_id = d >> 5;
  const int lane = d & 31;
  const int n_warps = static_cast<int>(blockDim.x) >> 5;

  const size_t q_dim = static_cast<size_t>(Hq) * D;
  const size_t kv_dim = static_cast<size_t>(Hkv) * D;
  const size_t row_stride = q_dim + 2 * kv_dim;
  const __nv_bfloat16* row_in = qkv + static_cast<size_t>(m) * row_stride;

  const bool is_q = (head < Hq);
  const __nv_bfloat16* src_ptr;
  const __nv_bfloat16* norm_w;
  __nv_bfloat16* dst_ptr;

  if (is_q) {
    src_ptr = row_in + static_cast<size_t>(head) * D;
    norm_w = w_q_norm;
    dst_ptr = q_out + (static_cast<size_t>(m) * Hq + head) * D;
  } else {
    const int kvh = head - Hq;
    src_ptr = row_in + q_dim + static_cast<size_t>(kvh) * D;
    norm_w = w_k_norm;
    const size_t kv_dst_off = (static_cast<size_t>(m) * Hkv + kvh) * D;
    dst_ptr = k_blk + kv_dst_off;
    const __nv_bfloat16* v_src = row_in + q_dim + kv_dim + static_cast<size_t>(kvh) * D;
    if (d < D) {
      v_blk[kv_dst_off + d] = v_src[d];
    }
  }

  const float x_val = (d < D) ? bf16_to_f32(src_ptr[d]) : 0.0f;

  __shared__ float s_warp[4];
  __shared__ float s_y[128];

  const float total_sq = block_reduce_sum(x_val * x_val, s_warp, warp_id, lane, n_warps);
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(D) + eps);
  const float wt = (d < D && norm_w != nullptr) ? bf16_to_f32(norm_w[d]) : 1.0f;
  const float y_val = (x_val * inv_rms) * wt;

  if (rope_theta > 0.0f) {
    if (d < D) {
      s_y[d] = y_val;
    }
    __syncthreads();
    if (d < D) {
      const int half = D >> 1;
      const bool is_hi = (d >= half);
      const int j = is_hi ? (d - half) : d;
      const float lo = s_y[j];
      const float hi = s_y[j + half];
      float c_val, s_val;
      rope_cos_sin_f64(pos, j, D, rope_theta, c_val, s_val);
      const float rot = is_hi ? (hi * c_val + lo * s_val) : (lo * c_val - hi * s_val);
      dst_ptr[d] = f32_to_bf16(rot);
    }
  } else if (d < D) {
    dst_ptr[d] = f32_to_bf16(y_val);
  }
}

// ============================================================================
// 22. mg_dflash_bidir_attn
//     Grid: (Hq, M, 1), Block: (128, 1, 1)
//     Each CTA computes one (qh, m) query across visible context KV cache
//     (sliding window + ring/linear) concatenated with all M bidirectional
//     block KV tokens. 4 warps parallelize across keys and merge via 2 KiB SMEM.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void mg_dflash_bidir_attn(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_prefix_len,
    int M,
    int Hq,
    int Hkv,
    int D,
    float scale,
    int sliding_window,
    int kv_ring_len) {
  const int qh = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  if (qh >= Hq || m >= M || Hq <= 0 || Hkv <= 0 || D <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;  // 0..3
  const int lane = tid & 31;     // 0..31

  const int group = Hq / Hkv;
  const int kvh = qh / group;

  const int prefix_raw = (d_prefix_len != nullptr) ? d_prefix_len[0] : 0;
  const int prefix_len = (prefix_raw > 0) ? prefix_raw : 0;
  const int q_pos = prefix_len + m;

  int min_ctx = 0;
  if (sliding_window > 0) {
    const int sw_floor = q_pos + 1 - sliding_window;
    if (sw_floor > min_ctx) min_ctx = sw_floor;
  }
  if (kv_ring_len > 0) {
    const int ring_floor = prefix_len - kv_ring_len;
    if (ring_floor > min_ctx) min_ctx = ring_floor;
  }

  const bool has_ctx = (k_cache != nullptr && v_cache != nullptr && prefix_len > min_ctx);
  const int vis_ctx = has_ctx ? (prefix_len - min_ctx) : 0;
  const bool has_blk = (k_blk != nullptr && v_blk != nullptr && M > 0);
  const int vis_blk = has_blk ? M : 0;
  const int total_vis = vis_ctx + vis_blk;

  const size_t q_off = (static_cast<size_t>(m) * Hq + qh) * D;
  if (total_vis <= 0) {
    for (int d = tid; d < D; d += 128) {
      out[q_off + d] = f32_to_bf16(0.0f);
    }
    return;
  }

  if (D == 128) {
    const float4 qv = load_bf16x4_f32(q + q_off + lane * 4);
    const float q0 = qv.x * scale;
    const float q1 = qv.y * scale;
    const float q2 = qv.z * scale;
    const float q3 = qv.w * scale;

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int idx = warp_id; idx < total_vis; idx += 4) {
      const __nv_bfloat16* k_row;
      const __nv_bfloat16* v_row;
      if (idx < vis_ctx) {
        const int k_pos = min_ctx + idx;
        const int slot = (kv_ring_len > 0) ? wrap_ring_pos(k_pos, kv_ring_len) : k_pos;
        const size_t off = (static_cast<size_t>(slot) * Hkv + kvh) * 128;
        k_row = k_cache + off;
        v_row = v_cache + off;
      } else {
        const int j = idx - vis_ctx;
        const size_t off = (static_cast<size_t>(j) * Hkv + kvh) * 128;
        k_row = k_blk + off;
        v_row = v_blk + off;
      }

      const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_row) + lane);
      const float dot = fmaf(q0, bf16_lo_f32(kv.x),
                        fmaf(q1, bf16_hi_f32(kv.x),
                        fmaf(q2, bf16_lo_f32(kv.y),
                             q3 * bf16_hi_f32(kv.y))));
      const float score = warp_reduce_sum(dot);

      const float m_new = fmaxf(m_w, score);
      const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
      const float p = expf(score - m_new);
      l_w = fmaf(l_w, alpha, p);

      const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_row) + lane);
      acc0 = fmaf(acc0, alpha, p * bf16_lo_f32(vv.x));
      acc1 = fmaf(acc1, alpha, p * bf16_hi_f32(vv.x));
      acc2 = fmaf(acc2, alpha, p * bf16_lo_f32(vv.y));
      acc3 = fmaf(acc3, alpha, p * bf16_hi_f32(vv.y));
      m_w = m_new;
    }

    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_o[4][128];  // 2,048 B

    if (lane == 0) {
      sh_m[warp_id] = m_w;
      sh_l[warp_id] = l_w;
    }
    sh_o[warp_id][lane * 4 + 0] = acc0;
    sh_o[warp_id][lane * 4 + 1] = acc1;
    sh_o[warp_id][lane * 4 + 2] = acc2;
    sh_o[warp_id][lane * 4 + 3] = acc3;
    __syncthreads();

    float m_glob = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (sh_l[w] > 0.0f && sh_m[w] > m_glob) {
        m_glob = sh_m[w];
      }
    }
    if (m_glob == -INFINITY) {
      out[q_off + tid] = f32_to_bf16(0.0f);
      return;
    }
    float denom = 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float lw = sh_l[w];
      const float mw = sh_m[w];
      if (lw > 0.0f && mw > -INFINITY) {
        const float wt = expf(mw - m_glob);
        denom = fmaf(wt, lw, denom);
        acc = fmaf(wt, sh_o[w][tid], acc);
      }
    }
    out[q_off + tid] = f32_to_bf16((denom > 0.0f) ? (acc / denom) : 0.0f);
    return;
  }

  // General fallback for D != 128 (warp 0 computes full online softmax).
  if (warp_id == 0) {
    float m_i = -INFINITY;
    float l_i = 0.0f;
    for (int d = lane; d < D; d += 32) {
      out[q_off + d] = f32_to_bf16(0.0f);
    }
    // Use simple 2-pass exact softmax for arbitrary D (no extra SMEM/stack).
    for (int idx = 0; idx < total_vis; ++idx) {
      const __nv_bfloat16* k_row;
      if (idx < vis_ctx) {
        const int k_pos = min_ctx + idx;
        const int slot = (kv_ring_len > 0) ? wrap_ring_pos(k_pos, kv_ring_len) : k_pos;
        k_row = k_cache + (static_cast<size_t>(slot) * Hkv + kvh) * D;
      } else {
        k_row = k_blk + (static_cast<size_t>(idx - vis_ctx) * Hkv + kvh) * D;
      }
      float dot = 0.0f;
      for (int d = lane; d < D; d += 32) {
        dot = fmaf(bf16_to_f32(q[q_off + d]), bf16_to_f32(k_row[d]), dot);
      }
      m_i = fmaxf(m_i, warp_reduce_sum(dot) * scale);
    }
    for (int d = lane; d < D; d += 32) {
      float acc = 0.0f;
      float denom = 0.0f;
      for (int idx = 0; idx < total_vis; ++idx) {
        const __nv_bfloat16* k_row;
        const __nv_bfloat16* v_row;
        if (idx < vis_ctx) {
          const int k_pos = min_ctx + idx;
          const int slot = (kv_ring_len > 0) ? wrap_ring_pos(k_pos, kv_ring_len) : k_pos;
          const size_t off = (static_cast<size_t>(slot) * Hkv + kvh) * D;
          k_row = k_cache + off;
          v_row = v_cache + off;
        } else {
          const size_t off = (static_cast<size_t>(idx - vis_ctx) * Hkv + kvh) * D;
          k_row = k_blk + off;
          v_row = v_blk + off;
        }
        float dot = 0.0f;
        for (int dd = 0; dd < D; ++dd) {
          dot = fmaf(bf16_to_f32(q[q_off + dd]), bf16_to_f32(k_row[dd]), dot);
        }
        const float p = expf(dot * scale - m_i);
        denom += p;
        acc = fmaf(p, bf16_to_f32(v_row[d]), acc);
      }
      l_i = denom;
      out[q_off + d] = f32_to_bf16((l_i > 0.0f) ? (acc / l_i) : 0.0f);
    }
  }
}

// ============================================================================
// 23. mg_dflash_cand_scores
//     Grid: (L, K, 1), Block: (256, 1, 1)
//     pred_id = (e == 0) ? d_anchor_id[0] : cand_ids[(e - 1) * K + p]
//     scores_out[(e * K + p) * K + c] =
//       unary_logits[e * K + c]
//       + sum_{r=0..R-1} (pred_cb[pred_id*R+r] * u[e*R+r]) * succ_cb[cand_ids[e*K+c]*R+r]
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void mg_dflash_cand_scores(
    const __nv_bfloat16* __restrict__ u,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary_logits,
    const int32_t* __restrict__ d_anchor_id,
    float* __restrict__ scores_out,
    int L,
    int K,
    int R) {
  const int e = static_cast<int>(blockIdx.x);
  const int p = static_cast<int>(blockIdx.y);
  if (e >= L || p >= K || R <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;  // 0..7
  const int lane = tid & 31;     // 0..31

  const int32_t pred_id = (e == 0) ? d_anchor_id[0]
                                   : cand_ids[static_cast<size_t>(e - 1) * K + p];

  const __nv_bfloat16* p_row = pred_cb + static_cast<size_t>(pred_id) * R;
  const __nv_bfloat16* u_row = u + static_cast<size_t>(e) * R;

  constexpr int SH_PU_MAX = 1024;
  __shared__ float sh_pu[SH_PU_MAX];  // 4,096 B

  const bool use_sh = (R <= SH_PU_MAX);
  if (use_sh) {
    for (int r = tid; r < R; r += 256) {
      sh_pu[r] = bf16_to_f32(p_row[r]) * bf16_to_f32(u_row[r]);
    }
    __syncthreads();
  }

  const size_t cand_base = static_cast<size_t>(e) * K;
  const size_t out_base = (static_cast<size_t>(e) * K + p) * K;

  for (int c = warp_id; c < K; c += 8) {
    const int32_t cid = cand_ids[cand_base + c];
    const __nv_bfloat16* s_row = succ_cb + static_cast<size_t>(cid) * R;

    float dot = 0.0f;
    if (use_sh && ((R & 7) == 0) && is_aligned_16(s_row)) {
      const uint4* sv = reinterpret_cast<const uint4*>(s_row);
      const int n_vec = R >> 3;
      for (int b = lane; b < n_vec; b += 32) {
        const uint4 s8 = __ldg(&sv[b]);
        const int r0 = b << 3;
        dot = fmaf(sh_pu[r0 + 0], bf16_lo_f32(s8.x), dot);
        dot = fmaf(sh_pu[r0 + 1], bf16_hi_f32(s8.x), dot);
        dot = fmaf(sh_pu[r0 + 2], bf16_lo_f32(s8.y), dot);
        dot = fmaf(sh_pu[r0 + 3], bf16_hi_f32(s8.y), dot);
        dot = fmaf(sh_pu[r0 + 4], bf16_lo_f32(s8.z), dot);
        dot = fmaf(sh_pu[r0 + 5], bf16_hi_f32(s8.z), dot);
        dot = fmaf(sh_pu[r0 + 6], bf16_lo_f32(s8.w), dot);
        dot = fmaf(sh_pu[r0 + 7], bf16_hi_f32(s8.w), dot);
      }
    } else if (use_sh) {
      for (int r = lane; r < R; r += 32) {
        dot = fmaf(sh_pu[r], bf16_to_f32(s_row[r]), dot);
      }
    } else {
      for (int r = lane; r < R; r += 32) {
        const float pu = bf16_to_f32(p_row[r]) * bf16_to_f32(u_row[r]);
        dot = fmaf(pu, bf16_to_f32(s_row[r]), dot);
      }
    }

    dot = warp_reduce_sum(dot);
    if (lane == 0) {
      scores_out[out_base + c] = unary_logits[cand_base + c] + dot;
    }
  }
}

// ============================================================================
// 24. mg_dflash_cand_walk_greedy
//     Grid: (1, 1, 1), Block: (32, 1, 1)
//     Writes block_ids_out[0] = d_anchor_id[0] and
//     block_ids_out[1..L] = greedy walk tokens over scores[L, K, K].
// ============================================================================
extern "C" __global__ __launch_bounds__(32)
void mg_dflash_cand_walk_greedy(
    const float* __restrict__ scores,
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ d_anchor_id,
    int32_t* __restrict__ block_ids_out,
    int L,
    int K) {
  const int lane = static_cast<int>(threadIdx.x);
  if (lane == 0) {
    block_ids_out[0] = d_anchor_id[0];
  }
  if (L <= 0 || K <= 0) return;

  int p = 0;
  for (int e = 0; e < L; ++e) {
    const float* row = scores + (static_cast<size_t>(e) * K + p) * K;
    float best_v = -INFINITY;
    int32_t best_c = K;
    for (int c = lane; c < K; c += 32) {
      const float v = row[c];
      if (v > best_v || (v == best_v && c < best_c)) {
        best_v = v;
        best_c = c;
      }
    }
    warp_reduce_argmax(best_v, best_c);
    if (best_c >= K) best_c = 0;
    if (lane == 0) {
      block_ids_out[e + 1] = cand_ids[static_cast<size_t>(e) * K + best_c];
    }
    p = static_cast<int>(best_c);
  }
}

// ============================================================================
// 25. mg_add_bf16
//     Grid: (min(1184, ceil(count/256)), 1, 1), Block: (256, 1, 1)
//     Safe for in-place (out == a or out == b).
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void mg_add_bf16(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* out,
    int count) {
  if (count <= 0) return;

  const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);

  if (((count & 7) == 0) && is_aligned_16(a) && is_aligned_16(b) && is_aligned_16(out)) {
    const int n_vec = count >> 3;
    const uint4* av = reinterpret_cast<const uint4*>(a);
    const uint4* bv = reinterpret_cast<const uint4*>(b);
    uint4* ov = reinterpret_cast<uint4*>(out);
    for (int i = tid; i < n_vec; i += stride) {
      const uint4 a8 = av[i];
      const uint4 b8 = bv[i];
      ov[i] = make_uint4(
          add_pair_bf16(a8.x, b8.x),
          add_pair_bf16(a8.y, b8.y),
          add_pair_bf16(a8.z, b8.z),
          add_pair_bf16(a8.w, b8.w));
    }
  } else {
    for (int i = tid; i < count; i += stride) {
      out[i] = f32_to_bf16(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
    }
  }
}

// ============================================================================
// 26. mg_gqa_gated_decode_tc
//     Grid: (Hkv, num_splits, ceil(M/2)), Block: (256, 1, 1) [2 Q-warps x 4 D-warps]
//     SM80 BF16 Tensor-Core Split-KV GQA decode for Hq=32, Hkv=2 (group=16), D=128.
//     Packs 2 tokens x 16 Q heads = 32 Q-rows per CTA (each wq=0..1 owns 1 token's
//     16 Q heads as one full m16n8k16 M-tile!), reusing K/V 16x across Q heads and
//     2x across tokens. When num_splits == 1 and out != nullptr, writes fused
//     sigmoid(gate) BF16 directly to `out` (zero merge launch!).
//     Static SMEM: 22,784 B (<= 48 KiB), 0 B stack, 0 B spills.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void mg_gqa_gated_decode_tc(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const int32_t* __restrict__ d_pos,
    int M,
    int Hq,
    int Hkv,
    int D,
    int num_splits,
    float scale,
    int sliding_window,
    int kv_ring_len) {
  const int kvh = static_cast<int>(blockIdx.x);
  const int split = static_cast<int>(blockIdx.y);
  const int m0 = static_cast<int>(blockIdx.z) * 2;
  if (kvh >= Hkv || split >= num_splits || m0 >= M || D != 128 || Hq != Hkv * 16 || num_splits <= 0) {
    return;
  }

  constexpr int BC = 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int wq = warp_id >> 2;    // 0..1 -> token m0 + wq (16 Q heads)
  const int wd = warp_id & 3;     // 0..3 -> 32 D cols
  const int group = lane >> 2;    // 0..7
  const int tid_in_g = lane & 3;  // 0..3
  const int ld_mat = lane >> 3;   // 0..3
  const int ld_row = lane & 7;    // 0..7

  const int base_pos = (d_pos != nullptr) ? d_pos[0] : 0;
  const int m1 = (m0 + 1 < M) ? (m0 + 1) : m0;
  const int q_pos_min = base_pos + m0;
  const int q_pos_max = base_pos + m1;
  const int k_end_all = (q_pos_max + 1 > 0) ? (q_pos_max + 1) : 0;

  int k_start_all = 0;
  if (sliding_window > 0) {
    const int sw_start = q_pos_min + 1 - sliding_window;
    if (sw_start > k_start_all) k_start_all = sw_start;
  }
  if (kv_ring_len > 0) {
    const int ring_floor = k_end_all - kv_ring_len;
    if (ring_floor > k_start_all) k_start_all = ring_floor;
  }

  const int total_keys = (k_end_all > k_start_all) ? (k_end_all - k_start_all) : 0;
  const int chunk = (total_keys + num_splits - 1) / num_splits;
  const int s_begin = k_start_all + split * chunk;
  int s_end = s_begin + chunk;
  if (s_end > k_end_all) s_end = k_end_all;

  const bool direct_out = (num_splits == 1 && out != nullptr);

  if (total_keys <= 0 || s_begin >= s_end) {
    for (int lm = 0; lm < 2; ++lm) {
      const int tm = m0 + lm;
      if (tm >= M) continue;
      for (int g = warp_id; g < 16; g += 8) {
        const int qh = kvh * 16 + g;
        if (direct_out) {
          const size_t out_row = (static_cast<size_t>(tm) * Hq + qh) * 128;
          for (int d = lane; d < 128; d += 32) {
            out[out_row + d] = f32_to_bf16(0.0f);
          }
        } else {
          const size_t s_idx =
              (static_cast<size_t>(tm) * Hq + qh) * static_cast<size_t>(num_splits) + split;
          if (lane == 0) {
            partial_m[s_idx] = -INFINITY;
            partial_l[s_idx] = 0.0f;
          }
          float* o_dst = partial_o + s_idx * 128;
          for (int d = lane; d < 128; d += 32) {
            o_dst[d] = 0.0f;
          }
        }
      }
    }
    return;
  }

  const float scale_log2e = scale * MG_LOG2E;
  __shared__ MgGqaPrefillSmem smem;

  // Step 0: Stage Q[32, 128] (rows 0..15 = token m0 heads 0..15; rows 16..31 = token m0+1 heads 0..15).
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 256 + tid;
    const int r = idx >> 4;   // 0..31
    const int c8 = idx & 15;  // 0..15
    const int lm = r >> 4;    // 0..1
    const int g = r & 15;     // 0..15
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    if (m0 + lm < M) {
      const int qh = kvh * 16 + g;
      const size_t q_row = (static_cast<size_t>(m0 + lm) * Hq + qh) * 128;
      qv = __ldg(reinterpret_cast<const uint4*>(q + q_row) + c8);
    }
    *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = qv;
  }
  __syncthreads();

  uint32_t q_frag[2][4];
  {
    const int a_row = wq * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int a_c8 = wd * 4 + kt * 2 + (ld_mat >> 1);
      mg_ldmatrix_x4(
          q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
          mg_smem_u32(&smem.sh_kv[a_row * 128 + mg_swz128_bf16_c8(a_row, a_c8) * 8]));
    }
  }
  __syncthreads();

  float o_acc[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    o_acc[nt][0] = 0.0f;
    o_acc[nt][1] = 0.0f;
    o_acc[nt][2] = 0.0f;
    o_acc[nt][3] = 0.0f;
  }

  float m_i0 = -INFINITY;
  float m_i1 = -INFINITY;
  float l_i0 = 0.0f;
  float l_i1 = 0.0f;

  // Per-wq token causal & SWA bounds (identical across all 16 Q heads of token m0 + wq!)
  const int my_q_pos = base_pos + m0 + wq;
  int my_k_lo = 0;
  if (sliding_window > 0) {
    const int sw = my_q_pos + 1 - sliding_window;
    if (sw > my_k_lo) my_k_lo = sw;
  }
  if (kv_ring_len > 0) {
    const int rf = k_end_all - kv_ring_len;
    if (rf > my_k_lo) my_k_lo = rf;
  }
  int k_lo_max = 0;
  if (sliding_window > 0) {
    const int sw_max = q_pos_max + 1 - sliding_window;
    if (sw_max > k_lo_max) k_lo_max = sw_max;
  }

  for (int k0 = s_begin; k0 < s_end; k0 += BC) {
    const int tile_n = (s_end - k0 < BC) ? (s_end - k0) : BC;
    const bool full_valid = (tile_n == BC) && (k0 + BC - 1 <= q_pos_min) && (k0 >= k_lo_max);

    // Step 1: Load K[tile_n, 128] into sh_kv.
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tid;
      const int r = idx >> 4;
      const int c8 = idx & 15;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      if (r < tile_n) {
        const int k_pos = k0 + r;
        const int slot = (kv_ring_len > 0) ? wrap_ring_pos(k_pos, kv_ring_len) : k_pos;
        const size_t kv_row = (static_cast<size_t>(slot) * Hkv + kvh) * 128;
        kv = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_row) + c8);
      }
      *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = kv;
    }
    __syncthreads();

    // Step 2: S_wd[16, 32] = Q_reg[16, 32] @ K[32, 32]^T
    float s_acc[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int b_c8 = wd * 4 + kt * 2 + (ld_mat & 1);
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int b_row = np * 16 + (ld_mat >> 1) * 8 + ld_row;
        uint32_t b0_0, b1_0, b0_1, b1_1;
        mg_ldmatrix_x4(
            b0_0, b1_0, b0_1, b1_1,
            mg_smem_u32(&smem.sh_kv[b_row * 128 + mg_swz128_bf16_c8(b_row, b_c8) * 8]));
        mg_mma_m16n8k16_bf16(s_acc[np * 2 + 0], q_frag[kt], b0_0, b1_0);
        mg_mma_m16n8k16_bf16(s_acc[np * 2 + 1], q_frag[kt], b0_1, b1_1);
      }
    }

    if (wd > 0) {
      float* s_dst = smem.sh_s[wq][wd - 1];
      const int lr0 = group;
      const int lr1 = group + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int sc = (nt ^ (lr0 & 3)) * 8 + tid_in_g * 2;
        *reinterpret_cast<float2*>(&s_dst[lr0 * BC + sc]) =
            make_float2(s_acc[nt][0], s_acc[nt][1]);
        *reinterpret_cast<float2*>(&s_dst[lr1 * BC + sc]) =
            make_float2(s_acc[nt][2], s_acc[nt][3]);
      }
    }
    __syncthreads();

    // Step 3 (OVERLAPPED): wd == 0 computes softmax; wd > 0 loads V into sh_kv.
    if (wd == 0) {
      const int lr0 = group;
      const int lr1 = group + 8;
      const int r0 = wq * 16 + lr0;
      const int r1 = wq * 16 + lr1;

#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int sc = (nt ^ (lr0 & 3)) * 8 + tid_in_g * 2;
#pragma unroll
        for (int slot = 0; slot < 3; ++slot) {
          const float2 p0 = *reinterpret_cast<const float2*>(&smem.sh_s[wq][slot][lr0 * BC + sc]);
          const float2 p1 = *reinterpret_cast<const float2*>(&smem.sh_s[wq][slot][lr1 * BC + sc]);
          s_acc[nt][0] += p0.x;
          s_acc[nt][1] += p0.y;
          s_acc[nt][2] += p1.x;
          s_acc[nt][3] += p1.y;
        }
        if (full_valid) {
          s_acc[nt][0] *= scale_log2e;
          s_acc[nt][1] *= scale_log2e;
          s_acc[nt][2] *= scale_log2e;
          s_acc[nt][3] *= scale_log2e;
        } else {
          const int col0 = nt * 8 + tid_in_g * 2;
          const int col1 = col0 + 1;
          const int kpos0 = k0 + col0;
          const int kpos1 = k0 + col1;
          const bool ok0 = (col0 < tile_n && kpos0 <= my_q_pos && kpos0 >= my_k_lo);
          const bool ok1 = (col1 < tile_n && kpos1 <= my_q_pos && kpos1 >= my_k_lo);
          s_acc[nt][0] = ok0 ? (s_acc[nt][0] * scale_log2e) : -INFINITY;
          s_acc[nt][1] = ok1 ? (s_acc[nt][1] * scale_log2e) : -INFINITY;
          s_acc[nt][2] = ok0 ? (s_acc[nt][2] * scale_log2e) : -INFINITY;
          s_acc[nt][3] = ok1 ? (s_acc[nt][3] * scale_log2e) : -INFINITY;
        }
      }

      float rm0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                        fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
      float rm1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                        fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

      const float m_new0 = fmaxf(m_i0, rm0);
      const float m_new1 = fmaxf(m_i1, rm1);
      const float alpha0 = (m_i0 > -1e30f && m_new0 > -1e30f) ? exp2f(m_i0 - m_new0) : 0.0f;
      const float alpha1 = (m_i1 > -1e30f && m_new1 > -1e30f) ? exp2f(m_i1 - m_new1) : 0.0f;
      const float m_sub0 = (m_new0 > -1e30f) ? m_new0 : 0.0f;
      const float m_sub1 = (m_new1 > -1e30f) ? m_new1 : 0.0f;

      float ps0 = 0.0f;
      float ps1 = 0.0f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        float p00, p01, p10, p11;
        if (full_valid) {
          p00 = exp2f(s_acc[nt][0] - m_new0);
          p01 = exp2f(s_acc[nt][1] - m_new0);
          p10 = exp2f(s_acc[nt][2] - m_new1);
          p11 = exp2f(s_acc[nt][3] - m_new1);
        } else {
          p00 = (s_acc[nt][0] > -1e30f) ? exp2f(s_acc[nt][0] - m_sub0) : 0.0f;
          p01 = (s_acc[nt][1] > -1e30f) ? exp2f(s_acc[nt][1] - m_sub0) : 0.0f;
          p10 = (s_acc[nt][2] > -1e30f) ? exp2f(s_acc[nt][2] - m_sub1) : 0.0f;
          p11 = (s_acc[nt][3] > -1e30f) ? exp2f(s_acc[nt][3] - m_sub1) : 0.0f;
        }
        ps0 += p00 + p01;
        ps1 += p10 + p11;
        const int pc0 = mg_swz32_bf16_c8(r0, nt) * 8 + tid_in_g * 2;
        const int pc1 = mg_swz32_bf16_c8(r1, nt) * 8 + tid_in_g * 2;
        *reinterpret_cast<__nv_bfloat162*>(&smem.sh_p[r0 * BC + pc0]) =
            __floats2bfloat162_rn(p00, p01);
        *reinterpret_cast<__nv_bfloat162*>(&smem.sh_p[r1 * BC + pc1]) =
            __floats2bfloat162_rn(p10, p11);
      }

      ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
      ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
      ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
      ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
      l_i0 = fmaf(l_i0, alpha0, ps0);
      l_i1 = fmaf(l_i1, alpha1, ps1);
      m_i0 = m_new0;
      m_i1 = m_new1;

      if (tid_in_g == 0) {
        smem.sh_alpha[r0] = alpha0;
        smem.sh_alpha[r1] = alpha1;
      }
    } else {
      const int v_warp = wq * 3 + (wd - 1);  // 0..5
      const int v_tid = v_warp * 32 + lane;  // 0..191
      for (int idx = v_tid; idx < 512; idx += 192) {
        const int r = idx >> 4;
        const int c8 = idx & 15;
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (r < tile_n) {
          const int k_pos = k0 + r;
          const int slot = (kv_ring_len > 0) ? wrap_ring_pos(k_pos, kv_ring_len) : k_pos;
          const size_t kv_row = (static_cast<size_t>(slot) * Hkv + kvh) * 128;
          vv = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_row) + c8);
        }
        *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = vv;
      }
    }
    __syncthreads();

    // Step 4: Rescale o_acc and accumulate O[16, 32] += P[16, 32] @ V[32, 32].
    {
      const float a0 = smem.sh_alpha[wq * 16 + group];
      const float a1 = smem.sh_alpha[wq * 16 + group + 8];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        o_acc[nt][0] *= a0;
        o_acc[nt][1] *= a0;
        o_acc[nt][2] *= a1;
        o_acc[nt][3] *= a1;
      }
    }

    const int p_row = wq * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int p_c8 = kt * 2 + (ld_mat >> 1);
      uint32_t a_f[4];
      mg_ldmatrix_x4(
          a_f[0], a_f[1], a_f[2], a_f[3],
          mg_smem_u32(&smem.sh_p[p_row * BC + mg_swz32_bf16_c8(p_row, p_c8) * 8]));

      const int v_row = kt * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int v_c8 = wd * 4 + np * 2 + (ld_mat >> 1);
        uint32_t b0_0, b1_0, b0_1, b1_1;
        mg_ldmatrix_x4_trans(
            b0_0, b1_0, b0_1, b1_1,
            mg_smem_u32(&smem.sh_kv[v_row * 128 + mg_swz128_bf16_c8(v_row, v_c8) * 8]));
        mg_mma_m16n8k16_bf16(o_acc[np * 2 + 0], a_f, b0_0, b1_0);
        mg_mma_m16n8k16_bf16(o_acc[np * 2 + 1], a_f, b0_1, b1_1);
      }
    }
    __syncthreads();
  }

  // Step 5: Direct gated BF16 store (num_splits == 1) OR split_o/m/l write (num_splits > 1).
  if (direct_out) {
    if (wd == 0 && tid_in_g == 0) {
      smem.sh_inv_l[wq * 16 + group] = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
      smem.sh_inv_l[wq * 16 + group + 8] = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
    }
    if (gate != nullptr) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = it * 256 + tid;
        const int r = idx >> 4;
        const int c8 = idx & 15;
        const int lm = r >> 4;
        const int g = r & 15;
        uint4 gv = make_uint4(0u, 0u, 0u, 0u);
        if (m0 + lm < M) {
          const int qh = kvh * 16 + g;
          const size_t g_row = (static_cast<size_t>(m0 + lm) * Hq + qh) * 128;
          gv = __ldg(reinterpret_cast<const uint4*>(gate + g_row) + c8);
        }
        *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = gv;
      }
    }
    __syncthreads();

    {
      const int r0 = wq * 16 + group;
      const int r1 = r0 + 8;
      const float inv_l0 = smem.sh_inv_l[r0];
      const float inv_l1 = smem.sh_inv_l[r1];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c8 = wd * 4 + nt;
        const int sc0 = mg_swz128_bf16_c8(r0, c8) * 8 + tid_in_g * 2;
        const int sc1 = mg_swz128_bf16_c8(r1, c8) * 8 + tid_in_g * 2;
        float v00 = o_acc[nt][0] * inv_l0;
        float v01 = o_acc[nt][1] * inv_l0;
        float v10 = o_acc[nt][2] * inv_l1;
        float v11 = o_acc[nt][3] * inv_l1;
        if (gate != nullptr) {
          const uint32_t gp0 = *reinterpret_cast<const uint32_t*>(&smem.sh_kv[r0 * 128 + sc0]);
          const uint32_t gp1 = *reinterpret_cast<const uint32_t*>(&smem.sh_kv[r1 * 128 + sc1]);
          v00 *= sigmoid_f32(bf16_lo_f32(gp0));
          v01 *= sigmoid_f32(bf16_hi_f32(gp0));
          v10 *= sigmoid_f32(bf16_lo_f32(gp1));
          v11 *= sigmoid_f32(bf16_hi_f32(gp1));
        }
        *reinterpret_cast<uint32_t*>(&smem.sh_kv[r0 * 128 + sc0]) = pack_bf16x2_rn(v00, v01);
        *reinterpret_cast<uint32_t*>(&smem.sh_kv[r1 * 128 + sc1]) = pack_bf16x2_rn(v10, v11);
      }
    }
    __syncthreads();

#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tid;
      const int r = idx >> 4;
      const int c8 = idx & 15;
      const int lm = r >> 4;
      const int g = r & 15;
      if (m0 + lm < M) {
        const int qh = kvh * 16 + g;
        const size_t out_row = (static_cast<size_t>(m0 + lm) * Hq + qh) * 128;
        const uint4 ov = *reinterpret_cast<const uint4*>(
            &smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]);
        *reinterpret_cast<uint4*>(out + out_row + c8 * 8) = ov;
      }
    }
  } else {
    const int tm = m0 + wq;
    if (tm < M) {
      const int qh0 = kvh * 16 + group;
      const int qh1 = qh0 + 8;
      const size_t s_idx0 =
          (static_cast<size_t>(tm) * Hq + qh0) * static_cast<size_t>(num_splits) + split;
      const size_t s_idx1 =
          (static_cast<size_t>(tm) * Hq + qh1) * static_cast<size_t>(num_splits) + split;
      if (wd == 0 && tid_in_g == 0) {
        partial_m[s_idx0] = (m_i0 > -1e30f) ? (m_i0 * MG_LN2) : -INFINITY;
        partial_l[s_idx0] = l_i0;
        partial_m[s_idx1] = (m_i1 > -1e30f) ? (m_i1 * MG_LN2) : -INFINITY;
        partial_l[s_idx1] = l_i1;
      }
      const int d_col0 = wd * 32 + tid_in_g * 2;
      float* o_dst0 = partial_o + s_idx0 * 128 + d_col0;
      float* o_dst1 = partial_o + s_idx1 * 128 + d_col0;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        *reinterpret_cast<float2*>(o_dst0 + nt * 8) = make_float2(o_acc[nt][0], o_acc[nt][1]);
        *reinterpret_cast<float2*>(o_dst1 + nt * 8) = make_float2(o_acc[nt][2], o_acc[nt][3]);
      }
    }
  }
}

// ============================================================================
// 27. mg_dflash_bidir_attn_tc
//     Grid: (Hkv, ceil(M/8), 1), Block: (256, 1, 1) [2 Q-warps x 4 D-warps]
//     SM80 BF16 Tensor-Core bidirectional SWA-2048 attention for DFlash-2
//     (Hq=32, Hkv=8, group=4, D=128). Packs 8 block tokens x 4 Q heads = 32 Q-rows
//     per CTA so each KV row is read only 2x instead of 64x!
//     Static SMEM: 22,784 B (<= 48 KiB), 0 B stack, 0 B spills.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void mg_dflash_bidir_attn_tc(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_prefix_len,
    int M,
    int Hq,
    int Hkv,
    int D,
    float scale,
    int sliding_window,
    int kv_ring_len) {
  const int kvh = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * 8;
  if (kvh >= Hkv || m0 >= M || D != 128 || Hq != Hkv * 4 || M <= 0) return;

  constexpr int BC = 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int wq = warp_id >> 2;    // 0..1 -> 4 tokens (16 Q-rows)
  const int wd = warp_id & 3;     // 0..3 -> 32 D cols
  const int group = lane >> 2;    // 0..7
  const int tid_in_g = lane & 3;  // 0..3
  const int ld_mat = lane >> 3;   // 0..3
  const int ld_row = lane & 7;    // 0..7

  const int prefix_raw = (d_prefix_len != nullptr) ? d_prefix_len[0] : 0;
  const int prefix_len = (prefix_raw > 0) ? prefix_raw : 0;
  const int m_last = (m0 + 7 < M) ? (m0 + 7) : (M - 1);

  int min_ctx = 0;
  if (sliding_window > 0) {
    const int sw_min = prefix_len + m0 + 1 - sliding_window;
    if (sw_min > min_ctx) min_ctx = sw_min;
  }
  if (kv_ring_len > 0) {
    const int ring_floor = prefix_len - kv_ring_len;
    if (ring_floor > min_ctx) min_ctx = ring_floor;
  }

  const bool has_ctx = (k_cache != nullptr && v_cache != nullptr && prefix_len > min_ctx);
  const int vis_ctx = has_ctx ? (prefix_len - min_ctx) : 0;
  const bool has_blk = (k_blk != nullptr && v_blk != nullptr);
  const int vis_blk = has_blk ? M : 0;
  const int total_vis = vis_ctx + vis_blk;

  if (total_vis <= 0) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tid;
      const int r = idx >> 4;
      const int c8 = idx & 15;
      const int lm = r >> 2;
      const int g = r & 3;
      if (m0 + lm < M) {
        const int qh = kvh * 4 + g;
        const size_t out_row = (static_cast<size_t>(m0 + lm) * Hq + qh) * 128;
        *reinterpret_cast<uint4*>(out + out_row + c8 * 8) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }

  const float scale_log2e = scale * MG_LOG2E;
  __shared__ MgGqaPrefillSmem smem;

  // Step 0: Stage Q[32, 128] (r = lm*4 + g, lm in 0..7, g in 0..3).
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 256 + tid;
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int lm = r >> 2;
    const int g = r & 3;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    if (m0 + lm < M) {
      const int qh = kvh * 4 + g;
      const size_t q_row = (static_cast<size_t>(m0 + lm) * Hq + qh) * 128;
      qv = __ldg(reinterpret_cast<const uint4*>(q + q_row) + c8);
    }
    *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = qv;
  }
  __syncthreads();

  uint32_t q_frag[2][4];
  {
    const int a_row = wq * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int a_c8 = wd * 4 + kt * 2 + (ld_mat >> 1);
      mg_ldmatrix_x4(
          q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
          mg_smem_u32(&smem.sh_kv[a_row * 128 + mg_swz128_bf16_c8(a_row, a_c8) * 8]));
    }
  }
  __syncthreads();

  float o_acc[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    o_acc[nt][0] = 0.0f;
    o_acc[nt][1] = 0.0f;
    o_acc[nt][2] = 0.0f;
    o_acc[nt][3] = 0.0f;
  }

  float m_i0 = -INFINITY;
  float m_i1 = -INFINITY;
  float l_i0 = 0.0f;
  float l_i1 = 0.0f;

  // Context k_pos threshold where ALL 8 tokens in this CTA can attend unconditionally:
  int sw_max_floor = 0;
  if (sliding_window > 0) {
    const int sf = prefix_len + m_last + 1 - sliding_window;
    if (sf > sw_max_floor) sw_max_floor = sf;
  }

  for (int idx0 = 0; idx0 < total_vis; idx0 += BC) {
    const int tile_n = (total_vis - idx0 < BC) ? (total_vis - idx0) : BC;
    const bool full_valid = (tile_n == BC) && (idx0 >= vis_ctx || (min_ctx + idx0) >= sw_max_floor);

    // Step 1: Load K[tile_n, 128] into sh_kv.
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int i = it * 256 + tid;
      const int r = i >> 4;
      const int c8 = i & 15;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      if (r < tile_n) {
        const int kidx = idx0 + r;
        const __nv_bfloat16* k_row;
        if (kidx < vis_ctx) {
          const int k_pos = min_ctx + kidx;
          const int slot = (kv_ring_len > 0) ? wrap_ring_pos(k_pos, kv_ring_len) : k_pos;
          k_row = k_cache + (static_cast<size_t>(slot) * Hkv + kvh) * 128;
        } else {
          k_row = k_blk + (static_cast<size_t>(kidx - vis_ctx) * Hkv + kvh) * 128;
        }
        kv = __ldg(reinterpret_cast<const uint4*>(k_row) + c8);
      }
      *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = kv;
    }
    __syncthreads();

    // Step 2: S_wd[16, 32] = Q_reg[16, 32] @ K[32, 32]^T
    float s_acc[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int b_c8 = wd * 4 + kt * 2 + (ld_mat & 1);
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int b_row = np * 16 + (ld_mat >> 1) * 8 + ld_row;
        uint32_t b0_0, b1_0, b0_1, b1_1;
        mg_ldmatrix_x4(
            b0_0, b1_0, b0_1, b1_1,
            mg_smem_u32(&smem.sh_kv[b_row * 128 + mg_swz128_bf16_c8(b_row, b_c8) * 8]));
        mg_mma_m16n8k16_bf16(s_acc[np * 2 + 0], q_frag[kt], b0_0, b1_0);
        mg_mma_m16n8k16_bf16(s_acc[np * 2 + 1], q_frag[kt], b0_1, b1_1);
      }
    }

    if (wd > 0) {
      float* s_dst = smem.sh_s[wq][wd - 1];
      const int lr0 = group;
      const int lr1 = group + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int sc = (nt ^ (lr0 & 3)) * 8 + tid_in_g * 2;
        *reinterpret_cast<float2*>(&s_dst[lr0 * BC + sc]) =
            make_float2(s_acc[nt][0], s_acc[nt][1]);
        *reinterpret_cast<float2*>(&s_dst[lr1 * BC + sc]) =
            make_float2(s_acc[nt][2], s_acc[nt][3]);
      }
    }
    __syncthreads();

    // Step 3 (OVERLAPPED): wd == 0 computes softmax; wd > 0 loads V into sh_kv.
    if (wd == 0) {
      const int lr0 = group;
      const int lr1 = group + 8;
      const int r0 = wq * 16 + lr0;
      const int r1 = wq * 16 + lr1;
      const int q_pos0 = prefix_len + m0 + (r0 >> 2);
      const int q_pos1 = prefix_len + m0 + (r1 >> 2);
      int k_lo0 = 0, k_lo1 = 0;
      if (sliding_window > 0) {
        const int sw0 = q_pos0 + 1 - sliding_window;
        const int sw1 = q_pos1 + 1 - sliding_window;
        if (sw0 > k_lo0) k_lo0 = sw0;
        if (sw1 > k_lo1) k_lo1 = sw1;
      }

#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int sc = (nt ^ (lr0 & 3)) * 8 + tid_in_g * 2;
#pragma unroll
        for (int slot = 0; slot < 3; ++slot) {
          const float2 p0 = *reinterpret_cast<const float2*>(&smem.sh_s[wq][slot][lr0 * BC + sc]);
          const float2 p1 = *reinterpret_cast<const float2*>(&smem.sh_s[wq][slot][lr1 * BC + sc]);
          s_acc[nt][0] += p0.x;
          s_acc[nt][1] += p0.y;
          s_acc[nt][2] += p1.x;
          s_acc[nt][3] += p1.y;
        }
        if (full_valid) {
          s_acc[nt][0] *= scale_log2e;
          s_acc[nt][1] *= scale_log2e;
          s_acc[nt][2] *= scale_log2e;
          s_acc[nt][3] *= scale_log2e;
        } else {
          const int col0 = nt * 8 + tid_in_g * 2;
          const int col1 = col0 + 1;
          const int kidx0 = idx0 + col0;
          const int kidx1 = idx0 + col1;
          const bool ok00 = (col0 < tile_n) && (kidx0 >= vis_ctx || (min_ctx + kidx0) >= k_lo0);
          const bool ok01 = (col1 < tile_n) && (kidx1 >= vis_ctx || (min_ctx + kidx1) >= k_lo0);
          const bool ok10 = (col0 < tile_n) && (kidx0 >= vis_ctx || (min_ctx + kidx0) >= k_lo1);
          const bool ok11 = (col1 < tile_n) && (kidx1 >= vis_ctx || (min_ctx + kidx1) >= k_lo1);
          s_acc[nt][0] = ok00 ? (s_acc[nt][0] * scale_log2e) : -INFINITY;
          s_acc[nt][1] = ok01 ? (s_acc[nt][1] * scale_log2e) : -INFINITY;
          s_acc[nt][2] = ok10 ? (s_acc[nt][2] * scale_log2e) : -INFINITY;
          s_acc[nt][3] = ok11 ? (s_acc[nt][3] * scale_log2e) : -INFINITY;
        }
      }

      float rm0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                        fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
      float rm1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                        fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

      const float m_new0 = fmaxf(m_i0, rm0);
      const float m_new1 = fmaxf(m_i1, rm1);
      const float alpha0 = (m_i0 > -1e30f && m_new0 > -1e30f) ? exp2f(m_i0 - m_new0) : 0.0f;
      const float alpha1 = (m_i1 > -1e30f && m_new1 > -1e30f) ? exp2f(m_i1 - m_new1) : 0.0f;
      const float m_sub0 = (m_new0 > -1e30f) ? m_new0 : 0.0f;
      const float m_sub1 = (m_new1 > -1e30f) ? m_new1 : 0.0f;

      float ps0 = 0.0f;
      float ps1 = 0.0f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        float p00, p01, p10, p11;
        if (full_valid) {
          p00 = exp2f(s_acc[nt][0] - m_new0);
          p01 = exp2f(s_acc[nt][1] - m_new0);
          p10 = exp2f(s_acc[nt][2] - m_new1);
          p11 = exp2f(s_acc[nt][3] - m_new1);
        } else {
          p00 = (s_acc[nt][0] > -1e30f) ? exp2f(s_acc[nt][0] - m_sub0) : 0.0f;
          p01 = (s_acc[nt][1] > -1e30f) ? exp2f(s_acc[nt][1] - m_sub0) : 0.0f;
          p10 = (s_acc[nt][2] > -1e30f) ? exp2f(s_acc[nt][2] - m_sub1) : 0.0f;
          p11 = (s_acc[nt][3] > -1e30f) ? exp2f(s_acc[nt][3] - m_sub1) : 0.0f;
        }
        ps0 += p00 + p01;
        ps1 += p10 + p11;
        const int pc0 = mg_swz32_bf16_c8(r0, nt) * 8 + tid_in_g * 2;
        const int pc1 = mg_swz32_bf16_c8(r1, nt) * 8 + tid_in_g * 2;
        *reinterpret_cast<__nv_bfloat162*>(&smem.sh_p[r0 * BC + pc0]) =
            __floats2bfloat162_rn(p00, p01);
        *reinterpret_cast<__nv_bfloat162*>(&smem.sh_p[r1 * BC + pc1]) =
            __floats2bfloat162_rn(p10, p11);
      }

      ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
      ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
      ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
      ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
      l_i0 = fmaf(l_i0, alpha0, ps0);
      l_i1 = fmaf(l_i1, alpha1, ps1);
      m_i0 = m_new0;
      m_i1 = m_new1;

      if (tid_in_g == 0) {
        smem.sh_alpha[r0] = alpha0;
        smem.sh_alpha[r1] = alpha1;
      }
    } else {
      const int v_warp = wq * 3 + (wd - 1);
      const int v_tid = v_warp * 32 + lane;
      for (int i = v_tid; i < 512; i += 192) {
        const int r = i >> 4;
        const int c8 = i & 15;
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (r < tile_n) {
          const int kidx = idx0 + r;
          const __nv_bfloat16* v_row;
          if (kidx < vis_ctx) {
            const int k_pos = min_ctx + kidx;
            const int slot = (kv_ring_len > 0) ? wrap_ring_pos(k_pos, kv_ring_len) : k_pos;
            v_row = v_cache + (static_cast<size_t>(slot) * Hkv + kvh) * 128;
          } else {
            v_row = v_blk + (static_cast<size_t>(kidx - vis_ctx) * Hkv + kvh) * 128;
          }
          vv = __ldg(reinterpret_cast<const uint4*>(v_row) + c8);
        }
        *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = vv;
      }
    }
    __syncthreads();

    // Step 4: Rescale o_acc and accumulate O[16, 32] += P[16, 32] @ V[32, 32].
    {
      const float a0 = smem.sh_alpha[wq * 16 + group];
      const float a1 = smem.sh_alpha[wq * 16 + group + 8];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        o_acc[nt][0] *= a0;
        o_acc[nt][1] *= a0;
        o_acc[nt][2] *= a1;
        o_acc[nt][3] *= a1;
      }
    }

    const int p_row = wq * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int p_c8 = kt * 2 + (ld_mat >> 1);
      uint32_t a_f[4];
      mg_ldmatrix_x4(
          a_f[0], a_f[1], a_f[2], a_f[3],
          mg_smem_u32(&smem.sh_p[p_row * BC + mg_swz32_bf16_c8(p_row, p_c8) * 8]));

      const int v_row = kt * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int v_c8 = wd * 4 + np * 2 + (ld_mat >> 1);
        uint32_t b0_0, b1_0, b0_1, b1_1;
        mg_ldmatrix_x4_trans(
            b0_0, b1_0, b0_1, b1_1,
            mg_smem_u32(&smem.sh_kv[v_row * 128 + mg_swz128_bf16_c8(v_row, v_c8) * 8]));
        mg_mma_m16n8k16_bf16(o_acc[np * 2 + 0], a_f, b0_0, b1_0);
        mg_mma_m16n8k16_bf16(o_acc[np * 2 + 1], a_f, b0_1, b1_1);
      }
    }
    __syncthreads();
  }

  // Step 5: Normalize and store BF16 via sh_kv -> coalesced uint4 out.
  if (wd == 0 && tid_in_g == 0) {
    smem.sh_inv_l[wq * 16 + group] = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
    smem.sh_inv_l[wq * 16 + group + 8] = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
  }
  __syncthreads();

  {
    const int r0 = wq * 16 + group;
    const int r1 = r0 + 8;
    const float inv_l0 = smem.sh_inv_l[r0];
    const float inv_l1 = smem.sh_inv_l[r1];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c8 = wd * 4 + nt;
      const int sc0 = mg_swz128_bf16_c8(r0, c8) * 8 + tid_in_g * 2;
      const int sc1 = mg_swz128_bf16_c8(r1, c8) * 8 + tid_in_g * 2;
      *reinterpret_cast<uint32_t*>(&smem.sh_kv[r0 * 128 + sc0]) =
          pack_bf16x2_rn(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
      *reinterpret_cast<uint32_t*>(&smem.sh_kv[r1 * 128 + sc1]) =
          pack_bf16x2_rn(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
    }
  }
  __syncthreads();

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 256 + tid;
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int lm = r >> 2;
    const int g = r & 3;
    if (m0 + lm < M) {
      const int qh = kvh * 4 + g;
      const size_t out_row = (static_cast<size_t>(m0 + lm) * Hq + qh) * 128;
      const uint4 ov = *reinterpret_cast<const uint4*>(
          &smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]);
      *reinterpret_cast<uint4*>(out + out_row + c8 * 8) = ov;
    }
  }
}

// ============================================================================
// 28-29. Fast 2-stage split-V Top-16 (raw BF16 scan with warp-skip + softcap
//        applied ONLY to the 16 winners).
//        Stage 1 Grid: (L, splits, 1), Block: (256, 1, 1)
//        Stage 2 Grid: (L, 1, 1),      Block: (32, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void mg_bf16_logits_softcap_top16_s1(
    const __nv_bfloat16* __restrict__ raw_bf16,
    int32_t* __restrict__ part_ids,
    float* __restrict__ part_vals,
    int M_start,
    int L,
    int V,
    int stride_v,
    int splits) {
  const int e = static_cast<int>(blockIdx.x);
  const int sp = static_cast<int>(blockIdx.y);
  if (e >= L || sp >= splits || V <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const int v_vec = V >> 3;
  const int chunk = (v_vec + splits - 1) / splits;
  const int b0 = sp * chunk;
  const int b1 = (b0 + chunk < v_vec) ? (b0 + chunk) : v_vec;
  const __nv_bfloat16* row_in =
      raw_bf16 + static_cast<size_t>(M_start + e) * static_cast<size_t>(stride_v);
  const uint4* in4 = reinterpret_cast<const uint4*>(row_in);

  float rv = -INFINITY;
  int32_t ri = 0x7fffffff;

  for (int base_v = b0; base_v < b1; base_v += 256) {
    const int i = base_v + tid;
    const bool ok = (i < b1);
    const uint4 u = ok ? __ldg(&in4[i]) : make_uint4(0u, 0u, 0u, 0u);
    const float v0 = ok ? bf16_lo_f32(u.x) : -INFINITY;
    const float v1 = ok ? bf16_hi_f32(u.x) : -INFINITY;
    const float v2 = ok ? bf16_lo_f32(u.y) : -INFINITY;
    const float v3 = ok ? bf16_hi_f32(u.y) : -INFINITY;
    const float v4 = ok ? bf16_lo_f32(u.z) : -INFINITY;
    const float v5 = ok ? bf16_hi_f32(u.z) : -INFINITY;
    const float v6 = ok ? bf16_lo_f32(u.w) : -INFINITY;
    const float v7 = ok ? bf16_hi_f32(u.w) : -INFINITY;

    const float mx = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)),
                           fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
    const float tv = __shfl_sync(0xffffffffu, rv, 15);
    if (__any_sync(0xffffffffu, ok && mx >= tv)) {
      const int base = i << 3;
      const float vals[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float tv_k = __shfl_sync(0xffffffffu, rv, 15);
        if (__any_sync(0xffffffffu, ok && vals[k] >= tv_k)) {
          warp_top16_insert_batch(rv, ri, vals[k], base + k, ok, lane);
        }
      }
    }
  }

  // Handle any tail V % 8 != 0 on last split (exact for arbitrary V).
  if (sp == splits - 1) {
    const int v_tail = v_vec << 3;
    if (v_tail < V) {
      const int idx = v_tail + tid;
      const bool ok = (idx < V);
      const float v = ok ? bf16_to_f32(row_in[idx]) : -INFINITY;
      warp_top16_insert_batch(rv, ri, v, idx, ok, lane);
    }
  }

  __shared__ float sv[128];
  __shared__ int32_t si[128];
  if (lane < 16) {
    sv[wid * 16 + lane] = rv;
    si[wid * 16 + lane] = ri;
  }
  __syncthreads();

  if (wid == 0) {
    rv = -INFINITY;
    ri = 0x7fffffff;
#pragma unroll
    for (int base = 0; base < 128; base += 32) {
      const float v = sv[base + lane];
      const int32_t idx = si[base + lane];
      warp_top16_insert_batch(rv, ri, v, idx, idx != 0x7fffffff, lane);
    }
    if (lane < 16) {
      const size_t off = (static_cast<size_t>(e) * splits + sp) * 16 + lane;
      part_ids[off] = ri;
      part_vals[off] = rv;
    }
  }
}

extern "C" __global__ __launch_bounds__(32)
void mg_bf16_logits_softcap_top16_s2(
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    int32_t* __restrict__ top_ids,
    float* __restrict__ top_vals,
    int L,
    int splits,
    float out_mult,
    float softcap) {
  const int e = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (e >= L) return;

  float rv = -INFINITY;
  int32_t ri = 0x7fffffff;
  const int total = splits * 16;
  const int32_t* pid = part_ids + static_cast<size_t>(e) * total;
  const float* pval = part_vals + static_cast<size_t>(e) * total;

  for (int base = 0; base < total; base += 32) {
    const bool ok = (base + lane < total);
    const int32_t idx = ok ? pid[base + lane] : 0x7fffffff;
    const float v = ok ? pval[base + lane] : -INFINITY;
    warp_top16_insert_batch(rv, ri, v, idx, ok && idx != 0x7fffffff, lane);
  }
  if (lane < 16) {
    const size_t out_off = static_cast<size_t>(e) * 16 + lane;
    top_ids[out_off] = (ri != 0x7fffffff) ? ri : 0;
    top_vals[out_off] = (ri != 0x7fffffff) ? apply_logit_softcap(rv, out_mult, softcap) : -INFINITY;
  }
}

// ============================================================================
// 30. mg_dflash_conv_finish_res_rmsnorm
//     Grid: (T, 1, 1), Block: (512, 1, 1)
//     Fuses DFlash grouped conv (side=1) + in-place residual add + plain RMSNorm
//     into 1 launch (register-resident for H <= 8192, incl. H=6656).
// ============================================================================
extern "C" __global__ __launch_bounds__(512)
void mg_dflash_conv_finish_res_rmsnorm(
    const __nv_bfloat16* __restrict__ x_sub,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ delta,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ w_ln,
    __nv_bfloat16* __restrict__ out_norm,
    int T,
    int H,
    int group_size,
    float eps) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T || H <= 0 || group_size <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int num_groups = H / group_size;
  const bool has_prev = ((t & 15) >= 1);

  const __nv_bfloat16* x_cur = x_sub + static_cast<size_t>(t) * H;
  const __nv_bfloat16* x_prv = has_prev ? (x_sub + static_cast<size_t>(t - 1) * H) : nullptr;
  const __nv_bfloat16* b0 = base_kernel + static_cast<size_t>(2) * H;  // side=1, tap=0
  const __nv_bfloat16* b1 = base_kernel + static_cast<size_t>(3) * H;  // side=1, tap=1
  const __nv_bfloat16* d0 = delta + ((static_cast<size_t>(t) * 2 + 1) * 2 + 0) * num_groups;
  const __nv_bfloat16* d1 = delta + ((static_cast<size_t>(t) * 2 + 1) * 2 + 1) * num_groups;
  __nv_bfloat16* res_row = residual + static_cast<size_t>(t) * H;
  __nv_bfloat16* out_row = out_norm + static_cast<size_t>(t) * H;

  const int n_vec = H >> 3;  // H=6656 -> 832 <= 1024 = 2 * 512
  __shared__ float s_warp[16];

  auto compute_conv_res_vec8 = [&](int i) -> uint4 {
    const int c0 = i << 3;
    const int grp = c0 / group_size;  // group_size=16 -> all 8 cols share same grp!
    const float del0 = bf16_to_f32(__ldg(&d0[grp]));
    const float del1 = has_prev ? bf16_to_f32(__ldg(&d1[grp])) : 0.0f;
    const uint4 xc = __ldg(reinterpret_cast<const uint4*>(x_cur) + i);
    const uint4 bk0 = __ldg(reinterpret_cast<const uint4*>(b0) + i);
    const uint4 xp = has_prev ? __ldg(reinterpret_cast<const uint4*>(x_prv) + i) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 bk1 = has_prev ? __ldg(reinterpret_cast<const uint4*>(b1) + i) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 r8 = reinterpret_cast<const uint4*>(res_row)[i];

    auto do_pair = [&](uint32_t xcp, uint32_t b0p, uint32_t xpp, uint32_t b1p, uint32_t rp) -> uint32_t {
      float c_lo = (bf16_lo_f32(b0p) + del0) * bf16_lo_f32(xcp);
      float c_hi = (bf16_hi_f32(b0p) + del0) * bf16_hi_f32(xcp);
      if (has_prev) {
        c_lo = fmaf(bf16_lo_f32(b1p) + del1, bf16_lo_f32(xpp), c_lo);
        c_hi = fmaf(bf16_hi_f32(b1p) + del1, bf16_hi_f32(xpp), c_hi);
      }
      // Match bf16(res + bf16(conv_out)) bit-for-bit!
      const uint32_t conv_p = pack_bf16x2_rn(c_lo, c_hi);
      return add_pair_bf16(rp, conv_p);
    };
    return make_uint4(
        do_pair(xc.x, bk0.x, xp.x, bk1.x, r8.x),
        do_pair(xc.y, bk0.y, xp.y, bk1.y, r8.y),
        do_pair(xc.z, bk0.z, xp.z, bk1.z, r8.z),
        do_pair(xc.w, bk0.w, xp.w, bk1.w, r8.w));
  };

  const int i0 = tid;
  const int i1 = tid + 512;
  const bool v0 = (i0 < n_vec);
  const bool v1 = (i1 < n_vec);
  uint4 nr0 = v0 ? compute_conv_res_vec8(i0) : make_uint4(0u, 0u, 0u, 0u);
  uint4 nr1 = v1 ? compute_conv_res_vec8(i1) : make_uint4(0u, 0u, 0u, 0u);

  uint4* rv = reinterpret_cast<uint4*>(res_row);
  if (v0) rv[i0] = nr0;
  if (v1) rv[i1] = nr1;

  const float ss = (v0 ? vec8_sum_sq(nr0) : 0.0f) + (v1 ? vec8_sum_sq(nr1) : 0.0f);
  const float tot = block_reduce_sum(ss, s_warp, wid, lane, 16);
  const float inv_rms = rsqrtf(tot / static_cast<float>(H) + eps);

  uint4* ov = reinterpret_cast<uint4*>(out_row);
  const uint4* wv = reinterpret_cast<const uint4*>(w_ln);
  if (v0) {
    const uint4 w8 = __ldg(&wv[i0]);
    ov[i0] = make_uint4(
        norm_pair_bf16(nr0.x, w8.x, inv_rms, 0.0f),
        norm_pair_bf16(nr0.y, w8.y, inv_rms, 0.0f),
        norm_pair_bf16(nr0.z, w8.z, inv_rms, 0.0f),
        norm_pair_bf16(nr0.w, w8.w, inv_rms, 0.0f));
  }
  if (v1) {
    const uint4 w8 = __ldg(&wv[i1]);
    ov[i1] = make_uint4(
        norm_pair_bf16(nr1.x, w8.x, inv_rms, 0.0f),
        norm_pair_bf16(nr1.y, w8.y, inv_rms, 0.0f),
        norm_pair_bf16(nr1.z, w8.z, inv_rms, 0.0f),
        norm_pair_bf16(nr1.w, w8.w, inv_rms, 0.0f));
  }
}

// ============================================================================
// 31-32. Graph-safe dynamic-M DFlash context commit helpers:
//        - mg_concat_5_taps_dyn: reads *d_m (Grid: (16, 5, 1), Block: 256)
//        - mg_dflash_kv_ctx_fused_dyn: reads fused [M, 2*Hkv*D] KV + *d_m + *d_pos
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void mg_concat_5_taps_dyn(
    const __nv_bfloat16* __restrict__ t0,
    const __nv_bfloat16* __restrict__ t1,
    const __nv_bfloat16* __restrict__ t2,
    const __nv_bfloat16* __restrict__ t3,
    const __nv_bfloat16* __restrict__ t4,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_m,
    int H) {
  const int m = static_cast<int>(blockIdx.x);
  const int M = d_m[0];
  if (m >= M || H <= 0) return;
  const int tap = static_cast<int>(blockIdx.y);
  if (tap >= 5) return;
  const int tid = static_cast<int>(threadIdx.x);
  const __nv_bfloat16* base =
      (tap == 0) ? t0 : (tap == 1) ? t1 : (tap == 2) ? t2 : (tap == 3) ? t3 : t4;
  const uint4* s4 = reinterpret_cast<const uint4*>(base + static_cast<size_t>(m) * H);
  uint4* d4 = reinterpret_cast<uint4*>(out + (static_cast<size_t>(m) * 5 + tap) * H);
  const int n_vec = H >> 3;
  for (int i = tid; i < n_vec; i += 256) d4[i] = s4[i];
}

extern "C" __global__ __launch_bounds__(128)
void mg_dflash_kv_ctx_fused_dyn(
    const __nv_bfloat16* __restrict__ kv_in,
    const __nv_bfloat16* __restrict__ w_k_norm,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_m,
    int Hkv,
    int D,
    float rope_theta,
    int kv_ring_len,
    float eps) {
  const int m = static_cast<int>(blockIdx.x);
  const int kvh = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  const int M = d_m[0];
  if (m >= M || kvh >= Hkv || D <= 0 || D > 128) return;

  const int pos = d_pos[0] + m;
  const int slot = (kv_ring_len > 0) ? wrap_ring_pos(pos, kv_ring_len) : pos;
  if (slot < 0) return;

  const int warp_id = d >> 5;
  const int lane = d & 31;
  const size_t kv_dim = static_cast<size_t>(Hkv) * D;
  const __nv_bfloat16* row_in = kv_in + static_cast<size_t>(m) * (2 * kv_dim);
  const __nv_bfloat16* k_src = row_in + static_cast<size_t>(kvh) * D;
  const __nv_bfloat16* v_src = row_in + kv_dim + static_cast<size_t>(kvh) * D;
  const size_t dst_off = (static_cast<size_t>(slot) * Hkv + kvh) * D;

  if (d < D) v_cache[dst_off + d] = v_src[d];
  const float x_val = (d < D) ? bf16_to_f32(k_src[d]) : 0.0f;

  __shared__ float s_warp[4];
  __shared__ float s_y[128];
  const float total_sq = block_reduce_sum(x_val * x_val, s_warp, warp_id, lane, 4);
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(D) + eps);
  const float wt = (d < D && w_k_norm != nullptr) ? bf16_to_f32(w_k_norm[d]) : 1.0f;
  const float y_val = (x_val * inv_rms) * wt;

  if (rope_theta > 0.0f) {
    if (d < D) s_y[d] = y_val;
    __syncthreads();
    if (d < D) {
      const int half = D >> 1;
      const bool is_hi = (d >= half);
      const int j = is_hi ? (d - half) : d;
      float c_val, s_val;
      rope_cos_sin_f64(pos, j, D, rope_theta, c_val, s_val);
      const float rot = is_hi ? (s_y[j + half] * c_val + s_y[j] * s_val)
                              : (s_y[j] * c_val - s_y[j + half] * s_val);
      k_cache[dst_off + d] = f32_to_bf16(rot);
    }
  } else if (d < D) {
    k_cache[dst_off + d] = f32_to_bf16(y_val);
  }
}

// ============================================================================
// 33-34. Dynamic Split-KV DFlash-2 Bidirectional TC Attention (fills 126 SMs!)
//        Grid: (Hkv=8, ceil(M/8)=2, num_splits=8) = 128 CTAs!
//        Dynamic eff_splits = clamp((total_vis + 127) / 128, 1, num_splits).
//        When eff_splits == 1, split 0 writes directly to `out` (zero merge!).
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void mg_dflash_bidir_attn_tc_split(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const int32_t* __restrict__ d_prefix_len,
    int M,
    int Hq,
    int Hkv,
    int D,
    int num_splits,
    float scale,
    int sliding_window,
    int kv_ring_len) {
  const int kvh = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * 8;
  const int split = static_cast<int>(blockIdx.z);
  if (kvh >= Hkv || m0 >= M || split >= num_splits || D != 128 || Hq != Hkv * 4 || M <= 0) return;

  const int prefix_raw = (d_prefix_len != nullptr) ? d_prefix_len[0] : 0;
  const int prefix_len = (prefix_raw > 0) ? prefix_raw : 0;
  const int m_last = (m0 + 7 < M) ? (m0 + 7) : (M - 1);

  int min_ctx = 0;
  if (sliding_window > 0) {
    const int sw_min = prefix_len + m0 + 1 - sliding_window;
    if (sw_min > min_ctx) min_ctx = sw_min;
  }
  if (kv_ring_len > 0) {
    const int ring_floor = prefix_len - kv_ring_len;
    if (ring_floor > min_ctx) min_ctx = ring_floor;
  }

  const int vis_ctx = (k_cache != nullptr && v_cache != nullptr && prefix_len > min_ctx)
                          ? (prefix_len - min_ctx)
                          : 0;
  const int vis_blk = (k_blk != nullptr && v_blk != nullptr) ? M : 0;
  const int total_vis = vis_ctx + vis_blk;

  int eff_splits = (total_vis + 255) >> 8;
  if (eff_splits < 1) eff_splits = 1;
  if (eff_splits > num_splits) eff_splits = num_splits;
  if (split >= eff_splits) return;

  const int chunk = (total_vis + eff_splits - 1) / eff_splits;
  const int s_begin = split * chunk;
  int s_end = s_begin + chunk;
  if (s_end > total_vis) s_end = total_vis;

  constexpr int BC = 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int wq = warp_id >> 2;
  const int wd = warp_id & 3;
  const int group = lane >> 2;
  const int tid_in_g = lane & 3;
  const int ld_mat = lane >> 3;
  const int ld_row = lane & 7;
  const bool direct_out = (eff_splits == 1);

  if (total_vis <= 0 || s_begin >= s_end) {
    for (int lm = 0; lm < 8; ++lm) {
      if (m0 + lm >= M) continue;
      for (int g = warp_id; g < 4; g += 8) {
        const int qh = kvh * 4 + g;
        if (direct_out) {
          const size_t out_row = (static_cast<size_t>(m0 + lm) * Hq + qh) * 128;
          for (int d = lane; d < 128; d += 32) out[out_row + d] = f32_to_bf16(0.0f);
        } else {
          const size_t s_idx =
              (static_cast<size_t>(m0 + lm) * Hq + qh) * static_cast<size_t>(num_splits) + split;
          if (lane == 0) { partial_m[s_idx] = -INFINITY; partial_l[s_idx] = 0.0f; }
          float* od = partial_o + s_idx * 128;
          for (int d = lane; d < 128; d += 32) od[d] = 0.0f;
        }
      }
    }
    return;
  }

  const float scale_log2e = scale * MG_LOG2E;
  __shared__ MgGqaPrefillSmem smem;

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 256 + tid;
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int lm = r >> 2;
    const int g = r & 3;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    if (m0 + lm < M) {
      const int qh = kvh * 4 + g;
      qv = __ldg(reinterpret_cast<const uint4*>(q + (static_cast<size_t>(m0 + lm) * Hq + qh) * 128) + c8);
    }
    *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = qv;
  }
  __syncthreads();

  uint32_t q_frag[2][4];
  {
    const int a_row = wq * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int a_c8 = wd * 4 + kt * 2 + (ld_mat >> 1);
      mg_ldmatrix_x4(
          q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
          mg_smem_u32(&smem.sh_kv[a_row * 128 + mg_swz128_bf16_c8(a_row, a_c8) * 8]));
    }
  }
  __syncthreads();

  float o_acc[4][4] = {{0}};
  float m_i0 = -INFINITY, m_i1 = -INFINITY, l_i0 = 0.0f, l_i1 = 0.0f;

  int sw_max_floor = 0;
  if (sliding_window > 0) {
    const int sf = prefix_len + m_last + 1 - sliding_window;
    if (sf > sw_max_floor) sw_max_floor = sf;
  }

  for (int idx0 = s_begin; idx0 < s_end; idx0 += BC) {
    const int tile_n = (s_end - idx0 < BC) ? (s_end - idx0) : BC;
    const bool full_valid = (tile_n == BC) && (idx0 >= vis_ctx || (min_ctx + idx0) >= sw_max_floor);

#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int i = it * 256 + tid;
      const int r = i >> 4, c8 = i & 15;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      if (r < tile_n) {
        const int kidx = idx0 + r;
        const __nv_bfloat16* k_row = (kidx < vis_ctx)
            ? (k_cache + (static_cast<size_t>((kv_ring_len > 0) ? wrap_ring_pos(min_ctx + kidx, kv_ring_len) : (min_ctx + kidx)) * Hkv + kvh) * 128)
            : (k_blk + (static_cast<size_t>(kidx - vis_ctx) * Hkv + kvh) * 128);
        kv = __ldg(reinterpret_cast<const uint4*>(k_row) + c8);
      }
      *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = kv;
    }
    __syncthreads();

    float s_acc[4][4] = {{0}};
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int b_c8 = wd * 4 + kt * 2 + (ld_mat & 1);
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int b_row = np * 16 + (ld_mat >> 1) * 8 + ld_row;
        uint32_t b0_0, b1_0, b0_1, b1_1;
        mg_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
            mg_smem_u32(&smem.sh_kv[b_row * 128 + mg_swz128_bf16_c8(b_row, b_c8) * 8]));
        mg_mma_m16n8k16_bf16(s_acc[np * 2 + 0], q_frag[kt], b0_0, b1_0);
        mg_mma_m16n8k16_bf16(s_acc[np * 2 + 1], q_frag[kt], b0_1, b1_1);
      }
    }

    if (wd > 0) {
      float* s_dst = smem.sh_s[wq][wd - 1];
      const int lr0 = group, lr1 = group + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int sc = (nt ^ (lr0 & 3)) * 8 + tid_in_g * 2;
        *reinterpret_cast<float2*>(&s_dst[lr0 * BC + sc]) = make_float2(s_acc[nt][0], s_acc[nt][1]);
        *reinterpret_cast<float2*>(&s_dst[lr1 * BC + sc]) = make_float2(s_acc[nt][2], s_acc[nt][3]);
      }
    }
    __syncthreads();

    if (wd == 0) {
      const int lr0 = group, lr1 = group + 8;
      const int r0 = wq * 16 + lr0, r1 = wq * 16 + lr1;
      const int q_pos0 = prefix_len + m0 + (r0 >> 2);
      const int q_pos1 = prefix_len + m0 + (r1 >> 2);
      int k_lo0 = 0, k_lo1 = 0;
      if (sliding_window > 0) {
        const int sw0 = q_pos0 + 1 - sliding_window;
        const int sw1 = q_pos1 + 1 - sliding_window;
        if (sw0 > k_lo0) k_lo0 = sw0;
        if (sw1 > k_lo1) k_lo1 = sw1;
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int sc = (nt ^ (lr0 & 3)) * 8 + tid_in_g * 2;
#pragma unroll
        for (int slot = 0; slot < 3; ++slot) {
          const float2 p0 = *reinterpret_cast<const float2*>(&smem.sh_s[wq][slot][lr0 * BC + sc]);
          const float2 p1 = *reinterpret_cast<const float2*>(&smem.sh_s[wq][slot][lr1 * BC + sc]);
          s_acc[nt][0] += p0.x; s_acc[nt][1] += p0.y;
          s_acc[nt][2] += p1.x; s_acc[nt][3] += p1.y;
        }
        if (full_valid) {
          s_acc[nt][0] *= scale_log2e; s_acc[nt][1] *= scale_log2e;
          s_acc[nt][2] *= scale_log2e; s_acc[nt][3] *= scale_log2e;
        } else {
          const int col0 = nt * 8 + tid_in_g * 2, col1 = col0 + 1;
          const int kidx0 = idx0 + col0, kidx1 = idx0 + col1;
          const bool ok00 = (col0 < tile_n) && (kidx0 >= vis_ctx || (min_ctx + kidx0) >= k_lo0);
          const bool ok01 = (col1 < tile_n) && (kidx1 >= vis_ctx || (min_ctx + kidx1) >= k_lo0);
          const bool ok10 = (col0 < tile_n) && (kidx0 >= vis_ctx || (min_ctx + kidx0) >= k_lo1);
          const bool ok11 = (col1 < tile_n) && (kidx1 >= vis_ctx || (min_ctx + kidx1) >= k_lo1);
          s_acc[nt][0] = ok00 ? (s_acc[nt][0] * scale_log2e) : -INFINITY;
          s_acc[nt][1] = ok01 ? (s_acc[nt][1] * scale_log2e) : -INFINITY;
          s_acc[nt][2] = ok10 ? (s_acc[nt][2] * scale_log2e) : -INFINITY;
          s_acc[nt][3] = ok11 ? (s_acc[nt][3] * scale_log2e) : -INFINITY;
        }
      }
      float rm0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                        fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
      float rm1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                        fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

      const float m_new0 = fmaxf(m_i0, rm0), m_new1 = fmaxf(m_i1, rm1);
      auto ex2_f = [](float x) -> float {
        float y;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
      };
      const float alpha0 = (m_i0 > -1e30f && m_new0 > -1e30f) ? ex2_f(m_i0 - m_new0) : 0.0f;
      const float alpha1 = (m_i1 > -1e30f && m_new1 > -1e30f) ? ex2_f(m_i1 - m_new1) : 0.0f;
      const float m_sub0 = (m_new0 > -1e30f) ? m_new0 : 0.0f;
      const float m_sub1 = (m_new1 > -1e30f) ? m_new1 : 0.0f;
      float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float p00 = (s_acc[nt][0] > -1e30f) ? ex2_f(s_acc[nt][0] - m_sub0) : 0.0f;
        const float p01 = (s_acc[nt][1] > -1e30f) ? ex2_f(s_acc[nt][1] - m_sub0) : 0.0f;
        const float p10 = (s_acc[nt][2] > -1e30f) ? ex2_f(s_acc[nt][2] - m_sub1) : 0.0f;
        const float p11 = (s_acc[nt][3] > -1e30f) ? ex2_f(s_acc[nt][3] - m_sub1) : 0.0f;
        ps0 += p00 + p01; ps1 += p10 + p11;
        const int pc0 = mg_swz32_bf16_c8(r0, nt) * 8 + tid_in_g * 2;
        const int pc1 = mg_swz32_bf16_c8(r1, nt) * 8 + tid_in_g * 2;
        *reinterpret_cast<__nv_bfloat162*>(&smem.sh_p[r0 * BC + pc0]) = __floats2bfloat162_rn(p00, p01);
        *reinterpret_cast<__nv_bfloat162*>(&smem.sh_p[r1 * BC + pc1]) = __floats2bfloat162_rn(p10, p11);
      }
      ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1); ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
      ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1); ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
      l_i0 = fmaf(l_i0, alpha0, ps0); l_i1 = fmaf(l_i1, alpha1, ps1);
      m_i0 = m_new0; m_i1 = m_new1;
      if (tid_in_g == 0) { smem.sh_alpha[r0] = alpha0; smem.sh_alpha[r1] = alpha1; }
    } else {
      const int v_warp = wq * 3 + (wd - 1);
      const int v_tid = v_warp * 32 + lane;
      for (int i = v_tid; i < 512; i += 192) {
        const int r = i >> 4, c8 = i & 15;
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (r < tile_n) {
          const int kidx = idx0 + r;
          const __nv_bfloat16* v_row = (kidx < vis_ctx)
              ? (v_cache + (static_cast<size_t>((kv_ring_len > 0) ? wrap_ring_pos(min_ctx + kidx, kv_ring_len) : (min_ctx + kidx)) * Hkv + kvh) * 128)
              : (v_blk + (static_cast<size_t>(kidx - vis_ctx) * Hkv + kvh) * 128);
          vv = __ldg(reinterpret_cast<const uint4*>(v_row) + c8);
        }
        *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = vv;
      }
    }
    __syncthreads();

    {
      const float a0 = smem.sh_alpha[wq * 16 + group];
      const float a1 = smem.sh_alpha[wq * 16 + group + 8];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        o_acc[nt][0] *= a0; o_acc[nt][1] *= a0;
        o_acc[nt][2] *= a1; o_acc[nt][3] *= a1;
      }
    }
    const int p_row = wq * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int p_c8 = kt * 2 + (ld_mat >> 1);
      uint32_t a_f[4];
      mg_ldmatrix_x4(a_f[0], a_f[1], a_f[2], a_f[3],
          mg_smem_u32(&smem.sh_p[p_row * BC + mg_swz32_bf16_c8(p_row, p_c8) * 8]));
      const int v_row = kt * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int v_c8 = wd * 4 + np * 2 + (ld_mat >> 1);
        uint32_t b0_0, b1_0, b0_1, b1_1;
        mg_ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1,
            mg_smem_u32(&smem.sh_kv[v_row * 128 + mg_swz128_bf16_c8(v_row, v_c8) * 8]));
        mg_mma_m16n8k16_bf16(o_acc[np * 2 + 0], a_f, b0_0, b1_0);
        mg_mma_m16n8k16_bf16(o_acc[np * 2 + 1], a_f, b0_1, b1_1);
      }
    }
    __syncthreads();
  }

  if (direct_out) {
    if (wd == 0 && tid_in_g == 0) {
      smem.sh_inv_l[wq * 16 + group] = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
      smem.sh_inv_l[wq * 16 + group + 8] = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
    }
    __syncthreads();
    {
      const int r0 = wq * 16 + group, r1 = r0 + 8;
      const float inv_l0 = smem.sh_inv_l[r0], inv_l1 = smem.sh_inv_l[r1];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c8 = wd * 4 + nt;
        const int sc0 = mg_swz128_bf16_c8(r0, c8) * 8 + tid_in_g * 2;
        const int sc1 = mg_swz128_bf16_c8(r1, c8) * 8 + tid_in_g * 2;
        *reinterpret_cast<uint32_t*>(&smem.sh_kv[r0 * 128 + sc0]) =
            pack_bf16x2_rn(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
        *reinterpret_cast<uint32_t*>(&smem.sh_kv[r1 * 128 + sc1]) =
            pack_bf16x2_rn(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tid;
      const int r = idx >> 4, c8 = idx & 15, lm = r >> 2, g = r & 3;
      if (m0 + lm < M) {
        const int qh = kvh * 4 + g;
        const size_t out_row = (static_cast<size_t>(m0 + lm) * Hq + qh) * 128;
        *reinterpret_cast<uint4*>(out + out_row + c8 * 8) =
            *reinterpret_cast<const uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]);
      }
    }
  } else {
    const int r0 = wq * 16 + group, r1 = r0 + 8;
    const int tm0 = m0 + (r0 >> 2), g0 = r0 & 3;
    const int tm1 = m0 + (r1 >> 2), g1 = r1 & 3;
    const int d_col0 = wd * 32 + tid_in_g * 2;
    if (tm0 < M) {
      const size_t s_idx0 =
          (static_cast<size_t>(tm0) * Hq + (kvh * 4 + g0)) * static_cast<size_t>(num_splits) + split;
      if (wd == 0 && tid_in_g == 0) {
        partial_m[s_idx0] = (m_i0 > -1e30f) ? (m_i0 * MG_LN2) : -INFINITY;
        partial_l[s_idx0] = l_i0;
      }
      float* od = partial_o + s_idx0 * 128 + d_col0;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) *reinterpret_cast<float2*>(od + nt * 8) = make_float2(o_acc[nt][0], o_acc[nt][1]);
    }
    if (tm1 < M) {
      const size_t s_idx1 =
          (static_cast<size_t>(tm1) * Hq + (kvh * 4 + g1)) * static_cast<size_t>(num_splits) + split;
      if (wd == 0 && tid_in_g == 0) {
        partial_m[s_idx1] = (m_i1 > -1e30f) ? (m_i1 * MG_LN2) : -INFINITY;
        partial_l[s_idx1] = l_i1;
      }
      float* od = partial_o + s_idx1 * 128 + d_col0;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) *reinterpret_cast<float2*>(od + nt * 8) = make_float2(o_acc[nt][2], o_acc[nt][3]);
    }
  }
}

extern "C" __global__ __launch_bounds__(128)
void mg_dflash_bidir_attn_merge(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_prefix_len,
    int M,
    int Hq,
    int D,
    int num_splits,
    int sliding_window,
    int kv_ring_len) {
  const int qh = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (qh >= Hq || m >= M || d >= D) return;

  const int prefix_raw = (d_prefix_len != nullptr) ? d_prefix_len[0] : 0;
  const int prefix_len = (prefix_raw > 0) ? prefix_raw : 0;
  const int m0 = (m / 8) * 8;
  int min_ctx = 0;
  if (sliding_window > 0) {
    const int sw_min = prefix_len + m0 + 1 - sliding_window;
    if (sw_min > min_ctx) min_ctx = sw_min;
  }
  if (kv_ring_len > 0) {
    const int ring_floor = prefix_len - kv_ring_len;
    if (ring_floor > min_ctx) min_ctx = ring_floor;
  }
  const int vis_ctx = (prefix_len > min_ctx) ? (prefix_len - min_ctx) : 0;
  const int total_vis = vis_ctx + M;
  int eff_splits = (total_vis + 255) >> 8;
  if (eff_splits < 1) eff_splits = 1;
  if (eff_splits > num_splits) eff_splits = num_splits;
  if (eff_splits == 1) return;  // split 0 already wrote directly to `out`!

  const size_t head_base = static_cast<size_t>(m) * Hq + qh;
  const size_t split_base = head_base * static_cast<size_t>(num_splits);
  const float* m_row = partial_m + split_base;
  const float* l_row = partial_l + split_base;

  float m_global = -INFINITY;
  for (int s = 0; s < eff_splits; ++s) {
    if (l_row[s] > 0.0f && m_row[s] > m_global) m_global = m_row[s];
  }
  const size_t out_idx = head_base * D + d;
  if (m_global == -INFINITY) {
    out[out_idx] = f32_to_bf16(0.0f);
    return;
  }
  const float* o_col = partial_o + split_base * D + d;
  float denom = 0.0f, acc = 0.0f;
  for (int s = 0; s < eff_splits; ++s) {
    const float ls = l_row[s], ms = m_row[s];
    if (ls > 0.0f && ms > -INFINITY) {
      float w;
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(w) : "f"((ms - m_global) * MG_LOG2E));
      denom = fmaf(w, ls, denom);
      acc = fmaf(w, o_col[static_cast<size_t>(s) * D], acc);
    }
  }
  out[out_idx] = f32_to_bf16((denom > 0.0f) ? (acc / denom) : 0.0f);
}

// ============================================================================
// 35-36. Dynamic Split-KV Target GQA Decode TC (`eff_splits` adaptive!)
//        Eliminates 63-split merge overhead at short/medium contexts while
//        keeping full 126-SM parallelism at long context (`16K..262K`).
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void mg_gqa_gated_decode_tc_v2(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const int32_t* __restrict__ d_pos,
    int M,
    int Hq,
    int Hkv,
    int D,
    int num_splits,
    float scale,
    int sliding_window,
    int kv_ring_len) {
  const int kvh = static_cast<int>(blockIdx.x);
  const int split = static_cast<int>(blockIdx.y);
  const int m0 = static_cast<int>(blockIdx.z) * 2;
  if (kvh >= Hkv || split >= num_splits || m0 >= M || D != 128 || Hq != Hkv * 16 || num_splits <= 0) {
    return;
  }

  const int base_pos = (d_pos != nullptr) ? d_pos[0] : 0;
  const int m1 = (m0 + 1 < M) ? (m0 + 1) : m0;
  const int q_pos_min = base_pos + m0;
  const int q_pos_max = base_pos + m1;
  const int k_end_all = (q_pos_max + 1 > 0) ? (q_pos_max + 1) : 0;

  int k_start_all = 0;
  if (sliding_window > 0) {
    const int sw_start = q_pos_min + 1 - sliding_window;
    if (sw_start > k_start_all) k_start_all = sw_start;
  }
  if (kv_ring_len > 0) {
    const int ring_floor = k_end_all - kv_ring_len;
    if (ring_floor > k_start_all) k_start_all = ring_floor;
  }

  const int total_keys = (k_end_all > k_start_all) ? (k_end_all - k_start_all) : 0;
  // Adaptive split count: 1 split per 256 keys (avoids tiny splits & merge overhead at short ctx!)
  int eff_splits = (total_keys + 255) >> 8;
  if (eff_splits < 1) eff_splits = 1;
  if (eff_splits > num_splits) eff_splits = num_splits;
  if (split >= eff_splits) return;

  const int chunk = (total_keys + eff_splits - 1) / eff_splits;
  const int s_begin = k_start_all + split * chunk;
  int s_end = s_begin + chunk;
  if (s_end > k_end_all) s_end = k_end_all;

  constexpr int BC = 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int wq = warp_id >> 2;
  const int wd = warp_id & 3;
  const int group = lane >> 2;
  const int tid_in_g = lane & 3;
  const int ld_mat = lane >> 3;
  const int ld_row = lane & 7;
  const bool direct_out = (eff_splits == 1 && out != nullptr);

  if (total_keys <= 0 || s_begin >= s_end) {
    for (int lm = 0; lm < 2; ++lm) {
      const int tm = m0 + lm;
      if (tm >= M) continue;
      for (int g = warp_id; g < 16; g += 8) {
        const int qh = kvh * 16 + g;
        if (direct_out) {
          const size_t out_row = (static_cast<size_t>(tm) * Hq + qh) * 128;
          for (int d = lane; d < 128; d += 32) out[out_row + d] = f32_to_bf16(0.0f);
        } else {
          const size_t s_idx =
              (static_cast<size_t>(tm) * Hq + qh) * static_cast<size_t>(num_splits) + split;
          if (lane == 0) { partial_m[s_idx] = -INFINITY; partial_l[s_idx] = 0.0f; }
          float* od = partial_o + s_idx * 128;
          for (int d = lane; d < 128; d += 32) od[d] = 0.0f;
        }
      }
    }
    return;
  }

  const float scale_log2e = scale * MG_LOG2E;
  __shared__ MgGqaPrefillSmem smem;

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 256 + tid;
    const int r = idx >> 4, c8 = idx & 15, lm = r >> 4, g = r & 15;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    if (m0 + lm < M) {
      const int qh = kvh * 16 + g;
      qv = __ldg(reinterpret_cast<const uint4*>(q + (static_cast<size_t>(m0 + lm) * Hq + qh) * 128) + c8);
    }
    *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = qv;
  }
  __syncthreads();

  uint32_t q_frag[2][4];
  {
    const int a_row = wq * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int a_c8 = wd * 4 + kt * 2 + (ld_mat >> 1);
      mg_ldmatrix_x4(q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
          mg_smem_u32(&smem.sh_kv[a_row * 128 + mg_swz128_bf16_c8(a_row, a_c8) * 8]));
    }
  }
  __syncthreads();

  float o_acc[4][4] = {{0}};
  float m_i0 = -INFINITY, m_i1 = -INFINITY, l_i0 = 0.0f, l_i1 = 0.0f;

  const int my_q_pos = base_pos + m0 + wq;
  int my_k_lo = 0;
  if (sliding_window > 0) {
    const int sw = my_q_pos + 1 - sliding_window;
    if (sw > my_k_lo) my_k_lo = sw;
  }
  if (kv_ring_len > 0) {
    const int rf = k_end_all - kv_ring_len;
    if (rf > my_k_lo) my_k_lo = rf;
  }
  int k_lo_max = 0;
  if (sliding_window > 0) {
    const int sw_max = q_pos_max + 1 - sliding_window;
    if (sw_max > k_lo_max) k_lo_max = sw_max;
  }

  for (int k0 = s_begin; k0 < s_end; k0 += BC) {
    const int tile_n = (s_end - k0 < BC) ? (s_end - k0) : BC;
    const bool full_valid = (tile_n == BC) && (k0 + BC - 1 <= q_pos_min) && (k0 >= k_lo_max);

#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tid;
      const int r = idx >> 4, c8 = idx & 15;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      if (r < tile_n) {
        const int k_pos = k0 + r;
        const int slot = (kv_ring_len > 0) ? wrap_ring_pos(k_pos, kv_ring_len) : k_pos;
        kv = __ldg(reinterpret_cast<const uint4*>(k_cache + (static_cast<size_t>(slot) * Hkv + kvh) * 128) + c8);
      }
      *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = kv;
    }
    __syncthreads();

    float s_acc[4][4] = {{0}};
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int b_c8 = wd * 4 + kt * 2 + (ld_mat & 1);
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int b_row = np * 16 + (ld_mat >> 1) * 8 + ld_row;
        uint32_t b0_0, b1_0, b0_1, b1_1;
        mg_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
            mg_smem_u32(&smem.sh_kv[b_row * 128 + mg_swz128_bf16_c8(b_row, b_c8) * 8]));
        mg_mma_m16n8k16_bf16(s_acc[np * 2 + 0], q_frag[kt], b0_0, b1_0);
        mg_mma_m16n8k16_bf16(s_acc[np * 2 + 1], q_frag[kt], b0_1, b1_1);
      }
    }
    if (wd > 0) {
      float* s_dst = smem.sh_s[wq][wd - 1];
      const int lr0 = group, lr1 = group + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int sc = (nt ^ (lr0 & 3)) * 8 + tid_in_g * 2;
        *reinterpret_cast<float2*>(&s_dst[lr0 * BC + sc]) = make_float2(s_acc[nt][0], s_acc[nt][1]);
        *reinterpret_cast<float2*>(&s_dst[lr1 * BC + sc]) = make_float2(s_acc[nt][2], s_acc[nt][3]);
      }
    }
    __syncthreads();

    if (wd == 0) {
      const int lr0 = group, lr1 = group + 8;
      const int r0 = wq * 16 + lr0, r1 = wq * 16 + lr1;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int sc = (nt ^ (lr0 & 3)) * 8 + tid_in_g * 2;
#pragma unroll
        for (int slot = 0; slot < 3; ++slot) {
          const float2 p0 = *reinterpret_cast<const float2*>(&smem.sh_s[wq][slot][lr0 * BC + sc]);
          const float2 p1 = *reinterpret_cast<const float2*>(&smem.sh_s[wq][slot][lr1 * BC + sc]);
          s_acc[nt][0] += p0.x; s_acc[nt][1] += p0.y;
          s_acc[nt][2] += p1.x; s_acc[nt][3] += p1.y;
        }
        if (full_valid) {
          s_acc[nt][0] *= scale_log2e; s_acc[nt][1] *= scale_log2e;
          s_acc[nt][2] *= scale_log2e; s_acc[nt][3] *= scale_log2e;
        } else {
          const int col0 = nt * 8 + tid_in_g * 2, col1 = col0 + 1;
          const int kpos0 = k0 + col0, kpos1 = k0 + col1;
          const bool ok0 = (col0 < tile_n && kpos0 <= my_q_pos && kpos0 >= my_k_lo);
          const bool ok1 = (col1 < tile_n && kpos1 <= my_q_pos && kpos1 >= my_k_lo);
          s_acc[nt][0] = ok0 ? (s_acc[nt][0] * scale_log2e) : -INFINITY;
          s_acc[nt][1] = ok1 ? (s_acc[nt][1] * scale_log2e) : -INFINITY;
          s_acc[nt][2] = ok0 ? (s_acc[nt][2] * scale_log2e) : -INFINITY;
          s_acc[nt][3] = ok1 ? (s_acc[nt][3] * scale_log2e) : -INFINITY;
        }
      }
      float rm0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                        fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
      float rm1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                        fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
      const float m_new0 = fmaxf(m_i0, rm0), m_new1 = fmaxf(m_i1, rm1);
      auto ex2_f = [](float x) -> float {
        float y;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
      };
      const float alpha0 = (m_i0 > -1e30f && m_new0 > -1e30f) ? ex2_f(m_i0 - m_new0) : 0.0f;
      const float alpha1 = (m_i1 > -1e30f && m_new1 > -1e30f) ? ex2_f(m_i1 - m_new1) : 0.0f;
      const float m_sub0 = (m_new0 > -1e30f) ? m_new0 : 0.0f;
      const float m_sub1 = (m_new1 > -1e30f) ? m_new1 : 0.0f;
      float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float p00 = (s_acc[nt][0] > -1e30f) ? ex2_f(s_acc[nt][0] - m_sub0) : 0.0f;
        const float p01 = (s_acc[nt][1] > -1e30f) ? ex2_f(s_acc[nt][1] - m_sub0) : 0.0f;
        const float p10 = (s_acc[nt][2] > -1e30f) ? ex2_f(s_acc[nt][2] - m_sub1) : 0.0f;
        const float p11 = (s_acc[nt][3] > -1e30f) ? ex2_f(s_acc[nt][3] - m_sub1) : 0.0f;
        ps0 += p00 + p01; ps1 += p10 + p11;
        const int pc0 = mg_swz32_bf16_c8(r0, nt) * 8 + tid_in_g * 2;
        const int pc1 = mg_swz32_bf16_c8(r1, nt) * 8 + tid_in_g * 2;
        *reinterpret_cast<__nv_bfloat162*>(&smem.sh_p[r0 * BC + pc0]) = __floats2bfloat162_rn(p00, p01);
        *reinterpret_cast<__nv_bfloat162*>(&smem.sh_p[r1 * BC + pc1]) = __floats2bfloat162_rn(p10, p11);
      }
      ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1); ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
      ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1); ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
      l_i0 = fmaf(l_i0, alpha0, ps0); l_i1 = fmaf(l_i1, alpha1, ps1);
      m_i0 = m_new0; m_i1 = m_new1;
      if (tid_in_g == 0) { smem.sh_alpha[r0] = alpha0; smem.sh_alpha[r1] = alpha1; }
    } else {
      const int v_warp = wq * 3 + (wd - 1);
      const int v_tid = v_warp * 32 + lane;
      for (int idx = v_tid; idx < 512; idx += 192) {
        const int r = idx >> 4, c8 = idx & 15;
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (r < tile_n) {
          const int k_pos = k0 + r;
          const int slot = (kv_ring_len > 0) ? wrap_ring_pos(k_pos, kv_ring_len) : k_pos;
          vv = __ldg(reinterpret_cast<const uint4*>(v_cache + (static_cast<size_t>(slot) * Hkv + kvh) * 128) + c8);
        }
        *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = vv;
      }
    }
    __syncthreads();

    {
      const float a0 = smem.sh_alpha[wq * 16 + group];
      const float a1 = smem.sh_alpha[wq * 16 + group + 8];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        o_acc[nt][0] *= a0; o_acc[nt][1] *= a0;
        o_acc[nt][2] *= a1; o_acc[nt][3] *= a1;
      }
    }
    const int p_row = wq * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int p_c8 = kt * 2 + (ld_mat >> 1);
      uint32_t a_f[4];
      mg_ldmatrix_x4(a_f[0], a_f[1], a_f[2], a_f[3],
          mg_smem_u32(&smem.sh_p[p_row * BC + mg_swz32_bf16_c8(p_row, p_c8) * 8]));
      const int v_row = kt * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int v_c8 = wd * 4 + np * 2 + (ld_mat >> 1);
        uint32_t b0_0, b1_0, b0_1, b1_1;
        mg_ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1,
            mg_smem_u32(&smem.sh_kv[v_row * 128 + mg_swz128_bf16_c8(v_row, v_c8) * 8]));
        mg_mma_m16n8k16_bf16(o_acc[np * 2 + 0], a_f, b0_0, b1_0);
        mg_mma_m16n8k16_bf16(o_acc[np * 2 + 1], a_f, b0_1, b1_1);
      }
    }
    __syncthreads();
  }

  if (direct_out) {
    if (wd == 0 && tid_in_g == 0) {
      smem.sh_inv_l[wq * 16 + group] = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
      smem.sh_inv_l[wq * 16 + group + 8] = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
    }
    if (gate != nullptr) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = it * 256 + tid;
        const int r = idx >> 4, c8 = idx & 15, lm = r >> 4, g = r & 15;
        uint4 gv = make_uint4(0u, 0u, 0u, 0u);
        if (m0 + lm < M) {
          const int qh = kvh * 16 + g;
          gv = __ldg(reinterpret_cast<const uint4*>(gate + (static_cast<size_t>(m0 + lm) * Hq + qh) * 128) + c8);
        }
        *reinterpret_cast<uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]) = gv;
      }
    }
    __syncthreads();
    {
      const int r0 = wq * 16 + group, r1 = r0 + 8;
      const float inv_l0 = smem.sh_inv_l[r0], inv_l1 = smem.sh_inv_l[r1];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c8 = wd * 4 + nt;
        const int sc0 = mg_swz128_bf16_c8(r0, c8) * 8 + tid_in_g * 2;
        const int sc1 = mg_swz128_bf16_c8(r1, c8) * 8 + tid_in_g * 2;
        float v00 = o_acc[nt][0] * inv_l0, v01 = o_acc[nt][1] * inv_l0;
        float v10 = o_acc[nt][2] * inv_l1, v11 = o_acc[nt][3] * inv_l1;
        if (gate != nullptr) {
          const uint32_t gp0 = *reinterpret_cast<const uint32_t*>(&smem.sh_kv[r0 * 128 + sc0]);
          const uint32_t gp1 = *reinterpret_cast<const uint32_t*>(&smem.sh_kv[r1 * 128 + sc1]);
          v00 *= sigmoid_f32(bf16_lo_f32(gp0)); v01 *= sigmoid_f32(bf16_hi_f32(gp0));
          v10 *= sigmoid_f32(bf16_lo_f32(gp1)); v11 *= sigmoid_f32(bf16_hi_f32(gp1));
        }
        *reinterpret_cast<uint32_t*>(&smem.sh_kv[r0 * 128 + sc0]) = pack_bf16x2_rn(v00, v01);
        *reinterpret_cast<uint32_t*>(&smem.sh_kv[r1 * 128 + sc1]) = pack_bf16x2_rn(v10, v11);
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tid;
      const int r = idx >> 4, c8 = idx & 15, lm = r >> 4, g = r & 15;
      if (m0 + lm < M) {
        const int qh = kvh * 16 + g;
        *reinterpret_cast<uint4*>(out + (static_cast<size_t>(m0 + lm) * Hq + qh) * 128 + c8 * 8) =
            *reinterpret_cast<const uint4*>(&smem.sh_kv[r * 128 + mg_swz128_bf16_c8(r, c8) * 8]);
      }
    }
  } else {
    const int tm = m0 + wq;
    if (tm < M) {
      const int qh0 = kvh * 16 + group, qh1 = qh0 + 8;
      const size_t s_idx0 = (static_cast<size_t>(tm) * Hq + qh0) * static_cast<size_t>(num_splits) + split;
      const size_t s_idx1 = (static_cast<size_t>(tm) * Hq + qh1) * static_cast<size_t>(num_splits) + split;
      if (wd == 0 && tid_in_g == 0) {
        partial_m[s_idx0] = (m_i0 > -1e30f) ? (m_i0 * MG_LN2) : -INFINITY;
        partial_l[s_idx0] = l_i0;
        partial_m[s_idx1] = (m_i1 > -1e30f) ? (m_i1 * MG_LN2) : -INFINITY;
        partial_l[s_idx1] = l_i1;
      }
      const int d_col0 = wd * 32 + tid_in_g * 2;
      float* od0 = partial_o + s_idx0 * 128 + d_col0;
      float* od1 = partial_o + s_idx1 * 128 + d_col0;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        *reinterpret_cast<float2*>(od0 + nt * 8) = make_float2(o_acc[nt][0], o_acc[nt][1]);
        *reinterpret_cast<float2*>(od1 + nt * 8) = make_float2(o_acc[nt][2], o_acc[nt][3]);
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(128)
void mg_gqa_gated_decode_merge_v2(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int M,
    int Hq,
    int D,
    int num_splits,
    int sliding_window,
    int kv_ring_len) {
  const int qh = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (qh >= Hq || m >= M || d >= D) return;

  const int base_pos = (d_pos != nullptr) ? d_pos[0] : 0;
  const int m0 = (m / 2) * 2;
  const int m1 = (m0 + 1 < M) ? (m0 + 1) : m0;
  const int q_pos_min = base_pos + m0;
  const int q_pos_max = base_pos + m1;
  const int k_end_all = (q_pos_max + 1 > 0) ? (q_pos_max + 1) : 0;
  int k_start_all = 0;
  if (sliding_window > 0) {
    const int sw_start = q_pos_min + 1 - sliding_window;
    if (sw_start > k_start_all) k_start_all = sw_start;
  }
  if (kv_ring_len > 0) {
    const int ring_floor = k_end_all - kv_ring_len;
    if (ring_floor > k_start_all) k_start_all = ring_floor;
  }
  const int total_keys = (k_end_all > k_start_all) ? (k_end_all - k_start_all) : 0;
  int eff_splits = (total_keys + 255) >> 8;
  if (eff_splits < 1) eff_splits = 1;
  if (eff_splits > num_splits) eff_splits = num_splits;
  if (eff_splits == 1) return;  // split 0 already wrote gated BF16 directly!

  const size_t head_base = static_cast<size_t>(m) * Hq + qh;
  const size_t split_base = head_base * static_cast<size_t>(num_splits);
  const float* m_row = partial_m + split_base;
  const float* l_row = partial_l + split_base;

  // Compute split rescaling weights ONCE in shared memory (eff_splits <= 64) instead of 128x expf!
  __shared__ float s_m[64];
  __shared__ float s_l[64];
  __shared__ float s_w[64];
  __shared__ float s_m_global;
  __shared__ float s_inv_denom;

  if (d < eff_splits) {
    s_m[d] = m_row[d];
    s_l[d] = l_row[d];
  }
  __syncthreads();

  if (d == 0) {
    float mg = -INFINITY;
    for (int s = 0; s < eff_splits; ++s) {
      if (s_l[s] > 0.0f && s_m[s] > mg) mg = s_m[s];
    }
    s_m_global = mg;
  }
  __syncthreads();

  const float m_global = s_m_global;
  const size_t out_idx = head_base * D + d;
  if (m_global == -INFINITY) {
    out[out_idx] = f32_to_bf16(0.0f);
    return;
  }
  if (d < eff_splits) {
    const float ls = s_l[d], ms = s_m[d];
    s_w[d] = (ls > 0.0f && ms > -INFINITY) ? mg_ex2_approx((ms - m_global) * MG_LOG2E) : 0.0f;
  }
  __syncthreads();

  if (d == 0) {
    float denom = 0.0f;
    for (int s = 0; s < eff_splits; ++s) {
      denom = fmaf(s_w[s], s_l[s], denom);
    }
    s_inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  }
  __syncthreads();

  const float* o_col = partial_o + split_base * D + d;
  float acc = 0.0f;
  for (int s = 0; s < eff_splits; ++s) {
    const float w = s_w[s];
    if (w > 0.0f) {
      acc = fmaf(w, o_col[static_cast<size_t>(s) * D], acc);
    }
  }
  const float o_val = acc * s_inv_denom;
  const float g_val = (gate != nullptr) ? sigmoid_f32(bf16_to_f32(gate[out_idx])) : 1.0f;
  out[out_idx] = f32_to_bf16(o_val * g_val);
}

// ============================================================================
// 37. mg_gqa_gated_prefill_v2
//     64x64 cp.async.cg zero-sh_p zero-D-split SM80 BF16 Tensor-Core FA2!
//     Wave 7: ex2.approx.ftz.f32 + FMA-scaled softmax + reversed causal head-grouped grid!
//     Grid: (Hq, ceil(M/64), 1), Block: (128, 1, 1) [4 Q-warps x 16 rows],
//     32 KiB static SMEM -> 2 CTAs/SM, 0 B stack, 0 B spills!
// ============================================================================
namespace {
__device__ __forceinline__ void mg_cp16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"(mg_smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void mg_cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void mg_cp_wait0() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
struct alignas(16) MgFa64Smem {
  __nv_bfloat16 k[64 * 128];  // 16,384 B
  __nv_bfloat16 v[64 * 128];  // 16,384 B
};  // 32,768 B <= 48 KiB
}  // namespace

extern "C" __global__ __launch_bounds__(128, 2)
void mg_gqa_gated_prefill_v2(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int pos_base,
    int M,
    int Hq,
    int Hkv,
    int D,
    float scale,
    int sliding_window,
    int kv_ring_len) {
  const int qh = static_cast<int>(blockIdx.x);
  const int t0 = static_cast<int>(gridDim.y - 1 - blockIdx.y) * 64;
  if (t0 >= M || qh >= Hq || D != 128 || Hq <= 0 || Hkv <= 0) return;

  const int group_sz = Hq / Hkv;
  const int kvh = qh / group_sz;
  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int tg = lane & 3;
  const int ld_mat = lane >> 3;
  const int ld_row = lane & 7;

  const int last_t = (t0 + 63 < M) ? (t0 + 63) : (M - 1);
  const int q_pos_min = pos_base + t0;
  const int q_pos_max = pos_base + last_t;
  const size_t q_stride = static_cast<size_t>(Hq) * 128;
  const size_t kv_stride = static_cast<size_t>(Hkv) * 128;

  if (q_pos_max < 0) {
    for (int it = 0; it < 8; ++it) {
      const int r = it * 8 + (tid >> 4);
      const int c8 = tid & 15;
      if (t0 + r < M) {
        *reinterpret_cast<uint4*>(out + static_cast<size_t>(t0 + r) * q_stride + static_cast<size_t>(qh) * 128 + c8 * 8) =
            make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }

  int k_min = 0;
  if (sliding_window > 0) {
    const int sw_min = q_pos_min + 1 - sliding_window;
    if (sw_min > k_min) k_min = sw_min;
  }
  const int k_max = q_pos_max;
  const float sc_log2e = scale * MG_LOG2E;

  __shared__ MgFa64Smem sm;

  // Stage Q[64, 128] into sm.k via cp.async.cg -> warp registers qf[8][4]
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int r = it * 8 + (tid >> 4);
    const int c8 = tid & 15;
    __nv_bfloat16* d = sm.k + r * 128 + mg_swz128_bf16_c8(r, c8) * 8;
    if (t0 + r < M) {
      mg_cp16(d, q + static_cast<size_t>(t0 + r) * q_stride + static_cast<size_t>(qh) * 128 + c8 * 8);
    } else {
      *reinterpret_cast<uint4*>(d) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  mg_cp_commit();
  mg_cp_wait0();
  __syncthreads();

  uint32_t qf[8][4];
  const int a_row = w * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    mg_ldmatrix_x4(qf[kt][0], qf[kt][1], qf[kt][2], qf[kt][3],
        mg_smem_u32(&sm.k[a_row * 128 + mg_swz128_bf16_c8(a_row, kt * 2 + (ld_mat >> 1)) * 8]));
  }
  __syncthreads();

  auto load_kv_tile = [&](const __nv_bfloat16* src, __nv_bfloat16* dst, int k0, int tile_n) {
    const int slot0 = (kv_ring_len > 0) ? wrap_ring_pos(k0, kv_ring_len) : k0;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = it * 8 + (tid >> 4);
      const int c8 = tid & 15;
      __nv_bfloat16* d = dst + r * 128 + mg_swz128_bf16_c8(r, c8) * 8;
      if (r < tile_n) {
        int slot = slot0 + r;
        if (kv_ring_len > 0 && slot >= kv_ring_len) slot -= kv_ring_len;
        mg_cp16(d, src + static_cast<size_t>(slot) * kv_stride + static_cast<size_t>(kvh) * 128 + c8 * 8);
      } else {
        *reinterpret_cast<uint4*>(d) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  const int first_n = (k_max - k_min + 1 < 64) ? (k_max - k_min + 1) : 64;
  load_kv_tile(k_cache, sm.k, k_min, first_n);
  mg_cp_commit();

  float o[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) { o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f; }
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

  const int r0 = t0 + w * 16 + group;
  const int r1 = r0 + 8;
  const int qp0 = pos_base + r0;
  const int qp1 = pos_base + r1;
  int klo0 = 0, klo1 = 0;
  if (sliding_window > 0) {
    if (qp0 + 1 - sliding_window > 0) klo0 = qp0 + 1 - sliding_window;
    if (qp1 + 1 - sliding_window > 0) klo1 = qp1 + 1 - sliding_window;
  }

  for (int k0 = k_min; k0 <= k_max; k0 += 64) {
    const int tile_n = (k_max - k0 + 1 < 64) ? (k_max - k0 + 1) : 64;
    const bool sw_full = (sliding_window <= 0) || (k0 >= q_pos_max + 1 - sliding_window);
    const bool full_valid = (tile_n == 64) && (k0 + 63 <= q_pos_min) && sw_full;

    mg_cp_wait0();
    __syncthreads();
    load_kv_tile(v_cache, sm.v, k0, tile_n);
    mg_cp_commit();

    float s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f; }
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        const int br = np * 16 + (ld_mat >> 1) * 8 + ld_row;
        uint32_t x0, x1, x2, x3;
        mg_ldmatrix_x4(x0, x1, x2, x3,
            mg_smem_u32(&sm.k[br * 128 + mg_swz128_bf16_c8(br, kt * 2 + (ld_mat & 1)) * 8]));
        mg_mma_m16n8k16_bf16(s[np * 2], qf[kt], x0, x1);
        mg_mma_m16n8k16_bf16(s[np * 2 + 1], qf[kt], x2, x3);
      }
    }

    float a = m0, c = m1;
    if (!full_valid) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col0 = nt * 8 + tg * 2, col1 = col0 + 1;
        const int kp0 = k0 + col0, kp1 = k0 + col1;
        if (!(col0 < tile_n && kp0 <= qp0 && kp0 >= klo0)) s[nt][0] = -INFINITY;
        if (!(col1 < tile_n && kp1 <= qp0 && kp1 >= klo0)) s[nt][1] = -INFINITY;
        if (!(col0 < tile_n && kp0 <= qp1 && kp0 >= klo1)) s[nt][2] = -INFINITY;
        if (!(col1 < tile_n && kp1 <= qp1 && kp1 >= klo1)) s[nt][3] = -INFINITY;
      }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      a = fmaxf(a, fmaxf(s[nt][0], s[nt][1]));
      c = fmaxf(c, fmaxf(s[nt][2], s[nt][3]));
    }
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    c = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    c = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 2));

    const float al0 = (m0 > -1e30f && a > -1e30f) ? mg_ex2_approx((m0 - a) * sc_log2e) : 0.0f;
    const float al1 = (m1 > -1e30f && c > -1e30f) ? mg_ex2_approx((m1 - c) * sc_log2e) : 0.0f;
    const float neg_a_sc = (a > -1e30f) ? (-a * sc_log2e) : 0.0f;
    const float neg_c_sc = (c > -1e30f) ? (-c * sc_log2e) : 0.0f;
    float p0 = 0.0f, p1 = 0.0f;
    uint32_t pf[4][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float w00 = mg_ex2_approx(fmaf(s[nt][0], sc_log2e, neg_a_sc));
      const float w01 = mg_ex2_approx(fmaf(s[nt][1], sc_log2e, neg_a_sc));
      const float w10 = mg_ex2_approx(fmaf(s[nt][2], sc_log2e, neg_c_sc));
      const float w11 = mg_ex2_approx(fmaf(s[nt][3], sc_log2e, neg_c_sc));
      p0 += w00 + w01;
      p1 += w10 + w11;
      pf[nt >> 1][(nt & 1) * 2] = pack_bf16x2_rn(w00, w01);
      pf[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16x2_rn(w10, w11);
    }
    p0 += __shfl_xor_sync(0xffffffffu, p0, 1); p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 1); p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
    l0 = fmaf(l0, al0, p0);
    l1 = fmaf(l1, al1, p1);
    m0 = a;
    m1 = c;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      o[nt][0] *= al0; o[nt][1] *= al0;
      o[nt][2] *= al1; o[nt][3] *= al1;
    }

    mg_cp_wait0();
    __syncthreads();
    if (k0 + 64 <= k_max) {
      const int next_n = (k_max - (k0 + 64) + 1 < 64) ? (k_max - (k0 + 64) + 1) : 64;
      load_kv_tile(k_cache, sm.k, k0 + 64, next_n);
    }
    mg_cp_commit();

#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int vr = kt * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t x0, x1, x2, x3;
        mg_ldmatrix_x4_trans(x0, x1, x2, x3,
            mg_smem_u32(&sm.v[vr * 128 + mg_swz128_bf16_c8(vr, np * 2 + (ld_mat >> 1)) * 8]));
        mg_mma_m16n8k16_bf16(o[np * 2], pf[kt], x0, x1);
        mg_mma_m16n8k16_bf16(o[np * 2 + 1], pf[kt], x2, x3);
      }
    }
  }
  mg_cp_wait0();

  const float i0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float i1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const size_t h_off = static_cast<size_t>(qh) * 128;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int c = nt * 8 + tg * 2;
    if (r0 < M) {
      float v0 = o[nt][0] * i0, v1 = o[nt][1] * i0;
      if (gate != nullptr) {
        const uint32_t gp = __ldg(reinterpret_cast<const uint32_t*>(
            gate + static_cast<size_t>(r0) * q_stride + h_off + c));
        v0 *= sigmoid_f32(bf16_lo_f32(gp));
        v1 *= sigmoid_f32(bf16_hi_f32(gp));
      }
      *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(r0) * q_stride + h_off + c) =
          pack_bf16x2_rn(v0, v1);
    }
    if (r1 < M) {
      float v0 = o[nt][2] * i1, v1 = o[nt][3] * i1;
      if (gate != nullptr) {
        const uint32_t gp = __ldg(reinterpret_cast<const uint32_t*>(
            gate + static_cast<size_t>(r1) * q_stride + h_off + c));
        v0 *= sigmoid_f32(bf16_lo_f32(gp));
        v1 *= sigmoid_f32(bf16_hi_f32(gp));
      }
      *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(r1) * q_stride + h_off + c) =
          pack_bf16x2_rn(v0, v1);
    }
  }
}

// ============================================================================
// 38-40. FA2-v3 GQA Decode TC (`cp.async.cg`, zero `sh_s`, zero `sh_p`,
//        zero D-split, 64 keys/split adaptive eff_splits):
//        - mg_gqa_gated_decode_tc_v3_m1  (4-warp in-CTA K-split for M=1)
//        - mg_gqa_gated_decode_tc_v3_m16 (1 token/warp = 4 tokens/CTA for M<=16)
//        - mg_gqa_gated_decode_merge_v3  (matching 64-key adaptive merge)
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 2)
void mg_gqa_gated_decode_tc_v3_m1(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const int32_t* __restrict__ d_pos,
    int Hq,
    int Hkv,
    int D,
    int num_splits,
    float scale,
    int sliding_window,
    int kv_ring_len) {
  const int kvh = static_cast<int>(blockIdx.x);
  const int split = static_cast<int>(blockIdx.y);
  if (kvh >= Hkv || split >= num_splits || D != 128 || Hq != Hkv * 16 || num_splits <= 0) return;

  const int q_pos = (d_pos != nullptr) ? d_pos[0] : 0;
  const int k_end_all = (q_pos + 1 > 0) ? (q_pos + 1) : 0;
  int k_start_all = 0;
  if (sliding_window > 0) {
    const int sw_start = q_pos + 1 - sliding_window;
    if (sw_start > k_start_all) k_start_all = sw_start;
  }
  if (kv_ring_len > 0) {
    const int rf = k_end_all - kv_ring_len;
    if (rf > k_start_all) k_start_all = rf;
  }
  const int total_keys = (k_end_all > k_start_all) ? (k_end_all - k_start_all) : 0;
  const int total_tiles = (total_keys + 63) >> 6;
  int eff_splits = total_tiles;
  if (eff_splits < 1) eff_splits = 1;
  if (eff_splits > num_splits) eff_splits = num_splits;
  if (split >= eff_splits) return;

  const int t_per = total_tiles / eff_splits;
  const int t_rem = total_tiles % eff_splits;
  const int t0_tile = split * t_per + ((split < t_rem) ? split : t_rem);
  const int n_tiles = t_per + ((split < t_rem) ? 1 : 0);
  const int s_begin = k_start_all + (t0_tile << 6);
  int s_end = s_begin + (n_tiles << 6);
  if (s_end > k_end_all) s_end = k_end_all;

  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int tg = lane & 3;
  const int ld_mat = lane >> 3;
  const int ld_row = lane & 7;
  const bool direct_out = (eff_splits == 1 && out != nullptr);

  if (total_keys <= 0 || s_begin >= s_end) {
    for (int g = 0; g < 16; ++g) {
      const int qh = kvh * 16 + g;
      if (direct_out) {
        out[static_cast<size_t>(qh) * 128 + tid] = f32_to_bf16(0.0f);
      } else {
        const size_t s_idx = static_cast<size_t>(qh) * static_cast<size_t>(num_splits) + split;
        if (tid == 0) { partial_m[s_idx] = -INFINITY; partial_l[s_idx] = 0.0f; }
        partial_o[s_idx * 128 + tid] = 0.0f;
      }
    }
    return;
  }

  const float sc_log2e = scale * MG_LOG2E;
  const size_t kv_stride = static_cast<size_t>(Hkv) * 128;
  __shared__ MgFa64Smem sm;
  __shared__ __nv_bfloat16 sh_q[16 * 128];
  __shared__ float sm_ml[2][4][16];
  __shared__ float sm_scale[4][16];
  __shared__ float sm_mg[16];
  __shared__ float sm_lg[16];

  auto load_kv_tile = [&](const __nv_bfloat16* src, __nv_bfloat16* dst, int k0, int tile_n) {
    const int slot0 = (kv_ring_len > 0) ? wrap_ring_pos(k0, kv_ring_len) : k0;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = it * 8 + (tid >> 4);
      const int c8 = tid & 15;
      __nv_bfloat16* d = dst + r * 128 + mg_swz128_bf16_c8(r, c8) * 8;
      if (r < tile_n) {
        int slot = slot0 + r;
        if (kv_ring_len > 0 && slot >= kv_ring_len) slot -= kv_ring_len;
        mg_cp16(d, src + static_cast<size_t>(slot) * kv_stride + static_cast<size_t>(kvh) * 128 + c8 * 8);
      } else {
        *reinterpret_cast<uint4*>(d) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  // Overlap Q[16, 128] (dedicated 4 KiB sh_q) with first K tile load into sm.k!
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int r = it * 8 + (tid >> 4);
    const int c8 = tid & 15;
    const int qh = kvh * 16 + r;
    mg_cp16(sh_q + r * 128 + mg_swz128_bf16_c8(r, c8) * 8,
            q + static_cast<size_t>(qh) * 128 + c8 * 8);
  }
  const int first_n = (s_end - s_begin < 64) ? (s_end - s_begin) : 64;
  load_kv_tile(k_cache, sm.k, s_begin, first_n);
  mg_cp_commit();
  mg_cp_wait0();
  __syncthreads();

  uint32_t qf[8][4];
  const int a_row = (ld_mat & 1) * 8 + ld_row;
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    mg_ldmatrix_x4(qf[kt][0], qf[kt][1], qf[kt][2], qf[kt][3],
        mg_smem_u32(&sh_q[a_row * 128 + mg_swz128_bf16_c8(a_row, kt * 2 + (ld_mat >> 1)) * 8]));
  }

  float o[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) { o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f; }
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

  for (int k0 = s_begin; k0 < s_end; k0 += 64) {
    const int tile_n = (s_end - k0 < 64) ? (s_end - k0) : 64;
    const int w_lo = w * 16;
    const int w_n = tile_n - w_lo;

    if (k0 > s_begin) {
      mg_cp_wait0();
      __syncthreads();
    }
    load_kv_tile(v_cache, sm.v, k0, tile_n);
    mg_cp_commit();

    float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    if (w_n > 0) {
      const int br = w_lo + (ld_mat >> 1) * 8 + ld_row;
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        uint32_t x0, x1, x2, x3;
        mg_ldmatrix_x4(x0, x1, x2, x3,
            mg_smem_u32(&sm.k[br * 128 + mg_swz128_bf16_c8(br, kt * 2 + (ld_mat & 1)) * 8]));
        mg_mma_m16n8k16_bf16(s[0], qf[kt], x0, x1);
        mg_mma_m16n8k16_bf16(s[1], qf[kt], x2, x3);
      }
    }

    float a = m0, c = m1;
    if (w_n > 0) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int col0 = nt * 8 + tg * 2;
        if (col0 >= w_n) { s[nt][0] = -INFINITY; s[nt][2] = -INFINITY; }
        if (col0 + 1 >= w_n) { s[nt][1] = -INFINITY; s[nt][3] = -INFINITY; }
        a = fmaxf(a, fmaxf(s[nt][0], s[nt][1]));
        c = fmaxf(c, fmaxf(s[nt][2], s[nt][3]));
      }
      a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
      a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
      c = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
      c = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 2));
    }

    const float al0 = (w_n > 0 && m0 > -1e30f && a > -1e30f) ? mg_ex2_approx((m0 - a) * sc_log2e) : ((w_n > 0) ? 0.0f : 1.0f);
    const float al1 = (w_n > 0 && m1 > -1e30f && c > -1e30f) ? mg_ex2_approx((m1 - c) * sc_log2e) : ((w_n > 0) ? 0.0f : 1.0f);
    uint32_t pf[4] = {0u, 0u, 0u, 0u};
    if (w_n > 0) {
      const float neg_a_sc = (a > -1e30f) ? (-a * sc_log2e) : 0.0f;
      const float neg_c_sc = (c > -1e30f) ? (-c * sc_log2e) : 0.0f;
      float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const float w00 = mg_ex2_approx(fmaf(s[nt][0], sc_log2e, neg_a_sc));
        const float w01 = mg_ex2_approx(fmaf(s[nt][1], sc_log2e, neg_a_sc));
        const float w10 = mg_ex2_approx(fmaf(s[nt][2], sc_log2e, neg_c_sc));
        const float w11 = mg_ex2_approx(fmaf(s[nt][3], sc_log2e, neg_c_sc));
        p0 += w00 + w01;
        p1 += w10 + w11;
        pf[nt * 2] = pack_bf16x2_rn(w00, w01);
        pf[nt * 2 + 1] = pack_bf16x2_rn(w10, w11);
      }
      p0 += __shfl_xor_sync(0xffffffffu, p0, 1); p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
      p1 += __shfl_xor_sync(0xffffffffu, p1, 1); p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
      l0 = fmaf(l0, al0, p0);
      l1 = fmaf(l1, al1, p1);
      m0 = a;
      m1 = c;
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        o[nt][0] *= al0; o[nt][1] *= al0;
        o[nt][2] *= al1; o[nt][3] *= al1;
      }
    }

    mg_cp_wait0();
    __syncthreads();
    if (k0 + 64 < s_end) {
      const int next_n = (s_end - (k0 + 64) < 64) ? (s_end - (k0 + 64)) : 64;
      load_kv_tile(k_cache, sm.k, k0 + 64, next_n);
    }
    mg_cp_commit();

    if (w_n > 0) {
      const int vr = w_lo + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t x0, x1, x2, x3;
        mg_ldmatrix_x4_trans(x0, x1, x2, x3,
            mg_smem_u32(&sm.v[vr * 128 + mg_swz128_bf16_c8(vr, np * 2 + (ld_mat >> 1)) * 8]));
        mg_mma_m16n8k16_bf16(o[np * 2], pf, x0, x1);
        mg_mma_m16n8k16_bf16(o[np * 2 + 1], pf, x2, x3);
      }
    }
  }
  mg_cp_wait0();
  __syncthreads();

  // Merge 4 warps' (o, m, l) in-CTA using sm (32 KiB = 4 * 16 * 128 floats)
  float* sm_o = reinterpret_cast<float*>(&sm);
  if (tg == 0) {
    sm_ml[0][w][group] = m0;
    sm_ml[0][w][group + 8] = m1;
    sm_ml[1][w][group] = l0;
    sm_ml[1][w][group + 8] = l1;
  }
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int c = nt * 8 + tg * 2;
    *reinterpret_cast<float2*>(&sm_o[(w * 16 + group) * 128 + c]) = make_float2(o[nt][0], o[nt][1]);
    *reinterpret_cast<float2*>(&sm_o[(w * 16 + group + 8) * 128 + c]) = make_float2(o[nt][2], o[nt][3]);
  }
  __syncthreads();

  // Precompute sm_scale[4][16], sm_mg[16], sm_lg[16] ONCE using 16 threads (0 redundant exp2f!)
  if (tid < 16) {
    const int g = tid;
    float mg = -INFINITY;
#pragma unroll
    for (int ww = 0; ww < 4; ++ww) {
      if (sm_ml[1][ww][g] > 0.0f && sm_ml[0][ww][g] > mg) mg = sm_ml[0][ww][g];
    }
    float lg = 0.0f;
#pragma unroll
    for (int ww = 0; ww < 4; ++ww) {
      const float lw = sm_ml[1][ww][g];
      const float sc = (mg > -1e30f && lw > 0.0f) ? mg_ex2_approx((sm_ml[0][ww][g] - mg) * sc_log2e) : 0.0f;
      sm_scale[ww][g] = sc;
      lg = fmaf(sc, lw, lg);
    }
    sm_mg[g] = (mg > -1e30f) ? (mg * scale) : -INFINITY;
    sm_lg[g] = lg;
  }
  __syncthreads();

  // Vectorized coalesced output: 4 warps x 4 heads each, each thread owns 4 consecutive floats (float4)!
  for (int g = w; g < 16; g += 4) {
    const float sc0 = sm_scale[0][g], sc1 = sm_scale[1][g], sc2 = sm_scale[2][g], sc3 = sm_scale[3][g];
    const int c4 = lane * 4;
    const float4 v0 = *reinterpret_cast<const float4*>(&sm_o[(0 * 16 + g) * 128 + c4]);
    const float4 v1 = *reinterpret_cast<const float4*>(&sm_o[(1 * 16 + g) * 128 + c4]);
    const float4 v2 = *reinterpret_cast<const float4*>(&sm_o[(2 * 16 + g) * 128 + c4]);
    const float4 v3 = *reinterpret_cast<const float4*>(&sm_o[(3 * 16 + g) * 128 + c4]);
    float4 og;
    og.x = fmaf(sc3, v3.x, fmaf(sc2, v2.x, fmaf(sc1, v1.x, sc0 * v0.x)));
    og.y = fmaf(sc3, v3.y, fmaf(sc2, v2.y, fmaf(sc1, v1.y, sc0 * v0.y)));
    og.z = fmaf(sc3, v3.z, fmaf(sc2, v2.z, fmaf(sc1, v1.z, sc0 * v0.z)));
    og.w = fmaf(sc3, v3.w, fmaf(sc2, v2.w, fmaf(sc1, v1.w, sc0 * v0.w)));
    const int qh = kvh * 16 + g;
    if (direct_out) {
      const float inv_l = (sm_lg[g] > 0.0f) ? (1.0f / sm_lg[g]) : 0.0f;
      const size_t idx = static_cast<size_t>(qh) * 128 + c4;
      if (gate != nullptr) {
        const uint2 gp = __ldg(reinterpret_cast<const uint2*>(gate + idx));
        og.x *= inv_l * sigmoid_f32(bf16_lo_f32(gp.x));
        og.y *= inv_l * sigmoid_f32(bf16_hi_f32(gp.x));
        og.z *= inv_l * sigmoid_f32(bf16_lo_f32(gp.y));
        og.w *= inv_l * sigmoid_f32(bf16_hi_f32(gp.y));
      } else {
        og.x *= inv_l; og.y *= inv_l; og.z *= inv_l; og.w *= inv_l;
      }
      *reinterpret_cast<uint2*>(out + idx) = make_uint2(pack_bf16x2_rn(og.x, og.y), pack_bf16x2_rn(og.z, og.w));
    } else {
      const size_t s_idx = static_cast<size_t>(qh) * static_cast<size_t>(num_splits) + split;
      if (lane == 0) {
        partial_m[s_idx] = sm_mg[g];
        partial_l[s_idx] = sm_lg[g];
      }
      *reinterpret_cast<float4*>(partial_o + s_idx * 128 + c4) = og;
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 2)
void mg_gqa_gated_decode_tc_v3_m16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const int32_t* __restrict__ d_pos,
    int M,
    int Hq,
    int Hkv,
    int D,
    int num_splits,
    float scale,
    int sliding_window,
    int kv_ring_len) {
  const int kvh = static_cast<int>(blockIdx.x);
  const int split = static_cast<int>(blockIdx.y);
  const int m0 = static_cast<int>(blockIdx.z) * 4;
  if (kvh >= Hkv || split >= num_splits || m0 >= M || D != 128 || Hq != Hkv * 16 || num_splits <= 0) return;

  const int base_pos = (d_pos != nullptr) ? d_pos[0] : 0;
  const int m_last = (m0 + 3 < M) ? (m0 + 3) : (M - 1);
  const int q_pos_min = base_pos + m0;
  const int q_pos_max = base_pos + m_last;
  const int k_end_all = (q_pos_max + 1 > 0) ? (q_pos_max + 1) : 0;

  int k_start_all = 0;
  if (sliding_window > 0) {
    const int sw_start = q_pos_min + 1 - sliding_window;
    if (sw_start > k_start_all) k_start_all = sw_start;
  }
  if (kv_ring_len > 0) {
    const int rf = k_end_all - kv_ring_len;
    if (rf > k_start_all) k_start_all = rf;
  }

  const int total_keys = (k_end_all > k_start_all) ? (k_end_all - k_start_all) : 0;
  const int total_tiles = (total_keys + 63) >> 6;
  int eff_splits = total_tiles;
  if (eff_splits < 1) eff_splits = 1;
  if (eff_splits > num_splits) eff_splits = num_splits;
  if (split >= eff_splits) return;

  const int t_per = total_tiles / eff_splits;
  const int t_rem = total_tiles % eff_splits;
  const int t0_tile = split * t_per + ((split < t_rem) ? split : t_rem);
  const int n_tiles = t_per + ((split < t_rem) ? 1 : 0);
  const int s_begin = k_start_all + (t0_tile << 6);
  int s_end = s_begin + (n_tiles << 6);
  if (s_end > k_end_all) s_end = k_end_all;

  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int tg = lane & 3;
  const int ld_mat = lane >> 3;
  const int ld_row = lane & 7;
  const bool direct_out = (eff_splits == 1 && out != nullptr);

  if (total_keys <= 0 || s_begin >= s_end) {
    for (int lm = 0; lm < 4; ++lm) {
      if (m0 + lm >= M) continue;
      for (int g = w; g < 16; g += 4) {
        const int qh = kvh * 16 + g;
        if (direct_out) {
          const size_t row = (static_cast<size_t>(m0 + lm) * Hq + qh) * 128;
          for (int d = lane; d < 128; d += 32) out[row + d] = f32_to_bf16(0.0f);
        } else {
          const size_t s_idx = (static_cast<size_t>(m0 + lm) * Hq + qh) * static_cast<size_t>(num_splits) + split;
          if (lane == 0) { partial_m[s_idx] = -INFINITY; partial_l[s_idx] = 0.0f; }
          float* od = partial_o + s_idx * 128;
          for (int d = lane; d < 128; d += 32) od[d] = 0.0f;
        }
      }
    }
    return;
  }

  const float sc_log2e = scale * MG_LOG2E;
  const size_t kv_stride = static_cast<size_t>(Hkv) * 128;
  __shared__ MgFa64Smem sm;

  // Stage Q[4 tokens x 16 Q-heads = 64 rows, 128] into sm.k
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int r = it * 8 + (tid >> 4);
    const int c8 = tid & 15;
    const int lm = r >> 4, g = r & 15;
    __nv_bfloat16* d = sm.k + r * 128 + mg_swz128_bf16_c8(r, c8) * 8;
    if (m0 + lm < M) {
      const int qh = kvh * 16 + g;
      mg_cp16(d, q + (static_cast<size_t>(m0 + lm) * Hq + qh) * 128 + c8 * 8);
    } else {
      *reinterpret_cast<uint4*>(d) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  mg_cp_commit();
  mg_cp_wait0();
  __syncthreads();

  uint32_t qf[8][4];
  const int a_row = w * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    mg_ldmatrix_x4(qf[kt][0], qf[kt][1], qf[kt][2], qf[kt][3],
        mg_smem_u32(&sm.k[a_row * 128 + mg_swz128_bf16_c8(a_row, kt * 2 + (ld_mat >> 1)) * 8]));
  }
  __syncthreads();

  auto load_kv_tile = [&](const __nv_bfloat16* src, __nv_bfloat16* dst, int k0, int tile_n) {
    const int slot0 = (kv_ring_len > 0) ? wrap_ring_pos(k0, kv_ring_len) : k0;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = it * 8 + (tid >> 4);
      const int c8 = tid & 15;
      __nv_bfloat16* d = dst + r * 128 + mg_swz128_bf16_c8(r, c8) * 8;
      if (r < tile_n) {
        int slot = slot0 + r;
        if (kv_ring_len > 0 && slot >= kv_ring_len) slot -= kv_ring_len;
        mg_cp16(d, src + static_cast<size_t>(slot) * kv_stride + static_cast<size_t>(kvh) * 128 + c8 * 8);
      } else {
        *reinterpret_cast<uint4*>(d) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  const int first_n = (s_end - s_begin < 64) ? (s_end - s_begin) : 64;
  load_kv_tile(k_cache, sm.k, s_begin, first_n);
  mg_cp_commit();

  float o[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) { o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f; }
  float m_i0 = -INFINITY, m_i1 = -INFINITY, l_i0 = 0.0f, l_i1 = 0.0f;

  const int my_q_pos = base_pos + m0 + w;
  int my_k_lo = 0;
  if (sliding_window > 0) {
    const int sw = my_q_pos + 1 - sliding_window;
    if (sw > my_k_lo) my_k_lo = sw;
  }
  if (kv_ring_len > 0) {
    const int rf = k_end_all - kv_ring_len;
    if (rf > my_k_lo) my_k_lo = rf;
  }
  int k_lo_max = 0;
  if (sliding_window > 0) {
    const int sw_max = q_pos_max + 1 - sliding_window;
    if (sw_max > k_lo_max) k_lo_max = sw_max;
  }

  for (int k0 = s_begin; k0 < s_end; k0 += 64) {
    const int tile_n = (s_end - k0 < 64) ? (s_end - k0) : 64;
    const bool full_valid = (tile_n == 64) && (k0 + 63 <= q_pos_min) && (k0 >= k_lo_max);

    mg_cp_wait0();
    __syncthreads();
    load_kv_tile(v_cache, sm.v, k0, tile_n);
    mg_cp_commit();

    float s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f; }
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        const int br = np * 16 + (ld_mat >> 1) * 8 + ld_row;
        uint32_t x0, x1, x2, x3;
        mg_ldmatrix_x4(x0, x1, x2, x3,
            mg_smem_u32(&sm.k[br * 128 + mg_swz128_bf16_c8(br, kt * 2 + (ld_mat & 1)) * 8]));
        mg_mma_m16n8k16_bf16(s[np * 2], qf[kt], x0, x1);
        mg_mma_m16n8k16_bf16(s[np * 2 + 1], qf[kt], x2, x3);
      }
    }

    float a = m_i0, c = m_i1;
    if (!full_valid) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col0 = nt * 8 + tg * 2, col1 = col0 + 1;
        const int kp0 = k0 + col0, kp1 = k0 + col1;
        if (!(col0 < tile_n && kp0 <= my_q_pos && kp0 >= my_k_lo)) { s[nt][0] = -INFINITY; s[nt][2] = -INFINITY; }
        if (!(col1 < tile_n && kp1 <= my_q_pos && kp1 >= my_k_lo)) { s[nt][1] = -INFINITY; s[nt][3] = -INFINITY; }
      }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      a = fmaxf(a, fmaxf(s[nt][0], s[nt][1]));
      c = fmaxf(c, fmaxf(s[nt][2], s[nt][3]));
    }
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    c = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    c = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 2));

    const float al0 = (m_i0 > -1e30f && a > -1e30f) ? mg_ex2_approx((m_i0 - a) * sc_log2e) : 0.0f;
    const float al1 = (m_i1 > -1e30f && c > -1e30f) ? mg_ex2_approx((m_i1 - c) * sc_log2e) : 0.0f;
    const float neg_a_sc = (a > -1e30f) ? (-a * sc_log2e) : 0.0f;
    const float neg_c_sc = (c > -1e30f) ? (-c * sc_log2e) : 0.0f;
    float p0 = 0.0f, p1 = 0.0f;
    uint32_t pf[4][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float w00 = mg_ex2_approx(fmaf(s[nt][0], sc_log2e, neg_a_sc));
      const float w01 = mg_ex2_approx(fmaf(s[nt][1], sc_log2e, neg_a_sc));
      const float w10 = mg_ex2_approx(fmaf(s[nt][2], sc_log2e, neg_c_sc));
      const float w11 = mg_ex2_approx(fmaf(s[nt][3], sc_log2e, neg_c_sc));
      p0 += w00 + w01;
      p1 += w10 + w11;
      pf[nt >> 1][(nt & 1) * 2] = pack_bf16x2_rn(w00, w01);
      pf[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16x2_rn(w10, w11);
    }
    p0 += __shfl_xor_sync(0xffffffffu, p0, 1); p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 1); p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
    l_i0 = fmaf(l_i0, al0, p0);
    l_i1 = fmaf(l_i1, al1, p1);
    m_i0 = a;
    m_i1 = c;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      o[nt][0] *= al0; o[nt][1] *= al0;
      o[nt][2] *= al1; o[nt][3] *= al1;
    }

    mg_cp_wait0();
    __syncthreads();
    if (k0 + 64 < s_end) {
      const int next_n = (s_end - (k0 + 64) < 64) ? (s_end - (k0 + 64)) : 64;
      load_kv_tile(k_cache, sm.k, k0 + 64, next_n);
    }
    mg_cp_commit();

#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int vr = kt * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t x0, x1, x2, x3;
        mg_ldmatrix_x4_trans(x0, x1, x2, x3,
            mg_smem_u32(&sm.v[vr * 128 + mg_swz128_bf16_c8(vr, np * 2 + (ld_mat >> 1)) * 8]));
        mg_mma_m16n8k16_bf16(o[np * 2], pf[kt], x0, x1);
        mg_mma_m16n8k16_bf16(o[np * 2 + 1], pf[kt], x2, x3);
      }
    }
  }
  mg_cp_wait0();

  const int tm = m0 + w;
  if (tm >= M) return;
  const int qh0 = kvh * 16 + group;
  const int qh1 = qh0 + 8;

  if (direct_out) {
    const float i0 = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
    const float i1 = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
    const size_t r0 = (static_cast<size_t>(tm) * Hq + qh0) * 128;
    const size_t r1 = (static_cast<size_t>(tm) * Hq + qh1) * 128;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int c = nt * 8 + tg * 2;
      float v00 = o[nt][0] * i0, v01 = o[nt][1] * i0;
      float v10 = o[nt][2] * i1, v11 = o[nt][3] * i1;
      if (gate != nullptr) {
        const uint32_t gp0 = __ldg(reinterpret_cast<const uint32_t*>(gate + r0 + c));
        const uint32_t gp1 = __ldg(reinterpret_cast<const uint32_t*>(gate + r1 + c));
        v00 *= sigmoid_f32(bf16_lo_f32(gp0)); v01 *= sigmoid_f32(bf16_hi_f32(gp0));
        v10 *= sigmoid_f32(bf16_lo_f32(gp1)); v11 *= sigmoid_f32(bf16_hi_f32(gp1));
      }
      *reinterpret_cast<uint32_t*>(out + r0 + c) = pack_bf16x2_rn(v00, v01);
      *reinterpret_cast<uint32_t*>(out + r1 + c) = pack_bf16x2_rn(v10, v11);
    }
  } else {
    const size_t s_idx0 = (static_cast<size_t>(tm) * Hq + qh0) * static_cast<size_t>(num_splits) + split;
    const size_t s_idx1 = (static_cast<size_t>(tm) * Hq + qh1) * static_cast<size_t>(num_splits) + split;
    if (tg == 0) {
      partial_m[s_idx0] = (m_i0 > -1e30f) ? (m_i0 * scale) : -INFINITY;
      partial_l[s_idx0] = l_i0;
      partial_m[s_idx1] = (m_i1 > -1e30f) ? (m_i1 * scale) : -INFINITY;
      partial_l[s_idx1] = l_i1;
    }
    float* od0 = partial_o + s_idx0 * 128;
    float* od1 = partial_o + s_idx1 * 128;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int c = nt * 8 + tg * 2;
      *reinterpret_cast<float2*>(od0 + c) = make_float2(o[nt][0], o[nt][1]);
      *reinterpret_cast<float2*>(od1 + c) = make_float2(o[nt][2], o[nt][3]);
    }
  }
}

extern "C" __global__ __launch_bounds__(128)
void mg_gqa_gated_decode_merge_v3(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int M,
    int Hq,
    int D,
    int num_splits,
    int sliding_window,
    int kv_ring_len) {
  const int qh = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (qh >= Hq || m >= M || d >= D) return;

  const int base_pos = (d_pos != nullptr) ? d_pos[0] : 0;
  const int m0 = (M == 1) ? 0 : ((m / 4) * 4);
  const int m_last = (M == 1) ? 0 : ((m0 + 3 < M) ? (m0 + 3) : (M - 1));
  const int q_pos_min = base_pos + m0;
  const int q_pos_max = base_pos + m_last;
  const int k_end_all = (q_pos_max + 1 > 0) ? (q_pos_max + 1) : 0;
  int k_start_all = 0;
  if (sliding_window > 0) {
    const int sw_start = q_pos_min + 1 - sliding_window;
    if (sw_start > k_start_all) k_start_all = sw_start;
  }
  if (kv_ring_len > 0) {
    const int rf = k_end_all - kv_ring_len;
    if (rf > k_start_all) k_start_all = rf;
  }
  const int total_keys = (k_end_all > k_start_all) ? (k_end_all - k_start_all) : 0;
  int eff_splits = (total_keys + 63) >> 6;
  if (eff_splits < 1) eff_splits = 1;
  if (eff_splits > num_splits) eff_splits = num_splits;
  if (eff_splits == 1) return;

  const size_t head_base = static_cast<size_t>(m) * Hq + qh;
  const size_t split_base = head_base * static_cast<size_t>(num_splits);
  const float* m_row = partial_m + split_base;
  const float* l_row = partial_l + split_base;

  // Compute split rescaling weights ONCE in shared memory (eff_splits <= 64) instead of 128x expf!
  __shared__ float s_m[64];
  __shared__ float s_l[64];
  __shared__ float s_w[64];
  __shared__ float s_m_global;
  __shared__ float s_inv_denom;

  if (d < eff_splits) {
    s_m[d] = m_row[d];
    s_l[d] = l_row[d];
  }
  __syncthreads();

  if (d == 0) {
    float mg = -INFINITY;
    for (int s = 0; s < eff_splits; ++s) {
      if (s_l[s] > 0.0f && s_m[s] > mg) mg = s_m[s];
    }
    s_m_global = mg;
  }
  __syncthreads();

  const float m_global = s_m_global;
  const size_t out_idx = head_base * D + d;
  if (m_global == -INFINITY) {
    out[out_idx] = f32_to_bf16(0.0f);
    return;
  }
  if (d < eff_splits) {
    const float ls = s_l[d], ms = s_m[d];
    s_w[d] = (ls > 0.0f && ms > -INFINITY) ? mg_ex2_approx((ms - m_global) * MG_LOG2E) : 0.0f;
  }
  __syncthreads();

  if (d == 0) {
    float denom = 0.0f;
    for (int s = 0; s < eff_splits; ++s) {
      denom = fmaf(s_w[s], s_l[s], denom);
    }
    s_inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  }
  __syncthreads();

  const float* o_col = partial_o + split_base * D + d;
  float acc = 0.0f;
  for (int s = 0; s < eff_splits; ++s) {
    const float w = s_w[s];
    if (w > 0.0f) {
      acc = fmaf(w, o_col[static_cast<size_t>(s) * D], acc);
    }
  }
  const float o_val = acc * s_inv_denom;
  const float g_val = (gate != nullptr) ? sigmoid_f32(bf16_to_f32(gate[out_idx])) : 1.0f;
  out[out_idx] = f32_to_bf16(o_val * g_val);
}

// ============================================================================
// 41-42. Fast 2-stage split-V exact Top-64 (raw BF16 warp-skip + softcap only
//        on the 64 winners) for lossless sampled DFlash-2 & graphed M=1 T>0.
//        Stage 1 Grid: (M, splits, 1), Block: (256, 1, 1)
//        Stage 2 Grid: (M, 1, 1),      Block: (32, 1, 1)
// ============================================================================
__device__ __forceinline__ void warp_top64_insert_batch(
    float& rv0, int32_t& ri0, float& rv1, int32_t& ri1,
    float v, int32_t idx, bool valid, int lane) {
  float tv = __shfl_sync(0xffffffffu, rv1, 31);
  int32_t ti = __shfl_sync(0xffffffffu, ri1, 31);
  const bool cand = valid && (v > tv || (v == tv && idx < ti));
  uint32_t mask = __ballot_sync(0xffffffffu, cand);
  while (mask != 0u) {
    const int src_lane = __ffs(mask) - 1;
    mask &= (mask - 1u);
    const float cv = __shfl_sync(0xffffffffu, v, src_lane);
    const int32_t ci = __shfl_sync(0xffffffffu, idx, src_lane);
    tv = __shfl_sync(0xffffffffu, rv1, 31);
    ti = __shfl_sync(0xffffffffu, ri1, 31);
    if (cv > tv || (cv == tv && ci < ti)) {
      const bool b0 = (cv > rv0 || (cv == rv0 && ci < ri0));
      const uint32_t m0 = __ballot_sync(0xffffffffu, b0);
      if (m0 != 0u) {
        const int pos = __ffs(m0) - 1;
        const float carry_v = __shfl_sync(0xffffffffu, rv0, 31);
        const int32_t carry_i = __shfl_sync(0xffffffffu, ri0, 31);
        const float p0v = __shfl_up_sync(0xffffffffu, rv0, 1);
        const int32_t p0i = __shfl_up_sync(0xffffffffu, ri0, 1);
        const float p1v = __shfl_up_sync(0xffffffffu, rv1, 1);
        const int32_t p1i = __shfl_up_sync(0xffffffffu, ri1, 1);
        if (lane == pos) { rv0 = cv; ri0 = ci; }
        else if (lane > pos) { rv0 = p0v; ri0 = p0i; }
        if (lane == 0) { rv1 = carry_v; ri1 = carry_i; }
        else { rv1 = p1v; ri1 = p1i; }
      } else {
        const bool b1 = (cv > rv1 || (cv == rv1 && ci < ri1));
        const int pos = __ffs(__ballot_sync(0xffffffffu, b1)) - 1;
        const float p1v = __shfl_up_sync(0xffffffffu, rv1, 1);
        const int32_t p1i = __shfl_up_sync(0xffffffffu, ri1, 1);
        if (lane == pos) { rv1 = cv; ri1 = ci; }
        else if (lane > pos) { rv1 = p1v; ri1 = p1i; }
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(256)
void mg_bf16_logits_softcap_top64_s1(
    const __nv_bfloat16* __restrict__ raw_bf16,
    int32_t* __restrict__ part_ids,
    float* __restrict__ part_vals,
    int M,
    int V,
    int stride_v,
    int splits) {
  const int m = static_cast<int>(blockIdx.x);
  const int sp = static_cast<int>(blockIdx.y);
  if (m >= M || sp >= splits || V <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const int v_vec = V >> 3;
  const int chunk = (v_vec + splits - 1) / splits;
  const int b0 = sp * chunk;
  const int b1 = (b0 + chunk < v_vec) ? (b0 + chunk) : v_vec;
  const __nv_bfloat16* row_in = raw_bf16 + static_cast<size_t>(m) * static_cast<size_t>(stride_v);
  const uint4* in4 = reinterpret_cast<const uint4*>(row_in);

  float rv0 = -INFINITY, rv1 = -INFINITY;
  int32_t ri0 = 0x7fffffff, ri1 = 0x7fffffff;

  for (int base_v = b0; base_v < b1; base_v += 256) {
    const int i = base_v + tid;
    const bool ok = (i < b1);
    const uint4 u = ok ? __ldg(&in4[i]) : make_uint4(0u, 0u, 0u, 0u);
    const float v0 = ok ? bf16_lo_f32(u.x) : -INFINITY;
    const float v1 = ok ? bf16_hi_f32(u.x) : -INFINITY;
    const float v2 = ok ? bf16_lo_f32(u.y) : -INFINITY;
    const float v3 = ok ? bf16_hi_f32(u.y) : -INFINITY;
    const float v4 = ok ? bf16_lo_f32(u.z) : -INFINITY;
    const float v5 = ok ? bf16_hi_f32(u.z) : -INFINITY;
    const float v6 = ok ? bf16_lo_f32(u.w) : -INFINITY;
    const float v7 = ok ? bf16_hi_f32(u.w) : -INFINITY;

    const float mx = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)),
                           fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
    const float tv = __shfl_sync(0xffffffffu, rv1, 31);
    if (__any_sync(0xffffffffu, ok && mx >= tv)) {
      const int base = i << 3;
      const float vals[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float tv_k = __shfl_sync(0xffffffffu, rv1, 31);
        if (__any_sync(0xffffffffu, ok && vals[k] >= tv_k)) {
          warp_top64_insert_batch(rv0, ri0, rv1, ri1, vals[k], base + k, ok, lane);
        }
      }
    }
  }

  if (sp == splits - 1) {
    const int v_tail = v_vec << 3;
    if (v_tail < V) {
      const int idx = v_tail + tid;
      const bool ok = (idx < V);
      const float v = ok ? bf16_to_f32(row_in[idx]) : -INFINITY;
      warp_top64_insert_batch(rv0, ri0, rv1, ri1, v, idx, ok, lane);
    }
  }

  __shared__ float sv[512];
  __shared__ int32_t si[512];
  sv[wid * 64 + lane] = rv0;
  si[wid * 64 + lane] = ri0;
  sv[wid * 64 + 32 + lane] = rv1;
  si[wid * 64 + 32 + lane] = ri1;
  __syncthreads();

  if (wid == 0) {
    rv0 = -INFINITY; rv1 = -INFINITY;
    ri0 = 0x7fffffff; ri1 = 0x7fffffff;
#pragma unroll
    for (int base = 0; base < 512; base += 32) {
      const float v = sv[base + lane];
      const int32_t idx = si[base + lane];
      warp_top64_insert_batch(rv0, ri0, rv1, ri1, v, idx, idx != 0x7fffffff, lane);
    }
    const size_t off = (static_cast<size_t>(m) * splits + sp) * 64;
    part_ids[off + lane] = ri0;
    part_vals[off + lane] = rv0;
    part_ids[off + 32 + lane] = ri1;
    part_vals[off + 32 + lane] = rv1;
  }
}

extern "C" __global__ __launch_bounds__(32)
void mg_bf16_logits_softcap_top64_s2(
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    int32_t* __restrict__ top_ids,
    float* __restrict__ top_vals,
    int M,
    int splits,
    float out_mult,
    float softcap) {
  const int m = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (m >= M) return;

  float rv0 = -INFINITY, rv1 = -INFINITY;
  int32_t ri0 = 0x7fffffff, ri1 = 0x7fffffff;
  const int total = splits * 64;
  const int32_t* pid = part_ids + static_cast<size_t>(m) * total;
  const float* pval = part_vals + static_cast<size_t>(m) * total;

  for (int base = 0; base < total; base += 32) {
    const int32_t idx = pid[base + lane];
    const float v = pval[base + lane];
    warp_top64_insert_batch(rv0, ri0, rv1, ri1, v, idx, idx != 0x7fffffff, lane);
  }
  const size_t out_off = static_cast<size_t>(m) * 64;
  top_ids[out_off + lane] = (ri0 != 0x7fffffff) ? ri0 : 0;
  top_vals[out_off + lane] = (ri0 != 0x7fffffff) ? apply_logit_softcap(rv0, out_mult, softcap) : -INFINITY;
  top_ids[out_off + 32 + lane] = (ri1 != 0x7fffffff) ? ri1 : 0;
  top_vals[out_off + 32 + lane] = (ri1 != 0x7fffffff) ? apply_logit_softcap(rv1, out_mult, softcap) : -INFINITY;
}

// ============================================================================
// 43-47. Wave 6 Post-Review Kernels:
//   - mg_precompute_rope_cos_sin: [M, D/2] float2 (cos, sin) computed ONCE per step/chunk
//   - mg_qk_norm_rope_kv_write_tbl: prefill QK-norm + RoPE using precomputed table
//   - mg_dflash_cand_walk_sampled: GPU Markov sampled walk (zero mid-round CPU sync!)
//   - mg_bf16_logits_argmax_s1 / s2: 2-stage split-V greedy argmax (126/256 CTAs)
// ============================================================================
extern "C" __global__ __launch_bounds__(64)
void mg_precompute_rope_cos_sin(
    float2* __restrict__ rope_tbl,
    const int32_t* __restrict__ d_pos,
    int M,
    int D,
    float rope_theta) {
  const int m = static_cast<int>(blockIdx.x);
  const int j = static_cast<int>(threadIdx.x);
  const int half = D >> 1;
  if (m >= M || j >= half || D <= 0) return;
  const int pos = ((d_pos != nullptr) ? d_pos[0] : 0) + m;
  const double inv_freq =
      exp2((-2.0 * static_cast<double>(j) / static_cast<double>(D)) *
           log2(static_cast<double>(rope_theta)));
  const double angle = static_cast<double>(pos) * inv_freq;
  const double k_turns = rint(angle * 0.15915494309189533577);
  const float reduced = static_cast<float>(angle - k_turns * 6.28318530717958647692);
  float s_val, c_val;
  __sincosf(reduced, &s_val, &c_val);
  rope_tbl[static_cast<size_t>(m) * half + j] = make_float2(c_val, s_val);
}

extern "C" __global__ __launch_bounds__(128)
void mg_qk_norm_rope_kv_write_tbl(
    const __nv_bfloat16* __restrict__ qkvg,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    const float2* __restrict__ rope_tbl,
    int M,
    int Hq,
    int Hkv,
    int D,
    int is_local,
    int kv_ring_len,
    float eps) {
  const int m = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (m >= M || head >= (Hq + Hkv) || D <= 0 || D > 128) return;

  const int base_pos = (d_pos != nullptr) ? d_pos[0] : 0;
  const int pos = base_pos + m;
  const int warp_id = d >> 5;
  const int lane = d & 31;

  const size_t q_dim = static_cast<size_t>(Hq) * D;
  const size_t kv_dim = static_cast<size_t>(Hkv) * D;
  const size_t row_stride = 2 * q_dim + 2 * kv_dim;
  const __nv_bfloat16* row_in = qkvg + static_cast<size_t>(m) * row_stride;

  const bool is_q = (head < Hq);
  __nv_bfloat16* dst_ptr = nullptr;
  float x_val = 0.0f;

  if (is_q) {
    const size_t q_off = (static_cast<size_t>(m) * Hq + head) * D;
    dst_ptr = q_out + q_off;
    const __nv_bfloat16* q_src = row_in + static_cast<size_t>(head) * D;
    const __nv_bfloat16* g_src = row_in + q_dim + 2 * kv_dim + static_cast<size_t>(head) * D;
    if (d < D) {
      x_val = bf16_to_f32(q_src[d]);
      if (gate_out != nullptr) gate_out[q_off + d] = g_src[d];
    }
  } else {
    const int kvh = head - Hq;
    const int slot = (kv_ring_len > 0) ? wrap_ring_pos(pos, kv_ring_len) : pos;
    if (slot < 0) return;
    const size_t kv_dst_off = (static_cast<size_t>(slot) * Hkv + kvh) * D;
    dst_ptr = k_cache + kv_dst_off;
    const __nv_bfloat16* k_src = row_in + q_dim + static_cast<size_t>(kvh) * D;
    const __nv_bfloat16* v_src = row_in + q_dim + kv_dim + static_cast<size_t>(kvh) * D;
    if (d < D) {
      x_val = bf16_to_f32(k_src[d]);
      v_cache[kv_dst_off + d] = v_src[d];
    }
  }

  __shared__ float s_warp[4];
  __shared__ float s_y[128];
  const float total_sq = block_reduce_sum(x_val * x_val, s_warp, warp_id, lane, 4);
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(D) + eps);
  const float y_val = x_val * inv_rms;

  if (is_local != 0 && rope_tbl != nullptr) {
    if (d < D) s_y[d] = y_val;
    __syncthreads();
    if (d < D) {
      const int half = D >> 1;
      const bool is_hi = (d >= half);
      const int j = is_hi ? (d - half) : d;
      const float2 cs = __ldg(rope_tbl + static_cast<size_t>(m) * half + j);
      const float rot = is_hi ? (s_y[j + half] * cs.x + s_y[j] * cs.y)
                              : (s_y[j] * cs.x - s_y[j + half] * cs.y);
      dst_ptr[d] = f32_to_bf16(rot);
    }
  } else if (d < D) {
    dst_ptr[d] = f32_to_bf16(y_val);
  }
}

// Vectorized half-warp QK-norm + RoPE (tbl) + KV write (D=128, 16 threads/head = 8 heads/CTA,
// 0 SMEM, 0 __syncthreads() -> 2.17x faster than scalar tbl across both SWA and Full layers!)
extern "C" __global__ __launch_bounds__(128)
void mg_qk_norm_rope_kv_write_tbl_v2(
    const __nv_bfloat16* __restrict__ qkvg,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    const float2* __restrict__ rope_tbl,
    int M,
    int Hq,
    int Hkv,
    int D,
    int is_local,
    int kv_ring_len,
    float eps) {
  const int tid = static_cast<int>(threadIdx.x);
  const int local_h = tid >> 4;   // 0..7
  const int lane16 = tid & 15;    // 0..15 -> 8 bf16s each (16 * 8 = 128)
  const int m = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y) * 8 + local_h;
  if (m >= M || head >= (Hq + Hkv) || D != 128) return;

  const int base_pos = (d_pos != nullptr) ? d_pos[0] : 0;
  const int pos = base_pos + m;
  const size_t q_dim = static_cast<size_t>(Hq) * 128;
  const size_t kv_dim = static_cast<size_t>(Hkv) * 128;
  const size_t row_stride = 2 * q_dim + 2 * kv_dim;
  const __nv_bfloat16* row_in = qkvg + static_cast<size_t>(m) * row_stride;

  const bool is_q = (head < Hq);
  __nv_bfloat16* dst_ptr = nullptr;
  uint4 x8;

  if (is_q) {
    const size_t q_off = (static_cast<size_t>(m) * Hq + head) * 128;
    dst_ptr = q_out + q_off;
    x8 = __ldg(reinterpret_cast<const uint4*>(row_in + static_cast<size_t>(head) * 128) + lane16);
    if (gate_out != nullptr) {
      const uint4 g8 = __ldg(reinterpret_cast<const uint4*>(
          row_in + q_dim + 2 * kv_dim + static_cast<size_t>(head) * 128) + lane16);
      reinterpret_cast<uint4*>(gate_out + q_off)[lane16] = g8;
    }
  } else {
    const int kvh = head - Hq;
    const int slot = (kv_ring_len > 0) ? wrap_ring_pos(pos, kv_ring_len) : pos;
    if (slot < 0) return;
    const size_t kv_dst_off = (static_cast<size_t>(slot) * Hkv + kvh) * 128;
    dst_ptr = k_cache + kv_dst_off;
    x8 = __ldg(reinterpret_cast<const uint4*>(row_in + q_dim + static_cast<size_t>(kvh) * 128) + lane16);
    const uint4 v8 = __ldg(reinterpret_cast<const uint4*>(
        row_in + q_dim + kv_dim + static_cast<size_t>(kvh) * 128) + lane16);
    reinterpret_cast<uint4*>(v_cache + kv_dst_off)[lane16] = v8;
  }

  float f[8];
  f[0] = bf16_lo_f32(x8.x); f[1] = bf16_hi_f32(x8.x);
  f[2] = bf16_lo_f32(x8.y); f[3] = bf16_hi_f32(x8.y);
  f[4] = bf16_lo_f32(x8.z); f[5] = bf16_hi_f32(x8.z);
  f[6] = bf16_lo_f32(x8.w); f[7] = bf16_hi_f32(x8.w);

  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) sq = fmaf(f[i], f[i], sq);
  sq += __shfl_xor_sync(0xffffffffu, sq, 8);
  sq += __shfl_xor_sync(0xffffffffu, sq, 4);
  sq += __shfl_xor_sync(0xffffffffu, sq, 2);
  sq += __shfl_xor_sync(0xffffffffu, sq, 1);
  const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) f[i] *= inv_rms;

  if (is_local != 0 && rope_tbl != nullptr) {
    const bool is_hi = (lane16 >= 8);
    const int j0 = (lane16 & 7) * 8;
    const float2* rptr = rope_tbl + static_cast<size_t>(m) * 64 + j0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float partner = __shfl_xor_sync(0xffffffffu, f[i], 8);
      const float2 cs = __ldg(rptr + i);
      f[i] = is_hi ? (f[i] * cs.x + partner * cs.y) : (f[i] * cs.x - partner * cs.y);
    }
  }
  uint4 out8;
  out8.x = pack_bf16x2_rn(f[0], f[1]);
  out8.y = pack_bf16x2_rn(f[2], f[3]);
  out8.z = pack_bf16x2_rn(f[4], f[5]);
  out8.w = pack_bf16x2_rn(f[6], f[7]);
  reinterpret_cast<uint4*>(dst_ptr)[lane16] = out8;
}

extern "C" __global__ __launch_bounds__(32)
void mg_dflash_cand_walk_sampled(
    const float* __restrict__ scores,
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ d_anchor_id,
    const float* __restrict__ rand_u,
    int32_t* __restrict__ block_ids_out,
    float* __restrict__ realized_probs_out,
    int L,
    int K,
    float inv_temp,
    float top_p,
    int top_k) {
  const int lane = static_cast<int>(threadIdx.x);
  if (lane == 0) {
    block_ids_out[0] = d_anchor_id[0];
  }
  if (L <= 0 || K <= 0 || K > 16) return;

  __shared__ float sh_p[16];
  __shared__ int sh_ord[16];
  int p = 0;
  for (int e = 0; e < L; ++e) {
    const float* row = scores + (static_cast<size_t>(e) * K + p) * K;
    const float sc = (lane < K) ? row[lane] : -INFINITY;
    float mx = sc;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    mx = __shfl_sync(0xffffffffu, mx, 0);
    float w = (lane < K && isfinite(sc)) ? expf((sc - mx) * inv_temp) : 0.0f;
    float sum = w;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    sum = __shfl_sync(0xffffffffu, sum, 0);
    float pr = (sum > 0.0f) ? (w / sum) : ((lane == 0) ? 1.0f : 0.0f);
    if (lane < K) {
      sh_p[lane] = pr;
      sh_ord[lane] = lane;
    }
    __syncwarp();
    int chosen = 0;
    if (lane == 0) {
      // Sort indices descending by prob (K <= 16) to apply top_k and top_p to draft distribution!
      for (int i = 1; i < K; ++i) {
        const int key = sh_ord[i];
        const float kp = sh_p[key];
        int j = i - 1;
        while (j >= 0 && sh_p[sh_ord[j]] < kp) {
          sh_ord[j + 1] = sh_ord[j];
          --j;
        }
        sh_ord[j + 1] = key;
      }
      const int eff_k = (top_k > 0 && top_k < K) ? top_k : K;
      float cum = 0.0f;
      int keep = 0;
      for (int i = 0; i < eff_k; ++i) {
        cum += sh_p[sh_ord[i]];
        keep = i + 1;
        if (cum >= top_p) break;
      }
      if (keep < 1) keep = 1;
      for (int i = keep; i < K; ++i) sh_p[sh_ord[i]] = 0.0f;
      float ren = 0.0f;
      for (int i = 0; i < K; ++i) ren += sh_p[i];
      if (ren > 0.0f) {
        for (int i = 0; i < K; ++i) sh_p[i] /= ren;
      } else {
        sh_p[sh_ord[0]] = 1.0f;
      }
      const float u = rand_u[e];
      float acc = 0.0f;
      int last_pos = sh_ord[0];
      chosen = -1;
      for (int i = 0; i < K; ++i) {
        const float pi = sh_p[i];
        if (pi > 0.0f) last_pos = i;
        acc += pi;
        if (chosen < 0 && u < acc) chosen = i;
      }
      if (chosen < 0) chosen = last_pos;
      block_ids_out[e + 1] = cand_ids[static_cast<size_t>(e) * K + chosen];
    }
    __syncwarp();
    if (lane < K) {
      realized_probs_out[static_cast<size_t>(e) * K + lane] = sh_p[lane];
    }
    p = __shfl_sync(0xffffffffu, chosen, 0);
  }
}

extern "C" __global__ __launch_bounds__(128)
void mg_bf16_logits_argmax_s1(
    const __nv_bfloat16* __restrict__ raw_bf16,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    int M,
    int V,
    int stride_v,
    int splits) {
  const int m = static_cast<int>(blockIdx.x);
  const int sp = static_cast<int>(blockIdx.y);
  if (m >= M || sp >= splits || V <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int v_vec = V >> 3;
  const int chunk = (v_vec + splits - 1) / splits;
  const int b0 = sp * chunk;
  const int b1 = (b0 + chunk < v_vec) ? (b0 + chunk) : v_vec;
  const __nv_bfloat16* row_in = raw_bf16 + static_cast<size_t>(m) * stride_v;
  const uint4* in4 = reinterpret_cast<const uint4*>(row_in);

  float bv = -INFINITY;
  int32_t bi = V;
  for (int i = b0 + tid; i < b1; i += 128) {
    const uint4 u = __ldg(&in4[i]);
    const int base = i << 3;
    const float f0 = bf16_lo_f32(u.x);
    const float f1 = bf16_hi_f32(u.x);
    const float f2 = bf16_lo_f32(u.y);
    const float f3 = bf16_hi_f32(u.y);
    const float f4 = bf16_lo_f32(u.z);
    const float f5 = bf16_hi_f32(u.z);
    const float f6 = bf16_lo_f32(u.w);
    const float f7 = bf16_hi_f32(u.w);
    if (f0 > bv || (f0 == bv && (base + 0) < bi)) { bv = f0; bi = base + 0; }
    if (f1 > bv || (f1 == bv && (base + 1) < bi)) { bv = f1; bi = base + 1; }
    if (f2 > bv || (f2 == bv && (base + 2) < bi)) { bv = f2; bi = base + 2; }
    if (f3 > bv || (f3 == bv && (base + 3) < bi)) { bv = f3; bi = base + 3; }
    if (f4 > bv || (f4 == bv && (base + 4) < bi)) { bv = f4; bi = base + 4; }
    if (f5 > bv || (f5 == bv && (base + 5) < bi)) { bv = f5; bi = base + 5; }
    if (f6 > bv || (f6 == bv && (base + 6) < bi)) { bv = f6; bi = base + 6; }
    if (f7 > bv || (f7 == bv && (base + 7) < bi)) { bv = f7; bi = base + 7; }
  }
  if (sp == splits - 1) {
    for (int idx = (v_vec << 3) + tid; idx < V; idx += 128) {
      const float f = bf16_to_f32(row_in[idx]);
      if (f > bv || (f == bv && idx < bi)) { bv = f; bi = idx; }
    }
  }
  warp_reduce_argmax(bv, bi);
  __shared__ float sh_v[4];
  __shared__ int32_t sh_i[4];
  if (lane == 0) { sh_v[wid] = bv; sh_i[wid] = bi; }
  __syncthreads();
  if (tid == 0) {
    float rv = sh_v[0];
    int32_t ri = sh_i[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (sh_v[w] > rv || (sh_v[w] == rv && sh_i[w] < ri)) { rv = sh_v[w]; ri = sh_i[w]; }
    }
    const size_t off = static_cast<size_t>(m) * splits + sp;
    part_val[off] = rv;
    part_idx[off] = ri;
  }
}

extern "C" __global__ __launch_bounds__(128)
void mg_bf16_logits_argmax_s2(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int32_t* __restrict__ out_argmax,
    int M,
    int V,
    int splits) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const size_t base = static_cast<size_t>(m) * splits;
  float bv = -INFINITY;
  int32_t bi = V;
  for (int s = tid; s < splits; s += 128) {
    const float v = part_val[base + s];
    const int32_t i = part_idx[base + s];
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
  }
  warp_reduce_argmax(bv, bi);
  __shared__ float sh_v[4];
  __shared__ int32_t sh_i[4];
  if (lane == 0) { sh_v[wid] = bv; sh_i[wid] = bi; }
  __syncthreads();
  if (tid == 0) {
    float rv = sh_v[0];
    int32_t ri = sh_i[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (sh_v[w] > rv || (sh_v[w] == rv && sh_i[w] < ri)) { rv = sh_v[w]; ri = sh_i[w]; }
    }
    out_argmax[m] = (ri < V) ? ri : 0;
  }
}

// ============================================================================
// Loyal Puli 1.5 (`glimmer-ternary-v1`) Native SM80 Kernels
//   - 512-point Sylvester Walsh-Hadamard transform (exact match to codec.py)
//   - 3-bit on-the-fly embed_tokens lookup + FWHT + *d + weightless RMSNorm
//   - Load-time base-3 ternary -> coalesced 2-bit repack + BF16 prefill unpack
//   - Load-time 4-bit quad -> BF16 prefill unpack
//   - Hot M=1 coalesced 2-bit ternary GEMV (4 warps/CTA, 100% L1-hit z)
//   - Hot M=1 coalesced 4-bit quad GEMV (k_proj, v_proj, lm_head)
// ============================================================================

namespace {

constexpr float PULI_INV_SQRT512 = 0.04419417382415922f;

__device__ __forceinline__ void puli_fwht_512_smem(float* sh, int tid) {
#pragma unroll
  for (int p = 0; p < 9; ++p) {
    const int s = 1 << p;
    const int block = tid >> p;
    const int off = tid & (s - 1);
    const int i0 = (block << (p + 1)) | off;
    const int i1 = i0 | s;
    const float a = sh[i0];
    const float b = sh[i1];
    sh[i0] = a + b;
    sh[i1] = a - b;
    __syncthreads();
  }
}

__device__ __forceinline__ float puli_gain_lut(uint32_t gi) {
  return (gi == 0u) ? 0.62f : ((gi == 1u) ? 0.86f : ((gi == 2u) ? 1.12f : 1.48f));
}

__device__ __forceinline__ __half2 puli_2trits_interleaved_to_h2(uint32_t p) {
  // Expects even trit at bits [1:0] and odd trit at bits [17:16] (00->0, 01->+1, 11->-1).
  const uint32_t mag = (p & 0x00010001u) * 0x3C00u;
  const uint32_t sgn_in = p << 14;
  uint32_t res;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(res) : "r"(sgn_in), "r"(0x80008000u), "r"(mag));
  return *reinterpret_cast<const __half2*>(&res);
}

__device__ __forceinline__ float puli_dot16_trit_h2_f32(uint32_t w, uint4 za, uint4 zb) {
  __half2 acc = __float2half2_rn(0.0f);
  acc = __hfma2(puli_2trits_interleaved_to_h2(w), *reinterpret_cast<const __half2*>(&za.x), acc);
  acc = __hfma2(puli_2trits_interleaved_to_h2(w >> 2), *reinterpret_cast<const __half2*>(&za.y), acc);
  acc = __hfma2(puli_2trits_interleaved_to_h2(w >> 4), *reinterpret_cast<const __half2*>(&za.z), acc);
  acc = __hfma2(puli_2trits_interleaved_to_h2(w >> 6), *reinterpret_cast<const __half2*>(&za.w), acc);
  acc = __hfma2(puli_2trits_interleaved_to_h2(w >> 8), *reinterpret_cast<const __half2*>(&zb.x), acc);
  acc = __hfma2(puli_2trits_interleaved_to_h2(w >> 10), *reinterpret_cast<const __half2*>(&zb.y), acc);
  acc = __hfma2(puli_2trits_interleaved_to_h2(w >> 12), *reinterpret_cast<const __half2*>(&zb.z), acc);
  acc = __hfma2(puli_2trits_interleaved_to_h2(w >> 14), *reinterpret_cast<const __half2*>(&zb.w), acc);
  const float2 f = __half22float2(acc);
  return f.x + f.y;
}

__device__ __forceinline__ float puli_dot8_quad_f16_f32(uint32_t w4, uint4 z8) {
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&z8.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&z8.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&z8.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&z8.w));
  const float zsum = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
  float s = static_cast<float>(w4 & 0xFu) * f0.x;
  s = fmaf(static_cast<float>((w4 >> 4) & 0xFu), f0.y, s);
  s = fmaf(static_cast<float>((w4 >> 8) & 0xFu), f1.x, s);
  s = fmaf(static_cast<float>((w4 >> 12) & 0xFu), f1.y, s);
  s = fmaf(static_cast<float>((w4 >> 16) & 0xFu), f2.x, s);
  s = fmaf(static_cast<float>((w4 >> 20) & 0xFu), f2.y, s);
  s = fmaf(static_cast<float>((w4 >> 24) & 0xFu), f3.x, s);
  s = fmaf(static_cast<float>((w4 >> 28) & 0xFu), f3.y, s);
  return fmaf(-7.5f, zsum, s);
}

}  // namespace

extern "C" __global__ __launch_bounds__(256)
void mg_puli_hadamard512_mul_d_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __half* __restrict__ d_f16,
    __half* __restrict__ out,
    int M,
    int K) {
  const int nb = K >> 9;
  const int bid = static_cast<int>(blockIdx.x);
  if (bid >= M * nb) return;
  const int m = bid / nb;
  const int blk = bid % nb;
  const int base = blk << 9;
  const int tid = static_cast<int>(threadIdx.x);
  const size_t row_off = static_cast<size_t>(m) * K + base;

  __shared__ float sh[512];
  const int j0 = tid * 2;
  const int j1 = j0 + 1;
  sh[j0] = bf16_to_f32(__ldg(&x[row_off + j0])) * __half2float(__ldg(&d_f16[base + j0]));
  sh[j1] = bf16_to_f32(__ldg(&x[row_off + j1])) * __half2float(__ldg(&d_f16[base + j1]));
  __syncthreads();

  puli_fwht_512_smem(sh, tid);

  out[row_off + j0] = __float2half_rn(sh[j0] * PULI_INV_SQRT512);
  out[row_off + j1] = __float2half_rn(sh[j1] * PULI_INV_SQRT512);
}

extern "C" __global__ __launch_bounds__(256)
void mg_puli_embed_lookup_bf16(
    const int32_t* __restrict__ ids,
    const uint8_t* __restrict__ q_u8,
    const __half* __restrict__ s_f16,
    const __half* __restrict__ d_f16,
    __nv_bfloat16* __restrict__ out,
    int M,
    int K,
    int apply_rms_norm,
    float eps) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int32_t tok = ids[m];
  const uint8_t* q_row = q_u8 + static_cast<size_t>(tok) * ((static_cast<size_t>(K) * 3u) >> 3);
  const __half* s_row = s_f16 + static_cast<size_t>(tok) * (K >> 6);
  __nv_bfloat16* out_row = out + static_cast<size_t>(m) * K;

  __shared__ float sh[512];
  __shared__ float s_warp[8];

  const int nb = K >> 9;
  float ss = 0.0f;
  for (int blk = 0; blk < nb; ++blk) {
    const int base = blk << 9;
    if (tid < 64) {
      const int b0 = blk * 192 + tid * 3;
      const uint32_t y = static_cast<uint32_t>(__ldg(&q_row[b0])) |
                         (static_cast<uint32_t>(__ldg(&q_row[b0 + 1])) << 8) |
                         (static_cast<uint32_t>(__ldg(&q_row[b0 + 2])) << 16);
      const float sc = __half2float(__ldg(&s_row[blk * 8 + (tid >> 3)]));
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint32_t a = (y >> (3 * i)) & 7u;
        sh[tid * 8 + i] = (static_cast<float>(a) - 3.5f) * sc;
      }
    }
    __syncthreads();

    puli_fwht_512_smem(sh, tid);

    const int j0 = tid * 2;
    const int j1 = j0 + 1;
    const float v0 = sh[j0] * PULI_INV_SQRT512 * __half2float(__ldg(&d_f16[base + j0]));
    const float v1 = sh[j1] * PULI_INV_SQRT512 * __half2float(__ldg(&d_f16[base + j1]));
    const __nv_bfloat16 bv0 = f32_to_bf16(v0);
    const __nv_bfloat16 bv1 = f32_to_bf16(v1);
    out_row[base + j0] = bv0;
    out_row[base + j1] = bv1;
    const float f0 = bf16_to_f32(bv0);
    const float f1 = bf16_to_f32(bv1);
    ss = fmaf(f0, f0, fmaf(f1, f1, ss));
    __syncthreads();
  }

  if (apply_rms_norm != 0) {
    const float total_ss = block_reduce_sum(ss, s_warp, warp_id, lane, 8);
    const float inv_rms = rsqrtf(total_ss / static_cast<float>(K) + eps);
    for (int j = tid; j < K; j += 256) {
      out_row[j] = f32_to_bf16(bf16_to_f32(out_row[j]) * inv_rms);
    }
  }
}

extern "C" __global__ __launch_bounds__(256)
void mg_puli_repack_ternary_and_dequant_bf16(
    const uint8_t* __restrict__ q_base3,
    const uint8_t* __restrict__ s_log_u8,
    const uint8_t* __restrict__ g_u8,
    const __half* __restrict__ r_f16,
    const __half* __restrict__ d_f16,
    uint32_t* __restrict__ out_q2,
    float* __restrict__ out_sc128,
    __nv_bfloat16* __restrict__ out_bf16,
    int M,
    int K,
    int out_bf16_row_off) {
  const int nb = K >> 9;
  const int bid = static_cast<int>(blockIdx.x);
  if (bid >= M * nb) return;
  const int row = bid / nb;
  const int blk = bid % nb;
  const int base = blk << 9;
  const int tid = static_cast<int>(threadIdx.x);

  __shared__ float sh[512];
  __shared__ int8_t sh_t[512];

  const float row_ref = __half2float(__ldg(&r_f16[row]));
  const uint8_t* g_row = g_u8 + static_cast<size_t>(row) * (K >> 6);
  const uint8_t* s_row = s_log_u8 + static_cast<size_t>(row) * (K >> 7);

#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int j = tid * 2 + e;
    const int col = base + j;
    const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(col);
    const uint32_t byte = static_cast<uint32_t>(__ldg(&q_base3[idx / 5u]));
    const uint32_t p = static_cast<uint32_t>(idx % 5u);
    const uint32_t denom =
        (p == 0u) ? 1u : ((p == 1u) ? 3u : ((p == 2u) ? 9u : ((p == 3u) ? 27u : 81u)));
    const int trit = static_cast<int>((byte / denom) % 3u) - 1;
    sh_t[j] = static_cast<int8_t>(trit);

    const uint32_t gb = static_cast<uint32_t>(__ldg(&g_row[col >> 6]));
    const uint32_t gi = (gb >> (((col >> 4) & 3) * 2)) & 3u;
    const float gain = puli_gain_lut(gi);
    const uint32_t sb = static_cast<uint32_t>(__ldg(&s_row[col >> 7]));
    const float sc = exp2f((static_cast<float>(sb) - 128.0f) / 24.0f) * row_ref;
    sh[j] = static_cast<float>(trit) * gain * sc;
  }
  __syncthreads();

  if (tid < 32) {
    uint32_t packed = 0u;
    // Pack even trits (0,2,...,14) into bits [0..15] and odd trits (1,3,...,15) into bits [16..31]
    // so each (w >> 2*k) yields (even_trit, odd_trit) directly aligned for 2-op HFMA2 decode!
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int te = static_cast<int>(sh_t[tid * 16 + 2 * k]);
      const int to = static_cast<int>(sh_t[tid * 16 + 2 * k + 1]);
      const uint32_t ce = (te > 0) ? 1u : ((te < 0) ? 3u : 0u);
      const uint32_t co = (to > 0) ? 1u : ((to < 0) ? 3u : 0u);
      packed |= (ce << (2 * k)) | (co << (16 + 2 * k));
    }
    out_q2[static_cast<size_t>(row) * (K >> 4) + (blk << 5) + tid] = packed;
  }
  if (tid < 4) {
    const int grp = (blk << 2) + tid;
    const uint32_t sb = static_cast<uint32_t>(__ldg(&s_row[grp]));
    out_sc128[static_cast<size_t>(row) * (K >> 7) + grp] =
        exp2f((static_cast<float>(sb) - 128.0f) / 24.0f) * row_ref;
  }

  puli_fwht_512_smem(sh, tid);

  const int j0 = tid * 2;
  const int j1 = j0 + 1;
  const size_t dst_row = static_cast<size_t>(row + out_bf16_row_off) * K + base;
  out_bf16[dst_row + j0] =
      f32_to_bf16(sh[j0] * PULI_INV_SQRT512 * __half2float(__ldg(&d_f16[base + j0])));
  out_bf16[dst_row + j1] =
      f32_to_bf16(sh[j1] * PULI_INV_SQRT512 * __half2float(__ldg(&d_f16[base + j1])));
}

extern "C" __global__ __launch_bounds__(256)
void mg_puli_dequant_quad_bf16(
    const uint8_t* __restrict__ q_u8,
    const __half* __restrict__ s_f16,
    const __half* __restrict__ d_f16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M,
    int K,
    int out_bf16_row_off) {
  const int nb = K >> 9;
  const int bid = static_cast<int>(blockIdx.x);
  if (bid >= M * nb) return;
  const int row = bid / nb;
  const int blk = bid % nb;
  const int base = blk << 9;
  const int tid = static_cast<int>(threadIdx.x);

  __shared__ float sh[512];
  const uint8_t byte = __ldg(&q_u8[static_cast<size_t>(row) * (K >> 1) + blk * 256 + tid]);
  const float sc =
      __half2float(__ldg(&s_f16[static_cast<size_t>(row) * (K >> 6) + (blk << 3) + (tid >> 5)]));
  const int j0 = tid * 2;
  const int j1 = j0 + 1;
  sh[j0] = (static_cast<float>(byte & 0xFu) - 7.5f) * sc;
  sh[j1] = (static_cast<float>(byte >> 4) - 7.5f) * sc;
  __syncthreads();

  puli_fwht_512_smem(sh, tid);

  const size_t dst_row = static_cast<size_t>(row + out_bf16_row_off) * K + base;
  out_bf16[dst_row + j0] =
      f32_to_bf16(sh[j0] * PULI_INV_SQRT512 * __half2float(__ldg(&d_f16[base + j0])));
  out_bf16[dst_row + j1] =
      f32_to_bf16(sh[j1] * PULI_INV_SQRT512 * __half2float(__ldg(&d_f16[base + j1])));
}

extern "C" __global__ __launch_bounds__(128)
void mg_puli_ternary_gemv_bf16(
    const __nv_bfloat16* __restrict__ z,
    const uint32_t* __restrict__ q_2bit,
    const uint8_t* __restrict__ g_u8,
    const float* __restrict__ sc_128,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K,
    int y_offset) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int warps = static_cast<int>(blockDim.x) >> 5;
  const int row = static_cast<int>(blockIdx.x) * warps + wid;
  if (row >= N) return;

  const uint2* q_row_u2 =
      reinterpret_cast<const uint2*>(q_2bit + static_cast<size_t>(row) * (K >> 4));
  const uint8_t* g_row = g_u8 + static_cast<size_t>(row) * (K >> 6);
  const float* sc_row = sc_128 + static_cast<size_t>(row) * (K >> 7);
  const uint4* z_u4 = reinterpret_cast<const uint4*>(z);
  const int n32 = K >> 5;

  float acc = 0.0f;
  for (int idx32 = lane; idx32 < n32; idx32 += 32) {
    const uint2 w2 = __ldg(&q_row_u2[idx32]);
    const float sc = __ldg(&sc_row[idx32 >> 2]);
    const uint32_t gb = static_cast<uint32_t>(__ldg(&g_row[idx32 >> 1]));
    const uint32_t shift_g = (idx32 & 1) << 2;
    const float g0 = puli_gain_lut((gb >> shift_g) & 3u);
    const float g1 = puli_gain_lut((gb >> (shift_g + 2u)) & 3u);

    const uint4 z0 = __ldg(&z_u4[idx32 * 4 + 0]);
    const uint4 z1 = __ldg(&z_u4[idx32 * 4 + 1]);
    const uint4 z2 = __ldg(&z_u4[idx32 * 4 + 2]);
    const uint4 z3 = __ldg(&z_u4[idx32 * 4 + 3]);

    const float d0 = puli_dot16_trit_h2_f32(w2.x, z0, z1);
    const float d1 = puli_dot16_trit_h2_f32(w2.y, z2, z3);
    acc = fmaf(fmaf(d0, g0, d1 * g1), sc, acc);
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    y[y_offset + row] = f32_to_bf16(acc);
  }
}

extern "C" __global__ __launch_bounds__(128)
void mg_puli_quad_gemv_bf16(
    const __nv_bfloat16* __restrict__ z,
    const uint8_t* __restrict__ q_u8,
    const __half* __restrict__ s_f16,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K,
    int y_offset) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int warps = static_cast<int>(blockDim.x) >> 5;
  const int row = static_cast<int>(blockIdx.x) * warps + wid;
  if (row >= N) return;

  const uint4* q_row_u4 =
      reinterpret_cast<const uint4*>(q_u8 + static_cast<size_t>(row) * (K >> 1));
  const __half* s_row = s_f16 + static_cast<size_t>(row) * (K >> 6);
  const uint4* z_u4 = reinterpret_cast<const uint4*>(z);
  const int n32 = K >> 5;

  float acc = 0.0f;
  for (int idx32 = lane; idx32 < n32; idx32 += 32) {
    const uint4 w16 = __ldg(&q_row_u4[idx32]);
    const float sc = __half2float(__ldg(&s_row[idx32 >> 1]));
    const uint4 z0 = __ldg(&z_u4[idx32 * 4 + 0]);
    const uint4 z1 = __ldg(&z_u4[idx32 * 4 + 1]);
    const uint4 z2 = __ldg(&z_u4[idx32 * 4 + 2]);
    const uint4 z3 = __ldg(&z_u4[idx32 * 4 + 3]);

    const float d32 =
        (puli_dot8_quad_f16_f32(w16.x, z0) + puli_dot8_quad_f16_f32(w16.y, z1)) +
        (puli_dot8_quad_f16_f32(w16.z, z2) + puli_dot8_quad_f16_f32(w16.w, z3));
    acc = fmaf(d32, sc, acc);
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    y[y_offset + row] = f32_to_bf16(acc);
  }
}
