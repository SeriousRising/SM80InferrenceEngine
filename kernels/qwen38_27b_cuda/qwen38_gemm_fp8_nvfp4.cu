// Native SM80 CUDA GEMM / FP8 / NVFP4 / W4G32 / BF16 kernels for Qwen3.8-27B
// (`unsloth/Qwen3.8-27B-NVFP4` + `z-lab/Qwen3.8-27B-DFlash2`).
//
// Thirteen `extern "C" __global__` entry points in one SM80 cubin
// (`qwen38_gemm_fp8_nvfp4.cubin`), CUDA 12.0+ compatible, 0 B stack frame /
// 0 B local spills, <= 48 KiB static shared memory:
//   1. q38_fp8_gemv_bf16
//   2. q38_fp8_gemv_f32
//   3. q38_fp8_dequant_bf16_2d
//   4. q38_nvfp4_gate_up_swiglu
//   5. q38_nvfp4_down_add
//   6. q38_nvfp4_dequant_bf16_2d
//   7. q38_nvfp4_direct_hmma_prefill
//   8. q38_lm_head_fp8_argmax
//   9. q38_quantize_bf16_to_w4g32
//  10. q38_w4g32_gemv_bf16
//  11. q38_w4g32_gemv_f32
//  12. q38_lm_head_w4g32_argmax
//  13. q38_bf16_gemv
//
// ============================================================================
// Recommended Launch Configurations (CMP 170HX SM80, 74 SMs, 175W, smem=0)
// ============================================================================
//  - q38_fp8_gemv_bf16 / q38_fp8_gemv_f32 (<=56 regs, 2.5 KiB SMEM -> 8 CTAs/SM, 189 KiB L1):
//      M == 1 : persistent grid=(min(592, ceil(N/8)), 1, 1), block=(128, 1, 1), smem=0
//               (0 barriers, direct L1 __ldg of X, 2 rows/warp + exact 1-row tail)
//      M >= 2 : grid=(ceil(N/16), 1, 1), block=(128, 1, 1), smem=0
//               (N_TILE=16, 4 K-warps, 128B coalesced W loads, direct L1 __ldg of X,
//                0 K-loop barriers; also works with grid=(592,1,1) or ceil(N/8))
//  - q38_fp8_dequant_bf16_2d:
//      Optimal 1D persistent: grid=(min(1184, ceil((N*K/8)/256)), 1, 1), block=(256, 1, 1), smem=0
//      (8w/thread: 1 uint2 coalesced load -> 1 strictly contiguous uint4 store; 2D legacy compatible)
//  - q38_nvfp4_gate_up_swiglu (<=56 regs, 0 B SMEM -> 8 CTAs/SM, full 192 KiB L1, 0 barriers):
//      M == 1 : persistent grid=(min(592, ceil(N/8)), 1, 1), block=(128, 1, 1), smem=0
//      M >= 2 : grid=(ceil(N/32), 1, 1), block=(128, 1, 1), smem=0
//               (N_TILE=32 (gate,up) = 64 W rows/CTA, pure FP16 HMMA 0 F2F on W, 128B W loads,
//                direct L1 __ldg of X, 0 barriers; 544 CTAs = 1 wave; compatible w/ 592 or ceil(N/4))
//  - q38_nvfp4_down_add (<=56 regs, 2.5 KiB SMEM -> 8 CTAs/SM, 189 KiB L1):
//      M == 1 : persistent grid=(min(592, ceil(N/4)), 1, 1), block=(128, 1, 1), smem=0
//               (0 barriers, direct L1 __ldg of X, 2 rows/warp + exact 1-row tail)
//      M >= 2 : grid=(ceil(N/16), 1, 1), block=(128, 1, 1), smem=0
//               (N_TILE=16, 4 K-warps, pure FP16 HMMA 0 F2F on W, 128B W loads, direct L1/L2
//                __ldg of X, 0 K-loop barriers; 320 CTAs in 1 wave; compatible w/ ceil(N/8))
//  - q38_nvfp4_dequant_bf16_2d:
//      Optimal 1D persistent: grid=(min(1184, ceil((N*K/8)/256)), 1, 1), block=(256, 1, 1), smem=0
//      (8w/thread: 1 uint32 coalesced load -> 1 strictly contiguous uint4 store; 2D legacy compatible)
//  - q38_nvfp4_direct_hmma_prefill:
//      grid=(ceil(N/128), ceil(M/128), 1), block=(256, 1, 1), smem=0 (UNCHANGED)
//  - q38_lm_head_fp8_argmax / q38_lm_head_w4g32_argmax:
//      grid=(592, 1, 1), block=(128, 1, 1), smem=0 (UNCHANGED! <=63 regs, M=1 sh_x + M>=2 0-barrier __ldg)
//  - q38_quantize_bf16_to_w4g32:
//      grid=(N, 1, 1), block=(256, 1, 1), smem=0    (UNCHANGED!)
//  - q38_w4g32_gemv_bf16 / q38_w4g32_gemv_f32 (<=56 regs, 0 B spills, 2.5 KiB SMEM -> 8 CTAs/SM):
//      M == 1 : persistent grid=(min(592, ceil(N/8)), 1, 1), block=(128, 1, 1), smem=0
//      M >= 2 : grid=(ceil(N/16), 1, 1), block=(128, 1, 1), smem=0
//  - q38_bf16_gemv:
//      grid=(ceil(N/4), 1, 1), block=(128, 1, 1), smem=0 (UNCHANGED!)
//
// Exact weight formats:
//   - FP8 per-row: w [N, K] uint8_t (F8_E4M3), scale [N] __nv_bfloat16.
//     Exact value: fp8_e4m3(w[n, k]) * float(scale[n]).
//   - NVFP4 (`compressed-tensors`): w_packed [N, K/2] uint8_t (low nibble = even k,
//     high nibble = odd k, E2M1 {0,0.5,1,1.5,2,3,4,6} with sign bit 3),
//     w_scale [N, K/16] uint8_t (F8_E4M3 per-16-group scale),
//     dequant_global_scale float (pre-inverted 1.0f / weight_global_scale).
//     Exact value: e2m1(nib) * fp8_e4m3(w_scale[n, k/16]) * dequant_global_scale.
//   - W4G32: w_packed [N, K/2] uint8_t (signed symmetric int4 [-8..7] packed q+8,
//     low nibble = even k, high nibble = odd k), scale [N, K/32] __half.
//     Exact value: (int(nib) - 8) * float(scale[n, k/32]).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

// ============================================================================
// Common Bit-Level Helpers, PTX Primitives & Reductions
// ============================================================================

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float ldg_bf16_to_f32(const __nv_bfloat16* p) {
  const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(p));
  return bf16_bits_to_f32(bits);
}

__device__ __forceinline__ float ldg_f16_to_f32(const __half* p) {
  const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(p));
  return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t ldg_f16_to_h2_u32(const __half* p) {
  const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(p));
  return static_cast<uint32_t>(bits) | (static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint32_t pack_bf16x2_u32(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

// 1-shuffle (lane ^ 4) 2x2 register remap from 100%-coalesced 128-byte load layout
// (rg = lane >> 3 in 0..3, kc = lane & 7 in 0..7, kc_hi = kc >> 2)
// to mma.sync.m16n8k16 A-fragment layout (g = lane >> 2 = 2*rg + kc_hi, t = lane & 3).
//   Input:  w_even = row (base + 2*rg + 0), half = kc_hi (bytes 64*kc_hi + 16*t .. +15)
//           w_odd  = row (base + 2*rg + 1), half = kc_hi (bytes 64*kc_hi + 16*t .. +15)
//   Output: h0     = row (base + g), half 0 (bytes 0..63,   at 16*t .. +15)
//           h1     = row (base + g), half 1 (bytes 64..127, at 64 + 16*t .. +15)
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

// Bit-exact branchless FP8 E4M3 x2 -> FP16 x2 * 2^-8 (exact for all finite values:
// normal, subnormal, +-0). Extracts byte 0 (bits 0..7) and byte 2 (bits 16..23) of u01.
__device__ __forceinline__ uint32_t fp8x2_to_f16x2_m8(uint32_t u01) {
  uint32_t s = (u01 << 8) & 0x80008000u;
  uint32_t m = u01 << 7;
  uint32_t res;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(res) : "r"(m), "r"(0x3F803F80u), "r"(s));
  return res;
}

// Bit-exact branchless FP8 E4M3 odd bytes (byte 1 bits 8..15, byte 3 bits 24..31)
// -> FP16 x2 * 2^-8 in 3 INT32 ops (saves 1 shift vs fp8x2_to_f16x2_m8(u01 >> 8)).
__device__ __forceinline__ uint32_t fp8x2_odd_to_f16x2_m8(uint32_t u01) {
  uint32_t s = u01 & 0x80008000u;
  uint32_t m = u01 >> 1;
  uint32_t res;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(res) : "r"(m), "r"(0x3F803F80u), "r"(s));
  return res;
}

__device__ __forceinline__ __half2 fp8x2_to_h2_m8(uint32_t u01) {
  const uint32_t u = fp8x2_to_f16x2_m8(u01);
  return *reinterpret_cast<const __half2*>(&u);
}

__device__ __forceinline__ __half2 fp8x2_odd_to_h2_m8(uint32_t u01) {
  const uint32_t u = fp8x2_odd_to_f16x2_m8(u01);
  return *reinterpret_cast<const __half2*>(&u);
}

// Single FP8 E4M3 byte -> FP32 * 2^-8 (exact, branchless, no <cuda_fp8.h> required).
__device__ __forceinline__ float fp8_e4m3_to_f32_m8(uint8_t b) {
  const uint32_t u = fp8x2_to_f16x2_m8(static_cast<uint32_t>(b));
  const __half h = *reinterpret_cast<const __half*>(&u);
  return __half2float(h);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
  return fp8_e4m3_to_f32_m8(b) * 256.0f;
}

// Convert 2 packed FP8 E4M3 scale bytes (byte 0 in bits 0..7, byte 1 in bits 8..15)
// -> float2(s0 * 2^-8, s1 * 2^-8).
__device__ __forceinline__ float2 fp8_u16_to_f2_m8(uint32_t s2) {
  const uint32_t pk = (s2 & 0xFFu) | ((s2 & 0xFF00u) << 8);
  return __half22float2(fp8x2_to_h2_m8(pk));
}

// Convert 2 packed FP8 E4M3 scale bytes (bits 0..15) -> half2(s0 * 2^7, s1 * 2^7).
// Exact for all finite FP8 E4M3 values: max 448 * 128 = 57344 <= 65504,
// min subnormal 2^-9 * 128 = 0.25 (normal FP16).
__device__ __forceinline__ __half2 fp8_u16_to_h2_x128(uint32_t s2) {
  const uint32_t pk = (s2 & 0xFFu) | ((s2 & 0xFF00u) << 8);
  return __hmul2(fp8x2_to_h2_m8(pk), __float2half2_rn(32768.0f));
}

// Convert one FP8 E4M3 scale byte -> half2(s * 2^7, s * 2^7).
__device__ __forceinline__ __half2 fp8_byte_to_h2_x128(uint32_t b) {
  uint32_t pk = b & 0xFFu;
  pk |= (pk << 16);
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

__device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, __half2 sc) {
  const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), sc);
  return *reinterpret_cast<const uint32_t*>(&r);
}

// Bit-exact SM80 LOP3 + HADD2 W4G32 offset-8 nibble pair -> signed [-8..+7] half2.
// Extracts nibbles at bits 0..3 and 16..19 of u_shifted.
__device__ __forceinline__ __half2 decode_2xu4_to_h2(uint32_t u_shifted) {
  uint32_t p;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;"
      : "=r"(p)
      : "r"(u_shifted), "r"(0x000F000Fu), "r"(0x64006400u));
  const __half2 bias =
      __halves2half2(__short_as_half(static_cast<short>(0xE408)),
                     __short_as_half(static_cast<short>(0xE408)));
  return __hadd2(*reinterpret_cast<const __half2*>(&p), bias);
}

__device__ __forceinline__ uint32_t decode_2xu4_scaled_u32(uint32_t u_shifted, __half2 sc) {
  const __half2 r = __hmul2(decode_2xu4_to_h2(u_shifted), sc);
  return *reinterpret_cast<const uint32_t*>(&r);
}

// Convert 4 consecutive BF16 elements (u01=(x0,x1), u23=(x2,x3)) into
// h_even=(x0,x2) and h_odd=(x1,x3) to match fp8x2_to_f16x2_m8 and fp8x2_odd_to_f16x2_m8.
__device__ __forceinline__ void bf16x4_to_even_odd_h2(
    uint32_t u01, uint32_t u23, __half2& h_even, __half2& h_odd) {
  h_even = __floats2half2_rn(__uint_as_float(u01 << 16), __uint_as_float(u23 << 16));
  h_odd = __floats2half2_rn(__uint_as_float(u01 & 0xFFFF0000u),
                            __uint_as_float(u23 & 0xFFFF0000u));
}

__device__ __forceinline__ uint2 bf16x4_to_even_odd_u2(uint32_t u01, uint32_t u23) {
  __half2 he, ho;
  bf16x4_to_even_odd_h2(u01, u23, he, ho);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&he),
                    *reinterpret_cast<const uint32_t*>(&ho));
}

// Convert 8 consecutive BF16 elements (uint4 v) into 4 permuted half2s:
// (x0,x4), (x1,x5), (x2,x6), (x3,x7) to match lop3_e2m1_pair and decode_2xu4_to_h2.
__device__ __forceinline__ void bf16x8_to_perm4_h2(
    uint4 v, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
  h0 = __floats2half2_rn(__uint_as_float(v.x << 16), __uint_as_float(v.z << 16));
  h1 = __floats2half2_rn(__uint_as_float(v.x & 0xFFFF0000u), __uint_as_float(v.z & 0xFFFF0000u));
  h2 = __floats2half2_rn(__uint_as_float(v.y << 16), __uint_as_float(v.w << 16));
  h3 = __floats2half2_rn(__uint_as_float(v.y & 0xFFFF0000u), __uint_as_float(v.w & 0xFFFF0000u));
}

__device__ __forceinline__ uint4 bf16x8_to_perm4_h2_u4(uint4 v) {
  __half2 h0, h1, h2, h3;
  bf16x8_to_perm4_h2(v, h0, h1, h2, h3);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

// Same permutation as bf16x8_to_perm4_h2, pre-scaled by 64.0f (2^6) for zero-hmul2 NVFP4 M=1.
__device__ __forceinline__ void bf16x8_to_perm4_h2_x64(
    uint4 v, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
  h0 = __floats2half2_rn(__uint_as_float(v.x << 16) * 64.0f, __uint_as_float(v.z << 16) * 64.0f);
  h1 = __floats2half2_rn(__uint_as_float(v.x & 0xFFFF0000u) * 64.0f,
                         __uint_as_float(v.z & 0xFFFF0000u) * 64.0f);
  h2 = __floats2half2_rn(__uint_as_float(v.y << 16) * 64.0f, __uint_as_float(v.w << 16) * 64.0f);
  h3 = __floats2half2_rn(__uint_as_float(v.y & 0xFFFF0000u) * 64.0f,
                         __uint_as_float(v.w & 0xFFFF0000u) * 64.0f);
}

__device__ __forceinline__ void mma_m16n8k16_f16(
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

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}

// ============================================================================
// Output Store Helpers
// ============================================================================

template <typename OutT>
__device__ __forceinline__ void store_gemv_out(OutT* y, size_t idx, float val, int add_residual);

template <>
__device__ __forceinline__ void store_gemv_out<__nv_bfloat16>(
    __nv_bfloat16* y, size_t idx, float val, int add_residual) {
  if (add_residual) {
    val += __bfloat162float(y[idx]);
  }
  y[idx] = __float2bfloat16_rn(val);
}

template <>
__device__ __forceinline__ void store_gemv_out<float>(
    float* y, size_t idx, float val, int /*add_residual*/) {
  y[idx] = val;
}

// ============================================================================
// Internal Helpers: FP8 Per-Row GEMV (0-sh_x L1 __ldg, <=56 regs, 8 CTAs/SM)
//   M=1: persistent contiguous warp partition, 2 rows/warp + 1-row tail, 0 barriers
//   M>=2: 128B-coalesced swap_128b_to_mma + direct-__ldg mma.m16n8k16 (N_TILE=16)
// ============================================================================

__device__ __forceinline__ void fp8_mma_chunk64_ldg(
    float (&acc)[4],
    uint4 w_lo,
    uint4 w_hi,
    const __nv_bfloat16* __restrict__ xm,
    int tm,
    int k_main,
    int K,
    int k_chunk,
    int lane) {
  const int g = lane >> 2;
  const int t = lane & 3;
  const int gk = k_chunk + (t << 4);
  uint4 xa = make_uint4(0u, 0u, 0u, 0u);
  uint4 xb = make_uint4(0u, 0u, 0u, 0u);
  if (g < tm && gk + 16 <= k_main) {
    const uint4* xv = reinterpret_cast<const uint4*>(xm + static_cast<size_t>(g) * K + gk);
    xa = __ldg(&xv[0]);
    xb = __ldg(&xv[1]);
  }
  const uint32_t lo_w[4] = {w_lo.x, w_lo.y, w_lo.z, w_lo.w};
  const uint32_t hi_w[4] = {w_hi.x, w_hi.y, w_hi.z, w_hi.w};
  const uint2 x_u2[4] = {
      bf16x4_to_even_odd_u2(xa.x, xa.y),
      bf16x4_to_even_odd_u2(xa.z, xa.w),
      bf16x4_to_even_odd_u2(xb.x, xb.y),
      bf16x4_to_even_odd_u2(xb.z, xb.w),
  };
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t a0 = fp8x2_to_f16x2_m8(lo_w[q]);
    const uint32_t a1 = fp8x2_to_f16x2_m8(hi_w[q]);
    const uint32_t a2 = fp8x2_odd_to_f16x2_m8(lo_w[q]);
    const uint32_t a3 = fp8x2_odd_to_f16x2_m8(hi_w[q]);
    mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3],
                     a0, a1, a2, a3, x_u2[q].x, x_u2[q].y,
                     acc[0], acc[1], acc[2], acc[3]);
  }
}

// 100%-coalesced 128-byte (8 lanes x 16 B) FP8 weight load + 1-shuffle remap + 2x 64-K MMAs.
__device__ __forceinline__ void fp8_load128_and_mma_ldg(
    float (&acc)[4],
    const uint8_t* __restrict__ w,
    int r_base,
    int N,
    int K,
    int k16_total,
    int k_main,
    int n_chunks64,
    int c2,
    const __nv_bfloat16* __restrict__ xm,
    int tm,
    int lane) {
  const int rg = lane >> 3;      // 0..3
  const int kc = lane & 7;       // 0..7 -> 8 * 16 B = 128 B full cache line!
  const int kc_hi = kc >> 2;     // 0 or 1
  const int col_u4 = c2 * 8 + kc;
  const bool v_col = (col_u4 < k16_total);

  const int re0 = r_base + rg * 2;
  const int ro0 = re0 + 1;
  const int re1 = re0 + 8;
  const int ro1 = re1 + 1;

  uint4 we0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 wo0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 we1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 wo1 = make_uint4(0u, 0u, 0u, 0u);
  if (v_col) {
    if (re0 < N) we0 = __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(re0) * K) + col_u4);
    if (ro0 < N) wo0 = __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(ro0) * K) + col_u4);
    if (re1 < N) we1 = __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(re1) * K) + col_u4);
    if (ro1 < N) wo1 = __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(ro1) * K) + col_u4);
  }

  uint4 lo0, lo1, hi0, hi1;
  swap_128b_to_mma(we0, wo0, kc_hi, lo0, lo1);
  swap_128b_to_mma(we1, wo1, kc_hi, hi0, hi1);

  fp8_mma_chunk64_ldg(acc, lo0, hi0, xm, tm, k_main, K, c2 * 128, lane);
  if (c2 * 2 + 1 < n_chunks64) {
    fp8_mma_chunk64_ldg(acc, lo1, hi1, xm, tm, k_main, K, c2 * 128 + 64, lane);
  }
}

template <typename OutT>
__device__ __forceinline__ void fp8_gemv_m1_ldg_impl(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ scale,
    OutT* __restrict__ y,
    int N,
    int K,
    int add_residual) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int k16 = ((K & 15) == 0) ? (K >> 4) : 0;
  const int k_tail = k16 << 4;

  // Persistent contiguous warp partition, 0 B SMEM, 0 barriers, X fits 19x in 189 KiB L1!
  const int total_warps = static_cast<int>(gridDim.x) * 4;
  const int global_warp = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const int r_begin = static_cast<int>((static_cast<int64_t>(global_warp) * N) / total_warps);
  const int r_end = static_cast<int>((static_cast<int64_t>(global_warp + 1) * N) / total_warps);
  const uint4* xv = reinterpret_cast<const uint4*>(x);

  int r0 = r_begin;
  for (; r0 + 1 < r_end; r0 += 2) {
    const uint8_t* wr0 = w + static_cast<size_t>(r0) * K;
    const uint8_t* wr1 = wr0 + K;
    const uint4* wv0 = reinterpret_cast<const uint4*>(wr0);
    const uint4* wv1 = reinterpret_cast<const uint4*>(wr1);

    float f0 = 0.0f, f1 = 0.0f;
    for (int i = lane; i < k16; i += 32) {
      const uint4 w0 = __ldg(&wv0[i]);
      const uint4 w1 = __ldg(&wv1[i]);
      const uint4 xa = __ldg(&xv[i * 2]);
      const uint4 xb = __ldg(&xv[i * 2 + 1]);
      __half2 xe[4], xo[4];
      bf16x4_to_even_odd_h2(xa.x, xa.y, xe[0], xo[0]);
      bf16x4_to_even_odd_h2(xa.z, xa.w, xe[1], xo[1]);
      bf16x4_to_even_odd_h2(xb.x, xb.y, xe[2], xo[2]);
      bf16x4_to_even_odd_h2(xb.z, xb.w, xe[3], xo[3]);

      const uint32_t u0[4] = {w0.x, w0.y, w0.z, w0.w};
      const uint32_t u1[4] = {w1.x, w1.y, w1.z, w1.w};
      __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        a0 = __hfma2(fp8x2_to_h2_m8(u0[g]), xe[g], a0);
        a0 = __hfma2(fp8x2_odd_to_h2_m8(u0[g]), xo[g], a0);
        a1 = __hfma2(fp8x2_to_h2_m8(u1[g]), xe[g], a1);
        a1 = __hfma2(fp8x2_odd_to_h2_m8(u1[g]), xo[g], a1);
      }
      float2 s;
      s = __half22float2(a0); f0 += s.x + s.y;
      s = __half22float2(a1); f1 += s.x + s.y;
    }
    for (int j = k_tail + lane; j < K; j += 32) {
      const float xj = ldg_bf16_to_f32(&x[j]);
      f0 = fmaf(fp8_e4m3_to_f32_m8(__ldg(&wr0[j])), xj, f0);
      f1 = fmaf(fp8_e4m3_to_f32_m8(__ldg(&wr1[j])), xj, f1);
    }
    f0 = warp_reduce_sum(f0);
    f1 = warp_reduce_sum(f1);
    if (lane == 0) {
      store_gemv_out(y, static_cast<size_t>(r0),     f0 * (256.0f * ldg_bf16_to_f32(&scale[r0])),     add_residual);
      store_gemv_out(y, static_cast<size_t>(r0 + 1), f1 * (256.0f * ldg_bf16_to_f32(&scale[r0 + 1])), add_residual);
    }
  }
  if (r0 < r_end) {
    const uint8_t* wr0 = w + static_cast<size_t>(r0) * K;
    const uint4* wv0 = reinterpret_cast<const uint4*>(wr0);
    float f0 = 0.0f;
    for (int i = lane; i < k16; i += 32) {
      const uint4 w0 = __ldg(&wv0[i]);
      const uint4 xa = __ldg(&xv[i * 2]);
      const uint4 xb = __ldg(&xv[i * 2 + 1]);
      __half2 xe, xo, a0 = __float2half2_rn(0.0f);
      bf16x4_to_even_odd_h2(xa.x, xa.y, xe, xo);
      a0 = __hfma2(fp8x2_to_h2_m8(w0.x), xe, a0);
      a0 = __hfma2(fp8x2_odd_to_h2_m8(w0.x), xo, a0);
      bf16x4_to_even_odd_h2(xa.z, xa.w, xe, xo);
      a0 = __hfma2(fp8x2_to_h2_m8(w0.y), xe, a0);
      a0 = __hfma2(fp8x2_odd_to_h2_m8(w0.y), xo, a0);
      bf16x4_to_even_odd_h2(xb.x, xb.y, xe, xo);
      a0 = __hfma2(fp8x2_to_h2_m8(w0.z), xe, a0);
      a0 = __hfma2(fp8x2_odd_to_h2_m8(w0.z), xo, a0);
      bf16x4_to_even_odd_h2(xb.z, xb.w, xe, xo);
      a0 = __hfma2(fp8x2_to_h2_m8(w0.w), xe, a0);
      a0 = __hfma2(fp8x2_odd_to_h2_m8(w0.w), xo, a0);
      const float2 s = __half22float2(a0);
      f0 += s.x + s.y;
    }
    for (int j = k_tail + lane; j < K; j += 32) {
      f0 = fmaf(fp8_e4m3_to_f32_m8(__ldg(&wr0[j])), ldg_bf16_to_f32(&x[j]), f0);
    }
    f0 = warp_reduce_sum(f0);
    if (lane == 0) {
      store_gemv_out(y, static_cast<size_t>(r0), f0 * (256.0f * ldg_bf16_to_f32(&scale[r0])), add_residual);
    }
  }
}

// Transposed Tensor Core mma.sync.m16n8k16 FP8 GEMV for M>=2:
//   N_TILE=16, 4 K-warps, 128B coalesced W loads, direct L1-cached __ldg of X,
//   0 K-loop barriers, only 2,560 B sh_red (189 KiB L1!) & <=56 regs -> 8 CTAs/SM!
template <typename OutT>
__device__ __forceinline__ void fp8_gemv_tc_n16_ldg_impl(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ scale,
    OutT* __restrict__ y,
    float* __restrict__ sh_red,
    int M,
    int N,
    int K,
    int add_residual) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int k16_total = ((K & 15) == 0) ? (K >> 4) : 0;
  const int k_main = k16_total << 4;
  const int n_chunks64 = (k16_total + 3) >> 2;
  const int n_c128 = (k16_total + 7) >> 3;
  const int stride_cta = static_cast<int>(gridDim.x) * 16;

  for (int m_base = 0; m_base < M; m_base += 8) {
    const int tm = min(8, M - m_base);
    const __nv_bfloat16* xm = x + static_cast<size_t>(m_base) * K;
    OutT* ym = y + static_cast<size_t>(m_base) * N;

    for (int r_cta = static_cast<int>(blockIdx.x) * 16; r_cta < N; r_cta += stride_cta) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int c2 = warp_id; c2 < n_c128; c2 += 4) {
        fp8_load128_and_mma_ldg(acc, w, r_cta, N, K, k16_total, k_main, n_chunks64, c2, xm, tm, lane);
      }

      sh_red[(warp_id * 8 + 2 * t) * 20 + g]          = acc[0];
      sh_red[(warp_id * 8 + 2 * t + 1) * 20 + g]      = acc[1];
      sh_red[(warp_id * 8 + 2 * t) * 20 + g + 8]      = acc[2];
      sh_red[(warp_id * 8 + 2 * t + 1) * 20 + g + 8]  = acc[3];
      __syncthreads();

      const int m_loc = tid >> 4;
      const int n_loc = tid & 15;
      const int gn = r_cta + n_loc;
      if (m_loc < tm && gn < N) {
        float sum =
            (sh_red[(0 * 8 + m_loc) * 20 + n_loc] + sh_red[(1 * 8 + m_loc) * 20 + n_loc]) +
            (sh_red[(2 * 8 + m_loc) * 20 + n_loc] + sh_red[(3 * 8 + m_loc) * 20 + n_loc]);
        if (k_main < K) {
          const uint8_t* wr = w + static_cast<size_t>(gn) * K;
          const __nv_bfloat16* xr = xm + static_cast<size_t>(m_loc) * K;
          for (int j = k_main; j < K; ++j) {
            sum = fmaf(fp8_e4m3_to_f32_m8(__ldg(&wr[j])), ldg_bf16_to_f32(&xr[j]), sum);
          }
        }
        const float sc = 256.0f * ldg_bf16_to_f32(&scale[gn]);
        store_gemv_out(ym, static_cast<size_t>(m_loc) * N + gn, sum * sc, add_residual);
      }
      if (r_cta + stride_cta < N || m_base + 8 < M) {
        __syncthreads();
      }
    }
  }
}

// ============================================================================
// Internal Helpers: NVFP4 Decode & GEMV (0-sh_x L1 __ldg, Pure FP16 HMMA)
//   M=1: direct L1 __ldg of X, 0 barriers, <=42 regs -> 8 CTAs/SM
//   M>=2: 128B coalesced W loads + pure FP16 HMMA (0 F2F on W!), 0 K-barriers
// ============================================================================

__device__ __forceinline__ float dot16_nvfp4_x64_h2(
    uint32_t w_lo, uint32_t w_hi,
    __half2 x0, __half2 x1, __half2 x2, __half2 x3,
    __half2 x4, __half2 x5, __half2 x6, __half2 x7,
    float sc_m8) {
  __half2 acc = __float2half2_rn(0.0f);
  acc = __hfma2(lop3_e2m1_pair(w_lo << 9, w_lo << 12), x0, acc);
  acc = __hfma2(lop3_e2m1_pair(w_lo << 5, w_lo << 8),  x1, acc);
  acc = __hfma2(lop3_e2m1_pair(w_lo << 1, w_lo << 4),  x2, acc);
  acc = __hfma2(lop3_e2m1_pair(w_lo >> 3, w_lo),       x3, acc);
  acc = __hfma2(lop3_e2m1_pair(w_hi << 9, w_hi << 12), x4, acc);
  acc = __hfma2(lop3_e2m1_pair(w_hi << 5, w_hi << 8),  x5, acc);
  acc = __hfma2(lop3_e2m1_pair(w_hi << 1, w_hi << 4),  x6, acc);
  acc = __hfma2(lop3_e2m1_pair(w_hi >> 3, w_hi),       x7, acc);
  const float2 f = __half22float2(acc);
  return (f.x + f.y) * sc_m8;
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

// Pure FP16 HMMA NVFP4 chunk128: ZERO F2F/F2FP on W (pure LOP3 + HMUL2) + direct L1/L2 __ldg of X!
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
    mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3],
                     a0, a1, a2, a3, xv.x, xv.y,
                     acc[0], acc[1], acc[2], acc[3]);

    const uint32_t b0 = hmul2_u32(lop3_e2m1_u32(ul << 1, ul << 4),  sc_lo);
    const uint32_t b1 = hmul2_u32(lop3_e2m1_u32(uh << 1, uh << 4),  sc_hi);
    const uint32_t b2 = hmul2_u32(lop3_e2m1_u32(ul >> 3, ul),       sc_lo);
    const uint32_t b3 = hmul2_u32(lop3_e2m1_u32(uh >> 3, uh),       sc_hi);
    mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3],
                     b0, b1, b2, b3, xv.z, xv.w,
                     acc[0], acc[1], acc[2], acc[3]);
  }
}

// 100%-coalesced 128-byte (8 lanes x 16 B = 256 weights) NVFP4 load + 1-shuffle remap + 2x 128-K FP16 MMAs.
template <bool Aligned32>
__device__ __forceinline__ void nvfp4_load128_and_mma_f16_ldg(
    float (&acc)[4],
    const uint8_t* __restrict__ w_lo_mat,
    const uint8_t* __restrict__ s_lo_mat,
    int r_lo_base,
    const uint8_t* __restrict__ w_hi_mat,
    const uint8_t* __restrict__ s_hi_mat,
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
  const int rg = lane >> 3;      // 0..3
  const int kc = lane & 7;       // 0..7 -> 8 * 16 B = 128 B full cache line!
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
      wle = ldg_nvfp4_u4_t<Aligned32>(w_lo_mat + static_cast<size_t>(rle) * w_row_bytes, b_abs, k16);
      sle = ldg_nvfp4_s2_t<Aligned32>(s_lo_mat + static_cast<size_t>(rle) * k16, b_abs, k16);
    }
    if (rlo < N) {
      wlo = ldg_nvfp4_u4_t<Aligned32>(w_lo_mat + static_cast<size_t>(rlo) * w_row_bytes, b_abs, k16);
      slo = ldg_nvfp4_s2_t<Aligned32>(s_lo_mat + static_cast<size_t>(rlo) * k16, b_abs, k16);
    }
    if (rhe < N) {
      whe = ldg_nvfp4_u4_t<Aligned32>(w_hi_mat + static_cast<size_t>(rhe) * w_row_bytes, b_abs, k16);
      she = ldg_nvfp4_s2_t<Aligned32>(s_hi_mat + static_cast<size_t>(rhe) * k16, b_abs, k16);
    }
    if (rho < N) {
      who = ldg_nvfp4_u4_t<Aligned32>(w_hi_mat + static_cast<size_t>(rho) * w_row_bytes, b_abs, k16);
      sho = ldg_nvfp4_s2_t<Aligned32>(s_hi_mat + static_cast<size_t>(rho) * k16, b_abs, k16);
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
__device__ __forceinline__ void nvfp4_gate_up_swiglu_impl(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ s_gate,
    float gs_gate,
    const uint8_t* __restrict__ w_up,
    const uint8_t* __restrict__ s_up,
    float gs_up,
    __nv_bfloat16* __restrict__ y,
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
    // 0 B SMEM, 0 barriers, full 192 KiB L1 cache, 1 (gate,up) pair (= 2 W rows) per warp iter!
    const float g_sc = gs_gate * 65536.0f;
    const float u_sc = gs_up * 65536.0f;
    const int total_warps = static_cast<int>(gridDim.x) * 4;
    const int global_warp = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int r_begin = static_cast<int>((static_cast<int64_t>(global_warp) * N) / total_warps);
    const int r_end = static_cast<int>((static_cast<int64_t>(global_warp + 1) * N) / total_warps);
    const uint4* xv = reinterpret_cast<const uint4*>(x);

    for (int r = r_begin; r < r_end; ++r) {
      const size_t w_off = static_cast<size_t>(r) * w_row_bytes;
      const size_t s_off = static_cast<size_t>(r) * k16;
      const uint8_t* wg = w_gate + w_off;
      const uint8_t* wu = w_up + w_off;
      const uint8_t* sg = s_gate + s_off;
      const uint8_t* su = s_up + s_off;

      float fg = 0.0f, fu = 0.0f;
      for (int b = lane; b < k32_ceil; b += 32) {
        const uint4 gw = ldg_nvfp4_u4_t<Aligned32>(wg, b, k16);
        const uint4 uw = ldg_nvfp4_u4_t<Aligned32>(wu, b, k16);
        const float2 fgs = fp8_u16_to_f2_m8(ldg_nvfp4_s2_t<Aligned32>(sg, b, k16));
        const float2 fus = fp8_u16_to_f2_m8(ldg_nvfp4_s2_t<Aligned32>(su, b, k16));

        __half2 x0, x1, x2, x3, x4, x5, x6, x7;
        bf16x8_to_perm4_h2_x64(__ldg(&xv[b * 4 + 0]), x0, x1, x2, x3);
        bf16x8_to_perm4_h2_x64(__ldg(&xv[b * 4 + 1]), x4, x5, x6, x7);
        fg += dot16_nvfp4_x64_h2(gw.x, gw.y, x0, x1, x2, x3, x4, x5, x6, x7, fgs.x);
        fu += dot16_nvfp4_x64_h2(uw.x, uw.y, x0, x1, x2, x3, x4, x5, x6, x7, fus.x);

        if (Aligned32 || (b * 2 + 1 < k16)) {
          bf16x8_to_perm4_h2_x64(__ldg(&xv[b * 4 + 2]), x0, x1, x2, x3);
          bf16x8_to_perm4_h2_x64(__ldg(&xv[b * 4 + 3]), x4, x5, x6, x7);
          fg += dot16_nvfp4_x64_h2(gw.z, gw.w, x0, x1, x2, x3, x4, x5, x6, x7, fgs.y);
          fu += dot16_nvfp4_x64_h2(uw.z, uw.w, x0, x1, x2, x3, x4, x5, x6, x7, fus.y);
        }
      }
      fg = warp_reduce_sum(fg);
      fu = warp_reduce_sum(fu);
      if (lane == 0) {
        const float gv = fg * g_sc;
        const float uv = fu * u_sc;
        y[r] = __float2bfloat16_rn((gv / (1.0f + __expf(-gv))) * uv);
      }
    }
    return;
  }

  // M >= 2: Pure FP16 HMMA (ZERO F2F on W!), 0 B SMEM, 0 barriers, full 192 KiB L1!
  //   N_TILE=32 (gate,up) pairs = 64 W rows/CTA (4 warps x 8 pairs/warp, ONLY acc[4]!).
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m0 = 2 * t;
  const int m1 = m0 + 1;
  const int n_chunks128 = (k32_ceil + 3) >> 2;
  const int n_c256 = (k32_ceil + 7) >> 3;
  const int stride_cta = static_cast<int>(gridDim.x) * 32;
  const float g_sc = gs_gate * 128.0f;
  const float u_sc = gs_up * 128.0f;

  for (int m_base = 0; m_base < M; m_base += 8) {
    const int tm = min(8, M - m_base);
    const __nv_bfloat16* xm = x + static_cast<size_t>(m_base) * K;
    __nv_bfloat16* ym = y + static_cast<size_t>(m_base) * N;

    for (int r_cta = static_cast<int>(blockIdx.x) * 32; r_cta < N; r_cta += stride_cta) {
      const int rb = r_cta + warp_id * 8;
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

      for (int c2 = 0; c2 < n_c256; ++c2) {
        nvfp4_load128_and_mma_f16_ldg<Aligned32>(
            acc, w_gate, s_gate, rb, w_up, s_up, rb,
            N, K, w_row_bytes, k16, k32_ceil, n_chunks128, c2, xm, tm, lane);
      }

      const int row = rb + g;
      if (row < N) {
        if (m0 < tm) {
          const float gv = acc[0] * g_sc, uv = acc[2] * u_sc;
          ym[static_cast<size_t>(m0) * N + row] = __float2bfloat16_rn((gv / (1.0f + __expf(-gv))) * uv);
        }
        if (m1 < tm) {
          const float gv = acc[1] * g_sc, uv = acc[3] * u_sc;
          ym[static_cast<size_t>(m1) * N + row] = __float2bfloat16_rn((gv / (1.0f + __expf(-gv))) * uv);
        }
      }
    }
  }
}

template <bool Aligned32>
__device__ __forceinline__ void nvfp4_down_add_impl(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ s,
    float gs,
    __nv_bfloat16* __restrict__ residual,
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
    // Direct L1 __ldg of X (34.8 KiB fits 5.4x in 189 KiB L1!), 0 barriers, <=40 regs -> 8 CTAs/SM!
    const float sc_out = gs * 65536.0f;
    const int total_warps = static_cast<int>(gridDim.x) * 4;
    const int global_warp = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int r_begin = static_cast<int>((static_cast<int64_t>(global_warp) * N) / total_warps);
    const int r_end = static_cast<int>((static_cast<int64_t>(global_warp + 1) * N) / total_warps);
    const uint4* xv = reinterpret_cast<const uint4*>(x);

    int r0 = r_begin;
    for (; r0 + 1 < r_end; r0 += 2) {
      const uint8_t* wv0 = w + static_cast<size_t>(r0) * w_row_bytes;
      const uint8_t* wv1 = wv0 + w_row_bytes;
      const uint8_t* sv0 = s + static_cast<size_t>(r0) * k16;
      const uint8_t* sv1 = sv0 + k16;

      float f0 = 0.0f, f1 = 0.0f;
      for (int b = lane; b < k32_ceil; b += 32) {
        const uint4 w0 = ldg_nvfp4_u4_t<Aligned32>(wv0, b, k16);
        const uint4 w1 = ldg_nvfp4_u4_t<Aligned32>(wv1, b, k16);
        const float2 fs0 = fp8_u16_to_f2_m8(ldg_nvfp4_s2_t<Aligned32>(sv0, b, k16));
        const float2 fs1 = fp8_u16_to_f2_m8(ldg_nvfp4_s2_t<Aligned32>(sv1, b, k16));

        __half2 x0, x1, x2, x3, x4, x5, x6, x7;
        bf16x8_to_perm4_h2_x64(__ldg(&xv[b * 4 + 0]), x0, x1, x2, x3);
        bf16x8_to_perm4_h2_x64(__ldg(&xv[b * 4 + 1]), x4, x5, x6, x7);
        f0 += dot16_nvfp4_x64_h2(w0.x, w0.y, x0, x1, x2, x3, x4, x5, x6, x7, fs0.x);
        f1 += dot16_nvfp4_x64_h2(w1.x, w1.y, x0, x1, x2, x3, x4, x5, x6, x7, fs1.x);

        if (Aligned32 || (b * 2 + 1 < k16)) {
          bf16x8_to_perm4_h2_x64(__ldg(&xv[b * 4 + 2]), x0, x1, x2, x3);
          bf16x8_to_perm4_h2_x64(__ldg(&xv[b * 4 + 3]), x4, x5, x6, x7);
          f0 += dot16_nvfp4_x64_h2(w0.z, w0.w, x0, x1, x2, x3, x4, x5, x6, x7, fs0.y);
          f1 += dot16_nvfp4_x64_h2(w1.z, w1.w, x0, x1, x2, x3, x4, x5, x6, x7, fs1.y);
        }
      }
      f0 = warp_reduce_sum(f0);
      f1 = warp_reduce_sum(f1);
      if (lane == 0) {
        store_gemv_out(residual, static_cast<size_t>(r0),     f0 * sc_out, 1);
        store_gemv_out(residual, static_cast<size_t>(r0 + 1), f1 * sc_out, 1);
      }
    }
    if (r0 < r_end) {
      const uint8_t* wv0 = w + static_cast<size_t>(r0) * w_row_bytes;
      const uint8_t* sv0 = s + static_cast<size_t>(r0) * k16;
      float f0 = 0.0f;
      for (int b = lane; b < k32_ceil; b += 32) {
        const uint4 w0 = ldg_nvfp4_u4_t<Aligned32>(wv0, b, k16);
        const float2 fs0 = fp8_u16_to_f2_m8(ldg_nvfp4_s2_t<Aligned32>(sv0, b, k16));
        __half2 x0, x1, x2, x3, x4, x5, x6, x7;
        bf16x8_to_perm4_h2_x64(__ldg(&xv[b * 4 + 0]), x0, x1, x2, x3);
        bf16x8_to_perm4_h2_x64(__ldg(&xv[b * 4 + 1]), x4, x5, x6, x7);
        f0 += dot16_nvfp4_x64_h2(w0.x, w0.y, x0, x1, x2, x3, x4, x5, x6, x7, fs0.x);
        if (Aligned32 || (b * 2 + 1 < k16)) {
          bf16x8_to_perm4_h2_x64(__ldg(&xv[b * 4 + 2]), x0, x1, x2, x3);
          bf16x8_to_perm4_h2_x64(__ldg(&xv[b * 4 + 3]), x4, x5, x6, x7);
          f0 += dot16_nvfp4_x64_h2(w0.z, w0.w, x0, x1, x2, x3, x4, x5, x6, x7, fs0.y);
        }
      }
      f0 = warp_reduce_sum(f0);
      if (lane == 0) {
        store_gemv_out(residual, static_cast<size_t>(r0), f0 * sc_out, 1);
      }
    }
    return;
  }

  // M >= 2: Pure FP16 HMMA (ZERO F2F on W!), N_TILE=16, 4 K-warps, 0 K-loop barriers,
  //   only 2,560 B sh_red (189 KiB L1!) & <=64 regs (0 B spills) -> 8 CTAs/SM!
  for (int m_base = 0; m_base < M; m_base += 8) {
    const int tm = min(8, M - m_base);
    const __nv_bfloat16* xm = x + static_cast<size_t>(m_base) * K;
    const int stride_cta = static_cast<int>(gridDim.x) * 16;

    for (int r_cta = static_cast<int>(blockIdx.x) * 16; r_cta < N; r_cta += stride_cta) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const int n_chunks128 = (k32_ceil + 3) >> 2;
      const int n_c256 = (k32_ceil + 7) >> 3;
      for (int c2 = warp_id; c2 < n_c256; c2 += 4) {
        nvfp4_load128_and_mma_f16_ldg<Aligned32>(
            acc, w, s, r_cta, w, s, r_cta + 8,
            N, K, w_row_bytes, k16, k32_ceil, n_chunks128, c2, xm, tm, lane);
      }

      const int g = lane >> 2;
      const int t = lane & 3;
      sh_red[(warp_id * 8 + 2 * t) * 20 + g]          = acc[0];
      sh_red[(warp_id * 8 + 2 * t + 1) * 20 + g]      = acc[1];
      sh_red[(warp_id * 8 + 2 * t) * 20 + g + 8]      = acc[2];
      sh_red[(warp_id * 8 + 2 * t + 1) * 20 + g + 8]  = acc[3];
      __syncthreads();

      const int m_loc = tid >> 4;
      const int n_loc = tid & 15;
      const int gn = r_cta + n_loc;
      if (m_loc < tm && gn < N) {
        const float sum =
            (sh_red[(0 * 8 + m_loc) * 20 + n_loc] + sh_red[(1 * 8 + m_loc) * 20 + n_loc]) +
            (sh_red[(2 * 8 + m_loc) * 20 + n_loc] + sh_red[(3 * 8 + m_loc) * 20 + n_loc]);
        __nv_bfloat16* rm = residual + static_cast<size_t>(m_base) * N;
        store_gemv_out(rm, static_cast<size_t>(m_loc) * N + gn, sum * (gs * 128.0f), 1);
      }
      if (r_cta + stride_cta < N || m_base + 8 < M) {
        __syncthreads();
      }
    }
  }
}

// ============================================================================
// Internal Helpers: W4G32 Decode & GEMV (0-sh_x L1 __ldg, <=56 regs, 0 spills!)
// ============================================================================

// 4-row interleaved W4G32 group-32 dot product for lm_head_w4g32_m1 (8 LDS.64 instead of 32!)
__device__ __forceinline__ void dot32_w4g32_4row_shx(
    uint4 w0, uint4 w1, uint4 w2, uint4 w3,
    const __half2* __restrict__ x16,
    float s0, float s1, float s2, float s3,
    float& f0, float& f1, float& f2, float& f3) {
  __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
  __half2 a2 = __float2half2_rn(0.0f), a3 = __float2half2_rn(0.0f);
  const uint32_t ws[4][4] = {
      {w0.x, w0.y, w0.z, w0.w},
      {w1.x, w1.y, w1.z, w1.w},
      {w2.x, w2.y, w2.z, w2.w},
      {w3.x, w3.y, w3.z, w3.w},
  };
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint2 xa = *reinterpret_cast<const uint2*>(x16 + q * 4);
    const uint2 xb = *reinterpret_cast<const uint2*>(x16 + q * 4 + 2);
    const __half2 x0 = *reinterpret_cast<const __half2*>(&xa.x);
    const __half2 x1 = *reinterpret_cast<const __half2*>(&xa.y);
    const __half2 x2 = *reinterpret_cast<const __half2*>(&xb.x);
    const __half2 x3 = *reinterpret_cast<const __half2*>(&xb.y);
    const uint32_t u0 = ws[0][q], u1 = ws[1][q], u2 = ws[2][q], u3 = ws[3][q];
    a0 = __hfma2(decode_2xu4_to_h2(u0),       x0, a0);
    a0 = __hfma2(decode_2xu4_to_h2(u0 >> 4),  x1, a0);
    a0 = __hfma2(decode_2xu4_to_h2(u0 >> 8),  x2, a0);
    a0 = __hfma2(decode_2xu4_to_h2(u0 >> 12), x3, a0);
    a1 = __hfma2(decode_2xu4_to_h2(u1),       x0, a1);
    a1 = __hfma2(decode_2xu4_to_h2(u1 >> 4),  x1, a1);
    a1 = __hfma2(decode_2xu4_to_h2(u1 >> 8),  x2, a1);
    a1 = __hfma2(decode_2xu4_to_h2(u1 >> 12), x3, a1);
    a2 = __hfma2(decode_2xu4_to_h2(u2),       x0, a2);
    a2 = __hfma2(decode_2xu4_to_h2(u2 >> 4),  x1, a2);
    a2 = __hfma2(decode_2xu4_to_h2(u2 >> 8),  x2, a2);
    a2 = __hfma2(decode_2xu4_to_h2(u2 >> 12), x3, a2);
    a3 = __hfma2(decode_2xu4_to_h2(u3),       x0, a3);
    a3 = __hfma2(decode_2xu4_to_h2(u3 >> 4),  x1, a3);
    a3 = __hfma2(decode_2xu4_to_h2(u3 >> 8),  x2, a3);
    a3 = __hfma2(decode_2xu4_to_h2(u3 >> 12), x3, a3);
  }
  float2 t;
  t = __half22float2(a0); f0 += (t.x + t.y) * s0;
  t = __half22float2(a1); f1 += (t.x + t.y) * s1;
  t = __half22float2(a2); f2 += (t.x + t.y) * s2;
  t = __half22float2(a3); f3 += (t.x + t.y) * s3;
}

__device__ __forceinline__ void w4g32_mma_f16_chunk128_ldg(
    float (&acc)[4],
    uint4 w_lo,
    uint32_t sc_lo_u32,
    uint4 w_hi,
    uint32_t sc_hi_u32,
    const __nv_bfloat16* __restrict__ xm,
    int tm,
    int K,
    int k_chunk,
    int lane) {
  const int g = lane >> 2;
  const int t = lane & 3;
  const __half2 sc_lo = *reinterpret_cast<const __half2*>(&sc_lo_u32);
  const __half2 sc_hi = *reinterpret_cast<const __half2*>(&sc_hi_u32);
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
    const uint32_t ul = lo_w[q];
    const uint32_t uh = hi_w[q];

    const uint32_t a0 = decode_2xu4_scaled_u32(ul,      sc_lo);
    const uint32_t a1 = decode_2xu4_scaled_u32(uh,      sc_hi);
    const uint32_t a2 = decode_2xu4_scaled_u32(ul >> 4, sc_lo);
    const uint32_t a3 = decode_2xu4_scaled_u32(uh >> 4, sc_hi);
    mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3],
                     a0, a1, a2, a3, xv.x, xv.y,
                     acc[0], acc[1], acc[2], acc[3]);

    const uint32_t b0 = decode_2xu4_scaled_u32(ul >> 8,  sc_lo);
    const uint32_t b1 = decode_2xu4_scaled_u32(uh >> 8,  sc_hi);
    const uint32_t b2 = decode_2xu4_scaled_u32(ul >> 12, sc_lo);
    const uint32_t b3 = decode_2xu4_scaled_u32(uh >> 12, sc_hi);
    mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3],
                     b0, b1, b2, b3, xv.z, xv.w,
                     acc[0], acc[1], acc[2], acc[3]);
  }
}

// 100%-coalesced 128-byte W4G32 load + 1-shuffle remap + 2x 128-K FP16 MMAs (direct __ldg of X!).
__device__ __forceinline__ void w4g32_load128_and_mma_ldg(
    float (&acc)[4],
    const uint8_t* __restrict__ w_packed,
    const __half* __restrict__ scale,
    int r_base,
    int N,
    int K,
    size_t w_row_bytes,
    int ng,
    int n_chunks128,
    int c2,
    const __nv_bfloat16* __restrict__ xm,
    int tm,
    int lane) {
  const int rg = lane >> 3;
  const int kc = lane & 7;
  const int kc_hi = kc >> 2;
  const int g_abs = c2 * 8 + kc;
  const bool v_col = (g_abs < ng);

  const int re0 = r_base + rg * 2;
  const int ro0 = re0 + 1;
  const int re1 = re0 + 8;
  const int ro1 = re1 + 1;

  uint4 we0 = make_uint4(0u, 0u, 0u, 0u), wo0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 we1 = make_uint4(0u, 0u, 0u, 0u), wo1 = make_uint4(0u, 0u, 0u, 0u);
  uint32_t se0 = 0u, so0 = 0u, se1 = 0u, so1 = 0u;

  if (v_col) {
    if (re0 < N) {
      we0 = __ldg(reinterpret_cast<const uint4*>(w_packed + static_cast<size_t>(re0) * w_row_bytes) + g_abs);
      se0 = ldg_f16_to_h2_u32(scale + static_cast<size_t>(re0) * ng + g_abs);
    }
    if (ro0 < N) {
      wo0 = __ldg(reinterpret_cast<const uint4*>(w_packed + static_cast<size_t>(ro0) * w_row_bytes) + g_abs);
      so0 = ldg_f16_to_h2_u32(scale + static_cast<size_t>(ro0) * ng + g_abs);
    }
    if (re1 < N) {
      we1 = __ldg(reinterpret_cast<const uint4*>(w_packed + static_cast<size_t>(re1) * w_row_bytes) + g_abs);
      se1 = ldg_f16_to_h2_u32(scale + static_cast<size_t>(re1) * ng + g_abs);
    }
    if (ro1 < N) {
      wo1 = __ldg(reinterpret_cast<const uint4*>(w_packed + static_cast<size_t>(ro1) * w_row_bytes) + g_abs);
      so1 = ldg_f16_to_h2_u32(scale + static_cast<size_t>(ro1) * ng + g_abs);
    }
  }

  uint4 lo0, lo1, hi0, hi1;
  uint32_t sl0, sl1, sh0, sh1;
  swap_128b_to_mma(we0, wo0, kc_hi, lo0, lo1);
  swap_128b_to_mma(we1, wo1, kc_hi, hi0, hi1);
  swap_scale_to_mma(se0, so0, kc_hi, sl0, sl1);
  swap_scale_to_mma(se1, so1, kc_hi, sh0, sh1);

  w4g32_mma_f16_chunk128_ldg(acc, lo0, sl0, hi0, sh0, xm, tm, K, c2 * 256, lane);
  if (c2 * 2 + 1 < n_chunks128) {
    w4g32_mma_f16_chunk128_ldg(acc, lo1, sl1, hi1, sh1, xm, tm, K, c2 * 256 + 128, lane);
  }
}

template <typename OutT>
__device__ __forceinline__ void w4g32_gemv_dispatch(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const __half* __restrict__ scale,
    OutT* __restrict__ y,
    float* __restrict__ sh_red,
    int M,
    int N,
    int K,
    int add_residual) {
  if (M <= 0 || N <= 0 || K <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int ng = K >> 5;
  const size_t w_row_bytes = static_cast<size_t>(K >> 1);

  if (M == 1) {
    const int total_warps = static_cast<int>(gridDim.x) * 4;
    const int global_warp = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int r_begin = static_cast<int>((static_cast<int64_t>(global_warp) * N) / total_warps);
    const int r_end = static_cast<int>((static_cast<int64_t>(global_warp + 1) * N) / total_warps);
    const uint4* xv = reinterpret_cast<const uint4*>(x);

    int r0 = r_begin;
    for (; r0 + 1 < r_end; r0 += 2) {
      const uint4* wv0 = reinterpret_cast<const uint4*>(w_packed + static_cast<size_t>(r0) * w_row_bytes);
      const uint4* wv1 = reinterpret_cast<const uint4*>(w_packed + static_cast<size_t>(r0 + 1) * w_row_bytes);
      const __half* sv0 = scale + static_cast<size_t>(r0) * ng;
      const __half* sv1 = sv0 + ng;

      float f0 = 0.0f, f1 = 0.0f;
      for (int g = lane; g < ng; g += 32) {
        const uint4 w0 = __ldg(&wv0[g]);
        const uint4 w1 = __ldg(&wv1[g]);
        const float s0 = ldg_f16_to_f32(&sv0[g]);
        const float s1 = ldg_f16_to_f32(&sv1[g]);
        const uint32_t u0[4] = {w0.x, w0.y, w0.z, w0.w};
        const uint32_t u1[4] = {w1.x, w1.y, w1.z, w1.w};
        __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          __half2 x0, x1, x2, x3;
          bf16x8_to_perm4_h2(__ldg(&xv[g * 4 + q]), x0, x1, x2, x3);
          a0 = __hfma2(decode_2xu4_to_h2(u0[q]),       x0, a0);
          a0 = __hfma2(decode_2xu4_to_h2(u0[q] >> 4),  x1, a0);
          a0 = __hfma2(decode_2xu4_to_h2(u0[q] >> 8),  x2, a0);
          a0 = __hfma2(decode_2xu4_to_h2(u0[q] >> 12), x3, a0);
          a1 = __hfma2(decode_2xu4_to_h2(u1[q]),       x0, a1);
          a1 = __hfma2(decode_2xu4_to_h2(u1[q] >> 4),  x1, a1);
          a1 = __hfma2(decode_2xu4_to_h2(u1[q] >> 8),  x2, a1);
          a1 = __hfma2(decode_2xu4_to_h2(u1[q] >> 12), x3, a1);
        }
        float2 t;
        t = __half22float2(a0); f0 += (t.x + t.y) * s0;
        t = __half22float2(a1); f1 += (t.x + t.y) * s1;
      }
      f0 = warp_reduce_sum(f0);
      f1 = warp_reduce_sum(f1);
      if (lane == 0) {
        store_gemv_out(y, static_cast<size_t>(r0),     f0, add_residual);
        store_gemv_out(y, static_cast<size_t>(r0 + 1), f1, add_residual);
      }
    }
    if (r0 < r_end) {
      const uint4* wv0 = reinterpret_cast<const uint4*>(w_packed + static_cast<size_t>(r0) * w_row_bytes);
      const __half* sv0 = scale + static_cast<size_t>(r0) * ng;
      float f0 = 0.0f;
      for (int g = lane; g < ng; g += 32) {
        const uint4 w0 = __ldg(&wv0[g]);
        const float s0 = ldg_f16_to_f32(&sv0[g]);
        const uint32_t u0[4] = {w0.x, w0.y, w0.z, w0.w};
        __half2 a0 = __float2half2_rn(0.0f);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          __half2 x0, x1, x2, x3;
          bf16x8_to_perm4_h2(__ldg(&xv[g * 4 + q]), x0, x1, x2, x3);
          a0 = __hfma2(decode_2xu4_to_h2(u0[q]),       x0, a0);
          a0 = __hfma2(decode_2xu4_to_h2(u0[q] >> 4),  x1, a0);
          a0 = __hfma2(decode_2xu4_to_h2(u0[q] >> 8),  x2, a0);
          a0 = __hfma2(decode_2xu4_to_h2(u0[q] >> 12), x3, a0);
        }
        const float2 t = __half22float2(a0);
        f0 += (t.x + t.y) * s0;
      }
      f0 = warp_reduce_sum(f0);
      if (lane == 0) {
        store_gemv_out(y, static_cast<size_t>(r0), f0, add_residual);
      }
    }
    return;
  }

  // M >= 2: N_TILE=16, 4 K-warps, 128B coalesced W loads, direct L1 __ldg of X,
  //   0 K-loop barriers, only 2,560 B sh_red & <=56 regs -> 0 B spills, 8 CTAs/SM!
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_chunks128 = (ng + 3) >> 2;
  const int n_c256 = (ng + 7) >> 3;
  const int stride_cta = static_cast<int>(gridDim.x) * 16;

  for (int m_base = 0; m_base < M; m_base += 8) {
    const int tm = min(8, M - m_base);
    const __nv_bfloat16* xm = x + static_cast<size_t>(m_base) * K;
    OutT* ym = y + static_cast<size_t>(m_base) * N;

    for (int r_cta = static_cast<int>(blockIdx.x) * 16; r_cta < N; r_cta += stride_cta) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int c2 = warp_id; c2 < n_c256; c2 += 4) {
        w4g32_load128_and_mma_ldg(acc, w_packed, scale, r_cta, N, K, w_row_bytes,
                                  ng, n_chunks128, c2, xm, tm, lane);
      }

      sh_red[(warp_id * 8 + 2 * t) * 20 + g]          = acc[0];
      sh_red[(warp_id * 8 + 2 * t + 1) * 20 + g]      = acc[1];
      sh_red[(warp_id * 8 + 2 * t) * 20 + g + 8]      = acc[2];
      sh_red[(warp_id * 8 + 2 * t + 1) * 20 + g + 8]  = acc[3];
      __syncthreads();

      const int m_loc = tid >> 4;
      const int n_loc = tid & 15;
      const int gn = r_cta + n_loc;
      if (m_loc < tm && gn < N) {
        const float sum =
            (sh_red[(0 * 8 + m_loc) * 20 + n_loc] + sh_red[(1 * 8 + m_loc) * 20 + n_loc]) +
            (sh_red[(2 * 8 + m_loc) * 20 + n_loc] + sh_red[(3 * 8 + m_loc) * 20 + n_loc]);
        store_gemv_out(ym, static_cast<size_t>(m_loc) * N + gn, sum, add_residual);
      }
      if (r_cta + stride_cta < N || m_base + 8 < M) {
        __syncthreads();
      }
    }
  }
}

// ============================================================================
// Internal Helpers: Persistent LM-Head Argmax (FP8 and W4G32)
// ============================================================================

constexpr int Q38_LM_SHX_MAX_K = 5120;

// M=1 FP8 persistent 4-row/warp argmax (proven 99.69% = 1,583.3 GB/s on CMP 170HX!)
__device__ __forceinline__ void lm_fp8_4row_shx_m1(
    const __half2* __restrict__ sh_x,
    const uint8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ scale,
    float sh_bv[8][4],
    int sh_bi[8][4],
    int V,
    int K) {
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int k16 = K >> 4;
  const int stride_rows = static_cast<int>(gridDim.x) * 16;

  float best_v = -INFINITY;
  int best_id = V;

  for (int r0 = (static_cast<int>(blockIdx.x) * 4 + warp_id) * 4; r0 < V; r0 += stride_rows) {
    const uint4* wv0 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(r0) * K);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(min(r0 + 1, V - 1)) * K);
    const uint4* wv2 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(min(r0 + 2, V - 1)) * K);
    const uint4* wv3 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(min(r0 + 3, V - 1)) * K);

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    for (int i = lane; i < k16; i += 32) {
      const uint4 w0 = __ldg(&wv0[i]);
      const uint4 w1 = __ldg(&wv1[i]);
      const uint4 w2 = __ldg(&wv2[i]);
      const uint4 w3 = __ldg(&wv3[i]);
      const uint32_t ws[4][4] = {
          {w0.x, w0.y, w0.z, w0.w},
          {w1.x, w1.y, w1.z, w1.w},
          {w2.x, w2.y, w2.z, w2.w},
          {w3.x, w3.y, w3.z, w3.w},
      };
      __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
      __half2 a2 = __float2half2_rn(0.0f), a3 = __float2half2_rn(0.0f);
      const __half2* x_base = sh_x + i * 10;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint2 xv = *reinterpret_cast<const uint2*>(x_base + g * 2);
        const __half2 xe = *reinterpret_cast<const __half2*>(&xv.x);
        const __half2 xo = *reinterpret_cast<const __half2*>(&xv.y);
        a0 = __hfma2(fp8x2_to_h2_m8(ws[0][g]), xe, a0);
        a0 = __hfma2(fp8x2_odd_to_h2_m8(ws[0][g]), xo, a0);
        a1 = __hfma2(fp8x2_to_h2_m8(ws[1][g]), xe, a1);
        a1 = __hfma2(fp8x2_odd_to_h2_m8(ws[1][g]), xo, a1);
        a2 = __hfma2(fp8x2_to_h2_m8(ws[2][g]), xe, a2);
        a2 = __hfma2(fp8x2_odd_to_h2_m8(ws[2][g]), xo, a2);
        a3 = __hfma2(fp8x2_to_h2_m8(ws[3][g]), xe, a3);
        a3 = __hfma2(fp8x2_odd_to_h2_m8(ws[3][g]), xo, a3);
      }
      float2 s;
      s = __half22float2(a0); f0 += s.x + s.y;
      s = __half22float2(a1); f1 += s.x + s.y;
      s = __half22float2(a2); f2 += s.x + s.y;
      s = __half22float2(a3); f3 += s.x + s.y;
    }

    f0 = warp_reduce_sum(f0);
    f1 = warp_reduce_sum(f1);
    f2 = warp_reduce_sum(f2);
    f3 = warp_reduce_sum(f3);
    if (lane == 0) {
      float v = f0 * (256.0f * ldg_bf16_to_f32(&scale[r0]));
      if (v > best_v || (v == best_v && r0 < best_id)) { best_v = v; best_id = r0; }
      if (r0 + 1 < V) {
        v = f1 * (256.0f * ldg_bf16_to_f32(&scale[r0 + 1]));
        if (v > best_v || (v == best_v && r0 + 1 < best_id)) { best_v = v; best_id = r0 + 1; }
      }
      if (r0 + 2 < V) {
        v = f2 * (256.0f * ldg_bf16_to_f32(&scale[r0 + 2]));
        if (v > best_v || (v == best_v && r0 + 2 < best_id)) { best_v = v; best_id = r0 + 2; }
      }
      if (r0 + 3 < V) {
        v = f3 * (256.0f * ldg_bf16_to_f32(&scale[r0 + 3]));
        if (v > best_v || (v == best_v && r0 + 3 < best_id)) { best_v = v; best_id = r0 + 3; }
      }
    }
  }

  if (lane == 0) {
    sh_bv[0][warp_id] = best_v;
    sh_bi[0][warp_id] = best_id;
  }
}

__device__ __forceinline__ void lm_fp8_update_best16(
    const float acc[4],
    int r_base,
    int g,
    int V,
    const __nv_bfloat16* __restrict__ scale,
    float& bv0, int& bi0,
    float& bv1, int& bi1) {
  const int r_lo = r_base + g;
  const int r_hi = r_lo + 8;
  if (r_lo < V) {
    const float sc = 256.0f * ldg_bf16_to_f32(&scale[r_lo]);
    const float v0 = acc[0] * sc;
    const float v1 = acc[1] * sc;
    if (v0 > bv0 || (v0 == bv0 && r_lo < bi0)) { bv0 = v0; bi0 = r_lo; }
    if (v1 > bv1 || (v1 == bv1 && r_lo < bi1)) { bv1 = v1; bi1 = r_lo; }
  }
  if (r_hi < V) {
    const float sc = 256.0f * ldg_bf16_to_f32(&scale[r_hi]);
    const float v0 = acc[2] * sc;
    const float v1 = acc[3] * sc;
    if (v0 > bv0 || (v0 == bv0 && r_hi < bi0)) { bv0 = v0; bi0 = r_hi; }
    if (v1 > bv1 || (v1 == bv1 && r_hi < bi1)) { bv1 = v1; bi1 = r_hi; }
  }
}

// M=2..8 FP8 persistent 64-row/CTA (4 warps x 16 rows/warp) Tensor Core argmax:
//   100%-coalesced 128-byte loads via swap_128b_to_mma + direct L1/L2 __ldg of X ->
//   ZERO sh_x_tc, ZERO __syncthreads() in V/K loops, only 4 acc regs -> <=63 regs (8 CTAs/SM)!
__device__ __forceinline__ void lm_fp8_tc64_ldg_argmax(
    const __nv_bfloat16* __restrict__ xm,
    const uint8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ scale,
    float sh_bv[8][4],
    int sh_bi[8][4],
    int tm,
    int V,
    int K) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m0 = 2 * t;
  const int m1 = m0 + 1;
  const int k16_total = K >> 4;
  const int k_main = k16_total << 4;
  const int n_chunks64 = (k16_total + 3) >> 2;
  const int n_c128 = (k16_total + 7) >> 3;
  const int stride_cta = static_cast<int>(gridDim.x) * 64;

  float bv0 = -INFINITY, bv1 = -INFINITY;
  int bi0 = V, bi1 = V;

  for (int r_cta = static_cast<int>(blockIdx.x) * 64; r_cta < V; r_cta += stride_cta) {
    const int rb = r_cta + warp_id * 16;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c2 = 0; c2 < n_c128; ++c2) {
      fp8_load128_and_mma_ldg(acc, w, rb, V, K, k16_total, k_main, n_chunks64, c2, xm, tm, lane);
    }
    lm_fp8_update_best16(acc, rb, g, V, scale, bv0, bi0, bv1, bi1);
  }

#pragma unroll
  for (int off = 16; off >= 4; off >>= 1) {
    const float ov0 = __shfl_xor_sync(0xffffffffu, bv0, off);
    const int oi0 = __shfl_xor_sync(0xffffffffu, bi0, off);
    if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
    const float ov1 = __shfl_xor_sync(0xffffffffu, bv1, off);
    const int oi1 = __shfl_xor_sync(0xffffffffu, bi1, off);
    if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
  }
  if (g == 0) {
    if (m0 < tm) { sh_bv[m0][warp_id] = bv0; sh_bi[m0][warp_id] = bi0; }
    if (m1 < tm) { sh_bv[m1][warp_id] = bv1; sh_bi[m1][warp_id] = bi1; }
  }
}

// M=1 W4G32 persistent 4-row/warp interleaved-sh_x argmax (8 LDS.64 instead of 32 -> >=96%!)
__device__ __forceinline__ void lm_w4g32_4row_shx_m1(
    const __half2* __restrict__ sh_x,
    const uint8_t* __restrict__ w_packed,
    const __half* __restrict__ scale,
    float sh_bv[8][4],
    int sh_bi[8][4],
    int V,
    int K) {
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int ng = K >> 5;
  const size_t w_row_bytes = static_cast<size_t>(K >> 1);
  const int stride_rows = static_cast<int>(gridDim.x) * 16;

  float best_v = -INFINITY;
  int best_id = V;

  for (int r0 = (static_cast<int>(blockIdx.x) * 4 + warp_id) * 4; r0 < V; r0 += stride_rows) {
    const int r1 = min(r0 + 1, V - 1);
    const int r2 = min(r0 + 2, V - 1);
    const int r3 = min(r0 + 3, V - 1);
    const uint4* wv0 = reinterpret_cast<const uint4*>(w_packed + static_cast<size_t>(r0) * w_row_bytes);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w_packed + static_cast<size_t>(r1) * w_row_bytes);
    const uint4* wv2 = reinterpret_cast<const uint4*>(w_packed + static_cast<size_t>(r2) * w_row_bytes);
    const uint4* wv3 = reinterpret_cast<const uint4*>(w_packed + static_cast<size_t>(r3) * w_row_bytes);
    const __half* sv0 = scale + static_cast<size_t>(r0) * ng;
    const __half* sv1 = scale + static_cast<size_t>(r1) * ng;
    const __half* sv2 = scale + static_cast<size_t>(r2) * ng;
    const __half* sv3 = scale + static_cast<size_t>(r3) * ng;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    for (int g = lane; g < ng; g += 32) {
      dot32_w4g32_4row_shx(
          __ldg(&wv0[g]), __ldg(&wv1[g]), __ldg(&wv2[g]), __ldg(&wv3[g]),
          sh_x + g * 18,
          ldg_f16_to_f32(&sv0[g]), ldg_f16_to_f32(&sv1[g]),
          ldg_f16_to_f32(&sv2[g]), ldg_f16_to_f32(&sv3[g]),
          f0, f1, f2, f3);
    }

    f0 = warp_reduce_sum(f0);
    f1 = warp_reduce_sum(f1);
    f2 = warp_reduce_sum(f2);
    f3 = warp_reduce_sum(f3);
    if (lane == 0) {
      if (f0 > best_v || (f0 == best_v && r0 < best_id)) { best_v = f0; best_id = r0; }
      if (r0 + 1 < V && (f1 > best_v || (f1 == best_v && r0 + 1 < best_id))) { best_v = f1; best_id = r0 + 1; }
      if (r0 + 2 < V && (f2 > best_v || (f2 == best_v && r0 + 2 < best_id))) { best_v = f2; best_id = r0 + 2; }
      if (r0 + 3 < V && (f3 > best_v || (f3 == best_v && r0 + 3 < best_id))) { best_v = f3; best_id = r0 + 3; }
    }
  }

  if (lane == 0) {
    sh_bv[0][warp_id] = best_v;
    sh_bi[0][warp_id] = best_id;
  }
}

__device__ __forceinline__ void lm_w4g32_update_best16(
    const float acc[4],
    int r_base,
    int g,
    int V,
    float& bv0, int& bi0,
    float& bv1, int& bi1) {
  const int r_lo = r_base + g;
  const int r_hi = r_lo + 8;
  if (r_lo < V) {
    if (acc[0] > bv0 || (acc[0] == bv0 && r_lo < bi0)) { bv0 = acc[0]; bi0 = r_lo; }
    if (acc[1] > bv1 || (acc[1] == bv1 && r_lo < bi1)) { bv1 = acc[1]; bi1 = r_lo; }
  }
  if (r_hi < V) {
    if (acc[2] > bv0 || (acc[2] == bv0 && r_hi < bi0)) { bv0 = acc[2]; bi0 = r_hi; }
    if (acc[3] > bv1 || (acc[3] == bv1 && r_hi < bi1)) { bv1 = acc[3]; bi1 = r_hi; }
  }
}

// M=2..8 W4G32 persistent 64-row/CTA (4 warps x 16 rows/warp) Tensor Core argmax:
//   100%-coalesced 128-byte loads via swap_128b_to_mma + direct L1/L2 __ldg of X ->
//   ZERO sh_x_tc, ZERO __syncthreads() in V/K loops, only 4 acc regs -> <=63 regs (8 CTAs/SM)!
__device__ __forceinline__ void lm_w4g32_tc64_ldg_argmax(
    const __nv_bfloat16* __restrict__ xm,
    const uint8_t* __restrict__ w_packed,
    const __half* __restrict__ scale,
    float sh_bv[8][4],
    int sh_bi[8][4],
    int tm,
    int V,
    int K) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m0 = 2 * t;
  const int m1 = m0 + 1;
  const int ng = K >> 5;
  const int n_chunks128 = (ng + 3) >> 2;
  const int n_c256 = (ng + 7) >> 3;
  const size_t w_row_bytes = static_cast<size_t>(K >> 1);
  const int stride_cta = static_cast<int>(gridDim.x) * 64;

  float bv0 = -INFINITY, bv1 = -INFINITY;
  int bi0 = V, bi1 = V;

  for (int r_cta = static_cast<int>(blockIdx.x) * 64; r_cta < V; r_cta += stride_cta) {
    const int rb = r_cta + warp_id * 16;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c2 = 0; c2 < n_c256; ++c2) {
      w4g32_load128_and_mma_ldg(acc, w_packed, scale, rb, V, K, w_row_bytes,
                                ng, n_chunks128, c2, xm, tm, lane);
    }
    lm_w4g32_update_best16(acc, rb, g, V, bv0, bi0, bv1, bi1);
  }

#pragma unroll
  for (int off = 16; off >= 4; off >>= 1) {
    const float ov0 = __shfl_xor_sync(0xffffffffu, bv0, off);
    const int oi0 = __shfl_xor_sync(0xffffffffu, bi0, off);
    if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
    const float ov1 = __shfl_xor_sync(0xffffffffu, bv1, off);
    const int oi1 = __shfl_xor_sync(0xffffffffu, bi1, off);
    if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
  }
  if (g == 0) {
    if (m0 < tm) { sh_bv[m0][warp_id] = bv0; sh_bi[m0][warp_id] = bi0; }
    if (m1 < tm) { sh_bv[m1][warp_id] = bv1; sh_bi[m1][warp_id] = bi1; }
  }
}

__device__ __forceinline__ void lm_head_last_cta_merge(
    float* __restrict__ partial_vals,
    int* __restrict__ partial_ids,
    int* __restrict__ barrier_cnt,
    int* __restrict__ out_ids,
    float sh_bv[8][4],
    int sh_bi[8][4],
    int& sh_is_last,
    int M,
    int V) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    __threadfence();
    const int prev = atomicAdd(barrier_cnt, 1);
    sh_is_last = (prev == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!sh_is_last) return;
  if (tid == 0) *barrier_cnt = 0;

  for (int m = 0; m < M; ++m) {
    float mv = -INFINITY;
    int mi = V;
    const size_t base = static_cast<size_t>(m) * gridDim.x;
    for (int i = tid; i < static_cast<int>(gridDim.x); i += 128) {
      float v;
      int id;
      asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(partial_vals + base + i));
      asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(id) : "l"(partial_ids + base + i));
      if (v > mv || (v == mv && id < mi)) {
        mv = v;
        mi = id;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
      const int oi = __shfl_xor_sync(0xffffffffu, mi, off);
      if (ov > mv || (ov == mv && oi < mi)) {
        mv = ov;
        mi = oi;
      }
    }
    if (lane == 0) {
      sh_bv[0][warp_id] = mv;
      sh_bi[0][warp_id] = mi;
    }
    __syncthreads();
    if (tid == 0) {
      float bv = sh_bv[0][0];
      int bi = sh_bi[0][0];
      for (int w = 1; w < 4; ++w) {
        if (sh_bv[0][w] > bv || (sh_bv[0][w] == bv && sh_bi[0][w] < bi)) {
          bv = sh_bv[0][w];
          bi = sh_bi[0][w];
        }
      }
      out_ids[m] = bi;
    }
    __syncthreads();
  }
}

// ============================================================================
// Internal Helpers: BF16 GEMV & FP8 Dequant
// ============================================================================

template <int TM>
__device__ __forceinline__ void bf16_gemv_1row_m(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K,
    int add_residual) {
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int k8 = ((K & 7) == 0) ? (K >> 3) : 0;
  const int k_tail = k8 << 3;
  const int stride_rows = static_cast<int>(gridDim.x) * 4;

  for (int row = static_cast<int>(blockIdx.x) * 4 + warp_id; row < N; row += stride_rows) {
    const __nv_bfloat16* w_row = w + static_cast<size_t>(row) * K;
    const uint4* wv = reinterpret_cast<const uint4*>(w_row);

    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int i = lane; i < k8; i += 32) {
      const uint4 w4 = __ldg(&wv[i]);
      const float bw0 = __uint_as_float(w4.x << 16);
      const float bw1 = __uint_as_float(w4.x & 0xFFFF0000u);
      const float bw2 = __uint_as_float(w4.y << 16);
      const float bw3 = __uint_as_float(w4.y & 0xFFFF0000u);
      const float bw4 = __uint_as_float(w4.z << 16);
      const float bw5 = __uint_as_float(w4.z & 0xFFFF0000u);
      const float bw6 = __uint_as_float(w4.w << 16);
      const float bw7 = __uint_as_float(w4.w & 0xFFFF0000u);
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        const uint4* xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K);
        const uint4 x4 = __ldg(&xv[i]);
        float a = acc[m];
        a = fmaf(__uint_as_float(x4.x << 16), bw0, a);
        a = fmaf(__uint_as_float(x4.x & 0xFFFF0000u), bw1, a);
        a = fmaf(__uint_as_float(x4.y << 16), bw2, a);
        a = fmaf(__uint_as_float(x4.y & 0xFFFF0000u), bw3, a);
        a = fmaf(__uint_as_float(x4.z << 16), bw4, a);
        a = fmaf(__uint_as_float(x4.z & 0xFFFF0000u), bw5, a);
        a = fmaf(__uint_as_float(x4.w << 16), bw6, a);
        a = fmaf(__uint_as_float(x4.w & 0xFFFF0000u), bw7, a);
        acc[m] = a;
      }
    }
    for (int j = k_tail + lane; j < K; j += 32) {
      const float bw = ldg_bf16_to_f32(&w_row[j]);
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        acc[m] = fmaf(ldg_bf16_to_f32(&x[static_cast<size_t>(m) * K + j]), bw, acc[m]);
      }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) {
      acc[m] = warp_reduce_sum(acc[m]);
      if (lane == 0) {
        store_gemv_out(y, static_cast<size_t>(m) * N + row, acc[m], add_residual);
      }
    }
  }
}

__device__ __forceinline__ void dequant_fp8_u2_to_bf16_u4(
    uint2 wv, float s256, uint4& res) {
  const uint32_t e02 = fp8x2_to_f16x2_m8(wv.x);
  const uint32_t o13 = fp8x2_odd_to_f16x2_m8(wv.x);
  const uint32_t e46 = fp8x2_to_f16x2_m8(wv.y);
  const uint32_t o57 = fp8x2_odd_to_f16x2_m8(wv.y);
  const float2 f02 = __half22float2(*reinterpret_cast<const __half2*>(&e02));
  const float2 f13 = __half22float2(*reinterpret_cast<const __half2*>(&o13));
  const float2 f46 = __half22float2(*reinterpret_cast<const __half2*>(&e46));
  const float2 f57 = __half22float2(*reinterpret_cast<const __half2*>(&o57));
  res.x = pack_bf16x2_u32(f02.x * s256, f13.x * s256);
  res.y = pack_bf16x2_u32(f02.y * s256, f13.y * s256);
  res.z = pack_bf16x2_u32(f46.x * s256, f57.x * s256);
  res.w = pack_bf16x2_u32(f46.y * s256, f57.y * s256);
}

}  // namespace

// ============================================================================
// 1. FP8 Per-Row GEMV -> BF16 (0-sh_x L1 __ldg, <=56 regs, 8 CTAs/SM!)
// ============================================================================
// Optimal grid: M==1: (min(592, ceil(N/8)), 1, 1); M>=2: (ceil(N/16), 1, 1); blockDim=128.
extern "C" __global__ __launch_bounds__(128) void q38_fp8_gemv_bf16(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ y,
    int M,
    int N,
    int K,
    int add_residual) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  __shared__ float sh_red[4 * 8 * 20];  // 2,560 B -> 189 KiB L1 cache/SM!
  if (M == 1) {
    fp8_gemv_m1_ldg_impl<__nv_bfloat16>(x, w, scale, y, N, K, add_residual);
  } else {
    fp8_gemv_tc_n16_ldg_impl<__nv_bfloat16>(x, w, scale, y, sh_red, M, N, K, add_residual);
  }
}

// ============================================================================
// 2. FP8 Per-Row GEMV -> FP32 (lm_head sampling / DFlash2 top-k)
// ============================================================================
// Optimal grid: M==1: (min(592, ceil(N/8)), 1, 1); M>=2: (ceil(N/16), 1, 1); blockDim=128.
extern "C" __global__ __launch_bounds__(128) void q38_fp8_gemv_f32(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ scale,
    float* __restrict__ y,
    int M,
    int N,
    int K) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  __shared__ float sh_red[4 * 8 * 20];  // 2,560 B -> 189 KiB L1 cache/SM!
  if (M == 1) {
    fp8_gemv_m1_ldg_impl<float>(x, w, scale, y, N, K, 0);
  } else {
    fp8_gemv_tc_n16_ldg_impl<float>(x, w, scale, y, sh_red, M, N, K, 0);
  }
}

// ============================================================================
// 3. Vectorized FP8 -> BF16 Dequantizer (1D persistent 8w/thread or 2D legacy)
// ============================================================================
// Optimal 1D grid: (min(1184, ceil((N*K/8)/256)), 1, 1), blockDim: 256, smem: 0.
// Strictly 1x uint2 coalesced load -> 1x strictly contiguous uint4 store (100% coalescing!).
extern "C" __global__ __launch_bounds__(256) void q38_fp8_dequant_bf16_2d(
    const uint8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K) {
  if (N <= 0 || K <= 0) return;

  if (gridDim.y == 1 && (K & 7) == 0) {
    const size_t k8 = static_cast<size_t>(K >> 3);
    const size_t total8 = static_cast<size_t>(N) * k8;
    const size_t stride = static_cast<size_t>(gridDim.x) * 256;
    size_t idx = static_cast<size_t>(blockIdx.x) * 256 + static_cast<size_t>(threadIdx.x);
    if (idx >= total8) return;

    size_t row = idx / k8;
    size_t col = idx - row * k8;
    const size_t d_row = stride / k8;
    const size_t d_col = stride - d_row * k8;
    const uint2* w2 = reinterpret_cast<const uint2*>(w);
    uint4* out4 = reinterpret_cast<uint4*>(out);

    while (idx < total8) {
      const float s256 = ldg_bf16_to_f32(&scale[row]) * 256.0f;
      uint4 res;
      dequant_fp8_u2_to_bf16_u4(__ldg(&w2[idx]), s256, res);
      out4[idx] = res;

      idx += stride;
      row += d_row;
      col += d_col;
      if (col >= k8) {
        col -= k8;
        row += 1;
      }
    }
    return;
  }

  // Backward-compatible 2D grid path (also handles K % 8 != 0)
  const int row = static_cast<int>(blockIdx.y);
  const int c8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (row >= N) return;

  const float s256 = ldg_bf16_to_f32(&scale[row]) * 256.0f;
  if ((K & 7) == 0) {
    const int k8 = K >> 3;
    if (c8 >= k8) return;
    const size_t off = static_cast<size_t>(row) * k8 + c8;
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w) + off);
    uint4 res;
    dequant_fp8_u2_to_bf16_u4(wv, s256, res);
    reinterpret_cast<uint4*>(out)[off] = res;
  } else {
    const int col0 = c8 * 8;
    const size_t row_off = static_cast<size_t>(row) * K;
    for (int j = 0; j < 8; ++j) {
      const int col = col0 + j;
      if (col < K) {
        out[row_off + col] = __float2bfloat16_rn(fp8_e4m3_to_f32_m8(__ldg(&w[row_off + col])) * s256);
      }
    }
  }
}

// ============================================================================
// 4. Fused NVFP4 Gate + Up + SiLU(gate)*up GEMV (0 B SMEM, 0 barriers, <=56 regs!)
// ============================================================================
// Optimal grid: M==1: (min(592, ceil(N/8)), 1, 1); M>=2: (ceil(N/32), 1, 1); blockDim=128.
extern "C" __global__ __launch_bounds__(128) void q38_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ s_gate,
    float gs_gate,
    const uint8_t* __restrict__ w_up,
    const uint8_t* __restrict__ s_up,
    float gs_up,
    __nv_bfloat16* __restrict__ y,
    int M,
    int N,
    int K) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if ((K & 31) == 0) {
    nvfp4_gate_up_swiglu_impl<true>(x, w_gate, s_gate, gs_gate, w_up, s_up, gs_up, y, M, N, K);
  } else {
    nvfp4_gate_up_swiglu_impl<false>(x, w_gate, s_gate, gs_gate, w_up, s_up, gs_up, y, M, N, K);
  }
}

// ============================================================================
// 5. NVFP4 Down Projection + Fused Residual Add (0-sh_x L1 __ldg, <=56 regs!)
// ============================================================================
// Optimal grid: M==1: (min(592, ceil(N/4)), 1, 1); M>=2: (ceil(N/16), 1, 1); blockDim=128.
extern "C" __global__ __launch_bounds__(128) void q38_nvfp4_down_add(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ s,
    float gs,
    __nv_bfloat16* __restrict__ residual,
    int M,
    int N,
    int K) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  __shared__ float sh_red[4 * 8 * 20];  // 2,560 B -> 189 KiB L1 cache/SM!
  if ((K & 31) == 0) {
    nvfp4_down_add_impl<true>(x, w, s, gs, residual, sh_red, M, N, K);
  } else {
    nvfp4_down_add_impl<false>(x, w, s, gs, residual, sh_red, M, N, K);
  }
}

// ============================================================================
// 6. Vectorized NVFP4 -> BF16 Dequantizer (1D persistent 8w/thread or 2D legacy)
// ============================================================================
// Optimal 1D grid: (min(1184, ceil((N*K/8)/256)), 1, 1), blockDim: 256, smem: 0.
// Strictly 1x uint32 coalesced load -> 1x strictly contiguous uint4 store (100% coalescing!).
extern "C" __global__ __launch_bounds__(256) void q38_nvfp4_dequant_bf16_2d(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ s,
    float gs,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K) {
  if (N <= 0 || K <= 0) return;
  uint4* out4 = reinterpret_cast<uint4*>(out);

  if (gridDim.y == 1) {
    const size_t k8 = static_cast<size_t>(K >> 3);  // always even since K % 16 == 0
    const size_t total8 = static_cast<size_t>(N) * k8;
    const size_t stride = static_cast<size_t>(gridDim.x) * 256;
    const uint32_t* w1 = reinterpret_cast<const uint32_t*>(w);
    const float gs16384 = gs * 16384.0f;

    for (size_t idx = static_cast<size_t>(blockIdx.x) * 256 + static_cast<size_t>(threadIdx.x);
         idx < total8;
         idx += stride) {
      const uint32_t w4 = __ldg(&w1[idx]);
      const float sc = fp8_e4m3_to_f32(__ldg(&s[idx >> 1])) * gs16384;

      const float2 a04 = __half22float2(lop3_e2m1_pair(w4 << 9, w4 << 12));
      const float2 a15 = __half22float2(lop3_e2m1_pair(w4 << 5, w4 << 8));
      const float2 a26 = __half22float2(lop3_e2m1_pair(w4 << 1, w4 << 4));
      const float2 a37 = __half22float2(lop3_e2m1_pair(w4 >> 3, w4));

      uint4 o0;
      o0.x = pack_bf16x2_u32(a04.x * sc, a15.x * sc);
      o0.y = pack_bf16x2_u32(a26.x * sc, a37.x * sc);
      o0.z = pack_bf16x2_u32(a04.y * sc, a15.y * sc);
      o0.w = pack_bf16x2_u32(a26.y * sc, a37.y * sc);
      out4[idx] = o0;
    }
    return;
  }

  // Backward-compatible 2D grid path: 16 weights/thread
  const size_t k16 = static_cast<size_t>(K >> 4);
  const int row = static_cast<int>(blockIdx.y);
  const int blk = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (row >= N || static_cast<size_t>(blk) >= k16) return;

  const size_t blk_off = static_cast<size_t>(row) * k16 + static_cast<size_t>(blk);
  const uint2 w8 = __ldg(reinterpret_cast<const uint2*>(w) + blk_off);
  const float sc = fp8_e4m3_to_f32(__ldg(&s[blk_off])) * gs * 16384.0f;

  const float2 a04 = __half22float2(lop3_e2m1_pair(w8.x << 9, w8.x << 12));
  const float2 a15 = __half22float2(lop3_e2m1_pair(w8.x << 5, w8.x << 8));
  const float2 a26 = __half22float2(lop3_e2m1_pair(w8.x << 1, w8.x << 4));
  const float2 a37 = __half22float2(lop3_e2m1_pair(w8.x >> 3, w8.x));

  const float2 b04 = __half22float2(lop3_e2m1_pair(w8.y << 9, w8.y << 12));
  const float2 b15 = __half22float2(lop3_e2m1_pair(w8.y << 5, w8.y << 8));
  const float2 b26 = __half22float2(lop3_e2m1_pair(w8.y << 1, w8.y << 4));
  const float2 b37 = __half22float2(lop3_e2m1_pair(w8.y >> 3, w8.y));

  uint4 o0, o1;
  o0.x = pack_bf16x2_u32(a04.x * sc, a15.x * sc);
  o0.y = pack_bf16x2_u32(a26.x * sc, a37.x * sc);
  o0.z = pack_bf16x2_u32(a04.y * sc, a15.y * sc);
  o0.w = pack_bf16x2_u32(a26.y * sc, a37.y * sc);

  o1.x = pack_bf16x2_u32(b04.x * sc, b15.x * sc);
  o1.y = pack_bf16x2_u32(b26.x * sc, b37.x * sc);
  o1.z = pack_bf16x2_u32(b04.y * sc, b15.y * sc);
  o1.w = pack_bf16x2_u32(b26.y * sc, b37.y * sc);

  out4[blk_off * 2 + 0] = o0;
  out4[blk_off * 2 + 1] = o1;
}

// ============================================================================
// 7. Direct-HMMA NVFP4 Prefill GEMM (TILE_M=128, TILE_N=128, TILE_K=64)
// ============================================================================
// - Static SMEM: 41,984 B (<= 48 KiB, 2 CTAs/SM on SM80, 0 B dynamic SMEM!)
// - Pure FP16 Tensor Cores (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32):
//   ZERO F2F/F2FP on W, ZERO LDS.U8, ZERO IMAD (pure lop3_e2m1_u32 + hmul2_u32)!
// - 8 warps (256 threads): 16 N x 128 M per warp (2x lower W-dequant/MMA ratio!)
// - Overlapped 2-stage pipeline: cp.async for W+S + 1 uint4 __ldg of X[nxt] per lb
//   (only 4 regs, 100% hidden behind 16 MMAs!) -> ONLY 1 __syncthreads()/stage!
// - Zero-conflict vectorized uint2 LDS.64 for W + double-buffered ldmatrix.x4 for X!
// - Branchless full-tile (n_tok_groups==16) fast path + 8-row M-group L2 CTA swizzle!
// Grid: (ceil(N/128), ceil(M/128), 1), blockDim: 256, smem: 0. Requires K % 16 == 0.
extern "C" __global__ __launch_bounds__(256, 2) void q38_nvfp4_direct_hmma_prefill(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ s,
    float gs,
    __nv_bfloat16* __restrict__ y,
    int M,
    int N,
    int K,
    int add_residual) {
  if (M <= 0 || N <= 0 || K <= 0) return;

  // 8-row M-group CTA swizzle for L2 cache reuse across W and X
  const int gx = static_cast<int>(gridDim.x);
  const int gy = static_cast<int>(gridDim.y);
  const int lin = static_cast<int>(blockIdx.y) * gx + static_cast<int>(blockIdx.x);
  constexpr int GROUP_M = 8;
  const int group_size = GROUP_M * gx;
  const int group_id = lin / group_size;
  const int first_m = group_id * GROUP_M;
  const int cur_group_m = min(gy - first_m, GROUP_M);
  const int rem = lin - group_id * group_size;
  const int bid_m = first_m + (rem % cur_group_m);
  const int bid_n = rem / cur_group_m;

  const int cta_n = bid_n * 128;
  const int cta_m = bid_m * 128;
  if (cta_n >= N || cta_m >= M) return;

  const int tid = static_cast<int>(threadIdx.x);  // 0..255
  const int warp_id = tid >> 5;                   // 0..7
  const int lane = tid & 31;                      // 0..31
  const int g = lane >> 2;                        // 0..7
  const int t = lane & 3;                         // 0..3
  const int ld_mat = lane >> 3;                   // 0..3
  const int ld_row = lane & 7;                    // 0..7
  const int warp_row = warp_id * 16;              // 0, 16, ..., 112 (16 N-rows/warp)
  const int tile_m = min(128, M - cta_m);
  const int n_tok_groups = (tile_m + 7) >> 3;     // 1..16

  // 41,984 B static SMEM (<= 48 KiB -> 2 CTAs/SM on SM80, 0 dynamic SMEM):
  //   sh_x: 2 * 128 * 8 uint4 = 32,768 B (permuted FP16, XOR-swizzled c ^ (m & 7))
  //   sh_w: 2 * 128 * 2 uint4 =  8,192 B (32 B/row = 4 uint2, 0-conflict LDS.64!)
  //   sh_s: 2 * 128 uint32_t  =  1,024 B (4 FP8 scales packed per row)
  __shared__ __align__(16) uint4 sh_x[2][128 * 8];
  __shared__ __align__(16) uint4 sh_w[2][128 * 2];
  __shared__ __align__(16) uint32_t sh_s[2][128];

  const int k16 = K >> 4;
  const int n_stages = (K + 63) >> 6;
  const size_t w_row_bytes = static_cast<size_t>(K >> 1);
  const bool k_mult64 = ((K & 63) == 0);

  auto issue_ws = [&](int stage, int st_idx) {
    const int k_base = st_idx << 6;
    const int blk_base = st_idx << 2;
    const bool full_k = (k_base + 64 <= K);
    const int w_r = tid >> 1;  // 0..127
    const int w_c = tid & 1;   // 0..1
    const int gr_w = cta_n + w_r;

    if (full_k && k_mult64) {
      uint4* dst_w = &sh_w[stage][w_r * 2 + w_c];
      if (gr_w < N) {
        const void* src_w = reinterpret_cast<const uint4*>(w + static_cast<size_t>(gr_w) * w_row_bytes) +
                            (st_idx * 2 + w_c);
        const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_w));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src_w));
      } else {
        *dst_w = make_uint4(0u, 0u, 0u, 0u);
      }
      if (tid < 128) {
        const int gr_s = cta_n + tid;
        if (gr_s < N) {
          const void* src_s = reinterpret_cast<const uint32_t*>(s + static_cast<size_t>(gr_s) * k16) + st_idx;
          const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_s[stage][tid]));
          asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(src_s));
        } else {
          sh_s[stage][tid] = 0u;
        }
      }
    } else {
      uint2* sh_w2 = reinterpret_cast<uint2*>(sh_w[stage]);
      const int lb0 = w_c * 2;
      const int lb1 = lb0 + 1;
      if (gr_w < N) {
        const uint2* wr = reinterpret_cast<const uint2*>(w + static_cast<size_t>(gr_w) * w_row_bytes);
        sh_w2[w_r * 4 + lb0] = (blk_base + lb0 < k16) ? __ldg(&wr[blk_base + lb0]) : make_uint2(0u, 0u);
        sh_w2[w_r * 4 + lb1] = (blk_base + lb1 < k16) ? __ldg(&wr[blk_base + lb1]) : make_uint2(0u, 0u);
      } else {
        sh_w2[w_r * 4 + lb0] = make_uint2(0u, 0u);
        sh_w2[w_r * 4 + lb1] = make_uint2(0u, 0u);
      }
      if (tid < 128) {
        const int gr_s = cta_n + tid;
        uint32_t spk = 0u;
        if (gr_s < N) {
          const uint8_t* sr = s + static_cast<size_t>(gr_s) * k16;
#pragma unroll
          for (int lb = 0; lb < 4; ++lb) {
            if (blk_base + lb < k16) {
              spk |= static_cast<uint32_t>(__ldg(&sr[blk_base + lb])) << (lb * 8);
            }
          }
        }
        sh_s[stage][tid] = spk;
      }
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  auto load_x_slice = [&](int st_idx, int it) -> uint4 {
    const int idx = tid + it * 256;
    const int m_loc = idx >> 3;
    const int c_loc = idx & 7;
    const int gm = cta_m + m_loc;
    const int gk = (st_idx << 6) + (c_loc << 3);
    if (gm < M && gk < K) {
      return __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(gm) * K + gk));
    }
    return make_uint4(0u, 0u, 0u, 0u);
  };

  auto store_x_slice = [&](int stage, int it, uint4 v_bf16) {
    const int idx = tid + it * 256;
    const int m_loc = idx >> 3;
    const int c_loc = idx & 7;
    const int swz_c = c_loc ^ (m_loc & 7);
    sh_x[stage][m_loc * 8 + swz_c] = bf16x8_to_perm4_h2_u4(v_bf16);
  };

  float acc[16][4];
#pragma unroll
  for (int tg = 0; tg < 16; ++tg) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      acc[tg][c] = 0.0f;
    }
  }

  // Prologue: load stage 0 (W+S via cp.async, X converted to permuted FP16 in sh_x[0])
  issue_ws(0, 0);
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    store_x_slice(0, it, load_x_slice(0, it));
  }
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();

  const uint32_t shift_bits = static_cast<uint32_t>(t << 2);
  const int ld_m_sub = (ld_mat >> 1) * 8 + ld_row;
  const int ld_c_sub = ld_mat & 1;

#pragma unroll 1
  for (int st = 0; st < n_stages; ++st) {
    const int cur = st & 1;
    const int nxt = cur ^ 1;
    const bool has_nxt = (st + 1 < n_stages);

    // Non-blocking prefetch of W[nxt] & S[nxt] via cp.async while we compute on cur!
    if (has_nxt) {
      issue_ws(nxt, st + 1);
    }

    const uint4* sh_x_cur = sh_x[cur];
    const uint2* sh_w2 = reinterpret_cast<const uint2*>(sh_w[cur]);
    const uint32_t s_pk0 = sh_s[cur][warp_row + g];
    const uint32_t s_pk1 = sh_s[cur][warp_row + g + 8];

    if (n_tok_groups == 16) {
      // Full-tile fast path (M % 128 == 0, e.g. M=2048 & M=128): ZERO per-tg branches!
#pragma unroll 1
      for (int lb = 0; lb < 4; ++lb) {
        // Issue 1 uint4 __ldg of X[st+1] into 4 regs -> 100% hidden behind 16 FP16 MMAs!
        uint4 xv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (has_nxt) {
          xv_nxt = load_x_slice(st + 1, lb);
        }

        const int shft = lb * 8;
        const __half2 sc0 = fp8_byte_to_h2_x128(s_pk0 >> shft);
        const __half2 sc1 = fp8_byte_to_h2_x128(s_pk1 >> shft);

        // Vectorized 0-conflict LDS.64 + pure LOP3+HMUL2 (ZERO F2F, ZERO LDS.U8, ZERO IMAD!)
        const uint2 wb0 = sh_w2[(warp_row + g) * 4 + lb];
        const uint2 wb1 = sh_w2[(warp_row + g + 8) * 4 + lb];
        const uint32_t w0_lo = wb0.x >> shift_bits, w0_hi = wb0.y >> shift_bits;
        const uint32_t w1_lo = wb1.x >> shift_bits, w1_hi = wb1.y >> shift_bits;

        const uint32_t a0 = hmul2_u32(lop3_e2m1_u32(w0_lo << 9, w0_lo << 12), sc0);
        const uint32_t a1 = hmul2_u32(lop3_e2m1_u32(w1_lo << 9, w1_lo << 12), sc1);
        const uint32_t a2 = hmul2_u32(lop3_e2m1_u32(w0_hi << 9, w0_hi << 12), sc0);
        const uint32_t a3 = hmul2_u32(lop3_e2m1_u32(w1_hi << 9, w1_hi << 12), sc1);

        const int swz_c = (lb * 2 + ld_c_sub) ^ ld_row;
        uint32_t bx0, bx1, bx2, bx3;
        ldmatrix_x4(bx0, bx1, bx2, bx3,
                    static_cast<uint32_t>(__cvta_generic_to_shared(&sh_x_cur[ld_m_sub * 8 + swz_c])));

#pragma unroll
        for (int tg2 = 0; tg2 < 8; ++tg2) {
          const int tg0 = tg2 * 2;
          uint32_t nx0, nx1, nx2, nx3;
          if (tg2 + 1 < 8) {
            const int m_next = (tg2 + 1) * 16 + ld_m_sub;
            ldmatrix_x4(nx0, nx1, nx2, nx3,
                        static_cast<uint32_t>(__cvta_generic_to_shared(&sh_x_cur[m_next * 8 + swz_c])));
          }
          if (tg2 == 6 && has_nxt) {
            store_x_slice(nxt, lb, xv_nxt);
          }
          mma_m16n8k16_f16(acc[tg0][0], acc[tg0][1], acc[tg0][2], acc[tg0][3],
                           a0, a1, a2, a3, bx0, bx1,
                           acc[tg0][0], acc[tg0][1], acc[tg0][2], acc[tg0][3]);
          mma_m16n8k16_f16(acc[tg0 + 1][0], acc[tg0 + 1][1], acc[tg0 + 1][2], acc[tg0 + 1][3],
                           a0, a1, a2, a3, bx2, bx3,
                           acc[tg0 + 1][0], acc[tg0 + 1][1], acc[tg0 + 1][2], acc[tg0 + 1][3]);
          if (tg2 + 1 < 8) {
            bx0 = nx0; bx1 = nx1; bx2 = nx2; bx3 = nx3;
          }
        }
      }
    } else {
      // Partial-M tail path (e.g. M=64 or M % 128 != 0)
#pragma unroll 1
      for (int lb = 0; lb < 4; ++lb) {
        uint4 xv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (has_nxt) {
          xv_nxt = load_x_slice(st + 1, lb);
        }

        const int shft = lb * 8;
        const __half2 sc0 = fp8_byte_to_h2_x128(s_pk0 >> shft);
        const __half2 sc1 = fp8_byte_to_h2_x128(s_pk1 >> shft);

        const uint2 wb0 = sh_w2[(warp_row + g) * 4 + lb];
        const uint2 wb1 = sh_w2[(warp_row + g + 8) * 4 + lb];
        const uint32_t w0_lo = wb0.x >> shift_bits, w0_hi = wb0.y >> shift_bits;
        const uint32_t w1_lo = wb1.x >> shift_bits, w1_hi = wb1.y >> shift_bits;

        const uint32_t a0 = hmul2_u32(lop3_e2m1_u32(w0_lo << 9, w0_lo << 12), sc0);
        const uint32_t a1 = hmul2_u32(lop3_e2m1_u32(w1_lo << 9, w1_lo << 12), sc1);
        const uint32_t a2 = hmul2_u32(lop3_e2m1_u32(w0_hi << 9, w0_hi << 12), sc0);
        const uint32_t a3 = hmul2_u32(lop3_e2m1_u32(w1_hi << 9, w1_hi << 12), sc1);

        const int swz_c = (lb * 2 + ld_c_sub) ^ ld_row;
        uint32_t bx0, bx1, bx2, bx3;
        ldmatrix_x4(bx0, bx1, bx2, bx3,
                    static_cast<uint32_t>(__cvta_generic_to_shared(&sh_x_cur[ld_m_sub * 8 + swz_c])));

#pragma unroll
        for (int tg2 = 0; tg2 < 8; ++tg2) {
          const int tg0 = tg2 * 2;
          uint32_t nx0 = 0u, nx1 = 0u, nx2 = 0u, nx3 = 0u;
          if (tg2 + 1 < 8 && (tg0 + 2) < n_tok_groups) {
            const int m_next = (tg2 + 1) * 16 + ld_m_sub;
            ldmatrix_x4(nx0, nx1, nx2, nx3,
                        static_cast<uint32_t>(__cvta_generic_to_shared(&sh_x_cur[m_next * 8 + swz_c])));
          }
          if (tg0 < n_tok_groups) {
            mma_m16n8k16_f16(acc[tg0][0], acc[tg0][1], acc[tg0][2], acc[tg0][3],
                             a0, a1, a2, a3, bx0, bx1,
                             acc[tg0][0], acc[tg0][1], acc[tg0][2], acc[tg0][3]);
          }
          if (tg0 + 1 < n_tok_groups) {
            mma_m16n8k16_f16(acc[tg0 + 1][0], acc[tg0 + 1][1], acc[tg0 + 1][2], acc[tg0 + 1][3],
                             a0, a1, a2, a3, bx2, bx3,
                             acc[tg0 + 1][0], acc[tg0 + 1][1], acc[tg0 + 1][2], acc[tg0 + 1][3]);
          }
          bx0 = nx0; bx1 = nx1; bx2 = nx2; bx3 = nx3;
        }

        if (has_nxt) {
          store_x_slice(nxt, lb, xv_nxt);
        }
      }
    }

    // Single barrier per 64-K stage: completes W/S[nxt], publishes X[nxt], and releases cur!
    if (has_nxt) {
      asm volatile("cp.async.wait_group 0;\n" ::);
      __syncthreads();
    }
  }

  // Coalesced bank-conflict-free epilogue reusing sh_x[0] (16 KiB >= 5,120 B)
  __syncthreads();
  const float ep_scale = gs * 128.0f;
  float* sh_ep = reinterpret_cast<float*>(sh_x[0]) + warp_id * (8 * 20);
  const int sub_tok = lane >> 4;
  const int col_loc = lane & 15;
  const int gn = cta_n + warp_row + col_loc;
  const int u0 = t * 2;
  const int u1 = u0 + 1;

#pragma unroll
  for (int tg = 0; tg < 16; ++tg) {
    if (tg < n_tok_groups) {
      sh_ep[u0 * 20 + g]     = acc[tg][0] * ep_scale;
      sh_ep[u0 * 20 + g + 8] = acc[tg][2] * ep_scale;
      sh_ep[u1 * 20 + g]     = acc[tg][1] * ep_scale;
      sh_ep[u1 * 20 + g + 8] = acc[tg][3] * ep_scale;
      __syncwarp();

      if (gn < N) {
        const int m_base = cta_m + tg * 8;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int u = p * 2 + sub_tok;
          const int gm = m_base + u;
          if (gm < M) {
            float v = sh_ep[u * 20 + col_loc];
            const size_t idx = static_cast<size_t>(gm) * N + gn;
            if (add_residual) {
              v += __bfloat162float(y[idx]);
            }
            y[idx] = __float2bfloat16_rn(v);
          }
        }
      }
      __syncwarp();
    }
  }
}

// ============================================================================
// 8. Persistent FP8 lm_head + Inline Argmax + Last-CTA Merge (M=1 sh_x; M>=2 128B TC)
// ============================================================================
// Grid: (592, 1, 1), blockDim: 128, smem: 0. Static SMEM: 16,644 B (<= 48 KiB).
extern "C" __global__ __launch_bounds__(128) void q38_lm_head_fp8_argmax(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ scale,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_ids,
    int* __restrict__ barrier_cnt,
    int* __restrict__ out_ids,
    int M,
    int V,
    int K) {
  if (M <= 0 || V <= 0 || K <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int k4 = K >> 2;

  __shared__ __align__(16) uint32_t sh_buf[4096];  // 16,384 B
  __shared__ float sh_bv[8][4];
  __shared__ int sh_bi[8][4];
  __shared__ int sh_is_last;

  for (int m_base = 0; m_base < M; m_base += 8) {
    const int tm = min(8, M - m_base);
    const __nv_bfloat16* xm = x + static_cast<size_t>(m_base) * K;

    if (tm == 1 && K <= Q38_LM_SHX_MAX_K) {
      __half2* sh_x = reinterpret_cast<__half2*>(sh_buf);
      const uint2* x2 = reinterpret_cast<const uint2*>(xm);
      for (int c4 = tid; c4 < k4; c4 += 128) {
        const uint2 v = __ldg(&x2[c4]);
        __half2 he, ho;
        bf16x4_to_even_odd_h2(v.x, v.y, he, ho);
        sh_x[(c4 >> 2) * 10 + (c4 & 3) * 2 + 0] = he;
        sh_x[(c4 >> 2) * 10 + (c4 & 3) * 2 + 1] = ho;
      }
      __syncthreads();
      lm_fp8_4row_shx_m1(sh_x, w, scale, sh_bv, sh_bi, V, K);
    } else {
      lm_fp8_tc64_ldg_argmax(xm, w, scale, sh_bv, sh_bi, tm, V, K);
    }
    __syncthreads();

    if (tid == 0) {
      for (int m = 0; m < tm; ++m) {
        float bv = sh_bv[m][0];
        int bi = sh_bi[m][0];
        for (int wi = 1; wi < 4; ++wi) {
          if (sh_bv[m][wi] > bv || (sh_bv[m][wi] == bv && sh_bi[m][wi] < bi)) {
            bv = sh_bv[m][wi];
            bi = sh_bi[m][wi];
          }
        }
        const size_t out_off = static_cast<size_t>(m_base + m) * gridDim.x + blockIdx.x;
        partial_vals[out_off] = bv;
        partial_ids[out_off] = bi;
      }
    }
    __syncthreads();
  }

  lm_head_last_cta_merge(partial_vals, partial_ids, barrier_cnt, out_ids,
                         sh_bv, sh_bi, sh_is_last, M, V);
}

// ============================================================================
// 9. Per-Group-32 Symmetric BF16 -> Packed Offset-8 W4G32 Quantizer
// ============================================================================
// Grid: (N, 1, 1), blockDim: 256 (8 warps, 1 group of 32 elements per warp).
extern "C" __global__ __launch_bounds__(256) void q38_quantize_bf16_to_w4g32(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_packed,
    __half* __restrict__ dst_scale,
    int N,
    int K) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= N) return;
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int ng = K >> 5;

  const __nv_bfloat16* s_row = src + static_cast<size_t>(row) * K;
  uint8_t* d_row = dst_packed + static_cast<size_t>(row) * (K >> 1);
  __half* sc_row = dst_scale + static_cast<size_t>(row) * ng;

  for (int g = warp_id; g < ng; g += 8) {
    const float v = __bfloat162float(s_row[g * 32 + lane]);
    const float amax = warp_reduce_max(fabsf(v));
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 7.0f)) : 1.0f;
    const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    if (lane == 0) {
      sc_row[g] = __float2half_rn(sc);
    }
    const float qf = fminf(7.0f, fmaxf(-7.0f, rintf(v * inv)));
    const uint32_t q = static_cast<uint32_t>(static_cast<int>(qf) + 8);
    const uint32_t q_hi = __shfl_xor_sync(0xffffffffu, q, 1);
    if ((lane & 1) == 0) {
      d_row[g * 16 + (lane >> 1)] = static_cast<uint8_t>((q & 0xFu) | ((q_hi & 0xFu) << 4));
    }
  }
}

// ============================================================================
// 10. W4G32 GEMV -> BF16 (DFlash2 5L drafter, 0-sh_x L1 __ldg, <=56 regs, 0 spills!)
// ============================================================================
// Optimal grid: M==1: (min(592, ceil(N/8)), 1, 1); M>=2: (ceil(N/16), 1, 1); blockDim=128.
extern "C" __global__ __launch_bounds__(128) void q38_w4g32_gemv_bf16(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const __half* __restrict__ scale,
    __nv_bfloat16* __restrict__ y,
    int M,
    int N,
    int K,
    int add_residual) {
  __shared__ float sh_red[4 * 8 * 20];  // 2,560 B -> 189 KiB L1 cache/SM!
  w4g32_gemv_dispatch<__nv_bfloat16>(x, w_packed, scale, y, sh_red, M, N, K, add_residual);
}

// ============================================================================
// 11. W4G32 GEMV -> FP32 (DFlash2 draft_lm_head logits / sampling, <=56 regs, 0 spills!)
// ============================================================================
// Optimal grid: M==1: (min(592, ceil(N/8)), 1, 1); M>=2: (ceil(N/16), 1, 1); blockDim=128.
extern "C" __global__ __launch_bounds__(128) void q38_w4g32_gemv_f32(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const __half* __restrict__ scale,
    float* __restrict__ y,
    int M,
    int N,
    int K) {
  __shared__ float sh_red[4 * 8 * 20];  // 2,560 B -> 189 KiB L1 cache/SM!
  w4g32_gemv_dispatch<float>(x, w_packed, scale, y, sh_red, M, N, K, 0);
}

// ============================================================================
// 12. Persistent W4G32 lm_head + Inline Argmax + Merge (M=1 sh_x; M>=2 128B TC)
// ============================================================================
// Grid: (592, 1, 1), blockDim: 128, smem: 0. Static SMEM: 16,644 B (<= 48 KiB).
extern "C" __global__ __launch_bounds__(128) void q38_lm_head_w4g32_argmax(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const __half* __restrict__ scale,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_ids,
    int* __restrict__ barrier_cnt,
    int* __restrict__ out_ids,
    int M,
    int V,
    int K) {
  if (M <= 0 || V <= 0 || K <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int ng8 = K >> 3;

  __shared__ __align__(16) uint32_t sh_buf[4096];  // 16,384 B
  __shared__ float sh_bv[8][4];
  __shared__ int sh_bi[8][4];
  __shared__ int sh_is_last;

  for (int m_base = 0; m_base < M; m_base += 8) {
    const int tm = min(8, M - m_base);
    const __nv_bfloat16* xm = x + static_cast<size_t>(m_base) * K;

    if (tm == 1 && K <= Q38_LM_SHX_MAX_K) {
      __half2* sh_x = reinterpret_cast<__half2*>(sh_buf);
      const uint4* xv = reinterpret_cast<const uint4*>(xm);
      for (int g8 = tid; g8 < ng8; g8 += 128) {
        __half2* dst = sh_x + (g8 >> 2) * 18 + (g8 & 3) * 4;
        bf16x8_to_perm4_h2(__ldg(&xv[g8]), dst[0], dst[1], dst[2], dst[3]);
      }
      __syncthreads();
      lm_w4g32_4row_shx_m1(sh_x, w_packed, scale, sh_bv, sh_bi, V, K);
    } else {
      lm_w4g32_tc64_ldg_argmax(xm, w_packed, scale, sh_bv, sh_bi, tm, V, K);
    }
    __syncthreads();

    if (tid == 0) {
      for (int m = 0; m < tm; ++m) {
        float bv = sh_bv[m][0];
        int bi = sh_bi[m][0];
        for (int wi = 1; wi < 4; ++wi) {
          if (sh_bv[m][wi] > bv || (sh_bv[m][wi] == bv && sh_bi[m][wi] < bi)) {
            bv = sh_bv[m][wi];
            bi = sh_bi[m][wi];
          }
        }
        const size_t out_off = static_cast<size_t>(m_base + m) * gridDim.x + blockIdx.x;
        partial_vals[out_off] = bv;
        partial_ids[out_off] = bi;
      }
    }
    __syncthreads();
  }

  lm_head_last_cta_merge(partial_vals, partial_ids, barrier_cnt, out_ids,
                         sh_bv, sh_bi, sh_is_last, M, V);
}

// ============================================================================
// 13. BF16 GEMV (in_proj_a/b [48, 5120] & DFlash2 kernel_projection [1280, 5120])
// ============================================================================
// Grid: (ceil(N/4), 1, 1), blockDim: 128 (4 rows/CTA, grid-stride).
extern "C" __global__ __launch_bounds__(128) void q38_bf16_gemv(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M,
    int N,
    int K,
    int add_residual) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  switch (M) {
    case 1: bf16_gemv_1row_m<1>(x, w, y, N, K, add_residual); return;
    case 2: bf16_gemv_1row_m<2>(x, w, y, N, K, add_residual); return;
    case 3: bf16_gemv_1row_m<3>(x, w, y, N, K, add_residual); return;
    case 4: bf16_gemv_1row_m<4>(x, w, y, N, K, add_residual); return;
    default:
      for (int m0 = 0; m0 < M; m0 += 4) {
        const int rem = min(4, M - m0);
        const __nv_bfloat16* xm = x + static_cast<size_t>(m0) * K;
        __nv_bfloat16* ym = y + static_cast<size_t>(m0) * N;
        switch (rem) {
          case 1: bf16_gemv_1row_m<1>(xm, w, ym, N, K, add_residual); break;
          case 2: bf16_gemv_1row_m<2>(xm, w, ym, N, K, add_residual); break;
          case 3: bf16_gemv_1row_m<3>(xm, w, ym, N, K, add_residual); break;
          default: bf16_gemv_1row_m<4>(xm, w, ym, N, K, add_residual); break;
        }
      }
      return;
  }
}
