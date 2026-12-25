// SPDX-License-Identifier: Apache-2.0
// FP8/FP4 bit tricks, shared-memory copies and Tensor-Core instructions that the raw SM80 kernel packs share.
// CUDA 12.0+ compatible (no <cuda_fp8.h>, no SM90+ PTX).
#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

#include "bf16_math.cuh"

// ============================================================================
// FP8 E4M3 & FP4 E2M1 Bit Tricks
// ============================================================================

// Bit-exact branchless FP8 E4M3 x2 -> FP16 x2 * 2^-8 (exact for all finite values:
// normal, subnormal, +-0). Extracts byte 0 (bits 0..7) and byte 2 (bits 16..23) of u01.
__device__ __forceinline__ uint32_t fp8x2_to_f16x2_m8(uint32_t u01) {
  uint32_t s = (u01 << 8) & 0x80008000u;
  uint32_t m = u01 << 7;
  uint32_t res;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(res) : "r"(m), "r"(0x3F803F80u), "r"(s));
  return res;
}

// Bit-exact branchless SM80 LOP3-SHIFT FP4 E2M1 -> FP16 x2 * 2^-14 (FP16 exponent 0 is subnormal 0.M * 2^-14).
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

// ============================================================================
// BF16 Tile Operands
// ============================================================================

__device__ __forceinline__ uint4 pack_f32x8_to_bf16x8(float4 f0, float4 f1) {
  return make_uint4(
      pack_bf16x2_rn(f0.x, f0.y),
      pack_bf16x2_rn(f0.z, f0.w),
      pack_bf16x2_rn(f1.x, f1.y),
      pack_bf16x2_rn(f1.z, f1.w));
}

__device__ __forceinline__ uint32_t scale_bf16x2_f32(uint32_t a, float2 s) {
  const float2 av = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
  return pack_bf16x2_rn(av.x * s.x, av.y * s.y);
}

// ============================================================================
// Shared Memory & Tensor-Core Instructions
// ============================================================================

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// Bank-conflict-free 32-bit XOR swizzle for FP32 tiles of width 64 or 128.
// Mask is in {0, 4, 8, 12, 16, 20, 24, 28} (always 4-float / 16-byte aligned),
// preserving contiguous float4 and float2 vector accesses with 0 bank conflicts
// on float4 load/store and 2-phase float2 (LDS.64/STS.64) reads/updates.
__device__ __forceinline__ int swz_col_f32(int r, int c) {
  return c ^ (((r & 3) << 3) | (r & 4));
}

__device__ __forceinline__ void cp16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"(smem_u32(dst)), "l"(src) : "memory");
}

// cp16 that writes zeros instead when the source is not valid.
__device__ __forceinline__ void cp16_zfill(uint32_t dst_smem, const void* src, bool valid) {
  const int src_size = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst_smem), "l"(src), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

// Wait until at most n committed copy groups are still in flight.
template <int n>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(n) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr)
      : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr)
      : "memory");
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&acc)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&acc)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  mma_m16n8k16_bf16(acc, a[0], a[1], a[2], a[3], b0, b1);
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
