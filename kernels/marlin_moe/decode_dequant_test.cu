// SPDX-License-Identifier: Apache-2.0
// Standalone device regression test, excluded from the serving manifest.
#include "decode.cu"

namespace sm80_decode {
__device__ inline uint32_t legacy_scaled_pair(uint32_t q, unsigned scale_bits) {
  const unsigned raw = (q & 0x80008000u) | ((q & 0x70007000u) >> 3);
  const __half2 fp4 = *reinterpret_cast<const __half2*>(&raw);
  const __half scale = __ushort_as_half(static_cast<unsigned short>(scale_bits));
  const __half2 product = __hmul2(fp4, __halves2half2(scale, scale));
  const uint32_t correction = 0x58005800u;  // Two exact FP16 128 factors.
  const float2 normal = __half22float2(
      __hmul2(product, *reinterpret_cast<const __half2*>(&correction)));
  // FP4 is biased by 2^-14 and the processed scale by 2^7. Undo 2^-7
  // here and undo the global scale's 2^119 bias once in the epilogue.
  const __nv_bfloat162 result = __floats2bfloat162_rn(normal.x, normal.y);
  return *reinterpret_cast<const uint32_t*>(&result);
}

}  // namespace sm80_decode

extern "C" __global__ void check_decode_dequant(uint32_t* output) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 120 * 256) return;
  const unsigned scale = i / 256 == 0 ? 0 : i / 256 + 127;
  const uint32_t q = (uint32_t(i % 16) << 12) | (uint32_t(i / 16 % 16) << 28);
  output[2 * i] = sm80_decode::scaled_pair(q, scale << 7);
  output[2 * i + 1] = sm80_decode::legacy_scaled_pair(q, scale << 7);
}
