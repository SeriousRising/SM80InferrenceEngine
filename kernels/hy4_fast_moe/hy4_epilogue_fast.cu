// SPDX-License-Identifier: Apache-2.0
// Vectorized SM80 Hy4 MoE SwiGLU and ascending-order top-16 BF16 reduce epilogues.
// Bit-exact match to kernels/hy4_moe_cuda/moe.cu:89-112.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "../hy4_moe_cuda/shape.hpp"

namespace {

__device__ __forceinline__ __nv_bfloat16 swiglu_elem(float g, float u, int capped) {
  if (capped) {
    g = fminf(g, hy4::limit);
    u = fminf(fmaxf(u, -hy4::limit), hy4::limit);
  }
  // Eager BF16 SiLU rounds before the multiply (exact match to moe.cu:98).
  return __hmul(__float2bfloat16_rn(g / (1.0f + expf(-g))), __float2bfloat16_rn(u));
}

}  // namespace

// Grid: (cdiv(count, 2048), 1, 1), Block: (256, 1, 1) (8 warps, 8 BF16s/thread).
extern "C" __global__ void hy4_swiglu_fast(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int32_t count,
    int32_t capped) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t base = tid * 8;
  if (base >= count) return;

  const bool can_vec =
      (base + 8 <= count) &&
      ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(up) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(out) & 15u) == 0);

  if (can_vec) {
    const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate + base));
    const uint4 uv = __ldg(reinterpret_cast<const uint4*>(up + base));
    uint4 ov;
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 gf = __bfloat1622float2(g2[j]);
      const float2 uf = __bfloat1622float2(u2[j]);
      const __nv_bfloat16 r0 = swiglu_elem(gf.x, uf.x, capped);
      const __nv_bfloat16 r1 = swiglu_elem(gf.y, uf.y, capped);
      o2[j] = __halves2bfloat162(r0, r1);
    }
    *reinterpret_cast<uint4*>(out + base) = ov;
  } else {
    const int64_t end = (base + 8 < count) ? (base + 8) : static_cast<int64_t>(count);
    for (int64_t i = base; i < end; ++i) {
      out[i] = swiglu_elem(__bfloat162float(gate[i]), __bfloat162float(up[i]), capped);
    }
  }
}

// Grid: (6, M, 1), Block: (32, 1, 1) (1 warp/CTA, 32*8 = 256 BF16s/CTA, 6*256 = 1536 = latent).
// 100% coalesced uint4 loads along latent=1536; exact ascending top_k=16 BF16 sum.
extern "C" __global__ void hy4_reduce_fast(
    const __nv_bfloat16* __restrict__ down,
    const float* __restrict__ weights,
    __nv_bfloat16* __restrict__ out,
    int32_t rows) {
  constexpr int vecs_per_row = hy4::latent / 8;  // 192
  const int row = static_cast<int>(blockIdx.y);
  const int vec = static_cast<int>(blockIdx.x) * 32 + threadIdx.x;
  if (row >= rows || vec >= vecs_per_row) return;

  const int64_t row_expert_base = static_cast<int64_t>(row) * hy4::top_k;
  const float w_lane = (threadIdx.x < hy4::top_k)
                           ? __ldg(weights + row_expert_base + threadIdx.x)
                           : 0.0f;

  __nv_bfloat162 s0 = __float2bfloat162_rn(0.0f);
  __nv_bfloat162 s1 = s0;
  __nv_bfloat162 s2 = s0;
  __nv_bfloat162 s3 = s0;

  const uint4* down_vec = reinterpret_cast<const uint4*>(down);
#pragma unroll
  for (int j = 0; j < hy4::top_k; ++j) {
    const float wj = __shfl_sync(0xffffffffu, w_lane, j);
    const uint4 dv = __ldg(down_vec + (row_expert_base + j) * vecs_per_row + vec);
    const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&dv);
    const float2 f0 = __bfloat1622float2(d2[0]);
    const float2 f1 = __bfloat1622float2(d2[1]);
    const float2 f2 = __bfloat1622float2(d2[2]);
    const float2 f3 = __bfloat1622float2(d2[3]);
    s0 = __hadd2(s0, __floats2bfloat162_rn(f0.x * wj, f0.y * wj));
    s1 = __hadd2(s1, __floats2bfloat162_rn(f1.x * wj, f1.y * wj));
    s2 = __hadd2(s2, __floats2bfloat162_rn(f2.x * wj, f2.y * wj));
    s3 = __hadd2(s3, __floats2bfloat162_rn(f3.x * wj, f3.y * wj));
  }

  uint4 ov;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
  o2[0] = s0;
  o2[1] = s1;
  o2[2] = s2;
  o2[3] = s3;
  reinterpret_cast<uint4*>(out)[static_cast<int64_t>(row) * vecs_per_row + vec] = ov;
}

// Grid: (M, 1, 1), Block: (128, 1, 1) (4 warps; 3072 / (128*8) = 3 uint4s/thread).
// Fuses BF16 residual add (routed_out + shared_out) + combine_output_norm (eps=1e-5)
// in a single register-cached pass.
extern "C" __global__ __launch_bounds__(128) void hy4_add_output_norm_fast(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ gain,
    __nv_bfloat16* __restrict__ out,
    int32_t rows) {
  constexpr int vecs = hy4::hidden / 8;  // 384 = 3 * 128
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const uint4* av = reinterpret_cast<const uint4*>(a + static_cast<size_t>(row) * hy4::hidden);
  const uint4* bv = reinterpret_cast<const uint4*>(b + static_cast<size_t>(row) * hy4::hidden);
  const uint4* gv = reinterpret_cast<const uint4*>(gain);
  uint4* ov = reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * hy4::hidden);

  uint4 joined[3];
  float ss = 0.0f;
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const int idx = c * 128 + tid;
    const uint4 xa = __ldg(av + idx);
    const uint4 xb = __ldg(bv + idx);
    uint4 jv;
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&xa);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&xb);
    __nv_bfloat162* j2 = reinterpret_cast<__nv_bfloat162*>(&jv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162 s = __hadd2(a2[j], b2[j]);
      j2[j] = s;
      const float2 sf = __bfloat1622float2(s);
      ss = fmaf(sf.x, sf.x, ss);
      ss = fmaf(sf.y, sf.y, ss);
    }
    joined[c] = jv;
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  __shared__ float warp_ss[4];
  if (lane == 0) warp_ss[warp] = ss;
  __syncthreads();
  const float total = (warp_ss[0] + warp_ss[1]) + (warp_ss[2] + warp_ss[3]);
  const float inv = rsqrtf(total / static_cast<float>(hy4::hidden) + hy4::rms_eps);

#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const int idx = c * 128 + tid;
    const uint4 gg = __ldg(gv + idx);
    uint4 rv;
    const __nv_bfloat162* j2 = reinterpret_cast<const __nv_bfloat162*>(&joined[c]);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gg);
    __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&rv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 jf = __bfloat1622float2(j2[j]);
      const __nv_bfloat162 n2 = __floats2bfloat162_rn(jf.x * inv, jf.y * inv);
      r2[j] = __hmul2(n2, g2[j]);
    }
    ov[idx] = rv;
  }
}
