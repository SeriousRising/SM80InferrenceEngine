#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <stdint.h>

namespace {
constexpr int Threads = 576;
constexpr int Warps = Threads / 32;
constexpr int Hidden = 4 * Threads;
constexpr int FastStates = 5;
constexpr int FastQueries = 3;
constexpr int MaxStates = 16;
constexpr int MaxQueries = 4;
constexpr int FallbackBatch = 4;
// A power of two leaves large query significands intact while adding headroom for the sum.
constexpr float DotPrescale = 1.0f / 64.0f;

template<int States, int Queries, int Batch = States>
struct Scratch {
  float partial[Batch][1 + Queries][Warps];
  float inv[States];
  float weights[Queries][States];
  float out_inv[Queries];
};

union Workspace {
  Scratch<FastStates, FastQueries> fast;
  Scratch<MaxStates, MaxQueries, FallbackBatch> fallback;
};
static_assert(sizeof(Workspace) <= 2048);

__device__ __forceinline__ void save_sum(float value, float* partial) {
#pragma unroll
  for (int mask = 16; mask; mask >>= 1)
    value += __shfl_xor_sync(0xffffffff, value, mask);
  if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = value;
}

__device__ __forceinline__ float finish_sum(const float* partial) {
  float total = 0.0f;
#pragma unroll
  for (int warp = 0; warp < Warps; ++warp) total += partial[warp];
  return total;
}

template<class Storage>
__device__ __forceinline__ void finish_metrics(
    Storage& sm, int first, int count, int nq, float reciprocal_h) {
  const int job = threadIdx.x;
  if (job < count * (1 + nq)) {
    const int s = job % count, metric = job / count;
    const float total = finish_sum(sm.partial[s][metric]);
    if (metric == 0) sm.inv[first + s] = rsqrtf(total * reciprocal_h + 1e-6f);
    else sm.weights[metric - 1][first + s] = total;
  }
}

__device__ __forceinline__ void softmax(float* weights, const float* inv, int ns, float logit_scale) {
  float peak = -INFINITY;
#pragma unroll 1
  for (int s = 0; s < ns; ++s) {
    weights[s] *= inv[s] * logit_scale;
    peak = fmaxf(peak, weights[s]);
  }
  float sum = 0.0f;
  if (peak > -INFINITY && peak < INFINITY) {
#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
      weights[s] = expf(weights[s] - peak);
      sum += weights[s];
    }
  }
  // Preserve v3's NaN result for an undefined softmax.
  const float inv_sum = sum > 0.0f ? 1.0f / sum : __uint_as_float(0x7fc00000u);
#pragma unroll 1
  for (int s = 0; s < ns; ++s) weights[s] *= inv_sum;
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
  return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}

__device__ __forceinline__ float4 scale4(float4 v, float scale) {
  return {v.x * scale, v.y * scale, v.z * scale, v.w * scale};
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  return uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(lo))) |
         (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(hi))) << 16);
}

__device__ __forceinline__ void store_norm4(
    __nv_bfloat16* out, const __nv_bfloat16* gamma, float4 value, float inv) {
  const uint2 w = __ldg(reinterpret_cast<const uint2*>(gamma));
  const float4 v = scale4(value, inv);
  const uint2 bits{
      pack_bf16(v.x * __uint_as_float(w.x << 16), v.y * __uint_as_float(w.x & 0xffff0000u)),
      pack_bf16(v.z * __uint_as_float(w.y << 16), v.w * __uint_as_float(w.y & 0xffff0000u))};
#if defined(__CUDA_ARCH__)
  // NVCC can scalarize the store when the two packed words are built independently.
  asm volatile("st.global.v2.u32 [%0], {%1, %2};"
               :: "l"(__cvta_generic_to_global(out)), "r"(bits.x), "r"(bits.y) : "memory");
#else
  __builtin_memcpy(out, &bits, sizeof(bits));
#endif
}

template<bool Fused>
__device__ __forceinline__ void fast_path(
    const float4* blocks, const float4* partial, const float4* queries, float4* out,
    const __nv_bfloat16* gamma, __nv_bfloat16* bfout,
    Scratch<FastStates, FastQueries>& sm, int64_t pitch4, int nb, int nq,
    int normalize, float eps) {
  const int d = threadIdx.x;
  float4 qv[FastQueries];
#pragma unroll
  for (int q = 0; q < FastQueries; ++q)
    if (q < nq) qv[q] = scale4(__ldg(queries + q * Threads + d), DotPrescale);

  // Both state loops must unroll so these vectors stay individually addressable in registers.
  float4 v[FastStates];
#pragma unroll
  for (int s = 0; s < FastStates; ++s) {
    if (s <= nb) {
      v[s] = __ldg((s == nb ? partial : blocks + s * pitch4) + d);
      save_sum(dot4(v[s], v[s]), sm.partial[s][0]);
#pragma unroll
      for (int q = 0; q < FastQueries; ++q)
        if (q < nq) save_sum(dot4(v[s], qv[q]), sm.partial[s][1 + q]);
    }
  }

  __syncthreads();
  finish_metrics(sm, 0, nb + 1, nq, 1.0f / float(Hidden));
  __syncthreads();
  if (d < nq) softmax(sm.weights[d], sm.inv, nb + 1, (1.0f / DotPrescale) * rsqrtf(float(Hidden)));
  __syncthreads();

  float4 acc[FastQueries]{};
#pragma unroll
  for (int s = 0; s < FastStates; ++s) {
    if (s <= nb) {
      const float4 x = normalize ? scale4(v[s], sm.inv[s]) : v[s];
#pragma unroll
      for (int q = 0; q < FastQueries; ++q) {
        if (q < nq) {
          const float w = sm.weights[q][s];
          auto& a = acc[q];
          a.x = __fmaf_rn(w, x.x, a.x);
          a.y = __fmaf_rn(w, x.y, a.y);
          a.z = __fmaf_rn(w, x.z, a.z);
          a.w = __fmaf_rn(w, x.w, a.w);
        }
      }
    }
  }

  if constexpr (Fused) {
#pragma unroll
    for (int q = 0; q < FastQueries; ++q)
      if (q < nq) save_sum(dot4(acc[q], acc[q]), sm.partial[q][0]);
    __syncthreads();
    if (d < nq) sm.out_inv[d] = rsqrtf(finish_sum(sm.partial[d][0]) / float(Hidden) + eps);
    __syncthreads();
#pragma unroll
    for (int q = 0; q < FastQueries; ++q)
      if (q < nq) store_norm4(bfout + 4 * (q * pitch4 + d), gamma + q * Hidden + 4 * d,
                              acc[q], sm.out_inv[q]);
  } else {
#pragma unroll
    for (int q = 0; q < FastQueries; ++q)
      if (q < nq) out[q * pitch4 + d] = acc[q];
  }
}

template<bool Fused>
__device__ __forceinline__ void fallback_path(
    const float* blocks, const float* partial, const float* queries, float* out,
    const __nv_bfloat16* gamma, __nv_bfloat16* bfout,
    Scratch<MaxStates, MaxQueries, FallbackBatch>& sm, int64_t pitch, int H,
    int nb, int nq, int normalize, float eps) {
  const int tid = threadIdx.x, ns = nb + 1;
  const float reciprocal_h = 1.0f / float(H);
#pragma unroll 1
  for (int first = 0; first < ns; first += FallbackBatch) {
    const int count = ns - first < FallbackBatch ? ns - first : FallbackBatch;
#pragma unroll 1
    for (int i = 0; i < count; ++i) {
      const int s = first + i;
      const float* row = s == nb ? partial : blocks + s * pitch;
      float sq = 0.0f, dots[MaxQueries]{};
      for (int64_t d = tid; d < H; d += Threads) {
        const float v = __ldg(row + d);
        sq = __fmaf_rn(v, v, sq);
#pragma unroll
        for (int q = 0; q < MaxQueries; ++q) {
          if (q < nq) {
            const float query = __ldg(queries + int64_t(q) * H + d) * DotPrescale;
            dots[q] = __fmaf_rn(v, query, dots[q]);
          }
        }
      }
      save_sum(sq, sm.partial[i][0]);
#pragma unroll
      for (int q = 0; q < MaxQueries; ++q)
        if (q < nq) save_sum(dots[q], sm.partial[i][1 + q]);
    }
    __syncthreads();
    finish_metrics(sm, first, count, nq, reciprocal_h);
    __syncthreads();
  }

  if (tid < nq) softmax(sm.weights[tid], sm.inv, ns, (1.0f / DotPrescale) * rsqrtf(float(H)));
  __syncthreads();

  // Arbitrary H can exceed the number of accumulators a thread can retain.
#pragma unroll 1
  for (int pass = Fused ? 0 : 1; pass < 2; ++pass) {
    float sq[MaxQueries]{};
    for (int64_t d = tid; d < H; d += Threads) {
      float acc[MaxQueries]{};
#pragma unroll 1
      for (int s = 0; s < ns; ++s) {
        const float* row = s == nb ? partial : blocks + s * pitch;
        float v = __ldg(row + d);
        if (normalize) v *= sm.inv[s];
#pragma unroll
        for (int q = 0; q < MaxQueries; ++q)
          if (q < nq) acc[q] = __fmaf_rn(sm.weights[q][s], v, acc[q]);
      }
#pragma unroll
      for (int q = 0; q < MaxQueries; ++q) if (q < nq) {
        if constexpr (Fused) {
          if (pass == 0) sq[q] = __fmaf_rn(acc[q], acc[q], sq[q]);
          else bfout[q * pitch + d] = __float2bfloat16_rn(
              (acc[q] * sm.out_inv[q]) * __bfloat162float(__ldg(gamma + int64_t(q) * H + d)));
        } else {
          out[q * pitch + d] = acc[q];
        }
      }
    }
    if constexpr (Fused) {
      if (pass == 0) {
#pragma unroll
        for (int q = 0; q < MaxQueries; ++q)
          if (q < nq) save_sum(sq[q], sm.partial[q][0]);
        __syncthreads();
        if (tid < nq) sm.out_inv[tid] = rsqrtf(finish_sum(sm.partial[tid][0]) / float(H) + eps);
        __syncthreads();
      }
    }
  }
}

template<bool Fused>
__device__ __forceinline__ void residual(
    const float* blocks, const float* partial, const float* queries, float* out,
    const __nv_bfloat16* gamma, __nv_bfloat16* bfout,
    int M, int H, int nb, int nq, int normalize, float eps) {
  const int token = blockIdx.x;
  if (token >= M || H <= 0 || nb < 0 || nb >= MaxStates || nq <= 0 || nq > MaxQueries) return;

  __shared__ Workspace sm;
  const uintptr_t fp_addr = (nb ? reinterpret_cast<uintptr_t>(blocks) : 0)
      | reinterpret_cast<uintptr_t>(partial) | reinterpret_cast<uintptr_t>(queries)
      | reinterpret_cast<uintptr_t>(out);
  const uintptr_t bf_addr = reinterpret_cast<uintptr_t>(gamma) | reinterpret_cast<uintptr_t>(bfout);
  const int64_t pitch = int64_t(M) * H, offset = int64_t(token) * H;
  if (nb) blocks += offset;
  partial += offset;
  if constexpr (Fused) bfout += offset;
  else out += offset;

  if (H == Hidden && nb < FastStates && nq <= FastQueries &&
      (fp_addr & 15) == 0 && (!Fused || (bf_addr & 7) == 0)) {
    fast_path<Fused>(reinterpret_cast<const float4*>(blocks),
                     reinterpret_cast<const float4*>(partial),
                     reinterpret_cast<const float4*>(queries), reinterpret_cast<float4*>(out),
                     gamma, bfout, sm.fast, pitch / 4, nb, nq, normalize, eps);
  } else {
    fallback_path<Fused>(blocks, partial, queries, out, gamma, bfout, sm.fallback,
                         pitch, H, nb, nq, normalize, eps);
  }
}
} // namespace

extern "C" __global__ void __launch_bounds__(576, 1) attn_residual_fast_smallm_cuda(
    const float* blocks_ptr, const float* partial_ptr, const float* queries_ptr, float* out_ptr,
    int32_t M, int32_t H, int32_t num_blocks, int32_t num_queries, int32_t normalize_values) {
  residual<false>(blocks_ptr, partial_ptr, queries_ptr, out_ptr, nullptr, nullptr,
                  M, H, num_blocks, num_queries, normalize_values, 0.0f);
}

extern "C" __global__ void __launch_bounds__(576, 1) attn_residual_rmsnorm_smallm_cuda(
    const float* blocks_ptr, const float* partial_ptr, const float* queries_ptr,
    const __nv_bfloat16* norm_w_ptr, __nv_bfloat16* out_bf16_ptr, int32_t M, int32_t H,
    int32_t num_blocks, int32_t num_queries, int32_t normalize_values, float eps) {
  residual<true>(blocks_ptr, partial_ptr, queries_ptr, nullptr, norm_w_ptr, out_bf16_ptr,
                 M, H, num_blocks, num_queries, normalize_values, eps);
}
