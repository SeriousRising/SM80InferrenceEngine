// SPDX-License-Identifier: Apache-2.0
#include <stdint.h>
#include <cuda_bf16.h>

namespace {

using bf16 = __nv_bfloat16;

constexpr int kStreams = 4;
constexpr int kHidden = 3072;
constexpr int kWidth = kStreams * kHidden;  // 12288
constexpr int kSplits = 8;                  // 12288 / 8 = 1536 elems per CTA
constexpr int kSplitWidth = kWidth / kSplits;
constexpr int kDotThreads = 64;             // 2 warps: 64 * 8 = 512 elems/iter -> 3 iters
constexpr int kFinishThreads = 32;          // 1 warp: 32 * 8 = 256 elems/CTA -> 12 CTAs
constexpr int kNormThreads = 128;           // 4 warps: 128 * 8 = 1024 elems/iter
constexpr int kFusedIhcThreads = 256;       // 8 warps: 256 * 8 = 2048 elems/iter
constexpr int kFusedIhcWarps = kFusedIhcThreads / 32;  // 8
constexpr float kNormEps = 1e-5f;
constexpr float kHcEps = 1e-6f;

constexpr int kPreScratchStride = (2 * kStreams + 1) * kSplits;   // 72 floats/token
constexpr int kHeadScratchStride = (kStreams + 1) * kSplits;      // 40 floats/token

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, delta);
    }
    return v;
}

__device__ __forceinline__ float group8_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

template<int Warps>
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float partials[Warps];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v = warp_sum(v);
    if (lane == 0) partials[warp] = v;
    __syncthreads();
    float total = lane < Warps ? partials[lane] : 0.0f;
    #pragma unroll
    for (int delta = Warps / 2; delta > 0; delta >>= 1) {
        total += __shfl_xor_sync(0xffffffffu, total, delta);
    }
    total = __shfl_sync(0xffffffffu, total, 0);
    __syncthreads();
    return total;
}

__device__ __forceinline__ void accum_bf16_pair_dot_ss(
        uint32_t x_pair, float w0, float w1,
        float& dot0, float& dot1, float& ss0, float& ss1, bool do_ss) {
    const float v0 = __uint_as_float(x_pair << 16);
    const float v1 = __uint_as_float(x_pair & 0xffff0000u);
    dot0 = __fmaf_rn(v0, w0, dot0);
    dot1 = __fmaf_rn(v1, w1, dot1);
    if (do_ss) {
        ss0 = __fmaf_rn(v0, v0, ss0);
        ss1 = __fmaf_rn(v1, v1, ss1);
    }
}

__device__ __forceinline__ float sum_squares_uint4(uint4 xv) {
    float s0 = 0.0f, s1 = 0.0f;
    auto pair = [&](uint32_t p) __attribute__((always_inline)) {
        const float v0 = __uint_as_float(p << 16);
        const float v1 = __uint_as_float(p & 0xffff0000u);
        s0 = __fmaf_rn(v0, v0, s0);
        s1 = __fmaf_rn(v1, v1, s1);
    };
    pair(xv.x);
    pair(xv.y);
    pair(xv.z);
    pair(xv.w);
    return s0 + s1;
}

__device__ __forceinline__ uint32_t collapse_pair(
        uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
        float p0, float p1, float p2, float p3) {
    float lo = __fmul_rn(p0, __uint_as_float(s0 << 16));
    lo = __fadd_rn(lo, __fmul_rn(p1, __uint_as_float(s1 << 16)));
    lo = __fadd_rn(lo, __fmul_rn(p2, __uint_as_float(s2 << 16)));
    lo = __fadd_rn(lo, __fmul_rn(p3, __uint_as_float(s3 << 16)));

    float hi = __fmul_rn(p0, __uint_as_float(s0 & 0xffff0000u));
    hi = __fadd_rn(hi, __fmul_rn(p1, __uint_as_float(s1 & 0xffff0000u)));
    hi = __fadd_rn(hi, __fmul_rn(p2, __uint_as_float(s2 & 0xffff0000u)));
    hi = __fadd_rn(hi, __fmul_rn(p3, __uint_as_float(s3 & 0xffff0000u)));

    const uint16_t o0 = __bfloat16_as_ushort(__float2bfloat16_rn(lo));
    const uint16_t o1 = __bfloat16_as_ushort(__float2bfloat16_rn(hi));
    return uint32_t(o0) | (uint32_t(o1) << 16);
}

__device__ __forceinline__ uint32_t rmsnorm_pair(
        uint32_t x_pair, uint32_t w_pair, float inv) {
    const float x0 = __uint_as_float(x_pair << 16);
    const float x1 = __uint_as_float(x_pair & 0xffff0000u);
    const float w0 = __uint_as_float(w_pair << 16);
    const float w1 = __uint_as_float(w_pair & 0xffff0000u);
    const float n0 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(x0, inv)));
    const float n1 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(x1, inv)));
    const uint16_t o0 = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(n0, w0)));
    const uint16_t o1 = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(n1, w1)));
    return uint32_t(o0) | (uint32_t(o1) << 16);
}

__device__ __forceinline__ uint4 rmsnorm_uint4(uint4 xv, uint4 wv, float inv) {
    return make_uint4(
        rmsnorm_pair(xv.x, wv.x, inv),
        rmsnorm_pair(xv.y, wv.y, inv),
        rmsnorm_pair(xv.z, wv.z, inv),
        rmsnorm_pair(xv.w, wv.w, inv));
}

__device__ __forceinline__ uint32_t add_bf16_pair_rn(uint32_t a_pair, uint32_t b_pair) {
    const float a0 = __uint_as_float(a_pair << 16);
    const float b0 = __uint_as_float(b_pair << 16);
    const float a1 = __uint_as_float(a_pair & 0xffff0000u);
    const float b1 = __uint_as_float(b_pair & 0xffff0000u);
    const uint16_t o0 = __bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(a0, b0)));
    const uint16_t o1 = __bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(a1, b1)));
    return uint32_t(o0) | (uint32_t(o1) << 16);
}

__device__ __forceinline__ uint4 add_bf16_uint4_rn(uint4 a, uint4 b) {
    return make_uint4(
        add_bf16_pair_rn(a.x, b.x),
        add_bf16_pair_rn(a.y, b.y),
        add_bf16_pair_rn(a.z, b.z),
        add_bf16_pair_rn(a.w, b.w));
}

__device__ __forceinline__ uint32_t ihc_post_pair(
        uint32_t res_pair, float p, float b0, float b1) {
    const float r0 = __uint_as_float(res_pair << 16);
    const float r1 = __uint_as_float(res_pair & 0xffff0000u);
    // Match hy4_ihc_post_fast bit-for-bit: separate __fmul_rn + __fadd_rn before BF16 RN cast.
    const float o0 = __fadd_rn(__fmul_rn(p, b0), r0);
    const float o1 = __fadd_rn(__fmul_rn(p, b1), r1);
    const uint16_t u0 = __bfloat16_as_ushort(__float2bfloat16_rn(o0));
    const uint16_t u1 = __bfloat16_as_ushort(__float2bfloat16_rn(o1));
    return uint32_t(u0) | (uint32_t(u1) << 16);
}

template<int Gates, int ScratchStride>
__device__ __forceinline__ void ihc_dots_impl(
        const uint16_t* __restrict__ streams,
        const float* __restrict__ fn,
        float* __restrict__ scratch) {
    const size_t token = blockIdx.x;
    const int gate = blockIdx.y / kSplits;
    const int split = blockIdx.y % kSplits;
    const int tid = threadIdx.x;
    const bool do_ss = (gate == 0);

    const int base_col = split * kSplitWidth + tid * 8;
    const uint16_t* x = streams + token * kWidth + base_col;
    const float* w = fn + size_t(gate) * kWidth + base_col;

    float dot0 = 0.0f, dot1 = 0.0f;
    float ss0 = 0.0f, ss1 = 0.0f;

    #pragma unroll
    for (int iter = 0; iter < kSplitWidth / (kDotThreads * 8); ++iter) {
        const int off = iter * (kDotThreads * 8);
        const uint4 xv = *reinterpret_cast<const uint4*>(x + off);
        const float4 w0 = *reinterpret_cast<const float4*>(w + off);
        const float4 w1 = *reinterpret_cast<const float4*>(w + off + 4);
        accum_bf16_pair_dot_ss(xv.x, w0.x, w0.y, dot0, dot1, ss0, ss1, do_ss);
        accum_bf16_pair_dot_ss(xv.y, w0.z, w0.w, dot0, dot1, ss0, ss1, do_ss);
        accum_bf16_pair_dot_ss(xv.z, w1.x, w1.y, dot0, dot1, ss0, ss1, do_ss);
        accum_bf16_pair_dot_ss(xv.w, w1.z, w1.w, dot0, dot1, ss0, ss1, do_ss);
    }

    const float dot_sum = block_sum<kDotThreads / 32>(dot0 + dot1);
    float* dst = scratch + token * ScratchStride;
    if (tid == 0) {
        dst[gate * kSplits + split] = dot_sum;
    }
    if (do_ss) {
        const float ss_sum = block_sum<kDotThreads / 32>(ss0 + ss1);
        if (tid == 0) {
            dst[Gates * kSplits + split] = ss_sum;
        }
    }
}

__device__ __forceinline__ void collapse_chunk_uint4(
        const uint16_t* __restrict__ x,
        uint16_t* __restrict__ collapsed,
        size_t token,
        float p0, float p1, float p2, float p3) {
    const int col = blockIdx.y * (kFinishThreads * 8) + threadIdx.x * 8;
    const uint4 s0 = *reinterpret_cast<const uint4*>(x + 0 * kHidden + col);
    const uint4 s1 = *reinterpret_cast<const uint4*>(x + 1 * kHidden + col);
    const uint4 s2 = *reinterpret_cast<const uint4*>(x + 2 * kHidden + col);
    const uint4 s3 = *reinterpret_cast<const uint4*>(x + 3 * kHidden + col);

    const uint4 out = make_uint4(
        collapse_pair(s0.x, s1.x, s2.x, s3.x, p0, p1, p2, p3),
        collapse_pair(s0.y, s1.y, s2.y, s3.y, p0, p1, p2, p3),
        collapse_pair(s0.z, s1.z, s2.z, s3.z, p0, p1, p2, p3),
        collapse_pair(s0.w, s1.w, s2.w, s3.w, p0, p1, p2, p3));
    *reinterpret_cast<uint4*>(collapsed + token * kHidden + col) = out;
}

}  // namespace

// Stage 1 for hy4_ihc_pre: 64 CTAs/token (8 gates x 8 K-splits), 64 threads/CTA.
// Each CTA reads 1536 FP32 weights + 1536 BF16 stream values with 128-bit loads.
// Gate-0 CTAs piggyback sum-of-squares on the already-loaded BF16 registers (0 extra reads).
// Scratch layout: [M, 72] FP32 (8*8 gate dot partials + 8 ss partials). No memset needed.
extern "C" __global__ __launch_bounds__(kDotThreads) void hy4_ihc_pre_dots_fast(
        const uint16_t* __restrict__ streams,
        const float* __restrict__ fn,
        float* __restrict__ scratch) {
    ihc_dots_impl<2 * kStreams, kPreScratchStride>(streams, fn, scratch);
}

// Stage 2 for hy4_ihc_pre: 12 CTAs/token, 1 warp/CTA (32 threads x 8 BF16 = 256/CTA).
// Reduces the 8 split partials per gate + ss purely in warp registers (0 smem, 0 barriers),
// writes post[token, 0..3] from blockIdx.y==0, and collapses all 4 streams with uint4 I/O.
extern "C" __global__ __launch_bounds__(kFinishThreads) void hy4_ihc_pre_fast(
        const uint16_t* __restrict__ streams,
        const float* __restrict__ base,
        const float* __restrict__ scale,
        const float* __restrict__ scratch,
        float* __restrict__ post,
        uint16_t* __restrict__ collapsed) {
    const size_t token = blockIdx.x;
    const int lane = threadIdx.x;
    const float* src = scratch + token * kPreScratchStride;

    // Lanes 0..31 load gates 0..3 (8 splits each) and gates 4..7 (8 splits each).
    const float d_lo = group8_sum(src[lane]);
    const float d_hi = group8_sum(src[32 + lane]);
    const float ss_lane = (lane < kSplits) ? src[64 + lane] : 0.0f;
    const float ss = __shfl_sync(0xffffffffu, group8_sum(ss_lane), 0);
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(ss, float(kWidth)), kNormEps));

    const int src_lane = (lane & 3) * kSplits;
    const float dot_pre = __shfl_sync(0xffffffffu, d_lo, src_lane);
    const float dot_post = __shfl_sync(0xffffffffu, d_hi, src_lane);

    float pre_val = 0.0f;
    if (lane < kStreams) {
        const float logit = __fadd_rn(__fmul_rn(__fmul_rn(dot_pre, inv), scale[0]), base[lane]);
        pre_val = __fadd_rn(sigmoidf_fast(logit), kHcEps);
    } else if (blockIdx.y == 0 && lane < 2 * kStreams) {
        const int g = lane;
        const float logit = __fadd_rn(__fmul_rn(__fmul_rn(dot_post, inv), scale[1]), base[g]);
        post[token * kStreams + (g - kStreams)] =
            __fadd_rn(__fmul_rn(2.0f, sigmoidf_fast(logit)), kHcEps);
    }

    const float p0 = __shfl_sync(0xffffffffu, pre_val, 0);
    const float p1 = __shfl_sync(0xffffffffu, pre_val, 1);
    const float p2 = __shfl_sync(0xffffffffu, pre_val, 2);
    const float p3 = __shfl_sync(0xffffffffu, pre_val, 3);

    collapse_chunk_uint4(streams + token * kWidth, collapsed, token, p0, p1, p2, p3);
}

// Stage 1 for hy4_ihc_head: 32 CTAs/token (4 gates x 8 K-splits), 64 threads/CTA.
// Scratch layout: [M, 40] FP32 (4*8 gate dot partials + 8 ss partials). No memset needed.
extern "C" __global__ __launch_bounds__(kDotThreads) void hy4_ihc_head_dots_fast(
        const uint16_t* __restrict__ streams,
        const float* __restrict__ fn,
        float* __restrict__ scratch) {
    ihc_dots_impl<kStreams, kHeadScratchStride>(streams, fn, scratch);
}

// Stage 2 for hy4_ihc_head: 12 CTAs/token, 1 warp/CTA (32 threads x 8 BF16 = 256/CTA).
extern "C" __global__ __launch_bounds__(kFinishThreads) void hy4_ihc_head_fast(
        const uint16_t* __restrict__ streams,
        const float* __restrict__ base,
        const float* __restrict__ scale,
        const float* __restrict__ scratch,
        uint16_t* __restrict__ collapsed) {
    const size_t token = blockIdx.x;
    const int lane = threadIdx.x;
    const float* src = scratch + token * kHeadScratchStride;

    const float d_lo = group8_sum(src[lane]);
    const float ss_lane = (lane < kSplits) ? src[32 + lane] : 0.0f;
    const float ss = __shfl_sync(0xffffffffu, group8_sum(ss_lane), 0);
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(ss, float(kWidth)), kNormEps));

    const float dot_pre = __shfl_sync(0xffffffffu, d_lo, (lane & 3) * kSplits);
    float pre_val = 0.0f;
    if (lane < kStreams) {
        const float logit = __fadd_rn(__fmul_rn(__fmul_rn(dot_pre, inv), scale[0]), base[lane]);
        pre_val = __fadd_rn(sigmoidf_fast(logit), kHcEps);
    }

    const float p0 = __shfl_sync(0xffffffffu, pre_val, 0);
    const float p1 = __shfl_sync(0xffffffffu, pre_val, 1);
    const float p2 = __shfl_sync(0xffffffffu, pre_val, 2);
    const float p3 = __shfl_sync(0xffffffffu, pre_val, 3);

    collapse_chunk_uint4(streams + token * kWidth, collapsed, token, p0, p1, p2, p3);
}

// Fast vectorized RMSNorm for width multiples of 128 (1024, 3072, 12288, ...).
// Single CTA per row (128 threads x 8 BF16 = 1024 elems/iter).
// Matches hy4_ihc_rmsnorm exact rounding: bf16(bf16(x * inv) * weight).
// Fast paths for width=1024 and width=3072 cache x in registers (single HBM read of x).
extern "C" __global__ __launch_bounds__(kNormThreads) void hy4_ihc_rmsnorm_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ weight,
        uint16_t* __restrict__ out,
        int width) {
    const size_t row = size_t(blockIdx.x) * width;
    const int tid = threadIdx.x;
    const uint16_t* x_row = x + row;
    uint16_t* o_row = out + row;

    if (width == 3072) {
        const int i0 = tid * 8;
        const int i1 = i0 + 1024;
        const int i2 = i0 + 2048;
        const uint4 x0 = *reinterpret_cast<const uint4*>(x_row + i0);
        const uint4 x1 = *reinterpret_cast<const uint4*>(x_row + i1);
        const uint4 x2 = *reinterpret_cast<const uint4*>(x_row + i2);
        const float ss = (sum_squares_uint4(x0) + sum_squares_uint4(x1)) + sum_squares_uint4(x2);
        const float total = block_sum<kNormThreads / 32>(ss);
        const float inv = rsqrtf(__fadd_rn(__fdiv_rn(total, 3072.0f), kNormEps));
        const uint4 w0 = *reinterpret_cast<const uint4*>(weight + i0);
        const uint4 w1 = *reinterpret_cast<const uint4*>(weight + i1);
        const uint4 w2 = *reinterpret_cast<const uint4*>(weight + i2);
        *reinterpret_cast<uint4*>(o_row + i0) = rmsnorm_uint4(x0, w0, inv);
        *reinterpret_cast<uint4*>(o_row + i1) = rmsnorm_uint4(x1, w1, inv);
        *reinterpret_cast<uint4*>(o_row + i2) = rmsnorm_uint4(x2, w2, inv);
        return;
    }

    if (width == 1024) {
        const int i0 = tid * 8;
        const uint4 x0 = *reinterpret_cast<const uint4*>(x_row + i0);
        const float total = block_sum<kNormThreads / 32>(sum_squares_uint4(x0));
        const float inv = rsqrtf(__fadd_rn(__fdiv_rn(total, 1024.0f), kNormEps));
        const uint4 w0 = *reinterpret_cast<const uint4*>(weight + i0);
        *reinterpret_cast<uint4*>(o_row + i0) = rmsnorm_uint4(x0, w0, inv);
        return;
    }

    float ss = 0.0f;
    for (int i = tid * 8; i < width; i += kNormThreads * 8) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x_row + i);
        ss += sum_squares_uint4(xv);
    }
    const float total = block_sum<kNormThreads / 32>(ss);
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(total, float(width)), kNormEps));
    for (int i = tid * 8; i < width; i += kNormThreads * 8) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x_row + i);
        const uint4 wv = *reinterpret_cast<const uint4*>(weight + i);
        *reinterpret_cast<uint4*>(o_row + i) = rmsnorm_uint4(xv, wv, inv);
    }
}

// Vectorized strided BF16 bias-add + copy:
//   dst[row * dst_stride + col] = bf16(fp32(src[row * width + col]) + fp32(bias[col]))
// - 4 warps/CTA (128 threads x 8 BF16 = 1024 cols/CTA).
// - Logical grid: (cdiv(width, 1024), rows, 1).
// - Exact FP32 addition + __float2bfloat16_rn matching hy4_engram_project.
// - 128-bit uint4 fast path when width % 8 == 0, dst_stride % 8 == 0, and 16B-aligned;
//   coalesced scalar fallback otherwise.
extern "C" __global__ __launch_bounds__(kNormThreads) void hy4_add_bias_strided_bf16(
        const uint16_t* __restrict__ src,
        const uint16_t* __restrict__ bias,
        uint16_t* __restrict__ dst,
        int rows,
        int width,
        int dst_stride) {
    const int row = blockIdx.y;
    if (row >= rows || width <= 0) return;

    const int tile_base = blockIdx.x * (kNormThreads * 8);
    if (tile_base >= width) return;

    const uint16_t* src_row = src + size_t(row) * width;
    uint16_t* dst_row = dst + size_t(row) * dst_stride;

    const bool vec_ok = ((width & 7) == 0)
        && ((dst_stride & 7) == 0)
        && (((reinterpret_cast<uintptr_t>(src)
              | reinterpret_cast<uintptr_t>(bias)
              | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);

    if (vec_ok) {
        const int col = tile_base + threadIdx.x * 8;
        if (col < width) {
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(src_row + col));
            const uint4 bv = __ldg(reinterpret_cast<const uint4*>(bias + col));
            *reinterpret_cast<uint4*>(dst_row + col) = add_bf16_uint4_rn(sv, bv);
        }
        return;
    }

    const int tile_end = min(width, tile_base + kNormThreads * 8);
    for (int col = tile_base + threadIdx.x; col < tile_end; col += kNormThreads) {
        const float s = __uint_as_float(uint32_t(__ldg(src_row + col)) << 16);
        const float b = __uint_as_float(uint32_t(__ldg(bias + col)) << 16);
        dst_row[col] = __bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(s, b)));
    }
}

// Fused iHC pre-collapse + RMSNorm: replaces hy4_ihc_pre_dots_fast + hy4_ihc_pre_fast +
// hy4_ihc_rmsnorm_fast(width=3072) with a single CTA/row launch.
// - 8 warps/CTA (256 threads x 8 BF16 = 2048 elems/iter -> 6 iters over 12288).
// - Logical grid: (rows, 1, 1).
// - Preserves exact BF16 rounding boundaries of hy4_ihc_pre_fast and hy4_ihc_rmsnorm_fast:
//   collapsed_bf16 = bf16(sum_h pre_w[h] * streams[h]), out = bf16(bf16(collapsed_bf16 * inv_rms) * norm_weight).
extern "C" __global__ __launch_bounds__(kFusedIhcThreads) void hy4_ihc_pre_rmsnorm_fast(
        const uint16_t* __restrict__ streams,
        const float* __restrict__ fn,
        const float* __restrict__ base,
        const float* __restrict__ scale,
        const uint16_t* __restrict__ norm_weight,
        float* __restrict__ post,
        uint16_t* __restrict__ out,
        int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint16_t* s_row = streams + size_t(row) * kWidth;

    float dot[2 * kStreams] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float ss0 = 0.0f;
    float ss1 = 0.0f;

    #pragma unroll 1
    for (int iter = 0; iter < kWidth / (kFusedIhcThreads * 8); ++iter) {
        const int col = iter * (kFusedIhcThreads * 8) + tid * 8;
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(s_row + col));
        const float x0 = __uint_as_float(xv.x << 16);
        const float x1 = __uint_as_float(xv.x & 0xffff0000u);
        const float x2 = __uint_as_float(xv.y << 16);
        const float x3 = __uint_as_float(xv.y & 0xffff0000u);
        const float x4 = __uint_as_float(xv.z << 16);
        const float x5 = __uint_as_float(xv.z & 0xffff0000u);
        const float x6 = __uint_as_float(xv.w << 16);
        const float x7 = __uint_as_float(xv.w & 0xffff0000u);

        ss0 = __fmaf_rn(x0, x0, ss0);
        ss1 = __fmaf_rn(x1, x1, ss1);
        ss0 = __fmaf_rn(x2, x2, ss0);
        ss1 = __fmaf_rn(x3, x3, ss1);
        ss0 = __fmaf_rn(x4, x4, ss0);
        ss1 = __fmaf_rn(x5, x5, ss1);
        ss0 = __fmaf_rn(x6, x6, ss0);
        ss1 = __fmaf_rn(x7, x7, ss1);

        #pragma unroll
        for (int g = 0; g < 2 * kStreams; ++g) {
            const float* fg = fn + size_t(g) * kWidth + col;
            const float4 w0 = __ldg(reinterpret_cast<const float4*>(fg));
            const float4 w1 = __ldg(reinterpret_cast<const float4*>(fg + 4));
            float d = dot[g];
            d = __fmaf_rn(x0, w0.x, d);
            d = __fmaf_rn(x1, w0.y, d);
            d = __fmaf_rn(x2, w0.z, d);
            d = __fmaf_rn(x3, w0.w, d);
            d = __fmaf_rn(x4, w1.x, d);
            d = __fmaf_rn(x5, w1.y, d);
            d = __fmaf_rn(x6, w1.z, d);
            d = __fmaf_rn(x7, w1.w, d);
            dot[g] = d;
        }
    }

    __shared__ float sh_red[2 * kStreams + 1][kFusedIhcWarps + 1];  // 9 x 9 = 324 B (bank-conflict free)
    __shared__ float sh_pre[kStreams];                              // 16 B

    #pragma unroll
    for (int g = 0; g < 2 * kStreams; ++g) {
        const float wsum = warp_sum(dot[g]);
        if (lane == 0) sh_red[g][warp] = wsum;
    }
    {
        const float wsum = warp_sum(ss0 + ss1);
        if (lane == 0) sh_red[2 * kStreams][warp] = wsum;
    }
    __syncthreads();

    if (warp == 0) {
        const float ss_part = (lane < kFusedIhcWarps) ? sh_red[2 * kStreams][lane] : 0.0f;
        const float ss_total = __shfl_sync(0xffffffffu, group8_sum(ss_part), 0);
        const float inv = rsqrtf(__fadd_rn(__fdiv_rn(ss_total, float(kWidth)), kNormEps));

        if (lane < 2 * kStreams) {
            float gsum = 0.0f;
            #pragma unroll
            for (int w = 0; w < kFusedIhcWarps; ++w) {
                gsum = __fadd_rn(gsum, sh_red[lane][w]);
            }
            const float sc = (lane < kStreams) ? scale[0] : scale[1];
            const float logit = __fadd_rn(__fmul_rn(__fmul_rn(gsum, inv), sc), base[lane]);
            const float sig = sigmoidf_fast(logit);
            if (lane < kStreams) {
                sh_pre[lane] = __fadd_rn(sig, kHcEps);
            } else {
                post[size_t(row) * kStreams + (lane - kStreams)] =
                    __fadd_rn(__fmul_rn(2.0f, sig), kHcEps);
            }
        }
    }
    __syncthreads();

    const float p0 = sh_pre[0];
    const float p1 = sh_pre[1];
    const float p2 = sh_pre[2];
    const float p3 = sh_pre[3];

    auto collapse_vec = [&](int col) __attribute__((always_inline)) -> uint4 {
        const uint4 s0 = __ldg(reinterpret_cast<const uint4*>(s_row + 0 * kHidden + col));
        const uint4 s1 = __ldg(reinterpret_cast<const uint4*>(s_row + 1 * kHidden + col));
        const uint4 s2 = __ldg(reinterpret_cast<const uint4*>(s_row + 2 * kHidden + col));
        const uint4 s3 = __ldg(reinterpret_cast<const uint4*>(s_row + 3 * kHidden + col));
        return make_uint4(
            collapse_pair(s0.x, s1.x, s2.x, s3.x, p0, p1, p2, p3),
            collapse_pair(s0.y, s1.y, s2.y, s3.y, p0, p1, p2, p3),
            collapse_pair(s0.z, s1.z, s2.z, s3.z, p0, p1, p2, p3),
            collapse_pair(s0.w, s1.w, s2.w, s3.w, p0, p1, p2, p3));
    };

    const int col0 = tid * 8;
    const uint4 c0 = collapse_vec(col0);
    float c_ss = sum_squares_uint4(c0);

    uint4 c1 = make_uint4(0u, 0u, 0u, 0u);
    const int col1 = 2048 + tid * 8;
    if (tid < 128) {
        c1 = collapse_vec(col1);
        c_ss += sum_squares_uint4(c1);
    }

    const float total_c_ss = block_sum<kFusedIhcWarps>(c_ss);
    const float inv_rms = rsqrtf(__fadd_rn(__fdiv_rn(total_c_ss, float(kHidden)), kNormEps));

    uint16_t* o_row = out + size_t(row) * kHidden;
    {
        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(norm_weight + col0));
        *reinterpret_cast<uint4*>(o_row + col0) = rmsnorm_uint4(c0, w0, inv_rms);
    }
    if (tid < 128) {
        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(norm_weight + col1));
        *reinterpret_cast<uint4*>(o_row + col1) = rmsnorm_uint4(c1, w1, inv_rms);
    }
}

// Fused RMSNorm(width=3072) + 4-stream iHC post-residual update: replaces
// hy4_ihc_rmsnorm_fast(width=3072) + hy4_ihc_post_fast with a single CTA/row launch.
// - 8 warps/CTA (256 threads). Logical grid: (rows, 1, 1).
// - Supports in-place execution (streams_in == streams_out).
// - Preserves exact BF16 rounding boundaries of hy4_ihc_rmsnorm_fast and hy4_ihc_post_fast.
extern "C" __global__ __launch_bounds__(kFusedIhcThreads) void hy4_rmsnorm_ihc_post_fast(
        const uint16_t* __restrict__ block,
        const uint16_t* __restrict__ norm_weight,
        const float* __restrict__ post,
        const uint16_t* streams_in,
        uint16_t* streams_out,
        int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    const int tid = threadIdx.x;
    const uint16_t* b_row = block + size_t(row) * kHidden;

    const int col0 = tid * 8;
    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(b_row + col0));
    float ss = sum_squares_uint4(x0);

    uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
    const int col1 = 2048 + tid * 8;
    if (tid < 128) {
        x1 = __ldg(reinterpret_cast<const uint4*>(b_row + col1));
        ss += sum_squares_uint4(x1);
    }

    const float total_ss = block_sum<kFusedIhcWarps>(ss);
    const float inv_rms = rsqrtf(__fadd_rn(__fdiv_rn(total_ss, float(kHidden)), kNormEps));

    const float4 pv = __ldg(reinterpret_cast<const float4*>(post + size_t(row) * kStreams));
    const uint16_t* s_in_row = streams_in + size_t(row) * kWidth;
    uint16_t* s_out_row = streams_out + size_t(row) * kWidth;

    auto apply_chunk = [&](int col, uint4 xv) __attribute__((always_inline)) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_weight + col));
        const uint4 nv = rmsnorm_uint4(xv, wv, inv_rms);
        const float b0 = __uint_as_float(nv.x << 16);
        const float b1 = __uint_as_float(nv.x & 0xffff0000u);
        const float b2 = __uint_as_float(nv.y << 16);
        const float b3 = __uint_as_float(nv.y & 0xffff0000u);
        const float b4 = __uint_as_float(nv.z << 16);
        const float b5 = __uint_as_float(nv.z & 0xffff0000u);
        const float b6 = __uint_as_float(nv.w << 16);
        const float b7 = __uint_as_float(nv.w & 0xffff0000u);

        const uint4 r0 = *reinterpret_cast<const uint4*>(s_in_row + 0 * kHidden + col);
        const uint4 r1 = *reinterpret_cast<const uint4*>(s_in_row + 1 * kHidden + col);
        const uint4 r2 = *reinterpret_cast<const uint4*>(s_in_row + 2 * kHidden + col);
        const uint4 r3 = *reinterpret_cast<const uint4*>(s_in_row + 3 * kHidden + col);

        const float ps[kStreams] = {pv.x, pv.y, pv.z, pv.w};
        const uint4 rs[kStreams] = {r0, r1, r2, r3};
        #pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float p = ps[s];
            const uint4 rv = rs[s];
            const uint4 ov = make_uint4(
                ihc_post_pair(rv.x, p, b0, b1),
                ihc_post_pair(rv.y, p, b2, b3),
                ihc_post_pair(rv.z, p, b4, b5),
                ihc_post_pair(rv.w, p, b6, b7));
            *reinterpret_cast<uint4*>(s_out_row + s * kHidden + col) = ov;
        }
    };

    apply_chunk(col0, x0);
    if (tid < 128) {
        apply_chunk(col1, x1);
    }
}
