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
constexpr int kFused512Threads = 512;       // 16 warps: 512 * 8 = 4096 elems/iter (3 iters = 12288)
constexpr int kFused512Warps = kFused512Threads / 32;  // 16
constexpr int kSplit16 = 16;                // 12288 / 16 = 768 elems (1 stream quarter) per CTA
constexpr int kSplit16Width = kWidth / kSplit16;       // 768 BF16s
constexpr int kSplit16Vecs = kSplit16Width / 8;        // 96 uint4s (3 warps x 32 lanes)
constexpr int kSplit16F4 = kSplit16Width / 4;          // 192 float4s (3 warps x 64 float4s)
constexpr int kSplit16Stage1Threads = 128;             // 4 warps
constexpr int kSplit16PartialStride = 2 * kStreams + 1;  // 9 floats/split (8 dots + 1 ss)
constexpr float kNormEps = 1e-5f;
constexpr float kHcEps = 1e-6f;

constexpr int kPreScratchStride = (2 * kStreams + 1) * kSplits;   // 72 floats/token
constexpr int kHeadScratchStride = (kStreams + 1) * kSplits;      // 40 floats/token

__device__ __forceinline__ float4 ld_global_cs_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template<int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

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

__device__ __forceinline__ float group16_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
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

__device__ __forceinline__ void accum_ss_uint4(uint4 xv, float& ss0, float& ss1) {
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
}

__device__ __forceinline__ void ihc_post_update_smem_512(
        int row,
        int tid,
        uint4 block_vec,
        const float* __restrict__ post_in,
        uint16_t* __restrict__ streams,
        uint4 (&sh_streams)[kWidth / 8],
        float& ss0,
        float& ss1) {
    constexpr int kHiddenVecs = kHidden / 8;  // 384
    if (tid < kHiddenVecs) {
        const float b0 = __uint_as_float(block_vec.x << 16);
        const float b1 = __uint_as_float(block_vec.x & 0xffff0000u);
        const float b2 = __uint_as_float(block_vec.y << 16);
        const float b3 = __uint_as_float(block_vec.y & 0xffff0000u);
        const float b4 = __uint_as_float(block_vec.z << 16);
        const float b5 = __uint_as_float(block_vec.z & 0xffff0000u);
        const float b6 = __uint_as_float(block_vec.w << 16);
        const float b7 = __uint_as_float(block_vec.w & 0xffff0000u);

        const float4 pv = __ldg(reinterpret_cast<const float4*>(post_in + size_t(row) * kStreams));
        const float ps[kStreams] = {pv.x, pv.y, pv.z, pv.w};
        uint4* s_row_u4 = reinterpret_cast<uint4*>(streams + size_t(row) * kWidth);

        #pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int v = s * kHiddenVecs + tid;
            const uint4 rv = s_row_u4[v];
            const float p = ps[s];
            const uint4 ov = make_uint4(
                ihc_post_pair(rv.x, p, b0, b1),
                ihc_post_pair(rv.y, p, b2, b3),
                ihc_post_pair(rv.z, p, b4, b5),
                ihc_post_pair(rv.w, p, b6, b7));
            s_row_u4[v] = ov;
            sh_streams[v] = ov;
            accum_ss_uint4(ov, ss0, ss1);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void ihc_pre_rmsnorm_from_smem_512(
        int row,
        int tid,
        int warp,
        int lane,
        float ss0,
        float ss1,
        const uint4 (&sh_streams)[kWidth / 8],
        float (&sh_red)[2 * kStreams + 1][kFused512Warps + 1],
        float (&sh_pre)[kStreams],
        const float* __restrict__ next_weight,
        const float* __restrict__ next_base,
        const float* __restrict__ next_scale,
        const uint16_t* __restrict__ next_norm_weight,
        float* __restrict__ next_post,
        uint16_t* __restrict__ next_hidden) {
    // Stage 2: Stream next_weight[0..7, 0..12287] with coalesced .cs LDG.E.EF.128 (6 float4s/thread/gate).
    const uint2* sh_u2 = reinterpret_cast<const uint2*>(sh_streams);
    const float4* w_f4 = reinterpret_cast<const float4*>(next_weight);
    constexpr int kWidthF4 = kWidth / 4;  // 3072

    float dot[2 * kStreams] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int iter = 0; iter < kWidthF4 / kFused512Threads; ++iter) {
        const int f4_idx = iter * kFused512Threads + tid;
        const uint2 x2 = sh_u2[f4_idx];
        const float x0 = __uint_as_float(x2.x << 16);
        const float x1 = __uint_as_float(x2.x & 0xffff0000u);
        const float x2f = __uint_as_float(x2.y << 16);
        const float x3 = __uint_as_float(x2.y & 0xffff0000u);

        const float4* wp = w_f4 + f4_idx;
        float4 w_cur = ld_global_cs_f4(wp);
        #pragma unroll
        for (int g = 0; g < 2 * kStreams; ++g) {
            float4 w_nxt;
            if (g + 1 < 2 * kStreams) {
                w_nxt = ld_global_cs_f4(wp + size_t(g + 1) * kWidthF4);
            }
            float d = dot[g];
            d = __fmaf_rn(x0, w_cur.x, d);
            d = __fmaf_rn(x1, w_cur.y, d);
            d = __fmaf_rn(x2f, w_cur.z, d);
            d = __fmaf_rn(x3, w_cur.w, d);
            dot[g] = d;
            if (g + 1 < 2 * kStreams) {
                w_cur = w_nxt;
            }
        }
    }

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
        const float ss_part = (lane < kFused512Warps) ? sh_red[2 * kStreams][lane] : 0.0f;
        const float ss_total = __shfl_sync(0xffffffffu, group16_sum(ss_part), 0);
        const float inv = rsqrtf(__fadd_rn(__fdiv_rn(ss_total, float(kWidth)), kNormEps));

        if (lane < 2 * kStreams) {
            float gsum = 0.0f;
            #pragma unroll
            for (int w = 0; w < kFused512Warps; ++w) {
                gsum = __fadd_rn(gsum, sh_red[lane][w]);
            }
            const float sc = (lane < kStreams) ? next_scale[0] : next_scale[1];
            const float logit = __fadd_rn(__fmul_rn(__fmul_rn(gsum, inv), sc), next_base[lane]);
            const float sig = sigmoidf_fast(logit);
            if (lane < kStreams) {
                sh_pre[lane] = __fadd_rn(sig, kHcEps);
            } else {
                next_post[size_t(row) * kStreams + (lane - kStreams)] =
                    __fadd_rn(__fmul_rn(2.0f, sig), kHcEps);
            }
        }
    }
    __syncthreads();

    // Stage 3: Collapse 4 streams from sh_streams (6 dims/thread = 3 BF16 pairs/thread) + RMSNorm.
    const float p0 = sh_pre[0];
    const float p1 = sh_pre[1];
    const float p2 = sh_pre[2];
    const float p3 = sh_pre[3];

    const uint32_t* sh_u32 = reinterpret_cast<const uint32_t*>(sh_streams);
    constexpr int kHiddenPairs = kHidden / 2;  // 1536

    uint32_t c_pair[3];
    float c_ss0 = 0.0f;
    float c_ss1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int pidx = k * kFused512Threads + tid;
        const uint32_t s0 = sh_u32[0 * kHiddenPairs + pidx];
        const uint32_t s1 = sh_u32[1 * kHiddenPairs + pidx];
        const uint32_t s2 = sh_u32[2 * kHiddenPairs + pidx];
        const uint32_t s3 = sh_u32[3 * kHiddenPairs + pidx];
        const uint32_t cp = collapse_pair(s0, s1, s2, s3, p0, p1, p2, p3);
        c_pair[k] = cp;
        const float v0 = __uint_as_float(cp << 16);
        const float v1 = __uint_as_float(cp & 0xffff0000u);
        c_ss0 = __fmaf_rn(v0, v0, c_ss0);
        c_ss1 = __fmaf_rn(v1, v1, c_ss1);
    }

    const float c_wsum = warp_sum(c_ss0 + c_ss1);
    if (lane == 0) sh_red[0][warp] = c_wsum;
    __syncthreads();

    const float c_part = (lane < kFused512Warps) ? sh_red[0][lane] : 0.0f;
    const float total_c_ss = __shfl_sync(0xffffffffu, group16_sum(c_part), 0);
    const float inv_rms = rsqrtf(__fadd_rn(__fdiv_rn(total_c_ss, float(kHidden)), kNormEps));

    const uint32_t* nw_u32 = reinterpret_cast<const uint32_t*>(next_norm_weight);
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(next_hidden + size_t(row) * kHidden);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int pidx = k * kFused512Threads + tid;
        const uint32_t wp = __ldg(nw_u32 + pidx);
        out_u32[pidx] = rmsnorm_pair(c_pair[k], wp, inv_rms);
    }
}

__device__ __forceinline__ void ihc_post_pre_split16_stage1_body(
        int row,
        int split,
        int tid,
        int warp,
        int lane,
        uint4 b_vec,
        const float* __restrict__ post_in,
        uint16_t* __restrict__ streams,
        const float* __restrict__ next_weight,
        float (&sh_red)[kSplit16PartialStride][3],
        float* __restrict__ partial_out) {
    constexpr int kWidthF4 = kWidth / 4;  // 3072
    if (warp < 3) {
        const int st = split >> 2;
        const float p = __ldg(post_in + size_t(row) * kStreams + st);

        const float b0 = __uint_as_float(b_vec.x << 16);
        const float b1 = __uint_as_float(b_vec.x & 0xffff0000u);
        const float b2 = __uint_as_float(b_vec.y << 16);
        const float b3 = __uint_as_float(b_vec.y & 0xffff0000u);
        const float b4 = __uint_as_float(b_vec.z << 16);
        const float b5 = __uint_as_float(b_vec.z & 0xffff0000u);
        const float b6 = __uint_as_float(b_vec.w << 16);
        const float b7 = __uint_as_float(b_vec.w & 0xffff0000u);

        uint4* s_u4 = reinterpret_cast<uint4*>(streams + size_t(row) * kWidth)
            + split * kSplit16Vecs + tid;
        const uint4 rv = *s_u4;
        const uint4 ov = make_uint4(
            ihc_post_pair(rv.x, p, b0, b1),
            ihc_post_pair(rv.y, p, b2, b3),
            ihc_post_pair(rv.z, p, b4, b5),
            ihc_post_pair(rv.w, p, b6, b7));
        *s_u4 = ov;

        float ss0 = 0.0f;
        float ss1 = 0.0f;
        accum_ss_uint4(ov, ss0, ss1);
        const float ss_wsum = warp_sum(ss0 + ss1);
        if (lane == 0) sh_red[2 * kStreams][warp] = ss_wsum;

        // Warp-local shuffle: each lane originally holds 8 BF16s at warp-local [8*lane .. 8*lane+7].
        // Redistribute so every lane holds:
        //   (lo0, lo1) = warp-local [4*lane .. 4*lane+3]           (matches w_f4[warp*64 + lane])
        //   (hi0, hi1) = warp-local [128 + 4*lane .. 131 + 4*lane] (matches w_f4[warp*64 + 32 + lane])
        // Guarantees 100% contiguous 128B-coalesced LDG.E.EF.128 on next_weight[0..7] while
        // preserving LDG.E.128 / STG.E.128 on streams with zero extra shared memory.
        const int src_lo = lane >> 1;
        const int src_hi = 16 + src_lo;
        const bool hi_half = (lane & 1) != 0;

        const uint32_t ax = __shfl_sync(0xffffffffu, ov.x, src_lo);
        const uint32_t ay = __shfl_sync(0xffffffffu, ov.y, src_lo);
        const uint32_t az = __shfl_sync(0xffffffffu, ov.z, src_lo);
        const uint32_t aw = __shfl_sync(0xffffffffu, ov.w, src_lo);
        const uint32_t lo0 = hi_half ? az : ax;
        const uint32_t lo1 = hi_half ? aw : ay;

        const uint32_t bx = __shfl_sync(0xffffffffu, ov.x, src_hi);
        const uint32_t by = __shfl_sync(0xffffffffu, ov.y, src_hi);
        const uint32_t bz = __shfl_sync(0xffffffffu, ov.z, src_hi);
        const uint32_t bw = __shfl_sync(0xffffffffu, ov.w, src_hi);
        const uint32_t hi0 = hi_half ? bz : bx;
        const uint32_t hi1 = hi_half ? bw : by;

        const float4* wp = reinterpret_cast<const float4*>(next_weight)
            + split * kSplit16F4 + warp * 64 + lane;

        float4 w_lo = ld_global_cs_f4(wp);
        float4 w_hi = ld_global_cs_f4(wp + 32);
        float4 w_lo_nxt = ld_global_cs_f4(wp + size_t(1) * kWidthF4);
        float4 w_hi_nxt = ld_global_cs_f4(wp + size_t(1) * kWidthF4 + 32);
        #pragma unroll
        for (int g = 0; g < 2 * kStreams; ++g) {
            float d = __fmul_rn(__uint_as_float(lo0 << 16), w_lo.x);
            d = __fmaf_rn(__uint_as_float(lo0 & 0xffff0000u), w_lo.y, d);
            d = __fmaf_rn(__uint_as_float(lo1 << 16), w_lo.z, d);
            d = __fmaf_rn(__uint_as_float(lo1 & 0xffff0000u), w_lo.w, d);
            d = __fmaf_rn(__uint_as_float(hi0 << 16), w_hi.x, d);
            d = __fmaf_rn(__uint_as_float(hi0 & 0xffff0000u), w_hi.y, d);
            d = __fmaf_rn(__uint_as_float(hi1 << 16), w_hi.z, d);
            d = __fmaf_rn(__uint_as_float(hi1 & 0xffff0000u), w_hi.w, d);

            w_lo = w_lo_nxt;
            w_hi = w_hi_nxt;
            if (g + 2 < 2 * kStreams) {
                w_lo_nxt = ld_global_cs_f4(wp + size_t(g + 2) * kWidthF4);
                w_hi_nxt = ld_global_cs_f4(wp + size_t(g + 2) * kWidthF4 + 32);
            }

            const float wsum = warp_sum(d);
            if (lane == 0) sh_red[g][warp] = wsum;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < kSplit16PartialStride) {
        const float total =
            __fadd_rn(__fadd_rn(sh_red[lane][0], sh_red[lane][1]), sh_red[lane][2]);
        partial_out[(size_t(row) * kSplit16 + split) * kSplit16PartialStride + lane] = total;
    }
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
// hy4_ihc_rmsnorm_fast(width=3072) with a single launch.
// - 8 warps/CTA (256 threads). Logical grid: (rows, 1, 1).
// - Active CTAs (blockIdx.x % 8 == 0) cooperatively process up to 8 rows per CTA, cutting
//   384 KiB fn L2 traffic by 8x (786 MB -> 98 MB on 2048-row prefill chunks) via 2-stage
//   cp.async.cg.16B XOR-1 swizzled bank-conflict-free sh_fn[2][8][64] (16 KiB static smem),
//   with 1 warp/row in Phase 1 (0 cross-warp barriers) and 4 warps/row x 2 rows/iter in
//   Phase 2 (0 idle threads, 4 barriers total, 128-bit LDG/STG).
// - Preserves exact ABI and exact BF16 rounding boundaries of hy4_ihc_pre_fast and
//   hy4_ihc_rmsnorm_fast:
//   collapsed_bf16 = bf16(sum_h pre_w[h] * streams[h]),
//   out = bf16(bf16(collapsed_bf16 * inv_rms) * norm_weight).
extern "C" __global__ __launch_bounds__(kFusedIhcThreads, 4) void hy4_ihc_pre_rmsnorm_fast(
        const uint16_t* __restrict__ streams,
        const float* __restrict__ fn,
        const float* __restrict__ base,
        const float* __restrict__ scale,
        const uint16_t* __restrict__ norm_weight,
        float* __restrict__ post,
        uint16_t* __restrict__ out,
        int rows) {
    const int row_base = blockIdx.x;
    if (row_base >= rows || (row_base & 7) != 0) return;

    union PreRmsSmem {
        float4 sh_fn[2][2 * kStreams][64];  // 2 * 8 * 64 * 16 = 16,384 B (XOR-1 swizzled)
        struct {
            float sh_pre[8][kStreams];      // 128 B
            float sh_c_red[2][2][4];        // 64 B (double-buffered 2 half-blocks x 4 warps)
        } s8;
    };
    __shared__ __align__(16) PreRmsSmem smem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int my_row = row_base + warp;
    const bool my_valid = (my_row < rows);

    constexpr int kTileF4 = 64;                        // 256 floats / tile
    constexpr int kNumTiles = (kWidth / 4) / kTileF4;  // 3072 / 64 = 48 tiles

    const float4* fn_gate_p =
        reinterpret_cast<const float4*>(fn + size_t(warp) * kWidth);
    const int sw_load0 = lane ^ ((lane >> 3) & 1);
    const int sw_load1 = (32 + lane) ^ (((32 + lane) >> 3) & 1);

    // Prologue: async-load tile 0 of fn[0..7] into stage 0 (bypasses L1, caches in L2).
    cp_async_cg_16(&smem.sh_fn[0][warp][sw_load0], fn_gate_p + lane);
    cp_async_cg_16(&smem.sh_fn[0][warp][sw_load1], fn_gate_p + 32 + lane);
    cp_async_commit();
    fn_gate_p += kTileF4;

    const uint4* s_u4 = my_valid
        ? (reinterpret_cast<const uint4*>(streams + size_t(my_row) * kWidth) + lane)
        : nullptr;

    float dot[2 * kStreams] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float ss0 = 0.0f;
    float ss1 = 0.0f;

    const int sw_read = (lane >> 2) & 1;
    const int r_idx0 = (2 * lane) ^ sw_read;
    const int r_idx1 = (2 * lane + 1) ^ sw_read;

    #pragma unroll 1
    for (int t = 0; t < kNumTiles; ++t) {
        const int cur = t & 1;
        if (t + 1 < kNumTiles) {
            const int nxt = cur ^ 1;
            cp_async_cg_16(&smem.sh_fn[nxt][warp][sw_load0], fn_gate_p + lane);
            cp_async_cg_16(&smem.sh_fn[nxt][warp][sw_load1], fn_gate_p + 32 + lane);
            cp_async_commit();
            fn_gate_p += kTileF4;
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (my_valid) {
            const uint4 xv = __ldg(s_u4);
            s_u4 += 32;
            {
                const float x0 = __uint_as_float(xv.x << 16);
                const float x1 = __uint_as_float(xv.x & 0xffff0000u);
                const float x2 = __uint_as_float(xv.y << 16);
                const float x3 = __uint_as_float(xv.y & 0xffff0000u);
                ss0 = __fmaf_rn(x0, x0, ss0);
                ss1 = __fmaf_rn(x1, x1, ss1);
                ss0 = __fmaf_rn(x2, x2, ss0);
                ss1 = __fmaf_rn(x3, x3, ss1);
                #pragma unroll
                for (int g = 0; g < 2 * kStreams; ++g) {
                    const float4 w0 = smem.sh_fn[cur][g][r_idx0];
                    float d = dot[g];
                    d = __fmaf_rn(x0, w0.x, d);
                    d = __fmaf_rn(x1, w0.y, d);
                    d = __fmaf_rn(x2, w0.z, d);
                    d = __fmaf_rn(x3, w0.w, d);
                    dot[g] = d;
                }
            }
            {
                const float x4 = __uint_as_float(xv.z << 16);
                const float x5 = __uint_as_float(xv.z & 0xffff0000u);
                const float x6 = __uint_as_float(xv.w << 16);
                const float x7 = __uint_as_float(xv.w & 0xffff0000u);
                ss0 = __fmaf_rn(x4, x4, ss0);
                ss1 = __fmaf_rn(x5, x5, ss1);
                ss0 = __fmaf_rn(x6, x6, ss0);
                ss1 = __fmaf_rn(x7, x7, ss1);
                #pragma unroll
                for (int g = 0; g < 2 * kStreams; ++g) {
                    const float4 w1 = smem.sh_fn[cur][g][r_idx1];
                    float d = dot[g];
                    d = __fmaf_rn(x4, w1.x, d);
                    d = __fmaf_rn(x5, w1.y, d);
                    d = __fmaf_rn(x6, w1.z, d);
                    d = __fmaf_rn(x7, w1.w, d);
                    dot[g] = d;
                }
            }
        }
        // Ensure all warps finish reading cur stage before next iter overwrites it.
        if (t + 2 < kNumTiles) {
            __syncthreads();
        }
    }

    // Wait for all warps to finish reading sh_fn before aliasing to s8.sh_pre.
    __syncthreads();

    if (my_valid) {
        const float ss_total = warp_sum(ss0 + ss1);
        const float inv = rsqrtf(__fadd_rn(__fdiv_rn(ss_total, float(kWidth)), kNormEps));
        float my_gsum = 0.0f;
        #pragma unroll
        for (int g = 0; g < 2 * kStreams; ++g) {
            const float gs = warp_sum(dot[g]);
            if (lane == g) my_gsum = gs;
        }
        if (lane < 2 * kStreams) {
            const float sc = (lane < kStreams) ? __ldg(scale + 0) : __ldg(scale + 1);
            const float logit =
                __fadd_rn(__fmul_rn(__fmul_rn(my_gsum, inv), sc), __ldg(base + lane));
            const float sig = sigmoidf_fast(logit);
            if (lane < kStreams) {
                smem.s8.sh_pre[warp][lane] = __fadd_rn(sig, kHcEps);
            } else {
                post[size_t(my_row) * kStreams + (lane - kStreams)] =
                    __fadd_rn(__fmul_rn(2.0f, sig), kHcEps);
            }
        }
    }
    __syncthreads();

    // Phase 2: 2 half-blocks (4 warps = 128 threads each) x 4 pairs = 8 rows.
    // Every thread owns 3 uint4s (24 BF16s -> 128 * 24 = 3072 = kHidden, 0 idle threads).
    const int half_b = warp >> 2;  // 0 or 1
    const int lw = warp & 3;       // 0..3
    const int ltid = tid & 127;    // 0..127
    const int c0_col = ltid * 8;
    const int c1_col = 1024 + ltid * 8;
    const int c2_col = 2048 + ltid * 8;
    const int p2_row_base = static_cast<int>(blockIdx.x);

    #pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        const int r_local = p * 2 + half_b;
        const int r_row = p2_row_base + r_local;
        const int rbuf = p & 1;

        uint4 c0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 c1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 c2 = make_uint4(0u, 0u, 0u, 0u);
        if (r_row < rows) {
            const float p0 = smem.s8.sh_pre[r_local][0];
            const float p1 = smem.s8.sh_pre[r_local][1];
            const float p2 = smem.s8.sh_pre[r_local][2];
            const float p3 = smem.s8.sh_pre[r_local][3];
            const uint16_t* sr = streams + size_t(r_row) * kWidth;

            auto collapse_vec_r = [&](int col) __attribute__((always_inline)) -> uint4 {
                const uint4 s0 = __ldg(reinterpret_cast<const uint4*>(sr + 0 * kHidden + col));
                const uint4 s1 = __ldg(reinterpret_cast<const uint4*>(sr + 1 * kHidden + col));
                const uint4 s2 = __ldg(reinterpret_cast<const uint4*>(sr + 2 * kHidden + col));
                const uint4 s3 = __ldg(reinterpret_cast<const uint4*>(sr + 3 * kHidden + col));
                return make_uint4(
                    collapse_pair(s0.x, s1.x, s2.x, s3.x, p0, p1, p2, p3),
                    collapse_pair(s0.y, s1.y, s2.y, s3.y, p0, p1, p2, p3),
                    collapse_pair(s0.z, s1.z, s2.z, s3.z, p0, p1, p2, p3),
                    collapse_pair(s0.w, s1.w, s2.w, s3.w, p0, p1, p2, p3));
            };

            c0 = collapse_vec_r(c0_col);
            c1 = collapse_vec_r(c1_col);
            c2 = collapse_vec_r(c2_col);
            const float c_ss =
                (sum_squares_uint4(c0) + sum_squares_uint4(c1)) + sum_squares_uint4(c2);
            const float wsum = warp_sum(c_ss);
            if (lane == 0) {
                smem.s8.sh_c_red[rbuf][half_b][lw] = wsum;
            }
        }
        __syncthreads();

        if (r_row < rows) {
            const float total_c_ss =
                (smem.s8.sh_c_red[rbuf][half_b][0] + smem.s8.sh_c_red[rbuf][half_b][1]) +
                (smem.s8.sh_c_red[rbuf][half_b][2] + smem.s8.sh_c_red[rbuf][half_b][3]);
            const float inv_rms =
                rsqrtf(__fadd_rn(__fdiv_rn(total_c_ss, float(kHidden)), kNormEps));
            uint16_t* o_row = out + size_t(r_row) * kHidden;
            const uint4 nw0 = __ldg(reinterpret_cast<const uint4*>(norm_weight + c0_col));
            *reinterpret_cast<uint4*>(o_row + c0_col) = rmsnorm_uint4(c0, nw0, inv_rms);
            const uint4 nw1 = __ldg(reinterpret_cast<const uint4*>(norm_weight + c1_col));
            *reinterpret_cast<uint4*>(o_row + c1_col) = rmsnorm_uint4(c1, nw1, inv_rms);
            const uint4 nw2 = __ldg(reinterpret_cast<const uint4*>(norm_weight + c2_col));
            *reinterpret_cast<uint4*>(o_row + c2_col) = rmsnorm_uint4(c2, nw2, inv_rms);
        }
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

// Single-launch 512-thread (16-warp) fused iHC pre-collapse + RMSNorm for rows = 1..=32.
// - Cooperatively caches streams[row, 0..12287] (24 KiB BF16) in sh_streams[1536] via coalesced LDG.E.128.
// - Streams weight[0..7, 0..12287] (384 KiB FP32) via 2-stage pipelined .cs LDG.E.EF.128 (6 float4s/thread/gate).
// - Collapses all 4 streams from sh_streams (6 dims/thread = 3 BF16 pairs/thread, 0 bank conflicts),
//   applies exact RMSNorm(3072, eps=1e-5f), and writes BF16 hidden[row, 0..3071] + FP32 post[row, 0..3].
// - Logical grid: (rows, 1, 1), Block: 512 (16 warps), Static shared: 25,204 B (<= 26 KiB).
extern "C" __global__ __launch_bounds__(kFused512Threads, 2) void hy4_ihc_pre_rmsnorm_fused_fast(
        const uint16_t* __restrict__ streams,
        const float* __restrict__ weight,
        const float* __restrict__ base,
        const float* __restrict__ scale,
        const uint16_t* __restrict__ norm_weight,
        float* __restrict__ post,
        uint16_t* __restrict__ hidden,
        int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    __shared__ uint4 sh_streams[kWidth / 8];                            // 1536 * 16 = 24,576 B
    __shared__ float sh_red[2 * kStreams + 1][kFused512Warps + 1];      // 9 * 17 * 4 = 612 B
    __shared__ float sh_pre[kStreams];                                  // 16 B

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Stage 1: Coalesced 128-bit load of streams[row, 0..12287] into shared memory + sum-of-squares.
    const uint4* s_row_u4 = reinterpret_cast<const uint4*>(streams + size_t(row) * kWidth);
    float ss0 = 0.0f;
    float ss1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int v = k * kFused512Threads + tid;
        const uint4 xv = __ldg(s_row_u4 + v);
        sh_streams[v] = xv;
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
    }
    __syncthreads();

    // Stage 2: Stream weight[0..7, 0..12287] with coalesced .cs LDG.E.EF.128 (6 float4s/thread/gate).
    const uint2* sh_u2 = reinterpret_cast<const uint2*>(sh_streams);
    const float4* w_f4 = reinterpret_cast<const float4*>(weight);
    constexpr int kWidthF4 = kWidth / 4;  // 3072

    float dot[2 * kStreams] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int iter = 0; iter < kWidthF4 / kFused512Threads; ++iter) {
        const int f4_idx = iter * kFused512Threads + tid;
        const uint2 x2 = sh_u2[f4_idx];
        const float x0 = __uint_as_float(x2.x << 16);
        const float x1 = __uint_as_float(x2.x & 0xffff0000u);
        const float x2f = __uint_as_float(x2.y << 16);
        const float x3 = __uint_as_float(x2.y & 0xffff0000u);

        const float4* wp = w_f4 + f4_idx;
        float4 w_cur = ld_global_cs_f4(wp);
        #pragma unroll
        for (int g = 0; g < 2 * kStreams; ++g) {
            float4 w_nxt;
            if (g + 1 < 2 * kStreams) {
                w_nxt = ld_global_cs_f4(wp + size_t(g + 1) * kWidthF4);
            }
            float d = dot[g];
            d = __fmaf_rn(x0, w_cur.x, d);
            d = __fmaf_rn(x1, w_cur.y, d);
            d = __fmaf_rn(x2f, w_cur.z, d);
            d = __fmaf_rn(x3, w_cur.w, d);
            dot[g] = d;
            if (g + 1 < 2 * kStreams) {
                w_cur = w_nxt;
            }
        }
    }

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
        const float ss_part = (lane < kFused512Warps) ? sh_red[2 * kStreams][lane] : 0.0f;
        const float ss_total = __shfl_sync(0xffffffffu, group16_sum(ss_part), 0);
        const float inv = rsqrtf(__fadd_rn(__fdiv_rn(ss_total, float(kWidth)), kNormEps));

        if (lane < 2 * kStreams) {
            float gsum = 0.0f;
            #pragma unroll
            for (int w = 0; w < kFused512Warps; ++w) {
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

    // Stage 3: Collapse 4 streams from sh_streams (6 dims/thread = 3 BF16 pairs/thread) + RMSNorm.
    const float p0 = sh_pre[0];
    const float p1 = sh_pre[1];
    const float p2 = sh_pre[2];
    const float p3 = sh_pre[3];

    const uint32_t* sh_u32 = reinterpret_cast<const uint32_t*>(sh_streams);
    constexpr int kHiddenPairs = kHidden / 2;  // 1536

    uint32_t c_pair[3];
    float c_ss0 = 0.0f;
    float c_ss1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int pidx = k * kFused512Threads + tid;
        const uint32_t s0 = sh_u32[0 * kHiddenPairs + pidx];
        const uint32_t s1 = sh_u32[1 * kHiddenPairs + pidx];
        const uint32_t s2 = sh_u32[2 * kHiddenPairs + pidx];
        const uint32_t s3 = sh_u32[3 * kHiddenPairs + pidx];
        const uint32_t cp = collapse_pair(s0, s1, s2, s3, p0, p1, p2, p3);
        c_pair[k] = cp;
        const float v0 = __uint_as_float(cp << 16);
        const float v1 = __uint_as_float(cp & 0xffff0000u);
        c_ss0 = __fmaf_rn(v0, v0, c_ss0);
        c_ss1 = __fmaf_rn(v1, v1, c_ss1);
    }

    const float c_wsum = warp_sum(c_ss0 + c_ss1);
    if (lane == 0) sh_red[0][warp] = c_wsum;
    __syncthreads();

    const float c_part = (lane < kFused512Warps) ? sh_red[0][lane] : 0.0f;
    const float total_c_ss = __shfl_sync(0xffffffffu, group16_sum(c_part), 0);
    const float inv_rms = rsqrtf(__fadd_rn(__fdiv_rn(total_c_ss, float(kHidden)), kNormEps));

    const uint32_t* nw_u32 = reinterpret_cast<const uint32_t*>(norm_weight);
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(hidden + size_t(row) * kHidden);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int pidx = k * kFused512Threads + tid;
        const uint32_t wp = __ldg(nw_u32 + pidx);
        out_u32[pidx] = rmsnorm_pair(c_pair[k], wp, inv_rms);
    }
}

// Single-launch 512-thread (16-warp) fused sublayer transition:
//   (a) norm_block = rmsnorm(block, post_norm_weight),
//       streams[s] += post_in[s] * norm_block (written to global memory AND kept in SMEM),
//   (b) next_post, next_hidden = ihc_pre_rmsnorm(streams, next_weight, next_base, next_scale, next_norm_weight)
//       directly from SMEM-resident updated streams (saves 1 launch + 1 full global streams read).
// - Logical grid: (rows, 1, 1), Block: 512 (16 warps), Static shared: 25,204 B.
// - Preserves exact BF16 rounding boundaries of hy4_rmsnorm_ihc_post_fast + hy4_ihc_pre_rmsnorm_fused_fast.
extern "C" __global__ __launch_bounds__(kFused512Threads, 2) void hy4_rmsnorm_ihc_post_pre_rmsnorm_fused_fast(
        const uint16_t* __restrict__ block,
        const uint16_t* __restrict__ post_norm_weight,
        const float* __restrict__ post_in,
        uint16_t* __restrict__ streams,
        const float* __restrict__ next_weight,
        const float* __restrict__ next_base,
        const float* __restrict__ next_scale,
        const uint16_t* __restrict__ next_norm_weight,
        float* __restrict__ next_post,
        uint16_t* __restrict__ next_hidden,
        int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    __shared__ uint4 sh_streams[kWidth / 8];                       // 1536 * 16 = 24,576 B
    __shared__ float sh_red[2 * kStreams + 1][kFused512Warps + 1]; // 9 * 17 * 4 = 612 B
    __shared__ float sh_pre[kStreams];                             // 16 B

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int kHiddenVecs = kHidden / 8;  // 384

    // Stage 0: Coalesced 128-bit load of block[row, 0..3071] + RMSNorm sum-of-squares.
    uint4 bv = make_uint4(0u, 0u, 0u, 0u);
    float b_ss = 0.0f;
    if (tid < kHiddenVecs) {
        bv = __ldg(reinterpret_cast<const uint4*>(block + size_t(row) * kHidden) + tid);
        b_ss = sum_squares_uint4(bv);
    }
    const float b_wsum = warp_sum(b_ss);
    if (lane == 0) sh_red[0][warp] = b_wsum;
    __syncthreads();

    const float b_part = (lane < kFused512Warps) ? sh_red[0][lane] : 0.0f;
    const float b_total_ss = __shfl_sync(0xffffffffu, group16_sum(b_part), 0);
    const float inv_post_rms = rsqrtf(__fadd_rn(__fdiv_rn(b_total_ss, float(kHidden)), kNormEps));

    uint4 nb = make_uint4(0u, 0u, 0u, 0u);
    if (tid < kHiddenVecs) {
        const uint4 pnw = __ldg(reinterpret_cast<const uint4*>(post_norm_weight) + tid);
        nb = rmsnorm_uint4(bv, pnw, inv_post_rms);
    }

    // Stage 1: streams[s] += post_in[s] * nb -> global streams + sh_streams + ss of updated streams.
    float ss0 = 0.0f;
    float ss1 = 0.0f;
    ihc_post_update_smem_512(row, tid, nb, post_in, streams, sh_streams, ss0, ss1);

    // Stage 2 + 3: iHC pre-collapse + next RMSNorm directly from SMEM-resident updated streams.
    ihc_pre_rmsnorm_from_smem_512(
        row, tid, warp, lane, ss0, ss1,
        sh_streams, sh_red, sh_pre,
        next_weight, next_base, next_scale, next_norm_weight,
        next_post, next_hidden);
}

// Single-launch 512-thread (16-warp) fused non-post-norm sublayer transition:
//   (a) streams[s] += post_in[s] * block (written to global memory AND kept in SMEM),
//   (b) next_post, next_hidden = ihc_pre_rmsnorm(streams, next_weight, next_base, next_scale, next_norm_weight)
//       directly from SMEM-resident updated streams (saves 1 launch + 1 full global streams read).
// - Logical grid: (rows, 1, 1), Block: 512 (16 warps), Static shared: 25,204 B.
// - Preserves exact BF16 rounding boundaries of hy4_ihc_post_fast + hy4_ihc_pre_rmsnorm_fused_fast.
extern "C" __global__ __launch_bounds__(kFused512Threads, 2) void hy4_ihc_post_pre_rmsnorm_fused_fast(
        const uint16_t* __restrict__ block,
        const float* __restrict__ post_in,
        uint16_t* __restrict__ streams,
        const float* __restrict__ next_weight,
        const float* __restrict__ next_base,
        const float* __restrict__ next_scale,
        const uint16_t* __restrict__ next_norm_weight,
        float* __restrict__ next_post,
        uint16_t* __restrict__ next_hidden,
        int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    __shared__ uint4 sh_streams[kWidth / 8];                       // 1536 * 16 = 24,576 B
    __shared__ float sh_red[2 * kStreams + 1][kFused512Warps + 1]; // 9 * 17 * 4 = 612 B
    __shared__ float sh_pre[kStreams];                             // 16 B

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int kHiddenVecs = kHidden / 8;  // 384

    // Stage 1: Load block[row, 0..3071] + streams[s] += post_in[s] * block -> global + SMEM + ss.
    uint4 bv = make_uint4(0u, 0u, 0u, 0u);
    if (tid < kHiddenVecs) {
        bv = __ldg(reinterpret_cast<const uint4*>(block + size_t(row) * kHidden) + tid);
    }
    float ss0 = 0.0f;
    float ss1 = 0.0f;
    ihc_post_update_smem_512(row, tid, bv, post_in, streams, sh_streams, ss0, ss1);

    // Stage 2 + 3: iHC pre-collapse + next RMSNorm directly from SMEM-resident updated streams.
    ihc_pre_rmsnorm_from_smem_512(
        row, tid, warp, lane, ss0, ss1,
        sh_streams, sh_red, sh_pre,
        next_weight, next_base, next_scale, next_norm_weight,
        next_post, next_hidden);
}

// 16-CTA parallel Stage 1 (post-norm variant) for sublayer transition:
//   - Grid: (rows, 16, 1), Block: (128, 1, 1) (4 warps, static smem <= 128 B).
//   - Split s (0..15) owns stream st = s >> 2 and contiguous 768-element quarter c_base = (s & 3) * 768.
//   - Computes inv_post_rms over L2-hot block[row, 0..3071], updates streams[row, st, c_base..c_base+768]
//     in-place (disjoint across splits, 0 races, 0 atomics, CUDA-Graph safe), and streams 24 KiB of
//     next_weight[0..7, s*768..(s+1)*768) at 16-SM aggregate HBM2e bandwidth via LDG.E.EF.128.
//   - Writes 9 FP32 partials (dot[0..7], ss) to partial_out[(row * 16 + s) * 9 + 0..8].
extern "C" __global__ __launch_bounds__(kSplit16Stage1Threads) void hy4_rmsnorm_ihc_post_pre_split_stage1_fast(
        const uint16_t* __restrict__ block,
        const uint16_t* __restrict__ post_norm_weight,
        const float* __restrict__ post_in,
        uint16_t* __restrict__ streams,
        const float* __restrict__ next_weight,
        float* __restrict__ partial_out,
        int rows) {
    const int row = blockIdx.x;
    const int split = blockIdx.y;
    if (row >= rows || split >= kSplit16) return;

    __shared__ float sh_bss[4];
    __shared__ float sh_red[kSplit16PartialStride][3];

    const int tid = threadIdx.x;
    const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
    const int lane = tid & 31;

    // Step 1: Compute inv_post_rms over L2-hot block[row, 0..3071] (128 threads x 3 uint4s = 384 uint4s).
    const uint4* b_row_u4 = reinterpret_cast<const uint4*>(block + size_t(row) * kHidden);
    const uint4 b0 = __ldg(b_row_u4 + tid);
    const uint4 b1 = __ldg(b_row_u4 + 128 + tid);
    const uint4 b2 = __ldg(b_row_u4 + 256 + tid);
    const float b_ss = (sum_squares_uint4(b0) + sum_squares_uint4(b1)) + sum_squares_uint4(b2);
    const float b_wsum = warp_sum(b_ss);
    if (lane == 0) sh_bss[warp] = b_wsum;
    __syncthreads();

    uint4 nb = make_uint4(0u, 0u, 0u, 0u);
    if (warp < 3) {
        const float b_total_ss =
            __fadd_rn(__fadd_rn(sh_bss[0], sh_bss[1]), __fadd_rn(sh_bss[2], sh_bss[3]));
        const float inv_post_rms =
            rsqrtf(__fadd_rn(__fdiv_rn(b_total_ss, float(kHidden)), kNormEps));
        const int slice_u4 = (split & 3) * kSplit16Vecs + tid;
        const uint4 bv = __ldg(b_row_u4 + slice_u4);
        const uint4 pnw = __ldg(reinterpret_cast<const uint4*>(post_norm_weight) + slice_u4);
        nb = rmsnorm_uint4(bv, pnw, inv_post_rms);
    }

    ihc_post_pre_split16_stage1_body(
        row, split, tid, warp, lane, nb,
        post_in, streams, next_weight, sh_red, partial_out);
}

// 16-CTA parallel Stage 1 (non-post-norm variant) for sublayer transition:
//   - Grid: (rows, 16, 1), Block: (128, 1, 1) (4 warps, static smem <= 128 B).
//   - Split s (0..15) updates streams[row, s>>2, (s&3)*768..+768] in-place and computes
//     9 FP32 partials (dot[0..7], ss) into partial_out[(row * 16 + s) * 9 + 0..8].
extern "C" __global__ __launch_bounds__(kSplit16Stage1Threads) void hy4_ihc_post_pre_split_stage1_fast(
        const uint16_t* __restrict__ block,
        const float* __restrict__ post_in,
        uint16_t* __restrict__ streams,
        const float* __restrict__ next_weight,
        float* __restrict__ partial_out,
        int rows) {
    const int row = blockIdx.x;
    const int split = blockIdx.y;
    if (row >= rows || split >= kSplit16) return;

    __shared__ float sh_red[kSplit16PartialStride][3];

    const int tid = threadIdx.x;
    const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
    const int lane = tid & 31;

    uint4 bv = make_uint4(0u, 0u, 0u, 0u);
    if (warp < 3) {
        const uint4* b_row_u4 = reinterpret_cast<const uint4*>(block + size_t(row) * kHidden);
        const int slice_u4 = (split & 3) * kSplit16Vecs + tid;
        bv = __ldg(b_row_u4 + slice_u4);
    }

    ihc_post_pre_split16_stage1_body(
        row, split, tid, warp, lane, bv,
        post_in, streams, next_weight, sh_red, partial_out);
}

// Stage 2 for 16-CTA parallel sublayer transition:
//   - Grid: (rows, 1, 1), Block: (256, 1, 1) (8 warps, static smem <= 128 B).
//   - Reduces partial_out[row, 0..15, 0..8] -> pre[0..3] and next_post[row, 0..3],
//     collapses L2-hot streams[row, 0..3, 0..3071] via LDG.E.128, applies RMSNorm(3072, eps=1e-5f)
//     with next_norm_weight, and writes next_hidden[row, 0..3071] via STG.E.128.
//   - Zero reads of the 384 KiB next_weight matrix.
extern "C" __global__ __launch_bounds__(kFusedIhcThreads) void hy4_ihc_pre_rmsnorm_split_stage2_fast(
        const uint16_t* __restrict__ streams,
        const float* __restrict__ partial_out,
        const float* __restrict__ next_base,
        const float* __restrict__ next_scale,
        const uint16_t* __restrict__ next_norm_weight,
        float* __restrict__ next_post,
        uint16_t* __restrict__ next_hidden,
        int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    __shared__ float sh_vals[kSplit16PartialStride];  // 36 B (8 dot sums + 1 ss sum)
    __shared__ float sh_c_red[kFusedIhcWarps];        // 32 B (8 warps for collapsed RMSNorm)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Step 1: Reduce 16 splits of partial_out[row, 0..15, 0..8] across 8 warps.
    const float* p_row = partial_out + size_t(row) * kSplit16 * kSplit16PartialStride;
    const int s_idx = lane & 15;
    float v = 0.0f;
    if (lane < kSplit16) {
        v = __ldg(p_row + s_idx * kSplit16PartialStride + warp);
    } else if (warp == 0) {
        v = __ldg(p_row + s_idx * kSplit16PartialStride + 2 * kStreams);
    }
    const float sum16 = group16_sum(v);
    if (lane == 0) sh_vals[warp] = sum16;
    if (warp == 0 && lane == kSplit16) sh_vals[2 * kStreams] = sum16;
    __syncthreads();

    // Compute pre[0..3] per warp (avoids extra barrier) and write next_post[row, 0..3] from warp 0.
    const float ss_total = sh_vals[2 * kStreams];
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(ss_total, float(kWidth)), kNormEps));
    float pre_val = 0.0f;
    if (lane < kStreams) {
        const float gsum = sh_vals[lane];
        const float sc = __ldg(next_scale + 0);
        const float logit =
            __fadd_rn(__fmul_rn(__fmul_rn(gsum, inv), sc), __ldg(next_base + lane));
        pre_val = __fadd_rn(sigmoidf_fast(logit), kHcEps);
    } else if (warp == 0 && lane < 2 * kStreams) {
        const float gsum = sh_vals[lane];
        const float sc = __ldg(next_scale + 1);
        const float logit =
            __fadd_rn(__fmul_rn(__fmul_rn(gsum, inv), sc), __ldg(next_base + lane));
        next_post[size_t(row) * kStreams + (lane - kStreams)] =
            __fadd_rn(__fmul_rn(2.0f, sigmoidf_fast(logit)), kHcEps);
    }
    const float p0 = __shfl_sync(0xffffffffu, pre_val, 0);
    const float p1 = __shfl_sync(0xffffffffu, pre_val, 1);
    const float p2 = __shfl_sync(0xffffffffu, pre_val, 2);
    const float p3 = __shfl_sync(0xffffffffu, pre_val, 3);

    // Step 2: Collapse 4 L2-hot streams[row, 0..3, 0..3071] + RMSNorm(3072) -> next_hidden.
    const uint16_t* s_row = streams + size_t(row) * kWidth;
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

    const float c_wsum = warp_sum(c_ss);
    if (lane == 0) sh_c_red[warp] = c_wsum;
    __syncthreads();

    const float c_part = (lane < kFusedIhcWarps) ? sh_c_red[lane] : 0.0f;
    const float total_c_ss = __shfl_sync(0xffffffffu, group8_sum(c_part), 0);
    const float inv_rms = rsqrtf(__fadd_rn(__fdiv_rn(total_c_ss, float(kHidden)), kNormEps));

    uint16_t* out_row = next_hidden + size_t(row) * kHidden;
    const uint4 nw0 = __ldg(reinterpret_cast<const uint4*>(next_norm_weight + col0));
    *reinterpret_cast<uint4*>(out_row + col0) = rmsnorm_uint4(c0, nw0, inv_rms);
    if (tid < 128) {
        const uint4 nw1 = __ldg(reinterpret_cast<const uint4*>(next_norm_weight + col1));
        *reinterpret_cast<uint4*>(out_row + col1) = rmsnorm_uint4(c1, nw1, inv_rms);
    }
}
