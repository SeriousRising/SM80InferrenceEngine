// SPDX-License-Identifier: Apache-2.0
#include "gemv_common.cuh"

namespace {

using hy4_gemv::kThreads;
using hy4_gemv::kWarps;

constexpr int kSmemVecs = 512;      // 512 * uint4 = 8 KiB = 4096 BF16s
constexpr int kTileVecsM8 = 64;     // 8 * 64 * uint4 = 8 KiB = 8 rows x 512 BF16s
constexpr int kHidden = 3072;
constexpr int kLatent = 1536;
constexpr int kExperts = 512;
constexpr int kMoeInputTotal = 3 * kLatent + kExperts;         // 5120
constexpr int kMoeInputSwigluTotal = 2 * kLatent + kExperts;   // 3584

constexpr int kRouterV2Threads = 256;
constexpr int kRouterV2Warps = kRouterV2Threads / 32;          // 8
constexpr int kRouterTopK = 16;
constexpr float kRouterRouteScale = 3.998f;

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float f) {
    const uint32_t bits = __float_as_uint(f);
    const uint32_t mask = uint32_t(-int32_t(bits >> 31)) | 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ uint64_t pack_router_key(float key, int expert_id) {
    return (uint64_t(f32_to_ordered_u32(key)) << 32) | uint64_t(kExperts - expert_id);
}

__device__ __forceinline__ uint64_t shfl_xor_u64(
        uint32_t mask, uint64_t v, int lane_mask) {
    const uint32_t lo = __shfl_xor_sync(mask, uint32_t(v), lane_mask);
    const uint32_t hi = __shfl_xor_sync(mask, uint32_t(v >> 32), lane_mask);
    return (uint64_t(hi) << 32) | uint64_t(lo);
}

// Bitonic compare-exchange across warp lanes with XOR mask `stride`.
// `dir_asc`: false -> descending (lower lane gets max); true -> ascending (lower lane gets min).
__device__ __forceinline__ uint64_t bitonic_cas_u64(uint64_t v, int stride, bool dir_asc) {
    const uint64_t other = shfl_xor_u64(0xffffffffu, v, stride);
    const bool is_hi = (threadIdx.x & stride) != 0;
    const bool take_max = (is_hi == dir_asc);
    const bool pick_v = (v > other) == take_max;
    return pick_v ? v : other;
}

// Clean a 16-element bitonic sequence in each half-warp (lanes 0..15 and 16..31 independently).
__device__ __forceinline__ uint64_t bitonic_clean16_u64(uint64_t v, bool dir_asc) {
    v = bitonic_cas_u64(v, 8, dir_asc);
    v = bitonic_cas_u64(v, 4, dir_asc);
    v = bitonic_cas_u64(v, 2, dir_asc);
    v = bitonic_cas_u64(v, 1, dir_asc);
    return v;
}

// Interleaved dual 16-element bitonic clean (hides shuffle latency via 2x ILP).
__device__ __forceinline__ void bitonic_clean16_pair_u64(uint64_t& a, uint64_t& b, bool dir_asc) {
    a = bitonic_cas_u64(a, 8, dir_asc);
    b = bitonic_cas_u64(b, 8, dir_asc);
    a = bitonic_cas_u64(a, 4, dir_asc);
    b = bitonic_cas_u64(b, 4, dir_asc);
    a = bitonic_cas_u64(a, 2, dir_asc);
    b = bitonic_cas_u64(b, 2, dir_asc);
    a = bitonic_cas_u64(a, 1, dir_asc);
    b = bitonic_cas_u64(b, 1, dir_asc);
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// Exact uncapped eager-BF16 SwiGLU matching moe.cu:98 & hy4_epilogue_fast.cu:17 (capped=0).
__device__ __forceinline__ uint16_t swiglu_uncapped_bf16_bits(float g_sum, float u_sum) {
    const __nv_bfloat16 g_bf = __float2bfloat16_rn(g_sum);
    const __nv_bfloat16 u_bf = __float2bfloat16_rn(u_sum);
    const float g = __bfloat162float(g_bf);
    const __nv_bfloat16 silu_bf = __float2bfloat16_rn(g / (1.0f + expf(-g)));
    return __bfloat16_as_ushort(__hmul(silu_bf, u_bf));
}

// Zero-smem, zero-barrier small-batch BF16 GEMM dot core (M tile up to 8; any K % 8 == 0).
// Streams each weight uint4 ONCE from HBM via .cs (LDG.E.EF.128) while reading L1-cached
// activations via __ldg (LDG.E.128). Template Prefetch=true adds 2-stage weight prefetching.
template <bool Prefetch = true>
__device__ __forceinline__ void bf16_gemm_m8_cs_dot(
        const uint16_t* __restrict__ x_base,
        const uint4* __restrict__ wv_row,
        int m_tile,
        int k,
        float (&acc)[8]) {
    const int lane = threadIdx.x & 31;
    const int k_vecs = k >> 3;
    const size_t x_row_u4 = size_t(k_vecs);

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc[r] = 0.0f;
    }
    if (lane >= k_vecs) return;

    const uint4* wp = wv_row + lane;
    const uint4* xp = reinterpret_cast<const uint4*>(x_base) + lane;

    auto dot_chunk = [&](uint4 wv, const uint4* x_cur) __attribute__((always_inline)) {
        const uint4* xr = x_cur;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_tile) {
                const uint4 xv = __ldg(xr);
                float s0 = acc[r];
                float s1 = 0.0f;
                hy4_gemv::dot8_bf16_fp32(xv, wv, s0, s1);
                acc[r] = __fadd_rn(s0, s1);
                xr += x_row_u4;
            }
        }
    };

    if constexpr (Prefetch) {
        uint4 w_cur = ld_global_cs_u4(wp);
        int rem = k_vecs - lane;
        #pragma unroll 1
        for (; rem > 32; rem -= 32) {
            wp += 32;
            const uint4 w_next = ld_global_cs_u4(wp);
            dot_chunk(w_cur, xp);
            xp += 32;
            w_cur = w_next;
        }
        dot_chunk(w_cur, xp);
    } else {
        int rem = k_vecs - lane;
        #pragma unroll 1
        for (; rem > 0; rem -= 32) {
            const uint4 w_cur = ld_global_cs_u4(wp);
            dot_chunk(w_cur, xp);
            wp += 32;
            xp += 32;
        }
    }
}

// Single-row BF16 GEMV core (M=1; any K % 8 == 0; N arbitrary).
// Caches x in 8 KiB static shared memory (single barrier when K <= 4096,
// tiled in 4096-element chunks when K > 4096 such as K=16384 o_proj) and
// streams 16-byte uint4 weight rows with 2x latency-hiding unroll.
__device__ __forceinline__ float bf16_gemv_m1_dot(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w,
        int n,
        int k,
        int row,
        uint4* sx) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int k_vecs = k >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    const uint4* wv_row = (row < n) ? reinterpret_cast<const uint4*>(w + size_t(row) * k) : nullptr;

    float s0 = 0.0f;
    float s1 = 0.0f;

    if (k_vecs <= kSmemVecs) {
        for (int i = tid; i < k_vecs; i += kThreads) {
            sx[i] = __ldg(xv + i);
        }
        __syncthreads();
        if (row < n) {
            int idx = lane;
            for (; idx + 32 < k_vecs; idx += 64) {
                const uint4 w0 = __ldg(wv_row + idx);
                const uint4 w1 = __ldg(wv_row + idx + 32);
                const uint4 x0 = sx[idx];
                const uint4 x1 = sx[idx + 32];
                hy4_gemv::dot8_bf16_fp32(x0, w0, s0, s1);
                hy4_gemv::dot8_bf16_fp32(x1, w1, s0, s1);
            }
            if (idx < k_vecs) {
                hy4_gemv::dot8_bf16_fp32(sx[idx], __ldg(wv_row + idx), s0, s1);
            }
        }
    } else {
        for (int base = 0; base < k_vecs; base += kSmemVecs) {
            const int tile_vecs = min(kSmemVecs, k_vecs - base);
            for (int i = tid; i < tile_vecs; i += kThreads) {
                sx[i] = __ldg(xv + base + i);
            }
            __syncthreads();
            if (row < n) {
                const uint4* wt = wv_row + base;
                int idx = lane;
                for (; idx + 32 < tile_vecs; idx += 64) {
                    const uint4 w0 = __ldg(wt + idx);
                    const uint4 w1 = __ldg(wt + idx + 32);
                    const uint4 x0 = sx[idx];
                    const uint4 x1 = sx[idx + 32];
                    hy4_gemv::dot8_bf16_fp32(x0, w0, s0, s1);
                    hy4_gemv::dot8_bf16_fp32(x1, w1, s0, s1);
                }
                if (idx < tile_vecs) {
                    hy4_gemv::dot8_bf16_fp32(sx[idx], __ldg(wt + idx), s0, s1);
                }
            }
            __syncthreads();
        }
    }

    return (row < n) ? hy4_gemv::warp_reduce_sum(s0 + s1) : 0.0f;
}

// Small-batch BF16 GEMM core (M tile up to 8; any K % 8 == 0).
// Streams each weight uint4 ONCE from HBM across all m_tile tokens while reading
// activations from 8 KiB static shared memory (zero bank conflicts).
__device__ __forceinline__ void bf16_gemm_m8_dot(
        const uint16_t* __restrict__ x_base,
        const uint4* __restrict__ wv_row,
        int m_tile,
        int k,
        bool active_warp,
        uint4 (&sx)[8][kTileVecsM8],
        float (&acc)[8]) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int sub_r = tid >> 6;   // 0 or 1
    const int sub_c = tid & 63;   // 0..63
    const int k_vecs = k >> 3;

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc[r] = 0.0f;
    }

    if (m_tile == 1 && k_vecs <= kSmemVecs) {
        uint4* sx_flat = &sx[0][0];
        const uint4* xv = reinterpret_cast<const uint4*>(x_base);
        for (int i = tid; i < k_vecs; i += kThreads) {
            sx_flat[i] = __ldg(xv + i);
        }
        __syncthreads();
        if (active_warp) {
            float s0 = 0.0f;
            float s1 = 0.0f;
            int idx = lane;
            for (; idx + 32 < k_vecs; idx += 64) {
                const uint4 w0 = __ldg(wv_row + idx);
                const uint4 w1 = __ldg(wv_row + idx + 32);
                const uint4 x0 = sx_flat[idx];
                const uint4 x1 = sx_flat[idx + 32];
                hy4_gemv::dot8_bf16_fp32(x0, w0, s0, s1);
                hy4_gemv::dot8_bf16_fp32(x1, w1, s0, s1);
            }
            if (idx < k_vecs) {
                hy4_gemv::dot8_bf16_fp32(sx_flat[idx], __ldg(wv_row + idx), s0, s1);
            }
            acc[0] = s0 + s1;
        }
        return;
    }

    for (int base = 0; base < k_vecs; base += kTileVecsM8) {
        const int tile_vecs = min(kTileVecsM8, k_vecs - base);
        for (int r0 = 0; r0 < m_tile; r0 += 2) {
            const int r = r0 + sub_r;
            if (r < m_tile && sub_c < tile_vecs) {
                const uint4* xr = reinterpret_cast<const uint4*>(x_base + size_t(r) * k) + base;
                sx[r][sub_c] = __ldg(xr + sub_c);
            }
        }
        __syncthreads();

        if (active_warp) {
            const uint4* wt = wv_row + base;
            if (lane < tile_vecs) {
                const uint4 wv = __ldg(wt + lane);
                float w0, w1, w2, w3, w4, w5, w6, w7;
                hy4_gemv::unpack8_bf16_fp32(wv, w0, w1, w2, w3, w4, w5, w6, w7);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < m_tile) {
                        acc[r] += hy4_gemv::dot8_predecoded_bf16(
                                w0, w1, w2, w3, w4, w5, w6, w7, sx[r][lane]);
                    }
                }
            }
            const int lane_hi = lane + 32;
            if (lane_hi < tile_vecs) {
                const uint4 wv = __ldg(wt + lane_hi);
                float w0, w1, w2, w3, w4, w5, w6, w7;
                hy4_gemv::unpack8_bf16_fp32(wv, w0, w1, w2, w3, w4, w5, w6, w7);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < m_tile) {
                        acc[r] += hy4_gemv::dot8_predecoded_bf16(
                                w0, w1, w2, w3, w4, w5, w6, w7, sx[r][lane_hi]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
        float (&d)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 32-BF16 (4 consecutive uint4s across t=0..3) MMA step using permuted-K alignment:
//   xv0 = X[m_base + group,     k_sub + 8*t .. +7]
//   xv1 = X[m_base + group + 8, k_sub + 8*t .. +7]
//   wv  = W[warp_n + group,     k_sub + 8*t .. +7]
// Two HMMA.16816 cover K_even = {0..3, 8..11, 16..19, 24..27} and
// K_odd = {4..7, 12..15, 20..23, 28..31} with zero shuffles and 100% coalesced LDG.E.128.
__device__ __forceinline__ void mma_step_k32(
        float (&acc)[4],
        uint4 xv0,
        uint4 xv1,
        uint4 wv) {
    mma_m16n8k16_bf16(acc, xv0.x, xv1.x, xv0.y, xv1.y, wv.x, wv.y);
    mma_m16n8k16_bf16(acc, xv0.z, xv1.z, xv0.w, xv1.w, wv.z, wv.w);
}

// High-bandwidth SM80 BF16 Tensor Core GEMM core: 16 batch rows x 8 output cols per warp,
// 128-BF16 K-tile (K % 128 == 0), double-buffered XOR-swizzled 8 KiB smem (0 bank conflicts).
// Issues 4 independent LDG.E.128 weight loads (2,048 B/warp in flight) per 128-K tile.
__device__ __forceinline__ void bf16_tc_m16n8_k128_dot(
        const uint16_t* __restrict__ x_base,
        const uint16_t* __restrict__ w_row_ptr,
        int m_tile,
        int k,
        uint4 (&sx)[2][16][16],
        float (&acc)[4]) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int t = lane & 3;       // 0..3

    const int x_row0 = tid >> 4;  // 0..7
    const int x_row1 = x_row0 + 8;
    const int x_vec = tid & 15;   // 0..15 (16 uint4s = 128 BF16s)
    const int x_svec = x_vec ^ ((x_row0 & 1) << 2);
    const size_t x_row8_u4 = size_t(8) * size_t(k >> 3);

    const uint4* x0_ptr = (x_row0 < m_tile)
        ? (reinterpret_cast<const uint4*>(x_base + size_t(x_row0) * k) + x_vec)
        : nullptr;
    const bool valid_x1 = (x_row1 < m_tile);

    const uint4* w_ptr = reinterpret_cast<const uint4*>(w_row_ptr) + t;

    const int swz = (group & 1) << 2;
    const int v0 = t ^ swz;
    const int v1 = v0 ^ 4;

    acc[0] = 0.0f;
    acc[1] = 0.0f;
    acc[2] = 0.0f;
    acc[3] = 0.0f;

    const int k_tiles = k >> 7;
    if (k_tiles <= 0) return;

    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    sx[0][x_row0][x_svec] = x0_ptr ? __ldg(x0_ptr) : zero;
    if (m_tile > 8) {
        sx[0][x_row1][x_svec] = valid_x1 ? __ldg(x0_ptr + x_row8_u4) : zero;
    }
    if (x0_ptr) x0_ptr += 16;
    __syncthreads();

    #pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int buf = kt & 1;
        const bool has_next = (kt + 1 < k_tiles);

        // Stage 1: prefetch x0_next + first half of W (3 LDG.E.128 in flight).
        uint4 x0_next = zero;
        if (has_next && x0_ptr) {
            x0_next = __ldg(x0_ptr);
        }
        const uint4 w0 = __ldg(w_ptr);
        const uint4 w1 = __ldg(w_ptr + 4);

        const uint4 xv0_0 = sx[buf][group][v0];
        const uint4 xv1_0 = (m_tile > 8) ? sx[buf][group + 8][v0] : zero;
        mma_step_k32(acc, xv0_0, xv1_0, w0);

        // Stage 2: issue second half of W while consuming w1 (w0 registers already freed).
        const uint4 w2 = __ldg(w_ptr + 8);
        const uint4 w3 = __ldg(w_ptr + 12);
        w_ptr += 16;

        const uint4 xv0_1 = sx[buf][group][v1];
        const uint4 xv1_1 = (m_tile > 8) ? sx[buf][group + 8][v1] : zero;
        mma_step_k32(acc, xv0_1, xv1_1, w1);

        // Commit x0_next to idle sx[buf^1] and prefetch x1_next (when m_tile > 8).
        if (has_next) {
            sx[buf ^ 1][x_row0][x_svec] = x0_next;
        }
        uint4 x1_next = zero;
        if (has_next && valid_x1) {
            x1_next = __ldg(x0_ptr + x_row8_u4);
        }
        if (has_next && x0_ptr) {
            x0_ptr += 16;
        }

        const uint4 xv0_2 = sx[buf][group][v0 + 8];
        const uint4 xv1_2 = (m_tile > 8) ? sx[buf][group + 8][v0 + 8] : zero;
        mma_step_k32(acc, xv0_2, xv1_2, w2);

        const uint4 xv0_3 = sx[buf][group][v1 + 8];
        const uint4 xv1_3 = (m_tile > 8) ? sx[buf][group + 8][v1 + 8] : zero;
        mma_step_k32(acc, xv0_3, xv1_3, w3);

        if (has_next) {
            if (m_tile > 8) {
                sx[buf ^ 1][x_row1][x_svec] = x1_next;
            }
            __syncthreads();
        }
    }
}

// Zero-smem, zero-barrier SM80 Tensor Core GEMM dot core (16 batch rows x 8 output cols/warp):
// Streams weights with 2-stage .cs LDG.E.EF.128 prefetch while reading L1-cached activations
// directly via __ldg (100% coalesced 64B sectors per 4-lane group).
template <bool Mgt8>
__device__ __forceinline__ void bf16_tc_m16n8_cs_dot(
        const uint4* __restrict__ x0_ptr,
        size_t x_row8_u4,
        bool valid_x0,
        bool valid_x1,
        const uint4* __restrict__ w_ptr,
        int k_steps,
        float (&acc)[4]) {
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    acc[0] = 0.0f;
    acc[1] = 0.0f;
    acc[2] = 0.0f;
    acc[3] = 0.0f;

    uint4 w_cur = ld_global_cs_u4(w_ptr);
    #pragma unroll 1
    for (int step = 0; step < k_steps - 1; ++step) {
        w_ptr += 4;
        const uint4 w_next = ld_global_cs_u4(w_ptr);
        const uint4 xv0 = valid_x0 ? __ldg(x0_ptr) : zero;
        const uint4 xv1 = (Mgt8 && valid_x1) ? __ldg(x0_ptr + x_row8_u4) : zero;
        x0_ptr += 4;
        mma_step_k32(acc, xv0, xv1, w_cur);
        w_cur = w_next;
    }
    {
        const uint4 xv0 = valid_x0 ? __ldg(x0_ptr) : zero;
        const uint4 xv1 = (Mgt8 && valid_x1) ? __ldg(x0_ptr + x_row8_u4) : zero;
        mma_step_k32(acc, xv0, xv1, w_cur);
    }
}

// Zero-smem, zero-barrier alternating dual-matrix TC dot sharing a single activation tensor X
// (used by fused shared-expert Gate + Up SwiGLU in hy4_moe_input_tc_swiglu_v2_fast).
template <bool Mgt8>
__device__ __forceinline__ void bf16_tc_m16n8_cs_dual_shared_x_dot(
        const uint4* __restrict__ x0_ptr,
        size_t x_row8_u4,
        bool valid_x0,
        bool valid_x1,
        const uint4* __restrict__ wg_ptr,
        const uint4* __restrict__ wu_ptr,
        int k_steps,
        float (&acc_g)[4],
        float (&acc_u)[4]) {
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    acc_g[0] = 0.0f; acc_g[1] = 0.0f; acc_g[2] = 0.0f; acc_g[3] = 0.0f;
    acc_u[0] = 0.0f; acc_u[1] = 0.0f; acc_u[2] = 0.0f; acc_u[3] = 0.0f;

    uint4 wg_cur = ld_global_cs_u4(wg_ptr);
    #pragma unroll 1
    for (int step = 0; step < k_steps - 1; ++step) {
        const uint4 wu_cur = ld_global_cs_u4(wu_ptr);
        wu_ptr += 4;
        const uint4 xv0 = valid_x0 ? __ldg(x0_ptr) : zero;
        const uint4 xv1 = (Mgt8 && valid_x1) ? __ldg(x0_ptr + x_row8_u4) : zero;
        x0_ptr += 4;
        mma_step_k32(acc_g, xv0, xv1, wg_cur);

        wg_ptr += 4;
        wg_cur = ld_global_cs_u4(wg_ptr);
        mma_step_k32(acc_u, xv0, xv1, wu_cur);
    }
    {
        const uint4 wu_cur = ld_global_cs_u4(wu_ptr);
        const uint4 xv0 = valid_x0 ? __ldg(x0_ptr) : zero;
        const uint4 xv1 = (Mgt8 && valid_x1) ? __ldg(x0_ptr + x_row8_u4) : zero;
        mma_step_k32(acc_g, xv0, xv1, wg_cur);
        mma_step_k32(acc_u, xv0, xv1, wu_cur);
    }
}

// Zero-smem, zero-barrier alternating dual-matrix TC dot with separate activation tensors
// (routed @ w_post^T interleaved with shared @ w_sdown^T).
template <bool Mgt8>
__device__ __forceinline__ void bf16_tc_m16n8_cs_dual_xy_dot(
        const uint4* __restrict__ r0_ptr,
        const uint4* __restrict__ s0_ptr,
        size_t x_row8_u4,
        bool valid_x0,
        bool valid_x1,
        const uint4* __restrict__ wp_ptr,
        const uint4* __restrict__ ws_ptr,
        int k_steps,
        float (&acc_r)[4],
        float (&acc_s)[4]) {
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    acc_r[0] = 0.0f; acc_r[1] = 0.0f; acc_r[2] = 0.0f; acc_r[3] = 0.0f;
    acc_s[0] = 0.0f; acc_s[1] = 0.0f; acc_s[2] = 0.0f; acc_s[3] = 0.0f;

    uint4 wp_cur = ld_global_cs_u4(wp_ptr);
    #pragma unroll 1
    for (int step = 0; step < k_steps - 1; ++step) {
        const uint4 ws_cur = ld_global_cs_u4(ws_ptr);
        ws_ptr += 4;
        const uint4 xr0 = valid_x0 ? __ldg(r0_ptr) : zero;
        const uint4 xr1 = (Mgt8 && valid_x1) ? __ldg(r0_ptr + x_row8_u4) : zero;
        r0_ptr += 4;
        mma_step_k32(acc_r, xr0, xr1, wp_cur);

        wp_ptr += 4;
        wp_cur = ld_global_cs_u4(wp_ptr);
        const uint4 xs0 = valid_x0 ? __ldg(s0_ptr) : zero;
        const uint4 xs1 = (Mgt8 && valid_x1) ? __ldg(s0_ptr + x_row8_u4) : zero;
        s0_ptr += 4;
        mma_step_k32(acc_s, xs0, xs1, ws_cur);
    }
    {
        const uint4 ws_cur = ld_global_cs_u4(ws_ptr);
        const uint4 xr0 = valid_x0 ? __ldg(r0_ptr) : zero;
        const uint4 xr1 = (Mgt8 && valid_x1) ? __ldg(r0_ptr + x_row8_u4) : zero;
        mma_step_k32(acc_r, xr0, xr1, wp_cur);
        const uint4 xs0 = valid_x0 ? __ldg(s0_ptr) : zero;
        const uint4 xs1 = (Mgt8 && valid_x1) ? __ldg(s0_ptr + x_row8_u4) : zero;
        mma_step_k32(acc_s, xs0, xs1, ws_cur);
    }
}

__device__ __forceinline__ uint32_t add_pack_bf16_pair(
        float r0, float r1, float s0, float s1) {
    const __nv_bfloat16 a0 = __float2bfloat16_rn(r0);
    const __nv_bfloat16 a1 = __float2bfloat16_rn(r1);
    const __nv_bfloat16 b0 = __float2bfloat16_rn(s0);
    const __nv_bfloat16 b1 = __float2bfloat16_rn(s1);
    const uint16_t c0 = __bfloat16_as_ushort(__hadd(a0, b0));
    const uint16_t c1 = __bfloat16_as_ushort(__hadd(a1, b1));
    return uint32_t(c0) | (uint32_t(c1) << 16);
}

__device__ __forceinline__ float4 sum4_float4(float4 a, float4 b, float4 c, float4 d) {
    return make_float4(
            (a.x + b.x) + (c.x + d.x),
            (a.y + b.y) + (c.y + d.y),
            (a.z + b.z) + (c.z + d.z),
            (a.w + b.w) + (c.w + d.w));
}

}  // namespace

// 1. M=1 BF16 -> BF16 GEMV (K % 8 == 0; 4 outputs/CTA, 128 threads/CTA).
// Grid: (ceil(N / 4), 1, 1)
extern "C" __global__ __launch_bounds__(kThreads, 12) void hy4_bf16_gemv_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w,
        uint16_t* __restrict__ y,
        int n,
        int k) {
    __shared__ uint4 sx[kSmemVecs];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarps + warp;

    const float sum = bf16_gemv_m1_dot(x, w, n, k, row, sx);
    if (row < n && lane == 0) {
        y[row] = __bfloat16_as_ushort(__float2bfloat16_rn(sum));
    }
}

// 1b. High-occupancy M=1 BF16 -> BF16 GEMV (K % 8 == 0; 1 output/CTA, 4 warps/row, 16 B smem).
//     Streams W with 2-stage software-pipelined .cs LDG.E.EF.128 while keeping X hot in L1.
//     Fills all 74 SMs even for small N (128, 576, 1024, 3072).
// Grid: (N, 1, 1), Block: 128
extern "C" __global__ __launch_bounds__(kThreads, 16) void hy4_bf16_gemv_v2_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w,
        uint16_t* __restrict__ y,
        int n,
        int k) {
    __shared__ float warp_sums[kWarps];  // 16 B
    const int row = blockIdx.x;
    if (row >= n) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_vecs = k >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    const uint4* wv = reinterpret_cast<const uint4*>(w + size_t(row) * k);

    float s0 = 0.0f;
    float s1 = 0.0f;

    if (tid < k_vecs) {
        uint4 w_cur = ld_global_cs_u4(wv + tid);
        uint4 x_cur = __ldg(xv + tid);
        int next_idx = tid + kThreads;

        #pragma unroll 1
        while (next_idx < k_vecs) {
            const uint4 w_nxt = ld_global_cs_u4(wv + next_idx);
            const uint4 x_nxt = __ldg(xv + next_idx);
            hy4_gemv::dot8_bf16_fp32(x_cur, w_cur, s0, s1);
            w_cur = w_nxt;
            x_cur = x_nxt;
            next_idx += kThreads;
        }
        hy4_gemv::dot8_bf16_fp32(x_cur, w_cur, s0, s1);
    }

    const float wsum = hy4_gemv::warp_reduce_sum(s0 + s1);
    if (lane == 0) {
        warp_sums[warp] = wsum;
    }
    __syncthreads();
    if (tid == 0) {
        const float total = (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
        y[row] = __bfloat16_as_ushort(__float2bfloat16_rn(total));
    }
}

// 2. M=1 BF16 -> FP32 GEMV (lm_head [120832, 3072], router [512, 3072]; K % 8 == 0).
// Grid: (ceil(N / 4), 1, 1)
extern "C" __global__ __launch_bounds__(kThreads, 12) void hy4_bf16_gemv_f32_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w,
        float* __restrict__ y,
        int n,
        int k) {
    __shared__ uint4 sx[kSmemVecs];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarps + warp;

    const float sum = bf16_gemv_m1_dot(x, w, n, k, row, sx);
    if (row < n && lane == 0) {
        y[row] = sum;
    }
}

// 3. M=1..8 (tiled by 8) BF16 -> FP32 GEMM (1x weight HBM traffic across M tokens).
// Grid: (ceil(N / 4), ceil(M / 8), 1)
extern "C" __global__ __launch_bounds__(kThreads, 10) void hy4_bf16_gemm_m8_f32_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w,
        float* __restrict__ y,
        int m,
        int n,
        int k) {
    __shared__ uint4 sx[8][kTileVecsM8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_n = blockIdx.x * kWarps + warp;
    const int m_base = blockIdx.y * 8;
    const int m_tile = min(8, m - m_base);
    if (m_tile <= 0) return;

    const uint16_t* x_base = x + size_t(m_base) * k;
    const uint4* wv_row = (out_n < n) ? reinterpret_cast<const uint4*>(w + size_t(out_n) * k) : nullptr;

    float acc[8];
    bf16_gemm_m8_dot(x_base, wv_row, m_tile, k, out_n < n, sx, acc);

    if (out_n < n) {
        float* y_base = y + size_t(m_base) * n + out_n;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_tile) {
                const float sum = hy4_gemv::warp_reduce_sum(acc[r]);
                if (lane == 0) {
                    y_base[size_t(r) * n] = sum;
                }
            }
        }
    }
}

// 4. Strided BF16 GEMV/GEMM with BF16 bias (replaces hy4_engram_project; M=1..8+, any K % 8 == 0).
// Grid: (ceil(N / 4), ceil(M / 8), 1)
extern "C" __global__ __launch_bounds__(kThreads, 10) void hy4_bf16_gemv_bias_strided_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w,
        const uint16_t* __restrict__ bias,
        uint16_t* __restrict__ y,
        int m,
        int n,
        int k,
        int y_stride) {
    __shared__ uint4 sx[8][kTileVecsM8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_n = blockIdx.x * kWarps + warp;
    const int m_base = blockIdx.y * 8;
    const int m_tile = min(8, m - m_base);
    if (m_tile <= 0) return;

    const uint16_t* x_base = x + size_t(m_base) * k;
    const uint4* wv_row = (out_n < n) ? reinterpret_cast<const uint4*>(w + size_t(out_n) * k) : nullptr;

    float acc[8];
    bf16_gemm_m8_dot(x_base, wv_row, m_tile, k, out_n < n, sx, acc);

    if (out_n < n) {
        const float b = (lane == 0) ? __uint_as_float(uint32_t(__ldg(bias + out_n)) << 16) : 0.0f;
        uint16_t* y_base = y + size_t(m_base) * size_t(y_stride) + out_n;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_tile) {
                const float sum = hy4_gemv::warp_reduce_sum(acc[r]);
                if (lane == 0) {
                    y_base[size_t(r) * size_t(y_stride)] =
                            __bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(sum, b)));
                }
            }
        }
    }
}

// 5. Fused single-launch MoE input projections: pre[M,1536], sg[M,1536], su[M,1536], logits[M,512].
// Grid: (1280, ceil(M / 8), 1)
extern "C" __global__ __launch_bounds__(kThreads, 10) void hy4_moe_input_gemv_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w_pre,
        const uint16_t* __restrict__ w_sg,
        const uint16_t* __restrict__ w_su,
        const uint16_t* __restrict__ w_router,
        uint16_t* __restrict__ pre,
        uint16_t* __restrict__ sg,
        uint16_t* __restrict__ su,
        float* __restrict__ logits,
        int m) {
    __shared__ uint4 sx[8][kTileVecsM8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cta_col = blockIdx.x * kWarps;
    const int m_base = blockIdx.y * 8;
    const int m_tile = min(8, m - m_base);
    if (m_tile <= 0 || cta_col >= kMoeInputTotal) return;

    // All 4 warps in a CTA belong to the same projection because 1536 and 512 are multiples of 4.
    const int proj = cta_col / kLatent;  // 0: pre, 1: sg, 2: su, 3: router
    const int local_col = (cta_col - proj * kLatent) + warp;
    const uint16_t* w_mat = (proj == 0) ? w_pre
                          : (proj == 1) ? w_sg
                          : (proj == 2) ? w_su
                                        : w_router;

    const uint16_t* x_base = x + size_t(m_base) * kHidden;
    const uint4* wv_row = reinterpret_cast<const uint4*>(w_mat + size_t(local_col) * kHidden);

    float acc[8];
    bf16_gemm_m8_dot(x_base, wv_row, m_tile, kHidden, true, sx, acc);

    if (proj == 3) {
        float* out_base = logits + size_t(m_base) * kExperts + local_col;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_tile) {
                const float sum = hy4_gemv::warp_reduce_sum(acc[r]);
                if (lane == 0) {
                    out_base[size_t(r) * kExperts] = sum;
                }
            }
        }
    } else {
        uint16_t* out_mat = (proj == 0) ? pre : (proj == 1) ? sg : su;
        uint16_t* out_base = out_mat + size_t(m_base) * kLatent + local_col;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_tile) {
                const float sum = hy4_gemv::warp_reduce_sum(acc[r]);
                if (lane == 0) {
                    out_base[size_t(r) * kLatent] =
                            __bfloat16_as_ushort(__float2bfloat16_rn(sum));
                }
            }
        }
    }
}

// 6. Fused single-launch MoE output + BF16 add:
//    joined[r, c] = bf16(routed[r] @ w_post[c]^T) + bf16(shared[r] @ w_sdown[c]^T).
//    Optimized zero-barrier streaming .cs LDG.E.EF.128 2-stage prefetch (<= 40 regs, 0 spills):
//    - M=1 fast path interleaves w_post and w_sdown in a single K-loop with L1-cached routed/shared.
//    - M>1 path runs two zero-barrier streaming .cs passes with per-warp private 64B smem staging.
// Grid: (768, ceil(M / 8), 1)
extern "C" __global__ __launch_bounds__(kThreads, 12) void hy4_moe_output_add_gemv_fast(
        const uint16_t* __restrict__ routed,
        const uint16_t* __restrict__ shared,
        const uint16_t* __restrict__ w_post,
        const uint16_t* __restrict__ w_sdown,
        uint16_t* __restrict__ joined,
        int m) {
    __shared__ uint16_t r_bf[kWarps][8];  // 64 B, warp-private (0 barriers needed)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_col = blockIdx.x * kWarps + warp;
    const int m_base = blockIdx.y * 8;
    const int m_tile = min(8, m - m_base);
    if (m_tile <= 0 || out_col >= kHidden) return;

    const uint16_t* routed_base = routed + size_t(m_base) * kLatent;
    const uint4* w_post_row = reinterpret_cast<const uint4*>(w_post + size_t(out_col) * kLatent);

    if (m_tile == 1) {
        constexpr int kLatentVecs = kLatent >> 3;  // 192 uint4s = 6 steps of 32 lanes
        const uint4* wp = w_post_row + lane;
        const uint4* ws = reinterpret_cast<const uint4*>(w_sdown + size_t(out_col) * kLatent) + lane;
        const uint4* rp = reinterpret_cast<const uint4*>(routed_base) + lane;
        const uint4* sp = reinterpret_cast<const uint4*>(shared + size_t(m_base) * kLatent) + lane;

        float r0 = 0.0f, r1 = 0.0f;
        float s0 = 0.0f, s1 = 0.0f;

        // 2-in-flight startup: issue both w_post[0] and w_sdown[0] immediately at cycle 0.
        uint4 wp_cur = ld_global_cs_u4(wp);
        uint4 ws_cur = ld_global_cs_u4(ws);
        #pragma unroll 1
        for (int step = 0; step < (kLatentVecs >> 5) - 1; ++step) {
            wp += 32;
            const uint4 wp_nxt = ld_global_cs_u4(wp);
            const uint4 xr = __ldg(rp);
            rp += 32;
            hy4_gemv::dot8_bf16_fp32(xr, wp_cur, r0, r1);
            wp_cur = wp_nxt;

            ws += 32;
            const uint4 ws_nxt = ld_global_cs_u4(ws);
            const uint4 xs = __ldg(sp);
            sp += 32;
            hy4_gemv::dot8_bf16_fp32(xs, ws_cur, s0, s1);
            ws_cur = ws_nxt;
        }
        {
            const uint4 xr = __ldg(rp);
            hy4_gemv::dot8_bf16_fp32(xr, wp_cur, r0, r1);
            const uint4 xs = __ldg(sp);
            hy4_gemv::dot8_bf16_fp32(xs, ws_cur, s0, s1);
        }

        const float r_sum = hy4_gemv::warp_reduce_sum(r0 + r1);
        const float s_sum = hy4_gemv::warp_reduce_sum(s0 + s1);
        if (lane == 0) {
            const __nv_bfloat16 lhs = __float2bfloat16_rn(r_sum);
            const __nv_bfloat16 rhs = __float2bfloat16_rn(s_sum);
            joined[size_t(m_base) * kHidden + out_col] = __bfloat16_as_ushort(__hadd(lhs, rhs));
        }
        return;
    }

    float acc[8];
    bf16_gemm_m8_cs_dot<false>(routed_base, w_post_row, m_tile, kLatent, acc);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < m_tile) {
            const float sum = hy4_gemv::warp_reduce_sum(acc[r]);
            if (lane == 0) {
                r_bf[warp][r] = __bfloat16_as_ushort(__float2bfloat16_rn(sum));
            }
        }
    }

    const uint16_t* shared_base = shared + size_t(m_base) * kLatent;
    const uint4* w_sdown_row = reinterpret_cast<const uint4*>(w_sdown + size_t(out_col) * kLatent);
    bf16_gemm_m8_cs_dot<false>(shared_base, w_sdown_row, m_tile, kLatent, acc);
    uint16_t* out_base = joined + size_t(m_base) * kHidden + out_col;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < m_tile) {
            const float sum = hy4_gemv::warp_reduce_sum(acc[r]);
            if (lane == 0) {
                const __nv_bfloat16 lhs = __ushort_as_bfloat16(r_bf[warp][r]);
                const __nv_bfloat16 rhs = __float2bfloat16_rn(sum);
                out_base[size_t(r) * kHidden] = __bfloat16_as_ushort(__hadd(lhs, rhs));
            }
        }
    }
}

// 7. Tensor Core (HMMA.16816) fused single-launch MoE input projections:
//    pre[M,1536] BF16, sg[M,1536] BF16, su[M,1536] BF16, logits[M,512] FP32.
//    32 output cols/CTA (4 warps x 8 cols/warp), 16 batch rows/CTA.
// Grid: (160, ceil(M / 16), 1)
extern "C" __global__ __launch_bounds__(kThreads, 8) void hy4_moe_input_tc_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w_pre,
        const uint16_t* __restrict__ w_sg,
        const uint16_t* __restrict__ w_su,
        const uint16_t* __restrict__ w_router,
        uint16_t* __restrict__ pre,
        uint16_t* __restrict__ sg,
        uint16_t* __restrict__ su,
        float* __restrict__ logits,
        int m) {
    __shared__ uint4 sx[2][16][16];  // 8 KiB double-buffered, XOR-swizzled (0 bank conflicts)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int t = lane & 3;       // 0..3

    const int cta_col = blockIdx.x * 32;
    const int m_base = blockIdx.y * 16;
    const int m_tile = min(16, m - m_base);
    if (m_tile <= 0 || cta_col >= kMoeInputTotal) return;

    // All 4 warps in a CTA belong to the same projection (1536 and 512 are multiples of 32).
    const int proj = cta_col / kLatent;  // 0: pre, 1: sg, 2: su, 3: router
    const int warp_col = (cta_col - proj * kLatent) + warp * 8;
    const int w_row = warp_col + group;
    const uint16_t* w_mat = (proj == 0) ? w_pre
                          : (proj == 1) ? w_sg
                          : (proj == 2) ? w_su
                                        : w_router;

    const uint16_t* x_base = x + size_t(m_base) * kHidden;
    const uint16_t* w_row_ptr = w_mat + size_t(w_row) * kHidden;

    float acc[4];
    bf16_tc_m16n8_k128_dot(x_base, w_row_ptr, m_tile, kHidden, sx, acc);

    const int out_m0 = m_base + group;
    const int out_m1 = out_m0 + 8;
    const int out_col0 = warp_col + 2 * t;

    if (proj == 3) {
        if (out_m0 < m) {
            *reinterpret_cast<float2*>(logits + size_t(out_m0) * kExperts + out_col0) =
                    make_float2(acc[0], acc[1]);
        }
        if (out_m1 < m) {
            *reinterpret_cast<float2*>(logits + size_t(out_m1) * kExperts + out_col0) =
                    make_float2(acc[2], acc[3]);
        }
    } else {
        uint16_t* out_mat = (proj == 0) ? pre : (proj == 1) ? sg : su;
        if (out_m0 < m) {
            *reinterpret_cast<uint32_t*>(out_mat + size_t(out_m0) * kLatent + out_col0) =
                    hy4_gemv::pack_bf16_pair(acc[0], acc[1]);
        }
        if (out_m1 < m) {
            *reinterpret_cast<uint32_t*>(out_mat + size_t(out_m1) * kLatent + out_col0) =
                    hy4_gemv::pack_bf16_pair(acc[2], acc[3]);
        }
    }
}

// 8. Tensor Core (HMMA.16816) fused single-launch MoE output + exact BF16 add:
//    joined[r, c] = bf16(bf16(routed[r] @ w_post[c]^T) + bf16(shared[r] @ w_sdown[c]^T)).
//    32 output cols/CTA (4 warps x 8 cols/warp), 16 batch rows/CTA.
//    Wave N14-B: zero smem, zero BAR.SYNC, interleaved 2-stage .cs LDG.E.EF.128 prefetch,
//    L1-cached activation reads, specialized m_tile <= 8 path (<= 48 regs, 0 spills).
// Grid: (96, ceil(M / 16), 1)
extern "C" __global__ __launch_bounds__(kThreads, 10) void hy4_moe_output_add_tc_fast(
        const uint16_t* __restrict__ routed,
        const uint16_t* __restrict__ shared,
        const uint16_t* __restrict__ w_post,
        const uint16_t* __restrict__ w_sdown,
        uint16_t* __restrict__ joined,
        int m) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int t = lane & 3;       // 0..3

    const int cta_col = blockIdx.x * 32;
    const int m_base = blockIdx.y * 16;
    const int m_tile = min(16, m - m_base);
    if (m_tile <= 0 || cta_col >= kHidden) return;

    const int warp_col = cta_col + warp * 8;
    const int w_row = warp_col + group;

    const bool valid_x0 = (group < m_tile);
    const bool valid_x1 = (group + 8 < m_tile);
    constexpr size_t kRow8U4 = size_t(8) * size_t(kLatent >> 3);  // 8 * 192
    constexpr int kSteps = kLatent >> 5;                         // 1536 / 32 = 48

    const uint16_t* routed_base = routed + size_t(m_base) * kLatent;
    const uint16_t* shared_base = shared + size_t(m_base) * kLatent;
    const uint4* r0_ptr = valid_x0
        ? (reinterpret_cast<const uint4*>(routed_base + size_t(group) * kLatent) + t)
        : nullptr;
    const uint4* s0_ptr = valid_x0
        ? (reinterpret_cast<const uint4*>(shared_base + size_t(group) * kLatent) + t)
        : nullptr;
    const uint4* wp_ptr = reinterpret_cast<const uint4*>(w_post + size_t(w_row) * kLatent) + t;
    const uint4* ws_ptr = reinterpret_cast<const uint4*>(w_sdown + size_t(w_row) * kLatent) + t;

    float acc_r[4];
    float acc_s[4];
    if (m_tile <= 8) {
        bf16_tc_m16n8_cs_dual_xy_dot<false>(
                r0_ptr, s0_ptr, kRow8U4, valid_x0, false, wp_ptr, ws_ptr, kSteps, acc_r, acc_s);
    } else {
        bf16_tc_m16n8_cs_dual_xy_dot<true>(
                r0_ptr, s0_ptr, kRow8U4, valid_x0, valid_x1, wp_ptr, ws_ptr, kSteps, acc_r, acc_s);
    }

    const int out_m0 = m_base + group;
    const int out_m1 = out_m0 + 8;
    const int out_col0 = warp_col + 2 * t;
    if (out_m0 < m) {
        *reinterpret_cast<uint32_t*>(joined + size_t(out_m0) * kHidden + out_col0) =
                add_pack_bf16_pair(acc_r[0], acc_r[1], acc_s[0], acc_s[1]);
    }
    if (out_m1 < m) {
        *reinterpret_cast<uint32_t*>(joined + size_t(out_m1) * kHidden + out_col0) =
                add_pack_bf16_pair(acc_r[2], acc_r[3], acc_s[2], acc_s[3]);
    }
}

// 9. Tensor Core (HMMA.16816) BF16 -> FP32 GEMM (lm_head [120832, 3072] and general N, K % 32 == 0).
//    64 output cols/CTA (4 warps x 16 cols/warp), 16 batch rows/CTA, 4 KiB XOR-swizzled smem.
// Grid: (ceil(N / 64), ceil(M / 16), 1)
extern "C" __global__ __launch_bounds__(kThreads, 8) void hy4_bf16_gemm_m8_tc_f32_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w,
        float* __restrict__ y,
        int m,
        int n,
        int k) {
    __shared__ uint4 sx[2][16][8];  // 4 KiB double-buffered (64 BF16s/tile), 0 bank conflicts

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int t = lane & 3;       // 0..3

    const int cta_n = blockIdx.x * 64;
    const int m_base = blockIdx.y * 16;
    const int m_tile = min(16, m - m_base);
    if (cta_n >= n || m_tile <= 0) return;

    const int warp_n = cta_n + warp * 16;
    const int w_row0 = warp_n + group;
    const int w_row1 = w_row0 + 8;
    const bool valid0 = (w_row0 < n);
    const bool valid1 = (w_row1 < n);

    // 128 threads = 16 rows x 8 uint4s (64 BF16s) -> 1 LDG.E.128 per thread per K-tile.
    const int x_row = tid >> 3;  // 0..15
    const int x_vec = tid & 7;   // 0..7
    const int x_svec = x_vec ^ ((x_row & 1) << 2);
    const uint4* x_ptr = (x_row < m_tile)
        ? (reinterpret_cast<const uint4*>(x + size_t(m_base + x_row) * k) + x_vec)
        : nullptr;

    const uint4* w0_ptr = valid0
        ? (reinterpret_cast<const uint4*>(w + size_t(w_row0) * k) + t)
        : nullptr;
    const uint4* w1_ptr = valid1
        ? (reinterpret_cast<const uint4*>(w + size_t(w_row1) * k) + t)
        : nullptr;

    const int swz = (group & 1) << 2;
    const int v0 = t ^ swz;
    const int v1 = v0 ^ 4;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);

    const int k_tiles = k >> 6;  // full 64-BF16 tiles
    if (k_tiles > 0) {
        sx[0][x_row][x_svec] = x_ptr ? __ldg(x_ptr) : zero;
        if (x_ptr) x_ptr += 8;
        __syncthreads();

        for (int kt = 0; kt < k_tiles; ++kt) {
            const int buf = kt & 1;

            uint4 x_next = zero;
            if (kt + 1 < k_tiles && x_ptr) {
                x_next = __ldg(x_ptr);
                x_ptr += 8;
            }

            // Issue all 4 weight LDG.E.128 loads (2,048 B/warp in flight).
            const uint4 w0_lo = valid0 ? __ldg(w0_ptr)     : zero;
            const uint4 w1_lo = valid1 ? __ldg(w1_ptr)     : zero;
            const uint4 w0_hi = valid0 ? __ldg(w0_ptr + 4) : zero;
            const uint4 w1_hi = valid1 ? __ldg(w1_ptr + 4) : zero;
            w0_ptr += 8;
            w1_ptr += 8;

            const uint4 xv0_lo = sx[buf][group][v0];
            const uint4 xv1_lo = (m_tile > 8) ? sx[buf][group + 8][v0] : zero;
            mma_step_k32(acc0, xv0_lo, xv1_lo, w0_lo);
            mma_step_k32(acc1, xv0_lo, xv1_lo, w1_lo);

            const uint4 xv0_hi = sx[buf][group][v1];
            const uint4 xv1_hi = (m_tile > 8) ? sx[buf][group + 8][v1] : zero;
            mma_step_k32(acc0, xv0_hi, xv1_hi, w0_hi);
            mma_step_k32(acc1, xv0_hi, xv1_hi, w1_hi);

            if (kt + 1 < k_tiles) {
                sx[buf ^ 1][x_row][x_svec] = x_next;
                __syncthreads();
            }
        }
    }

    // Optional 32-BF16 tail when K % 64 == 32 (supports any K % 32 == 0).
    if ((k & 32) != 0) {
        if (k_tiles > 0) {
            __syncthreads();
        }
        if (x_vec < 4) {
            sx[0][x_row][x_svec] = x_ptr ? __ldg(x_ptr) : zero;
        }
        __syncthreads();

        const uint4 w0_lo = valid0 ? __ldg(w0_ptr) : zero;
        const uint4 w1_lo = valid1 ? __ldg(w1_ptr) : zero;
        const uint4 xv0_lo = sx[0][group][v0];
        const uint4 xv1_lo = (m_tile > 8) ? sx[0][group + 8][v0] : zero;
        mma_step_k32(acc0, xv0_lo, xv1_lo, w0_lo);
        mma_step_k32(acc1, xv0_lo, xv1_lo, w1_lo);
    }

    const int out_m0 = m_base + group;
    const int out_m1 = out_m0 + 8;
    const int col0_a = warp_n + 2 * t;
    const int col1_a = col0_a + 1;
    const int col0_b = col0_a + 8;
    const int col1_b = col0_b + 1;

    if (out_m0 < m) {
        float* y_row0 = y + size_t(out_m0) * n;
        if (col0_a < n) y_row0[col0_a] = acc0[0];
        if (col1_a < n) y_row0[col1_a] = acc0[1];
        if (col0_b < n) y_row0[col0_b] = acc1[0];
        if (col1_b < n) y_row0[col1_b] = acc1[1];
    }
    if (out_m1 < m) {
        float* y_row1 = y + size_t(out_m1) * n;
        if (col0_a < n) y_row1[col0_a] = acc0[2];
        if (col1_a < n) y_row1[col1_a] = acc0[3];
        if (col0_b < n) y_row1[col0_b] = acc1[2];
        if (col1_b < n) y_row1[col1_b] = acc1[3];
    }
}

// 10. Zero-smem, zero-barrier small-batch BF16 -> BF16 GEMM (M in 1..=8 primary, tiled by 8;
//     any K % 8 == 0; arbitrary N). Replaces cuBLASLt for small-M projections (q_a_proj, kv_a_proj,
//     indexer) with 1x streaming .cs LDG.E.EF.128 2-stage weight prefetch + L1-cached activations
//     and exact FP32 accumulation (<= 48 regs, 0 spills, 0 smem, 0 barriers).
// Grid: (ceil(N / 4), ceil(M / 8), 1)
extern "C" __global__ __launch_bounds__(kThreads, 10) void hy4_bf16_gemm_m8_v2_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w,
        uint16_t* __restrict__ y,
        int m,
        int n,
        int k) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_n = blockIdx.x * kWarps + warp;
    const int m_base = blockIdx.y * 8;
    const int m_tile = min(8, m - m_base);
    if (out_n >= n || m_tile <= 0) return;

    const uint16_t* x_base = x + size_t(m_base) * k;
    const uint4* wv_row = reinterpret_cast<const uint4*>(w + size_t(out_n) * k);

    float acc[8];
    bf16_gemm_m8_cs_dot(x_base, wv_row, m_tile, k, acc);

    uint16_t* y_base = y + size_t(m_base) * n + out_n;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < m_tile) {
            const float sum = hy4_gemv::warp_reduce_sum(acc[r]);
            if (lane == 0) {
                y_base[size_t(r) * n] = __bfloat16_as_ushort(__float2bfloat16_rn(sum));
            }
        }
    }
}

// 11. Fused single-launch MoE input projections + shared-expert uncapped SwiGLU:
//     pre[M,1536] = x @ w_pre^T
//     sg[M,1536]  = SiLU(bf16(x @ w_sg^T)) * bf16(x @ w_su^T)  (exact match to hy4_swiglu_fast capped=0)
//     logits[M,512] = fp32(x @ w_router^T)
//     Exact same 10-arg ABI as hy4_moe_input_gemv_fast (`su` ignored; fused output written into `sg`).
//     Wave N16-C polish: heavy-first CTA ordering ([0..383] sg+su, [384..767] pre, [768..895] router),
//     <= 40 regs (12 CTAs/SM -> 99.1% single wave on 74 SMs), 2-in-flight .cs LDG.E.EF.128 prefetch.
// Grid: (896, ceil(M / 8), 1)
extern "C" __global__ __launch_bounds__(kThreads, 12) void hy4_moe_input_swiglu_gemv_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w_pre,
        const uint16_t* __restrict__ w_sg,
        const uint16_t* __restrict__ w_su,
        const uint16_t* __restrict__ w_router,
        uint16_t* __restrict__ pre,
        uint16_t* __restrict__ sg,
        uint16_t* __restrict__ su,
        float* __restrict__ logits,
        int m) {
    (void)su;
    __shared__ uint16_t g_bf_sh[kWarps][8];  // 64 B, warp-private (0 barriers needed)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cta_col = blockIdx.x * kWarps;
    const int m_base = blockIdx.y * 8;
    const int m_tile = min(8, m - m_base);
    if (m_tile <= 0 || cta_col >= kMoeInputSwigluTotal) return;

    // Heavy-first ordering: 0 = fused sg+su [0..1535], 1 = pre [1536..3071], 2 = router [3072..3583]
    const int proj = cta_col / kLatent;
    const int local_col = (cta_col - proj * kLatent) + warp;
    const uint16_t* x_base = x + size_t(m_base) * kHidden;

    if (m_tile == 1) {
        constexpr int kHiddenVecs = kHidden >> 3;  // 384 uint4s = 12 steps of 32 lanes
        const uint4* xp = reinterpret_cast<const uint4*>(x_base) + lane;

        if (proj == 0) {
            const uint4* wgp = reinterpret_cast<const uint4*>(w_sg + size_t(local_col) * kHidden) + lane;
            const uint4* wup = reinterpret_cast<const uint4*>(w_su + size_t(local_col) * kHidden) + lane;
            float g0 = 0.0f, g1 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f;

            // 2-in-flight startup: issue both w_sg[0] and w_su[0] immediately.
            uint4 wg_cur = ld_global_cs_u4(wgp);
            uint4 wu_cur = ld_global_cs_u4(wup);
            #pragma unroll 1
            for (int step = 0; step < (kHiddenVecs >> 5) - 1; ++step) {
                wgp += 32;
                const uint4 wg_nxt = ld_global_cs_u4(wgp);
                const uint4 xv = __ldg(xp);
                xp += 32;
                hy4_gemv::dot8_bf16_fp32(xv, wg_cur, g0, g1);
                wg_cur = wg_nxt;

                wup += 32;
                const uint4 wu_nxt = ld_global_cs_u4(wup);
                hy4_gemv::dot8_bf16_fp32(xv, wu_cur, u0, u1);
                wu_cur = wu_nxt;
            }
            {
                const uint4 xv = __ldg(xp);
                hy4_gemv::dot8_bf16_fp32(xv, wg_cur, g0, g1);
                hy4_gemv::dot8_bf16_fp32(xv, wu_cur, u0, u1);
            }

            const float g_sum = hy4_gemv::warp_reduce_sum(g0 + g1);
            const float u_sum = hy4_gemv::warp_reduce_sum(u0 + u1);
            if (lane == 0) {
                sg[size_t(m_base) * kLatent + local_col] = swiglu_uncapped_bf16_bits(g_sum, u_sum);
            }
        } else {
            const uint16_t* w_mat = (proj == 1) ? w_pre : w_router;
            const uint4* wp = reinterpret_cast<const uint4*>(w_mat + size_t(local_col) * kHidden) + lane;
            float s0 = 0.0f, s1 = 0.0f;

            // 2-in-flight weight prefetch (kHiddenVecs = 384 -> 12 steps of 32 lanes).
            uint4 w0 = ld_global_cs_u4(wp);
            uint4 w1 = ld_global_cs_u4(wp + 32);
            wp += 64;
            #pragma unroll 1
            for (int step = 0; step < (kHiddenVecs >> 5) - 2; ++step) {
                const uint4 xv = __ldg(xp);
                xp += 32;
                const uint4 w2 = ld_global_cs_u4(wp);
                wp += 32;
                hy4_gemv::dot8_bf16_fp32(xv, w0, s0, s1);
                w0 = w1;
                w1 = w2;
            }
            hy4_gemv::dot8_bf16_fp32(__ldg(xp), w0, s0, s1);
            hy4_gemv::dot8_bf16_fp32(__ldg(xp + 32), w1, s0, s1);

            const float sum = hy4_gemv::warp_reduce_sum(s0 + s1);
            if (lane == 0) {
                if (proj == 2) {
                    logits[size_t(m_base) * kExperts + local_col] = sum;
                } else {
                    pre[size_t(m_base) * kLatent + local_col] =
                            __bfloat16_as_ushort(__float2bfloat16_rn(sum));
                }
            }
        }
        return;
    }

    float acc[8];
    if (proj == 0) {
        const uint4* w_sg_row = reinterpret_cast<const uint4*>(w_sg + size_t(local_col) * kHidden);
        bf16_gemm_m8_cs_dot<false>(x_base, w_sg_row, m_tile, kHidden, acc);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_tile) {
                const float g_sum = hy4_gemv::warp_reduce_sum(acc[r]);
                if (lane == 0) {
                    g_bf_sh[warp][r] = __bfloat16_as_ushort(__float2bfloat16_rn(g_sum));
                }
            }
        }
        const uint4* w_su_row = reinterpret_cast<const uint4*>(w_su + size_t(local_col) * kHidden);
        bf16_gemm_m8_cs_dot<false>(x_base, w_su_row, m_tile, kHidden, acc);
        uint16_t* out_base = sg + size_t(m_base) * kLatent + local_col;
        #pragma unroll 1
        for (int r = 0; r < m_tile; ++r) {
            const float u_sum = hy4_gemv::warp_reduce_sum(acc[r]);
            if (lane == 0) {
                const float g_val = __bfloat162float(__ushort_as_bfloat16(g_bf_sh[warp][r]));
                const __nv_bfloat16 silu_bf = __float2bfloat16_rn(g_val / (1.0f + expf(-g_val)));
                const __nv_bfloat16 u_bf = __float2bfloat16_rn(u_sum);
                out_base[size_t(r) * kLatent] = __bfloat16_as_ushort(__hmul(silu_bf, u_bf));
            }
        }
    } else {
        const uint16_t* w_mat = (proj == 1) ? w_pre : w_router;
        const uint4* wv_row = reinterpret_cast<const uint4*>(w_mat + size_t(local_col) * kHidden);
        bf16_gemm_m8_cs_dot<false>(x_base, wv_row, m_tile, kHidden, acc);
        if (proj == 2) {
            float* out_base = logits + size_t(m_base) * kExperts + local_col;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < m_tile) {
                    const float sum = hy4_gemv::warp_reduce_sum(acc[r]);
                    if (lane == 0) {
                        out_base[size_t(r) * kExperts] = sum;
                    }
                }
            }
        } else {
            uint16_t* out_base = pre + size_t(m_base) * kLatent + local_col;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < m_tile) {
                    const float sum = hy4_gemv::warp_reduce_sum(acc[r]);
                    if (lane == 0) {
                        out_base[size_t(r) * kLatent] =
                                __bfloat16_as_ushort(__float2bfloat16_rn(sum));
                    }
                }
            }
        }
    }
}

// 12. Wave N14-B: High-occupancy Tensor Core (HMMA.16816) fused MoE output + exact BF16 add:
//     8 output cols/CTA with 4-warp K-split (384 CTAs = 5.19 CTAs/SM on 74 SMs, ZERO wave-2 cliff!),
//     interleaved w_post/w_sdown 2-stage .cs LDG.E.EF.128 prefetch, L1-cached activations,
//     0 K-loop barriers (1 epilogue barrier), <= 48 regs, 0 spills.
//     Exact 6-arg ABI match to hy4_moe_output_add_tc_fast.
// Grid: (384, ceil(M / 16), 1)
extern "C" __global__ __launch_bounds__(kThreads, 10) void hy4_moe_output_add_tc_v2_fast(
        const uint16_t* __restrict__ routed,
        const uint16_t* __restrict__ shared,
        const uint16_t* __restrict__ w_post,
        const uint16_t* __restrict__ w_sdown,
        uint16_t* __restrict__ joined,
        int m) {
    __shared__ float4 sh_red_r[kWarps][32];  // 2,048 B (epilogue only)
    __shared__ float4 sh_red_s[kWarps][32];  // 2,048 B (epilogue only)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int t = lane & 3;       // 0..3

    const int cta_col = blockIdx.x * 8;
    const int m_base = blockIdx.y * 16;
    const int m_tile = min(16, m - m_base);
    if (m_tile <= 0 || cta_col >= kHidden) return;

    constexpr int kStepsPerWarp = (kLatent >> 5) / kWarps;  // 48 / 4 = 12 steps (384 BF16s/warp)
    constexpr size_t kRow8U4 = size_t(8) * size_t(kLatent >> 3);
    const int k_start_u4 = warp * (kStepsPerWarp * 4);
    const int w_row = cta_col + group;

    const bool valid_x0 = (group < m_tile);
    const bool valid_x1 = (group + 8 < m_tile);

    const uint16_t* routed_base = routed + size_t(m_base) * kLatent;
    const uint16_t* shared_base = shared + size_t(m_base) * kLatent;
    const uint4* r0_ptr = valid_x0
        ? (reinterpret_cast<const uint4*>(routed_base + size_t(group) * kLatent) + k_start_u4 + t)
        : nullptr;
    const uint4* s0_ptr = valid_x0
        ? (reinterpret_cast<const uint4*>(shared_base + size_t(group) * kLatent) + k_start_u4 + t)
        : nullptr;
    const uint4* wp_ptr =
        reinterpret_cast<const uint4*>(w_post + size_t(w_row) * kLatent) + k_start_u4 + t;
    const uint4* ws_ptr =
        reinterpret_cast<const uint4*>(w_sdown + size_t(w_row) * kLatent) + k_start_u4 + t;

    float acc_r[4];
    float acc_s[4];
    if (m_tile <= 8) {
        bf16_tc_m16n8_cs_dual_xy_dot<false>(
                r0_ptr, s0_ptr, kRow8U4, valid_x0, false, wp_ptr, ws_ptr, kStepsPerWarp, acc_r, acc_s);
    } else {
        bf16_tc_m16n8_cs_dual_xy_dot<true>(
                r0_ptr, s0_ptr, kRow8U4, valid_x0, valid_x1, wp_ptr, ws_ptr, kStepsPerWarp, acc_r, acc_s);
    }

    sh_red_r[warp][lane] = make_float4(acc_r[0], acc_r[1], acc_r[2], acc_r[3]);
    sh_red_s[warp][lane] = make_float4(acc_s[0], acc_s[1], acc_s[2], acc_s[3]);
    __syncthreads();

    if (warp == 0) {
        const float4 vr = sum4_float4(
                sh_red_r[0][lane], sh_red_r[1][lane], sh_red_r[2][lane], sh_red_r[3][lane]);
        const float4 vs = sum4_float4(
                sh_red_s[0][lane], sh_red_s[1][lane], sh_red_s[2][lane], sh_red_s[3][lane]);
        const int out_m0 = m_base + group;
        const int out_m1 = out_m0 + 8;
        const int out_col0 = cta_col + 2 * t;
        if (out_m0 < m) {
            *reinterpret_cast<uint32_t*>(joined + size_t(out_m0) * kHidden + out_col0) =
                    add_pack_bf16_pair(vr.x, vr.y, vs.x, vs.y);
        }
        if (out_m1 < m) {
            *reinterpret_cast<uint32_t*>(joined + size_t(out_m1) * kHidden + out_col0) =
                    add_pack_bf16_pair(vr.z, vr.w, vs.z, vs.w);
        }
    }
}

// 13. Wave N14-B: High-occupancy Tensor Core (HMMA.16816) fused MoE input projections:
//     pre[M,1536] BF16, sg[M,1536] BF16, su[M,1536] BF16, logits[M,512] FP32.
//     8 output cols/CTA with 4-warp K-split (640 CTAs = 8.65 CTAs/SM -> 96.1% SM balance,
//     100% single-wave on 74 SMs!), 2-stage .cs LDG.E.EF.128 prefetch, L1-cached X,
//     0 K-loop barriers (1 epilogue barrier), <= 48 regs, 0 spills.
//     Exact 10-arg ABI match to hy4_moe_input_tc_fast.
// Grid: (640, ceil(M / 16), 1)
extern "C" __global__ __launch_bounds__(kThreads, 12) void hy4_moe_input_tc_v2_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w_pre,
        const uint16_t* __restrict__ w_sg,
        const uint16_t* __restrict__ w_su,
        const uint16_t* __restrict__ w_router,
        uint16_t* __restrict__ pre,
        uint16_t* __restrict__ sg,
        uint16_t* __restrict__ su,
        float* __restrict__ logits,
        int m) {
    __shared__ float4 sh_red[kWarps][32];  // 2,048 B (epilogue only)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int t = lane & 3;       // 0..3

    const int cta_col = blockIdx.x * 8;
    const int m_base = blockIdx.y * 16;
    const int m_tile = min(16, m - m_base);
    if (m_tile <= 0 || cta_col >= kMoeInputTotal) return;

    const int proj = cta_col / kLatent;  // 0: pre, 1: sg, 2: su, 3: router
    const int local_col = cta_col - proj * kLatent;
    const int w_row = local_col + group;
    const uint16_t* w_mat = (proj == 0) ? w_pre
                          : (proj == 1) ? w_sg
                          : (proj == 2) ? w_su
                                        : w_router;

    constexpr int kStepsPerWarp = (kHidden >> 5) / kWarps;  // 96 / 4 = 24 steps (768 BF16s/warp)
    constexpr size_t kRow8U4 = size_t(8) * size_t(kHidden >> 3);
    const int k_start_u4 = warp * (kStepsPerWarp * 4);

    const bool valid_x0 = (group < m_tile);
    const bool valid_x1 = (group + 8 < m_tile);

    const uint16_t* x_base = x + size_t(m_base) * kHidden;
    const uint4* x0_ptr = valid_x0
        ? (reinterpret_cast<const uint4*>(x_base + size_t(group) * kHidden) + k_start_u4 + t)
        : nullptr;
    const uint4* w_ptr =
        reinterpret_cast<const uint4*>(w_mat + size_t(w_row) * kHidden) + k_start_u4 + t;

    float acc[4];
    if (m_tile <= 8) {
        bf16_tc_m16n8_cs_dot<false>(x0_ptr, kRow8U4, valid_x0, false, w_ptr, kStepsPerWarp, acc);
    } else {
        bf16_tc_m16n8_cs_dot<true>(x0_ptr, kRow8U4, valid_x0, valid_x1, w_ptr, kStepsPerWarp, acc);
    }

    sh_red[warp][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();

    if (warp == 0) {
        const float4 v = sum4_float4(
                sh_red[0][lane], sh_red[1][lane], sh_red[2][lane], sh_red[3][lane]);
        const int out_m0 = m_base + group;
        const int out_m1 = out_m0 + 8;
        const int out_col0 = local_col + 2 * t;
        if (proj == 3) {
            if (out_m0 < m) {
                *reinterpret_cast<float2*>(logits + size_t(out_m0) * kExperts + out_col0) =
                        make_float2(v.x, v.y);
            }
            if (out_m1 < m) {
                *reinterpret_cast<float2*>(logits + size_t(out_m1) * kExperts + out_col0) =
                        make_float2(v.z, v.w);
            }
        } else {
            uint16_t* out_mat = (proj == 0) ? pre : (proj == 1) ? sg : su;
            if (out_m0 < m) {
                *reinterpret_cast<uint32_t*>(out_mat + size_t(out_m0) * kLatent + out_col0) =
                        hy4_gemv::pack_bf16_pair(v.x, v.y);
            }
            if (out_m1 < m) {
                *reinterpret_cast<uint32_t*>(out_mat + size_t(out_m1) * kLatent + out_col0) =
                        hy4_gemv::pack_bf16_pair(v.z, v.w);
            }
        }
    }
}

// 14. Wave N14-B: High-occupancy Tensor Core (HMMA.16816) fused MoE input projections +
//     shared-expert uncapped SwiGLU (writes SiLU(bf16(sg)) * bf16(su) directly into `sg`,
//     eliminating hy4_swiglu_fast launches on k=5 and c16!).
//     Heavy-first CTA ordering: [0..191] fused sg+su (2x work), [192..383] pre, [384..447] router
//     -> 96.1% SM tail balance on 74 SMs, 0 K-loop barriers (1 epilogue barrier), <= 48 regs, 0 spills.
//     Exact 10-arg ABI match to hy4_moe_input_tc_fast (`su` ignored).
// Grid: (448, ceil(M / 16), 1)
extern "C" __global__ __launch_bounds__(kThreads, 10) void hy4_moe_input_tc_swiglu_v2_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w_pre,
        const uint16_t* __restrict__ w_sg,
        const uint16_t* __restrict__ w_su,
        const uint16_t* __restrict__ w_router,
        uint16_t* __restrict__ pre,
        uint16_t* __restrict__ sg,
        uint16_t* __restrict__ su,
        float* __restrict__ logits,
        int m) {
    (void)su;
    __shared__ float4 sh_red0[kWarps][32];  // 2,048 B (epilogue only)
    __shared__ float4 sh_red1[kWarps][32];  // 2,048 B (epilogue only)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int t = lane & 3;       // 0..3

    const int bx = blockIdx.x;
    const int m_base = blockIdx.y * 16;
    const int m_tile = min(16, m - m_base);
    if (m_tile <= 0 || bx >= 448) return;

    constexpr int kStepsPerWarp = (kHidden >> 5) / kWarps;  // 24 steps (768 BF16s/warp)
    constexpr size_t kRow8U4 = size_t(8) * size_t(kHidden >> 3);
    const int k_start_u4 = warp * (kStepsPerWarp * 4);

    const bool valid_x0 = (group < m_tile);
    const bool valid_x1 = (group + 8 < m_tile);
    const uint16_t* x_base = x + size_t(m_base) * kHidden;
    const uint4* x0_ptr = valid_x0
        ? (reinterpret_cast<const uint4*>(x_base + size_t(group) * kHidden) + k_start_u4 + t)
        : nullptr;

    if (bx < 192) {
        // Heavy fused sg + su uncapped SwiGLU CTAs scheduled first for optimal SM tail fill.
        const int local_col = bx * 8;
        const int w_row = local_col + group;
        const uint4* wg_ptr =
            reinterpret_cast<const uint4*>(w_sg + size_t(w_row) * kHidden) + k_start_u4 + t;
        const uint4* wu_ptr =
            reinterpret_cast<const uint4*>(w_su + size_t(w_row) * kHidden) + k_start_u4 + t;

        float acc_g[4];
        float acc_u[4];
        if (m_tile <= 8) {
            bf16_tc_m16n8_cs_dual_shared_x_dot<false>(
                    x0_ptr, kRow8U4, valid_x0, false, wg_ptr, wu_ptr, kStepsPerWarp, acc_g, acc_u);
        } else {
            bf16_tc_m16n8_cs_dual_shared_x_dot<true>(
                    x0_ptr, kRow8U4, valid_x0, valid_x1, wg_ptr, wu_ptr, kStepsPerWarp, acc_g, acc_u);
        }

        sh_red0[warp][lane] = make_float4(acc_g[0], acc_g[1], acc_g[2], acc_g[3]);
        sh_red1[warp][lane] = make_float4(acc_u[0], acc_u[1], acc_u[2], acc_u[3]);
        __syncthreads();

        if (warp == 0) {
            const float4 vg = sum4_float4(
                    sh_red0[0][lane], sh_red0[1][lane], sh_red0[2][lane], sh_red0[3][lane]);
            const float4 vu = sum4_float4(
                    sh_red1[0][lane], sh_red1[1][lane], sh_red1[2][lane], sh_red1[3][lane]);
            const int out_m0 = m_base + group;
            const int out_m1 = out_m0 + 8;
            const int out_col0 = local_col + 2 * t;
            if (out_m0 < m) {
                const uint16_t b0 = swiglu_uncapped_bf16_bits(vg.x, vu.x);
                const uint16_t b1 = swiglu_uncapped_bf16_bits(vg.y, vu.y);
                *reinterpret_cast<uint32_t*>(sg + size_t(out_m0) * kLatent + out_col0) =
                        uint32_t(b0) | (uint32_t(b1) << 16);
            }
            if (out_m1 < m) {
                const uint16_t b2 = swiglu_uncapped_bf16_bits(vg.z, vu.z);
                const uint16_t b3 = swiglu_uncapped_bf16_bits(vg.w, vu.w);
                *reinterpret_cast<uint32_t*>(sg + size_t(out_m1) * kLatent + out_col0) =
                        uint32_t(b2) | (uint32_t(b3) << 16);
            }
        }
    } else {
        const bool is_router = (bx >= 384);
        const int local_col = (bx - (is_router ? 384 : 192)) * 8;
        const int w_row = local_col + group;
        const uint16_t* w_mat = is_router ? w_router : w_pre;
        const uint4* w_ptr =
            reinterpret_cast<const uint4*>(w_mat + size_t(w_row) * kHidden) + k_start_u4 + t;

        float acc[4];
        if (m_tile <= 8) {
            bf16_tc_m16n8_cs_dot<false>(x0_ptr, kRow8U4, valid_x0, false, w_ptr, kStepsPerWarp, acc);
        } else {
            bf16_tc_m16n8_cs_dot<true>(x0_ptr, kRow8U4, valid_x0, valid_x1, w_ptr, kStepsPerWarp, acc);
        }

        sh_red0[warp][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        __syncthreads();

        if (warp == 0) {
            const float4 v = sum4_float4(
                    sh_red0[0][lane], sh_red0[1][lane], sh_red0[2][lane], sh_red0[3][lane]);
            const int out_m0 = m_base + group;
            const int out_m1 = out_m0 + 8;
            const int out_col0 = local_col + 2 * t;
            if (is_router) {
                if (out_m0 < m) {
                    *reinterpret_cast<float2*>(logits + size_t(out_m0) * kExperts + out_col0) =
                            make_float2(v.x, v.y);
                }
                if (out_m1 < m) {
                    *reinterpret_cast<float2*>(logits + size_t(out_m1) * kExperts + out_col0) =
                            make_float2(v.z, v.w);
                }
            } else {
                if (out_m0 < m) {
                    *reinterpret_cast<uint32_t*>(pre + size_t(out_m0) * kLatent + out_col0) =
                            hy4_gemv::pack_bf16_pair(v.x, v.y);
                }
                if (out_m1 < m) {
                    *reinterpret_cast<uint32_t*>(pre + size_t(out_m1) * kLatent + out_col0) =
                            hy4_gemv::pack_bf16_pair(v.z, v.w);
                }
            }
        }
    }
}

// 15. Wave N14-B: Fused M=1 down_ksplit2 deterministic reduce + MoE output + BF16 add:
//     Cooperatively reduces out_partial[2, rows*16, 1536] * weights[rows*16] in exact ascending
//     k=0..15 order into 3 KiB smem (bit-exact with hy4_nvfp4_down_ksplit2_reduce_fast), then
//     immediately runs interleaved .cs LDG.E.EF.128 w_post + w_sdown GEMV + exact BF16 add.
//     Eliminates 41 hy4_nvfp4_down_ksplit2_reduce_fast launches/tok on M=1 decode.
//     1 barrier total (0 K-loop barriers), <= 48 regs, 0 spills.
// Grid: (768, rows, 1)  (for M=1: [768, 1, 1])
extern "C" __global__ __launch_bounds__(kThreads, 12) void hy4_moe_output_add_reduce_gemv_fast(
        const float* __restrict__ out_partial,
        const float* __restrict__ weights,
        const uint16_t* __restrict__ shared,
        const uint16_t* __restrict__ w_post,
        const uint16_t* __restrict__ w_sdown,
        uint16_t* __restrict__ joined,
        int rows) {
    constexpr int kTopK = 16;
    constexpr int kLatentVecs = kLatent >> 3;  // 192 uint4s = 3,072 B
    constexpr int kLatentF4 = kLatent >> 2;    // 384 float4s = 3 chunks x 128 threads
    __shared__ __align__(16) uint4 sh_routed[kLatentVecs];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cta_col = blockIdx.x * kWarps;
    const int row = blockIdx.y;
    if (row >= rows || cta_col >= kHidden) return;

    const int out_col = cta_col + warp;
    const size_t pair_base = size_t(row) * kTopK;
    const size_t split_stride_f4 = size_t(rows) * kTopK * kLatentF4;
    const float4* p0_base = reinterpret_cast<const float4*>(out_partial) + pair_base * kLatentF4;
    const float* w_row = weights + pair_base;
    uint2* sh_u2 = reinterpret_cast<uint2*>(sh_routed);

    // Phase 1: Cooperatively reduce 3 float4s/thread (64 KiB L1 working set per chunk across
    // resident CTAs on the SM) in exact ascending k = 0..15 order -> 3 KiB sh_routed.
    #pragma unroll 1
    for (int v = 0; v < 3; ++v) {
        const int c_f4 = tid + v * kThreads;
        const float4* p0 = p0_base + c_f4;
        const float4* p1 = p0 + split_stride_f4;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll 4
        for (int k = 0; k < kTopK; ++k) {
            const float4 a0 = __ldg(p0 + size_t(k) * kLatentF4);
            const float4 a1 = __ldg(p1 + size_t(k) * kLatentF4);
            const float wk = __ldg(w_row + k);
            acc.x = __fmaf_rn(__fadd_rn(a0.x, a1.x), wk, acc.x);
            acc.y = __fmaf_rn(__fadd_rn(a0.y, a1.y), wk, acc.y);
            acc.z = __fmaf_rn(__fadd_rn(a0.z, a1.z), wk, acc.z);
            acc.w = __fmaf_rn(__fadd_rn(a0.w, a1.w), wk, acc.w);
        }
        sh_u2[c_f4] = make_uint2(
                hy4_gemv::pack_bf16_pair(acc.x, acc.y),
                hy4_gemv::pack_bf16_pair(acc.z, acc.w));
    }

    // Issue initial w_post HBM prefetch before the single CTA barrier.
    const uint4* wp = reinterpret_cast<const uint4*>(w_post + size_t(out_col) * kLatent) + lane;
    const uint4* ws = reinterpret_cast<const uint4*>(w_sdown + size_t(out_col) * kLatent) + lane;
    const uint4* sp = reinterpret_cast<const uint4*>(shared + size_t(row) * kLatent) + lane;
    const uint4* rp = sh_routed + lane;

    uint4 wp_cur = ld_global_cs_u4(wp);
    __syncthreads();

    // Phase 2: Interleaved w_post + w_sdown .cs LDG.E.EF.128 GEMV (0 K-loop barriers).
    float r0 = 0.0f, r1 = 0.0f;
    float s0 = 0.0f, s1 = 0.0f;
    #pragma unroll 1
    for (int step = 0; step < (kLatentVecs >> 5) - 1; ++step) {
        const uint4 ws_cur = ld_global_cs_u4(ws);
        ws += 32;
        const uint4 xr = *rp;
        rp += 32;
        hy4_gemv::dot8_bf16_fp32(xr, wp_cur, r0, r1);

        wp += 32;
        wp_cur = ld_global_cs_u4(wp);
        const uint4 xs = __ldg(sp);
        sp += 32;
        hy4_gemv::dot8_bf16_fp32(xs, ws_cur, s0, s1);
    }
    {
        const uint4 ws_cur = ld_global_cs_u4(ws);
        const uint4 xr = *rp;
        hy4_gemv::dot8_bf16_fp32(xr, wp_cur, r0, r1);
        const uint4 xs = __ldg(sp);
        hy4_gemv::dot8_bf16_fp32(xs, ws_cur, s0, s1);
    }

    const float r_sum = hy4_gemv::warp_reduce_sum(r0 + r1);
    const float s_sum = hy4_gemv::warp_reduce_sum(s0 + s1);
    if (lane == 0) {
        const __nv_bfloat16 lhs = __float2bfloat16_rn(r_sum);
        const __nv_bfloat16 rhs = __float2bfloat16_rn(s_sum);
        joined[size_t(row) * kHidden + out_col] = __bfloat16_as_ushort(__hadd(lhs, rhs));
    }
}

// 16. Wave N16-C: Fused M=1 MLA q_a_proj + kv_a_proj BF16 -> BF16 GEMV (K % 8 == 0).
//     4 rows/CTA (1 warp/row), 0 smem, 0 barriers, <= 40 regs (12+ CTAs/SM),
//     2-in-flight .cs LDG.E.EF.128 weight prefetch + L1-cached x via __ldg.
//     For Hy4 (n_qa=1024, n_kva=576, k=3072): 400 CTAs -> 100% single wave on 74 SMs,
//     eliminating 42 launches/tok and reading x[3072] once into SM L1.
// Grid: (ceil((n_qa + n_kva) / 4), 1, 1), Block: 128
extern "C" __global__ __launch_bounds__(kThreads, 12) void hy4_mla_qa_kva_gemv_m1_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w_qa,
        const uint16_t* __restrict__ w_kva,
        uint16_t* __restrict__ y_qa,
        uint16_t* __restrict__ y_kva,
        int n_qa,
        int n_kva,
        int k) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarps + warp;
    const int total_n = n_qa + n_kva;
    if (row >= total_n) return;

    const bool is_kva = (row >= n_qa);
    const int local_row = is_kva ? (row - n_qa) : row;
    const uint16_t* w_mat = is_kva ? w_kva : w_qa;
    uint16_t* y_dst = is_kva ? (y_kva + local_row) : (y_qa + local_row);

    const int k_vecs = k >> 3;
    float s0 = 0.0f;
    float s1 = 0.0f;

    if (lane < k_vecs) {
        const uint4* wp = reinterpret_cast<const uint4*>(w_mat + size_t(local_row) * k) + lane;
        const uint4* xp = reinterpret_cast<const uint4*>(x) + lane;
        int rem = k_vecs - lane;

        uint4 w0 = ld_global_cs_u4(wp);
        if (rem > 32) {
            uint4 w1 = ld_global_cs_u4(wp + 32);
            wp += 64;
            #pragma unroll 1
            while (rem > 64) {
                const uint4 xv = __ldg(xp);
                xp += 32;
                const uint4 w2 = ld_global_cs_u4(wp);
                wp += 32;
                hy4_gemv::dot8_bf16_fp32(xv, w0, s0, s1);
                w0 = w1;
                w1 = w2;
                rem -= 32;
            }
            hy4_gemv::dot8_bf16_fp32(__ldg(xp), w0, s0, s1);
            hy4_gemv::dot8_bf16_fp32(__ldg(xp + 32), w1, s0, s1);
        } else {
            hy4_gemv::dot8_bf16_fp32(__ldg(xp), w0, s0, s1);
        }
    }

    const float sum = hy4_gemv::warp_reduce_sum(s0 + s1);
    if (lane == 0) {
        *y_dst = __bfloat16_as_ushort(__float2bfloat16_rn(sum));
    }
}

// 17. Wave N16-C: Ultra-fast 256-thread bitonic Top-16 of 512 MoE router (bit-exact match
//     to hy4_router_top16 and hy4_router_top16_fast).
//     - 256 threads (8 warps, 2 experts/thread -> 2x faster sigmoid + coalesced float2 LDG.E.64).
//     - Stage 1 (0 barriers): each warp runs an interleaved 64 -> 16 register bitonic top-16
//       network (depth 20 vs 80 serial shuffles), storing even warps descending and odd warps
//       ascending into 1 KiB bank-conflict-free smem.
//     - Single __syncthreads() (BAR.SYNC = 1 total).
//     - Stage 2 (Warp 0, 0 barriers): 0-shuffle pairwise max cuts 128 -> 64, followed by a
//       14-step bitonic network to exact descending global Top-16, exact rank 0..15 XOR
//       butterfly sigmoid normalization, and ascending expert-id output write.
//     - Fully inlined (0 CALL.REL.NOINC), <= 48 regs, 0 spills.
// Grid: (rows, 1, 1), Block: 256
extern "C" __global__ __launch_bounds__(kRouterV2Threads, 4) void hy4_router_top16_v2_fast(
        const float* __restrict__ logits,
        const float* __restrict__ bias,
        int* __restrict__ ids,
        float* __restrict__ weights) {
    __shared__ __align__(8) float sh_scores[kExperts];                         // 2,048 B
    __shared__ __align__(16) uint64_t sh_cand[kRouterV2Warps][kRouterTopK];    // 1,024 B

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e0 = tid << 1;

    const float2 lv = __ldg(
            reinterpret_cast<const float2*>(logits + size_t(blockIdx.x) * kExperts) + tid);
    const float2 bv = __ldg(reinterpret_cast<const float2*>(bias) + tid);

    const float s0 = 1.f / (1.f + expf(-lv.x));
    const float s1 = 1.f / (1.f + expf(-lv.y));

    reinterpret_cast<float2*>(sh_scores)[tid] = make_float2(s0, s1);

    uint64_t a = pack_router_key(s0 + bv.x, e0);
    uint64_t b = pack_router_key(s1 + bv.y, e0 + 1);

    // Stage 1: Each warp sorts a[0..31] and b[0..31] into 16-desc || 16-asc bitonic sequences
    // with 2x ILP, collapses each 32 -> top-16, and merges into this warp's sorted Top-16.
    const bool half_asc = (lane & 16) != 0;

    // Size 2
    const bool dir2 = ((lane & 2) != 0) ^ half_asc;
    a = bitonic_cas_u64(a, 1, dir2);
    b = bitonic_cas_u64(b, 1, dir2);

    // Size 4
    const bool dir4 = ((lane & 4) != 0) ^ half_asc;
    a = bitonic_cas_u64(a, 2, dir4);
    b = bitonic_cas_u64(b, 2, dir4);
    a = bitonic_cas_u64(a, 1, dir4);
    b = bitonic_cas_u64(b, 1, dir4);

    // Size 8
    const bool dir8 = ((lane & 8) != 0) ^ half_asc;
    a = bitonic_cas_u64(a, 4, dir8);
    b = bitonic_cas_u64(b, 4, dir8);
    a = bitonic_cas_u64(a, 2, dir8);
    b = bitonic_cas_u64(b, 2, dir8);
    a = bitonic_cas_u64(a, 1, dir8);
    b = bitonic_cas_u64(b, 1, dir8);

    // Size 16: lanes 0..15 descending, lanes 16..31 ascending.
    bitonic_clean16_pair_u64(a, b, half_asc);

    // Collapse a (32 -> bitonic top-16 in lanes 0..15) and b (32 -> bitonic top-16 in 16..31).
    const uint64_t a_other = shfl_xor_u64(0xffffffffu, a, 16);
    const uint64_t b_other = shfl_xor_u64(0xffffffffu, b, 16);
    const uint64_t a_max = (a > a_other) ? a : a_other;
    const uint64_t b_max = (b > b_other) ? b : b_other;
    uint64_t v = half_asc ? b_max : a_max;

    // Sort top-16(a) descending in 0..15 and top-16(b) ascending in 16..31 -> 32-elem bitonic.
    v = bitonic_clean16_u64(v, half_asc);

    // Collapse 32 -> bitonic top-16 of all 64 warp experts in lanes 0..15.
    const uint64_t v_other = shfl_xor_u64(0xffffffffu, v, 16);
    v = (v > v_other) ? v : v_other;

    // Even warps sort descending, odd warps sort ascending so pairs form 32-elem bitonic runs!
    v = bitonic_clean16_u64(v, (warp & 1) != 0);
    if (lane < kRouterTopK) {
        sh_cand[warp][lane] = v;
    }

    __syncthreads();

    // Stage 2: Warp 0 merges all 8 x 16 = 128 candidates -> exact descending global Top-16.
    if (warp == 0) {
        const int i = lane & 15;
        const int pair_x = half_asc ? 2 : 0;
        const int pair_y = half_asc ? 6 : 4;

        // 128 -> 64 with ZERO shuffles (even warp desc paired with odd warp asc!).
        const uint64_t x0 = sh_cand[pair_x][i];
        const uint64_t x1 = sh_cand[pair_x + 1][i];
        uint64_t x = (x0 > x1) ? x0 : x1;

        const uint64_t y0 = sh_cand[pair_y][i];
        const uint64_t y1 = sh_cand[pair_y + 1][i];
        uint64_t y = (y0 > y1) ? y0 : y1;

        // Clean 4 bitonic 16-elem runs into two 32-elem bitonic sequences (x and y) with 2x ILP.
        bitonic_clean16_pair_u64(x, y, half_asc);

        // Collapse 64 -> 32 (lanes 0..15: top-16 of W0..3, lanes 16..31: top-16 of W4..7).
        const uint64_t x_other = shfl_xor_u64(0xffffffffu, x, 16);
        const uint64_t y_other = shfl_xor_u64(0xffffffffu, y, 16);
        const uint64_t x_max = (x > x_other) ? x : x_other;
        const uint64_t y_max = (y > y_other) ? y : y_other;
        uint64_t z = half_asc ? y_max : x_max;

        // Clean into 32-elem bitonic, collapse 32 -> 16, clean into exact descending Top-16.
        z = bitonic_clean16_u64(z, half_asc);
        const uint64_t z_other = shfl_xor_u64(0xffffffffu, z, 16);
        z = (z > z_other) ? z : z_other;
        z = bitonic_clean16_u64(z, false);

        // Epilogue (lanes 0..15 in exact descending key rank 0..15 order).
        int* sh_sel = reinterpret_cast<int*>(&sh_cand[0][0]);
        if (lane < kRouterTopK) {
            const int e = kExperts - int(uint32_t(z));
            sh_sel[lane] = e;
            __syncwarp(0xffffu);

            const int4* sv = reinterpret_cast<const int4*>(sh_sel);
            const int4 v0 = sv[0];
            const int4 v1 = sv[1];
            const int4 v2 = sv[2];
            const int4 v3 = sv[3];
            const int slot =
                    (v0.x < e) + (v0.y < e) + (v0.z < e) + (v0.w < e) +
                    (v1.x < e) + (v1.y < e) + (v1.z < e) + (v1.w < e) +
                    (v2.x < e) + (v2.y < e) + (v2.z < e) + (v2.w < e) +
                    (v3.x < e) + (v3.y < e) + (v3.z < e) + (v3.w < e);

            const float s = sh_scores[e];
            float sum = s;
            #pragma unroll
            for (int step = 8; step > 0; step >>= 1) {
                sum += __shfl_xor_sync(0xffffu, sum, step, 16);
            }
            const int pos = blockIdx.x * kRouterTopK + slot;
            ids[pos] = e;
            weights[pos] = (s / (sum + 1.e-20f)) * kRouterRouteScale;
        }
    }
}
