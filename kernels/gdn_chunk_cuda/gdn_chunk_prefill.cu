// SPDX-License-Identifier: Apache-2.0
// Raw SM80 CUDA BF16 Tensor-Core Chunk-64 WY Gated Delta Rule (GDN) prefill
// kernels (Wave Q8b, `gdn_chunk_cuda`).
//
// Two entry points in one SM80 cubin (`gdn_chunk_prefill.cubin`):
//   1. `gdn_chunk64_wy_prep_cuda`: fully parallel across all chunks and value
//      heads. Computes cumulative log-decay `g_cum` in FP32, builds strictly
//      lower-triangular `A = tril(beta * exp(g_cum[i] - g_cum[j]) * (K @ K^T), -1)`
//      via SM80 BF16 Tensor Cores (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
//      + `ldmatrix.x4`), inverts `T = (I + A)^{-1}` IN-PLACE in exact FP32 via
//      2-level block forward substitution (four 16x16 -> two 32x32 -> 64x64),
//      and produces BF16 WY factors `W = T_inv @ (beta * exp(g_cum) * K)` and
//      `U = T_inv @ (beta * V)` via SM80 BF16 Tensor Cores (`ldmatrix.x4` +
//      `ldmatrix.x4.trans`).
//      Grid: (max_chunks, N * 48, 1), Block: (128, 1, 1) (4 warps).
//      Static smem: 25,360 B (<= 32 KiB -> 3 CTAs/SM), 0 B dynamic smem,
//      0 B spills/stack.
//
//   2. `gdn_chunk64_state_scan_cuda`: inter-chunk BF16 Tensor-Core recurrence
//      and output across `BV = 32` value-row tiles (`4` CTAs per sequence-head
//      -> `192` CTAs for `N = 1`, `3` CTAs/SM on 74-SM GA100 CMP 170HX).
//      Keeps `H_tile[32, 128]` in FP32 XOR-swizzled shared memory (16 KiB)
//      across all chunks (converted to BF16 in registers on the fly for MMA,
//      updated in exact FP32 via `fmaf`), reads BF16 `w`/`u` with vectorized
//      128-bit `uint4` loads, executes all chunk GEMMs via SM80 BF16
//      `mma.m16n8k16` (`200 TF` peak) + `ldmatrix.x4` / `ldmatrix.x4.trans`,
//      emits BF16 `o`, and writes final state `ht` once per sequence (matching
//      `gdn_prefill_warp` `FINAL_STATE_ONLY=true`).
//      Grid: (4, N * 48, 1), Block: (128, 1, 1) (4 warps).
//      Static smem: 29,440 B (<= 32 KiB -> 3 CTAs/SM), 0 B dynamic smem,
//      0 B spills/stack.
//
// Fixed Qwen 3.8 Flash Next GDN dimensions:
//   H = 16, HV = 48 (GROUP = 3), K = 128, V = 128, CHUNK = 64, BV = 32,
//   INDICES_SEQ_STRIDE = 5.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int GDN_H = 16;
constexpr int GDN_HV = 48;
constexpr int GDN_GROUP = GDN_HV / GDN_H;  // 3
constexpr int GDN_K = 128;
constexpr int GDN_V = 128;
constexpr int GDN_CHUNK = 64;
constexpr int GDN_BV = 32;
constexpr int GDN_BK = 32;
constexpr int GDN_BK_W = 64;
constexpr int GDN_BD = 64;
constexpr int GDN_V_TILES = GDN_V / GDN_BV;  // 4
constexpr int NUM_WARPS = 4;
constexpr int BLOCK_THREADS = NUM_WARPS * 32;  // 128
constexpr int64_t GDN_HEAD_STATE_STRIDE = static_cast<int64_t>(GDN_V) * GDN_K;
constexpr int64_t GDN_STATE_STRIDE = static_cast<int64_t>(GDN_HV) * GDN_HEAD_STATE_STRIDE;
constexpr int64_t GDN_INDICES_SEQ_STRIDE = 5;

// Bank-conflict-free 32-bit XOR swizzle for FP32 tiles of width 64 or 128.
// Mask is in {0, 4, 8, 12, 16, 20, 24, 28} (always 4-float / 16-byte aligned),
// preserving contiguous float4 and float2 vector accesses with 0 bank conflicts
// on float4 load/store and 2-phase float2 (LDS.64/STS.64) H reads/updates.
__device__ __forceinline__ int swz_col_f32(int r, int c) {
    return c ^ (((r & 3) << 3) | (r & 4));
}

__device__ __forceinline__ int swz64_f32(int r, int c) {
    return r * 64 + swz_col_f32(r, c);
}

__device__ __forceinline__ int swz128_f32(int r, int c) {
    return r * 128 + swz_col_f32(r, c);
}

// Bank-conflict-free 16-byte (8-BF16 chunk) XOR swizzles for BF16 tiles.
// Zero bank conflicts on uint4 (128-bit) loads/stores, bf16x2 MMA epilogue
// stores, ldmatrix.x4, and ldmatrix.x4.trans across widths 32, 64, and 128.
__device__ __forceinline__ int swz32_bf16_c8(int r, int c8) {
    return c8 ^ ((r >> 1) & 3);
}

__device__ __forceinline__ int swz64_bf16_c8(int r, int c8) {
    return c8 ^ (r & 7);
}

__device__ __forceinline__ int swz128_bf16_c8(int r, int c8) {
    return c8 ^ (r & 7);
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint4 pack_f32x8_to_bf16x8(float4 f0, float4 f1) {
    return make_uint4(
        pack_bf16x2(f0.x, f0.y),
        pack_bf16x2(f0.z, f0.w),
        pack_bf16x2(f1.x, f1.y),
        pack_bf16x2(f1.z, f1.w)
    );
}

__device__ __forceinline__ uint32_t scale_bf16x2_f32(uint32_t a, float2 s) {
    const float2 av = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    return pack_bf16x2(av.x * s.x, av.y * s.y);
}

__device__ __forceinline__ uint4 load_scaled_bf16x8(const __nv_bfloat16* ptr, float scale) {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    const float2 s = make_float2(scale, scale);
    return make_uint4(
        scale_bf16x2_f32(raw.x, s),
        scale_bf16x2_f32(raw.y, s),
        scale_bf16x2_f32(raw.z, s),
        scale_bf16x2_f32(raw.w, s)
    );
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
        : "memory"
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
        : "memory"
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
    );
}

struct alignas(16) Stage1Smem {
    union {
        float T[GDN_CHUNK * GDN_CHUNK];              // 16,384 B (exact FP32 A -> in-place T_inv)
        __nv_bfloat16 K_bf16[GDN_CHUNK * GDN_K];     // 16,384 B (full 64x128 K tile for K @ K^T)
        __nv_bfloat16 B_full[GDN_CHUNK * GDN_K];     // 16,384 B (full 64x128 scaled K/V for W/U)
    } main;
    __nv_bfloat16 T_bf16[GDN_CHUNK * GDN_CHUNK];     //  8,192 B (64x64 BF16 T_inv for Phase 1.4)
    float g_cum[GDN_CHUNK];                          //    256 B
    float beta[GDN_CHUNK];                           //    256 B
    float beta_exp_g[GDN_CHUNK];                     //    256 B
    float half_sum;                                  //      4 B
};  // 25,360 B <= 32,768 B (3 CTAs/SM)

struct alignas(16) Stage2Smem {
    float H[GDN_BV * GDN_K];                         // 16,384 B (persistent FP32 H_tile[32, 128])
    __nv_bfloat16 Vnew[GDN_CHUNK * GDN_BV];          //  4,096 B (64x32 BF16)
    union {
        __nv_bfloat16 W[GDN_CHUNK * GDN_BK_W];       //  8,192 B (64x64 BF16 W slice)
        struct {
            __nv_bfloat16 Q[GDN_CHUNK * GDN_BK];     //  4,096 B (64x32 BF16 Q slice)
            __nv_bfloat16 K[GDN_CHUNK * GDN_BK];     //  4,096 B (64x32 BF16 K slice)
        } qk;
        __nv_bfloat16 P[GDN_CHUNK * GDN_CHUNK];      //  8,192 B (64x64 BF16 causal P)
    } work;
    float g_cum[GDN_CHUNK];                          //    256 B
    float exp_g[GDN_CHUNK];                          //    256 B
    float exp_tail[GDN_CHUNK];                       //    256 B
};  // 29,440 B <= 32,768 B (3 CTAs/SM)

static_assert(sizeof(Stage1Smem) <= 32 * 1024, "Stage1Smem must fit in 32 KiB for 3 CTAs/SM");
static_assert(sizeof(Stage2Smem) <= 32 * 1024, "Stage2Smem must fit in 32 KiB for 3 CTAs/SM");

}  // namespace

// Stage 1: Chunk-64 WY preparation (fully parallel across chunks and value heads).
// Grid: (max_chunks, N * 48, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 3)
void gdn_chunk64_wy_prep_cuda(
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ w_out,
    __nv_bfloat16* __restrict__ u_out,
    float* __restrict__ g_cum_out,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ ssm_state_indices,
    const int32_t* __restrict__ num_accepted_tokens,
    int64_t N,
    int64_t T
) {
    (void)T;
    const int64_t chunk_idx = static_cast<int64_t>(blockIdx.x);
    const int i_nh = static_cast<int>(blockIdx.y);
    const int i_n = i_nh / GDN_HV;
    const int i_hv = i_nh % GDN_HV;
    const int i_h = i_hv / GDN_GROUP;

    if (static_cast<int64_t>(i_n) >= N) {
        return;
    }

    const int64_t bos = static_cast<int64_t>(cu_seqlens[i_n]);
    const int64_t eos = static_cast<int64_t>(cu_seqlens[i_n + 1]);
    const int64_t seq_len = eos - bos;
    const int64_t t_start = bos + chunk_idx * GDN_CHUNK;
    if (seq_len <= 0 || t_start >= eos) {
        return;
    }

    const int64_t init_tok = static_cast<int64_t>(num_accepted_tokens[i_n]) - 1;
    if (init_tok < 0 || init_tok >= GDN_INDICES_SEQ_STRIDE) {
        return;
    }
    const int64_t state_idx = static_cast<int64_t>(
        ssm_state_indices[static_cast<int64_t>(i_n) * GDN_INDICES_SEQ_STRIDE + init_tok]);
    if (state_idx <= 0) {
        return;
    }

    const int L = static_cast<int>((eos - t_start) < GDN_CHUNK ? (eos - t_start) : GDN_CHUNK);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid_in_g = lane & 3;
    const int ld_mat = lane >> 3;
    const int ld_row = lane & 7;
    const int row0 = warp_id * 16;
    const int r0 = row0 + group;
    const int r1 = row0 + group + 8;

    __shared__ Stage1Smem smem;

    // Phase 1.1: Load decay/beta and compute inclusive prefix sum g_cum[0..63] in FP32.
    if (tid < GDN_CHUNK) {
        const float dec_val = (tid < L) ? decay[(t_start + tid) * GDN_HV + i_hv] : 1.0f;
        const float bet_val = (tid < L) ? beta[(t_start + tid) * GDN_HV + i_hv] : 0.0f;
        float val = (tid < L) ? fminf(logf(fmaxf(dec_val, 1e-38f)), 0.0f) : 0.0f;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const float up = __shfl_up_sync(0xffffffffu, val, offset);
            if (lane >= offset) {
                val += up;
            }
        }
        if (tid == 31) {
            smem.half_sum = val;
        }
        smem.g_cum[tid] = val;
        smem.beta[tid] = bet_val;
    }
    __syncthreads();

    if (tid < GDN_CHUNK) {
        float gc = smem.g_cum[tid];
        if (tid >= 32) {
            gc += smem.half_sum;
            smem.g_cum[tid] = gc;
        }
        const float bet_val = smem.beta[tid];
        smem.beta_exp_g[tid] = (tid < L) ? (bet_val * expf(gc)) : 0.0f;
        if (tid < L) {
            g_cum_out[(t_start + tid) * GDN_HV + i_hv] = gc;
        }
    }

    // Phase 1.2: Load full K[64, 128] into smem.main.K_bf16 (16 KiB), compute
    // K @ K^T via SM80 BF16 MMA (m16n8k16 + ldmatrix.x4), and materialize strictly
    // lower-triangular FP32 A into smem.main.T.
    {
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = iter * BLOCK_THREADS + tid;  // 0..1023
            const int r = idx >> 4;                      // 0..63
            const int c8 = idx & 15;                     // 0..15
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r < L) {
                const float* src = k + ((t_start + r) * GDN_H + i_h) * GDN_K + c8 * 8;
                const float4 f0 = *reinterpret_cast<const float4*>(src);
                const float4 f1 = *reinterpret_cast<const float4*>(src + 4);
                val = pack_f32x8_to_bf16x8(f0, f1);
            }
            *reinterpret_cast<uint4*>(
                &smem.main.K_bf16[r * GDN_K + swz128_bf16_c8(r, c8) * 8]) = val;
        }
        __syncthreads();

        float kk_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            kk_acc[nt][0] = 0.0f;
            kk_acc[nt][1] = 0.0f;
            kk_acc[nt][2] = 0.0f;
            kk_acc[nt][3] = 0.0f;
        }

        const int a_row = row0 + (ld_mat & 1) * 8 + ld_row;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int k_c8_base = kt * 2;
            const int a_c8 = k_c8_base + (ld_mat >> 1);
            uint32_t a_frag[4];
            ldmatrix_x4(
                a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                smem_u32(&smem.main.K_bf16[a_row * GDN_K + swz128_bf16_c8(a_row, a_c8) * 8])
            );

            const int b_c8 = k_c8_base + (ld_mat & 1);
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                if (np <= warp_id) {
                    const int b_row = np * 16 + (ld_mat >> 1) * 8 + ld_row;
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    ldmatrix_x4(
                        b0_0, b1_0, b0_1, b1_1,
                        smem_u32(&smem.main.K_bf16[b_row * GDN_K + swz128_bf16_c8(b_row, b_c8) * 8])
                    );
                    mma_m16n8k16_bf16(kk_acc[np * 2 + 0], a_frag, b0_0, b1_0);
                    mma_m16n8k16_bf16(kk_acc[np * 2 + 1], a_frag, b0_1, b1_1);
                }
            }
        }
        // Wait until all warps finish reading smem.main.K_bf16 before writing smem.main.T.
        __syncthreads();

        const int max_nt = (warp_id + 1) * 2;
        const float b_r0 = smem.beta[r0];
        const float b_r1 = smem.beta[r1];
        const float g_r0 = smem.g_cum[r0];
        const float g_r1 = smem.g_cum[r1];

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = nt * 8 + tid_in_g * 2;
            const int c1 = c0 + 1;
            float a00 = 0.0f;
            float a01 = 0.0f;
            float a10 = 0.0f;
            float a11 = 0.0f;
            if (nt < max_nt) {
                const float g_c0 = smem.g_cum[c0];
                const float g_c1 = smem.g_cum[c1];
                if (r0 < L && r0 > c0) {
                    a00 = b_r0 * expf(g_r0 - g_c0) * kk_acc[nt][0];
                }
                if (r0 < L && r0 > c1) {
                    a01 = b_r0 * expf(g_r0 - g_c1) * kk_acc[nt][1];
                }
                if (r1 < L && r1 > c0) {
                    a10 = b_r1 * expf(g_r1 - g_c0) * kk_acc[nt][2];
                }
                if (r1 < L && r1 > c1) {
                    a11 = b_r1 * expf(g_r1 - g_c1) * kk_acc[nt][3];
                }
            }
            *reinterpret_cast<float2*>(&smem.main.T[swz64_f32(r0, c0)]) = make_float2(a00, a01);
            *reinterpret_cast<float2*>(&smem.main.T[swz64_f32(r1, c0)]) = make_float2(a10, a11);
        }
        __syncthreads();
    }

    // Phase 1.3: Exact IN-PLACE FP32 inversion T = (I + A)^{-1} inside smem.main.T
    // via recursive 2-level block forward substitution (4x16 -> 2x32 -> 64x64).
    // Step 1.3a: Invert the four 16x16 diagonal blocks in-place (1 warp per block).
    {
        const int blk_base = warp_id * 16;
        const int col = lane & 15;
        const int half = lane >> 4;
        if (half == 0) {
            smem.main.T[swz64_f32(blk_base + col, blk_base + col)] = 1.0f;
        }
        __syncwarp();

        for (int r = 1; r < 16; ++r) {
            float sum = 0.0f;
            if (r > col) {
                for (int m = col + half; m < r; m += 2) {
                    sum = fmaf(
                        smem.main.T[swz64_f32(blk_base + r, blk_base + m)],
                        smem.main.T[swz64_f32(blk_base + m, blk_base + col)],
                        sum
                    );
                }
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 16);
            // All lanes must complete reads of row r before row r is overwritten in-place.
            __syncwarp();
            if (half == 0 && r > col) {
                smem.main.T[swz64_f32(blk_base + r, blk_base + col)] = -sum;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // Step 1.3b: Merge pairs of 16x16 blocks into two 32x32 inverses in-place:
    //   T_10 = -T_11 * (A_10 * T_00), T_32 = -T_33 * (A_32 * T_22)
    // A_10 and A_32 remain untouched in smem.main.T; store temporaries B_10/B_32
    // in the unused upper-right quadrant T[0..31, 32..47].
    for (int idx = tid; idx < 512; idx += BLOCK_THREADS) {
        const int pair = idx >> 8;
        const int r = (idx >> 4) & 15;
        const int c = idx & 15;
        const int rb = pair * 32 + 16;
        const int cb = pair * 32;
        float sum = smem.main.T[swz64_f32(rb + r, cb + c)];
        for (int m = c + 1; m < 16; ++m) {
            sum = fmaf(
                smem.main.T[swz64_f32(rb + r, cb + m)],
                smem.main.T[swz64_f32(cb + m, cb + c)],
                sum
            );
        }
        smem.main.T[swz64_f32(pair * 16 + r, 32 + c)] = sum;
    }
    __syncthreads();

    for (int idx = tid; idx < 512; idx += BLOCK_THREADS) {
        const int pair = idx >> 8;
        const int r = (idx >> 4) & 15;
        const int c = idx & 15;
        const int rb = pair * 32 + 16;
        const int cb = pair * 32;
        float sum = smem.main.T[swz64_f32(pair * 16 + r, 32 + c)];
        for (int m = 0; m < r; ++m) {
            sum = fmaf(
                smem.main.T[swz64_f32(rb + r, rb + m)],
                smem.main.T[swz64_f32(pair * 16 + m, 32 + c)],
                sum
            );
        }
        smem.main.T[swz64_f32(rb + r, cb + c)] = -sum;
    }
    __syncthreads();

    // Step 1.3c: Merge the two 32x32 inverses into the full 64x64 inverse in-place:
    //   T_BL = -T_BR * (A_BL * T_TL)
    // A_BL remains untouched in T[32..63, 0..31]; store B_BL in T[0..31, 32..63].
    for (int idx = tid; idx < 1024; idx += BLOCK_THREADS) {
        const int r = idx >> 5;
        const int c = idx & 31;
        float sum = smem.main.T[swz64_f32(32 + r, c)];
        for (int m = c + 1; m < 32; ++m) {
            sum = fmaf(
                smem.main.T[swz64_f32(32 + r, m)],
                smem.main.T[swz64_f32(m, c)],
                sum
            );
        }
        smem.main.T[swz64_f32(r, 32 + c)] = sum;
    }
    __syncthreads();

    for (int idx = tid; idx < 1024; idx += BLOCK_THREADS) {
        const int r = idx >> 5;
        const int c = idx & 31;
        float sum = smem.main.T[swz64_f32(r, 32 + c)];
        for (int m = 0; m < r; ++m) {
            sum = fmaf(
                smem.main.T[swz64_f32(32 + r, 32 + m)],
                smem.main.T[swz64_f32(m, 32 + c)],
                sum
            );
        }
        smem.main.T[swz64_f32(32 + r, c)] = -sum;
    }
    __syncthreads();

    // Convert finalized FP32 T_inv into swizzled BF16 smem.T_bf16 (zeroing the
    // scratch upper-right quadrant r < 32, c >= 32 on the fly).
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int idx = iter * BLOCK_THREADS + tid;  // 0..511
        const int r = idx >> 3;                      // 0..63
        const int c8 = idx & 7;                      // 0..7
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (!(r < 32 && c8 >= 4)) {
            const float4 f0 = *reinterpret_cast<const float4*>(&smem.main.T[swz64_f32(r, c8 * 8)]);
            const float4 f1 = *reinterpret_cast<const float4*>(&smem.main.T[swz64_f32(r, c8 * 8 + 4)]);
            val = pack_f32x8_to_bf16x8(f0, f1);
        }
        *reinterpret_cast<uint4*>(
            &smem.T_bf16[r * GDN_CHUNK + swz64_bf16_c8(r, c8) * 8]) = val;
    }
    __syncthreads();

    // Phase 1.4a: Compute W = T_inv @ (beta * exp(g_cum) * K) and write BF16 w_out.
    // Load all 64x128 scaled K into smem.main.B_full in one pass, then emit two
    // 64-col tiles via ldmatrix.x4 / ldmatrix.x4.trans + mma.m16n8k16.
    const int a_row = row0 + (ld_mat & 1) * 8 + ld_row;
    {
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = iter * BLOCK_THREADS + tid;  // 0..1023
            const int r = idx >> 4;                      // 0..63
            const int c8 = idx & 15;                     // 0..15
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r < L) {
                const float scale = smem.beta_exp_g[r];
                const float* src = k + ((t_start + r) * GDN_H + i_h) * GDN_K + c8 * 8;
                float4 f0 = *reinterpret_cast<const float4*>(src);
                float4 f1 = *reinterpret_cast<const float4*>(src + 4);
                f0.x *= scale; f0.y *= scale; f0.z *= scale; f0.w *= scale;
                f1.x *= scale; f1.y *= scale; f1.z *= scale; f1.w *= scale;
                val = pack_f32x8_to_bf16x8(f0, f1);
            }
            *reinterpret_cast<uint4*>(
                &smem.main.B_full[r * GDN_K + swz128_bf16_c8(r, c8) * 8]) = val;
        }
        __syncthreads();

        #pragma unroll
        for (int d0 = 0; d0 < GDN_K; d0 += GDN_BD) {
            float w_acc[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                w_acc[nt][0] = 0.0f;
                w_acc[nt][1] = 0.0f;
                w_acc[nt][2] = 0.0f;
                w_acc[nt][3] = 0.0f;
            }

            for (int kt = 0; kt <= warp_id; ++kt) {
                const int a_c8 = kt * 2 + (ld_mat >> 1);
                uint32_t a_frag[4];
                ldmatrix_x4(
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    smem_u32(&smem.T_bf16[a_row * GDN_CHUNK + swz64_bf16_c8(a_row, a_c8) * 8])
                );

                const int b_row = kt * 16 + (ld_mat & 1) * 8 + ld_row;
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    const int b_c8 = (d0 >> 3) + np * 2 + (ld_mat >> 1);
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    ldmatrix_x4_trans(
                        b0_0, b1_0, b0_1, b1_1,
                        smem_u32(&smem.main.B_full[b_row * GDN_K + swz128_bf16_c8(b_row, b_c8) * 8])
                    );
                    mma_m16n8k16_bf16(w_acc[np * 2 + 0], a_frag, b0_0, b1_0);
                    mma_m16n8k16_bf16(w_acc[np * 2 + 1], a_frag, b0_1, b1_1);
                }
            }

            if (r0 < L) {
                __nv_bfloat16* dst0 = w_out + ((t_start + r0) * GDN_HV + i_hv) * GDN_K + d0;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int c0 = nt * 8 + tid_in_g * 2;
                    *reinterpret_cast<__nv_bfloat162*>(dst0 + c0) =
                        __floats2bfloat162_rn(w_acc[nt][0], w_acc[nt][1]);
                }
            }
            if (r1 < L) {
                __nv_bfloat16* dst1 = w_out + ((t_start + r1) * GDN_HV + i_hv) * GDN_K + d0;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int c0 = nt * 8 + tid_in_g * 2;
                    *reinterpret_cast<__nv_bfloat162*>(dst1 + c0) =
                        __floats2bfloat162_rn(w_acc[nt][2], w_acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

    // Phase 1.4b: Compute U = T_inv @ (beta * V) and write BF16 u_out.
    {
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = iter * BLOCK_THREADS + tid;  // 0..1023
            const int r = idx >> 4;                      // 0..63
            const int c8 = idx & 15;                     // 0..15
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r < L) {
                const float scale = smem.beta[r];
                const __nv_bfloat16* src = v + ((t_start + r) * GDN_HV + i_hv) * GDN_V + c8 * 8;
                val = load_scaled_bf16x8(src, scale);
            }
            *reinterpret_cast<uint4*>(
                &smem.main.B_full[r * GDN_V + swz128_bf16_c8(r, c8) * 8]) = val;
        }
        __syncthreads();

        #pragma unroll
        for (int d0 = 0; d0 < GDN_V; d0 += GDN_BD) {
            float u_acc[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                u_acc[nt][0] = 0.0f;
                u_acc[nt][1] = 0.0f;
                u_acc[nt][2] = 0.0f;
                u_acc[nt][3] = 0.0f;
            }

            for (int kt = 0; kt <= warp_id; ++kt) {
                const int a_c8 = kt * 2 + (ld_mat >> 1);
                uint32_t a_frag[4];
                ldmatrix_x4(
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    smem_u32(&smem.T_bf16[a_row * GDN_CHUNK + swz64_bf16_c8(a_row, a_c8) * 8])
                );

                const int b_row = kt * 16 + (ld_mat & 1) * 8 + ld_row;
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    const int b_c8 = (d0 >> 3) + np * 2 + (ld_mat >> 1);
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    ldmatrix_x4_trans(
                        b0_0, b1_0, b0_1, b1_1,
                        smem_u32(&smem.main.B_full[b_row * GDN_V + swz128_bf16_c8(b_row, b_c8) * 8])
                    );
                    mma_m16n8k16_bf16(u_acc[np * 2 + 0], a_frag, b0_0, b1_0);
                    mma_m16n8k16_bf16(u_acc[np * 2 + 1], a_frag, b0_1, b1_1);
                }
            }

            if (r0 < L) {
                __nv_bfloat16* dst0 = u_out + ((t_start + r0) * GDN_HV + i_hv) * GDN_V + d0;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int c0 = nt * 8 + tid_in_g * 2;
                    *reinterpret_cast<__nv_bfloat162*>(dst0 + c0) =
                        __floats2bfloat162_rn(u_acc[nt][0], u_acc[nt][1]);
                }
            }
            if (r1 < L) {
                __nv_bfloat16* dst1 = u_out + ((t_start + r1) * GDN_HV + i_hv) * GDN_V + d0;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int c0 = nt * 8 + tid_in_g * 2;
                    *reinterpret_cast<__nv_bfloat162*>(dst1 + c0) =
                        __floats2bfloat162_rn(u_acc[nt][2], u_acc[nt][3]);
                }
            }
        }
    }
}

// Stage 2: Inter-chunk BF16 Tensor-Core state scan and output.
// Grid: (4, N * 48, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 3)
void gdn_chunk64_state_scan_cuda(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ u,
    const float* __restrict__ g_cum,
    __nv_bfloat16* __restrict__ o,
    const float* h0,  // May alias ht; do NOT __restrict__.
    float* ht,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ ssm_state_indices,
    const int32_t* __restrict__ num_accepted_tokens,
    int64_t N,
    int64_t T
) {
    (void)T;
    const int v_tile = static_cast<int>(blockIdx.x);
    const int v0 = v_tile * GDN_BV;
    const int i_nh = static_cast<int>(blockIdx.y);
    const int i_n = i_nh / GDN_HV;
    const int i_hv = i_nh % GDN_HV;
    const int i_h = i_hv / GDN_GROUP;

    if (static_cast<int64_t>(i_n) >= N || v0 >= GDN_V) {
        return;
    }

    const int64_t bos = static_cast<int64_t>(cu_seqlens[i_n]);
    const int64_t eos = static_cast<int64_t>(cu_seqlens[i_n + 1]);
    const int64_t seq_len = eos - bos;
    if (seq_len <= 0) {
        return;
    }

    const int64_t init_tok = static_cast<int64_t>(num_accepted_tokens[i_n]) - 1;
    if (init_tok < 0 || init_tok >= GDN_INDICES_SEQ_STRIDE) {
        return;
    }
    const int64_t state_idx = static_cast<int64_t>(
        ssm_state_indices[static_cast<int64_t>(i_n) * GDN_INDICES_SEQ_STRIDE + init_tok]);
    if (state_idx <= 0) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid_in_g = lane & 3;
    const int ld_mat = lane >> 3;
    const int ld_row = lane & 7;
    const int row0 = warp_id * 16;
    const int r0 = row0 + group;
    const int r1 = row0 + group + 8;
    const int a_row = row0 + (ld_mat & 1) * 8 + ld_row;
    const int v_quad = (warp_id >> 1) * 16;
    const int k_quad = (warp_id & 1) * 16;
    const int max_p_nt = (warp_id + 1) * 2;

    __shared__ Stage2Smem smem;

    // Load initial FP32 state tile H[v0..v0+31, 0..127] into smem.H (1024 float4s).
    const int64_t head_v_off =
        static_cast<int64_t>(i_hv) * GDN_HEAD_STATE_STRIDE +
        static_cast<int64_t>(v0) * GDN_K;
    const float* h0_base = h0 + state_idx * GDN_STATE_STRIDE + head_v_off;

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        const int idx = iter * BLOCK_THREADS + tid;
        const int r = idx >> 5;          // 0..31
        const int c = (idx & 31) << 2;   // 0, 4, ..., 124
        *reinterpret_cast<float4*>(&smem.H[swz128_f32(r, c)]) =
            *reinterpret_cast<const float4*>(h0_base + static_cast<int64_t>(r) * GDN_K + c);
    }
    __syncthreads();

    for (int64_t chunk_start = 0; chunk_start < seq_len; chunk_start += GDN_CHUNK) {
        const int64_t t_start = bos + chunk_start;
        const int L = static_cast<int>((eos - t_start) < GDN_CHUNK ? (eos - t_start) : GDN_CHUNK);

        // Load chunk g_cum and precompute exp(g_cum) and exp(g_last - g_cum) in FP32.
        if (tid < GDN_CHUNK) {
            const float gc = (tid < L) ? g_cum[(t_start + tid) * GDN_HV + i_hv] : 0.0f;
            smem.g_cum[tid] = gc;
            smem.exp_g[tid] = (tid < L) ? expf(gc) : 0.0f;
        }
        __syncthreads();

        const float g_last = smem.g_cum[L - 1];
        const float exp_last = expf(g_last);
        if (tid < GDN_CHUNK) {
            smem.exp_tail[tid] = (tid < L) ? expf(g_last - smem.g_cum[tid]) : 0.0f;
        }

        // Sub-step 2.1: Compute V_new[64, 32] = U[64, 32] - W[64, 128] @ H^T.
        // Streams BF16 W in 2 slices of BK_W = 64 via vectorized uint4 loads,
        // ldmatrix.x4 on W, conflict-free float2 + cvt.rn.bf16x2 on FP32 H.
        {
            float wh_acc[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                wh_acc[nt][0] = 0.0f;
                wh_acc[nt][1] = 0.0f;
                wh_acc[nt][2] = 0.0f;
                wh_acc[nt][3] = 0.0f;
            }

            #pragma unroll
            for (int k0 = 0; k0 < GDN_K; k0 += GDN_BK_W) {
                #pragma unroll
                for (int iter = 0; iter < 4; ++iter) {
                    const int idx = iter * BLOCK_THREADS + tid;  // 0..511
                    const int r = idx >> 3;                      // 0..63
                    const int c8 = idx & 7;                      // 0..7
                    uint4 val = make_uint4(0u, 0u, 0u, 0u);
                    if (r < L) {
                        const __nv_bfloat16* src =
                            w + ((t_start + r) * GDN_HV + i_hv) * GDN_K + k0 + c8 * 8;
                        val = *reinterpret_cast<const uint4*>(src);
                    }
                    *reinterpret_cast<uint4*>(
                        &smem.work.W[r * GDN_BK_W + swz64_bf16_c8(r, c8) * 8]) = val;
                }
                __syncthreads();

                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    const int kk = kt * 16;
                    const int a_c8 = kt * 2 + (ld_mat >> 1);
                    uint32_t a_frag[4];
                    ldmatrix_x4(
                        a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                        smem_u32(&smem.work.W[a_row * GDN_BK_W + swz64_bf16_c8(a_row, a_c8) * 8])
                    );

                    const int hc0 = k0 + kk + tid_in_g * 2;
                    const int hc1 = hc0 + 8;
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int hr = nt * 8 + group;
                        const float2 h0_f2 =
                            *reinterpret_cast<const float2*>(&smem.H[swz128_f32(hr, hc0)]);
                        const float2 h1_f2 =
                            *reinterpret_cast<const float2*>(&smem.H[swz128_f32(hr, hc1)]);
                        const uint32_t b0 = pack_bf16x2(h0_f2.x, h0_f2.y);
                        const uint32_t b1 = pack_bf16x2(h1_f2.x, h1_f2.y);
                        mma_m16n8k16_bf16(wh_acc[nt], a_frag, b0, b1);
                    }
                }
                __syncthreads();
            }

            const __nv_bfloat16* u_row0 = u + ((t_start + r0) * GDN_HV + i_hv) * GDN_V + v0;
            const __nv_bfloat16* u_row1 = u + ((t_start + r1) * GDN_HV + i_hv) * GDN_V + v0;

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = nt * 8 + tid_in_g * 2;
                const int sc0 = swz32_bf16_c8(r0, nt) * 8 + tid_in_g * 2;
                const int sc1 = swz32_bf16_c8(r1, nt) * 8 + tid_in_g * 2;
                __nv_bfloat162 vn0 = __floats2bfloat162_rn(0.0f, 0.0f);
                __nv_bfloat162 vn1 = __floats2bfloat162_rn(0.0f, 0.0f);
                if (r0 < L) {
                    const float2 u0 = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(u_row0 + c0));
                    vn0 = __floats2bfloat162_rn(u0.x - wh_acc[nt][0], u0.y - wh_acc[nt][1]);
                }
                if (r1 < L) {
                    const float2 u1 = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(u_row1 + c0));
                    vn1 = __floats2bfloat162_rn(u1.x - wh_acc[nt][2], u1.y - wh_acc[nt][3]);
                }
                *reinterpret_cast<__nv_bfloat162*>(&smem.Vnew[r0 * GDN_BV + sc0]) = vn0;
                *reinterpret_cast<__nv_bfloat162*>(&smem.Vnew[r1 * GDN_BV + sc1]) = vn1;
            }
            __syncthreads();
        }

        // Sub-step 2.2: Single pass over Q and K (4 slices of BK = 32):
        //   - Accumulate O_acc = Q @ H_old^T (BF16 MMA, FP32 acc)
        //   - Accumulate P_acc = Q @ K^T (lower triangle, BF16 MMA, FP32 acc)
        //   - Compute H_delta[:, k0:k0+32] = (exp_tail * V_new)^T @ K[:, k0:k0+32]
        //     via ldmatrix.x4.trans + BF16 MMA (FP32 acc)
        //   - Update FP32 smem.H[:, k0:k0+32] = fmaf(exp_last, H_old, H_delta) in-place
        float o_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o_acc[nt][0] = 0.0f;
            o_acc[nt][1] = 0.0f;
            o_acc[nt][2] = 0.0f;
            o_acc[nt][3] = 0.0f;
        }
        float p_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            p_acc[nt][0] = 0.0f;
            p_acc[nt][1] = 0.0f;
            p_acc[nt][2] = 0.0f;
            p_acc[nt][3] = 0.0f;
        }

        #pragma unroll
        for (int k0 = 0; k0 < GDN_K; k0 += GDN_BK) {
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int idx = iter * BLOCK_THREADS + tid;  // 0..255
                const int r = idx >> 2;                      // 0..63
                const int c8 = idx & 3;                      // 0..3
                uint4 qv = make_uint4(0u, 0u, 0u, 0u);
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                if (r < L) {
                    const int64_t qk_off = ((t_start + r) * GDN_H + i_h) * GDN_K + k0 + c8 * 8;
                    const float4 q0 = *reinterpret_cast<const float4*>(q + qk_off);
                    const float4 q1 = *reinterpret_cast<const float4*>(q + qk_off + 4);
                    const float4 k0_f4 = *reinterpret_cast<const float4*>(k + qk_off);
                    const float4 k1_f4 = *reinterpret_cast<const float4*>(k + qk_off + 4);
                    qv = pack_f32x8_to_bf16x8(q0, q1);
                    kv = pack_f32x8_to_bf16x8(k0_f4, k1_f4);
                }
                const int sc = swz32_bf16_c8(r, c8) * 8;
                *reinterpret_cast<uint4*>(&smem.work.qk.Q[r * GDN_BK + sc]) = qv;
                *reinterpret_cast<uint4*>(&smem.work.qk.K[r * GDN_BK + sc]) = kv;
            }
            __syncthreads();

            // O_acc += Q @ H^T and P_acc += Q @ K^T reusing Q fragments.
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const int kk = kt * 16;
                const int a_c8 = kt * 2 + (ld_mat >> 1);
                uint32_t a_frag[4];
                ldmatrix_x4(
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    smem_u32(&smem.work.qk.Q[a_row * GDN_BK + swz32_bf16_c8(a_row, a_c8) * 8])
                );

                const int hc0 = k0 + kk + tid_in_g * 2;
                const int hc1 = hc0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int hr = nt * 8 + group;
                    const float2 h0_f2 =
                        *reinterpret_cast<const float2*>(&smem.H[swz128_f32(hr, hc0)]);
                    const float2 h1_f2 =
                        *reinterpret_cast<const float2*>(&smem.H[swz128_f32(hr, hc1)]);
                    const uint32_t b0 = pack_bf16x2(h0_f2.x, h0_f2.y);
                    const uint32_t b1 = pack_bf16x2(h1_f2.x, h1_f2.y);
                    mma_m16n8k16_bf16(o_acc[nt], a_frag, b0, b1);
                }

                const int b_c8 = kt * 2 + (ld_mat & 1);
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    if (np <= warp_id) {
                        const int b_row = np * 16 + (ld_mat >> 1) * 8 + ld_row;
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        ldmatrix_x4(
                            b0_0, b1_0, b0_1, b1_1,
                            smem_u32(&smem.work.qk.K[b_row * GDN_BK + swz32_bf16_c8(b_row, b_c8) * 8])
                        );
                        mma_m16n8k16_bf16(p_acc[np * 2 + 0], a_frag, b0_0, b1_0);
                        mma_m16n8k16_bf16(p_acc[np * 2 + 1], a_frag, b0_1, b1_1);
                    }
                }
            }

            // H_delta[v_quad..v_quad+15, k_quad..k_quad+15] = (exp_tail * V_new)^T @ K_tile.
            float h_delta[2][4];
            h_delta[0][0] = 0.0f; h_delta[0][1] = 0.0f; h_delta[0][2] = 0.0f; h_delta[0][3] = 0.0f;
            h_delta[1][0] = 0.0f; h_delta[1][1] = 0.0f; h_delta[1][2] = 0.0f; h_delta[1][3] = 0.0f;

            const int va_c8 = (v_quad >> 3) + (ld_mat & 1);
            const int kb_c8 = (k_quad >> 3) + (ld_mat >> 1);
            for (int tt = 0; tt < L; tt += 16) {
                const int va_row = tt + (ld_mat >> 1) * 8 + ld_row;
                uint32_t a_frag[4];
                ldmatrix_x4_trans(
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    smem_u32(&smem.Vnew[va_row * GDN_BV + swz32_bf16_c8(va_row, va_c8) * 8])
                );
                const float2 e_lo =
                    *reinterpret_cast<const float2*>(&smem.exp_tail[tt + tid_in_g * 2]);
                const float2 e_hi =
                    *reinterpret_cast<const float2*>(&smem.exp_tail[tt + 8 + tid_in_g * 2]);
                a_frag[0] = scale_bf16x2_f32(a_frag[0], e_lo);
                a_frag[1] = scale_bf16x2_f32(a_frag[1], e_lo);
                a_frag[2] = scale_bf16x2_f32(a_frag[2], e_hi);
                a_frag[3] = scale_bf16x2_f32(a_frag[3], e_hi);

                const int kb_row = tt + (ld_mat & 1) * 8 + ld_row;
                uint32_t b0_0, b1_0, b0_1, b1_1;
                ldmatrix_x4_trans(
                    b0_0, b1_0, b0_1, b1_1,
                    smem_u32(&smem.work.qk.K[kb_row * GDN_BK + swz32_bf16_c8(kb_row, kb_c8) * 8])
                );
                mma_m16n8k16_bf16(h_delta[0], a_frag, b0_0, b1_0);
                mma_m16n8k16_bf16(h_delta[1], a_frag, b0_1, b1_1);
            }
            // Wait until all warps finish reading smem.H[:, k0:k0+32] and smem.work.qk.
            __syncthreads();

            // Each warp updates its disjoint 16x16 quadrant of FP32 smem.H[:, k0:k0+32].
            const int hr0 = v_quad + group;
            const int hr1 = v_quad + group + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int hc0 = k0 + k_quad + nt * 8 + tid_in_g * 2;
                float2* p0 = reinterpret_cast<float2*>(&smem.H[swz128_f32(hr0, hc0)]);
                float2* p1 = reinterpret_cast<float2*>(&smem.H[swz128_f32(hr1, hc0)]);
                float2 v0_f2 = *p0;
                float2 v1_f2 = *p1;
                v0_f2.x = fmaf(exp_last, v0_f2.x, h_delta[nt][0]);
                v0_f2.y = fmaf(exp_last, v0_f2.y, h_delta[nt][1]);
                v1_f2.x = fmaf(exp_last, v1_f2.x, h_delta[nt][2]);
                v1_f2.y = fmaf(exp_last, v1_f2.y, h_delta[nt][3]);
                *p0 = v0_f2;
                *p1 = v1_f2;
            }
        }

        // Sub-step 2.3: Materialize causal BF16 P = tril((Q @ K^T) * exp(g_cum[i] - g_cum[j]))
        // in smem.work.P (safe: k0=96 already synced before H update).
        {
            const float g_r0 = smem.g_cum[r0];
            const float g_r1 = smem.g_cum[r1];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + tid_in_g * 2;
                const int c1 = c0 + 1;
                float p00 = 0.0f;
                float p01 = 0.0f;
                float p10 = 0.0f;
                float p11 = 0.0f;
                if (nt < max_p_nt) {
                    const float g_c0 = smem.g_cum[c0];
                    const float g_c1 = smem.g_cum[c1];
                    if (r0 < L && r0 >= c0) {
                        p00 = p_acc[nt][0] * expf(g_r0 - g_c0);
                    }
                    if (r0 < L && r0 >= c1) {
                        p01 = p_acc[nt][1] * expf(g_r0 - g_c1);
                    }
                    if (r1 < L && r1 >= c0) {
                        p10 = p_acc[nt][2] * expf(g_r1 - g_c0);
                    }
                    if (r1 < L && r1 >= c1) {
                        p11 = p_acc[nt][3] * expf(g_r1 - g_c1);
                    }
                }
                const int sc0 = swz64_bf16_c8(r0, nt) * 8 + tid_in_g * 2;
                const int sc1 = swz64_bf16_c8(r1, nt) * 8 + tid_in_g * 2;
                *reinterpret_cast<__nv_bfloat162*>(&smem.work.P[r0 * GDN_CHUNK + sc0]) =
                    __floats2bfloat162_rn(p00, p01);
                *reinterpret_cast<__nv_bfloat162*>(&smem.work.P[r1 * GDN_CHUNK + sc1]) =
                    __floats2bfloat162_rn(p10, p11);
            }
            __syncthreads();
        }

        // Scale inter-chunk O_acc by exp(g_cum[row]), then add intra-chunk P @ V_new.
        {
            const float eg0 = smem.exp_g[r0];
            const float eg1 = smem.exp_g[r1];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                o_acc[nt][0] *= eg0;
                o_acc[nt][1] *= eg0;
                o_acc[nt][2] *= eg1;
                o_acc[nt][3] *= eg1;
            }

            for (int kt = 0; kt <= warp_id; ++kt) {
                const int a_c8 = kt * 2 + (ld_mat >> 1);
                uint32_t a_frag[4];
                ldmatrix_x4(
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    smem_u32(&smem.work.P[a_row * GDN_CHUNK + swz64_bf16_c8(a_row, a_c8) * 8])
                );

                const int b_row = kt * 16 + (ld_mat & 1) * 8 + ld_row;
                #pragma unroll
                for (int np = 0; np < 2; ++np) {
                    const int b_c8 = np * 2 + (ld_mat >> 1);
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    ldmatrix_x4_trans(
                        b0_0, b1_0, b0_1, b1_1,
                        smem_u32(&smem.Vnew[b_row * GDN_BV + swz32_bf16_c8(b_row, b_c8) * 8])
                    );
                    mma_m16n8k16_bf16(o_acc[np * 2 + 0], a_frag, b0_0, b1_0);
                    mma_m16n8k16_bf16(o_acc[np * 2 + 1], a_frag, b0_1, b1_1);
                }
            }

            if (r0 < L) {
                __nv_bfloat16* o_row0 = o + ((t_start + r0) * GDN_HV + i_hv) * GDN_V + v0;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c0 = nt * 8 + tid_in_g * 2;
                    *reinterpret_cast<__nv_bfloat162*>(o_row0 + c0) =
                        __floats2bfloat162_rn(o_acc[nt][0], o_acc[nt][1]);
                }
            }
            if (r1 < L) {
                __nv_bfloat16* o_row1 = o + ((t_start + r1) * GDN_HV + i_hv) * GDN_V + v0;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c0 = nt * 8 + tid_in_g * 2;
                    *reinterpret_cast<__nv_bfloat162*>(o_row1 + c0) =
                        __floats2bfloat162_rn(o_acc[nt][2], o_acc[nt][3]);
                }
            }
        }
        // Synchronize before next chunk reuses smem.work/smem.Vnew/smem.H or final store reads smem.H.
        __syncthreads();
    }

    // Store final FP32 state once per sequence (matching gdn_prefill_warp FINAL_STATE_ONLY=true).
    const int64_t final_state_idx = static_cast<int64_t>(
        ssm_state_indices[static_cast<int64_t>(i_n) * GDN_INDICES_SEQ_STRIDE]);
    if (final_state_idx > 0) {
        float* ht_base = ht + final_state_idx * GDN_STATE_STRIDE + head_v_off;
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = iter * BLOCK_THREADS + tid;
            const int r = idx >> 5;
            const int c = (idx & 31) << 2;
            *reinterpret_cast<float4*>(ht_base + static_cast<int64_t>(r) * GDN_K + c) =
                *reinterpret_cast<const float4*>(&smem.H[swz128_f32(r, c)]);
        }
    }
}
