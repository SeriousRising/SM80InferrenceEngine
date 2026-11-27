// SPDX-License-Identifier: Apache-2.0
// Raw SM80 CUDA Tensor-Core Chunk-64 WY Gated Delta Rule (GDN) prefill kernels
// (Wave Q8a, `gdn_chunk_cuda`).
//
// Two entry points in one SM80 cubin (`gdn_chunk_prefill.cubin`):
//   1. `gdn_chunk64_wy_prep_cuda`: fully parallel across all chunks and value
//      heads. Computes cumulative log-decay `g_cum`, builds strictly lower-
//      triangular `A = tril(beta * exp(g_cum[i] - g_cum[j]) * (K @ K^T), -1)`
//      via SM80 TF32 Tensor Cores (`mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`),
//      inverts `(I + A)^{-1}` exactly in FP32 via 2-level block forward
//      substitution (four 16x16 -> two 32x32 -> 64x64), and produces WY factors
//      `W = T_inv @ (beta * exp(g_cum) * K)` and `U = T_inv @ (beta * V)` via
//      SM80 TF32 Tensor Cores.
//      Grid: (max_chunks, N * 48, 1), Block: (128, 1, 1) (4 warps).
//      Static smem: 33,552 B (<= 48 KiB), 0 B dynamic smem, 0 B spills/stack.
//
//   2. `gdn_chunk64_state_scan_cuda`: inter-chunk Tensor-Core recurrence and
//      output across `BV = 32` value-row tiles (`4` CTAs per sequence-head ->
//      `192` CTAs for `N = 1`, fully resident on 74-SM GA100 CMP 170HX).
//      Keeps `H_tile[32, 128]` in XOR-swizzled shared memory across all chunks,
//      streaming `W`, `Q`, `K` once per chunk in `BK = 32` slices, updating
//      `H_tile` in-place via TF32 MMA, emitting BF16 `o`, and writing final
//      state `ht` once per sequence (matching `gdn_prefill_warp`
//      `FINAL_STATE_ONLY=true`).
//      Grid: (4, N * 48, 1), Block: (128, 1, 1) (4 warps).
//      Static smem: 41,728 B (<= 48 KiB), 0 B dynamic smem, 0 B spills/stack.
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
constexpr int GDN_BD = 64;
constexpr int GDN_V_TILES = GDN_V / GDN_BV;  // 4
constexpr int NUM_WARPS = 4;
constexpr int BLOCK_THREADS = NUM_WARPS * 32;  // 128
constexpr int64_t GDN_HEAD_STATE_STRIDE = static_cast<int64_t>(GDN_V) * GDN_K;
constexpr int64_t GDN_STATE_STRIDE = static_cast<int64_t>(GDN_HV) * GDN_HEAD_STATE_STRIDE;
constexpr int64_t GDN_INDICES_SEQ_STRIDE = 5;

// Bank-conflict-free 32-bit XOR swizzle for widths divisible by 32 (32, 64, 128).
// Mask is in {0, 4, 8, 12, 16, 20, 24, 28} (always 4-float / 16-byte aligned),
// preserving contiguous float4 and float2 vector accesses while giving 0 bank
// conflicts for both row-major (group 0..7, lane&3 0..3) and col-major
// (lane&3 0..3, group 0..7) m16n8k8 TF32 fragment loads.
__device__ __forceinline__ int swz_col(int r, int c) {
    return c ^ (((r & 3) << 3) | (r & 4));
}

__device__ __forceinline__ int swz32(int r, int c) {
    return r * 32 + swz_col(r, c);
}

__device__ __forceinline__ int swz64(int r, int c) {
    return r * 64 + swz_col(r, c);
}

__device__ __forceinline__ int swz128(int r, int c) {
    return r * 128 + swz_col(r, c);
}

__device__ __forceinline__ uint32_t f32_to_tf32(float x) {
    uint32_t out;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ float4 load_bf16x4_as_f32(const __nv_bfloat16* ptr) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 f0 = __bfloat1622float2(lo);
    const float2 f1 = __bfloat1622float2(hi);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

struct alignas(16) Stage1Smem {
    union {
        float T[GDN_CHUNK * GDN_CHUNK];       // 16,384 B
        float K_tile[GDN_CHUNK * GDN_BK];     //  8,192 B (reused during Phase 1.2)
    } t_or_k;
    union {
        float A[GDN_CHUNK * GDN_CHUNK];       // 16,384 B
        float B[GDN_CHUNK * GDN_BD];          // 16,384 B (reused during Phase 1.4)
    } ab;
    float g_cum[GDN_CHUNK];                   //    256 B
    float beta[GDN_CHUNK];                    //    256 B
    float beta_exp_g[GDN_CHUNK];              //    256 B
    float half_sum;                           //      4 B
};

struct alignas(16) Stage2Smem {
    float H[GDN_BV * GDN_K];                  // 16,384 B (persistent across chunks)
    float Vnew[GDN_CHUNK * GDN_BV];           //  8,192 B
    union {
        float W[GDN_CHUNK * GDN_BK];          //  8,192 B
        struct {
            float Q[GDN_CHUNK * GDN_BK];      //  8,192 B
            float K[GDN_CHUNK * GDN_BK];      //  8,192 B
        } qk;
        float P[GDN_CHUNK * GDN_CHUNK];       // 16,384 B
    } work;
    float g_cum[GDN_CHUNK];                   //    256 B
    float exp_g[GDN_CHUNK];                   //    256 B
    float exp_tail[GDN_CHUNK];                //    256 B
};

static_assert(sizeof(Stage1Smem) <= 48 * 1024, "Stage1Smem must fit in 48 KiB static smem");
static_assert(sizeof(Stage2Smem) <= 48 * 1024, "Stage2Smem must fit in 48 KiB static smem");

}  // namespace

// Stage 1: Chunk-64 WY preparation (fully parallel across chunks and value heads).
// Grid: (max_chunks, N * 48, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 3)
void gdn_chunk64_wy_prep_cuda(
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    float* __restrict__ w_out,
    float* __restrict__ u_out,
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
    const int row0 = warp_id * 16;

    __shared__ Stage1Smem smem;

    // Phase 1.1: Load decay/beta and compute inclusive prefix sum g_cum[0..63].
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
    __syncthreads();

    // Phase 1.2: Compute K @ K^T via TF32 MMA in 4 slices of BK = 32, then build
    // strictly lower-triangular A[i, j] = beta[i] * exp(g_cum[i] - g_cum[j]) * (k_i . k_j).
    {
        float kk_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            kk_acc[nt][0] = 0.0f;
            kk_acc[nt][1] = 0.0f;
            kk_acc[nt][2] = 0.0f;
            kk_acc[nt][3] = 0.0f;
        }
        const int max_nt = (warp_id + 1) * 2;

        #pragma unroll
        for (int k0 = 0; k0 < GDN_K; k0 += GDN_BK) {
            // Load K[t_start..t_start+L-1, k0..k0+31] into smem.t_or_k.K_tile (512 float4s).
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int idx = iter * BLOCK_THREADS + tid;
                const int r = idx >> 3;         // 0..63
                const int c = (idx & 7) << 2;   // 0, 4, ..., 28
                float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < L) {
                    const float* src = k + ((t_start + r) * GDN_H + i_h) * GDN_K + k0 + c;
                    val = *reinterpret_cast<const float4*>(src);
                }
                *reinterpret_cast<float4*>(&smem.t_or_k.K_tile[swz32(r, c)]) = val;
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < GDN_BK; kk += 8) {
                uint32_t a_frag[4];
                a_frag[0] = f32_to_tf32(smem.t_or_k.K_tile[swz32(row0 + group,     kk + tid_in_g)]);
                a_frag[1] = f32_to_tf32(smem.t_or_k.K_tile[swz32(row0 + group + 8, kk + tid_in_g)]);
                a_frag[2] = f32_to_tf32(smem.t_or_k.K_tile[swz32(row0 + group,     kk + tid_in_g + 4)]);
                a_frag[3] = f32_to_tf32(smem.t_or_k.K_tile[swz32(row0 + group + 8, kk + tid_in_g + 4)]);

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    if (nt < max_nt) {
                        const uint32_t b0 = f32_to_tf32(
                            smem.t_or_k.K_tile[swz32(nt * 8 + group, kk + tid_in_g)]);
                        const uint32_t b1 = f32_to_tf32(
                            smem.t_or_k.K_tile[swz32(nt * 8 + group, kk + tid_in_g + 4)]);
                        mma_m16n8k8_tf32(kk_acc[nt], a_frag, b0, b1);
                    }
                }
            }
            __syncthreads();
        }

        const int r0 = row0 + group;
        const int r1 = row0 + group + 8;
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
            *reinterpret_cast<float2*>(&smem.ab.A[swz64(r0, c0)]) = make_float2(a00, a01);
            *reinterpret_cast<float2*>(&smem.ab.A[swz64(r1, c0)]) = make_float2(a10, a11);
        }
        __syncthreads();
    }

    // Phase 1.3: Exact FP32 inversion T = (I + A)^{-1} in smem.t_or_k.T via
    // recursive 2-level block forward substitution (4x16 -> 2x32 -> 64x64).
    // Step 1.3a: Invert the four 16x16 diagonal blocks (1 warp per block).
    {
        const int blk_base = warp_id * 16;
        const int col = lane & 15;
        const int half = lane >> 4;
        #pragma unroll
        for (int r = half; r < 16; r += 2) {
            if (r <= col) {
                smem.t_or_k.T[swz64(blk_base + r, blk_base + col)] = (r == col) ? 1.0f : 0.0f;
            }
        }
        __syncwarp();

        for (int r = 1; r < 16; ++r) {
            float sum = 0.0f;
            if (r > col) {
                for (int m = col + half; m < r; m += 2) {
                    sum = fmaf(
                        smem.ab.A[swz64(blk_base + r, blk_base + m)],
                        smem.t_or_k.T[swz64(blk_base + m, blk_base + col)],
                        sum
                    );
                }
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 16);
            if (half == 0 && r > col) {
                smem.t_or_k.T[swz64(blk_base + r, blk_base + col)] = -sum;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // Step 1.3b: Merge pairs of 16x16 blocks into two 32x32 inverses:
    //   T_10 = -T_11 * (A_10 * T_00), T_32 = -T_33 * (A_32 * T_22)
    // Temporarily store B_10, B_32 in the unused upper-right quadrant T[0..31, 32..47].
    for (int idx = tid; idx < 512; idx += BLOCK_THREADS) {
        const int pair = idx >> 8;
        const int r = (idx >> 4) & 15;
        const int c = idx & 15;
        const int rb = pair * 32 + 16;
        const int cb = pair * 32;
        float sum = smem.ab.A[swz64(rb + r, cb + c)];
        for (int m = c + 1; m < 16; ++m) {
            sum = fmaf(
                smem.ab.A[swz64(rb + r, cb + m)],
                smem.t_or_k.T[swz64(cb + m, cb + c)],
                sum
            );
        }
        smem.t_or_k.T[swz64(pair * 16 + r, 32 + c)] = sum;
    }
    __syncthreads();

    for (int idx = tid; idx < 512; idx += BLOCK_THREADS) {
        const int pair = idx >> 8;
        const int r = (idx >> 4) & 15;
        const int c = idx & 15;
        const int rb = pair * 32 + 16;
        const int cb = pair * 32;
        float sum = smem.t_or_k.T[swz64(pair * 16 + r, 32 + c)];
        for (int m = 0; m < r; ++m) {
            sum = fmaf(
                smem.t_or_k.T[swz64(rb + r, rb + m)],
                smem.t_or_k.T[swz64(pair * 16 + m, 32 + c)],
                sum
            );
        }
        smem.t_or_k.T[swz64(rb + r, cb + c)] = -sum;
        // Zero upper-right 16x16 sub-blocks inside TL and BR.
        smem.t_or_k.T[swz64(cb + r, rb + c)] = 0.0f;
    }
    __syncthreads();

    // Step 1.3c: Merge the two 32x32 inverses into the full 64x64 inverse:
    //   T_BL = -T_BR * (A_BL * T_TL)
    // Temporarily store B_BL in T[0..31, 32..63], then zero T[0..31, 32..63].
    for (int idx = tid; idx < 1024; idx += BLOCK_THREADS) {
        const int r = idx >> 5;
        const int c = idx & 31;
        float sum = smem.ab.A[swz64(32 + r, c)];
        for (int m = c + 1; m < 32; ++m) {
            sum = fmaf(
                smem.ab.A[swz64(32 + r, m)],
                smem.t_or_k.T[swz64(m, c)],
                sum
            );
        }
        smem.t_or_k.T[swz64(r, 32 + c)] = sum;
    }
    __syncthreads();

    for (int idx = tid; idx < 1024; idx += BLOCK_THREADS) {
        const int r = idx >> 5;
        const int c = idx & 31;
        float sum = smem.t_or_k.T[swz64(r, 32 + c)];
        for (int m = 0; m < r; ++m) {
            sum = fmaf(
                smem.t_or_k.T[swz64(32 + r, 32 + m)],
                smem.t_or_k.T[swz64(m, 32 + c)],
                sum
            );
        }
        smem.t_or_k.T[swz64(32 + r, c)] = -sum;
    }
    __syncthreads();

    for (int idx = tid; idx < 1024; idx += BLOCK_THREADS) {
        const int r = idx >> 5;
        const int c = idx & 31;
        smem.t_or_k.T[swz64(r, 32 + c)] = 0.0f;
    }
    __syncthreads();

    // Phase 1.4a: Compute W = T_inv @ (beta * exp(g_cum) * K) in two 64-col tiles.
    const int k_limit = (warp_id + 1) * 16;
    const int r0 = row0 + group;
    const int r1 = row0 + group + 8;

    #pragma unroll
    for (int d0 = 0; d0 < GDN_K; d0 += GDN_BD) {
        // Load K[t_start..t_start+L-1, d0..d0+63] * beta_exp_g into smem.ab.B (1024 float4s).
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = iter * BLOCK_THREADS + tid;
            const int r = idx >> 4;          // 0..63
            const int c = (idx & 15) << 2;   // 0, 4, ..., 60
            float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < L) {
                const float scale = smem.beta_exp_g[r];
                const float* src = k + ((t_start + r) * GDN_H + i_h) * GDN_K + d0 + c;
                val = *reinterpret_cast<const float4*>(src);
                val.x *= scale;
                val.y *= scale;
                val.z *= scale;
                val.w *= scale;
            }
            *reinterpret_cast<float4*>(&smem.ab.B[swz64(r, c)]) = val;
        }
        __syncthreads();

        float w_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            w_acc[nt][0] = 0.0f;
            w_acc[nt][1] = 0.0f;
            w_acc[nt][2] = 0.0f;
            w_acc[nt][3] = 0.0f;
        }

        for (int kk = 0; kk < k_limit; kk += 8) {
            uint32_t a_frag[4];
            a_frag[0] = f32_to_tf32(smem.t_or_k.T[swz64(r0, kk + tid_in_g)]);
            a_frag[1] = f32_to_tf32(smem.t_or_k.T[swz64(r1, kk + tid_in_g)]);
            a_frag[2] = f32_to_tf32(smem.t_or_k.T[swz64(r0, kk + tid_in_g + 4)]);
            a_frag[3] = f32_to_tf32(smem.t_or_k.T[swz64(r1, kk + tid_in_g + 4)]);

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t b0 = f32_to_tf32(
                    smem.ab.B[swz64(kk + tid_in_g,     nt * 8 + group)]);
                const uint32_t b1 = f32_to_tf32(
                    smem.ab.B[swz64(kk + tid_in_g + 4, nt * 8 + group)]);
                mma_m16n8k8_tf32(w_acc[nt], a_frag, b0, b1);
            }
        }

        if (r0 < L) {
            float* dst0 = w_out + ((t_start + r0) * GDN_HV + i_hv) * GDN_K + d0;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + tid_in_g * 2;
                *reinterpret_cast<float2*>(dst0 + c0) = make_float2(w_acc[nt][0], w_acc[nt][1]);
            }
        }
        if (r1 < L) {
            float* dst1 = w_out + ((t_start + r1) * GDN_HV + i_hv) * GDN_K + d0;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + tid_in_g * 2;
                *reinterpret_cast<float2*>(dst1 + c0) = make_float2(w_acc[nt][2], w_acc[nt][3]);
            }
        }
        __syncthreads();
    }

    // Phase 1.4b: Compute U = T_inv @ (beta * V) in two 64-col tiles.
    #pragma unroll
    for (int d0 = 0; d0 < GDN_V; d0 += GDN_BD) {
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int idx = iter * BLOCK_THREADS + tid;
            const int r = idx >> 4;
            const int c = (idx & 15) << 2;
            float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < L) {
                const float scale = smem.beta[r];
                const __nv_bfloat16* src = v + ((t_start + r) * GDN_HV + i_hv) * GDN_V + d0 + c;
                val = load_bf16x4_as_f32(src);
                val.x *= scale;
                val.y *= scale;
                val.z *= scale;
                val.w *= scale;
            }
            *reinterpret_cast<float4*>(&smem.ab.B[swz64(r, c)]) = val;
        }
        __syncthreads();

        float u_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            u_acc[nt][0] = 0.0f;
            u_acc[nt][1] = 0.0f;
            u_acc[nt][2] = 0.0f;
            u_acc[nt][3] = 0.0f;
        }

        for (int kk = 0; kk < k_limit; kk += 8) {
            uint32_t a_frag[4];
            a_frag[0] = f32_to_tf32(smem.t_or_k.T[swz64(r0, kk + tid_in_g)]);
            a_frag[1] = f32_to_tf32(smem.t_or_k.T[swz64(r1, kk + tid_in_g)]);
            a_frag[2] = f32_to_tf32(smem.t_or_k.T[swz64(r0, kk + tid_in_g + 4)]);
            a_frag[3] = f32_to_tf32(smem.t_or_k.T[swz64(r1, kk + tid_in_g + 4)]);

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t b0 = f32_to_tf32(
                    smem.ab.B[swz64(kk + tid_in_g,     nt * 8 + group)]);
                const uint32_t b1 = f32_to_tf32(
                    smem.ab.B[swz64(kk + tid_in_g + 4, nt * 8 + group)]);
                mma_m16n8k8_tf32(u_acc[nt], a_frag, b0, b1);
            }
        }

        if (r0 < L) {
            float* dst0 = u_out + ((t_start + r0) * GDN_HV + i_hv) * GDN_V + d0;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + tid_in_g * 2;
                *reinterpret_cast<float2*>(dst0 + c0) = make_float2(u_acc[nt][0], u_acc[nt][1]);
            }
        }
        if (r1 < L) {
            float* dst1 = u_out + ((t_start + r1) * GDN_HV + i_hv) * GDN_V + d0;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + tid_in_g * 2;
                *reinterpret_cast<float2*>(dst1 + c0) = make_float2(u_acc[nt][2], u_acc[nt][3]);
            }
        }
        if (d0 + GDN_BD < GDN_V) {
            __syncthreads();
        }
    }
}

// Stage 2: Inter-chunk Tensor-Core state scan and output.
// Grid: (4, N * 48, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 3)
void gdn_chunk64_state_scan_cuda(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ w,
    const float* __restrict__ u,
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
    const int row0 = warp_id * 16;
    const int r0 = row0 + group;
    const int r1 = row0 + group + 8;
    const int v_quad = (warp_id >> 1) * 16;
    const int k_quad = (warp_id & 1) * 16;
    const int max_p_nt = (warp_id + 1) * 2;
    const int p_k_limit = (warp_id + 1) * 16;

    __shared__ Stage2Smem smem;

    // Load initial state tile H[v0..v0+31, 0..127] into smem.H (1024 float4s).
    const int64_t head_v_off =
        static_cast<int64_t>(i_hv) * GDN_HEAD_STATE_STRIDE +
        static_cast<int64_t>(v0) * GDN_K;
    const float* h0_base = h0 + state_idx * GDN_STATE_STRIDE + head_v_off;

    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        const int idx = iter * BLOCK_THREADS + tid;
        const int r = idx >> 5;          // 0..31
        const int c = (idx & 31) << 2;   // 0, 4, ..., 124
        *reinterpret_cast<float4*>(&smem.H[swz128(r, c)]) =
            *reinterpret_cast<const float4*>(h0_base + static_cast<int64_t>(r) * GDN_K + c);
    }
    __syncthreads();

    for (int64_t chunk_start = 0; chunk_start < seq_len; chunk_start += GDN_CHUNK) {
        const int64_t t_start = bos + chunk_start;
        const int L = static_cast<int>((eos - t_start) < GDN_CHUNK ? (eos - t_start) : GDN_CHUNK);

        // Load chunk g_cum and precompute exp(g_cum) and exp(g_last - g_cum).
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
            for (int k0 = 0; k0 < GDN_K; k0 += GDN_BK) {
                #pragma unroll
                for (int iter = 0; iter < 4; ++iter) {
                    const int idx = iter * BLOCK_THREADS + tid;
                    const int r = idx >> 3;
                    const int c = (idx & 7) << 2;
                    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (r < L) {
                        const float* src = w + ((t_start + r) * GDN_HV + i_hv) * GDN_K + k0 + c;
                        val = *reinterpret_cast<const float4*>(src);
                    }
                    *reinterpret_cast<float4*>(&smem.work.W[swz32(r, c)]) = val;
                }
                __syncthreads();

                #pragma unroll
                for (int kk = 0; kk < GDN_BK; kk += 8) {
                    uint32_t a_frag[4];
                    a_frag[0] = f32_to_tf32(smem.work.W[swz32(r0, kk + tid_in_g)]);
                    a_frag[1] = f32_to_tf32(smem.work.W[swz32(r1, kk + tid_in_g)]);
                    a_frag[2] = f32_to_tf32(smem.work.W[swz32(r0, kk + tid_in_g + 4)]);
                    a_frag[3] = f32_to_tf32(smem.work.W[swz32(r1, kk + tid_in_g + 4)]);

                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const uint32_t b0 = f32_to_tf32(
                            smem.H[swz128(nt * 8 + group, k0 + kk + tid_in_g)]);
                        const uint32_t b1 = f32_to_tf32(
                            smem.H[swz128(nt * 8 + group, k0 + kk + tid_in_g + 4)]);
                        mma_m16n8k8_tf32(wh_acc[nt], a_frag, b0, b1);
                    }
                }
                __syncthreads();
            }

            const float* u_row0 = u + ((t_start + r0) * GDN_HV + i_hv) * GDN_V + v0;
            const float* u_row1 = u + ((t_start + r1) * GDN_HV + i_hv) * GDN_V + v0;

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = nt * 8 + tid_in_g * 2;
                float2 vn0 = make_float2(0.0f, 0.0f);
                float2 vn1 = make_float2(0.0f, 0.0f);
                if (r0 < L) {
                    const float2 u0 = *reinterpret_cast<const float2*>(u_row0 + c0);
                    vn0 = make_float2(u0.x - wh_acc[nt][0], u0.y - wh_acc[nt][1]);
                }
                if (r1 < L) {
                    const float2 u1 = *reinterpret_cast<const float2*>(u_row1 + c0);
                    vn1 = make_float2(u1.x - wh_acc[nt][2], u1.y - wh_acc[nt][3]);
                }
                *reinterpret_cast<float2*>(&smem.Vnew[swz32(r0, c0)]) = vn0;
                *reinterpret_cast<float2*>(&smem.Vnew[swz32(r1, c0)]) = vn1;
            }
            __syncthreads();
        }

        // Sub-step 2.2: Single pass over Q and K (4 slices of BK = 32):
        //   - Accumulate O_acc = Q @ H_old^T
        //   - Accumulate P_acc = Q @ K^T (lower triangle)
        //   - Compute H_delta[:, k0:k0+32] = (exp_tail * V_new)^T @ K[:, k0:k0+32]
        //   - Update smem.H[:, k0:k0+32] = exp_last * H_old + H_delta in-place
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
            for (int iter = 0; iter < 4; ++iter) {
                const int idx = iter * BLOCK_THREADS + tid;
                const int r = idx >> 3;
                const int c = (idx & 7) << 2;
                float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < L) {
                    const int64_t qk_off = ((t_start + r) * GDN_H + i_h) * GDN_K + k0 + c;
                    qv = *reinterpret_cast<const float4*>(q + qk_off);
                    kv = *reinterpret_cast<const float4*>(k + qk_off);
                }
                *reinterpret_cast<float4*>(&smem.work.qk.Q[swz32(r, c)]) = qv;
                *reinterpret_cast<float4*>(&smem.work.qk.K[swz32(r, c)]) = kv;
            }
            __syncthreads();

            // O_acc += Q @ H^T and P_acc += Q @ K^T reusing Q fragments.
            #pragma unroll
            for (int kk = 0; kk < GDN_BK; kk += 8) {
                uint32_t a_frag[4];
                a_frag[0] = f32_to_tf32(smem.work.qk.Q[swz32(r0, kk + tid_in_g)]);
                a_frag[1] = f32_to_tf32(smem.work.qk.Q[swz32(r1, kk + tid_in_g)]);
                a_frag[2] = f32_to_tf32(smem.work.qk.Q[swz32(r0, kk + tid_in_g + 4)]);
                a_frag[3] = f32_to_tf32(smem.work.qk.Q[swz32(r1, kk + tid_in_g + 4)]);

                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint32_t b0 = f32_to_tf32(
                        smem.H[swz128(nt * 8 + group, k0 + kk + tid_in_g)]);
                    const uint32_t b1 = f32_to_tf32(
                        smem.H[swz128(nt * 8 + group, k0 + kk + tid_in_g + 4)]);
                    mma_m16n8k8_tf32(o_acc[nt], a_frag, b0, b1);
                }

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    if (nt < max_p_nt) {
                        const uint32_t b0 = f32_to_tf32(
                            smem.work.qk.K[swz32(nt * 8 + group, kk + tid_in_g)]);
                        const uint32_t b1 = f32_to_tf32(
                            smem.work.qk.K[swz32(nt * 8 + group, kk + tid_in_g + 4)]);
                        mma_m16n8k8_tf32(p_acc[nt], a_frag, b0, b1);
                    }
                }
            }

            // H_delta[v_quad..v_quad+15, k_quad..k_quad+15] = V_new_tail^T @ K_tile.
            float h_delta[2][4];
            h_delta[0][0] = 0.0f; h_delta[0][1] = 0.0f; h_delta[0][2] = 0.0f; h_delta[0][3] = 0.0f;
            h_delta[1][0] = 0.0f; h_delta[1][1] = 0.0f; h_delta[1][2] = 0.0f; h_delta[1][3] = 0.0f;

            for (int tt = 0; tt < L; tt += 8) {
                const float e0 = smem.exp_tail[tt + tid_in_g];
                const float e1 = smem.exp_tail[tt + tid_in_g + 4];
                uint32_t a_frag[4];
                a_frag[0] = f32_to_tf32(e0 * smem.Vnew[swz32(tt + tid_in_g,     v_quad + group)]);
                a_frag[1] = f32_to_tf32(e0 * smem.Vnew[swz32(tt + tid_in_g,     v_quad + group + 8)]);
                a_frag[2] = f32_to_tf32(e1 * smem.Vnew[swz32(tt + tid_in_g + 4, v_quad + group)]);
                a_frag[3] = f32_to_tf32(e1 * smem.Vnew[swz32(tt + tid_in_g + 4, v_quad + group + 8)]);

                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint32_t b0 = f32_to_tf32(
                        smem.work.qk.K[swz32(tt + tid_in_g,     k_quad + nt * 8 + group)]);
                    const uint32_t b1 = f32_to_tf32(
                        smem.work.qk.K[swz32(tt + tid_in_g + 4, k_quad + nt * 8 + group)]);
                    mma_m16n8k8_tf32(h_delta[nt], a_frag, b0, b1);
                }
            }
            // Wait until all warps finish reading smem.H[:, k0:k0+32] and smem.work.qk.
            __syncthreads();

            // Each warp updates its disjoint 16x16 quadrant of smem.H[:, k0:k0+32].
            const int hr0 = v_quad + group;
            const int hr1 = v_quad + group + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int hc0 = k0 + k_quad + nt * 8 + tid_in_g * 2;
                float2* p0 = reinterpret_cast<float2*>(&smem.H[swz128(hr0, hc0)]);
                float2* p1 = reinterpret_cast<float2*>(&smem.H[swz128(hr1, hc0)]);
                float2 v0 = *p0;
                float2 v1 = *p1;
                v0.x = fmaf(exp_last, v0.x, h_delta[nt][0]);
                v0.y = fmaf(exp_last, v0.y, h_delta[nt][1]);
                v1.x = fmaf(exp_last, v1.x, h_delta[nt][2]);
                v1.y = fmaf(exp_last, v1.y, h_delta[nt][3]);
                *p0 = v0;
                *p1 = v1;
            }
        }

        // Sub-step 2.3: Materialize causal P = tril((Q @ K^T) * exp(g_cum[i] - g_cum[j]))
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
                *reinterpret_cast<float2*>(&smem.work.P[swz64(r0, c0)]) = make_float2(p00, p01);
                *reinterpret_cast<float2*>(&smem.work.P[swz64(r1, c0)]) = make_float2(p10, p11);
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

            for (int kk = 0; kk < p_k_limit; kk += 8) {
                uint32_t a_frag[4];
                a_frag[0] = f32_to_tf32(smem.work.P[swz64(r0, kk + tid_in_g)]);
                a_frag[1] = f32_to_tf32(smem.work.P[swz64(r1, kk + tid_in_g)]);
                a_frag[2] = f32_to_tf32(smem.work.P[swz64(r0, kk + tid_in_g + 4)]);
                a_frag[3] = f32_to_tf32(smem.work.P[swz64(r1, kk + tid_in_g + 4)]);

                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint32_t b0 = f32_to_tf32(
                        smem.Vnew[swz32(kk + tid_in_g,     nt * 8 + group)]);
                    const uint32_t b1 = f32_to_tf32(
                        smem.Vnew[swz32(kk + tid_in_g + 4, nt * 8 + group)]);
                    mma_m16n8k8_tf32(o_acc[nt], a_frag, b0, b1);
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

    // Store final state once per sequence (matching gdn_prefill_warp FINAL_STATE_ONLY=true).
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
                *reinterpret_cast<const float4*>(&smem.H[swz128(r, c)]);
        }
    }
}
