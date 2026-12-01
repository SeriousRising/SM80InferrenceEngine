// SPDX-License-Identifier: Apache-2.0
// Raw SM80 CUDA BF16 Tensor-Core Chunk-64 WY Gated Delta Rule (GDN) prefill
// kernels (Wave Q8b `gdn_chunk_cuda` + Wave P5a `gdn_chunk_cuda_v3`).
//
// Three entry points in one SM80 cubin (`gdn_chunk_prefill.cubin`):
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
//   3. `gdn_conv_prepare_ba_prefill_cuda` (Wave P5a): fused prefill causal
//      conv1d (K=4) + SiLU + final conv_state update + L2-normalized FP32 q/k +
//      BF16 v + direct in_proj_ba decay/beta (eliminates split_ba_bf16,
//      gdn_conv_prefill, gdn_conv_final_state, gdn_prefill_prepare, and the
//      63 MB/layer conv_output HBM round-trip).
//      Grid: (cdiv(M, 64), B * 80, 1), Block: (128, 1, 1) (4 warps x 16 tokens).
//      0 B static smem, 0 B dynamic smem, 0 B spills/stack.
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
constexpr int GDN_KEY_DIM = GDN_H * GDN_K;                       // 2048
constexpr int GDN_VALUE_DIM = GDN_HV * GDN_V;                    // 6144
constexpr int GDN_CONV_DIM = 2 * GDN_KEY_DIM + GDN_VALUE_DIM;    // 10240
constexpr int GDN_CONV_CHUNKS = GDN_CONV_DIM / GDN_K;            // 80
constexpr int GDN_CONV_STATE_STRIDE = 7;
constexpr int64_t GDN_CONV_STATE_SEQ_STRIDE =
    static_cast<int64_t>(GDN_CONV_DIM) * GDN_CONV_STATE_STRIDE;  // 71680
constexpr int GDN_BA_STRIDE = 2 * GDN_HV;                        // 96: [b(0..48), a(48..96)]
constexpr int GDN_CONV_PREFILL_WARP_T = 16;                      // 4 warps * 16 = 64 tokens/CTA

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

template <bool FAST_EXP>
__device__ __forceinline__ float gdn_expf(float x) {
    if constexpr (FAST_EXP) {
        return __expf(x);
    } else {
        return expf(x);
    }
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

struct alignas(16) Stage1V5Smem {
    union {
        float T[GDN_CHUNK * GDN_CHUNK];              // 16,384 B (exact FP32 A -> in-place T_inv)
        __nv_bfloat16 K_bf16[GDN_CHUNK * GDN_K];     // 16,384 B (full 64x128 K tile for hoisted P + K @ K^T)
        struct {
            __nv_bfloat16 B_slice[GDN_CHUNK * GDN_BD];  //  8,192 B (64x64 scaled K or V slice)
            __nv_bfloat16 Out[GDN_CHUNK * GDN_BD];      //  8,192 B (64x64 BF16 staging for coalesced uint4 store)
        } wu;
    } main;
    union {
        __nv_bfloat16 T_bf16[GDN_CHUNK * GDN_CHUNK]; //  8,192 B (64x64 BF16 T_inv for Phase 1.4)
        __nv_bfloat16 Q_slice[GDN_CHUNK * GDN_BD];   //  8,192 B (64x64 BF16 Q slice for hoisted P)
        __nv_bfloat16 P_stage[GDN_CHUNK * GDN_CHUNK];//  8,192 B (64x64 BF16 causal P staging for uint4 store)
    } aux;
    float g_cum[GDN_CHUNK];                          //    256 B
    float beta[GDN_CHUNK];                           //    256 B
    float beta_exp_g[GDN_CHUNK];                     //    256 B
    float half_sum;                                  //      4 B
};  // 25,360 B <= 32,768 B (3 CTAs/SM, 0 B extra static smem vs Stage1Smem)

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
static_assert(sizeof(Stage1V5Smem) <= 32 * 1024, "Stage1V5Smem must fit in 32 KiB for 3 CTAs/SM");
static_assert(sizeof(Stage1V5Smem) == sizeof(Stage1Smem), "Stage1V5Smem must add 0 B static smem");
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

// Stage 1 (Wave V3, --gdn-prefill-chunk-v5): Chunk-64 WY preparation + hoisted causal P.
//   - Direct `g` input (reads `fminf(g, 0.0f)` written by gdn_conv_prepare_ba_prefill_v5_cuda,
//     eliminating logf/fmaxf/fminf).
//   - Stage-1 hoisted P = tril((Q @ K^T) * __expf(g_i - g_j)) computed FIRST while K[64, 128]
//     is resident in smem.main.K_bf16, aliasing dead T_bf16 (8,192 B) with Q_slice and P_stage
//     (0 B extra static smem, disjoint p_acc/kk_acc scopes -> 0 spills) and emitting coalesced
//     uint4 stores to p_out[flat_rows, 48, 64] BF16.
//   - 100% warp efficiency triangular inversion (swapped r/c loop indices in Steps 1.3b and 1.3c,
//     0 ULP bit-exact).
//   - Coalesced uint4 w_out/u_out stores by splitting smem.main (16,384 B) into disjoint
//     wu.B_slice[64, 64] + wu.Out[64, 64] (0 B extra smem).
// Grid: (max_chunks, N * 48, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 3)
void gdn_chunk64_wy_prep_v5_cuda(
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const __nv_bfloat16* __restrict__ q,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ w_out,
    __nv_bfloat16* __restrict__ u_out,
    float* __restrict__ g_cum_out,
    __nv_bfloat16* __restrict__ p_out,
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
    const int a_row = row0 + (ld_mat & 1) * 8 + ld_row;

    __shared__ Stage1V5Smem smem;

    // Phase 1.1: Load direct log-decay g (clamped to [logf(1e-38f), 0] to match
    // reference floor and guard finite gate overflow/NaN) and beta, and compute
    // inclusive prefix sum g_cum[0..63] in FP32 without logf.
    if (tid < GDN_CHUNK) {
        constexpr float kMinLogDecay = -87.4982300f;
        float val = (tid < L) ? fminf(fmaxf(decay[(t_start + tid) * GDN_HV + i_hv], kMinLogDecay), 0.0f) : 0.0f;
        const float bet_val = (tid < L) ? beta[(t_start + tid) * GDN_HV + i_hv] : 0.0f;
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

    // Phase 1.2a: Load full K[64, 128] into smem.main.K_bf16 (16 KiB) ONCE, then compute
    // hoisted causal P = tril((Q @ K^T) * __expf(g_i - g_j)) FIRST (before K @ K^T so p_acc
    // and kk_acc live in disjoint scopes -> 0 spills) and emit coalesced uint4 stores to p_out.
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

    {
        float p_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            p_acc[nt][0] = 0.0f;
            p_acc[nt][1] = 0.0f;
            p_acc[nt][2] = 0.0f;
            p_acc[nt][3] = 0.0f;
        }

        #pragma unroll
        for (int k0 = 0; k0 < GDN_K; k0 += GDN_BD) {
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int idx = iter * BLOCK_THREADS + tid;  // 0..511
                const int r = idx >> 3;                      // 0..63
                const int c8 = idx & 7;                      // 0..7
                uint4 qv = make_uint4(0u, 0u, 0u, 0u);
                if (r < L) {
                    const __nv_bfloat16* q_src =
                        q + ((t_start + r) * GDN_H + i_h) * GDN_K + k0 + c8 * 8;
                    qv = *reinterpret_cast<const uint4*>(q_src);
                }
                *reinterpret_cast<uint4*>(
                    &smem.aux.Q_slice[r * GDN_BD + swz64_bf16_c8(r, c8) * 8]) = qv;
            }
            // Ensures K_bf16 (on k0==0), g_cum/beta, and Q_slice are all visible.
            __syncthreads();

            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int q_c8 = kt * 2 + (ld_mat >> 1);
                uint32_t a_frag[4];
                ldmatrix_x4(
                    a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                    smem_u32(&smem.aux.Q_slice[a_row * GDN_BD + swz64_bf16_c8(a_row, q_c8) * 8])
                );

                const int b_c8 = (k0 >> 3) + kt * 2 + (ld_mat & 1);
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    if (np <= warp_id) {
                        const int b_row = np * 16 + (ld_mat >> 1) * 8 + ld_row;
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        ldmatrix_x4(
                            b0_0, b1_0, b0_1, b1_1,
                            smem_u32(&smem.main.K_bf16[b_row * GDN_K + swz128_bf16_c8(b_row, b_c8) * 8])
                        );
                        mma_m16n8k16_bf16(p_acc[np * 2 + 0], a_frag, b0_0, b1_0);
                        mma_m16n8k16_bf16(p_acc[np * 2 + 1], a_frag, b0_1, b1_1);
                    }
                }
            }
            // Wait until all warps finish reading Q_slice before reloading Q_slice or writing P_stage.
            __syncthreads();
        }

        const int max_nt = (warp_id + 1) * 2;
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
            if (nt < max_nt) {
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
            *reinterpret_cast<__nv_bfloat162*>(&smem.aux.P_stage[r0 * GDN_CHUNK + sc0]) =
                __floats2bfloat162_rn(p00, p01);
            *reinterpret_cast<__nv_bfloat162*>(&smem.aux.P_stage[r1 * GDN_CHUNK + sc1]) =
                __floats2bfloat162_rn(p10, p11);
        }
        __syncthreads();

        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = iter * BLOCK_THREADS + tid;  // 0..511
            const int r = idx >> 3;                      // 0..63
            const int c8 = idx & 7;                      // 0..7
            if (r < L) {
                const int sc = swz64_bf16_c8(r, c8) * 8;
                const uint4 val =
                    *reinterpret_cast<const uint4*>(&smem.aux.P_stage[r * GDN_CHUNK + sc]);
                __nv_bfloat16* p_dst =
                    p_out + ((t_start + r) * GDN_HV + i_hv) * GDN_CHUNK + c8 * 8;
                *reinterpret_cast<uint4*>(p_dst) = val;
            }
        }
    }

    // Phase 1.2b: Compute K @ K^T reusing resident smem.main.K_bf16, and materialize strictly
    // lower-triangular FP32 A into smem.main.T.
    {
        float kk_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            kk_acc[nt][0] = 0.0f;
            kk_acc[nt][1] = 0.0f;
            kk_acc[nt][2] = 0.0f;
            kk_acc[nt][3] = 0.0f;
        }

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
    // with 100% half-warp/warp efficiency on Steps 1.3b and 1.3c (swapped r/c -> identical c
    // and loop trip count across every lane in a half-warp/warp; 0 ULP bit-exact).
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
            __syncwarp();
            if (half == 0 && r > col) {
                smem.main.T[swz64_f32(blk_base + r, blk_base + col)] = -sum;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // Step 1.3b: swapped r/c -> all 16 lanes in each half-warp share c and trip count (15 - c).
    for (int idx = tid; idx < 512; idx += BLOCK_THREADS) {
        const int pair = idx >> 8;
        const int c = (idx >> 4) & 15;
        const int r = idx & 15;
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

    // Step 1.3c: swapped r/c -> all 32 lanes in each warp share c and trip count (31 - c).
    for (int idx = tid; idx < 1024; idx += BLOCK_THREADS) {
        const int c = idx >> 5;
        const int r = idx & 31;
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

    // Convert finalized FP32 T_inv into swizzled BF16 smem.aux.T_bf16.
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
            &smem.aux.T_bf16[r * GDN_CHUNK + swz64_bf16_c8(r, c8) * 8]) = val;
    }
    __syncthreads();

    // Phase 1.4a: Compute W = T_inv @ (beta * exp(g_cum) * K) in two d0 in {0, 64} slices
    // using disjoint smem.main.wu.B_slice (8 KiB) + smem.main.wu.Out (8 KiB), emitting
    // 100% coalesced 128-bit uint4 global stores to w_out.
    #pragma unroll
    for (int d0 = 0; d0 < GDN_K; d0 += GDN_BD) {
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = iter * BLOCK_THREADS + tid;  // 0..511
            const int r = idx >> 3;                      // 0..63
            const int c8 = idx & 7;                      // 0..7
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r < L) {
                const float scale = smem.beta_exp_g[r];
                const float* src = k + ((t_start + r) * GDN_H + i_h) * GDN_K + d0 + c8 * 8;
                float4 f0 = *reinterpret_cast<const float4*>(src);
                float4 f1 = *reinterpret_cast<const float4*>(src + 4);
                f0.x *= scale; f0.y *= scale; f0.z *= scale; f0.w *= scale;
                f1.x *= scale; f1.y *= scale; f1.z *= scale; f1.w *= scale;
                val = pack_f32x8_to_bf16x8(f0, f1);
            }
            *reinterpret_cast<uint4*>(
                &smem.main.wu.B_slice[r * GDN_BD + swz64_bf16_c8(r, c8) * 8]) = val;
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

        for (int kt = 0; kt <= warp_id; ++kt) {
            const int a_c8 = kt * 2 + (ld_mat >> 1);
            uint32_t a_frag[4];
            ldmatrix_x4(
                a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                smem_u32(&smem.aux.T_bf16[a_row * GDN_CHUNK + swz64_bf16_c8(a_row, a_c8) * 8])
            );

            const int b_row = kt * 16 + (ld_mat & 1) * 8 + ld_row;
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int b_c8 = np * 2 + (ld_mat >> 1);
                uint32_t b0_0, b1_0, b0_1, b1_1;
                ldmatrix_x4_trans(
                    b0_0, b1_0, b0_1, b1_1,
                    smem_u32(&smem.main.wu.B_slice[b_row * GDN_BD + swz64_bf16_c8(b_row, b_c8) * 8])
                );
                mma_m16n8k16_bf16(w_acc[np * 2 + 0], a_frag, b0_0, b1_0);
                mma_m16n8k16_bf16(w_acc[np * 2 + 1], a_frag, b0_1, b1_1);
            }
        }

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int sc0 = swz64_bf16_c8(r0, nt) * 8 + tid_in_g * 2;
            const int sc1 = swz64_bf16_c8(r1, nt) * 8 + tid_in_g * 2;
            *reinterpret_cast<__nv_bfloat162*>(&smem.main.wu.Out[r0 * GDN_BD + sc0]) =
                __floats2bfloat162_rn(w_acc[nt][0], w_acc[nt][1]);
            *reinterpret_cast<__nv_bfloat162*>(&smem.main.wu.Out[r1 * GDN_BD + sc1]) =
                __floats2bfloat162_rn(w_acc[nt][2], w_acc[nt][3]);
        }
        __syncthreads();

        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = iter * BLOCK_THREADS + tid;  // 0..511
            const int r = idx >> 3;                      // 0..63
            const int c8 = idx & 7;                      // 0..7
            if (r < L) {
                const int sc = swz64_bf16_c8(r, c8) * 8;
                const uint4 val =
                    *reinterpret_cast<const uint4*>(&smem.main.wu.Out[r * GDN_BD + sc]);
                __nv_bfloat16* dst =
                    w_out + ((t_start + r) * GDN_HV + i_hv) * GDN_K + d0 + c8 * 8;
                *reinterpret_cast<uint4*>(dst) = val;
            }
        }
    }

    // Phase 1.4b: Compute U = T_inv @ (beta * V) in two d0 in {0, 64} slices using disjoint
    // smem.main.wu.B_slice + smem.main.wu.Out, emitting coalesced uint4 global stores to u_out.
    #pragma unroll
    for (int d0 = 0; d0 < GDN_V; d0 += GDN_BD) {
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = iter * BLOCK_THREADS + tid;  // 0..511
            const int r = idx >> 3;                      // 0..63
            const int c8 = idx & 7;                      // 0..7
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r < L) {
                const float scale = smem.beta[r];
                const __nv_bfloat16* src =
                    v + ((t_start + r) * GDN_HV + i_hv) * GDN_V + d0 + c8 * 8;
                val = load_scaled_bf16x8(src, scale);
            }
            *reinterpret_cast<uint4*>(
                &smem.main.wu.B_slice[r * GDN_BD + swz64_bf16_c8(r, c8) * 8]) = val;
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

        for (int kt = 0; kt <= warp_id; ++kt) {
            const int a_c8 = kt * 2 + (ld_mat >> 1);
            uint32_t a_frag[4];
            ldmatrix_x4(
                a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                smem_u32(&smem.aux.T_bf16[a_row * GDN_CHUNK + swz64_bf16_c8(a_row, a_c8) * 8])
            );

            const int b_row = kt * 16 + (ld_mat & 1) * 8 + ld_row;
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int b_c8 = np * 2 + (ld_mat >> 1);
                uint32_t b0_0, b1_0, b0_1, b1_1;
                ldmatrix_x4_trans(
                    b0_0, b1_0, b0_1, b1_1,
                    smem_u32(&smem.main.wu.B_slice[b_row * GDN_BD + swz64_bf16_c8(b_row, b_c8) * 8])
                );
                mma_m16n8k16_bf16(u_acc[np * 2 + 0], a_frag, b0_0, b1_0);
                mma_m16n8k16_bf16(u_acc[np * 2 + 1], a_frag, b0_1, b1_1);
            }
        }

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int sc0 = swz64_bf16_c8(r0, nt) * 8 + tid_in_g * 2;
            const int sc1 = swz64_bf16_c8(r1, nt) * 8 + tid_in_g * 2;
            *reinterpret_cast<__nv_bfloat162*>(&smem.main.wu.Out[r0 * GDN_BD + sc0]) =
                __floats2bfloat162_rn(u_acc[nt][0], u_acc[nt][1]);
            *reinterpret_cast<__nv_bfloat162*>(&smem.main.wu.Out[r1 * GDN_BD + sc1]) =
                __floats2bfloat162_rn(u_acc[nt][2], u_acc[nt][3]);
        }
        __syncthreads();

        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = iter * BLOCK_THREADS + tid;  // 0..511
            const int r = idx >> 3;                      // 0..63
            const int c8 = idx & 7;                      // 0..7
            if (r < L) {
                const int sc = swz64_bf16_c8(r, c8) * 8;
                const uint4 val =
                    *reinterpret_cast<const uint4*>(&smem.main.wu.Out[r * GDN_BD + sc]);
                __nv_bfloat16* dst =
                    u_out + ((t_start + r) * GDN_HV + i_hv) * GDN_V + d0 + c8 * 8;
                *reinterpret_cast<uint4*>(dst) = val;
            }
        }
    }
}

// Stage 2: Inter-chunk BF16 Tensor-Core state scan and output.
// Grid: (4, N * 48, 1), Block: (128, 1, 1).
namespace {

template <bool Q_BF16, bool COALESCED_O, bool HOISTED_P = false, bool FAST_EXP = false, typename QPtr>
__device__ __forceinline__ void gdn_chunk64_state_scan_impl(
    const QPtr* __restrict__ q,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ u,
    const float* __restrict__ g_cum,
    const __nv_bfloat16* __restrict__ p_in,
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
            smem.exp_g[tid] = (tid < L) ? gdn_expf<FAST_EXP>(gc) : 0.0f;
        }
        __syncthreads();

        const float g_last = smem.g_cum[L - 1];
        const float exp_last = gdn_expf<FAST_EXP>(g_last);
        if (tid < GDN_CHUNK) {
            smem.exp_tail[tid] = (tid < L) ? gdn_expf<FAST_EXP>(g_last - smem.g_cum[tid]) : 0.0f;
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
        //   - When !HOISTED_P: accumulate P_acc = Q @ K^T (lower triangle, BF16 MMA, FP32 acc)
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

        if constexpr (HOISTED_P) {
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
                        if constexpr (Q_BF16) {
                            qv = *reinterpret_cast<const uint4*>(q + qk_off);
                        } else {
                            const float4 q0 = *reinterpret_cast<const float4*>(q + qk_off);
                            const float4 q1 = *reinterpret_cast<const float4*>(q + qk_off + 4);
                            qv = pack_f32x8_to_bf16x8(q0, q1);
                        }
                        const float4 k0_f4 = *reinterpret_cast<const float4*>(k + qk_off);
                        const float4 k1_f4 = *reinterpret_cast<const float4*>(k + qk_off + 4);
                        kv = pack_f32x8_to_bf16x8(k0_f4, k1_f4);
                    }
                    const int sc = swz32_bf16_c8(r, c8) * 8;
                    *reinterpret_cast<uint4*>(&smem.work.qk.Q[r * GDN_BK + sc]) = qv;
                    *reinterpret_cast<uint4*>(&smem.work.qk.K[r * GDN_BK + sc]) = kv;
                }
                __syncthreads();

                // O_acc += Q @ H^T only (causal P hoisted into Stage 1 wy_prep_v5).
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
                __syncthreads();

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

            // Sub-step 2.3 (v5): Load hoisted causal BF16 P[64, 64] via 4 coalesced uint4 loads
            // into smem.work.P (safe: k0=96 already synced before H update).
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int idx = iter * BLOCK_THREADS + tid;  // 0..511
                const int r = idx >> 3;                      // 0..63
                const int c8 = idx & 7;                      // 0..7
                uint4 pv = make_uint4(0u, 0u, 0u, 0u);
                if (r < L) {
                    const __nv_bfloat16* p_src =
                        p_in + ((t_start + r) * GDN_HV + i_hv) * GDN_CHUNK + c8 * 8;
                    pv = *reinterpret_cast<const uint4*>(p_src);
                }
                *reinterpret_cast<uint4*>(
                    &smem.work.P[r * GDN_CHUNK + swz64_bf16_c8(r, c8) * 8]) = pv;
            }
            __syncthreads();
        } else {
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
                        if constexpr (Q_BF16) {
                            qv = *reinterpret_cast<const uint4*>(q + qk_off);
                        } else {
                            const float4 q0 = *reinterpret_cast<const float4*>(q + qk_off);
                            const float4 q1 = *reinterpret_cast<const float4*>(q + qk_off + 4);
                            qv = pack_f32x8_to_bf16x8(q0, q1);
                        }
                        const float4 k0_f4 = *reinterpret_cast<const float4*>(k + qk_off);
                        const float4 k1_f4 = *reinterpret_cast<const float4*>(k + qk_off + 4);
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
                            p00 = p_acc[nt][0] * gdn_expf<FAST_EXP>(g_r0 - g_c0);
                        }
                        if (r0 < L && r0 >= c1) {
                            p01 = p_acc[nt][1] * gdn_expf<FAST_EXP>(g_r0 - g_c1);
                        }
                        if (r1 < L && r1 >= c0) {
                            p10 = p_acc[nt][2] * gdn_expf<FAST_EXP>(g_r1 - g_c0);
                        }
                        if (r1 < L && r1 >= c1) {
                            p11 = p_acc[nt][3] * gdn_expf<FAST_EXP>(g_r1 - g_c1);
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

            if constexpr (COALESCED_O) {
                // Reuse dead smem.Vnew (64x32 BF16) to stage o_acc and emit 100% coalesced
                // 128-bit uint4 global stores (0 B extra smem, 0 ULP vs direct bf16x2 stores).
                __syncthreads();
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int sc0 = swz32_bf16_c8(r0, nt) * 8 + tid_in_g * 2;
                    const int sc1 = swz32_bf16_c8(r1, nt) * 8 + tid_in_g * 2;
                    *reinterpret_cast<__nv_bfloat162*>(&smem.Vnew[r0 * GDN_BV + sc0]) =
                        __floats2bfloat162_rn(o_acc[nt][0], o_acc[nt][1]);
                    *reinterpret_cast<__nv_bfloat162*>(&smem.Vnew[r1 * GDN_BV + sc1]) =
                        __floats2bfloat162_rn(o_acc[nt][2], o_acc[nt][3]);
                }
                __syncthreads();
                #pragma unroll
                for (int iter = 0; iter < 2; ++iter) {
                    const int idx = iter * BLOCK_THREADS + tid;  // 0..255
                    const int r = idx >> 2;                      // 0..63
                    const int c8 = idx & 3;                      // 0..3
                    if (r < L) {
                        const int sc = swz32_bf16_c8(r, c8) * 8;
                        const uint4 val =
                            *reinterpret_cast<const uint4*>(&smem.Vnew[r * GDN_BV + sc]);
                        __nv_bfloat16* o_dst =
                            o + ((t_start + r) * GDN_HV + i_hv) * GDN_V + v0 + c8 * 8;
                        *reinterpret_cast<uint4*>(o_dst) = val;
                    }
                }
            } else {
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

}  // namespace

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 3)
void gdn_chunk64_state_scan_cuda(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ u,
    const float* __restrict__ g_cum,
    __nv_bfloat16* __restrict__ o,
    const float* h0,
    float* ht,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ ssm_state_indices,
    const int32_t* __restrict__ num_accepted_tokens,
    int64_t N,
    int64_t T
) {
    gdn_chunk64_state_scan_impl<false, false, false, false>(
        q, k, w, u, g_cum, nullptr, o, h0, ht, cu_seqlens, ssm_state_indices, num_accepted_tokens, N, T
    );
}

// Wave v16 (Neon A7 / Astra A5): BF16 q input + coalesced uint4 o store via smem.Vnew.
// 0 ULP bit-exact with gdn_chunk64_state_scan_cuda (0 B extra smem, 0 B spills).
extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 3)
void gdn_chunk64_state_scan_v4_cuda(
    const __nv_bfloat16* __restrict__ q,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ u,
    const float* __restrict__ g_cum,
    __nv_bfloat16* __restrict__ o,
    const float* h0,
    float* ht,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ ssm_state_indices,
    const int32_t* __restrict__ num_accepted_tokens,
    int64_t N,
    int64_t T
) {
    gdn_chunk64_state_scan_impl<true, true, false, false>(
        q, k, w, u, g_cum, nullptr, o, h0, ht, cu_seqlens, ssm_state_indices, num_accepted_tokens, N, T
    );
}

// Wave V3 (--gdn-prefill-chunk-v5): BF16 q + coalesced uint4 o + hoisted causal P input
// from Stage 1 wy_prep_v5 (removes p_acc[8][4] -> frees 32 FP32 regs, removes Q @ K^T and
// expf(g_r - g_c) from all 4 v_tile CTAs, loads p_in[64, 64] via 4 coalesced uint4 loads).
extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 3)
void gdn_chunk64_state_scan_v5_cuda(
    const __nv_bfloat16* __restrict__ q,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ u,
    const float* __restrict__ g_cum,
    const __nv_bfloat16* __restrict__ p_in,
    __nv_bfloat16* __restrict__ o,
    const float* h0,
    float* ht,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ ssm_state_indices,
    const int32_t* __restrict__ num_accepted_tokens,
    int64_t N,
    int64_t T
) {
    gdn_chunk64_state_scan_impl<true, true, true, false>(
        q, k, w, u, g_cum, p_in, o, h0, ht, cu_seqlens, ssm_state_indices, num_accepted_tokens, N, T
    );
}

namespace {

__device__ __forceinline__ float4 unpack_bf16x4_u2(uint2 raw) {
    const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 f0 = __bfloat1622float2(lo);
    const float2 f1 = __bfloat1622float2(hi);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float4 load_bf16x4_as_f32_chunk(const __nv_bfloat16* ptr) {
    return unpack_bf16x4_u2(*reinterpret_cast<const uint2*>(ptr));
}

__device__ __forceinline__ __nv_bfloat162 u32_as_bf16x2(uint32_t word) {
    return *reinterpret_cast<const __nv_bfloat162*>(&word);
}

__device__ __forceinline__ void load_and_update_conv_state_ch(
    __nv_bfloat16* __restrict__ prior,
    int64_t pos0,
    int64_t pos1,
    __nv_bfloat16 xl0,
    __nv_bfloat16 xl1,
    __nv_bfloat16 xl2,
    float& c0_out,
    float& c1_out,
    float& c2_out
) {
    const __nv_bfloat16 s0 = prior[0];
    const __nv_bfloat16 s1 = prior[1];
    const __nv_bfloat16 s2 = prior[2];
    c0_out = __bfloat162float(s0);
    c1_out = __bfloat162float(s1);
    c2_out = __bfloat162float(s2);
    // Exact parity with gdn_conv_final_state_kernel for seq_len == 1, 2, >= 3:
    //   seq_len == 1: pos0=-2 -> s1, pos1=-1 -> s2, pos2=0 -> xl2
    //   seq_len == 2: pos0=-1 -> s2, pos1=0 -> xl1, pos2=1 -> xl2
    //   seq_len >= 3: pos0>=0 -> xl0, pos1>=0 -> xl1, pos2>=0 -> xl2
    prior[0] = (pos0 >= 0) ? xl0 : ((pos0 == -2) ? s1 : s2);
    prior[1] = (pos1 >= 0) ? xl1 : s2;
    prior[2] = xl2;
}

}  // namespace

// Stage 0 (Wave P5a): Fused prefill causal conv1d (K=4) + SiLU + final
// conv_state update + L2-normalized FP32 q/k + BF16 v + direct in_proj_ba
// decay/beta.
//
// Race-free single-launch design:
//   Each CTA covers up to 64 tokens (4 independent warps x 16 tokens/warp) for
//   one (sequence, 128-channel chunk). Every warp with (tile_idx > 0 || warp_id > 0)
//   starts at local_start >= 16 >= 3, so it reads its 3-tap halo solely from
//   read-only x_ptr and NEVER touches conv_state_ptr. Only (tile_idx == 0 &&
//   warp_id == 0) reads initial conv_state[slot] into registers AND writes the
//   final 3 history taps back to conv_state[slot], eliminating any WAR race
//   with zero inter-CTA sync, 0 B smem, and 0 B spills/stack.
//
// Grid: (cdiv(M, 64), B * 80, 1), Block: (128, 1, 1) (4 warps).
// Alignment: x_ptr, w_ptr, q_ptr, k_ptr, v_ptr, o_ptr (if non-null) must be
// 8-byte aligned (w_ptr 16-byte aligned) and stride_x_token / stride_o_token
// multiples of 4.
namespace {

template <bool Q_BF16, bool DIRECT_G = false, bool FAST_EXP = false, typename QPtr, typename KPtr>
__device__ __forceinline__ void gdn_conv_prepare_ba_prefill_impl(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ conv_state_ptr,
    const int32_t* __restrict__ conv_state_indices_ptr,
    const int32_t* __restrict__ num_accepted_tokens_ptr,
    const int32_t* __restrict__ query_start_loc_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    QPtr* __restrict__ q_ptr,
    KPtr* __restrict__ k_ptr,
    __nv_bfloat16* __restrict__ v_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ ba_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    float* __restrict__ decay_ptr,
    float* __restrict__ beta_ptr,
    float scale,
    float softplus_beta,
    float softplus_threshold,
    int32_t batch,
    int32_t num_cache_lines,
    int64_t stride_x_token,
    int64_t stride_o_token
) {
    if (batch <= 0 || (stride_x_token & 3) != 0 ||
        (o_ptr != nullptr && (stride_o_token & 3) != 0)) {
        return;
    }

    const int64_t tile_idx = static_cast<int64_t>(blockIdx.x);
    const int i_nc = static_cast<int>(blockIdx.y);
    const int idx_seq = i_nc / GDN_CONV_CHUNKS;
    const int chunk = i_nc % GDN_CONV_CHUNKS;
    if (idx_seq >= batch) {
        return;
    }

    const int64_t conv_state_idx = static_cast<int64_t>(
        conv_state_indices_ptr[static_cast<int64_t>(idx_seq) * GDN_INDICES_SEQ_STRIDE]);
    if (conv_state_idx <= 0 || conv_state_idx >= static_cast<int64_t>(num_cache_lines)) {
        return;
    }

    const int64_t bos = static_cast<int64_t>(query_start_loc_ptr[idx_seq]);
    const int64_t eos = static_cast<int64_t>(query_start_loc_ptr[idx_seq + 1]);
    const int64_t seq_len = eos - bos;
    if (seq_len <= 0) {
        return;
    }

    const int64_t accepted_offset =
        static_cast<int64_t>(num_accepted_tokens_ptr[idx_seq]) - 1;
    if (accepted_offset < 0 || accepted_offset + 2 >= GDN_CONV_STATE_STRIDE) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t local_start =
        tile_idx * GDN_CHUNK + static_cast<int64_t>(warp_id) * GDN_CONV_PREFILL_WARP_T;
    if (local_start >= seq_len) {
        return;
    }
    const int L_warp = static_cast<int>(
        (seq_len - local_start) < GDN_CONV_PREFILL_WARP_T
            ? (seq_len - local_start)
            : GDN_CONV_PREFILL_WARP_T);
    const int64_t t_warp = bos + local_start;

    // For value chunks (chunk in 32..79 -> head in 0..47), compute decay & beta
    // in parallel across lanes 0..L_warp-1 BEFORE loading conv weights/state to
    // minimize live register pressure inside the token loop.
    if (chunk >= 2 * GDN_H) {
        const int head = chunk - 2 * GDN_H;
        if (lane < L_warp) {
            const int64_t tok = t_warp + lane;
            const int64_t gate_offset = tok * GDN_HV + head;
            const int64_t ba_row = tok * GDN_BA_STRIDE;
            // in_proj_ba layout is [b(0..48), a(48..96)] per token (see split_ba_bf16).
            const float b_val = __bfloat162float(ba_ptr[ba_row + head]);
            const float a_val = __bfloat162float(ba_ptr[ba_row + GDN_HV + head]);
            const float x_gate = a_val + __bfloat162float(dt_bias_ptr[head]);
            const float bx = softplus_beta * x_gate;
            const float softplus_x =
                (bx <= softplus_threshold)
                    ? ((1.0f / softplus_beta) * logf(1.0f + gdn_expf<FAST_EXP>(bx)))
                    : x_gate;
            const float g = -gdn_expf<FAST_EXP>(A_log_ptr[head]) * softplus_x;
            if constexpr (DIRECT_G) {
                // Match reference `fminf(logf(fmaxf(expf(g), 1e-38f)), 0.0f)`:
                // `logf(1e-38f) == -87.4982300f` prevents finite gate overflow
                // (`A_log=88, x_gate=20 -> g=-Inf`) or NaN from reaching the
                // causal diagonal `g_r - g_c` as `-Inf - -Inf = NaN`.
                constexpr float kMinLogDecay = -87.4982300f;
                decay_ptr[gate_offset] = fminf(fmaxf(g, kMinLogDecay), 0.0f);
            } else {
                decay_ptr[gate_offset] = expf(g);
            }
            beta_ptr[gate_offset] = 1.0f / (1.0f + gdn_expf<FAST_EXP>(-b_val));
        }
    }

    const int64_t feat_base =
        static_cast<int64_t>(chunk) * GDN_K + static_cast<int64_t>(lane) * 4;

    // Load 4 channels x 4 taps of conv1d weights via two 128-bit coalesced loads.
    const uint4 w_raw0 = *reinterpret_cast<const uint4*>(w_ptr + feat_base * 4);
    const uint4 w_raw1 = *reinterpret_cast<const uint4*>(w_ptr + feat_base * 4 + 8);
    const float4 w0 = unpack_bf16x4_u2(make_uint2(w_raw0.x, w_raw0.y));
    const float4 w1 = unpack_bf16x4_u2(make_uint2(w_raw0.z, w_raw0.w));
    const float4 w2 = unpack_bf16x4_u2(make_uint2(w_raw1.x, w_raw1.y));
    const float4 w3 = unpack_bf16x4_u2(make_uint2(w_raw1.z, w_raw1.w));

    // Initialize 3-tap sliding window (c0, c1, c2) in FP32 registers.
    float4 c0, c1, c2;
    if (local_start == 0) {
        // Only (tile_idx == 0 && warp_id == 0) enters here for this (seq, chunk).
        const int64_t pos0 = seq_len - 3;
        const int64_t pos1 = seq_len - 2;
        const int64_t pos2 = seq_len - 1;
        const uint2 r0 = (pos0 >= 0)
            ? *reinterpret_cast<const uint2*>(x_ptr + (bos + pos0) * stride_x_token + feat_base)
            : make_uint2(0u, 0u);
        const uint2 r1 = (pos1 >= 0)
            ? *reinterpret_cast<const uint2*>(x_ptr + (bos + pos1) * stride_x_token + feat_base)
            : make_uint2(0u, 0u);
        const uint2 r2 = *reinterpret_cast<const uint2*>(
            x_ptr + (bos + pos2) * stride_x_token + feat_base);

        const __nv_bfloat162 r0_lo = u32_as_bf16x2(r0.x);
        const __nv_bfloat162 r0_hi = u32_as_bf16x2(r0.y);
        const __nv_bfloat162 r1_lo = u32_as_bf16x2(r1.x);
        const __nv_bfloat162 r1_hi = u32_as_bf16x2(r1.y);
        const __nv_bfloat162 r2_lo = u32_as_bf16x2(r2.x);
        const __nv_bfloat162 r2_hi = u32_as_bf16x2(r2.y);

        __nv_bfloat16* prior0 =
            conv_state_ptr + conv_state_idx * GDN_CONV_STATE_SEQ_STRIDE +
            feat_base * GDN_CONV_STATE_STRIDE + accepted_offset;
        load_and_update_conv_state_ch(
            prior0, pos0, pos1,
            __low2bfloat16(r0_lo), __low2bfloat16(r1_lo), __low2bfloat16(r2_lo),
            c0.x, c1.x, c2.x);
        load_and_update_conv_state_ch(
            prior0 + GDN_CONV_STATE_STRIDE, pos0, pos1,
            __high2bfloat16(r0_lo), __high2bfloat16(r1_lo), __high2bfloat16(r2_lo),
            c0.y, c1.y, c2.y);
        load_and_update_conv_state_ch(
            prior0 + 2 * GDN_CONV_STATE_STRIDE, pos0, pos1,
            __low2bfloat16(r0_hi), __low2bfloat16(r1_hi), __low2bfloat16(r2_hi),
            c0.z, c1.z, c2.z);
        load_and_update_conv_state_ch(
            prior0 + 3 * GDN_CONV_STATE_STRIDE, pos0, pos1,
            __high2bfloat16(r0_hi), __high2bfloat16(r1_hi), __high2bfloat16(r2_hi),
            c0.w, c1.w, c2.w);
    } else {
        // local_start >= 16 >= 3: read 3-tap halo strictly from read-only x_ptr.
        c0 = load_bf16x4_as_f32_chunk(x_ptr + (t_warp - 3) * stride_x_token + feat_base);
        c1 = load_bf16x4_as_f32_chunk(x_ptr + (t_warp - 2) * stride_x_token + feat_base);
        c2 = load_bf16x4_as_f32_chunk(x_ptr + (t_warp - 1) * stride_x_token + feat_base);
    }

    for (int i = 0; i < L_warp; ++i) {
        const int64_t tok = t_warp + i;
        const float4 c3 = load_bf16x4_as_f32_chunk(x_ptr + tok * stride_x_token + feat_base);

        const float s0 = fmaf(c3.x, w0.w, fmaf(c2.x, w0.z, fmaf(c1.x, w0.y, c0.x * w0.x)));
        const float s1 = fmaf(c3.y, w1.w, fmaf(c2.y, w1.z, fmaf(c1.y, w1.y, c0.y * w1.x)));
        const float s2 = fmaf(c3.z, w2.w, fmaf(c2.z, w2.z, fmaf(c1.z, w2.y, c0.z * w2.x)));
        const float s3 = fmaf(c3.w, w3.w, fmaf(c2.w, w3.z, fmaf(c1.w, w3.y, c0.w * w3.x)));

        c0 = c1;
        c1 = c2;
        c2 = c3;

        const float silu0 = s0 / (1.0f + gdn_expf<FAST_EXP>(-s0));
        const float silu1 = s1 / (1.0f + gdn_expf<FAST_EXP>(-s1));
        const float silu2 = s2 / (1.0f + gdn_expf<FAST_EXP>(-s2));
        const float silu3 = s3 / (1.0f + gdn_expf<FAST_EXP>(-s3));

        const __nv_bfloat162 b01 = __floats2bfloat162_rn(silu0, silu1);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(silu2, silu3);

        if (o_ptr != nullptr) {
            uint2 raw_o;
            raw_o.x = *reinterpret_cast<const uint32_t*>(&b01);
            raw_o.y = *reinterpret_cast<const uint32_t*>(&b23);
            *reinterpret_cast<uint2*>(o_ptr + tok * stride_o_token + feat_base) = raw_o;
        }

        if (chunk < 2 * GDN_H) {
            const float2 r01 = __bfloat1622float2(b01);
            const float2 r23 = __bfloat1622float2(b23);
            float sq = fmaf(r01.x, r01.x,
                       fmaf(r01.y, r01.y,
                       fmaf(r23.x, r23.x, r23.y * r23.y)));
            #pragma unroll
            for (int offset = 16; offset >= 1; offset >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, offset);
            }
            const float inv = rsqrtf(sq + 1e-6f);
            if (chunk < GDN_H) {
                const float q0 = (r01.x * inv) * scale;
                const float q1 = (r01.y * inv) * scale;
                const float q2 = (r23.x * inv) * scale;
                const float q3 = (r23.y * inv) * scale;
                const int64_t q_off = tok * GDN_KEY_DIM + static_cast<int64_t>(chunk) * GDN_K +
                                      static_cast<int64_t>(lane) * 4;
                if constexpr (Q_BF16) {
                    const uint2 q_out = make_uint2(pack_bf16x2(q0, q1), pack_bf16x2(q2, q3));
                    *reinterpret_cast<uint2*>(q_ptr + q_off) = q_out;
                } else {
                    const float4 q_out = make_float4(q0, q1, q2, q3);
                    *reinterpret_cast<float4*>(q_ptr + q_off) = q_out;
                }
            } else {
                const int head = chunk - GDN_H;
                const float4 k_out = make_float4(
                    r01.x * inv,
                    r01.y * inv,
                    r23.x * inv,
                    r23.y * inv);
                if constexpr (sizeof(KPtr) == sizeof(__nv_bfloat16)) {
                    KPtr* dst = k_ptr + tok * GDN_KEY_DIM + head * GDN_K + lane * 4;
                    *reinterpret_cast<uint2*>(dst) = make_uint2(
                        pack_bf16x2(k_out.x, k_out.y), pack_bf16x2(k_out.z, k_out.w));
                } else {
                    *reinterpret_cast<float4*>(
                        k_ptr + tok * GDN_KEY_DIM + static_cast<int64_t>(head) * GDN_K +
                        static_cast<int64_t>(lane) * 4) = k_out;
                }
            }
        } else {
            const int head = chunk - 2 * GDN_H;
            uint2 raw_v;
            raw_v.x = *reinterpret_cast<const uint32_t*>(&b01);
            raw_v.y = *reinterpret_cast<const uint32_t*>(&b23);
            *reinterpret_cast<uint2*>(
                v_ptr + tok * GDN_VALUE_DIM + static_cast<int64_t>(head) * GDN_V +
                static_cast<int64_t>(lane) * 4) = raw_v;
        }
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(BLOCK_THREADS)
void gdn_conv_prepare_ba_prefill_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ conv_state_ptr,
    const int32_t* __restrict__ conv_state_indices_ptr,
    const int32_t* __restrict__ num_accepted_tokens_ptr,
    const int32_t* __restrict__ query_start_loc_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    float* __restrict__ q_ptr,
    float* __restrict__ k_ptr,
    __nv_bfloat16* __restrict__ v_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ ba_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    float* __restrict__ decay_ptr,
    float* __restrict__ beta_ptr,
    float scale,
    float softplus_beta,
    float softplus_threshold,
    int32_t batch,
    int32_t num_cache_lines,
    int64_t stride_x_token,
    int64_t stride_o_token
) {
    gdn_conv_prepare_ba_prefill_impl<false>(
        x_ptr, w_ptr, conv_state_ptr, conv_state_indices_ptr, num_accepted_tokens_ptr,
        query_start_loc_ptr, o_ptr, q_ptr, k_ptr, v_ptr, A_log_ptr, ba_ptr, dt_bias_ptr,
        decay_ptr, beta_ptr, scale, softplus_beta, softplus_threshold, batch, num_cache_lines,
        stride_x_token, stride_o_token
    );
}

// Wave v16 (Neon A7): Fused prefill conv+prepare emitting BF16 q directly
// (0 ULP bit-exact with gdn_chunk64_state_scan_v4_cuda, 2x less q HBM traffic).
extern "C" __global__ __launch_bounds__(BLOCK_THREADS)
void gdn_conv_prepare_ba_prefill_v4_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ conv_state_ptr,
    const int32_t* __restrict__ conv_state_indices_ptr,
    const int32_t* __restrict__ num_accepted_tokens_ptr,
    const int32_t* __restrict__ query_start_loc_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    __nv_bfloat16* __restrict__ q_ptr,
    float* __restrict__ k_ptr,
    __nv_bfloat16* __restrict__ v_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ ba_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    float* __restrict__ decay_ptr,
    float* __restrict__ beta_ptr,
    float scale,
    float softplus_beta,
    float softplus_threshold,
    int32_t batch,
    int32_t num_cache_lines,
    int64_t stride_x_token,
    int64_t stride_o_token
) {
    gdn_conv_prepare_ba_prefill_impl<true, false, false>(
        x_ptr, w_ptr, conv_state_ptr, conv_state_indices_ptr, num_accepted_tokens_ptr,
        query_start_loc_ptr, o_ptr, q_ptr, k_ptr, v_ptr, A_log_ptr, ba_ptr, dt_bias_ptr,
        decay_ptr, beta_ptr, scale, softplus_beta, softplus_threshold, batch, num_cache_lines,
        stride_x_token, stride_o_token
    );
}

// Wave V3 (--gdn-prefill-chunk-v5): Fused prefill conv+prepare emitting BF16 q and direct
// log-decay `fminf(g, 0.0f)` into `decay_ptr` (reusing scratch.decay, 0 B extra VRAM; paired
// strictly with gdn_chunk64_wy_prep_v5_cuda under GdnKernels::CudaChunk && tokens >= 64).
extern "C" __global__ __launch_bounds__(BLOCK_THREADS)
void gdn_conv_prepare_ba_prefill_v5_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ conv_state_ptr,
    const int32_t* __restrict__ conv_state_indices_ptr,
    const int32_t* __restrict__ num_accepted_tokens_ptr,
    const int32_t* __restrict__ query_start_loc_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    __nv_bfloat16* __restrict__ q_ptr,
    float* __restrict__ k_ptr,
    __nv_bfloat16* __restrict__ v_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ ba_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    float* __restrict__ decay_ptr,
    float* __restrict__ beta_ptr,
    float scale,
    float softplus_beta,
    float softplus_threshold,
    int32_t batch,
    int32_t num_cache_lines,
    int64_t stride_x_token,
    int64_t stride_o_token
) {
    gdn_conv_prepare_ba_prefill_impl<true, true, false>(
        x_ptr, w_ptr, conv_state_ptr, conv_state_indices_ptr, num_accepted_tokens_ptr,
        query_start_loc_ptr, o_ptr, q_ptr, k_ptr, v_ptr, A_log_ptr, ba_ptr, dt_bias_ptr,
        decay_ptr, beta_ptr, scale, softplus_beta, softplus_threshold, batch, num_cache_lines,
        stride_x_token, stride_o_token
    );
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS)
void gdn_conv_prepare_ba_prefill_v6_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ conv_state_ptr,
    const int32_t* __restrict__ conv_state_indices_ptr,
    const int32_t* __restrict__ num_accepted_tokens_ptr,
    const int32_t* __restrict__ query_start_loc_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    __nv_bfloat16* __restrict__ q_ptr,
    __nv_bfloat16* __restrict__ k_ptr,
    __nv_bfloat16* __restrict__ v_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ ba_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    float* __restrict__ decay_ptr,
    float* __restrict__ beta_ptr,
    float scale,
    float softplus_beta,
    float softplus_threshold,
    int32_t batch,
    int32_t num_cache_lines,
    int64_t stride_x_token,
    int64_t stride_o_token
) {
    gdn_conv_prepare_ba_prefill_impl<true, true, false>(
        x_ptr, w_ptr, conv_state_ptr, conv_state_indices_ptr, num_accepted_tokens_ptr,
        query_start_loc_ptr, o_ptr, q_ptr, k_ptr, v_ptr, A_log_ptr, ba_ptr, dt_bias_ptr,
        decay_ptr, beta_ptr, scale, softplus_beta, softplus_threshold, batch, num_cache_lines,
        stride_x_token, stride_o_token
    );
}

namespace {

using Bf16 = __nv_bfloat16;
constexpr int V6_TRIANGLE = GDN_CHUNK * (GDN_CHUNK + 1) / 2;

struct alignas(16) WyV6Smem {
    Bf16 key[64 * 128];
    float qk[V6_TRIANGLE];
    float kk[V6_TRIANGLE];
    union {
        Bf16 query[64 * 128];
        float inverse[64 * 64];
        struct {
            Bf16 operand[64 * 64];
            Bf16 output[64 * 64];
        } wy;
    } work;
    Bf16 inverse_bf16[64 * 64];
    float cumulative[64];
    float beta[64];
    float beta_exp[64];
    float half_sum;
};

static_assert(sizeof(WyV6Smem) == 58384);

__device__ __forceinline__ Bf16* tile64(Bf16* tile, int row, int col8) {
    return tile + row * 64 + swz64_bf16_c8(row, col8) * 8;
}

__device__ __forceinline__ const Bf16* tile128(const Bf16* tile, int row, int col8) {
    return tile + row * 128 + swz128_bf16_c8(row, col8) * 8;
}

__device__ __forceinline__ int triangle_index(int row, int col) {
    return row * (row + 1) / 2 + col;
}

__device__ __forceinline__ void v6_load_a(
    uint32_t (&frag)[4], const Bf16* tile, int row, int col8
) {
    ldmatrix_x4(frag[0], frag[1], frag[2], frag[3], smem_u32(tile128(tile, row, col8)));
}

__device__ __forceinline__ void v6_qk_kk(
    WyV6Smem& smem, int warp, int lane
) {
    for (int tile = warp; tile < 10; tile += NUM_WARPS) {
        const int m = tile < 1 ? 0 : tile < 3 ? 1 : tile < 6 ? 2 : 3;
        const int n = tile - m * (m + 1) / 2;
        const int ld_mat = lane >> 3;
        const int ld_row = lane & 7;
        const int a_row = m * 16 + (ld_mat & 1) * 8 + ld_row;
        const int b_row = n * 16 + (ld_mat & 1) * 8 + ld_row;
        float qk[2][4] = {};
        float kk[2][4] = {};
        #pragma unroll 1
        for (int d = 0; d < GDN_K / 8; d += 2) {
            const int col8 = d + (ld_mat >> 1);
            uint32_t b[4];
            v6_load_a(b, smem.key, b_row, col8);
            uint32_t a[4];
            v6_load_a(a, smem.work.query, a_row, col8);
            mma_m16n8k16_bf16(qk[0], a, b[0], b[2]);
            mma_m16n8k16_bf16(qk[1], a, b[1], b[3]);
            v6_load_a(a, smem.key, a_row, col8);
            mma_m16n8k16_bf16(kk[0], a, b[0], b[2]);
            mma_m16n8k16_bf16(kk[1], a, b[1], b[3]);
        }
        const int row = m * 16 + (lane >> 2);
        const int col = n * 16 + (lane & 3) * 2;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = row + (e >> 1) * 8;
                const int c = col + half * 8 + (e & 1);
                if (c <= r) {
                    const int i = triangle_index(r, c);
                    smem.qk[i] = qk[half][e];
                    smem.kk[i] = kk[half][e];
                }
            }
        }
    }
}

__device__ __forceinline__ uint32_t tf32(float value) {
    uint32_t bits;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(bits) : "f"(value));
    return bits;
}

__device__ __forceinline__ void mma_tf32(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])
    );
}

// A and B are submatrices of the swizzled FP32 inverse workspace. The upper
// right quadrant holds the intermediate product, disjoint from both inputs.
template <int Inner, bool Negate>
__device__ __forceinline__ void v6_inverse_product(
    float* t, int lane, int ar, int ac, int br, int bc, int dr, int dc
) {
    const int row = lane >> 2;
    const int pair = lane & 3;
    float d[4] = {};
    #pragma unroll 1
    for (int k = 0; k < Inner; k += 8) {
        const int ka = ac + k + pair;
        const int kb = br + k + pair;
        const uint32_t a[4] = {
            tf32(t[swz64_f32(ar + row, ka)]),
            tf32(t[swz64_f32(ar + row + 8, ka)]),
            tf32(t[swz64_f32(ar + row, ka + 4)]),
            tf32(t[swz64_f32(ar + row + 8, ka + 4)]),
        };
        const uint32_t b[2] = {
            tf32(t[swz64_f32(kb, bc + row)]),
            tf32(t[swz64_f32(kb + 4, bc + row)]),
        };
        mma_tf32(d, a, b);
    }
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        t[swz64_f32(dr + row + (e >> 1) * 8, dc + pair * 2 + (e & 1))] =
            Negate ? -d[e] : d[e];
    }
}

__device__ __forceinline__ void v6_invert(float* t, int warp, int lane) {
    const int base = warp * 16;
    const int col = lane & 15;
    const int half = lane >> 4;
    if (half == 0) {
        t[swz64_f32(base + col, base + col)] = 1.0f;
    }
    __syncwarp();
    for (int r = 1; r < 16; ++r) {
        float sum = 0.0f;
        for (int k = col + half; k < r; k += 2) {
            sum = fmaf(t[swz64_f32(base + r, base + k)],
                       t[swz64_f32(base + k, base + col)], sum);
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        __syncwarp();
        if (half == 0 && col < r) {
            t[swz64_f32(base + r, base + col)] = -sum;
        }
        __syncwarp();
    }
    __syncthreads();

    const int pair = (warp >> 1) * 32;
    const int c8 = (warp & 1) * 8;
    v6_inverse_product<16, false>(t, lane, pair + 16, pair, pair, pair + c8, pair / 2, 32 + c8);
    __syncthreads();
    v6_inverse_product<16, true>(t, lane, pair + 16, pair + 16, pair / 2, 32 + c8, pair + 16, pair + c8);
    __syncthreads();

    const int c = warp * 8;
    v6_inverse_product<32, false>(t, lane, 32, 0, 0, c, 0, 32 + c);
    v6_inverse_product<32, false>(t, lane, 48, 0, 0, c, 16, 32 + c);
    __syncthreads();
    // All reads of the lower-left A have finished. Reuse it for the result.
    v6_inverse_product<32, true>(t, lane, 32, 32, 0, 32 + c, 32, c);
    v6_inverse_product<32, true>(t, lane, 48, 32, 0, 32 + c, 48, c);
    __syncthreads();
}

__device__ __forceinline__ void v6_wy_multiply(
    WyV6Smem& smem, int warp, int lane, int length, const Bf16* v, Bf16* w, Bf16* u
) {
    const int tid = warp * 32 + lane;
    const int ld_mat = lane >> 3;
    const int ld_row = lane & 7;
    const int a_row = warp * 16 + (ld_mat & 1) * 8 + ld_row;
    for (int slice = 0; slice < 4; ++slice) {
        const bool is_w = slice < 2;
        const int col_base = (slice & 1) * 64;
        #pragma unroll 1
        for (int i = tid; i < 64 * 8; i += BLOCK_THREADS) {
            const int r = i >> 3;
            const int c8 = i & 7;
            uint4 data = {};
            if (r < length) {
                // V5 scales FP32 K before rounding; v6 scales the resident BF16 K.
                const Bf16* src = is_w
                    ? tile128(smem.key, r, col_base / 8 + c8)
                    : v + r * GDN_HV * GDN_V + col_base + c8 * 8;
                data = load_scaled_bf16x8(src, is_w ? smem.beta_exp[r] : smem.beta[r]);
            }
            *reinterpret_cast<uint4*>(tile64(smem.work.wy.operand, r, c8)) = data;
        }
        __syncthreads();
        float accum[8][4] = {};
        for (int kt = 0; kt <= warp; ++kt) {
            uint32_t a[4];
            ldmatrix_x4(a[0], a[1], a[2], a[3],
                        smem_u32(tile64(smem.inverse_bf16, a_row, kt * 2 + (ld_mat >> 1))));
            const int b_row = kt * 16 + (ld_mat & 1) * 8 + ld_row;
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4_trans(b0, b1, b2, b3,
                    smem_u32(tile64(smem.work.wy.operand, b_row, np * 2 + (ld_mat >> 1))));
                mma_m16n8k16_bf16(accum[2 * np], a, b0, b1);
                mma_m16n8k16_bf16(accum[2 * np + 1], a, b2, b3);
            }
        }
        const int row = warp * 16 + (lane >> 2);
        const int pair = (lane & 3) * 2;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            *reinterpret_cast<uint32_t*>(tile64(smem.work.wy.output, row, j) + pair) =
                pack_bf16x2(accum[j][0], accum[j][1]);
            *reinterpret_cast<uint32_t*>(tile64(smem.work.wy.output, row + 8, j) + pair) =
                pack_bf16x2(accum[j][2], accum[j][3]);
        }
        __syncthreads();
        Bf16* dst = is_w ? w : u;
        #pragma unroll 1
        for (int i = tid; i < 64 * 8; i += BLOCK_THREADS) {
            const int r = i >> 3;
            const int c8 = i & 7;
            if (r < length) {
                *reinterpret_cast<uint4*>(dst + r * GDN_HV * 128 + col_base + c8 * 8) =
                    *reinterpret_cast<const uint4*>(tile64(smem.work.wy.output, r, c8));
            }
        }
        // The next slice can write its disjoint operand during these stores.
    }
    __syncthreads();
}

}  // namespace

extern "C" __global__ __maxnreg__(80)
void gdn_chunk64_wy_prep_v6_cuda(
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const Bf16* __restrict__ q,
    const Bf16* __restrict__ k,
    const Bf16* __restrict__ v,
    Bf16* __restrict__ w_out,
    Bf16* __restrict__ u_out,
    float* __restrict__ g_cum_out,
    Bf16* __restrict__ p_out,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ ssm_state_indices,
    const int32_t* __restrict__ num_accepted_tokens,
    int64_t N,
    int64_t T
) {
    const int seq = blockIdx.y / GDN_H;
    const int kh = blockIdx.y % GDN_H;
    if (seq >= N) {
        return;
    }
    const int start = cu_seqlens[seq] + blockIdx.x * GDN_CHUNK;
    const int length = min(cu_seqlens[seq + 1] - start, GDN_CHUNK);
    const int accepted = num_accepted_tokens[seq];
    if (length <= 0 || accepted <= 0 || accepted > GDN_INDICES_SEQ_STRIDE
        || ssm_state_indices[seq * GDN_INDICES_SEQ_STRIDE + accepted - 1] <= 0) {
        return;
    }

    extern __shared__ __align__(16) unsigned char wy_v6_smem[];
    auto& smem = *reinterpret_cast<WyV6Smem*>(wy_v6_smem);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll 1
    for (int i = tid; i < 64 * 16; i += BLOCK_THREADS) {
        const int r = i >> 4;
        const int c8 = i & 15;
        const int64_t offset = (static_cast<int64_t>(start + r) * GDN_H + kh) * GDN_K + c8 * 8;
        const int dst = r * 128 + swz128_bf16_c8(r, c8) * 8;
        const uint4 zero = {};
        *reinterpret_cast<uint4*>(smem.work.query + dst) =
            r < length ? *reinterpret_cast<const uint4*>(q + offset) : zero;
        *reinterpret_cast<uint4*>(smem.key + dst) =
            r < length ? *reinterpret_cast<const uint4*>(k + offset) : zero;
    }
    __syncthreads();
    v6_qk_kk(smem, warp, lane);
    __syncthreads();

    #pragma unroll 1
    for (int g_idx = 0; g_idx < GDN_GROUP; ++g_idx) {
        const int hv = kh * GDN_GROUP + g_idx;
        const int64_t head_base = static_cast<int64_t>(start) * GDN_HV + hv;
        if (tid < GDN_CHUNK) {
            float gc = tid < length
                ? fminf(fmaxf(decay[head_base + tid * GDN_HV], -87.4982300f), 0.0f) : 0.0f;
            #pragma unroll
            for (int delta = 1; delta < 32; delta *= 2) {
                const float prev = __shfl_up_sync(0xffffffffu, gc, delta);
                if (lane >= delta) {
                    gc += prev;
                }
            }
            if (tid == 31) {
                smem.half_sum = gc;
            }
            smem.cumulative[tid] = gc;
        }
        __syncthreads();
        if (tid < GDN_CHUNK) {
            float gc = smem.cumulative[tid];
            if (tid >= 32) {
                gc += smem.half_sum;
                smem.cumulative[tid] = gc;
            }
            const float b = tid < length ? beta[head_base + tid * GDN_HV] : 0.0f;
            smem.beta[tid] = b;
            smem.beta_exp[tid] = tid < length ? b * expf(gc) : 0.0f;
            if (tid < length) {
                g_cum_out[head_base + tid * GDN_HV] = gc;
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int i = tid; i < 64 * 32; i += BLOCK_THREADS) {
            const int r = i >> 5;
            const int c = (i & 31) * 2;
            float p[2] = {};
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                float a = 0.0f;
                if (r < length && c + e <= r) {
                    const float exp_diff = expf(smem.cumulative[r] - smem.cumulative[c + e]);
                    const int j = triangle_index(r, c + e);
                    p[e] = smem.qk[j] * exp_diff;
                    if (c + e < r) {
                        a = (smem.beta[r] * exp_diff) * smem.kk[j];
                    }
                }
                smem.work.inverse[swz64_f32(r, c + e)] = a;
            }
            *reinterpret_cast<uint32_t*>(tile64(smem.inverse_bf16, r, c / 8) + (c & 7)) =
                pack_bf16x2(p[0], p[1]);
        }
        __syncthreads();
        #pragma unroll 1
        for (int i = tid; i < 64 * 8; i += BLOCK_THREADS) {
            const int r = i >> 3;
            const int c8 = i & 7;
            if (r < length) {
                *reinterpret_cast<uint4*>(p_out + (head_base + r * GDN_HV) * 64 + c8 * 8) =
                    *reinterpret_cast<const uint4*>(tile64(smem.inverse_bf16, r, c8));
            }
        }
        v6_invert(smem.work.inverse, warp, lane);

        #pragma unroll 1
        for (int i = tid; i < 64 * 8; i += BLOCK_THREADS) {
            const int r = i >> 3;
            const int c8 = i & 7;
            uint4 data = {};
            // Upper triangle was overwritten by intermediate inverse products.
            if (r / 16 >= c8 / 2) {
                const float* src = smem.work.inverse + swz64_f32(r, c8 * 8);
                const float4 lo = *reinterpret_cast<const float4*>(src);
                const float4 hi = *reinterpret_cast<const float4*>(
                    smem.work.inverse + swz64_f32(r, c8 * 8 + 4));
                data = pack_f32x8_to_bf16x8(lo, hi);
            }
            *reinterpret_cast<uint4*>(tile64(smem.inverse_bf16, r, c8)) = data;
        }
        __syncthreads();
        v6_wy_multiply(smem, warp, lane, length, v + head_base * GDN_V,
                       w_out + head_base * GDN_K, u_out + head_base * GDN_V);
    }
}

namespace {

struct alignas(16) ScanV6Smem {
    float state[32 * 128];
    union {
        Bf16 state[32 * 128];
        Bf16 attn[64 * 64];
        Bf16 key_hi[64 * 64];
    } reuse;
    Bf16 value[64 * 32];
    Bf16 value_scaled[64 * 32];
    Bf16 weight[64 * 64];
    Bf16 query[64 * 64];
    Bf16 key[64 * 64];
    float exp_row[64];
    float exp_tail[64];
    float exp_last;
};

static_assert(sizeof(ScanV6Smem) == 57872);

__device__ __forceinline__ void v6_copy_tile64(
    Bf16* dst, const Bf16* src, int stride, int length
) {
    #pragma unroll
    for (int i = threadIdx.x; i < 64 * 8; i += BLOCK_THREADS) {
        const int r = i >> 3;
        const int c8 = i & 7;
        const int bytes = r < length ? 16 : 0;
        const Bf16* ptr = bytes ? src + r * stride + c8 * 8 : src;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(smem_u32(tile64(dst, r, c8))), "l"(ptr), "r"(bytes) : "memory");
    }
}

__device__ __forceinline__ void v6_commit_copies() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void v6_wait_copies() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

__device__ __forceinline__ void v6_prefetch(
    ScanV6Smem& smem, const Bf16* w, const Bf16* q, const Bf16* k, int length
) {
    v6_copy_tile64(smem.weight, w, GDN_HV * GDN_K, length);
    v6_copy_tile64(smem.query, q, GDN_H * GDN_K, length);
    v6_copy_tile64(smem.key, k, GDN_H * GDN_K, length);
    v6_commit_copies();
}

__device__ __forceinline__ void v6_state_product(
    float (&accum)[4][4], Bf16* tile, const Bf16* h, int warp, int lane, int k0
) {
    const int lm = lane >> 3;
    const int lr = lane & 7;
    const int row = warp * 16 + (lm & 1) * 8 + lr;
    #pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        const int c8 = kt * 2 + (lm >> 1);
        uint32_t a[4];
        ldmatrix_x4(a[0], a[1], a[2], a[3], smem_u32(tile64(tile, row, c8)));
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
            uint32_t b[4];
            const int hr = np * 16 + (lm & 1) * 8 + lr;
            v6_load_a(b, h, hr, k0 / 8 + c8);
            mma_m16n8k16_bf16(accum[np * 2], a, b[0], b[2]);
            mma_m16n8k16_bf16(accum[np * 2 + 1], a, b[1], b[3]);
        }
    }
}

__device__ __forceinline__ void v6_state_update(
    ScanV6Smem& smem, Bf16* k, int length, int k0, int warp, int lane
) {
    const int lm = lane >> 3;
    const int lr = lane & 7;
    const int v_quad = (warp >> 1) * 16;
    const int k_quad = (warp & 1) * 32;
    const int va_c8 = v_quad / 8 + (lm & 1);
    float delta[4][4] = {};
    for (int tt = 0; tt < length; tt += 16) {
        const int va_row = tt + (lm >> 1) * 8 + lr;
        const int kb_row = tt + (lm & 1) * 8 + lr;
        uint32_t a[4];
        ldmatrix_x4_trans(a[0], a[1], a[2], a[3],
            smem_u32(smem.value_scaled + va_row * 32 + swz32_bf16_c8(va_row, va_c8) * 8));
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
            uint32_t b0, b1, b2, b3;
            const int c8 = k_quad / 8 + np * 2 + (lm >> 1);
            ldmatrix_x4_trans(b0, b1, b2, b3, smem_u32(tile64(k, kb_row, c8)));
            mma_m16n8k16_bf16(delta[np * 2], a, b0, b1);
            mma_m16n8k16_bf16(delta[np * 2 + 1], a, b2, b3);
        }
    }
    const int hr = v_quad + (lane >> 2);
    const float exp_last = smem.exp_last;
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int c = k0 + k_quad + n * 8 + (lane & 3) * 2;
        float2* row0 = reinterpret_cast<float2*>(smem.state + swz128_f32(hr, c));
        float2* row1 = reinterpret_cast<float2*>(smem.state + swz128_f32(hr + 8, c));
        const float2 h0 = *row0;
        const float2 h1 = *row1;
        *row0 = make_float2(fmaf(exp_last, h0.x, delta[n][0]), fmaf(exp_last, h0.y, delta[n][1]));
        *row1 = make_float2(fmaf(exp_last, h1.x, delta[n][2]), fmaf(exp_last, h1.y, delta[n][3]));
    }
}

}  // namespace

extern "C" __global__ __maxnreg__(80)
void gdn_chunk64_state_scan_v6_cuda(
    const Bf16* __restrict__ q,
    const Bf16* __restrict__ k,
    const Bf16* __restrict__ w,
    const Bf16* __restrict__ u,
    const float* __restrict__ g_cum,
    const Bf16* __restrict__ p_in,
    Bf16* __restrict__ o,
    const float* h0,
    float* ht,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ ssm_state_indices,
    const int32_t* __restrict__ num_accepted_tokens,
    int64_t N,
    int64_t T
) {
    const int v0 = blockIdx.x * GDN_BV;
    const int seq = blockIdx.y / GDN_HV;
    const int hv = blockIdx.y % GDN_HV;
    const int kh = hv / GDN_GROUP;
    if (seq >= N || v0 >= GDN_V) {
        return;
    }
    const int start = cu_seqlens[seq];
    const int end = cu_seqlens[seq + 1];
    const int accepted = num_accepted_tokens[seq];
    if (start >= end || accepted <= 0 || accepted > GDN_INDICES_SEQ_STRIDE) {
        return;
    }
    const int* indices = ssm_state_indices + seq * GDN_INDICES_SEQ_STRIDE;
    const int state_idx = indices[accepted - 1];
    if (state_idx <= 0) {
        return;
    }

    extern __shared__ __align__(16) unsigned char scan_v6_smem[];
    auto& smem = *reinterpret_cast<ScanV6Smem*>(scan_v6_smem);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int pair = (lane & 3) * 2;
    const int lm = lane >> 3;
    const int lr = lane & 7;
    const int r0 = warp * 16 + group;
    const int r1 = r0 + 8;
    const int64_t head_v = hv * GDN_HEAD_STATE_STRIDE + v0 * GDN_K;
    const float* initial = h0 + state_idx * GDN_STATE_STRIDE + head_v;

    w += (static_cast<int64_t>(start) * GDN_HV + hv) * GDN_K;
    q += (static_cast<int64_t>(start) * GDN_H + kh) * GDN_K;
    k += (static_cast<int64_t>(start) * GDN_H + kh) * GDN_K;
    u += (static_cast<int64_t>(start) * GDN_HV + hv) * GDN_V + v0;
    o += (static_cast<int64_t>(start) * GDN_HV + hv) * GDN_V + v0;
    p_in += (static_cast<int64_t>(start) * GDN_HV + hv) * GDN_CHUNK;
    g_cum += static_cast<int64_t>(start) * GDN_HV + hv;

    constexpr int W_STEP = GDN_CHUNK * GDN_HV * GDN_K;
    constexpr int QK_STEP = GDN_CHUNK * GDN_H * GDN_K;
    v6_prefetch(smem, w, q, k, min(end - start, GDN_CHUNK));

    for (int i = tid; i < 32 * 32; i += BLOCK_THREADS) {
        const int r = i >> 5;
        const int c = (i & 31) * 4;
        *reinterpret_cast<float4*>(smem.state + swz128_f32(r, c)) =
            *reinterpret_cast<const float4*>(initial + r * 128 + c);
    }
    __syncthreads();

    for (int chunk_start = start; chunk_start < end; chunk_start += GDN_CHUNK) {
        const int length = min(end - chunk_start, GDN_CHUNK);
        // Cache the updated recurrent state once for both W @ H and Q @ H.
        for (int i = tid; i < 32 * 16; i += BLOCK_THREADS) {
            const int r = i >> 4;
            const int c8 = i & 15;
            const float4 lo = *reinterpret_cast<const float4*>(smem.state + swz128_f32(r, c8 * 8));
            const float4 hi = *reinterpret_cast<const float4*>(smem.state + swz128_f32(r, c8 * 8 + 4));
            const int dst = r * 128 + swz128_bf16_c8(r, c8) * 8;
            *reinterpret_cast<uint4*>(smem.reuse.state + dst) = pack_f32x8_to_bf16x8(lo, hi);
        }
        if (tid < GDN_CHUNK) {
            const float last = g_cum[(length - 1) * GDN_HV];
            const float g = tid < length ? g_cum[tid * GDN_HV] : 0.0f;
            smem.exp_row[tid] = tid < length ? expf(g) : 0.0f;
            smem.exp_tail[tid] = tid < length ? expf(last - g) : 0.0f;
            if (tid == 0) {
                smem.exp_last = expf(last);
            }
        }
        v6_wait_copies();

        {
            float wh[4][4] = {};
            v6_state_product(wh, smem.weight, smem.reuse.state, warp, lane, 0);
            __syncthreads();
            v6_copy_tile64(smem.weight, w + 64, GDN_HV * GDN_K, length);
            v6_commit_copies();
            v6_wait_copies();
            v6_state_product(wh, smem.weight, smem.reuse.state, warp, lane, 64);

            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int col = n * 8 + pair;
                uint32_t v_lo = 0;
                uint32_t v_hi = 0;
                if (r0 < length) {
                    const float2 uv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                        u + r0 * GDN_HV * GDN_V + col));
                    v_lo = pack_bf16x2(uv.x - wh[n][0], uv.y - wh[n][1]);
                }
                if (r1 < length) {
                    const float2 uv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                        u + r1 * GDN_HV * GDN_V + col));
                    v_hi = pack_bf16x2(uv.x - wh[n][2], uv.y - wh[n][3]);
                }
                const int i0 = r0 * 32 + swz32_bf16_c8(r0, n) * 8 + pair;
                const int i1 = r1 * 32 + swz32_bf16_c8(r1, n) * 8 + pair;
                *reinterpret_cast<uint32_t*>(smem.value + i0) = v_lo;
                *reinterpret_cast<uint32_t*>(smem.value + i1) = v_hi;
                const float e0 = smem.exp_tail[r0];
                const float e1 = smem.exp_tail[r1];
                *reinterpret_cast<uint32_t*>(smem.value_scaled + i0) =
                    scale_bf16x2_f32(v_lo, make_float2(e0, e0));
                *reinterpret_cast<uint32_t*>(smem.value_scaled + i1) =
                    scale_bf16x2_f32(v_hi, make_float2(e1, e1));
            }
        }

        {
            float out[4][4] = {};
            v6_state_product(out, smem.query, smem.reuse.state, warp, lane, 0);
            __syncthreads();
            v6_copy_tile64(smem.query, q + 64, GDN_H * GDN_K, length);
            v6_commit_copies();
            v6_wait_copies();
            v6_state_product(out, smem.query, smem.reuse.state, warp, lane, 64);
            __syncthreads();
            v6_copy_tile64(smem.reuse.attn, p_in, GDN_HV * GDN_CHUNK, length);
            v6_commit_copies();

            const float eg0 = smem.exp_row[r0];
            const float eg1 = smem.exp_row[r1];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                out[n][0] *= eg0;
                out[n][1] *= eg0;
                out[n][2] *= eg1;
                out[n][3] *= eg1;
            }
            v6_wait_copies();
            for (int kt = 0; kt <= warp; ++kt) {
                uint32_t a[4];
                const int ar = warp * 16 + (lm & 1) * 8 + lr;
                ldmatrix_x4(a[0], a[1], a[2], a[3],
                    smem_u32(tile64(smem.reuse.attn, ar, kt * 2 + (lm >> 1))));
                const int br = kt * 16 + (lm & 1) * 8 + lr;
                #pragma unroll
                for (int np = 0; np < 2; ++np) {
                    const int c8 = swz32_bf16_c8(br, np * 2 + (lm >> 1));
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4_trans(b0, b1, b2, b3, smem_u32(smem.value + br * 32 + c8 * 8));
                    mma_m16n8k16_bf16(out[np * 2], a, b0, b1);
                    mma_m16n8k16_bf16(out[np * 2 + 1], a, b2, b3);
                }
            }
            __syncthreads();
            v6_copy_tile64(smem.reuse.key_hi, k + 64, GDN_H * GDN_K, length);
            v6_commit_copies();

            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                *reinterpret_cast<uint32_t*>(smem.value + r0 * 32 + swz32_bf16_c8(r0, n) * 8 + pair) =
                    pack_bf16x2(out[n][0], out[n][1]);
                *reinterpret_cast<uint32_t*>(smem.value + r1 * 32 + swz32_bf16_c8(r1, n) * 8 + pair) =
                    pack_bf16x2(out[n][2], out[n][3]);
            }
            __syncthreads();
            for (int i = tid; i < 64 * 4; i += BLOCK_THREADS) {
                const int r = i >> 2;
                const int c8 = i & 3;
                if (r < length) {
                    *reinterpret_cast<uint4*>(o + r * GDN_HV * GDN_V + c8 * 8) =
                        *reinterpret_cast<const uint4*>(smem.value + r * 32 + swz32_bf16_c8(r, c8) * 8);
                }
            }
        }

        v6_state_update(smem, smem.key, length, 0, warp, lane);
        v6_wait_copies();
        const int remaining = end - chunk_start - GDN_CHUNK;
        // The high-K update has disjoint operands from the next chunk's prefetch.
        if (remaining > 0) {
            v6_prefetch(smem, w + W_STEP, q + QK_STEP, k + QK_STEP, min(remaining, GDN_CHUNK));
        }
        v6_state_update(smem, smem.reuse.key_hi, length, 64, warp, lane);
        __syncthreads();
        w += W_STEP;
        q += QK_STEP;
        k += QK_STEP;
        u += GDN_CHUNK * GDN_HV * GDN_V;
        o += GDN_CHUNK * GDN_HV * GDN_V;
        p_in += GDN_CHUNK * GDN_HV * GDN_CHUNK;
        g_cum += GDN_CHUNK * GDN_HV;
    }

    const int final_idx = indices[0];
    if (final_idx > 0) {
        float* dst = ht + final_idx * GDN_STATE_STRIDE + head_v;
        for (int i = tid; i < 32 * 32; i += BLOCK_THREADS) {
            const int r = i >> 5;
            const int c = (i & 31) * 4;
            *reinterpret_cast<float4*>(dst + r * 128 + c) =
                *reinterpret_cast<const float4*>(smem.state + swz128_f32(r, c));
        }
    }
}
