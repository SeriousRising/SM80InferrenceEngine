// SPDX-License-Identifier: Apache-2.0
// Raw SM80 CUDA QSA prefill attention kernels (Unit P14, `--qsa-prefill-fast`).
//
// Three entry points in one SM80 cubin (`qsa_prefill_attn.cubin`):
//   - qsa_prefill_attn_direct_cuda: single-split FlashAttention-2 with fused
//     BF16-round + sigmoid(gate) epilogue, grid = (M, 2, 1), block = 128 (4 warps).
//   - qsa_prefill_attn_split_cuda: wave-balanced split-K FlashAttention-2 writing
//     FP32 partials and log2-sum-exp, grid = (M, num_splits, 2), block = 128.
//   - qsa_prefill_attn_merge_cuda: vectorized float4/uint4 split-K reduction with
//     fused BF16-round + sigmoid(gate), grid = (M, 6, 1), block = 128.
//
// Geometry (fixed QSA layer constants):
//   HEADS = 24, KV_HEADS = 2, GROUP = 12, D = 256, BN = 32, PAGE = 64,
//   SEL_STRIDE = 2052 (512 * 4 + 4), QKV_STRIDE = 13952, MAX_SPLITS = 32.
//
// SM80 design highlights:
//   - 4 warps (128 threads) partition D = 256 into 4 x 64-dim slices.
//   - Entire Q[12, 256] stays in registers (16 uint32 regs/thread), O[12, 256]
//     stays in registers (32 float regs/thread) with zero O smem traffic.
//   - Hardware Tensor Core BF16 MMA (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)
//     for both Q @ K^T (ldmatrix.x4) and P @ V (ldmatrix.x4.trans).
//   - 2-stage cp.async.cg.shared.global pipelining: K[t+1] streams while P[t] @ V[t]
//     computes, and V[t] streams while Q @ K[t]^T computes.
//   - XOR-swizzled K/V smem (0 bank conflicts, 0 padding bytes) and XOR-swizzled
//     partial score reduction buffer: total static smem = 40,864 B (< 40 KiB),
//     allowing 4 CTAs/SM (296 concurrent CTAs across 74 SMs on GA100 CMP 170HX).
//   - Grid order (row, split, kv_head) schedules adjacent prefill rows on the same
//     contiguous split slice and kv_head simultaneously for maximum L2 KV reuse.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int HEADS = 24;
constexpr int KV_HEADS = 2;
constexpr int GROUP = HEADS / KV_HEADS;   // 12
constexpr int D = 256;
constexpr int BN = 32;
constexpr int PAGE = 64;
constexpr int SEL_STRIDE = 2052;          // 512 * 4 + 4
constexpr int QKV_STRIDE = 13952;
constexpr int MAX_SPLITS = 32;

constexpr int NUM_WARPS = 4;
constexpr int BLOCK_THREADS = NUM_WARPS * 32;  // 128
constexpr int D_PER_WARP = D / NUM_WARPS;      // 64
constexpr int P_STRIDE = 40;                   // 80 bytes: 16B-aligned, 0 bank conflicts
constexpr float LOG2E = 1.4426950408889634f;
constexpr float NEG_INF_SCORE = -1.0e20f;
constexpr float NORM_FLOOR = 1.0e-20f;

// NVCC exposes the base-2 SFU operation through PTX. Keep exp2f's gradual
// underflow for the narrow range where a softmax weight can be subnormal.
__device__ __forceinline__ float softmax_exp2(float x) {
#ifdef QSA_PREFILL_FAST_EXP2
    if (x >= -126.0f) {
        float y;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
    if (x < -150.0f) return 0.0f;
#endif
    return exp2f(x);
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16_zfill(
    uint32_t dst_smem,
    const void* src_gmem,
    bool valid
) {
    const int src_size = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst_smem), "l"(src_gmem), "r"(src_size)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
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

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// vLLM / Triton QSA epilogue: round attention output to BF16 before applying
// sigmoid(gate) in FP32, then round the gated product back to BF16.
__device__ __forceinline__ __nv_bfloat162 gate_pair_bf162(
    float o0,
    float o1,
    __nv_bfloat162 gate_bf162
) {
    const float2 g = __bfloat1622float2(gate_bf162);
    const float r0 = __bfloat162float(__float2bfloat16_rn(o0)) * sigmoid_f32(g.x);
    const float r1 = __bfloat162float(__float2bfloat16_rn(o1)) * sigmoid_f32(g.y);
    return __floats2bfloat162_rn(r0, r1);
}

template <bool DIRECT>
__device__ __forceinline__ void qsa_prefill_attn_impl(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ qkv_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ selection_ptr,
    const int32_t* __restrict__ page_table_ptr,
    int32_t page_table_stride,
    const int32_t* __restrict__ token_request_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ partial_out_ptr,
    float* __restrict__ partial_lse_ptr,
    int32_t num_splits,
    float scale,
    int32_t direct_pages
) {
    const int row = static_cast<int>(blockIdx.x);
    const int split = DIRECT ? 0 : static_cast<int>(blockIdx.y);
    const int kv_head = DIRECT ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int tid_g = lane & 3;

    // Total static shared memory: 16384 + 16384 + 6144 + 1280 + 512 + 64 + 96 = 40,864 B (< 40 KiB).
    __shared__ alignas(16) __nv_bfloat16 s_k[BN * D];
    __shared__ alignas(16) __nv_bfloat16 s_v[BN * D];
    __shared__ alignas(8) float s_scores[NUM_WARPS][GROUP][BN];
    __shared__ alignas(16) __nv_bfloat16 s_p[16][P_STRIDE];
    __shared__ int64_t s_phys_tok[2][BN];
    __shared__ float s_alpha[GROUP];
    __shared__ float s_row_max[GROUP];
    __shared__ float s_row_norm[GROUP];

    const int request = token_request_ptr[row];
    const int64_t req_page_base = static_cast<int64_t>(request) * page_table_stride;
    const int64_t first_token =
        direct_pages ? (static_cast<int64_t>(page_table_ptr[req_page_base]) * PAGE) : 0;
    const int64_t row_sel_base = static_cast<int64_t>(row) * SEL_STRIDE;

    int count = selection_ptr[row_sel_base + SEL_STRIDE - 1];
    if (count < 0) {
        count = 0;
    } else if (count > SEL_STRIDE - 1) {
        count = SEL_STRIDE - 1;
    }
    const int num_tiles = (count + BN - 1) / BN;
    const int eff_splits = DIRECT ? 1 : (num_splits > 0 ? num_splits : 1);
    const int tile_start = DIRECT ? 0 : ((split * num_tiles) / eff_splits);
    const int tile_end = DIRECT ? num_tiles : (((split + 1) * num_tiles) / eff_splits);

    // Output accumulator O[16, 64] for this warp's D slice (32 float regs/thread).
    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    // Per-warp online softmax state for 3 heads: head_local = warp * 3 + r_idx.
    float row_max[3] = {NEG_INF_SCORE, NEG_INF_SCORE, NEG_INF_SCORE};
    float row_norm[3] = {0.0f, 0.0f, 0.0f};

    auto load_tile_tokens = [&](int tile, int buf_idx) {
        if (tid < BN) {
            const int idx = tile * BN + tid;
            int tok = -1;
            if (idx < count) {
                tok = selection_ptr[row_sel_base + idx];
            }
            int64_t phys_tok = -1;
            if (tok >= 0) {
                if (direct_pages) {
                    phys_tok = first_token + static_cast<int64_t>(tok);
                } else {
                    const int page = page_table_ptr[req_page_base + (tok / PAGE)];
                    phys_tok = static_cast<int64_t>(page) * PAGE + (tok % PAGE);
                }
            }
            s_phys_tok[buf_idx][tid] = phys_tok;
        }
    };

    auto issue_kv_async = [&](const __nv_bfloat16* cache_ptr, __nv_bfloat16* smem_buf, int buf_idx) {
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int r = iter * NUM_WARPS + warp;
            const int64_t phys_tok = s_phys_tok[buf_idx][r];
            const bool valid = (phys_tok >= 0);
            const int64_t safe_tok = valid ? phys_tok : 0;
            const int chunk = lane;
            const int swiz_chunk = chunk ^ (r & 7);
            const __nv_bfloat16* src =
                cache_ptr + ((safe_tok * KV_HEADS + kv_head) * D) + chunk * 8;
            const uint32_t dst = smem_u32(smem_buf + r * D + swiz_chunk * 8);
            cp_async_cg_16_zfill(dst, src, valid);
        }
        cp_async_commit();
    };

    if (tile_start < tile_end) {
        // Load Q[12, 64] slice for this warp directly into MMA A-fragment registers (16 regs/thread).
        uint32_t q_reg[4][4];
        const int r0 = g_id;
        const int r1 = g_id + 8;
        const int64_t q_row0_base =
            (static_cast<int64_t>(row) * HEADS + kv_head * GROUP + r0) * D;
        const int64_t q_row1_base =
            (static_cast<int64_t>(row) * HEADS + kv_head * GROUP + r1) * D;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int k_col0 = warp * D_PER_WARP + kt * 16 + 2 * tid_g;
            const int k_col1 = k_col0 + 8;
            q_reg[kt][0] = *reinterpret_cast<const uint32_t*>(q_ptr + q_row0_base + k_col0);
            q_reg[kt][1] = (r1 < GROUP)
                               ? *reinterpret_cast<const uint32_t*>(q_ptr + q_row1_base + k_col0)
                               : 0u;
            q_reg[kt][2] = *reinterpret_cast<const uint32_t*>(q_ptr + q_row0_base + k_col1);
            q_reg[kt][3] = (r1 < GROUP)
                               ? *reinterpret_cast<const uint32_t*>(q_ptr + q_row1_base + k_col1)
                               : 0u;
        }

        // Zero bottom 4 padded rows of s_p[12..15][0..31] once before the loop.
        s_p[12 + warp][lane] = __float2bfloat16_rn(0.0f);

        // Prologue: resolve token addresses and prefetch K[tile_start] and V[tile_start].
        load_tile_tokens(tile_start, 0);
        __syncthreads();
        issue_kv_async(k_cache_ptr, s_k, 0);
        issue_kv_async(v_cache_ptr, s_v, 0);

        const float score_scale = scale * LOG2E;
        const int ld_mat = lane >> 3;
        const int ld_row_in_mat = lane & 7;

        for (int tile = tile_start, step = 0; tile < tile_end; ++tile, ++step) {
            const int curr = step & 1;
            const int next = curr ^ 1;
            const bool has_next = (tile + 1) < tile_end;

            // Wait for K[tile]; V[tile] remains in flight in group 0.
            cp_async_wait<1>();
            __syncthreads();

            // 1. Partial Q @ K[tile]^T for this warp's 64-dim slice: [16, 64] x [64, 32] -> [16, 32].
            float s_acc[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_acc[nt][0] = 0.0f;
                s_acc[nt][1] = 0.0f;
                s_acc[nt][2] = 0.0f;
                s_acc[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int d_chunk_base = (warp * D_PER_WARP + kt * 16) >> 3;
                const int k_chunk = d_chunk_base + (ld_mat & 1);
                #pragma unroll
                for (int nt_pair = 0; nt_pair < 2; ++nt_pair) {
                    const int k_row = nt_pair * 16 + ((ld_mat >> 1) * 8) + ld_row_in_mat;
                    const int swiz_chunk = k_chunk ^ (k_row & 7);
                    const uint32_t k_addr = smem_u32(s_k + k_row * D + swiz_chunk * 8);
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, k_addr);
                    mma_m16n8k16_bf16(s_acc[nt_pair * 2 + 0], q_reg[kt], b0_0, b1_0);
                    mma_m16n8k16_bf16(s_acc[nt_pair * 2 + 1], q_reg[kt], b0_1, b1_1);
                }
            }

            // Store partial scores with bank-conflict-free pair XOR swizzle.
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col_pair = nt * 4 + tid_g;
                const int swiz0 = col_pair ^ ((r0 & 3) << 2);
                *reinterpret_cast<float2*>(&s_scores[warp][r0][swiz0 * 2]) =
                    make_float2(s_acc[nt][0], s_acc[nt][1]);
                if (r1 < GROUP) {
                    const int swiz1 = col_pair ^ ((r1 & 3) << 2);
                    *reinterpret_cast<float2*>(&s_scores[warp][r1][swiz1 * 2]) =
                        make_float2(s_acc[nt][2], s_acc[nt][3]);
                }
            }

            // Prefetch next tile's physical token offsets while warp 0 is free before barrier.
            if (has_next) {
                load_tile_tokens(tile + 1, next);
            }
            __syncthreads();

            // Done reading s_k: immediately start fetching K[tile + 1] into s_k.
            if (has_next) {
                issue_kv_async(k_cache_ptr, s_k, next);
            }

            // 2. Reduce 4 partial scores across warps + online FlashAttention-2 softmax.
            // Each of the 4 warps owns 3 heads (4 * 3 = 12 heads); 32 lanes map 1:1 to BN = 32 keys.
            const bool valid_col = (s_phys_tok[curr][lane] >= 0);
            const int col_pair = lane >> 1;
            const int col_sub = lane & 1;
            #pragma unroll
            for (int r_idx = 0; r_idx < 3; ++r_idx) {
                const int h = warp * 3 + r_idx;
                const int swiz_c = ((col_pair ^ ((h & 3) << 2)) << 1) | col_sub;
                const float dot =
                    (s_scores[0][h][swiz_c] + s_scores[1][h][swiz_c]) +
                    (s_scores[2][h][swiz_c] + s_scores[3][h][swiz_c]);
                const float score = valid_col ? (dot * score_scale) : NEG_INF_SCORE;
                const float tile_max = warp_reduce_max(score);
                const float next_max = fmaxf(row_max[r_idx], tile_max);
                const float alpha = softmax_exp2(row_max[r_idx] - next_max);
                const float prob = valid_col ? softmax_exp2(score - next_max) : 0.0f;
                const float tile_sum = warp_reduce_sum(prob);
                row_norm[r_idx] = row_norm[r_idx] * alpha + tile_sum;
                row_max[r_idx] = next_max;
                s_p[h][lane] = __float2bfloat16_rn(prob);
                if (lane == 0) {
                    s_alpha[h] = alpha;
                }
            }

            // Wait for V[tile]; K[tile + 1] (if has_next) remains in flight.
            if (has_next) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            // 3. Rescale O accumulators and compute O += P[tile] @ V[tile].
            const float a0 = s_alpha[r0];
            const float a1 = (r1 < GROUP) ? s_alpha[r1] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o_acc[nt][0] *= a0;
                o_acc[nt][1] *= a0;
                o_acc[nt][2] *= a1;
                o_acc[nt][3] *= a1;
            }

            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const int k0 = kt * 16;
                const int p_row = (ld_mat & 1) * 8 + ld_row_in_mat;
                const int p_col = k0 + ((ld_mat >> 1) * 8);
                uint32_t p_reg[4];
                ldmatrix_x4(
                    p_reg[0], p_reg[1], p_reg[2], p_reg[3],
                    smem_u32(&s_p[p_row][p_col])
                );

                const int v_row = k0 + (ld_mat & 1) * 8 + ld_row_in_mat;
                #pragma unroll
                for (int nt_pair = 0; nt_pair < 4; ++nt_pair) {
                    const int d_chunk_base = (warp * D_PER_WARP + nt_pair * 16) >> 3;
                    const int v_chunk = d_chunk_base + (ld_mat >> 1);
                    const int swiz_chunk = v_chunk ^ (v_row & 7);
                    const uint32_t v_addr = smem_u32(s_v + v_row * D + swiz_chunk * 8);
                    uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                    ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, v_addr);
                    mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 0], p_reg, vb0_0, vb1_0);
                    mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 1], p_reg, vb0_1, vb1_1);
                }
            }

            // Done reading s_v: start fetching V[tile + 1] into s_v.
            if (has_next) {
                __syncthreads();
                issue_kv_async(v_cache_ptr, s_v, next);
            }
        }
    }

    // Publish final per-head max and normalizer to all 4 warps.
    if (lane == 0) {
        #pragma unroll
        for (int r_idx = 0; r_idx < 3; ++r_idx) {
            const int h = warp * 3 + r_idx;
            s_row_max[h] = row_max[r_idx];
            s_row_norm[h] = row_norm[r_idx];
        }
    }
    __syncthreads();

    const int r0 = g_id;
    const int r1 = g_id + 8;
    const float l0 = s_row_norm[r0];
    const float l1 = (r1 < GROUP) ? s_row_norm[r1] : 0.0f;
    const bool has0 = (l0 > 0.0f);
    const bool has1 = (r1 < GROUP) && (l1 > 0.0f);
    const float inv_l0 = has0 ? (1.0f / fmaxf(l0, NORM_FLOOR)) : 0.0f;
    const float inv_l1 = has1 ? (1.0f / fmaxf(l1, NORM_FLOOR)) : 0.0f;

    const int head0 = kv_head * GROUP + r0;
    const int head1 = kv_head * GROUP + r1;

    if constexpr (DIRECT) {
        const int64_t qkv_row_base = static_cast<int64_t>(row) * QKV_STRIDE;
        const int64_t out_row0 = (static_cast<int64_t>(row) * HEADS + head0) * D;
        const int64_t out_row1 = (static_cast<int64_t>(row) * HEADS + head1) * D;
        const int64_t gate_row0 = qkv_row_base + static_cast<int64_t>(head0) * 2 * D + D;
        const int64_t gate_row1 = qkv_row_base + static_cast<int64_t>(head1) * 2 * D + D;

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d = warp * D_PER_WARP + nt * 8 + 2 * tid_g;
            const __nv_bfloat162 g0 =
                *reinterpret_cast<const __nv_bfloat162*>(qkv_ptr + gate_row0 + d);
            const __nv_bfloat162 res0 =
                gate_pair_bf162(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0, g0);
            *reinterpret_cast<__nv_bfloat162*>(out_ptr + out_row0 + d) = res0;

            if (r1 < GROUP) {
                const __nv_bfloat162 g1 =
                    *reinterpret_cast<const __nv_bfloat162*>(qkv_ptr + gate_row1 + d);
                const __nv_bfloat162 res1 =
                    gate_pair_bf162(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1, g1);
                *reinterpret_cast<__nv_bfloat162*>(out_ptr + out_row1 + d) = res1;
            }
        }
    } else {
        const int64_t p_base = (static_cast<int64_t>(row) * eff_splits + split) * HEADS;
        const int64_t p_row0 = (p_base + head0) * D;
        const int64_t p_row1 = (p_base + head1) * D;

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d = warp * D_PER_WARP + nt * 8 + 2 * tid_g;
            *reinterpret_cast<float2*>(partial_out_ptr + p_row0 + d) =
                make_float2(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
            if (r1 < GROUP) {
                *reinterpret_cast<float2*>(partial_out_ptr + p_row1 + d) =
                    make_float2(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
            }
        }
        if (warp == 0 && lane < GROUP) {
            const int head = kv_head * GROUP + lane;
            const float norm = s_row_norm[lane];
            const float lse = (norm > 0.0f)
                                  ? (s_row_max[lane] + log2f(fmaxf(norm, NORM_FLOOR)))
                                  : -INFINITY;
            partial_lse_ptr[p_base + head] = lse;
        }
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 4) void qsa_prefill_attn_direct_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ qkv_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ selection_ptr,
    const int32_t* __restrict__ page_table_ptr,
    int32_t page_table_stride,
    const int32_t* __restrict__ token_request_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ partial_out_ptr,
    float* __restrict__ partial_lse_ptr,
    int32_t num_splits,
    float scale,
    int32_t direct_pages
) {
    qsa_prefill_attn_impl<true>(
        q_ptr,
        qkv_ptr,
        k_cache_ptr,
        v_cache_ptr,
        selection_ptr,
        page_table_ptr,
        page_table_stride,
        token_request_ptr,
        out_ptr,
        partial_out_ptr,
        partial_lse_ptr,
        num_splits,
        scale,
        direct_pages
    );
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 4) void qsa_prefill_attn_split_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ qkv_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ selection_ptr,
    const int32_t* __restrict__ page_table_ptr,
    int32_t page_table_stride,
    const int32_t* __restrict__ token_request_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ partial_out_ptr,
    float* __restrict__ partial_lse_ptr,
    int32_t num_splits,
    float scale,
    int32_t direct_pages
) {
    qsa_prefill_attn_impl<false>(
        q_ptr,
        qkv_ptr,
        k_cache_ptr,
        v_cache_ptr,
        selection_ptr,
        page_table_ptr,
        page_table_stride,
        token_request_ptr,
        out_ptr,
        partial_out_ptr,
        partial_lse_ptr,
        num_splits,
        scale,
        direct_pages
    );
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 8) void qsa_prefill_attn_merge_cuda(
    const float* __restrict__ partial_out_ptr,
    const float* __restrict__ partial_lse_ptr,
    const __nv_bfloat16* __restrict__ qkv_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int32_t num_splits
) {
    // Grid: (M, 6, 1), block: 128 (4 warps). Each warp merges 1 head (6 * 4 = 24 = HEADS).
    const int row = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int head = static_cast<int>(blockIdx.y) * NUM_WARPS + warp;
    if (head >= HEADS) {
        return;
    }

    int splits = num_splits;
    if (splits < 1) {
        splits = 1;
    } else if (splits > MAX_SPLITS) {
        splits = MAX_SPLITS;
    }

    // All 32 lanes in a warp cooperate on the split-K LSE reduction (MAX_SPLITS = 32).
    // Each lane holds 1 split weight in a register and broadcasts via __shfl_sync, keeping
    // 0 B static shared memory, 0 B stack frame, and 0 B register spills for splits <= 32.
    const float my_lse = (lane < splits)
        ? partial_lse_ptr[(static_cast<int64_t>(row) * splits + lane) * HEADS + head]
        : -INFINITY;
    const float largest = warp_reduce_max(my_lse);
    const float my_w = (lane < splits && my_lse > -1.0e30f) ? exp2f(my_lse - largest) : 0.0f;
    const float denom = warp_reduce_sum(my_w);

    const int d = lane * 8;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < splits; ++s) {
        const float w = __shfl_sync(0xffffffffu, my_w, s);
        if (w > 0.0f) {
            const int64_t p_base =
                ((static_cast<int64_t>(row) * splits + s) * HEADS + head) * D + d;
            const float4 v0 = *reinterpret_cast<const float4*>(partial_out_ptr + p_base);
            const float4 v1 = *reinterpret_cast<const float4*>(partial_out_ptr + p_base + 4);
            acc[0] += v0.x * w;
            acc[1] += v0.y * w;
            acc[2] += v0.z * w;
            acc[3] += v0.w * w;
            acc[4] += v1.x * w;
            acc[5] += v1.y * w;
            acc[6] += v1.z * w;
            acc[7] += v1.w * w;
        }
    }

    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    const int64_t gate_base =
        static_cast<int64_t>(row) * QKV_STRIDE + static_cast<int64_t>(head) * 2 * D + D + d;
    const uint4 raw_gate = *reinterpret_cast<const uint4*>(qkv_ptr + gate_base);

    const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&raw_gate.x);
    const __nv_bfloat162 g1 = *reinterpret_cast<const __nv_bfloat162*>(&raw_gate.y);
    const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&raw_gate.z);
    const __nv_bfloat162 g3 = *reinterpret_cast<const __nv_bfloat162*>(&raw_gate.w);

    const __nv_bfloat162 o0 = gate_pair_bf162(acc[0] * inv_denom, acc[1] * inv_denom, g0);
    const __nv_bfloat162 o1 = gate_pair_bf162(acc[2] * inv_denom, acc[3] * inv_denom, g1);
    const __nv_bfloat162 o2 = gate_pair_bf162(acc[4] * inv_denom, acc[5] * inv_denom, g2);
    const __nv_bfloat162 o3 = gate_pair_bf162(acc[6] * inv_denom, acc[7] * inv_denom, g3);

    uint4 raw_out;
    raw_out.x = *reinterpret_cast<const uint32_t*>(&o0);
    raw_out.y = *reinterpret_cast<const uint32_t*>(&o1);
    raw_out.z = *reinterpret_cast<const uint32_t*>(&o2);
    raw_out.w = *reinterpret_cast<const uint32_t*>(&o3);

    const int64_t out_base = (static_cast<int64_t>(row) * HEADS + head) * D + d;
    *reinterpret_cast<uint4*>(out_ptr + out_base) = raw_out;
}

// 4. Wave v16 (Astra A8): One-head-per-CTA split-K merge for small-M decode/tree steps.
//    Grid: (M, 24, 1), Block: (32, 1, 1) (1 warp/CTA -> 120 CTAs at M=5 vs 30 CTAs in
//    `qsa_prefill_attn_merge_cuda`, saturating all 74 GA100 SMs; 0 B smem, 0 B spills,
//    0 ULP bit-exact with `qsa_prefill_attn_merge_cuda`).
extern "C" __global__ __launch_bounds__(32)
void qsa_prefill_attn_merge_one_head_cuda(
    const float* __restrict__ partial_out_ptr,
    const float* __restrict__ partial_lse_ptr,
    const __nv_bfloat16* __restrict__ qkv_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int32_t num_splits
) {
    const int row = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (head >= HEADS) {
        return;
    }

    int splits = num_splits;
    if (splits < 1) {
        splits = 1;
    } else if (splits > MAX_SPLITS) {
        splits = MAX_SPLITS;
    }

    const float my_lse = (lane < splits)
        ? partial_lse_ptr[(static_cast<int64_t>(row) * splits + lane) * HEADS + head]
        : -INFINITY;
    const float largest = warp_reduce_max(my_lse);
    const float my_w = (lane < splits && my_lse > -1.0e30f) ? exp2f(my_lse - largest) : 0.0f;
    const float denom = warp_reduce_sum(my_w);

    const int d = lane * 8;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < splits; ++s) {
        const float w = __shfl_sync(0xffffffffu, my_w, s);
        if (w > 0.0f) {
            const int64_t p_base =
                ((static_cast<int64_t>(row) * splits + s) * HEADS + head) * D + d;
            const float4 v0 = *reinterpret_cast<const float4*>(partial_out_ptr + p_base);
            const float4 v1 = *reinterpret_cast<const float4*>(partial_out_ptr + p_base + 4);
            acc[0] += v0.x * w;
            acc[1] += v0.y * w;
            acc[2] += v0.z * w;
            acc[3] += v0.w * w;
            acc[4] += v1.x * w;
            acc[5] += v1.y * w;
            acc[6] += v1.z * w;
            acc[7] += v1.w * w;
        }
    }

    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    const int64_t gate_base =
        static_cast<int64_t>(row) * QKV_STRIDE + static_cast<int64_t>(head) * 2 * D + D + d;
    const uint4 raw_gate = *reinterpret_cast<const uint4*>(qkv_ptr + gate_base);

    const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&raw_gate.x);
    const __nv_bfloat162 g1 = *reinterpret_cast<const __nv_bfloat162*>(&raw_gate.y);
    const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&raw_gate.z);
    const __nv_bfloat162 g3 = *reinterpret_cast<const __nv_bfloat162*>(&raw_gate.w);

    const __nv_bfloat162 o0 = gate_pair_bf162(acc[0] * inv_denom, acc[1] * inv_denom, g0);
    const __nv_bfloat162 o1 = gate_pair_bf162(acc[2] * inv_denom, acc[3] * inv_denom, g1);
    const __nv_bfloat162 o2 = gate_pair_bf162(acc[4] * inv_denom, acc[5] * inv_denom, g2);
    const __nv_bfloat162 o3 = gate_pair_bf162(acc[6] * inv_denom, acc[7] * inv_denom, g3);

    uint4 raw_out;
    raw_out.x = *reinterpret_cast<const uint32_t*>(&o0);
    raw_out.y = *reinterpret_cast<const uint32_t*>(&o1);
    raw_out.z = *reinterpret_cast<const uint32_t*>(&o2);
    raw_out.w = *reinterpret_cast<const uint32_t*>(&o3);

    const int64_t out_base = (static_cast<int64_t>(row) * HEADS + head) * D + d;
    *reinterpret_cast<uint4*>(out_ptr + out_base) = raw_out;
}


// 5. Wave V5A (`--qsa-prefill-attn-tc`): 100% lossless Multi-Query SM80 Tensor-Core
//    QSA prefill attention (`QM = 4` query tokens = 48 Q heads = 3 x 16 MMA M-tiles).
//
//    Grid: (cdiv(M, 4), 2, 1), Block: (192, 1, 1) (6 warps = 3 M-warps x 2 D-warps).
//    - 100% MMA M-row utilization (48 / 48 rows, zero padded rows vs 12 / 16 in direct).
//    - 2-way D-slice (128 dims/warp) keeps Q[16, 128] (32 regs) and O[16, 128] (64 regs)
//      completely in registers with in-register quad FP32 online softmax (2 shuffles, 0 s_p
//      smem) and direct register-to-MMA P[16, 32] BF16 operand A packing.
//    - Adaptive lossless 4-way parallel warp bitonic union merge shares K/V tiles across
//      4 consecutive query rows (3x-4x L2/HBM KV bandwidth reduction on dense prefix &
//      shared-block sparse prefill) with automatic per-CTA fallback to independent-row
//      execution whenever requests differ, sentinels/unsorted entries exist, or overlap is low.
//    - Total static smem < 48 KiB -> 2 CTAs/SM (12 warps/SM) on GA100, 0 B stack / 0 B spills.
namespace {

constexpr int TC_QM = 4;
constexpr int TC_M_WARPS = 3;
constexpr int TC_D_WARPS = 2;
constexpr int TC_NUM_WARPS = TC_M_WARPS * TC_D_WARPS;    // 6
constexpr int TC_BLOCK_THREADS = TC_NUM_WARPS * 32;     // 192
constexpr int TC_D_SLICE = D / TC_D_WARPS;              // 128
constexpr uint32_t TC_END_TOK = 0xFFFFFFFFu;

__device__ __forceinline__ void tc_bitonic_merge_32(
    uint32_t& tok,
    uint32_t& mask,
    int lane
) {
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        const uint32_t p_tok = __shfl_xor_sync(0xffffffffu, tok, s);
        const uint32_t p_mask = __shfl_xor_sync(0xffffffffu, mask, s);
        const bool is_upper = (lane & s) != 0;
        const bool swap = is_upper ? (tok < p_tok) : (tok > p_tok);
        if (swap) {
            tok = p_tok;
            mask = p_mask;
        }
    }
}

// Merge two strictly ascending 32-element streams (padded with TC_END_TOK) into the
// smallest 32 unique tokens with bitwise-OR merged membership masks.
__device__ __forceinline__ void tc_merge_2way_32(
    uint32_t a_tok,
    uint32_t a_mask,
    uint32_t b_tok,
    uint32_t b_mask,
    uint32_t& out_tok,
    uint32_t& out_mask,
    uint32_t* s_tmp_tok,
    uint32_t* s_tmp_mask,
    int lane
) {
    const uint32_t rb_tok = __shfl_sync(0xffffffffu, b_tok, 31 - lane);
    const uint32_t rb_mask = __shfl_sync(0xffffffffu, b_mask, 31 - lane);

    uint32_t lo_tok = a_tok;
    uint32_t lo_mask = a_mask;
    uint32_t hi_tok = rb_tok;
    uint32_t hi_mask = rb_mask;
    if (lo_tok > hi_tok) {
        const uint32_t tt = lo_tok;
        lo_tok = hi_tok;
        hi_tok = tt;
        const uint32_t tm = lo_mask;
        lo_mask = hi_mask;
        hi_mask = tm;
    }

    tc_bitonic_merge_32(lo_tok, lo_mask, lane);
    tc_bitonic_merge_32(hi_tok, hi_mask, lane);

    const uint32_t lo31_tok = __shfl_sync(0xffffffffu, lo_tok, 31);
    const uint32_t hi0_tok = __shfl_sync(0xffffffffu, hi_tok, 0);
    const uint32_t hi0_mask = __shfl_sync(0xffffffffu, hi_mask, 0);

    const uint32_t lo_prev_tok = __shfl_up_sync(0xffffffffu, lo_tok, 1);
    const uint32_t lo_next_tok = __shfl_down_sync(0xffffffffu, lo_tok, 1);
    const uint32_t lo_next_mask = __shfl_down_sync(0xffffffffu, lo_mask, 1);
    const bool lo_dup_next = (lane < 31) ? (lo_tok == lo_next_tok) : (lo_tok == hi0_tok);
    const uint32_t lo_merged_mask =
        (lo_tok != TC_END_TOK && lo_dup_next)
            ? (lo_mask | ((lane < 31) ? lo_next_mask : hi0_mask))
            : lo_mask;
    const bool lo_keep = (lo_tok != TC_END_TOK) && ((lane == 0) || (lo_tok != lo_prev_tok));

    const uint32_t hi_prev_tok = __shfl_up_sync(0xffffffffu, hi_tok, 1);
    const uint32_t hi_next_tok = __shfl_down_sync(0xffffffffu, hi_tok, 1);
    const uint32_t hi_next_mask = __shfl_down_sync(0xffffffffu, hi_mask, 1);
    const bool hi_dup_next = (lane < 31) && (hi_tok == hi_next_tok);
    const uint32_t hi_merged_mask =
        (hi_tok != TC_END_TOK && hi_dup_next) ? (hi_mask | hi_next_mask) : hi_mask;
    const bool hi_keep =
        (hi_tok != TC_END_TOK) && ((lane == 0) ? (hi_tok != lo31_tok) : (hi_tok != hi_prev_tok));

    const uint32_t lo_ballot = __ballot_sync(0xffffffffu, lo_keep);
    const uint32_t hi_ballot = __ballot_sync(0xffffffffu, hi_keep);
    const uint32_t lane_mask = (1u << lane) - 1u;
    const int cnt_lo = __popc(lo_ballot);
    const int dst_lo = __popc(lo_ballot & lane_mask);
    const int dst_hi = cnt_lo + __popc(hi_ballot & lane_mask);

    s_tmp_tok[lane] = TC_END_TOK;
    s_tmp_mask[lane] = 0u;
    __syncwarp();
    if (lo_keep) {
        s_tmp_tok[dst_lo] = lo_tok;
        s_tmp_mask[dst_lo] = lo_merged_mask;
    }
    if (hi_keep && dst_hi < 32) {
        s_tmp_tok[dst_hi] = hi_tok;
        s_tmp_mask[dst_hi] = hi_merged_mask;
    }
    __syncwarp();
    out_tok = s_tmp_tok[lane];
    out_mask = s_tmp_mask[lane];
}

__device__ __forceinline__ void tc_merge_4way_32(
    uint32_t t0,
    uint32_t t1,
    uint32_t t2,
    uint32_t t3,
    uint32_t& u_tok,
    uint32_t& u_mask,
    uint32_t* s_tmp_tok,
    uint32_t* s_tmp_mask,
    int lane
) {
    // Fast path: all active rows agree on every lane (100% of dense causal prefix
    // and aligned shared blocks) -> ~15 cycles, zero bitonic merge.
    const uint32_t ref_t = min(min(t0, t1), min(t2, t3));
    const bool aligned =
        ((t0 == ref_t) || (t0 == TC_END_TOK)) &&
        ((t1 == ref_t) || (t1 == TC_END_TOK)) &&
        ((t2 == ref_t) || (t2 == TC_END_TOK)) &&
        ((t3 == ref_t) || (t3 == TC_END_TOK));
    if (__all_sync(0xffffffffu, aligned)) {
        u_tok = ref_t;
        if (ref_t != TC_END_TOK) {
            u_mask = (t0 == ref_t ? 1u : 0u) |
                     (t1 == ref_t ? 2u : 0u) |
                     (t2 == ref_t ? 4u : 0u) |
                     (t3 == ref_t ? 8u : 0u);
        } else {
            u_mask = 0u;
        }
        return;
    }

    uint32_t m01_tok, m01_mask;
    uint32_t m23_tok, m23_mask;
    tc_merge_2way_32(
        t0, (t0 != TC_END_TOK ? 1u : 0u),
        t1, (t1 != TC_END_TOK ? 2u : 0u),
        m01_tok, m01_mask, s_tmp_tok, s_tmp_mask, lane
    );
    tc_merge_2way_32(
        t2, (t2 != TC_END_TOK ? 4u : 0u),
        t3, (t3 != TC_END_TOK ? 8u : 0u),
        m23_tok, m23_mask, s_tmp_tok, s_tmp_mask, lane
    );
    tc_merge_2way_32(
        m01_tok, m01_mask,
        m23_tok, m23_mask,
        u_tok, u_mask, s_tmp_tok, s_tmp_mask, lane
    );
}

__device__ __forceinline__ float tc_quad_reduce_max(float v, uint32_t quad_mask) {
    v = fmaxf(v, __shfl_xor_sync(quad_mask, v, 1));
    v = fmaxf(v, __shfl_xor_sync(quad_mask, v, 2));
    return v;
}

__device__ __forceinline__ float tc_quad_reduce_sum(float v, uint32_t quad_mask) {
    v += __shfl_xor_sync(quad_mask, v, 1);
    v += __shfl_xor_sync(quad_mask, v, 2);
    return v;
}

__device__ __forceinline__ uint32_t tc_pack_bf162(float a, float b) {
    const __nv_bfloat162 packed = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&packed);
}

}  // namespace

extern "C" __global__ __launch_bounds__(TC_BLOCK_THREADS, 2) void qsa_prefill_attn_tc_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ qkv_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ selection_ptr,
    const int32_t* __restrict__ page_table_ptr,
    int32_t page_table_stride,
    const int32_t* __restrict__ token_request_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ partial_out_ptr,
    float* __restrict__ partial_lse_ptr,
    int32_t num_splits,
    float scale,
    int32_t direct_pages,
    int32_t num_tokens
) {
    (void)partial_out_ptr;
    (void)partial_lse_ptr;
    (void)num_splits;

    const int base_row = static_cast<int>(blockIdx.x) * TC_QM;
    const int kv_head = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;      // 0..2
    const int wd = warp & 1;       // 0..1
    const int g_id = lane >> 2;    // 0..7
    const int tid_g = lane & 3;    // 0..3
    const int ld_mat = lane >> 3;
    const int ld_row_in_mat = lane & 7;

    // Total static smem: 45,056 + ~920 < 46,200 B (< 48 KiB -> 2 CTAs/SM on GA100).
    union TcSharedBuf {
        struct {
            alignas(16) __nv_bfloat16 s_k[BN * D];
            alignas(16) __nv_bfloat16 s_v[BN * D];
            alignas(8) float s_scores[TC_D_WARPS][TC_M_WARPS][16][BN];
        } loop;
        alignas(16) __nv_bfloat16 s_out[TC_QM * GROUP][D];
    };
    __shared__ TcSharedBuf smem;
    __shared__ int64_t s_phys_tok[2][BN];
    __shared__ uint32_t s_row_mask[2][TC_QM];
    __shared__ uint32_t s_merge_tok[BN];
    __shared__ uint32_t s_merge_mask[BN];
    __shared__ int32_t s_pos[TC_QM];
    __shared__ int32_t s_count[TC_QM];
    __shared__ int32_t s_req[TC_QM];
    __shared__ int32_t s_has_tile[2];
    __shared__ int32_t s_active_q[2];
    __shared__ int32_t s_union_mode;
    __shared__ int32_t s_shared_req;
    __shared__ int32_t s_indep_q;
    __shared__ int32_t s_indep_tile;

    if (tid < TC_QM) {
        const int row = base_row + tid;
        int cnt = 0;
        int req = -1;
        if (row < num_tokens) {
            req = token_request_ptr[row];
            cnt = selection_ptr[static_cast<int64_t>(row) * SEL_STRIDE + SEL_STRIDE - 1];
            if (cnt < 0) {
                cnt = 0;
            } else if (cnt > SEL_STRIDE - 1) {
                cnt = SEL_STRIDE - 1;
            }
        }
        s_count[tid] = cnt;
        s_req[tid] = req;
        s_pos[tid] = 0;
    }
    if (tid == 0) {
        s_union_mode = 1;
        s_has_tile[0] = 0;
        s_has_tile[1] = 0;
        s_active_q[0] = -1;
        s_active_q[1] = -1;
        s_shared_req = -1;
        s_indep_q = 0;
        s_indep_tile = 0;
    }
    __syncthreads();

    int num_active = 0;
    int shared_req = -1;
    bool same_req = true;
    int min_active_cnt = SEL_STRIDE;
    #pragma unroll
    for (int q = 0; q < TC_QM; ++q) {
        if (s_count[q] > 0) {
            ++num_active;
            if (shared_req < 0) {
                shared_req = s_req[q];
            } else if (s_req[q] != shared_req) {
                same_req = false;
            }
            if (s_count[q] < min_active_cnt) {
                min_active_cnt = s_count[q];
            }
        }
    }
    if (tid == 0) {
        s_shared_req = shared_req;
    }

    // Per-thread constant mapping of MMA rows r0, r1 in [0..47] -> (query_token, head_in_group).
    const int r0_local = wm * 16 + g_id;
    const int r1_local = r0_local + 8;
    const int q0 = r0_local / GROUP;
    const int h0 = r0_local - q0 * GROUP;
    const int q1 = r1_local / GROUP;
    const int h1 = r1_local - q1 * GROUP;

    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }
    float row_max0 = NEG_INF_SCORE;
    float row_max1 = NEG_INF_SCORE;
    float row_norm0 = 0.0f;
    float row_norm1 = 0.0f;

    if (num_active > 0) {
        // 1. Validate strict ascending non-negative selections across all active rows for union mode.
        int local_ok = (same_req && num_active >= 2) ? 1 : 0;
        if (local_ok) {
            #pragma unroll
            for (int q = 0; q < TC_QM; ++q) {
                const int cnt = s_count[q];
                if (cnt <= 0) {
                    continue;
                }
                const int32_t* row_sel =
                    selection_ptr + static_cast<int64_t>(base_row + q) * SEL_STRIDE;
                for (int idx = tid; idx < cnt; idx += TC_BLOCK_THREADS) {
                    const int32_t v = row_sel[idx];
                    if (v < 0 || (idx > 0 && v <= row_sel[idx - 1])) {
                        local_ok = 0;
                    }
                }
            }
        }
        if (!local_ok) {
            s_union_mode = 0;
        }
        __syncthreads();

        // 2. Quick mid-stream overlap probe in Warp 0: stay in union mode iff >= 1.35 rows/key.
        if (s_union_mode && warp == 0) {
            const int sample_off = (min_active_cnt >= 64) ? (min_active_cnt >> 1) : 0;
            const int64_t b0 = static_cast<int64_t>(base_row) * SEL_STRIDE + sample_off + lane;
            const uint32_t t0 = (sample_off + lane < s_count[0])
                                    ? static_cast<uint32_t>(selection_ptr[b0])
                                    : TC_END_TOK;
            const uint32_t t1 = (sample_off + lane < s_count[1])
                                    ? static_cast<uint32_t>(selection_ptr[b0 + SEL_STRIDE])
                                    : TC_END_TOK;
            const uint32_t t2 = (sample_off + lane < s_count[2])
                                    ? static_cast<uint32_t>(selection_ptr[b0 + 2 * SEL_STRIDE])
                                    : TC_END_TOK;
            const uint32_t t3 = (sample_off + lane < s_count[3])
                                    ? static_cast<uint32_t>(selection_ptr[b0 + 3 * SEL_STRIDE])
                                    : TC_END_TOK;
            uint32_t u_tok, u_mask;
            tc_merge_4way_32(t0, t1, t2, t3, u_tok, u_mask, s_merge_tok, s_merge_mask, lane);
            const bool vu = (u_tok != TC_END_TOK);
            const int unique_cnt = __popc(__ballot_sync(0xffffffffu, vu));
            const int consumed =
                __popc(__ballot_sync(0xffffffffu, vu && ((u_mask & 1u) != 0u))) +
                __popc(__ballot_sync(0xffffffffu, vu && ((u_mask & 2u) != 0u))) +
                __popc(__ballot_sync(0xffffffffu, vu && ((u_mask & 4u) != 0u))) +
                __popc(__ballot_sync(0xffffffffu, vu && ((u_mask & 8u) != 0u)));
            if (lane == 0 && (unique_cnt == 0 || consumed * 100 < unique_cnt * 135)) {
                s_union_mode = 0;
            }
        }
        __syncthreads();

        // 3. Load Q[16, 128] slice for this warp into registers (32 uint32 regs/thread).
        uint32_t q_reg[8][4];
        {
            const bool valid_q0 = (base_row + q0) < num_tokens;
            const bool valid_q1 = (base_row + q1) < num_tokens;
            const int64_t q_row0_base =
                (static_cast<int64_t>(base_row + q0) * HEADS + kv_head * GROUP + h0) * D;
            const int64_t q_row1_base =
                (static_cast<int64_t>(base_row + q1) * HEADS + kv_head * GROUP + h1) * D;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int k_col0 = wd * TC_D_SLICE + kt * 16 + 2 * tid_g;
                const int k_col1 = k_col0 + 8;
                q_reg[kt][0] = valid_q0
                                   ? *reinterpret_cast<const uint32_t*>(q_ptr + q_row0_base + k_col0)
                                   : 0u;
                q_reg[kt][1] = valid_q1
                                   ? *reinterpret_cast<const uint32_t*>(q_ptr + q_row1_base + k_col0)
                                   : 0u;
                q_reg[kt][2] = valid_q0
                                   ? *reinterpret_cast<const uint32_t*>(q_ptr + q_row0_base + k_col1)
                                   : 0u;
                q_reg[kt][3] = valid_q1
                                   ? *reinterpret_cast<const uint32_t*>(q_ptr + q_row1_base + k_col1)
                                   : 0u;
            }
        }

        const float score_scale = scale * LOG2E;

        auto prepare_next_tile = [&](int buf_idx) {
            if (warp != 0) {
                return;
            }
            if (s_union_mode) {
                const int p0 = s_pos[0];
                const int p1 = s_pos[1];
                const int p2 = s_pos[2];
                const int p3 = s_pos[3];
                const int c0 = s_count[0];
                const int c1 = s_count[1];
                const int c2 = s_count[2];
                const int c3 = s_count[3];
                if (p0 >= c0 && p1 >= c1 && p2 >= c2 && p3 >= c3) {
                    if (lane == 0) {
                        s_has_tile[buf_idx] = 0;
                    }
                    return;
                }
                const int64_t base_sel = static_cast<int64_t>(base_row) * SEL_STRIDE;
                const uint32_t t0 =
                    (p0 + lane < c0) ? static_cast<uint32_t>(selection_ptr[base_sel + p0 + lane])
                                     : TC_END_TOK;
                const uint32_t t1 =
                    (p1 + lane < c1)
                        ? static_cast<uint32_t>(selection_ptr[base_sel + SEL_STRIDE + p1 + lane])
                        : TC_END_TOK;
                const uint32_t t2 =
                    (p2 + lane < c2)
                        ? static_cast<uint32_t>(selection_ptr[base_sel + 2 * SEL_STRIDE + p2 + lane])
                        : TC_END_TOK;
                const uint32_t t3 =
                    (p3 + lane < c3)
                        ? static_cast<uint32_t>(selection_ptr[base_sel + 3 * SEL_STRIDE + p3 + lane])
                        : TC_END_TOK;
                uint32_t u_tok, u_mask;
                tc_merge_4way_32(t0, t1, t2, t3, u_tok, u_mask, s_merge_tok, s_merge_mask, lane);
                const bool vu = (u_tok != TC_END_TOK);
                const int64_t req_page_base =
                    static_cast<int64_t>(s_shared_req) * page_table_stride;
                int64_t phys_tok = -1;
                if (vu) {
                    const int tok = static_cast<int>(u_tok);
                    if (direct_pages) {
                        phys_tok = static_cast<int64_t>(page_table_ptr[req_page_base]) * PAGE +
                                   static_cast<int64_t>(tok);
                    } else {
                        const int page = page_table_ptr[req_page_base + (tok / PAGE)];
                        phys_tok = static_cast<int64_t>(page) * PAGE + (tok % PAGE);
                    }
                }
                s_phys_tok[buf_idx][lane] = phys_tok;
                const uint32_t m0 = __ballot_sync(0xffffffffu, vu && ((u_mask & 1u) != 0u));
                const uint32_t m1 = __ballot_sync(0xffffffffu, vu && ((u_mask & 2u) != 0u));
                const uint32_t m2 = __ballot_sync(0xffffffffu, vu && ((u_mask & 4u) != 0u));
                const uint32_t m3 = __ballot_sync(0xffffffffu, vu && ((u_mask & 8u) != 0u));
                if (lane == 0) {
                    s_row_mask[buf_idx][0] = m0;
                    s_row_mask[buf_idx][1] = m1;
                    s_row_mask[buf_idx][2] = m2;
                    s_row_mask[buf_idx][3] = m3;
                    s_pos[0] = p0 + __popc(m0);
                    s_pos[1] = p1 + __popc(m1);
                    s_pos[2] = p2 + __popc(m2);
                    s_pos[3] = p3 + __popc(m3);
                    s_active_q[buf_idx] = -1;
                    s_has_tile[buf_idx] = ((m0 | m1 | m2 | m3) != 0u) ? 1 : 0;
                }
            } else {
                // Independent-row tile iterator across q = 0..3.
                int q = s_indep_q;
                int tile = s_indep_tile;
                while (q < TC_QM && tile * BN >= s_count[q]) {
                    ++q;
                    tile = 0;
                }
                if (q >= TC_QM) {
                    if (lane == 0) {
                        s_indep_q = TC_QM;
                        s_indep_tile = 0;
                        s_has_tile[buf_idx] = 0;
                    }
                    return;
                }
                const int cnt = s_count[q];
                const int idx = tile * BN + lane;
                int tok = -1;
                if (idx < cnt) {
                    tok = selection_ptr[static_cast<int64_t>(base_row + q) * SEL_STRIDE + idx];
                }
                const int64_t req_page_base = static_cast<int64_t>(s_req[q]) * page_table_stride;
                int64_t phys_tok = -1;
                if (tok >= 0) {
                    if (direct_pages) {
                        phys_tok = static_cast<int64_t>(page_table_ptr[req_page_base]) * PAGE +
                                   static_cast<int64_t>(tok);
                    } else {
                        const int page = page_table_ptr[req_page_base + (tok / PAGE)];
                        phys_tok = static_cast<int64_t>(page) * PAGE + (tok % PAGE);
                    }
                }
                s_phys_tok[buf_idx][lane] = phys_tok;
                const uint32_t mq = __ballot_sync(0xffffffffu, phys_tok >= 0);
                if (lane == 0) {
                    s_row_mask[buf_idx][0] = (q == 0) ? mq : 0u;
                    s_row_mask[buf_idx][1] = (q == 1) ? mq : 0u;
                    s_row_mask[buf_idx][2] = (q == 2) ? mq : 0u;
                    s_row_mask[buf_idx][3] = (q == 3) ? mq : 0u;
                    s_active_q[buf_idx] = q;
                    s_has_tile[buf_idx] = 1;
                    s_indep_q = q;
                    s_indep_tile = tile + 1;
                }
            }
        };

        auto issue_kv_async = [&](const __nv_bfloat16* cache_ptr, __nv_bfloat16* smem_buf, int buf_idx) {
            #pragma unroll
            for (int iter = 0; iter < 5; ++iter) {
                const int r = iter * TC_NUM_WARPS + warp;
                const int64_t phys_tok = s_phys_tok[buf_idx][r];
                const bool valid = (phys_tok >= 0);
                const int64_t safe_tok = valid ? phys_tok : 0;
                const int swiz_chunk = lane ^ (r & 7);
                const __nv_bfloat16* src =
                    cache_ptr + ((safe_tok * KV_HEADS + kv_head) * D) + lane * 8;
                const uint32_t dst = smem_u32(smem_buf + r * D + swiz_chunk * 8);
                cp_async_cg_16_zfill(dst, src, valid);
            }
            if (warp < 2) {
                const int r = 30 + warp;
                const int64_t phys_tok = s_phys_tok[buf_idx][r];
                const bool valid = (phys_tok >= 0);
                const int64_t safe_tok = valid ? phys_tok : 0;
                const int swiz_chunk = lane ^ (r & 7);
                const __nv_bfloat16* src =
                    cache_ptr + ((safe_tok * KV_HEADS + kv_head) * D) + lane * 8;
                const uint32_t dst = smem_u32(smem_buf + r * D + swiz_chunk * 8);
                cp_async_cg_16_zfill(dst, src, valid);
            }
            cp_async_commit();
        };

        // 4. Unified 2-stage cp.async FlashAttention-2 Tensor Core loop.
        prepare_next_tile(0);
        __syncthreads();
        if (s_has_tile[0]) {
            issue_kv_async(k_cache_ptr, smem.loop.s_k, 0);
            issue_kv_async(v_cache_ptr, smem.loop.s_v, 0);
            int curr = 0;
            while (s_has_tile[curr]) {
                const int next = curr ^ 1;
                const int active_q = s_active_q[curr];
                const bool wm_active =
                    (active_q < 0) || (active_q == wm) || (active_q == wm + 1);

                cp_async_wait<1>();
                __syncthreads();

                // Phase 1: Q @ K[curr]^T (16x128 x 128x32 -> 16x32)
                if (wm_active) {
                    float s_acc[4][4];
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        s_acc[nt][0] = 0.0f;
                        s_acc[nt][1] = 0.0f;
                        s_acc[nt][2] = 0.0f;
                        s_acc[nt][3] = 0.0f;
                    }
                    #pragma unroll
                    for (int kt = 0; kt < 8; ++kt) {
                        const int d_chunk_base = (wd * TC_D_SLICE + kt * 16) >> 3;
                        const int k_chunk = d_chunk_base + (ld_mat & 1);
                        #pragma unroll
                        for (int nt_pair = 0; nt_pair < 2; ++nt_pair) {
                            const int k_row = nt_pair * 16 + ((ld_mat >> 1) * 8) + ld_row_in_mat;
                            const int swiz_chunk = k_chunk ^ (k_row & 7);
                            const uint32_t k_addr =
                                smem_u32(smem.loop.s_k + k_row * D + swiz_chunk * 8);
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, k_addr);
                            mma_m16n8k16_bf16(s_acc[nt_pair * 2 + 0], q_reg[kt], b0_0, b1_0);
                            mma_m16n8k16_bf16(s_acc[nt_pair * 2 + 1], q_reg[kt], b0_1, b1_1);
                        }
                    }
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int col_pair = nt * 4 + tid_g;
                        const int swiz = col_pair ^ ((g_id & 3) << 2);
                        *reinterpret_cast<float2*>(&smem.loop.s_scores[wd][wm][g_id][swiz * 2]) =
                            make_float2(s_acc[nt][0], s_acc[nt][1]);
                        *reinterpret_cast<float2*>(&smem.loop.s_scores[wd][wm][g_id + 8][swiz * 2]) =
                            make_float2(s_acc[nt][2], s_acc[nt][3]);
                    }
                }

                prepare_next_tile(next);
                __syncthreads();

                const bool has_next = (s_has_tile[next] != 0);
                if (has_next) {
                    issue_kv_async(k_cache_ptr, smem.loop.s_k, next);
                }

                // Phase 2: Sequential per-row FP32 online softmax (only 8 live score regs!)
                uint32_t p_reg[2][4];
                if (wm_active) {
                    const uint32_t quad_mask = 0xFu << (g_id * 4);
                    float a0 = 1.0f;
                    float a1 = 1.0f;

                    // Row r0 (g_id)
                    const uint32_t mask0 = s_row_mask[curr][q0];
                    if (mask0 != 0u) {
                        float sc[4][2];
                        float m0 = NEG_INF_SCORE;
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int col_pair = nt * 4 + tid_g;
                            const int swiz = col_pair ^ ((g_id & 3) << 2);
                            const float2 ha = *reinterpret_cast<const float2*>(
                                &smem.loop.s_scores[0][wm][g_id][swiz * 2]
                            );
                            const float2 hb = *reinterpret_cast<const float2*>(
                                &smem.loop.s_scores[1][wm][g_id][swiz * 2]
                            );
                            const int c0 = nt * 8 + 2 * tid_g;
                            sc[nt][0] = ((mask0 >> c0) & 1u) ? ((ha.x + hb.x) * score_scale) : NEG_INF_SCORE;
                            sc[nt][1] = ((mask0 >> (c0 + 1)) & 1u) ? ((ha.y + hb.y) * score_scale) : NEG_INF_SCORE;
                            m0 = fmaxf(m0, fmaxf(sc[nt][0], sc[nt][1]));
                        }
                        m0 = tc_quad_reduce_max(m0, quad_mask);
                        const float next_max0 = fmaxf(row_max0, m0);
                        a0 = softmax_exp2(row_max0 - next_max0);
                        float sum0 = 0.0f;
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int c0 = nt * 8 + 2 * tid_g;
                            sc[nt][0] = ((mask0 >> c0) & 1u) ? softmax_exp2(sc[nt][0] - next_max0) : 0.0f;
                            sc[nt][1] = ((mask0 >> (c0 + 1)) & 1u) ? softmax_exp2(sc[nt][1] - next_max0) : 0.0f;
                            sum0 += sc[nt][0] + sc[nt][1];
                        }
                        sum0 = tc_quad_reduce_sum(sum0, quad_mask);
                        row_norm0 = row_norm0 * a0 + sum0;
                        row_max0 = next_max0;
                        p_reg[0][0] = tc_pack_bf162(sc[0][0], sc[0][1]);
                        p_reg[0][2] = tc_pack_bf162(sc[1][0], sc[1][1]);
                        p_reg[1][0] = tc_pack_bf162(sc[2][0], sc[2][1]);
                        p_reg[1][2] = tc_pack_bf162(sc[3][0], sc[3][1]);
                    } else {
                        p_reg[0][0] = 0u;
                        p_reg[0][2] = 0u;
                        p_reg[1][0] = 0u;
                        p_reg[1][2] = 0u;
                    }

                    // Row r1 (g_id + 8)
                    const uint32_t mask1 = s_row_mask[curr][q1];
                    if (mask1 != 0u) {
                        float sc[4][2];
                        float m1 = NEG_INF_SCORE;
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int col_pair = nt * 4 + tid_g;
                            const int swiz = col_pair ^ ((g_id & 3) << 2);
                            const float2 ha = *reinterpret_cast<const float2*>(
                                &smem.loop.s_scores[0][wm][g_id + 8][swiz * 2]
                            );
                            const float2 hb = *reinterpret_cast<const float2*>(
                                &smem.loop.s_scores[1][wm][g_id + 8][swiz * 2]
                            );
                            const int c0 = nt * 8 + 2 * tid_g;
                            sc[nt][0] = ((mask1 >> c0) & 1u) ? ((ha.x + hb.x) * score_scale) : NEG_INF_SCORE;
                            sc[nt][1] = ((mask1 >> (c0 + 1)) & 1u) ? ((ha.y + hb.y) * score_scale) : NEG_INF_SCORE;
                            m1 = fmaxf(m1, fmaxf(sc[nt][0], sc[nt][1]));
                        }
                        m1 = tc_quad_reduce_max(m1, quad_mask);
                        const float next_max1 = fmaxf(row_max1, m1);
                        a1 = softmax_exp2(row_max1 - next_max1);
                        float sum1 = 0.0f;
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int c0 = nt * 8 + 2 * tid_g;
                            sc[nt][0] = ((mask1 >> c0) & 1u) ? softmax_exp2(sc[nt][0] - next_max1) : 0.0f;
                            sc[nt][1] = ((mask1 >> (c0 + 1)) & 1u) ? softmax_exp2(sc[nt][1] - next_max1) : 0.0f;
                            sum1 += sc[nt][0] + sc[nt][1];
                        }
                        sum1 = tc_quad_reduce_sum(sum1, quad_mask);
                        row_norm1 = row_norm1 * a1 + sum1;
                        row_max1 = next_max1;
                        p_reg[0][1] = tc_pack_bf162(sc[0][0], sc[0][1]);
                        p_reg[0][3] = tc_pack_bf162(sc[1][0], sc[1][1]);
                        p_reg[1][1] = tc_pack_bf162(sc[2][0], sc[2][1]);
                        p_reg[1][3] = tc_pack_bf162(sc[3][0], sc[3][1]);
                    } else {
                        p_reg[0][1] = 0u;
                        p_reg[0][3] = 0u;
                        p_reg[1][1] = 0u;
                        p_reg[1][3] = 0u;
                    }

                    #pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        o_acc[nt][0] *= a0;
                        o_acc[nt][1] *= a0;
                        o_acc[nt][2] *= a1;
                        o_acc[nt][3] *= a1;
                    }
                }

                if (has_next) {
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();

                // Phase 3: O += P[curr] @ V[curr] (16x32 x 32x128 -> 16x128)
                if (wm_active) {
                    #pragma unroll
                    for (int kt = 0; kt < 2; ++kt) {
                        const int k0 = kt * 16;
                        const int v_row = k0 + (ld_mat & 1) * 8 + ld_row_in_mat;
                        #pragma unroll
                        for (int nt_pair = 0; nt_pair < 8; ++nt_pair) {
                            const int d_chunk_base = (wd * TC_D_SLICE + nt_pair * 16) >> 3;
                            const int v_chunk = d_chunk_base + (ld_mat >> 1);
                            const int swiz_chunk = v_chunk ^ (v_row & 7);
                            const uint32_t v_addr =
                                smem_u32(smem.loop.s_v + v_row * D + swiz_chunk * 8);
                            uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                            ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, v_addr);
                            mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 0], p_reg[kt], vb0_0, vb1_0);
                            mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 1], p_reg[kt], vb0_1, vb1_1);
                        }
                    }
                }

                if (has_next) {
                    __syncthreads();
                    issue_kv_async(v_cache_ptr, smem.loop.s_v, next);
                }
                curr = next;
            }
        }
    }

    // 4. Coalesced epilogue via aliased s_out[48][256]:
    //    Round normalized FP32 attention output to BF16, multiply by FP32 sigmoid(gate),
    //    and store with coalesced 128-bit uint4 transactions (exact match with direct_cuda).
    __syncthreads();
    const bool has0 = (row_norm0 > 0.0f);
    const bool has1 = (row_norm1 > 0.0f);
    const float inv_l0 = has0 ? (1.0f / fmaxf(row_norm0, NORM_FLOOR)) : 0.0f;
    const float inv_l1 = has1 ? (1.0f / fmaxf(row_norm1, NORM_FLOOR)) : 0.0f;

    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int d = wd * TC_D_SLICE + nt * 8 + 2 * tid_g;
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(
            has0 ? (o_acc[nt][0] * inv_l0) : 0.0f,
            has0 ? (o_acc[nt][1] * inv_l0) : 0.0f
        );
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(
            has1 ? (o_acc[nt][2] * inv_l1) : 0.0f,
            has1 ? (o_acc[nt][3] * inv_l1) : 0.0f
        );
        *reinterpret_cast<__nv_bfloat162*>(&smem.s_out[r0_local][d]) = o0;
        *reinterpret_cast<__nv_bfloat162*>(&smem.s_out[r1_local][d]) = o1;
    }
    __syncthreads();

    // 48 rows * 32 uint4 chunks = 1,536 chunks across 192 threads = 8 coalesced uint4/thread.
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        const int r = iter * TC_NUM_WARPS + warp;  // 0..47
        const int q_idx = r / GROUP;
        const int row = base_row + q_idx;
        if (row < num_tokens) {
            const int head = kv_head * GROUP + (r - q_idx * GROUP);
            const int d = lane * 8;
            const uint4 raw_o = *reinterpret_cast<const uint4*>(&smem.s_out[r][d]);
            const int64_t gate_base =
                static_cast<int64_t>(row) * QKV_STRIDE + static_cast<int64_t>(head) * 2 * D + D + d;
            const uint4 raw_g = *reinterpret_cast<const uint4*>(qkv_ptr + gate_base);

            const float2 o0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_o.x));
            const float2 o1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_o.y));
            const float2 o2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_o.z));
            const float2 o3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_o.w));

            const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_g.x));
            const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_g.y));
            const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_g.z));
            const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_g.w));

            const __nv_bfloat162 r0 =
                __floats2bfloat162_rn(o0.x * sigmoid_f32(g0.x), o0.y * sigmoid_f32(g0.y));
            const __nv_bfloat162 r1 =
                __floats2bfloat162_rn(o1.x * sigmoid_f32(g1.x), o1.y * sigmoid_f32(g1.y));
            const __nv_bfloat162 r2 =
                __floats2bfloat162_rn(o2.x * sigmoid_f32(g2.x), o2.y * sigmoid_f32(g2.y));
            const __nv_bfloat162 r3 =
                __floats2bfloat162_rn(o3.x * sigmoid_f32(g3.x), o3.y * sigmoid_f32(g3.y));

            uint4 raw_out;
            raw_out.x = *reinterpret_cast<const uint32_t*>(&r0);
            raw_out.y = *reinterpret_cast<const uint32_t*>(&r1);
            raw_out.z = *reinterpret_cast<const uint32_t*>(&r2);
            raw_out.w = *reinterpret_cast<const uint32_t*>(&r3);

            const int64_t out_base = (static_cast<int64_t>(row) * HEADS + head) * D + d;
            *reinterpret_cast<uint4*>(out_ptr + out_base) = raw_out;
        }
    }
}

namespace {

constexpr int V2_D_WARPS = 4;
constexpr int V2_WARPS = TC_M_WARPS * V2_D_WARPS;
constexpr int V2_THREADS = V2_WARPS * 32;
constexpr int V2_ROWS = TC_QM * GROUP;
constexpr int V2_D_SLICE = D / V2_D_WARPS;
constexpr int V2_BLOCK = 4;
constexpr unsigned FULL_WARP = 0xffffffffu;

struct V2Tile {
    int physical[BN];
    uint32_t mask[TC_QM];
};

union V2Shared {
    struct {
        alignas(16) __nv_bfloat16 key[BN * D];
        alignas(16) __nv_bfloat16 value[BN * D];
        alignas(8) float scores[V2_D_WARPS][V2_ROWS][BN];
        alignas(16) __nv_bfloat16 probability[V2_ROWS][P_STRIDE];
    } tile;
    alignas(16) __nv_bfloat16 output[V2_ROWS][D];
    alignas(16) float merge_checkpoint[8 * 4 * 32];
};
static_assert(sizeof(V2Shared) == 61184);

struct V2Selection {
    int count[TC_QM];
    int position[TC_QM];
    int request[TC_QM];
    int cursor[TC_QM];
    int groups[TC_QM];
    int num_groups;
    volatile int live_rows;
    int dense;
    int block_count;
    int active;
    int active_m_tiles;
    int merge_group;
    int tile_start;
    int tile_end;
    int has_next;
    uint32_t ids[32];
    uint32_t members[32];
    uint32_t pair_ids[2][32];
    uint32_t pair_members[2][32];
};

__device__ __forceinline__ void v2_merge_pair(
    V2Selection& s, const int* selections, int base_row,
    int groups, int pair, int lane
) {
    const int q0 = 2 * pair;
    const int q1 = q0 + 1;
    const int a = (groups & (1 << q0)) ? (s.cursor[q0] + lane) * V2_BLOCK : s.count[q0];
    const int b = (groups & (1 << q1)) ? (s.cursor[q1] + lane) * V2_BLOCK : s.count[q1];
    const uint32_t ai = a < s.count[q0] ? selections[(base_row + q0) * SEL_STRIDE + a] : TC_END_TOK;
    const uint32_t bi = b < s.count[q1] ? selections[(base_row + q1) * SEL_STRIDE + b] : TC_END_TOK;
    uint32_t id, mask;
    tc_merge_2way_32(ai, 1u << q0, bi, 1u << q1, id, mask,
                     s.pair_ids[pair], s.pair_members[pair], lane);
}

__device__ __forceinline__ void v2_merge_pairs(V2Selection& s, int lane) {
    uint32_t id, mask;
    tc_merge_2way_32(
        s.pair_ids[0][lane], s.pair_members[0][lane],
        s.pair_ids[1][lane], s.pair_members[1][lane],
        id, mask, s.ids, s.members, lane
    );
}

__device__ __forceinline__ bool v2_overlap(const uint32_t* ids, const uint32_t* masks,
                                          int lane, int numerator, int denominator) {
    const bool valid = ids[lane] != TC_END_TOK;
    const int unique = __popc(__ballot_sync(FULL_WARP, valid));
    const int uses = __reduce_add_sync(FULL_WARP, valid ? __popc(masks[lane]) : 0);
    return unique != 0 && uses * denominator >= unique * numerator;
}

__device__ __forceinline__ void v2_load_tile(
    V2Tile& tile, const V2Selection& s, const int* selections, const int* pages,
    int base_row, int active, int position, int stride, bool direct, bool sorted, int lane
) {
    const int q_first = __ffs(active) - 1;
    int tok = -1;
    uint32_t members = active;
    if (s.dense) {
        tok = position + lane;
    } else if (s.merge_group) {
        const int block = (position + lane) / V2_BLOCK;
        if (block < s.block_count) {
            tok = static_cast<int>(s.ids[block]) + lane % V2_BLOCK;
            members = s.members[block];
        }
    } else if (position + lane < s.count[q_first]) {
        tok = selections[(base_row + q_first) * SEL_STRIDE + position + lane];
    }
    uint32_t live = 0;
    bool valid = false;
    #pragma unroll
    for (int q = 0; q < TC_QM; ++q) {
        const bool keep = tok >= 0 && ((members >> q) & 1) && (!sorted || tok <= s.position[q]);
        valid |= keep;
        const uint32_t mask = __ballot_sync(FULL_WARP, keep);
        if (lane == q) live = mask;
    }
    if (lane < TC_QM) tile.mask[lane] = live;
    // Selection membership and the causal tail determine whether this token needs a cache read.
    int physical = -1;
    if (valid) {
        const auto* req_pages = pages + s.request[q_first] * stride;
        physical = direct ? req_pages[0] * PAGE + tok
                          : req_pages[tok / PAGE] * PAGE + tok % PAGE;
    }
    tile.physical[lane] = physical;
}

__device__ __forceinline__ void v2_copy_kv(
    __nv_bfloat16* dest, const __nv_bfloat16* cache, const V2Tile& tile,
    int kv_head, int warp, int lane
) {
    #pragma unroll 1
    for (int row = warp; row < BN; row += V2_WARPS) {
        const int physical = tile.physical[row];
        const auto* src = cache + ((static_cast<int64_t>(max(physical, 0)) * KV_HEADS + kv_head) * D) + lane * 8;
        cp_async_cg_16_zfill(smem_u32(dest + row * D + (lane ^ (row & 7)) * 8),
                             src, physical >= 0);
    }
    cp_async_commit();
}

__device__ __forceinline__ void v2_softmax(
    V2Shared& smem, const V2Tile& tile, int wm, int lane, float score_scale,
    float* maxima, float* norms, float* alpha
) {
    #pragma unroll 1
    for (int r = wm * 16; r < (wm + 1) * 16; ++r) {
        const bool valid = (tile.mask[r / GROUP] >> lane) & 1;
        const int col = lane ^ ((r & 3) << 3);
        const float dot =
            (smem.tile.scores[0][r][col] + smem.tile.scores[1][r][col]) +
            (smem.tile.scores[2][r][col] + smem.tile.scores[3][r][col]);
        const float score = valid ? dot * score_scale : NEG_INF_SCORE;
        const float old_max = maxima[r];
        const float next_max = fmaxf(old_max, warp_reduce_max(score));
        const float rescale = softmax_exp2(old_max - next_max);
        const float prob = valid ? softmax_exp2(score - next_max) : 0.0f;
        const float sum = warp_reduce_sum(prob);
        smem.tile.probability[r][lane] = __float2bfloat16_rn(prob);
        if (lane == 0) {
            maxima[r] = next_max;
            norms[r] = norms[r] * rescale + sum;
            alpha[r] = rescale;
        }
    }
}

template <int N, bool Save>
__device__ __forceinline__ void v2_checkpoint_merge(float (&out)[N][4], V2Shared& smem, int lane) {
    volatile float* temp = smem.merge_checkpoint;
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (Save) temp[(4 * i + j) * 32 + lane] = out[i][j];
            else out[i][j] = temp[(4 * i + j) * 32 + lane];
        }
    }
}

__device__ __forceinline__ uint32_t v2_gate_pair(uint32_t output, uint32_t gate) {
    const float2 o = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&output));
    const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gate));
    return tc_pack_bf162(o.x * sigmoid_f32(g.x), o.y * sigmoid_f32(g.y));
}

}  // namespace

extern "C" __global__ __maxnreg__(72) void qsa_prefill_attn_tc_v2_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ qkv_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ selection_ptr,
    const int32_t* __restrict__ page_table_ptr,
    int32_t page_table_stride,
    const int32_t* __restrict__ token_request_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ partial_out_ptr,
    float* __restrict__ partial_lse_ptr,
    int32_t num_splits,
    float scale,
    int32_t direct_pages,
    int32_t num_tokens,
    const int32_t* __restrict__ positions_ptr,
    int32_t selections_sorted
) {
    (void)partial_out_ptr;
    (void)partial_lse_ptr;
    (void)num_splits;

    extern __shared__ __align__(16) unsigned char dynamic_smem[];
    auto& smem = *reinterpret_cast<V2Shared*>(dynamic_smem);
    __shared__ V2Selection selection;
    // Keep one output fragment per lane in shared memory to fit the register budget.
    constexpr int register_fragments = 7;
    constexpr int shared_fragments = V2_D_SLICE / 8 - register_fragments;
    __shared__ float4 saved[shared_fragments][V2_THREADS];
    __shared__ V2Tile tiles[2];
    __shared__ float alpha[V2_ROWS];
    __shared__ float row_max[V2_ROWS];
    __shared__ float row_norm[V2_ROWS];
    __shared__ int share_all;
    __shared__ int share_pair[2];

    const int base_row = blockIdx.x * TC_QM;
    const int kv_head = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int wm = warp / V2_D_WARPS;
    const int wd = warp % V2_D_WARPS;
    const int g = lane / 4;
    const int tg = lane % 4;
    const int r0 = wm * 16 + g;
    const int r1 = r0 + 8;
    const int q0 = r0 / GROUP;
    const int q1 = r1 / GROUP;
    const int ld_mat = lane / 8;
    const int ld_row = lane % 8;
    const int live_rows = min(TC_QM, num_tokens - base_row);
    const int active_rows = (1 << live_rows) - 1;

    if (tid < TC_QM) {
        const int row = base_row + tid;
        selection.position[tid] = tid < live_rows ? positions_ptr[row] : -1;
        selection.request[tid] = tid < live_rows ? token_request_ptr[row] : -1;
        selection.cursor[tid] = 0;
    }
    __syncthreads();
    if (tid == 0) {
        bool same = true;
        int max_pos = selection.position[0];
        for (int q = 1; q < live_rows; ++q) {
            same &= selection.request[q] == selection.request[0];
            max_pos = max(max_pos, selection.position[q]);
        }
        selection.live_rows = live_rows;
        selection.dense = selections_sorted && same && max_pos < 2048;
        share_all = selections_sorted && same;
    }
    __syncthreads();
    // The histogram selector emits count=position+1 and contiguous IDs below 2048.
    if (tid < TC_QM) {
        int count = 0;
        if (tid < live_rows) {
            count = selection.dense ? selection.position[tid] + 1
                : selection_ptr[(base_row + tid) * SEL_STRIDE + SEL_STRIDE - 1];
        }
        selection.count[tid] = max(0, min(SEL_STRIDE - 1, count));
    }
    __syncthreads();

    // Probe one 32-block union. Its membership counts give useful reads per unique block.
    if (selections_sorted && !selection.dense) {
        if (warp < 2) {
            v2_merge_pair(selection, selection_ptr, base_row, active_rows, warp, lane);
            const bool shared_req = selection.request[2 * warp] == selection.request[2 * warp + 1];
            const bool overlap = v2_overlap(selection.pair_ids[warp], selection.pair_members[warp],
                                           lane, 7, 5);
            if (lane == 0) share_pair[warp] = shared_req && overlap;
        }
        __syncthreads();
        if (warp == 0 && share_all) {
            v2_merge_pairs(selection, lane);
            const bool overlap = v2_overlap(selection.ids, selection.members, lane, 2, 1);
            if (lane == 0) share_all = overlap;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int groups = 0;
        if (selection.dense || share_all) {
            selection.groups[groups++] = active_rows;
        } else {
            for (int q = 0; q < live_rows; ++q) {
                if (selections_sorted && (q % 2 == 0) && share_pair[q / 2]) {
                    selection.groups[groups++] = 3 << q;
                    ++q;
                } else {
                    selection.groups[groups++] = 1 << q;
                }
            }
        }
        selection.num_groups = groups;
    }
    __syncthreads();

    float out[register_fragments][4] = {};
    #pragma unroll
    for (int i = 0; i < shared_fragments; ++i) saved[i][tid] = make_float4(0, 0, 0, 0);
    if (tid < V2_ROWS) {
        row_max[tid] = NEG_INF_SCORE;
        row_norm[tid] = 0.0f;
    }
    __syncthreads();
    const float score_scale = scale * LOG2E;

    // Keep tile scheduling in shared memory so only the MMA state stays live
    // through address preparation and block merging.
    for (int group = 0; group < selection.num_groups; ++group) {
        if (tid == 0) {
            selection.active = selection.groups[group];
            selection.active_m_tiles =
                ((selection.active & 3) ? 1 : 0) |
                ((selection.active & 6) ? 2 : 0) |
                ((selection.active & 12) ? 4 : 0);
            selection.merge_group = selections_sorted && !selection.dense && __popc(selection.active) > 1;
            selection.tile_start = 0;
            selection.tile_end = 0;
            if (selection.dense) {
                for (int q = 0; q < TC_QM; ++q) {
                    selection.tile_end = max(selection.tile_end, selection.count[q]);
                }
            } else if (!selection.merge_group) {
                selection.tile_end = selection.count[__ffs(selection.active) - 1];
            }
        }
        __syncthreads();
        while (true) {
            if (selection.merge_group) {
                if (warp < 2) {
                    v2_merge_pair(selection, selection_ptr, base_row, selection.active, warp, lane);
                }
                __syncthreads();
                if (warp == 0) {
                    // Warp 0 reuses the idle tile buffer while the pair union runs.
                    v2_checkpoint_merge<register_fragments, true>(out, smem, lane);
                    v2_merge_pairs(selection, lane);
                    const bool present = selection.ids[lane] != TC_END_TOK;
                    const int count = __popc(__ballot_sync(FULL_WARP, present));
                    if (lane == 0) {
                        selection.block_count = count;
                        selection.tile_start = 0;
                        selection.tile_end = count * V2_BLOCK;
                    }
                    #pragma unroll
                    for (int q = 0; q < TC_QM; ++q) {
                        const int used = __popc(__ballot_sync(FULL_WARP,
                            present && ((selection.members[lane] >> q) & 1)));
                        if (lane == q) selection.cursor[q] += used;
                    }
                    v2_checkpoint_merge<register_fragments, false>(out, smem, lane);
                }
                __syncthreads();
            }
            if (!selection.tile_end) break;
            if (tid == 0) selection.has_next = BN < selection.tile_end;
            if (warp == 0) {
                v2_load_tile(tiles[0], selection, selection_ptr, page_table_ptr, base_row,
                             selection.active, 0, page_table_stride, direct_pages, selections_sorted, lane);
            }
            __syncthreads();
            v2_copy_kv(smem.tile.key, k_cache_ptr, tiles[0], kv_head, warp, lane);
            v2_copy_kv(smem.tile.value, v_cache_ptr, tiles[0], kv_head, warp, lane);
            for (int curr = 0; ; curr ^= 1) {
                const int next = curr ^ 1;
                const bool has_next = selection.has_next;
                const bool mma_active = selection.active_m_tiles & (1 << wm);
                cp_async_wait<1>();
                __syncthreads();
                if (mma_active) {
                    const int q_base0 = ((base_row + q0) * HEADS + kv_head * GROUP + r0 % GROUP) * D;
                    const int q_base1 = ((base_row + q1) * HEADS + kv_head * GROUP + r1 % GROUP) * D;
                    #pragma unroll 1
                    for (int nt = 0; nt < 4; ++nt) {
                        float scores[4] = {};
                        #pragma unroll 1
                        for (int kt = 0; kt < 4; ++kt) {
                            const int d = wd * V2_D_SLICE + kt * 16 + 2 * tg;
                            uint32_t q_reg[4] = {
                                q0 < selection.live_rows ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr + q_base0 + d)) : 0,
                                q1 < selection.live_rows ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr + q_base1 + d)) : 0,
                                q0 < selection.live_rows ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr + q_base0 + d + 8)) : 0,
                                q1 < selection.live_rows ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr + q_base1 + d + 8)) : 0,
                            };
                            const int chunk = (wd * V2_D_SLICE + kt * 16) / 8 + (ld_mat & 1);
                            const int row = nt * 8 + ld_row;
                            const int swiz = chunk ^ (row & 7);
                            uint32_t b0, b1;
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                                : "=r"(b0), "=r"(b1) : "r"(smem_u32(smem.tile.key + row * D + swiz * 8)));
                            mma_m16n8k16_bf16(scores, q_reg, b0, b1);
                        }
                        const int c = (nt * 8 + 2 * tg) ^ ((g & 3) << 3);
                        *reinterpret_cast<float2*>(&smem.tile.scores[wd][r0][c]) =
                            make_float2(scores[0], scores[1]);
                        *reinterpret_cast<float2*>(&smem.tile.scores[wd][r1][c]) =
                            make_float2(scores[2], scores[3]);
                    }
                }
                if (has_next && warp == 0) {
                    v2_load_tile(tiles[next], selection, selection_ptr, page_table_ptr, base_row,
                                 selection.active, selection.tile_start + BN, page_table_stride,
                                 direct_pages, selections_sorted, lane);
                }
                __syncthreads();
                if (has_next) v2_copy_kv(smem.tile.key, k_cache_ptr, tiles[next], kv_head, warp, lane);
                if (mma_active && wd == 0) {
                    v2_softmax(smem, tiles[curr], wm, lane, score_scale, row_max, row_norm, alpha);
                }
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncthreads();

                if (mma_active) {
                    const float a0 = alpha[r0], a1 = alpha[r1];
                    #pragma unroll
                    for (int nt = 0; nt < register_fragments; ++nt) {
                        out[nt][0] *= a0;
                        out[nt][1] *= a0;
                        out[nt][2] *= a1;
                        out[nt][3] *= a1;
                    }
                    #pragma unroll 1
                    for (int kt = 0; kt < 2; ++kt) {
                        uint32_t p[4];
                        const int pr = ld_row + (ld_mat & 1) * 8;
                        const int pc = kt * 16 + (ld_mat / 2) * 8;
                        ldmatrix_x4(p[0], p[1], p[2], p[3],
                                    smem_u32(&smem.tile.probability[wm * 16 + pr][pc]));
                        const int vr = kt * 16 + (ld_mat & 1) * 8 + ld_row;
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int vc = (wd * V2_D_SLICE / 8 + nt * 2 + ld_mat / 2) ^ (vr & 7);
                            uint32_t b0, b1, b2, b3;
                            ldmatrix_x4_trans(b0, b1, b2, b3, smem_u32(smem.tile.value + vr * D + vc * 8));
                            #pragma unroll
                            for (int m = 0; m < 2; ++m) {
                                const int slice = 2 * nt + m;
                                const uint32_t vb0 = m == 0 ? b0 : b2;
                                const uint32_t vb1 = m == 0 ? b1 : b3;
                                if (slice < register_fragments) {
                                    mma_m16n8k16_bf16(out[slice], p, vb0, vb1);
                                } else {
                                    const float4 prev = saved[slice - register_fragments][tid];
                                    float acc[4] = {
                                        prev.x * (kt ? 1 : a0), prev.y * (kt ? 1 : a0),
                                        prev.z * (kt ? 1 : a1), prev.w * (kt ? 1 : a1),
                                    };
                                    mma_m16n8k16_bf16(acc, p, vb0, vb1);
                                    saved[slice - register_fragments][tid] = make_float4(acc[0], acc[1], acc[2], acc[3]);
                                }
                            }
                        }
                    }
                }
                if (tid == 0) {
                    selection.tile_start += BN;
                    selection.has_next = selection.tile_start + BN < selection.tile_end;
                }
                __syncthreads();
                if (!has_next) break;
                v2_copy_kv(smem.tile.value, v_cache_ptr, tiles[next], kv_head, warp, lane);
            }
            if (!selection.merge_group) break;
        }
        // An empty group may exit before it reaches a tile barrier.
        __syncthreads();
    }

    const float inv0 = row_norm[r0] > 0 ? 1.0f / fmaxf(row_norm[r0], NORM_FLOOR) : 0.0f;
    const float inv1 = row_norm[r1] > 0 ? 1.0f / fmaxf(row_norm[r1], NORM_FLOOR) : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d = wd * V2_D_SLICE + nt * 8 + 2 * tg;
        const float4 a = nt < register_fragments
            ? make_float4(out[nt][0], out[nt][1], out[nt][2], out[nt][3])
            : saved[nt - register_fragments][tid];
        *reinterpret_cast<uint32_t*>(&smem.output[r0][d]) =
            tc_pack_bf162(a.x * inv0, a.y * inv0);
        *reinterpret_cast<uint32_t*>(&smem.output[r1][d]) =
            tc_pack_bf162(a.z * inv1, a.w * inv1);
    }
    __syncthreads();
    for (int r = warp; r < selection.live_rows * GROUP; r += V2_WARPS) {
        const int row = base_row + r / GROUP;
        const int head = kv_head * GROUP + r % GROUP;
        const int d = lane * 8;
        auto* dest = out_ptr + (static_cast<int64_t>(row) * HEADS + head) * D + d;
        const auto* gate = qkv_ptr + static_cast<int64_t>(row) * QKV_STRIDE + head * 2 * D + D + d;
        const uint4 o = *reinterpret_cast<const uint4*>(&smem.output[r][d]);
        const uint4 g = *reinterpret_cast<const uint4*>(gate);
        *reinterpret_cast<uint4*>(dest) = make_uint4(
            v2_gate_pair(o.x, g.x), v2_gate_pair(o.y, g.y),
            v2_gate_pair(o.z, g.z), v2_gate_pair(o.w, g.w)
        );
    }
}
