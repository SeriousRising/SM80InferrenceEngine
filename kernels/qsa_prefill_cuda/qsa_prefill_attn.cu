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
