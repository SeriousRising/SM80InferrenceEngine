// SPDX-License-Identifier: Apache-2.0
// Raw SM80 CUDA BF16 Tensor-Core NoPE Banded-Relative + Dynamic Sink FlashAttention-2
// kernels for Inkling-2-Mini (Unit I5).
//
// Fifteen entry points in one SM80 cubin (`inkling_rel_attn.cubin`):
//   - inkling_swa_attn_cuda: Single-CTA SWA-1024 FlashAttention-2 with ring KV addressing,
//     inline R @ rel_proj banded relative bias, dynamic sink online softmax, and fused
//     BF16-round + sigmoid(gate_attn) epilogue. Grid = (M, 8, 1), block = 128 (4 warps).
//   - inkling_global_attn_split_cuda: Split-K global FlashAttention-2 with inline relative
//     bias for dist < rel_extent (skipped for dist >= rel_extent) and dynamic sink on split 0.
//     Writes unnormalized FP32 partial_O, natural-log partial_m, and partial_l.
//     Grid = (M, N, 8), block = 128 (4 warps).
//   - inkling_global_attn_merge_cuda: Exact FP32 log-sum-exp merge across arbitrary num_splits
//     with fused BF16-round + sigmoid(gate_attn) epilogue. Grid = (M, 6, 1), block = 128.
//   - inkling_global_attn_merge_fast_cuda: Warp-cooperative split metadata reads through 32 splits.
//   - inkling_swa_prefill_bm5_cuda: Query-tiled (BM_Q = 5, 5 x 3 = 15/16 MMA rows) SWA-1024
//     prefill FlashAttention-2 with per-query causal/window masking, inline R @ rel_proj,
//     dynamic sink, and gated BF16 epilogue. Grid = (num_groups, 8, 1), block = 128.
//   - inkling_global_prefill_bm5_cuda: Query-tiled (BM_Q = 5, 15/16 MMA rows) Split-K global
//     prefill FlashAttention-2 writing the exact partial_O/m/l layout consumed by
//     inkling_global_attn_merge_cuda. Grid = (num_groups, num_splits, 8), block = 128.
//   - inkling_swa_attn_split_cuda / inkling_swa_prefill_bm5_split_cuda: SWA ring and masks
//     with the global Split-K partial layout and shared merge.
//   - inkling_swa_prefill_bm20_cuda / inkling_global_prefill_bm20_cuda: warp-specialized-M
//     (BM_Q = 20) deep-context prefill with the BM5 ABIs and output layouts. Each of the 4 warps
//     owns 5 queries (15/16 MMA rows) across all D = 128 dims, so one pass over the KV tiles
//     serves 20 queries and scores, softmax and P stay in registers.
//   - inkling_swa_prefill_bm20_split_cuda: the BM20 SWA tile with dual-BF16 Split-K partials.
//   - inkling_swa_prefill_bm20_tc_cuda / inkling_swa_prefill_bm20_tc_split_cuda: BM20 SWA
//     with Tensor Core relative bias for contiguous query positions.
//   - inkling_global_prefill_bm20_weighted_cuda: the global BM20 ABI with cost-weighted
//     Split-K and reverse query-group scheduling.
//   - inkling_global_prefill_bm80_cuda: eight warps with two 5-query tiles per warp.
//     Grid = (num_groups, num_splits, 8), block = 256, dynamic smem = 92,800 B.
//
// Fixed Inkling-2-Mini geometry:
//   HEADS = 24, KV_HEADS = 8, GQA = 3, D = 128, D_REL = 16, REL_EXTENT = 1024, BN = 32.
//
// SM80 design & memory budget:
//   - BM=1 and BM=5 partition D into 4 x 32-dim slices. BM=20 partitions the query rows.
//   - Hardware BF16 Tensor Core MMA (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)
//     for both Q @ K^T (`ldmatrix.x4`) and P @ V (`ldmatrix.x4.trans`).
//   - 2-stage `cp.async.cg.shared.global` pipelining with XOR-swizzled K/V smem (`chunk ^ (r & 7)`):
//     0 bank conflicts on cp.async, ldmatrix.x4, and ldmatrix.x4.trans.
//   - Inline R @ rel_proj reads only the active BN = 32 distance columns via coalesced `__ldg`
//     (and skips rel_proj completely for global tiles with dist >= rel_extent).
//   - BM=1 decode/small-M static smem = 19,440 B (~19.0 KiB < 48 KiB), 0 B dynamic smem, 4 CTAs/SM.
//   - BM_Q=5 prefill static smem = 26,592 B (~26.0 KiB < 48 KiB), 0 B dynamic smem, 3 CTAs/SM;
//     every group [q_start, q_start + q_len) must belong to a single KV cache slot.
//   - BM_Q=20 prefill static smem = 37,104 B (scalar SWA) / 38,128 B (Tensor Core bias),
//     0 B dynamic smem. The Tensor Core path uses s_rel[4][16][40] and five BF16 MMAs per in-band tile.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

namespace {

constexpr int HEADS = 24;
constexpr int KV_HEADS = 8;
constexpr int GQA = HEADS / KV_HEADS;   // 3
constexpr int D = 128;
constexpr int D_REL = 16;
constexpr int SLIDING_WINDOW = 1024;
constexpr int BN = 32;
constexpr int BM_Q = 5;
constexpr int BM_ROWS = BM_Q * GQA;             // 15 rows <= 16 (single m16n8k16 M-tile)
constexpr int BM_ROWS_PER_WARP = 4;             // ceil(15 / 4) = 4 rows/warp
constexpr int BM20_Q = 20;
constexpr int BM80_WARPS = 8;
constexpr int BM80_M_TILES = 2;
constexpr int BM80_Q = BM80_WARPS * BM80_M_TILES * BM_Q;
constexpr int BM80_THREADS = BM80_WARPS * 32;

constexpr int NUM_WARPS = 4;
constexpr int BM20_Q_PER_WARP = BM20_Q / NUM_WARPS;
constexpr int BM20_REL_DISTANCES = BN + BM20_Q_PER_WARP - 1;  // 36
constexpr int BM20_REL_STRIDE = (BM20_REL_DISTANCES + 7) / 8 * 8;  // five m16n8k16 tiles
constexpr int BLOCK_THREADS = NUM_WARPS * 32;  // 128
constexpr int D_PER_WARP = D / NUM_WARPS;      // 32
constexpr int P_STRIDE = 40;                   // 80 bytes: 16B-aligned, 0 bank conflicts
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2 = 0.6931471805599453f;
constexpr float NORM_FLOOR = 1.0e-20f;

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16_zfill(
    uint32_t dst_smem,
    const void* src_gmem,
    bool valid
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int src_size = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst_smem), "l"(src_gmem), "r"(src_size)
        : "memory"
    );
#else
    (void)dst_smem;
    (void)src_gmem;
    (void)valid;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    uint32_t smem_addr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
#else
    r0 = r1 = r2 = r3 = smem_addr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    uint32_t smem_addr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
#else
    r0 = r1 = r2 = r3 = smem_addr;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
    );
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
#endif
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

// Match Inkling-2 reference & mlx_vlm: SDPA output rounds to BF16 before multiplying
// by sigmoid(gate_attn) in FP32, then rounds the gated product back to BF16.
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

template <bool IS_SWA, bool SPLIT_OUT = !IS_SWA>
__device__ __forceinline__ void inkling_rel_attn_impl(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ gate_attn_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_m_ptr,
    float* __restrict__ partial_l_ptr,
    int32_t kv_cache_slot_stride,
    int32_t sliding_window_size,
    int32_t rel_extent,
    int32_t num_splits,
    float scale
) {
    // SWA endpoints and padded tile columns can extend past INT32_MAX.
    using KeyIndex = std::conditional_t<IS_SWA, uint32_t, int32_t>;
    const int row = static_cast<int>(blockIdx.x);
    const int split = SPLIT_OUT ? static_cast<int>(blockIdx.y) : 0;
    const int kv_head = SPLIT_OUT ? static_cast<int>(blockIdx.z) : static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int tid_g = lane & 3;

    // Total static shared memory:
    //   s_k: 8192 B, s_v: 8192 B, s_scores: 1536 B, s_p: 1280 B, s_r: 192 B,
    //   s_alpha/s_row_max/s_row_norm: 48 B -> 19,440 B (~19.0 KiB < 48 KiB).
    //   Split-K SWA adds 1280 B for s_p_lo.
    __shared__ alignas(16) __nv_bfloat16 s_k[BN * D];
    __shared__ alignas(16) __nv_bfloat16 s_v[BN * D];
    __shared__ alignas(16) float s_scores[NUM_WARPS][GQA][BN];
    __shared__ alignas(16) __nv_bfloat16 s_p[16][P_STRIDE];
    __shared__ alignas(16) __nv_bfloat16 s_p_lo[16][P_STRIDE];
    __shared__ alignas(16) float s_r[GQA][D_REL];
    __shared__ alignas(16) float s_alpha[4];
    __shared__ alignas(16) float s_row_max[4];
    __shared__ alignas(16) float s_row_norm[4];

    const int32_t slot = slot_ids_ptr[row];
    const int32_t pos = positions_ptr[row];
    const int32_t eff_win = (sliding_window_size > 0) ? sliding_window_size : SLIDING_WINDOW;
    const int32_t ring_cap = kv_cache_slot_stride;
    const bool pow2_ring = IS_SWA && ring_cap > 0 && ((ring_cap & (ring_cap - 1)) == 0);
    const int32_t eff_rel_extent = (rel_extent > 0) ? rel_extent : 0;

    KeyIndex k_start = 0;
    KeyIndex k_end = 0;
    if (slot >= 0 && pos >= 0 && kv_cache_slot_stride > 0) {
        if constexpr (IS_SWA) {
            const int64_t end = static_cast<int64_t>(pos) + 1;
            k_end = end;
            k_start = (end > eff_win) ? (end - eff_win) : 0;
        } else {
            k_end = pos + 1;
            if (k_end > kv_cache_slot_stride) {
                k_end = kv_cache_slot_stride;
            }
            k_start = 0;
        }
    }

    const KeyIndex num_keys = (k_end > k_start) ? (k_end - k_start) : 0;
    const int32_t num_tiles = (num_keys + BN - 1) / BN;
    const int32_t eff_splits = SPLIT_OUT && num_splits > 0 ? num_splits : 1;
    const int32_t tile_start =
        SPLIT_OUT ? static_cast<int32_t>((static_cast<int64_t>(split) * num_tiles) / eff_splits) : 0;
    const int32_t tile_end =
        SPLIT_OUT ? static_cast<int32_t>((static_cast<int64_t>(split + 1) * num_tiles) / eff_splits)
                  : num_tiles;

    // Output accumulator O[16, 32] for this warp's 32-dim slice (16 float regs/thread).
    float o_acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    // Dynamic sink online softmax state: warps 0..2 own GQA heads g = 0..2.
    // Split 0 (and unsplit SWA) initializes (m = sink_logit * LOG2E, l = 1.0f, O = 0.0f).
    // Splits > 0 initialize (m = -INFINITY, l = 0.0f, O = 0.0f).
    float row_max = -INFINITY;
    float row_norm = 0.0f;
    if (warp < GQA) {
        if (!SPLIT_OUT || split == 0) {
            const int head = kv_head * GQA + warp;
            const float sink_nat = __bfloat162float(
                sink_logits_ptr[static_cast<int64_t>(row) * HEADS + head]
            );
            row_max = sink_nat * LOG2E;
            row_norm = 1.0f;
        }
    }

    auto issue_kv_async = [&](const __nv_bfloat16* cache_ptr, __nv_bfloat16* smem_buf, int32_t tile) {
        const KeyIndex tile_k0 = k_start + tile * BN;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int r = iter * 8 + warp * 2 + (lane >> 4);
            const int chunk = lane & 15;
            const KeyIndex k_pos = tile_k0 + r;
            const bool in_range = (slot >= 0) && (k_pos >= KeyIndex{0}) && (k_pos < k_end);
            int32_t cache_pos = 0;
            if (in_range) {
                if constexpr (IS_SWA) {
                    cache_pos = pow2_ring ? (k_pos & (ring_cap - 1)) : (k_pos % ring_cap);
                } else {
                    cache_pos = k_pos;
                }
            }
            const bool valid = in_range && (cache_pos >= 0) && (cache_pos < kv_cache_slot_stride);
            const int64_t safe_slot = valid ? static_cast<int64_t>(slot) : 0;
            const int64_t safe_pos = valid ? static_cast<int64_t>(cache_pos) : 0;
            const int swiz_chunk = chunk ^ (r & 7);
            const __nv_bfloat16* src =
                cache_ptr +
                ((safe_slot * kv_cache_slot_stride + safe_pos) * KV_HEADS + kv_head) * D +
                chunk * 8;
            const uint32_t dst = smem_u32(smem_buf + r * D + swiz_chunk * 8);
            cp_async_cg_16_zfill(dst, src, valid);
        }
        cp_async_commit();
    };

    if (tile_start < tile_end) {
        // Load Q[3, 32] slice for this warp directly into MMA A-fragment registers (8 regs/thread).
        uint32_t q_reg[2][4];
        const int r0 = g_id;
        const int64_t q_row0_base =
            (static_cast<int64_t>(row) * HEADS + kv_head * GQA + r0) * D;
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int k_col0 = warp * D_PER_WARP + kt * 16 + 2 * tid_g;
            const int k_col1 = k_col0 + 8;
            q_reg[kt][0] = (r0 < GQA)
                               ? *reinterpret_cast<const uint32_t*>(q_ptr + q_row0_base + k_col0)
                               : 0u;
            q_reg[kt][1] = 0u;
            q_reg[kt][2] = (r0 < GQA)
                               ? *reinterpret_cast<const uint32_t*>(q_ptr + q_row0_base + k_col1)
                               : 0u;
            q_reg[kt][3] = 0u;
        }

        // Load R[3, 16] into s_r[3][16] once (warps 0..2 load 16 BF16s each).
        if (warp < GQA && lane < D_REL) {
            const int head = kv_head * GQA + warp;
            s_r[warp][lane] = __bfloat162float(
                r_ptr[(static_cast<int64_t>(row) * HEADS + head) * D_REL + lane]
            );
        }

        // Zero unused padded rows of s_p[3..15][0..31] once before the loop.
        for (int pr = GQA + warp; pr < 16; pr += NUM_WARPS) {
            s_p[pr][lane] = __float2bfloat16_rn(0.0f);
            if constexpr (IS_SWA && SPLIT_OUT) {
                s_p_lo[pr][lane] = __float2bfloat16_rn(0.0f);
            }
        }

        // Prologue: prefetch K[tile_start] and V[tile_start].
        issue_kv_async(k_cache_ptr, s_k, tile_start);
        issue_kv_async(v_cache_ptr, s_v, tile_start);

        const int ld_mat = lane >> 3;
        const int ld_row_in_mat = lane & 7;

        for (int32_t tile = tile_start; tile < tile_end; ++tile) {
            const bool has_next = (tile + 1) < tile_end;

            // Wait for K[tile]; V[tile] stays in flight.
            cp_async_wait<1>();
            __syncthreads();

            // 1. Partial Q @ K[tile]^T for this warp's 32-dim slice: [16, 32] x [32, 32] -> [16, 32].
            float s_acc[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_acc[nt][0] = 0.0f;
                s_acc[nt][1] = 0.0f;
                s_acc[nt][2] = 0.0f;
                s_acc[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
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

            // Store partial scores (only rows r0 < GQA = 3 are active; 0 bank conflicts).
            if (r0 < GQA) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int col_pair = nt * 4 + tid_g;
                    const int swiz0 = col_pair ^ ((r0 & 3) << 2);
                    *reinterpret_cast<float2*>(&s_scores[warp][r0][swiz0 * 2]) =
                        make_float2(s_acc[nt][0], s_acc[nt][1]);
                }
            }
            __syncthreads();

            // Done reading s_k: immediately stream K[tile + 1] while computing softmax.
            if (has_next) {
                issue_kv_async(k_cache_ptr, s_k, tile + 1);
            }

            // 2. Reduce 4 partial scores + inline banded-relative bias + online softmax.
            // Warps 0..2 own GQA heads g = 0..2; 32 lanes map 1:1 to BN = 32 keys.
            if (warp < GQA) {
                const int g = warp;
                const KeyIndex tile_k0 = k_start + tile * BN;
                const KeyIndex k_pos = tile_k0 + lane;
                const bool valid_col = (k_pos < k_end);
                const int32_t tile_dist_min = pos - (tile_k0 + BN - 1);
                const int32_t tile_dist_max = pos - tile_k0;
                const bool tile_has_rel =
                    (eff_rel_extent > 0) && (tile_dist_min < eff_rel_extent) && (tile_dist_max >= 0);

                const int col_pair = lane >> 1;
                const int col_sub = lane & 1;
                const int swiz_c = ((col_pair ^ ((g & 3) << 2)) << 1) | col_sub;
                const float dot =
                    (s_scores[0][g][swiz_c] + s_scores[1][g][swiz_c]) +
                    (s_scores[2][g][swiz_c] + s_scores[3][g][swiz_c]);

                float rel_bias = 0.0f;
                if (tile_has_rel) {
                    const int32_t dist = pos - k_pos;
                    if (valid_col && dist >= 0 && dist < eff_rel_extent) {
                        float rel_acc = 0.0f;
                        #pragma unroll
                        for (int d = 0; d < D_REL; ++d) {
                            const __nv_bfloat16 rp =
                                __ldg(&rel_proj_ptr[static_cast<int64_t>(d) * eff_rel_extent + dist]);
                            rel_acc += s_r[g][d] * __bfloat162float(rp);
                        }
                        rel_bias = __bfloat162float(__float2bfloat16_rn(rel_acc));
                    }
                }

                const float score_log2 = valid_col ? ((dot * scale + rel_bias) * LOG2E) : -INFINITY;
                const float tile_max = warp_reduce_max(score_log2);
                const float next_max = fmaxf(row_max, tile_max);
                const bool finite_max = isfinite(next_max);
                const float alpha =
                    (row_norm > 0.0f && finite_max) ? exp2f(row_max - next_max) : 0.0f;
                const float prob =
                    (valid_col && finite_max) ? exp2f(score_log2 - next_max) : 0.0f;
                const float tile_sum = warp_reduce_sum(prob);
                row_norm = row_norm * alpha + tile_sum;
                row_max = next_max;
                const __nv_bfloat16 p_hi = __float2bfloat16_rn(prob);
                s_p[g][lane] = p_hi;
                if constexpr (IS_SWA && SPLIT_OUT) {
                    s_p_lo[g][lane] = __float2bfloat16_rn(prob - __bfloat162float(p_hi));
                }
                if (lane == 0) {
                    s_alpha[g] = alpha;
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
            const float a0 = (r0 < GQA) ? s_alpha[r0] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                o_acc[nt][0] *= a0;
                o_acc[nt][1] *= a0;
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
                uint32_t p_lo_reg[4];
                if constexpr (IS_SWA && SPLIT_OUT) {
                    ldmatrix_x4(
                        p_lo_reg[0], p_lo_reg[1], p_lo_reg[2], p_lo_reg[3],
                        smem_u32(&s_p_lo[p_row][p_col])
                    );
                }

                const int v_row = k0 + (ld_mat & 1) * 8 + ld_row_in_mat;
                #pragma unroll
                for (int nt_pair = 0; nt_pair < 2; ++nt_pair) {
                    const int d_chunk_base = (warp * D_PER_WARP + nt_pair * 16) >> 3;
                    const int v_chunk = d_chunk_base + (ld_mat >> 1);
                    const int swiz_chunk = v_chunk ^ (v_row & 7);
                    const uint32_t v_addr = smem_u32(s_v + v_row * D + swiz_chunk * 8);
                    uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                    ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, v_addr);
                    mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 0], p_reg, vb0_0, vb1_0);
                    mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 1], p_reg, vb0_1, vb1_1);
                    if constexpr (IS_SWA && SPLIT_OUT) {
                        mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 0], p_lo_reg, vb0_0, vb1_0);
                        mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 1], p_lo_reg, vb0_1, vb1_1);
                    }
                }
            }

            // Done reading s_v: prefetch V[tile + 1] into s_v.
            if (has_next) {
                __syncthreads();
                issue_kv_async(v_cache_ptr, s_v, tile + 1);
            }
        }
    }

    // Publish per-head softmax state to all 4 warps.
    if (warp < GQA && lane == 0) {
        s_row_max[warp] = row_max;
        s_row_norm[warp] = row_norm;
    }
    __syncthreads();

    const int r0 = g_id;
    if constexpr (!SPLIT_OUT) {
        if (r0 < GQA) {
            const int head0 = kv_head * GQA + r0;
            const float l0 = s_row_norm[r0];
            const float inv_l0 = (l0 > 0.0f) ? (1.0f / fmaxf(l0, NORM_FLOOR)) : 0.0f;
            const int64_t out_row0 = (static_cast<int64_t>(row) * HEADS + head0) * D;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int d = warp * D_PER_WARP + nt * 8 + 2 * tid_g;
                const __nv_bfloat162 g0 =
                    *reinterpret_cast<const __nv_bfloat162*>(gate_attn_ptr + out_row0 + d);
                const __nv_bfloat162 res0 =
                    gate_pair_bf162(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0, g0);
                *reinterpret_cast<__nv_bfloat162*>(out_ptr + out_row0 + d) = res0;
            }
        }
    } else {
        const int64_t p_base = (static_cast<int64_t>(row) * eff_splits + split) * HEADS;
        if (r0 < GQA) {
            const int head0 = kv_head * GQA + r0;
            const int64_t p_row0 = (p_base + head0) * D;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int d = warp * D_PER_WARP + nt * 8 + 2 * tid_g;
                *reinterpret_cast<float2*>(partial_o_ptr + p_row0 + d) =
                    make_float2(o_acc[nt][0], o_acc[nt][1]);
            }
        }
        if (warp == 0 && lane < GQA) {
            const int head = kv_head * GQA + lane;
            const float norm = s_row_norm[lane];
            const float m_log2 = s_row_max[lane];
            float m_nat = (norm > 0.0f && isfinite(m_log2)) ? (m_log2 * LN2) : -INFINITY;
            if constexpr (IS_SWA) {
                if (split == 0 && tile_start == tile_end) {
                    m_nat = __bfloat162float(sink_logits_ptr[static_cast<int64_t>(row) * HEADS + head]);
                }
            }
            partial_m_ptr[p_base + head] = m_nat;
            partial_l_ptr[p_base + head] = norm;
        }
    }
}

template <bool IS_SWA, bool SPLIT_OUT = !IS_SWA>
__device__ __forceinline__ void inkling_rel_attn_bm5_impl(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ gate_attn_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ group_starts_ptr,
    const int32_t* __restrict__ group_lens_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_m_ptr,
    float* __restrict__ partial_l_ptr,
    int32_t kv_cache_slot_stride,
    int32_t sliding_window_size,
    int32_t rel_extent,
    int32_t num_splits,
    float scale
) {
    // SWA endpoints and padded tile columns can extend past INT32_MAX.
    using KeyIndex = std::conditional_t<IS_SWA, uint32_t, int32_t>;
    const int grp = static_cast<int>(blockIdx.x);
    const int split = SPLIT_OUT ? static_cast<int>(blockIdx.y) : 0;
    const int kv_head = SPLIT_OUT ? static_cast<int>(blockIdx.z) : static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int tid_g = lane & 3;

    const int32_t q_start = group_starts_ptr[grp];
    const int32_t raw_q_len = group_lens_ptr[grp];
    const int32_t q_len = (raw_q_len <= 0) ? 0 : ((raw_q_len > BM_Q) ? BM_Q : raw_q_len);
    if (q_len == 0) {
        return;
    }
    const int active_rows = q_len * GQA;  // 3..15

    // Total static shared memory:
    //   s_k: 8192 B, s_v: 8192 B, s_scores: 7680 B, s_p: 1280 B, s_r: 960 B,
    //   s_alpha/s_row_max/s_row_norm: 192 B, s_q_pos/s_q_k_start/s_q_k_end: 96 B
    //   -> 26,592 B (~26.0 KiB < 32 KiB < 48 KiB), 0 B dynamic smem.
    //   Split-K SWA adds 1280 B for s_p_lo.
    __shared__ alignas(16) __nv_bfloat16 s_k[BN * D];
    __shared__ alignas(16) __nv_bfloat16 s_v[BN * D];
    __shared__ alignas(16) float s_scores[NUM_WARPS][BM_ROWS][BN];
    __shared__ alignas(16) __nv_bfloat16 s_p[16][P_STRIDE];
    __shared__ alignas(16) __nv_bfloat16 s_p_lo[16][P_STRIDE];
    __shared__ alignas(16) float s_r[BM_ROWS][D_REL];
    __shared__ alignas(16) float s_alpha[16];
    __shared__ alignas(16) float s_row_max[16];
    __shared__ alignas(16) float s_row_norm[16];
    __shared__ alignas(16) int32_t s_q_pos[8];
    __shared__ alignas(16) KeyIndex s_q_k_start[8];
    __shared__ alignas(16) KeyIndex s_q_k_end[8];

    const int32_t slot = slot_ids_ptr[q_start];
    const int32_t eff_win = (sliding_window_size > 0) ? sliding_window_size : SLIDING_WINDOW;
    const int32_t ring_cap = kv_cache_slot_stride;
    const bool pow2_ring = IS_SWA && ring_cap > 0 && ((ring_cap & (ring_cap - 1)) == 0);
    const int32_t eff_rel_extent = (rel_extent > 0) ? rel_extent : 0;

    if (tid < BM_Q) {
        int32_t pos_i = -1;
        KeyIndex ks_i = 0;
        KeyIndex ke_i = 0;
        if (tid < q_len) {
            const int32_t row_i = q_start + tid;
            const int32_t slot_i = slot_ids_ptr[row_i];
            pos_i = positions_ptr[row_i];
            if (slot >= 0 && slot_i == slot && pos_i >= 0 && kv_cache_slot_stride > 0) {
                if constexpr (IS_SWA) {
                    const int64_t end = static_cast<int64_t>(pos_i) + 1;
                    ke_i = end;
                    ks_i = (end > eff_win) ? (end - eff_win) : 0;
                } else {
                    ke_i = pos_i + 1;
                    if (ke_i > kv_cache_slot_stride) {
                        ke_i = kv_cache_slot_stride;
                    }
                    ks_i = 0;
                }
            }
        }
        s_q_pos[tid] = pos_i;
        s_q_k_start[tid] = ks_i;
        s_q_k_end[tid] = ke_i;
    }
    __syncthreads();

    KeyIndex group_k_start = 0;
    KeyIndex group_k_end = 0;
    bool any_keys = false;
    #pragma unroll
    for (int qi = 0; qi < BM_Q; ++qi) {
        if (qi < q_len) {
            const KeyIndex ks_i = s_q_k_start[qi];
            const KeyIndex ke_i = s_q_k_end[qi];
            if (ke_i > ks_i) {
                if (!any_keys) {
                    group_k_start = ks_i;
                    group_k_end = ke_i;
                    any_keys = true;
                } else {
                    if (ks_i < group_k_start) {
                        group_k_start = ks_i;
                    }
                    if (ke_i > group_k_end) {
                        group_k_end = ke_i;
                    }
                }
            }
        }
    }

    const KeyIndex num_keys = (group_k_end > group_k_start) ? (group_k_end - group_k_start) : 0;
    const int32_t num_tiles = (num_keys + BN - 1) / BN;
    const int32_t eff_splits = SPLIT_OUT && num_splits > 0 ? num_splits : 1;
    const int32_t tile_start =
        SPLIT_OUT ? static_cast<int32_t>((static_cast<int64_t>(split) * num_tiles) / eff_splits) : 0;
    const int32_t tile_end =
        SPLIT_OUT ? static_cast<int32_t>((static_cast<int64_t>(split + 1) * num_tiles) / eff_splits)
                  : num_tiles;

    // Output accumulator O[16, 32] for this warp's 32-dim slice (16 float regs/thread):
    //   d[0], d[1] -> row r0 = g_id (0..7)
    //   d[2], d[3] -> row r1 = g_id + 8 (8..15)
    float o_acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    // Per-warp online softmax state: warp `w` owns MMA rows `rg = w + 4 * slot_w` (<= 4 rows).
    // Split 0 (and unsplit SWA) initializes (m = sink_logit * LOG2E, l = 1.0f, O = 0.0f).
    // Splits > 0 initialize (m = -INFINITY, l = 0.0f, O = 0.0f).
    float row_max[BM_ROWS_PER_WARP];
    float row_norm[BM_ROWS_PER_WARP];
    #pragma unroll
    for (int slot_w = 0; slot_w < BM_ROWS_PER_WARP; ++slot_w) {
        const int rg = warp + slot_w * NUM_WARPS;
        row_max[slot_w] = -INFINITY;
        row_norm[slot_w] = 0.0f;
        if (rg < active_rows && (!SPLIT_OUT || split == 0)) {
            const int qi = rg / GQA;
            const int head = kv_head * GQA + (rg % GQA);
            const int32_t row = q_start + qi;
            const float sink_nat = __bfloat162float(
                sink_logits_ptr[static_cast<int64_t>(row) * HEADS + head]
            );
            row_max[slot_w] = sink_nat * LOG2E;
            row_norm[slot_w] = 1.0f;
        }
    }

    auto issue_kv_async = [&](const __nv_bfloat16* cache_ptr, __nv_bfloat16* smem_buf, int32_t tile) {
        const KeyIndex tile_k0 = group_k_start + tile * BN;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int r = iter * 8 + warp * 2 + (lane >> 4);
            const int chunk = lane & 15;
            const KeyIndex k_pos = tile_k0 + r;
            const bool in_range = (slot >= 0) && (k_pos >= group_k_start) && (k_pos < group_k_end);
            int32_t cache_pos = 0;
            if (in_range) {
                if constexpr (IS_SWA) {
                    cache_pos = pow2_ring ? (k_pos & (ring_cap - 1)) : (k_pos % ring_cap);
                } else {
                    cache_pos = k_pos;
                }
            }
            const bool valid = in_range && (cache_pos >= 0) && (cache_pos < kv_cache_slot_stride);
            const int64_t safe_slot = valid ? static_cast<int64_t>(slot) : 0;
            const int64_t safe_pos = valid ? static_cast<int64_t>(cache_pos) : 0;
            const int swiz_chunk = chunk ^ (r & 7);
            const __nv_bfloat16* src =
                cache_ptr +
                ((safe_slot * kv_cache_slot_stride + safe_pos) * KV_HEADS + kv_head) * D +
                chunk * 8;
            const uint32_t dst = smem_u32(smem_buf + r * D + swiz_chunk * 8);
            cp_async_cg_16_zfill(dst, src, valid);
        }
        cp_async_commit();
    };

    const int r0 = g_id;
    const int r1 = g_id + 8;
    const bool has_r0 = (r0 < active_rows);
    const bool has_r1 = (r1 < active_rows);

    if (tile_start < tile_end) {
        // Load Q[active_rows, 32] slice for this warp into MMA A-fragment registers (8 regs/thread):
        //   a[0], a[2] -> row r0 = g_id (0..7)
        //   a[1], a[3] -> row r1 = g_id + 8 (8..15)
        uint32_t q_reg[2][4];
        const int64_t q_row0_base =
            has_r0 ? ((static_cast<int64_t>(q_start + (r0 / GQA)) * HEADS +
                       (kv_head * GQA + (r0 % GQA))) *
                      D)
                   : 0;
        const int64_t q_row1_base =
            has_r1 ? ((static_cast<int64_t>(q_start + (r1 / GQA)) * HEADS +
                       (kv_head * GQA + (r1 % GQA))) *
                      D)
                   : 0;
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int k_col0 = warp * D_PER_WARP + kt * 16 + 2 * tid_g;
            const int k_col1 = k_col0 + 8;
            q_reg[kt][0] = has_r0
                               ? *reinterpret_cast<const uint32_t*>(q_ptr + q_row0_base + k_col0)
                               : 0u;
            q_reg[kt][1] = has_r1
                               ? *reinterpret_cast<const uint32_t*>(q_ptr + q_row1_base + k_col0)
                               : 0u;
            q_reg[kt][2] = has_r0
                               ? *reinterpret_cast<const uint32_t*>(q_ptr + q_row0_base + k_col1)
                               : 0u;
            q_reg[kt][3] = has_r1
                               ? *reinterpret_cast<const uint32_t*>(q_ptr + q_row1_base + k_col1)
                               : 0u;
        }

        // Load R[active_rows, 16] into s_r once (each warp loads its owned rows).
        if (lane < D_REL) {
            #pragma unroll
            for (int slot_w = 0; slot_w < BM_ROWS_PER_WARP; ++slot_w) {
                const int rg = warp + slot_w * NUM_WARPS;
                if (rg < active_rows) {
                    const int qi = rg / GQA;
                    const int head = kv_head * GQA + (rg % GQA);
                    const int32_t row = q_start + qi;
                    s_r[rg][lane] = __bfloat162float(
                        r_ptr[(static_cast<int64_t>(row) * HEADS + head) * D_REL + lane]
                    );
                }
            }
        }

        // Zero unused padded rows of s_p[active_rows..15][0..31] once before the loop.
        for (int pr = active_rows + warp; pr < 16; pr += NUM_WARPS) {
            s_p[pr][lane] = __float2bfloat16_rn(0.0f);
            if constexpr (IS_SWA && SPLIT_OUT) {
                s_p_lo[pr][lane] = __float2bfloat16_rn(0.0f);
            }
        }

        // Prologue: prefetch K[tile_start] and V[tile_start].
        issue_kv_async(k_cache_ptr, s_k, tile_start);
        issue_kv_async(v_cache_ptr, s_v, tile_start);

        const int ld_mat = lane >> 3;
        const int ld_row_in_mat = lane & 7;

        for (int32_t tile = tile_start; tile < tile_end; ++tile) {
            const bool has_next = (tile + 1) < tile_end;

            // Wait for K[tile]; V[tile] stays in flight.
            cp_async_wait<1>();
            __syncthreads();

            // 1. Partial Q @ K[tile]^T for this warp's 32-dim slice: [16, 32] x [32, 32] -> [16, 32].
            float s_acc[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_acc[nt][0] = 0.0f;
                s_acc[nt][1] = 0.0f;
                s_acc[nt][2] = 0.0f;
                s_acc[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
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

            // Store partial scores for active rows (both r0 in 0..7 and r1 in 8..14; 0 bank conflicts).
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col_pair = nt * 4 + tid_g;
                if (has_r0) {
                    const int swiz0 = col_pair ^ ((r0 & 3) << 2);
                    *reinterpret_cast<float2*>(&s_scores[warp][r0][swiz0 * 2]) =
                        make_float2(s_acc[nt][0], s_acc[nt][1]);
                }
                if (has_r1) {
                    const int swiz1 = col_pair ^ ((r1 & 3) << 2);
                    *reinterpret_cast<float2*>(&s_scores[warp][r1][swiz1 * 2]) =
                        make_float2(s_acc[nt][2], s_acc[nt][3]);
                }
            }
            __syncthreads();

            // Done reading s_k: immediately stream K[tile + 1] while computing softmax.
            if (has_next) {
                issue_kv_async(k_cache_ptr, s_k, tile + 1);
            }

            // 2. Reduce 4 partial scores + per-query causal/window mask + inline banded-relative
            //    bias + online softmax across all active_rows (<= 4 rows per warp).
            const KeyIndex tile_k0 = group_k_start + tile * BN;
            const KeyIndex k_pos = tile_k0 + lane;
            const int col_pair = lane >> 1;
            const int col_sub = lane & 1;

            #pragma unroll
            for (int slot_w = 0; slot_w < BM_ROWS_PER_WARP; ++slot_w) {
                const int rg = warp + slot_w * NUM_WARPS;
                if (rg < active_rows) {
                    const int qi = rg / GQA;
                    const int32_t q_pos = s_q_pos[qi];
                    const KeyIndex q_ks = s_q_k_start[qi];
                    const KeyIndex q_ke = s_q_k_end[qi];
                    const bool valid_col = (k_pos >= q_ks) && (k_pos < q_ke);

                    const int32_t tile_dist_min = q_pos - (tile_k0 + BN - 1);
                    const int32_t tile_dist_max = q_pos - tile_k0;
                    const bool tile_has_rel = (eff_rel_extent > 0) &&
                                              (tile_dist_min < eff_rel_extent) &&
                                              (tile_dist_max >= 0);

                    const int swiz_c = ((col_pair ^ ((rg & 3) << 2)) << 1) | col_sub;
                    const float dot =
                        (s_scores[0][rg][swiz_c] + s_scores[1][rg][swiz_c]) +
                        (s_scores[2][rg][swiz_c] + s_scores[3][rg][swiz_c]);

                    float rel_bias = 0.0f;
                    if (tile_has_rel) {
                        const int32_t dist = q_pos - k_pos;
                        if (valid_col && dist >= 0 && dist < eff_rel_extent) {
                            float rel_acc = 0.0f;
                            #pragma unroll
                            for (int d = 0; d < D_REL; ++d) {
                                const __nv_bfloat16 rp = __ldg(
                                    &rel_proj_ptr[static_cast<int64_t>(d) * eff_rel_extent + dist]
                                );
                                rel_acc += s_r[rg][d] * __bfloat162float(rp);
                            }
                            rel_bias = __bfloat162float(__float2bfloat16_rn(rel_acc));
                        }
                    }

                    const float score_log2 =
                        valid_col ? ((dot * scale + rel_bias) * LOG2E) : -INFINITY;
                    const float tile_max = warp_reduce_max(score_log2);
                    const float next_max = fmaxf(row_max[slot_w], tile_max);
                    const bool finite_max = isfinite(next_max);
                    const float alpha = (row_norm[slot_w] > 0.0f && finite_max)
                                            ? exp2f(row_max[slot_w] - next_max)
                                            : 0.0f;
                    const float prob =
                        (valid_col && finite_max) ? exp2f(score_log2 - next_max) : 0.0f;
                    const float tile_sum = warp_reduce_sum(prob);
                    row_norm[slot_w] = row_norm[slot_w] * alpha + tile_sum;
                    row_max[slot_w] = next_max;
                    const __nv_bfloat16 p_hi = __float2bfloat16_rn(prob);
                    s_p[rg][lane] = p_hi;
                    if constexpr (IS_SWA && SPLIT_OUT) {
                        s_p_lo[rg][lane] = __float2bfloat16_rn(prob - __bfloat162float(p_hi));
                    }
                    if (lane == 0) {
                        s_alpha[rg] = alpha;
                    }
                }
            }

            // Wait for V[tile]; K[tile + 1] (if has_next) remains in flight.
            if (has_next) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            // 3. Rescale O accumulators (both r0 and r1) and compute O += P[tile] @ V[tile].
            const float a0 = has_r0 ? s_alpha[r0] : 0.0f;
            const float a1 = has_r1 ? s_alpha[r1] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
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
                uint32_t p_lo_reg[4];
                if constexpr (IS_SWA && SPLIT_OUT) {
                    ldmatrix_x4(
                        p_lo_reg[0], p_lo_reg[1], p_lo_reg[2], p_lo_reg[3],
                        smem_u32(&s_p_lo[p_row][p_col])
                    );
                }

                const int v_row = k0 + (ld_mat & 1) * 8 + ld_row_in_mat;
                #pragma unroll
                for (int nt_pair = 0; nt_pair < 2; ++nt_pair) {
                    const int d_chunk_base = (warp * D_PER_WARP + nt_pair * 16) >> 3;
                    const int v_chunk = d_chunk_base + (ld_mat >> 1);
                    const int swiz_chunk = v_chunk ^ (v_row & 7);
                    const uint32_t v_addr = smem_u32(s_v + v_row * D + swiz_chunk * 8);
                    uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                    ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, v_addr);
                    mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 0], p_reg, vb0_0, vb1_0);
                    mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 1], p_reg, vb0_1, vb1_1);
                    if constexpr (IS_SWA && SPLIT_OUT) {
                        mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 0], p_lo_reg, vb0_0, vb1_0);
                        mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 1], p_lo_reg, vb0_1, vb1_1);
                    }
                }
            }

            // Done reading s_v: prefetch V[tile + 1] into s_v.
            if (has_next) {
                __syncthreads();
                issue_kv_async(v_cache_ptr, s_v, tile + 1);
            }
        }
    }

    // Publish per-row softmax state to all 4 warps.
    if (lane == 0) {
        #pragma unroll
        for (int slot_w = 0; slot_w < BM_ROWS_PER_WARP; ++slot_w) {
            const int rg = warp + slot_w * NUM_WARPS;
            if (rg < active_rows) {
                s_row_max[rg] = row_max[slot_w];
                s_row_norm[rg] = row_norm[slot_w];
            }
        }
    }
    __syncthreads();

    if constexpr (!SPLIT_OUT) {
        if (has_r0) {
            const int qi0 = r0 / GQA;
            const int head0 = kv_head * GQA + (r0 % GQA);
            const int32_t row0 = q_start + qi0;
            const float l0 = s_row_norm[r0];
            const float inv_l0 = (l0 > 0.0f) ? (1.0f / fmaxf(l0, NORM_FLOOR)) : 0.0f;
            const int64_t out_row0 = (static_cast<int64_t>(row0) * HEADS + head0) * D;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int d = warp * D_PER_WARP + nt * 8 + 2 * tid_g;
                const __nv_bfloat162 g0 =
                    *reinterpret_cast<const __nv_bfloat162*>(gate_attn_ptr + out_row0 + d);
                const __nv_bfloat162 res0 =
                    gate_pair_bf162(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0, g0);
                *reinterpret_cast<__nv_bfloat162*>(out_ptr + out_row0 + d) = res0;
            }
        }
        if (has_r1) {
            const int qi1 = r1 / GQA;
            const int head1 = kv_head * GQA + (r1 % GQA);
            const int32_t row1 = q_start + qi1;
            const float l1 = s_row_norm[r1];
            const float inv_l1 = (l1 > 0.0f) ? (1.0f / fmaxf(l1, NORM_FLOOR)) : 0.0f;
            const int64_t out_row1 = (static_cast<int64_t>(row1) * HEADS + head1) * D;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int d = warp * D_PER_WARP + nt * 8 + 2 * tid_g;
                const __nv_bfloat162 g1 =
                    *reinterpret_cast<const __nv_bfloat162*>(gate_attn_ptr + out_row1 + d);
                const __nv_bfloat162 res1 =
                    gate_pair_bf162(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1, g1);
                *reinterpret_cast<__nv_bfloat162*>(out_ptr + out_row1 + d) = res1;
            }
        }
    } else {
        if (has_r0) {
            const int qi0 = r0 / GQA;
            const int head0 = kv_head * GQA + (r0 % GQA);
            const int32_t row0 = q_start + qi0;
            const int64_t p_row0 =
                ((static_cast<int64_t>(row0) * eff_splits + split) * HEADS + head0) * D;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int d = warp * D_PER_WARP + nt * 8 + 2 * tid_g;
                *reinterpret_cast<float2*>(partial_o_ptr + p_row0 + d) =
                    make_float2(o_acc[nt][0], o_acc[nt][1]);
            }
        }
        if (has_r1) {
            const int qi1 = r1 / GQA;
            const int head1 = kv_head * GQA + (r1 % GQA);
            const int32_t row1 = q_start + qi1;
            const int64_t p_row1 =
                ((static_cast<int64_t>(row1) * eff_splits + split) * HEADS + head1) * D;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int d = warp * D_PER_WARP + nt * 8 + 2 * tid_g;
                *reinterpret_cast<float2*>(partial_o_ptr + p_row1 + d) =
                    make_float2(o_acc[nt][2], o_acc[nt][3]);
            }
        }
        if (warp == 0 && lane < active_rows) {
            const int qi = lane / GQA;
            const int head = kv_head * GQA + (lane % GQA);
            const int32_t row = q_start + qi;
            const int64_t p_idx =
                (static_cast<int64_t>(row) * eff_splits + split) * HEADS + head;
            const float norm = s_row_norm[lane];
            const float m_log2 = s_row_max[lane];
            float m_nat = (norm > 0.0f && isfinite(m_log2)) ? (m_log2 * LN2) : -INFINITY;
            if constexpr (IS_SWA) {
                if (split == 0 && tile_start == tile_end) {
                    m_nat = __bfloat162float(sink_logits_ptr[static_cast<int64_t>(row) * HEADS + head]);
                }
            }
            partial_m_ptr[p_idx] = m_nat;
            partial_l_ptr[p_idx] = norm;
        }
    }
}

__device__ __forceinline__ float quad_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float quad_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

// Warp-specialized-M BM_Q = 20 prefill: warp `w` owns queries `w * 5 .. w * 5 + 4` as one full
// m16n8k16 M-tile (15 GQA head rows + zero row 15) over all D = 128 dims, so scores, the online
// softmax and the P fragment stay in registers (no s_scores / s_p, no cross-warp reduction).
// All 4 warps stream the same s_k / s_v tiles and always take part in every cp.async and barrier.
__device__ __forceinline__ int32_t bm20_weighted_tile_boundary(
    int32_t split, int32_t eff_splits, int32_t num_tiles, int32_t rel_first_tile
) {
    constexpr int W_OUT = 4;
    constexpr int W_REL = 9;
    const int64_t w_cut = static_cast<int64_t>(rel_first_tile) * W_OUT;
    const int64_t w_total = w_cut + static_cast<int64_t>(num_tiles - rel_first_tile) * W_REL;
    // Divide the large weight first when the full product could exceed INT64_MAX.
    const int64_t target_w = w_total <= INT64_MAX / INT32_MAX
        ? split * w_total / eff_splits
        : split * (w_total / eff_splits) + split * (w_total % eff_splits) / eff_splits;
    return target_w <= w_cut ? static_cast<int32_t>(target_w / W_OUT)
                            : rel_first_tile + static_cast<int32_t>((target_w - w_cut) / W_REL);
}

template <bool IS_SWA, bool SPLIT_OUT = !IS_SWA, bool WEIGHTED_LPT = false, bool SWA_TC = false>
__device__ __forceinline__ void inkling_rel_attn_bm20_impl(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ gate_attn_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ group_starts_ptr,
    const int32_t* __restrict__ group_lens_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_m_ptr,
    float* __restrict__ partial_l_ptr,
    int32_t kv_cache_slot_stride,
    int32_t sliding_window_size,
    int32_t rel_extent,
    int32_t num_splits,
    float scale
) {
    static_assert(!WEIGHTED_LPT || (!IS_SWA && SPLIT_OUT));
    static_assert(!SWA_TC || IS_SWA);
    constexpr bool USE_TC_REL = !IS_SWA || SWA_TC;
    const int grp = WEIGHTED_LPT ? static_cast<int>(gridDim.x - 1u - blockIdx.x)
                                 : static_cast<int>(blockIdx.x);
    if constexpr (WEIGHTED_LPT) {
        if (grp < 0) return;
    }
    const int split = SPLIT_OUT ? static_cast<int>(blockIdx.y) : 0;
    const int kv_head = SPLIT_OUT ? static_cast<int>(blockIdx.z) : static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int tid_g = lane & 3;

    const int32_t q_start = group_starts_ptr[grp];
    const int32_t raw_q_len = group_lens_ptr[grp];
    const int32_t q_len = (raw_q_len <= 0) ? 0 : ((raw_q_len > BM20_Q) ? BM20_Q : raw_q_len);
    if (q_len == 0) {
        return;
    }
    const int warp_q0 = warp * BM20_Q_PER_WARP;
    const int warp_q_rem = q_len - warp_q0;
    const int warp_q_len =
        (warp_q_rem <= 0) ? 0 : ((warp_q_rem > BM20_Q_PER_WARP) ? BM20_Q_PER_WARP : warp_q_rem);
    const int warp_active_rows = warp_q_len * GQA;  // 0..15

    // Scalar SWA stages R for its dot products. The Tensor Core path reuses
    // its projection tile for the five MMA outputs.
    using RelScratch = std::conditional_t<
        USE_TC_REL,
        __nv_bfloat16[NUM_WARPS][16][BM20_REL_STRIDE],
        float[NUM_WARPS][D_REL][16]
    >;
    __shared__ alignas(16) __nv_bfloat16 s_k[BN * D];
    __shared__ alignas(16) __nv_bfloat16 s_v[BN * D];
    __shared__ alignas(16) __nv_bfloat16 s_q[NUM_WARPS][16][D];
    __shared__ alignas(16) RelScratch s_rel;
    __shared__ alignas(16) int32_t s_q_pos[BM20_Q];
    __shared__ alignas(16) int32_t s_q_k_start[BM20_Q];
    __shared__ alignas(16) uint32_t s_q_k_end[BM20_Q];

    const int32_t slot = slot_ids_ptr[q_start];
    const int32_t eff_win = (sliding_window_size > 0) ? sliding_window_size : SLIDING_WINDOW;
    const int32_t ring_cap = kv_cache_slot_stride;
    const bool pow2_ring = IS_SWA && ring_cap > 0 && ((ring_cap & (ring_cap - 1)) == 0);
    const int32_t eff_rel_extent = (rel_extent > 0) ? rel_extent : 0;

    if (tid < BM20_Q) {
        int32_t pos_i = -1;
        int32_t ks_i = 0;
        int64_t ke_i = 0;
        if (tid < q_len) {
            const int32_t row_i = q_start + tid;
            const int32_t slot_i = slot_ids_ptr[row_i];
            pos_i = positions_ptr[row_i];
            if (slot >= 0 && slot_i == slot && pos_i >= 0 && kv_cache_slot_stride > 0) {
                if constexpr (IS_SWA) {
                    ke_i = static_cast<int64_t>(pos_i) + 1;
                    ks_i = (ke_i > eff_win) ? (ke_i - eff_win) : 0;
                } else {
                    ke_i = static_cast<int64_t>(pos_i) + 1;
                    if (ke_i > kv_cache_slot_stride) {
                        ke_i = kv_cache_slot_stride;
                    }
                    ks_i = 0;
                }
            }
        }
        s_q_pos[tid] = pos_i;
        s_q_k_start[tid] = ks_i;
        s_q_k_end[tid] = ke_i;
    }
    __syncthreads();

    uint32_t group_k_start = IS_SWA ? INT32_MAX : 0;
    uint32_t group_k_end = 0;
    int32_t min_q_pos = INT32_MAX;
    for (int qi = 0; qi < q_len; ++qi) {
        const uint32_t ke = s_q_k_end[qi];
        if constexpr (IS_SWA) {
            const uint32_t ks = s_q_k_start[qi];
            if (ks < ke && ks < group_k_start) group_k_start = ks;
        }
        if (ke > group_k_end) group_k_end = ke;
        if constexpr (WEIGHTED_LPT) {
            if (ke != 0 && s_q_pos[qi] < min_q_pos) min_q_pos = s_q_pos[qi];
        }
    }
    const uint32_t num_keys = group_k_end > group_k_start ? group_k_end - group_k_start : 0;
    const int32_t num_tiles = (num_keys + BN - 1) / BN;
    const int32_t eff_splits = SPLIT_OUT && num_splits > 0 ? num_splits : 1;
    int32_t tile_start, tile_end;
    if constexpr (WEIGHTED_LPT) {
        int32_t rel_first_tile = num_tiles;
        if (eff_rel_extent > 0 && num_tiles > 0) {
            const int32_t first_key = min_q_pos - (eff_rel_extent - 1);
            rel_first_tile = min(num_tiles, max(0, first_key) / BN);
        }
        tile_start = bm20_weighted_tile_boundary(split, eff_splits, num_tiles, rel_first_tile);
        tile_end = bm20_weighted_tile_boundary(split + 1, eff_splits, num_tiles, rel_first_tile);
    } else {
        tile_start =
            !SPLIT_OUT ? 0 : static_cast<int32_t>((static_cast<int64_t>(split) * num_tiles) / eff_splits);
        tile_end =
            !SPLIT_OUT ? num_tiles
                   : static_cast<int32_t>((static_cast<int64_t>(split + 1) * num_tiles) / eff_splits);
    }

    // This lane's two MMA rows of the warp's M-tile: r0 = g_id (0..7), r1 = g_id + 8 (8..15).
    const int r0 = g_id;
    const int r1 = g_id + 8;
    const bool has_r0 = (r0 < warp_active_rows);
    const bool has_r1 = (r1 < warp_active_rows);
    const int qi0 = warp_q0 + r0 / GQA;
    const int qi1 = warp_q0 + r1 / GQA;
    const int head0 = kv_head * GQA + (r0 % GQA);
    const int head1 = kv_head * GQA + (r1 % GQA);
    const int32_t row0 = q_start + qi0;
    const int32_t row1 = q_start + qi1;

    // Output accumulator O[16, 128] for this warp's M-tile (64 float regs/thread):
    //   d[0], d[1] -> row r0, d[2], d[3] -> row r1, dims nt * 8 + 2 * tid_g + {0, 1}.
    float o_acc[16][4] = {};

    // Quad-local online softmax state: the 4 lanes sharing g_id hold identical copies.
    // Split 0 (and direct output) initializes (m = sink_logit * LOG2E, l = 1.0f, O = 0.0f).
    // Splits > 0 initialize (m = -INFINITY, l = 0.0f, O = 0.0f).
    float row_max0 = -INFINITY;
    float row_norm0 = 0.0f;
    float row_max1 = -INFINITY;
    float row_norm1 = 0.0f;
    if (!SPLIT_OUT || split == 0) {
        if (has_r0) {
            row_max0 = __bfloat162float(
                           sink_logits_ptr[static_cast<int64_t>(row0) * HEADS + head0]
                       ) * LOG2E;
            row_norm0 = 1.0f;
        }
        if (has_r1) {
            row_max1 = __bfloat162float(
                           sink_logits_ptr[static_cast<int64_t>(row1) * HEADS + head1]
                       ) * LOG2E;
            row_norm1 = 1.0f;
        }
    }

    auto issue_kv_async = [&](const __nv_bfloat16* cache_ptr, __nv_bfloat16* smem_buf, int32_t tile) {
        // A nonempty tile range implies a valid slot, stride, and k_pos >= group_k_start.
        const uint32_t tile_k0 = group_k_start + static_cast<uint32_t>(tile) * BN;
        const int64_t cache_slot_base =
            (static_cast<int64_t>(slot) * kv_cache_slot_stride * KV_HEADS + kv_head) * D;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int r = iter * 8 + warp * 2 + (lane >> 4);
            const int chunk = lane & 15;
            const uint32_t k_pos = tile_k0 + r;
            const bool valid = k_pos < group_k_end;
            uint32_t cache_pos = valid ? k_pos : 0;
            if constexpr (IS_SWA) {
                cache_pos = pow2_ring ? (cache_pos & (ring_cap - 1))
                                      : (cache_pos % static_cast<uint32_t>(ring_cap));
            }
            const int swiz_chunk = chunk ^ (r & 7);
            const __nv_bfloat16* src =
                cache_ptr + cache_slot_base + static_cast<int64_t>(cache_pos) * KV_HEADS * D + chunk * 8;
            const uint32_t dst = smem_u32(smem_buf + r * D + swiz_chunk * 8);
            cp_async_cg_16_zfill(dst, src, valid);
        }
        cp_async_commit();
    };

    if (tile_start < tile_end) {
        auto& s_q_w = s_q[warp];
        const int ld_mat = lane >> 3;
        const int ld_row_in_mat = lane & 7;
        const int q_ld_row = (ld_mat & 1) * 8 + ld_row_in_mat;
        const int64_t warp_pos0 = s_q_pos[warp_q0];
        bool warp_contig_pos = warp_q_len > 0;
        #pragma unroll
        for (int q = 1; q < BM20_Q_PER_WARP; ++q) {
            if (q < warp_q_len && s_q_pos[warp_q0 + q] != warp_pos0 + q) {
                warp_contig_pos = false;
            }
        }
        uint32_t r_frag[4] = {};
        if constexpr (USE_TC_REL) {
            if (warp_contig_pos && eff_rel_extent > 0) {
                // Borrow Q's staging rows until the warp has loaded its complete m16k16 R fragment.
                #pragma unroll
                for (int pair = 0; pair < 8; ++pair) {
                    const int r = pair * 2 + (lane >> 4);
                    const int d = lane & 15;
                    __nv_bfloat16 value{};
                    if (r < warp_active_rows) {
                        const int64_t row = static_cast<int64_t>(q_start) + warp_q0 + r / GQA;
                        const int head = kv_head * GQA + r % GQA;
                        value = __ldg(r_ptr + (row * HEADS + head) * D_REL + d);
                    }
                    s_q_w[r][d ^ ((r & 7) * 8)] = value;
                }
                __syncwarp();
                ldmatrix_x4(r_frag[0], r_frag[1], r_frag[2], r_frag[3],
                            smem_u32(s_q_w[q_ld_row] + ((ld_mat >> 1) ^ ld_row_in_mat) * 8));
                __syncwarp();
            }
        } else {
            // Stage R[warp_active_rows, 16] as s_r[warp][d][row]: quad lanes read distinct banks.
            #pragma unroll
            for (int iter = 0; iter < 8; ++iter) {
                const int idx = iter * 32 + lane;
                const int d = idx >> 4;
                const int r = idx & 15;
                float value = 0.0f;
                if (r < warp_active_rows) {
                    const int64_t row = static_cast<int64_t>(q_start) + warp_q0 + r / GQA;
                    const int head = kv_head * GQA + (r % GQA);
                    value = __bfloat162float(__ldg(r_ptr + (row * HEADS + head) * D_REL + d));
                }
                s_rel[warp][d][r] = value;
            }
        }

        // Stage this warp's Q[16, 128] M-tile into s_q (rows >= warp_active_rows are zeros),
        // XOR-swizzled like s_k so each kt slice loads as one ldmatrix.x4 (4 regs, not 32).
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            uint2 raw = {};
            if (r < warp_active_rows) {
                const int64_t q_row_base =
                    (static_cast<int64_t>(q_start + warp_q0 + r / GQA) * HEADS +
                     (kv_head * GQA + (r % GQA))) *
                    D;
                raw = *reinterpret_cast<const uint2*>(q_ptr + q_row_base + lane * 4);
            }
            const int swiz_chunk = (lane >> 1) ^ (r & 7);
            *reinterpret_cast<uint2*>(s_q_w[r] + swiz_chunk * 8 + (lane & 1) * 4) = raw;
        }

        // Prologue: prefetch K[tile_start] and V[tile_start].
        issue_kv_async(k_cache_ptr, s_k, tile_start);
        issue_kv_async(v_cache_ptr, s_v, tile_start);

        for (int32_t tile = tile_start; tile < tile_end; ++tile) {
            const bool has_next = (tile + 1) < tile_end;

            // Unsigned key positions cover the padded tail of a tile ending at INT32_MAX.
            const uint32_t tile_k0 = group_k_start + static_cast<uint32_t>(tile) * BN;
            const int64_t d_base = warp_pos0 - (static_cast<int64_t>(tile_k0) + BN - 1);
            const bool warp_has_rel = USE_TC_REL && warp_contig_pos && eff_rel_extent > 0 &&
                                      d_base < eff_rel_extent &&
                                      d_base + BM20_REL_DISTANCES - 1 >= 0;
            auto& s_rel_w = s_rel[warp];
            if constexpr (USE_TC_REL) {
                if (warp_has_rel) {
                    // For query i and key column j, dist = d_base + i + BN - 1 - j.
                    const int64_t dist0 = d_base + lane;
                    const int64_t dist1 = dist0 + 32;
                    #pragma unroll 1
                    for (int d = 0; d < D_REL; ++d) {
                        const int64_t proj_row = static_cast<int64_t>(d) * eff_rel_extent;
                        s_rel_w[d][lane] = dist0 >= 0 && dist0 < eff_rel_extent
                            ? __ldg(rel_proj_ptr + proj_row + dist0) : __nv_bfloat16{};
                        if (lane + 32 < BM20_REL_STRIDE) {
                            s_rel_w[d][lane + 32] = dist1 >= 0 && dist1 < eff_rel_extent
                                ? __ldg(rel_proj_ptr + proj_row + dist1) : __nv_bfloat16{};
                        }
                    }
                    __syncwarp();

                    #pragma unroll 1
                    for (int u0 = 0; u0 < BM20_REL_STRIDE; u0 += 8) {
                        const int u = u0 + g_id;
                        const int d = 2 * tid_g;
                        const auto b0 = __halves2bfloat162(s_rel_w[d][u], s_rel_w[d + 1][u]);
                        const auto b1 = __halves2bfloat162(s_rel_w[d + 8][u], s_rel_w[d + 9][u]);
                        float bias[4] = {};
                        mma_m16n8k16_bf16(bias, r_frag, *reinterpret_cast<const uint32_t*>(&b0),
                                            *reinterpret_cast<const uint32_t*>(&b1));
                        // Each MMA overwrites only the eight projection columns its lanes just read.
                        __syncwarp();
                        const int out_u = u0 + 2 * tid_g;
                        *reinterpret_cast<__nv_bfloat162*>(s_rel_w[r0] + out_u) =
                            __floats2bfloat162_rn(bias[0], bias[1]);
                        *reinterpret_cast<__nv_bfloat162*>(s_rel_w[r1] + out_u) =
                            __floats2bfloat162_rn(bias[2], bias[3]);
                    }
                    __syncwarp();
                }
            }

            // Wait for K[tile]; V[tile] stays in flight.
            cp_async_wait<1>();
            __syncthreads();

            // 1. Full Q_w @ K[tile]^T over all D = 128 dims: [16, 128] x [32, 128]^T -> [16, 32].
            float s_acc[4][4] = {};
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int q_chunk = kt * 2 + (ld_mat >> 1);
                uint32_t q_frag[4];
                ldmatrix_x4(
                    q_frag[0], q_frag[1], q_frag[2], q_frag[3],
                    smem_u32(s_q_w[q_ld_row] + (q_chunk ^ (q_ld_row & 7)) * 8)
                );
                const int k_chunk = kt * 2 + (ld_mat & 1);
                #pragma unroll
                for (int nt_pair = 0; nt_pair < 2; ++nt_pair) {
                    const int k_row = nt_pair * 16 + ((ld_mat >> 1) * 8) + ld_row_in_mat;
                    const int swiz_chunk = k_chunk ^ (k_row & 7);
                    const uint32_t k_addr = smem_u32(s_k + k_row * D + swiz_chunk * 8);
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, k_addr);
                    mma_m16n8k16_bf16(s_acc[nt_pair * 2 + 0], q_frag, b0_0, b1_0);
                    mma_m16n8k16_bf16(s_acc[nt_pair * 2 + 1], q_frag, b0_1, b1_1);
                }
            }
            // No score reduction is needed, but every warp must be done reading s_k[tile].
            __syncthreads();

            // Done reading s_k: immediately stream K[tile + 1] while computing softmax.
            if (has_next) {
                issue_kv_async(k_cache_ptr, s_k, tile + 1);
            }

            // 2. Per-query causal/window mask + inline banded-relative bias + quad-local online
            //    softmax: this lane holds columns nt * 8 + 2 * tid_g + {0, 1}
            //    of rows r0 (sub0 = 0) and r1 (sub0 = 2); its quad holds all BN = 32 columns.
            //    Runs unconditionally for both rows so every lane executes every shuffle
            //    (inactive rows have no valid column: m stays -INFINITY, alpha = 0, P = 0).
            const bool tile_needs_rel = USE_TC_REL ? (warp_has_rel || !warp_contig_pos) : (eff_rel_extent > 0);
            uint32_t p_reg[2][4];
            uint32_t p_lo_reg[2][4];
            auto softmax_row = [&](int sub0, bool has, int r, int qi, int head,
                                   float& row_max, float& row_norm) {
                const int32_t q_pos = has ? s_q_pos[qi] : -1;
                const uint32_t q_ks = has ? s_q_k_start[qi] : 0;
                const uint32_t q_ke = has ? s_q_k_end[qi] : 0;
                const int64_t r_base = ((static_cast<int64_t>(q_start) + qi) * HEADS + head) * D_REL;
                const int64_t row_dist_min = static_cast<int64_t>(q_pos) - (static_cast<int64_t>(tile_k0) + BN - 1);
                const int64_t row_dist_max = static_cast<int64_t>(q_pos) - static_cast<int64_t>(tile_k0);
                const bool row_has_rel = tile_needs_rel &&
                                         (USE_TC_REL || (row_dist_min < eff_rel_extent && row_dist_max >= 0));

                float tile_max = -INFINITY;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int col = nt * 8 + 2 * tid_g + sub;
                        const uint32_t k_pos = tile_k0 + col;
                        const bool valid_col = (k_pos >= q_ks) && (k_pos < q_ke);
                        float rel_bias = 0.0f;
                        if (valid_col && row_has_rel) {
                            // A valid key is between zero and q_pos, inclusive.
                            const int32_t dist = q_pos - static_cast<int32_t>(k_pos);
                            if (dist < eff_rel_extent) {
                                if constexpr (!USE_TC_REL) {
                                    float rel_acc = 0.0f;
                                    #pragma unroll
                                    for (int d = 0; d < D_REL; ++d) {
                                        const auto rp = __ldg(
                                            rel_proj_ptr + static_cast<int64_t>(d) * eff_rel_extent + dist
                                        );
                                        rel_acc += s_rel_w[d][r] * __bfloat162float(rp);
                                    }
                                    rel_bias = __bfloat162float(__float2bfloat16_rn(rel_acc));
                                } else if (warp_contig_pos) {
                                    const int u = qi - warp_q0 + BN - 1 - col;
                                    rel_bias = __bfloat162float(s_rel_w[r][u]);
                                } else {
                                    float rel_acc = 0.0f;
                                    #pragma unroll 1
                                    for (int d = 0; d < D_REL; ++d) {
                                        const auto rv = __ldg(r_ptr + r_base + d);
                                        const int64_t proj_row = static_cast<int64_t>(d) * eff_rel_extent;
                                        const auto rp = __ldg(rel_proj_ptr + proj_row + dist);
                                        rel_acc += __bfloat162float(rv) * __bfloat162float(rp);
                                    }
                                    rel_bias = __bfloat162float(__float2bfloat16_rn(rel_acc));
                                }
                            }
                        }
                        const float score_log2 =
                            valid_col ? ((s_acc[nt][sub0 + sub] * scale + rel_bias) * LOG2E)
                                      : -INFINITY;
                        s_acc[nt][sub0 + sub] = score_log2;
                        tile_max = fmaxf(tile_max, score_log2);
                    }
                }
                tile_max = quad_reduce_max(tile_max);
                const float next_max = fmaxf(row_max, tile_max);
                const bool finite_max = isfinite(next_max);
                const float alpha =
                    (row_norm > 0.0f && finite_max) ? exp2f(row_max - next_max) : 0.0f;
                float tile_sum = 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    // Guard an empty split before subtracting its -infinity maximum.
                    const float p0 = finite_max ? exp2f(s_acc[nt][sub0] - next_max) : 0.0f;
                    const float p1 = finite_max ? exp2f(s_acc[nt][sub0 + 1] - next_max) : 0.0f;
                    // Pack each row before softmax on the other row to shorten FP32 lifetimes.
                    const auto pair = __floats2bfloat162_rn(p0, p1);
                    p_reg[nt >> 1][(nt & 1) * 2 + sub0 / 2] = *reinterpret_cast<const uint32_t*>(&pair);
                    if constexpr (IS_SWA && SPLIT_OUT) {
                        const auto residual = __floats2bfloat162_rn(
                            p0 - __bfloat162float(__low2bfloat16(pair)),
                            p1 - __bfloat162float(__high2bfloat16(pair))
                        );
                        p_lo_reg[nt >> 1][(nt & 1) * 2 + sub0 / 2] =
                            *reinterpret_cast<const uint32_t*>(&residual);
                    }
                    tile_sum += p0;
                    tile_sum += p1;
                }
                tile_sum = quad_reduce_sum(tile_sum);
                row_norm = row_norm * alpha + tile_sum;
                row_max = next_max;
                return alpha;
            };
            const float alpha0 = softmax_row(0, has_r0, r0, qi0, head0, row_max0, row_norm0);
            const float alpha1 = softmax_row(2, has_r1, r1, qi1, head1, row_max1, row_norm1);

            // Rescale O accumulators before consuming the packed P fragments.
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o_acc[nt][0] *= alpha0;
                o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1;
                o_acc[nt][3] *= alpha1;
            }

            // Wait for V[tile]; K[tile + 1] (if has_next) remains in flight.
            if (has_next) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            // 3. O_w += P_w[tile] @ V[tile]: [16, 32] x [32, 128] -> [16, 128].
            #pragma unroll
            for (int kt_p = 0; kt_p < 2; ++kt_p) {
                const int v_row = kt_p * 16 + (ld_mat & 1) * 8 + ld_row_in_mat;
                #pragma unroll
                for (int nt_pair = 0; nt_pair < 8; ++nt_pair) {
                    const int v_chunk = nt_pair * 2 + (ld_mat >> 1);
                    const int swiz_chunk = v_chunk ^ (v_row & 7);
                    const uint32_t v_addr = smem_u32(s_v + v_row * D + swiz_chunk * 8);
                    uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                    ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, v_addr);
                    mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 0], p_reg[kt_p], vb0_0, vb1_0);
                    mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 1], p_reg[kt_p], vb0_1, vb1_1);
                    if constexpr (IS_SWA && SPLIT_OUT) {
                        mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 0], p_lo_reg[kt_p], vb0_0, vb1_0);
                        mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 1], p_lo_reg[kt_p], vb0_1, vb1_1);
                    }
                }
            }

            // Done reading s_v: prefetch V[tile + 1] into s_v.
            if (has_next) {
                __syncthreads();
                issue_kv_async(v_cache_ptr, s_v, tile + 1);
            }
        }
    }

    auto write_row = [&](int sub, int32_t row, int head, float row_max, float row_norm) {
        if constexpr (!SPLIT_OUT) {
            const float inv_l = row_norm > 0.0f ? 1.0f / fmaxf(row_norm, NORM_FLOOR) : 0.0f;
            const int64_t base = (static_cast<int64_t>(row) * HEADS + head) * D;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int d = nt * 8 + tid_g * 2;
                const auto gate = *reinterpret_cast<const __nv_bfloat162*>(gate_attn_ptr + base + d);
                *reinterpret_cast<__nv_bfloat162*>(out_ptr + base + d) =
                    gate_pair_bf162(o_acc[nt][sub] * inv_l, o_acc[nt][sub + 1] * inv_l, gate);
            }
        } else {
            const int64_t idx = (static_cast<int64_t>(row) * eff_splits + split) * HEADS + head;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int d = nt * 8 + tid_g * 2;
                *reinterpret_cast<float2*>(partial_o_ptr + idx * D + d) =
                    make_float2(o_acc[nt][sub], o_acc[nt][sub + 1]);
            }
            if (tid_g == 0) {
                float m_nat = (row_norm > 0.0f && isfinite(row_max)) ? row_max * LN2 : -INFINITY;
                if constexpr (IS_SWA) {
                    if (split == 0 && row_norm == 1.0f) {
                        const float sink = __bfloat162float(
                            sink_logits_ptr[static_cast<int64_t>(row) * HEADS + head]
                        );
                        if (tile_start == tile_end || row_max == sink * LOG2E) {
                            m_nat = sink;
                        }
                    }
                } else if constexpr (WEIGHTED_LPT) {
                    if (split == 0 && tile_start == tile_end) {
                        m_nat = __bfloat162float(
                            sink_logits_ptr[static_cast<int64_t>(row) * HEADS + head]
                        );
                    }
                }
                partial_m_ptr[idx] = m_nat;
                partial_l_ptr[idx] = row_norm;
            }
        }
    };
    if (has_r0) write_row(0, row0, head0, row_max0, row_norm0);
    if (has_r1) write_row(2, row1, head1, row_max1, row_norm1);
}

// Keep the legacy template intact for cubin text identity.
template <bool IS_SWA>
__device__ __forceinline__ void inkling_rel_attn_bm20_fast_impl(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ group_starts_ptr,
    const int32_t* __restrict__ group_lens_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_m_ptr,
    float* __restrict__ partial_l_ptr,
    int32_t kv_cache_slot_stride,
    int32_t sliding_window_size,
    int32_t rel_extent,
    int32_t num_splits,
    float scale
) {
    // Reverse global Q groups for longest-processing-time scheduling.
    const int grp = IS_SWA ? static_cast<int>(blockIdx.x)
                           : static_cast<int>(gridDim.x - 1u - blockIdx.x);
    if (grp < 0) return;
    const int split = static_cast<int>(blockIdx.y);
    const int kv_head = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int tid_g = lane & 3;

    const int32_t q_start = group_starts_ptr[grp];
    const int32_t raw_q_len = group_lens_ptr[grp];
    const int32_t q_len = (raw_q_len <= 0) ? 0 : ((raw_q_len > BM20_Q) ? BM20_Q : raw_q_len);
    if (q_len == 0) {
        return;
    }
    const int warp_q0 = warp * BM20_Q_PER_WARP;
    const int warp_q_rem = q_len - warp_q0;
    const int warp_q_len =
        (warp_q_rem <= 0) ? 0 : ((warp_q_rem > BM20_Q_PER_WARP) ? BM20_Q_PER_WARP : warp_q_rem);
    const int warp_active_rows = warp_q_len * GQA;  // 0..15

    using RelTile = __nv_bfloat16[16][BM20_REL_STRIDE];
    struct alignas(16) Tiles {
        __nv_bfloat16 k[IS_SWA ? 1 : 2][BN * D];
        __nv_bfloat16 v[IS_SWA ? 1 : 2][BN * D];
        __nv_bfloat16 q[NUM_WARPS][16][D];
        RelTile rel_proj[NUM_WARPS];
        int32_t q_pos[BM20_Q];
        int32_t q_k_start[BM20_Q];
        uint32_t q_k_end[BM20_Q];
    };
    static_assert(IS_SWA || sizeof(Tiles) == 54'512);  // BM20_FAST_DYNAMIC_SMEM_BYTES
    __shared__ alignas(16) Tiles static_tiles;
    __shared__ alignas(16) RelTile swa_rel_out[NUM_WARPS];
    extern __shared__ __align__(16) unsigned char bm20_dynamic_smem[];
    auto& tiles = IS_SWA ? static_tiles : *reinterpret_cast<Tiles*>(bm20_dynamic_smem);
    auto& q_positions = tiles.q_pos;
    auto& q_k_starts = tiles.q_k_start;
    auto& q_k_ends = tiles.q_k_end;

    const int32_t slot = slot_ids_ptr[q_start];
    const int32_t eff_win = (sliding_window_size > 0) ? sliding_window_size : SLIDING_WINDOW;
    const int32_t ring_cap = kv_cache_slot_stride;
    const bool pow2_ring = IS_SWA && ring_cap > 0 && ((ring_cap & (ring_cap - 1)) == 0);
    const int32_t eff_rel_extent = (rel_extent > 0) ? rel_extent : 0;

    if (tid < BM20_Q) {
        int32_t pos_i = -1;
        int32_t ks_i = 0;
        int64_t ke_i = 0;
        if (tid < q_len) {
            const int32_t row_i = q_start + tid;
            const int32_t slot_i = slot_ids_ptr[row_i];
            pos_i = positions_ptr[row_i];
            if (slot >= 0 && slot_i == slot && pos_i >= 0 && kv_cache_slot_stride > 0) {
                if constexpr (IS_SWA) {
                    ke_i = static_cast<int64_t>(pos_i) + 1;
                    ks_i = (ke_i > eff_win) ? (ke_i - eff_win) : 0;
                } else {
                    ke_i = static_cast<int64_t>(pos_i) + 1;
                    if (ke_i > kv_cache_slot_stride) {
                        ke_i = kv_cache_slot_stride;
                    }
                    ks_i = 0;
                }
            }
        }
        q_positions[tid] = pos_i;
        q_k_starts[tid] = ks_i;
        q_k_ends[tid] = ke_i;
    }
    __syncthreads();

    uint32_t group_k_start = IS_SWA ? INT32_MAX : 0;
    uint32_t group_k_end = 0;
    int32_t min_q_pos = INT32_MAX;
    for (int qi = 0; qi < q_len; ++qi) {
        const uint32_t ke = q_k_ends[qi];
        if constexpr (IS_SWA) {
            const uint32_t ks = q_k_starts[qi];
            if (ks < ke && ks < group_k_start) group_k_start = ks;
        }
        if (ke > group_k_end) group_k_end = ke;
        if constexpr (!IS_SWA) {
            if (ke != 0 && q_positions[qi] < min_q_pos) min_q_pos = q_positions[qi];
        }
    }
    const uint32_t num_keys = group_k_end > group_k_start ? group_k_end - group_k_start : 0;
    const int32_t num_tiles = (num_keys + BN - 1) / BN;
    const int32_t eff_splits = max(num_splits, 1);
    int32_t tile_start, tile_end;
    if constexpr (!IS_SWA) {
        int32_t rel_first_tile = num_tiles;
        if (eff_rel_extent > 0 && num_tiles > 0) {
            const int32_t first_key = min_q_pos - (eff_rel_extent - 1);
            rel_first_tile = min(num_tiles, max(0, first_key) / BN);
        }
        tile_start = bm20_weighted_tile_boundary(split, eff_splits, num_tiles, rel_first_tile);
        tile_end = bm20_weighted_tile_boundary(split + 1, eff_splits, num_tiles, rel_first_tile);
    } else {
        tile_start = static_cast<int32_t>((static_cast<int64_t>(split) * num_tiles) / eff_splits);
        tile_end = static_cast<int32_t>((static_cast<int64_t>(split + 1) * num_tiles) / eff_splits);
    }

    // This lane's two MMA rows of the warp's M-tile: r0 = g_id (0..7), r1 = g_id + 8 (8..15).
    const int r0 = g_id;
    const int r1 = g_id + 8;
    const bool has_r0 = (r0 < warp_active_rows);
    const bool has_r1 = (r1 < warp_active_rows);
    const int qi0 = warp_q0 + r0 / GQA;
    const int qi1 = warp_q0 + r1 / GQA;
    const int head0 = kv_head * GQA + (r0 % GQA);
    const int head1 = kv_head * GQA + (r1 % GQA);
    const int32_t row0 = q_start + qi0;
    const int32_t row1 = q_start + qi1;

    // Output accumulator O[16, 128] for this warp's M-tile (64 float regs/thread):
    //   d[0], d[1] -> row r0, d[2], d[3] -> row r1, dims nt * 8 + 2 * tid_g + {0, 1}.
    float o_acc[16][4] = {};

    // Quad-local online softmax state: the 4 lanes sharing g_id hold identical copies.
    // Split 0 initializes (m = sink_logit * LOG2E, l = 1.0f, O = 0.0f).
    // Splits > 0 initialize (m = -INFINITY, l = 0.0f, O = 0.0f).
    float row_max0 = -INFINITY;
    float row_norm0 = 0.0f;
    float row_max1 = -INFINITY;
    float row_norm1 = 0.0f;
    if (split == 0) {
        if (has_r0) {
            row_max0 = __bfloat162float(
                           sink_logits_ptr[static_cast<int64_t>(row0) * HEADS + head0]
                       ) * LOG2E;
            row_norm0 = 1.0f;
        }
        if (has_r1) {
            row_max1 = __bfloat162float(
                           sink_logits_ptr[static_cast<int64_t>(row1) * HEADS + head1]
                       ) * LOG2E;
            row_norm1 = 1.0f;
        }
    }

    auto issue_kv_async = [&](const __nv_bfloat16* cache_ptr, __nv_bfloat16* smem_buf, int32_t tile) {
        // A nonempty tile range implies a valid slot, stride, and k_pos >= group_k_start.
        const uint32_t tile_k0 = group_k_start + static_cast<uint32_t>(tile) * BN;
        const int64_t cache_slot_base =
            (static_cast<int64_t>(slot) * kv_cache_slot_stride * KV_HEADS + kv_head) * D;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int r = iter * 8 + warp * 2 + (lane >> 4);
            const int chunk = lane & 15;
            const uint32_t k_pos = tile_k0 + r;
            const bool valid = k_pos < group_k_end;
            uint32_t cache_pos = valid ? k_pos : 0;
            if constexpr (IS_SWA) {
                cache_pos = pow2_ring ? (cache_pos & (ring_cap - 1))
                                      : (cache_pos % static_cast<uint32_t>(ring_cap));
            }
            const int swiz_chunk = chunk ^ (r & 7);
            const __nv_bfloat16* src =
                cache_ptr + cache_slot_base + static_cast<int64_t>(cache_pos) * KV_HEADS * D + chunk * 8;
            const uint32_t dst = smem_u32(smem_buf + r * D + swiz_chunk * 8);
            cp_async_cg_16_zfill(dst, src, valid);
        }
        cp_async_commit();
    };

    if (tile_start < tile_end) {
        auto& s_q_w = tiles.q[warp];
        const int ld_mat = lane >> 3;
        const int ld_row_in_mat = lane & 7;
        const int q_ld_row = (ld_mat & 1) * 8 + ld_row_in_mat;
        const int64_t warp_pos0 = q_positions[warp_q0];
        bool warp_contig_pos = warp_q_len > 0;
        #pragma unroll
        for (int q = 0; q < BM20_Q_PER_WARP; ++q) {
            // Every active query must be consecutive and valid for this cache slot.
            if (q < warp_q_len && (q_positions[warp_q0 + q] != warp_pos0 + q ||
                                   q_k_ends[warp_q0 + q] == 0)) {
                warp_contig_pos = false;
            }
        }
        const uint32_t warp_first_end = q_k_ends[warp_q0];
        const uint32_t warp_last_start = IS_SWA && warp_q_len > 0
            ? q_k_starts[warp_q0 + warp_q_len - 1] : 0;
        uint32_t r_frag[4] = {};
        if (warp_contig_pos && eff_rel_extent > 0) {
            // Borrow Q's staging rows until the warp has loaded its complete m16k16 R fragment.
            #pragma unroll
            for (int pair = 0; pair < 8; ++pair) {
                const int r = pair * 2 + (lane >> 4);
                const int d = lane & 15;
                __nv_bfloat16 value{};
                if (r < warp_active_rows) {
                    const int64_t row = static_cast<int64_t>(q_start) + warp_q0 + r / GQA;
                    const int head = kv_head * GQA + r % GQA;
                    value = __ldg(r_ptr + (row * HEADS + head) * D_REL + d);
                }
                s_q_w[r][d ^ ((r & 7) * 8)] = value;
            }
            __syncwarp();
            ldmatrix_x4(r_frag[0], r_frag[1], r_frag[2], r_frag[3],
                        smem_u32(s_q_w[q_ld_row] + ((ld_mat >> 1) ^ ld_row_in_mat) * 8));
            __syncwarp();
        }

        // Stage this warp's Q[16, 128] M-tile into s_q (rows >= warp_active_rows are zeros),
        // XOR-swizzled like s_k so each kt slice loads as one ldmatrix.x4 (4 regs, not 32).
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            uint2 raw = {};
            if (r < warp_active_rows) {
                const int64_t q_row_base =
                    (static_cast<int64_t>(q_start + warp_q0 + r / GQA) * HEADS +
                     (kv_head * GQA + (r % GQA))) *
                    D;
                raw = *reinterpret_cast<const uint2*>(q_ptr + q_row_base + lane * 4);
            }
            const int swiz_chunk = (lane >> 1) ^ (r & 7);
            *reinterpret_cast<uint2*>(s_q_w[r] + swiz_chunk * 8 + (lane & 1) * 4) = raw;
        }

        // Prologue: prefetch K[tile_start] and V[tile_start].
        issue_kv_async(k_cache_ptr, tiles.k[0], tile_start);
        issue_kv_async(v_cache_ptr, tiles.v[0], tile_start);

        for (int32_t tile = tile_start; tile < tile_end; ++tile) {
            const bool has_next = (tile + 1) < tile_end;

            // Unsigned key positions cover the padded tail of a tile ending at INT32_MAX.
            const uint32_t tile_k0 = group_k_start + static_cast<uint32_t>(tile) * BN;
            const int64_t d_base = warp_pos0 - (static_cast<int64_t>(tile_k0) + BN - 1);
            const bool warp_has_rel = warp_contig_pos && eff_rel_extent > 0 &&
                                      d_base < eff_rel_extent &&
                                      d_base + BM20_REL_DISTANCES - 1 >= 0;
            auto& s_rel_w = tiles.rel_proj[warp];
            auto& rel_out = IS_SWA ? swa_rel_out[warp] : s_rel_w;
            if (warp_has_rel) {
                // For query i and key column j, dist = d_base + i + BN - 1 - j.
                const int64_t dist0 = d_base + lane;
                const int64_t dist1 = dist0 + 32;
                #pragma unroll 1
                for (int d = 0; d < D_REL; ++d) {
                    const int64_t proj_row = static_cast<int64_t>(d) * eff_rel_extent;
                    s_rel_w[d][lane] = dist0 >= 0 && dist0 < eff_rel_extent
                        ? __ldg(rel_proj_ptr + proj_row + dist0) : __nv_bfloat16{};
                    if (lane + 32 < BM20_REL_STRIDE) {
                        s_rel_w[d][lane + 32] = dist1 >= 0 && dist1 < eff_rel_extent
                            ? __ldg(rel_proj_ptr + proj_row + dist1) : __nv_bfloat16{};
                    }
                }
                __syncwarp();

                #pragma unroll 1
                for (int u0 = 0; u0 < BM20_REL_STRIDE; u0 += 8) {
                    const int u = u0 + g_id;
                    const int d = 2 * tid_g;
                    const auto b0 = __halves2bfloat162(s_rel_w[d][u], s_rel_w[d + 1][u]);
                    const auto b1 = __halves2bfloat162(s_rel_w[d + 8][u], s_rel_w[d + 9][u]);
                    float bias[4] = {};
                    mma_m16n8k16_bf16(bias, r_frag, *reinterpret_cast<const uint32_t*>(&b0),
                                        *reinterpret_cast<const uint32_t*>(&b1));
                    if constexpr (!IS_SWA) {
                        // The projection tile is reused once every lane has read these columns.
                        __syncwarp();
                    }
                    const int out_u = u0 + 2 * tid_g;
                    *reinterpret_cast<__nv_bfloat162*>(rel_out[r0] + out_u) =
                        __floats2bfloat162_rn(bias[0], bias[1]);
                    *reinterpret_cast<__nv_bfloat162*>(rel_out[r1] + out_u) =
                        __floats2bfloat162_rn(bias[2], bias[3]);
                }
                __syncwarp();
            }

            const int stage = IS_SWA ? 0 : (tile - tile_start) & 1;
            if constexpr (!IS_SWA) {
                cp_async_wait<0>();
                __syncthreads();  // Publish both inputs and release the previous stage.
                if (has_next) {
                    issue_kv_async(k_cache_ptr, tiles.k[stage ^ 1], tile + 1);
                    issue_kv_async(v_cache_ptr, tiles.v[stage ^ 1], tile + 1);
                }
            } else {
                // Wait for K[tile]; V[tile] stays in flight.
                cp_async_wait<1>();
                __syncthreads();
            }
            const auto* k_tile = tiles.k[stage];
            const auto* v_tile = tiles.v[stage];

            // 1. Full Q_w @ K[tile]^T over all D = 128 dims: [16, 128] x [32, 128]^T -> [16, 32].
            float s_acc[4][4] = {};
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int q_chunk = kt * 2 + (ld_mat >> 1);
                uint32_t q_frag[4];
                ldmatrix_x4(
                    q_frag[0], q_frag[1], q_frag[2], q_frag[3],
                    smem_u32(s_q_w[q_ld_row] + (q_chunk ^ (q_ld_row & 7)) * 8)
                );
                const int k_chunk = kt * 2 + (ld_mat & 1);
                #pragma unroll
                for (int nt_pair = 0; nt_pair < 2; ++nt_pair) {
                    const int k_row = nt_pair * 16 + ((ld_mat >> 1) * 8) + ld_row_in_mat;
                    const int swiz_chunk = k_chunk ^ (k_row & 7);
                    const uint32_t k_addr = smem_u32(k_tile + k_row * D + swiz_chunk * 8);
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, k_addr);
                    mma_m16n8k16_bf16(s_acc[nt_pair * 2 + 0], q_frag, b0_0, b1_0);
                    mma_m16n8k16_bf16(s_acc[nt_pair * 2 + 1], q_frag, b0_1, b1_1);
                }
            }
            if constexpr (IS_SWA) {
                // Every warp must finish reading s_k before K[tile + 1] overwrites it.
                __syncthreads();
                if (has_next) {
                    issue_kv_async(k_cache_ptr, tiles.k[0], tile + 1);
                }
            }

            // 2. Per-query causal/window mask + inline banded-relative bias + quad-local online
            //    softmax: this lane holds columns nt * 8 + 2 * tid_g + {0, 1}
            //    of rows r0 (sub0 = 0) and r1 (sub0 = 2); its quad holds all BN = 32 columns.
            //    Runs unconditionally for both rows so every lane executes every shuffle
            //    (inactive rows have no valid column: m stays -INFINITY, alpha = 0, P = 0).
            const bool tile_needs_rel = warp_has_rel || !warp_contig_pos;
            uint32_t p_reg[2][4];
            auto softmax_row = [&](auto unmasked, auto use_bias, int sub0, bool has, int r, int qi,
                                   int head, float& row_max, float& row_norm) {
                constexpr bool UNMASKED = decltype(unmasked)::value;
                constexpr bool USE_BIAS = decltype(use_bias)::value;
                const int32_t q_pos = has ? q_positions[qi] : -1;
                const uint32_t q_ks = has ? q_k_starts[qi] : 0;
                const uint32_t q_ke = has ? q_k_ends[qi] : 0;
                const int64_t r_base = ((static_cast<int64_t>(q_start) + qi) * HEADS + head) * D_REL;
                float tile_max = -INFINITY;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int col = nt * 8 + 2 * tid_g + sub;
                        const uint32_t k_pos = tile_k0 + col;
                        const bool valid_col = UNMASKED || ((k_pos >= q_ks) && (k_pos < q_ke));
                        float rel_bias = 0.0f;
                        if constexpr (UNMASKED) {
                            if constexpr (USE_BIAS) {
                                const int u = qi - warp_q0 + BN - 1 - col;
                                rel_bias = __bfloat162float(rel_out[r][u]);
                            }
                        } else if (valid_col && tile_needs_rel) {
                            // A valid key is between zero and q_pos, inclusive.
                            const int32_t dist = q_pos - static_cast<int32_t>(k_pos);
                            if (dist < eff_rel_extent) {
                                if (warp_contig_pos) {
                                    const int u = qi - warp_q0 + BN - 1 - col;
                                    rel_bias = __bfloat162float(rel_out[r][u]);
                                } else {
                                    float rel_acc = 0.0f;
                                    #pragma unroll 1
                                    for (int d = 0; d < D_REL; ++d) {
                                        const auto rv = __ldg(r_ptr + r_base + d);
                                        const int64_t proj_row = static_cast<int64_t>(d) * eff_rel_extent;
                                        const auto rp = __ldg(rel_proj_ptr + proj_row + dist);
                                        rel_acc += __bfloat162float(rv) * __bfloat162float(rp);
                                    }
                                    rel_bias = __bfloat162float(__float2bfloat16_rn(rel_acc));
                                }
                            }
                        }
                        const float score_log2 =
                            valid_col ? ((s_acc[nt][sub0 + sub] * scale + rel_bias) * LOG2E)
                                      : -INFINITY;
                        s_acc[nt][sub0 + sub] = score_log2;
                        tile_max = fmaxf(tile_max, score_log2);
                    }
                }
                tile_max = quad_reduce_max(tile_max);
                const float next_max = fmaxf(row_max, tile_max);
                const bool finite_max = UNMASKED || isfinite(next_max);
                const float alpha =
                    (UNMASKED || (row_norm > 0.0f && finite_max)) ? exp2f(row_max - next_max) : 0.0f;
                float tile_sum = 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    // Guard an empty split before subtracting its -infinity maximum.
                    const float p0 = finite_max ? exp2f(s_acc[nt][sub0] - next_max) : 0.0f;
                    const float p1 = finite_max ? exp2f(s_acc[nt][sub0 + 1] - next_max) : 0.0f;
                    // Pack each row before softmax on the other row to shorten FP32 lifetimes.
                    const auto pair = __floats2bfloat162_rn(p0, p1);
                    p_reg[nt >> 1][(nt & 1) * 2 + sub0 / 2] = *reinterpret_cast<const uint32_t*>(&pair);
                    tile_sum += p0;
                    tile_sum += p1;
                }
                tile_sum = quad_reduce_sum(tile_sum);
                row_norm = row_norm * alpha + tile_sum;
                row_max = next_max;
                return alpha;
            };
            float alpha0, alpha1;
            auto softmax_tile = [&](auto unmasked, auto use_bias) {
                alpha0 = softmax_row(unmasked, use_bias, 0, has_r0, r0, qi0, head0, row_max0, row_norm0);
                alpha1 = softmax_row(unmasked, use_bias, 2, has_r1, r1, qi1, head1, row_max1, row_norm1);
            };
            // Bounds for the first and last valid queries enclose the common tile.
            // Padding rows may compute here because neither their state nor output is used.
            const bool interior = warp_contig_pos && (!IS_SWA || tile_k0 >= warp_last_start) &&
                                  tile_k0 + BN <= warp_first_end;
            if (interior && !warp_has_rel) {
                softmax_tile(std::true_type{}, std::false_type{});
            } else if (IS_SWA && interior) {
                softmax_tile(std::true_type{}, std::true_type{});
            } else {
                softmax_tile(std::false_type{}, std::false_type{});
            }

            // Rescale O accumulators before consuming the packed P fragments.
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o_acc[nt][0] *= alpha0;
                o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1;
                o_acc[nt][3] *= alpha1;
            }

            if constexpr (IS_SWA) {
                // Wait for V[tile]; K[tile + 1] (if has_next) remains in flight.
                if (has_next) {
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();
            }

            // 3. O_w += P_w[tile] @ V[tile]: [16, 32] x [32, 128] -> [16, 128].
            #pragma unroll
            for (int kt_p = 0; kt_p < 2; ++kt_p) {
                const int v_row = kt_p * 16 + (ld_mat & 1) * 8 + ld_row_in_mat;
                #pragma unroll
                for (int nt_pair = 0; nt_pair < 8; ++nt_pair) {
                    const int v_chunk = nt_pair * 2 + (ld_mat >> 1);
                    const int swiz_chunk = v_chunk ^ (v_row & 7);
                    const uint32_t v_addr = smem_u32(v_tile + v_row * D + swiz_chunk * 8);
                    uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                    ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, v_addr);
                    mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 0], p_reg[kt_p], vb0_0, vb1_0);
                    mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 1], p_reg[kt_p], vb0_1, vb1_1);
                }
            }

            // Done reading s_v: prefetch V[tile + 1] into s_v.
            if (IS_SWA && has_next) {
                __syncthreads();
                issue_kv_async(v_cache_ptr, tiles.v[0], tile + 1);
            }
        }
    }

    auto write_row = [&](int sub, int32_t row, int head, float row_max, float row_norm) {
        const int64_t idx = (static_cast<int64_t>(row) * eff_splits + split) * HEADS + head;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d = nt * 8 + tid_g * 2;
            *reinterpret_cast<float2*>(partial_o_ptr + idx * D + d) =
                make_float2(o_acc[nt][sub], o_acc[nt][sub + 1]);
        }
        if (tid_g == 0) {
            float m_nat = (row_norm > 0.0f && isfinite(row_max)) ? row_max * LN2 : -INFINITY;
            if (split == 0 && row_norm == 1.0f) {
                const float sink = __bfloat162float(
                    sink_logits_ptr[static_cast<int64_t>(row) * HEADS + head]
                );
                if (tile_start == tile_end || row_max == sink * LOG2E) {
                    m_nat = sink;
                }
            }
            partial_m_ptr[idx] = m_nat;
            partial_l_ptr[idx] = row_norm;
        }
    };
    if (has_r0) write_row(0, row0, head0, row_max0, row_norm0);
    if (has_r1) write_row(2, row1, head1, row_max1, row_norm1);
}

}  // namespace

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 4) void inkling_swa_attn_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ gate_attn_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int32_t kv_cache_slot_stride,
    int32_t sliding_window_size,
    int32_t rel_extent,
    float scale
) {
    inkling_rel_attn_impl<true>(
        q_ptr,
        r_ptr,
        rel_proj_ptr,
        sink_logits_ptr,
        gate_attn_ptr,
        k_cache_ptr,
        v_cache_ptr,
        slot_ids_ptr,
        positions_ptr,
        out_ptr,
        nullptr,
        nullptr,
        nullptr,
        kv_cache_slot_stride,
        sliding_window_size,
        rel_extent,
        1,
        scale
    );
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 4) void inkling_global_attn_split_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_m_ptr,
    float* __restrict__ partial_l_ptr,
    int32_t kv_cache_slot_stride,
    int32_t rel_extent,
    int32_t num_splits,
    float scale
) {
    inkling_rel_attn_impl<false>(
        q_ptr,
        r_ptr,
        rel_proj_ptr,
        sink_logits_ptr,
        nullptr,
        k_cache_ptr,
        v_cache_ptr,
        slot_ids_ptr,
        positions_ptr,
        nullptr,
        partial_o_ptr,
        partial_m_ptr,
        partial_l_ptr,
        kv_cache_slot_stride,
        0,
        rel_extent,
        num_splits,
        scale
    );
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 4) void inkling_swa_attn_split_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_m_ptr,
    float* __restrict__ partial_l_ptr,
    int32_t kv_cache_slot_stride,
    int32_t sliding_window_size,
    int32_t rel_extent,
    int32_t num_splits,
    float scale
) {
    inkling_rel_attn_impl<true, true>(
        q_ptr,
        r_ptr,
        rel_proj_ptr,
        sink_logits_ptr,
        nullptr,
        k_cache_ptr,
        v_cache_ptr,
        slot_ids_ptr,
        positions_ptr,
        nullptr,
        partial_o_ptr,
        partial_m_ptr,
        partial_l_ptr,
        kv_cache_slot_stride,
        sliding_window_size,
        rel_extent,
        num_splits,
        scale
    );
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 8) void inkling_global_attn_merge_cuda(
    const float* __restrict__ partial_o_ptr,
    const float* __restrict__ partial_m_ptr,
    const float* __restrict__ partial_l_ptr,
    const __nv_bfloat16* __restrict__ gate_attn_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int32_t num_splits
) {
    // Grid: (M, 6, 1), block: 128 (4 warps). Each warp merges 1 head (6 * 4 = 24 = HEADS).
    // 32 lanes handle D = 128 as 4 contiguous floats (float4) per lane.
    const int row = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int head = static_cast<int>(blockIdx.y) * NUM_WARPS + warp;
    if (head >= HEADS) {
        return;
    }

    const int splits = (num_splits > 0) ? num_splits : 1;

    // Pass 1: exact global max m_global across non-empty splits.
    float m_global = -INFINITY;
    for (int s = 0; s < splits; ++s) {
        const int64_t idx = (static_cast<int64_t>(row) * splits + s) * HEADS + head;
        const float l_s = partial_l_ptr[idx];
        if (l_s > 0.0f) {
            const float m_s = partial_m_ptr[idx];
            if (m_s > m_global) {
                m_global = m_s;
            }
        }
    }

    // Pass 2: exact log-sum-exp accumulation of l_global and O = sum_s O_s * exp(m_s - m_global).
    const int d = lane * 4;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float l_global = 0.0f;

    if (isfinite(m_global)) {
        for (int s = 0; s < splits; ++s) {
            const int64_t idx = (static_cast<int64_t>(row) * splits + s) * HEADS + head;
            const float l_s = partial_l_ptr[idx];
            if (l_s > 0.0f) {
                const float m_s = partial_m_ptr[idx];
                const float w = expf(m_s - m_global);
                l_global += l_s * w;
                const float4 v = *reinterpret_cast<const float4*>(partial_o_ptr + idx * D + d);
                acc0 += v.x * w;
                acc1 += v.y * w;
                acc2 += v.z * w;
                acc3 += v.w * w;
            }
        }
    }

    const float inv_l = (l_global > 0.0f) ? (1.0f / fmaxf(l_global, NORM_FLOOR)) : 0.0f;
    const int64_t out_base = (static_cast<int64_t>(row) * HEADS + head) * D + d;
    const uint2 raw_gate = *reinterpret_cast<const uint2*>(gate_attn_ptr + out_base);
    const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&raw_gate.x);
    const __nv_bfloat162 g1 = *reinterpret_cast<const __nv_bfloat162*>(&raw_gate.y);

    const __nv_bfloat162 o0 = gate_pair_bf162(acc0 * inv_l, acc1 * inv_l, g0);
    const __nv_bfloat162 o1 = gate_pair_bf162(acc2 * inv_l, acc3 * inv_l, g1);

    uint2 raw_out;
    raw_out.x = *reinterpret_cast<const uint32_t*>(&o0);
    raw_out.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(out_ptr + out_base) = raw_out;
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 3) void inkling_swa_prefill_bm5_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ gate_attn_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ group_starts_ptr,
    const int32_t* __restrict__ group_lens_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int32_t kv_cache_slot_stride,
    int32_t sliding_window_size,
    int32_t rel_extent,
    float scale
) {
    inkling_rel_attn_bm5_impl<true>(
        q_ptr,
        r_ptr,
        rel_proj_ptr,
        sink_logits_ptr,
        gate_attn_ptr,
        k_cache_ptr,
        v_cache_ptr,
        slot_ids_ptr,
        positions_ptr,
        group_starts_ptr,
        group_lens_ptr,
        out_ptr,
        nullptr,
        nullptr,
        nullptr,
        kv_cache_slot_stride,
        sliding_window_size,
        rel_extent,
        1,
        scale
    );
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 3) void inkling_global_prefill_bm5_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ group_starts_ptr,
    const int32_t* __restrict__ group_lens_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_m_ptr,
    float* __restrict__ partial_l_ptr,
    int32_t kv_cache_slot_stride,
    int32_t rel_extent,
    int32_t num_splits,
    float scale
) {
    inkling_rel_attn_bm5_impl<false>(
        q_ptr,
        r_ptr,
        rel_proj_ptr,
        sink_logits_ptr,
        nullptr,
        k_cache_ptr,
        v_cache_ptr,
        slot_ids_ptr,
        positions_ptr,
        group_starts_ptr,
        group_lens_ptr,
        nullptr,
        partial_o_ptr,
        partial_m_ptr,
        partial_l_ptr,
        kv_cache_slot_stride,
        0,
        rel_extent,
        num_splits,
        scale
    );
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 3) void inkling_swa_prefill_bm5_split_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ group_starts_ptr,
    const int32_t* __restrict__ group_lens_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_m_ptr,
    float* __restrict__ partial_l_ptr,
    int32_t kv_cache_slot_stride,
    int32_t sliding_window_size,
    int32_t rel_extent,
    int32_t num_splits,
    float scale
) {
    inkling_rel_attn_bm5_impl<true, true>(
        q_ptr,
        r_ptr,
        rel_proj_ptr,
        sink_logits_ptr,
        nullptr,
        k_cache_ptr,
        v_cache_ptr,
        slot_ids_ptr,
        positions_ptr,
        group_starts_ptr,
        group_lens_ptr,
        nullptr,
        partial_o_ptr,
        partial_m_ptr,
        partial_l_ptr,
        kv_cache_slot_stride,
        sliding_window_size,
        rel_extent,
        num_splits,
        scale
    );
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 2) void inkling_swa_prefill_bm20_split_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ group_starts_ptr,
    const int32_t* __restrict__ group_lens_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_m_ptr,
    float* __restrict__ partial_l_ptr,
    int32_t kv_cache_slot_stride,
    int32_t sliding_window_size,
    int32_t rel_extent,
    int32_t num_splits,
    float scale
) {
    inkling_rel_attn_bm20_impl<true, true>(
        q_ptr,
        r_ptr,
        rel_proj_ptr,
        sink_logits_ptr,
        nullptr,
        k_cache_ptr,
        v_cache_ptr,
        slot_ids_ptr,
        positions_ptr,
        group_starts_ptr,
        group_lens_ptr,
        nullptr,
        partial_o_ptr,
        partial_m_ptr,
        partial_l_ptr,
        kv_cache_slot_stride,
        sliding_window_size,
        rel_extent,
        num_splits,
        scale
    );
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 2) void inkling_swa_prefill_bm20_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ gate_attn_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ group_starts_ptr,
    const int32_t* __restrict__ group_lens_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int32_t kv_cache_slot_stride,
    int32_t sliding_window_size,
    int32_t rel_extent,
    float scale
) {
    inkling_rel_attn_bm20_impl<true>(
        q_ptr,
        r_ptr,
        rel_proj_ptr,
        sink_logits_ptr,
        gate_attn_ptr,
        k_cache_ptr,
        v_cache_ptr,
        slot_ids_ptr,
        positions_ptr,
        group_starts_ptr,
        group_lens_ptr,
        out_ptr,
        nullptr,
        nullptr,
        nullptr,
        kv_cache_slot_stride,
        sliding_window_size,
        rel_extent,
        1,
        scale
    );
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 2) void inkling_global_prefill_bm20_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ group_starts_ptr,
    const int32_t* __restrict__ group_lens_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_m_ptr,
    float* __restrict__ partial_l_ptr,
    int32_t kv_cache_slot_stride,
    int32_t rel_extent,
    int32_t num_splits,
    float scale
) {
    inkling_rel_attn_bm20_impl<false>(
        q_ptr,
        r_ptr,
        rel_proj_ptr,
        sink_logits_ptr,
        nullptr,
        k_cache_ptr,
        v_cache_ptr,
        slot_ids_ptr,
        positions_ptr,
        group_starts_ptr,
        group_lens_ptr,
        nullptr,
        partial_o_ptr,
        partial_m_ptr,
        partial_l_ptr,
        kv_cache_slot_stride,
        0,
        rel_extent,
        num_splits,
        scale
    );
}

extern "C" __global__ __launch_bounds__(BM80_THREADS, 1) void inkling_global_prefill_bm80_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ group_starts_ptr,
    const int32_t* __restrict__ group_lens_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_m_ptr,
    float* __restrict__ partial_l_ptr,
    int32_t kv_cache_slot_stride,
    int32_t rel_extent,
    int32_t num_splits,
    float scale
) {
    const int grp = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int kv_head = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int tid_g = lane & 3;
    const int ld_mat = lane >> 3;
    const int ld_row_in_mat = lane & 7;
    const int q_ld_row = (ld_mat & 1) * 8 + ld_row_in_mat;

    const int q_start = group_starts_ptr[grp];
    const int q_len = max(0, min(group_lens_ptr[grp], BM80_Q));
    if (q_len == 0) {
        return;
    }

    // All regions begin on a 16-byte boundary. The per-warp relative tile is reused
    // once the preceding M-tile has packed its probabilities.
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    using KvTile = __nv_bfloat16[BN * D];
    using QueryTiles = __nv_bfloat16[BM80_WARPS][BM80_M_TILES][16][D];
    using RelTiles = __nv_bfloat16[BM80_WARPS][16][BM20_REL_STRIDE];
    static_assert(2 * sizeof(KvTile) + sizeof(QueryTiles) + sizeof(RelTiles) +
                  BM80_Q * (sizeof(int32_t) + sizeof(uint32_t)) == 92'800);
    auto* s_k = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    auto* s_v = s_k + BN * D;
    auto& s_q = *reinterpret_cast<QueryTiles*>(dyn_smem + 2 * sizeof(KvTile));
    auto& s_rel = *reinterpret_cast<RelTiles*>(dyn_smem + 2 * sizeof(KvTile) + sizeof(QueryTiles));
    auto* s_q_pos = reinterpret_cast<int32_t*>(
        dyn_smem + 2 * sizeof(KvTile) + sizeof(QueryTiles) + sizeof(RelTiles)
    );
    auto* s_q_k_end = reinterpret_cast<uint32_t*>(s_q_pos + BM80_Q);

    const int slot = slot_ids_ptr[q_start];
    const int eff_rel_extent = max(rel_extent, 0);
    if (tid < q_len) {
        const int row = q_start + tid;
        const int pos = positions_ptr[row];
        s_q_pos[tid] = pos;
        s_q_k_end[tid] = (slot >= 0 && slot_ids_ptr[row] == slot && pos >= 0 &&
                         kv_cache_slot_stride > 0)
            ? min(static_cast<uint32_t>(pos) + 1, static_cast<uint32_t>(kv_cache_slot_stride))
            : 0;
    }
    __syncthreads();

    uint32_t group_k_end = 0;
    for (int qi = 0; qi < q_len; ++qi) {
        group_k_end = max(group_k_end, s_q_k_end[qi]);
    }
    const int num_tiles = (group_k_end + BN - 1) / BN;
    const int eff_splits = max(num_splits, 1);
    const int tile_start = static_cast<int64_t>(split) * num_tiles / eff_splits;
    const int tile_end = (static_cast<int64_t>(split) + 1) * num_tiles / eff_splits;

    float o_acc[BM80_M_TILES][16][4] = {};
    float row_max[BM80_M_TILES][2];
    float row_norm[BM80_M_TILES][2];
    const int warp_q0 = warp * BM80_M_TILES * BM_Q;
    const int head0 = kv_head * GQA + r0 % GQA;
    const int head1 = kv_head * GQA + r1 % GQA;
    #pragma unroll
    for (int m_sub = 0; m_sub < BM80_M_TILES; ++m_sub) {
        const int sub_q0 = warp_q0 + m_sub * BM_Q;
        const int active_rows = max(0, min(q_len - sub_q0, BM_Q)) * GQA;
        auto init_row = [&](int r, int head, float& m, float& l) {
            m = -INFINITY;
            l = 0;
            if (split == 0 && r < active_rows) {
                const int64_t row = static_cast<int64_t>(q_start) + sub_q0 + r / GQA;
                m = __bfloat162float(sink_logits_ptr[row * HEADS + head]) * LOG2E;
                l = 1;
            }
        };
        init_row(r0, head0, row_max[m_sub][0], row_norm[m_sub][0]);
        init_row(r1, head1, row_max[m_sub][1], row_norm[m_sub][1]);
        if (tile_start >= tile_end || active_rows == 0) {
            continue;
        }
        auto& s_q_w = s_q[warp][m_sub];
        // Stage this warp's Q[16, 128] M-tile into s_q (rows >= active_rows are zeros),
        // XOR-swizzled like s_k so each kt slice loads as one ldmatrix.x4 (4 regs, not 32).
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            uint2 raw = {};
            if (r < active_rows) {
                const int64_t q_row_base =
                    ((static_cast<int64_t>(q_start) + sub_q0 + r / GQA) * HEADS +
                     (kv_head * GQA + (r % GQA))) *
                    D;
                raw = *reinterpret_cast<const uint2*>(q_ptr + q_row_base + lane * 4);
            }
            const int swiz_chunk = (lane >> 1) ^ (r & 7);
            *reinterpret_cast<uint2*>(s_q_w[r] + swiz_chunk * 8 + (lane & 1) * 4) = raw;
        }
    }

    auto issue_kv_async = [&](const __nv_bfloat16* cache, __nv_bfloat16* buffer, int tile) {
        const int64_t slot_base =
            (static_cast<int64_t>(slot) * kv_cache_slot_stride * KV_HEADS + kv_head) * D;
        #pragma unroll
        for (int iter = 0; iter < BN * (D / 8) / BM80_THREADS; ++iter) {
            const int r = iter * 16 + (tid >> 4);
            const int chunk = lane & 15;
            const uint32_t pos = static_cast<uint32_t>(tile) * BN + r;
            const bool valid = pos < group_k_end;
            const int64_t cache_pos = valid ? pos : 0;
            const auto* src = cache + slot_base + cache_pos * KV_HEADS * D + chunk * 8;
            cp_async_cg_16_zfill(smem_u32(buffer + r * D + (chunk ^ (r & 7)) * 8), src, valid);
        }
        cp_async_commit();
    };

    if (tile_start < tile_end) {
        issue_kv_async(k_cache_ptr, s_k, tile_start);
        issue_kv_async(v_cache_ptr, s_v, tile_start);
    }
    for (int tile = tile_start; tile < tile_end; ++tile) {
        const bool has_next = tile + 1 < tile_end;
        const uint32_t tile_k0 = static_cast<uint32_t>(tile) * BN;
        cp_async_wait<1>();
        __syncthreads();

        uint32_t p_reg[BM80_M_TILES][2][4];
        #pragma unroll
        for (int m_sub = 0; m_sub < BM80_M_TILES; ++m_sub) {
            const int sub_q0 = warp_q0 + m_sub * BM_Q;
            const int sub_q_len = max(0, min(q_len - sub_q0, BM_Q));
            const int active_rows = sub_q_len * GQA;
            // Both subtiles still have uniform control flow within each warp.
            if (sub_q_len == 0) {
                continue;
            }
            const int64_t sub_pos0 = s_q_pos[sub_q0];
            bool contig = true;
            #pragma unroll
            for (int q = 1; q < BM_Q; ++q) {
                if (q < sub_q_len && s_q_pos[sub_q0 + q] != sub_pos0 + q) {
                    contig = false;
                }
            }
            const int64_t d_base = sub_pos0 - (static_cast<int64_t>(tile_k0) + BN - 1);
            const bool has_rel = contig && eff_rel_extent > 0 &&
                d_base < eff_rel_extent && d_base + BM20_REL_DISTANCES - 1 >= 0;
            auto& s_rel_w = s_rel[warp];
            if (has_rel) {
                // Directly gather the MMA A fragment. R is live only for the five bias MMAs.
                auto load_r = [&](int r, int head, int d) -> uint32_t {
                    if (r >= active_rows) return 0;
                    const int64_t row = static_cast<int64_t>(q_start) + sub_q0 + r / GQA;
                    const auto* src = r_ptr + (row * HEADS + head) * D_REL + d;
                    return __ldg(reinterpret_cast<const uint32_t*>(src));
                };
                const int r_dim = 2 * tid_g;
                const uint32_t r_frag[4] = {
                    load_r(r0, head0, r_dim), load_r(r1, head1, r_dim),
                    load_r(r0, head0, r_dim + 8), load_r(r1, head1, r_dim + 8),
                };
                // For query i and key column j, dist = d_base + i + BN - 1 - j.
                const int64_t dist0 = d_base + lane;
                const int64_t dist1 = dist0 + 32;
                #pragma unroll 1
                for (int d = 0; d < D_REL; ++d) {
                    const int64_t proj_row = static_cast<int64_t>(d) * eff_rel_extent;
                    s_rel_w[d][lane] = dist0 >= 0 && dist0 < eff_rel_extent
                        ? __ldg(rel_proj_ptr + proj_row + dist0) : __nv_bfloat16{};
                    if (lane + 32 < BM20_REL_STRIDE) {
                        s_rel_w[d][lane + 32] = dist1 >= 0 && dist1 < eff_rel_extent
                            ? __ldg(rel_proj_ptr + proj_row + dist1) : __nv_bfloat16{};
                    }
                }
                __syncwarp();

                #pragma unroll 1
                for (int u0 = 0; u0 < BM20_REL_STRIDE; u0 += 8) {
                    const int u = u0 + r0;
                    const int d = 2 * tid_g;
                    const auto b0 = __halves2bfloat162(s_rel_w[d][u], s_rel_w[d + 1][u]);
                    const auto b1 = __halves2bfloat162(s_rel_w[d + 8][u], s_rel_w[d + 9][u]);
                    float bias[4] = {};
                    mma_m16n8k16_bf16(bias, r_frag, *reinterpret_cast<const uint32_t*>(&b0),
                                        *reinterpret_cast<const uint32_t*>(&b1));
                    // Each MMA overwrites only the eight projection columns its lanes just read.
                    __syncwarp();
                    const int out_u = u0 + 2 * tid_g;
                    *reinterpret_cast<__nv_bfloat162*>(s_rel_w[r0] + out_u) =
                        __floats2bfloat162_rn(bias[0], bias[1]);
                    *reinterpret_cast<__nv_bfloat162*>(s_rel_w[r1] + out_u) =
                        __floats2bfloat162_rn(bias[2], bias[3]);
                }
                __syncwarp();
            }

            auto& s_q_w = s_q[warp][m_sub];
            // [16, 128] query tile times [32, 128] transposed keys.
            float s_acc[4][4] = {};
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int q_chunk = kt * 2 + (ld_mat >> 1);
                uint32_t q_frag[4];
                ldmatrix_x4(
                    q_frag[0], q_frag[1], q_frag[2], q_frag[3],
                    smem_u32(s_q_w[q_ld_row] + (q_chunk ^ (q_ld_row & 7)) * 8)
                );
                const int k_chunk = kt * 2 + (ld_mat & 1);
                #pragma unroll
                for (int nt_pair = 0; nt_pair < 2; ++nt_pair) {
                    const int k_row = nt_pair * 16 + ((ld_mat >> 1) * 8) + ld_row_in_mat;
                    const int swiz_chunk = k_chunk ^ (k_row & 7);
                    const uint32_t k_addr = smem_u32(s_k + k_row * D + swiz_chunk * 8);
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, k_addr);
                    mma_m16n8k16_bf16(s_acc[nt_pair * 2 + 0], q_frag, b0_0, b1_0);
                    mma_m16n8k16_bf16(s_acc[nt_pair * 2 + 1], q_frag, b0_1, b1_1);
                }
            }

            auto softmax_row = [&](int sub, int r, int head, float& m, float& l) {
                const int qi = sub_q0 + r / GQA;
                const bool active = r < active_rows;
                const int q_pos = active ? s_q_pos[qi] : -1;
                const uint32_t q_end = active ? s_q_k_end[qi] : 0;
                float tile_max = -INFINITY;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int col = nt * 8 + 2 * tid_g + j;
                        const uint32_t pos = tile_k0 + col;
                        const bool valid = pos < q_end;
                        float bias = 0.0f;
                        if (valid && (has_rel || !contig)) {
                            const int dist = q_pos - static_cast<int>(pos);
                            if (dist < eff_rel_extent) {
                                if (contig) {
                                    bias = __bfloat162float(s_rel_w[r][r / GQA + BN - 1 - col]);
                                } else {
                                    const int64_t row = static_cast<int64_t>(q_start) + qi;
                                    const auto* rv = r_ptr + (row * HEADS + head) * D_REL;
                                    float dot = 0.0f;
                                    #pragma unroll 1
                                    for (int d = 0; d < D_REL; ++d) {
                                        const auto rp = __ldg(rel_proj_ptr + static_cast<int64_t>(d) * eff_rel_extent + dist);
                                        dot += __bfloat162float(__ldg(rv + d)) * __bfloat162float(rp);
                                    }
                                    bias = __bfloat162float(__float2bfloat16_rn(dot));
                                }
                            }
                        }
                        const float score = valid ? (s_acc[nt][sub + j] * scale + bias) * LOG2E
                                                  : -INFINITY;
                        s_acc[nt][sub + j] = score;
                        tile_max = fmaxf(tile_max, score);
                    }
                }
                const float next_max = fmaxf(m, quad_reduce_max(tile_max));
                const bool finite_max = isfinite(next_max);
                const float alpha = l > 0.0f && finite_max ? exp2f(m - next_max) : 0.0f;
                float sum = 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float p0 = finite_max ? exp2f(s_acc[nt][sub] - next_max) : 0.0f;
                    const float p1 = finite_max ? exp2f(s_acc[nt][sub + 1] - next_max) : 0.0f;
                    const auto pair = __floats2bfloat162_rn(p0, p1);
                    p_reg[m_sub][nt >> 1][(nt & 1) * 2 + sub / 2] =
                        *reinterpret_cast<const uint32_t*>(&pair);
                    sum += p0;
                    sum += p1;
                }
                l = l * alpha + quad_reduce_sum(sum);
                m = next_max;
                return alpha;
            };
            const float a0 = softmax_row(0, r0, head0, row_max[m_sub][0], row_norm[m_sub][0]);
            const float a1 = softmax_row(2, r1, head1, row_max[m_sub][1], row_norm[m_sub][1]);
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o_acc[m_sub][nt][0] *= a0;
                o_acc[m_sub][nt][1] *= a0;
                o_acc[m_sub][nt][2] *= a1;
                o_acc[m_sub][nt][3] *= a1;
            }
            // The second M-tile may overwrite s_rel_w only after this warp has finished reading it.
            if (m_sub + 1 < BM80_M_TILES && has_rel) {
                __syncwarp();
            }
        }
        __syncthreads();

        if (has_next) {
            issue_kv_async(k_cache_ptr, s_k, tile + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (warp_q0 < q_len) {
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const int v_row = kt * 16 + (ld_mat & 1) * 8 + ld_row_in_mat;
                #pragma unroll
                for (int pair = 0; pair < 8; ++pair) {
                    const int chunk = pair * 2 + (ld_mat >> 1);
                    const uint32_t addr = smem_u32(s_v + v_row * D + (chunk ^ (v_row & 7)) * 8);
                    uint32_t v00, v10, v01, v11;
                    ldmatrix_x4_trans(v00, v10, v01, v11, addr);
                    #pragma unroll
                    for (int m_sub = 0; m_sub < BM80_M_TILES; ++m_sub) {
                        if (warp_q0 + m_sub * BM_Q < q_len) {
                            mma_m16n8k16_bf16(o_acc[m_sub][2 * pair], p_reg[m_sub][kt], v00, v10);
                            mma_m16n8k16_bf16(o_acc[m_sub][2 * pair + 1], p_reg[m_sub][kt], v01, v11);
                        }
                    }
                }
            }
        }
        if (has_next) {
            __syncthreads();
            issue_kv_async(v_cache_ptr, s_v, tile + 1);
        }
    }

    #pragma unroll
    for (int m_sub = 0; m_sub < BM80_M_TILES; ++m_sub) {
        const int sub_q0 = warp_q0 + m_sub * BM_Q;
        auto write_row = [&](int r, int head, int sub) {
            const int qi = sub_q0 + r / GQA;
            if (r >= BM_ROWS || qi >= q_len) {
                return;
            }
            const int64_t row = static_cast<int64_t>(q_start) + qi;
            const int64_t idx = (row * eff_splits + split) * HEADS + head;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int d = nt * 8 + 2 * tid_g;
                *reinterpret_cast<float2*>(partial_o_ptr + idx * D + d) =
                    make_float2(o_acc[m_sub][nt][sub], o_acc[m_sub][nt][sub + 1]);
            }
            if (tid_g == 0) {
                const float m = row_max[m_sub][sub / 2], l = row_norm[m_sub][sub / 2];
                partial_m_ptr[idx] = l > 0.0f && isfinite(m) ? m * LN2 : -INFINITY;
                partial_l_ptr[idx] = l;
            }
        };
        write_row(r0, head0, 0);
        write_row(r1, head1, 2);
    }
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 3) void inkling_global_prefill_bm20_weighted_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ group_starts_ptr,
    const int32_t* __restrict__ group_lens_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_m_ptr,
    float* __restrict__ partial_l_ptr,
    int32_t kv_cache_slot_stride,
    int32_t rel_extent,
    int32_t num_splits,
    float scale
) {
    inkling_rel_attn_bm20_impl<false, true, true>(
        q_ptr,
        r_ptr,
        rel_proj_ptr,
        sink_logits_ptr,
        nullptr,
        k_cache_ptr,
        v_cache_ptr,
        slot_ids_ptr,
        positions_ptr,
        group_starts_ptr,
        group_lens_ptr,
        nullptr,
        partial_o_ptr,
        partial_m_ptr,
        partial_l_ptr,
        kv_cache_slot_stride,
        0,
        rel_extent,
        num_splits,
        scale
    );
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 3) void inkling_swa_prefill_bm20_tc_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ gate_attn_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ group_starts_ptr,
    const int32_t* __restrict__ group_lens_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int32_t kv_cache_slot_stride,
    int32_t sliding_window_size,
    int32_t rel_extent,
    float scale
) {
    inkling_rel_attn_bm20_impl<true, false, false, true>(
        q_ptr,
        r_ptr,
        rel_proj_ptr,
        sink_logits_ptr,
        gate_attn_ptr,
        k_cache_ptr,
        v_cache_ptr,
        slot_ids_ptr,
        positions_ptr,
        group_starts_ptr,
        group_lens_ptr,
        out_ptr,
        nullptr,
        nullptr,
        nullptr,
        kv_cache_slot_stride,
        sliding_window_size,
        rel_extent,
        1,
        scale
    );
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 3) void inkling_swa_prefill_bm20_tc_split_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ group_starts_ptr,
    const int32_t* __restrict__ group_lens_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_m_ptr,
    float* __restrict__ partial_l_ptr,
    int32_t kv_cache_slot_stride,
    int32_t sliding_window_size,
    int32_t rel_extent,
    int32_t num_splits,
    float scale
) {
    inkling_rel_attn_bm20_impl<true, true, false, true>(
        q_ptr,
        r_ptr,
        rel_proj_ptr,
        sink_logits_ptr,
        nullptr,
        k_cache_ptr,
        v_cache_ptr,
        slot_ids_ptr,
        positions_ptr,
        group_starts_ptr,
        group_lens_ptr,
        nullptr,
        partial_o_ptr,
        partial_m_ptr,
        partial_l_ptr,
        kv_cache_slot_stride,
        sliding_window_size,
        rel_extent,
        num_splits,
        scale
    );
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 8) void inkling_global_attn_merge_fast_cuda(
    const float* __restrict__ partial_o_ptr,
    const float* __restrict__ partial_m_ptr,
    const float* __restrict__ partial_l_ptr,
    const __nv_bfloat16* __restrict__ gate_attn_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int32_t num_splits
) {
    const int row = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int head = static_cast<int>(blockIdx.y) * NUM_WARPS + warp;
    if (head >= HEADS) {
        return;
    }

    const int splits = num_splits > 0 ? num_splits : 1;
    const bool warp_splits = splits <= 32;
    const int64_t base = static_cast<int64_t>(row) * splits * HEADS + head;
    float l_lane = 0.0f;
    float m_lane = -INFINITY;
    float m_global = -INFINITY;
    if (warp_splits) {
        if (lane < splits) {
            const int64_t idx = base + lane * HEADS;
            l_lane = __ldg(partial_l_ptr + idx);
            if (l_lane > 0.0f) {
                m_lane = __ldg(partial_m_ptr + idx);
            }
        }
        m_global = warp_reduce_max(m_lane);
    } else {
        for (int s = 0; s < splits; ++s) {
            const int64_t idx = base + static_cast<int64_t>(s) * HEADS;
            if (__ldg(partial_l_ptr + idx) > 0.0f) {
                m_global = fmaxf(m_global, __ldg(partial_m_ptr + idx));
            }
        }
    }

    const int d = lane * 4;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float l_global = 0.0f;
    if (isfinite(m_global)) {
        const bool active_lane = warp_splits && lane < splits && l_lane > 0.0f;
        const float w_lane = active_lane ? expf(m_lane - m_global) : 0.0f;
        for (int s = 0; s < splits; ++s) {
            const int64_t idx = base + static_cast<int64_t>(s) * HEADS;
            float l_s, w;
            if (warp_splits) {
                if (!__shfl_sync(0xffffffffu, static_cast<int>(active_lane), s)) {
                    continue;
                }
                l_s = __shfl_sync(0xffffffffu, l_lane, s);
                w = __shfl_sync(0xffffffffu, w_lane, s);
            } else {
                l_s = __ldg(partial_l_ptr + idx);
                if (!(l_s > 0.0f)) {
                    continue;
                }
                w = expf(__ldg(partial_m_ptr + idx) - m_global);
            }
            // The legacy SM80 merge contracts the multiply-add in this sum.
            l_global = fmaf(l_s, w, l_global);
            const float4 v = __ldg(reinterpret_cast<const float4*>(partial_o_ptr + idx * D + d));
            acc0 += v.x * w;
            acc1 += v.y * w;
            acc2 += v.z * w;
            acc3 += v.w * w;
        }
    }

    const float inv_l = l_global > 0.0f ? (1.0f / fmaxf(l_global, NORM_FLOOR)) : 0.0f;
    const int64_t out_base = (static_cast<int64_t>(row) * HEADS + head) * D + d;
    const uint2 raw_gate = __ldg(reinterpret_cast<const uint2*>(gate_attn_ptr + out_base));
    const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&raw_gate.x);
    const __nv_bfloat162 g1 = *reinterpret_cast<const __nv_bfloat162*>(&raw_gate.y);
    const __nv_bfloat162 o0 = gate_pair_bf162(acc0 * inv_l, acc1 * inv_l, g0);
    const __nv_bfloat162 o1 = gate_pair_bf162(acc2 * inv_l, acc3 * inv_l, g1);
    const uint2 raw_out = {
        *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1)
    };
    *reinterpret_cast<uint2*>(out_ptr + out_base) = raw_out;
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 3) void inkling_swa_prefill_bm20_split_fast_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ group_starts_ptr,
    const int32_t* __restrict__ group_lens_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_m_ptr,
    float* __restrict__ partial_l_ptr,
    int32_t kv_cache_slot_stride,
    int32_t sliding_window_size,
    int32_t rel_extent,
    int32_t num_splits,
    float scale
) {
    inkling_rel_attn_bm20_fast_impl<true>(
        q_ptr,
        r_ptr,
        rel_proj_ptr,
        sink_logits_ptr,
        k_cache_ptr,
        v_cache_ptr,
        slot_ids_ptr,
        positions_ptr,
        group_starts_ptr,
        group_lens_ptr,
        partial_o_ptr,
        partial_m_ptr,
        partial_l_ptr,
        kv_cache_slot_stride,
        sliding_window_size,
        rel_extent,
        num_splits,
        scale
    );
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 3) void inkling_global_prefill_bm20_fast_cuda(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    const __nv_bfloat16* __restrict__ sink_logits_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ group_starts_ptr,
    const int32_t* __restrict__ group_lens_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_m_ptr,
    float* __restrict__ partial_l_ptr,
    int32_t kv_cache_slot_stride,
    int32_t rel_extent,
    int32_t num_splits,
    float scale
) {
    inkling_rel_attn_bm20_fast_impl<false>(
        q_ptr,
        r_ptr,
        rel_proj_ptr,
        sink_logits_ptr,
        k_cache_ptr,
        v_cache_ptr,
        slot_ids_ptr,
        positions_ptr,
        group_starts_ptr,
        group_lens_ptr,
        partial_o_ptr,
        partial_m_ptr,
        partial_l_ptr,
        kv_cache_slot_stride,
        0,
        rel_extent,
        num_splits,
        scale
    );
}
