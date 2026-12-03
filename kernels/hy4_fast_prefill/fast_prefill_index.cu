// SPDX-License-Identifier: Apache-2.0
// SM80 BF16 Tensor-Core IndexPool Scorers for HY4 Prefill.
//
// Formula (exact match to hy4_index_scores_paged):
//   For each query q and group g in 0..n_groups-1:
//     own = (past + query_offset + q) / 4
//     scores[q, g] = -INF                                            if g >= own
//                  = sum_{h=0..15} ReLU(dot(query[q,h], key[g]))
//                    * fp32(head_weights[q, h]) * 0.02209708691207961f  if g < own
//   where key[g] is pooled[(pages[g / 16] * page_stride_groups + g % 16) * 128] if g < past / 4,
//   else newly_pooled[(g - past / 4) * 128].
//
// Entry points:
//   1. hy4_prefill_index_scores_tc:
//        Exact 10-arg ABI match to hy4_index_scores_paged (safe for ANY Q >= 1).
//        Tiles 1 query (16 index heads = full M=16 TC tile) x BLOCK_N = 64 groups
//        using mma.sync.aligned.m16n8k16 + ldmatrix.x4 + 2-stage cp.async.
//        Grid: (ceil(n_groups / 64), Q, 1), Block: 128 (4 warps), static smem = 13,120 B.
//   2. hy4_prefill_index_scores_tiled_tc:
//        11-arg multi-query tiled prefill scorer (same 10 args + rows:i32).
//        Tiles BLOCK_M = 8 queries (128 index heads) x BLOCK_N = 64 groups with 8x K reuse
//        in shared memory using mma.sync.aligned.m16n8k16 + ldmatrix.x4 + 2-stage cp.async.
//        Grid: (ceil(n_groups / 64), ceil(rows / 8), 1), Block: 128 (4 warps), static smem = 25,600 B.

#include "fast_prefill.cuh"

using namespace hy4_fast_prefill;

namespace {

constexpr int IDX_BN = 64;
constexpr int IDX_BK = 32;            // 32 BF16 = 64 B = 4 x 16B chunks
constexpr int IDX_K_SLICES = INDEX_DIM / IDX_BK;  // 4
constexpr int IDX_WARPS = 4;
constexpr int IDX_THREADS = IDX_WARPS * 32;  // 128
constexpr int IDX_BM_TILED = 8;       // 8 queries * 16 heads = 128 query-head rows
constexpr int IDX_OUT_STRIDE = IDX_BN + 8;  // 72 floats: 0 bank conflicts on scatter & read

__device__ __forceinline__ const bf16* paged_group_key(
    const bf16* pooled,
    const int* pages,
    const bf16* newly_pooled,
    int old_groups,
    int page_stride_groups,
    int g) {
    if (g >= old_groups) {
        return newly_pooled + size_t(g - old_groups) * INDEX_DIM;
    }
    const int page = pages[g >> 4];
    const int in_page = g & (GROUPS_PER_PAGE - 1);
    return pooled + (size_t(page) * size_t(page_stride_groups) + size_t(in_page)) * INDEX_DIM;
}

}  // namespace

// 1. hy4_prefill_index_scores_tc
// Exact 10-arg ABI as hy4_index_scores_paged.
// Grid: (ceil(n_groups / 64), Q, 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(IDX_THREADS, 4) void hy4_prefill_index_scores_tc(
    const bf16* __restrict__ query,
    const bf16* __restrict__ head_weights,
    const bf16* __restrict__ pooled,
    const int* __restrict__ pages,
    const bf16* __restrict__ newly_pooled,
    float* __restrict__ scores,
    int past,
    int n_groups,
    int page_stride_groups,
    int query_offset) {
    const int g0 = static_cast<int>(blockIdx.x) * IDX_BN;
    if (n_groups <= 0 || g0 >= n_groups) {
        return;
    }
    const int q = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int tid_g = lane & 3;
    const int ld_mat = lane >> 3;
    const int ld_row = lane & 7;

    const int own = (past + query_offset + q) / POOL;
    float* score_row = scores + size_t(q) * size_t(n_groups);

    // Fast early exit when the entire 64-group tile is causally masked.
    if (g0 >= own) {
        if (tid < IDX_BN && g0 + tid < n_groups) {
            score_row[g0 + tid] = -CUDART_INF_F;
        }
        return;
    }

    const int valid_limit = min(own, n_groups);
    const int old_groups = past / POOL;

    // Static shared memory: 4096 + 8192 + 512 + 64 + 256 = 13,120 B (< 13 KiB).
    __shared__ alignas(16) uint16_t s_q[INDEX_HEADS][INDEX_DIM];
    __shared__ alignas(16) uint16_t s_k[2][IDX_BN][IDX_BK];
    __shared__ alignas(16) const bf16* s_k_ptr[IDX_BN];
    __shared__ alignas(16) float s_hw[INDEX_HEADS];
    __shared__ alignas(16) float s_out[IDX_BN];

    // Precompute group key pointers once per CTA (64 threads) and pre-scaled head weights (16 threads).
    if (tid < IDX_BN) {
        const int g = g0 + tid;
        s_k_ptr[tid] = (g < valid_limit)
            ? paged_group_key(pooled, pages, newly_pooled, old_groups, page_stride_groups, g)
            : nullptr;
    }
    if (tid < INDEX_HEADS) {
        s_hw[tid] = fp(head_weights[size_t(q) * INDEX_HEADS + tid]) * INDEX_SCALE;
    }

    // Load full query[q, 0..15, 0..127] into XOR-swizzled s_q (256 x 16B = 2 iters of 128 threads).
    const bf16* q_base = query + size_t(q) * INDEX_HEADS * INDEX_DIM;
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int idx = iter * IDX_THREADS + tid;
        const int h = idx >> 4;
        const int c = idx & 15;
        const int swiz_c = c ^ (h & 7);
        cp_async_cg_16_zfill(
            smem_u32(&s_q[h][swiz_c * 8]),
            q_base + h * INDEX_DIM + c * 8,
            true);
    }
    cp_async_commit();
    __syncthreads();

    auto issue_k_slice = [&](int ks, int stage) {
        const int k_dim = ks * IDX_BK;
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = iter * IDX_THREADS + tid;
            const int k_row = idx >> 2;
            const int c = idx & 3;
            const int swiz_c = c ^ ((k_row >> 1) & 3);
            const bf16* row_ptr = s_k_ptr[k_row];
            const bool valid = (row_ptr != nullptr);
            const bf16* src = valid ? (row_ptr + k_dim + c * 8) : q_base;
            cp_async_cg_16_zfill(
                smem_u32(&s_k[stage][k_row][swiz_c * 8]),
                src,
                valid);
        }
        cp_async_commit();
    };

    // Prologue: prefetch K slice 0 into stage 0 (group 1 in flight behind s_q group 0).
    issue_k_slice(0, 0);

    // Each warp owns 16 key rows (A) x 16 query heads (B = 2 N=8 tiles).
    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

#pragma unroll
    for (int ks = 0; ks < IDX_K_SLICES; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;

        if (ks + 1 < IDX_K_SLICES) {
            issue_k_slice(ks + 1, nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int k_chunk_base = kt * 2;
            const int a_row = warp * 16 + (ld_mat & 1) * 8 + ld_row;
            const int a_c = k_chunk_base + (ld_mat >> 1);
            const int a_swiz = a_c ^ ((a_row >> 1) & 3);
            uint32_t a_frag[4];
            ldmatrix_x4(
                a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                smem_u32(&s_k[cur][a_row][a_swiz * 8]));

            const int b_row = (ld_mat >> 1) * 8 + ld_row;
            const int b_c = ks * 4 + k_chunk_base + (ld_mat & 1);
            const int b_swiz = b_c ^ (b_row & 7);
            uint32_t b0_0, b1_0, b0_1, b1_1;
            ldmatrix_x4(
                b0_0, b1_0, b0_1, b1_1,
                smem_u32(&s_q[b_row][b_swiz * 8]));

            mma_m16n8k16_bf16(acc[0], a_frag, b0_0, b1_0);
            mma_m16n8k16_bf16(acc[1], a_frag, b0_1, b1_1);
        }

        if (ks + 2 < IDX_K_SLICES) {
            __syncthreads();
        }
    }

    // Weighted ReLU reduction across all 16 heads using 2 warp XOR shuffles across tid_g = 0..3.
    const float w0 = s_hw[2 * tid_g + 0];
    const float w1 = s_hw[2 * tid_g + 1];
    const float w2 = s_hw[8 + 2 * tid_g + 0];
    const float w3 = s_hw[8 + 2 * tid_g + 1];

    float sum0 = fmaf(fmaxf(acc[0][0], 0.0f), w0, 0.0f);
    sum0 = fmaf(fmaxf(acc[0][1], 0.0f), w1, sum0);
    sum0 = fmaf(fmaxf(acc[1][0], 0.0f), w2, sum0);
    sum0 = fmaf(fmaxf(acc[1][1], 0.0f), w3, sum0);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);

    float sum1 = fmaf(fmaxf(acc[0][2], 0.0f), w0, 0.0f);
    sum1 = fmaf(fmaxf(acc[0][3], 0.0f), w1, sum1);
    sum1 = fmaf(fmaxf(acc[1][2], 0.0f), w2, sum1);
    sum1 = fmaf(fmaxf(acc[1][3], 0.0f), w3, sum1);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);

    if (tid_g == 0) {
        const int key_r0 = warp * 16 + g_id;
        s_out[key_r0] = sum0;
        s_out[key_r0 + 8] = sum1;
    }
    __syncthreads();

    // Coalesced 256B FP32 store for all 64 groups in this tile.
    if (tid < IDX_BN) {
        const int g = g0 + tid;
        if (g < n_groups) {
            score_row[g] = (g < own) ? s_out[tid] : -CUDART_INF_F;
        }
    }
}

// 2. hy4_prefill_index_scores_tiled_tc
// Multi-query tiled SM80 BF16 Tensor-Core prefill scorer: BLOCK_M = 8 queries (128 index heads)
// x BLOCK_N = 64 groups -> 8x K reuse in shared memory at peak Tensor Core throughput.
// 11-arg ABI: exact 10 args of hy4_index_scores_paged + rows:i32.
// Grid: (ceil(n_groups / 64), ceil(rows / 8), 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(IDX_THREADS, 4) void hy4_prefill_index_scores_tiled_tc(
    const bf16* __restrict__ query,
    const bf16* __restrict__ head_weights,
    const bf16* __restrict__ pooled,
    const int* __restrict__ pages,
    const bf16* __restrict__ newly_pooled,
    float* __restrict__ scores,
    int past,
    int n_groups,
    int page_stride_groups,
    int query_offset,
    int rows) {
    const int g0 = static_cast<int>(blockIdx.x) * IDX_BN;
    const int q0 = static_cast<int>(blockIdx.y) * IDX_BM_TILED;
    if (n_groups <= 0 || g0 >= n_groups || q0 >= rows) {
        return;
    }

    const int tile_rows = min(IDX_BM_TILED, rows - q0);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int tid_g = lane & 3;
    const int ld_mat = lane >> 3;
    const int ld_row = lane & 7;

    const int max_own = (past + query_offset + q0 + tile_rows - 1) / POOL;

    // Fast early exit when every query in this 8-row tile is causally masked for all 64 groups.
    if (g0 >= max_own) {
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int m = warp * 2 + ri;
            if (m < tile_rows) {
                float* row_out = scores + size_t(q0 + m) * size_t(n_groups);
                const int b0 = g0 + lane;
                const int b1 = b0 + 32;
                if (b0 < n_groups) row_out[b0] = -CUDART_INF_F;
                if (b1 < n_groups) row_out[b1] = -CUDART_INF_F;
            }
        }
        return;
    }

    constexpr int Q_ROWS = IDX_BM_TILED * INDEX_HEADS;  // 128
    constexpr int N_TILES = Q_ROWS / 8;                 // 16

    struct alignas(16) StageBuffers {
        alignas(16) uint16_t k[2][IDX_BN][IDX_BK];
        alignas(16) uint16_t q[2][Q_ROWS][IDX_BK];
    };
    union alignas(16) SharedStorage {
        StageBuffers stage;
        alignas(16) float out[IDX_BM_TILED][IDX_OUT_STRIDE];
    };

    // Static shared memory: 24576 + 512 + 512 = 25,600 B (25 KiB).
    __shared__ alignas(16) SharedStorage smem;
    __shared__ alignas(16) const bf16* s_k_ptr[IDX_BN];
    __shared__ alignas(16) float s_hw[IDX_BM_TILED][INDEX_HEADS];

    const int valid_limit = min(max_own, n_groups);
    const int old_groups = past / POOL;

    if (tid < IDX_BN) {
        const int g = g0 + tid;
        s_k_ptr[tid] = (g < valid_limit)
            ? paged_group_key(pooled, pages, newly_pooled, old_groups, page_stride_groups, g)
            : nullptr;
    }
    // Load pre-scaled head weights for all 8 queries x 16 heads = 128 floats (1 per thread).
    {
        const int m = tid >> 4;
        const int h = tid & 15;
        s_hw[m][h] = (m < tile_rows)
            ? (fp(head_weights[size_t(q0 + m) * INDEX_HEADS + h]) * INDEX_SCALE)
            : 0.0f;
    }
    __syncthreads();

    const bf16* safe_q_base = query + size_t(q0) * INDEX_HEADS * INDEX_DIM;
    const int valid_q_rows = tile_rows * INDEX_HEADS;

    auto issue_slice_async = [&](int ks, int stage) {
        const int k_dim = ks * IDX_BK;

        // Load K[64, 32] BF16 (256 x 16B = 2 iters of 128 threads).
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = iter * IDX_THREADS + tid;
            const int k_row = idx >> 2;
            const int c = idx & 3;
            const int swiz_c = c ^ ((k_row >> 1) & 3);
            const bf16* row_ptr = s_k_ptr[k_row];
            const bool valid = (row_ptr != nullptr);
            const bf16* src = valid ? (row_ptr + k_dim + c * 8) : safe_q_base;
            cp_async_cg_16_zfill(
                smem_u32(&smem.stage.k[stage][k_row][swiz_c * 8]),
                src,
                valid);
        }

        // Load Q[128, 32] BF16 (512 x 16B = 4 iters of 128 threads).
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = iter * IDX_THREADS + tid;
            const int q_local = idx >> 2;
            const int c = idx & 3;
            const int swiz_c = c ^ ((q_local >> 1) & 3);
            const bool valid = (q_local < valid_q_rows);
            const bf16* src = valid
                ? (safe_q_base + size_t(q_local) * INDEX_DIM + k_dim + c * 8)
                : safe_q_base;
            cp_async_cg_16_zfill(
                smem_u32(&smem.stage.q[stage][q_local][swiz_c * 8]),
                src,
                valid);
        }
        cp_async_commit();
    };

    float acc[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    issue_slice_async(0, 0);

#pragma unroll 1
    for (int ks = 0; ks < IDX_K_SLICES; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;

        if (ks + 1 < IDX_K_SLICES) {
            issue_slice_async(ks + 1, nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int k_chunk_base = kt * 2;

            const int a_row = warp * 16 + (ld_mat & 1) * 8 + ld_row;
            const int a_c = k_chunk_base + (ld_mat >> 1);
            const int a_swiz = a_c ^ ((a_row >> 1) & 3);
            uint32_t a_frag[4];
            ldmatrix_x4(
                a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                smem_u32(&smem.stage.k[cur][a_row][a_swiz * 8]));

#pragma unroll
            for (int np = 0; np < N_TILES / 2; ++np) {
                const int b_row = np * 16 + (ld_mat >> 1) * 8 + ld_row;
                const int b_c = k_chunk_base + (ld_mat & 1);
                const int b_swiz = b_c ^ ((b_row >> 1) & 3);
                uint32_t b0_0, b1_0, b0_1, b1_1;
                ldmatrix_x4(
                    b0_0, b1_0, b0_1, b1_1,
                    smem_u32(&smem.stage.q[cur][b_row][b_swiz * 8]));
                mma_m16n8k16_bf16(acc[np * 2 + 0], a_frag, b0_0, b1_0);
                mma_m16n8k16_bf16(acc[np * 2 + 1], a_frag, b0_1, b1_1);
            }
        }

        if (ks + 2 < IDX_K_SLICES) {
            __syncthreads();
        }
    }

    // Drain stage reads before aliasing smem.out.
    __syncthreads();

    const int key_r0 = warp * 16 + g_id;
    const int key_r1 = key_r0 + 8;

#pragma unroll
    for (int m = 0; m < IDX_BM_TILED; ++m) {
        const float w0 = s_hw[m][2 * tid_g + 0];
        const float w1 = s_hw[m][2 * tid_g + 1];
        const float w2 = s_hw[m][8 + 2 * tid_g + 0];
        const float w3 = s_hw[m][8 + 2 * tid_g + 1];

        const int t0 = m * 2 + 0;
        const int t1 = m * 2 + 1;

        float sum0 = fmaf(fmaxf(acc[t0][0], 0.0f), w0, 0.0f);
        sum0 = fmaf(fmaxf(acc[t0][1], 0.0f), w1, sum0);
        sum0 = fmaf(fmaxf(acc[t1][0], 0.0f), w2, sum0);
        sum0 = fmaf(fmaxf(acc[t1][1], 0.0f), w3, sum0);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);

        float sum1 = fmaf(fmaxf(acc[t0][2], 0.0f), w0, 0.0f);
        sum1 = fmaf(fmaxf(acc[t0][3], 0.0f), w1, sum1);
        sum1 = fmaf(fmaxf(acc[t1][2], 0.0f), w2, sum1);
        sum1 = fmaf(fmaxf(acc[t1][3], 0.0f), w3, sum1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);

        if (tid_g == 0) {
            smem.out[m][key_r0] = sum0;
            smem.out[m][key_r1] = sum1;
        }
    }
    __syncthreads();

    // Coalesced 128-byte FP32 stores: each warp writes 2 query rows across 64 groups.
#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        const int m = warp * 2 + ri;
        if (m < tile_rows) {
            const int own = (past + query_offset + q0 + m) / POOL;
            float* row_out = scores + size_t(q0 + m) * size_t(n_groups);
            const int b0 = g0 + lane;
            const int b1 = b0 + 32;
            if (b0 < n_groups) {
                row_out[b0] = (b0 < own) ? smem.out[m][lane] : -CUDART_INF_F;
            }
            if (b1 < n_groups) {
                row_out[b1] = (b1 < own) ? smem.out[m][lane + 32] : -CUDART_INF_F;
            }
        }
    }
}
