// SPDX-License-Identifier: Apache-2.0
// Raw SM80 CUDA BF16 Tensor-Core tiled QSA index score kernels (Unit P25 + Wave Q31 + Wave D3).
//
// Four legacy entries in qsa_index_scores_cuda.cubin. The optional second
// cubin adds histogram, persistent and combined entries for m1, m8 and m16.
//   - qsa_index_scores_m1_cuda: BLOCK_M = 1 specialized single-row vectorized uint4
//     dot-product across 4 index heads x D = 128 x BLOCK_N = 64 keys, grid = (M, cdiv(N, 64), 1),
//     block = (128, 1, 1) (4 warps / 8 half-warps). Static smem = 256 B, 8 CTAs/SM, 0 B spills.
//   - qsa_index_scores_m8_cuda: BLOCK_M = 8 query rows (32 query-head cols)
//     x BLOCK_N = 64 compressed key blocks, grid = (cdiv(M, 8), cdiv(N, 64), 1),
//     block = (128, 1, 1) (4 warps). Static smem = 12,880 B (< 13 KiB), 6 CTAs/SM.
//   - qsa_index_scores_m16_cuda: BLOCK_M = 16 query rows (64 query-head cols)
//     x BLOCK_N = 64 compressed key blocks, grid = (cdiv(M, 16), cdiv(N, 64), 1),
//     block = (128, 1, 1) (4 warps). Static smem = 17,040 B (< 17 KiB).
//   - qsa_index_scores_m32_cuda: BLOCK_M = 32 query rows (128 query-head cols)
//     x BLOCK_N = 64 compressed key blocks, grid = (cdiv(M, 32), cdiv(N, 64), 1),
//     block = (128, 1, 1) (4 warps). Static smem = 25,360 B (< 25 KiB).
//
// Fixed QSA indexer geometry (matching runtime/src/executor/qsa.rs:12-20 and
// tools/build_kernels.py:536):
//   INDEX_HEADS = 4, D = 128, RATIO = 4, PAGE = 64, CPAGE = PAGE / RATIO = 16,
//   BLOCK_N = 64.
//
// Mathematical contract:
//   For each row in 0..num_tokens and block in 0..visible(row), where
//   visible(row) = (positions[row] + 1) / 4 (0 if positions[row] < 0):
//     scores[row, block] =
//       ((relu(dot(k[block], q[row, 0])) + relu(dot(k[block], q[row, 1])))
//      + (relu(dot(k[block], q[row, 2])) + relu(dot(k[block], q[row, 3]))))
//   with FP32 accumulation of BF16 x BF16 over D = 128: `m8`/`m16`/`m32` use
//   exact k = 0..112 `m16n8k16` MMA order, while `qsa_index_scores_m1_cuda`
//   uses scalar FP32 FMA + 16-lane half-warp XOR butterfly reduction (matching
//   `m8`/`m16` to <= 1e-5). Entries with block >= visible(row) are never written.
//
// SM80 design highlights:
//   - 100% Tensor-Core utilization (0% head padding): 4 warps own 16 key rows
//     each (64 total), multiplied against 64 (m16) or 128 (m32) query-head cols
//     using `ldmatrix.sync.aligned.m8n8.x4.shared.b16` and
//     `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`.
//   - 2-stage `cp.async.cg.shared.global` pipeline over 4 K-slices of BK = 32
//     BF16 (64 B/row) with hardware zero-fill (`src_size = valid ? 16 : 0`) and
//     XOR-swizzled shared memory (`swiz_c = c ^ ((row >> 1) & 3)`) giving 0 bank
//     conflicts on both cp.async writes and ldmatrix.x4 reads.
//   - Exact pairwise head reduction ((h0 + h1) + (h2 + h3)) in 1 warp shuffle
//     (`__shfl_xor_sync(0xffffffffu, p, 1)`) per m16n8k16 output fragment.
//   - Coalesced 128-byte FP32 global output stores via shared transpose buffer
//     `out[BLOCK_M][72]` (stride 72 = 64 + 8 -> 0 bank conflicts on scatter and
//     coalesced read), aliased in a POD union with the stage buffers.
//   - Request-boundary safe for both singleton and arbitrary varlen batched
//     prefill (fast single-request path + exact per-request sub-range loop),
//     supporting both direct_pages=1 contiguous and direct_pages=0 paged tables.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "../qsa_cuda/qsa_histogram.cuh"

namespace {

constexpr int INDEX_HEADS = 4;
constexpr int D = 128;
constexpr int RATIO = 4;
constexpr int PAGE = 64;
constexpr int CPAGE = PAGE / RATIO;  // 16 compressed blocks per KV page
constexpr int BLOCK_N = 64;
constexpr int BK = 32;               // 32 BF16 = 64 B = 4 x 16B chunks per K-slice
constexpr int K_SLICES = D / BK;     // 4
constexpr int NUM_WARPS = 4;
constexpr int BLOCK_THREADS = NUM_WARPS * 32;  // 128
constexpr int OUT_STRIDE = BLOCK_N + 8;        // 72 floats: 0 bank conflicts on write & read

__device__ __forceinline__ int imin(int a, int b) {
    return a < b ? a : b;
}

__device__ __forceinline__ int imax(int a, int b) {
    return a > b ? a : b;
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
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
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

// Every lane reaching here owns one visible score in the same row. A partial
// final warp may contribute, and the selector never clears short rows.
template <bool HIST>
__device__ __forceinline__ void store_score(
    float* dst, float score, uint32_t* global_hist_ptr, int row, int vis
) {
    *dst = score;
    if constexpr (HIST) {
        if (vis > 512 && row < MAX_SPLIT_ROWS && global_hist_ptr != nullptr) {
            const uint32_t bin = ordered_key(score) >> 20;
            const unsigned peers = __match_any_sync(__activemask(), bin);
            if ((threadIdx.x & 31) == __ffs(peers) - 1) {
                atomicAdd(&global_hist_ptr[row * 4096 + bin], __popc(peers));
            }
        }
    }
}

template <int BLOCK_M, bool PERSIST = false, bool HIST = false>
__device__ __forceinline__ void qsa_index_scores_tiled_impl(
    const __nv_bfloat16* __restrict__ index_q_ptr,
    const __nv_bfloat16* __restrict__ compressed_ptr,
    const int32_t* __restrict__ page_table_ptr,
    int32_t page_table_stride,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ token_request_ptr,
    float* __restrict__ scores_ptr,
    int32_t scores_stride,
    int32_t num_tokens,
    int32_t direct_pages,
    uint32_t* global_hist_ptr = nullptr
) {
    static_assert(
        BLOCK_M == 8 || BLOCK_M == 16 || BLOCK_M == 32,
        "BLOCK_M must be 8, 16, or 32"
    );
    constexpr int Q_ROWS = BLOCK_M * INDEX_HEADS;   // 32 (m8), 64 (m16), or 128 (m32)
    constexpr int N_TILES = Q_ROWS / 8;             // 4 (m8), 8 (m16), or 16 (m32)
    constexpr int Q_ITERS = (Q_ROWS * 4) / BLOCK_THREADS;  // 1 (m8), 2 (m16), or 4 (m32)
    constexpr int ROWS_PER_WARP = BLOCK_M / NUM_WARPS;     // 2 (m8), 4 (m16), or 8 (m32)

    const int m_tile = static_cast<int>(blockIdx.x);
    const int n_tile = static_cast<int>(blockIdx.y);
    const int first_row = m_tile * BLOCK_M;
    if (first_row >= num_tokens) {
        return;
    }

    const int tile_rows = imin(BLOCK_M, static_cast<int>(num_tokens) - first_row);
    const int first_block = n_tile * BLOCK_N;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int tid_g = lane & 3;
    const int ld_mat = lane >> 3;
    const int ld_row = lane & 7;

    // POD uint16_t storage avoids any non-trivial __nv_bfloat16 constructor inside union.
    struct alignas(16) StageBuffers {
        alignas(16) uint16_t k[2][BLOCK_N][BK];
        alignas(16) uint16_t q[PERSIST ? 1 : 2][PERSIST ? 1 : Q_ROWS][BK];
    };
    union alignas(16) SharedStorage {
        StageBuffers stage;
        alignas(16) float out[BLOCK_M][OUT_STRIDE];
    };

    __shared__ alignas(16) SharedStorage smem;
    __shared__ alignas(16) int64_t s_phys_cblock[BLOCK_N];
    __shared__ alignas(16) int32_t s_vis[BLOCK_M];
    __shared__ alignas(16) int32_t s_req[BLOCK_M];
    __shared__ alignas(16) int32_t s_tile_meta[4];  // [0]=max_visible, [1]=uniform_req

    // Warp 0 loads per-row positions & request IDs and computes tile-wide max_visible
    // and single-request uniformity in 1 warp reduction.
    if (warp == 0) {
        int32_t vis = 0;
        int32_t req = -1;
        if (lane < tile_rows) {
            const int32_t pos = positions_ptr[first_row + lane];
            vis = (pos >= 0) ? ((pos + 1) / RATIO) : 0;
            req = token_request_ptr[first_row + lane];
        }
        if (lane < BLOCK_M) {
            s_vis[lane] = vis;
            s_req[lane] = req;
        }
        const int32_t req0 = __shfl_sync(0xffffffffu, req, 0);
        const bool row_same = (lane >= tile_rows) || (req == req0);
        const bool all_same = (__ballot_sync(0xffffffffu, !row_same) == 0u);
        int32_t max_vis = vis;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            max_vis = imax(max_vis, __shfl_xor_sync(0xffffffffu, max_vis, off));
        }
        if (lane == 0) {
            s_tile_meta[0] = max_vis;
            s_tile_meta[1] = all_same ? 1 : 0;
        }
    }
    __syncthreads();

    const int32_t tile_max_visible = s_tile_meta[0];
    if (first_block >= tile_max_visible) {
        return;
    }
    const bool uniform_req = (s_tile_meta[1] != 0);

    // All subranges share Q. Only the matching rows are scattered to scores.
    __shared__ alignas(16) uint16_t saved_q[K_SLICES][Q_ROWS][BK];
    if constexpr (PERSIST) {
        #pragma unroll
        for (int ks = 0; ks < K_SLICES; ++ks) {
            #pragma unroll
            for (int iter = 0; iter < Q_ITERS; ++iter) {
                const int idx = iter * BLOCK_THREADS + tid;
                const int q_row = idx / 4;
                const int c = idx % 4;
                const int swiz = c ^ ((q_row >> 1) & 3);
                const bool valid = q_row < tile_rows * INDEX_HEADS;
                const int64_t src_row = valid ? int64_t(first_row) * INDEX_HEADS + q_row : 0;
                cp_async_cg_16_zfill(smem_u32(&saved_q[ks][q_row][swiz * 8]),
                    index_q_ptr + src_row * D + ks * BK + c * 8, valid);
            }
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    // Unified sub-range loop: executes once on the 99.9% uniform-request fast path,
    // and iterates per contiguous same-request sub-range on mixed-request boundaries.
    // All loop control variables (sub_start, sub_end, req, sub_max_vis) are read from
    // shared memory identically by every thread, keeping every __syncthreads() uniform.
    int sub_start = 0;
    while (sub_start < tile_rows) {
        int sub_end = tile_rows;
        int32_t req = s_req[sub_start];
        int32_t sub_max_vis = tile_max_visible;

        if (!uniform_req) {
            sub_end = sub_start + 1;
            sub_max_vis = s_vis[sub_start];
            while (sub_end < tile_rows && s_req[sub_end] == req) {
                sub_max_vis = imax(sub_max_vis, s_vis[sub_end]);
                ++sub_end;
            }
            if (first_block >= sub_max_vis) {
                sub_start = sub_end;
                continue;
            }
        }

        const int64_t req_page_base =
            static_cast<int64_t>(req) * static_cast<int64_t>(page_table_stride);
        const int64_t first_cblock =
            direct_pages ? (static_cast<int64_t>(page_table_ptr[req_page_base]) * CPAGE) : 0;

        auto score_tile = [&](int block_base) {
            if (!direct_pages) {
                if (tid < BLOCK_N) {
                    const int block = block_base + tid;
                    int64_t phys = -1;
                    if (block < sub_max_vis) {
                        const int32_t page = page_table_ptr[req_page_base + (block / CPAGE)];
                        phys = static_cast<int64_t>(page) * CPAGE + (block % CPAGE);
                    }
                    s_phys_cblock[tid] = phys;
                }
                __syncthreads();
            }

            auto issue_slice_async = [&](int ks, int stage) {
                const int k_dim_base = ks * BK;

                // Load keys[64, 32] BF16 (256 x 16B = 2 iterations of 128 threads).
                #pragma unroll
                for (int iter = 0; iter < 2; ++iter) {
                    const int idx = iter * BLOCK_THREADS + tid;
                    const int k_row = idx >> 2;
                    const int c = idx & 3;
                    const int swiz_c = c ^ ((k_row >> 1) & 3);
                    const int block = block_base + k_row;
                    const int64_t phys = direct_pages
                        ? ((block < sub_max_vis) ? (first_cblock + static_cast<int64_t>(block)) : -1)
                        : s_phys_cblock[k_row];
                    const bool valid = (phys >= 0);
                    const int64_t safe_phys = valid ? phys : 0;
                    const __nv_bfloat16* src =
                        compressed_ptr + safe_phys * D + k_dim_base + c * 8;
                    const uint32_t dst = smem_u32(&smem.stage.k[stage][k_row][swiz_c * 8]);
                    cp_async_cg_16_zfill(dst, src, valid);
                }

                if constexpr (!PERSIST) {
                    // Load queries[BLOCK_M * 4, 32] BF16 (Q_ITERS iterations of 128 threads).
                    #pragma unroll
                    for (int iter = 0; iter < Q_ITERS; ++iter) {
                        const int idx = iter * BLOCK_THREADS + tid;
                        const int q_local = idx >> 2;
                        const int c = idx & 3;
                        const int swiz_c = c ^ ((q_local >> 1) & 3);
                        const int m_local = q_local >> 2;
                        const int head = q_local & 3;
                        const bool valid = (m_local >= sub_start) && (m_local < sub_end);
                        const int64_t safe_q_row = valid
                            ? (static_cast<int64_t>(first_row + m_local) * INDEX_HEADS + head)
                            : 0;
                        const __nv_bfloat16* src =
                            index_q_ptr + safe_q_row * D + k_dim_base + c * 8;
                        const uint32_t dst = smem_u32(&smem.stage.q[stage][q_local][swiz_c * 8]);
                        cp_async_cg_16_zfill(dst, src, valid);
                    }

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

            // Prologue: prefetch K-slice 0 into stage 0.
            issue_slice_async(0, 0);

            #pragma unroll
            for (int ks = 0; ks < K_SLICES; ++ks) {
                const int cur = ks & 1;
                const int nxt = cur ^ 1;

                if (ks + 1 < K_SLICES) {
                    issue_slice_async(ks + 1, nxt);
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();

                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    const int k_chunk_base = kt * 2;

                    // Load A[16, 16] for this warp's 16 key rows via ldmatrix.x4.
                    const int a_row = warp * 16 + (ld_mat & 1) * 8 + ld_row;
                    const int a_c = k_chunk_base + (ld_mat >> 1);
                    const int a_swiz = a_c ^ ((a_row >> 1) & 3);
                    uint32_t a_frag[4];
                    ldmatrix_x4(
                        a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                        smem_u32(&smem.stage.k[cur][a_row][a_swiz * 8])
                    );

                    // Load pairs of B[8, 16] tiles via ldmatrix.x4 and accumulate MMA.
                    #pragma unroll
                    for (int np = 0; np < N_TILES / 2; ++np) {
                        const int b_row = np * 16 + (ld_mat >> 1) * 8 + ld_row;
                        const int b_c = k_chunk_base + (ld_mat & 1);
                        const int b_swiz = b_c ^ ((b_row >> 1) & 3);
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        ldmatrix_x4(
                            b0_0, b1_0, b0_1, b1_1,
                            smem_u32(PERSIST ? &saved_q[ks][b_row][b_swiz * 8]
                                             : &smem.stage.q[cur][b_row][b_swiz * 8])
                        );
                        mma_m16n8k16_bf16(acc[np * 2 + 0], a_frag, b0_0, b1_0);
                        mma_m16n8k16_bf16(acc[np * 2 + 1], a_frag, b0_1, b1_1);
                    }
                }

                // Ensure all warps finish reading stage `cur` before ks + 2 overwrites it.
                if (ks + 2 < K_SLICES) {
                    __syncthreads();
                }
            }

            // Wait for all warps to finish reading smem.stage before aliasing smem.out.
            __syncthreads();

            // Exact pairwise head reduction ((relu(h0) + relu(h1)) + (relu(h2) + relu(h3)))
            // staged into bank-conflict-free transpose tile smem.out[BLOCK_M][72].
            const int key_r0 = warp * 16 + g_id;
            const int key_r1 = key_r0 + 8;
            const int q_half = tid_g >> 1;
            const bool is_head_leader = ((tid_g & 1) == 0);

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const float p0 = fmaxf(acc[nt][0], 0.0f) + fmaxf(acc[nt][1], 0.0f);
                const float s0 = p0 + __shfl_xor_sync(0xffffffffu, p0, 1);
                const float p1 = fmaxf(acc[nt][2], 0.0f) + fmaxf(acc[nt][3], 0.0f);
                const float s1 = p1 + __shfl_xor_sync(0xffffffffu, p1, 1);
                if (is_head_leader) {
                    const int m_local = nt * 2 + q_half;
                    smem.out[m_local][key_r0] = s0;
                    smem.out[m_local][key_r1] = s1;
                }
            }
            __syncthreads();

            // Coalesced 128-byte FP32 global output stores (32 lanes x 2 phases = 64 blocks).
            #pragma unroll
            for (int ri = 0; ri < ROWS_PER_WARP; ++ri) {
                const int m_local = warp * ROWS_PER_WARP + ri;
                if (m_local >= sub_start && m_local < sub_end) {
                    const int32_t vis = s_vis[m_local];
                    const int64_t out_row_base =
                        static_cast<int64_t>(first_row + m_local) * static_cast<int64_t>(scores_stride);
                    const int b0 = block_base + lane;
                    const int b1 = b0 + 32;
                    if (b0 < vis) {
                        store_score<HIST>(scores_ptr + out_row_base + b0, smem.out[m_local][lane],
                                          global_hist_ptr, first_row + m_local, vis);
                    }
                    if (b1 < vis) {
                        store_score<HIST>(scores_ptr + out_row_base + b1, smem.out[m_local][lane + 32],
                                          global_hist_ptr, first_row + m_local, vis);
                    }
                }
            }
        };
        if constexpr (PERSIST) {
            for (int base = first_block; base < sub_max_vis; base += gridDim.y * BLOCK_N) {
                score_tile(base);
                __syncthreads();
            }
        } else {
            score_tile(first_block);
        }

        sub_start = sub_end;
        if (!PERSIST && sub_start < tile_rows) {
            // Drain smem.out reads before the next mixed-request sub-range writes smem.stage.
            __syncthreads();
        }
    }
}

}  // namespace

// Wave D3: Specialized M=1 (single query row, 4 index heads x D = 128) vectorized uint4
// scorer. Eliminates the 87.5% query-row padding overhead of m8 on Layer 48's chained M=1
// draft steps while saturating HBM2e bandwidth via coalesced 16-lane half-warp 256-byte
// compressed_k transactions (8 half-warps x 8 keys = BLOCK_N = 64 keys per CTA).
template <bool PERSIST, bool HIST>
__device__ __forceinline__ void score_m1(
    const __nv_bfloat16* __restrict__ index_q_ptr,
    const __nv_bfloat16* __restrict__ compressed_ptr,
    const int32_t* __restrict__ page_table_ptr,
    int32_t page_table_stride,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ token_request_ptr,
    float* __restrict__ scores_ptr,
    int32_t scores_stride,
    int32_t num_tokens,
    int32_t direct_pages,
    uint32_t* global_hist_ptr
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= num_tokens) {
        return;
    }
    const int first_block = static_cast<int>(blockIdx.y) * BLOCK_N;
    const int32_t pos = positions_ptr[row];
    const int32_t vis = (pos >= 0) ? ((pos + 1) / RATIO) : 0;
    if (first_block >= vis) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;          // 0..7 half-warp index
    const int sub_lane = tid & 15;    // 0..15 -> 8 BF16 elements (16 B uint4) of D = 128
    const uint32_t hw_mask = ((tid & 31) < 16) ? 0x0000FFFFu : 0xFFFF0000u;

    const int32_t req = token_request_ptr[row];
    const int64_t req_page_base =
        static_cast<int64_t>(req) * static_cast<int64_t>(page_table_stride);
    const int64_t first_cblock =
        direct_pages ? (static_cast<int64_t>(page_table_ptr[req_page_base]) * CPAGE) : 0;

    // Load this lane's 8-BF16 slice for all 4 index heads once into FP32 registers.
    float2 q_f[INDEX_HEADS][4];
    const int64_t q_row_base = static_cast<int64_t>(row) * INDEX_HEADS * D + sub_lane * 8;
    #pragma unroll
    for (int h = 0; h < INDEX_HEADS; ++h) {
        const uint4 raw_q = *reinterpret_cast<const uint4*>(
            index_q_ptr + q_row_base + static_cast<int64_t>(h) * D
        );
        q_f[h][0] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_q.x));
        q_f[h][1] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_q.y));
        q_f[h][2] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_q.z));
        q_f[h][3] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_q.w));
    }

    __shared__ alignas(16) float s_out[BLOCK_N];

    auto load_k = [&](int block, bool valid) -> uint4 {
        if (!valid) {
            return make_uint4(0u, 0u, 0u, 0u);
        }
        int64_t phys;
        if (direct_pages) {
            phys = first_cblock + static_cast<int64_t>(block);
        } else {
            const int32_t page = page_table_ptr[req_page_base + (block / CPAGE)];
            phys = static_cast<int64_t>(page) * CPAGE + (block % CPAGE);
        }
        return *reinterpret_cast<const uint4*>(
            compressed_ptr + phys * D + sub_lane * 8
        );
    };

    auto score_k = [&](const uint4& raw_k) -> float {
        const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_k.x));
        const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_k.y));
        const float2 k2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_k.z));
        const float2 k3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_k.w));
        float d[INDEX_HEADS];
        #pragma unroll
        for (int h = 0; h < INDEX_HEADS; ++h) {
            float a = k0.x * q_f[h][0].x;
            a = fmaf(k0.y, q_f[h][0].y, a);
            a = fmaf(k1.x, q_f[h][1].x, a);
            a = fmaf(k1.y, q_f[h][1].y, a);
            a = fmaf(k2.x, q_f[h][2].x, a);
            a = fmaf(k2.y, q_f[h][2].y, a);
            a = fmaf(k3.x, q_f[h][3].x, a);
            a = fmaf(k3.y, q_f[h][3].y, a);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                a += __shfl_xor_sync(hw_mask, a, off);
            }
            d[h] = a;
        }
        return (fmaxf(d[0], 0.0f) + fmaxf(d[1], 0.0f))
             + (fmaxf(d[2], 0.0f) + fmaxf(d[3], 0.0f));
    };

    // Each of the 8 half-warps computes 8 contiguous key blocks in 2-key pipelined pairs.
    auto score_tile = [&](int block_base) {
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int k_idx0 = hw * 8 + pair * 2;
            const int k_idx1 = k_idx0 + 1;
            const int blk0 = block_base + k_idx0;
            const int blk1 = block_base + k_idx1;
            const bool v0 = (blk0 < vis);
            const bool v1 = (blk1 < vis);
            const uint4 raw_k0 = load_k(blk0, v0);
            const uint4 raw_k1 = load_k(blk1, v1);
            const float s0 = score_k(raw_k0);
            const float s1 = score_k(raw_k1);
            if (sub_lane == 0) {
                if (v0) {
                    s_out[k_idx0] = s0;
                }
                if (v1) {
                    s_out[k_idx1] = s1;
                }
            }
        }
        __syncthreads();

        if (tid < BLOCK_N) {
            const int blk = block_base + tid;
            if (blk < vis) {
                const int64_t out_row_base =
                    static_cast<int64_t>(row) * static_cast<int64_t>(scores_stride);
                store_score<HIST>(scores_ptr + out_row_base + blk, s_out[tid], global_hist_ptr, row, vis);
            }
        }
    };
    if constexpr (PERSIST) {
        for (int base = first_block; base < vis; base += gridDim.y * BLOCK_N) {
            score_tile(base);
            __syncthreads();
        }
    } else {
        score_tile(first_block);
    }
}


#define SCORE_PARAMS \
    const __nv_bfloat16* __restrict__ index_q_ptr, const __nv_bfloat16* __restrict__ compressed_ptr, \
    const int32_t* __restrict__ page_table_ptr, int32_t page_table_stride, \
    const int32_t* __restrict__ positions_ptr, const int32_t* __restrict__ token_request_ptr, \
    float* __restrict__ scores_ptr, int32_t scores_stride, int32_t num_tokens, int32_t direct_pages
#define SCORE_ARGS \
    index_q_ptr, compressed_ptr, page_table_ptr, page_table_stride, positions_ptr, \
    token_request_ptr, scores_ptr, scores_stride, num_tokens, direct_pages

template <int ROWS, bool PERSIST, bool HIST>
__device__ __forceinline__ void scores(SCORE_PARAMS, uint32_t* hist) {
    if constexpr (ROWS == 1) {
        score_m1<PERSIST, HIST>(SCORE_ARGS, hist);
    } else {
        qsa_index_scores_tiled_impl<ROWS, PERSIST, HIST>(SCORE_ARGS, hist);
    }
}

#define SCORE_ENTRY(name, rows, residency, persist) \
    extern "C" __global__ __launch_bounds__(128, residency) void name(SCORE_PARAMS) { \
        scores<rows, persist, false>(SCORE_ARGS, nullptr); \
    }
#define HIST_ENTRY(name, rows, residency, persist) \
    extern "C" __global__ __launch_bounds__(128, residency) void name(SCORE_PARAMS, uint32_t* global_hist_ptr) { \
        scores<rows, persist, true>(SCORE_ARGS, global_hist_ptr); \
    }

#ifndef QSA_SCORE_VARIANTS_ONLY
SCORE_ENTRY(qsa_index_scores_m1_cuda, 1, 8, false)
SCORE_ENTRY(qsa_index_scores_m8_cuda, 8, 6, false)
SCORE_ENTRY(qsa_index_scores_m16_cuda, 16, 4, false)
SCORE_ENTRY(qsa_index_scores_m32_cuda, 32, 2, false)
#else
HIST_ENTRY(qsa_index_scores_m1_hist_cuda, 1, 4, false)
HIST_ENTRY(qsa_index_scores_m8_hist_cuda, 8, 4, false)
HIST_ENTRY(qsa_index_scores_m16_hist_cuda, 16, 4, false)
SCORE_ENTRY(qsa_index_scores_m1_persist_cuda, 1, 4, true)
SCORE_ENTRY(qsa_index_scores_m8_persist_cuda, 8, 4, true)
SCORE_ENTRY(qsa_index_scores_m16_persist_cuda, 16, 4, true)
HIST_ENTRY(qsa_index_scores_m1_persist_hist_cuda, 1, 4, true)
HIST_ENTRY(qsa_index_scores_m8_persist_hist_cuda, 8, 4, true)
HIST_ENTRY(qsa_index_scores_m16_persist_hist_cuda, 16, 4, true)
#endif
