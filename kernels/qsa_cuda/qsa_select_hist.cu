// Raw SM80 CUDA 12-bit + 10-bit + 10-bit shared-memory histogram QSA selector
// (Unit P4b, `--qsa-cuda-select`).
//
// Bit-exact replacement for both `qsa_select_kernel` (64-pass 1-bit Triton radix
// in prefill) and the 6-launch `parallel_selector` tree in decode.
//
// Invariant: for each row r = blockIdx.x with position = positions_ptr[r] and
// visible = (position + 1) / 4:
//   - If visible <= 512: output[0..position] = 0..position, output[count..2050] = -1,
//     output[2051] = position + 1.
//   - If visible > 512: output holds the 512 highest-scoring blocks (using the exact
//     float32 -> uint32 ordered key with -0.0 == +0.0 and lowest-block tie-break)
//     expanded to 2048 token indices in strictly ascending order, followed by the
//     open-group causal tail, -1 padding, and count at index 2051.

#include <stdint.h>

namespace {

constexpr int BLOCK_THREADS = 512;
constexpr int NUM_WARPS = BLOCK_THREADS / 32;
constexpr int BLOCK_TOPK = 512;
constexpr int RATIO = 4;
constexpr int SEL_STRIDE = BLOCK_TOPK * RATIO + RATIO;  // 2052
constexpr int WIDTH = SEL_STRIDE - 1;                   // 2051
constexpr int HIST12_BINS = 4096;
constexpr int HIST10_BINS = 1024;
constexpr int CAND_CAP = 3840;
constexpr int MAX_SPLIT_ROWS = 16;
constexpr int SPLIT_META_STRIDE = 4;
constexpr int TIE_SORT_CAP = 4096;

__device__ __forceinline__ void split_chunk_bounds(
    int visible,
    int split,
    int num_splits,
    int& start,
    int& end
) {
    // Round chunk up to a multiple of 4 so every split preserves 16-byte float4 alignment.
    int chunk = (((visible + num_splits - 1) / num_splits) + 3) & ~3;
    start = split * chunk;
    end = start + chunk;
    if (end > visible) {
        end = visible;
    }
}

// In-place ascending parallel bitonic sort over `arr[0..n-1]`, where `n` is a
// power of 2 (2 <= n <= 4096) and all BLOCK_THREADS threads participate uniformly.
__device__ __forceinline__ void bitonic_sort_u32(uint32_t* arr, int n, int tid) {
    const int half_n = n >> 1;
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < half_n; p += BLOCK_THREADS) {
                int low = p & (j - 1);
                int i = ((p - low) << 1) | low;
                int ixj = i | j;
                bool ascending = ((i & k) == 0);
                uint32_t a = arr[i];
                uint32_t b = arr[ixj];
                if (ascending ? (a > b) : (a < b)) {
                    arr[i] = b;
                    arr[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ uint32_t ordered_key(float score) {
    // Matches kernels/qsa/qsa.py:_ordered_key bit-for-bit across all 2^32 f32 values.
    if (score == 0.0f) {
        score = 0.0f;
    }
    uint32_t bits = __float_as_uint(score);
    uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

// Block-wide exclusive prefix sum of a boolean predicate `pred` across 512 threads.
// Returns (exclusive_pos, total_count_in_block).
__device__ __forceinline__ void block_ballot_scan(
    bool pred,
    int warp,
    int lane,
    uint32_t* warp_totals,
    uint32_t* warp_offsets,
    uint32_t* s_total,
    uint32_t& out_pos,
    uint32_t& out_total
) {
    uint32_t mask = __ballot_sync(0xffffffffu, pred);
    uint32_t lane_excl = __popc(mask & ((1u << lane) - 1u));
    uint32_t warp_cnt = __popc(mask);
    if (lane == 0) {
        warp_totals[warp] = warp_cnt;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t v = (lane < NUM_WARPS) ? warp_totals[lane] : 0u;
        uint32_t incl = v;
        #pragma unroll
        for (int offset = 1; offset < NUM_WARPS; offset <<= 1) {
            uint32_t up = __shfl_up_sync(0xffffffffu, incl, offset);
            if (lane >= offset) {
                incl += up;
            }
        }
        if (lane < NUM_WARPS) {
            warp_offsets[lane] = incl - v;
            if (lane == NUM_WARPS - 1) {
                *s_total = incl;
            }
        }
    }
    __syncthreads();
    out_pos = warp_offsets[warp] + lane_excl;
    out_total = *s_total;
}

// Block-wide exclusive prefix sum of a per-thread uint32_t count (0..4) across 512 threads.
// Used by vectorized float4 compaction loops to emit up to 4 surviving candidates per thread
// in strictly ascending index order with 4x fewer barriers than scalar ballot scans.
__device__ __forceinline__ void block_u32_scan(
    uint32_t val,
    int warp,
    int lane,
    uint32_t* warp_totals,
    uint32_t* warp_offsets,
    uint32_t* s_total,
    uint32_t& out_pos,
    uint32_t& out_total
) {
    uint32_t warp_incl = val;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        uint32_t up = __shfl_up_sync(0xffffffffu, warp_incl, offset);
        if (lane >= offset) {
            warp_incl += up;
        }
    }
    if (lane == 31) {
        warp_totals[warp] = warp_incl;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t v = (lane < NUM_WARPS) ? warp_totals[lane] : 0u;
        uint32_t incl = v;
        #pragma unroll
        for (int offset = 1; offset < NUM_WARPS; offset <<= 1) {
            uint32_t up = __shfl_up_sync(0xffffffffu, incl, offset);
            if (lane >= offset) {
                incl += up;
            }
        }
        if (lane < NUM_WARPS) {
            warp_offsets[lane] = incl - v;
            if (lane == NUM_WARPS - 1) {
                *s_total = incl;
            }
        }
    }
    __syncthreads();
    out_pos = warp_offsets[warp] + (warp_incl - val);
    out_total = *s_total;
}

// Descending prefix sum over `hist[0..BINS-1]` (BINS must be a multiple of 512)
// to find the largest bin `b` whose cumulative count from `BINS-1` down to `b`
// reaches `target` (1 <= target <= sum(hist)).
// Writes `found_bin = b` and `found_greater = sum_{j > b} hist[j]`.
template <int BINS>
__device__ __forceinline__ void find_descending_bin(
    const uint32_t* hist,
    uint32_t target,
    int tid,
    int warp,
    int lane,
    uint32_t* warp_totals,
    uint32_t* warp_offsets,
    uint32_t* s_found_bin,
    uint32_t* s_found_greater
) {
    constexpr int PER_THREAD = BINS / BLOCK_THREADS;
    uint32_t my_sum = 0u;
    #pragma unroll
    for (int k = 0; k < PER_THREAD; ++k) {
        uint32_t bin = (BINS - 1) - (tid * PER_THREAD + k);
        my_sum += hist[bin];
    }
    uint32_t warp_incl = my_sum;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        uint32_t up = __shfl_up_sync(0xffffffffu, warp_incl, offset);
        if (lane >= offset) {
            warp_incl += up;
        }
    }
    if (lane == 31) {
        warp_totals[warp] = warp_incl;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t v = (lane < NUM_WARPS) ? warp_totals[lane] : 0u;
        uint32_t incl = v;
        #pragma unroll
        for (int offset = 1; offset < NUM_WARPS; offset <<= 1) {
            uint32_t up = __shfl_up_sync(0xffffffffu, incl, offset);
            if (lane >= offset) {
                incl += up;
            }
        }
        if (lane < NUM_WARPS) {
            warp_offsets[lane] = incl - v;
        }
    }
    __syncthreads();
    uint32_t excl = warp_offsets[warp] + (warp_incl - my_sum);
    uint32_t incl = excl + my_sum;
    if (excl < target && incl >= target) {
        uint32_t acc = excl;
        #pragma unroll
        for (int k = 0; k < PER_THREAD; ++k) {
            uint32_t bin = (BINS - 1) - (tid * PER_THREAD + k);
            uint32_t c = hist[bin];
            if (acc + c >= target) {
                *s_found_bin = bin;
                *s_found_greater = acc;
                break;
            }
            acc += c;
        }
    }
    __syncthreads();
}

}  // namespace

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 2) void qsa_select_hist_cuda(
    const float* __restrict__ scores_ptr,
    int scores_stride,
    const int* __restrict__ positions_ptr,
    int* __restrict__ selection_ptr
) {
    // 47,296 bytes static shared memory (< 48 KiB default SM80 limit, 2 CTAs/SM).
    __shared__ uint32_t hist[HIST12_BINS];
    __shared__ uint32_t cand_keys[CAND_CAP];
    __shared__ int32_t cand_idx[CAND_CAP];
    __shared__ uint32_t warp_totals[NUM_WARPS];
    __shared__ uint32_t warp_offsets[NUM_WARPS];
    __shared__ uint32_t s_total;
    __shared__ uint32_t s_found_bin;
    __shared__ uint32_t s_found_greater;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int position = positions_ptr[row];
    const int visible = (position + 1) / RATIO;
    int* __restrict__ output = selection_ptr + static_cast<size_t>(row) * SEL_STRIDE;

    // Fast path: every visible block fits inside the 512-block budget.
    if (visible <= BLOCK_TOPK) {
        const int count = position + 1;
        for (int col = tid; col < WIDTH; col += BLOCK_THREADS) {
            output[col] = (col < count) ? col : -1;
        }
        if (tid == 0) {
            output[WIDTH] = count;
        }
        return;
    }

    const float* __restrict__ row_scores =
        scores_ptr + static_cast<size_t>(row) * static_cast<size_t>(scores_stride);

    // -------------------------------------------------------------------------
    // Pass 1: 12-bit top histogram over all `visible` scores (vectorized float4).
    // -------------------------------------------------------------------------
    #pragma unroll
    for (int i = tid; i < HIST12_BINS; i += BLOCK_THREADS) {
        hist[i] = 0u;
    }
    __syncthreads();

    const bool f4_aligned = (reinterpret_cast<uintptr_t>(row_scores) & 15u) == 0u;
    const int vec_count = f4_aligned ? (visible >> 2) : 0;
    const float4* __restrict__ row_scores_f4 = reinterpret_cast<const float4*>(row_scores);
    if (f4_aligned) {
        for (int v = tid; v < vec_count; v += BLOCK_THREADS) {
            float4 vals = row_scores_f4[v];
            atomicAdd(&hist[ordered_key(vals.x) >> 20], 1u);
            atomicAdd(&hist[ordered_key(vals.y) >> 20], 1u);
            atomicAdd(&hist[ordered_key(vals.z) >> 20], 1u);
            atomicAdd(&hist[ordered_key(vals.w) >> 20], 1u);
        }
        const int tail_idx = (vec_count << 2) + tid;
        if (tail_idx < visible) {
            atomicAdd(&hist[ordered_key(row_scores[tail_idx]) >> 20], 1u);
        }
    } else {
        for (int idx = tid; idx < visible; idx += BLOCK_THREADS) {
            atomicAdd(&hist[ordered_key(row_scores[idx]) >> 20], 1u);
        }
    }
    __syncthreads();

    find_descending_bin<HIST12_BINS>(
        hist,
        static_cast<uint32_t>(BLOCK_TOPK),
        tid,
        warp,
        lane,
        warp_totals,
        warp_offsets,
        &s_found_bin,
        &s_found_greater
    );
    const uint32_t b1 = s_found_bin;
    const uint32_t greater_b1 = s_found_greater;
    const uint32_t cand_total = greater_b1 + hist[b1];
    // Ensure every thread has read `hist[b1]` before either branch zeroes `hist`.
    __syncthreads();

    uint32_t threshold = 0u;
    uint32_t ties_needed = 0u;

    if (cand_total <= static_cast<uint32_t>(CAND_CAP)) {
        // ---------------------------------------------------------------------
        // Fast path (99.999% of rows): compact all blocks with (key >> 20) >= b1
        // into smem in strictly ascending index order, refine exact 32-bit cutoff
        // purely in smem, and emit directly from smem (only 2 global passes total).
        // ---------------------------------------------------------------------
        uint32_t written = 0u;
        if (f4_aligned) {
            for (int vbase = 0; vbase < vec_count; vbase += BLOCK_THREADS) {
                const int v = vbase + tid;
                uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                bool keep0 = false, keep1 = false, keep2 = false, keep3 = false;
                if (v < vec_count) {
                    const float4 vals = row_scores_f4[v];
                    k0 = ordered_key(vals.x);
                    k1 = ordered_key(vals.y);
                    k2 = ordered_key(vals.z);
                    k3 = ordered_key(vals.w);
                    keep0 = (k0 >> 20) >= b1;
                    keep1 = (k1 >> 20) >= b1;
                    keep2 = (k2 >> 20) >= b1;
                    keep3 = (k3 >> 20) >= b1;
                }
                const uint32_t my_cnt = static_cast<uint32_t>(keep0)
                    + static_cast<uint32_t>(keep1)
                    + static_cast<uint32_t>(keep2)
                    + static_cast<uint32_t>(keep3);
                uint32_t pos = 0u;
                uint32_t chunk_cnt = 0u;
                block_u32_scan(
                    my_cnt, warp, lane, warp_totals, warp_offsets, &s_total, pos, chunk_cnt
                );
                if (my_cnt != 0u) {
                    const int idx0 = v << 2;
                    uint32_t p = written + pos;
                    if (keep0) {
                        cand_keys[p] = k0;
                        cand_idx[p] = idx0;
                        ++p;
                    }
                    if (keep1) {
                        cand_keys[p] = k1;
                        cand_idx[p] = idx0 + 1;
                        ++p;
                    }
                    if (keep2) {
                        cand_keys[p] = k2;
                        cand_idx[p] = idx0 + 2;
                        ++p;
                    }
                    if (keep3) {
                        cand_keys[p] = k3;
                        cand_idx[p] = idx0 + 3;
                    }
                }
                written += chunk_cnt;
            }
            const int tail_base = vec_count << 2;
            if (tail_base < visible) {
                const int idx = tail_base + tid;
                uint32_t key = 0u;
                bool keep = false;
                if (idx < visible) {
                    key = ordered_key(row_scores[idx]);
                    keep = (key >> 20) >= b1;
                }
                uint32_t pos = 0u;
                uint32_t chunk_cnt = 0u;
                block_ballot_scan(
                    keep, warp, lane, warp_totals, warp_offsets, &s_total, pos, chunk_cnt
                );
                if (keep) {
                    cand_keys[written + pos] = key;
                    cand_idx[written + pos] = idx;
                }
                written += chunk_cnt;
            }
        } else {
            for (int base = 0; base < visible; base += BLOCK_THREADS) {
                int idx = base + tid;
                uint32_t key = 0u;
                bool keep = false;
                if (idx < visible) {
                    key = ordered_key(row_scores[idx]);
                    keep = (key >> 20) >= b1;
                }
                uint32_t pos = 0u;
                uint32_t chunk_cnt = 0u;
                block_ballot_scan(
                    keep, warp, lane, warp_totals, warp_offsets, &s_total, pos, chunk_cnt
                );
                if (keep) {
                    cand_keys[written + pos] = key;
                    cand_idx[written + pos] = idx;
                }
                written += chunk_cnt;
            }
        }
        __syncthreads();

        // Smem 10-bit histogram on bits [19..10] within bucket b1.
        for (int i = tid; i < HIST10_BINS; i += BLOCK_THREADS) {
            hist[i] = 0u;
        }
        __syncthreads();
        for (uint32_t i = static_cast<uint32_t>(tid); i < written; i += BLOCK_THREADS) {
            uint32_t k = cand_keys[i];
            if ((k >> 20) == b1) {
                atomicAdd(&hist[(k >> 10) & 0x3FFu], 1u);
            }
        }
        __syncthreads();
        find_descending_bin<HIST10_BINS>(
            hist,
            static_cast<uint32_t>(BLOCK_TOPK) - greater_b1,
            tid,
            warp,
            lane,
            warp_totals,
            warp_offsets,
            &s_found_bin,
            &s_found_greater
        );
        const uint32_t b2 = s_found_bin;
        const uint32_t greater_12 = greater_b1 + s_found_greater;

        // Smem 10-bit histogram on bits [9..0] within (b1, b2).
        for (int i = tid; i < HIST10_BINS; i += BLOCK_THREADS) {
            hist[i] = 0u;
        }
        __syncthreads();
        const uint32_t prefix22 = (b1 << 10) | b2;
        for (uint32_t i = static_cast<uint32_t>(tid); i < written; i += BLOCK_THREADS) {
            uint32_t k = cand_keys[i];
            if ((k >> 10) == prefix22) {
                atomicAdd(&hist[k & 0x3FFu], 1u);
            }
        }
        __syncthreads();
        find_descending_bin<HIST10_BINS>(
            hist,
            static_cast<uint32_t>(BLOCK_TOPK) - greater_12,
            tid,
            warp,
            lane,
            warp_totals,
            warp_offsets,
            &s_found_bin,
            &s_found_greater
        );
        const uint32_t b3 = s_found_bin;
        const uint32_t greater_all = greater_12 + s_found_greater;
        threshold = (b1 << 20) | (b2 << 10) | b3;
        ties_needed = static_cast<uint32_t>(BLOCK_TOPK) - greater_all;

        // Emit directly from strictly-ascending smem candidates (128-bit int4 stores).
        uint32_t emitted = 0u;
        uint32_t ties_seen = 0u;
        int4* __restrict__ output_i4 = reinterpret_cast<int4*>(output);
        for (uint32_t base = 0u; base < written; base += BLOCK_THREADS) {
            uint32_t i = base + static_cast<uint32_t>(tid);
            bool valid = i < written;
            uint32_t k = valid ? cand_keys[i] : 0u;
            bool is_gt = valid && (k > threshold);
            bool is_eq = valid && (k == threshold);

            uint32_t eq_pos = 0u;
            uint32_t eq_cnt = 0u;
            block_ballot_scan(
                is_eq, warp, lane, warp_totals, warp_offsets, &s_total, eq_pos, eq_cnt
            );
            bool take = is_gt || (is_eq && (ties_seen + eq_pos) < ties_needed);
            ties_seen += eq_cnt;

            uint32_t dest_pos = 0u;
            uint32_t take_cnt = 0u;
            block_ballot_scan(
                take, warp, lane, warp_totals, warp_offsets, &s_total, dest_pos, take_cnt
            );
            uint32_t dest = emitted + dest_pos;
            if (take && dest < static_cast<uint32_t>(BLOCK_TOPK)) {
                int tok = cand_idx[i] * RATIO;
                output_i4[dest] = make_int4(tok, tok + 1, tok + 2, tok + 3);
            }
            emitted += take_cnt;
            if (emitted >= static_cast<uint32_t>(BLOCK_TOPK)) {
                break;
            }
        }
    } else {
        // ---------------------------------------------------------------------
        // Exact fallback for massive ties (> 3840 blocks in bucket b1):
        // two 10-bit global histogram passes + one ascending emit pass (4 total).
        // ---------------------------------------------------------------------
        for (int i = tid; i < HIST10_BINS; i += BLOCK_THREADS) {
            hist[i] = 0u;
        }
        __syncthreads();
        if (f4_aligned) {
            for (int v = tid; v < vec_count; v += BLOCK_THREADS) {
                float4 vals = row_scores_f4[v];
                uint32_t k0 = ordered_key(vals.x);
                uint32_t k1 = ordered_key(vals.y);
                uint32_t k2 = ordered_key(vals.z);
                uint32_t k3 = ordered_key(vals.w);
                if ((k0 >> 20) == b1) atomicAdd(&hist[(k0 >> 10) & 0x3FFu], 1u);
                if ((k1 >> 20) == b1) atomicAdd(&hist[(k1 >> 10) & 0x3FFu], 1u);
                if ((k2 >> 20) == b1) atomicAdd(&hist[(k2 >> 10) & 0x3FFu], 1u);
                if ((k3 >> 20) == b1) atomicAdd(&hist[(k3 >> 10) & 0x3FFu], 1u);
            }
            const int tail_idx = (vec_count << 2) + tid;
            if (tail_idx < visible) {
                uint32_t k = ordered_key(row_scores[tail_idx]);
                if ((k >> 20) == b1) atomicAdd(&hist[(k >> 10) & 0x3FFu], 1u);
            }
        } else {
            for (int idx = tid; idx < visible; idx += BLOCK_THREADS) {
                uint32_t k = ordered_key(row_scores[idx]);
                if ((k >> 20) == b1) atomicAdd(&hist[(k >> 10) & 0x3FFu], 1u);
            }
        }
        __syncthreads();
        find_descending_bin<HIST10_BINS>(
            hist,
            static_cast<uint32_t>(BLOCK_TOPK) - greater_b1,
            tid,
            warp,
            lane,
            warp_totals,
            warp_offsets,
            &s_found_bin,
            &s_found_greater
        );
        const uint32_t b2 = s_found_bin;
        const uint32_t greater_12 = greater_b1 + s_found_greater;

        for (int i = tid; i < HIST10_BINS; i += BLOCK_THREADS) {
            hist[i] = 0u;
        }
        __syncthreads();
        const uint32_t prefix22 = (b1 << 10) | b2;
        if (f4_aligned) {
            for (int v = tid; v < vec_count; v += BLOCK_THREADS) {
                float4 vals = row_scores_f4[v];
                uint32_t k0 = ordered_key(vals.x);
                uint32_t k1 = ordered_key(vals.y);
                uint32_t k2 = ordered_key(vals.z);
                uint32_t k3 = ordered_key(vals.w);
                if ((k0 >> 10) == prefix22) atomicAdd(&hist[k0 & 0x3FFu], 1u);
                if ((k1 >> 10) == prefix22) atomicAdd(&hist[k1 & 0x3FFu], 1u);
                if ((k2 >> 10) == prefix22) atomicAdd(&hist[k2 & 0x3FFu], 1u);
                if ((k3 >> 10) == prefix22) atomicAdd(&hist[k3 & 0x3FFu], 1u);
            }
            const int tail_idx = (vec_count << 2) + tid;
            if (tail_idx < visible) {
                uint32_t k = ordered_key(row_scores[tail_idx]);
                if ((k >> 10) == prefix22) atomicAdd(&hist[k & 0x3FFu], 1u);
            }
        } else {
            for (int idx = tid; idx < visible; idx += BLOCK_THREADS) {
                uint32_t k = ordered_key(row_scores[idx]);
                if ((k >> 10) == prefix22) atomicAdd(&hist[k & 0x3FFu], 1u);
            }
        }
        __syncthreads();
        find_descending_bin<HIST10_BINS>(
            hist,
            static_cast<uint32_t>(BLOCK_TOPK) - greater_12,
            tid,
            warp,
            lane,
            warp_totals,
            warp_offsets,
            &s_found_bin,
            &s_found_greater
        );
        const uint32_t b3 = s_found_bin;
        const uint32_t greater_all = greater_12 + s_found_greater;
        threshold = (b1 << 20) | (b2 << 10) | b3;
        ties_needed = static_cast<uint32_t>(BLOCK_TOPK) - greater_all;

        uint32_t emitted = 0u;
        uint32_t ties_seen = 0u;
        int4* __restrict__ output_i4 = reinterpret_cast<int4*>(output);
        for (int base = 0; base < visible; base += BLOCK_THREADS) {
            int idx = base + tid;
            bool valid = idx < visible;
            uint32_t k = valid ? ordered_key(row_scores[idx]) : 0u;
            bool is_gt = valid && (k > threshold);
            bool is_eq = valid && (k == threshold);

            uint32_t eq_pos = 0u;
            uint32_t eq_cnt = 0u;
            block_ballot_scan(
                is_eq, warp, lane, warp_totals, warp_offsets, &s_total, eq_pos, eq_cnt
            );
            bool take = is_gt || (is_eq && (ties_seen + eq_pos) < ties_needed);
            ties_seen += eq_cnt;

            uint32_t dest_pos = 0u;
            uint32_t take_cnt = 0u;
            block_ballot_scan(
                take, warp, lane, warp_totals, warp_offsets, &s_total, dest_pos, take_cnt
            );
            uint32_t dest = emitted + dest_pos;
            if (take && dest < static_cast<uint32_t>(BLOCK_TOPK)) {
                int tok = idx * RATIO;
                output_i4[dest] = make_int4(tok, tok + 1, tok + 2, tok + 3);
            }
            emitted += take_cnt;
            if (emitted >= static_cast<uint32_t>(BLOCK_TOPK)) {
                break;
            }
        }
    }

    // Open-group causal tail + -1 padding + valid count.
    const int tail_start = visible * RATIO;
    const int count = BLOCK_TOPK * RATIO + (position + 1) - tail_start;
    if (tid < RATIO) {
        const int col = BLOCK_TOPK * RATIO + tid;
        if (col < WIDTH) {
            output[col] = (col < count) ? (tail_start + tid) : -1;
        }
    }
    if (tid == 0) {
        output[WIDTH] = count;
    }
}

// =============================================================================
// Wave Q31 (`--qsa-cuda-select-split`): 4-kernel multi-CTA split-block selector
// for M <= 16 && scores_tokens >= 8192. Saturates all SMs across S splits per
// row while remaining 100% bit-exact with `qsa_select_hist_cuda` and self-zeroing
// `global_hist` inside Kernel 2 (zero `cuMemset` inside CUDA graphs).
// =============================================================================

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 2) void qsa_select_split_hist_cuda(
    const float* __restrict__ scores_ptr,
    int scores_stride,
    const int* __restrict__ positions_ptr,
    uint32_t* __restrict__ global_hist_ptr
) {
    // 16,384 bytes static shared memory (< 48 KiB).
    __shared__ uint32_t hist[HIST12_BINS];

    const int row = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int num_splits = static_cast<int>(gridDim.y);
    const int tid = static_cast<int>(threadIdx.x);

    const int position = positions_ptr[row];
    const int visible = (position + 1) / RATIO;
    if (visible <= BLOCK_TOPK) {
        return;
    }

    int start = 0;
    int end = 0;
    split_chunk_bounds(visible, split, num_splits, start, end);
    if (start >= end) {
        return;
    }

    #pragma unroll
    for (int i = tid; i < HIST12_BINS; i += BLOCK_THREADS) {
        hist[i] = 0u;
    }
    __syncthreads();

    const float* __restrict__ row_scores =
        scores_ptr + static_cast<size_t>(row) * static_cast<size_t>(scores_stride);
    const float* __restrict__ chunk_scores = row_scores + start;
    const int chunk_len = end - start;
    const bool f4_aligned = (reinterpret_cast<uintptr_t>(chunk_scores) & 15u) == 0u;
    if (f4_aligned) {
        const int vec_count = chunk_len >> 2;
        const float4* __restrict__ chunk_f4 = reinterpret_cast<const float4*>(chunk_scores);
        for (int v = tid; v < vec_count; v += BLOCK_THREADS) {
            float4 vals = chunk_f4[v];
            atomicAdd(&hist[ordered_key(vals.x) >> 20], 1u);
            atomicAdd(&hist[ordered_key(vals.y) >> 20], 1u);
            atomicAdd(&hist[ordered_key(vals.z) >> 20], 1u);
            atomicAdd(&hist[ordered_key(vals.w) >> 20], 1u);
        }
        const int tail_idx = (vec_count << 2) + tid;
        if (tail_idx < chunk_len) {
            atomicAdd(&hist[ordered_key(chunk_scores[tail_idx]) >> 20], 1u);
        }
    } else {
        for (int i = tid; i < chunk_len; i += BLOCK_THREADS) {
            atomicAdd(&hist[ordered_key(chunk_scores[i]) >> 20], 1u);
        }
    }
    __syncthreads();

    uint32_t* __restrict__ row_ghist =
        global_hist_ptr + static_cast<size_t>(row) * HIST12_BINS;
    #pragma unroll
    for (int i = tid; i < HIST12_BINS; i += BLOCK_THREADS) {
        uint32_t c = hist[i];
        if (c != 0u) {
            atomicAdd(&row_ghist[i], c);
        }
    }
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 2) void qsa_select_split_thresh_cuda(
    const int* __restrict__ positions_ptr,
    uint32_t* __restrict__ global_hist_ptr,
    uint32_t* __restrict__ meta_ptr
) {
    // 16,520 bytes static shared memory (< 48 KiB).
    __shared__ uint32_t hist[HIST12_BINS];
    __shared__ uint32_t warp_totals[NUM_WARPS];
    __shared__ uint32_t warp_offsets[NUM_WARPS];
    __shared__ uint32_t s_found_bin;
    __shared__ uint32_t s_found_greater;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int position = positions_ptr[row];
    const int visible = (position + 1) / RATIO;
    uint32_t* __restrict__ row_meta =
        meta_ptr + static_cast<size_t>(row) * SPLIT_META_STRIDE;

    if (visible <= BLOCK_TOPK) {
        if (tid == 0) {
            row_meta[0] = 0u;
            row_meta[1] = 0u;
            row_meta[2] = 0u;
            row_meta[3] = 0u;
        }
        return;
    }

    uint32_t* __restrict__ row_ghist =
        global_hist_ptr + static_cast<size_t>(row) * HIST12_BINS;
    #pragma unroll
    for (int i = tid; i < HIST12_BINS; i += BLOCK_THREADS) {
        uint32_t v = row_ghist[i];
        hist[i] = v;
        if (v != 0u) {
            row_ghist[i] = 0u;
        }
    }
    __syncthreads();

    find_descending_bin<HIST12_BINS>(
        hist,
        static_cast<uint32_t>(BLOCK_TOPK),
        tid,
        warp,
        lane,
        warp_totals,
        warp_offsets,
        &s_found_bin,
        &s_found_greater
    );

    if (tid == 0) {
        const uint32_t b1 = s_found_bin;
        const uint32_t greater_b1 = s_found_greater;
        const uint32_t cand_total = greater_b1 + hist[b1];
        row_meta[0] = b1;
        row_meta[1] = greater_b1;
        row_meta[2] = cand_total;
        row_meta[3] = 0u;
    }
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 2) void qsa_select_split_compact_cuda(
    const float* __restrict__ scores_ptr,
    int scores_stride,
    const int* __restrict__ positions_ptr,
    uint32_t* __restrict__ meta_ptr,
    uint32_t* __restrict__ cand_keys_ptr,
    int32_t* __restrict__ cand_idx_ptr
) {
    // 30,856 bytes static shared memory (< 48 KiB, 2 CTAs/SM).
    __shared__ uint32_t local_keys[CAND_CAP];
    __shared__ int32_t local_idx[CAND_CAP];
    __shared__ uint32_t warp_totals[NUM_WARPS];
    __shared__ uint32_t warp_offsets[NUM_WARPS];
    __shared__ uint32_t s_total;
    __shared__ uint32_t s_base;

    const int row = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int num_splits = static_cast<int>(gridDim.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int position = positions_ptr[row];
    const int visible = (position + 1) / RATIO;
    if (visible <= BLOCK_TOPK) {
        return;
    }

    uint32_t* __restrict__ row_meta =
        meta_ptr + static_cast<size_t>(row) * SPLIT_META_STRIDE;
    const uint32_t cand_total = row_meta[2];
    if (cand_total > static_cast<uint32_t>(CAND_CAP)) {
        return;
    }
    const uint32_t b1 = row_meta[0];

    int start = 0;
    int end = 0;
    split_chunk_bounds(visible, split, num_splits, start, end);
    if (start >= end) {
        return;
    }

    const float* __restrict__ row_scores =
        scores_ptr + static_cast<size_t>(row) * static_cast<size_t>(scores_stride);
    const float* __restrict__ chunk_scores = row_scores + start;
    const int chunk_len = end - start;
    const bool f4_aligned = (reinterpret_cast<uintptr_t>(chunk_scores) & 15u) == 0u;
    uint32_t local_cnt = 0u;
    if (f4_aligned) {
        const int vec_count = chunk_len >> 2;
        const float4* __restrict__ chunk_f4 = reinterpret_cast<const float4*>(chunk_scores);
        for (int vbase = 0; vbase < vec_count; vbase += BLOCK_THREADS) {
            const int v = vbase + tid;
            uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            bool keep0 = false, keep1 = false, keep2 = false, keep3 = false;
            if (v < vec_count) {
                const float4 vals = chunk_f4[v];
                k0 = ordered_key(vals.x);
                k1 = ordered_key(vals.y);
                k2 = ordered_key(vals.z);
                k3 = ordered_key(vals.w);
                keep0 = (k0 >> 20) >= b1;
                keep1 = (k1 >> 20) >= b1;
                keep2 = (k2 >> 20) >= b1;
                keep3 = (k3 >> 20) >= b1;
            }
            const uint32_t my_cnt = static_cast<uint32_t>(keep0)
                + static_cast<uint32_t>(keep1)
                + static_cast<uint32_t>(keep2)
                + static_cast<uint32_t>(keep3);
            uint32_t pos = 0u;
            uint32_t chunk_cnt = 0u;
            block_u32_scan(
                my_cnt, warp, lane, warp_totals, warp_offsets, &s_total, pos, chunk_cnt
            );
            if (my_cnt != 0u) {
                const int idx0 = start + (v << 2);
                uint32_t p = local_cnt + pos;
                if (keep0) {
                    local_keys[p] = k0;
                    local_idx[p] = idx0;
                    ++p;
                }
                if (keep1) {
                    local_keys[p] = k1;
                    local_idx[p] = idx0 + 1;
                    ++p;
                }
                if (keep2) {
                    local_keys[p] = k2;
                    local_idx[p] = idx0 + 2;
                    ++p;
                }
                if (keep3) {
                    local_keys[p] = k3;
                    local_idx[p] = idx0 + 3;
                }
            }
            local_cnt += chunk_cnt;
        }
        const int tail_base = vec_count << 2;
        if (tail_base < chunk_len) {
            const int tail_off = tail_base + tid;
            uint32_t key = 0u;
            bool keep = false;
            if (tail_off < chunk_len) {
                key = ordered_key(chunk_scores[tail_off]);
                keep = (key >> 20) >= b1;
            }
            uint32_t pos = 0u;
            uint32_t chunk_cnt = 0u;
            block_ballot_scan(
                keep, warp, lane, warp_totals, warp_offsets, &s_total, pos, chunk_cnt
            );
            if (keep) {
                local_keys[local_cnt + pos] = key;
                local_idx[local_cnt + pos] = start + tail_off;
            }
            local_cnt += chunk_cnt;
        }
    } else {
        for (int base = start; base < end; base += BLOCK_THREADS) {
            int idx = base + tid;
            uint32_t key = 0u;
            bool keep = false;
            if (idx < end) {
                key = ordered_key(row_scores[idx]);
                keep = (key >> 20) >= b1;
            }
            uint32_t pos = 0u;
            uint32_t chunk_cnt = 0u;
            block_ballot_scan(
                keep, warp, lane, warp_totals, warp_offsets, &s_total, pos, chunk_cnt
            );
            if (keep) {
                local_keys[local_cnt + pos] = key;
                local_idx[local_cnt + pos] = idx;
            }
            local_cnt += chunk_cnt;
        }
    }

    if (local_cnt == 0u) {
        return;
    }

    if (tid == 0) {
        s_base = atomicAdd(&row_meta[3], local_cnt);
    }
    __syncthreads();

    const uint32_t gbase = s_base;
    uint32_t* __restrict__ out_keys =
        cand_keys_ptr + static_cast<size_t>(row) * CAND_CAP;
    int32_t* __restrict__ out_idx =
        cand_idx_ptr + static_cast<size_t>(row) * CAND_CAP;
    for (uint32_t i = static_cast<uint32_t>(tid); i < local_cnt; i += BLOCK_THREADS) {
        out_keys[gbase + i] = local_keys[i];
        out_idx[gbase + i] = local_idx[i];
    }
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 2) void qsa_select_split_finalize_cuda(
    const float* __restrict__ scores_ptr,
    int scores_stride,
    const int* __restrict__ positions_ptr,
    const uint32_t* __restrict__ meta_ptr,
    const uint32_t* __restrict__ cand_keys_ptr,
    const int32_t* __restrict__ cand_idx_ptr,
    int* __restrict__ selection_ptr
) {
    // 38,028 bytes static shared memory (< 48 KiB default SM80 limit, 2 CTAs/SM).
    __shared__ uint32_t hist[HIST10_BINS];
    // Holds `cand_keys[0..written)` during b2/b3/Step 1, then reused in-place as
    // `tie_idx[0..pow2)` during Step 2 bitonic tie-break sort.
    __shared__ uint32_t cand_keys[TIE_SORT_CAP];
    __shared__ int32_t cand_idx[CAND_CAP];
    __shared__ uint32_t win_idx[BLOCK_TOPK];
    __shared__ uint32_t warp_totals[NUM_WARPS];
    __shared__ uint32_t warp_offsets[NUM_WARPS];
    __shared__ uint32_t s_total;
    __shared__ uint32_t s_found_bin;
    __shared__ uint32_t s_found_greater;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int position = positions_ptr[row];
    const int visible = (position + 1) / RATIO;
    int* __restrict__ output = selection_ptr + static_cast<size_t>(row) * SEL_STRIDE;

    // Fast path: every visible block fits inside the 512-block budget.
    if (visible <= BLOCK_TOPK) {
        const int count = position + 1;
        for (int col = tid; col < WIDTH; col += BLOCK_THREADS) {
            output[col] = (col < count) ? col : -1;
        }
        if (tid == 0) {
            output[WIDTH] = count;
        }
        return;
    }

    const uint32_t* __restrict__ row_meta =
        meta_ptr + static_cast<size_t>(row) * SPLIT_META_STRIDE;
    const uint32_t b1 = row_meta[0];
    const uint32_t greater_b1 = row_meta[1];
    const uint32_t cand_total = row_meta[2];
    const uint32_t written = row_meta[3];

    if (cand_total <= static_cast<uint32_t>(CAND_CAP)) {
        const uint32_t* __restrict__ g_keys =
            cand_keys_ptr + static_cast<size_t>(row) * CAND_CAP;
        const int32_t* __restrict__ g_idx =
            cand_idx_ptr + static_cast<size_t>(row) * CAND_CAP;
        for (uint32_t i = static_cast<uint32_t>(tid); i < written; i += BLOCK_THREADS) {
            cand_keys[i] = g_keys[i];
            cand_idx[i] = g_idx[i];
        }
        for (int i = tid; i < HIST10_BINS; i += BLOCK_THREADS) {
            hist[i] = 0u;
        }
        __syncthreads();

        // Smem 10-bit histogram on bits [19..10] within bucket b1.
        for (uint32_t i = static_cast<uint32_t>(tid); i < written; i += BLOCK_THREADS) {
            uint32_t k = cand_keys[i];
            if ((k >> 20) == b1) {
                atomicAdd(&hist[(k >> 10) & 0x3FFu], 1u);
            }
        }
        __syncthreads();
        find_descending_bin<HIST10_BINS>(
            hist,
            static_cast<uint32_t>(BLOCK_TOPK) - greater_b1,
            tid,
            warp,
            lane,
            warp_totals,
            warp_offsets,
            &s_found_bin,
            &s_found_greater
        );
        const uint32_t b2 = s_found_bin;
        const uint32_t greater_12 = greater_b1 + s_found_greater;

        // Smem 10-bit histogram on bits [9..0] within (b1, b2).
        for (int i = tid; i < HIST10_BINS; i += BLOCK_THREADS) {
            hist[i] = 0u;
        }
        __syncthreads();
        const uint32_t prefix22 = (b1 << 10) | b2;
        for (uint32_t i = static_cast<uint32_t>(tid); i < written; i += BLOCK_THREADS) {
            uint32_t k = cand_keys[i];
            if ((k >> 10) == prefix22) {
                atomicAdd(&hist[k & 0x3FFu], 1u);
            }
        }
        __syncthreads();
        find_descending_bin<HIST10_BINS>(
            hist,
            static_cast<uint32_t>(BLOCK_TOPK) - greater_12,
            tid,
            warp,
            lane,
            warp_totals,
            warp_offsets,
            &s_found_bin,
            &s_found_greater
        );
        const uint32_t b3 = s_found_bin;
        const uint32_t greater_all = greater_12 + s_found_greater;
        const uint32_t threshold = (b1 << 20) | (b2 << 10) | b3;
        const uint32_t ties_needed = static_cast<uint32_t>(BLOCK_TOPK) - greater_all;

        // Step 1: Compact all strictly-greater candidates into win_idx[0..gt_cnt).
        uint32_t gt_cnt = 0u;
        for (uint32_t base = 0u; base < written; base += BLOCK_THREADS) {
            uint32_t i = base + static_cast<uint32_t>(tid);
            bool is_gt = (i < written) && (cand_keys[i] > threshold);
            uint32_t pos = 0u;
            uint32_t cnt = 0u;
            block_ballot_scan(
                is_gt, warp, lane, warp_totals, warp_offsets, &s_total, pos, cnt
            );
            if (is_gt && (gt_cnt + pos) < static_cast<uint32_t>(BLOCK_TOPK)) {
                win_idx[gt_cnt + pos] = static_cast<uint32_t>(cand_idx[i]);
            }
            gt_cnt += cnt;
        }
        __syncthreads();

        // Step 2: Exact lowest-block tie-break among unordered split candidates.
        if (ties_needed > 0u) {
            uint32_t tie_cnt = 0u;
            for (uint32_t base = 0u; base < written; base += BLOCK_THREADS) {
                uint32_t i = base + static_cast<uint32_t>(tid);
                bool is_eq = (i < written) && (cand_keys[i] == threshold);
                uint32_t pos = 0u;
                uint32_t cnt = 0u;
                block_ballot_scan(
                    is_eq, warp, lane, warp_totals, warp_offsets, &s_total, pos, cnt
                );
                if (is_eq) {
                    cand_keys[tie_cnt + pos] = static_cast<uint32_t>(cand_idx[i]);
                }
                tie_cnt += cnt;
            }
            __syncthreads();

            if (tie_cnt > 1u) {
                int pow2 = 1;
                while (pow2 < static_cast<int>(tie_cnt)) {
                    pow2 <<= 1;
                }
                for (int i = static_cast<int>(tie_cnt) + tid; i < pow2; i += BLOCK_THREADS) {
                    cand_keys[i] = 0x7FFFFFFFu;
                }
                __syncthreads();
                bitonic_sort_u32(cand_keys, pow2, tid);
            }

            for (uint32_t i = static_cast<uint32_t>(tid); i < ties_needed; i += BLOCK_THREADS) {
                if (gt_cnt + i < static_cast<uint32_t>(BLOCK_TOPK)) {
                    win_idx[gt_cnt + i] = cand_keys[i];
                }
            }
            __syncthreads();
        }

        // Step 3: Sort all 512 winning block indices into strictly ascending order.
        bitonic_sort_u32(win_idx, BLOCK_TOPK, tid);

        // Step 4: Coalesced 128-bit int4 token emission (512 blocks -> 2048 tokens).
        int4* __restrict__ output_i4 = reinterpret_cast<int4*>(output);
        int tok = static_cast<int>(win_idx[tid]) * RATIO;
        output_i4[tid] = make_int4(tok, tok + 1, tok + 2, tok + 3);
    } else {
        // Exact fallback for massive ties (> 3840 blocks in bucket b1):
        // two 10-bit global histogram passes + one ascending emit pass.
        const float* __restrict__ row_scores =
            scores_ptr + static_cast<size_t>(row) * static_cast<size_t>(scores_stride);
        const bool f4_aligned = (reinterpret_cast<uintptr_t>(row_scores) & 15u) == 0u;
        const int vec_count = f4_aligned ? (visible >> 2) : 0;
        const float4* __restrict__ row_scores_f4 = reinterpret_cast<const float4*>(row_scores);

        for (int i = tid; i < HIST10_BINS; i += BLOCK_THREADS) {
            hist[i] = 0u;
        }
        __syncthreads();
        if (f4_aligned) {
            for (int v = tid; v < vec_count; v += BLOCK_THREADS) {
                float4 vals = row_scores_f4[v];
                uint32_t k0 = ordered_key(vals.x);
                uint32_t k1 = ordered_key(vals.y);
                uint32_t k2 = ordered_key(vals.z);
                uint32_t k3 = ordered_key(vals.w);
                if ((k0 >> 20) == b1) atomicAdd(&hist[(k0 >> 10) & 0x3FFu], 1u);
                if ((k1 >> 20) == b1) atomicAdd(&hist[(k1 >> 10) & 0x3FFu], 1u);
                if ((k2 >> 20) == b1) atomicAdd(&hist[(k2 >> 10) & 0x3FFu], 1u);
                if ((k3 >> 20) == b1) atomicAdd(&hist[(k3 >> 10) & 0x3FFu], 1u);
            }
            const int tail_idx = (vec_count << 2) + tid;
            if (tail_idx < visible) {
                uint32_t k = ordered_key(row_scores[tail_idx]);
                if ((k >> 20) == b1) atomicAdd(&hist[(k >> 10) & 0x3FFu], 1u);
            }
        } else {
            for (int idx = tid; idx < visible; idx += BLOCK_THREADS) {
                uint32_t k = ordered_key(row_scores[idx]);
                if ((k >> 20) == b1) atomicAdd(&hist[(k >> 10) & 0x3FFu], 1u);
            }
        }
        __syncthreads();
        find_descending_bin<HIST10_BINS>(
            hist,
            static_cast<uint32_t>(BLOCK_TOPK) - greater_b1,
            tid,
            warp,
            lane,
            warp_totals,
            warp_offsets,
            &s_found_bin,
            &s_found_greater
        );
        const uint32_t b2 = s_found_bin;
        const uint32_t greater_12 = greater_b1 + s_found_greater;

        for (int i = tid; i < HIST10_BINS; i += BLOCK_THREADS) {
            hist[i] = 0u;
        }
        __syncthreads();
        const uint32_t prefix22 = (b1 << 10) | b2;
        if (f4_aligned) {
            for (int v = tid; v < vec_count; v += BLOCK_THREADS) {
                float4 vals = row_scores_f4[v];
                uint32_t k0 = ordered_key(vals.x);
                uint32_t k1 = ordered_key(vals.y);
                uint32_t k2 = ordered_key(vals.z);
                uint32_t k3 = ordered_key(vals.w);
                if ((k0 >> 10) == prefix22) atomicAdd(&hist[k0 & 0x3FFu], 1u);
                if ((k1 >> 10) == prefix22) atomicAdd(&hist[k1 & 0x3FFu], 1u);
                if ((k2 >> 10) == prefix22) atomicAdd(&hist[k2 & 0x3FFu], 1u);
                if ((k3 >> 10) == prefix22) atomicAdd(&hist[k3 & 0x3FFu], 1u);
            }
            const int tail_idx = (vec_count << 2) + tid;
            if (tail_idx < visible) {
                uint32_t k = ordered_key(row_scores[tail_idx]);
                if ((k >> 10) == prefix22) atomicAdd(&hist[k & 0x3FFu], 1u);
            }
        } else {
            for (int idx = tid; idx < visible; idx += BLOCK_THREADS) {
                uint32_t k = ordered_key(row_scores[idx]);
                if ((k >> 10) == prefix22) atomicAdd(&hist[k & 0x3FFu], 1u);
            }
        }
        __syncthreads();
        find_descending_bin<HIST10_BINS>(
            hist,
            static_cast<uint32_t>(BLOCK_TOPK) - greater_12,
            tid,
            warp,
            lane,
            warp_totals,
            warp_offsets,
            &s_found_bin,
            &s_found_greater
        );
        const uint32_t b3 = s_found_bin;
        const uint32_t greater_all = greater_12 + s_found_greater;
        const uint32_t threshold = (b1 << 20) | (b2 << 10) | b3;
        const uint32_t ties_needed = static_cast<uint32_t>(BLOCK_TOPK) - greater_all;

        uint32_t emitted = 0u;
        uint32_t ties_seen = 0u;
        int4* __restrict__ output_i4 = reinterpret_cast<int4*>(output);
        for (int base = 0; base < visible; base += BLOCK_THREADS) {
            int idx = base + tid;
            bool valid = idx < visible;
            uint32_t k = valid ? ordered_key(row_scores[idx]) : 0u;
            bool is_gt = valid && (k > threshold);
            bool is_eq = valid && (k == threshold);

            uint32_t eq_pos = 0u;
            uint32_t eq_cnt = 0u;
            block_ballot_scan(
                is_eq, warp, lane, warp_totals, warp_offsets, &s_total, eq_pos, eq_cnt
            );
            bool take = is_gt || (is_eq && (ties_seen + eq_pos) < ties_needed);
            ties_seen += eq_cnt;

            uint32_t dest_pos = 0u;
            uint32_t take_cnt = 0u;
            block_ballot_scan(
                take, warp, lane, warp_totals, warp_offsets, &s_total, dest_pos, take_cnt
            );
            uint32_t dest = emitted + dest_pos;
            if (take && dest < static_cast<uint32_t>(BLOCK_TOPK)) {
                int tok = idx * RATIO;
                output_i4[dest] = make_int4(tok, tok + 1, tok + 2, tok + 3);
            }
            emitted += take_cnt;
            if (emitted >= static_cast<uint32_t>(BLOCK_TOPK)) {
                break;
            }
        }
    }

    // Open-group causal tail + -1 padding + valid count.
    const int tail_start = visible * RATIO;
    const int count = BLOCK_TOPK * RATIO + (position + 1) - tail_start;
    if (tid < RATIO) {
        const int col = BLOCK_TOPK * RATIO + tid;
        if (col < WIDTH) {
            output[col] = (col < count) ? (tail_start + tid) : -1;
        }
    }
    if (tid == 0) {
        output[WIDTH] = count;
    }
}
