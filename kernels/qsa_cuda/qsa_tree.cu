// Raw SM80 CUDA QSA Tree Speculation kernels (M <= 8, opt-in).
//
// Compiled into a separate `qsa_tree.cubin` inside the `qsa_cuda` pack so
// `qsa_select_hist.cu` / `qsa_select_hist.cubin` remain byte-for-byte unchanged.
//
// Five entries:
// 1. qsa_qk_norm_rope_cache_tree_cuda : splits rope_positions (base+depth) from
//    cache_positions (base+node_idx) so sibling nodes never clobber KV slots.
// 2. qsa_index_prep_tree_cuda         : norms/RoPEs index_q at rope_pos, snapshots raw
//    indexer-K into ring_snapshots, and pools ancestor-chain closed 4-token blocks into
//    per-node tree_compressed (leaving caches.ring and caches.compressed read-only).
// 3. qsa_tree_block_scores_cuda       : scores the 0..2 tree-closed blocks along each
//    node's ancestor path into scores[row, logical_blk] after prefix scoring.
// 4. qsa_tree_remap_selection_cuda    : remaps logical positions >= base_len emitted by
//    unchanged qsa_select* to physical cache slots base_len + ancestor_at_depth.
// 5. qsa_tree_commit_compact_cuda     : single-launch commit compaction across all QSA
//    layers on a rank (KV compact, compressed-key commit, ring commit) plus optional
//    Rank-1 streams_a compaction for contiguous DeviceMultiRows.

#include <cuda_bf16.h>
#include <stdint.h>

#ifndef QSA_HEADS
#define QSA_HEADS 24
#endif

#ifndef HC_WIDTH
#define HC_WIDTH 10240
#endif

namespace {

constexpr int QSA_KV_HEADS = 2;
constexpr int QSA_HEAD_DIM = 256;
constexpr int QSA_ROT = 64;
constexpr int QSA_HALF_ROT = QSA_ROT / 2;
constexpr int QSA_INDEX_HEADS = 4;
constexpr int QSA_INDEX_DIM = 128;
constexpr int QSA_INDEX_Q_OFFSET = 2 * QSA_HEADS * QSA_HEAD_DIM + 2 * QSA_KV_HEADS * QSA_HEAD_DIM;
constexpr int QSA_INDEX_K_OFFSET = QSA_INDEX_Q_OFFSET + QSA_INDEX_HEADS * QSA_INDEX_DIM;
constexpr int QSA_QKV_STRIDE = QSA_INDEX_K_OFFSET + QSA_INDEX_DIM;
constexpr int QSA_RATIO = 4;
constexpr int QSA_RING = 8;
constexpr int QSA_PAGE = 64;
constexpr int QSA_CPAGE = QSA_PAGE / QSA_RATIO;  // 16
constexpr int QSA_SEL_STRIDE = 512 * QSA_RATIO + QSA_RATIO;  // 2052
constexpr int QSA_MAX_TREE_DEPTH = 8;
constexpr int QSA_MAX_CLOSED_BLOCKS = 2;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ __nv_bfloat16 norm_rope_bf16_128(
    float x,
    int dim,
    const __nv_bfloat16* __restrict__ weight_ptr,
    const __nv_bfloat16* __restrict__ cos_sin_ptr,
    int32_t position,
    float eps,
    float* __restrict__ smem_y,
    float* __restrict__ smem_warp) {
    const int warp = dim >> 5;
    const int lane = dim & 31;
    float sq = warp_reduce_sum(x * x);
    if (lane == 0) {
        smem_warp[warp] = sq;
    }
    __syncthreads();
    const float total_sq = smem_warp[0] + smem_warp[1] + smem_warp[2] + smem_warp[3];
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(QSA_INDEX_DIM) + eps);
    const float w = __bfloat162float(weight_ptr[dim]) + 1.0f;
    const float y = __bfloat162float(__float2bfloat16_rn(x * inv_rms * w));
    smem_y[dim] = y;
    __syncthreads();

    if (dim < QSA_ROT) {
        const int partner = (dim < QSA_HALF_ROT) ? (dim + QSA_HALF_ROT) : (dim - QSA_HALF_ROT);
        const int rot_lane = dim & (QSA_HALF_ROT - 1);
        const float y_partner = smem_y[partner];
        const float cos_v =
            __bfloat162float(cos_sin_ptr[static_cast<int64_t>(position) * QSA_ROT + rot_lane]);
        const float sin_v = __bfloat162float(
            cos_sin_ptr[static_cast<int64_t>(position) * QSA_ROT + QSA_HALF_ROT + rot_lane]);
        // Exact vLLM BF16 rounding order matching kernels/qsa/qsa.py:_norm_rope_bf16.
        const float direct = __bfloat162float(__float2bfloat16_rn(y * cos_v));
        const float cross = __bfloat162float(__float2bfloat16_rn(y_partner * sin_v));
        const float rotated = (dim < QSA_HALF_ROT) ? (direct - cross) : (direct + cross);
        return __float2bfloat16_rn(rotated);
    }
    return __float2bfloat16_rn(y);
}

}  // namespace

// 1. Tree QK norm + RoPE (at rope_positions) + KV cache store (at cache_positions).
// Grid: (M, 28, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void qsa_qk_norm_rope_cache_tree_cuda(
    const __nv_bfloat16* __restrict__ qkv_ptr,
    const __nv_bfloat16* __restrict__ q_norm_ptr,
    const __nv_bfloat16* __restrict__ k_norm_ptr,
    const __nv_bfloat16* __restrict__ cos_sin_ptr,
    const int32_t* __restrict__ rope_positions_ptr,
    const int32_t* __restrict__ cache_positions_ptr,
    const int32_t* __restrict__ token_request_ptr,
    const int32_t* __restrict__ page_table_ptr,
    int32_t page_table_stride,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ k_cache_ptr,
    __nv_bfloat16* __restrict__ v_cache_ptr,
    float eps) {
    const int token = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int dim = static_cast<int>(threadIdx.x);
    const int warp = dim >> 5;
    const int lane = dim & 31;

    const int32_t rope_pos = rope_positions_ptr[token];
    const int32_t cache_pos = cache_positions_ptr[token];
    const int32_t request = token_request_ptr[token];
    const int64_t page = static_cast<int64_t>(
        page_table_ptr[static_cast<int64_t>(request) * page_table_stride + (cache_pos / QSA_PAGE)]);
    const int64_t cache_row = page * QSA_PAGE + (cache_pos % QSA_PAGE);
    const __nv_bfloat16* row = qkv_ptr + static_cast<int64_t>(token) * QSA_QKV_STRIDE;

    if (head >= QSA_HEADS + QSA_KV_HEADS) {
        const int kv_head = head - QSA_HEADS - QSA_KV_HEADS;
        const int64_t v_off = 2 * QSA_HEADS * QSA_HEAD_DIM + (QSA_KV_HEADS + kv_head) * QSA_HEAD_DIM;
        v_cache_ptr[(cache_row * QSA_KV_HEADS + kv_head) * QSA_HEAD_DIM + dim] = row[v_off + dim];
        return;
    }

    __shared__ float smem_warp[8];
    __shared__ float smem_y[QSA_ROT];

    const bool is_key = (head >= QSA_HEADS);
    const int64_t base = is_key
        ? (2 * QSA_HEADS * QSA_HEAD_DIM + (head - QSA_HEADS) * QSA_HEAD_DIM)
        : (head * 2 * QSA_HEAD_DIM);
    const __nv_bfloat16* weight_ptr = is_key ? k_norm_ptr : q_norm_ptr;

    const float x = __bfloat162float(row[base + dim]);
    const float sq = warp_reduce_sum(x * x);
    if (lane == 0) {
        smem_warp[warp] = sq;
    }
    __syncthreads();

    const float total_sq =
        smem_warp[0] + smem_warp[1] + smem_warp[2] + smem_warp[3] +
        smem_warp[4] + smem_warp[5] + smem_warp[6] + smem_warp[7];
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(QSA_HEAD_DIM) + eps);
    const float w = __bfloat162float(weight_ptr[dim]) + 1.0f;
    // Match kernels/qsa/qsa.py:63-69 exact BF16 rounding before RoPE and FP32 RoPE before final BF16.
    const float y = __bfloat162float(__float2bfloat16_rn(x * inv_rms * w));
    if (dim < QSA_ROT) {
        smem_y[dim] = y;
    }
    __syncthreads();

    __nv_bfloat16 out;
    if (dim < QSA_ROT) {
        const int partner = (dim < QSA_HALF_ROT) ? (dim + QSA_HALF_ROT) : (dim - QSA_HALF_ROT);
        const int rot_lane = dim & (QSA_HALF_ROT - 1);
        const float y_partner = smem_y[partner];
        const float cos_v =
            __bfloat162float(cos_sin_ptr[static_cast<int64_t>(rope_pos) * QSA_ROT + rot_lane]);
        const float sin_v = __bfloat162float(
            cos_sin_ptr[static_cast<int64_t>(rope_pos) * QSA_ROT + QSA_HALF_ROT + rot_lane]);
        const float sign = (dim < QSA_HALF_ROT) ? -1.0f : 1.0f;
        out = __float2bfloat16_rn(y * cos_v + sign * y_partner * sin_v);
    } else {
        out = __float2bfloat16_rn(y);
    }

    if (is_key) {
        k_cache_ptr[(cache_row * QSA_KV_HEADS + (head - QSA_HEADS)) * QSA_HEAD_DIM + dim] = out;
    } else {
        q_out_ptr[(static_cast<int64_t>(token) * QSA_HEADS + head) * QSA_HEAD_DIM + dim] = out;
    }
}

// 2. Tree QSA indexer prep: index_q norm+RoPE at rope_pos, raw-K snapshot into ring_snapshots,
//    and ancestor-pooled closed-block compressed keys into per-node tree_compressed.
//    Leaves `ring_ptr` and `compressed_cache` completely read-only.
// Grid: (M, 5, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128)
void qsa_index_prep_tree_cuda(
    const __nv_bfloat16* __restrict__ qkv_ptr,
    const __nv_bfloat16* __restrict__ q_norm_ptr,
    const __nv_bfloat16* __restrict__ k_norm_ptr,
    const __nv_bfloat16* __restrict__ cos_sin_ptr,
    const int32_t* __restrict__ rope_positions_ptr,
    const int32_t* __restrict__ token_request_ptr,
    const int32_t* __restrict__ query_start_ptr,
    const int32_t* __restrict__ request_slot_ptr,
    const int32_t* __restrict__ tree_conv_anc_ptr,
    __nv_bfloat16* __restrict__ index_q_ptr,
    const __nv_bfloat16* __restrict__ ring_ptr,
    __nv_bfloat16* __restrict__ ring_snapshots_ptr,
    __nv_bfloat16* __restrict__ tree_compressed_ptr,
    float eps,
    int32_t snapshot_tokens) {
    const int token = static_cast<int>(blockIdx.x);
    const int work = static_cast<int>(blockIdx.y);
    const int dim = static_cast<int>(threadIdx.x);

    __shared__ float smem_y[QSA_INDEX_DIM];
    __shared__ float smem_warp[4];

    const int32_t rope_pos = rope_positions_ptr[token];
    const __nv_bfloat16* row = qkv_ptr + static_cast<int64_t>(token) * QSA_QKV_STRIDE;

    if (work < QSA_INDEX_HEADS) {
        const float x = __bfloat162float(row[QSA_INDEX_Q_OFFSET + work * QSA_INDEX_DIM + dim]);
        const __nv_bfloat16 y = norm_rope_bf16_128(
            x, dim, q_norm_ptr, cos_sin_ptr, rope_pos, eps, smem_y, smem_warp);
        index_q_ptr[(static_cast<int64_t>(token) * QSA_INDEX_HEADS + work) * QSA_INDEX_DIM + dim] =
            y;
        return;
    }

    const int32_t request = token_request_ptr[token];
    const int64_t start = static_cast<int64_t>(query_start_ptr[request]);
    const int64_t local_tok = static_cast<int64_t>(token) - start;
    const int64_t slot = static_cast<int64_t>(request_slot_ptr[request]);
    const __nv_bfloat16 raw_k = row[QSA_INDEX_K_OFFSET + dim];

    if (local_tok >= 0 && local_tok < snapshot_tokens) {
        ring_snapshots_ptr[(slot * snapshot_tokens + local_tok) * QSA_INDEX_DIM + dim] = raw_k;
    }

    if (((rope_pos + 1) & (QSA_RATIO - 1)) == 0) {
        // Pool 4 raw keys along this node's ancestor path: dist 3, 2, 1 (from tree_conv_anc_ptr)
        // plus self (dist 0). Negative anc reads committed ring at (rope_pos - (3 - m)) % 8.
        float total = 0.0f;
        #pragma unroll
        for (int m = 0; m < 3; ++m) {
            const int32_t anc = tree_conv_anc_ptr[static_cast<int64_t>(token) * 3 + m];
            __nv_bfloat16 member_k;
            if (anc >= 0) {
                member_k = qkv_ptr[(start + static_cast<int64_t>(anc)) * QSA_QKV_STRIDE +
                                   QSA_INDEX_K_OFFSET + dim];
            } else {
                const int32_t p = rope_pos - (3 - m);
                member_k = ring_ptr[(slot * QSA_RING + (p & (QSA_RING - 1))) * QSA_INDEX_DIM + dim];
            }
            total += __bfloat162float(member_k);
        }
        total += __bfloat162float(raw_k);

        // Match kernels/qsa/qsa.py:164-166: BF16-round mean before RMSNorm+RoPE at rope_pos - 3.
        const float pooled = __bfloat162float(__float2bfloat16_rn(total * 0.25f));
        const __nv_bfloat16 comp = norm_rope_bf16_128(
            pooled, dim, k_norm_ptr, cos_sin_ptr, rope_pos - (QSA_RATIO - 1), eps, smem_y,
            smem_warp);
        if (local_tok >= 0 && local_tok < snapshot_tokens) {
            tree_compressed_ptr[(slot * snapshot_tokens + local_tok) * QSA_INDEX_DIM + dim] = comp;
        }
    }
}

// 3. Tree closed-block score epilogue: scores the 0..2 tree-closed compressed blocks per node
//    into `scores_ptr[row * scores_stride + logical_blk]` using the exact same ReLU-sum formula
//    as `qsa_index_scores_m8_cuda`.
// Grid: (M, 2, 1), Block: (128, 1, 1) — 4 warps = 1 warp per index head.
extern "C" __global__ __launch_bounds__(128)
void qsa_tree_block_scores_cuda(
    const __nv_bfloat16* __restrict__ index_q_ptr,
    const __nv_bfloat16* __restrict__ tree_compressed_ptr,
    const int32_t* __restrict__ token_request_ptr,
    const int32_t* __restrict__ request_slot_ptr,
    const int32_t* __restrict__ tree_closed_nodes_ptr,
    const int32_t* __restrict__ tree_closed_blocks_ptr,
    float* __restrict__ scores_ptr,
    int32_t scores_stride,
    int32_t snapshot_tokens) {
    const int row = static_cast<int>(blockIdx.x);
    const int blk_slot = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int head = tid >> 5;
    const int lane = tid & 31;

    if (blk_slot >= QSA_MAX_CLOSED_BLOCKS) {
        return;
    }
    const int meta_idx = row * QSA_MAX_CLOSED_BLOCKS + blk_slot;
    const int32_t closed_node = tree_closed_nodes_ptr[meta_idx];
    const int32_t logical_blk = tree_closed_blocks_ptr[meta_idx];
    if (logical_blk < 0 || logical_blk >= scores_stride) {
        return;
    }
    // Sentinel `closed_node == -2` is used by Layer-48 frontier drafting so any straddling
    // ancestor block above `committed_blocks` gets a deterministic finite score (never reading
    // uninitialized `scores_ptr` entries).
    if (closed_node == -2) {
        if (tid == 0) {
            scores_ptr[static_cast<int64_t>(row) * scores_stride + logical_blk] = 1.0e30f;
        }
        return;
    }
    if (closed_node < 0 || closed_node >= snapshot_tokens) {
        return;
    }

    const int32_t request = token_request_ptr[row];
    const int64_t slot = static_cast<int64_t>(request_slot_ptr[request]);
    const __nv_bfloat16* q_row =
        index_q_ptr + (static_cast<int64_t>(row) * QSA_INDEX_HEADS + head) * QSA_INDEX_DIM;
    const __nv_bfloat16* k_row =
        tree_compressed_ptr + (slot * snapshot_tokens + closed_node) * QSA_INDEX_DIM;

    // Each of 32 lanes accumulates 4 elements across QSA_INDEX_DIM = 128.
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i;
        dot = fmaf(__bfloat162float(q_row[d]), __bfloat162float(k_row[d]), dot);
    }
    dot = warp_reduce_sum(dot);

    __shared__ float head_relu[QSA_INDEX_HEADS];
    if (lane == 0) {
        head_relu[head] = fmaxf(dot, 0.0f);
    }
    __syncthreads();

    if (tid == 0) {
        scores_ptr[static_cast<int64_t>(row) * scores_stride + logical_blk] =
            (head_relu[0] + head_relu[1]) + (head_relu[2] + head_relu[3]);
    }
}

// 4. Tree selection remapper: runs after unchanged `qsa_select*`, remapping any logical
//    token position `tok >= base_len` to `tree_path_slots_ptr[row * 8 + (tok - base_len)]`.
// Grid: (M, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void qsa_tree_remap_selection_cuda(
    int32_t* __restrict__ selection_ptr,
    const int32_t* __restrict__ tree_path_slots_ptr,
    const int32_t* __restrict__ tree_base_len_ptr) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    const int32_t base_len = *tree_base_len_ptr;
    int32_t* sel_row = selection_ptr + static_cast<int64_t>(row) * QSA_SEL_STRIDE;
    int32_t count = sel_row[QSA_SEL_STRIDE - 1];
    if (count > QSA_SEL_STRIDE - 1) {
        count = QSA_SEL_STRIDE - 1;
    }
    const int32_t* path_slots = tree_path_slots_ptr + static_cast<int64_t>(row) * QSA_MAX_TREE_DEPTH;

    for (int col = tid; col < count; col += 256) {
        const int32_t tok = sel_row[col];
        if (tok >= base_len) {
            const int32_t depth = tok - base_len;
            if (depth >= 0 && depth < QSA_MAX_TREE_DEPTH) {
                sel_row[col] = path_slots[depth];
            }
        }
    }
}

// 5. Single-launch QSA tree commit compaction across all QSA layers on a rank + optional
//    Rank-1 `streams_a` row compaction for contiguous `DeviceMultiRows`.
//    `path_packed` holds 4-bit node indices `path[0..accepted_len]` in DFS topological order
//    (guaranteeing `node >= k`, so ascending in-place compaction is strictly race-free).
// Grid: (1, num_qsa_layers + (compact_streams != 0 ? 1 : 0), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void qsa_tree_commit_compact_cuda(
    const uint64_t* __restrict__ k_cache_ptrs,
    const uint64_t* __restrict__ v_cache_ptrs,
    const uint64_t* __restrict__ comp_cache_ptrs,
    const uint64_t* __restrict__ tree_comp_ptrs,
    const uint64_t* __restrict__ ring_snap_ptrs,
    const uint64_t* __restrict__ ring_cache_ptrs,
    __nv_bfloat16* __restrict__ streams_a_ptr,
    uint64_t path_packed,
    int32_t slot,
    int32_t base_len,
    int32_t accepted_len,
    int32_t snapshot_tokens,
    int32_t page_table_stride,
    int32_t num_qsa_layers,
    int32_t compact_streams) {
    const int by = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (accepted_len <= 0 || accepted_len > QSA_MAX_TREE_DEPTH) {
        return;
    }

    if (by == num_qsa_layers) {
        if (compact_streams == 0 || streams_a_ptr == nullptr) {
            return;
        }
        uint32_t* streams_u32 = reinterpret_cast<uint32_t*>(streams_a_ptr);
        constexpr int ROW_U32 = HC_WIDTH / 2;  // 5120
        for (int k = 0; k < accepted_len; ++k) {
            const int node = static_cast<int>((path_packed >> (4 * k)) & 0xfull);
            if (node != k && node < snapshot_tokens) {
                const uint32_t* src = streams_u32 + static_cast<int64_t>(node) * ROW_U32;
                uint32_t* dst = streams_u32 + static_cast<int64_t>(k) * ROW_U32;
                for (int idx = tid; idx < ROW_U32; idx += 256) {
                    dst[idx] = src[idx];
                }
                __syncthreads();
            }
        }
        return;
    }

    if (by >= num_qsa_layers) {
        return;
    }

    uint32_t* k_cache = reinterpret_cast<uint32_t*>(k_cache_ptrs[by]);
    uint32_t* v_cache = reinterpret_cast<uint32_t*>(v_cache_ptrs[by]);
    uint16_t* comp_cache = reinterpret_cast<uint16_t*>(comp_cache_ptrs[by]);
    const uint16_t* tree_comp = reinterpret_cast<const uint16_t*>(tree_comp_ptrs[by]);
    const uint16_t* ring_snap = reinterpret_cast<const uint16_t*>(ring_snap_ptrs[by]);
    uint16_t* ring_cache = reinterpret_cast<uint16_t*>(ring_cache_ptrs[by]);

    // Slot `slot` owns contiguous physical pages [slot * page_table_stride .. (slot + 1) * page_table_stride).
    // Computing physical rows directly from `(slot, page_table_stride)` is completely independent
    // of transient step `page_table` scratch, making deferred `--fast-commit` / `--pp-pipeline-mtp` race-free.
    const int64_t slot_pos_base =
        static_cast<int64_t>(slot) * static_cast<int64_t>(page_table_stride) * QSA_PAGE;
    const int64_t slot_blk_base =
        static_cast<int64_t>(slot) * static_cast<int64_t>(page_table_stride) * QSA_CPAGE;

    // Phase 1: Ascending in-place KV compaction (2 * 256 BF16 = 256 uint32 per K or V row).
    constexpr int KV_ROW_U32 = (QSA_KV_HEADS * QSA_HEAD_DIM) / 2;  // 256
    for (int k = 0; k < accepted_len; ++k) {
        const int node = static_cast<int>((path_packed >> (4 * k)) & 0xfull);
        if (node != k && node < snapshot_tokens) {
            const int64_t src_row = slot_pos_base + static_cast<int64_t>(base_len + node);
            const int64_t dst_row = slot_pos_base + static_cast<int64_t>(base_len + k);
            k_cache[dst_row * KV_ROW_U32 + tid] = k_cache[src_row * KV_ROW_U32 + tid];
            v_cache[dst_row * KV_ROW_U32 + tid] = v_cache[src_row * KV_ROW_U32 + tid];
            __syncthreads();
        }
    }

    // Phase 2: Commit closed compressed-key blocks along the accepted path.
    if (tid < QSA_INDEX_DIM) {
        for (int k = 0; k < accepted_len; ++k) {
            const int32_t pos = base_len + k;
            if (((pos + 1) & (QSA_RATIO - 1)) == 0) {
                const int node = static_cast<int>((path_packed >> (4 * k)) & 0xfull);
                if (node < snapshot_tokens) {
                    const int64_t dst_row = slot_blk_base + static_cast<int64_t>(pos / QSA_RATIO);
                    const int64_t src_row =
                        static_cast<int64_t>(slot) * snapshot_tokens + node;
                    comp_cache[dst_row * QSA_INDEX_DIM + tid] =
                        tree_comp[src_row * QSA_INDEX_DIM + tid];
                }
            }
        }

        // Phase 3: Commit open-group raw-key ring entries at the accepted tail.
        const int32_t last_pos = base_len + accepted_len - 1;
        const int32_t rem = (last_pos + 1) & (QSA_RATIO - 1);
        if (rem > 0) {
            const int32_t count = (accepted_len < rem) ? accepted_len : rem;
            const int32_t start_k = accepted_len - count;
            for (int32_t k = start_k; k < accepted_len; ++k) {
                const int node = static_cast<int>((path_packed >> (4 * k)) & 0xfull);
                if (node < snapshot_tokens) {
                    const int64_t src_row =
                        static_cast<int64_t>(slot) * snapshot_tokens + node;
                    const int64_t dst_row =
                        static_cast<int64_t>(slot) * QSA_RING + ((base_len + k) & (QSA_RING - 1));
                    ring_cache[dst_row * QSA_INDEX_DIM + tid] =
                        ring_snap[src_row * QSA_INDEX_DIM + tid];
                }
            }
        }
    }
}

// 6. Tree short-context selection fast path (Wave v16 Astra A2):
//    When every row satisfies `(rope_pos + 1) / 4 <= 512` (i.e. `visible_blocks <= BLOCK_TOPK`,
//    matching `qsa_select_hist_cuda`'s fast path and `scores_tokens == 0` graph bucket),
//    every visible token fits inside the 512-block top-K budget, so `qsa_select*` +
//    `qsa_tree_remap_selection_cuda` collapse into this single zero-smem launch.
// Grid: (M, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void qsa_tree_short_selection_cuda(
    const int32_t* __restrict__ rope_positions_ptr,
    const int32_t* __restrict__ tree_path_slots_ptr,
    const int32_t* __restrict__ tree_base_len_ptr,
    int32_t* __restrict__ selection_ptr) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int WIDTH = QSA_SEL_STRIDE - 1;  // 2051

    const int32_t base_len = *tree_base_len_ptr;
    const int32_t pos = rope_positions_ptr[row];
    int32_t count = pos + 1;
    if (count < 0) {
        count = 0;
    } else if (count > WIDTH) {
        count = WIDTH;
    }

    int32_t* sel_row = selection_ptr + static_cast<int64_t>(row) * QSA_SEL_STRIDE;
    const int32_t* path_slots =
        tree_path_slots_ptr + static_cast<int64_t>(row) * QSA_MAX_TREE_DEPTH;

    for (int col = tid; col < WIDTH; col += 256) {
        int32_t val = -1;
        if (col < count) {
            if (col >= base_len) {
                const int32_t depth = col - base_len;
                val = (depth < QSA_MAX_TREE_DEPTH) ? path_slots[depth] : col;
            } else {
                val = col;
            }
        }
        sel_row[col] = val;
    }
    if (tid == 0) {
        sel_row[WIDTH] = count;
    }
}
