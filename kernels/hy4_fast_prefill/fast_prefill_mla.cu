// SPDX-License-Identifier: Apache-2.0
// SM80 Tensor-Core Absorbed FlashMLA Prefill & Vectorized Layout/Gate Epilogue kernels.
//
// Entry points:
//   1. hy4_prefill_mla_absorbed_tc:
//        1-pass online-softmax Absorbed FlashMLA over latent KV [512] + RoPE [64] using
//        native SM80 `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, `ldmatrix.x4(.trans)`,
//        and `cp.async.cg.shared.global`. Handles BOTH circular SWA (`window > 0`) AND paged DSA
//        (`window == 0`, dense prefix & sparse chronological SelectedGroups union).
//        Grid: (ceil(rows / 16), H, 1), Block: 256 (8 warps), static smem = 46,976 B (< 48 KiB).
//        Layouts: q_absorbed [H, rows, 512], q_full [rows, H, 256], context [H, rows, 512].
//   2. hy4_apply_gate_bf16:
//        Vectorized uint4 epilogue computing out[i] = bf16(x[i]) * bf16(sigmoid(gate[i]))
//        bit-identical to mla.cu:gate_value (supports gate == nullptr and out == x).
//        Grid: (ceil(count / 1024), 1, 1), Block: 128 (4 warps), static smem = 0 B.
//   3. hy4_qhd_to_hqd_bf16:
//        Vectorized uint4 [rows, heads, src_dim] -> [heads, rows, dst_dim] transpose/slice
//        (e.g., Q_nope [Q, H, 256] -> [H, Q, 192] for batched cuBLASLt Q_nope @ W_UK).
//        Grid: (ceil(rows / 4), heads, 1), Block: 128 (4 warps), static smem = 0 B.
//   4. hy4_hqd_to_qhd_gated_bf16:
//        Vectorized uint4 [heads, rows, dim] -> [rows, heads, dim] transpose with fused
//        exact sigmoid(gate[rows, heads, dim]) (supports gate == nullptr).
//        Grid: (ceil(rows / 4), heads, 1), Block: 128 (4 warps), static smem = 0 B.

#include "fast_prefill.cuh"
#include <climits>

using namespace hy4_fast_prefill;

namespace {

constexpr int MLA_BM = 16;
constexpr int MLA_BN = 32;
constexpr int MLA_WARPS = 8;
constexpr int MLA_THREADS = MLA_WARPS * 32;  // 256
constexpr int MLA_D_PER_WARP = RANK / MLA_WARPS;  // 64
constexpr int MLA_P_STRIDE = 40;  // 80 B: 16B-aligned, 0 bank conflicts on ldmatrix

__device__ __forceinline__ int read_group_entry(
    const int* __restrict__ groups,
    int q0,
    int tile_rows,
    int budget,
    int last_group,
    int lane,
    int cursor) {
    if (lane >= tile_rows || cursor >= budget) {
        return INT_MAX;
    }
    int g = groups[size_t(q0 + lane) * budget + cursor];
    return (g < 0 || g > last_group) ? INT_MAX : g;
}

}  // namespace

// 1. hy4_prefill_mla_absorbed_tc
// Grid: (ceil(rows / 16), H, 1), Block: 256 threads (8 warps).
// q_absorbed: [H, rows, 512] BF16 (contiguous [rows, 512] per head h)
// q_full:     [rows, H, 256] BF16 (q_rope lives at channels 192..255)
// old:        paged DSA KV [pages, page_stride_rows, 576] or SWA ring [window, 576] BF16
// pages:      DSA page table (nullable for SWA or past == 0)
// chunk:      current chunk's newly prepared KV rows [rows, 576] BF16
// groups:     [rows, budget] ascending unique group IDs per query padded with -1 (nullable)
// sinks:      [H] FP32 learnable_sink_param (zero value weight, exact exp(sink - peak) mass)
// context:    [H, rows, 512] BF16 normalized latent output (contiguous [rows, 512] per head h)
extern "C" __global__ __launch_bounds__(MLA_THREADS, 2) void hy4_prefill_mla_absorbed_tc(
    const bf16* __restrict__ q_absorbed,
    const bf16* __restrict__ q_full,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    const float* __restrict__ sinks,
    bf16* __restrict__ context,
    int rows,
    int past,
    int window,
    int budget,
    int page_stride_rows) {
    const int q0 = static_cast<int>(blockIdx.x) * MLA_BM;
    if (q0 >= rows) {
        return;
    }
    const int h = static_cast<int>(blockIdx.y);
    const int H = static_cast<int>(gridDim.y);
    const int tile_rows = min(MLA_BM, rows - q0);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int tid_g = lane & 3;
    const int ld_mat = lane >> 3;
    const int ld_row = lane & 7;

    const int first_q = past + q0;
    const int last_q = first_q + tile_rows - 1;
    const int last_group = last_q / POOL;
    const bool use_groups =
        (window == 0) && (groups != nullptr) && (budget > 0) && (last_group >= budget);
    const int dense_left = (window > 0) ? max(0, first_q + 1 - window) : 0;

    // Total static shared memory:
    // 32768 + 4096 + 8192 + 1280 + 256 + 256 + 64 + 64 = 46,976 B (< 48 KiB).
    __shared__ alignas(16) uint16_t s_k_lat[MLA_BN * RANK];
    __shared__ alignas(16) uint16_t s_k_rope[MLA_BN * ROPE];
    __shared__ alignas(16) float s_scores[4][MLA_BM][MLA_BN];
    __shared__ alignas(16) uint16_t s_p[MLA_BM][MLA_P_STRIDE];
    __shared__ alignas(16) int s_slot[2][MLA_BN];
    __shared__ alignas(16) uint32_t s_members[2][MLA_BN];
    __shared__ alignas(16) float s_alpha[MLA_BM];
    __shared__ alignas(16) float s_row_den[MLA_BM];

    // Load this warp's 64-dim slice of Q_abs[16, 512] into MMA A-fragment registers (16 regs).
    uint32_t q_reg[4][4];
    const int r0 = g_id;
    const int r1 = g_id + 8;
    const size_t q_abs_head_base = size_t(h) * size_t(rows);
    const size_t q_abs_row0 = (q_abs_head_base + size_t(q0 + r0)) * RANK;
    const size_t q_abs_row1 = (q_abs_head_base + size_t(q0 + r1)) * RANK;
    const bool valid_r0 = (r0 < tile_rows);
    const bool valid_r1 = (r1 < tile_rows);

#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const int col0 = warp * MLA_D_PER_WARP + kt * 16 + 2 * tid_g;
        const int col1 = col0 + 8;
        q_reg[kt][0] = valid_r0 ? *reinterpret_cast<const uint32_t*>(q_absorbed + q_abs_row0 + col0) : 0u;
        q_reg[kt][1] = valid_r1 ? *reinterpret_cast<const uint32_t*>(q_absorbed + q_abs_row1 + col0) : 0u;
        q_reg[kt][2] = valid_r0 ? *reinterpret_cast<const uint32_t*>(q_absorbed + q_abs_row0 + col1) : 0u;
        q_reg[kt][3] = valid_r1 ? *reinterpret_cast<const uint32_t*>(q_absorbed + q_abs_row1 + col1) : 0u;
    }

    // Warps 0..3 each hold a 16-dim slice of Q_rope[16, 64] in registers (4 regs).
    uint32_t qr_reg[4] = {0u, 0u, 0u, 0u};
    if (warp < 4) {
        const size_t qr_row0 = (size_t(q0 + r0) * size_t(H) + size_t(h)) * Q_WIDTH + NOPE;
        const size_t qr_row1 = (size_t(q0 + r1) * size_t(H) + size_t(h)) * Q_WIDTH + NOPE;
        const int rcol0 = warp * 16 + 2 * tid_g;
        const int rcol1 = rcol0 + 8;
        qr_reg[0] = valid_r0 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row0 + rcol0) : 0u;
        qr_reg[1] = valid_r1 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row1 + rcol0) : 0u;
        qr_reg[2] = valid_r0 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row0 + rcol1) : 0u;
        qr_reg[3] = valid_r1 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row1 + rcol1) : 0u;
    }

    // Output accumulator O[16, 64] for this warp's 64-dim latent slice (32 float regs).
    float o_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    // Per-warp online softmax state for 2 query rows: q_local = warp * 2 + r_idx.
    // Initialize with learnable_sink_param[h] (zero value weight, exact mass 1.0 at peak = sink).
    const float sink_val = sinks[h];
    float row_max[2] = {sink_val, sink_val};
    float row_den[2] = {1.0f, 1.0f};

    // Warp-0 slot generator state (either chronological SelectedGroups union or contiguous range).
    int grp_cursor = 0;
    int grp_cur = INT_MAX;
    int dense_offset = 0;
    if (warp == 0 && use_groups) {
        grp_cur = read_group_entry(groups, q0, tile_rows, budget, last_group, lane, 0);
    }

    auto fill_tile_slots = [&](int buf) {
        if (warp != 0) {
            return;
        }
        if (use_groups) {
#pragma unroll
            for (int j = 0; j < MLA_BN / POOL; ++j) {
                int g = __reduce_min_sync(0xffffffffu, grp_cur);
                uint32_t members = __ballot_sync(0xffffffffu, grp_cur == g && g != INT_MAX);
                if (lane < POOL) {
                    int pos = (g != INT_MAX) ? (g * POOL + lane) : -1;
                    s_slot[buf][j * POOL + lane] = (pos <= last_q) ? pos : -1;
                    s_members[buf][j * POOL + lane] = members;
                }
                if (grp_cur == g && g != INT_MAX) {
                    ++grp_cursor;
                    grp_cur = read_group_entry(
                        groups, q0, tile_rows, budget, last_group, lane, grp_cursor);
                }
            }
        } else {
            int pos = dense_left + dense_offset + lane;
            s_slot[buf][lane] = (pos <= last_q) ? pos : -1;
            s_members[buf][lane] = 0xFFFFu;
            dense_offset += MLA_BN;
        }
    };

    // Prologue: populate tile 0's slot metadata.
    fill_tile_slots(0);
    __syncthreads();

    int curr = 0;
    while (true) {
        if (s_slot[curr][0] < 0) {
            break;
        }
        const int next = curr ^ 1;

        // 1. Issue asynchronous coalesced 16B loads for K_lat[32, 512] and K_rope[32, 64].
        // Each of the 8 warps copies 4 rows (r = iter * 8 + warp).
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int r = iter * MLA_WARPS + warp;
            const int slot = s_slot[curr][r];
            const bool valid = (slot >= 0);
            const bf16* src_row = valid
                ? paged_kv_row(old, pages, chunk, past, window, page_stride_rows, slot)
                : chunk;
            const int r_swiz = r & 7;

            // Latent channels 0..255 (32 lanes x 8 BF16 = 256 elements = 512 B).
            const int c0 = lane;
            const int swiz0 = c0 ^ r_swiz;
            cp_async_cg_16_zfill(
                smem_u32(s_k_lat + r * RANK + swiz0 * 8),
                src_row + c0 * 8,
                valid);

            // Latent channels 256..511 (32 lanes x 8 BF16 = 256 elements = 512 B).
            const int c1 = 32 + lane;
            const int swiz1 = c1 ^ r_swiz;
            cp_async_cg_16_zfill(
                smem_u32(s_k_lat + r * RANK + swiz1 * 8),
                src_row + c1 * 8,
                valid);

            // RoPE channels 512..575 (lanes 0..7 x 8 BF16 = 64 elements = 128 B).
            if (lane < 8) {
                const int swiz_r = lane ^ r_swiz;
                cp_async_cg_16_zfill(
                    smem_u32(s_k_rope + r * ROPE + swiz_r * 8),
                    src_row + RANK + lane * 8,
                    valid);
            }
        }
        cp_async_commit();

        // Hide next-tile slot/group merge latency behind cp.async transfer.
        fill_tile_slots(next);

        cp_async_wait<0>();
        __syncthreads();

        // 2. Partial Q @ K^T via SM80 Tensor Core MMA: [16, 64] x [64, 32] -> [16, 32].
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
            const int d_chunk_base = (warp * MLA_D_PER_WARP + kt * 16) >> 3;
            const int k_chunk = d_chunk_base + (ld_mat & 1);
#pragma unroll
            for (int nt_pair = 0; nt_pair < 2; ++nt_pair) {
                const int k_row = nt_pair * 16 + ((ld_mat >> 1) * 8) + ld_row;
                const int swiz_chunk = k_chunk ^ (k_row & 7);
                const uint32_t k_addr = smem_u32(s_k_lat + k_row * RANK + swiz_chunk * 8);
                uint32_t b0_0, b1_0, b0_1, b1_1;
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, k_addr);
                mma_m16n8k16_bf16(s_acc[nt_pair * 2 + 0], q_reg[kt], b0_0, b1_0);
                mma_m16n8k16_bf16(s_acc[nt_pair * 2 + 1], q_reg[kt], b0_1, b1_1);
            }
        }

        // Warps 0..3 add their 16-dim slice of Q_rope @ K_rope^T directly into s_acc.
        if (warp < 4) {
            const int r_chunk_base = (warp * 16) >> 3;
            const int r_chunk = r_chunk_base + (ld_mat & 1);
#pragma unroll
            for (int nt_pair = 0; nt_pair < 2; ++nt_pair) {
                const int k_row = nt_pair * 16 + ((ld_mat >> 1) * 8) + ld_row;
                const int swiz_chunk = r_chunk ^ (k_row & 7);
                const uint32_t kr_addr = smem_u32(s_k_rope + k_row * ROPE + swiz_chunk * 8);
                uint32_t b0_0, b1_0, b0_1, b1_1;
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, kr_addr);
                mma_m16n8k16_bf16(s_acc[nt_pair * 2 + 0], qr_reg, b0_0, b1_0);
                mma_m16n8k16_bf16(s_acc[nt_pair * 2 + 1], qr_reg, b0_1, b1_1);
            }
        }

        // 2-phase bank-conflict-free partial score reduction across 8 warps into s_scores[4][16][32].
        if (warp < 4) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col_pair = nt * 4 + tid_g;
                const int swiz0 = col_pair ^ ((r0 & 3) << 2);
                const int swiz1 = col_pair ^ ((r1 & 3) << 2);
                *reinterpret_cast<float2*>(&s_scores[warp][r0][swiz0 * 2]) =
                    make_float2(s_acc[nt][0], s_acc[nt][1]);
                *reinterpret_cast<float2*>(&s_scores[warp][r1][swiz1 * 2]) =
                    make_float2(s_acc[nt][2], s_acc[nt][3]);
            }
        }
        __syncthreads();

        if (warp >= 4) {
            const int dst_w = warp - 4;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col_pair = nt * 4 + tid_g;
                const int swiz0 = col_pair ^ ((r0 & 3) << 2);
                const int swiz1 = col_pair ^ ((r1 & 3) << 2);
                float2* p0 = reinterpret_cast<float2*>(&s_scores[dst_w][r0][swiz0 * 2]);
                float2* p1 = reinterpret_cast<float2*>(&s_scores[dst_w][r1][swiz1 * 2]);
                float2 v0 = *p0;
                float2 v1 = *p1;
                *p0 = make_float2(v0.x + s_acc[nt][0], v0.y + s_acc[nt][1]);
                *p1 = make_float2(v1.x + s_acc[nt][2], v1.y + s_acc[nt][3]);
            }
        }
        __syncthreads();

        // 3. Reduce 4 partial sums + causal/SWA/DSA-member masking + online FlashAttention-2 softmax.
        // Each of the 8 warps owns 2 query rows; 32 lanes map 1:1 to MLA_BN = 32 keys.
        const int key_slot = s_slot[curr][lane];
        const uint32_t key_members = s_members[curr][lane];
        const int col_pair = lane >> 1;
        const int col_sub = lane & 1;

#pragma unroll
        for (int r_idx = 0; r_idx < 2; ++r_idx) {
            const int q_local = warp * 2 + r_idx;
            const int pos_q = first_q + q_local;
            bool valid = (q_local < tile_rows) && (key_slot >= 0) && (key_slot <= pos_q);
            if (use_groups) {
                valid = valid && ((key_members & (1u << q_local)) != 0u);
            } else if (window > 0) {
                valid = valid && (key_slot > pos_q - window);
            }

            const int swiz_c = ((col_pair ^ ((q_local & 3) << 2)) << 1) | col_sub;
            const float dot =
                (s_scores[0][q_local][swiz_c] + s_scores[1][q_local][swiz_c]) +
                (s_scores[2][q_local][swiz_c] + s_scores[3][q_local][swiz_c]);
            const float score = valid ? (dot * ATTN_SCALE) : -CUDART_INF_F;
            const float tile_max = warp_reduce_max(score);
            const float next_max = fmaxf(row_max[r_idx], tile_max);
            const float alpha = (next_max > row_max[r_idx])
                ? expf(row_max[r_idx] - next_max)
                : 1.0f;
            const float prob = valid ? expf(score - next_max) : 0.0f;
            const float tile_sum = warp_reduce_sum(prob);
            row_den[r_idx] = fmaf(row_den[r_idx], alpha, tile_sum);
            row_max[r_idx] = next_max;

            bf16 p_bf16 = rounded(prob);
            s_p[q_local][lane] = *reinterpret_cast<const uint16_t*>(&p_bf16);
            if (lane == 0) {
                s_alpha[q_local] = alpha;
            }
        }
        __syncthreads();

        // 4. Rescale O accumulators and accumulate O += P[16, 32] @ K_lat[32, 64] via TC MMA.
        const float a0 = s_alpha[r0];
        const float a1 = s_alpha[r1];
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
            const int p_row = (ld_mat & 1) * 8 + ld_row;
            const int p_col = k0 + ((ld_mat >> 1) * 8);
            uint32_t p_reg[4];
            ldmatrix_x4(
                p_reg[0], p_reg[1], p_reg[2], p_reg[3],
                smem_u32(&s_p[p_row][p_col]));

            const int v_row = k0 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
            for (int nt_pair = 0; nt_pair < 4; ++nt_pair) {
                const int d_chunk_base = (warp * MLA_D_PER_WARP + nt_pair * 16) >> 3;
                const int v_chunk = d_chunk_base + (ld_mat >> 1);
                const int swiz_chunk = v_chunk ^ (v_row & 7);
                const uint32_t v_addr = smem_u32(s_k_lat + v_row * RANK + swiz_chunk * 8);
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, v_addr);
                mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 0], p_reg, vb0_0, vb1_0);
                mma_m16n8k16_bf16(o_acc[nt_pair * 2 + 1], p_reg, vb0_1, vb1_1);
            }
        }

        // Ensure all warps finish reading s_k_lat and s_slot[curr] before next tile overwrites them.
        __syncthreads();
        curr = next;
    }

    // Publish final per-query softmax denominators to all warps.
    if (lane == 0) {
        s_row_den[warp * 2 + 0] = row_den[0];
        s_row_den[warp * 2 + 1] = row_den[1];
    }
    __syncthreads();

    const float d0 = s_row_den[r0];
    const float d1 = s_row_den[r1];
    const float inv_d0 = (valid_r0 && d0 > 0.0f) ? (1.0f / d0) : 0.0f;
    const float inv_d1 = (valid_r1 && d1 > 0.0f) ? (1.0f / d1) : 0.0f;

    const size_t out_row0 = (q_abs_head_base + size_t(q0 + r0)) * RANK;
    const size_t out_row1 = (q_abs_head_base + size_t(q0 + r1)) * RANK;

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d = warp * MLA_D_PER_WARP + nt * 8 + 2 * tid_g;
        if (valid_r0) {
            *reinterpret_cast<uint32_t*>(context + out_row0 + d) =
                pack_bf16x2_rn(o_acc[nt][0] * inv_d0, o_acc[nt][1] * inv_d0);
        }
        if (valid_r1) {
            *reinterpret_cast<uint32_t*>(context + out_row1 + d) =
                pack_bf16x2_rn(o_acc[nt][2] * inv_d1, o_acc[nt][3] * inv_d1);
        }
    }
}

// 2. hy4_apply_gate_bf16
// Vectorized uint4 epilogue: out[i] = bf16(x[i]) * bf16(sigmoid(gate[i])).
// Matches mla.cu:gate_value bit-for-bit. Supports gate == nullptr and in-place out == x.
// Grid: (ceil(count / 1024), 1, 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(128, 8) void hy4_apply_gate_bf16(
    const bf16* __restrict__ x,
    const bf16* __restrict__ gate,
    bf16* __restrict__ out,
    int count) {
    const int base = (static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x)) * 8;
    if (base >= count) {
        return;
    }

    const uintptr_t align_bits =
        reinterpret_cast<uintptr_t>(x) |
        reinterpret_cast<uintptr_t>(gate) |
        reinterpret_cast<uintptr_t>(out);

    if (base + 8 <= count && (align_bits & 15u) == 0u) {
        uint4 xv = *reinterpret_cast<const uint4*>(x + base);
        if (gate == nullptr) {
            *reinterpret_cast<uint4*>(out + base) = xv;
            return;
        }
        uint4 gv = *reinterpret_cast<const uint4*>(gate + base);
        uint4 res;
        res.x = gate_bf16x2_exact(xv.x, gv.x);
        res.y = gate_bf16x2_exact(xv.y, gv.y);
        res.z = gate_bf16x2_exact(xv.z, gv.z);
        res.w = gate_bf16x2_exact(xv.w, gv.w);
        *reinterpret_cast<uint4*>(out + base) = res;
        return;
    }

    const int end = min(count, base + 8);
    if (gate == nullptr) {
        for (int i = base; i < end; ++i) {
            out[i] = x[i];
        }
    } else {
        for (int i = base; i < end; ++i) {
            out[i] = gate_bf16_exact(x[i], gate[i]);
        }
    }
}

// 3. hy4_qhd_to_hqd_bf16
// Transposes and optionally slices [rows, heads, src_dim] -> [heads, rows, dst_dim] (dst_dim <= src_dim).
// Designed for extracting Q_nope [Q, H, 256] -> [H, Q, 192] for batched cuBLASLt Q_nope @ W_UK.
// Grid: (ceil(rows / 4), heads, 1), Block: 128 threads (4 warps; 1 warp per query row).
extern "C" __global__ __launch_bounds__(128, 8) void hy4_qhd_to_hqd_bf16(
    const bf16* __restrict__ src,
    bf16* __restrict__ dst,
    int rows,
    int heads,
    int src_dim,
    int dst_dim) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int q = static_cast<int>(blockIdx.x) * 4 + warp;
    const int h = static_cast<int>(blockIdx.y);
    if (q >= rows || h >= heads) {
        return;
    }

    const bf16* src_row = src + (size_t(q) * size_t(heads) + size_t(h)) * size_t(src_dim);
    bf16* dst_row = dst + (size_t(h) * size_t(rows) + size_t(q)) * size_t(dst_dim);

    const bool vec16 =
        ((reinterpret_cast<uintptr_t>(src_row) | reinterpret_cast<uintptr_t>(dst_row)) & 15u) == 0u;
    if (vec16) {
        const int vec_count = dst_dim >> 3;
        for (int v = lane; v < vec_count; v += 32) {
            *reinterpret_cast<uint4*>(dst_row + v * 8) =
                *reinterpret_cast<const uint4*>(src_row + v * 8);
        }
        const int tail_start = vec_count << 3;
        for (int d = tail_start + lane; d < dst_dim; d += 32) {
            dst_row[d] = src_row[d];
        }
    } else {
        for (int d = lane; d < dst_dim; d += 32) {
            dst_row[d] = src_row[d];
        }
    }
}

// 4. hy4_hqd_to_qhd_gated_bf16
// Transposes [heads, rows, dim] -> [rows, heads, dim] and fuses exact sigmoid(gate[rows, heads, dim]).
// Designed for post-cuBLASLt O_hqd [H, Q, 256] -> O_qhd [Q, H, 256] with fused gate in one pass.
// Supports gate == nullptr.
// Grid: (ceil(rows / 4), heads, 1), Block: 128 threads (4 warps; 1 warp per query row).
extern "C" __global__ __launch_bounds__(128, 8) void hy4_hqd_to_qhd_gated_bf16(
    const bf16* __restrict__ src,
    const bf16* __restrict__ gate,
    bf16* __restrict__ dst,
    int rows,
    int heads,
    int dim) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int q = static_cast<int>(blockIdx.x) * 4 + warp;
    const int h = static_cast<int>(blockIdx.y);
    if (q >= rows || h >= heads) {
        return;
    }

    const bf16* src_row = src + (size_t(h) * size_t(rows) + size_t(q)) * size_t(dim);
    const size_t qhd_offset = (size_t(q) * size_t(heads) + size_t(h)) * size_t(dim);
    bf16* dst_row = dst + qhd_offset;
    const bf16* gate_row = (gate != nullptr) ? (gate + qhd_offset) : nullptr;

    const bool vec16 =
        ((reinterpret_cast<uintptr_t>(src_row) |
          reinterpret_cast<uintptr_t>(gate_row) |
          reinterpret_cast<uintptr_t>(dst_row)) & 15u) == 0u;
    if (vec16) {
        const int vec_count = dim >> 3;
        for (int v = lane; v < vec_count; v += 32) {
            const int off = v * 8;
            uint4 xv = *reinterpret_cast<const uint4*>(src_row + off);
            if (gate_row == nullptr) {
                *reinterpret_cast<uint4*>(dst_row + off) = xv;
            } else {
                uint4 gv = *reinterpret_cast<const uint4*>(gate_row + off);
                uint4 res;
                res.x = gate_bf16x2_exact(xv.x, gv.x);
                res.y = gate_bf16x2_exact(xv.y, gv.y);
                res.z = gate_bf16x2_exact(xv.z, gv.z);
                res.w = gate_bf16x2_exact(xv.w, gv.w);
                *reinterpret_cast<uint4*>(dst_row + off) = res;
            }
        }
        const int tail_start = vec_count << 3;
        for (int d = tail_start + lane; d < dim; d += 32) {
            dst_row[d] = (gate_row == nullptr)
                ? src_row[d]
                : gate_bf16_exact(src_row[d], gate_row[d]);
        }
    } else {
        for (int d = lane; d < dim; d += 32) {
            dst_row[d] = (gate_row == nullptr)
                ? src_row[d]
                : gate_bf16_exact(src_row[d], gate_row[d]);
        }
    }
}
