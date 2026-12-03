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
//   1b. hy4_prefill_mla_absorbed_tc_mh4:
//        Multi-head (BH=4) BN=32 2-stage double-buffered cp.async Absorbed FlashMLA prefill kernel
//        with 100% register-resident Q_abs + Q_rope, 1-barrier parallel 4-warp score reduction,
//        3-buffered slot/members metadata, branchless ex2.approx.ftz.f32 online softmax,
//        zero-division SWA ring addressing, and alpha==1.0f O-rescale skip.
//        4 head-groups x 4 warps/head (512 threads, 16 warps) share ONE double-buffered
//        K_lat[2][32, 512] + K_rope[2][32, 64] KV load in dynamic smem (113,152 B = 110.5 KiB).
//        Grid: (ceil(rows / 16), ceil(H / 4), 1), Block: 512 (16 warps), dynamic smem = 113,440 B.
//   1c. hy4_prefill_mla_absorbed_tc_q1h32:
//        Head-packed (Q=1, BH=32) BN=32 2-stage double-buffered cp.async Absorbed FlashMLA prefill
//        kernel. Each CTA processes 1 query across 32 heads packed as M=32 rows (2 M-groups x 16
//        heads x 8 D-warps of 64 dims = 16 warps / 512 threads), sharing 1 KV load across all 32
//        heads with zero multi-query SelectedGroups union bloat and zero members bitmasking.
//        Grid: (rows, ceil(H / 32), 1), Block: 512 (16 warps), dynamic smem = 109,744 B.
//   1d. hy4_prefill_mla_absorbed_tc_q1h32_occ2:
//        2-CTAs/SM occupancy-optimized head-packed (Q=1, BH=32) BN=16 2-stage cp.async Absorbed
//        FlashMLA prefill kernel. 256 threads (8 warps = 2 M-groups x 4 D-warps of 128 dims),
//        <= 128 regs/thread, 47,216 B (46.11 KiB) dynamic smem -> 2 resident CTAs/SM (16 warps/SM,
//        148 CTAs across 74 SMs) + 92 KiB L1 cache/SM, 1-pass Q@K^T, 4-warp score reduction,
//        2-row-per-warp 16-lane parallel softmax, and single-step P@V.
//        Grid: (rows, ceil(H / 32), 1), Block: 256 (8 warps), dynamic smem = 47,216 B.
//   1e. hy4_prefill_mla_absorbed_tc_mh4_occ2:
//        2-CTAs/SM occupancy-optimized multi-head (BH=4 via 2 head-pairs x 2 heads) BN=16 2-stage
//        cp.async Absorbed FlashMLA prefill kernel with exact same 14-arg ABI & grid as mh4.
//        256 threads (8 warps = 2 active heads x 4 D-warps of 128 dims), <= 128 regs/thread,
//        47,648 B (46.53 KiB) dynamic smem -> 2 resident CTAs/SM (16 warps/SM, 148 CTAs across
//        74 SMs) + 92 KiB L1 cache/SM, 1-pass Q@K^T, 2-row-per-warp 16-lane parallel softmax,
//        and single-step P@V.
//        Grid: (ceil(rows / 16), ceil(H / 4), 1), Block: 256 (8 warps), dynamic smem = 47,648 B.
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

constexpr int MLA_MH4_BH = 4;
constexpr int MLA_MH4_BN = 32;
constexpr int MLA_MH4_P_STRIDE = 40;  // 80 B: 16B-aligned, 0 bank conflicts on ldmatrix_x4 & softmax writes
constexpr int MLA_MH4_WARPS_PER_HEAD = 4;
constexpr int MLA_MH4_WARPS = MLA_MH4_BH * MLA_MH4_WARPS_PER_HEAD;  // 16
constexpr int MLA_MH4_THREADS = MLA_MH4_WARPS * 32;                  // 512
constexpr int MLA_MH4_D_PER_WARP = RANK / MLA_MH4_WARPS_PER_HEAD;    // 128

// Dynamic SMEM layout for BN=32 2-stage double-buffered mh4 (113,440 B = 110.78 KiB <= 132 KiB carveout):
// Because Q_abs (32 regs) + Q_rope (4 regs) are 100% register-resident and cp.async.cg bypasses L1,
// zero hot-loop bandwidth touches L1 cache. Warp-0 slot generator state lives in SMEM to save
// 4 registers across all 16 warps (ensuring <= 128 regs/thread with 0 spills).
//   k_lat[2][32*512]*2 (65536) + k_rope[2][32*64]*2 (8192)
// + scores[4][4][16][32]*4 (32768) + p[4][16][40]*2 (5120)
// + slot[3][32]*4 (384) + members[3][32]*4 (384)
// + alpha/row_max/row_den (3 * 256 = 768)
// + grp_cur[32]*4 (128) + grp_cursor[32]*4 (128)
// + ring_base[4]*4 (16) + w0_meta[4]*4 (16) = 113,440 B.
struct alignas(16) Mh4Smem {
    alignas(16) uint16_t k_lat[2][MLA_MH4_BN * RANK];
    alignas(16) uint16_t k_rope[2][MLA_MH4_BN * ROPE];
    alignas(16) float scores[MLA_MH4_BH][MLA_MH4_WARPS_PER_HEAD][MLA_BM][MLA_MH4_BN];
    alignas(16) uint16_t p[MLA_MH4_BH][MLA_BM][MLA_MH4_P_STRIDE];
    alignas(16) int slot[3][MLA_MH4_BN];
    alignas(16) uint32_t members[3][MLA_MH4_BN];
    alignas(16) float alpha[MLA_MH4_BH][MLA_BM];
    alignas(16) float row_max[MLA_MH4_BH][MLA_BM];
    alignas(16) float row_den[MLA_MH4_BH][MLA_BM];
    alignas(16) int grp_cur[32];
    alignas(16) int grp_cursor[32];
    alignas(16) int ring_base[4];  // per-s_buf SWA ring base (race-free 3-buffered)
    alignas(16) int w0_meta[4];    // [0]: dense_offset, [1]: running_ring_base, [2]: use_groups, [3]: last_group
};

static_assert(sizeof(Mh4Smem) == 113440, "Mh4Smem size must match build.py dynamic smem");

constexpr int MLA_Q1H32_BH = 32;
constexpr int MLA_Q1H32_M_GROUPS = 2;
constexpr int MLA_Q1H32_D_WARPS = 8;
constexpr int MLA_Q1H32_BN = 32;
constexpr int MLA_Q1H32_P_STRIDE = 40;  // 80 B: 16B-aligned, 0 bank conflicts on ldmatrix_x4 & softmax writes
constexpr int MLA_Q1H32_WARPS = MLA_Q1H32_M_GROUPS * MLA_Q1H32_D_WARPS;  // 16
constexpr int MLA_Q1H32_THREADS = MLA_Q1H32_WARPS * 32;                  // 512
constexpr int MLA_Q1H32_D_PER_WARP = RANK / MLA_Q1H32_D_WARPS;           // 64

// Dynamic SMEM layout for Q=1, H=32 BN=32 2-stage double-buffered q1h32 (109,744 B = 107.17 KiB <= 132 KiB):
//   k_lat[2][32*512]*2 (65536) + k_rope[2][32*64]*2 (8192)
// + scores[2][8][16][32]*4 (32768) + p[2][16][40]*2 (2560)
// + slot[3][32]*4 (384) + alpha[2][16]*4 (128) + row_den[2][16]*4 (128)
// + tile_valid[4]*4 (16) + ring_base[4]*4 (16) + w0_meta[4]*4 (16) = 109,744 B.
struct alignas(16) Q1H32Smem {
    alignas(16) uint16_t k_lat[2][MLA_Q1H32_BN * RANK];
    alignas(16) uint16_t k_rope[2][MLA_Q1H32_BN * ROPE];
    alignas(16) float scores[MLA_Q1H32_M_GROUPS][MLA_Q1H32_D_WARPS][MLA_BM][MLA_Q1H32_BN];
    alignas(16) uint16_t p[MLA_Q1H32_M_GROUPS][MLA_BM][MLA_Q1H32_P_STRIDE];
    alignas(16) int slot[3][MLA_Q1H32_BN];
    alignas(16) float alpha[MLA_Q1H32_M_GROUPS][MLA_BM];
    alignas(16) float row_den[MLA_Q1H32_M_GROUPS][MLA_BM];
    alignas(16) int tile_valid[4];  // per-s_buf validity flag (1 = tile has >= 1 valid slot, 0 = EOF)
    alignas(16) int ring_base[4];   // per-s_buf SWA ring base (race-free 3-buffered for non-pow2 window)
    alignas(16) int w0_meta[4];     // [0]: cursor (group idx or dense_off), [1]: running_ring_base, [2]: use_groups, [3]: own_group
};

static_assert(sizeof(Q1H32Smem) == 109744, "Q1H32Smem size must match build.py dynamic smem");

constexpr int MLA_Q1H32O2_BH = 32;
constexpr int MLA_Q1H32O2_M_GROUPS = 2;
constexpr int MLA_Q1H32O2_D_WARPS = 4;
constexpr int MLA_Q1H32O2_BN = 16;
constexpr int MLA_Q1H32O2_P_STRIDE = 24;  // 48 B: 16B-aligned, 0 bank conflicts on ldmatrix_x4 & softmax writes
constexpr int MLA_Q1H32O2_WARPS = MLA_Q1H32O2_M_GROUPS * MLA_Q1H32O2_D_WARPS;  // 8
constexpr int MLA_Q1H32O2_THREADS = MLA_Q1H32O2_WARPS * 32;                    // 256
constexpr int MLA_Q1H32O2_D_PER_WARP = RANK / MLA_Q1H32O2_D_WARPS;             // 128

// Dynamic SMEM layout for 2-CTAs/SM Q=1, H=32 BN=16 2-stage q1h32_occ2 (47,216 B = 46.11 KiB):
//   2 CTAs/SM = 94,432 B (92.22 KiB <= 100 KiB GA100 carveout), leaving 92 KiB L1 cache/SM.
//   k_lat[2][16*512]*2 (32768) + k_rope[2][16*64]*2 (4096)
// + scores[2][4][16][16]*4 (8192) + p[2][16][24]*2 (1536)
// + slot[3][16]*4 (192) + alpha[2][16]*4 (128) + row_max[2][16]*4 (128) + row_den[2][16]*4 (128)
// + tile_valid[4]*4 (16) + ring_base[4]*4 (16) + w0_meta[4]*4 (16) = 47,216 B.
struct alignas(16) Q1H32Occ2Smem {
    alignas(16) uint16_t k_lat[2][MLA_Q1H32O2_BN * RANK];
    alignas(16) uint16_t k_rope[2][MLA_Q1H32O2_BN * ROPE];
    alignas(16) float scores[MLA_Q1H32O2_M_GROUPS][MLA_Q1H32O2_D_WARPS][MLA_BM][MLA_Q1H32O2_BN];
    alignas(16) uint16_t p[MLA_Q1H32O2_M_GROUPS][MLA_BM][MLA_Q1H32O2_P_STRIDE];
    alignas(16) int slot[3][MLA_Q1H32O2_BN];
    alignas(16) float alpha[MLA_Q1H32O2_M_GROUPS][MLA_BM];
    alignas(16) float row_max[MLA_Q1H32O2_M_GROUPS][MLA_BM];
    alignas(16) float row_den[MLA_Q1H32O2_M_GROUPS][MLA_BM];
    alignas(16) int tile_valid[4];
    alignas(16) int ring_base[4];
    alignas(16) int w0_meta[4];
};

static_assert(sizeof(Q1H32Occ2Smem) == 47216, "Q1H32Occ2Smem size must match build.py dynamic smem");

constexpr int MLA_MH4O2_BH = 4;
constexpr int MLA_MH4O2_BH_PASS = 2;
constexpr int MLA_MH4O2_WARPS_PER_HEAD = 4;
constexpr int MLA_MH4O2_BN = 16;
constexpr int MLA_MH4O2_P_STRIDE = 24;  // 48 B: 16B-aligned, 0 bank conflicts on ldmatrix_x4 & softmax writes
constexpr int MLA_MH4O2_WARPS = MLA_MH4O2_BH_PASS * MLA_MH4O2_WARPS_PER_HEAD;  // 8
constexpr int MLA_MH4O2_THREADS = MLA_MH4O2_WARPS * 32;                        // 256
constexpr int MLA_MH4O2_D_PER_WARP = RANK / MLA_MH4O2_WARPS_PER_HEAD;          // 128

// Dynamic SMEM layout for 2-CTAs/SM multi-head (BH=4 via 2 head-pairs of 2 heads) BN=16 2-stage
// mh4_occ2 (47,648 B = 46.53 KiB):
//   2 CTAs/SM = 95,296 B (93.06 KiB <= 100 KiB GA100 carveout), leaving 92 KiB L1 cache/SM.
//   k_lat[2][16*512]*2 (32768) + k_rope[2][16*64]*2 (4096)
// + scores[2][4][16][16]*4 (8192) + p[2][16][24]*2 (1536)
// + slot[3][16]*4 (192) + members[3][16]*4 (192)
// + alpha/row_max/row_den (3 * 128 = 384)
// + grp_cur[32]*4 (128) + grp_cursor[32]*4 (128)
// + ring_base[4]*4 (16) + w0_meta[4]*4 (16) = 47,648 B.
struct alignas(16) Mh4Occ2Smem {
    alignas(16) uint16_t k_lat[2][MLA_MH4O2_BN * RANK];
    alignas(16) uint16_t k_rope[2][MLA_MH4O2_BN * ROPE];
    alignas(16) float scores[MLA_MH4O2_BH_PASS][MLA_MH4O2_WARPS_PER_HEAD][MLA_BM][MLA_MH4O2_BN];
    alignas(16) uint16_t p[MLA_MH4O2_BH_PASS][MLA_BM][MLA_MH4O2_P_STRIDE];
    alignas(16) int slot[3][MLA_MH4O2_BN];
    alignas(16) uint32_t members[3][MLA_MH4O2_BN];
    alignas(16) float alpha[MLA_MH4O2_BH_PASS][MLA_BM];
    alignas(16) float row_max[MLA_MH4O2_BH_PASS][MLA_BM];
    alignas(16) float row_den[MLA_MH4O2_BH_PASS][MLA_BM];
    alignas(16) int grp_cur[32];
    alignas(16) int grp_cursor[32];
    alignas(16) int ring_base[4];
    alignas(16) int w0_meta[4];
};

static_assert(sizeof(Mh4Occ2Smem) == 47648, "Mh4Occ2Smem size must match build.py dynamic smem");

__device__ __forceinline__ void head_group_sync(int head_grp) {
    asm volatile("bar.sync %0, 128;\n" :: "r"(head_grp + 1) : "memory");
}

__device__ __forceinline__ void m_group_sync(int m_grp) {
    asm volatile("bar.sync %0, 256;\n" :: "r"(m_grp + 1) : "memory");
}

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

// 1b. hy4_prefill_mla_absorbed_tc_mh4
// Multi-head (BH=4) BN=32 2-stage cp.async double-buffered Absorbed FlashMLA prefill
// with 100% register-resident Q_abs (32 regs) + Q_rope (4 regs), 1-barrier parallel 4-warp
// score reduction, 3-buffered slot/members metadata, branchless ex2.approx.ftz.f32 online
// softmax, zero-division SWA ring addressing, and alpha==1.0f O-rescale skip.
// Grid: (ceil(rows / 16), ceil(heads / 4), 1), Block: 512 threads (16 warps = 4 heads x 4 warps),
// Dynamic shared memory: sizeof(Mh4Smem) = 113,440 B (110.78 KiB <= 132 KiB; static smem = 0 B).
// Layouts & 14-arg ABI identical to Wave N9/N10 mh4.
extern "C" __global__ __launch_bounds__(MLA_MH4_THREADS, 1) void hy4_prefill_mla_absorbed_tc_mh4(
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
    int page_stride_rows,
    int heads) {
    if (static_cast<int>(blockIdx.x) * MLA_BM >= rows ||
        static_cast<int>(blockIdx.y) * MLA_MH4_BH >= heads) {
        return;
    }

    extern __shared__ uint8_t raw_smem[];
    Mh4Smem* smem = reinterpret_cast<Mh4Smem*>(raw_smem);

    // Preload 100% of this warp's 128-dim Q_abs[16, 128] (32 regs) + 16-dim Q_rope[16, 64] (4 regs)
    // once into registers. Scoped temporaries avoid keeping prologue addresses live across the loop.
    uint32_t q_reg[8][4];
    uint32_t qr_reg[4];
    {
        const int q0 = static_cast<int>(blockIdx.x) * MLA_BM;
        const int h0 = static_cast<int>(blockIdx.y) * MLA_MH4_BH;
        const int tile_rows = min(MLA_BM, rows - q0);
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int head_grp = warp >> 2;
        const int lwarp = warp & 3;
        const int h = h0 + head_grp;
        const bool valid_h = (h < heads);
        const int r0 = lane >> 2;
        const int r1 = r0 + 8;
        const int tid_g = lane & 3;
        const bool valid_r0 = valid_h && (r0 < tile_rows);
        const bool valid_r1 = valid_h && (r1 < tile_rows);
        const int d_base = lwarp * MLA_MH4_D_PER_WARP;

        const size_t q_head_base = valid_h ? (size_t(h) * size_t(rows)) : 0u;
        const bf16* q_abs_p0 = q_absorbed + (q_head_base + size_t(q0 + r0)) * RANK;
        const bf16* q_abs_p1 = q_absorbed + (q_head_base + size_t(q0 + r1)) * RANK;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int col0 = d_base + kt * 16 + 2 * tid_g;
            const int col1 = col0 + 8;
            q_reg[kt][0] = valid_r0 ? *reinterpret_cast<const uint32_t*>(q_abs_p0 + col0) : 0u;
            q_reg[kt][1] = valid_r1 ? *reinterpret_cast<const uint32_t*>(q_abs_p1 + col0) : 0u;
            q_reg[kt][2] = valid_r0 ? *reinterpret_cast<const uint32_t*>(q_abs_p0 + col1) : 0u;
            q_reg[kt][3] = valid_r1 ? *reinterpret_cast<const uint32_t*>(q_abs_p1 + col1) : 0u;
        }

        const size_t qr_row0 = valid_r0
            ? ((size_t(q0 + r0) * size_t(heads) + size_t(h)) * Q_WIDTH + NOPE)
            : 0u;
        const size_t qr_row1 = valid_r1
            ? ((size_t(q0 + r1) * size_t(heads) + size_t(h)) * Q_WIDTH + NOPE)
            : 0u;
        const int rcol0 = lwarp * 16 + 2 * tid_g;
        const int rcol1 = rcol0 + 8;
        qr_reg[0] = valid_r0 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row0 + rcol0) : 0u;
        qr_reg[1] = valid_r1 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row1 + rcol0) : 0u;
        qr_reg[2] = valid_r0 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row0 + rcol1) : 0u;
        qr_reg[3] = valid_r1 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row1 + rcol1) : 0u;

        // Initialize per-head online softmax state in smem in base-2 log space.
        if (lane == 0) {
            const float sink_log2 = valid_h ? (sinks[h] * LOG2E) : 0.0f;
#pragma unroll
            for (int r_idx = 0; r_idx < 4; ++r_idx) {
                const int q_local = lwarp * 4 + r_idx;
                smem->row_max[head_grp][q_local] = sink_log2;
                smem->row_den[head_grp][q_local] = 1.0f;
            }
        }

        // Initialize warp-0 slot generator & SWA ring state in SMEM (0 live regs across warps 1..15).
        if (warp == 0) {
            const int first_q = past + q0;
            const int last_q = first_q + tile_rows - 1;
            const int last_group = last_q / POOL;
            const bool use_groups =
                (window == 0) && (groups != nullptr) && (budget > 0) && (last_group >= budget);
            const int dense_left = (window > 0) ? max(0, first_q + 1 - window) : 0;
            smem->grp_cursor[lane] = 0;
            smem->grp_cur[lane] = use_groups
                ? read_group_entry(groups, q0, tile_rows, budget, last_group, lane, 0)
                : INT_MAX;
            if (lane == 0) {
                smem->w0_meta[0] = 0;  // dense_offset
                smem->w0_meta[1] = (window > 0) ? (dense_left % window) : 0;  // ring_tile_base
                smem->w0_meta[2] = use_groups ? 1 : 0;  // hoisted use_groups flag
                smem->w0_meta[3] = last_group;
            }
        }
    }

    // Output accumulator O[16, 128] for this warp's 128-dim latent slice (64 float regs).
    float o_acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    auto fill_tile_slots = [&](int s_buf) {
        const int tid = static_cast<int>(threadIdx.x);
        if ((tid >> 5) != 0) {
            return;
        }
        const int lane = tid & 31;
        const int q0 = static_cast<int>(blockIdx.x) * MLA_BM;
        const int tile_rows = min(MLA_BM, rows - q0);
        const int first_q = past + q0;
        const int last_q = first_q + tile_rows - 1;
        const int last_group = smem->w0_meta[3];
        const bool use_groups = (smem->w0_meta[2] != 0);
        if (use_groups) {
            int g_cur = smem->grp_cur[lane];
            int g_cursor = smem->grp_cursor[lane];
#pragma unroll 1
            for (int j = 0; j < MLA_MH4_BN / POOL; ++j) {
                int g = __reduce_min_sync(0xffffffffu, g_cur);
                uint32_t members = __ballot_sync(0xffffffffu, g_cur == g && g != INT_MAX);
                if (lane < POOL) {
                    int pos = (g != INT_MAX) ? (g * POOL + lane) : -1;
                    smem->slot[s_buf][j * POOL + lane] = (pos <= last_q) ? pos : -1;
                    smem->members[s_buf][j * POOL + lane] = members;
                }
                if (g_cur == g && g != INT_MAX) {
                    ++g_cursor;
                    g_cur = read_group_entry(
                        groups, q0, tile_rows, budget, last_group, lane, g_cursor);
                }
            }
            smem->grp_cur[lane] = g_cur;
            smem->grp_cursor[lane] = g_cursor;
        } else {
            const int dense_left = (window > 0) ? max(0, first_q + 1 - window) : 0;
            const int dense_off = smem->w0_meta[0];
            int pos = dense_left + dense_off + lane;
            smem->slot[s_buf][lane] = (pos <= last_q) ? pos : -1;
            smem->members[s_buf][lane] = 0xFFFFu;
            if (lane == 0) {
                smem->w0_meta[0] = dense_off + MLA_MH4_BN;
                if (window > 0 && ((window & (window - 1)) != 0)) {
                    int rb = smem->w0_meta[1];
                    smem->ring_base[s_buf] = rb;
                    rb += MLA_MH4_BN;
                    while (rb >= window) {
                        rb -= window;
                    }
                    smem->w0_meta[1] = rb;
                }
            }
        }
    };

    // Cooperative 16-warp BN=32 KV loader: each warp copies 2 KV rows (warp, warp + 16).
    auto issue_kv_load = [&](int kv_buf, int s_buf) {
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const bool win_pow2 = (window > 0) && ((window & (window - 1)) == 0);
        const int win_mask = window - 1;
        const int ring_base = (window > 0 && !win_pow2) ? smem->ring_base[s_buf] : 0;
#pragma unroll 1
        for (int iter = 0; iter < 2; ++iter) {
            const int r = warp + iter * MLA_MH4_WARPS;
            const int slot = smem->slot[s_buf][r];
            const bool valid = (slot >= 0);
            const bf16* src_row = chunk;
            if (valid) {
                if (slot >= past) {
                    src_row = chunk + size_t(slot - past) * PACKED;
                } else if (window > 0) {
                    int ring_idx;
                    if (win_pow2) {
                        ring_idx = slot & win_mask;
                    } else {
                        ring_idx = ring_base + r;
                        while (ring_idx >= window) {
                            ring_idx -= window;
                        }
                    }
                    src_row = old + size_t(ring_idx) * PACKED;
                } else {
                    int page = pages[slot >> 6];
                    int in_page = slot & (PAGE_ROWS - 1);
                    src_row = old + (size_t(page) * size_t(page_stride_rows) + size_t(in_page)) * PACKED;
                }
            }
            const int r_swiz = r & 7;

            const int c0 = lane;
            const int swiz0 = c0 ^ r_swiz;
            cp_async_cg_16_zfill(
                smem_u32(smem->k_lat[kv_buf] + r * RANK + swiz0 * 8),
                src_row + c0 * 8,
                valid);

            const int c1 = 32 + lane;
            const int swiz1 = c1 ^ r_swiz;
            cp_async_cg_16_zfill(
                smem_u32(smem->k_lat[kv_buf] + r * RANK + swiz1 * 8),
                src_row + c1 * 8,
                valid);

            if (lane < 8) {
                const int swiz_r = lane ^ r_swiz;
                cp_async_cg_16_zfill(
                    smem_u32(smem->k_rope[kv_buf] + r * ROPE + swiz_r * 8),
                    src_row + RANK + lane * 8,
                    valid);
            }
        }
        cp_async_commit();
    };

    // Prologue: populate tile 0 slots, kick off stage-0 cp.async, and overlap tile 1 slot fill.
    fill_tile_slots(0);
    __syncthreads();

    if (smem->slot[0][0] >= 0) {
        issue_kv_load(0, 0);
        fill_tile_slots(1);
        __syncthreads();

        // Single packed state register: bit 0 = kv_curr, bits [2:1]=s_curr, [4:3]=s_next, [6:5]=s_next2.
        uint32_t pipe_state = (0u) | (0u << 1) | (1u << 3) | (2u << 5);

        while (true) {
            const int kv_curr = static_cast<int>(pipe_state & 1u);
            const int kv_next = kv_curr ^ 1;
            const int s_curr = static_cast<int>((pipe_state >> 1) & 3u);
            const int s_next = static_cast<int>((pipe_state >> 3) & 3u);
            const int s_next2 = static_cast<int>((pipe_state >> 5) & 3u);
            const bool has_next = (smem->slot[s_next][0] >= 0);

            // 1. Issue tile `next` cp.async into smem[kv_next] before waiting on tile `curr`.
            if (has_next) {
                issue_kv_load(kv_next, s_next);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int head_grp = warp >> 2;
            const int lwarp = warp & 3;
            const int d_base = lwarp * MLA_MH4_D_PER_WARP;

            // 2. Partial Q @ K^T via SM80 Tensor Core MMA: [16, 128] x [128, 32] -> [16, 32].
            // Computed as two N=16 halves using s_acc[2][4] (8 regs) so 100% of Q_abs (32 regs)
            // + Q_rope (4 regs) + O_acc (64 regs) stay in registers with ZERO spills.
            {
                const int ld_mat = lane >> 3;
                const int ld_row = lane & 7;
                const int r0 = lane >> 2;
                const int r1 = r0 + 8;
                const int tid_g = lane & 3;
                const int k_row_qk0 = ((ld_mat >> 1) * 8) + ld_row;
                const int k_row_qk_swiz = k_row_qk0 & 7;
                const int swiz_rope_chunk = (((lwarp * 16) >> 3) + (ld_mat & 1)) ^ k_row_qk_swiz;

#pragma unroll 1
                for (int n_half = 0; n_half < 2; ++n_half) {
                    float s_acc[2][4];
                    s_acc[0][0] = 0.0f; s_acc[0][1] = 0.0f; s_acc[0][2] = 0.0f; s_acc[0][3] = 0.0f;
                    s_acc[1][0] = 0.0f; s_acc[1][1] = 0.0f; s_acc[1][2] = 0.0f; s_acc[1][3] = 0.0f;

                    const int k_row_qk = n_half * 16 + k_row_qk0;

                    const uint32_t k_lat_base =
                        smem_u32(smem->k_lat[kv_curr] + k_row_qk * RANK + d_base);
                    const uint32_t k_offs[4] = {
                        (((0u + (ld_mat & 1)) ^ k_row_qk_swiz) << 4),
                        (((2u + (ld_mat & 1)) ^ k_row_qk_swiz) << 4),
                        (((4u + (ld_mat & 1)) ^ k_row_qk_swiz) << 4),
                        (((6u + (ld_mat & 1)) ^ k_row_qk_swiz) << 4),
                    };

                    // Paired LDSM + 4x HMMA: issue both [addr] and [addr+128] back-to-back
                    // to hide SMEM latency while sharing 1 address register per pair.
                    {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        ldmatrix_x4(
                            b0_0, b1_0, b0_1, b1_1,
                            smem_u32(smem->k_rope[kv_curr] + k_row_qk * ROPE + swiz_rope_chunk * 8));
                        mma_m16n8k16_bf16(s_acc[0], qr_reg, b0_0, b1_0);
                        mma_m16n8k16_bf16(s_acc[1], qr_reg, b0_1, b1_1);
                    }

#pragma unroll
                    for (int kp = 0; kp < 4; ++kp) {
                        const uint32_t k_addr = k_lat_base + k_offs[kp];
                        uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                        ldmatrix_x4(a0, a1, a2, a3, k_addr);
                        ldmatrix_x4(c0, c1, c2, c3, k_addr + 128u);
                        mma_m16n8k16_bf16(s_acc[0], q_reg[kp], a0, a1);
                        mma_m16n8k16_bf16(s_acc[1], q_reg[kp], a2, a3);
                        mma_m16n8k16_bf16(s_acc[0], q_reg[kp + 4], c0, c1);
                        mma_m16n8k16_bf16(s_acc[1], q_reg[kp + 4], c2, c3);
                    }

#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int col_pair = (n_half * 2 + nt) * 4 + tid_g;
                        const int swiz0 = col_pair ^ ((r0 & 3) << 2);
                        const int swiz1 = col_pair ^ ((r1 & 3) << 2);
                        *reinterpret_cast<float2*>(&smem->scores[head_grp][lwarp][r0][swiz0 * 2]) =
                            make_float2(s_acc[nt][0], s_acc[nt][1]);
                        *reinterpret_cast<float2*>(&smem->scores[head_grp][lwarp][r1][swiz1 * 2]) =
                            make_float2(s_acc[nt][2], s_acc[nt][3]);
                    }
                }
            }
            head_group_sync(head_grp);

            // 3. Online FlashAttention-2 softmax in base-2 log space via ex2.approx.ftz.f32.
            // Each of the 4 lwarps owns 4 query rows; 32 lanes map 1:1 to BN=32 keys.
            {
                const int q0 = static_cast<int>(blockIdx.x) * MLA_BM;
                const int h = static_cast<int>(blockIdx.y) * MLA_MH4_BH + head_grp;
                const bool valid_h = (h < heads);
                const int tile_rows = min(MLA_BM, rows - q0);
                const int first_q = past + q0;
                const bool use_groups = (smem->w0_meta[2] != 0);
                const int key_slot = smem->slot[s_curr][lane];
                const uint32_t key_members = smem->members[s_curr][lane];
                const int col_pair_sm = lane >> 1;
                const int col_sub_sm = lane & 1;

#pragma unroll 1
                for (int r_idx = 0; r_idx < 4; ++r_idx) {
                    const int q_local = lwarp * 4 + r_idx;
                    const int pos_q = first_q + q_local;
                    bool valid = valid_h && (q_local < tile_rows) && (key_slot >= 0) && (key_slot <= pos_q);
                    if (use_groups) {
                        valid = valid && ((key_members & (1u << q_local)) != 0u);
                    } else if (window > 0) {
                        valid = valid && (key_slot > pos_q - window);
                    }

                    const int swiz_c = ((col_pair_sm ^ ((q_local & 3) << 2)) << 1) | col_sub_sm;
                    const float dot =
                        (smem->scores[head_grp][0][q_local][swiz_c] +
                         smem->scores[head_grp][2][q_local][swiz_c]) +
                        (smem->scores[head_grp][1][q_local][swiz_c] +
                         smem->scores[head_grp][3][q_local][swiz_c]);
                    const float score = valid ? (dot * ATTN_SCALE_LOG2E) : -CUDART_INF_F;
                    const float tile_max = warp_reduce_max(score);
                    const float prev_max = smem->row_max[head_grp][q_local];
                    const float next_max = fmaxf(prev_max, tile_max);
                    const float alpha = (next_max > prev_max)
                        ? fast_exp2f(prev_max - next_max)
                        : 1.0f;
                    const float prob = valid ? fast_exp2f(score - next_max) : 0.0f;
                    const float tile_sum = warp_reduce_sum(prob);

                    bf16 p_bf16 = rounded(prob);
                    smem->p[head_grp][q_local][lane] = *reinterpret_cast<const uint16_t*>(&p_bf16);
                    if (lane == 0) {
                        smem->alpha[head_grp][q_local] = alpha;
                        smem->row_max[head_grp][q_local] = next_max;
                        smem->row_den[head_grp][q_local] =
                            fmaf(smem->row_den[head_grp][q_local], alpha, tile_sum);
                    }
                }
            }
            // Per-head-group barrier only (4 warps): publishes p[head_grp] & alpha[head_grp].
            head_group_sync(head_grp);

            if (has_next) {
                fill_tile_slots(s_next2);
            }

            // 4. Rescale O accumulators (skipping exact 1.0f halves) and accumulate
            // O += P[16, 32] @ K_lat[32, 128] via SM80 Tensor Core MMA.
            {
                const int r0 = lane >> 2;
                const float a0 = smem->alpha[head_grp][r0];
                if (__any_sync(0xffffffffu, a0 != 1.0f)) {
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        o_acc[nt][0] *= a0;
                        o_acc[nt][1] *= a0;
                    }
                }
                const float a1 = smem->alpha[head_grp][r0 + 8];
                if (__any_sync(0xffffffffu, a1 != 1.0f)) {
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        o_acc[nt][2] *= a1;
                        o_acc[nt][3] *= a1;
                    }
                }

                const int ld_mat = lane >> 3;
                const int ld_row = lane & 7;
                const int p_row_pv = (ld_mat & 1) * 8 + ld_row;
                const int v_row_pv_swiz = p_row_pv & 7;

#pragma unroll 1
                for (int kt = 0; kt < 2; ++kt) {
                    const int k0 = kt * 16;
                    const int p_col_pv = k0 + (ld_mat >> 1) * 8;
                    uint32_t p_reg[4];
                    ldmatrix_x4(
                        p_reg[0], p_reg[1], p_reg[2], p_reg[3],
                        smem_u32(&smem->p[head_grp][p_row_pv][p_col_pv]));

                    const uint32_t v_lat_base =
                        smem_u32(smem->k_lat[kv_curr] + (k0 + p_row_pv) * RANK + d_base);
                    const uint32_t v_offs[4] = {
                        (((0u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                        (((2u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                        (((4u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                        (((6u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                    };

                    // Paired LDSM.MT88 + 4x HMMA: issue both [addr] and [addr+128] back-to-back
                    // to hide SMEM latency across 4 independent O accumulators.
#pragma unroll
                    for (int vp = 0; vp < 4; ++vp) {
                        const uint32_t v_addr = v_lat_base + v_offs[vp];
                        uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                        ldmatrix_x4_trans(a0, a1, a2, a3, v_addr);
                        ldmatrix_x4_trans(c0, c1, c2, c3, v_addr + 128u);
                        mma_m16n8k16_bf16(o_acc[vp * 2 + 0], p_reg, a0, a1);
                        mma_m16n8k16_bf16(o_acc[vp * 2 + 1], p_reg, a2, a3);
                        mma_m16n8k16_bf16(o_acc[(vp + 4) * 2 + 0], p_reg, c0, c1);
                        mma_m16n8k16_bf16(o_acc[(vp + 4) * 2 + 1], p_reg, c2, c3);
                    }
                }
            }

            // Ensure all warps finish reading smem->k_lat[kv_curr] AND publish warp-0's refill of
            // smem->slot[s_next2] before the next iteration overwrites smem->k_lat[kv_curr].
            __syncthreads();
            if (!has_next) {
                break;
            }
            pipe_state =
                static_cast<uint32_t>(kv_next) |
                (static_cast<uint32_t>(s_next) << 1) |
                (static_cast<uint32_t>(s_next2) << 3) |
                (static_cast<uint32_t>(s_curr) << 5);
        }
    }

    const int q0 = static_cast<int>(blockIdx.x) * MLA_BM;
    const int tile_rows = min(MLA_BM, rows - q0);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head_grp = warp >> 2;
    const int lwarp = warp & 3;
    const int h = static_cast<int>(blockIdx.y) * MLA_MH4_BH + head_grp;
    const bool valid_h = (h < heads);
    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int tid_g = lane & 3;
    const bool valid_r0 = valid_h && (r0 < tile_rows);
    const bool valid_r1 = valid_h && (r1 < tile_rows);

    const float d0 = smem->row_den[head_grp][r0];
    const float d1 = smem->row_den[head_grp][r1];
    const float inv_d0 = (valid_r0 && d0 > 0.0f) ? (1.0f / d0) : 0.0f;
    const float inv_d1 = (valid_r1 && d1 > 0.0f) ? (1.0f / d1) : 0.0f;

    const size_t out_head_base = valid_h ? (size_t(h) * size_t(rows)) : 0u;
    const size_t out_row0 = (out_head_base + size_t(q0 + r0)) * RANK;
    const size_t out_row1 = (out_head_base + size_t(q0 + r1)) * RANK;

#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int d = lwarp * MLA_MH4_D_PER_WARP + nt * 8 + 2 * tid_g;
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

// 1c. hy4_prefill_mla_absorbed_tc_q1h32
// Head-packed (Q=1, BH=32) BN=32 2-stage cp.async double-buffered Absorbed FlashMLA prefill.
// Packs 32 heads of a SINGLE query q = blockIdx.x into the M=32 rows of HMMA.16816 (2 M-groups
// x 16 heads x 8 D-warps of 64 dims = 16 warps / 512 threads). All 32 heads share ONE KV tile
// load and the exact per-query budget=512 SelectedGroups list with zero multi-query union bloat
// and zero members bitmasking.
// Grid: (rows, ceil(heads / 32), 1), Block: 512 threads (16 warps),
// Dynamic shared memory: sizeof(Q1H32Smem) = 109,744 B (107.17 KiB <= 132 KiB; static smem = 0 B).
// Exact 14-arg ABI identical to hy4_prefill_mla_absorbed_tc_mh4.
extern "C" __global__ __launch_bounds__(MLA_Q1H32_THREADS, 1) void hy4_prefill_mla_absorbed_tc_q1h32(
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
    int page_stride_rows,
    int heads) {
    const int q = static_cast<int>(blockIdx.x);
    const int h0 = static_cast<int>(blockIdx.y) * MLA_Q1H32_BH;
    if (q >= rows || h0 >= heads) {
        return;
    }

    extern __shared__ uint8_t raw_smem[];
    Q1H32Smem* smem = reinterpret_cast<Q1H32Smem*>(raw_smem);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m_grp = warp >> 3;          // 0 or 1 (16 heads each)
    const int d_grp = warp & 7;           // 0..7 (64 latent dims each)
    const int h_base = h0 + m_grp * MLA_BM;
    const int d_base = d_grp * MLA_Q1H32_D_PER_WARP;

    // 100% register-resident Q_abs[16, 64] (16 regs) + Q_rope[16, 16] (4 regs for d_grp < 4).
    uint32_t q_reg[4][4];
    uint32_t qr_reg[4] = {0u, 0u, 0u, 0u};
    float row_max[2];
    float row_den[2] = {1.0f, 1.0f};
    {
        const int r0 = lane >> 2;
        const int r1 = r0 + 8;
        const int tid_g = lane & 3;
        const int h_r0 = h_base + r0;
        const int h_r1 = h_base + r1;
        const bool valid_h0 = (h_r0 < heads);
        const bool valid_h1 = (h_r1 < heads);

        const bf16* q_abs_p0 = q_absorbed + (valid_h0 ? ((size_t(h_r0) * size_t(rows) + size_t(q)) * RANK) : 0u);
        const bf16* q_abs_p1 = q_absorbed + (valid_h1 ? ((size_t(h_r1) * size_t(rows) + size_t(q)) * RANK) : 0u);
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int col0 = d_base + kt * 16 + 2 * tid_g;
            const int col1 = col0 + 8;
            q_reg[kt][0] = valid_h0 ? *reinterpret_cast<const uint32_t*>(q_abs_p0 + col0) : 0u;
            q_reg[kt][1] = valid_h1 ? *reinterpret_cast<const uint32_t*>(q_abs_p1 + col0) : 0u;
            q_reg[kt][2] = valid_h0 ? *reinterpret_cast<const uint32_t*>(q_abs_p0 + col1) : 0u;
            q_reg[kt][3] = valid_h1 ? *reinterpret_cast<const uint32_t*>(q_abs_p1 + col1) : 0u;
        }

        if (d_grp < 4) {
            const size_t qr_row0 = valid_h0
                ? ((size_t(q) * size_t(heads) + size_t(h_r0)) * Q_WIDTH + NOPE)
                : 0u;
            const size_t qr_row1 = valid_h1
                ? ((size_t(q) * size_t(heads) + size_t(h_r1)) * Q_WIDTH + NOPE)
                : 0u;
            const int rcol0 = d_grp * 16 + 2 * tid_g;
            const int rcol1 = rcol0 + 8;
            qr_reg[0] = valid_h0 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row0 + rcol0) : 0u;
            qr_reg[1] = valid_h1 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row1 + rcol0) : 0u;
            qr_reg[2] = valid_h0 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row0 + rcol1) : 0u;
            qr_reg[3] = valid_h1 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row1 + rcol1) : 0u;
        }

        // Per-warp online softmax state in registers for its 2 assigned heads: d_grp * 2 + {0, 1}.
        const int h_sm0 = h_base + d_grp * 2 + 0;
        const int h_sm1 = h_base + d_grp * 2 + 1;
        row_max[0] = (h_sm0 < heads) ? (sinks[h_sm0] * LOG2E) : 0.0f;
        row_max[1] = (h_sm1 < heads) ? (sinks[h_sm1] * LOG2E) : 0.0f;

        // Initialize warp-0 slot generator & SWA ring state in SMEM.
        if (warp == 0 && lane == 0) {
            const int pos_q = past + q;
            const int own_group = pos_q / POOL;
            const bool use_groups =
                (window == 0) && (groups != nullptr) && (budget > 0) && (own_group >= budget);
            const int dense_left = (window > 0) ? max(0, pos_q + 1 - window) : 0;
            smem->w0_meta[0] = 0;  // cursor: next group index (use_groups) or dense_offset
            smem->w0_meta[1] = (window > 0) ? (dense_left % window) : 0;
            smem->w0_meta[2] = use_groups ? 1 : 0;
            smem->w0_meta[3] = own_group;
        }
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

    auto fill_tile_slots = [&](int s_buf) {
        if (warp != 0) {
            return;
        }
        const int pos_q = past + q;
        const bool use_groups = (smem->w0_meta[2] != 0);
        if (use_groups) {
            const int own_group = smem->w0_meta[3];
            int g_cursor = smem->w0_meta[0];
            const int* q_groups = groups + size_t(q) * size_t(budget);
            int slot_val = -1;
            bool any_valid = false;
            while (g_cursor < budget) {
                const int g_idx = g_cursor + (lane >> 2);
                int slot = -1;
                if (g_idx < budget) {
                    const int g = q_groups[g_idx];
                    if (g >= 0 && g <= own_group) {
                        const int pos = g * POOL + (lane & 3);
                        if (pos <= pos_q) {
                            slot = pos;
                        }
                    }
                }
                g_cursor += (MLA_Q1H32_BN / POOL);
                if (__any_sync(0xffffffffu, slot >= 0)) {
                    slot_val = slot;
                    any_valid = true;
                    break;
                }
            }
            smem->slot[s_buf][lane] = slot_val;
            if (lane == 0) {
                smem->w0_meta[0] = g_cursor;
                smem->tile_valid[s_buf] = any_valid ? 1 : 0;
            }
        } else {
            const int dense_left = (window > 0) ? max(0, pos_q + 1 - window) : 0;
            const int dense_off = smem->w0_meta[0];
            const int pos = dense_left + dense_off + lane;
            smem->slot[s_buf][lane] = (pos <= pos_q) ? pos : -1;
            if (lane == 0) {
                smem->tile_valid[s_buf] = (dense_left + dense_off <= pos_q) ? 1 : 0;
                smem->w0_meta[0] = dense_off + MLA_Q1H32_BN;
                if (window > 0 && ((window & (window - 1)) != 0)) {
                    int rb = smem->w0_meta[1];
                    smem->ring_base[s_buf] = rb;
                    rb += MLA_Q1H32_BN;
                    while (rb >= window) {
                        rb -= window;
                    }
                    smem->w0_meta[1] = rb;
                }
            }
        }
    };

    // Cooperative 16-warp BN=32 KV loader: each warp copies 2 KV rows (warp, warp + 16).
    auto issue_kv_load = [&](int kv_buf, int s_buf) {
        const bool win_pow2 = (window > 0) && ((window & (window - 1)) == 0);
        const int win_mask = window - 1;
        const int ring_base = (window > 0 && !win_pow2) ? smem->ring_base[s_buf] : 0;
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int r = warp + iter * MLA_Q1H32_WARPS;
            const int slot = smem->slot[s_buf][r];
            const bool valid = (slot >= 0);
            const bf16* src_row = chunk;
            if (valid) {
                if (slot >= past) {
                    src_row = chunk + size_t(slot - past) * PACKED;
                } else if (window > 0) {
                    int ring_idx;
                    if (win_pow2) {
                        ring_idx = slot & win_mask;
                    } else {
                        ring_idx = ring_base + r;
                        while (ring_idx >= window) {
                            ring_idx -= window;
                        }
                    }
                    src_row = old + size_t(ring_idx) * PACKED;
                } else {
                    const int page = pages[slot >> 6];
                    const int in_page = slot & (PAGE_ROWS - 1);
                    src_row = old + (size_t(page) * size_t(page_stride_rows) + size_t(in_page)) * PACKED;
                }
            }
            const int r_swiz = r & 7;

            const int c0 = lane;
            const int swiz0 = c0 ^ r_swiz;
            cp_async_cg_16_zfill(
                smem_u32(smem->k_lat[kv_buf] + r * RANK + swiz0 * 8),
                src_row + c0 * 8,
                valid);

            const int c1 = 32 + lane;
            const int swiz1 = c1 ^ r_swiz;
            cp_async_cg_16_zfill(
                smem_u32(smem->k_lat[kv_buf] + r * RANK + swiz1 * 8),
                src_row + c1 * 8,
                valid);

            if (lane < 8) {
                const int swiz_r = lane ^ r_swiz;
                cp_async_cg_16_zfill(
                    smem_u32(smem->k_rope[kv_buf] + r * ROPE + swiz_r * 8),
                    src_row + RANK + lane * 8,
                    valid);
            }
        }
        cp_async_commit();
    };

    // Prologue: populate tile 0 slots, kick off stage-0 cp.async, and overlap tile 1 slot fill.
    fill_tile_slots(0);
    __syncthreads();

    if (smem->tile_valid[0] != 0) {
        issue_kv_load(0, 0);
        fill_tile_slots(1);
        __syncthreads();

        uint32_t pipe_state = (0u) | (0u << 1) | (1u << 3) | (2u << 5);

        while (true) {
            const int kv_curr = static_cast<int>(pipe_state & 1u);
            const int kv_next = kv_curr ^ 1;
            const int s_curr = static_cast<int>((pipe_state >> 1) & 3u);
            const int s_next = static_cast<int>((pipe_state >> 3) & 3u);
            const int s_next2 = static_cast<int>((pipe_state >> 5) & 3u);
            const bool has_next = (smem->tile_valid[s_next] != 0);

            // 1. Issue tile `next` cp.async into smem[kv_next] before waiting on tile `curr`.
            if (has_next) {
                issue_kv_load(kv_next, s_next);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            // 2. Partial Q @ K^T via SM80 Tensor Core MMA: [16, 64] x [64, 32] -> [16, 32] in 1 pass.
            {
                const int ld_mat = lane >> 3;
                const int ld_row = lane & 7;
                const int r0 = lane >> 2;
                const int r1 = r0 + 8;
                const int tid_g = lane & 3;
                const int k_row_0 = ((ld_mat >> 1) * 8) + ld_row;
                const int k_row_swiz = k_row_0 & 7;

                float s_acc[4][4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s_acc[nt][0] = 0.0f;
                    s_acc[nt][1] = 0.0f;
                    s_acc[nt][2] = 0.0f;
                    s_acc[nt][3] = 0.0f;
                }

                // Warps with d_grp < 4 add their 16-dim slice of Q_rope @ K_rope^T directly into s_acc.
                if (d_grp < 4) {
                    const int swiz_rope_chunk = (((d_grp * 16) >> 3) + (ld_mat & 1)) ^ k_row_swiz;
                    const uint32_t kr_addr =
                        smem_u32(smem->k_rope[kv_curr] + k_row_0 * ROPE + swiz_rope_chunk * 8);
                    uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                    ldmatrix_x4(a0, a1, a2, a3, kr_addr);
                    ldmatrix_x4(c0, c1, c2, c3, kr_addr + 2048u);  // +16 rows * 64 bf16 * 2 B
                    mma_m16n8k16_bf16(s_acc[0], qr_reg, a0, a1);
                    mma_m16n8k16_bf16(s_acc[1], qr_reg, a2, a3);
                    mma_m16n8k16_bf16(s_acc[2], qr_reg, c0, c1);
                    mma_m16n8k16_bf16(s_acc[3], qr_reg, c2, c3);
                }

                const uint32_t k_lat_base =
                    smem_u32(smem->k_lat[kv_curr] + k_row_0 * RANK + d_base);
                const uint32_t k_offs[4] = {
                    (((0u + (ld_mat & 1)) ^ k_row_swiz) << 4),
                    (((2u + (ld_mat & 1)) ^ k_row_swiz) << 4),
                    (((4u + (ld_mat & 1)) ^ k_row_swiz) << 4),
                    (((6u + (ld_mat & 1)) ^ k_row_swiz) << 4),
                };

                // Paired LDSM + 4x HMMA over N=32 (rows 0..15 and 16..31 share 1 base addr + 16384 B).
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    const uint32_t k_addr = k_lat_base + k_offs[kt];
                    uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                    ldmatrix_x4(a0, a1, a2, a3, k_addr);
                    ldmatrix_x4(c0, c1, c2, c3, k_addr + 16384u);  // +16 rows * 512 bf16 * 2 B
                    mma_m16n8k16_bf16(s_acc[0], q_reg[kt], a0, a1);
                    mma_m16n8k16_bf16(s_acc[1], q_reg[kt], a2, a3);
                    mma_m16n8k16_bf16(s_acc[2], q_reg[kt], c0, c1);
                    mma_m16n8k16_bf16(s_acc[3], q_reg[kt], c2, c3);
                }

#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int col_pair = nt * 4 + tid_g;
                    const int swiz0 = col_pair ^ ((r0 & 3) << 2);
                    const int swiz1 = col_pair ^ ((r1 & 3) << 2);
                    *reinterpret_cast<float2*>(&smem->scores[m_grp][d_grp][r0][swiz0 * 2]) =
                        make_float2(s_acc[nt][0], s_acc[nt][1]);
                    *reinterpret_cast<float2*>(&smem->scores[m_grp][d_grp][r1][swiz1 * 2]) =
                        make_float2(s_acc[nt][2], s_acc[nt][3]);
                }
            }
            m_group_sync(m_grp);

            // 3. Parallel 8-warp score reduction + online FlashAttention-2 softmax in base-2 log space.
            // Each of the 8 D-warps in m_grp owns 2 heads; 32 lanes map 1:1 to BN=32 keys.
            {
                const bool valid_k = (smem->slot[s_curr][lane] >= 0);
                const int col_pair_sm = lane >> 1;
                const int col_sub_sm = lane & 1;

#pragma unroll
                for (int r_idx = 0; r_idx < 2; ++r_idx) {
                    const int h_local = d_grp * 2 + r_idx;
                    const bool valid = valid_k && (h_base + h_local < heads);
                    const int swiz_c = ((col_pair_sm ^ ((h_local & 3) << 2)) << 1) | col_sub_sm;
                    const float* sc = &smem->scores[m_grp][0][h_local][swiz_c];
                    const float dot =
                        ((sc[0 * 512] + sc[4 * 512]) + (sc[2 * 512] + sc[6 * 512])) +
                        ((sc[1 * 512] + sc[5 * 512]) + (sc[3 * 512] + sc[7 * 512]));
                    const float score = valid ? (dot * ATTN_SCALE_LOG2E) : -CUDART_INF_F;
                    const float tile_max = warp_reduce_max(score);
                    const float prev_max = row_max[r_idx];
                    const float next_max = fmaxf(prev_max, tile_max);
                    const float alpha = (next_max > prev_max)
                        ? fast_exp2f(prev_max - next_max)
                        : 1.0f;
                    const float prob = valid ? fast_exp2f(score - next_max) : 0.0f;
                    const float tile_sum = warp_reduce_sum(prob);

                    row_max[r_idx] = next_max;
                    row_den[r_idx] = fmaf(row_den[r_idx], alpha, tile_sum);

                    bf16 p_bf16 = rounded(prob);
                    smem->p[m_grp][h_local][lane] = *reinterpret_cast<const uint16_t*>(&p_bf16);
                    if (lane == 0) {
                        smem->alpha[m_grp][h_local] = alpha;
                    }
                }
            }
            m_group_sync(m_grp);

            if (has_next) {
                fill_tile_slots(s_next2);
            }

            // 4. Rescale O accumulators (skipping exact 1.0f halves) and accumulate
            // O += P[16, 32] @ K_lat[32, 64] via SM80 Tensor Core MMA.
            {
                const int r0 = lane >> 2;
                const float a0 = smem->alpha[m_grp][r0];
                if (__any_sync(0xffffffffu, a0 != 1.0f)) {
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        o_acc[nt][0] *= a0;
                        o_acc[nt][1] *= a0;
                    }
                }
                const float a1 = smem->alpha[m_grp][r0 + 8];
                if (__any_sync(0xffffffffu, a1 != 1.0f)) {
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        o_acc[nt][2] *= a1;
                        o_acc[nt][3] *= a1;
                    }
                }

                const int ld_mat = lane >> 3;
                const int ld_row = lane & 7;
                const int p_row_pv = (ld_mat & 1) * 8 + ld_row;
                const int v_row_pv_swiz = p_row_pv & 7;

#pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    const int k0 = kt * 16;
                    const int p_col_pv = k0 + (ld_mat >> 1) * 8;
                    uint32_t p_reg[4];
                    ldmatrix_x4(
                        p_reg[0], p_reg[1], p_reg[2], p_reg[3],
                        smem_u32(&smem->p[m_grp][p_row_pv][p_col_pv]));

                    const uint32_t v_lat_base =
                        smem_u32(smem->k_lat[kv_curr] + (k0 + p_row_pv) * RANK + d_base);
                    const uint32_t v_offs[4] = {
                        (((0u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                        (((2u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                        (((4u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                        (((6u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                    };

#pragma unroll
                    for (int vp = 0; vp < 2; ++vp) {
                        uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                        ldmatrix_x4_trans(a0, a1, a2, a3, v_lat_base + v_offs[vp * 2 + 0]);
                        ldmatrix_x4_trans(c0, c1, c2, c3, v_lat_base + v_offs[vp * 2 + 1]);
                        mma_m16n8k16_bf16(o_acc[vp * 4 + 0], p_reg, a0, a1);
                        mma_m16n8k16_bf16(o_acc[vp * 4 + 1], p_reg, a2, a3);
                        mma_m16n8k16_bf16(o_acc[vp * 4 + 2], p_reg, c0, c1);
                        mma_m16n8k16_bf16(o_acc[vp * 4 + 3], p_reg, c2, c3);
                    }
                }
            }

            // Ensure all warps finish reading k_lat[kv_curr] & slot[s_curr] AND publish warp-0's
            // refill of slot[s_next2] before the next iteration overwrites k_lat[kv_curr].
            __syncthreads();
            if (!has_next) {
                break;
            }
            pipe_state =
                static_cast<uint32_t>(kv_next) |
                (static_cast<uint32_t>(s_next) << 1) |
                (static_cast<uint32_t>(s_next2) << 3) |
                (static_cast<uint32_t>(s_curr) << 5);
        }
    }

    // Publish final per-head softmax denominators within each M-group.
    if (lane == 0) {
        smem->row_den[m_grp][d_grp * 2 + 0] = row_den[0];
        smem->row_den[m_grp][d_grp * 2 + 1] = row_den[1];
    }
    m_group_sync(m_grp);

    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int tid_g = lane & 3;
    const int h_r0 = h_base + r0;
    const int h_r1 = h_base + r1;
    const bool valid_h0 = (h_r0 < heads);
    const bool valid_h1 = (h_r1 < heads);

    const float d0 = smem->row_den[m_grp][r0];
    const float d1 = smem->row_den[m_grp][r1];
    const float inv_d0 = (valid_h0 && d0 > 0.0f) ? (1.0f / d0) : 0.0f;
    const float inv_d1 = (valid_h1 && d1 > 0.0f) ? (1.0f / d1) : 0.0f;

    const size_t out_row0 = valid_h0 ? ((size_t(h_r0) * size_t(rows) + size_t(q)) * RANK) : 0u;
    const size_t out_row1 = valid_h1 ? ((size_t(h_r1) * size_t(rows) + size_t(q)) * RANK) : 0u;

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d = d_base + nt * 8 + 2 * tid_g;
        if (valid_h0) {
            *reinterpret_cast<uint32_t*>(context + out_row0 + d) =
                pack_bf16x2_rn(o_acc[nt][0] * inv_d0, o_acc[nt][1] * inv_d0);
        }
        if (valid_h1) {
            *reinterpret_cast<uint32_t*>(context + out_row1 + d) =
                pack_bf16x2_rn(o_acc[nt][2] * inv_d1, o_acc[nt][3] * inv_d1);
        }
    }
}

// 1d. hy4_prefill_mla_absorbed_tc_q1h32_occ2
// 2-CTAs/SM occupancy-optimized head-packed (Q=1, BH=32) BN=16 2-stage cp.async Absorbed FlashMLA
// prefill kernel. 256 threads (8 warps = 2 M-groups x 4 D-warps of 128 dims), <= 128 regs/thread,
// 47,216 B (46.11 KiB) dynamic smem -> 2 resident CTAs/SM (16 warps/SM, 148 CTAs across 74 SMs)
// + 92 KiB L1 cache/SM. All 4 D-warps participate in Q_rope @ K_rope^T, 1-pass Q@K^T, 4-warp
// score reduction, 2-row-per-warp 16-lane parallel softmax, and single-step P@V.
// Grid: (rows, ceil(heads / 32), 1), Block: 256 threads (8 warps),
// Dynamic shared memory: sizeof(Q1H32Occ2Smem) = 47,216 B (46.11 KiB <= 64 KiB; static smem = 0 B).
// Exact 14-arg ABI identical to hy4_prefill_mla_absorbed_tc_q1h32.
extern "C" __global__ __launch_bounds__(MLA_Q1H32O2_THREADS, 2) void hy4_prefill_mla_absorbed_tc_q1h32_occ2(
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
    int page_stride_rows,
    int heads) {
    if (static_cast<int>(blockIdx.x) >= rows ||
        static_cast<int>(blockIdx.y) * MLA_Q1H32O2_BH >= heads) {
        return;
    }

    extern __shared__ uint8_t raw_smem[];
    Q1H32Occ2Smem* smem = reinterpret_cast<Q1H32Occ2Smem*>(raw_smem);

    // 100% register-resident Q_abs[16, 128] (32 regs) + Q_rope[16, 16] (4 regs).
    // Scoped prologue avoids keeping setup addresses live across the hot loop.
    uint32_t q_reg[8][4];
    uint32_t qr_reg[4];
    {
        const int q = static_cast<int>(blockIdx.x);
        const int h0 = static_cast<int>(blockIdx.y) * MLA_Q1H32O2_BH;
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int m_grp = warp >> 2;  // 0 or 1 (16 heads each)
        const int d_grp = warp & 3;   // 0..3 (128 latent dims & 16 RoPE dims each)
        const int h_base = h0 + m_grp * MLA_BM;
        const int d_base = d_grp * MLA_Q1H32O2_D_PER_WARP;

        const int r0 = lane >> 2;
        const int r1 = r0 + 8;
        const int tid_g = lane & 3;
        const int h_r0 = h_base + r0;
        const int h_r1 = h_base + r1;
        const bool valid_h0 = (h_r0 < heads);
        const bool valid_h1 = (h_r1 < heads);

        const bf16* q_abs_p0 =
            q_absorbed + (valid_h0 ? ((size_t(h_r0) * size_t(rows) + size_t(q)) * RANK) : 0u);
        const bf16* q_abs_p1 =
            q_absorbed + (valid_h1 ? ((size_t(h_r1) * size_t(rows) + size_t(q)) * RANK) : 0u);
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int col0 = d_base + kt * 16 + 2 * tid_g;
            const int col1 = col0 + 8;
            q_reg[kt][0] = valid_h0 ? *reinterpret_cast<const uint32_t*>(q_abs_p0 + col0) : 0u;
            q_reg[kt][1] = valid_h1 ? *reinterpret_cast<const uint32_t*>(q_abs_p1 + col0) : 0u;
            q_reg[kt][2] = valid_h0 ? *reinterpret_cast<const uint32_t*>(q_abs_p0 + col1) : 0u;
            q_reg[kt][3] = valid_h1 ? *reinterpret_cast<const uint32_t*>(q_abs_p1 + col1) : 0u;
        }

        const size_t qr_row0 = valid_h0
            ? ((size_t(q) * size_t(heads) + size_t(h_r0)) * Q_WIDTH + NOPE)
            : 0u;
        const size_t qr_row1 = valid_h1
            ? ((size_t(q) * size_t(heads) + size_t(h_r1)) * Q_WIDTH + NOPE)
            : 0u;
        const int rcol0 = d_grp * 16 + 2 * tid_g;
        const int rcol1 = rcol0 + 8;
        qr_reg[0] = valid_h0 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row0 + rcol0) : 0u;
        qr_reg[1] = valid_h1 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row1 + rcol0) : 0u;
        qr_reg[2] = valid_h0 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row0 + rcol1) : 0u;
        qr_reg[3] = valid_h1 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row1 + rcol1) : 0u;

        // Initialize per-head online softmax state in SMEM (4 heads per D-warp).
        if (lane < 4) {
            const int h_local = d_grp * 4 + lane;
            const int h_sm = h_base + h_local;
            smem->row_max[m_grp][h_local] = (h_sm < heads) ? (sinks[h_sm] * LOG2E) : 0.0f;
            smem->row_den[m_grp][h_local] = 1.0f;
        }

        // Initialize warp-0 slot generator & SWA ring state in SMEM.
        if (warp == 0 && lane == 0) {
            const int pos_q = past + q;
            const int own_group = pos_q / POOL;
            const bool use_groups =
                (window == 0) && (groups != nullptr) && (budget > 0) && (own_group >= budget);
            const int dense_left = (window > 0) ? max(0, pos_q + 1 - window) : 0;
            smem->w0_meta[0] = 0;  // cursor: next group index (use_groups) or dense_offset
            smem->w0_meta[1] = (window > 0) ? (dense_left % window) : 0;
            smem->w0_meta[2] = use_groups ? 1 : 0;
            smem->w0_meta[3] = own_group;
        }
    }

    // Output accumulator O[16, 128] for this warp's 128-dim latent slice (64 float regs).
    float o_acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    auto fill_tile_slots = [&](int s_buf) {
        const int tid = static_cast<int>(threadIdx.x);
        if ((tid >> 5) != 0) {
            return;
        }
        const int lane = tid & 31;
        const int q = static_cast<int>(blockIdx.x);
        const int pos_q = past + q;
        const bool use_groups = (smem->w0_meta[2] != 0);
        if (use_groups) {
            const int own_group = smem->w0_meta[3];
            int g_cursor = smem->w0_meta[0];
            const int* q_groups = groups + size_t(q) * size_t(budget);
            int slot_val = -1;
            bool any_valid = false;
            while (g_cursor < budget) {
                const int g_idx = g_cursor + lane;
                const int g_raw = (lane < (MLA_Q1H32O2_BN / POOL) && g_idx < budget)
                    ? q_groups[g_idx]
                    : -1;
                const int g = __shfl_sync(0xffffffffu, g_raw, lane >> 2);
                int slot = -1;
                if (lane < MLA_Q1H32O2_BN && g >= 0 && g <= own_group) {
                    const int pos = g * POOL + (lane & 3);
                    if (pos <= pos_q) {
                        slot = pos;
                    }
                }
                g_cursor += (MLA_Q1H32O2_BN / POOL);
                if (__any_sync(0xffffffffu, slot >= 0)) {
                    slot_val = slot;
                    any_valid = true;
                    break;
                }
            }
            if (lane < MLA_Q1H32O2_BN) {
                smem->slot[s_buf][lane] = slot_val;
            }
            if (lane == 0) {
                smem->w0_meta[0] = g_cursor;
                smem->tile_valid[s_buf] = any_valid ? 1 : 0;
            }
        } else {
            const int dense_left = (window > 0) ? max(0, pos_q + 1 - window) : 0;
            const int dense_off = smem->w0_meta[0];
            if (lane < MLA_Q1H32O2_BN) {
                const int pos = dense_left + dense_off + lane;
                smem->slot[s_buf][lane] = (pos <= pos_q) ? pos : -1;
            }
            if (lane == 0) {
                smem->tile_valid[s_buf] = (dense_left + dense_off <= pos_q) ? 1 : 0;
                smem->w0_meta[0] = dense_off + MLA_Q1H32O2_BN;
                if (window > 0 && ((window & (window - 1)) != 0)) {
                    int rb = smem->w0_meta[1];
                    smem->ring_base[s_buf] = rb;
                    rb += MLA_Q1H32O2_BN;
                    while (rb >= window) {
                        rb -= window;
                    }
                    smem->w0_meta[1] = rb;
                }
            }
        }
    };

    // Cooperative 8-warp BN=16 KV loader: each warp copies 2 KV rows (warp, warp + 8).
    // Since (warp + 8) & 7 == warp, both rows share the exact XOR swizzle `warp`.
    auto issue_kv_load = [&](int kv_buf, int s_buf) {
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const bool win_pow2 = (window > 0) && ((window & (window - 1)) == 0);
        const int win_mask = window - 1;
        const int ring_base = (window > 0 && !win_pow2) ? smem->ring_base[s_buf] : 0;
#pragma unroll 1
        for (int iter = 0; iter < 2; ++iter) {
            const int r = warp + iter * MLA_Q1H32O2_WARPS;
            const int slot = smem->slot[s_buf][r];
            const bool valid = (slot >= 0);
            const bf16* src_row = chunk;
            if (valid) {
                if (slot >= past) {
                    src_row = chunk + size_t(slot - past) * PACKED;
                } else if (window > 0) {
                    int ring_idx;
                    if (win_pow2) {
                        ring_idx = slot & win_mask;
                    } else {
                        ring_idx = ring_base + r;
                        while (ring_idx >= window) {
                            ring_idx -= window;
                        }
                    }
                    src_row = old + size_t(ring_idx) * PACKED;
                } else {
                    const int page = pages[slot >> 6];
                    const int in_page = slot & (PAGE_ROWS - 1);
                    src_row = old + (size_t(page) * size_t(page_stride_rows) + size_t(in_page)) * PACKED;
                }
            }

            const int c0 = lane;
            const int swiz0 = c0 ^ warp;
            cp_async_cg_16_zfill(
                smem_u32(smem->k_lat[kv_buf] + r * RANK + swiz0 * 8),
                src_row + c0 * 8,
                valid);

            const int c1 = 32 + lane;
            const int swiz1 = c1 ^ warp;
            cp_async_cg_16_zfill(
                smem_u32(smem->k_lat[kv_buf] + r * RANK + swiz1 * 8),
                src_row + c1 * 8,
                valid);

            if (lane < 8) {
                const int swiz_r = lane ^ warp;
                cp_async_cg_16_zfill(
                    smem_u32(smem->k_rope[kv_buf] + r * ROPE + swiz_r * 8),
                    src_row + RANK + lane * 8,
                    valid);
            }
        }
        cp_async_commit();
    };

    // Prologue: populate tile 0 slots, kick off stage-0 cp.async, and overlap tile 1 slot fill.
    fill_tile_slots(0);
    __syncthreads();

    if (smem->tile_valid[0] != 0) {
        issue_kv_load(0, 0);
        fill_tile_slots(1);
        __syncthreads();

        // Single packed state register: bit 0 = kv_curr, bits [2:1]=s_curr, [4:3]=s_next, [6:5]=s_next2.
        uint32_t pipe_state = (0u) | (0u << 1) | (1u << 3) | (2u << 5);

        while (true) {
            const int kv_curr = static_cast<int>(pipe_state & 1u);
            const int kv_next = kv_curr ^ 1;
            const int s_curr = static_cast<int>((pipe_state >> 1) & 3u);
            const int s_next = static_cast<int>((pipe_state >> 3) & 3u);
            const int s_next2 = static_cast<int>((pipe_state >> 5) & 3u);
            const bool has_next = (smem->tile_valid[s_next] != 0);

            // 1. Issue tile `next` cp.async into smem[kv_next], overlap warp-0 `s_next2` slot lookup
            // behind in-flight HBM wait, then wait for tile `curr`.
            if (has_next) {
                issue_kv_load(kv_next, s_next);
                fill_tile_slots(s_next2);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int m_grp = warp >> 2;
            const int d_grp = warp & 3;
            const int d_base = d_grp * MLA_Q1H32O2_D_PER_WARP;

            // 2. Partial Q @ K^T via SM80 Tensor Core MMA: [16, 128] x [128, 16] + [16, 16] x [16, 16] -> [16, 16]
            // in 1 single pass (all 4 D-warps active on both K_rope and K_lat).
            {
                const int ld_mat = lane >> 3;
                const int ld_row = lane & 7;
                const int r0 = lane >> 2;
                const int r1 = r0 + 8;
                const int tid_g = lane & 3;
                const int k_row_qk = ((ld_mat >> 1) * 8) + ld_row;
                const int k_row_swiz = k_row_qk & 7;
                const int swiz_rope_chunk = (((d_grp * 16) >> 3) + (ld_mat & 1)) ^ k_row_swiz;

                float s_acc[2][4];
                s_acc[0][0] = 0.0f; s_acc[0][1] = 0.0f; s_acc[0][2] = 0.0f; s_acc[0][3] = 0.0f;
                s_acc[1][0] = 0.0f; s_acc[1][1] = 0.0f; s_acc[1][2] = 0.0f; s_acc[1][3] = 0.0f;

                {
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    ldmatrix_x4(
                        b0_0, b1_0, b0_1, b1_1,
                        smem_u32(smem->k_rope[kv_curr] + k_row_qk * ROPE + swiz_rope_chunk * 8));
                    mma_m16n8k16_bf16(s_acc[0], qr_reg, b0_0, b1_0);
                    mma_m16n8k16_bf16(s_acc[1], qr_reg, b0_1, b1_1);
                }

                const uint32_t k_lat_base =
                    smem_u32(smem->k_lat[kv_curr] + k_row_qk * RANK + d_base);
                const uint32_t k_offs[4] = {
                    (((0u + (ld_mat & 1)) ^ k_row_swiz) << 4),
                    (((2u + (ld_mat & 1)) ^ k_row_swiz) << 4),
                    (((4u + (ld_mat & 1)) ^ k_row_swiz) << 4),
                    (((6u + (ld_mat & 1)) ^ k_row_swiz) << 4),
                };

                // Paired LDSM + 4x HMMA: issue both [addr] and [addr+128] back-to-back.
#pragma unroll
                for (int kp = 0; kp < 4; ++kp) {
                    const uint32_t k_addr = k_lat_base + k_offs[kp];
                    uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                    ldmatrix_x4(a0, a1, a2, a3, k_addr);
                    ldmatrix_x4(c0, c1, c2, c3, k_addr + 128u);
                    mma_m16n8k16_bf16(s_acc[0], q_reg[kp], a0, a1);
                    mma_m16n8k16_bf16(s_acc[1], q_reg[kp], a2, a3);
                    mma_m16n8k16_bf16(s_acc[0], q_reg[kp + 4], c0, c1);
                    mma_m16n8k16_bf16(s_acc[1], q_reg[kp + 4], c2, c3);
                }

#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int col_pair = nt * 4 + tid_g;
                    const int swiz0 = col_pair ^ ((r0 & 2) << 1);
                    const int swiz1 = col_pair ^ ((r1 & 2) << 1);
                    *reinterpret_cast<float2*>(&smem->scores[m_grp][d_grp][r0][swiz0 * 2]) =
                        make_float2(s_acc[nt][0], s_acc[nt][1]);
                    *reinterpret_cast<float2*>(&smem->scores[m_grp][d_grp][r1][swiz1 * 2]) =
                        make_float2(s_acc[nt][2], s_acc[nt][3]);
                }
            }
            // Per-M-group 4-warp barrier (128 threads): publishes scores[m_grp].
            head_group_sync(m_grp);

            // 3. Parallel 4-warp score reduction + 2-row-per-warp 16-lane online FlashAttention-2 softmax.
            // Each of the 4 D-warps in m_grp owns 4 heads; 2 sub-warps of 16 lanes process 2 heads/iter.
            {
                const int h_base = static_cast<int>(blockIdx.y) * MLA_Q1H32O2_BH + m_grp * MLA_BM;
                const int sub_row = lane >> 4;   // 0 or 1
                const int k_lane = lane & 15;    // 0..15
                const bool valid_k = (smem->slot[s_curr][k_lane] >= 0);
                const int col_pair_sm = k_lane >> 1;
                const int col_sub_sm = k_lane & 1;

#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int h_local = d_grp * 4 + pair * 2 + sub_row;
                    const bool valid = valid_k && (h_base + h_local < heads);
                    const int swiz_c = ((col_pair_sm ^ ((h_local & 2) << 1)) << 1) | col_sub_sm;
                    const float* sc = &smem->scores[m_grp][0][h_local][swiz_c];
                    const float dot =
                        (sc[0 * 256] + sc[2 * 256]) + (sc[1 * 256] + sc[3 * 256]);
                    const float score = valid ? (dot * ATTN_SCALE_LOG2E) : -CUDART_INF_F;
                    const float tile_max = warp_reduce_max_16(score);
                    const float prev_max = smem->row_max[m_grp][h_local];
                    const float next_max = fmaxf(prev_max, tile_max);
                    const float alpha = (next_max > prev_max)
                        ? fast_exp2f(prev_max - next_max)
                        : 1.0f;
                    const float prob = valid ? fast_exp2f(score - next_max) : 0.0f;
                    const float tile_sum = warp_reduce_sum_16(prob);

                    bf16 p_bf16 = rounded(prob);
                    smem->p[m_grp][h_local][k_lane] = *reinterpret_cast<const uint16_t*>(&p_bf16);
                    if (k_lane == 0) {
                        smem->alpha[m_grp][h_local] = alpha;
                        smem->row_max[m_grp][h_local] = next_max;
                        smem->row_den[m_grp][h_local] =
                            fmaf(smem->row_den[m_grp][h_local], alpha, tile_sum);
                    }
                }
            }
            // Per-M-group 4-warp barrier (128 threads): publishes p[m_grp], alpha[m_grp], row_den[m_grp].
            head_group_sync(m_grp);

            // 4. Rescale O accumulators (skipping exact 1.0f halves) and single-step P @ V:
            // O[16, 128] += P[16, 16] @ K_lat[16, 128] via SM80 Tensor Core MMA.
            {
                const int r0 = lane >> 2;
                const float a0 = smem->alpha[m_grp][r0];
                if (__any_sync(0xffffffffu, a0 != 1.0f)) {
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        o_acc[nt][0] *= a0;
                        o_acc[nt][1] *= a0;
                    }
                }
                const float a1 = smem->alpha[m_grp][r0 + 8];
                if (__any_sync(0xffffffffu, a1 != 1.0f)) {
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        o_acc[nt][2] *= a1;
                        o_acc[nt][3] *= a1;
                    }
                }

                const int ld_mat = lane >> 3;
                const int ld_row = lane & 7;
                const int p_row_pv = (ld_mat & 1) * 8 + ld_row;
                const int p_col_pv = (ld_mat >> 1) * 8;
                const int v_row_pv_swiz = p_row_pv & 7;

                uint32_t p_reg[4];
                ldmatrix_x4(
                    p_reg[0], p_reg[1], p_reg[2], p_reg[3],
                    smem_u32(&smem->p[m_grp][p_row_pv][p_col_pv]));

                const uint32_t v_lat_base =
                    smem_u32(smem->k_lat[kv_curr] + p_row_pv * RANK + d_base);
                const uint32_t v_offs[4] = {
                    (((0u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                    (((2u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                    (((4u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                    (((6u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                };

                // Paired LDSM.MT88 + 4x HMMA across 4 independent O accumulators.
#pragma unroll
                for (int vp = 0; vp < 4; ++vp) {
                    const uint32_t v_addr = v_lat_base + v_offs[vp];
                    uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                    ldmatrix_x4_trans(a0, a1, a2, a3, v_addr);
                    ldmatrix_x4_trans(c0, c1, c2, c3, v_addr + 128u);
                    mma_m16n8k16_bf16(o_acc[vp * 2 + 0], p_reg, a0, a1);
                    mma_m16n8k16_bf16(o_acc[vp * 2 + 1], p_reg, a2, a3);
                    mma_m16n8k16_bf16(o_acc[(vp + 4) * 2 + 0], p_reg, c0, c1);
                    mma_m16n8k16_bf16(o_acc[(vp + 4) * 2 + 1], p_reg, c2, c3);
                }
            }

            // Ensure all warps finish reading k_lat[kv_curr] & slot[s_curr] before the next
            // iteration overwrites k_lat[kv_curr] & slot[s_curr]. Also publishes final row_den.
            __syncthreads();
            if (!has_next) {
                break;
            }
            pipe_state =
                static_cast<uint32_t>(kv_next) |
                (static_cast<uint32_t>(s_next) << 1) |
                (static_cast<uint32_t>(s_next2) << 3) |
                (static_cast<uint32_t>(s_curr) << 5);
        }
    }

    // Epilogue: row_den is already published by prologue __syncthreads() (if empty) or loop-end
    // __syncthreads() (if non-empty) — zero extra epilogue barrier required.
    const int q = static_cast<int>(blockIdx.x);
    const int h0 = static_cast<int>(blockIdx.y) * MLA_Q1H32O2_BH;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m_grp = warp >> 2;
    const int d_grp = warp & 3;
    const int h_base = h0 + m_grp * MLA_BM;
    const int d_base = d_grp * MLA_Q1H32O2_D_PER_WARP;

    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int tid_g = lane & 3;
    const int h_r0 = h_base + r0;
    const int h_r1 = h_base + r1;
    const bool valid_h0 = (h_r0 < heads);
    const bool valid_h1 = (h_r1 < heads);

    const float d0 = smem->row_den[m_grp][r0];
    const float d1 = smem->row_den[m_grp][r1];
    const float inv_d0 = (valid_h0 && d0 > 0.0f) ? (1.0f / d0) : 0.0f;
    const float inv_d1 = (valid_h1 && d1 > 0.0f) ? (1.0f / d1) : 0.0f;

    const size_t out_row0 = valid_h0 ? ((size_t(h_r0) * size_t(rows) + size_t(q)) * RANK) : 0u;
    const size_t out_row1 = valid_h1 ? ((size_t(h_r1) * size_t(rows) + size_t(q)) * RANK) : 0u;

#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int d = d_base + nt * 8 + 2 * tid_g;
        if (valid_h0) {
            *reinterpret_cast<uint32_t*>(context + out_row0 + d) =
                pack_bf16x2_rn(o_acc[nt][0] * inv_d0, o_acc[nt][1] * inv_d0);
        }
        if (valid_h1) {
            *reinterpret_cast<uint32_t*>(context + out_row1 + d) =
                pack_bf16x2_rn(o_acc[nt][2] * inv_d1, o_acc[nt][3] * inv_d1);
        }
    }
}

// 1e. hy4_prefill_mla_absorbed_tc_mh4_occ2
// 2-CTAs/SM occupancy-optimized multi-head (BH=4 via 2 head-pairs x 2 heads) BN=16 2-stage
// cp.async Absorbed FlashMLA prefill kernel. 256 threads (8 warps = 2 active heads x 4 D-warps
// of 128 dims), <= 128 regs/thread, 47,648 B (46.53 KiB) dynamic smem -> 2 resident CTAs/SM
// (16 warps/SM, 148 CTAs across 74 SMs) + 92 KiB L1 cache/SM, 1-pass Q@K^T, 4-warp score
// reduction, 2-row-per-warp 16-lane parallel softmax, and single-step P@V.
// Grid: (ceil(rows / 16), ceil(heads / 4), 1), Block: 256 threads (8 warps),
// Dynamic shared memory: sizeof(Mh4Occ2Smem) = 47,648 B (46.53 KiB <= 48 KiB; static smem = 0 B).
// Exact 14-arg ABI & logical grid identical to hy4_prefill_mla_absorbed_tc_mh4.
extern "C" __global__ __launch_bounds__(MLA_MH4O2_THREADS, 2) void hy4_prefill_mla_absorbed_tc_mh4_occ2(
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
    int page_stride_rows,
    int heads) {
    if (static_cast<int>(blockIdx.x) * MLA_BM >= rows ||
        static_cast<int>(blockIdx.y) * MLA_MH4O2_BH >= heads) {
        return;
    }

    extern __shared__ uint8_t raw_smem[];
    Mh4Occ2Smem* smem = reinterpret_cast<Mh4Occ2Smem*>(raw_smem);

    auto fill_tile_slots = [&](int s_buf) {
        const int tid = static_cast<int>(threadIdx.x);
        if ((tid >> 5) != 0) {
            return;
        }
        const int lane = tid & 31;
        const int q0 = static_cast<int>(blockIdx.x) * MLA_BM;
        const int tile_rows = min(MLA_BM, rows - q0);
        const int first_q = past + q0;
        const int last_q = first_q + tile_rows - 1;
        const int last_group = smem->w0_meta[3];
        const bool use_groups = (smem->w0_meta[2] != 0);
        if (use_groups) {
            int g_cur = smem->grp_cur[lane];
            int g_cursor = smem->grp_cursor[lane];
#pragma unroll 1
            for (int j = 0; j < MLA_MH4O2_BN / POOL; ++j) {
                int g = __reduce_min_sync(0xffffffffu, g_cur);
                uint32_t members = __ballot_sync(0xffffffffu, g_cur == g && g != INT_MAX);
                if (lane < POOL) {
                    int pos = (g != INT_MAX) ? (g * POOL + lane) : -1;
                    smem->slot[s_buf][j * POOL + lane] = (pos <= last_q) ? pos : -1;
                    smem->members[s_buf][j * POOL + lane] = members;
                }
                if (g_cur == g && g != INT_MAX) {
                    ++g_cursor;
                    g_cur = read_group_entry(
                        groups, q0, tile_rows, budget, last_group, lane, g_cursor);
                }
            }
            smem->grp_cur[lane] = g_cur;
            smem->grp_cursor[lane] = g_cursor;
        } else {
            const int dense_left = (window > 0) ? max(0, first_q + 1 - window) : 0;
            const int dense_off = smem->w0_meta[0];
            if (lane < MLA_MH4O2_BN) {
                const int pos = dense_left + dense_off + lane;
                smem->slot[s_buf][lane] = (pos <= last_q) ? pos : -1;
                smem->members[s_buf][lane] = 0xFFFFu;
            }
            if (lane == 0) {
                smem->w0_meta[0] = dense_off + MLA_MH4O2_BN;
                if (window > 0 && ((window & (window - 1)) != 0)) {
                    int rb = smem->w0_meta[1];
                    smem->ring_base[s_buf] = rb;
                    rb += MLA_MH4O2_BN;
                    while (rb >= window) {
                        rb -= window;
                    }
                    smem->w0_meta[1] = rb;
                }
            }
        }
    };

    // Cooperative 8-warp BN=16 KV loader: each warp copies 2 KV rows (warp, warp + 8).
    // Since (warp + 8) & 7 == warp, both rows share the exact XOR swizzle `warp`.
    auto issue_kv_load = [&](int kv_buf, int s_buf) {
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const bool win_pow2 = (window > 0) && ((window & (window - 1)) == 0);
        const int win_mask = window - 1;
        const int ring_base = (window > 0 && !win_pow2) ? smem->ring_base[s_buf] : 0;
#pragma unroll 1
        for (int iter = 0; iter < 2; ++iter) {
            const int r = warp + iter * MLA_MH4O2_WARPS;
            const int slot = smem->slot[s_buf][r];
            const bool valid = (slot >= 0);
            const bf16* src_row = chunk;
            if (valid) {
                if (slot >= past) {
                    src_row = chunk + size_t(slot - past) * PACKED;
                } else if (window > 0) {
                    int ring_idx;
                    if (win_pow2) {
                        ring_idx = slot & win_mask;
                    } else {
                        ring_idx = ring_base + r;
                        while (ring_idx >= window) {
                            ring_idx -= window;
                        }
                    }
                    src_row = old + size_t(ring_idx) * PACKED;
                } else {
                    const int page = pages[slot >> 6];
                    const int in_page = slot & (PAGE_ROWS - 1);
                    src_row = old + (size_t(page) * size_t(page_stride_rows) + size_t(in_page)) * PACKED;
                }
            }

            const int c0 = lane;
            const int swiz0 = c0 ^ warp;
            cp_async_cg_16_zfill(
                smem_u32(smem->k_lat[kv_buf] + r * RANK + swiz0 * 8),
                src_row + c0 * 8,
                valid);

            const int c1 = 32 + lane;
            const int swiz1 = c1 ^ warp;
            cp_async_cg_16_zfill(
                smem_u32(smem->k_lat[kv_buf] + r * RANK + swiz1 * 8),
                src_row + c1 * 8,
                valid);

            if (lane < 8) {
                const int swiz_r = lane ^ warp;
                cp_async_cg_16_zfill(
                    smem_u32(smem->k_rope[kv_buf] + r * ROPE + swiz_r * 8),
                    src_row + RANK + lane * 8,
                    valid);
            }
        }
        cp_async_commit();
    };

#pragma unroll 1
    for (int h_half = 0; h_half < 2; ++h_half) {
        const int h_pair_base = static_cast<int>(blockIdx.y) * MLA_MH4O2_BH + h_half * MLA_MH4O2_BH_PASS;
        if (h_pair_base >= heads) {
            break;
        }
        if (h_half > 0) {
            __syncthreads();
        }

        // Preload 100% of this warp's 128-dim Q_abs[16, 128] (32 regs) + 16-dim Q_rope[16, 16] (4 regs).
        uint32_t q_reg[8][4];
        uint32_t qr_reg[4];
        {
            const int q0 = static_cast<int>(blockIdx.x) * MLA_BM;
            const int tile_rows = min(MLA_BM, rows - q0);
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int head_grp = warp >> 2;
            const int lwarp = warp & 3;
            const int h = h_pair_base + head_grp;
            const bool valid_h = (h < heads);
            const int r0 = lane >> 2;
            const int r1 = r0 + 8;
            const int tid_g = lane & 3;
            const bool valid_r0 = valid_h && (r0 < tile_rows);
            const bool valid_r1 = valid_h && (r1 < tile_rows);
            const int d_base = lwarp * MLA_MH4O2_D_PER_WARP;

            const size_t q_head_base = valid_h ? (size_t(h) * size_t(rows)) : 0u;
            const bf16* q_abs_p0 = q_absorbed + (q_head_base + size_t(q0 + r0)) * RANK;
            const bf16* q_abs_p1 = q_absorbed + (q_head_base + size_t(q0 + r1)) * RANK;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int col0 = d_base + kt * 16 + 2 * tid_g;
                const int col1 = col0 + 8;
                q_reg[kt][0] = valid_r0 ? *reinterpret_cast<const uint32_t*>(q_abs_p0 + col0) : 0u;
                q_reg[kt][1] = valid_r1 ? *reinterpret_cast<const uint32_t*>(q_abs_p1 + col0) : 0u;
                q_reg[kt][2] = valid_r0 ? *reinterpret_cast<const uint32_t*>(q_abs_p0 + col1) : 0u;
                q_reg[kt][3] = valid_r1 ? *reinterpret_cast<const uint32_t*>(q_abs_p1 + col1) : 0u;
            }

            const size_t qr_row0 = valid_r0
                ? ((size_t(q0 + r0) * size_t(heads) + size_t(h)) * Q_WIDTH + NOPE)
                : 0u;
            const size_t qr_row1 = valid_r1
                ? ((size_t(q0 + r1) * size_t(heads) + size_t(h)) * Q_WIDTH + NOPE)
                : 0u;
            const int rcol0 = lwarp * 16 + 2 * tid_g;
            const int rcol1 = rcol0 + 8;
            qr_reg[0] = valid_r0 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row0 + rcol0) : 0u;
            qr_reg[1] = valid_r1 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row1 + rcol0) : 0u;
            qr_reg[2] = valid_r0 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row0 + rcol1) : 0u;
            qr_reg[3] = valid_r1 ? *reinterpret_cast<const uint32_t*>(q_full + qr_row1 + rcol1) : 0u;

            // Initialize per-head online softmax state in SMEM (4 query rows per D-warp).
            if (lane < 4) {
                const int q_local = lwarp * 4 + lane;
                smem->row_max[head_grp][q_local] = valid_h ? (sinks[h] * LOG2E) : 0.0f;
                smem->row_den[head_grp][q_local] = 1.0f;
            }

            // Initialize warp-0 slot generator & SWA ring state in SMEM.
            if (warp == 0) {
                const int first_q = past + q0;
                const int last_q = first_q + tile_rows - 1;
                const int last_group = last_q / POOL;
                const bool use_groups =
                    (window == 0) && (groups != nullptr) && (budget > 0) && (last_group >= budget);
                const int dense_left = (window > 0) ? max(0, first_q + 1 - window) : 0;
                smem->grp_cursor[lane] = 0;
                smem->grp_cur[lane] = use_groups
                    ? read_group_entry(groups, q0, tile_rows, budget, last_group, lane, 0)
                    : INT_MAX;
                if (lane == 0) {
                    smem->w0_meta[0] = 0;
                    smem->w0_meta[1] = (window > 0) ? (dense_left % window) : 0;
                    smem->w0_meta[2] = use_groups ? 1 : 0;
                    smem->w0_meta[3] = last_group;
                }
            }
        }

        // Output accumulator O[16, 128] for this warp's 128-dim latent slice (64 float regs).
        float o_acc[16][4];
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] = 0.0f;
            o_acc[nt][1] = 0.0f;
            o_acc[nt][2] = 0.0f;
            o_acc[nt][3] = 0.0f;
        }

        // Prologue: populate tile 0 slots, kick off stage-0 cp.async, and overlap tile 1 slot fill.
        fill_tile_slots(0);
        __syncthreads();

        if (smem->slot[0][0] >= 0) {
            issue_kv_load(0, 0);
            fill_tile_slots(1);
            __syncthreads();

            // Single packed state register: bit 0 = kv_curr, bits [2:1]=s_curr, [4:3]=s_next, [6:5]=s_next2.
            uint32_t pipe_state = (0u) | (0u << 1) | (1u << 3) | (2u << 5);

            while (true) {
                const int kv_curr = static_cast<int>(pipe_state & 1u);
                const int kv_next = kv_curr ^ 1;
                const int s_curr = static_cast<int>((pipe_state >> 1) & 3u);
                const int s_next = static_cast<int>((pipe_state >> 3) & 3u);
                const int s_next2 = static_cast<int>((pipe_state >> 5) & 3u);
                const bool has_next = (smem->slot[s_next][0] >= 0);

                // 1. Issue tile `next` cp.async into smem[kv_next], overlap warp-0 `s_next2` slot lookup
                // behind in-flight HBM/L2 wait, then wait for tile `curr`.
                if (has_next) {
                    issue_kv_load(kv_next, s_next);
                    fill_tile_slots(s_next2);
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();

                const int tid = static_cast<int>(threadIdx.x);
                const int warp = tid >> 5;
                const int lane = tid & 31;
                const int head_grp = warp >> 2;
                const int lwarp = warp & 3;
                const int d_base = lwarp * MLA_MH4O2_D_PER_WARP;

                // 2. Partial Q @ K^T via SM80 Tensor Core MMA: [16, 128] x [128, 16] + [16, 16] x [16, 16] -> [16, 16]
                // in 1 single pass (all 4 D-warps active on both K_rope and K_lat).
                {
                    const int ld_mat = lane >> 3;
                    const int ld_row = lane & 7;
                    const int r0 = lane >> 2;
                    const int r1 = r0 + 8;
                    const int tid_g = lane & 3;
                    const int k_row_qk = ((ld_mat >> 1) * 8) + ld_row;
                    const int k_row_swiz = k_row_qk & 7;
                    const int swiz_rope_chunk = (((lwarp * 16) >> 3) + (ld_mat & 1)) ^ k_row_swiz;

                    float s_acc[2][4];
                    s_acc[0][0] = 0.0f; s_acc[0][1] = 0.0f; s_acc[0][2] = 0.0f; s_acc[0][3] = 0.0f;
                    s_acc[1][0] = 0.0f; s_acc[1][1] = 0.0f; s_acc[1][2] = 0.0f; s_acc[1][3] = 0.0f;

                    {
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        ldmatrix_x4(
                            b0_0, b1_0, b0_1, b1_1,
                            smem_u32(smem->k_rope[kv_curr] + k_row_qk * ROPE + swiz_rope_chunk * 8));
                        mma_m16n8k16_bf16(s_acc[0], qr_reg, b0_0, b1_0);
                        mma_m16n8k16_bf16(s_acc[1], qr_reg, b0_1, b1_1);
                    }

                    const uint32_t k_lat_base =
                        smem_u32(smem->k_lat[kv_curr] + k_row_qk * RANK + d_base);
                    const uint32_t k_offs[4] = {
                        (((0u + (ld_mat & 1)) ^ k_row_swiz) << 4),
                        (((2u + (ld_mat & 1)) ^ k_row_swiz) << 4),
                        (((4u + (ld_mat & 1)) ^ k_row_swiz) << 4),
                        (((6u + (ld_mat & 1)) ^ k_row_swiz) << 4),
                    };

#pragma unroll
                    for (int kp = 0; kp < 4; ++kp) {
                        const uint32_t k_addr = k_lat_base + k_offs[kp];
                        uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                        ldmatrix_x4(a0, a1, a2, a3, k_addr);
                        ldmatrix_x4(c0, c1, c2, c3, k_addr + 128u);
                        mma_m16n8k16_bf16(s_acc[0], q_reg[kp], a0, a1);
                        mma_m16n8k16_bf16(s_acc[1], q_reg[kp], a2, a3);
                        mma_m16n8k16_bf16(s_acc[0], q_reg[kp + 4], c0, c1);
                        mma_m16n8k16_bf16(s_acc[1], q_reg[kp + 4], c2, c3);
                    }

#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int col_pair = nt * 4 + tid_g;
                        const int swiz0 = col_pair ^ ((r0 & 2) << 1);
                        const int swiz1 = col_pair ^ ((r1 & 2) << 1);
                        *reinterpret_cast<float2*>(&smem->scores[head_grp][lwarp][r0][swiz0 * 2]) =
                            make_float2(s_acc[nt][0], s_acc[nt][1]);
                        *reinterpret_cast<float2*>(&smem->scores[head_grp][lwarp][r1][swiz1 * 2]) =
                            make_float2(s_acc[nt][2], s_acc[nt][3]);
                    }
                }
                // Per-head-group 4-warp barrier (128 threads): publishes scores[head_grp].
                head_group_sync(head_grp);

                // 3. Parallel 4-warp score reduction + 2-row-per-warp 16-lane online FlashAttention-2 softmax.
                // Each of the 4 lwarps owns 4 query rows; 2 sub-warps of 16 lanes process 2 rows/iter.
                {
                    const int q0 = static_cast<int>(blockIdx.x) * MLA_BM;
                    const int h = h_pair_base + head_grp;
                    const bool valid_h = (h < heads);
                    const int tile_rows = min(MLA_BM, rows - q0);
                    const int first_q = past + q0;
                    const bool use_groups = (smem->w0_meta[2] != 0);
                    const int sub_row = lane >> 4;  // 0 or 1
                    const int k_lane = lane & 15;   // 0..15
                    const int key_slot = smem->slot[s_curr][k_lane];
                    const uint32_t key_members = smem->members[s_curr][k_lane];
                    const int col_pair_sm = k_lane >> 1;
                    const int col_sub_sm = k_lane & 1;

#pragma unroll
                    for (int pair = 0; pair < 2; ++pair) {
                        const int q_local = lwarp * 4 + pair * 2 + sub_row;
                        const int pos_q = first_q + q_local;
                        bool valid = valid_h && (q_local < tile_rows) && (key_slot >= 0) && (key_slot <= pos_q);
                        if (use_groups) {
                            valid = valid && ((key_members & (1u << q_local)) != 0u);
                        } else if (window > 0) {
                            valid = valid && (key_slot > pos_q - window);
                        }

                        const int swiz_c = ((col_pair_sm ^ ((q_local & 2) << 1)) << 1) | col_sub_sm;
                        const float* sc = &smem->scores[head_grp][0][q_local][swiz_c];
                        const float dot =
                            (sc[0 * 256] + sc[2 * 256]) + (sc[1 * 256] + sc[3 * 256]);
                        const float score = valid ? (dot * ATTN_SCALE_LOG2E) : -CUDART_INF_F;
                        const float tile_max = warp_reduce_max_16(score);
                        const float prev_max = smem->row_max[head_grp][q_local];
                        const float next_max = fmaxf(prev_max, tile_max);
                        const float alpha = (next_max > prev_max)
                            ? fast_exp2f(prev_max - next_max)
                            : 1.0f;
                        const float prob = valid ? fast_exp2f(score - next_max) : 0.0f;
                        const float tile_sum = warp_reduce_sum_16(prob);

                        bf16 p_bf16 = rounded(prob);
                        smem->p[head_grp][q_local][k_lane] = *reinterpret_cast<const uint16_t*>(&p_bf16);
                        if (k_lane == 0) {
                            smem->alpha[head_grp][q_local] = alpha;
                            smem->row_max[head_grp][q_local] = next_max;
                            smem->row_den[head_grp][q_local] =
                                fmaf(smem->row_den[head_grp][q_local], alpha, tile_sum);
                        }
                    }
                }
                // Per-head-group 4-warp barrier (128 threads): publishes p[head_grp], alpha[head_grp], row_den[head_grp].
                head_group_sync(head_grp);

                // 4. Rescale O accumulators (skipping exact 1.0f halves) and single-step P @ V:
                // O[16, 128] += P[16, 16] @ K_lat[16, 128] via SM80 Tensor Core MMA.
                {
                    const int r0 = lane >> 2;
                    const float a0 = smem->alpha[head_grp][r0];
                    if (__any_sync(0xffffffffu, a0 != 1.0f)) {
#pragma unroll
                        for (int nt = 0; nt < 16; ++nt) {
                            o_acc[nt][0] *= a0;
                            o_acc[nt][1] *= a0;
                        }
                    }
                    const float a1 = smem->alpha[head_grp][r0 + 8];
                    if (__any_sync(0xffffffffu, a1 != 1.0f)) {
#pragma unroll
                        for (int nt = 0; nt < 16; ++nt) {
                            o_acc[nt][2] *= a1;
                            o_acc[nt][3] *= a1;
                        }
                    }

                    const int ld_mat = lane >> 3;
                    const int ld_row = lane & 7;
                    const int p_row_pv = (ld_mat & 1) * 8 + ld_row;
                    const int p_col_pv = (ld_mat >> 1) * 8;
                    const int v_row_pv_swiz = p_row_pv & 7;

                    uint32_t p_reg[4];
                    ldmatrix_x4(
                        p_reg[0], p_reg[1], p_reg[2], p_reg[3],
                        smem_u32(&smem->p[head_grp][p_row_pv][p_col_pv]));

                    const uint32_t v_lat_base =
                        smem_u32(smem->k_lat[kv_curr] + p_row_pv * RANK + d_base);
                    const uint32_t v_offs[4] = {
                        (((0u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                        (((2u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                        (((4u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                        (((6u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                    };

#pragma unroll
                    for (int vp = 0; vp < 4; ++vp) {
                        const uint32_t v_addr = v_lat_base + v_offs[vp];
                        uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                        ldmatrix_x4_trans(a0, a1, a2, a3, v_addr);
                        ldmatrix_x4_trans(c0, c1, c2, c3, v_addr + 128u);
                        mma_m16n8k16_bf16(o_acc[vp * 2 + 0], p_reg, a0, a1);
                        mma_m16n8k16_bf16(o_acc[vp * 2 + 1], p_reg, a2, a3);
                        mma_m16n8k16_bf16(o_acc[(vp + 4) * 2 + 0], p_reg, c0, c1);
                        mma_m16n8k16_bf16(o_acc[(vp + 4) * 2 + 1], p_reg, c2, c3);
                    }
                }

                // Ensure all warps finish reading k_lat[kv_curr] & slot[s_curr] before next tile
                // overwrites them; also publishes final row_den for epilogue.
                __syncthreads();
                if (!has_next) {
                    break;
                }
                pipe_state =
                    static_cast<uint32_t>(kv_next) |
                    (static_cast<uint32_t>(s_next) << 1) |
                    (static_cast<uint32_t>(s_next2) << 3) |
                    (static_cast<uint32_t>(s_curr) << 5);
            }
        }

        // Epilogue for this 2-head pair (row_den already published by prologue or loop-end sync).
        const int q0 = static_cast<int>(blockIdx.x) * MLA_BM;
        const int tile_rows = min(MLA_BM, rows - q0);
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int head_grp = warp >> 2;
        const int lwarp = warp & 3;
        const int h = h_pair_base + head_grp;
        const bool valid_h = (h < heads);
        const int r0 = lane >> 2;
        const int r1 = r0 + 8;
        const int tid_g = lane & 3;
        const bool valid_r0 = valid_h && (r0 < tile_rows);
        const bool valid_r1 = valid_h && (r1 < tile_rows);

        const float d0 = smem->row_den[head_grp][r0];
        const float d1 = smem->row_den[head_grp][r1];
        const float inv_d0 = (valid_r0 && d0 > 0.0f) ? (1.0f / d0) : 0.0f;
        const float inv_d1 = (valid_r1 && d1 > 0.0f) ? (1.0f / d1) : 0.0f;

        const size_t out_head_base = valid_h ? (size_t(h) * size_t(rows)) : 0u;
        const size_t out_row0 = (out_head_base + size_t(q0 + r0)) * RANK;
        const size_t out_row1 = (out_head_base + size_t(q0 + r1)) * RANK;

#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d = lwarp * MLA_MH4O2_D_PER_WARP + nt * 8 + 2 * tid_g;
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
