// SPDX-License-Identifier: Apache-2.0
// Raw SM80 CUDA DSpark NeoX-RoPE + Bidirectional Block-8 Attention kernels (Unit I5).
//
// Two entry points in one SM80 cubin (`dspark_attn.cubin`):
//   - dspark_ctx_kv_rope_cache_cuda: Applies k_norm_ctx (RMSNorm dim 128 with gamma) +
//     NeoX RoPE (traditional=False, half-split (x[i], x[i+64])) to committed target context
//     keys and writes (k_ctx, v_ctx) into DSpark's persistent KV cache (SWA-1024 ring or
//     Global linear). Grid = (M, 2, 1), block = 128 (4 warps), 0 B static smem.
//   - dspark_bidir_block_attn_cuda: Fused q_norm + NeoX RoPE (at offset + t), k_norm +
//     NeoX RoPE (at offset + t), and SM80 BF16 Tensor-Core bidirectional (unmasked!)
//     FlashAttention-2 over [ctx_kv_len cached KV tokens + block_len block KV tokens]
//     (no sink, no rel_bias, no output gate). Grid = (B, 2, 8), block = 128 (4 warps).
//
// Fixed DSpark geometry (Inkling-2-Mini):
//   HEADS = 24, KV_HEADS = 8, GQA = 3, D = 128, MAX_BLOCK_LEN = 8, BN = 32.
//
// SM80 design & memory budget:
//   - Grid (B, 2, 8) partitions each request's 8 block tokens x 3 GQA heads = 24 query rows
//     into 2 x 12-row CTAs (each fitting in a single m16n8k16 M-tile, 75% TC efficiency).
//   - 4 warps (128 threads) partition D = 128 into 4 x 32-dim slices.
//   - Hardware BF16 Tensor Core MMA (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)
//     for both Q @ K^T (`ldmatrix.x4`) and P @ V (`ldmatrix.x4.trans`).
//   - 2-stage `cp.async.cg.shared.global` pipelining over cached KV with XOR-swizzled smem,
//     followed by one final tile for the <= 8 block KV tokens (never written to persistent KV).
//   - Total static smem = 23,936 B (~23.4 KiB < 48 KiB), 0 B dynamic smem, 4 CTAs/SM.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int HEADS = 24;
constexpr int KV_HEADS = 8;
constexpr int GQA = HEADS / KV_HEADS;   // 3
constexpr int D = 128;
constexpr int MAX_BLOCK_LEN = 8;
constexpr int Q_TILE_TOKENS = 4;        // 2 CTA tiles x 4 tokens = 8 block tokens
constexpr int Q_TILE_ROWS = Q_TILE_TOKENS * GQA;  // 12 rows per CTA
constexpr int SLIDING_WINDOW = 1024;
constexpr int BN = 32;

constexpr int NUM_WARPS = 4;
constexpr int BLOCK_THREADS = NUM_WARPS * 32;  // 128
constexpr int D_PER_WARP = D / NUM_WARPS;      // 32
constexpr int P_STRIDE = 40;                   // 80 bytes: 16B-aligned, 0 bank conflicts
constexpr float LOG2E = 1.4426950408889634f;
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

// Warp-level RMSNorm (dim 128, with gamma) -> BF16 round -> NeoX RoPE (half-split
// (x[i], x[i + 64])) -> BF16 round. Each lane `l` holds indices (l, l+32, l+64, l+96)
// so both RoPE pairs (l, l+64) and (l+32, l+96) stay register-local with zero shuffles.
__device__ __forceinline__ void rmsnorm_neox_rope_warp(
    const __nv_bfloat16* __restrict__ src_row,
    const __nv_bfloat16* __restrict__ norm_w,
    int32_t pos,
    float rope_theta,
    float rms_norm_eps,
    int lane,
    __nv_bfloat16& y0,
    __nv_bfloat16& y1,
    __nv_bfloat16& y2,
    __nv_bfloat16& y3
) {
    const float x0 = __bfloat162float(src_row[lane]);
    const float x1 = __bfloat162float(src_row[lane + 32]);
    const float x2 = __bfloat162float(src_row[lane + 64]);
    const float x3 = __bfloat162float(src_row[lane + 96]);

    const float sum_sq = warp_reduce_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(D)) + rms_norm_eps);

    const float w0 = __bfloat162float(norm_w[lane]);
    const float w1 = __bfloat162float(norm_w[lane + 32]);
    const float w2 = __bfloat162float(norm_w[lane + 64]);
    const float w3 = __bfloat162float(norm_w[lane + 96]);

    // Match reference_inkling2.py: BF16 round after RMSNorm before NeoX RoPE.
    const float n0 = __bfloat162float(__float2bfloat16_rn(x0 * inv_rms * w0));
    const float n1 = __bfloat162float(__float2bfloat16_rn(x1 * inv_rms * w1));
    const float n2 = __bfloat162float(__float2bfloat16_rn(x2 * inv_rms * w2));
    const float n3 = __bfloat162float(__float2bfloat16_rn(x3 * inv_rms * w3));

    const float exp_a = static_cast<float>(lane) * (2.0f / static_cast<float>(D));
    const float exp_b = static_cast<float>(lane + 32) * (2.0f / static_cast<float>(D));
    const float log2_theta = log2f(rope_theta);
    const double inv_freq_a = static_cast<double>(exp2f(-exp_a * log2_theta));
    const double inv_freq_b = static_cast<double>(exp2f(-exp_b * log2_theta));
    // Exact FP64 range reduction into [-pi, pi] avoids libdevice Payne-Hanek 32 B
    // stack frame while keeping full accuracy up to 1M context positions.
    constexpr double INV_TWO_PI = 0.159154943091895335768883763372514362;
    constexpr double TWO_PI = 6.283185307179586476925286766559005768;
    const double ang_a = static_cast<double>(pos) * inv_freq_a;
    const double ang_b = static_cast<double>(pos) * inv_freq_b;
    const float red_a = static_cast<float>(ang_a - rint(ang_a * INV_TWO_PI) * TWO_PI);
    const float red_b = static_cast<float>(ang_b - rint(ang_b * INV_TWO_PI) * TWO_PI);

    float sa, ca;
    float sb, cb;
    __sincosf(red_a, &sa, &ca);
    __sincosf(red_b, &sb, &cb);

    y0 = __float2bfloat16_rn(n0 * ca - n2 * sa);
    y2 = __float2bfloat16_rn(n0 * sa + n2 * ca);
    y1 = __float2bfloat16_rn(n1 * cb - n3 * sb);
    y3 = __float2bfloat16_rn(n1 * sb + n3 * cb);
}

__device__ __forceinline__ int swiz_col_d128(int row, int col) {
    const int chunk = col >> 3;
    const int sub = col & 7;
    return ((chunk ^ (row & 7)) << 3) | sub;
}

}  // namespace

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 8) void dspark_ctx_kv_rope_cache_cuda(
    const __nv_bfloat16* __restrict__ k_ctx_in_ptr,
    const __nv_bfloat16* __restrict__ v_ctx_in_ptr,
    const __nv_bfloat16* __restrict__ k_norm_ctx_w_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    __nv_bfloat16* __restrict__ k_cache_ptr,
    __nv_bfloat16* __restrict__ v_cache_ptr,
    int32_t kv_cache_slot_stride,
    int32_t sliding_window_size,
    int32_t is_sliding,
    float rope_theta,
    float rms_norm_eps
) {
    // Grid: (M_ctx, 2, 1), block: 128 (4 warps). 2 * 4 = 8 = KV_HEADS.
    const int tok = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int kh = static_cast<int>(blockIdx.y) * NUM_WARPS + warp;
    if (kh >= KV_HEADS) {
        return;
    }

    const int32_t slot = slot_ids_ptr[tok];
    const int32_t pos = positions_ptr[tok];
    if (slot < 0 || pos < 0 || kv_cache_slot_stride <= 0) {
        return;
    }

    const int32_t eff_win = (sliding_window_size > 0) ? sliding_window_size : SLIDING_WINDOW;
    const int32_t cache_pos = (is_sliding != 0) ? (pos % eff_win) : pos;
    if (cache_pos < 0 || cache_pos >= kv_cache_slot_stride) {
        return;
    }

    const int64_t src_base = (static_cast<int64_t>(tok) * KV_HEADS + kh) * D;
    const int64_t dst_base =
        ((static_cast<int64_t>(slot) * kv_cache_slot_stride + cache_pos) * KV_HEADS + kh) * D;

    __nv_bfloat16 y0, y1, y2, y3;
    rmsnorm_neox_rope_warp(
        k_ctx_in_ptr + src_base,
        k_norm_ctx_w_ptr,
        pos,
        rope_theta,
        rms_norm_eps,
        lane,
        y0,
        y1,
        y2,
        y3
    );

    k_cache_ptr[dst_base + lane] = y0;
    k_cache_ptr[dst_base + lane + 32] = y1;
    k_cache_ptr[dst_base + lane + 64] = y2;
    k_cache_ptr[dst_base + lane + 96] = y3;

    // Copy V directly (no norm, no RoPE) with 8-byte coalesced vector loads/stores.
    const int d = lane * 4;
    *reinterpret_cast<uint2*>(v_cache_ptr + dst_base + d) =
        *reinterpret_cast<const uint2*>(v_ctx_in_ptr + src_base + d);
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 4) void dspark_bidir_block_attn_cuda(
    const __nv_bfloat16* __restrict__ q_in_ptr,
    const __nv_bfloat16* __restrict__ block_k_in_ptr,
    const __nv_bfloat16* __restrict__ block_v_in_ptr,
    const __nv_bfloat16* __restrict__ q_norm_w_ptr,
    const __nv_bfloat16* __restrict__ k_norm_w_ptr,
    const __nv_bfloat16* __restrict__ k_cache_ptr,
    const __nv_bfloat16* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ ctx_kv_lens_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int32_t kv_cache_slot_stride,
    int32_t sliding_window_size,
    int32_t is_sliding,
    int32_t block_len,
    float rope_theta,
    float rms_norm_eps,
    float scale
) {
    // Grid: (B, 2, 8), block: 128 (4 warps).
    //   blockIdx.x = req in [0..B)
    //   blockIdx.y = q_tile in {0, 1}: covers tokens [q_tile*4 .. q_tile*4 + 3] x 3 GQA heads = 12 rows
    //   blockIdx.z = kv_head in [0..7]
    const int req = static_cast<int>(blockIdx.x);
    const int q_tile = static_cast<int>(blockIdx.y);
    const int kv_head = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int tid_g = lane & 3;

    const int eff_block_len = (block_len > MAX_BLOCK_LEN) ? MAX_BLOCK_LEN : block_len;
    const int t_base = q_tile * Q_TILE_TOKENS;
    if (eff_block_len <= 0 || t_base >= eff_block_len) {
        return;
    }

    // Total static shared memory:
    //   s_k: 8192 B, s_v: 8192 B, s_scores: 6144 B, s_p: 1280 B,
    //   s_alpha/s_row_norm: 128 B -> 23,936 B (~23.4 KiB < 48 KiB).
    __shared__ alignas(16) __nv_bfloat16 s_k[BN * D];
    __shared__ alignas(16) __nv_bfloat16 s_v[BN * D];
    __shared__ alignas(16) float s_scores[NUM_WARPS][Q_TILE_ROWS][BN];
    __shared__ alignas(16) __nv_bfloat16 s_p[16][P_STRIDE];
    __shared__ alignas(16) float s_alpha[16];
    __shared__ alignas(16) float s_row_norm[16];

    const int32_t slot = slot_ids_ptr[req];
    const int32_t ctx_len_raw = ctx_kv_lens_ptr[req];
    const int32_t block_offset = (ctx_len_raw > 0) ? ctx_len_raw : 0;
    const int32_t eff_win = (sliding_window_size > 0) ? sliding_window_size : SLIDING_WINDOW;
    const bool pow2_win = (is_sliding != 0) && ((eff_win & (eff_win - 1)) == 0);

    int32_t k_start = 0;
    int32_t k_end = 0;
    if (slot >= 0 && block_offset > 0 && kv_cache_slot_stride > 0) {
        if (is_sliding != 0) {
            k_end = block_offset;
            k_start = (k_end > eff_win) ? (k_end - eff_win) : 0;
        } else {
            k_end = (block_offset < kv_cache_slot_stride) ? block_offset : kv_cache_slot_stride;
            k_start = 0;
        }
    }
    const int32_t num_ctx_keys = (k_end > k_start) ? (k_end - k_start) : 0;
    const int32_t num_ctx_tiles = (num_ctx_keys + BN - 1) / BN;

    // 0. Prologue: fuse q_norm + NeoX RoPE (at block_offset + t) for the 12 query rows
    //    using s_k[0..11][0..127] as temporary staging, then load into MMA q_reg[2][4].
    //    Each warp processes 3 rows: row_idx = warp * 3 + r_idx.
    #pragma unroll
    for (int r_idx = 0; r_idx < 3; ++r_idx) {
        const int row_idx = warp * 3 + r_idx;
        const int t = t_base + (row_idx / GQA);
        const int g = row_idx % GQA;
        __nv_bfloat16* dst_row = s_k + row_idx * D;
        if (t < eff_block_len) {
            const int head = kv_head * GQA + g;
            const int64_t q_off =
                ((static_cast<int64_t>(req) * block_len + t) * HEADS + head) * D;
            __nv_bfloat16 y0, y1, y2, y3;
            rmsnorm_neox_rope_warp(
                q_in_ptr + q_off,
                q_norm_w_ptr,
                block_offset + t,
                rope_theta,
                rms_norm_eps,
                lane,
                y0,
                y1,
                y2,
                y3
            );
            dst_row[lane] = y0;
            dst_row[lane + 32] = y1;
            dst_row[lane + 64] = y2;
            dst_row[lane + 96] = y3;
        } else {
            const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f);
            dst_row[lane] = zero;
            dst_row[lane + 32] = zero;
            dst_row[lane + 64] = zero;
            dst_row[lane + 96] = zero;
        }
    }
    // Zero bottom 4 padded rows of s_p[12..15][0..31] once before the loop.
    s_p[Q_TILE_ROWS + warp][lane] = __float2bfloat16_rn(0.0f);
    __syncthreads();

    uint32_t q_reg[2][4];
    const int r0 = g_id;
    const int r1 = g_id + 8;
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        const int k_col0 = warp * D_PER_WARP + kt * 16 + 2 * tid_g;
        const int k_col1 = k_col0 + 8;
        q_reg[kt][0] = *reinterpret_cast<const uint32_t*>(s_k + r0 * D + k_col0);
        q_reg[kt][1] =
            (r1 < Q_TILE_ROWS) ? *reinterpret_cast<const uint32_t*>(s_k + r1 * D + k_col0) : 0u;
        q_reg[kt][2] = *reinterpret_cast<const uint32_t*>(s_k + r0 * D + k_col1);
        q_reg[kt][3] =
            (r1 < Q_TILE_ROWS) ? *reinterpret_cast<const uint32_t*>(s_k + r1 * D + k_col1) : 0u;
    }
    __syncthreads();

    // Output accumulator O[16, 32] for this warp's 32-dim slice (16 float regs/thread).
    float o_acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    // Per-warp online softmax state for 3 rows: row_idx = warp * 3 + r_idx (no sink!).
    float row_max[3] = {-INFINITY, -INFINITY, -INFINITY};
    float row_norm[3] = {0.0f, 0.0f, 0.0f};

    const float score_scale = scale * LOG2E;
    const int ld_mat = lane >> 3;
    const int ld_row_in_mat = lane & 7;

    auto issue_ctx_kv_async =
        [&](const __nv_bfloat16* cache_ptr, __nv_bfloat16* smem_buf, int32_t tile) {
            const int32_t tile_k0 = k_start + tile * BN;
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int r = iter * 8 + warp * 2 + (lane >> 4);
                const int chunk = lane & 15;
                const int32_t k_pos = tile_k0 + r;
                const bool in_range = (slot >= 0) && (k_pos >= 0) && (k_pos < k_end);
                int32_t cache_pos = 0;
                if (in_range) {
                    if (is_sliding != 0) {
                        cache_pos = pow2_win ? (k_pos & (eff_win - 1)) : (k_pos % eff_win);
                    } else {
                        cache_pos = k_pos;
                    }
                }
                const bool valid =
                    in_range && (cache_pos >= 0) && (cache_pos < kv_cache_slot_stride);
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

    auto run_qk_softmax = [&](int32_t valid_count) {
        // Partial Q @ K^T: [16, 32] x [32, 32] -> [16, 32].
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

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col_pair = nt * 4 + tid_g;
            const int swiz0 = col_pair ^ ((r0 & 3) << 2);
            *reinterpret_cast<float2*>(&s_scores[warp][r0][swiz0 * 2]) =
                make_float2(s_acc[nt][0], s_acc[nt][1]);
            if (r1 < Q_TILE_ROWS) {
                const int swiz1 = col_pair ^ ((r1 & 3) << 2);
                *reinterpret_cast<float2*>(&s_scores[warp][r1][swiz1 * 2]) =
                    make_float2(s_acc[nt][2], s_acc[nt][3]);
            }
        }
        __syncthreads();

        const bool valid_col = (lane < valid_count);
        const int col_pair = lane >> 1;
        const int col_sub = lane & 1;
        #pragma unroll
        for (int r_idx = 0; r_idx < 3; ++r_idx) {
            const int h = warp * 3 + r_idx;
            const int swiz_c = ((col_pair ^ ((h & 3) << 2)) << 1) | col_sub;
            const float dot =
                (s_scores[0][h][swiz_c] + s_scores[1][h][swiz_c]) +
                (s_scores[2][h][swiz_c] + s_scores[3][h][swiz_c]);
            const float score = valid_col ? (dot * score_scale) : -INFINITY;
            const float tile_max = warp_reduce_max(score);
            const float next_max = fmaxf(row_max[r_idx], tile_max);
            const bool finite_max = isfinite(next_max);
            const float alpha =
                (row_norm[r_idx] > 0.0f && finite_max) ? exp2f(row_max[r_idx] - next_max) : 0.0f;
            const float prob = (valid_col && finite_max) ? exp2f(score - next_max) : 0.0f;
            const float tile_sum = warp_reduce_sum(prob);
            row_norm[r_idx] = row_norm[r_idx] * alpha + tile_sum;
            row_max[r_idx] = next_max;
            s_p[h][lane] = __float2bfloat16_rn(prob);
            if (lane == 0) {
                s_alpha[h] = alpha;
            }
        }
    };

    auto run_pv_update = [&]() {
        const float a0 = s_alpha[r0];
        const float a1 = (r1 < Q_TILE_ROWS) ? s_alpha[r1] : 0.0f;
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
            }
        }
    };

    // Phase A: Stream cached persistent context KV tiles via 2-stage cp.async.cg.
    if (num_ctx_tiles > 0) {
        issue_ctx_kv_async(k_cache_ptr, s_k, 0);
        issue_ctx_kv_async(v_cache_ptr, s_v, 0);

        for (int32_t tile = 0; tile < num_ctx_tiles; ++tile) {
            const bool has_next = (tile + 1) < num_ctx_tiles;
            const int32_t tile_k0 = k_start + tile * BN;
            const int32_t rem = k_end - tile_k0;
            const int32_t valid_count = (rem < BN) ? rem : BN;

            cp_async_wait<1>();
            __syncthreads();

            // Partial Q @ K[tile]^T -> s_scores.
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
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col_pair = nt * 4 + tid_g;
                const int swiz0 = col_pair ^ ((r0 & 3) << 2);
                *reinterpret_cast<float2*>(&s_scores[warp][r0][swiz0 * 2]) =
                    make_float2(s_acc[nt][0], s_acc[nt][1]);
                if (r1 < Q_TILE_ROWS) {
                    const int swiz1 = col_pair ^ ((r1 & 3) << 2);
                    *reinterpret_cast<float2*>(&s_scores[warp][r1][swiz1 * 2]) =
                        make_float2(s_acc[nt][2], s_acc[nt][3]);
                }
            }
            __syncthreads();

            if (has_next) {
                issue_ctx_kv_async(k_cache_ptr, s_k, tile + 1);
            }

            const bool valid_col = (lane < valid_count);
            const int col_pair = lane >> 1;
            const int col_sub = lane & 1;
            #pragma unroll
            for (int r_idx = 0; r_idx < 3; ++r_idx) {
                const int h = warp * 3 + r_idx;
                const int swiz_c = ((col_pair ^ ((h & 3) << 2)) << 1) | col_sub;
                const float dot =
                    (s_scores[0][h][swiz_c] + s_scores[1][h][swiz_c]) +
                    (s_scores[2][h][swiz_c] + s_scores[3][h][swiz_c]);
                const float score = valid_col ? (dot * score_scale) : -INFINITY;
                const float tile_max = warp_reduce_max(score);
                const float next_max = fmaxf(row_max[r_idx], tile_max);
                const bool finite_max = isfinite(next_max);
                const float alpha = (row_norm[r_idx] > 0.0f && finite_max)
                                        ? exp2f(row_max[r_idx] - next_max)
                                        : 0.0f;
                const float prob = (valid_col && finite_max) ? exp2f(score - next_max) : 0.0f;
                const float tile_sum = warp_reduce_sum(prob);
                row_norm[r_idx] = row_norm[r_idx] * alpha + tile_sum;
                row_max[r_idx] = next_max;
                s_p[h][lane] = __float2bfloat16_rn(prob);
                if (lane == 0) {
                    s_alpha[h] = alpha;
                }
            }

            if (has_next) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            run_pv_update();

            if (has_next) {
                __syncthreads();
                issue_ctx_kv_async(v_cache_ptr, s_v, tile + 1);
            }
        }
        __syncthreads();
    }

    // Phase B: Final bidirectional tile for the <= 8 block KV tokens (k_norm + NeoX RoPE
    // at block_offset + t, written directly into XOR-swizzled s_k / s_v, zero-padded to BN=32).
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int t = warp * 2 + iter;  // 0..7
        if (t < eff_block_len) {
            const int64_t bk_off =
                ((static_cast<int64_t>(req) * block_len + t) * KV_HEADS + kv_head) * D;
            __nv_bfloat16 y0, y1, y2, y3;
            rmsnorm_neox_rope_warp(
                block_k_in_ptr + bk_off,
                k_norm_w_ptr,
                block_offset + t,
                rope_theta,
                rms_norm_eps,
                lane,
                y0,
                y1,
                y2,
                y3
            );
            s_k[t * D + swiz_col_d128(t, lane)] = y0;
            s_k[t * D + swiz_col_d128(t, lane + 32)] = y1;
            s_k[t * D + swiz_col_d128(t, lane + 64)] = y2;
            s_k[t * D + swiz_col_d128(t, lane + 96)] = y3;
        } else {
            const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f);
            s_k[t * D + swiz_col_d128(t, lane)] = zero;
            s_k[t * D + swiz_col_d128(t, lane + 32)] = zero;
            s_k[t * D + swiz_col_d128(t, lane + 64)] = zero;
            s_k[t * D + swiz_col_d128(t, lane + 96)] = zero;
        }
    }

    // Load block_v[0..eff_block_len-1] into XOR-swizzled s_v and zero unused rows [8..31] of s_k/s_v.
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    {
        const int r = tid >> 4;        // 0..7
        const int chunk = tid & 15;    // 0..15
        const int swiz_chunk = chunk ^ (r & 7);
        if (r < eff_block_len) {
            const int64_t bv_off =
                ((static_cast<int64_t>(req) * block_len + r) * KV_HEADS + kv_head) * D +
                chunk * 8;
            *reinterpret_cast<uint4*>(s_v + r * D + swiz_chunk * 8) =
                *reinterpret_cast<const uint4*>(block_v_in_ptr + bv_off);
        } else {
            *reinterpret_cast<uint4*>(s_v + r * D + swiz_chunk * 8) = zero_u4;
        }
    }
    #pragma unroll
    for (int iter = 1; iter < 4; ++iter) {
        const int r = iter * 8 + (tid >> 4);  // 8..31
        const int chunk = tid & 15;
        const int swiz_chunk = chunk ^ (r & 7);
        *reinterpret_cast<uint4*>(s_k + r * D + swiz_chunk * 8) = zero_u4;
        *reinterpret_cast<uint4*>(s_v + r * D + swiz_chunk * 8) = zero_u4;
    }
    __syncthreads();

    run_qk_softmax(eff_block_len);
    __syncthreads();
    run_pv_update();

    // Publish final per-row normalizer to all 4 warps.
    if (lane == 0) {
        #pragma unroll
        for (int r_idx = 0; r_idx < 3; ++r_idx) {
            const int h = warp * 3 + r_idx;
            s_row_norm[h] = row_norm[r_idx];
        }
    }
    __syncthreads();

    // Epilogue: normalize O / l and write BF16 [B, block_len, 24, 128] (no output gate).
    const float l0 = s_row_norm[r0];
    const float l1 = (r1 < Q_TILE_ROWS) ? s_row_norm[r1] : 0.0f;
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / fmaxf(l0, NORM_FLOOR)) : 0.0f;
    const float inv_l1 = (r1 < Q_TILE_ROWS && l1 > 0.0f) ? (1.0f / fmaxf(l1, NORM_FLOOR)) : 0.0f;

    const int t0 = t_base + (r0 / GQA);
    const int head0 = kv_head * GQA + (r0 % GQA);
    const int t1 = t_base + (r1 / GQA);
    const int head1 = kv_head * GQA + (r1 % GQA);

    const int64_t out_row0 =
        ((static_cast<int64_t>(req) * block_len + t0) * HEADS + head0) * D;
    const int64_t out_row1 =
        ((static_cast<int64_t>(req) * block_len + t1) * HEADS + head1) * D;

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int d = warp * D_PER_WARP + nt * 8 + 2 * tid_g;
        if (t0 < eff_block_len) {
            *reinterpret_cast<__nv_bfloat162*>(out_ptr + out_row0 + d) =
                __floats2bfloat162_rn(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
        }
        if (r1 < Q_TILE_ROWS && t1 < eff_block_len) {
            *reinterpret_cast<__nv_bfloat162*>(out_ptr + out_row1 + d) =
                __floats2bfloat162_rn(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
        }
    }
}
