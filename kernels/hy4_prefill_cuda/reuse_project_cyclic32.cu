#include "reuse_project32_v1.cuh"
using namespace reuse_project32_v1;

// One head and 64 output channels per CTA. A bounded grid walks the live
// map in 32-position tiles, with one 32-term slab resident at a time.
extern "C" __global__ __launch_bounds__(128, 8) void hy4_reuse_project_cyclic32(const bits* old, const int* pages,
        const bits* staged, const bits* weights, const int* map, bits* expanded,
        int past, int context, int page_stride, int capacity, int head_start) {
    const int used = map[0];
    if (tile_base(blockIdx.x) >= used || context == 1) return;

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int local_head = blockIdx.y, channel = blockIdx.z * tile_channels;
    const bits* w = weights + (size_t(head_start + local_head) * channels + channel) * latent;
    __shared__ float x[long_tile][32];
    __shared__ float weight_block[tile_channels][33];

    for (int base = tile_base(blockIdx.x); base < used; base += tile_base(gridDim.x)) {
        constexpr int rows_per_warp = long_tile / warps;
        const int live = used - base;
        const bits* rows[rows_per_warp] = {};
#pragma unroll
        for (int r = 0; r < rows_per_warp; ++r) {
            int pos = position(warp, r);
            if (pos >= live) continue;
            int slot = map[1 + base + pos];
            if (slot >= past) {
                rows[r] = staged + size_t(slot - past) * packed;
            } else {
                size_t row = pages ? size_t(pages[slot / 64]) * page_stride + slot % 64 : size_t(slot % 512);
                rows[r] = old + row * packed;
            }
        }

        float total[rows_per_warp][2] = {};
        for (int k0 = 0; k0 < latent; k0 += 32) {
#pragma unroll
            for (int r = 0; r < rows_per_warp; ++r)
                x[position(warp, r)][lane] = rows[r] ? fp(rows[r][k0 + lane]) : 0.0f;
            for (int i = tid; i < tile_channels * 32; i += warps * 32)
                weight_block[i / 32][i % 32] = fp(w[(i / 32) * latent + k0 + i % 32]);
            __syncthreads();
#pragma unroll 4
            for (int j = 0; j < 32; ++j) {
                const int k = paired_k(j);
                float lo = weight_block[lane][k], hi = weight_block[32 + lane][k];
#pragma unroll
                for (int r = 0; r < rows_per_warp; ++r) {
                    float a = x[position(warp, r)][k];
                    total[r][0] = step(total[r][0], a, lo);
                    total[r][1] = step(total[r][1], a, hi);
                }
            }
            __syncthreads();
        }

        bits* y = expanded + (size_t(local_head) * capacity + base) * channels + channel;
#pragma unroll
        for (int r = 0; r < rows_per_warp; ++r) {
            const int pos = position(warp, r);
            if (pos < live) {
                y[pos * channels + lane] = bf(total[r][0]);
                y[pos * channels + 32 + lane] = bf(total[r][1]);
            }
        }
    }
}
