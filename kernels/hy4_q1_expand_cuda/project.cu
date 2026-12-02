#include "project.cuh"

using namespace q1_expand;

// Gathered positions and output have exactly the scalar expansion layout.
extern "C" __global__ __launch_bounds__(threads) void hy4_q1_expand_kv_v1(
    const bits* gathered, const bits* weights, bits* expanded, int visible, int context) {
    int base = int(blockIdx.x) * positions_per_tile, head = blockIdx.y;
    int tile_channel = int(blockIdx.z) * channels_per_tile;
    const bits* w = weights + (size_t(head) * channels + tile_channel) * latent;
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;

    if (context == 1) {
        int sub = lane % 16;
        for (int d = tid / 16; d < channels_per_tile; d += threads / 16) {
            const bits* row = w + size_t(d) * latent;
            float sum = 0.0f;
            for (int k = sub * 2; k < latent; k += 32) {
                sum = step(sum, fp(gathered[k+1]), fp(row[k+1]));
                sum = step(sum, fp(gathered[k]), fp(row[k]));
            }
            #pragma unroll
            for (int shift : {8, 4, 1, 2})
                sum = add(sum, __shfl_xor_sync(0xffffffffu, sum, shift, 16));
            if (sub == 0)
                expanded[output_index(0, head, gridDim.y, tile_channel+d)] = bf(sum);
        }
        return;
    }

    __shared__ bits x[positions_per_tile][latent];
    __shared__ float weight_slab[channels_per_tile][33];
    #pragma unroll
    for (int r = 0; r < positions_per_warp; ++r) {
        int pos = warp + warps * r;
        if (base+pos < visible) {
            const bits* row = gathered + size_t(base+pos) * packed;
            for (int k = lane; k < latent; k += 32)
                x[pos][k] = row[k];
        } else {
            for (int k = lane; k < latent; k += 32)
                x[pos][k] = 0;
        }
    }

    float sum[positions_per_warp][2] = {};
    for (int k0 = 0; k0 < latent; k0 += 32) {
        for (int i = tid; i < channels_per_tile * 32; i += threads)
            weight_slab[i / 32][i % 32] = fp(w[(i / 32) * latent + k0 + i % 32]);
        __syncthreads();
        #pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            int k = paired_index(j);
            float lo = weight_slab[lane][k];
            float hi = weight_slab[lane+32][k];
            #pragma unroll
            for (int r = 0; r < positions_per_warp; ++r) {
                float a = fp(x[warp + warps * r][k0+k]);
                sum[r][0] = step(sum[r][0], a, lo);
                sum[r][1] = step(sum[r][1], a, hi);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < positions_per_warp; ++r) {
        int pos = base + warp + warps * r;
        if (pos < visible) {
            size_t at = output_index(pos, head, gridDim.y, tile_channel+lane);
            expanded[at] = bf(sum[r][0]);
            expanded[at+32] = bf(sum[r][1]);
        }
    }
}
