// W12 projection with the same 16 positions and a single shared 32-wide K slab.
#include "reuse_project32_v1.cuh"
using namespace reuse_project32_v1;

extern "C" __global__ void hy4_reuse_project_slab32_v1(const bits* old, const int* pages,
        const bits* staged, const bits* weights, const int* map, bits* expanded,
        int past, int context, int page_stride, int capacity, int head_start) {
    int base = blockIdx.x*tile_keys, live = map[0]-base;
    if (live <= 0 || context == 1) return;
    int tid = threadIdx.x, warp = tid/32, lane = tid%32;
    int local_head = blockIdx.y, head = head_start+local_head, channel = blockIdx.z*tile_channels;
    const bits* w = weights+(size_t(head)*channels+channel)*latent;
    bits* y = expanded+(size_t(local_head)*capacity+base)*channels+channel;

    const bits* rows[tile_keys/warps] = {};
#pragma unroll
    for (int r = 0; r < tile_keys/warps; ++r) {
        int pos = position(warp,r);
        if (pos < live) {
            int slot = map[1+base+pos];
            if (slot >= past) {
                rows[r] = staged + size_t(slot-past)*packed;
            } else {
                size_t row = pages ? size_t(pages[slot/64])*page_stride + slot%64 : size_t(slot%512);
                rows[r] = old + row*packed;
            }
        }
    }
    __shared__ bits x[tile_keys][32];
    __shared__ float weight_block[tile_channels][33];
    float total[tile_keys/warps][2] = {};
    for (int k0 = 0; k0 < latent; k0 += 32) {
#pragma unroll
        for (int r = 0; r < tile_keys/warps; ++r)
            x[position(warp,r)][lane] = rows[r] ? rows[r][k0+lane] : bits(0);
        for (int i = tid; i < tile_channels*32; i += warps*32)
            weight_block[i/32][i%32] = fp(w[(i/32)*latent+k0+i%32]);
        __syncthreads();
#pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            int k = paired_k(j);
            float lo = weight_block[lane][k], hi = weight_block[32+lane][k];
#pragma unroll
            for (int r = 0; r < tile_keys/warps; ++r) {
                float a = fp(x[position(warp,r)][k]);
                total[r][0] = step(total[r][0],a,lo);
                total[r][1] = step(total[r][1],a,hi);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < tile_keys/warps; ++r) {
        int pos = position(warp,r);
        if (pos < live) {
            y[pos*channels+lane] = bf(total[r][0]);
            y[pos*channels+32+lane] = bf(total[r][1]);
        }
    }
}
