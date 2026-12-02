// Projection-only SM80 experiment. The sealed W12 pack owns positions, BOS and consume.
#include "reuse_project32_v1.cuh"
using namespace reuse_project32_v1;

namespace {
__device__ __forceinline__ const bits* packed_at(const bits* old, const int* pages,
        const bits* staged, int slot, int past, int stride) {
    if (slot >= past) return staged + size_t(slot-past)*packed;
    size_t row = pages ? size_t(pages[slot/64])*stride + slot%64 : size_t(slot%512);
    return old + row*packed;
}

template<int Tile>
__device__ __forceinline__ void project(const bits* old, const int* pages,
        const bits* staged, const bits* w, const int* slots, bits* y, int past,
        int page_stride, int live, bits (&x)[long_tile][latent],
        float (&weight_block)[tile_channels][33]) {
    int tid = threadIdx.x, warp = tid/32, lane = tid%32;
    for (int r = warp; r < Tile; r += warps) {
        const bits* src = r < live ? packed_at(old,pages,staged,slots[r],past,page_stride) : nullptr;
        for (int k = lane; k < latent; k += 32) x[r][k] = src ? src[k] : bits(0);
    }
    float total[Tile/warps][2] = {};
    for (int k0 = 0; k0 < latent; k0 += 32) {
        for (int i = tid; i < tile_channels*32; i += warps*32)
            weight_block[i/32][i%32] = fp(w[(i/32)*latent+k0+i%32]);
        __syncthreads();
#pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            int k = paired_k(j);
            float lo = weight_block[lane][k], hi = weight_block[32+lane][k];
#pragma unroll
            for (int r = 0; r < Tile/warps; ++r) {
                float a = fp(x[position(warp,r)][k0+k]);
                total[r][0] = step(total[r][0],a,lo);
                total[r][1] = step(total[r][1],a,hi);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < Tile/warps; ++r) {
        int pos = position(warp,r);
        if (pos < live) {
            y[pos*channels+lane] = bf(total[r][0]);
            y[pos*channels+32+lane] = bf(total[r][1]);
        }
    }
}
}

extern "C" __global__ void hy4_reuse_project32_v1(const bits* old, const int* pages,
        const bits* staged, const bits* weights, const int* map, bits* expanded,
        int past, int context, int page_stride, int capacity, int head_start) {
    const int base = tile_base(blockIdx.x), live = map[0]-base;
    const int tile = active_tile(live);
    if (tile == 0 || context == 1) return;
    int local_head = blockIdx.y, head = head_start+local_head, channel = blockIdx.z*tile_channels;
    const bits* w = weights+(size_t(head)*channels+channel)*latent;
    bits* y = expanded+(size_t(local_head)*capacity+base)*channels+channel;
    __shared__ bits x[long_tile][latent];
    __shared__ float weight_block[tile_channels][33];
    if (tile == tile_keys)
        project<tile_keys>(old,pages,staged,w,map+1+base,y,past,page_stride,live,x,weight_block);
    else
        project<long_tile>(old,pages,staged,w,map+1+base,y,past,page_stride,live,x,weight_block);
}
