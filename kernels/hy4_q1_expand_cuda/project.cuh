#pragma once

#include "../hy4_mla_cuda/fidelity.cuh"

namespace q1_expand {
using fidelity::add;
using fidelity::bf;
using fidelity::bits;
using fidelity::fp;

constexpr int latent = 512;
constexpr int packed = 576;
constexpr int channels = 448;
constexpr int positions_per_tile = 16;
constexpr int channels_per_tile = 64;
constexpr int threads = 128;
constexpr int warps = 4;
constexpr int positions_per_warp = positions_per_tile / warps;

HY4_ORDERED size_t output_index(int position, int head, int heads, int channel) {
    return (size_t(position) * heads + head) * channels + channel;
}

HY4_ORDERED float step(float sum, float x, float w) {
#ifdef __CUDA_ARCH__
    return __fmaf_rn(x, w, sum);
#else
    return std::fma(x, w, sum);
#endif
}

HY4_ORDERED int paired_index(int k) { return k ^ 1; }
}
