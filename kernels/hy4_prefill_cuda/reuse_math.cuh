#pragma once
#include "faithful_math.cuh"

namespace reuse_kv {
using namespace tiled_fidelity;
constexpr int tile_queries = 32, tile_keys = 16, tile_channels = 64;
constexpr int width = 256, latent = 512, packed = 576, channels = 448;
constexpr int group_size = 4, selected_groups = 512;
constexpr int boundary = 1 << 30;

HY4_ORDERED int visible(bool indexed, int position) {
    int prior = position / 4;
    return indexed ? 4 * (prior < 511 ? prior : 511) + position % 4 + 1
                   : (position < 512 ? position + 1 : 512);
}

// Index in the chronological compact list supplying the next high-then-low
// product. An unpaired first or last position keeps its own index.
HY4_ORDERED int pv_source(const int* pos, int i, int count) {
    if ((pos[i] & 1) != 0)
        return i && pos[i-1] == pos[i]-1 ? i-1 : i;
    return i+1 < count && pos[i+1] == pos[i]+1 ? i+1 : i;
}

HY4_ORDERED float probability_inverse(float* lanes, int context) {
    if (context + 1 < 16) {
        for (int i = 1; i <= context; ++i) lanes[0] = add(lanes[0], lanes[i]);
    } else {
        for (int d = 8; d; d /= 2)
            for (int i = 0; i < d; ++i) lanes[i] = add(lanes[i], lanes[i+d]);
    }
    return inverse(lanes[0]);
}
}
