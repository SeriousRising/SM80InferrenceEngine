// Replay the candidate's position coverage and scalar recurrence on the host.
#include "reuse_project32_v1.cuh"
using namespace reuse_project32_v1;

extern "C" void project32_host(int used, int heads, const bits* gathered,
        const bits* transposed, bits* output) {
    const int cols = heads*channels, blocks = (used+long_tile-1)/long_tile;
#pragma omp parallel for collapse(2)
    for (int block = 0; block < blocks; ++block) for (int col = 0; col < cols; col += tile_channels) {
        const int base = tile_base(block), live = used-base;
        const int tile = active_tile(live);
        for (int warp = 0; warp < warps; ++warp) for (int r = 0; r < tile/warps; ++r) {
            const int pos = position(warp,r);
            if (pos >= live) continue;
            const bits* x = gathered+size_t(base+pos)*packed;
            bits* y = output+size_t(base+pos)*cols+col;
            float total[tile_channels] = {};
            for (int j = 0; j < latent; ++j) {
                const int k = paired_k(j);
                const float a = fp(x[k]);
                const bits* w = transposed+size_t(k)*cols+col;
#pragma omp simd
                for (int d = 0; d < tile_channels; ++d)
                    total[d] = step(total[d],a,fp(w[d]));
            }
            for (int d = 0; d < tile_channels; ++d) y[d] = bf(total[d]);
        }
    }
}
