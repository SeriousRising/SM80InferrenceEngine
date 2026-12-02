#include "reuse_project32_v1.cuh"
using namespace reuse_project32_v1;

extern "C" void project32_host(int used, int heads, const bits* gathered,
        const bits* transposed, bits* output) {
    const int cols = heads*channels;
#pragma omp parallel for collapse(2)
    for (int row = 0; row < used; ++row) for (int col = 0; col < cols; col += tile_channels) {
        const bits* x = gathered+size_t(row)*packed;
        bits* y = output+size_t(row)*cols+col;
        float total[tile_channels] = {};
        for (int k0 = 0; k0 < latent; k0 += 32) {
            bits slab[32];
            for (int j = 0; j < 32; ++j) slab[j] = x[k0+j];
            for (int j = 0; j < 32; ++j) {
                const int k = paired_k(j);
                const float a = fp(slab[k]);
                const bits* w = transposed+size_t(k0+k)*cols+col;
#pragma omp simd
                for (int d = 0; d < tile_channels; ++d)
                    total[d] = step(total[d],a,fp(w[d]));
            }
        }
        for (int d = 0; d < tile_channels; ++d) y[d] = bf(total[d]);
    }
}

extern "C" bits fused_projection_word(const bits* x, const bits* w) {
    float acc = 0.f;
    for (int j = 0; j < latent; ++j) {
        const int k = paired_k(j);
        acc = std::fma(fp(x[k]),fp(w[k]),acc);
    }
    return bf(acc);
}
