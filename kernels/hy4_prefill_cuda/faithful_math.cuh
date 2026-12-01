#pragma once
#include "../hy4_mla_cuda/fidelity.cuh"

namespace tiled_fidelity {
using namespace fidelity;

// The pinned CPU SGEMV peels the leading columns to a four-float aligned
// output address. Its peeled columns alternate two four-head reductions.
// Each product rounds before its addition, including on the vector body.
HY4_ORDERED float add_head(float total, float& four, float product, int h, bool peel) {
    if (!peel || (h & 4) == 0) return add(total, product);
    four = (h & 3) == 0 ? product : add(four, product);
    return (h & 3) == 3 ? add(total, four) : total;
}
HY4_ORDERED bool peel_column(int row, int groups, int g) {
    return g < ((4u - (unsigned(row) * unsigned(groups) & 3u)) & 3u);
}
HY4_ORDERED int pv_block(int context) { return context <= 1024 ? 512 : 1024; }
HY4_ORDERED float shifted_exp(float score, float peak) { return pool_exp(add(score, -peak)); }
HY4_ORDERED float inverse(float den) {
#ifdef __CUDA_ARCH__
    return __fdiv_rn(1.f, den);
#else
    return 1.f / den;
#endif
}
HY4_ORDERED bits gate_word(bits x) {
    float a = fp(x);
    if (a < -89.f) return bf(0.f);
    if (a > 89.f) return bf(1.f);
    return bf(inverse(add(1.f, pool_exp(-a))));
}
}  // namespace tiled_fidelity
