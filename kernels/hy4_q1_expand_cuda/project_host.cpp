#include "project.cuh"

using namespace q1_expand;

extern "C" void hy4_q1_expand_kv_v1_host(int visible, int heads, const bits* gathered,
        const bits* weights, bits* expanded, int context) {
    #pragma omp parallel for collapse(2)
    for (int base = 0; base < visible; base += positions_per_tile) {
        for (int head = 0; head < heads; ++head) {
            for (int tile = 0; tile < channels; tile += channels_per_tile) {
                for (int lane = 0; lane < channels_per_tile; ++lane) {
                    int channel = tile + lane;
                    const bits* w = weights + (size_t(head) * channels + channel) * latent;
                    if (context == 1) {
                        float sum[16] = {};
                        for (int sub = 0; sub < 16; ++sub)
                            for (int k = sub * 2; k < latent; k += 32) {
                                sum[sub] = step(sum[sub], fp(gathered[k+1]), fp(w[k+1]));
                                sum[sub] = step(sum[sub], fp(gathered[k]), fp(w[k]));
                            }
                        for (int sub = 0; sub < 8; ++sub)
                            sum[sub] = add(sum[sub], sum[sub+8]);
                        for (int sub = 0; sub < 4; ++sub)
                            sum[sub] = add(sum[sub], sum[sub+4]);
                        float lo = add(sum[0], sum[1]), hi = add(sum[2], sum[3]);
                        expanded[output_index(0, head, heads, channel)] = bf(add(lo, hi));
                        continue;
                    }
                    for (int warp = 0; warp < warps; ++warp) {
                        for (int r = 0; r < positions_per_warp; ++r) {
                            int pos = base + warp + warps * r;
                            if (pos >= visible) continue;
                            const bits* x = gathered + size_t(pos) * packed;
                            float sum = 0.0f;
                            for (int j = 0; j < latent; ++j) {
                                int k = paired_index(j);
                                sum = step(sum, fp(x[k]), fp(w[k]));
                            }
                            expanded[output_index(pos, head, heads, channel)] = bf(sum);
                        }
                    }
                }
            }
        }
    }
}
