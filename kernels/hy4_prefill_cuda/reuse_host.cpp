// CPU twin of the compact consumer. Projection and IndexPool use the frozen
// W8 host implementation. All outputs here are compact causal coordinates.
#include "reuse_math.cuh"
#include <algorithm>
using namespace reuse_kv;

// A stripe may contain a single 448-channel head or any other tail. The
// logical query shape chooses GEMV, independently of the union length.
extern "C" void project_compact(int context, int used, int heads, const bits* kv,
        const bits* weights, const bits* transposed, bits* result) {
    int cols = heads*channels;
#pragma omp parallel for collapse(2)
    for (int row = 0; row < used; ++row) for (int base = 0; base < cols; base += tile_channels) {
        const bits* x = kv+size_t(row)*packed;
        bits* out = result+size_t(row)*cols+base;
        if (context == 1) {
            for (int d = 0; d < tile_channels; ++d)
                out[d] = bf(bf_dot<512>(x,weights+size_t(base+d)*latent,true));
        } else {
            float acc[tile_channels] = {};
            for (int j = 0; j < latent; ++j) {
                int k = j ^ 1;
                float a = fp(x[k]);
#pragma omp simd
                for (int d = 0; d < tile_channels; ++d)
                    acc[d] = add(acc[d],mul(a,fp(transposed[size_t(k)*cols+base+d])));
            }
            for (int d = 0; d < tile_channels; ++d) out[d] = bf(acc[d]);
        }
    }
}

extern "C" void consume_compact(int first, int count, int past, int context, int heads,
        int start_head, int stripe, int row_stride, int used, const int* positions,
        const int* compact, const bits* q, const bits* kv, const bits* expanded,
        const float* sinks, const bits* gates, bits* scaled, bits* probability,
        bits* ungated, bits* sigmoid, bits* gated) {
#pragma omp parallel for collapse(2)
    for (int r = 0; r < count; ++r) for (int local = 0; local < stripe; ++local) {
        int row = first+r, h = start_head+local, n = visible(heads == 32, past+row);
        const bits* query = q+(size_t(row)*heads+h)*256;
        const bits* e = expanded+size_t(local)*used*channels;
        const int* idx = compact+r*row_stride;
        size_t target = (size_t(r)*stripe+local)*row_stride;
        float peak = sinks[h], s[2048], lanes[16] = {};
        int abs[2048];
        for (int t = 0; t < n; ++t) {
            int u = idx[t];
            abs[t] = positions[u];
            s[t] = logit(query,kv+size_t(abs[t])*packed,e+size_t(u)*channels);
            scaled[target+t] = bf(s[t]);
            peak = std::max(peak,s[t]);
        }
        for (int t = 0; t < n; ++t) {
            s[t] = shifted_exp(s[t],peak);
            lanes[abs[t]%16] = add(lanes[abs[t]%16],s[t]);
        }
        lanes[context%16] = add(lanes[context%16],shifted_exp(sinks[h],peak));
        float inv = probability_inverse(lanes,context);
        for (int t = 0; t < n; ++t)
            probability[target+t] = bf(mul(s[t],inv));
        float total[256] = {}, partial[256] = {};
        int kblock = pv_block(context);
        for (int t = 0; t < n; ++t) {
            if (t && abs[t]/kblock != abs[t-1]/kblock) {
#pragma omp simd
                for (int d = 0; d < 256; ++d) { total[d] = add(total[d],partial[d]); partial[d] = 0.f; }
            }
            int src = pv_source(abs,t,n);
            const bits* values = e+size_t(idx[src])*channels+192;
            float p = fp(probability[target+src]);
#pragma omp simd
            for (int d = 0; d < 256; ++d)
                partial[d] = add(partial[d],mul(p,fp(values[d])));
        }
        for (int d = 0; d < 256; ++d) {
            size_t address = (size_t(r)*stripe+local)*256+d;
            bits y = bf(add(total[d],partial[d])), g = gate_word(gates[(size_t(row)*heads+h)*256+d]);
            ungated[address] = y; sigmoid[address] = g; gated[address] = bf(mul(fp(y),fp(g)));
        }
    }
}
