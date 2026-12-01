// Offline replay of the candidate's ordered contractions. Tensor Core outer
// products of normal BF16 operands contain one exactly representable product.
#include "faithful_math.cuh"
#include <algorithm>
using namespace tiled_fidelity;

extern "C" void expansion(int n, int heads, const bits* kv, const bits* w, const bits* wt, bits* out) {
    const int channels = heads*448;
    if (n == 1) {
#pragma omp parallel for
        for (int d = 0; d < channels; ++d) out[d] = bf(bf_dot<512>(kv,w+size_t(d)*512,true));
        return;
    }
#pragma omp parallel for collapse(2)
    for (int t = 0; t < n; ++t) for (int base = 0; base < channels; base += 128) {
        float total[128] = {};
        for (int j = 0; j < 512; ++j) {
            int k = j ^ 1;
            float a = fp(kv[size_t(t)*576+k]);
#pragma omp simd
            for (int d = 0; d < 128; ++d)
                total[d] = add(total[d],mul(a,fp(wt[size_t(k)*channels+base+d])));
        }
        for (int d = 0; d < 128; ++d) out[size_t(t)*channels+base+d] = bf(total[d]);
    }
}
extern "C" void attention(int n, int rows, int heads, const bits* q, const bits* kv,
        const bits* e, const uint8_t* mask, const float* sinks, const bits* gate, bits* scaled,
        bits* probs, bits* pv, bits* sigmoid, bits* gated) {
#pragma omp parallel for collapse(2)
    for (int r = 0; r < rows; ++r) for (int h = 0; h < heads; ++h) {
        size_t row = size_t(r)*heads+h;
        const bits* query = q+row*256;
        const bits* values = e+size_t(h)*448;
        bits* s = scaled+row*n;
        bits* p = probs+row*n;
        float peak = sinks[h];
        for (int t = 0; t < n; ++t) {
            if (!mask[size_t(r)*n+t]) continue;
            s[t] = bf(logit(query,kv+size_t(t)*576,values+size_t(t)*heads*448));
            peak = std::max(peak,fp(s[t]));
        }
        float lanes[16] = {};
        for (int t = 0; t < n; ++t)
            if (mask[size_t(r)*n+t])
                lanes[t%16] = add(lanes[t%16], shifted_exp(fp(s[t]), peak));
        lanes[n%16] = add(lanes[n%16], shifted_exp(sinks[h],peak));
        if (n+1 < 16) {
            for (int i = 1; i <= n; ++i) lanes[0] = add(lanes[0],lanes[i]);
        } else {
            for (int d = 8; d; d /= 2)
                for (int i = 0; i < d; ++i) lanes[i] = add(lanes[i],lanes[i+d]);
        }
        float inv = inverse(lanes[0]);
        for (int t = 0; t < n; ++t)
            if (mask[size_t(r)*n+t]) p[t] = bf(mul(shifted_exp(fp(s[t]),peak),inv));
        float total[256] = {};
        int block = pv_block(n);
        for (int base = 0; base < n; base += block) {
            float partial[256] = {};
            int stop = std::min(base+block,n);
            for (int j = base; j < stop; ++j) {
                int t = (j^1) < stop ? (j^1) : j;
                if (!mask[size_t(r)*n+t]) continue;
                float prob = fp(p[t]);
#pragma omp simd
                for (int d = 0; d < 256; ++d)
                    partial[d] = add(partial[d],mul(prob,fp(values[size_t(t)*heads*448+192+d])));
            }
            for (int d = 0; d < 256; ++d) total[d] = add(total[d],partial[d]);
        }
        for (int d = 0; d < 256; ++d) {
            size_t dest = row*256+d;
            pv[dest] = bf(total[d]);
            sigmoid[dest] = gate_word(gate[dest]);
            gated[dest] = bf(mul(fp(pv[dest]),fp(sigmoid[dest])));
        }
    }
}
extern "C" void index_scores(int past, int rows, int groups, const bits* query, const bits* head,
        const bits* pooled, float* dots, float* logits) {
#pragma omp parallel for collapse(2)
    for (int r = 0; r < rows; ++r) for (int g = 0; g < groups; ++g) {
        float score = -INFINITY;
        if (g < (past+r)/4) {
            float four = 0.f;
            score = 0.f;
            for (int h = 0; h < 16; ++h) {
                float dot = 0.f;
                for (int k = 0; k < 128; ++k)
                    dot = add(dot, mul(fp(query[(size_t(r)*16+h)*128+k]),fp(pooled[size_t(g)*128+k])));
                dots[(size_t(r)*16+h)*groups+g] = dot;
                float weight = mul(fp(head[r*16+h]),0.02209708691207961f);
                score = add_head(score,four,mul(weight,std::max(dot,0.f)),h,peel_column(r,groups,g));
            }
        }
        logits[size_t(r)*groups+g] = score;
    }
}
