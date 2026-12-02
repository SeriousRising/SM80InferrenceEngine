#include "reuse_consume_packed.cuh"
using namespace packed_consumer;

extern "C" void packed_row(int indexed, int n, int context, const int* pos,
        const bits* query, const bits* rotary, const bits* expanded, float sink, const bits* gate,
        bits* scaled, bits* probability, bits* ungated, bits* sigmoid, bits* gated) {
    float q[width], score[2048], lanes[16], peak = sink;
    for (int d = 0; d < width; ++d) q[d] = fp(query[d]);
    for (int t = 0; t < n; ++t) {
        score[t] = packed_logit(q, rotary+size_t(t)*packed, expanded+size_t(t)*channels);
        scaled[t] = bf(score[t]);
        peak = fmaxf(peak, score[t]);
    }
    for (int t = 0; t < n; ++t) score[t] = shifted_exp(score[t], peak);
    for (int lane = 0; lane < 16; ++lane)
        lanes[lane] = chronological_mass(pos, score, n, lane, indexed, context, sink, peak);
    float inv = probability_inverse(lanes, context);
    for (int t = 0; t < n; ++t) probability[t] = bf(mul(score[t], inv));

    ValuePair values[128];
    int kblock = pv_block(context);
    for (int t = 0; t < n; ++t) {
        bool next_block = t && pos[t]/kblock != pos[t-1]/kblock;
        int src = pv_source(pos, t, n);
        const bits* v = expanded+size_t(src)*channels+192;
        for (int d = 0; d < 128; ++d)
            values[d].accumulate(pair_word(v+2*d), fp(probability[src]), next_block);
    }
    for (int d = 0; d < width; ++d) {
        ungated[d] = values[d/2].word(d%2);
        sigmoid[d] = gate_word(gate[d]);
        gated[d] = bf(mul(fp(ungated[d]), fp(sigmoid[d])));
    }
}

extern "C" void packed_logit_probe(const bits* query, const bits* rotary, const bits* expanded,
        float* result) {
    float q[width];
    for (int d = 0; d < width; ++d) q[d] = fp(query[d]);
    float dot = 0.f;
    for (int d = 0; d < 256; d += 2) {
        const bits* key = d < 192 ? expanded+d : rotary+512+d-192;
        dot = fmaf(fp(query[d+1]), fp(key[1]), dot);
        dot = fmaf(fp(query[d]), fp(key[0]), dot);
    }
    result[0] = dot;
    result[1] = dot_segment<64>(q+192, rotary+512, dot_segment<192>(q, expanded, 0.f));
    result[2] = logit(query, rotary, expanded);
    result[3] = packed_logit(q, rotary, expanded);
}
