#pragma once
#include "reuse_math.cuh"

namespace packed_consumer {
using namespace reuse_kv;

HY4_ORDERED float low(uint32_t word) { return fp(bits(word)); }
HY4_ORDERED float high(uint32_t word) { return fp(bits(word >> 16)); }

HY4_ORDERED uint32_t pair_word(const bits* p) {
#ifdef __CUDA_ARCH__
    uint32_t word;
    asm("ld.global.b32 %0, [%1];" : "=r"(word) : "l"(p));
    return word;
#else
    return uint32_t(p[0]) | (uint32_t(p[1]) << 16);
#endif
}

HY4_ORDERED float dot_pair(const float* q, uint32_t key, float sum) {
    sum = fmaf(q[1], high(key), sum);
    return fmaf(q[0], low(key), sum);
}

template<int N>
HY4_ORDERED float dot_segment(const float* query, const bits* key, float sum) {
#pragma unroll 1
    for (int d = 0; d < N; d += 8) {
        uint32_t a, b, c, e;
#ifdef __CUDA_ARCH__
        asm("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(a), "=r"(b), "=r"(c), "=r"(e) : "l"(key+d));
#else
        a = pair_word(key+d);
        b = pair_word(key+d+2);
        c = pair_word(key+d+4);
        e = pair_word(key+d+6);
#endif
        sum = dot_pair(query+d, a, sum);
        sum = dot_pair(query+d+2, b, sum);
        sum = dot_pair(query+d+4, c, sum);
        sum = dot_pair(query+d+6, e, sum);
    }
    return sum;
}

HY4_ORDERED float packed_logit(const float* query, const bits* rotary, const bits* key) {
    float dot = dot_segment<192>(query, key, 0.f);
    dot = dot_segment<64>(query+192, rotary+512, dot);
    return fp(bf(mul(fp(bf(dot)), .0625f)));
}

HY4_ORDERED float chronological_mass(const int* pos, const float* score, int n, int lane,
                                     bool indexed, int context, float sink, float peak) {
    float mass = 0.f;
    if (indexed) {
        // DSA includes the whole four-token group until the causal tail of its final group.
        for (int t = lane & 3; t < n; t += 4)
            if ((pos[t] & 12) == (lane & 12)) mass = add(mass, score[t]);
    } else {
        for (int t = (lane - pos[0]) & 15; t < n; t += 16)
            mass = add(mass, score[t]);
    }
    if ((context & 15) == lane) mass = add(mass, shifted_exp(sink, peak));
    return mass;
}

struct ValuePair {
    float total[2] = {}, partial[2] = {};

    HY4_ORDERED ValuePair() {}

    HY4_ORDERED void accumulate(uint32_t values, float probability, bool next_block) {
        if (next_block) {
            total[0] = add(total[0], partial[0]);
            total[1] = add(total[1], partial[1]);
            partial[0] = partial[1] = 0.f;
        }
        partial[0] = add(partial[0], mul(probability, low(values)));
        partial[1] = add(partial[1], mul(probability, high(values)));
    }

    HY4_ORDERED bits word(int i) const { return bf(add(total[i], partial[i])); }
};
}
