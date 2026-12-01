#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_bf16.h>
#define HY4_ORDERED __device__ __forceinline__
#else
#define HY4_ORDERED inline
#endif

// Operations shared by the SM80 fidelity pack and its offline CPU replay.
// The reference outputs come from the pinned upstream model.
namespace fidelity {
using bits = uint16_t;

HY4_ORDERED float fp(bits x) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(uint32_t(x) << 16);
#else
    uint32_t u = uint32_t(x) << 16;
    float f; std::memcpy(&f, &u, sizeof(f)); return f;
#endif
}
HY4_ORDERED bits bf(float x) {
#ifdef __CUDA_ARCH__
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
#else
    uint32_t u; std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return bits((u >> 16) | 0x40u);
    return bits((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
#endif
}
HY4_ORDERED float mul(float x, float y) {
#ifdef __CUDA_ARCH__
    return __fmul_rn(x, y);
#else
    return x * y;
#endif
}
HY4_ORDERED float add(float x, float y) {
#ifdef __CUDA_ARCH__
    return __fadd_rn(x, y);
#else
    return x + y;
#endif
}
HY4_ORDERED bits rotate(const bits* pair, int parity, float c, float s) {
    return bf(add(mul(fp(pair[parity]), c), mul(fp(pair[1-parity]), parity ? s : -s)));
}
HY4_ORDERED void phase(const int* thw, const float* inv, float* c, float* s,
                       int absolute, int step, int t, int f) {
    int pos = thw ? thw[size_t(t)*3 + (f < 30 ? f%3 : 0)] : absolute + t*step;
    // The model multiplies in FP32. Double trigonometry avoids the amplified
    // single-precision approximation error observed near BF16 rotary cancellation.
    double angle = double(mul(float(pos), inv[f]));
    // Every accepted position is i32 and every inverse frequency is <= 1.
    // Split pi/2 keeps range reduction accurate across that entire input domain.
    double turn = nearbyint(angle * 0.63661977236758134308);
    double r = fma(-turn, 1.57079632673412561417, angle);
    r = fma(-turn, 6.07710050650619224932e-11, r);
    double z = r*r;
    double sn = r * (1.0 + z * (-1.0/6 + z * (1.0/120 + z * (-1.0/5040 +
                z * (1.0/362880 + z * (-1.0/39916800 + z * (1.0/6227020800 +
                z * (-1.0/1307674368000))))))));
    double cs = 1.0 + z * (-1.0/2 + z * (1.0/24 + z * (-1.0/720 +
                z * (1.0/40320 + z * (-1.0/3628800 + z * (1.0/479001600 +
                z * (-1.0/87178291200 + z * (1.0/20922789888000))))))));
    int quadrant = int(turn) & 3;
    size_t i = size_t(t)*32+f;
    c[i] = float(quadrant == 0 ? cs : quadrant == 1 ? -sn : quadrant == 2 ? -cs : sn);
    s[i] = float(quadrant == 0 ? sn : quadrant == 1 ? cs : quadrant == 2 ? -sn : -cs);
}

HY4_ORDERED float load(bits v) { return fp(v); }
HY4_ORDERED float load(float v) { return v; }

template<int N, class T>
HY4_ORDERED float inv_rms(const T* row, float eps) {
    // ATen's four eight-wide partials, each covering at most 16 vectors for N<=512.
    float sum = 0.f;
    for (int i = 0; i < 8; ++i) {
        float group = 0.f;
        for (int j = 0; j < 4; ++j) {
            float lane = 0.f;
            for (int k = i+j*8; k < N; k += 32) {
                float x = load(row[k]);
                lane = add(lane, mul(x,x));
            }
            group = add(group, lane);
        }
        sum = add(sum, group);
    }
    return 1.f / sqrtf(add(sum / N, eps));
}
HY4_ORDERED bits target_norm(bits x, bits gain, float inv) {
    return bf(mul(fp(bf(mul(fp(x), inv))), fp(gain)));
}

// BF16 weight expansion matches the pinned oneDNN projection. GEMV uses
// 16 paired lanes with an 8,4,1,2 horizontal fold. GEMM accumulates pairs in K order.
template<int K>
HY4_ORDERED float bf_dot(const bits* a, const bits* b, bool single_row) {
    if (!single_row) {
        float sum = 0.f;
        for (int j = 0; j < K; j += 2) {
            sum = fmaf(fp(a[j+1]), fp(b[j+1]), sum);
            sum = fmaf(fp(a[j]), fp(b[j]), sum);
        }
        return sum;
    }
    float lanes[16] = {};
    for (int i = 0; i < 16; ++i)
        for (int j = i*2; j < K; j += 32) {
            lanes[i] = fmaf(fp(a[j+1]), fp(b[j+1]), lanes[i]);
            lanes[i] = fmaf(fp(a[j]), fp(b[j]), lanes[i]);
        }
    for (int i = 0; i < 8; ++i) lanes[i] = add(lanes[i],lanes[i+8]);
    for (int i = 0; i < 4; ++i) lanes[i] = add(lanes[i],lanes[i+4]);
    return add(add(lanes[0],lanes[1]),add(lanes[2],lanes[3]));
}

// Non-positive part of the pinned ATen vector exponential (SLEEF 3.8 u10).
// Copyright Naoki Shibata and contributors 2010–2024, Boost Software License 1.0.
// See LICENSE-SLEEF.txt. The split ln(2), binary32 coefficients and FMA order
// matter for the learned four-slot softmax near BF16 pooling boundaries.
HY4_ORDERED float pool_exp(float x) {
    if (x < -104.f) return 0.f;
    float n = nearbyintf(mul(x,0x1.715476p+0f));
    float r = fmaf(n,-0x1.62e4p-1f,x);
    r = fmaf(n,-0x1.7f7d1cp-20f,r);
    float p = fmaf(0x1.a057b4p-13f,r,0x1.6d2d92p-10f);
    p = fmaf(p,r,0x1.11114cp-7f);
    p = fmaf(p,r,0x1.5554f4p-5f);
    p = fmaf(p,r,0x1.555556p-3f);
    p = fmaf(p,r,.5f);
    float result = add(fmaf(mul(r,r),p,r),1.f);
    int exponent = int(n);
    int half = exponent >> 1;
    return mul(mul(result,fp(bits((half+127)<<7))),fp(bits((exponent-half+127)<<7)));
}
HY4_ORDERED float pooled_channel(const bits* token, const float* wv, const float* wg,
                                  const float* ape, int d) {
    float value[4], gate[4], top = -INFINITY;
    for (int slot = 0; slot < 4; ++slot) {
        float v = 0.f, g = 0.f;
        for (int k = 0; k < 128; ++k) {
            float x = fp(token[slot*128+k]);
            v = fmaf(x, wv[d*128+k], v);
            g = fmaf(x, wg[d*128+k], g);
        }
        value[slot] = v; gate[slot] = add(g,ape[slot*128+d]);
        top = fmaxf(top,gate[slot]);
    }
    float den = 0.f;
    for (int j = 0; j < 4; ++j) { gate[j] = pool_exp(gate[j]-top); den = add(den,gate[j]); }
    float out = 0.f;
    for (int j = 0; j < 4; ++j) out = add(out,mul(value[j],gate[j]/den));
    return out;
}
HY4_ORDERED float score(const bits* q, const bits* weights, const bits* key) {
    float sum = 0.f;
    for (int h = 0; h < 16; ++h) {
        float dot = 0.f;
        for (int j = 0; j < 128; ++j) dot = fmaf(fp(q[h*128+j]),fp(key[j]),dot);
        sum = fmaf(fmaxf(dot,0.f),mul(fp(weights[h]),0.02209708691207961f),sum);
    }
    return sum;
}
HY4_ORDERED float logit(const bits* query, const bits* packed, const bits* expanded) {
    float sum = 0.f;
    for (int i = 0; i < 256; i += 2) {
        const bits* k = i < 192 ? expanded+i : packed+512+(i-192);
        sum = fmaf(fp(query[i+1]),fp(k[1]),sum);
        sum = fmaf(fp(query[i]),fp(k[0]),sum);
    }
    return fp(bf(mul(fp(bf(sum)),.0625f)));
}
HY4_ORDERED void probabilities(float* s, int n, float sink) {
    float peak = sink;
    for (int i = 0; i < n; ++i) peak = fmaxf(peak,s[i]);
    float den = 0.f;
    for (int i = 0; i < n; ++i) { s[i] = expf(s[i]-peak); den = add(den,s[i]); }
    float inv = 1.f / add(den,expf(sink-peak));
    for (int i = 0; i < n; ++i) s[i] = fp(bf(mul(s[i],inv)));
}
HY4_ORDERED bits value(const float* prob, const bits* expanded, int count, int heads,
                        int v, const bits* gate) {
    float sum = 0.f;
    size_t stride = size_t(heads)*448;
    int i = 0;
    for (; i+1 < count; i += 2) {
        sum = fmaf(prob[i+1],fp(expanded[(i+1)*stride+192+v]),sum);
        sum = fmaf(prob[i],fp(expanded[i*stride+192+v]),sum);
    }
    if (i < count) sum = fmaf(prob[i],fp(expanded[i*stride+192+v]),sum);
    bits result = bf(sum);
    return gate ? bf(mul(fp(result),fp(bf(1.f / add(1.f,expf(-fp(gate[v]))))))) : result;
}
} // namespace fidelity
