// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

#include "../hy4_moe_cuda/fidelity_router.cuh"
#include "../../runtime/src/executor/hy4/aten_scalar_exp.h"

namespace {
constexpr int Hidden = 3072;
constexpr int Width = Hidden * 4;

float widen(uint16_t word) { return std::bit_cast<float>(uint32_t(word) << 16); }
uint16_t narrow(float value) {
    const uint32_t word = std::bit_cast<uint32_t>(value);
    if ((word & 0x7fffffff) > 0x7f800000) return 0x7fff;
    return uint16_t((word + 0x7fff + ((word >> 16) & 1)) >> 16);
}

float inverse(const uint16_t* x, int width, bool staged) {
    std::array<float, 32> partial;
    for (int lane = 0; lane < 32; ++lane) {
        float first = 0.f, second = 0.f, third = 0.f;
        if (staged) {
            for (int group = 0; group < width / 512; ++group) {
                float local = 0.f;
                for (int k = 0; k < 16; ++k) {
                    const float v = widen(x[group * 512 + k * 32 + lane]);
                    local += v * v;
                }
                second += local;
                if ((group & 15) == 15) {
                    third += second;
                    second = 0.f;
                }
            }
        } else {
            for (int k = 0; k < width / 32; ++k) {
                const float v = widen(x[k * 32 + lane]);
                first += v * v;
                if ((k & 15) == 15) {
                    second += first;
                    first = 0.f;
                    if ((k & 255) == 255) {
                        third += second;
                        second = 0.f;
                    }
                }
            }
        }
        partial[lane] = (first + second) + third;
    }

    float sum = 0.f;
    for (int col = 0; col < 8; ++col) {
        float subtotal = partial[col];
        for (int group = 1; group < 4; ++group) subtotal += partial[col + group * 8];
        sum += subtotal;
    }
    return 1.f / std::sqrt(sum / float(width) + 1e-5f);
}

float dot(const uint16_t* row, const float* weights, bool single, bool staged) {
    std::array<float, 4> acc{};
    std::vector<float> products;
    if (staged) {
        products.resize(Width);
        for (int k = 0; k < Width; ++k) products[k] = widen(row[k]) * weights[k];
    }
    auto term = [&](int k) { return staged ? products[k] : widen(row[k]) * weights[k]; };
    if (single)
        for (int k = 0; k < 4; ++k) acc[0] += term(k);
    for (int lane = 0; lane < 4; ++lane) {
        const int start = lane + (single ? 4 : 0);
        if (staged) {
            for (int k = start; k < Width - 60; k += 64)
                for (int j = 0; j < 64; j += 4) acc[lane] += term(k + j);
            if (single)
                for (int k = Width - 60; k < Width; k += 4) acc[lane] += term(k + lane);
        } else {
            for (int k = start; k < Width; k += 4) acc[lane] += term(k);
        }
    }
    return (acc[0] + acc[2]) + (acc[1] + acc[3]);
}
}  // namespace

extern "C" void ihc_mix(const uint16_t* x, const float* w, const float* base, const float* scale,
                        float* post, uint16_t* collapsed, int rows, int gates, int staged) {
    for (int row = 0; row < rows; ++row) {
        const uint16_t* s = x + row * Width;
        const float inv = inverse(s, Width, staged);
        std::array<float, 4> pre;
        for (int j = 0; j < gates; ++j) {
            const float linear = dot(s, w + j * Width, rows == 1, staged);
            const float logit = (linear * inv) * scale[j / 4] + base[j];
            const float p = row < rows - rows % 8 ? hy4_fidelity_router::sigmoid(logit)
                                                  : hy4_scalar_sigmoid_v1(logit);
            if (j < 4) pre[j] = p + 1e-6f;
            else post[row * 4 + j - 4] = 2.f * p + 1e-6f;
        }
        for (int i = 0; i < Hidden; ++i) {
            float out = 0.f;
            for (int h = 0; h < 4; ++h) out += pre[h] * widen(s[h * Hidden + i]);
            collapsed[row * Hidden + i] = narrow(out);
        }
    }
}

extern "C" void ihc_norm(const uint16_t* x, const uint16_t* w, uint16_t* out,
                         int rows, int width, int staged) {
    for (int row = 0; row < rows; ++row) {
        const uint16_t* s = x + row * width;
        const float inv = inverse(s, width, staged);
        for (int i = 0; i < width; ++i)
            out[row * width + i] = narrow(widen(narrow(widen(s[i]) * inv)) * widen(w[i]));
    }
}
