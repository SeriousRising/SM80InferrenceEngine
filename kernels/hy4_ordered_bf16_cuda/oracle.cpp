#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

static float widen(uint16_t x) {
    return std::bit_cast<float>(uint32_t(x) << 16);
}

static uint16_t narrow(float x) {
    const auto bits = std::bit_cast<uint32_t>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fff;
    return (bits + 0x7fffu + ((bits >> 16) & 1)) >> 16;
}

static float accumulate(float sum, const uint16_t *x, const uint16_t *w, unsigned i) {
    return std::fma(widen(x[i]), widen(w[i]), sum);
}

static float dot(const uint16_t *x, const uint16_t *w, unsigned k, bool single) {
    if (single) {
        float lane[16] = {};
        for (unsigned l = 0; l < 16; ++l) {
            for (unsigned i = l * 2; i < k; i += 32) {
                lane[l] = accumulate(accumulate(lane[l], x, w, i + 1), x, w, i);
            }
        }
        for (unsigned distance : {8u, 4u, 1u, 2u}) {
            float next[16];
            for (unsigned l = 0; l < 16; ++l) next[l] = lane[l] + lane[l ^ distance];
            for (unsigned l = 0; l < 16; ++l) lane[l] = next[l];
        }
        return lane[0];
    }
    const unsigned panel = k > 1024 ? 1024 : 512;
    float total = 0;
    for (unsigned start = 0; start < k; start += panel) {
        float sum = 0;
        for (unsigned i = start; i < std::min(start + panel, k); i += 2) {
            sum = accumulate(accumulate(sum, x, w, i + 1), x, w, i);
        }
        total += sum;
    }
    return total;
}

extern "C" void ordered_oracle(const uint16_t *x, const uint16_t *w,
                               uint16_t *y, uint32_t *wide, unsigned m,
                               unsigned n, unsigned k, unsigned logical_m) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < size_t(m) * n; ++i) {
        float value = dot(x + i / n * k, w + i % n * k, k, logical_m == 1);
        y[i] = narrow(value);
        wide[i] = std::bit_cast<uint32_t>(value);
    }
}

extern "C" void head_oracle(const float *x, const uint16_t *w, uint32_t *out,
                            unsigned m, unsigned n, unsigned k, unsigned logical_m) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < size_t(m) * n; ++i) {
        const auto *a = x + i / n * k;
        const auto *b = w + i % n * k;
        float value = 0.0f;
        if (logical_m >= 4) {
            for (unsigned start = 0; start < k; start += 192) {
                float sum = 0.0f;
                for (unsigned p = start; p < std::min(k, start + 192); ++p) {
                    sum = std::fma(a[p], widen(b[p]), sum);
                }
                value += sum;
            }
        } else {
            float lane[4] = {};
            unsigned p = 0;
            if (logical_m == 1) {
                for (; p < 4; ++p) lane[0] += a[p] * widen(b[p]);
            }
            for (; p < k; p += 4) {
                for (unsigned l = 0; l < 4; ++l) lane[l] += a[p + l] * widen(b[p + l]);
            }
            value = (lane[0] + lane[2]) + (lane[1] + lane[3]);
        }
        out[i] = std::bit_cast<uint32_t>(value);
    }
}
