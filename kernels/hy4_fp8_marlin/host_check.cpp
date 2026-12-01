// CPU probe for the E4M3FN decoder and F32-scale/BF16 rounding contract.
#include "e4m3.h"

extern "C" void hy4_host_dequant(const uint8_t* q, const float* scales,
                                uint16_t* out, int n, int k) {
    const int groups = (k + 127) / 128;
    for (int r = 0; r < n; r += 128) {
        for (int c = 0; c < k; c += 128) {
            uint16_t table[256];
            for (int i = 0; i < 256; ++i)
                table[i] = hy4::scaled_bf16<true>(i, scales[(r / 128) * groups + c / 128]);
            for (int i = r; i < n && i < r + 128; ++i) {
                const size_t offset = size_t(i) * k;
                for (int j = c; j < k && j < c + 128; ++j)
                    out[offset + j] = table[q[offset + j]];
            }
        }
    }
}

extern "C" void hy4_host_ordered(const float* x, const uint16_t* w, uint16_t* out,
                                int m, int n, int k) {
    for (int t = 0; t < m; ++t) {
        const float* a = x + size_t(t) * k;
        for (int row = 0; row < n; ++row) {
            const uint16_t* wr = w + size_t(row) * k;
            auto weight = [&](int i) {
                const uint32_t bits = uint32_t(wr[i]) << 16;
                float f;
                memcpy(&f, &bits, sizeof(f));
                return f;
            };
            float lanes[16] = {};
            for (int i = 0; i < k; i += 2) {
                float& sum = lanes[(i / 2) % 16];
                if (k - i > 1) sum = hy4::reference_fma(a[i + 1], weight(i + 1), sum);
                sum = hy4::reference_fma(a[i], weight(i), sum);
            }
            for (int j = 0; j < 8; ++j) lanes[j] += lanes[j + 8];
            for (int j = 0; j < 4; ++j) lanes[j] += lanes[j + 4];
            const float sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
            out[size_t(t) * n + row] = hy4::round_bf16(k == 1 ? a[0] * weight(0) : sum);
        }
    }
}
