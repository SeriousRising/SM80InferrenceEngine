// SPDX-License-Identifier: Apache-2.0
// CPU execution of the ordered arithmetic for offline checks against frozen HF
// tensors. All four entry points use the CUDA argument layouts, plus row count.
#include "ordered_math.cuh"
#include <cstddef>
using namespace hy4_engram_ordered;

template<int D>
static float row_inverse(const Word* x) {
    float lanes[32];
    for (int i = 0; i < 32; ++i) lanes[i] = square_lane<D>(x, i);
    float sum = 0.0f;
    for (int i = 0; i < 8; ++i) sum += ((lanes[i] + lanes[8+i]) + lanes[16+i]) + lanes[24+i];
    return inverse_rms<D>(sum);
}

extern "C" void hy4_engram_lookup(const uint8_t* codes, const float* scales, const Word* gain, Word* out, int rows) {
    for (int r = 0; r < rows*Heads; ++r) {
        Word* group = out + r*HeadDim;
        for (int i = 0; i < HeadDim; ++i) group[i] = dequant(codes[r*HeadDim+i], scales[r]);
        float inv = row_inverse<HeadDim>(group);
        for (int i = 0; i < HeadDim; ++i) group[i] = affine(group[i], inv, gain[(r%Heads)*HeadDim+i]);
    }
}

extern "C" void hy4_engram_project(const Word* x, const Word* weight, const Word* bias,
        Word* out, int stride, int rows) {
    for (int r = 0; r < rows; ++r) {
        for (int f = 0; f < Hidden; ++f) {
            const Word* w = weight + f*Width;
            float sum;
            if (rows == 1) {
                float lanes[16];
                for (int i = 0; i < 16; ++i) lanes[i] = decode_projection_lane(x, w, i);
                for (int i = 0; i < 8; ++i) lanes[i] += lanes[i+8];
                for (int i = 0; i < 4; ++i) lanes[i] += lanes[i+4];
                sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
            } else {
                sum = prefill_projection(x + r*Width, w);
            }
            out[r*stride+f] = narrow(sum + widen(bias[f]));
        }
    }
}

extern "C" void hy4_engram_gates(const Word* keys, const Word* streams,
        const Word* kn, const Word* qn, Word* gates, int rows) {
    for (int r = 0; r < rows*Streams; ++r) {
        const Word* k = keys + r*Hidden;
        const Word* q = streams + r*Hidden;
        int offset = (r % Streams)*Hidden;
        float ki = row_inverse<Hidden>(k), qi = row_inverse<Hidden>(q);
        float sum = 0.0f;
        for (int i = 0; i < Hidden; ++i) {
            Word key = affine(k[i], ki, kn[offset+i]), query = affine(q[i], qi, qn[offset+i]);
            sum += bf(widen(key) * widen(query));
        }
        gates[r] = gate_from_sum(sum);
    }
}

extern "C" void hy4_engram_apply(const Word* value, const Word* gamma, const Word* scales,
        const Word* gates, const uint8_t* mask, const Word* streams, Word* out, int rows) {
    for (int t = 0; t < rows; ++t) {
        float inv = row_inverse<Hidden>(value + t*Hidden);
        for (int i = 0; i < Hidden; ++i) {
            Word s = signal(value[t*Hidden+i], inv, gamma[i]);
            for (int h = 0; h < Streams; ++h) {
                size_t j = (size_t(t)*Streams+h)*Hidden+i;
                out[j] = mask[t] ? inject(streams[j], s, gates[t*Streams+h], scales[h*Hidden+i]) : streams[j];
            }
        }
    }
}
