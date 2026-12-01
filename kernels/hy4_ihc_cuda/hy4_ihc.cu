// SPDX-License-Identifier: Apache-2.0
#include "hy4_math.cuh"

using namespace hy4;

namespace {
__device__ int floor_pow2(unsigned n) { return 1u << (31 - __clz(n)); }

// The HF iHC and sandwich norm materialize float squares before aten::mean.
// Mirror the four independent vector accumulators and the X-then-Y reduction of
// PyTorch's CUDA Reduce.cuh. Logical lanes share 128 physical threads so this
// also works with the existing resident launch configuration.
__device__ float inverse_rms(const bf16* x, int width) {
    if (width < 128 || width % 4) {
        float ss = 0.0f;
        for (int i = threadIdx.x; i < width; i += Threads) {
            float v = __bfloat162float(x[i]);
            ss += v * v;
        }
        return rsqrtf(__fadd_rn(block_reduce(ss) / width, NormEps));
    }
    constexpr int MaxLanes = 512;
    int vectors = width / 4;
    int bx0 = min(floor_pow2(vectors), 32);
    int by = min(floor_pow2(gridDim.x), MaxLanes / bx0);
    int bx = min(floor_pow2(vectors), MaxLanes / by);
    if ((width + bx - 1) / bx < min(by * 16, 256)) by = 1;
    int lanes = bx * by;
    __shared__ float partial[MaxLanes];
    for (int lane = threadIdx.x; lane < lanes; lane += Threads) {
        float sums[4] = {};
        for (int i = lane * 4; i < width; i += lanes * 4) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = __bfloat162float(x[i+j]);
                sums[j] += v * v; // BF16 square is exact in FP32.
            }
        }
        partial[lane] = ((sums[0] + sums[1]) + sums[2]) + sums[3];
    }
    __syncthreads();
    for (int stride = bx / 2; stride; stride /= 2) {
        for (int i = threadIdx.x; i < by * stride; i += Threads) {
            int left = (i / stride) * bx + (i % stride);
            partial[left] += partial[left + stride];
        }
        __syncthreads();
    }
    for (int stride = by / 2; stride; stride /= 2) {
        if (threadIdx.x < stride) {
            int left = threadIdx.x * bx;
            partial[left] += partial[left + stride * bx];
        }
        __syncthreads();
    }
    float factor = float(gridDim.x) / float(size_t(gridDim.x) * width);
    return rsqrtf(__fadd_rn(__fmul_rn(partial[0], factor), NormEps));
}
} // namespace

// One CTA per token. Each FP32 hc_fn row covers all four flattened BF16 streams.
template<int Gates>
__device__ void mix(const bf16* streams, const float* fn, const float* base, const float* scale,
                    float* post, bf16* collapsed) {
    constexpr int Width = Streams * Hidden;
    size_t token = blockIdx.x;
    const bf16* x = streams + token * Width;
    float dot[Gates] = {};
    for (int i = threadIdx.x; i < Width; i += Threads) {
        float v = __bfloat162float(x[i]);
        #pragma unroll
        for (int g = 0; g < Gates; ++g) dot[g] = fmaf(v, fn[g * Width + i], dot[g]);
    }
    float inv = inverse_rms(x, Width);
    float pre[Streams];
    #pragma unroll
    for (int g = 0; g < Gates; ++g) {
        float normalized = block_reduce(dot[g]) * inv;
        float logit = __fadd_rn(__fmul_rn(normalized, scale[g / Streams]), base[g]);
        if (g < Streams) {
            pre[g] = sigmoid(logit) + HcEps;
        } else if (threadIdx.x == 0) {
            post[token * Streams + g - Streams] = 2.0f * sigmoid(logit) + HcEps;
        }
    }
    for (int i = threadIdx.x; i < Hidden; i += Threads) {
        float sum = 0.0f;
        #pragma unroll
        for (int h = 0; h < Streams; ++h) sum += __fmul_rn(pre[h], __bfloat162float(x[h * Hidden + i]));
        collapsed[token * Hidden + i] = __float2bfloat16_rn(sum);
    }
}

extern "C" __global__ void hy4_ihc_pre(const bf16* streams, const float* fn, const float* base,
                                       const float* scale, float* post, bf16* collapsed) {
    mix<2 * Streams>(streams, fn, base, scale, post, collapsed);
}

extern "C" __global__ void hy4_ihc_head(const bf16* streams, const float* fn, const float* base,
                                        const float* scale, bf16* collapsed) {
    mix<Streams>(streams, fn, base, scale, nullptr, collapsed);
}

// Decoder square/mean uses FP32, then casts normalized x to BF16 *before* multiplying weight.
extern "C" __global__ void hy4_ihc_rmsnorm(const bf16* x, const bf16* weight, bf16* out, int width) {
    size_t row = size_t(blockIdx.x) * width;
    float inv = inverse_rms(x + row, width);
    for (int i = threadIdx.x; i < width; i += Threads) {
        float normalized = bf(__bfloat162float(x[row + i]) * inv);
        out[row + i] = __float2bfloat16_rn(normalized * __bfloat162float(weight[i]));
    }
}

extern "C" __global__ void hy4_ihc_post(const float* post, const bf16* block_out,
                                        const bf16* residual, bf16* out) {
    size_t token = blockIdx.x, lane = token * Streams + blockIdx.y;
    for (int i = threadIdx.x; i < Hidden; i += Threads) {
        float scaled = __fmul_rn(post[lane], __bfloat162float(block_out[token * Hidden + i]));
        out[lane * Hidden + i] = __float2bfloat16_rn(scaled + __bfloat162float(residual[lane * Hidden + i]));
    }
}
