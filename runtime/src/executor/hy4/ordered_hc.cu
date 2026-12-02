// Reference reductions over device-resident tensors. Regenerate ordered_hc.ptx with
// nvcc -ptx -arch=compute_80 -O3 --fmad=false ordered_hc.cu -o ordered_hc.ptx
#include <cuda_bf16.h>
#include <math.h>
#include "../../../../kernels/hy4_moe_cuda/fidelity_router.cuh"
#include "aten_scalar_exp.h"

using bf16 = __nv_bfloat16;
constexpr unsigned Warp = 0xffffffffu;
constexpr int Hidden = 3072;
constexpr int Streams = 4;

// Each lane accumulates one column of the [4,8] FP32 reduction used by ATen.
// Widths used by the checkpoint are multiples of 32 and at most 12288.
__device__ __forceinline__ float inverse_rms(const bf16* row, int width) {
    const int lane = threadIdx.x;
    float first = 0, second = 0, third = 0;
    for (int block = 0; block < width / 32; ++block) {
        const float value = __bfloat162float(row[32 * block + lane]);
        first = __fadd_rn(first, __fmul_rn(value, value));
        if ((block & 15) == 15) {
            second = __fadd_rn(second, first);
            first = 0;
            if ((block & 255) == 255) {
                third = __fadd_rn(third, second);
                second = 0;
            }
        }
    }
    const float partial = __fadd_rn(__fadd_rn(first, second), third);
    const int column = lane & 7;
    float subtotal = __shfl_sync(Warp, partial, column);
    #pragma unroll
    for (int group = 1; group < 4; ++group)
        subtotal = __fadd_rn(subtotal, __shfl_sync(Warp, partial, column + 8 * group));
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        sum = __fadd_rn(sum, __shfl_sync(Warp, subtotal, i));
    return __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, float(width)), 1e-5f)));
}

// Grid [M,1,1], block [32,1,1]. One warp owns a full four-stream row.
// Gates=8 for independent pre/post mixes or 4 for the final HyperHead.
extern "C" __global__ void hy4_ordered_hc(
        const bf16* streams, const float* weights, const float* base, const float* scale,
        float* post, bf16* collapsed, int gates) {
    constexpr int Width = Streams * Hidden;
    const int tid = threadIdx.x;
    const int gate = tid / 4;
    const int lane = tid & 3;
    const size_t row = blockIdx.x;
    const bf16* x = streams + row * Width;
    const float inv = inverse_rms(x, Width);
    const bool single = gridDim.x == 1;
    float acc = 0;
    if (gate < gates) {
        const float* w = weights + gate * Width;
        if (single && lane == 0) {
            for (int k = 0; k < 4; ++k)
                acc = __fadd_rn(acc, __fmul_rn(__bfloat162float(x[k]), w[k]));
        }
        for (int k = (single ? 4 : 0) + lane; k < Width; k += 4)
            acc = __fadd_rn(acc, __fmul_rn(__bfloat162float(x[k]), w[k]));
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(Warp, acc, 2, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(Warp, acc, 1, 4));
    float gain = 0;
    if (gate < gates) {
        const float logit = __fadd_rn(__fmul_rn(__fmul_rn(acc, inv), scale[gate / 4]), base[gate]);
        // ATen processes each contiguous [rows,4] gate tensor in 32-value blocks.
        constexpr unsigned VectorRows = 32 / Streams;
        const bool vector_gate = row < gridDim.x - gridDim.x % VectorRows;
        const float p = vector_gate ? hy4_fidelity_router::sigmoid(logit)
                                    : hy4_scalar_sigmoid_v1(logit);
        if (gate < Streams) gain = __fadd_rn(p, 1e-6f);
        else if (lane == 0) post[row * Streams + gate - Streams] = __fadd_rn(__fmul_rn(2.f, p), 1e-6f);
    }
    float pre[Streams];
    #pragma unroll
    for (int h = 0; h < Streams; ++h)
        pre[h] = __shfl_sync(Warp, gain, 4*h);
    for (int i = tid; i < Hidden; i += 32) {
        float value = 0;
        #pragma unroll
        for (int h = 0; h < Streams; ++h)
            value = __fadd_rn(value, __fmul_rn(pre[h], __bfloat162float(x[h*Hidden+i])));
        collapsed[row * Hidden + i] = __float2bfloat16_rn(value);
    }
}

extern "C" __global__ void hy4_ordered_norm(const bf16* x, const bf16* weight, bf16* out, int width) {
    const size_t offset = size_t(blockIdx.x) * width;
    const float inv = inverse_rms(x + offset, width);
    for (int i = threadIdx.x; i < width; i += 32) {
        const bf16 normalized = __float2bfloat16_rn(__fmul_rn(__bfloat162float(x[offset+i]), inv));
        out[offset+i] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(normalized), __bfloat162float(weight[i])));
    }
}

extern "C" __global__ void hy4_widen_bf16(const bf16* x, float* out, unsigned long long count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __bfloat162float(x[i]);
}
