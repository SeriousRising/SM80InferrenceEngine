#include "reuse_consume_packed.cuh"
using namespace packed_consumer;

#ifdef HY4_REUSE_TRACE
#define REUSE_TRACE , bits* scaled, bits* probability, bits* ungated, bits* sigmoid
#else
#define REUSE_TRACE
#endif

extern "C" __global__ __launch_bounds__(128, 5) void hy4_reuse_consume_packed(const bits* query, const bits* old,
        const int* pages, const bits* staged, const int* map, const bits* expanded,
        const float* sinks, const bits* gate, bits* output, int past, int context, int page_stride,
        int capacity, int row_stride, int first_query, int head_start, int heads REUSE_TRACE) {
    int r = blockIdx.x, h = head_start+blockIdx.y, tid = threadIdx.x;
    int row = first_query+r, n = visible(pages != nullptr, past+row);
    size_t at = (size_t(row)*heads+h)*width;
    const int* indices = map+1+capacity+r*row_stride;
    const bits* e = expanded+size_t(blockIdx.y)*capacity*channels;
    __shared__ float q[width], score[2048], high_warp[4], peak, lane_mass[16], inv;
    __shared__ bits ordered_prob[2048];
    __shared__ int pos[2048], value_offset[2048];

    q[tid] = fp(query[at+tid]);
    q[tid+128] = fp(query[at+tid+128]);
    __syncthreads();
    float maximum = sinks[h];
    for (int t = tid; t < n; t += 128) {
        int u = indices[t], absolute = map[1+u];
        pos[t] = absolute;
        const bits* key;
        if (absolute >= past) {
            key = staged + size_t(absolute-past)*packed;
        } else {
            size_t old_row = pages ? size_t(pages[absolute/64])*page_stride + absolute%64
                                   : size_t(absolute%512);
            key = old + old_row*packed;
        }
        float s = packed_logit(q, key, e+size_t(u)*channels);
        maximum = fmaxf(maximum, s);
        score[t] = s;
#ifdef HY4_REUSE_TRACE
        scaled[(size_t(row)*heads+h)*context+absolute] = bf(s);
#endif
    }
    for (int d = 16; d; d /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, d));
    if (tid%32 == 0) high_warp[tid/32] = maximum;
    __syncthreads();
    if (tid == 0) peak = fmaxf(fmaxf(high_warp[0], high_warp[1]), fmaxf(high_warp[2], high_warp[3]));
    __syncthreads();
    for (int t = tid; t < n; t += 128) score[t] = shifted_exp(score[t], peak);
    __syncthreads();
    if (tid < 16)
        lane_mass[tid] = chronological_mass(pos, score, n, tid, pages != nullptr, context, sinks[h], peak);
    __syncthreads();
    if (tid == 0) inv = probability_inverse(lane_mass, context);
    __syncthreads();
    int kblock = pv_block(context);
    for (int i = tid; i < n; i += 128) {
        int src = pv_source(pos, i, n);
        bits p = bf(mul(score[src], inv));
        ordered_prob[i] = p;
        int flag = i && pos[i]/kblock != pos[i-1]/kblock ? boundary : 0;
        value_offset[i] = (indices[src]*channels+192) | flag;
#ifdef HY4_REUSE_TRACE
        probability[(size_t(row)*heads+h)*context+pos[src]] = p;
#endif
    }
    __syncthreads();

    // Every thread holds two adjacent channels and feeds both recurrences from one packed load.
    int d = tid*2;
    ValuePair acc;
    for (int t = 0; t < n; ++t) {
        int offset = value_offset[t];
        uint32_t values = pair_word(e+(offset & ~boundary)+d);
        acc.accumulate(values, fp(ordered_prob[t]), offset & boundary);
    }
    for (int i = 0; i < 2; ++i) {
        bits value = acc.word(i), sig = gate_word(gate[at+d+i]);
        output[at+d+i] = bf(mul(fp(value), fp(sig)));
#ifdef HY4_REUSE_TRACE
        ungated[at+d+i] = value;
        sigmoid[at+d+i] = sig;
#endif
    }
}
