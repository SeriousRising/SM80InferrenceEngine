// One projection per (union slot, head) within a bounded batch of queries.
#include "reuse_math.cuh"
#include <climits>
using namespace reuse_kv;

namespace {
__device__ __forceinline__ const bits* packed_at(const bits* old, const int* pages,
        const bits* staged, int slot, int past, int stride) {
    if (slot >= past) return staged + size_t(slot-past)*packed;
    size_t row = pages ? size_t(pages[slot/64])*stride + slot%64 : size_t(slot%512);
    return old + row*packed;
}
}

// map[0] is the true number of union slots. Then come capacity logical
// positions and count rows of per-query compact-to-union indices.
extern "C" __global__ void hy4_reuse_positions(const int* selected, int* map, int past,
        int first_query, int count, int capacity, int row_stride) {
    int tid = threadIdx.x, first = past + first_query, last = first + count - 1;
    int* positions = map + 1;
    int* compact = positions + capacity;
    if (!selected) {
        int left = max(0, first-511), used = last-left+1;
        if (tid == 0) map[0] = used;
        for (int i = tid; i < used; i += blockDim.x) positions[i] = left+i;
        for (int i = tid; i < count*row_stride; i += blockDim.x) {
            int row = i / row_stride, key = i % row_stride;
            if (key < visible(false,first+row))
                compact[i] = max(0,first+row-511) + key-left;
        }
        return;
    }
    if (tid >= 32) return;
    int cursor = 0, consumed = 0, used = 0;
    int own = first+tid, group = INT_MAX;
    if (tid < count) {
        group = selected[size_t(first_query+tid)*selected_groups];
        if (group < 0) group = INT_MAX;
    }
    while (true) {
        int g = __reduce_min_sync(0xffffffffu, group);
        if (g == INT_MAX) break;
        int n = group == g ? min(4, own-4*g+1) : 0;
        int width = __reduce_max_sync(0xffffffffu, n);
        if (tid < width) positions[used+tid] = 4*g+tid;
        if (group == g) {
            for (int j = 0; j < n; ++j)
                compact[tid*row_stride + consumed++] = used + j;
            ++cursor;
            group = cursor == selected_groups ? -1 : selected[size_t(first_query+tid)*selected_groups + cursor];
            if (group < 0) group = INT_MAX;
        }
        used += width;
    }
    if (tid == 0) map[0] = used;
}

extern "C" __global__ void hy4_reuse_project(const bits* old, const int* pages,
        const bits* staged, const bits* weights, const int* map, bits* expanded,
        int past, int context, int page_stride, int capacity, int head_start) {
    int base = blockIdx.x*tile_keys, used = map[0];
    if (base >= used) return;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int local_head = blockIdx.y, head = head_start+local_head, channel = blockIdx.z*tile_channels;
    const bits* w = weights+(size_t(head)*channels+channel)*latent;
    bits* y = expanded+(size_t(local_head)*capacity+base)*channels+channel;
    if (context == 1) {
        const bits* x = staged;
        int sub = tid%16;
        for (int d = tid/16; d < tile_channels; d += 8) {
            float dot = 0.f;
            for (int k = sub*2; k < latent; k += 32) {
                dot = fmaf(fp(x[k+1]),fp(w[d*latent+k+1]),dot);
                dot = fmaf(fp(x[k]),fp(w[d*latent+k]),dot);
            }
            for (int shift : {8,4,1,2})
                dot = add(dot,__shfl_xor_sync(0xffffffffu,dot,shift,16));
            if (sub == 0) y[d] = bf(dot);
        }
        return;
    }
    __shared__ bits x[tile_keys][latent];
    __shared__ float weight_block[tile_channels][33];
    // Each warp reads one contiguous latent row. The same input words serve 64 channels.
    for (int r = warp; r < tile_keys; r += 4) {
        const bits* src = base+r < used ? packed_at(old,pages,staged,map[1+base+r],past,page_stride) : nullptr;
        for (int k = lane; k < latent; k += 32) x[r][k] = src ? src[k] : bits(0);
    }
    float total[4][2] = {};
    for (int k0 = 0; k0 < latent; k0 += 32) {
        for (int i = tid; i < tile_channels*32; i += 128)
            weight_block[i/32][i%32] = fp(w[(i/32)*latent+k0+i%32]);
        __syncthreads();
#pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            int k = j ^ 1;
            float lo = weight_block[lane][k], hi = weight_block[32+lane][k];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float a = fp(x[warp+4*r][k0+k]);
                total[r][0] = add(total[r][0],mul(a,lo));
                total[r][1] = add(total[r][1],mul(a,hi));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int pos = warp+4*r;
        if (base+pos < used) {
            y[pos*channels+lane] = bf(total[r][0]);
            y[pos*channels+32+lane] = bf(total[r][1]);
        }
    }
}

#ifdef HY4_REUSE_TRACE
#define REUSE_TRACE , bits* scaled, bits* probability, bits* ungated, bits* sigmoid
#else
#define REUSE_TRACE
#endif

extern "C" __global__ void hy4_reuse_consume(const bits* query, const bits* old, const int* pages,
        const bits* staged, const int* map, const bits* expanded, const float* sinks,
        const bits* gate, bits* output, int past, int context, int page_stride, int capacity,
        int row_stride, int first_query, int head_start, int heads REUSE_TRACE) {
    int r = blockIdx.x, h = head_start+blockIdx.y, tid = threadIdx.x;
    int row = first_query+r, n = visible(pages != nullptr,past+row);
    size_t at = (size_t(row)*heads+h)*width;
    const int* indices = map+1+capacity+r*row_stride;
    const bits* e = expanded+size_t(blockIdx.y)*capacity*channels;
    __shared__ bits q[width], ordered_prob[2048];
    __shared__ int pos[2048], ordered_slot[2048];
    __shared__ float score[2048], high[4], peak, lane_mass[16], inv;
    for (int d = tid; d < width; d += 128) q[d] = query[at+d];
    __syncthreads();
    float maximum = sinks[h];
    for (int t = tid; t < n; t += 128) {
        int u = indices[t], absolute = map[1+u];
        pos[t] = absolute;
        const bits* key = packed_at(old,pages,staged,absolute,past,page_stride);
        float s = logit(q,key,e+size_t(u)*channels);
        maximum = fmaxf(maximum,s);
        score[t] = s;
#ifdef HY4_REUSE_TRACE
        scaled[(size_t(row)*heads+h)*context+absolute] = bf(s);
#endif
    }
    for (int d = 16; d; d /= 2) maximum = fmaxf(maximum,__shfl_xor_sync(0xffffffffu,maximum,d));
    if (tid%32 == 0) high[tid/32] = maximum;
    __syncthreads();
    if (tid == 0) peak = fmaxf(fmaxf(high[0],high[1]),fmaxf(high[2],high[3]));
    __syncthreads();
    for (int t = tid; t < n; t += 128) score[t] = shifted_exp(score[t],peak);
    __syncthreads();
    if (tid < 16) {
        float sum = 0.f;
        for (int t = 0; t < n; ++t)
            if ((pos[t]&15) == tid) sum = add(sum,score[t]);
        if ((context&15) == tid) sum = add(sum,shifted_exp(sinks[h],peak));
        lane_mass[tid] = sum;
    }
    __syncthreads();
    if (tid == 0) inv = probability_inverse(lane_mass,context);
    __syncthreads();
    int kblock = pv_block(context);
    for (int i = tid; i < n; i += 128) {
        int src = pv_source(pos,i,n);
        bits p = bf(mul(score[src],inv));
        ordered_prob[i] = p;
        int flag = i && pos[i]/kblock != pos[i-1]/kblock ? boundary : 0;
        ordered_slot[i] = indices[src] | flag;
#ifdef HY4_REUSE_TRACE
        probability[(size_t(row)*heads+h)*context+pos[src]] = p;
#endif
    }
    __syncthreads();
    for (int d = tid; d < width; d += 128) {
        float total = 0.f, partial = 0.f;
        for (int t = 0; t < n; ++t) {
            int slot = ordered_slot[t];
            if (slot & boundary) { total = add(total,partial); partial = 0.f; }
            partial = add(partial,mul(fp(ordered_prob[t]),fp(e[size_t(slot & ~boundary)*channels+192+d])));
        }
        bits value = bf(add(total,partial)), sig = gate_word(gate[at+d]);
        output[at+d] = bf(mul(fp(value),fp(sig)));
#ifdef HY4_REUSE_TRACE
        ungated[at+d] = value;
        sigmoid[at+d] = sig;
#endif
    }
}
