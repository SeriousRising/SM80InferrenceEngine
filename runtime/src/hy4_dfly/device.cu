// Build with nvcc -O3 -std=c++17 -arch=sm_80 --cubin device.cu -o dfly.cubin.
// The shared entries below have the same projection, normalization and rotary
// conventions as the native target. Draft KV and the vocabulary head stay on rank 1.
#include "../../../kernels/hy4_mla_cuda/mla.cu"
#include "../../../kernels/hy4_ihc_cuda/hy4_ihc.cu"
#include "../../../kernels/hy4_fp8_marlin/hy4_fp8.cu"
#include <cub/block/block_radix_sort.cuh>
#include "sampler_exp.cuh"

using namespace hy4;

extern "C" __global__ void dfly_expand_fp8(const uint8_t* codes, const float* scales,
                                           bf16* weights, int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*k) return;
    int scale = (i/k/128)*((k+127)/128) + (i%k)/128;
    weights[i] = rounded(__uint_as_float(fp32_bits(codes[i])) * scales[scale]);
}

// Ordered SM80 control for the pinned BF16 projection contract. The M=1
// dot has sixteen paired lanes. The multirow path accumulates pairs by K block.
extern "C" __global__ void dfly_ordered_matmul(
    const bf16* x, const bf16* w, bf16* out, int m, int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = m == 1 ? i / 16 : i;
    if (row >= n) return;
    x += size_t(blockIdx.y) * k;
    w += size_t(row) * k;
    float sum = 0.f;
    if (m == 1) {
        int lane = threadIdx.x % 16;
        for (int j = lane*2; j < k; j += 32) {
            sum = __fadd_rn(sum, fp(x[j+1]) * fp(w[j+1]));
            sum = __fadd_rn(sum, fp(x[j]) * fp(w[j]));
        }
        unsigned mask = (threadIdx.x & 16) ? 0xffff0000 : 0xffff;
        for (int delta : {8,4,1,2}) sum += __shfl_down_sync(mask, sum, delta, 16);
        if (lane) return;
    } else {
        int step = k <= 1024 ? 512 : 1024;
        for (int start = 0; start < k; start += step) {
            float block = 0.f;
            for (int j = start; j < min(start+step,k); j += 2) {
                block = __fadd_rn(block, fp(x[j+1]) * fp(w[j+1]));
                block = __fadd_rn(block, fp(x[j]) * fp(w[j]));
            }
            sum += block;
        }
    }
    out[size_t(blockIdx.y)*n+row] = rounded(sum);
}

extern "C" __global__ void dfly_eager_norm(const bf16* x, const bf16* gain, bf16* out, int width) {
    size_t row = size_t(blockIdx.x) * width;
    __shared__ float lanes[32], inv;
    unsigned lane = threadIdx.x;
    if (lane < 32) {
        float block = 0.f, whole = 0.f;
        for (int i = lane, j = 1; i < width; i += 32, ++j) {
            float v = fp(x[row+i]);
            block = __fadd_rn(block, __fmul_rn(v,v));
            if (j % 16 == 0) { whole += block; block = 0.f; }
        }
        lanes[lane] = block + whole;
    }
    __syncthreads();
    if (!lane) {
        float ss = 0.f;
        for (int i=0; i<8; ++i) ss += ((lanes[i]+lanes[i+8])+lanes[i+16])+lanes[i+24];
        inv = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(ss,float(width)),1e-5f)));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        out[row+i] = rounded(fp(rounded(fp(x[row+i])*inv)) * fp(gain[i]));
}

extern "C" __global__ void dfly_nvfp4(const uint8_t* codes, const uint8_t* scales,
                                       float global, bf16* output, int count) {
    constexpr float levels[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= count / 2) return;
    unsigned code = codes[pair];
    float scale = __uint_as_float(fp32_bits(scales[pair/8]));
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        unsigned nibble = (code >> (4*i)) & 15;
        float value = levels[nibble & 7];
        float block = __fmul_rn((nibble & 8) ? -value : value, scale);
        output[pair*2+i] = rounded(__fmul_rn(block, global));
    }
}

// The pinned AngelSpec MLA LlamaRMSNorm applies its trained gain in FP32
// before narrowing. Other DFlash RMSNorm sites use the shared eager kernel.
__device__ void dfly_affine_row(const bf16* x, const bf16* gain, bf16* out, int width) {
    __shared__ float inv;
    if (threadIdx.x < 32) {
        float ss = 0.f;
        for (int i = threadIdx.x; i < width; i += 32) {
            float v = fp(x[i]);
            ss = __fadd_rn(ss, __fmul_rn(v, v));
        }
        for (int offset = 16; offset; offset >>= 1)
            ss = __fadd_rn(ss, __shfl_down_sync(0xffffffff, ss, offset));
        if (threadIdx.x == 0)
            inv = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(width)), 1e-5f)));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += threads)
        out[i] = rounded(__fmul_rn(__fmul_rn(fp(x[i]), inv), fp(gain[i])));
}

extern "C" __global__ void dfly_mla_norm(
    const bf16* x, const bf16* gain, bf16* out, int width) {
    size_t row = size_t(blockIdx.x) * width;
    dfly_affine_row(x + row, gain, out + row, width);
}

extern "C" __global__ void dfly_prepare_kv(
    const bf16* raw, const bf16* gain, const float* cosine, const float* sine, bf16* out) {
    int t = blockIdx.x, d = threadIdx.x;
    raw += size_t(t) * packed;
    out += size_t(t) * packed;
    dfly_affine_row(raw, gain, out, rank);
    if (d < rope) {
        size_t f = size_t(t) * (rope / 2) + d / 2;
        out[rank + d] = rotated(raw + rank + (d & ~1), d % 2, cosine[f], sine[f]);
    }
}

// The normalized anchor or predecessor and final target/draft hidden are
// normalized separately by the caller; this kernel only applies the residual.
extern "C" __global__ void dfly_residual(bf16* x, const bf16* delta,
                                          const bf16* gain, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float d = gain ? fp(rounded(fp(delta[i]) * fp(gain[i]))) : fp(delta[i]);
    x[i] = rounded(fp(x[i]) + d);
}

// One BF16 row, including the learned bias, as in the trained confidence head.
extern "C" __global__ void dfly_confidence(const bf16* x, const bf16* weight,
                                           const bf16* bias, float* out, int slot) {
    unsigned lane = threadIdx.x;
    if (lane >= 16) return;
    float sum = 0.f;
    for (int i = 2*lane; i < 3072; i += 32) {
        sum = __fadd_rn(sum, fp(x[i+1]) * fp(weight[i+1]));
        sum = __fadd_rn(sum, fp(x[i]) * fp(weight[i]));
    }
    for (int offset : {8, 4, 1, 2})
        sum += __shfl_down_sync(0xffff, sum, offset, 16);
    if (!lane) out[slot] = fp(rounded(sum + fp(bias[0])));
}

extern "C" __global__ void dfly_widen(const bf16* input, float* output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = fp(input[i]);
}

extern "C" __global__ void dfly_swiglu(bf16* gate, const bf16* up, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float g = fp(gate[i]);
    gate[i] = rounded(fp(rounded(g / (1.f + expf(-g)))) * fp(up[i]));
}

// Compact the committed target's 512 signed group IDs before reading its
// paged KV. Padding and a partial final group never become attention keys.
extern "C" __global__ void dfly_selection(const int* groups, int* tokens, int* size, int past,
                                          int explicit_tokens) {
    if (explicit_tokens >= 0) {
        if (!threadIdx.x) *size = explicit_tokens;
        for (int i = threadIdx.x; i < explicit_tokens; i += blockDim.x) tokens[i] = groups[i];
        return;
    }
    if (threadIdx.x != 0) return;
    int count = 0;
    for (int i = 0; i < 512; ++i) {
        int group = groups[i];
        if (group == -1) continue;
        if (group < 0 || group > (past-1)/4) { *size = -1; return; }
        int first = group*4;
        for (int t = first; t < min(first+4,past); ++t) {
            if (count >= min(past,2048)) { *size = -1; return; }
            tokens[count++] = t;
        }
    }
    *size = count;
}

extern "C" __global__ void dfly_gather(const uint8_t* page0, const unsigned* pages,
    const int* tokens, const int* size, const bf16* block, bf16* latent, bf16* rope_out,
    uint64_t page_stride, int upper) {
    int i = blockIdx.x;
    const bf16* src = nullptr;
    if (i >= upper) src = block + size_t(i-upper)*packed;
    else if (i < *size) {
        int t = tokens[i];
        const uint8_t* page = page0 + uint64_t(pages[t/64]) * page_stride;
        src = reinterpret_cast<const bf16*>(page) + size_t(t%64)*packed;
    }
    for (int d=threadIdx.x; d<rank; d+=blockDim.x) latent[size_t(i)*rank+d] = src ? src[d] : rounded(0);
    if (threadIdx.x<rope) rope_out[size_t(i)*rope+threadIdx.x] = src ? src[rank+threadIdx.x] : rounded(0);
}

// The target kernel caps a selected list at 2048. DFly adds six causal draft
// slots after that list. Its learned sink participates in the normalizer only.
extern "C" __global__ void dfly_attention(const bf16* query, const bf16* kv, const bf16* rotary,
    const bf16* sinks, const bf16* gate, const int* size, bf16* output, int upper, int ordered) {
    int t = blockIdx.x, h=blockIdx.y, lane=threadIdx.x%32;
    int past = *size;
    size_t row = size_t(t)*32+h;
    if (past < 0 || past > upper) {
        for (int v=threadIdx.x; v<value; v+=blockDim.x) output[row*value+v] = rounded(CUDART_NAN_F);
        return;
    }
    int used = past+t+1;
    __shared__ float probs[2048+6];
    __shared__ float peak, mass;
    for (int i=threadIdx.x/32; i<used; i+=blockDim.x/32) {
        int pos = i < past ? i : upper+i-past;
        const bf16* key = kv + (size_t(pos)*32+h)*expanded;
        float z = 0.f;
        const bf16* q = query + row*(nope+rope);
        if (ordered) {
            float body=0.f, pe=0.f;
            if (lane < 8) {
                for (int d=lane; d<nope; d+=8) body += fp(q[d])*fp(key[d]);
                for (int d=lane; d<rope; d+=8) pe += fp(q[nope+d])*fp(rotary[size_t(pos)*rope+d]);
            }
            float x=0.f, y=0.f;
            for (int d=0; d<8; ++d) {
                x += __shfl_sync(0xffffffff,body,d);
                y += __shfl_sync(0xffffffff,pe,d);
            }
            z = x+y;
        } else {
            for (int d=lane; d<nope+rope; d+=32) {
                auto k = d<nope ? key[d] : rotary[size_t(pos)*rope+d-nope];
                z = fmaf(fp(q[d]),fp(k),z);
            }
            z = warp_sum(z);
        }
        if (lane==0) probs[i]=fp(rounded(fp(rounded(z)) * .0625f));
    }
    __syncthreads();
    if (threadIdx.x==0) {
        float p=fp(sinks[h]);
        for (int i=0; i<used; ++i) p=fmaxf(p,probs[i]);
        peak=p;
    }
    __syncthreads();
    float sum=threadIdx.x==0 ? expf(fp(sinks[h])-peak) : 0.f;
    for (int i=threadIdx.x; i<used; i+=blockDim.x) { probs[i]=expf(probs[i]-peak); sum+=probs[i]; }
    if (ordered) {
        __syncthreads();
        if (!threadIdx.x) {
            float den = expf(fp(sinks[h])-peak);
            for (int i=0; i<used; ++i) den += probs[i];
            mass=den;
        }
    } else {
        float den=block_sum(sum);
        if (!threadIdx.x) mass=den;
    }
    __syncthreads();
    for (int i=threadIdx.x; i<used; i+=blockDim.x) probs[i]=fp(rounded(probs[i]/mass));
    __syncthreads();
    for (int d=threadIdx.x; d<value; d+=blockDim.x) {
        float sum=0;
        for (int i=0; i<used; ++i) {
            int pos=i<past ? i : upper+i-past;
            sum=fmaf(probs[i],fp(kv[(size_t(pos)*32+h)*expanded+nope+d]),sum);
        }
        output[row*value+d]=gate_value(sum,gate,row*value+d);
    }
}

__device__ inline uint64_t dfly_key(float x, unsigned id) {
    unsigned bits = __float_as_uint(x == 0.f ? 0.f : x);
    unsigned order = (isnan(x) || x == CUDART_INF_F) ? 0xffffffffu
        : bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
    return (uint64_t(order) << 32) | ~id;
}

template<bool First>
__device__ void dfly_top(const float* logits, const uint64_t* previous, uint64_t* out, int n) {
    using Sort = cub::BlockRadixSort<uint64_t,128,4>;
    __shared__ typename Sort::TempStorage scratch;
    uint64_t keys[4];
    #pragma unroll
    for (int j=0;j<4;++j) {
        int id=blockIdx.x*512+threadIdx.x*4+j;
        keys[j]=id<n ? (First ? dfly_key(logits[id],id) : previous[id]) : 0;
    }
    Sort(scratch).SortDescending(keys);
    if (threadIdx.x < 16) {
        #pragma unroll
        for (int j=0;j<4;++j) out[blockIdx.x*64+threadIdx.x*4+j]=keys[j];
    }
}

extern "C" __global__ void dfly_top_first(const float* logits, uint64_t* out, int n) {
    dfly_top<true>(logits,nullptr,out,n);
}
extern "C" __global__ void dfly_top_merge(const uint64_t* keys, uint64_t* out, int n) {
    dfly_top<false>(nullptr,keys,out,n);
}

// A row may come from the full resident checkpoint replica or from a compact,
// explicitly captured diagnostic table. An invalid prior draw cannot address memory.
extern "C" __global__ void dfly_embedding(const bf16* table, const int* lookup, uint64_t* draws,
        bf16* row, int explicit_id, int previous_slot, int slot) {
    uint64_t id = explicit_id >= 0 ? uint64_t(explicit_id) : draws[previous_slot];
    int source = id < 120832 ? (lookup ? lookup[id] : int(id)) : -1;
    if (!blockIdx.x && !threadIdx.x) draws[5+slot] = source < 0 ? ~uint64_t(0) : 0;
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < 3072) row[i] = source < 0 ? rounded(0.f) : table[size_t(source)*3072+i];
}

__device__ uint64_t dfly_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ double dfly_uniform(uint64_t seed, uint64_t position) {
    uint64_t state = dfly_mix(seed ^ 0xd1b54a32d192ed03ULL) + (position+1) * 0x9e3779b97f4a7c15ULL;
    return double(dfly_mix(state) >> 11) * 0x1p-53;
}

// Top-64 arrives in descending score / ascending ID order. The sampling
// contract additionally distinguishes +0 from -0 in total_cmp. Penalties
// apply at target verification; the draft nucleus always uses zero counts.
extern "C" __global__ void dfly_choose(const uint64_t* top, const float* logits, uint64_t* record,
        int slot, float temperature, int top_k, float top_p, uint64_t seed, uint64_t position) {
    __shared__ int ids[64];
    __shared__ double weights[64], highest;
    int lane = threadIdx.x;
    uint64_t* dist = record + 10 + slot*129;
    if (lane < 64) {
        ids[lane] = int(~uint32_t(top[lane]));
        if (temperature != 0.f) {
            dist[1+2*lane] = ~uint64_t(0);
            dist[2+2*lane] = 0;
        }
    }
    __syncthreads();
    int best = ids[0];
    if (record[5+slot] == ~uint64_t(0) || !isfinite(logits[best])) {
        if (!lane) record[slot] = ~uint64_t(0);
        return;
    }
    if (temperature == 0.f) {
        if (!lane) { record[slot] = best; record[5+slot] = best; }
        return;
    }
    if (!lane) {
        record[5+slot] = best;
        // Stable partition each run of zeros (+0 first) as in sample::draft.
        for (int i = 1; i < 64; ++i) {
            int id = ids[i], j = i;
            if (__float_as_uint(logits[id]) != 0) continue;
            while (j && __float_as_uint(logits[ids[j-1]]) == 0x80000000U) {
                ids[j] = ids[j-1]; --j;
            }
            ids[j] = id;
        }
        highest = double(logits[ids[0]]);
    }
    __syncthreads();
    if (lane < top_k) weights[lane] = dfly_sampling::exp_nonpositive(__ddiv_rn(double(logits[ids[lane]])-highest,double(temperature)));
    __syncthreads();
    if (!lane) {
        double total=0, mass=0;
        for (int i=0; i<top_k; ++i) total = __dadd_rn(total, weights[i]);
        double threshold = __dmul_rn(double(top_p), total);
        int k=0;
        do { mass = __dadd_rn(mass,weights[k++]); } while (k < top_k && mass < threshold);
        int chosen = ids[k-1];
        double draw = __dmul_rn(dfly_uniform(seed,position),mass);
        for (int i=0; i<k; ++i) {
            if (draw < weights[i]) { chosen = ids[i]; break; }
            draw = __dsub_rn(draw,weights[i]);
        }
        record[slot] = chosen;
        dist[0] = k;
        for (int i=0; i<k; ++i) {
            dist[1+2*i] = ids[i];
            dist[2+2*i] = __double_as_longlong(__ddiv_rn(weights[i],mass));
        }
    }
}

#include "sampler_wide.cuh"
