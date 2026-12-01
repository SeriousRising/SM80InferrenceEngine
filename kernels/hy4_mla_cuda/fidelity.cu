#include "fidelity.cuh"
using namespace fidelity;

extern "C" __global__ void hy4_fidelity_frequencies(
    const int* thw, const float* inv, float* c, float* s, int absolute, int step) {
    if (threadIdx.x < 32) phase(thw,inv,c,s,absolute,step,blockIdx.x,threadIdx.x);
}
extern "C" __global__ void hy4_fidelity_prepare_kv(
    const bits* raw, const bits* norm, const float* cosine, const float* sine, bits* out, float eps) {
    int t = blockIdx.x, d = threadIdx.x;
    raw += size_t(t)*576; out += size_t(t)*576;
    __shared__ float inv;
    if (d == 0) inv = inv_rms<512>(raw,eps);
    __syncthreads();
    for (int i = d; i < 512; i += 128) out[i] = target_norm(raw[i],norm[i],inv);
    if (d < 64) out[512+d] = rotate(raw+512+(d&~1),d&1,cosine[t*32+d/2],sine[t*32+d/2]);
}
extern "C" __global__ void hy4_fidelity_index_norm(
    const bits* projected, const bits* norm, bits* keys, float eps) {
    size_t row = size_t(blockIdx.x)*128;
    int d = threadIdx.x;
    __shared__ float inv;
    if (d == 0) inv = inv_rms<128>(projected+row,eps);
    __syncthreads();
    keys[row+d] = target_norm(projected[row+d],norm[d],inv);
}
extern "C" __global__ void hy4_fidelity_index_pool(
    const bits* keys, const float* wv, const float* wg, const float* ape, const float* norm,
    const float* c, const float* s, bits* out, float eps) {
    int g = blockIdx.x, d = threadIdx.x;
    __shared__ float pooled[128], inv;
    __shared__ bits rounded[128];
    pooled[d] = pooled_channel(keys+size_t(g)*4*128,wv,wg,ape,d);
    __syncthreads();
    if (d == 0) inv = inv_rms<128>(pooled,eps);
    __syncthreads();
    rounded[d] = bf(mul(mul(pooled[d],inv),norm[d]));
    __syncthreads();
    int f = g*32+(d-64)/2;
    out[size_t(g)*128+d] = d < 64 ? rounded[d] : rotate(rounded+(d&~1),d&1,c[f],s[f]);
}
extern "C" __global__ void hy4_fidelity_index_scores(
    const bits* q, const bits* head, const bits* pooled, const int* pages, const bits* fresh,
    float* out, int past, int groups, int stride, int offset) {
    // One thread for each of the four groups in the raw scorer's ABI tile.
    if (threadIdx.x >= 4) return;
    int g = int(blockIdx.x)*4+threadIdx.x, row = blockIdx.y;
    if (g >= groups) return;
    size_t idx = size_t(row)*groups+g;
    if (g >= (past+offset+row)/4) { out[idx] = -INFINITY; return; }
    const bits* k = g >= past/4 ? fresh+size_t(g-past/4)*128 :
        pooled+(size_t(pages[g/16])*stride+g%16)*128;
    out[idx] = score(q+size_t(row)*16*128,head+size_t(row)*16,k);
}
extern "C" __global__ void hy4_fidelity_expand_kv(
    const bits* gathered, const bits* weight, bits* out, int projection_rows) {
    int h = blockIdx.y;
    const bits* latent = gathered+size_t(blockIdx.x)*576;
    size_t start = (size_t(blockIdx.x)*gridDim.y+h)*448;
    for (int d = threadIdx.x; d < 448; d += 128)
        out[start+d] = bf(bf_dot<512>(latent,weight+(size_t(h)*448+d)*512,projection_rows==1));
}
extern "C" __global__ void hy4_fidelity_eager(
    const bits* query, const bits* gathered, const bits* expanded, const float* sinks,
    const bits* gate, bits* output, int visible, int query_rows, int context_rows) {
    int h = blockIdx.y, heads = gridDim.y, d = threadIdx.x;
    if (visible <= 0 || visible > 2048 || query_rows < 1 || context_rows < visible) return;
    __shared__ float p[2048];
    query += h*256; expanded += h*448;
    for (int t = d; t < visible; t += 128)
        p[t] = logit(query,gathered+size_t(t)*576,expanded+size_t(t)*heads*448);
    __syncthreads();
    if (d == 0) probabilities(p,visible,sinks[h]);
    __syncthreads();
    for (int i = d; i < 256; i += 128)
        output[h*256+i] = value(p,expanded,visible,heads,i,gate ? gate+h*256 : nullptr);
}
