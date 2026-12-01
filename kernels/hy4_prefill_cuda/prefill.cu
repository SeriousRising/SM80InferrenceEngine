#include "../hy4_mla_cuda/hy4.cuh"
#include <mma.h>
#include <climits>
#include "trace.cuh"
#ifdef HY4_PREFILL_FAITHFUL
#include "faithful_math.cuh"
#endif

namespace {
using namespace hy4;
namespace wmma = nvcuda::wmma;
constexpr int tile = 16, warps = 4, width = nope + rope, window = 512;
constexpr int budget = max_keys / pool;
using A = wmma::fragment<wmma::matrix_a, tile, tile, tile, bf16, wmma::row_major>;
using Bt = wmma::fragment<wmma::matrix_b, tile, tile, tile, bf16, wmma::col_major>;
using B = wmma::fragment<wmma::matrix_b, tile, tile, tile, bf16, wmma::row_major>;
using Acc = wmma::fragment<wmma::accumulator, tile, tile, tile, float>;

// Each source is a row-major matrix. WMMA reads the right matrix transposed.
template<int K>
__device__ __forceinline__ void dots(const bf16* left, int ldl, const bf16* right, int ldr, Acc& c) {
    wmma::fill_fragment(c, 0.0f);
    for (int k = 0; k < K; k += tile) {
        A a;
        Bt b;
        wmma::load_matrix_sync(a, left + k, ldl);
        wmma::load_matrix_sync(b, right + k, ldr);
        wmma::mma_sync(c, a, b, c);
    }
}

struct __align__(32) AttentionTile {
    bf16 q[tile][width];
    bf16 latent[tile][rank];
    bf16 kv[tile][width + value];  // Expanded K, shared rotary K, expanded V.
    float warp_out[warps][tile * tile];
    float score[tile][tile];
    bf16 p[tile][tile];
    float maximum[tile], denominator[tile];
    int slot[tile], members[tile];
};

// One lane of warp zero owns each chronological group list. Merge the lists
// once per CTA traversal. A group shared by several queries is projected once.
struct SelectedGroups {
    const int* lists;
    int queries, cursor, group;

    __device__ int read() const {
        int lane = threadIdx.x % 32;
        if (lane >= queries || cursor >= budget) return INT_MAX;
        int g = lists[lane * budget + cursor];
        return g < 0 ? INT_MAX : g;
    }

    __device__ void start() {
        cursor = 0;
        group = read();
    }

    __device__ void next(AttentionTile& s, int last) {
        for (int j = 0; j < tile / pool; ++j) {
            int g = __reduce_min_sync(0xffffffff, group);
            unsigned members = __ballot_sync(0xffffffff, group == g && g != INT_MAX);
            int lane = threadIdx.x;
            if (lane < pool) {
                int pos = g <= last / pool ? g * pool + lane : -1;
                s.slot[j * pool + lane] = pos <= last ? pos : -1;
                s.members[j * pool + lane] = members;
            }
            if (group == g && g != INT_MAX) {
                ++cursor;
                group = read();
            }
        }
    }
};

template<bool indexed>
__device__ void stage_latents(AttentionTile& s, const bf16* old, const int* pages,
                              const bf16* staged, int past, int stride) {
    for (int i = threadIdx.x; i < tile * packed; i += threads) {
        int row = i / packed, d = i % packed, pos = s.slot[row];
        bf16 v = rounded(0.0f);
        if (pos >= 0) {
            if (pos >= past) v = staged[size_t(pos - past) * packed + d];
            else if constexpr (indexed) {
                size_t physical = size_t(pages[pos / 64]) * stride + pos % 64;
                v = old[physical * packed + d];
            } else v = old[size_t(pos % window) * packed + d];
        }
        if (d < rank) s.latent[row][d] = v;
        else s.kv[row][nope + d - rank] = v;
    }
    __syncthreads();
}

__device__ void project(AttentionTile& s, const bf16* weights, int channels) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int d = warp * tile; d < channels; d += warps * tile) {
        Acc c;
        dots<rank>(&s.latent[0][0], rank, weights + d * rank, rank, c);
        wmma::store_matrix_sync(s.warp_out[warp], c, tile, wmma::mem_row_major);
        __syncwarp();
        for (int i = lane; i < tile * tile; i += 32)
            s.kv[i / tile][(d < nope ? d : d + rope) + i % tile] = rounded(s.warp_out[warp][i]);
        __syncwarp();
    }
    __syncthreads();
}

template<bool indexed>
__device__ void softmax_tile(AttentionTile& s, int first_query, bool normalize) {
    int row = threadIdx.x / 8, lane = threadIdx.x % 8, position = first_query + row;
    float scores[2];
    for (int j = 0; j < 2; ++j) {
        int k = lane + 8 * j, pos = s.slot[k];
        bool valid = pos >= 0 && pos <= position;
        if constexpr (indexed) valid &= (s.members[k] & (1 << row)) != 0;
        else valid &= pos > position - window;
        scores[j] = valid ? fp(rounded(fp(rounded(s.score[row][k])) * 0.0625f)) : -CUDART_INF_F;
    }
    float m = s.maximum[row], den = s.denominator[row];
    if (normalize) {
        for (int j = 0; j < 2; ++j)
            s.p[row][lane + 8 * j] = rounded(expf(scores[j] - m) / den);
    } else {
        float next = fmaxf(m, fmaxf(scores[0], scores[1]));
        for (int delta = 4; delta; delta /= 2)
            next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, delta, 8));
        float mass = expf(scores[0] - next) + expf(scores[1] - next);
        for (int delta = 4; delta; delta /= 2)
            mass += __shfl_xor_sync(0xffffffff, mass, delta, 8);
        if (lane == 0) {
            s.maximum[row] = next;
            s.denominator[row] = fmaf(den, expf(m - next), mass);
        }
    }
    __syncthreads();
}

template<bool indexed>
__device__ __forceinline__ void attend(
    AttentionTile& s, const bf16* query, const bf16* old, const int* pages,
    const bf16* staged, const int* selected, const bf16* kv_b, const float* sinks,
    const bf16* gate, bf16* output, int past, int rows, int stride ATT_TRACE_ARGS) {
    constexpr int heads = indexed ? 32 : 64;
    constexpr int slices = value / (warps * tile);
    int q0 = blockIdx.x * tile, h = blockIdx.y, size = min(tile, rows - q0);
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int first_query = past + q0, last = first_query + size - 1;
    int left = max(0, first_query + 1 - window);
    size_t base = (size_t(q0) * heads + h) * width;
    for (int i = threadIdx.x; i < tile * width; i += threads) {
        int r = i / width, d = i % width;
        s.q[r][d] = r < size ? query[base + r * heads * width + d] : rounded(0.0f);
    }
    if (threadIdx.x < tile) {
        s.maximum[threadIdx.x] = sinks[h];
        s.denominator[threadIdx.x] = 1.0f;
    }
    Acc out[slices];
    for (int j = 0; j < slices; ++j) wmma::fill_fragment(out[j], 0.0f);
    __syncthreads();

    // The pinned model casts *normalized* probabilities to BF16. Casting
    // exp(score - running_max) in a one-pass P@V changes that rounding.
    for (int pass = 0; pass < 2; ++pass) {
        SelectedGroups groups;
        if constexpr (indexed) {
            if (warp == 0) {
                groups.lists = selected + size_t(q0) * budget;
                groups.queries = size;
                groups.start();
            }
        }
        for (int offset = 0;; offset += tile) {
            if constexpr (indexed) {
                if (warp == 0) groups.next(s, last);
            } else if (threadIdx.x < tile) {
                int pos = left + offset + int(threadIdx.x);
                s.slot[threadIdx.x] = pos <= last ? pos : -1;
            }
            __syncthreads();
            if (s.slot[0] < 0) break;
            stage_latents<indexed>(s, old, pages, staged, past, stride);
            project(s, kv_b + size_t(h) * expanded * rank, pass == 0 ? nope : expanded);
            if (warp == 0) {
                Acc qk;
                dots<width>(&s.q[0][0], width, &s.kv[0][0], width + value, qk);
                wmma::store_matrix_sync(&s.score[0][0], qk, tile, wmma::mem_row_major);
            }
            __syncthreads();
            softmax_tile<indexed>(s, first_query, pass == 1);
#ifdef HY4_PREFILL_TRACE
            if (pass == 1) {
                int end = past+rows;
                for (int i = threadIdx.x; i < tile*expanded; i += threads) {
                    int j = i/expanded, d = i%expanded, pos = s.slot[j];
                    if (pos >= 0)
                        expansion[((size_t(blockIdx.x)*end+pos)*heads+h)*expanded+d] =
                            s.kv[j][d < nope ? d : d+rope];
                }
                for (int i = threadIdx.x; i < size*tile; i += threads) {
                    int r = i/tile, j = i%tile, pos = s.slot[j], position = first_query+r;
                    bool valid = pos >= 0 && pos <= position;
                    if constexpr (indexed) valid &= (s.members[j] & (1 << r)) != 0;
                    else valid &= pos > position-window;
                    if (valid) {
                        size_t dest = (size_t(q0+r)*heads+h)*end+pos;
                        scaled[dest] = rounded(fp(rounded(s.score[r][j]))*.0625f);
                        probability[dest] = s.p[r][j];
                    }
                }
            }
#endif
            if (pass == 1) {
                A p;
                wmma::load_matrix_sync(p, &s.p[0][0], tile);
                for (int j = 0; j < slices; ++j) {
                    B v;
                    wmma::load_matrix_sync(v, &s.kv[0][width + (j * warps + warp) * tile], width + value);
                    wmma::mma_sync(out[j], p, v, out[j]);
                }
            }
            __syncthreads();
        }
        // All warps must see the sentinel before warp zero can replace it on replay.
        __syncthreads();
    }
    for (int j = 0; j < slices; ++j) {
        wmma::store_matrix_sync(s.warp_out[warp], out[j], tile, wmma::mem_row_major);
        __syncwarp();
        for (int i = lane; i < size * tile; i += 32) {
            size_t dest = base + (i / tile) * heads * width + (j * warps + warp) * tile + i % tile;
            bf16 sigmoid = rounded(1.0f / (1.0f + expf(-fp(gate[dest]))));
            output[dest] = rounded(fp(rounded(s.warp_out[warp][i])) * fp(sigmoid));
#ifdef HY4_PREFILL_TRACE
            ungated[dest] = rounded(s.warp_out[warp][i]);
            sigmoid_out[dest] = sigmoid;
#endif
        }
        __syncwarp();
    }
}
#ifdef HY4_PREFILL_FAITHFUL
#include "faithful.cuh"
#define PREFILL_ATTEND ordered_attention
#else
#define PREFILL_ATTEND attend
#endif
}  // namespace

extern "C" __global__ void hy4_prefill_swa(
    const bf16* query, const bf16* old, const bf16* staged, const bf16* kv_b,
    const float* sinks, const bf16* gate, bf16* output, int past, int rows ATT_TRACE_ARGS) {
    __shared__ AttentionTile s;
    PREFILL_ATTEND<false>(s, query, old, nullptr, staged, nullptr, kv_b, sinks, gate, output, past, rows, 0 ATT_TRACE_INPUT);
}

extern "C" __global__ void hy4_prefill_dsa(
    const bf16* query, const bf16* old, const int* pages, const bf16* staged,
    const int* selected, const bf16* kv_b, const float* sinks, const bf16* gate,
    bf16* output, int past, int rows, int page_stride_rows ATT_TRACE_ARGS) {
    __shared__ AttentionTile s;
    PREFILL_ATTEND<true>(s, query, old, pages, staged, selected, kv_b, sinks, gate, output, past, rows, page_stride_rows ATT_TRACE_INPUT);
}

extern "C" __global__ void hy4_prefill_index_scores(
    const bf16* query, const bf16* head_weights, const bf16* pooled, const int* pages,
    const bf16* newly_pooled, float* scores, int past, int rows, int groups, int page_stride_groups IDX_TRACE_ARGS) {
    __shared__ __align__(32) bf16 keys[tile][index_dim];
    __shared__ __align__(32) float result[warps][tile * tile];
    int g0 = blockIdx.y * tile, q0 = blockIdx.x * warps;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, q = q0 + warp;
    int max_own = (past + min(rows, q0 + warps) - 1) / pool;
    if (g0 < max_own) {
        for (int i = threadIdx.x; i < tile * index_dim; i += threads) {
            int g = g0 + i / index_dim, d = i % index_dim;
            bf16 k = rounded(0.0f);
            if (g < max_own) {
                if (g < past / pool)
                    k = pooled[(size_t(pages[g / 16]) * page_stride_groups + g % 16) * index_dim + d];
                else k = newly_pooled[size_t(g - past / pool) * index_dim + d];
            }
            keys[i / index_dim][d] = k;
        }
        __syncthreads();
    }
    if (q >= rows) return;
    int own = (past + q) / pool, g = g0 + lane;
    if (g0 < own) {
#ifdef HY4_PREFILL_FAITHFUL
        for (int j = 0; j < tile; j += 8) {
            Fragment dots = ordered_dots<index_dim, false>(query + size_t(q)*index_heads*index_dim,
                                                index_dim, &keys[j][0], index_dim);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                result[warp][(lane/4 + 8*(i/2))*tile+j+2*(lane%4)+(i&1)] = dots.x[i];
        }
#else
        Acc c;
        dots<index_dim>(query + size_t(q) * index_heads * index_dim, index_dim, &keys[0][0], index_dim, c);
        wmma::store_matrix_sync(result[warp], c, tile, wmma::mem_row_major);
#endif
        __syncwarp();
    }
    if (lane < tile && g < groups) {
        float score = -CUDART_INF_F;
        if (g < own) {
            score = 0.0f;
#ifdef HY4_PREFILL_FAITHFUL
            float four = 0.f;
            bool peel = ordered::peel_column(q, groups, g);
#endif
            for (int h = 0; h < index_heads; ++h) {
                float w = fp(head_weights[size_t(q) * index_heads + h]) * 0.02209708691207961f;
                float dot = result[warp][h * tile + lane];
#ifdef HY4_PREFILL_TRACE
                raw_dots[(size_t(q)*index_heads+h)*groups+g] = dot;
#endif
#ifdef HY4_PREFILL_FAITHFUL
                score = ordered::add_head(score, four, __fmul_rn(w, fmaxf(0.f, dot)), h, peel);
#else
                score = fmaf(w, fmaxf(0.0f, dot), score);
#endif
            }
        }
        scores[size_t(q) * groups + g] = score;
    }
}
