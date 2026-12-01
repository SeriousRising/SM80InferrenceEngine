// Included inside the prefill translation unit's private namespace.
namespace ordered = tiled_fidelity;

// One nonzero inner coordinate produces a 16-by-8 outer product. Each normal
// BF16 product is exactly representable in FP32. Adding outside MMA preserves
// the pinned FP32 rounding after each term at cancellation and halfway cases.
struct Fragment {
    float x[4];

    __device__ void append(const Fragment& other) {
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = __fadd_rn(x[i], other.x[i]);
    }
};

__device__ __forceinline__ Fragment outer(const bf16* a, int lda, const bf16* b, int ldb) {
    int lane = threadIdx.x % 32, row = lane / 4;
    unsigned lo = 0, hi = 0, col = 0;
    if ((lane & 3) == 0) {
        lo = __bfloat16_as_ushort(a[row * lda]);
        hi = __bfloat16_as_ushort(a[(row + 8) * lda]);
        col = __bfloat16_as_ushort(b[row * ldb]);
    }
    Fragment result;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%7,%7}, {%6,%7}, {%8,%8,%8,%8};"
        : "=f"(result.x[0]), "=f"(result.x[1]), "=f"(result.x[2]), "=f"(result.x[3])
        : "r"(lo), "r"(hi), "r"(col), "r"(0u), "f"(0.f));
    return result;
}

template<int K, bool high_first>
__device__ __forceinline__ Fragment ordered_dots(const bf16* a, int lda, const bf16* b, int ldb) {
    Fragment sum{};
#pragma unroll 1
    for (int i = 0; i < K; ++i) {
        int k = high_first ? (i ^ 1) : i;
        sum.append(outer(a + k, lda, b + k, ldb));
    }
    return sum;
}

__device__ __forceinline__ void project_ordered(AttentionTile& s, const bf16* w, int channels, bool gemv) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (gemv) {
        // The pinned one-token matvec has sixteen independent pair lanes.
        for (int d = warp; d < channels; d += warps) {
            float v = 0.f;
            if (lane < 16) {
                for (int k = 2 * lane; k < rank; k += 32) {
                    v = fmaf(fp(s.latent[0][k+1]), fp(w[d*rank+k+1]), v);
                    v = fmaf(fp(s.latent[0][k]), fp(w[d*rank+k]), v);
                }
            }
            for (int delta : {8, 4, 1, 2})
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, delta));
            if (lane == 0) s.kv[0][d < nope ? d : d + rope] = rounded(v);
            if (lane > 0 && lane < tile) s.kv[lane][d < nope ? d : d + rope] = rounded(0.f);
        }
    } else {
        for (int d = 8 * warp; d < channels; d += 8 * warps) {
            Fragment out = ordered_dots<rank, true>(&s.latent[0][0], rank, w + d * rank, rank);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int col = d + 2 * (lane % 4) + (i & 1);
                s.kv[lane / 4 + (i / 2) * 8][col < nope ? col : col + rope] = rounded(out.x[i]);
            }
        }
    }
    __syncthreads();
}

template<bool indexed>
__device__ __forceinline__ void ordered_attention(
    AttentionTile& s, const bf16* query, const bf16* old, const int* pages,
    const bf16* staged, const int* selected, const bf16* kv_b, const float* sinks,
    const bf16* gate, bf16* output, int past, int rows, int stride ATT_TRACE_ARGS) {
    constexpr int heads = indexed ? 32 : 64;
    constexpr int slices = value / (8 * warps);
    int q0 = blockIdx.x * tile, size = min(tile, rows - q0), h = blockIdx.y;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int first = past + q0, last = first + size - 1, end = past + rows;
    int left = max(0, first + 1 - window);
    int block = ordered::pv_block(end);
    const size_t base = (size_t(q0) * heads + h) * width;
    for (int i = threadIdx.x; i < tile * width; i += threads) {
        int r = i / width, d = i % width;
        s.q[r][d] = r < size ? query[base + r*heads*width+d] : rounded(0.f);
    }
    if (threadIdx.x < tile) s.maximum[threadIdx.x] = sinks[h];
    // The original WMMA scratch is free in this variant. It holds ATen's
    // sixteen exponential sums per row, indexed by the absolute token slot.
    float* mass = s.warp_out[0];
    for (int i = threadIdx.x; i < tile * tile; i += threads) mass[i] = 0.f;
    Fragment sum[slices]{}, partial[slices]{};
    int prior_block = 0;
    __syncthreads();
    for (int pass = 0; pass < 3; ++pass) {
        SelectedGroups groups{};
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
            } else {
                // Absolute even/odd pairs and PV block boundaries survive a
                // sliding window that starts in the middle of a pair.
                int start = (left / tile) * tile + offset;
                if (start > last) break;
                if (threadIdx.x < tile) {
                    int pos = start + threadIdx.x;
                    s.slot[threadIdx.x] = left <= pos && pos <= last ? pos : -1;
                }
            }
            __syncthreads();
            if constexpr (indexed) { if (s.slot[0] < 0) break; }
            stage_latents<indexed>(s, old, pages, staged, past, stride);
            project_ordered(s, kv_b + size_t(h) * expanded * rank, pass == 2 ? expanded : nope, end == 1);
            if (warp < 2) {
                Fragment dots = ordered_dots<width, true>(&s.q[0][0], width,
                                  &s.kv[warp * 8][0], width + value);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int r = lane / 4 + (i / 2) * 8, j = warp * 8 + 2 * (lane % 4) + (i & 1);
                    int pos = s.slot[j];
                    bool live = pos >= 0 && pos <= first + r;
                    if constexpr (indexed) live &= (s.members[j] & (1 << r)) != 0;
                    else live &= pos > first + r - window;
                    s.score[r][j] = live ? fp(rounded(fp(rounded(dots.x[i])) * .0625f)) : -CUDART_INF_F;
#ifdef HY4_PREFILL_TRACE
                    if (pass == 2 && live && r < size)
                        scaled[((size_t(q0+r)*heads+h)*end)+pos] = rounded(s.score[r][j]);
#endif
                }
            }
            __syncthreads();
            if (pass == 0) {
                if (threadIdx.x < tile) {
                    int r = threadIdx.x;
                    float m = s.maximum[r];
                    for (int j = 0; j < tile; ++j) m = fmaxf(m, s.score[r][j]);
                    s.maximum[r] = m;
                }
            } else if (pass == 1) {
                // Each logical vector lane owns its partial across every tile.
                for (int i = threadIdx.x; i < tile*tile; i += threads) {
                    int r = i / tile, d = i % tile;
                    float part = mass[i];
                    for (int j = 0; j < tile; ++j)
                        if (s.slot[j] >= 0 && s.slot[j] % tile == d)
                            part = __fadd_rn(part, ordered::shifted_exp(s.score[r][j], s.maximum[r]));
                    mass[i] = part;
                }
            } else {
                for (int i = threadIdx.x; i < tile*tile; i += threads) {
                    int r = i/tile, j = i%tile;
                    s.p[r][j] = rounded(__fmul_rn(ordered::shifted_exp(s.score[r][j], s.maximum[r]),
                                                  s.denominator[r]));
#ifdef HY4_PREFILL_TRACE
                    if (r < size && isfinite(s.score[r][j]))
                        probability[(size_t(q0+r)*heads+h)*end+s.slot[j]] = s.p[r][j];
#endif
                }
#ifdef HY4_PREFILL_TRACE
                for (int i = threadIdx.x; i < tile*expanded; i += threads) {
                    int j = i / expanded, d = i % expanded, pos = s.slot[j];
                    if (pos >= 0)
                        expansion[((size_t(blockIdx.x)*end+pos)*heads+h)*expanded+d] =
                            s.kv[j][d < nope ? d : d+rope];
                }
#endif
                __syncthreads();
                for (int pair = 0; pair < tile; pair += 2) {
                    int pos = max(s.slot[pair], s.slot[pair+1]);
                    if (pos < 0) continue;
                    if (pos / block != prior_block) {
#pragma unroll
                        for (int v = 0; v < slices; ++v) { sum[v].append(partial[v]); partial[v] = {}; }
                        prior_block = pos / block;
                    }
#pragma unroll
                    for (int i = 1; i >= 0; --i) {
                        int j = pair+i;
#pragma unroll
                        for (int v = 0; v < slices; ++v)
                            partial[v].append(outer(&s.p[0][j], tile,
                                                  &s.kv[j][width+(v*warps+warp)*8], 1));
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        if (pass == 1 && threadIdx.x < tile) {
            int r = threadIdx.x;
            float* v = mass + r*tile;
            v[end%tile] = __fadd_rn(v[end%tile], ordered::shifted_exp(sinks[h], s.maximum[r]));
            if (end + 1 < tile) {
                for (int i = 1; i <= end; ++i) v[0] = __fadd_rn(v[0], v[i]);
            } else {
                for (int delta = 8; delta; delta /= 2)
                    for (int i = 0; i < delta; ++i) v[i] = __fadd_rn(v[i], v[i+delta]);
            }
            s.denominator[r] = ordered::inverse(v[0]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int v = 0; v < slices; ++v) {
        sum[v].append(partial[v]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = lane/4 + 8*(i/2), d = (v*warps+warp)*8 + 2*(lane%4) + (i&1);
            if (r < size) {
                size_t dest = base + r*heads*width + d;
                bf16 pv = rounded(sum[v].x[i]);
                bf16 sig = __ushort_as_bfloat16(ordered::gate_word(__bfloat16_as_ushort(gate[dest])));
                output[dest] = rounded(__fmul_rn(fp(pv), fp(sig)));
#ifdef HY4_PREFILL_TRACE
                ungated[dest] = pv;
                sigmoid_out[dest] = sig;
#endif
            }
        }
    }
}
