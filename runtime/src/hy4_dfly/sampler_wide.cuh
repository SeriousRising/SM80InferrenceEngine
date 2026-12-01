// Full vocabulary proposal for top_k > 64. All IDs, masses, and draws stay on
// rank 1 across the five corrections. Unique score/ID keys give every element
// one destination in each merge, including a short final run.
extern "C" __global__ void dfly_sort_tiles(const float* logits, uint64_t* out, int n) {
    using Sort = cub::BlockRadixSort<uint64_t, 128, 4>;
    __shared__ typename Sort::TempStorage storage;
    uint64_t keys[4];
    int start = int(blockIdx.x)*512 + int(threadIdx.x)*4;
    #pragma unroll
    for (int j=0; j<4; ++j) {
        int id = start+j;
        if (id >= n) { keys[j]=0; continue; }
        float x=logits[id];
        unsigned bits=__float_as_uint(x); // total_cmp keeps +0 ahead of -0
        unsigned order = isnan(x) || x==CUDART_INF_F ? 0xffffffffu :
            bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
        keys[j]=(uint64_t(order)<<32) | ~unsigned(id);
    }
    Sort(storage).SortDescending(keys);
    #pragma unroll
    for (int j=0; j<4; ++j) if (start+j<n) out[start+j]=keys[j];
}

extern "C" __global__ void dfly_merge_runs(const uint64_t* input, uint64_t* out, int run, int n) {
    int i=int(blockIdx.x)*int(blockDim.x)+int(threadIdx.x);
    if (i>=n) return;
    int pair=i/(2*run)*(2*run), middle=min(pair+run,n);
    bool right=i>=middle;
    int begin=right ? pair : middle, end=right ? middle : min(pair+2*run,n);
    int lo=begin, hi=end;
    uint64_t key=input[i];
    while (lo<hi) {
        int mid=(lo+hi)/2;
        if (input[mid]>key) lo=mid+1; else hi=mid;
    }
    out[pair+(i-(right ? middle : pair))+(lo-begin)]=key;
}

__device__ inline int dfly_sorted_id(const uint64_t* sorted, int i) {
    return int(~uint32_t(sorted[i]));
}

extern "C" __global__ void dfly_wide_weights(const uint64_t* sorted, const float* logits,
        double* weights, float temperature, int k) {
    int i=int(blockIdx.x)*int(blockDim.x)+int(threadIdx.x);
    if (i>=k) return;
    double peak=double(logits[dfly_sorted_id(sorted,0)]);
    double x=double(logits[dfly_sorted_id(sorted,i)]);
    weights[i]=isfinite(x) && isfinite(peak)
        ? dfly_sampling::exp_nonpositive(__ddiv_rn(__dsub_rn(x,peak),double(temperature))) : 0.;
}

// The ordered f64 reductions and subtractive inverse CDF match the CPU sampler.
// Parallel exponentiation and packing surround this scalar reduction so that
// every predecessor ID is ready on this stream before its embedding gather.
extern "C" __global__ void dfly_wide_choose(const uint64_t* sorted, const float* logits,
        double* weights, uint64_t* record, int slot, int n, int k, float top_p,
        uint64_t seed, uint64_t position) {
    if (threadIdx.x) return;
    int best=dfly_sorted_id(sorted,0);
    uint64_t start=slot ? record[10+slot-1] : 0;
    if (record[5+slot]==~uint64_t(0) || !isfinite(logits[best])) {
        record[slot]=~uint64_t(0);
        record[10+slot]=start;
        return;
    }
    if (logits[best]==0.f) {
        for (int i=1; i<n; ++i) {
            int id=dfly_sorted_id(sorted,i);
            if (logits[id]!=0.f) break;
            best=min(best,id);
        }
    }
    record[5+slot]=best;
    int valid=0;
    double total=0.;
    while (valid<k && weights[valid]>0.) total=__dadd_rn(total,weights[valid++]);
    int count=valid;
    double mass=total;
    if (top_p<1.f) {
        double cutoff=__dmul_rn(double(top_p),total);
        mass=0.; count=0;
        do { mass=__dadd_rn(mass,weights[count++]); } while (count<valid && mass<cutoff);
    }
    double draw=__dmul_rn(dfly_uniform(seed,position),mass);
    int rank=count-1;
    for (int i=0; i<count; ++i) {
        if (draw<weights[i]) { rank=i; break; }
        draw=__dsub_rn(draw,weights[i]);
    }
    record[slot]=dfly_sorted_id(sorted,rank);
    record[10+slot]=start+count;
    weights[n]=mass;
}

extern "C" __global__ void dfly_wide_pack(const uint64_t* sorted, const double* weights,
        uint64_t* record, int slot, int n) {
    int i=int(blockIdx.x)*int(blockDim.x)+int(threadIdx.x);
    uint64_t start=slot ? record[10+slot-1] : 0;
    if (start+unsigned(i)>=record[10+slot]) return;
    uint64_t* pair=record+15+2*(start+unsigned(i));
    pair[0]=dfly_sorted_id(sorted,i);
    pair[1]=__double_as_longlong(__ddiv_rn(weights[i],weights[n]));
}
