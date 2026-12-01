// CPU replay of the strict-Q1 contractions at the same BF16/FP32 boundaries.
#include "faithful_math.cuh"
#include <algorithm>
using namespace tiled_fidelity;
extern "C" void attention(int n,int heads,int count,const int* slots,const bits* query,const bits* kv,
        const bits* expanded,const float* sinks,const bits* gate,bits* scaled,bits* prob,
        bits* ungated,bits* sigmoid,bits* gated) {
#pragma omp parallel for
    for (int h=0;h<heads;++h) {
        bits* s=scaled+size_t(h)*n;
        bits* p=prob+size_t(h)*n;
        float peak=sinks[h], lanes[16]={};
        for (int j=0;j<count;++j) {
            int t=slots[j]; bits key[256];
            const bits* e=expanded+(size_t(t)*heads+h)*448, *rope=kv+size_t(t)*576+512;
            std::copy(e,e+192,key); std::copy(rope,rope+64,key+192);
            s[t]=bf(mul(fp(bf(bf_dot<256>(query+h*256,key,true))),.0625f));
            peak=std::max(peak,fp(s[t]));
        }
        for (int j=0;j<count;++j) {
            int t=slots[j]; lanes[t%16]=add(lanes[t%16],shifted_exp(fp(s[t]),peak));
        }
        lanes[n%16]=add(lanes[n%16],shifted_exp(sinks[h],peak));
        if (n+1<16) {
            for(int i=1;i<=n;++i) lanes[0]=add(lanes[0],lanes[i]);
        } else {
            for(int d=8;d;d/=2) for(int i=0;i<d;++i) lanes[i]=add(lanes[i],lanes[i+d]);
        }
        float inv=inverse(lanes[0]);
        for (int j=0;j<count;++j) {
            int t=slots[j]; p[t]=bf(mul(shifted_exp(fp(s[t]),peak),inv));
        }
        float total[256]={};
        for(int j=0;j<count;++j) {
            int t=slots[j]; const bits* v=expanded+(size_t(t)*heads+h)*448+192;
#pragma omp simd
            for(int d=0;d<256;++d) total[d]=add(total[d],mul(fp(p[t]),fp(v[d])));
        }
        for (int d=0;d<256;++d) {
            int i=h*256+d; ungated[i]=bf(total[d]); sigmoid[i]=gate_word(gate[i]);
            gated[i]=bf(mul(fp(ungated[i]),fp(sigmoid[i])));
        }
    }
}
extern "C" void scores(int n,int groups,const bits* q,const bits* head,const bits* pooled,float* dots,float* scores) {
    for(int g=0;g<groups;++g) {
        if (g >= (n-1)/4) { scores[g]=-INFINITY; continue; }
        float total=0.f;
        for(int h=0;h<16;++h) {
            float dot=0.f;
            for(int k=0;k<128;++k) dot=add(dot,mul(fp(q[h*128+k]),fp(pooled[g*128+k])));
            dots[h*groups+g]=dot;
            total=add(total,mul(mul(fp(head[h]),.02209708691207961f),fmaxf(dot,0.f)));
        }
        scores[g]=total;
    }
}
