#include "fidelity.cuh"
using namespace fidelity;

// Offline launch emulator for the optional fidelity pack. Exposed rows/heads
// correspond to CUDA grid.x/grid.y. Independent golden outputs are in the NPZ.
extern "C" void hy4_fidelity_frequencies(int rows,int,const int* thw,const float* inv,
        float* c,float* s,int absolute,int step) {
    for (int t=0;t<rows;++t) for (int f=0;f<32;++f) phase(thw,inv,c,s,absolute,step,t,f);
}
extern "C" void hy4_apply_rope(int rows,int heads,const bits* src,const float* c,const float* s,bits* dst,int dim) {
    for (int t=0;t<rows;++t) for (int h=0;h<heads;++h) {
        size_t off=(size_t(t)*heads+h)*dim;
        if (src!=dst) std::memcpy(dst+off,src+off,(dim-64)*sizeof(bits));
        for (int f=0;f<32;++f) {
            size_t i=off+dim-64+2*f;
            bits a=rotate(src+i,0,c[t*32+f],s[t*32+f]), b=rotate(src+i,1,c[t*32+f],s[t*32+f]);
            dst[i]=a; dst[i+1]=b;
        }
    }
}
extern "C" void hy4_fidelity_prepare_kv(int rows,int,const bits* raw,const bits* norm,
        const float* c,const float* s,bits* out,float eps) {
    for (int t=0;t<rows;++t) {
        const bits* r=raw+size_t(t)*576; bits* y=out+size_t(t)*576; float inv=inv_rms<512>(r,eps);
        for (int d=0;d<512;++d) y[d]=target_norm(r[d],norm[d],inv);
        for (int d=0;d<64;++d) y[512+d]=rotate(r+512+(d&~1),d&1,c[t*32+d/2],s[t*32+d/2]);
    }
}
extern "C" void hy4_fidelity_index_norm(int rows,int,const bits* x,const bits* w,bits* y,float eps) {
    for (int t=0;t<rows;++t) {
        size_t off=size_t(t)*128; float inv=inv_rms<128>(x+off,eps);
        for (int i=0;i<128;++i) y[off+i]=target_norm(x[off+i],w[i],inv);
    }
}
extern "C" void hy4_fidelity_index_pool(int groups,int,const bits* keys,const float* wv,const float* wg,
        const float* ape,const float* norm,const float* c,const float* s,bits* out,float eps) {
#pragma omp parallel for
    for (int g=0;g<groups;++g) {
        float pooled[128]; bits rounded[128];
        for (int i=0;i<128;++i) pooled[i]=pooled_channel(keys+size_t(g)*512,wv,wg,ape,i);
        float inv=inv_rms<128>(pooled,eps);
        for (int i=0;i<128;++i) rounded[i]=bf(mul(mul(pooled[i],inv),norm[i]));
        for (int i=0;i<128;++i) out[size_t(g)*128+i]=i<64 ? rounded[i]:
            rotate(rounded+(i&~1),i&1,c[g*32+(i-64)/2],s[g*32+(i-64)/2]);
    }
}
extern "C" void hy4_fidelity_index_scores(int,int rows,const bits* q,const bits* head,const bits* pooled,
        const int* pages,const bits* fresh,float* out,int past,int groups,int stride,int offset) {
    for (int r=0;r<rows;++r) for (int g=0;g<groups;++g) {
        size_t idx=size_t(r)*groups+g;
        if (g >= (past+offset+r)/4) {out[idx]=-INFINITY;continue;}
        const bits* k=g>=past/4 ? fresh+size_t(g-past/4)*128:pooled+(size_t(pages[g/16])*stride+g%16)*128;
        out[idx]=score(q+size_t(r)*16*128,head+size_t(r)*16,k);
    }
}
extern "C" void hy4_fidelity_expand_kv(int rows,int heads,const bits* gathered,const bits* w,bits* y,int projection_rows) {
#pragma omp parallel for collapse(2)
    for (int t=0;t<rows;++t) for (int h=0;h<heads;++h) {
        size_t off=(size_t(t)*heads+h)*448;
        for (int d=0;d<448;++d) y[off+d]=bf(bf_dot<512>(gathered+size_t(t)*576,w+(size_t(h)*448+d)*512,projection_rows==1));
    }
}
extern "C" void hy4_fidelity_eager(int,int heads,const bits* query,const bits* gathered,const bits* expanded,
        const float* sinks,const bits* gate,bits* out,int n,int,int) {
#pragma omp parallel for
    for (int h=0;h<heads;++h) {
        float p[2048]; const bits* e=expanded+h*448;
        for (int t=0;t<n;++t) p[t]=logit(query+h*256,gathered+size_t(t)*576,e+size_t(t)*heads*448);
        probabilities(p,n,sinks[h]);
        for (int v=0;v<256;++v) out[h*256+v]=value(p,e,n,heads,v,gate ? gate+h*256 : nullptr);
    }
}
