#include "ggml.h"
// K3-008 CPU only. Read-only control files, one sequence, after the LM head.
// Work on the host logits consumed by the sampler, never mutate GGUF.
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
static void kamara38(float * logits, int nv, const float * h, int d, const char * dir) {
    const std::string base(dir);
    FILE * f=std::fopen((base+"/mode").c_str(),"rb");
    if (!f) return;
    const int mode=std::fgetc(f);
    std::fclose(f);
    if (mode=='O') return;
    GGML_ASSERT(d>0 && d<=65536 && nv>0 && nv<=2000000);
    if (mode=='T') {
        f=std::fopen((base+"/capture").c_str(),"wb");
        int32_t hdr[2]={d,nv};
        GGML_ASSERT(f && std::fwrite(hdr,4,2,f)==2);
        GGML_ASSERT(std::fwrite(h,4,d,f)==(size_t)d);
        GGML_ASSERT(std::fwrite(logits,4,nv,f)==(size_t)nv);
        GGML_ASSERT(std::fclose(f)==0);
        return;
    }
    GGML_ASSERT(mode=='A' || mode=='Z' || mode=='S');
    f=std::fopen((base+"/head").c_str(),"rb");
    int32_t hdr[4];
    GGML_ASSERT(f && std::fread(hdr,4,4,f)==4);
    int k=hdr[3];
    GGML_ASSERT(hdr[0]==3801 && hdr[1]==d && hdr[2]==nv && k>0 && k<=256);
    std::vector<int32_t> ids(k);
    std::vector<float> center(d), left(4*d), right(4*k);
    GGML_ASSERT(std::fread(ids.data(),4,k,f)==ids.size());
    for (auto v : {&center,&left,&right}) {
        GGML_ASSERT(std::fread(v->data(),4,v->size(),f)==v->size());
    }
    GGML_ASSERT(std::fgetc(f)==EOF);
    std::fclose(f);
    double sq=1e-18, z[4]={};
    for (int j=0;j<d;++j) sq+=double(h[j])*h[j];
    const double inv=1.0/std::sqrt(sq);
    for (int j=0;j<d;++j) {
        double t=h[j]*inv-center[j];
        for (int i=0;i<4;++i) z[i]+=t*left[j*4+i];
    }
    float peak=0;
    for (int t=0;t<k;++t) {
        const int id=ids[t];
        GGML_ASSERT(id>=0 && id<nv);
        double delta=0;
        for(int j=0;j<4;++j) delta+=z[j]*right[t*4+j];
        GGML_ASSERT(std::isfinite(delta));
        const float v=(float)std::max(-1.5,std::min(1.5,delta));
        logits[id]+=v;
        peak=std::max(peak,std::abs(v));
    }
    if (mode=='S') logits[ids[0]]=*std::max_element(logits,logits+nv)+80.0f;
    f=std::fopen((base+"/counter").c_str(),"ab");
    GGML_ASSERT(f && std::fwrite(&peak,4,1,f)==1);
    std::fclose(f);
}
