#include "native_adapters.h"
#include <math.h>
static float half(uint16_t v){
    unsigned e=(v>>10)&31,m=v&1023;
    float z=e==0?ldexpf((float)m,-24):e==31?NAN:ldexpf((float)(1024+m),(int)e-25);
    return v&32768?-z:z;
}
static void ln(const float *h,float *x){
    float mu=0,var=0;for(unsigned j=0;j<H;j++)mu+=h[j];mu/=H;
    for(unsigned j=0;j<H;j++){x[j]=h[j]-mu;var+=x[j]*x[j];}
    float inv=1.f/sqrtf(var/H+1e-5f);
    for(unsigned j=0;j<H;j++)x[j]*=inv;
}
static float gelu(float x){return .5f*x*(1.f+erff(x*.7071067811865475244f));}
static void projection(const uint16_t *down,const float *h,float *z,unsigned rank){
    float x[H];ln(h,x);
    for(unsigned r=0;r<rank;r++){
        float v=0;for(unsigned j=0;j<H;j++)v+=half(down[r*H+j])*x[j];z[r]=gelu(v);
    }
}
static void residual(const ResidualPlan *p,const float *h,float *out){
    float z[8];projection(p->down,h,z,8);
    for(unsigned j=0;j<H;j++){
        float v=0;for(unsigned r=0;r<8;r++)v+=half(p->up[j*8+r])*z[r];
        out[j]=h[j]+v;
    }
}
void c3_l6(const AdapterPlan *a,float *h,size_t t){
    const float budget=.5f/(1.f+expf(-half(a->balance)));
    for(size_t i=0;i<t;i++){
        float *x=h+i*H,y[H],hs=0,ds=0;residual(&a->l6,x,y);
        for(unsigned j=0;j<H;j++){y[j]-=x[j];hs+=x[j]*x[j];ds+=y[j]*y[j];}
        float lim=budget*fmaxf(sqrtf(hs),1e-6f),gain=lim/(lim+sqrtf(ds)+1e-6f);
        for(unsigned j=0;j<H;j++)x[j]+=gain*y[j];
    }
}
void c3_slot(const AdapterPlan *a,const float *h,float *out){residual(&a->slot,h,out);}
void c3_head(const AdapterPlan *a,const float *h,float *logits){
    float z[4];projection(a->head_down,h,z,4);
    for(unsigned j=0;j<C3_VOCAB;j++){
        float v=0;for(unsigned r=0;r<4;r++)v+=half(a->head_up[j*4+r])*z[r];
        logits[j]+=.25f*(v+half(a->head_bias[j]));
    }
}
