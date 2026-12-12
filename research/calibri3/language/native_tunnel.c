#include "native_tunnel.h"
#include <math.h>
int tunnel_layer(const TunnelPlan *p,float *h,float *carry,size_t t,unsigned layer){
    if(!p||!h||!carry||!t||layer>=NL)return 1;
    const float mix=1.f/(1.f+expf(-p->mix_logits[layer]));
    const float gain=tanhf(p->gates[layer]);
    for(size_t i=0;i<t;i++){
        float *x=h+i*H,*z=carry+i*GT_RANK;
        float mu=0,var=0,norm[H];
        for(unsigned j=0;j<H;j++)mu+=x[j];
        mu/=H;
        for(unsigned j=0;j<H;j++){float v=x[j]-mu;var+=v*v;}
        float inv=1.f/sqrtf(var/H+1e-5f);
        for(unsigned j=0;j<H;j++)norm[j]=(x[j]-mu)*inv;
        for(unsigned r=0;r<GT_RANK;r++){
            float sum=0;
            for(unsigned j=0;j<H;j++)sum+=p->encoder[r*H+j]*norm[j];
            float enc=tanhf(sum);
            z[r]=layer?mix*z[r]+(1.f-mix)*enc:enc;
        }
        for(unsigned j=0;j<H;j++){
            float sum=0;
            for(unsigned r=0;r<GT_RANK;r++)sum+=p->decoder[j*GT_RANK+r]*z[r];
            x[j]+=gain*sum;
            if(!isfinite(x[j]))return 2;
        }
    }
    return 0;
}
