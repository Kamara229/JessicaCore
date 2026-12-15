#include "native_nra_graph.h"
#include <math.h>
#include <string.h>
void nra_linear(const float *w,const float *b,const float *x,float *y,size_t ni,size_t no){
    for(size_t r=0;r<no;r++){float z=0;for(size_t j=0;j<ni;j++)z+=w[r*ni+j]*x[j];y[r]=z+(b?b[r]:0);}
}
void nra_softmax(float *x,size_t n){
    float m=-INFINITY,s=0;for(size_t i=0;i<n;i++)m=fmaxf(m,x[i]);
    for(size_t i=0;i<n;i++){x[i]=expf(x[i]-m);s+=x[i];}
    for(size_t i=0;i<n;i++)x[i]/=s;
}
float nra_gelu(float x){return .5f*x*(1.f+erff(x*.7071067811865475244f));}
void nra_project(const NraProjector *p,const float *early,float *out,size_t t){
    if(out!=early)memcpy(out,early,6*t*320*sizeof(float));
    for(unsigned slot=0;slot<6;slot++){
        float mix[6];memcpy(mix,p->mix+slot*6,sizeof mix);nra_softmax(mix,6);
        for(size_t i=0;i<t;i++){
            float x[320],z[8],y[320],mean=0,var=0;
            for(unsigned j=0;j<320;j++){
                float a=0;for(unsigned s=0;s<6;s++)a+=mix[s]*early[(s*t+i)*320+j];
                x[j]=a;mean+=a;
            }
            mean/=320;
            for(unsigned j=0;j<320;j++){x[j]-=mean;var+=x[j]*x[j];}
            float scale=1.f/sqrtf(var/320+1e-5f);
            for(unsigned j=0;j<320;j++)x[j]*=scale;
            nra_linear(p->down,0,x,z,320,8);
            for(unsigned j=0;j<8;j++)z[j]=nra_gelu(z[j]);
            nra_linear(p->up,0,z,y,8,320);
            for(unsigned bank=0;bank<2;bank++){
                float v[16],extra[320];
                nra_linear(p->extra_down[bank],0,z,v,8,16);
                for(unsigned j=0;j<16;j++)v[j]=nra_gelu(v[j]);
                nra_linear(p->extra_up[bank],0,v,extra,16,320);
                for(unsigned j=0;j<320;j++)y[j]+=extra[j];
            }
            for(unsigned j=0;j<320;j++)out[((slot+6)*t+i)*320+j]=early[(5*t+i)*320+j]+.05f*tanhf(p->gain[slot])*y[j];
        }
    }
}
