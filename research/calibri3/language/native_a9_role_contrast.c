/* A9 native role contrast, no model mutation, O(t*8*32) time. */
#include <math.h>
#include <stddef.h>
int a9_role_contrast(const float *values,const float *content,const float *arcs,
                     size_t t,const float *logits,float *out){
    if(t<2 || t>8192)return 1;
    float w[8],mean=0.f;
    for(unsigned r=0;r<8;r++){w[r]=tanhf(logits[r]);mean+=w[r];}
    mean/=8.f;
    for(unsigned j=0;j<32;j++)out[j]=0.f;
    for(unsigned r=0;r<8;r++){
        /* log-softmax's role-specific constant cancels in the outer softmax. */
        const float *a=arcs+r*t;
        float max=-INFINITY,den=0.f,ctx[32]={0};
        for(size_t i=0;i<t;i++)max=fmaxf(max,content[i]+.5f*a[i]);
        for(size_t i=0;i<t;i++){
            float z=expf(content[i]+.5f*a[i]-max);den+=z;
            for(unsigned j=0;j<32;j++)ctx[j]+=z*values[i*32+j];
        }
        if(!(den>0.f)||!isfinite(den))return 2;
        for(unsigned j=0;j<32;j++)out[j]+=(w[r]-mean)/8.f*(ctx[j]/den);
    }
    for(unsigned j=0;j<32;j++)if(!isfinite(out[j]))return 3;
    return 0;
}
