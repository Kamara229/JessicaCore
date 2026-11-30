#include "native_copy_head.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define WIDTH 320
#define STRIDE (2*32*320+320+1)
static float half(unsigned v){
    unsigned e=(v>>10)&31,m=v&1023;
    float z=e==0?ldexpf((float)m,-24):e==31?NAN:ldexpf((float)(1024+m),(int)e-25);
    return v&32768?-z:z;
}
void copy_close(C3Copy *p){free(p->data);free(p->residual);memset(p,0,sizeof *p);}
int copy_open(C3Copy *p,const char *path,unsigned vocab){
    memset(p,0,sizeof *p);
    FILE *f=fopen(path,"rb");if(!f)return 1;
    uint32_t h[2];
    if(fread(h,4,2,f)!=2||(h[0]!=0x31503343&&h[0]!=0x32503343&&h[0]!=0x33503343&&h[0]!=0x34503343)||h[1]!=vocab){fclose(f);return 2;}
    p->data=malloc(2*STRIDE*2);if(!p->data){fclose(f);return 3;}
    int rc=fread(p->data,2,2*STRIDE,f)!=2*STRIDE;
    size_t extra=0;
    if(!rc&&h[0]==0x34503343){
        uint32_t n=0;
        if(fread(&n,4,1,f)!=1||!n||n>4096)rc=1;
        else{p->residual_count=n;size_t count=96*WIDTH+34*n;extra=4+2*count;
            p->residual=malloc(2*count);
            if(!p->residual||fread(p->residual,2,count,f)!=count)rc=1;
            else{for(unsigned j=0;j<96*WIDTH;j++)if(!isfinite(half(p->residual[j])))rc=1;
                const uint16_t *r=p->residual+96*WIDTH;
                for(unsigned i=0;i<n;i++,r+=34){if(r[0]>=vocab||(i&&r[0]<=*(r-34)))rc=1;for(unsigned j=1;j<34;j++)if(!isfinite(half(r[j])))rc=1;}}
        }
    }
    if(fgetc(f)!=EOF)rc=1;
    fclose(f);
    if(rc){copy_close(p);return 4;}
    for(unsigned i=0;i<2*STRIDE;i++)if(!isfinite(half(p->data[i]))){copy_close(p);return 5;}
    p->bytes=8+2*STRIDE*2+extra;p->vocab=vocab;p->mixture=h[0]!=0x31503343;p->centered=h[0]==0x33503343;return 0;
}
static void norm(const float *h,float *x){
    float mu=0,v=0;for(unsigned j=0;j<WIDTH;j++)mu+=h[j];mu/=WIDTH;
    for(unsigned j=0;j<WIDTH;j++){x[j]=h[j]-mu;v+=x[j]*x[j];}
    float s=1.f/sqrtf(v/WIDTH+1e-5f);
    for(unsigned j=0;j<WIDTH;j++)x[j]*=s;
}
static void project(const uint16_t *w,const float *x,float *y){
    for(unsigned i=0;i<32;i++){float s=0;for(unsigned j=0;j<WIDTH;j++)s+=half(w[i*WIDTH+j])*x[j];y[i]=s;}
}
#include "native_context_residual.h"
int copy_apply(const C3Copy *p,const uint32_t *ids,const float *context,size_t t,const float *h,float *logits,unsigned slot){
    if(!p->data)return 0;
    if(slot>1||!t||t>8192)return 1;
    const uint16_t *d=p->data+slot*STRIDE;
    float x[WIDTH],q[32],key[32];norm(h,x);
    /* C3P3: slot 1 uses the more informative final causal state, centered
       against the normalized causal context. Slot 0 remains C3P2-identical. */
    if(p->centered&&slot==1){
        norm(context+(t-1)*WIDTH,x);
        float mean[WIDTH]={0},z[WIDTH];
        for(size_t i=0;i<t;i++){norm(context+i*WIDTH,z);for(unsigned j=0;j<WIDTH;j++)mean[j]+=z[j];}
        for(unsigned j=0;j<WIDTH;j++)x[j]-=mean[j]/(float)t;
    }
    project(d,x,q);
    float g=half(d[2*32*WIDTH+WIDTH]);
    for(unsigned j=0;j<WIDTH;j++)g+=half(d[2*32*WIDTH+j])*x[j];
    float gain=60.f/(1.f+expf(-g)),logz=0;
    if(p->mixture){
        /* logaddexp(base score, logZ + gate log-odds + log pointer mass)
           normalizes to (1-sigmoid(g))*base + sigmoid(g)*pointer.
           Unlike C3P1, an unseen token need not overcome its low base score. */
        float m=-INFINITY;double z=0;
        for(unsigned j=0;j<p->vocab;j++)m=fmaxf(m,logits[j]);
        for(unsigned j=0;j<p->vocab;j++)z+=exp((double)logits[j]-m);
        logz=m+(float)log(z);
        g=fmaxf(-20.f,fminf(20.f,g));
    }
    float *score=malloc(t*sizeof(float));if(!score)return 2;
    float max=-INFINITY,sum=0;
    for(size_t i=0;i<t;i++){
        if(ids[i]>=p->vocab){free(score);return 3;}
        norm(context+i*WIDTH,x);project(d+32*WIDTH,x,key);
        float z=0;for(unsigned j=0;j<32;j++)z+=q[j]*key[j];
        score[i]=z/sqrtf(32.f);max=fmaxf(max,score[i]);
    }
    for(size_t i=0;i<t;i++){score[i]=expf(score[i]-max);sum+=score[i];}
    /* Linear scratch, no vocabulary-size extra array. Aggregate repeated
       source IDs exactly once; all non-source scores remain untouched. */
    for(size_t i=0;i<t;i++){
        int seen=0;for(size_t j=0;j<i;j++)if(ids[j]==ids[i]){seen=1;break;}
        if(seen)continue;
        float mass=0;for(size_t j=i;j<t;j++)if(ids[j]==ids[i])mass+=score[j]/sum;
        if(p->mixture){
            if(mass>0){
                float a=logits[ids[i]],b=logz+g+logf(mass),m=fmaxf(a,b);
                logits[ids[i]]=m+log1pf(expf(-fabsf(a-b)));
            }
        }else logits[ids[i]]+=log1pf(expm1f(gain)*mass);
        if(!isfinite(logits[ids[i]])){free(score);return 4;}
    }
    free(score);return p->residual_count&&slot==1?residual_apply(p,context,t,logits):0;
}
