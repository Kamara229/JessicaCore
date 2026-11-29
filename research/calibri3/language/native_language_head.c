#include "native_language_head.h"
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
static float half(unsigned v){
    unsigned e=(v>>10)&31,m=v&1023;
    float z=e==0?ldexpf((float)m,-24):e==31?NAN:ldexpf((float)(1024+m),(int)e-25);
    return v&32768?-z:z;
}
void language_close(C3Language *p){free(p->data);memset(p,0,sizeof *p);}
int language_open(C3Language *p,const char *path,unsigned vocab){
    memset(p,0,sizeof *p);FILE *f=fopen(path,"rb");if(!f)return 1;
    uint32_t h[3];
    if(fread(h,4,3,f)!=3||h[0]!=0x314c3343||h[1]!=vocab||h[2]<1||h[2]>4096){fclose(f);return 2;}
    p->count=h[2];p->vocab=vocab;
    size_t n=32*320+p->count*34;
    p->data=malloc(n*2);
    if(!p->data||fread(p->data,2,n,f)!=n||fgetc(f)!=EOF){fclose(f);language_close(p);return 3;}
    fclose(f);p->bytes=12+n*2;
    for(unsigned j=0;j<32*320;j++)if(!isfinite(half(p->data[j])))goto bad;
    const uint16_t *r=p->data+32*320;
    for(unsigned i=0;i<p->count;i++,r+=34){
        if(r[0]>=vocab||(i&&r[0]<=r[-34]))goto bad;
        for(unsigned j=1;j<34;j++)if(!isfinite(half(r[j])))goto bad;
    }
    return 0;
bad:language_close(p);return 4;
}
int language_apply(const C3Language *p,const float *h,float *logits){
    if(!p->count)return 0;
    float x[320],z[32],m=0,v=0;
    for(unsigned j=0;j<320;j++)m+=h[j];
    m/=320;
    for(unsigned j=0;j<320;j++){x[j]=h[j]-m;v+=x[j]*x[j];}
    float inv=1.f/sqrtf(v/320+1e-5f);
    for(unsigned j=0;j<320;j++)x[j]*=inv;
    for(unsigned i=0;i<32;i++){
        float a=0;for(unsigned j=0;j<320;j++)a+=half(p->data[i*320+j])*x[j];
        z[i]=.5f*a*(1.f+erff(a*.7071067811865475244f));
    }
    const uint16_t *r=p->data+32*320;
    for(unsigned i=0;i<p->count;i++,r+=34){
        float a=0;for(unsigned j=0;j<32;j++)a+=half(r[j+1])*z[j];
        logits[r[0]]+=a+half(r[33]);
        if(!isfinite(logits[r[0]]))return 1;
    }
    return 0;
}
