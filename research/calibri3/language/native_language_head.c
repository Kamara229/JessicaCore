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
    if(fread(h,4,3,f)!=3||(h[0]!=0x314c3343&&h[0]!=0x324c3343)||h[1]!=vocab||h[2]<1||h[2]>4096){fclose(f);return 2;}
    p->count=h[2];p->vocab=vocab;
    p->slots=h[0]==0x324c3343?2:1;p->rank=p->slots==2?64:32;
    size_t stride=p->rank*320+p->count*(p->rank+2),n=p->slots*stride;
    p->data=malloc(n*2);
    if(!p->data||fread(p->data,2,n,f)!=n||fgetc(f)!=EOF){fclose(f);language_close(p);return 3;}
    fclose(f);p->bytes=12+n*2;
    for(unsigned slot=0;slot<p->slots;slot++){
        const uint16_t *d=p->data+slot*stride;
        for(unsigned j=0;j<p->rank*320;j++)if(!isfinite(half(d[j])))goto bad;
        const uint16_t *r=d+p->rank*320;unsigned width=p->rank+2;
        for(unsigned i=0;i<p->count;i++,r+=width){
            if(r[0]>=vocab||(i&&r[0]<=*(r-width)))goto bad;
            for(unsigned j=1;j<width;j++)if(!isfinite(half(r[j])))goto bad;
        }
    }
    return 0;
bad:language_close(p);return 4;
}
int language_apply(const C3Language *p,const float *h,float *logits,unsigned slot){
    if(!p->count)return 0;
    if(slot>1)return 2;
    const unsigned rank=p->rank,width=rank+2;
    const uint16_t *d=p->data+(p->slots==2?slot:0)*(rank*320+p->count*width);
    float x[320],z[64],m=0,v=0;
    for(unsigned j=0;j<320;j++)m+=h[j];
    m/=320;
    for(unsigned j=0;j<320;j++){x[j]=h[j]-m;v+=x[j]*x[j];}
    float inv=1.f/sqrtf(v/320+1e-5f);
    for(unsigned j=0;j<320;j++)x[j]*=inv;
    for(unsigned i=0;i<rank;i++){
        float a=0;for(unsigned j=0;j<320;j++)a+=half(d[i*320+j])*x[j];
        z[i]=.5f*a*(1.f+erff(a*.7071067811865475244f));
    }
    const uint16_t *r=d+rank*320;
    for(unsigned i=0;i<p->count;i++,r+=width){
        float a=0;for(unsigned j=0;j<rank;j++)a+=half(r[j+1])*z[j];
        logits[r[0]]+=a+half(r[rank+1]);
        if(!isfinite(logits[r[0]]))return 1;
    }
    return 0;
}
