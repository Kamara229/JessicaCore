#include "native_architecture.h"
#ifdef C3_FULL_CACHE
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define UPPER 6
#define KV_ROWS 8
void upper_close(C3UpperCache *c){
    free(c->kv);free(c->final);memset(c,0,sizeof *c);
}
static int reserve(C3UpperCache *c,size_t t,size_t keep){
    if(t<=c->cap)return 0;
    size_t cap=c->cap?c->cap:32;
    while(cap<t)cap*=2;
    if(cap>C3_CONTEXT)cap=C3_CONTEXT;
    float *kv=malloc(UPPER*KV_ROWS*cap*D*sizeof(float)),*final=malloc(cap*H*sizeof(float));
    if(!kv||!final){free(kv);free(final);return 1;}
    if(keep){
        memcpy(final,c->final,keep*H*sizeof(float));
        for(unsigned k=0;k<UPPER*KV_ROWS;k++)
            memcpy(kv+k*cap*D,c->kv+k*c->cap*D,keep*D*sizeof(float));
    }
    free(c->kv);free(c->final);
    c->kv=kv;c->final=final;c->cap=cap;return 0;
}
int upper_run(C3Runtime *r,float *h,float *carry,size_t t,size_t keep){
    C3UpperCache *c=&r->upper;
    if(keep>=t||keep>c->len)return 1;
    if(reserve(c,t,keep))return 2;
    c->len=0;
    size_t n=t-keep;
    float *suffix=h+keep*H,*z=carry+keep*GT_RANK;
    for(unsigned l=6;l<NL;l++){
        if(core_layer_cached(&r->bank,&r->core.layer[l],suffix,n,r->core.epsilon,r->core.theta,keep,c->kv+(l-6)*KV_ROWS*c->cap*D,c->cap))return 3;
        legacy_donor(&r->legacy,suffix,n,l);
        if(tunnel_layer(&r->tunnel,suffix,z,n,l))return 4;
        legacy_expand(&r->legacy,suffix,n,l);
        if(nra_observe(&r->nra,suffix,n,l))return 5;
        for(size_t j=0;j<n*H;j++)if(!isfinite(suffix[j]))return 6;
    }
    if(keep)memcpy(h,c->final,keep*H*sizeof(float));
    memcpy(c->final+keep*H,suffix,n*H*sizeof(float));
    c->len=t;c->reused+=keep;c->computed+=n;
    return 0;
}
#endif
