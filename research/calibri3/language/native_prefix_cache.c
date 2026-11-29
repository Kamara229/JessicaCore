#include "native_architecture.h"
#ifdef C3_PREFIX_CACHE
#include <stdlib.h>
#include <string.h>
#define EARLY 6
#define KV_ROWS (4*2)
void prefix_close(C3PrefixCache *c){
    free(c->ids);free(c->states);free(c->kv);free(c->carry);
    memset(c,0,sizeof *c);
}
static int reserve(C3PrefixCache *c,size_t t,size_t keep){
    if(t<=c->cap)return 0;
    size_t cap=c->cap?c->cap:32;
    while(cap<t)cap*=2;
    if(cap>C3_CONTEXT)cap=C3_CONTEXT;
    uint32_t *ids=malloc(cap*sizeof(uint32_t));
    float *states=malloc(EARLY*cap*H*sizeof(float)),
          *kv=malloc(EARLY*KV_ROWS*cap*D*sizeof(float)),
          *carry=malloc(cap*GT_RANK*sizeof(float));
    if(!ids||!states||!kv||!carry){free(ids);free(states);free(kv);free(carry);return 1;}
    if(keep){
        memcpy(ids,c->ids,keep*sizeof(uint32_t));
        memcpy(carry,c->carry,keep*GT_RANK*sizeof(float));
        for(unsigned l=0;l<EARLY;l++)
            memcpy(states+l*cap*H,c->states+l*c->cap*H,keep*H*sizeof(float));
        for(unsigned k=0;k<EARLY*KV_ROWS;k++)
            memcpy(kv+k*cap*D,c->kv+k*c->cap*D,keep*D*sizeof(float));
    }
    free(c->ids);free(c->states);free(c->kv);free(c->carry);
    c->ids=ids;c->states=states;c->kv=kv;c->carry=carry;c->cap=cap;
    return 0;
}
int prefix_run(C3Runtime *r,const uint32_t *ids,size_t t,float *h,float *carry){
    C3PrefixCache *c=&r->prefix;
    size_t start=0;
    while(start<t&&start<c->len&&ids[start]==c->ids[start])start++;
    if(start<c->len)c->resets++;
    if(reserve(c,t,start))return 1;
    c->len=0; /* Invalidate on any error, commit only after all six stages. */
    size_t n=t-start;
    for(size_t i=start;i<t;i++)
        if(vocab_row(&r->vocab,&r->bank,r->core.embedding,ids[i],h+i*H))return 2;
    for(unsigned l=0;l<EARLY;l++){
        float *saved=c->states+l*c->cap*H;
        if(n){
            float *suffix=h+start*H;
            if(core_layer_cached(&r->bank,&r->core.layer[l],suffix,n,r->core.epsilon,r->core.theta,start,c->kv+l*KV_ROWS*c->cap*D,c->cap))return 3;
            legacy_donor(&r->legacy,suffix,n,l);
            if(tunnel_layer(&r->tunnel,suffix,carry+start*GT_RANK,n,l))return 4;
            legacy_expand(&r->legacy,suffix,n,l);
            if(l==5)c3_l6(&r->adapters,suffix,n);
            memcpy(saved+start*H,suffix,n*H*sizeof(float));
        }
        if(start)memcpy(h,saved,start*H*sizeof(float));
        /* Saved layer6 is pre-NRA. Always re-run complete graph on new prefix. */
        if(nra_observe(&r->nra,h,t,l))return 5;
    }
    if(start)memcpy(carry,c->carry,start*GT_RANK*sizeof(float));
    if(n)memcpy(c->carry+start*GT_RANK,carry+start*GT_RANK,n*GT_RANK*sizeof(float));
    memcpy(c->ids,ids,t*sizeof(uint32_t));c->len=t;
    c->reused+=start;c->computed+=n;
    return 0;
}
#endif
