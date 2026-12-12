#include "native_architecture.h"
#include "native_tail_boundary.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int load_exact(const char *path,void *p,size_t n){
    FILE *f=fopen(path,"rb");if(!f)return 1;
    int rc=fread(p,1,n,f)!=n||fgetc(f)!=EOF;
    fclose(f);return rc;
}
int runtime_open(C3Runtime *r,const char *bank,const char *core,const char *gt,const char *ad,const char *legacy,const char *graph,const char *joint,const char *balance){
    memset(r,0,sizeof *r);
    if(c3_open(&r->bank,bank))return 1;
    if(load_exact(core,&r->core,sizeof r->core)||
       load_exact(gt,&r->tunnel,sizeof r->tunnel)||
       load_exact(ad,&r->adapters,sizeof r->adapters)||
       load_exact(legacy,&r->legacy,sizeof r->legacy)||
       nra_open(&r->nra,graph,joint,balance)){
        runtime_close(r);return 2;
    }
    if(r->core.embedding>=409||r->core.epsilon<=0||r->core.theta!=100000.f){
        runtime_close(r);return 3;
    }
    return 0;
}
void runtime_close(C3Runtime *r){
#ifdef C3_PREFIX_CACHE
    prefix_close(&r->prefix);
#ifdef C3_FULL_CACHE
    upper_close(&r->upper);
#endif
#endif
nra_close(&r->nra);c3_close(&r->bank);vocab_close(&r->vocab);language_close(&r->language);copy_close(&r->copy);}
static int readout(C3Runtime *r,const float *h,float *logits,uint32_t *top,unsigned slot,const uint32_t *ids,const float *context,size_t t){
    if(c3_linear(&r->bank,r->core.embedding,h,logits,H,C3_VOCAB))return 1;
    c3_head(&r->adapters,h,logits);
    if(vocab_scores(&r->vocab,&r->bank,r->core.embedding,h,logits+C3_VOCAB))return 3;
    if(language_apply(&r->language,h,logits,slot))return 4;
    if(copy_apply(&r->copy,ids,context,t,h,logits,slot))return 5;
    *top=0;
    for(unsigned j=0;j<C3_VOCAB+r->vocab.count;j++){
        if(!isfinite(logits[j]))return 2;
        if(logits[j]>logits[*top])*top=j;
    }
    return 0;
}
static int forward(C3Runtime *r,const uint32_t *ids,size_t t,int parallel,uint32_t top[2],float *first,float *second_scores,float *hidden,float *context,float *late,float *boundary,unsigned boundary_layer){
    if(t<2||t>C3_CONTEXT||r->nra.hidden)return 1;
    r->nra.captured=r->nra.called=0;r->nra.tokens=0;
    float *h=malloc(t*H*sizeof(float)),*carry=calloc(t*GT_RANK,sizeof(float)),
          *logits=malloc((C3_VOCAB+r->vocab.count)*sizeof(float));
    int rc=2;if(!h||!carry||!logits)goto done;
    unsigned first_layer=0;
#ifdef C3_PREFIX_CACHE
#ifdef C3_FULL_CACHE
    size_t keep=0,old=r->prefix.len;
    if(old&&r->upper.len==old){
        /* Neither previous nor current last token has stable NRA injection. */
        while(keep+1<old&&keep+1<t&&r->prefix.ids[keep]==ids[keep])keep++;
    }
#endif
    if(prefix_run(r,ids,t,h,carry))goto done;
    first_layer=6;
#ifdef C3_FULL_CACHE
    if(!late&&!boundary){
        if(upper_run(r,h,carry,t,keep))goto done;
        first_layer=NL;
    }else r->upper.len=0;
#endif
#else
    for(size_t i=0;i<t;i++)if(vocab_row(&r->vocab,&r->bank,r->core.embedding,ids[i],h+i*H))goto done;
#endif
    for(unsigned l=first_layer;l<NL;l++){
        if(l==boundary_layer&&boundary){memcpy(boundary,h,t*H*sizeof(float));memcpy(boundary+t*H,carry,t*GT_RANK*sizeof(float));}
        if(l==11&&late){
            memcpy(late+H+6*FF,carry+(t-1)*GT_RANK,GT_RANK*sizeof(float));
            if(core_layer_trace(&r->bank,&r->core.layer[l],h,t,r->core.epsilon,r->core.theta,late))goto done;
        }else if(core_layer(&r->bank,&r->core.layer[l],h,t,r->core.epsilon,r->core.theta))goto done;
        legacy_donor(&r->legacy,h,t,l);
        if(tunnel_layer(&r->tunnel,h,carry,t,l))goto done;
        legacy_expand(&r->legacy,h,t,l);
        if(l==5)c3_l6(&r->adapters,h,t);
        if(nra_observe(&r->nra,h,t,l))goto done;
        for(size_t j=0;j<t*H;j++)if(!isfinite(h[j]))goto done;
    }
    if(r->nra.called!=1||r->nra.captured!=6||r->nra.hidden)goto done;
    if(boundary&&tail_boundary_verify(r,boundary,t,h,carry,boundary_layer))goto done;
    float last[H];core_norm(last,h+(t-1)*H,r->core.final_norm,1,r->core.epsilon);
    if(context||r->copy.data){
        core_norm(h,h,r->core.final_norm,t,r->core.epsilon);
        if(context)memcpy(context,h,t*H*sizeof(float));
    }
    if(hidden)memcpy(hidden,last,H*sizeof(float));
    if(readout(r,last,logits,top,0,ids,h,t))goto done;
    if(first)memcpy(first,logits,(C3_VOCAB+r->vocab.count)*sizeof(float));
    if(parallel){float second[H];c3_slot(&r->adapters,last,second);
        if(hidden)memcpy(hidden+H,second,H*sizeof(float));
        if(readout(r,second,logits,top+1,1,ids,h,t))goto done;
        if(second_scores)memcpy(second_scores,logits,(C3_VOCAB+r->vocab.count)*sizeof(float));}
    r->forwards++;rc=0;
done:free(h);free(carry);free(logits);nra_close(&r->nra);
#ifdef C3_PREFIX_CACHE
    if(rc)r->prefix.len=0;
#ifdef C3_FULL_CACHE
    if(rc)r->upper.len=0;
#endif
#endif
    return rc;
}

int runtime_forward(C3Runtime *r,const uint32_t *ids,size_t t,int parallel,uint32_t top[2]){return forward(r,ids,t,parallel,top,0,0,0,0,0,0,10);}
int runtime_scores(C3Runtime *r,const uint32_t *ids,size_t t,float *first,float *second){uint32_t top[2];return forward(r,ids,t,1,top,first,second,0,0,0,0,10);}

int runtime_features(C3Runtime *r,const uint32_t *ids,size_t t,float *first,float *second,float *hidden){uint32_t top[2];return forward(r,ids,t,1,top,first,second,hidden,0,0,0,10);}

int runtime_context(C3Runtime *r,const uint32_t *ids,size_t t,float *first,float *second,float *hidden,float *context){uint32_t top[2];return forward(r,ids,t,1,top,first,second,hidden,context,0,0,10);}

int runtime_late(C3Runtime *r,const uint32_t *ids,size_t t,float *first,float *second,float *hidden,float *late){uint32_t top[2];return forward(r,ids,t,1,top,first,second,hidden,0,late,0,10);}

int runtime_tail_boundary(C3Runtime *r,const uint32_t *ids,size_t t,float *first,float *second,float *hidden,float *boundary){uint32_t top[2];return forward(r,ids,t,1,top,first,second,hidden,0,0,boundary,10);}

int runtime_tail7_boundary(C3Runtime *r,const uint32_t *ids,size_t t,float *first,float *second,float *hidden,float *boundary){uint32_t top[2];return forward(r,ids,t,1,top,first,second,hidden,0,0,boundary,6);}
