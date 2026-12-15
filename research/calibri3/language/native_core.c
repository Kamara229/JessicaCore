#include "native_core.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
void core_norm(float *out,const float *in,const float *w,size_t t,float eps){
    for(size_t p=0;p<t;p++){
        const float *x=in+p*H;float *y=out+p*H;float sum=0;
        for(unsigned j=0;j<H;j++)sum+=x[j]*x[j];
        float a=1.f/sqrtf(sum/H+eps);
        for(unsigned j=0;j<H;j++)y[j]=(x[j]*a)*w[j];
    }
}
static void rope(float *x,size_t pos,unsigned heads,float theta){
    for(unsigned j=0;j<D/2;j++){
        float angle=(float)pos/powf(theta,(float)(2*j)/D);
        float c=cosf(angle),s=sinf(angle);
        for(unsigned a=0;a<heads;a++){
            float *v=x+a*D;float u=v[j],w=v[j+D/2];
            v[j]=u*c-w*s;v[j+D/2]=w*c+u*s;
        }
    }
}
static int attention(C3Bank *b,const uint32_t *ids,const float *x,float *out,size_t t,float theta){
    float *q=malloc(t*H*sizeof(float)),*k=malloc(t*D*sizeof(float)),*v=malloc(t*D*sizeof(float)),
          *scores=malloc(t*sizeof(float));float z[H];
    int rc=1;if(!q||!k||!v||!scores)goto done;
    #ifdef C3_BATCH
    if(c3_linear_many(b,ids[0],x,q,H,H,t)||
       c3_linear_many(b,ids[1],x,k,H,D,t)||
       c3_linear_many(b,ids[2],x,v,H,D,t))goto done;
    for(size_t p=0;p<t;p++){
        rope(q+p*H,p,H/D,theta);rope(k+p*D,p,1,theta);
    }
    #else
    for(size_t p=0;p<t;p++){
        if(c3_linear(b,ids[0],x+p*H,q+p*H,H,H)||
           c3_linear(b,ids[1],x+p*H,k+p*D,H,D)||
           c3_linear(b,ids[2],x+p*H,v+p*D,H,D))goto done;
        rope(q+p*H,p,H/D,theta);rope(k+p*D,p,1,theta);
    }
    #endif
    for(size_t p=0;p<t;p++){
        for(unsigned a=0;a<H/D;a++){
            const float *query=q+p*H+a*D;float mx=-INFINITY;
            for(size_t j=0;j<=p;j++){
                float s=0;for(unsigned d=0;d<D;d++)s+=query[d]*k[j*D+d];
                scores[j]=s/sqrtf(D);if(scores[j]>mx)mx=scores[j];
            }
            float sum=0;for(size_t j=0;j<=p;j++){scores[j]=expf(scores[j]-mx);sum+=scores[j];}
            for(unsigned d=0;d<D;d++){
                float value=0;for(size_t j=0;j<=p;j++)value+=(scores[j]/sum)*v[j*D+d];
                z[a*D+d]=value;
            }
        }
        #ifdef C3_BATCH
        /* The query for this position is no longer needed; reuse its row. */
        memcpy(q+p*H,z,H*sizeof(float));
        #else
        if(c3_linear(b,ids[3],z,out+p*H,H,H))goto done;
        #endif
    }
    #ifdef C3_BATCH
    if(c3_linear_many(b,ids[3],q,out,H,H,t))goto done;
    #endif
    rc=0;
done:free(q);free(k);free(v);free(scores);return rc;
}
static int ffn(C3Bank *b,const uint32_t *ids,const float *x,float *out,size_t t,float *trace){
    #ifdef C3_BATCH
    float *gate=malloc(8*FF*sizeof(float)),*up=malloc(8*FF*sizeof(float));
    int rc=1;
    if(!gate||!up)goto finish;
    for(size_t p=0;p<t;p+=8){
        size_t n=t-p<8?t-p:8;
        if(c3_linear_many(b,ids[0],x+p*H,gate,H,FF,n)||
           c3_linear_many(b,ids[1],x+p*H,up,H,FF,n))goto finish;
        for(size_t j=0;j<n*FF;j++)gate[j]=(gate[j]/(1.f+expf(-gate[j])))*up[j];
        if(trace&&p+n==t)memcpy(trace,gate+(n-1)*FF,FF*sizeof(float));
        if(c3_linear_many(b,ids[2],gate,out+p*H,FF,H,n))goto finish;
    }
    rc=0;
finish:free(gate);free(up);return rc;
    #else
    float gate[FF],up[FF];
    for(size_t p=0;p<t;p++){
        if(c3_linear(b,ids[0],x+p*H,gate,H,FF)||c3_linear(b,ids[1],x+p*H,up,H,FF))return 1;
        for(unsigned j=0;j<FF;j++)gate[j]=(gate[j]/(1.f+expf(-gate[j])))*up[j];
        if(trace&&p+1==t)memcpy(trace,gate,FF*sizeof(float));
        if(c3_linear(b,ids[2],gate,out+p*H,FF,H))return 2;
    }return 0;
    #endif
}
int core_layer_trace(C3Bank *b,const CoreLayer *p,float *h,size_t t,float eps,float theta,float *trace){
    size_t n=t*H;float *x=malloc(n*sizeof(float)),*parts=malloc(4*n*sizeof(float));
    int rc=1;if(!x||!parts)goto done;
    core_norm(x,h,p->norm1,t,eps);
    for(unsigned j=0;j<4;j++)if(attention(b,p->att[j],x,parts+j*n,t,theta))goto done;
    for(size_t i=0;i<n;i++)h[i]+=0.25f*((parts[i]+parts[3*n+i])+(parts[n+i]+parts[2*n+i]));
    if(trace)memcpy(trace,h+(t-1)*H,H*sizeof(float));
    core_norm(x,h,p->norm2,t,eps);
    /* Preserve original sum grouping using a, f and d+e; reuse four buffers. */
    float *a=parts,*bb=parts+n,*c=parts+2*n,*de=parts+3*n;
    if(ffn(b,p->ff[0],x,a,t,trace?trace+H+0*FF:NULL)||ffn(b,p->ff[1],x,bb,t,trace?trace+H+1*FF:NULL)||ffn(b,p->ff[2],x,c,t,trace?trace+H+2*FF:NULL)||ffn(b,p->ff[3],x,de,t,trace?trace+H+3*FF:NULL))goto done;
    /* h still holds residual; use bounded extra temporary for e/f. */
    float *tmp=malloc(n*sizeof(float));if(!tmp)goto done;
    if(ffn(b,p->ff[4],x,tmp,t,trace?trace+H+4*FF:NULL)){free(tmp);goto done;}
    for(size_t i=0;i<n;i++)de[i]+=tmp[i];
    if(ffn(b,p->ff[5],x,tmp,t,trace?trace+H+5*FF:NULL)){free(tmp);goto done;}
    for(size_t i=0;i<n;i++)h[i]+=((0.25f*(a[i]+tmp[i])+0.25f*bb[i])+0.125f*c[i])+0.0625f*de[i];
    free(tmp);rc=0;
done:free(x);free(parts);return rc;
}

int core_layer(C3Bank *b,const CoreLayer *p,float *h,size_t t,float eps,float theta){return core_layer_trace(b,p,h,t,eps,theta,NULL);}

#ifdef C3_PREFIX_CACHE
/* Identical accumulation order, recompute only new query positions. */
static int attention_cached(C3Bank *b,const uint32_t *ids,const float *x,float *out,size_t t,float theta,size_t start,float *keys,float *values){
    float *q=malloc(t*H*sizeof(float)),*k=keys+start*D,*v=values+start*D,
          *scores=malloc((start+t)*sizeof(float));float z[H];
    int rc=1;if(!q||!k||!v||!scores)goto done;
    #ifdef C3_BATCH
    if(c3_linear_many(b,ids[0],x,q,H,H,t)||
       c3_linear_many(b,ids[1],x,k,H,D,t)||
       c3_linear_many(b,ids[2],x,v,H,D,t))goto done;
    for(size_t p=0;p<t;p++){
        rope(q+p*H,start+p,H/D,theta);rope(k+p*D,start+p,1,theta);
    }
    #else
    for(size_t p=0;p<t;p++){
        if(c3_linear(b,ids[0],x+p*H,q+p*H,H,H)||
           c3_linear(b,ids[1],x+p*H,k+p*D,H,D)||
           c3_linear(b,ids[2],x+p*H,v+p*D,H,D))goto done;
        rope(q+p*H,start+p,H/D,theta);rope(k+p*D,start+p,1,theta);
    }
    #endif
    for(size_t p=0;p<t;p++){
        for(unsigned a=0;a<H/D;a++){
            const float *query=q+p*H+a*D;float mx=-INFINITY;
            for(size_t j=0;j<=start+p;j++){
                float s=0;for(unsigned d=0;d<D;d++)s+=query[d]*keys[j*D+d];
                scores[j]=s/sqrtf(D);if(scores[j]>mx)mx=scores[j];
            }
            float sum=0;for(size_t j=0;j<=start+p;j++){scores[j]=expf(scores[j]-mx);sum+=scores[j];}
            for(unsigned d=0;d<D;d++){
                float value=0;for(size_t j=0;j<=start+p;j++)value+=(scores[j]/sum)*values[j*D+d];
                z[a*D+d]=value;
            }
        }
        #ifdef C3_BATCH
        /* The query for this position is no longer needed; reuse its row. */
        memcpy(q+p*H,z,H*sizeof(float));
        #else
        if(c3_linear(b,ids[3],z,out+p*H,H,H))goto done;
        #endif
    }
    #ifdef C3_BATCH
    if(c3_linear_many(b,ids[3],q,out,H,H,t))goto done;
    #endif
    rc=0;
done:free(q);free(scores);return rc;
}
int core_layer_cached(C3Bank *b,const CoreLayer *p,float *h,size_t t,float eps,float theta,size_t start,float *kv,size_t cap){
    if(!t||start+t>cap||!kv)return 1;
    float *trace=NULL;
    size_t n=t*H;float *x=malloc(n*sizeof(float)),*parts=malloc(4*n*sizeof(float));
    int rc=1;if(!x||!parts)goto done;
    core_norm(x,h,p->norm1,t,eps);
    for(unsigned j=0;j<4;j++)if(attention_cached(b,p->att[j],x,parts+j*n,t,theta,start,kv+(2*j)*cap*D,kv+(2*j+1)*cap*D))goto done;
    for(size_t i=0;i<n;i++)h[i]+=0.25f*((parts[i]+parts[3*n+i])+(parts[n+i]+parts[2*n+i]));
    if(trace)memcpy(trace,h+(t-1)*H,H*sizeof(float));
    core_norm(x,h,p->norm2,t,eps);
    /* Preserve original sum grouping using a, f and d+e; reuse four buffers. */
    float *a=parts,*bb=parts+n,*c=parts+2*n,*de=parts+3*n;
    if(ffn(b,p->ff[0],x,a,t,trace?trace+H+0*FF:NULL)||ffn(b,p->ff[1],x,bb,t,trace?trace+H+1*FF:NULL)||ffn(b,p->ff[2],x,c,t,trace?trace+H+2*FF:NULL)||ffn(b,p->ff[3],x,de,t,trace?trace+H+3*FF:NULL))goto done;
    /* h still holds residual; use bounded extra temporary for e/f. */
    float *tmp=malloc(n*sizeof(float));if(!tmp)goto done;
    if(ffn(b,p->ff[4],x,tmp,t,trace?trace+H+4*FF:NULL)){free(tmp);goto done;}
    for(size_t i=0;i<n;i++)de[i]+=tmp[i];
    if(ffn(b,p->ff[5],x,tmp,t,trace?trace+H+5*FF:NULL)){free(tmp);goto done;}
    for(size_t i=0;i<n;i++)h[i]+=((0.25f*(a[i]+tmp[i])+0.25f*bb[i])+0.125f*c[i])+0.0625f*de[i];
    free(tmp);rc=0;
done:free(x);free(parts);return rc;
}

#endif
