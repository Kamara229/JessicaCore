#include "native_nra_structured.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef CALIBRI_A9_ROLE_CONTRAST
#include "native_a9_role_contrast.h"
#endif
static float dot(const float *a,const float *b,size_t n){
    float z=0;for(size_t i=0;i<n;i++)z+=a[i]*b[i];return z;
}
static void norm(const NraStructuredPlan *p,const float *h,float *x){
    float m=0,v=0;for(unsigned j=0;j<320;j++)m+=h[j];m/=320;
    for(unsigned j=0;j<320;j++){x[j]=h[j]-m;v+=x[j]*x[j];}
    float s=1.f/sqrtf(v/320+1e-5f);
    for(unsigned j=0;j<320;j++)x[j]=(x[j]*s)*p->norm_w[j]+p->norm_b[j];
}
static void extra(const float *down,const float *up,const float *x,float *y,size_t ni,size_t no){
    float z[16],v[320];nra_linear(down,0,x,z,ni,16);
    for(unsigned i=0;i<16;i++)z[i]=nra_gelu(z[i]);
    nra_linear(up,0,z,v,16,no);
    for(size_t j=0;j<no;j++)y[j]+=v[j];
}
static int structured_impl(const NraStructuredPlan *p,const float *h,size_t t,const float *states,const float *minis,const float *memory,const float *arcs,float *delta,const float *role_logits,const A910RolePlan *roles){
    if(t<2||t>8192)return 1;
    float *buf=calloc(t*35,sizeof(float));if(!buf)return 2;
    float *values=buf,*prior=values+t*32,*score=prior+t,*work=score+t;
    float rm[8],q[32],x[320],k[32],z[32],sem[32],f[30];
    memcpy(rm,p->role_mix,sizeof rm);nra_softmax(rm,8);
    for(unsigned r=0;r<8;r++){
        memcpy(work,arcs+r*t,t*4);nra_softmax(work,t);
        for(size_t i=0;i<t;i++)prior[i]+=rm[r]*work[i];
    }
    norm(p,h+(t-1)*320,x);nra_linear(p->query,0,x,q,320,32);
    for(size_t i=0;i<t;i++){
        norm(p,h+i*320,x);nra_linear(p->key,0,x,k,320,32);
        nra_linear(p->value,0,x,values+i*32,320,32);
        score[i]=dot(q,k,32)/sqrtf(32.f)+.5f*logf(fmaxf(prior[i],1e-8f));
    }
    float contrast[32]={0};
#ifdef CALIBRI_A910_INDEPENDENT_ROLES
    if(roles){
        if(role_logits){free(buf);return 3;}
        int active=0;for(unsigned r=0;r<8;r++){if(!isfinite(roles->gain[r])){free(buf);return 3;}active|=roles->gain[r]!=0.f;}
        if(active){
            float *features=malloc(t*320*sizeof(float));if(!features){free(buf);return 2;}
            for(size_t i=0;i<t;i++)norm(p,h+i*320,features+i*320);
            int rc=a910_independent_roles(features,values,arcs,t,roles->basis,roles->query,roles->gain,contrast);
            free(features);if(rc){free(buf);return 3;}
        }
    }
#else
    if(roles){free(buf);return 3;}
#endif
#ifdef CALIBRI_A9_ROLE_CONTRAST
    if(role_logits){
        /* Recompute content scores without the mixed role prior. */
        for(size_t i=0;i<t;i++){
            norm(p,h+i*320,x);nra_linear(p->key,0,x,k,320,32);
            work[i]=dot(q,k,32)/sqrtf(32.f);
        }
        if(a9_role_contrast(values,work,arcs,t,role_logits,contrast)){free(buf);return 3;}
    }
#else
    if(role_logits){free(buf);return 3;}
#endif
    nra_softmax(score,t);
    memcpy(f,states+(t-1)*6,6*4);nra_softmax(f,6);
    for(unsigned j=0;j<8;j++)f[6+j]=1.f/(1.f+expf(-minis[(t-1)*8+j]));
    memcpy(f+14,memory+(t-1)*16,16*4);
    nra_linear(p->semantic,0,f,sem,30,32);
    for(unsigned b=0;b<2;b++)extra(p->sem_down[b],p->sem_up[b],f,sem,30,32);
    for(unsigned j=0;j<32;j++){
        float s=0;for(size_t i=0;i<t;i++)s+=score[i]*values[i*32+j];
        z[j]=nra_gelu((role_logits || roles) ? (s+sem[j])+contrast[j] : s+sem[j]);
    }
    nra_linear(p->fuse,0,z,delta,32,320);
    for(unsigned b=0;b<2;b++)extra(p->bind_down[b],p->bind_up[b],z,delta,32,320);
    free(buf);return 0;
}
int nra_structured(const NraStructuredPlan *p,const float *h,size_t t,const float *states,const float *minis,const float *memory,const float *arcs,float *delta){
    return structured_impl(p,h,t,states,minis,memory,arcs,delta,NULL,NULL);
}
#ifdef CALIBRI_A9_ROLE_CONTRAST
int nra_structured_a9(const NraStructuredPlan *p,const float *h,size_t t,const float *states,const float *minis,const float *memory,const float *arcs,float *delta,const float *role_logits){
    return structured_impl(p,h,t,states,minis,memory,arcs,delta,role_logits,NULL);
}
#endif
#ifdef CALIBRI_A910_INDEPENDENT_ROLES
int nra_structured_a910(const NraStructuredPlan *p,const float *h,size_t t,const float *states,const float *minis,const float *memory,const float *arcs,float *delta,const A910RolePlan *roles){
    return structured_impl(p,h,t,states,minis,memory,arcs,delta,NULL,roles);
}
#endif
void nra_grow(const NraStructuredPlan *p,float *h,size_t t){
    for(unsigned l=0;l<12;l++)for(size_t i=0;i<t;i++){
        float *x=h+(l*t+i)*320,z[4];
        for(unsigned r=0;r<4;r++){float s=0;for(unsigned j=0;j<320;j++)s+=x[j]*p->core_down[l][j*4+r];z[r]=nra_gelu(s);}
        for(unsigned j=0;j<320;j++){float s=0;for(unsigned r=0;r<4;r++)s+=z[r]*p->core_up[l][r*320+j];x[j]+=s;}
    }
}
int nra_relational(const NraStructuredPlan *p,const float *states,const float *arcs,size_t t,float *rel){
    float *buf=malloc(t*7*4);if(!buf)return 1;
    float *probs=buf,*w=probs+t*6;
    memcpy(probs,states,t*6*4);
    for(size_t i=0;i<t;i++)nra_softmax(probs+i*6,6);
    memcpy(rel,states+(t-1)*6,6*4);
    for(unsigned r=0;r<8;r++){
        memcpy(w,arcs+r*t,t*4);nra_softmax(w,t);
        for(unsigned j=0;j<6;j++){
            float s=0;for(size_t i=0;i<t;i++)s+=w[i]*probs[i*6+j];
            rel[j]+=tanhf(p->reason_gate[r])*(s-probs[(t-1)*6+j]);
        }
    }
    free(buf);return 0;
}
