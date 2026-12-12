#include "native_nra_onpath.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int read_exact(const char *path,void *a,size_t n,void *b,size_t m){
    FILE *f=fopen(path,"rb");if(!f)return 1;
    int err=fread(a,1,n,f)!=n||(m&&fread(b,1,m,f)!=m)||fgetc(f)!=EOF;
    fclose(f);return err;
}
int nra_open(NraOnpath *p,const char *graph,const char *joint,const char *balance){
    memset(p,0,sizeof *p);
    if(read_exact(graph,&p->projector,sizeof p->projector,&p->graph,sizeof p->graph)||
       read_exact(joint,&p->joint,sizeof p->joint,0,0)||
       read_exact(balance,&p->balance,sizeof p->balance,0,0)||!isfinite(p->balance))return 1;
#ifdef CALIBRI_A9_ROLE_CONTRAST
    const char *role=getenv("C3_A9_ROLE_PLAN");
    if(role&&*role){
        if(read_exact(role,p->role_logits,sizeof p->role_logits,0,0))return 1;
        for(unsigned j=0;j<8;j++)if(!isfinite(p->role_logits[j]))return 1;
        p->role_enabled=1;
    }
#endif
#ifdef CALIBRI_A910_INDEPENDENT_ROLES
    const char *independent=getenv("C3_A910_ROLE_PLAN");
    if(independent&&*independent){
        if(read_exact(independent,&p->independent,sizeof p->independent,0,0))return 1;
        for(unsigned j=0;j<32*320;j++)if(!isfinite(p->independent.basis[j]))return 1;
        for(unsigned j=0;j<8*32;j++)if(!isfinite(p->independent.query[j]))return 1;
        for(unsigned j=0;j<8;j++)if(!isfinite(p->independent.gain[j]))return 1;
        p->independent_enabled=1;
#ifdef CALIBRI_A9_ROLE_CONTRAST
        if(p->role_enabled)return 1;
#endif
    }
#endif
    return 0;
}
void nra_close(NraOnpath *p){free(p->hidden);p->hidden=NULL;}
int nra_observe(NraOnpath *p,float *h,size_t t,unsigned layer){
    if(layer>=6)return p->called==1?0:1;
    if(t<2||t>8192||layer!=p->captured||p->called)return 2;
    if(!layer){
        p->tokens=t;p->hidden=malloc(12*t*320*sizeof(float));
        if(!p->hidden)return 3;
    }
    if(t!=p->tokens||!p->hidden)return 4;
    memcpy(p->hidden+layer*t*320,h,t*320*sizeof(float));p->captured++;
    if(layer<5)return 0;
    float *graph=malloc(38*t*sizeof(float));if(!graph)return 5;
    NraJointOutput z;
    nra_project(&p->projector,p->hidden,p->hidden,t);
    int rc=nra_graph(&p->graph,p->hidden,t,graph,graph+6*t,graph+14*t,graph+30*t);
    if(!rc){
#ifdef CALIBRI_A910_INDEPENDENT_ROLES
        if(p->independent_enabled)rc=nra_joint_a910(&p->graph,&p->joint,p->hidden,t,graph,&z,&p->independent);
        else
#endif
#ifdef CALIBRI_A9_ROLE_CONTRAST
        if(p->role_enabled)rc=nra_joint_a9(&p->graph,&p->joint,p->hidden,t,graph,&z,p->role_logits);
        else
#endif
        rc=nra_joint(&p->graph,&p->joint,p->hidden,t,graph,&z);
    }
    free(graph);nra_close(p);if(rc)return 6;
    float *last=h+(t-1)*320,hs=0,ds=0;
    for(unsigned j=0;j<320;j++){hs+=last[j]*last[j];ds+=z.delta[j]*z.delta[j];}
    float budget=.5f/(1.f+expf(-p->balance));
    float limit=budget*fmaxf(sqrtf(hs),1e-6f);
    float gain=limit/(limit+sqrtf(ds)+1e-6f);
    for(unsigned j=0;j<320;j++){p->raw[j]=z.delta[j];p->applied[j]=gain*z.delta[j];last[j]+=p->applied[j];}
    p->called++;
    return 0;
}
