/* Training-only audit helper for real pre-NRA states. */
#ifndef C3_EARLY_AUDIT_H
#define C3_EARLY_AUDIT_H
#include "native_architecture.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static inline int early_audit_write(C3Runtime *r,size_t t,FILE *out,int joint){
#ifdef C3_PREFIX_CACHE
    if(r->prefix.len!=t)return 1;
    float *a=malloc(12*t*H*sizeof(float));if(!a)return 2;
    for(unsigned l=0;l<6;l++)memcpy(a+l*t*H,r->prefix.states+l*r->prefix.cap*H,t*H*sizeof(float));
    nra_project(&r->nra.projector,a,a,t);
    int rc=fwrite(a,4,12*t*H,out)!=12*t*H;
    if(rc||!joint){free(a);return rc;}
    float *g=malloc(38*t*sizeof(float));if(!g){free(a);return 4;}
    NraJointOutput z;
    rc=nra_graph(&r->nra.graph,a,t,g,g+6*t,g+14*t,g+30*t);
    if(!rc)rc=fwrite(g,4,38*t,out)!=38*t;
    if(!rc)rc=nra_joint(&r->nra.graph,&r->nra.joint,a,t,g,&z);
    if(!rc)rc=fwrite(g,4,38*t,out)!=38*t||fwrite(&z,sizeof z,1,out)!=1;
    if(!rc)rc=fwrite(r->nra.applied,4,H,out)!=H;
    free(g);free(a);return rc;
#else
    return 3;
#endif
}
#endif
