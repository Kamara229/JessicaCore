/* Training-only audit helper for real pre-NRA states. */
#ifndef C3_EARLY_AUDIT_H
#define C3_EARLY_AUDIT_H
#include "native_architecture.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static inline int early_audit_write(C3Runtime *r,size_t t,FILE *out){
#ifdef C3_PREFIX_CACHE
    if(r->prefix.len!=t)return 1;
    float *a=malloc(12*t*H*sizeof(float));if(!a)return 2;
    for(unsigned l=0;l<6;l++)memcpy(a+l*t*H,r->prefix.states+l*r->prefix.cap*H,t*H*sizeof(float));
    nra_project(&r->nra.projector,a,a,t);
    int rc=fwrite(a,4,12*t*H,out)!=12*t*H;
    free(a);return rc;
#else
    return 3;
#endif
}
#endif
