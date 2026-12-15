/* Offline upper-tail training boundary replay. Full sequence is required:
 * L11 changes every position subsequently consumed by L12 causal attention.
 * This helper never updates weights and never runs on the default text path. */
#ifndef C3_TAIL_BOUNDARY_H
#define C3_TAIL_BOUNDARY_H
#include "native_architecture.h"
#include <stdlib.h>
#include <string.h>
static inline int tail_boundary_verify(C3Runtime *r,const float *boundary,size_t t,const float *expected,const float *expected_carry,unsigned start){
    float *h=malloc(t*H*sizeof(float)),*carry=malloc(t*GT_RANK*sizeof(float));
    int rc=1;if(!h||!carry)goto done;
    memcpy(h,boundary,t*H*sizeof(float));
    memcpy(carry,boundary+t*H,t*GT_RANK*sizeof(float));
    if(start<6||start>10)goto done;
    for(unsigned l=start;l<12;l++){
        if(core_layer(&r->bank,&r->core.layer[l],h,t,r->core.epsilon,r->core.theta))goto done;
        legacy_donor(&r->legacy,h,t,l);
        if(tunnel_layer(&r->tunnel,h,carry,t,l))goto done;
        legacy_expand(&r->legacy,h,t,l);
    }
    rc=memcmp(h,expected,t*H*sizeof(float))||memcmp(carry,expected_carry,t*GT_RANK*sizeof(float));
done:free(h);free(carry);return rc;
}
#endif
