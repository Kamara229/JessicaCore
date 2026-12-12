/* Optional confidence-gated two-token generation. No change to core or weights. */
#ifndef C3_ADAPTIVE_GENERATION_H
#define C3_ADAPTIVE_GENERATION_H
#include <math.h>
#include <stdint.h>
static inline unsigned adaptive_top(const float *z,unsigned vocab,float *margin){
    unsigned best=0;
    for(unsigned i=1;i<vocab;i++)if(z[i]>z[best])best=i;
    float rival=-INFINITY;
    for(unsigned i=0;i<vocab;i++)if(i!=best&&z[i]>rival)rival=z[i];
    *margin=z[best]-rival;
    return best;
}
#endif
