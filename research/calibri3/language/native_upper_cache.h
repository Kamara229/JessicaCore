/* Upper-layer KV cache: exclude both previous and current NRA-injected
 * final positions from reuse. Stable earlier causal rows remain exact. */
#ifndef C3_UPPER_CACHE_H
#define C3_UPPER_CACHE_H
#include "native_core.h"
typedef struct {
    size_t cap,len;
    float *kv,*final;
    uint64_t reused,computed;
} C3UpperCache;
struct C3RuntimeTag;
int upper_run(struct C3RuntimeTag *r,float *h,float *carry,size_t t,size_t keep);
void upper_close(C3UpperCache *c);
#endif
