/* Exact prefix cache only before the last-position NRA injection.
 * L7-L12 are recomputed: a previous final token loses its old NRA delta
 * on extension. Cache is runtime-local and bound to immutable loaded plans. */
#ifndef C3_PREFIX_CACHE_H
#define C3_PREFIX_CACHE_H
#include "native_core.h"
typedef struct {
    size_t cap,len;
    uint32_t *ids;
    float *states,*kv,*carry;
    uint64_t reused,computed,resets;
} C3PrefixCache;
struct C3RuntimeTag;
int prefix_run(struct C3RuntimeTag *r,const uint32_t *ids,size_t t,float *h,float *carry);
void prefix_close(C3PrefixCache *c);
#endif
