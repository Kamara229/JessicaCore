/* Persistent native runtime, assembled from the parity-verified subsystems.
 * Inference only, same V009c bank and S93 route, full-prefix recomputation. */
#ifndef C3_NATIVE_ARCHITECTURE_H
#define C3_NATIVE_ARCHITECTURE_H
#include "native_core.h"
#include "native_tunnel.h"
#include "native_adapters.h"
#include "native_legacy.h"
#include "native_nra_onpath.h"
#include "native_vocab.h"
#include "native_language_head.h"
#include "native_copy_head.h"
#ifdef C3_PREFIX_CACHE
#include "native_prefix_cache.h"
#ifdef C3_FULL_CACHE
#include "native_upper_cache.h"
#endif
#endif
#ifndef C3_CONTEXT
#define C3_CONTEXT 256
#endif
#if C3_CONTEXT < 256 || C3_CONTEXT > 8192
#error C3_CONTEXT must remain within physical positional capacity
#endif
typedef struct C3RuntimeTag {
    C3Bank bank;
    CorePlan core;
    TunnelPlan tunnel;
    AdapterPlan adapters;
    LegacyPlan legacy;
    NraOnpath nra;
    C3Vocab vocab;
    C3Language language;
    C3Copy copy;
    unsigned forwards;
#ifdef C3_PREFIX_CACHE
    C3PrefixCache prefix;
#ifdef C3_FULL_CACHE
    C3UpperCache upper;
#endif
#endif
} C3Runtime;
int runtime_open(C3Runtime *r,const char *bank,const char *core,const char *gt,const char *ad,const char *legacy,const char *graph,const char *joint,const char *balance);
int runtime_forward(C3Runtime *r,const uint32_t *ids,size_t t,int parallel,uint32_t top[2]);
int runtime_scores(C3Runtime *r,const uint32_t *ids,size_t t,float *first,float *second);
int runtime_features(C3Runtime *r,const uint32_t *ids,size_t t,float *first,float *second,float *hidden);
int runtime_context(C3Runtime *r,const uint32_t *ids,size_t t,float *first,float *second,float *hidden,float *context);
int runtime_late(C3Runtime *r,const uint32_t *ids,size_t t,float *first,float *second,float *hidden,float *late);
int runtime_tail_boundary(C3Runtime *r,const uint32_t *ids,size_t t,float *first,float *second,float *hidden,float *boundary);
int runtime_tail7_boundary(C3Runtime *r,const uint32_t *ids,size_t t,float *first,float *second,float *hidden,float *boundary);
void runtime_close(C3Runtime *r);
#endif
