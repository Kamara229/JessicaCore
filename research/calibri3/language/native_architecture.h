/* Persistent native runtime, assembled from the parity-verified subsystems.
 * Inference only, same V009c bank and S93 route, full-prefix recomputation. */
#ifndef C3_NATIVE_ARCHITECTURE_H
#define C3_NATIVE_ARCHITECTURE_H
#include "native_core.h"
#include "native_tunnel.h"
#include "native_adapters.h"
#include "native_legacy.h"
#include "native_nra_onpath.h"
#define C3_CONTEXT 256
typedef struct {
    C3Bank bank;
    CorePlan core;
    TunnelPlan tunnel;
    AdapterPlan adapters;
    LegacyPlan legacy;
    NraOnpath nra;
    unsigned forwards;
} C3Runtime;
int runtime_open(C3Runtime *r,const char *bank,const char *core,const char *gt,const char *ad,const char *legacy,const char *graph,const char *joint,const char *balance);
int runtime_forward(C3Runtime *r,const uint32_t *ids,size_t t,int parallel,uint32_t top[2]);
void runtime_close(C3Runtime *r);
#endif
