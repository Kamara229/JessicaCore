/* Exact S126 shared rank32 recurrence, on the existing physical V009c weights.
 * No token history beyond the per-position rank32 carry, no new learned fields.
 * Other historical GT donor/route hooks are not included in this module. */
#ifndef C3_NATIVE_TUNNEL_H
#define C3_NATIVE_TUNNEL_H
#include "native_core.h"
#define GT_RANK 32
typedef struct {
    float encoder[GT_RANK*H],decoder[H*GT_RANK],gates[NL],mix_logits[NL];
} TunnelPlan;
int tunnel_layer(const TunnelPlan *p,float *h,float *carry,size_t t,unsigned layer);
#endif
