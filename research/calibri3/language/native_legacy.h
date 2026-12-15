/* Original S87 donor residual and S132 active-channel expansion.
 * S93 route only, with explicitly verified zero S111 bridge.
 * Fixed down rows are exported exactly, not regenerated with a different RNG. */
#ifndef C3_NATIVE_LEGACY_H
#define C3_NATIVE_LEGACY_H
#include "native_core.h"
#define ACTIVE 48
typedef struct {float down[8*H],up[H*8];} DonorPlan;
typedef struct {
    DonorPlan donor[2];
    float down[NL][ACTIVE*H];
    float up[NL][H*ACTIVE];
} LegacyPlan;
void legacy_donor(const LegacyPlan *p,float *h,size_t t,unsigned layer);
void legacy_expand(const LegacyPlan *p,float *h,size_t t,unsigned layer);
#endif
