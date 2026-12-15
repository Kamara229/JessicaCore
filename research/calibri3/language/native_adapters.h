/* FP16 sidecar for V009c L6 residual, slot2 and rank4 learned readout.
 * Native runtime retains original weights and expands only scalar coefficients. */
#ifndef C3_NATIVE_ADAPTERS_H
#define C3_NATIVE_ADAPTERS_H
#include "native_core.h"
#define C3_VOCAB 49152
typedef struct {
    uint16_t down[8*H],up[H*8];
} ResidualPlan;
typedef struct {
    ResidualPlan l6,slot;
    uint16_t head_down[4*H],head_up[C3_VOCAB*4],head_bias[C3_VOCAB],balance;
} AdapterPlan;
void c3_l6(const AdapterPlan *a,float *h,size_t t);
void c3_slot(const AdapterPlan *a,const float *h,float *out);
void c3_head(const AdapterPlan *a,const float *h,float *logits);
#endif
