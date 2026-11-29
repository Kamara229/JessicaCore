/* Native core primitives. Four attention banks, six FFN banks, H320.
 * Full-prefix exact causal attention via one score row, no T*T mask.
 * The historical external GT/NRA/adapter hooks are intentionally not implemented here. */
#ifndef CALIBRI_NATIVE_CORE_H
#define CALIBRI_NATIVE_CORE_H
#include "native_bank.h"
#define H 320
#define D 64
#define FF 1536
#define NL 12
typedef struct {uint32_t att[4][4],ff[6][3];float norm1[H],norm2[H];} CoreLayer;
typedef struct {uint32_t embedding;float epsilon,theta;CoreLayer layer[NL];float final_norm[H];} CorePlan;
int core_layer(C3Bank *bank,const CoreLayer *p,float *h,size_t t,float eps,float theta);
void core_norm(float *out,const float *in,const float *w,size_t t,float eps);
#endif
