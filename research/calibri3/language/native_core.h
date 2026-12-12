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
#define C3_LATE_WIDTH (H+6*FF+GT_TRACE_RANK)
#define GT_TRACE_RANK 32
int core_layer_trace(C3Bank *bank,const CoreLayer *p,float *h,size_t t,float eps,float theta,float *trace);
#ifdef C3_PREFIX_CACHE
int core_layer_cached(C3Bank *bank,const CoreLayer *p,float *h,size_t t,float eps,float theta,size_t start,float *kv,size_t cap);
#endif
void core_norm(float *out,const float *in,const float *w,size_t t,float eps);
#endif
