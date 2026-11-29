/* NPA1 native three-step latent recurrent planning, with both learned input expansions. */
#ifndef C3_NPA_H
#define C3_NPA_H
#include "native_nra_graph.h"
typedef struct {
    float input_w[32*670],input_b[32],extra_down[2][16*670],extra_up[2][32*16];
    float gru_ih[96*32],gru_hh[96*32],gru_bi[96],gru_bh[96];
    float action_w[4*32],action_b[4],action_m[4*32*32],norm_w[32],norm_b[32];
    float event_w[6*32],event_b[6],next_w[320*32];
} NpaPlan;
int npa_run(const NpaPlan *p,const float *h,size_t t,const float *states,const float *minis,const float *memory,const float *arcs,float *actions,float *trace,float *event,float *planned);
#endif
