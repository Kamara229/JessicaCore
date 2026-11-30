/* Native S119i structured interface + S119f rank4 growth and relational readout.
 * Retains G03/G05 semantic and binding hooks. NPA1 is a separate next module. */
#ifndef C3_NRA_STRUCTURED_H
#define C3_NRA_STRUCTURED_H
#include "native_nra_graph.h"
#include "native_a910_independent_roles.h"
typedef struct {
    float norm_w[320],norm_b[320],query[32*320],key[32*320],value[32*320];
    float semantic[32*30],role_mix[8],fuse[320*32];
    float sem_down[2][16*30],sem_up[2][32*16];
    float bind_down[2][16*32],bind_up[2][320*16];
    float core_down[12][320*4],core_up[12][4*320],reason_gate[8];
} NraStructuredPlan;
int nra_structured(const NraStructuredPlan *p,const float *h,size_t t,const float *states,const float *minis,const float *memory,const float *arcs,float *delta);
#ifdef CALIBRI_A9_ROLE_CONTRAST
int nra_structured_a9(const NraStructuredPlan *p,const float *h,size_t t,const float *states,const float *minis,const float *memory,const float *arcs,float *delta,const float *role_logits);
#endif
#ifdef CALIBRI_A910_INDEPENDENT_ROLES
int nra_structured_a910(const NraStructuredPlan *p,const float *h,size_t t,const float *states,const float *minis,const float *memory,const float *arcs,float *delta,const A910RolePlan *roles);
#endif
void nra_grow(const NraStructuredPlan *p,float *h,size_t t);
int nra_relational(const NraStructuredPlan *p,const float *states,const float *arcs,size_t t,float *rel);
#endif
