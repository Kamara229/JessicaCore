/* Native full NRA3/NPA1 component composition. Input projected 12-slot states
 * are consumed in place. No full graph matrix, no second copy of hidden states. */
#ifndef C3_NRA_JOINT_H
#define C3_NRA_JOINT_H
#include "native_nra_structured.h"
#include "native_npa.h"
typedef struct {NraStructuredPlan structure;NpaPlan planning;float gates[3];} NraJointPlan;
typedef struct {
    float components[3][320],delta[320],actions[12],trace[96],event[6];
} NraJointOutput;
int nra_joint(const NraGraphPlan *g,const NraJointPlan *p,float *h,size_t t,float *graph,NraJointOutput *out);
#ifdef CALIBRI_A9_ROLE_CONTRAST
int nra_joint_a9(const NraGraphPlan *g,const NraJointPlan *p,float *h,size_t t,float *graph,NraJointOutput *out,const float *role_logits);
#endif
#ifdef CALIBRI_A910_INDEPENDENT_ROLES
int nra_joint_a910(const NraGraphPlan *g,const NraJointPlan *p,float *h,size_t t,float *graph,NraJointOutput *out,const A910RolePlan *roles);
#endif
#endif
