/* Physical on-path NRA3/NPA1 region: capture six real layers, update only
 * last token after L6, release all source workspaces before L7. */
#ifndef C3_NRA_ONPATH_H
#define C3_NRA_ONPATH_H
#include "native_nra_joint.h"
typedef struct {
    NraProjector projector;
    NraGraphPlan graph;
    NraJointPlan joint;
    float balance;
    float *hidden;
    size_t tokens;
    unsigned captured,called;
    float raw[320],applied[320];
#ifdef CALIBRI_A9_ROLE_CONTRAST
    float role_logits[8];
    unsigned role_enabled;
#endif
#ifdef CALIBRI_A910_INDEPENDENT_ROLES
    A910RolePlan independent;
    unsigned independent_enabled;
#endif
} NraOnpath;
int nra_open(NraOnpath *p,const char *graph,const char *joint,const char *balance);
int nra_observe(NraOnpath *p,float *h,size_t t,unsigned layer);
void nra_close(NraOnpath *p);
#endif
