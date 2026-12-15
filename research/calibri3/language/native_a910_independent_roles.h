#ifndef C3_A910_INDEPENDENT_ROLES_H
#define C3_A910_INDEPENDENT_ROLES_H
#include <stddef.h>
typedef struct {float basis[32*320],query[8*32],gain[8];} A910RolePlan;
int a910_independent_roles(const float *features,const float *values,const float *arcs,
    size_t t,const float *basis,const float *query,const float *gain,float *out);
#endif
