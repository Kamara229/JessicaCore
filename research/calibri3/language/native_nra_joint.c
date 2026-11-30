#include "native_nra_joint.h"
#include <math.h>
#include <string.h>
static int joint_impl(const NraGraphPlan *g,const NraJointPlan *p,float *h,size_t t,float *graph,NraJointOutput *out,const float *role_logits,const A910RolePlan *roles){
    float *states=graph,*minis=graph+6*t,*memory=graph+14*t,*arcs=graph+30*t;
    float rel[6],last[320],first[320];
    memset(out,0,sizeof *out);
    memcpy(last,h+(12*t-1)*320,320*4);
    memcpy(first,h+(t-1)*320,320*4);
    int rc;
    if(roles){
#ifdef CALIBRI_A910_INDEPENDENT_ROLES
        if(role_logits)return 1;
        rc=nra_structured_a910(&p->structure,h,t,states,minis,memory,arcs,out->components[1],roles);
#else
        return 1;
#endif
    }else if(role_logits){
#ifdef CALIBRI_A9_ROLE_CONTRAST
        rc=nra_structured_a9(&p->structure,h,t,states,minis,memory,arcs,out->components[1],role_logits);
#else
        return 1;
#endif
    }else{
        rc=nra_structured(&p->structure,h,t,states,minis,memory,arcs,out->components[1]);
    }
    if(rc)return 1;
    for(unsigned j=0;j<320;j++){
        h[(t-1)*320+j]+=out->components[1][j];
        out->components[1][j]=h[(t-1)*320+j]-first[j];
    }
    nra_grow(&p->structure,h,t);
    for(unsigned j=0;j<320;j++)out->components[0][j]=h[(12*t-1)*320+j]-last[j];
    if(nra_graph(g,h,t,states,minis,memory,arcs))return 2;
    if(nra_relational(&p->structure,states,arcs,t,rel))return 3;
    for(unsigned j=0;j<6;j++)out->components[1][j]+=.01f*rel[j];
    if(npa_run(&p->planning,h,t,states,minis,memory,arcs,out->actions,out->trace,out->event,out->components[2]))return 4;
    for(unsigned j=0;j<320;j++){
        float s=0;for(unsigned r=0;r<3;r++)s+=tanhf(p->gates[r])*out->components[r][j];
        out->delta[j]=s;
        if(!isfinite(s))return 5;
    }
    return 0;
}

int nra_joint(const NraGraphPlan *g,const NraJointPlan *p,float *h,size_t t,float *graph,NraJointOutput *out){
    return joint_impl(g,p,h,t,graph,out,NULL,NULL);
}
#ifdef CALIBRI_A9_ROLE_CONTRAST
int nra_joint_a9(const NraGraphPlan *g,const NraJointPlan *p,float *h,size_t t,float *graph,NraJointOutput *out,const float *role_logits){
    return joint_impl(g,p,h,t,graph,out,role_logits,NULL);
}
#endif

#ifdef CALIBRI_A910_INDEPENDENT_ROLES
int nra_joint_a910(const NraGraphPlan *g,const NraJointPlan *p,float *h,size_t t,float *graph,NraJointOutput *out,const A910RolePlan *roles){
    return joint_impl(g,p,h,t,graph,out,NULL,roles);
}
#endif
