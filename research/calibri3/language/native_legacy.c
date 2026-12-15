#include "native_legacy.h"
#include <math.h>
static void norm(const float *h,float *x){
    float m=0,v=0;for(unsigned j=0;j<H;j++)m+=h[j];m/=H;
    for(unsigned j=0;j<H;j++){x[j]=h[j]-m;v+=x[j]*x[j];}
    float scale=1.f/sqrtf(v/H+1e-5f);
    for(unsigned j=0;j<H;j++)x[j]*=scale;
}
static void residual(float *h,const float *down,const float *up,unsigned rank,int donor){
    float x[H],z[ACTIVE];norm(h,x);
    for(unsigned r=0;r<rank;r++){
        float s=0;for(unsigned j=0;j<H;j++)s+=down[r*H+j]*x[j];
        z[r]=donor?tanhf(s):.5f*s*(1.f+erff(s*.7071067811865475244f));
    }
    for(unsigned j=0;j<H;j++){
        float s=0;for(unsigned r=0;r<rank;r++)s+=up[j*rank+r]*z[r];
        h[j]+=donor?.5f*s:s;
    }
}
void legacy_donor(const LegacyPlan *p,float *h,size_t t,unsigned layer){
    if(layer!=3&&layer!=9)return;
    const DonorPlan *d=p->donor+(layer==9);
    for(size_t i=0;i<t;i++)residual(h+i*H,d->down,d->up,8,1);
}
void legacy_expand(const LegacyPlan *p,float *h,size_t t,unsigned layer){
    for(size_t i=0;i<t;i++)residual(h+i*H,p->down[layer],p->up[layer],ACTIVE,0);
}
