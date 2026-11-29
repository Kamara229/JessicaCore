#include "native_npa.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
static float sigmoid(float x){return 1.f/(1.f+expf(-x));}
int npa_run(const NpaPlan *p,const float *h,size_t t,const float *states,const float *minis,const float *memory,const float *arcs,float *actions,float *trace,float *event,float *planned){
    float *buf=malloc(t*321*4);if(!buf)return 1;
    float *mixed=buf,*w=mixed+t*320;
    float f[670]={0},emb[32],state[32]={0};
    for(size_t i=0;i<t;i++)for(unsigned j=0;j<320;j++){
        float s=0;for(unsigned l=0;l<12;l++)s+=h[(l*t+i)*320+j];
        mixed[i*320+j]=s/12.f;
    }
    memcpy(f,mixed+(t-1)*320,320*4);
    for(unsigned r=0;r<8;r++){
        memcpy(w,arcs+r*t,t*4);nra_softmax(w,t);
        float norm=0;for(size_t i=0;i<t;i++)norm+=w[i];
        for(unsigned j=0;j<320;j++){
            float s=0;for(size_t i=0;i<t;i++)s+=(w[i]/fmaxf(norm,1e-9f))*mixed[i*320+j];
            f[320+j]+=s*.125f;
        }
    }
    free(buf);
    memcpy(f+640,states+(t-1)*6,6*4);nra_softmax(f+640,6);
    for(unsigned j=0;j<8;j++)f[646+j]=sigmoid(minis[(t-1)*8+j]);
    memcpy(f+654,memory+(t-1)*16,16*4);
    nra_linear(p->input_w,p->input_b,f,emb,670,32);
    for(unsigned b=0;b<2;b++){
        float z[16],v[32];nra_linear(p->extra_down[b],0,f,z,670,16);
        for(unsigned j=0;j<16;j++)z[j]=nra_gelu(z[j]);
        nra_linear(p->extra_up[b],0,z,v,16,32);
        for(unsigned j=0;j<32;j++)emb[j]+=v[j];
    }
    for(unsigned j=0;j<32;j++)emb[j]=nra_gelu(emb[j]);
    float gi[96];nra_linear(p->gru_ih,p->gru_bi,emb,gi,32,96);
    for(unsigned step=0;step<3;step++){
        float gh[96],proposed[32],choice[4],mix[32]={0};
        nra_linear(p->gru_hh,p->gru_bh,state,gh,32,96);
        for(unsigned j=0;j<32;j++){
            float r=sigmoid(gi[j]+gh[j]),z=sigmoid(gi[32+j]+gh[32+j]);
            float n=tanhf(gi[64+j]+r*gh[64+j]);
            proposed[j]=(1.f-z)*n+z*state[j];
        }
        nra_linear(p->action_w,p->action_b,proposed,choice,32,4);
        memcpy(actions+step*4,choice,4*4);nra_softmax(choice,4);
        for(unsigned a=0;a<4;a++){
            float v[32];nra_linear(p->action_m+a*32*32,0,proposed,v,32,32);
            for(unsigned j=0;j<32;j++)mix[j]+=choice[a]*v[j];
        }
        float mean=0,var=0;
        for(unsigned j=0;j<32;j++){state[j]=proposed[j]+.20f*tanhf(mix[j]);mean+=state[j];}
        mean/=32;
        for(unsigned j=0;j<32;j++){state[j]-=mean;var+=state[j]*state[j];}
        float inv=1.f/sqrtf(var/32+1e-5f);
        for(unsigned j=0;j<32;j++)state[j]=state[j]*inv*p->norm_w[j]+p->norm_b[j];
        memcpy(trace+step*32,state,32*4);
    }
    nra_linear(p->event_w,p->event_b,state,event,32,6);
    nra_linear(p->next_w,0,state,planned,32,320);
    return 0;
}
