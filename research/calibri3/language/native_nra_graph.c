#include "native_nra_graph.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
static float dot(const float *a,const float *b,size_t n){
    float v=0;for(size_t i=0;i<n;i++)v+=a[i]*b[i];return v;
}
static void bilinear_query(const float *q,const float *w,float *v,size_t d){
    for(size_t j=0;j<d;j++){float z=0;for(size_t i=0;i<d;i++)z+=q[i]*w[i*d+j];v[j]=z/sqrtf((float)d);}
}
static void rows(const float *w,const float *x,float *y,size_t t,size_t ni,size_t no){
    for(size_t i=0;i<t;i++)nra_linear(w,0,x+i*ni,y+i*no,ni,no);
}
static float logsum(const float *x,size_t n){
    float m=-INFINITY,s=0;for(size_t i=0;i<n;i++)m=fmaxf(m,x[i]);
    for(size_t i=0;i<n;i++)s+=expf(x[i]-m);return m+logf(s);
}
int nra_graph(const NraGraphPlan *p,const float *h,size_t t,float *states,float *minis,float *memory,float *arcs){
    if(t<2||t>8192)return 1;
    /* 96+32+16+16+32+32+128+12+32+1 = 397 floats/token. */
    float *buf=malloc(t*(96+32+16+16+32+32+128+12+32+1)*sizeof(float));if(!buf)return 2;
    float *flat=buf,*base=flat+t*96,*q=base+t*32,*k=q+t*16,
          *morph=k+t*16,*mp=morph+t*32,*feat=mp+t*32,
          *mk=feat+t*128,*sk=mk+t*12,*score=sk+t*32;
    float mix[48],rm[8];memcpy(mix,p->router,sizeof mix);memcpy(rm,p->role_mix,sizeof rm);
    for(unsigned s=0;s<4;s++)nra_softmax(mix+s*12,12);
    nra_softmax(rm,8);
    for(size_t i=0;i<t;i++){
        for(unsigned s=0;s<4;s++){
            float x[320];
            for(unsigned j=0;j<320;j++){float v=0;for(unsigned l=0;l<12;l++)v+=mix[s*12+l]*h[(l*t+i)*320+j];x[j]=v;}
            nra_linear(p->project,0,x,flat+i*96+s*24,320,24);
        }
    }
    rows(p->combine,flat,base,t,96,32);
    rows(p->query,base,q,t,32,16);rows(p->key,base,k,t,32,16);
    /* Each original event row sees every key; retain only last raw arc row. */
    for(size_t i=0;i<t;i++){
        float joint[96]={0},mq[32],*mem=memory+i*16;
        memcpy(joint,base+i*32,32*sizeof(float));
        for(unsigned r=0;r<8;r++){
            float v[16];bilinear_query(q+i*16,p->bilinear+r*256,v,16);
            for(size_t j=0;j<t;j++)score[j]=dot(v,k+j*16,16);
            if(i==t-1)memcpy(arcs+r*t,score,t*sizeof(float));
            nra_softmax(score,t);
            for(unsigned j=0;j<32;j++){
                float s=0;for(size_t z=0;z<t;z++)s+=score[z]*base[z*32+j];
                joint[32+j]+=rm[r]*s;
            }
        }
        nra_linear(p->memory_query,0,base+i*32,mq,32,32);
        for(unsigned r=0;r<16;r++)mem[r]=dot(mq,p->memory+r*32,32)/sqrtf(32.f);
        nra_softmax(mem,16);
        for(unsigned j=0;j<32;j++)for(unsigned r=0;r<16;r++)joint[64+j]+=mem[r]*p->memory[r*32+j];
        nra_linear(p->state_w,p->state_b,joint,states+i*6,96,6);
        for(unsigned r=0;r<8;r++){
            float z[8];nra_linear(p->mini_w1[r],p->mini_b1[r],joint,z,96,8);
            for(unsigned j=0;j<8;j++)z[j]=nra_gelu(z[j]);
            minis[i*8+r]=dot(p->mini_w2[r],z,8)+p->mini_b2[r];
        }
    }
    rows(p->morph_fuse,flat,morph,t,96,32);
    for(size_t i=0;i<t;i++){
        float *x=morph+i*32,*m=mp+i*32,extra[8];
        for(unsigned j=0;j<32;j++)x[j]=nra_gelu(x[j]);
        nra_linear(p->morph_mini,0,x,extra,32,8);
        for(unsigned j=0;j<8;j++)minis[i*8+j]+=extra[j];
        nra_linear(p->upos_w,p->upos_b,x,m,32,17);nra_softmax(m,17);
        nra_linear(p->case_w,p->case_b,x,m+17,32,9);nra_softmax(m+17,9);
        nra_linear(p->number_w,p->number_b,x,m+26,32,3);nra_softmax(m+26,3);
        nra_linear(p->voice_w,p->voice_b,x,m+29,32,3);nra_softmax(m+29,3);
        memcpy(feat+i*128,flat+i*96,96*sizeof(float));
        memcpy(feat+i*128+96,m,32*sizeof(float));
    }
    float mquery[12],squery[32];
    nra_linear(p->morph_q,0,morph+(t-1)*32,mquery,32,12);rows(p->morph_k,morph,mk,t,32,12);
    nra_linear(p->struct_q,0,feat+(t-1)*128,squery,128,32);rows(p->struct_k,feat,sk,t,128,32);
    for(unsigned r=0;r<8;r++){
        float mq[12],aff[32],sq[32],*a=arcs+r*t;
        bilinear_query(mquery,p->morph_bilinear+r*144,mq,12);
        bilinear_query(mp+(t-1)*32,p->affinity+r*1024,aff,32);
        bilinear_query(squery,p->struct_bilinear+r*1024,sq,32);
        for(size_t j=0;j<t;j++){
            size_t d=t-1-j;unsigned bin=d>=16?0:16-(unsigned)d;
            a[j]+=tanhf(p->morph_scale[r])*(dot(mq,mk+j*12,12)+p->morph_dist[bin*8+r]);
            a[j]+=tanhf(p->affinity_gate[r])*dot(aff,mp+j*32,32);
            score[j]=dot(sq,sk+j*32,32)+p->struct_dist[bin*8+r];
        }
        float old_log=logsum(a,t),new_log=logsum(score,t);
        for(size_t j=0;j<t;j++)a[j]+=tanhf(p->trust[r])*tanhf((score[j]-new_log)-(a[j]-old_log));
    }
    free(buf);
    return 0;
}
