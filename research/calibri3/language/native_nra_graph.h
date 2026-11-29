/* Native NRA3 source graph. Resident physical fields, linear context memory.
 * 6 actual early layers -> 6 virtual slots -> S91 + S97/S103/S112 graph.
 * No NPA1 or L6 injection yet. Input is the real native core early states. */
#ifndef C3_NRA_GRAPH_H
#define C3_NRA_GRAPH_H
#include <stddef.h>
typedef struct {
    float down[8*320],up[320*8],mix[6*6],gain[6];
    /* G03 and G05 actual parallel rank16 projections on the rank8 up input. */
    float extra_down[2][16*8],extra_up[2][320*16];
} NraProjector;
typedef struct {
    float router[4*12],project[24*320],combine[32*96];
    float query[16*32],key[16*32],bilinear[8*16*16],role_mix[8];
    float memory[16*32],memory_query[32*32],state_w[6*96],state_b[6];
    float mini_w1[8][8*96],mini_b1[8][8],mini_w2[8][8],mini_b2[8];
    float morph_fuse[32*96],morph_mini[8*32],morph_q[12*32],morph_k[12*32];
    float morph_bilinear[8*12*12],morph_dist[33*8],morph_scale[8];
    float upos_w[17*32],upos_b[17],case_w[9*32],case_b[9];
    float number_w[3*32],number_b[3],voice_w[3*32],voice_b[3];
    float affinity[8*32*32],affinity_gate[8];
    float struct_q[32*128],struct_k[32*128],struct_bilinear[8*32*32];
    float struct_dist[33*8],trust[8];
} NraGraphPlan;
void nra_project(const NraProjector *p,const float *early,float *out,size_t t);
int nra_graph(const NraGraphPlan *p,const float *h,size_t t,float *states,float *minis,float *memory,float *arcs);
void nra_linear(const float *w,const float *b,const float *x,float *y,size_t ni,size_t no);
void nra_softmax(float *x,size_t n);
float nra_gelu(float x);
#endif
