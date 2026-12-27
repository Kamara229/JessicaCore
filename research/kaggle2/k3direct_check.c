// Compile only in the offline preflight, after the pinned x86 quants.c and kernels.
// Use the actual native routines as oracle, including signed -128 and ragged tiles.
#include <stdio.h>
float ggml_table_f32_f16[65536];
static uint32_t rng = 0x21fe84a7U;
static uint32_t rnd(void) {
    rng ^= rng<<13; rng ^= rng>>17; rng ^= rng<<5; return rng;
}
static uint16_t factor(void) { return (rnd()&32768) | (rnd()%0x4200); }
static void bytes(void *data, size_t len) {
    for (size_t j=0; j<len; ++j) ((uint8_t *)data)[j]=(uint8_t)rnd();
}
int main(void) {
    for(int i=0;i<65536;i++) ggml_table_f32_f16[i]=_cvtsh_ss((uint16_t)i);
    const enum ggml_type types[3]={GGML_TYPE_Q2_0,GGML_TYPE_IQ2_XXS,GGML_TYPE_IQ2_S};
    const int counts[6]={1,2,3,4,8,10};
    int checked=0;
    for(int fmt=0;fmt<3;fmt++) for (int pass=0;pass<120;pass++) {
        const int n=counts[pass%6]*256;
        const size_t stride=(fmt==0 ? (n/QK2_0)*sizeof(block_q2_0) :
                (n/QK_K)*(fmt==1?sizeof(block_iq2_xxs):sizeof(block_iq2_s)))+2*(pass%3);
        uint8_t *w=malloc(16*stride);
        if(!w) return 9;
        bytes(w,16*stride);
        block_q8_K a[10];
        block_q8_0 b[80];
        bytes(a,sizeof a); bytes(b,sizeof b);
        for (int j=0;j<n/256;j++) {
            a[j].d=(float)((int)(rnd()%501)-250)/127.0f;
            if(pass%7==1) memset(a[j].qs,128,sizeof a[j].qs);
        }
        for (int j=0;j<n/32;j++) {
            b[j].d=factor();
            if(pass%7==2) memset(b[j].qs,128,sizeof b[j].qs);
        }
        float ref[16], out[16];
        for(int r=0;r<16;r++) {
            void *p=w+stride*r;
            if(!fmt) {
                for(int j=0;j<n/QK2_0;j++) ((block_q2_0*)p)[j].d=factor();
                ggml_vec_dot_q2_0_q8_0(n,&ref[r],0,p,0,b,0,1);
            } else if (fmt==1) {
                for(int j=0;j<n/QK_K;j++) ((block_iq2_xxs*)p)[j].d=factor();
                ggml_vec_dot_iq2_xxs_q8_K(n,&ref[r],0,p,0,a,0,1);
            } else {
                for(int j=0;j<n/QK_K;j++) ((block_iq2_s*)p)[j].d=factor();
                ggml_vec_dot_iq2_s_q8_K(n,&ref[r],0,p,0,a,0,1);
            }
        }
        for (int count=1;count<=16;count++) {
            memset(out,0,sizeof out);
            if (!k3_packed_rows(types[fmt],n,count,out,w,stride,fmt?(void*)a:(void*)b)) return 2;
            if (memcmp(out,ref,count*sizeof(float))) {
                fprintf(stderr,"packed mismatch type=%d n=%d rows=%d pass=%d\n",fmt,n,count,pass);
                return 3;
            }
            checked+=count;
        }
        free(w);
    }
    printf("K3_DIRECT_BIT_EXACT rows=%d formats=3\n",checked);
    return 0;
}
