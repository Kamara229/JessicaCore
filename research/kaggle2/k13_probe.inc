// Standalone runner-local microbenchmark. Inputs are synthetic and contain
// no model data. Old decode is K3, old non-tiled multi-token is vec_dot.
#include <stdio.h>
#include <time.h>
float ggml_table_f32_f16[65536];
static uint32_t krand=0x123bad99;
static uint32_t k13_rand(void) {
    krand ^= krand<<13; krand ^= krand>>17; krand ^= krand<<5; return krand;
}
static void k13_bytes(void *p,size_t n) {
    for (size_t i=0;i<n;++i) ((unsigned char *)p)[i]=(unsigned char)k13_rand();
}
static uint64_t k13_clock(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)) exit(11);
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
static void k13_native(enum ggml_type type,int n,int count,float *out,
                       const uint8_t *w,size_t step,const void *a) {
    for (int r=0;r<count;++r) {
        if (type==GGML_TYPE_Q2_0) ggml_vec_dot_q2_0_q8_0(n,out+r,0,w+r*step,0,a,0,1);
        else if (type==GGML_TYPE_IQ2_S) ggml_vec_dot_iq2_s_q8_K(n,out+r,0,w+r*step,0,a,0,1);
        else ggml_vec_dot_iq2_xxs_q8_K(n,out+r,0,w+r*step,0,a,0,1);
    }
}
static int k13_probe(int fmt,enum ggml_type type,int n) {
    const size_t step=fmt ? n/QK_K*(fmt==1?sizeof(block_iq2_xxs):sizeof(block_iq2_s))
                          : n/QK2_0*sizeof(block_q2_0);
    const size_t xs=fmt ? n/QK_K*sizeof(block_q8_K) : n/32*sizeof(block_q8_0);
    enum { TILES=32, ROWS=TILES*16, REPS=64 };
    uint8_t *w=malloc(step*ROWS), *a=malloc(xs), *b=malloc(xs);
    if (!w || !a || !b) return 10;
    int exact[2]={1,1},checked=0;
    for(int iter=0;iter<6;++iter) {
        k13_bytes(w,step*ROWS); k13_bytes(a,xs); k13_bytes(b,xs);
        for (int i=0;i<ROWS*n/(fmt ? QK_K : QK2_0);++i) {
            const ggml_half d=(k13_rand()&32768)|(k13_rand()%0x4100);
            if (!fmt) ((block_q2_0 *)w)[i].d=d;
            else if (fmt==1) ((block_iq2_xxs *)w)[i].d=d;
            else ((block_iq2_s *)w)[i].d=d;
        }
        for (int t=0;t<2;++t) {
            void *act=t?b:a;
            if (fmt) for(int i=0;i<n/QK_K;++i) {
                block_q8_K *p=(block_q8_K *)act+i;
                p->d=((int)(k13_rand()%257)-128)/127.f;
                if (iter==t) memset(p->qs,128,sizeof p->qs);
            } else for(int i=0;i<n/32;++i) {
                block_q8_0 *p=(block_q8_0 *)act+i;
                p->d=(k13_rand()&32768)|(k13_rand()%0x4100);
                if (iter==t) memset(p->qs,128,sizeof p->qs);
            }
        }
        for (int j=0;j<TILES;++j) {
            const int count=j<16?j+1:16;
            const uint8_t *first=w+16*j*step;
            float ref[16],ref2[16],out[16],out2[16];
            k13_native(type,n,count,ref,first,step,a);
            k13_native(type,n,count,ref2,first,step,b);
            if (!k3_packed_rows(type,n,count,out,first,step,a) || memcmp(out,ref,count*sizeof(float))) return 12;
            if (!k13_rows(type,n,count,out,NULL,first,step,a,NULL) || memcmp(out,ref,count*sizeof(float))) exact[0]=0;
            if (!k13_rows(type,n,count,out,out2,first,step,a,b) || memcmp(out,ref,count*sizeof(float)) ||
                    memcmp(out2,ref2,count*sizeof(float))) exact[1]=0;
            checked+=count;
        }
    }
    for (int pair=0;pair<2;++pair) {
        printf("%d %d %d %d %d %d",fmt,n,pair,exact[pair],checked*(1+pair),REPS*ROWS);
        for (int run=0;run<7;++run) {
            uint64_t elapsed[2]={0};
            for (int h=0;h<2;++h) {
                const int trial=(h+run)%2;
                const uint64_t start=k13_clock();
                for (int l=0;l<REPS;++l) for (int j=0;j<TILES;++j) {
                    const uint8_t *first=w+16*j*step;
                    float out[16], out2[16];
                    if (trial) k13_rows(type,n,16,out,pair?out2:NULL,first,step,a,pair?b:NULL);
                    else if (pair) {
                        k13_native(type,n,16,out,first,step,a);
                        k13_native(type,n,16,out2,first,step,b);
                    } else k3_packed_rows(type,n,16,out,first,step,a);
                    __asm__ __volatile__("" : : "r"(out),"r"(out2) : "memory");
                }
                elapsed[trial]=k13_clock()-start;
            }
            printf(" %llu %llu",(unsigned long long)elapsed[0],(unsigned long long)elapsed[1]);
        }
        puts("");
    }
    free(w);free(a);free(b);
    return 0;
}
int main(void) {
    for (int i=0;i<65536;++i) ggml_table_f32_f16[i]=_cvtsh_ss((uint16_t)i);
    int code=k13_probe(0,GGML_TYPE_Q2_0,640);
    if (!code) code=k13_probe(1,GGML_TYPE_IQ2_XXS,2560);
    if (!code) code=k13_probe(2,GGML_TYPE_IQ2_S,2560);
    return code;
}
