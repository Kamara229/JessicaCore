// Standalone Q2_0 diagnostic. Append to the pinned x86 quants.c with
// k3direct_q2.inc available. No model output, no server registration.
#include <time.h>
float ggml_table_f32_f16[65536];

enum { KC_ROWS=2560, KC_COLS=640, KC_N=10*KC_ROWS, KC_RAW=18*KC_N };
_Static_assert(sizeof(block_q2_0)==18 && QK2_0==64,"unexpected Q2_0");
typedef struct {
    const uint8_t *data, *tail, *end;
    int bits, split;
    uint8_t book[256];
} kc_view;
typedef struct {
    int32_t dot[20][8*256];
    float scale[20];
} kc_lut;

static uint64_t kc_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)) exit(11);
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}

// One byte corresponds to one ggml integer lane. The usual 8-element
// Calibri group is factored into two such lanes to preserve reduction order.
static void kc_prepare(kc_lut *t,const block_q8_0 *a,const uint8_t *book) {
    for (int k=0;k<20;k++) {
        t->scale[k]=GGML_CPU_FP16_TO_FP32(a[k].d);
        for (int j=0;j<8;j++) {
            const int8_t *x=a[k].qs+4*j;
            for (int i=0;i<256;i++) {
                int c=book[i];
                t->dot[k][j*256+i]=((c&3)-1)*x[0]+(((c>>2)&3)-1)*x[1]+
                                  (((c>>4)&3)-1)*x[2]+((c>>6)-1)*x[3];
            }
        }
    }
}

// The primary stream has exactly b bytes per 32 weights. Escaped ranks
// follow in row-major order. Check the complete frame before timed use.
typedef struct { const uint8_t *data; size_t pos,limit; } kc_tail;
static inline uint64_t kc_ranks(const uint8_t *p,const kc_view *rec,kc_tail *tail,int check) {
    // Guard bytes protect full-width loads at the end of the staging buffer.
    uint64_t bits;
    memcpy(&bits,p,8);
    const uint64_t one=UINT64_C(0x0101010101010101);
    const int top=(1<<rec->bits)-1;
    const int split=rec->split;
    const uint64_t v=_pdep_u64(bits,one*top);
    // A split prefix of 84..126 supplies the high part of the rank.
    // Ordinary escapes supply no rank bits and need a full byte.
    const int base=split?84:top;
    uint64_t flagged=((v+one*(128-base))&(one*128))>>7;
    if (!flagged) return v;
    unsigned count=__builtin_popcountll(flagged)*(split?2:8);
    if (check && tail->pos+count>tail->limit) exit(12);
    uint64_t x;
    memcpy(&x,tail->data+tail->pos/8,8);
    x>>=tail->pos%8;
    tail->pos+=count;
    const uint64_t mask=flagged*255;
    if (!split) return (v&~mask)|_pdep_u64(x,mask);
    // One unused prefix (127) would overflow its lane. Reject in validation.
    if (check && _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_cvtsi64_si128(v),
                                                    _mm_set1_epi8(127)))) exit(12);
    return v+3*((v&mask)-84*flagged)+_pdep_u64(x,flagged*3);
}

static void kc_check(const kc_view *v,const block_q2_0 *raw) {
    const uint8_t *p=v->data;
    kc_tail tail={v->tail,0,(size_t)(v->end-v->tail)*8};
    for (int i=0;i<KC_N;i++) {
        if (memcmp(p,&raw[i].d,2)) exit(13);
        p+=2;
        for (int a=0;a<2;a++,p+=v->bits) {
            uint64_t q=kc_ranks(p,v,&tail,1);
            for (int j=0;j<8;j++,q>>=8)
                if (raw[i].qs[8*a+j]!=v->book[(uint8_t)q]) exit(14);
        }
    }
    if (p!=v->tail || (tail.pos+7)/8!=tail.limit/8) exit(15);
    if (tail.pos%8 && (v->end[-1]>>(tail.pos%8))) exit(15);
}

static inline __attribute__((always_inline))
void kc_project(const kc_view *v,const block_q8_0 *a,kc_lut *t,float *out,int small) {
    // Alternative: materialize 256 unscaled four-value vectors (1024 bytes).
    // Multiply in registers, keeping ggml's exact zero point for every lane.
    int32_t vectors[256];
    if (small) {
        for (int i=0;i<256;i++) {
            unsigned c=v->book[i];
            vectors[i]=(c&3)|((c&12)<<6)|((c&48)<<12)|((c&192)<<18);
        }
        for (int k=0;k<20;k++) t->scale[k]=GGML_CPU_FP16_TO_FP32(a[k].d);
    } else kc_prepare(t,a,v->book);
    const uint8_t *p=v->data;
    kc_tail tail={v->tail,0,(size_t)(v->end-v->tail)*8};
    const __m256i lanes=_mm256_setr_epi32(0,256,512,768,1024,1280,1536,1792);
    for (int r=0;r<KC_ROWS;r++) {
        __m256 acc[2]={_mm256_setzero_ps(),_mm256_setzero_ps()};
        for (int i=0;i<10;i++) {
            ggml_half d;
            memcpy(&d,p,2);
            p+=2;
            const float f=GGML_CPU_FP16_TO_FP32(d);
            for (int j=0;j<2;j++,p+=v->bits) {
                const int k=2*i+j;
                uint64_t q=kc_ranks(p,v,&tail,0);
                __m256i ix=_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(q));
                __m256i dot;
                if (small) {
                    const __m256i codes=_mm256_i32gather_epi32(vectors,ix,4);
                    const __m256i y=_mm256_loadu_si256((const __m256i *)a[k].qs);
                    const __m256i z=_mm256_maddubs_epi16(_mm256_set1_epi8(1),y);
                    const __m256i pairs=_mm256_sub_epi16(_mm256_maddubs_epi16(codes,y),z);
                    dot=_mm256_madd_epi16(pairs,_mm256_set1_epi16(1));
                } else dot=_mm256_i32gather_epi32(t->dot[k],_mm256_add_epi32(lanes,ix),4);
                acc[i&1]=_mm256_fmadd_ps(_mm256_set1_ps(f*t->scale[k]),
                                        _mm256_cvtepi32_ps(dot),acc[i&1]);
            }
        }
        out[r]=hsum_float_8(_mm256_add_ps(acc[0],acc[1]));
    }
}

static void kc_ref(const block_q2_0 *w,const block_q8_0 *a,float *out) {
    for (int i=0;i<KC_ROWS;i+=16) k3_q2_rows(KC_COLS,16,out+i,w+10*i,180,a);
}

int main(void) {
    // Private pipe: 256 dictionary bytes, raw record, width and frame.
    static block_q2_0 raw[KC_N];
    static uint8_t data[KC_RAW+8];
    static kc_lut table;
    kc_view v;
    if (fread(v.book,1,256,stdin)!=256 || fread(raw,1,KC_RAW,stdin)!=KC_RAW) return 2;
    int tag=getchar();
    v.split=tag==9;
    v.bits=v.split?7:tag;
    if (v.bits<4 || v.bits>7) return 3;
    size_t len=fread(data,1,sizeof(data),stdin);
    if (ferror(stdin) || len>=KC_RAW || len<(2+2*v.bits)*KC_N) return 4;
    v.data=data; v.tail=data+(2+2*v.bits)*KC_N; v.end=data+len;
    kc_check(&v,raw);
    for (int i=0;i<65536;i++) ggml_table_f32_f16[i]=_cvtsh_ss((uint16_t)i);
    float out[KC_ROWS], ref[KC_ROWS];
    block_q8_0 a[20];
    uint32_t state=173;
    for (int h=0;h<4;h++) {
        for (int i=0;i<20;i++) {
            a[i].d=_cvtss_sh((float)(1+3*i+h)/8192,0);
            for (int j=0;j<32;j++) {
                state=1664525u*state+1013904223u;
                a[i].qs[j]=(int8_t)(h==0?-128:h==1?127:(int)(state>>24)-128);
            }
        }
        kc_ref(raw,a,ref);
        kc_project(&v,a,&table,out,1);
        if (memcmp(out,ref,sizeof out)) return 8;
        kc_project(&v,a,&table,out,0);
        if (memcmp(out,ref,sizeof out)) return 5;
        for (int i=0;i<KC_ROWS;i++) {
            float native;
            ggml_vec_dot_q2_0_q8_0(KC_COLS,&native,0,raw+i*10,0,a,0,1);
            if (!isfinite(native) || memcmp(out+i,&native,4)) return 6;
        }
    }
    for (int i=0;i<9;i++) {
        uint64_t ns[3];
        for (int j=0;j<3;j++) {
            const int trial=(i+j)%3;
            uint64_t start=kc_ns();
            if (trial==1) kc_project(&v,a,&table,out,0);
            else if (trial==2) kc_project(&v,a,&table,out,1);
            else kc_ref(raw,a,out);
            __asm__ __volatile__("" : : "r"(out) : "memory");
            ns[trial]=kc_ns()-start;
            if (memcmp(out,ref,sizeof out)) return 7;
        }
        printf("%llu %llu %llu\n",(unsigned long long)ns[0],
               (unsigned long long)ns[1],(unsigned long long)ns[2]);
    }
    return 0;
}
