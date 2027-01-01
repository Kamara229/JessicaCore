// IQ2 peer experiment for one contiguous slice of gate/up projections.
// Read only. This is a shadow calculation and cannot modify model outputs.
// A coefficient is grid magnitude * sign * odd subscale. Keep each expert's
// FP block multiplier outside the integer factorization to preserve rounding.
#include <time.h>
#include <stdio.h>

struct k18_vec32 {
    __m256i lo, hi;
};

static inline struct k18_vec32 k18_decode32(
        bool small, const uint8_t *block, int g, __m256i q8, bool raw) {
    __m256i grid;
    unsigned lo, hi;
    if (small) {
        const block_iq2_s *w=(const block_iq2_s *)block;
        const uint8_t *p=w->qs+4*g;
        const unsigned h=w->qh[g];
        grid=_mm256_set_epi64x(iq2s_grid[p[3]+((h&192)<<2)],iq2s_grid[p[2]+((h&48)<<4)],
                               iq2s_grid[p[1]+((h&12)<<6)],iq2s_grid[p[0]+((h&3)<<8)]);
        uint32_t bits;
        memcpy(&bits,p+32,4);
        grid=k16_signed(grid,bits);
        lo=1u+2u*(w->scales[g]&15);
        hi=1u+2u*(w->scales[g]>>4);
    } else {
        const uint8_t *p=block+2+8*g;
        uint32_t tag;
        memcpy(&tag,p+4,4);
        grid=_mm256_set_epi64x(iq2xxs_grid[p[3]],iq2xxs_grid[p[2]],
                               iq2xxs_grid[p[1]],iq2xxs_grid[p[0]]);
        const __m256i signs=_mm256_set_epi64x(k3_sign8(tag>>21),k3_sign8(tag>>14),
                                               k3_sign8(tag>>7),k3_sign8(tag));
        grid=_mm256_sign_epi8(grid,signs);
        lo=hi=1u+2u*(tag>>28);
    }
    // GGML signs the int8 activation with wrapping negation. At -128
    // either sign produces -128, so only the magnitude contributes.
    // Keep the true signed coefficient in the separate sparsity pass.
    if (!raw) {
        const __m256i edge=_mm256_cmpeq_epi8(q8,_mm256_set1_epi8(-128));
        grid=_mm256_blendv_epi8(grid,_mm256_abs_epi8(grid),edge);
    }
    const __m256i a=_mm256_cvtepi8_epi16(_mm256_castsi256_si128(grid));
    const __m256i b=_mm256_cvtepi8_epi16(_mm256_extracti128_si256(grid,1));
    return (struct k18_vec32){_mm256_mullo_epi16(a,_mm256_set1_epi16((short)lo)),
                              _mm256_mullo_epi16(b,_mm256_set1_epi16((short)hi))};
}

static inline __m256i k18_dot32(struct k18_vec32 c, __m256i y) {
    const __m256i a=_mm256_cvtepi8_epi16(_mm256_castsi256_si128(y));
    const __m256i b=_mm256_cvtepi8_epi16(_mm256_extracti128_si256(y,1));
    const __m256i lo=_mm256_madd_epi16(c.lo,a);
    const __m256i hi=_mm256_madd_epi16(c.hi,b);
    return _mm256_permute4x64_epi64(_mm256_hadd_epi32(lo,hi),_MM_SHUFFLE(3,1,2,0));
}

// One temporary prototype per block (512 bytes). The first active expert
// by ID contributes the same integer dot to all peers. Apply residuals
// before conversion to float, keeping GGML's original eight-lane reduction.
// |coefficient| <= 43*31, |residual| <= 2666, so int16 residuals and
// int32 lane sums are exact even at the most negative activation.
static inline __attribute__((always_inline)) void k18_shared(
        bool small, int count, const uint8_t *const weights[], size_t stride,
        const block_q8_K *a, float out[10][16], uint64_t *nonzero) {
    const size_t block=small ? sizeof(block_iq2_s) : sizeof(block_iq2_xxs);
    for (int row=0;row<16;++row) {
        __m256 acc[10];
        for (int e=0;e<count;++e) acc[e]=_mm256_setzero_ps();
        for (int b=0;b<10;++b) {
            const size_t off=row*stride+b*block;
            struct k18_vec32 core[8];
            __m256i shared=_mm256_setzero_si256();
            for (int j=0;j<8;++j) {
                const __m256i y=_mm256_loadu_si256((const __m256i *)(a[b].qs+32*j));
                core[j]=k18_decode32(small,weights[0]+off,j,y,nonzero!=NULL);
                if (!nonzero) shared=_mm256_add_epi32(shared,k18_dot32(core[j],y));
            }
            for (int e=0;e<count;++e) {
                const uint8_t *p=weights[e]+off;
                __m256i sum=shared;
                if (e) for (int j=0;j<8;++j) {
                    const __m256i y=_mm256_loadu_si256((const __m256i *)(a[b].qs+32*j));
                    struct k18_vec32 v=k18_decode32(small,p,j,y,nonzero!=NULL);
                    v.lo=_mm256_sub_epi16(v.lo,core[j].lo);
                    v.hi=_mm256_sub_epi16(v.hi,core[j].hi);
                    if (nonzero) {
                        const __m256i flags=_mm256_cmpeq_epi8(_mm256_packs_epi16(v.lo,v.hi),_mm256_setzero_si256());
                        *nonzero+=32u-__builtin_popcount((unsigned)_mm256_movemask_epi8(flags));
                        continue;
                    }
                    const __m256i any=_mm256_or_si256(v.lo,v.hi);
                    if (!_mm256_testz_si256(any,any))
                        sum=_mm256_add_epi32(sum,k18_dot32(v,y));
                }
                if (nonzero) continue;
                ggml_half d;
                memcpy(&d,p,sizeof(d));
                const __m256 scale=_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(d)*a[b].d);
                acc[e]=_mm256_fmadd_ps(scale,_mm256_cvtepi32_ps(sum),acc[e]);
            }
        }
        if (!nonzero) for (int e=0;e<count;++e) out[e][row]=0.125f*hsum_float_8(acc[e]);
    }
}

static uint64_t k18_thread_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)) return 0;
    return (uint64_t)t.tv_sec*1000000000u+(uint64_t)t.tv_nsec;
}

bool k18_live_probe(int slot, enum ggml_type type, int count, const uint8_t *const weights[],
                    size_t stride, const void *act) {
    const bool small=type==GGML_TYPE_IQ2_S;
    if (count<2 || count>10 || (!small && type!=GGML_TYPE_IQ2_XXS) ||
        stride!=10*(small ? sizeof(block_iq2_s) : sizeof(block_iq2_xxs))) return false;
    float reference[10][16],trial[10][16];
    // Alternate order across two pairs. No file reads, packing, random inputs
    // or external data. Both timings cover the same number of complete rows.
    uint64_t elapsed[2][2]={{0,0},{0,0}},nonzero=0;
    for (int round=0;round<2;++round) {
        for (int h=0;h<2;++h) {
            const int which=(h+round+(slot&1))&1;
            const uint64_t start=k18_thread_ns();
            if (which) {
                if (small) k18_shared(true,count,weights,stride,act,trial,NULL);
                else       k18_shared(false,count,weights,stride,act,trial,NULL);
            } else {
                for (int e=0;e<count;++e) for (int row=0;row<16;++row) {
                    const uint8_t *p=weights[e]+row*stride;
                    if (small) ggml_vec_dot_iq2_s_q8_K(2560,&reference[e][row],0,p,0,act,0,1);
                    else ggml_vec_dot_iq2_xxs_q8_K(2560,&reference[e][row],0,p,0,act,0,1);
                }
            }
            __asm__ __volatile__("" : : "r"(reference),"r"(trial) : "memory");
            const uint64_t end=k18_thread_ns();
            if (!start || end<=start) return false;
            elapsed[round][which]=end-start;
        }
        if (memcmp(reference,trial,count*sizeof(trial[0]))) return false;
        for (int i=0;i<count;++i) for (int j=0;j<16;++j)
            if (!isfinite(trial[i][j])) return false;
    }
    // Untimed. Count signed coefficients, excluding the prototype itself.
    k18_shared(small,count,weights,stride,act,trial,&nonzero);
    fprintf(stderr,"K18_COMPUTE %d %d %d %llu %llu %llu %llu %llu\n",slot,small?2:1,count,
            (unsigned long long)nonzero,(unsigned long long)elapsed[0][0],
            (unsigned long long)elapsed[0][1],(unsigned long long)elapsed[1][0],
            (unsigned long long)elapsed[1][1]);
    return true;
}
