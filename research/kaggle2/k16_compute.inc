// Kamara 1.6. Single-token MoE. Expand only one 256-weight codeword
// group at a time. All sums keep b12966's 8 lanes, scale and FMA order.
// Reconstitute the missing eighth sign of each 7-bit IQ2_XXS sign code
// from even parity. 32 independent sign octets from 8 tags in parallel.
static inline __m256i k16_expand(__m256i tags) {
    const __m256i b0=_mm256_and_si256(tags,_mm256_set1_epi32(0x7f));
    const __m256i b1=_mm256_and_si256(_mm256_slli_epi32(tags,1),_mm256_set1_epi32(0x7f00));
    const __m256i b2=_mm256_and_si256(_mm256_slli_epi32(tags,2),_mm256_set1_epi32(0x7f0000));
    const __m256i b3=_mm256_and_si256(_mm256_slli_epi32(tags,3),_mm256_set1_epi32(0x7f000000));
    const __m256i b=_mm256_or_si256(_mm256_or_si256(b0,b1),_mm256_or_si256(b2,b3));
    const __m256i parity=_mm256_broadcastsi128_si256(
        _mm_setr_epi8(0,-128,-128,0,-128,0,0,-128,-128,0,0,-128,0,-128,-128,0));
    const __m256i x=_mm256_and_si256(_mm256_xor_si256(b,_mm256_srli_epi16(b,4)),_mm256_set1_epi8(15));
    return _mm256_or_si256(b,_mm256_shuffle_epi8(parity,x));
}

// Keep the native sign-of-activation convention, even for signed -128.
static inline __m256i k16_signed(__m256i y, uint32_t bits) {
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    return _mm256_mask_sub_epi8(y,(__mmask32)bits,_mm256_setzero_si256(),y);
#else
    const __m256i lane=_mm256_set_epi64x(0x0303030303030303LL,0x0202020202020202LL,
                                        0x0101010101010101LL,0);
    const __m256i bit=_mm256_set1_epi64x((int64_t)UINT64_C(0x8040201008040201));
    const __m256i spread=_mm256_shuffle_epi8(_mm256_set1_epi32((int)bits),lane);
    const __m256i mask=_mm256_cmpeq_epi8(_mm256_and_si256(spread,bit),bit);
    return _mm256_sign_epi8(y,_mm256_or_si256(mask,_mm256_set1_epi8(1)));
#endif
}

static inline __attribute__((always_inline)) void k16_iq(
        bool small, int rows, float *out, const uint8_t *base, size_t stride, const block_q8_K *a) {
    const size_t block=small?sizeof(block_iq2_s):sizeof(block_iq2_xxs);
    for (int r=0;r<rows;++r,base+=stride) {
        __m256 acc=_mm256_setzero_ps();
        for (int i=0;i<2560/QK_K;++i) {
            const uint8_t *raw=base+i*block;
            const block_iq2_s *s=(const block_iq2_s *)raw;
            ggml_half d;
            memcpy(&d,raw,sizeof(d));
            uint32_t signs[8];
            __m256i scales;
            if (small) {
                memcpy(signs,s->qs+QK_K/8,sizeof(signs));
                const __m128i low=_mm_loadl_epi64((const __m128i *)s->scales);
                const __m128i both=_mm_unpacklo_epi64(low,_mm_srli_epi16(low,4));
                const __m128i codes=_mm_and_si128(both,_mm_set1_epi8(15));
                scales=_mm256_cvtepu8_epi16(_mm_add_epi8(_mm_slli_epi16(codes,1),_mm_set1_epi8(1)));
            } else {
                const uint8_t *p=raw+sizeof(d);
                const __m256i x=_mm256_loadu_si256((const __m256i *)p);
                const __m256i z=_mm256_loadu_si256((const __m256i *)(p+32));
                const __m256i tags=_mm256_permute4x64_epi64(
                    _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(x),
                        _mm256_castsi256_ps(z),_MM_SHUFFLE(3,1,3,1))),_MM_SHUFFLE(3,1,2,0));
                _mm256_storeu_si256((__m256i *)signs,k16_expand(tags));
                scales=_mm256_or_si256(_mm256_slli_epi32(_mm256_srli_epi32(tags,28),1),_mm256_set1_epi32(1));
            }
            __m256i even=_mm256_setzero_si256(),odd=even;
            #pragma GCC unroll 8
            for (int j=0;j<8;++j) {
                __m256i grid,mul;
                if (small) {
                    const uint8_t *p=s->qs+4*j;
                    const unsigned h=s->qh[j];
                    grid=_mm256_set_epi64x(iq2s_grid[p[3]+((h&192)<<2)],iq2s_grid[p[2]+((h&48)<<4)],
                                           iq2s_grid[p[1]+((h&12)<<6)],iq2s_grid[p[0]+((h&3)<<8)]);
                    mul=_mm256_shuffle_epi8(scales,get_scale_shuffle_k4(j));
                } else {
                    const uint8_t *p=raw+sizeof(d)+8*j;
                    grid=_mm256_set_epi64x(iq2xxs_grid[p[3]],iq2xxs_grid[p[2]],iq2xxs_grid[p[1]],iq2xxs_grid[p[0]]);
                    const __m256i v=_mm256_permutevar8x32_epi32(scales,_mm256_set1_epi32(j));
                    mul=_mm256_or_si256(v,_mm256_slli_epi32(v,16));
                }
                const __m256i y=_mm256_loadu_si256((const __m256i *)(a[i].qs+32*j));
                const __m256i dot=_mm256_maddubs_epi16(grid,k16_signed(y,signs[j]));
                const __m256i t=_mm256_madd_epi16(dot,mul);
                if (j&1) odd=_mm256_add_epi32(odd,t);
                else even=_mm256_add_epi32(even,t);
            }
            const __m256i sum=_mm256_add_epi32(even,odd);
            acc=_mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(d)*a[i].d),
                                _mm256_cvtepi32_ps(sum),acc);
        }
        out[r]=0.125f*hsum_float_8(acc);
    }
}

// Q2_0. Compute each activation's zero point correction only once per
// 16-row tile. Stream adjacent blocks into separate even/odd FMA chains.
static inline void k16_q2(int rows,float *out,const uint8_t *base,size_t stride,const block_q8_0 *a) {
    __m256i y[20],bias[20];
    float scale[20];
    for (int j=0;j<20;++j) {
        y[j]=_mm256_loadu_si256((const __m256i *)a[j].qs);
        bias[j]=k3_q2_bias(y[j]);
        scale[j]=GGML_CPU_FP16_TO_FP32(a[j].d);
    }
    for (int r=0;r<rows;++r,base+=stride) {
        __m256 sum[2]={_mm256_setzero_ps(),_mm256_setzero_ps()};
        const block_q2_0 *b=(const block_q2_0 *)base;
        #pragma GCC unroll 10
        for (int j=0;j<10;++j) {
            const float d=GGML_CPU_FP16_TO_FP32(b[j].d);
            #pragma GCC unroll 2
            for (int i=0;i<2;++i) {
                const int k=j*2+i;
                sum[j&1]=_mm256_fmadd_ps(_mm256_set1_ps(d*scale[k]),
                            k3_q2_partial(b[j].qs+i*8,y[k],bias[k]),sum[j&1]);
            }
        }
        out[r]=hsum_float_8(_mm256_add_ps(sum[0],sum[1]));
    }
}

bool k16_rows(enum ggml_type type,int n,int rows,float *out,const void *w,
              size_t stride,const void *a) {
    if (rows<1 || rows>16) return false;
    if (type==GGML_TYPE_Q2_0 && n==640 && stride>=10*sizeof(block_q2_0))
        k16_q2(rows,out,w,stride,a);
    else if (type==GGML_TYPE_IQ2_XXS && n==2560 && stride>=10*sizeof(block_iq2_xxs))
        k16_iq(false,rows,out,w,stride,a);
    else if (type==GGML_TYPE_IQ2_S && n==2560 && stride>=10*sizeof(block_iq2_s))
        k16_iq(true,rows,out,w,stride,a);
    else return false;
    return true;
}
