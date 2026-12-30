// Candidates compiled alongside K3. Use the same signed-byte convention,
// scale order, lane-wise FMA chains and final reduction as the x86 oracle.
// "pair" means TWO INPUTS routed to the same packed expert. Only grid,
// sign, and scale loads are shared. No dequantized table or extra weights.
static inline __attribute__((always_inline)) void k13_iq(
        bool small, bool pair, int n, int rows, float *out, float *other,
        const uint8_t *w, size_t stride, const block_q8_K *a, const block_q8_K *b) {
    const size_t block = small ? sizeof(block_iq2_s) : sizeof(block_iq2_xxs);
    for (int r=0;r<rows;++r,w+=stride) {
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        for (int i=0;i<n/QK_K;++i) {
            const uint8_t *raw = w+i*block;
            const block_iq2_s *s = (const block_iq2_s *)raw;
            ggml_half fp;
            memcpy(&fp,raw,sizeof fp);
            const float scale = GGML_CPU_FP16_TO_FP32(fp);
            __m256i sum0=_mm256_setzero_si256(),sum1=_mm256_setzero_si256();
            __m256i scales=_mm256_setzero_si256();
            if (small) {
                const __m128i low=_mm_loadl_epi64((const __m128i *)s->scales);
                const __m128i both=_mm_unpacklo_epi64(low,_mm_srli_epi16(low,4));
                const __m128i codes=_mm_and_si128(both,_mm_set1_epi8(15));
                scales=_mm256_cvtepu8_epi16(_mm_add_epi8(_mm_slli_epi16(codes,1),_mm_set1_epi8(1)));
            }
            #pragma GCC unroll 2
            for (int j=0;j<QK_K/32;++j) {
                __m256i grid,signs,mult;
                if (small) {
                    const uint8_t *p=s->qs+4*j;
                    const unsigned h=s->qh[j];
                    grid=_mm256_set_epi64x(iq2s_grid[p[3]+((h&192)<<2)],iq2s_grid[p[2]+((h&48)<<4)],
                                           iq2s_grid[p[1]+((h&12)<<6)],iq2s_grid[p[0]+((h&3)<<8)]);
                    int bits;
                    memcpy(&bits,p+QK_K/8,4);
                    const __m256i spread=_mm256_set_epi64x(0x0303030303030303LL,0x0202020202020202LL,
                                                           0x0101010101010101LL,0);
                    const __m256i mask=_mm256_set1_epi64x((int64_t)UINT64_C(0x8040201008040201));
                    const __m256i pattern=_mm256_shuffle_epi8(_mm256_set1_epi32(bits),spread);
                    signs=_mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(pattern,mask),mask),
                                          _mm256_set1_epi8(1));
                    mult=_mm256_shuffle_epi8(scales,get_scale_shuffle_k4(j));
                } else {
                    const uint8_t *p=raw+sizeof(fp)+8*j;
                    uint32_t tag;
                    memcpy(&tag,p+4,sizeof tag);
                    grid=_mm256_set_epi64x(iq2xxs_grid[p[3]],iq2xxs_grid[p[2]],iq2xxs_grid[p[1]],iq2xxs_grid[p[0]]);
                    signs=_mm256_set_epi64x(k3_sign8(tag>>21),k3_sign8(tag>>14),k3_sign8(tag>>7),k3_sign8(tag));
                    mult=_mm256_set1_epi16(1+2*(tag>>28));
                }
                const __m256i y=_mm256_loadu_si256((const __m256i *)(a[i].qs+32*j));
                const __m256i dot=_mm256_maddubs_epi16(grid,_mm256_sign_epi8(y,signs));
                sum0=_mm256_add_epi32(sum0,_mm256_madd_epi16(dot,mult));
                if (pair) {
                    const __m256i z=_mm256_loadu_si256((const __m256i *)(b[i].qs+32*j));
                    const __m256i dotb=_mm256_maddubs_epi16(grid,_mm256_sign_epi8(z,signs));
                    sum1=_mm256_add_epi32(sum1,_mm256_madd_epi16(dotb,mult));
                }
            }
            acc0=_mm256_fmadd_ps(_mm256_set1_ps(scale*a[i].d),_mm256_cvtepi32_ps(sum0),acc0);
            if (pair) acc1=_mm256_fmadd_ps(_mm256_set1_ps(scale*b[i].d),_mm256_cvtepi32_ps(sum1),acc1);
        }
        out[r]=0.125f*hsum_float_8(acc0);
        if (pair) other[r]=0.125f*hsum_float_8(acc1);
    }
}

// Stream both even and odd blocks in order. The compiler specializes the
// second activation away in decode mode. Q2_0 uses 2 Q8_0 groups per block.
static inline __m256 k13_q2_add(__m256i codes,const block_q8_0 *a,float d,__m256 acc) {
    const __m256i y=_mm256_loadu_si256((const __m256i *)a->qs);
    const __m256i dot=_mm256_maddubs_epi16(codes,y);
    const __m256i bias=_mm256_maddubs_epi16(_mm256_set1_epi8(1),y);
    const __m256i sum=_mm256_madd_epi16(_mm256_sub_epi16(dot,bias),_mm256_set1_epi16(1));
    return _mm256_fmadd_ps(_mm256_set1_ps(d*GGML_CPU_FP16_TO_FP32(a->d)),_mm256_cvtepi32_ps(sum),acc);
}

static inline __attribute__((always_inline)) void k13_q2(
        bool pair,int n,int rows,float *out,float *other,const uint8_t *w,size_t stride,
        const block_q8_0 *a,const block_q8_0 *b) {
    for (int r=0;r<rows;++r,w+=stride) {
        const block_q2_0 *x=(const block_q2_0 *)w;
        __m256 aa[2]={_mm256_setzero_ps(),_mm256_setzero_ps()};
        __m256 bb[2]={_mm256_setzero_ps(),_mm256_setzero_ps()};
        for (int i=0;i<n/QK2_0;i+=2) {
            #pragma GCC unroll 2
            for (int lane=0;lane<2;++lane) {
                if (i+lane>=n/QK2_0) break;
                const block_q2_0 *p=x+i+lane;
                const float d=GGML_CPU_FP16_TO_FP32(p->d);
                for (int j=0;j<2;++j) {
                    const __m256i codes=q2_0_unpack_32_avx2(p->qs+8*j);
                    const int k=(i+lane)*2+j;
                    aa[lane]=k13_q2_add(codes,a+k,d,aa[lane]);
                    if (pair) bb[lane]=k13_q2_add(codes,b+k,d,bb[lane]);
                }
            }
        }
        out[r]=hsum_float_8(_mm256_add_ps(aa[0],aa[1]));
        if (pair) other[r]=hsum_float_8(_mm256_add_ps(bb[0],bb[1]));
    }
}

bool k13_rows(enum ggml_type type,int n,int rows,float *out,float *other,
              const void *w,size_t stride,const void *a,const void *b) {
    if (rows<1 || rows>16 || n<=0 || (!!other != !!b)) return false;
    switch(type) {
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_S:
            if (n%QK_K || stride<(n/QK_K)*(type==GGML_TYPE_IQ2_S?sizeof(block_iq2_s):sizeof(block_iq2_xxs))) return false;
            if (type==GGML_TYPE_IQ2_S) {
                if (b) k13_iq(true,true,n,rows,out,other,w,stride,a,b);
                else k13_iq(true,false,n,rows,out,NULL,w,stride,a,NULL);
            } else {
                if (b) k13_iq(false,true,n,rows,out,other,w,stride,a,b);
                else k13_iq(false,false,n,rows,out,NULL,w,stride,a,NULL);
            }
            return true;
        case GGML_TYPE_Q2_0:
            if (n%QK2_0 || stride<(n/QK2_0)*sizeof(block_q2_0)) return false;
            if (b) k13_q2(true,n,rows,out,other,w,stride,a,b);
            else k13_q2(false,n,rows,out,NULL,w,stride,a,NULL);
            return true;
        default: return false;
    }
}
