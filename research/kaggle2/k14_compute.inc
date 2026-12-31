// One Q8 activation shared between four independent output rows. Keep the
// exact K3 order of lane-wise integer sums, scaling, FMAs and final reduction.
void k14_decode4(int rows, float *out, const void *w, size_t stride, const void *x) {
    const uint8_t *base=w;
    const block_q8_K *a=x;
    int r=0;
    for (; r+3<rows; r+=4) {
        __m256 acc[4]={0};
        for (int i=0; i<2560/QK_K; ++i) {
            __m256i sum[4]={0};
            for (int j=0; j<QK_K/32; ++j) {
                const __m256i y=_mm256_loadu_si256((const __m256i *)(a[i].qs+32*j));
                #pragma GCC unroll 4
                for (int k=0;k<4;++k) {
                    const block_iq2_xxs *p=(const block_iq2_xxs *)(base+(r+k)*stride)+i;
                    sum[k]=_mm256_add_epi32(sum[k],k3_xxs32(p,j,y));
                }
            }
            #pragma GCC unroll 4
            for (int k=0;k<4;++k) {
                ggml_half d;
                memcpy(&d,base+(r+k)*stride+i*sizeof(block_iq2_xxs),sizeof(d));
                acc[k]=_mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(d)*a[i].d),
                                       _mm256_cvtepi32_ps(sum[k]),acc[k]);
            }
        }
        for (int k=0;k<4;++k) out[r+k]=0.125f*hsum_float_8(acc[k]);
    }
    if (r<rows) k3_iq_rows(false,2560,rows-r,out+r,base+r*stride,stride,a);
}

// Four inputs in the same routed expert chunk only. Load each packed grid,
// sign pattern and scale once. No new persistent data or expert predictions.
void k14_reuse4(int rows, float *out[4], const void *w, size_t stride, const void *x[4]) {
    const uint8_t *base=w;
    for (int r=0;r<rows;++r) {
        __m256 acc[4]={0};
        for (int i=0; i<2560/QK_K; ++i) {
            const uint8_t *p=base+r*stride+i*sizeof(block_iq2_xxs);
            ggml_half d;
            memcpy(&d,p,sizeof(d));
            const float scale=GGML_CPU_FP16_TO_FP32(d);
            __m256i sum[4]={0};
            for (int j=0; j<QK_K/32; ++j) {
                const uint8_t *q=p+sizeof(d)+8*j;
                uint32_t tag;
                memcpy(&tag,q+4,4);
                const __m256i grid=_mm256_set_epi64x(iq2xxs_grid[q[3]],iq2xxs_grid[q[2]],
                                                     iq2xxs_grid[q[1]],iq2xxs_grid[q[0]]);
                const __m256i sign=_mm256_set_epi64x(k3_sign8(tag>>21),k3_sign8(tag>>14),
                                                     k3_sign8(tag>>7),k3_sign8(tag));
                const __m256i mult=_mm256_set1_epi16(1+2*(tag>>28));
                #pragma GCC unroll 4
                for (int k=0;k<4;++k) {
                    const block_q8_K *a=x[k];
                    const __m256i y=_mm256_loadu_si256((const __m256i *)(a[i].qs+32*j));
                    const __m256i dot=_mm256_maddubs_epi16(grid,_mm256_sign_epi8(y,sign));
                    sum[k]=_mm256_add_epi32(sum[k],_mm256_madd_epi16(dot,mult));
                }
            }
            #pragma GCC unroll 4
            for (int k=0;k<4;++k) {
                const block_q8_K *a=x[k];
                acc[k]=_mm256_fmadd_ps(_mm256_set1_ps(scale*a[i].d),
                                       _mm256_cvtepi32_ps(sum[k]),acc[k]);
            }
        }
        for (int k=0;k<4;++k) out[k][r]=0.125f*hsum_float_8(acc[k]);
    }
}
