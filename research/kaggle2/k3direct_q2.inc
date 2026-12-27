// Included after the pinned ggml x86 quants.c, AVX2 + FMA.
// All four rows use the same Q8_0 input. For each lane compute
// sum(code * y) - sum(y) in integers, including the y = -128 case.
// The only unpacked values are short-lived SIMD registers.
static inline __m256i k3_q2_bias(__m256i y) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    const __m256i z = _mm256_setzero_si256();
    return _mm256_sub_epi32(z, _mm256_dpbusd_epi32(z, _mm256_set1_epi8(1), y));
#elif defined(__AVXVNNI__)
    const __m256i z = _mm256_setzero_si256();
    return _mm256_sub_epi32(z, _mm256_dpbusd_avx_epi32(z, _mm256_set1_epi8(1), y));
#else
    return _mm256_maddubs_epi16(_mm256_set1_epi8(1), y);
#endif
}

static inline __m256 k3_q2_partial(const uint8_t *p, __m256i y, __m256i bias) {
    const __m256i codes = q2_0_unpack_32_avx2(p);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(bias, codes, y));
#elif defined(__AVXVNNI__)
    return _mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(bias, codes, y));
#else
    const __m256i pairs = _mm256_sub_epi16(_mm256_maddubs_epi16(codes, y), bias);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
#endif
}

static void k3_q2_rows(int n, int rows, float *out, const void *weights, size_t stride, const void *act) {
    assert(n % QK2_0 == 0 && rows >= 1 && rows <= 16);
    const uint8_t *x = (const uint8_t *)weights;
    const block_q8_0 *y = (const block_q8_0 *)act;
    const int nb = n/QK2_0;
    int r = 0;
    for (; r+4 <= rows; r+=4, x+=4*stride) {
        __m256 sum[4];
        // Match the even and odd FMA chains in ggml_vec_dot_q2_0_q8_0.
        for (int odd = 0; odd < 2; ++odd) {
            __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(),
                              _mm256_setzero_ps(), _mm256_setzero_ps() };
            for (int b = odd; b < nb; b+=2) {
                const block_q8_0 *a = y+2*b;
                const __m256i y0 = _mm256_loadu_si256((const __m256i *)a[0].qs);
                const __m256i y1 = _mm256_loadu_si256((const __m256i *)a[1].qs);
                const __m256i bias0 = k3_q2_bias(y0), bias1 = k3_q2_bias(y1);
                const float s0 = GGML_CPU_FP16_TO_FP32(a[0].d);
                const float s1 = GGML_CPU_FP16_TO_FP32(a[1].d);
                for (int j = 0; j < 4; ++j) {
                    const block_q2_0 *w = (const block_q2_0 *)(x+j*stride)+b;
                    const float d = GGML_CPU_FP16_TO_FP32(w->d);
                    acc[j] = _mm256_fmadd_ps(_mm256_set1_ps(d*s0), k3_q2_partial(w->qs, y0, bias0), acc[j]);
                    acc[j] = _mm256_fmadd_ps(_mm256_set1_ps(d*s1), k3_q2_partial(w->qs+8, y1, bias1), acc[j]);
                }
            }
            for (int j = 0; j < 4; ++j) {
                if (odd == 0) sum[j] = acc[j];
                else out[r+j] = hsum_float_8(_mm256_add_ps(sum[j], acc[j]));
            }
        }
    }
    // Partial tiles never read beyond the final expert row.
    for (; r < rows; ++r, x+=stride) {
        __m256 e = _mm256_setzero_ps(), o = _mm256_setzero_ps();
        const block_q2_0 *w = (const block_q2_0 *)x;
        for (int b = 0; b < nb; ++b) {
            if (b & 1) o = q2_0_acc_block_avx2(w+b, y+2*b, o);
            else       e = q2_0_acc_block_avx2(w+b, y+2*b, e);
        }
        out[r] = hsum_float_8(_mm256_add_ps(e, o));
    }
}
