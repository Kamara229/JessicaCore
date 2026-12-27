// K3-DIRECT, appended to pinned ggml-cpu/arch/x86/quants.c.
// IQ grids stay in ggml's codebooks. Sign the shared Q8 activation in
// registers and sum integer contributions before applying the block scales.
// Keep the native eight-lane reduction and FMA order for exact comparison.
static inline int64_t k3_sign8(unsigned i) {
    int64_t v;
    memcpy(&v, keven_signs_q2xs + 8*(i & 127), sizeof v);
    return v;
}

static inline __m256i k3_xxs32(const block_iq2_xxs *w, int j, __m256i y) {
    const uint8_t *p = (const uint8_t *)w->qs + 8*j;
    uint32_t tag;
    memcpy(&tag, p+4, 4);
    const __m256i signs = _mm256_set_epi64x(k3_sign8(tag >> 21), k3_sign8(tag >> 14),
                                             k3_sign8(tag >> 7), k3_sign8(tag));
    const __m256i grid = _mm256_set_epi64x(iq2xxs_grid[p[3]], iq2xxs_grid[p[2]],
                                            iq2xxs_grid[p[1]], iq2xxs_grid[p[0]]);
    const __m256i pairs = _mm256_maddubs_epi16(grid, _mm256_sign_epi8(y, signs));
    return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1 + 2*(tag >> 28)));
}

static inline __m256i k3_s32(const block_iq2_s *w, int j, __m256i y) {
    const uint8_t *p = w->qs + 4*j;
    const unsigned h = w->qh[j];
    const __m256i grid = _mm256_set_epi64x(
        iq2s_grid[p[3] + ((h & 192) << 2)], iq2s_grid[p[2] + ((h & 48) << 4)],
        iq2s_grid[p[1] + ((h & 12) << 6)], iq2s_grid[p[0] + ((h & 3) << 8)]);
    uint32_t bits;
    memcpy(&bits, p + QK_K/8, 4);
    const __m256i lane = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                          0x0101010101010101LL, 0);
    const __m256i bit = _mm256_set1_epi64x((int64_t)UINT64_C(0x8040201008040201));
    const __m256i signs = _mm256_shuffle_epi8(_mm256_set1_epi32((int)bits), lane);
    const __m256i mask = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit), bit);
    const __m256i q = _mm256_sub_epi8(_mm256_xor_si256(y, mask), mask);
    const int scales = w->scales[j];
    const __m256i mult = MM256_SET_M128I(_mm_set1_epi16(1 + 2*(scales>>4)),
                                         _mm_set1_epi16(1 + 2*(scales & 15)));
    return _mm256_madd_epi16(_mm256_maddubs_epi16(grid, q), mult);
}

// Each Q8 group is shared across two output rows. Never materialize a
// dequantized row, even for the unpaired tail. The IQ type is compile-time.
static inline __attribute__((always_inline)) void k3_iq_rows(
        const bool small, int n, int rows, float *out, const void *weights,
        size_t stride, const block_q8_K *a) {
    const uint8_t *raw = (const uint8_t *)weights;
    const size_t block = small ? sizeof(block_iq2_s) : sizeof(block_iq2_xxs);
    for (int r=0; r<rows; r+=2) {
        const bool pair = r+1<rows;
        __m256 ac0 = _mm256_setzero_ps(), ac1 = _mm256_setzero_ps();
        for (int b=0; b<n/QK_K; b++) {
            const void *p = raw+r*stride+b*block;
            const void *q = raw+(r+pair)*stride+b*block;
            __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
            for (int j=0; j<QK_K/32; ++j) {
                const __m256i y = _mm256_loadu_si256((const __m256i *)(a[b].qs+32*j));
                s0 = _mm256_add_epi32(s0, small ? k3_s32(p,j,y) : k3_xxs32(p,j,y));
                if (pair) s1 = _mm256_add_epi32(s1, small ? k3_s32(q,j,y) : k3_xxs32(q,j,y));
            }
            ggml_half h0, h1;
            memcpy(&h0, p, sizeof h0);
            ac0 = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(h0)*a[b].d),
                                  _mm256_cvtepi32_ps(s0), ac0);
            if (pair) {
                memcpy(&h1, q, sizeof h1);
                ac1 = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(h1)*a[b].d),
                                      _mm256_cvtepi32_ps(s1), ac1);
            }
        }
        out[r]=0.125f*hsum_float_8(ac0);
        if (pair) out[r+1]=0.125f*hsum_float_8(ac1);
    }
}

bool k3_packed_rows(enum ggml_type type, int n, int rows, float *out, const void *weights,
                    size_t stride, const void *act) {
    if (rows<1 || rows>16 || n<=0) return false;
    switch (type) {
        case GGML_TYPE_Q2_0:
            if (n%QK2_0 || stride<sizeof(block_q2_0)*(n/QK2_0)) return false;
            k3_q2_rows(n,rows,out,weights,stride,act);
            return true;
        case GGML_TYPE_IQ2_XXS:
            if (n%QK_K || stride<sizeof(block_iq2_xxs)*(n/QK_K)) return false;
            k3_iq_rows(false,n,rows,out,weights,stride,act);
            return true;
        case GGML_TYPE_IQ2_S:
            if (n%QK_K || stride<sizeof(block_iq2_s)*(n/QK_K)) return false;
            k3_iq_rows(true,n,rows,out,weights,stride,act);
            return true;
        default: return false;
    }
}
