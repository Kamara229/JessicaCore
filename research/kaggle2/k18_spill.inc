// A fixed core per projection can also serve any other routed expert.
// Never sacrifice a shorter K17 encoding. Probe at most 128 bytes of a
// typical dissimilar record before rejecting sparse storage early.
static struct {
    uint64_t offers, attempts, kept, live, narrower, restored, restored_bytes;
} k18_spill;
static uint8_t k18_candidate[K18_MAX], k18_validation[K18_MAX];

static void k18_correct(int slot,const uint8_t *delta,size_t bytes,uint8_t *out,size_t n) {
    const uint8_t *base=k18_groups[slot].data;
    size_t pos=n/8;
    GGML_ASSERT(base && pos<=bytes && bytes<n);
    for (size_t i=0;i<n;i+=8) {
        unsigned mask=delta[i/8];
        for (unsigned k=0;k<8;++k) {
            uint8_t v=0;
            if ((mask>>k)&1u) {
                GGML_ASSERT(pos<bytes);
                v=delta[pos++];
            }
            out[i+k]=base[i+k]^v;
        }
    }
    GGML_ASSERT(pos==bytes);
}

static size_t k18_offer(int slot,const uint8_t *data,size_t n,size_t best) {
    if (!k18_enabled || !k18_groups[slot].data) return 0;
    const uint8_t *base=k18_groups[slot].data;
    ++k18_spill.offers;
    unsigned diff=0;
    for (unsigned j=0;j<128;j++) {
        const size_t i=(j*n)/128+(j*47u)%257;
        diff+=base[i]!=data[i];
    }
    if (diff>=112) return 0;
    ++k18_spill.attempts;
    size_t pos=n/8;
    for (size_t i=0;i<n;i+=8) {
        unsigned mask=0;
        for (unsigned k=0;k<8;++k) {
            uint8_t v=data[i+k]^base[i+k];
            if (!v) continue;
            if (pos+1>=best) return 0;
            mask|=1u<<k;
            k18_candidate[pos++]=v;
        }
        k18_candidate[i/8]=(uint8_t)mask;
    }
    k18_correct(slot,k18_candidate,pos,k18_validation,n);
    GGML_ASSERT(!memcmp(k18_validation,data,n));
    ++k18_spill.kept;
    ++k18_spill.live;
    k18_spill.narrower+=best-pos;
    return pos;
}
