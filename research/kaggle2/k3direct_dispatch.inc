// One CPU server per arm. The first worker updates policy before GGML's
// existing work barrier. The worker owning token 0, route 0, row 0 is the
// only writer for this projection's arithmetic witness.
extern bool k3_packed_rows(enum ggml_type, int, int, float *, const void *, size_t, const void *);
struct k3_witness { uint64_t decode, prefill, checked; int format; };
static struct k3_witness k3_projections[144];
static uint64_t k3_dispatch_count;

static int k3_slot_of(const struct ggml_tensor *w) {
    if (w->ne[2]!=512 || w->ne[3]!=1) return -1;
    const char *arm=getenv("K3_DIRECT");
    if (!arm || arm[0]=='0') return -1;
    int l=-1, end=0;
    char part[5];
    if (sscanf(w->name,"blk.%2d.ffn_%4[a-z]_exps.weight%n",&l,part,&end)!=2 ||
        !end || w->name[end] || l<0 || l>=48) return -1;
    const int p=!strcmp(part,"down") ? 0 : !strcmp(part,"gate") ? 1 : !strcmp(part,"up") ? 2 : -1;
    GGML_ASSERT(p>=0 && w->ne[0]*w->ne[1]==1638400 && ggml_is_contiguous(w));
    GGML_ASSERT(w->type==GGML_TYPE_IQ2_S || w->type==GGML_TYPE_IQ2_XXS || w->type==GGML_TYPE_Q2_0);
    return l*3+p;
}

static void k3_before(const struct ggml_tensor *w, const struct ggml_tensor *ids, int slot) {
    const bool bounded = getenv("K3_DIRECT")[0]=='2';
    if (bounded && !k3_cache_touch(w,ids,slot)) {
        fprintf(stderr,"K3_DIRECT_CACHE_INVALID slot=%d stride=%zu routes=%lld tokens=%lld\n",
                slot,w->nb[2],(long long)ids->ne[0],(long long)ids->ne[1]);
        GGML_ABORT("invalid expert mapping or route");
    }
    // The preceding tensor has completed on every thread. Summarize only
    // finished dot products, never the scheduled route count.
    if (++k3_dispatch_count % (144*8) != 0 && k3_dispatch_count!=145) return;
    uint64_t min_decode=UINT64_MAX, tests=0, prefills=0;
    int f[4]={0};
    for (int i=0;i<144;i++) {
        const struct k3_witness v=k3_projections[i];
        f[v.format]++;
        if (v.decode<min_decode) min_decode=v.decode;
        tests+=v.checked;
        prefills+=v.prefill;
    }
    fprintf(stderr, "K3_DIRECT mode=%d q2=%d xxs=%d s=%d min_decode=%llu prefill=%llu checked=%llu hits=%llu misses=%llu drops=%llu hints_failed=%llu\n",
            bounded?2:1, f[1],f[2],f[3], (unsigned long long)min_decode,
            (unsigned long long)prefills, (unsigned long long)tests,
            (unsigned long long)k3_hits,(unsigned long long)k3_misses,
            (unsigned long long)k3_drops,(unsigned long long)k3_advice_errors);
    fflush(stderr);
}

static void k3_verify(int slot, enum ggml_type type, int n, const void *weights, size_t stride,
                      const void *act, const float *out, int rows, bool decoding, ggml_vec_dot_t oracle) {
    struct k3_witness *v=&k3_projections[slot];
    v->format=type==GGML_TYPE_Q2_0 ? 1 : type==GGML_TYPE_IQ2_XXS ? 2 : 3;
    const uint64_t tick=decoding ? v->decode++ : v->prefill++;
    if (tick%64) return;
    for (int j=0;j<rows;j++) {
        float native;
        oracle(n,&native,0,(const char *)weights+j*stride,0,act,0,1);
        if (!isfinite(native) || memcmp(&native,out+j,sizeof native)) {
            fprintf(stderr,"K3_DIRECT_MISMATCH projection=%d row=%d\n",slot,j);
            GGML_ABORT("packed expert diverged from native");
        }
    }
    v->checked+=rows;
}
