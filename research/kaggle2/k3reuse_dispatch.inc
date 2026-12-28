// One CPU server per arm. The first worker updates policy before GGML's
// existing work barrier. The worker owning token 0, route 0, row 0 is the
// only writer for this projection's arithmetic witness.
extern bool k3_packed_rows(enum ggml_type, int, int, float *, const void *, size_t, const void *);
struct k3_witness { uint64_t decode, prefill, checked; int format; };
static struct k3_witness k3_projections[144];
static uint64_t k3_dispatch_count;

static int k3_slot_of(const struct ggml_tensor *w) {
    if (w->ne[2]!=512 || w->ne[3]!=1) return -1;
    int l=-1, end=0;
    char part[5];
    if (sscanf(w->name,"blk.%2d.ffn_%4[a-z]_exps.weight%n",&l,part,&end)!=2 ||
        !end || w->name[end] || l<0 || l>=48) return -1;
    const int p=!strcmp(part,"down") ? 0 : !strcmp(part,"gate") ? 1 : !strcmp(part,"up") ? 2 : -1;
    GGML_ASSERT(p>=0 && w->ne[0]*w->ne[1]==1638400 && ggml_is_contiguous(w));
    GGML_ASSERT(w->type==GGML_TYPE_IQ2_S || w->type==GGML_TYPE_IQ2_XXS || w->type==GGML_TYPE_Q2_0);
    return l*3+p;
}

static uint64_t k3_tiles, k3_batches, k3_single[144];
static int k3_kind[144];

static void k3_tiled(int slot) {
    GGML_ASSERT(slot>=0 && slot<144);
    ++k3_tiles;
}

static void k3_before(const struct ggml_tensor *w, const struct ggml_tensor *ids, int slot) {
    if (!k3_cache_touch(w,ids,slot)) {
        fprintf(stderr,"K3_REUSE_INVALID slot=%d stride=%zu routes=%lld tokens=%lld\n",
                slot,w->nb[2],(long long)ids->ne[0],(long long)ids->ne[1]);
        GGML_ABORT("invalid expert mapping or route");
    }
    k3_kind[slot]=w->type==GGML_TYPE_Q2_0 ? 1 : w->type==GGML_TYPE_IQ2_XXS ? 2 : 3;
    if (ids->ne[1]==1) ++k3_single[slot];
    else ++k3_batches;
    // Route and paging counters include the current projection. The arithmetic
    // witness counts only completed products up to the previous projection.
    if (++k3_dispatch_count % 144) return;
    uint64_t singles=UINT64_MAX, completed=UINT64_MAX, checked=0;
    int fmt[4]={0};
    for (int i=0;i<144;++i) {
        const struct k3_witness v=k3_projections[i];
        ++fmt[k3_kind[i]];
        if (k3_single[i]<singles) singles=k3_single[i];
        if (v.decode<completed) completed=v.decode;
        checked+=v.checked;
    }
    fprintf(stderr, "K3_REUSE mode=%d q2=%d xxs=%d s=%d single=%" PRIu64
            " prefill=%" PRIu64 " tiled=%" PRIu64 " packed=%" PRIu64 " checked=%" PRIu64
            " first=%" PRIu64 " repeats=%" PRIu64 " reloads=%" PRIu64 " reload_bytes=%" PRIu64
            " hits=%" PRIu64 " misses=%" PRIu64 " drops=%" PRIu64 " releases=%" PRIu64
            " hints=%" PRIu64 " probe_errors=%" PRIu64 " hints_failed=%" PRIu64 " routes=%" PRIu64 "\n",
            k3_mode(),fmt[1],fmt[2],fmt[3],singles,k3_batches,k3_tiles,completed,checked,
            k3_first,k3_repeats,k3_reload,k3_reload_bytes,k3_hits,k3_misses,k3_drops,
            k3_file_releases,k3_prefetch_bytes,k3_probe_errors,k3_advice_errors,k3_route);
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
