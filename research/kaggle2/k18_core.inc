// K18. Read only a fixed contiguous cohort, independently of any request.
// One GGML worker owns these immutable groups. K15 workers do not use them.
#include <time.h>
enum { K18_N=8, K18_MAX=524800 };
struct k18_group {
    uint8_t *data;
    unsigned start, root, len[K18_N], off[K18_N];
    uint64_t checksum[K18_N];
};
static struct k18_group k18_groups[144];
static int k18_enabled;
static struct {
    uint64_t groups, q, xxs, small, records, verified, sparse, raw, stored, pages;
    uint64_t loaded, first, repeats, corrections, restored, nonzero, read_ns, build_ns, apply_ns;
} k18_acc;

static uint64_t k18_now(void) {
    struct timespec t;
    GGML_ASSERT(!clock_gettime(CLOCK_MONOTONIC,&t));
    return (uint64_t)t.tv_sec*1000000000u+(uint64_t)t.tv_nsec;
}

static int k18_has(int slot, unsigned id) {
    if (!k18_enabled) return 0;
    const struct k18_group *g=k18_groups+slot;
    return g->data && id-g->start<K18_N;
}

// Use one existing record, chosen by sampled Hamming distance to all
// peers. It counts both as an expert and as the shared binary core.
static unsigned k18_medoid(const uint8_t *src, size_t n) {
    unsigned dist[K18_N]={0}, best=0;
    for (size_t pos=0;pos<n;pos+=512) {
        uint64_t a[K18_N];
        for (unsigned j=0;j<K18_N;j++) {
            memcpy(a+j,src+j*n+pos,8);
            for (unsigned i=0;i<j;i++) {
                unsigned d=(unsigned)__builtin_popcountll(a[i]^a[j]);
                dist[i]+=d; dist[j]+=d;
            }
        }
    }
    for (unsigned i=1;i<K18_N;i++) if (dist[i]<dist[best]) best=i;
    return best;
}

// For each aligned byte retain its exact difference from the shared record.
// Sparse format: one bit per byte and only nonzero XORs. Dense format:
// one byte per position. The latter saves no bytes and is reported as such.
static size_t k18_encode(uint8_t *dst,const uint8_t *core,const uint8_t *raw,size_t n) {
    size_t changed=0;
    for (size_t i=0;i<n;i++) changed+=core[i]!=raw[i];
    k18_acc.nonzero+=changed;
    if (changed+n/8>=n) {
        for (size_t i=0;i<n;i++) dst[i]=core[i]^raw[i];
        return n;
    }
    size_t pos=n/8;
    for (size_t i=0;i<n;i+=8) {
        unsigned bits=0;
        for (unsigned j=0;j<8;j++) {
            uint8_t v=core[i+j]^raw[i+j];
            if (v) { bits|=1u<<j; dst[pos++]=v; }
        }
        dst[i/8]=(uint8_t)bits;
    }
    GGML_ASSERT(pos==changed+n/8);
    ++k18_acc.sparse;
    return pos;
}

static void k18_decode(const struct k18_group *g,unsigned j,uint8_t *dst,size_t n) {
    const uint8_t *core=g->data,*delta=core+g->off[j];
    if (j==g->root) memcpy(dst,core,n);
    else if (g->len[j]==n) {
        for (size_t i=0;i<n;i++) dst[i]=core[i]^delta[i];
    } else {
        size_t pos=n/8;
        for (size_t i=0;i<n;i+=8) {
            const unsigned mask=delta[i/8];
            for (unsigned k=0;k<8;k++) {
                uint8_t v=0;
                if (mask&(1u<<k)) {
                    GGML_ASSERT(pos<g->len[j]);
                    v=delta[pos++];
                }
                dst[i+k]=core[i+k]^v;
            }
        }
        GGML_ASSERT(pos==g->len[j]);
    }
    GGML_ASSERT(k141_check(dst,n)==g->checksum[j]);
}

static void k18_build(int slot,const struct k3_cache_slot *s) {
    const size_t n=s->stride;
    struct k18_group *g=k18_groups+slot;
    GGML_ASSERT(!g->data && kio_dfd>=0 && s->page==4096);
    GGML_ASSERT(n==460800 || n==422400 || n==K18_MAX);
    // All three projections of each layer use the same expert IDs.
    g->start=K18_N*((29u*((unsigned)slot/3u))%(512u/K18_N));
    const off_t start=s->offset+(off_t)(g->start*n);
    const size_t skip=(size_t)(start%4096), raw=K18_N*n;
    const size_t span=(skip+raw+4095)&~(size_t)4095;
    const size_t cap=(raw+4095)&~(size_t)4095;
    const uint64_t t0=k18_now();
    uint8_t *slab=kio_alloc(span+n);
    GGML_ASSERT(slab);
    ssize_t got;
    do got=pread(kio_dfd,slab,span,start-(off_t)skip); while (got<0 && errno==EINTR);
    GGML_ASSERT(got>0 && (size_t)got>=skip+raw);
    const uint64_t t1=k18_now();
    k18_acc.loaded+=(size_t)got;
    const uint8_t *src=slab+skip;
    uint8_t *check=slab+span;
    g->root=k18_medoid(src,n);
    g->data=kio_alloc(cap);
    GGML_ASSERT(g->data);
    memcpy(g->data,src+g->root*n,n);
    size_t cursor=n;
    for (unsigned j=0;j<K18_N;j++) {
        const uint8_t *p=src+j*n;
        g->checksum[j]=k141_check(p,n);
        if (j==g->root) g->len[j]=(unsigned)n;
        else {
            GGML_ASSERT(cursor+n<=cap);
            g->off[j]=(unsigned)cursor;
            g->len[j]=(unsigned)k18_encode(g->data+cursor,g->data,p,n);
            cursor+=g->len[j];
        }
        k18_decode(g,j,check,n);
        GGML_ASSERT(!memcmp(check,p,n));
        ++k18_acc.verified;
    }
    const size_t live=(cursor+4095)&~(size_t)4095;
    if (live<cap) GGML_ASSERT(!munmap(g->data+live,cap-live));
    GGML_ASSERT(!munmap(slab,span+n));
    ++k18_acc.groups;
    k18_acc.q+=n==460800;
    k18_acc.xxs+=n==422400;
    k18_acc.small+=n==524800;
    k18_acc.records+=K18_N;
    k18_acc.raw+=raw;
    k18_acc.stored+=cursor;
    k18_acc.pages+=live;
    k18_acc.read_ns+=t1-t0;
    k18_acc.build_ns+=k18_now()-t1;
    GGML_ASSERT(k18_acc.pages<=UINT64_C(523000000));
}

static void k18_apply(int slot,unsigned id,uint8_t *dst,size_t n,bool repeat) {
    const uint64_t begin=k18_now();
    const struct k18_group *g=k18_groups+slot;
    unsigned j=id-g->start;
    GGML_ASSERT(j<K18_N && k3_slots[slot].stride==n);
    k18_decode(g,j,dst,n);
    if (repeat) ++k18_acc.repeats;
    else ++k18_acc.first;
    k18_acc.corrections+=j!=g->root;
    k18_acc.restored+=n;
    k18_acc.apply_ns+=k18_now()-begin;
}

static void k18_report(void) {
    if (!k18_enabled) return;
    fprintf(stderr,"K18_CORE %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
        " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
        " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
        " %" PRIu64 " %" PRIu64 " %" PRIu64 " %zu\n",
        k18_acc.groups,k18_acc.q,k18_acc.xxs,k18_acc.small,k18_acc.records,k18_acc.verified,
        k18_acc.sparse,k18_acc.raw,k18_acc.stored,k18_acc.pages,k18_acc.loaded,k18_acc.first,
        k18_acc.repeats,k18_acc.corrections,k18_acc.restored,k18_acc.nonzero,k18_acc.read_ns,
        k18_acc.build_ns,k18_acc.apply_ns,sizeof(k18_groups));
}
