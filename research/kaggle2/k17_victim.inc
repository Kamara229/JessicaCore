// Exact victim bank. The GGML planner is the sole writer and reader.
// The async jobs do not reference this bank, even for speculative siblings.
#define K17_SECOND 1
enum { K17_WAYS=16, K17_Q=460800, K17_MAIN=409600 };
struct k17_entry {
    unsigned char *buf;
    unsigned tag, len;
    uint64_t check;
};
struct k17_set {
    struct k17_entry cells[K17_WAYS];
    unsigned hand;
};
static struct k17_set k17_sets[144];
static unsigned char k17_book[256], k17_rank[256], k17_verify[K17_Q];
static int k17_enabled, k17_fit;
static uint64_t k17_records, k17_packed, k17_saved, k17_raw, k17_served, k17_served_bytes;
static uint64_t k17_pages, k17_high, k17_qhits, k17_checked, k17_qtrials, k17_live;

static void k17_train(const unsigned char *p) {
    uint32_t hist[256]={0};
    for (size_t off=0;off<K17_Q;off+=18)
        for (unsigned i=2;i<18;i++) ++hist[p[off+i]];
    for (unsigned i=0;i<256;i++) {
        unsigned j=i;
        while (j && hist[k17_book[j-1]]<hist[i]) {
            k17_book[j]=k17_book[j-1];
            --j;
        }
        k17_book[j]=(unsigned char)i;
    }
    for (unsigned i=0;i<256;i++) k17_rank[k17_book[i]]=(unsigned char)i;
    k17_fit=1;
}

// 84 primary ranks, 43 prefixes with four exact continuations per prefix.
// The two FP16 bytes per 64 weights remain verbatim. Abort encoding before
// an expansion. No bits of a failed attempt are published.
static size_t k17_pack_record(unsigned char *dst,const unsigned char *p) {
    if (!k17_fit) k17_train(p);
    size_t pos=0,t=K17_MAIN;
    unsigned tail=0,shift=0;
    for (size_t i=0;i<K17_Q;i+=18) {
        dst[pos++]=p[i]; dst[pos++]=p[i+1];
        for (unsigned g=0;g<2;g++) {
            uint64_t codes=0;
            for (unsigned j=0;j<8;j++) {
                unsigned id=k17_rank[p[i+2+8*g+j]];
                if (id>=84) {
                    tail|=(id&3)<<shift;
                    shift+=2;
                    if (shift==8) {
                        if (t>=K17_Q-1) return 0;
                        dst[t++]=(unsigned char)tail;
                        shift=tail=0;
                    }
                    id=84+((id-84)>>2);
                }
                codes|=(uint64_t)id<<(7*j);
            }
            memcpy(dst+pos,&codes,7);
            pos+=7;
        }
    }
    GGML_ASSERT(pos==K17_MAIN);
    if (shift) {
        if (t>=K17_Q-1) return 0;
        dst[t++]=(unsigned char)tail;
    }
    return t;
}

static void k17_unpack_record(unsigned char *out,const unsigned char *p,size_t n) {
    GGML_ASSERT(k17_fit && n>=K17_MAIN && n<K17_Q);
    size_t pos=0,t=K17_MAIN;
    unsigned shift=0;
    for (size_t i=0;i<K17_Q;i+=18) {
        out[i]=p[pos++]; out[i+1]=p[pos++];
        for (unsigned g=0;g<2;g++) {
            uint64_t codes=0;
            memcpy(&codes,p+pos,7);
            pos+=7;
            for (unsigned j=0;j<8;j++,codes>>=7) {
                unsigned id=(unsigned)(codes&127u);
                if (id>=84) {
                    GGML_ASSERT(t<n && id<127);
                    id=84+4*(id-84)+((p[t]>>shift)&3);
                    shift+=2;
                    if (shift==8) { ++t; shift=0; }
                }
                out[i+2+8*g+j]=k17_book[id];
            }
        }
    }
    GGML_ASSERT(t+(shift!=0)==n && (!shift || !(p[t]>>shift)));
}

static struct k17_entry *k17_has(int slot,unsigned id) {
    if (!k17_enabled) return NULL;
    struct k17_set *s=k17_sets+slot;
    for (unsigned j=0;j<K17_WAYS;j++)
        if (s->cells[j].tag==id+1) return s->cells+j;
    return NULL;
}

static void k17_keep(int slot,unsigned id,const uint8_t *data,const uint8_t *active,size_t n) {
    if (!k17_enabled || (n!=K17_Q && n!=422400 && n!=524800)) return;
    // Grow only once the original pressure controller has freed real cells.
    const unsigned ways=atomic_load(&k14_pressure) && kio_resident<UINT64_C(4400000000) ? K17_WAYS : 4;
    struct k17_set *s=k17_sets+slot;
    for (unsigned it=0;it<ways;it++) {
        struct k17_entry *e=s->cells+((s->hand++)%ways);
        if (e->tag && active[e->tag-1]) continue;
        GGML_ASSERT(!k17_has(slot,id));
        const size_t cap=(n+4095)&~(size_t)4095;
        if (!e->buf) {
            e->buf=kio_alloc(cap);
            if (!e->buf) return;
        }
        size_t len=0;
        if (n==K17_Q) {
            ++k17_qtrials;
            len=k17_pack_record(e->buf,data);
        }
        if (len) {
            k17_unpack_record(k17_verify,e->buf,len);
            GGML_ASSERT(!memcmp(k17_verify,data,n));
            ++k17_packed;
            k17_saved+=n-len;
        } else {
            memcpy(e->buf,data,n);
            len=n;
            GGML_ASSERT(!memcmp(e->buf,data,n));
        }
        ++k17_checked;
        e->check=k141_check(data,n);
        const size_t live=(len+4095)&~(size_t)4095;
        if (live<cap) GGML_ASSERT(!madvise(e->buf+live,cap-live,MADV_DONTNEED));
        k17_pages-=((size_t)e->len+4095)&~(size_t)4095;
        k17_pages+=live;
        if (k17_pages>k17_high) k17_high=k17_pages;
        if (!e->tag) ++k17_live;
        e->tag=id+1;
        e->len=(unsigned)len;
        ++k17_records;
        k17_raw+=n;
        return;
    }
}

static int k17_restore(int slot,unsigned id,uint8_t *dst,size_t n) {
    struct k17_entry *e=k17_has(slot,id);
    if (!e) return 0;
    if (e->len==n) memcpy(dst,e->buf,n);
    else {
        GGML_ASSERT(n==K17_Q);
        k17_unpack_record(dst,e->buf,e->len);
        ++k17_qhits;
    }
    GGML_ASSERT(k141_check(dst,n)==e->check);
    ++k17_served;
    k17_served_bytes+=n;
    e->tag=0;
    --k17_live;
    const size_t bytes=((size_t)e->len+4095)&~(size_t)4095;
    GGML_ASSERT(!madvise(e->buf,bytes,MADV_DONTNEED));
    k17_pages-=bytes;
    e->len=0;
    return 1;
}
static void k17_report(void) {
    if (k17_enabled) fprintf(stderr,"K17_VICTIM %" PRIu64 " %" PRIu64 " %" PRIu64
        " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
        " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",k17_records,k17_qtrials,k17_packed,
        k17_checked,k17_raw,k17_saved,k17_served,k17_qhits,k17_served_bytes,k17_live,k17_pages,k17_high);
}
