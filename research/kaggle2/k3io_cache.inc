// Inserted immediately after k3_cache_map. One immutable GGUF server, at
// most one matrix in flight. All storage below contains original packed bytes.
// One shared overflow area handles broad prefills without retaining their cold tail.
#include <errno.h>
#include <stdatomic.h>
#define KIO_MAX 176
#define KIO_WIDTH (544u*1024u)

struct kio_slot {
    unsigned char *arena;
    size_t cell;
    unsigned tick, used, limit;
    uint32_t last[512], recent[512], frequent[512];
    uint16_t cell_of[512];
};
struct kio_req {
    unsigned char *buf;
    off_t offset;
    size_t length, skip;
    int id;
};
struct kio_key { unsigned priority, last, id; };
static struct kio_slot kio_slots[144];
static struct kio_req kio_q[512];
static unsigned char *kio_scratch, *kio_address[512];
static int kio_n, kio_slot_id, kio_dfd=-1;
static uint64_t kio_resident, kio_max_resident, kio_bypass, kio_calls, kio_shrinks;
static uint64_t kio_prepared, kio_payload_bytes, kio_probe_bytes;
static _Atomic uint64_t kio_direct_reads, kio_buffered_reads, kio_read_bytes, kio_checks;
static _Atomic int kio_no_direct;
static unsigned kio_target = 146;

static int kio_order(const void *a, const void *b) {
    const struct kio_key *x=a, *y=b;
    if (x->priority!=y->priority) return x->priority<y->priority ? 1 : -1;
    if (x->last!=y->last) return x->last<y->last ? 1 : -1;
    return (int)x->id-(int)y->id;
}

static void *kio_alloc(size_t n) {
    void *p=mmap(NULL,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if (p==MAP_FAILED) return NULL;
#ifdef MADV_NOHUGEPAGE
    (void)madvise(p,n,MADV_NOHUGEPAGE);
#endif
    return p;
}

static void kio_open(void) {
    // Reopen the verified descriptor without changing the mapping's flags.
    // Use buffered positional reads on filesystems without direct I/O.
#ifdef O_DIRECT
    char path[64];
    snprintf(path,sizeof path,"/proc/self/fd/%d",k3_shard_fd);
    int fd=open(path,O_RDONLY|O_CLOEXEC|O_DIRECT);
    if (fd>=0) {
        struct stat a,b;
        if (!fstat(k3_shard_fd,&a) && !fstat(fd,&b) && a.st_ino==b.st_ino &&
            a.st_dev==b.st_dev && a.st_size==b.st_size && S_ISREG(a.st_mode)) {
            kio_dfd=fd;
        } else close(fd);
    }
#endif
    if (kio_dfd<0) atomic_store(&kio_no_direct,1);
    (void)posix_fadvise(k3_shard_fd,0,0,POSIX_FADV_RANDOM);
}

// "pool" retains a fixed LRU window. "adaptive" adjusts its window using
// the actual cgroup, including file cache. Never subtract it from the gate.
static unsigned kio_limit(int mode) {
    if (mode==3) return 140;
    if (kio_calls%144==0) {
        const char *path=getenv("K3_GROUP_USAGE");
        FILE *f=path ? fopen(path,"r") : NULL;
        uint64_t bytes=0;
        if (!f || fscanf(f,"%" SCNu64,&bytes)!=1) {
            ++k3_advice_errors;
            kio_target=128;
        } else {
            // One additional retained expert per projection costs about 66 MB.
            // Leave 680 MB for transient reads, allocator and sampling variation.
            uint64_t other=bytes>kio_resident ? bytes-kio_resident : 0;
            unsigned fit=other<15320000000ULL ? (unsigned)((15320000000ULL-other)/66900000) : 0;
            if (fit>150) fit=150;
            // Avoid a runaway miss storm on a host whose pre-existing cache
            // already exceeds the whole budget. The measured peak still fails.
            if (fit<96) fit=96;
            if (fit<kio_target) { kio_target=fit; ++kio_shrinks; }
            else if (bytes<14900000000ULL && kio_target<fit) ++kio_target;
        }
        if (f) fclose(f);
    }
    return kio_target;
}

static bool kio_plan(int slot, const uint8_t active[512], int mode) {
    struct k3_cache_slot *s=k3_slots+slot;
    struct kio_slot *c=kio_slots+slot;
    const size_t page=s->page, stride=s->stride;
    if (!s->base || page!=4096 || stride<2*page || stride>KIO_WIDTH-2*page) return false;
    if (!kio_scratch) {
        kio_scratch=kio_alloc((size_t)512*KIO_WIDTH);
        if (!kio_scratch) return false;
        kio_open();
    }
    if (!c->arena) {
        c->cell=((stride+2*page-2)/page)*page;
        c->arena=kio_alloc(c->cell*KIO_MAX);
        if (!c->arena) return false;
    }
    // Rank cached and current slices together. Mode 4 can use a cold
    // expert for this operation without evicting a more valuable resident.
    const unsigned limit=kio_limit(mode);
    ++kio_calls;
    ++c->tick;
    struct kio_key order[512];
    unsigned n=0;
    for (unsigned i=0;i<512;i++) {
        if (mode==4) {
            c->recent[i]=c->recent[i]*7/8 + 128*active[i];
            c->frequent[i]=c->frequent[i]*63/64 + 32*active[i];
        }
        if (active[i]) c->last[i]=c->tick;
        if (active[i] || c->cell_of[i]) {
            unsigned priority=mode==3 ? c->last[i] : c->recent[i]+c->frequent[i];
            order[n++]=(struct kio_key){priority,c->last[i],i};
        }
    }
    qsort(order,n,sizeof *order,kio_order);
    uint8_t keep[512]={0}, taken[KIO_MAX]={0};
    for (unsigned j=0;j<n && j<limit;j++) keep[order[j].id]=1;
    memset(kio_address,0,sizeof kio_address);
    kio_n=0;
    kio_slot_id=slot;
    unsigned scratch=0;
    // Pin all current hits until the next dispatch. A hit which falls
    // outside the new window is copied once to temporary packed storage.
    for (unsigned i=0;i<512;++i) {
        if (!c->cell_of[i]) continue;
        const unsigned key=c->cell_of[i]-1;
        if (key>=KIO_MAX) return false;
        unsigned char *p=c->arena+key*c->cell;
        const size_t skip=(s->offset+(off_t)(i*stride))%page;
        if (active[i]) {
            if (keep[i]) kio_address[i]=p+skip;
            else {
                kio_address[i]=kio_scratch+(size_t)scratch++*KIO_WIDTH+skip;
                memcpy(kio_address[i],p+skip,stride);
            }
        }
        if (keep[i]) {
            taken[key]=1;
        } else {
            c->cell_of[i]=0;
            ++k3_drops;
        }
    }
    unsigned key=0;
    for (unsigned i=0;i<512;++i) {
        if (!active[i]) continue;
        const bool repeat=s->seen[i]!=0;
        if (repeat) ++k3_repeats;
        else { ++k3_first; s->seen[i]=1; }
        if (kio_address[i]) { ++k3_hits; continue; }
        ++k3_misses;
        if (repeat) { ++k3_reload; k3_reload_bytes+=stride; }
        unsigned char *p;
        if (keep[i]) {
            while (key<KIO_MAX && taken[key]) ++key;
            if (key>=KIO_MAX) return false;
            taken[key]=1;
            c->cell_of[i]=(uint16_t)(key+1);
            p=c->arena+key*c->cell;
        } else {
            p=kio_scratch+(size_t)scratch++*KIO_WIDTH;
            ++kio_bypass;
        }
        const off_t off=s->offset+(off_t)(i*stride);
        const size_t skip=off%page, length=(skip+stride+page-1)/page*page;
        if (length>c->cell || length>KIO_WIDTH || kio_n>=512) return false;
        kio_address[i]=p+skip;
        kio_q[kio_n++]=(struct kio_req){p,off-(off_t)skip,length,skip,(int)i};
        kio_payload_bytes+=stride;
        ++kio_prepared;
    }
    // Release vacated cells if the controller has reduced the budget.
    if (limit<c->limit || c->used>limit) {
        for (unsigned i=0;i<KIO_MAX;i++) {
            if (!taken[i] && madvise(c->arena+i*c->cell,c->cell,MADV_DONTNEED))
                ++k3_advice_errors;
        }
    }
    kio_resident-=c->used*c->cell;
    c->limit=limit;
    c->used=n<limit ? n : limit;
    kio_resident+=c->used*c->cell;
    if (kio_resident>kio_max_resident) kio_max_resident=kio_resident;
    return true;
}

static void k3_fill(int slot, int ith, int nth) {
    GGML_ASSERT(slot==kio_slot_id && ith>=0 && ith<nth);
    const struct k3_cache_slot *s=k3_slots+slot;
    for (int i=ith;i<kio_n;i+=nth) {
        const struct kio_req r=kio_q[i];
        ssize_t n=-1;
        if (!atomic_load(&kio_no_direct)) {
            do n=pread(kio_dfd,r.buf,r.length,r.offset); while (n<0 && errno==EINTR);
            if (n<0 && (errno==EINVAL || errno==ENOTSUP || errno==EOPNOTSUPP)) {
                atomic_store(&kio_no_direct,1);
            } else {
                GGML_ASSERT(n>0 && (size_t)n>=r.skip+s->stride);
                atomic_fetch_add(&kio_direct_reads,1);
                atomic_fetch_add(&kio_read_bytes,(uint64_t)n);
            }
        }
        if (n<0) {
            size_t done=0;
            while (done<s->stride) {
                ssize_t got=pread(k3_shard_fd,r.buf+r.skip+done,s->stride-done,
                                  r.offset+(off_t)(r.skip+done));
                if (got<0 && errno==EINTR) continue;
                GGML_ASSERT(got>0);
                done+=(size_t)got;
            }
            atomic_fetch_add(&kio_buffered_reads,1);
            atomic_fetch_add(&kio_read_bytes,done);
            (void)posix_fadvise(k3_shard_fd,r.offset,(off_t)r.length,POSIX_FADV_DONTNEED);
        }
        // Validate a whole cold slice per tensor against its original mapping
        // before first use. This check contributes to OS read counters.
        if (i==0 && kio_slots[slot].tick==1) {
            const void *src=(const void *)(s->base+(size_t)r.id*s->stride);
            GGML_ASSERT(!memcmp(src,r.buf+r.skip,s->stride));
            kio_probe_bytes+=s->stride;
            atomic_fetch_add(&kio_checks,1);
        }
    }
}

static const void *k3_data(int slot, int expert, const void *original) {
    GGML_ASSERT(slot==kio_slot_id && (unsigned)expert<512);
    const struct k3_cache_slot *s=k3_slots+slot;
    GGML_ASSERT((uintptr_t)original==s->base+(size_t)expert*s->stride);
    GGML_ASSERT(kio_address[expert]);
    return kio_address[expert];
}

static inline void kio_report(void) {
    // Called by worker zero after the fill barrier. Only completed reads
    // enter the log. OS read_bytes is measured independently for each request.
    if (kio_calls%144) return;
    fprintf(stderr,"K3_IO prepared=%" PRIu64 " direct=%" PRIu64 " buffered=%" PRIu64
            " bytes=%" PRIu64 " payload=%" PRIu64 " bypass=%" PRIu64
            " checks=%" PRIu64 " probe_bytes=%" PRIu64 " resident=%" PRIu64
            " peak=%" PRIu64 " shrinks=%" PRIu64 " target=%u\n",
            kio_prepared,atomic_load(&kio_direct_reads),atomic_load(&kio_buffered_reads),
            atomic_load(&kio_read_bytes),kio_payload_bytes,kio_bypass,atomic_load(&kio_checks),
            kio_probe_bytes,kio_resident,kio_max_resident,kio_shrinks,k3_mode()==3 ? 140 : kio_target);
    fflush(stderr);
}
