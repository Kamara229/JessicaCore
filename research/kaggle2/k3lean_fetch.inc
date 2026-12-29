// One server, one graph. The sole planner prepares a batch and waits at the
// existing dispatch boundary. Threads issue read-only positional IO only.
#include <pthread.h>
enum { LEAN_MAX=16, LEAN_AHEAD=128, LEAN_TOTAL=512+2*LEAN_AHEAD };
struct lean_item {
    struct kio_req r;
    int slot;
    size_t bytes;
};
struct lean_span {
    struct lean_item *items[4];
    int n;
};
static struct lean_item lean_now[512], lean_next[2*LEAN_AHEAD];
static struct lean_item *lean_lookup[3][512];
static struct lean_span lean_spans[LEAN_TOTAL];
static uint8_t lean_ready[512], lean_mask[512], lean_matched[48];
static unsigned char *lean_scratch;
static int lean_workers, lean_cursor, lean_count, lean_pending;
static int lean_layer=-1, lean_parts, lean_same, lean_n;
static uint64_t lean_used, lean_issued, lean_batches, lean_skipped, lean_discard_bytes;
static pthread_mutex_t lean_lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t lean_work=PTHREAD_COND_INITIALIZER, lean_finish=PTHREAD_COND_INITIALIZER;

static void lean_read(struct lean_span *span) {
    const int n=span->n;
    const off_t pos=span->items[0]->r.offset;
    struct iovec v[4];
    size_t total=0, min_bytes=0;
    for (int j=0;j<n;++j) {
        struct lean_item *it=span->items[j];
        const struct kio_req *r=&it->r;
        const struct k3_cache_slot *s=k3_slots+it->slot;
        const size_t omit=j && r->skip ? s->page : 0;
        GGML_ASSERT(r->offset+(off_t)omit==pos+(off_t)total);
        v[j].iov_base=r->buf+omit;
        v[j].iov_len=r->length-omit;
        total+=v[j].iov_len;
        min_bytes=(size_t)(r->offset-pos)+r->skip+s->stride;
    }
    ssize_t got;
    if (n==1) {
        do got=kl_pread(kio_dfd,v[0].iov_base,total,pos); while (got<0 && errno==EINTR);
    } else {
        do {
            got=preadv(kio_dfd,v,n,pos);
            atomic_fetch_add(&kl_calls,1);
            atomic_fetch_add(&kl_vectors,1);
        } while (got<0 && errno==EINTR);
        if (got>0) atomic_fetch_add(&kl_bytes,(uint64_t)got);
    }
    if (got<0 || (size_t)got<min_bytes) {
        // Nothing from a short group is published. The original loader
        // still owns every unresolved demand and handles errors/EOF.
        atomic_fetch_add(&kl_fallbacks,1);
        return;
    }
    atomic_fetch_add(&kl_joined,n-1);
    for (int j=0;j<n;++j) {
        struct lean_item *it=span->items[j];
        if (j && it->r.skip) {
            const struct kio_req *prev=&span->items[j-1]->r;
            const size_t page=k3_slots[it->slot].page;
            memcpy(it->r.buf,prev->buf+prev->length-page,page);
        }
        it->bytes=v[j].iov_len;
        if (j==n-1) it->bytes-=total-(size_t)got;
    }
}

static void *lean_reader(void *unused) {
    (void)unused;
    pthread_mutex_lock(&lean_lock);
    for (;;) {
        while (lean_cursor>=lean_count) pthread_cond_wait(&lean_work,&lean_lock);
        struct lean_span *span=lean_spans+lean_cursor++;
        pthread_mutex_unlock(&lean_lock);
        lean_read(span);
        pthread_mutex_lock(&lean_lock);
        if (--lean_pending==0) pthread_cond_signal(&lean_finish);
    }
    return NULL;
}

static void lean_start(void) {
    static int tried;
    if (tried) return;
    tried=1;
    const char *configured=getenv("K3_LEAN_IO");
    if (!configured) return;
    int n=atoi(configured);
    if (n<1 || n>LEAN_MAX) return;
    lean_scratch=kio_alloc((size_t)2*LEAN_AHEAD*KIO_WIDTH);
    if (!lean_scratch) return;
    pthread_attr_t attr;
    if (pthread_attr_init(&attr)) return;
    if (pthread_attr_setdetachstate(&attr,PTHREAD_CREATE_DETACHED) ||
        pthread_attr_setstacksize(&attr,512u*1024u)) {
        pthread_attr_destroy(&attr);
        return;
    }
    for (int j=0;j<n;++j) {
        pthread_t t;
        if (pthread_create(&t,&attr,lean_reader,NULL)) break;
        ++lean_workers;
    }
    pthread_attr_destroy(&attr);
}

static void lean_enqueue(struct lean_item *it, int *count) {
    if (*count) {
        struct lean_span *last=lean_spans+(*count-1);
        struct lean_item *prev=last->items[last->n-1];
        if (last->n<4 && prev->slot==it->slot && prev->r.id+1==it->r.id) {
            last->items[last->n++]=it;
            return;
        }
    }
    GGML_ASSERT(*count<LEAN_TOTAL);
    struct lean_span *s=lean_spans+(*count)++;
    s->items[0]=it;
    s->n=1;
}

static void lean_plan(int slot, const uint8_t active[512]) {
    memset(lean_ready,0,sizeof lean_ready);
    if (kio_dfd<0 || atomic_load(&kio_no_direct)) return;
    lean_start();
    if (!lean_workers) return;
    const int layer=slot/3, part=slot%3;
    const int first=layer!=lean_layer || (lean_parts & (1<<part));
    int count=0, previous=0;
    if (first) {
        // Speculate only after this layer demonstrated identical IDs in
        // all three projections on a preceding pass. Never infer a new ID.
        if (lean_layer>=0) lean_matched[lean_layer]=lean_parts==7 && lean_same;
        for (int i=0;i<lean_n;++i) if (lean_next[i].bytes) {
            ++lean_skipped;
            lean_discard_bytes+=lean_next[i].bytes;
        }
        previous=lean_n;
        lean_n=0;
        memset(lean_lookup,0,sizeof lean_lookup);
        lean_parts=0;
        lean_layer=layer;
        lean_same=1;
        memcpy(lean_mask,active,sizeof lean_mask);
    } else if (memcmp(lean_mask,active,sizeof lean_mask)) lean_same=0;
    lean_parts|=1<<part;
    for (int i=0;i<kio_n;++i) {
        const struct kio_req r=kio_q[i];
        struct lean_item *next=lean_lookup[part][r.id];
        struct lean_item *cur=lean_now+i;
        *cur=(struct lean_item){r,slot,0};
        if (next && next->bytes && next->slot==slot && next->r.id==r.id &&
            next->r.offset==r.offset && next->r.length==r.length && next->r.skip==r.skip) {
            memcpy(r.buf+r.skip,next->r.buf+r.skip,k3_slots[slot].stride);
            cur->bytes=next->bytes;
            next->bytes=0;
            ++lean_used;
        } else lean_enqueue(cur,&count);
    }
    if (first && lean_matched[layer]) {
        for (int p=0;p<3;++p) if (p!=part) {
            const int other=3*layer+p;
            const struct k3_cache_slot *s=k3_slots+other;
            if (!s->base || s->page!=4096 || !kio_slots[other].arena) continue;
            int selected=0;
            for (int i=0;i<512 && selected<LEAN_AHEAD;++i) {
                if (!active[i] || kio_slots[other].cell_of[i]) continue;
                const off_t off=s->offset+(off_t)((size_t)i*s->stride);
                const size_t skip=off%s->page;
                const size_t len=(skip+s->stride+s->page-1)/s->page*s->page;
                GGML_ASSERT(len<=KIO_WIDTH && lean_n<2*LEAN_AHEAD);
                unsigned char *dst=lean_scratch+(size_t)lean_n*KIO_WIDTH;
                struct lean_item *it=lean_next+lean_n++;
                *it=(struct lean_item){{dst,off-(off_t)skip,len,skip,i},other,0};
                lean_lookup[p][i]=it;
                lean_enqueue(it,&count);
                ++selected;
                ++lean_issued;
            }
        }
    }
    if (previous>lean_n && madvise(lean_scratch+(size_t)lean_n*KIO_WIDTH,
            (size_t)(previous-lean_n)*KIO_WIDTH,MADV_DONTNEED)) ++k3_advice_errors;
    if (count) {
        ++lean_batches;
        pthread_mutex_lock(&lean_lock);
        lean_cursor=0;
        lean_count=lean_pending=count;
        pthread_cond_broadcast(&lean_work);
        while (lean_pending) pthread_cond_wait(&lean_finish,&lean_lock);
        pthread_mutex_unlock(&lean_lock);
    }
    // Only exact, fulfilled demands enter the ordinary Pool counters.
    // kl_calls / kl_bytes include all actual IO, including discarded reads.
    for (int i=0;i<kio_n;++i) if (lean_now[i].bytes) {
        lean_ready[i]=1;
        atomic_fetch_add(&kio_direct_reads,1);
        atomic_fetch_add(&kio_read_bytes,lean_now[i].bytes);
    }
}
