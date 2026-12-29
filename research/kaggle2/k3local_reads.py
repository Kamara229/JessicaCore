"""Coalesce adjacent packed Pool misses on local storage without changing LRU decisions."""
import ast
from textwrap import indent
from k37prepare import replace

# The same projection has one stride. Its queue is sorted by expert number.
# A worker owns each entire group until the existing k3_fill barrier.
DECL = r"""
#include <sys/uio.h>
enum { KLOCAL_MAX = 4 };
static int kl_begin[513], kl_jobs;
static _Atomic uint64_t kl_calls, kl_bytes, kl_vectors, kl_joined, kl_fallbacks;
static _Atomic int kl_scalar;

static ssize_t kl_pread(int fd, void *buf, size_t len, off_t off) {
    ssize_t n=pread(fd,buf,len,off);
    atomic_fetch_add_explicit(&kl_calls,1,memory_order_relaxed);
    if (n>0) atomic_fetch_add_explicit(&kl_bytes,(uint64_t)n,memory_order_relaxed);
    return n;
}

static void kl_plan(void) {
    // Keep at least four independent jobs on broad queues. Small and
    // sparse requests stay on the original direct positional read path.
    const int width=(kio_n<8 || atomic_load_explicit(&kl_scalar,memory_order_relaxed))
                    ? 1 : kio_n<16 ? 2 : KLOCAL_MAX;
    kl_jobs=0;
    for (int i=0;i<kio_n;) {
        const int begin=i++;
        kl_begin[kl_jobs++]=begin;
        while (i<kio_n && i-begin<width && kio_q[i].id==kio_q[i-1].id+1) ++i;
    }
    kl_begin[kl_jobs]=kio_n;
}
"""

VECTOR = r"""
static bool kl_vector(const struct k3_cache_slot *s, int a, int end) {
    const int count=end-a;
    if (count==1 || atomic_load_explicit(&kl_scalar,memory_order_relaxed)) return false;
    GGML_ASSERT(count>1 && count<=KLOCAL_MAX);
    const bool direct=!atomic_load(&kio_no_direct);
    const int fd=direct ? kio_dfd : k3_shard_fd;
    struct iovec v[KLOCAL_MAX];
    const struct kio_req *first=&kio_q[a];
    const off_t offset=first->offset+(direct ? 0 : (off_t)first->skip);
    size_t total=0;
    for (int j=0;j<count;j++) {
        const struct kio_req *q=first+j;
        // Read a shared boundary page once, into the preceding expert's
        // buffer. Every direct iovec remains page aligned.
        const size_t omit=direct ? ((j && q->skip) ? s->page : 0) : q->skip;
        GGML_ASSERT(q->offset+(off_t)omit==offset+(off_t)total);
        v[j].iov_base=q->buf+omit;
        v[j].iov_len=direct ? q->length-omit : s->stride;
        total+=v[j].iov_len;
    }
    ssize_t n;
    do {
        n=preadv(fd,v,count,offset);
        atomic_fetch_add_explicit(&kl_calls,1,memory_order_relaxed);
        atomic_fetch_add_explicit(&kl_vectors,1,memory_order_relaxed);
    } while (n<0 && errno==EINTR);
    if (n>0) atomic_fetch_add_explicit(&kl_bytes,(uint64_t)n,memory_order_relaxed);
    // The last aligned page may extend past EOF. On any incomplete payload
    // refill every slice individually, preserving the scalar error checks.
    if (n<0 || (size_t)n < (direct ? first->skip : 0)+s->stride*(size_t)count) {
        atomic_fetch_add_explicit(&kl_fallbacks,1,memory_order_relaxed);
        atomic_store_explicit(&kl_scalar,1,memory_order_relaxed);
        return false;
    }
    if (direct) {
        for (int j=1;j<count;j++) {
            const struct kio_req *q=first+j, *prev=q-1;
            if (q->skip) memcpy(q->buf,prev->buf+prev->length-s->page,s->page);
        }
        atomic_fetch_add(&kio_direct_reads,count);
    } else {
        atomic_fetch_add(&kio_buffered_reads,count);
        (void)posix_fadvise(k3_shard_fd,offset,(off_t)total,POSIX_FADV_DONTNEED);
    }
    atomic_fetch_add(&kio_read_bytes,(uint64_t)n);
    atomic_fetch_add_explicit(&kl_joined,count-1,memory_order_relaxed);
    return true;
}
"""

REPORT = r"""
    fprintf(stderr,"K3_LOCAL_IO calls=%" PRIu64 " bytes=%" PRIu64 " vectors=%" PRIu64
            " joined=%" PRIu64 " fallbacks=%" PRIu64 "\n",
            atomic_load(&kl_calls),atomic_load(&kl_bytes),atomic_load(&kl_vectors),
            atomic_load(&kl_joined),atomic_load(&kl_fallbacks));
"""

SNAPSHOT = r"""
LOCAL_IO_KEYS = ('calls','bytes','vectors','joined','fallbacks')
LOCAL_IO_PATTERN = re.compile('K3_LOCAL_IO ' + ' '.join(k+r'=(\d+)' for k in LOCAL_IO_KEYS))

def local_io(logs):
    rows=LOCAL_IO_PATTERN.findall(logs)
    return dict(zip(LOCAL_IO_KEYS,map(int,rows[-1]))) if rows else {}


"""


def patch_dispatch(src):
    decl='static _Atomic int kio_tail;'
    src=replace(src,decl,decl+DECL)
    src=replace(src,'if (kio_n <= nth) return kio_n;', 'if (kl_jobs <= nth) return kl_jobs;')
    src=replace(src,'    // Release vacated cells','    kl_plan();\n    // Release vacated cells')
    src=replace(src,'static void k3_fill(',VECTOR+'\nstatic void k3_fill(')
    src=replace(src,'n=pread(kio_dfd,','n=kl_pread(kio_dfd,')
    src=replace(src,'got=pread(k3_shard_fd,','got=kl_pread(k3_shard_fd,')
    loop='    for (int i=ith; i<kio_n; i=kio_next_read(nth)) {\n'
    scalar=src[src.index(loop)+len(loop):src.index('        // Validate a whole cold slice')]
    src=replace(src,loop+scalar,'''    for (int job=ith;job<kl_jobs;job=kio_next_read(nth)) {
        const int begin=kl_begin[job], end=kl_begin[job+1];
        if (!kl_vector(s,begin,end)) {
            for (int i=begin;i<end;++i) {
''' + indent(scalar,'        ') + '''            }
        }
''')
    src=replace(src,'if (i==0 && kio_slots[slot].tick==1) {',
                'if (begin==0 && kio_slots[slot].tick==1) {\n            const struct kio_req r=kio_q[0];')
    report='    if (kio_calls%144) return;'
    return replace(src,report,report+REPORT)


def patch_local_reads(p):
    line, = [x for x in p.splitlines() if x.startswith('K3_DISPATCH=')]
    src=ast.literal_eval(line.split('=',1)[1])
    p=replace(p,line,'K3_DISPATCH='+repr(patch_dispatch(src)))
    p=replace(p,'def snapshot_io(logs):',SNAPSHOT+'def snapshot_io(logs):')
    p=replace(p,'        last_io={}',"""        last_io={}
        last_local=local_io((root/(label+'.log')).read_text(errors='replace'))
        run['local_startup_io']=last_local""")
    p=replace(p,'            counters=snapshot_io(log)',"""            counters=snapshot_io(log)
            now_local=local_io(log)
            if not now_local or any(now_local[k]<last_local.get(k,0) for k in LOCAL_IO_KEYS):
                raise ValueError('invalid local I/O record')
            row['local_io']={k:now_local[k]-last_local.get(k,0) for k in LOCAL_IO_KEYS}
            last_local=now_local""")
    p=replace(p,"        packed,run['witness']=io_evidence(label,logs)","""        packed,run['witness']=io_evidence(label,logs)
        run['local_io']=local_io(logs)
        emit('local_io_summary',startup=run.get('local_startup_io'),total=run['local_io'])""")
    compile(p,'pool-local-reads','exec')
    return p
