"""Use the existing GGML workers to balance long queues of cold expert reads."""
from k37prepare import read, replace
from k3io_prepare import cache_source


def patch_stream_cache(p):
    original = cache_source() + '\n' + read('k3reuse_dispatch.inc')
    source = replace(original, 'static _Atomic int kio_no_direct;', '''static _Atomic int kio_no_direct;
static _Atomic int kio_tail;

// Workers own the first wave by thread index. Faster readers can take any
// later request. The GGML barriers publish the plan and the completed bytes,
// so this counter only needs to assign a unique index.
static inline int kio_next_read(int nth) {
    if (kio_n <= nth) return kio_n;
    return nth + atomic_fetch_add_explicit(&kio_tail, 1, memory_order_relaxed);
}''')
    source = replace(source, '    kio_n=0;', '''    kio_n=0;
    atomic_store_explicit(&kio_tail, 0, memory_order_relaxed);''')
    source = replace(source, 'for (int i=ith;i<kio_n;i+=nth)',
                     'for (int i=ith; i<kio_n; i=kio_next_read(nth))')
    return replace(p, 'K3_DISPATCH=' + repr(original), 'K3_DISPATCH=' + repr(source))
