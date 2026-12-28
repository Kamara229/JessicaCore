"""Offline tests of the generated STREAM cache using the K3-IO GGUF fixture."""
import ast
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from k37prepare import read, replace
import k3io_cache_test
import k3io_prepare
from k3stream_cache import patch_stream_cache


# Hold worker zero inside its first pread until all peers finish. A static
# stripe leaves indices nth, 2*nth, ... unread at that point. No sleep or
# timing threshold is needed to distinguish the two implementations.
WORKERS = r"""
struct job { int slot, ith, nth; };

static void delay_first(void) {
    if (!pause_once) return;
    pause_once = false;
    pthread_barrier_wait(&done);
    assert(atomic_load(&kio_direct_reads) + atomic_load(&kio_buffered_reads) + 1 == k3_misses);
}

static void *reader(void *p) {
    const struct job *j = p;
    k3_fill(j->slot, j->ith, j->nth);
    pthread_barrier_wait(&done);
    return NULL;
}

static void fill(int slot, int workers) {
    if (kio_n <= workers) {
        for (int i=workers-1; i>=0; --i) k3_fill(slot,i,workers);
        assert(atomic_load(&kio_tail)==0);
        return;
    }
    pthread_t threads[8];
    struct job jobs[8];
    assert(workers>1 && workers<=8);
    assert(!pthread_barrier_init(&done,NULL,workers));
    for (int i=1; i<workers; ++i) {
        jobs[i]=(struct job){slot,i,workers};
        assert(!pthread_create(&threads[i],NULL,reader,&jobs[i]));
    }
    pause_once=true;
    k3_fill(slot,0,workers);
    assert(!pause_once);
    for (int i=1; i<workers; ++i) assert(!pthread_join(threads[i],NULL));
    assert(!pthread_barrier_destroy(&done));
}
"""


def concurrent_fixture():
    source = replace(k3io_cache_test.HARNESS, 'static uint64_t read_calls;', '''#include <pthread.h>
static _Atomic uint64_t read_calls;
static _Thread_local bool pause_once;
static pthread_barrier_t done;
static void delay_first(void);''')
    source = replace(source, '    ++read_calls;', '    delay_first();\n    ++read_calls;')
    source = replace(source, '#undef pread', '#undef pread\n' + WORKERS)
    return replace(source, 'for (int ith=workers-1;ith>=0;--ith) k3_fill(slot,ith,workers);',
                   'fill(slot,workers);')


class StreamCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = patch_stream_cache(k3io_prepare.payload())
        compile(p, 'k3stream_payload', 'exec')
        assignment, = [line for line in p.splitlines() if line.startswith('K3_DISPATCH=')]
        dispatch = ast.literal_eval(assignment.split('=', 1)[1])
        suffix = '\n' + read('k3reuse_dispatch.inc')
        assert dispatch.endswith(suffix)
        cls.source = dispatch[:-len(suffix)]
        cls.payload = p

    def test_reject_double_patch(self):
        with self.assertRaises(ValueError):
            patch_stream_cache(self.payload)

    def test_original_fixture(self):
        with patch.object(k3io_prepare, 'cache_source', return_value=self.source):
            k3io_cache_test.test_cache()

    def test_slow_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'assembled.inc').write_text(self.source)
            (root/'test.c').write_text(concurrent_fixture())
            subprocess.run(['gcc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-pthread',
                            root/'test.c', '-o', root/'test'], check=True, timeout=45)
            for mode in ('3', '4'):
                for buffered in ('0', '1'):
                    subprocess.run([root/'test', root/f'sample {mode}-{buffered}.gguf',
                                    root/'memory.current', mode, buffered], check=True, timeout=45)


if __name__ == '__main__':
    unittest.main()
