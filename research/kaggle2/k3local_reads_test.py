"""Exercise the emitted Pool reader on synthetic, unaligned GGUF data, with no model or network."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from k37prepare import read, replace
from k3io_cache_test import HARNESS
from k3local_reads import patch_local_reads
from k3pool_prepare import payload


# Count actual POSIX operations from outside the instrumented cache code.
# Make the first vector short in a separate trial, so already written
# portions of its destination have to be replaced on the scalar retry.
OBSERVE = r"""
#include <sys/uio.h>
#include <stdatomic.h>
#include <pthread.h>
static _Atomic uint64_t read_calls, observed_bytes, observed_vectors;
static int force_short;
static ssize_t watch(ssize_t n) {
    ++read_calls;
    if (n>0) observed_bytes+=n;
    return n;
}
static ssize_t observed_pread(int fd, void *buf, size_t n, off_t off) {
    return watch(pread(fd,buf,n,off));
}
static ssize_t observed_preadv(int fd, const struct iovec *vec, int count, off_t off) {
    assert(count>=2 && count<=4);
    int limit=atomic_fetch_add(&observed_vectors,1)==0 && force_short ? 1 : count;
    return watch(preadv(fd,vec,limit,off));
}
#define pread observed_pread
#define preadv observed_preadv
#include "assembled.inc"
#undef preadv
#undef pread

struct args { int slot, ith, nth; };
static void *worker(void *arg) {
    const struct args *a=arg;
    k3_fill(a->slot,a->ith,a->nth);
    return NULL;
}

static void parallel(int slot, int workers) {
    if (kio_n<8) {
        for (int ith=workers-1;ith>=0;--ith) k3_fill(slot,ith,workers);
        return;
    }
    assert(workers<=8);
    pthread_t t[8];
    struct args a[8];
    for (int i=0;i<workers;i++) {
        a[i]=(struct args){slot,i,workers};
        assert(!pthread_create(t+i,NULL,worker,a+i));
    }
    for (int i=0;i<workers;i++) assert(!pthread_join(t[i],NULL));
}
"""

CHECK = r"""
    assert(kl_calls==read_calls && kl_bytes==observed_bytes && kl_vectors==observed_vectors);
    assert(kl_vectors>0 && !k3_probe_errors);
    if (force_short) {
        assert(kl_fallbacks>0 && kl_scalar && kl_bytes>kio_read_bytes);
    } else if (!kl_fallbacks) {
        assert(kl_joined>500 && kl_bytes==kio_read_bytes);
        assert(kl_calls+kl_joined>=kio_prepared);
        if (buffered || !kio_no_direct) assert(kl_calls+kl_joined==kio_prepared);
    }
    printf("K3LOCAL_CHECK slots=%" PRIu64 " calls=%" PRIu64 " joined=%" PRIu64
           " bytes=%" PRIu64 " fallback=%" PRIu64 "\n",
           kio_prepared,kl_calls,kl_joined,kl_bytes,kl_fallbacks);
    kio_calls=144;
    kio_report();
"""


def fixture():
    a=HARNESS.index('static uint64_t read_calls;')
    b=HARNESS.index('#undef pread')+len('#undef pread')
    s=HARNESS[:a]+OBSERVE+HARNESS[b:]
    s=replace(s,'for (int ith=workers-1;ith>=0;--ith) k3_fill(slot,ith,workers);\n    if (!misses)',
              'parallel(slot,workers);\n    if (!misses)')
    s=replace(s,'    int mode=atoi','    force_short = !!getenv("SHORT_TEST");\n    int mode=atoi')
    # A cold sparse run with no two neighbouring experts must still use one
    # positional read per miss. Follow it with sixteen separated pairs.
    s=replace(s,'    assert(k3_drops &&',r'''    int32_t sparse[16], mixed[32];
    for (int j=0;j<16;j++) {
        sparse[j]=200+j*5;
        mixed[2*j]=200+j*5+1;
        mixed[2*j+1]=200+j*5+2;
    }
    uint64_t prev=kl_vectors;
    run(0,a,s0,sparse,16,1,4);
    assert(kl_vectors==prev);
    run(0,a,s0,mixed,16,2,4);
    assert(kio_n==32 && kl_jobs==(kl_scalar ? 32 : 16));
    assert(k3_drops &&''')
    return replace(s,'    assert(!munmap(data,bytes));',CHECK+'\n    assert(!munmap(data,bytes));')


def pressure_fixture():
    # Keep high-numbered cells hot across the shrink, then fill the entire
    # window with new routes. An evicted high cell that still owns pages
    # after replacement would make kio_resident understate the true RSS.
    s=replace(fixture(),'mode==3 ? 140 : 96','mode==3 ? 112 : 96')
    s=replace(s,'if (mode==4) assert(kio_shrinks','if (mode==3) assert(kio_shrinks')
    s=replace(s,'pressure(argv[2],"15500000000");','pressure(argv[2],"16500000000");')
    s=replace(s,'i<145;i++','i<144*32+1;i++')
    return replace(s,'    run(143,b,s1,broad,32,16,4);',r'''
    run(143,b,s1,broad+112,14,2,4);
    run(143,b,s1,broad+200,16,7,4);
    const struct kio_slot *slot=kio_slots+143;
    const size_t pages=slot->cell/page;
    unsigned char vec[1024], used[KIO_MAX]={0};
    assert(pages*KIO_MAX<=sizeof vec);
    assert(!mincore(slot->arena,slot->cell*KIO_MAX,vec));
    for (int i=0;i<512;i++) if (slot->cell_of[i]) used[slot->cell_of[i]-1]=1;
    for (unsigned i=0;i<KIO_MAX;i++) {
        if (!used[i]) for (size_t j=0;j<pages;j++) assert(!(vec[i*pages+j]&1));
    }''')


def declarations(source):
    prefix,marker,_=source.partition('import threading\n_stop37=')
    if not marker:
        raise ValueError('unexpected payload entry point')
    ns=dict(__PROBE_NONCE_VALUE__='offline',__BENCHMARK_SECONDS__=9000)
    exec(prefix,ns)
    return ns


class LocalReads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=patch_local_reads(payload())
        cls.ns=declarations(cls.source)

    def test_read_vectors(self):
        self._exercise(self.ns,fixture(),[('3','0',False),('3','1',False),('3','1',True),('4','0',False)])

    def _exercise(self,ns,harness,trials):
        suffix='\n'+read('k3reuse_dispatch.inc')
        source=ns['K3_DISPATCH']
        self.assertTrue(source.endswith(suffix))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'assembled.inc').write_text(source[:-len(suffix)])
            (root/'test.c').write_text(harness)
            subprocess.run(['gcc','-std=c11','-O2','-Wall','-Wextra','-Werror','-pthread',
                            root/'test.c','-o',root/'probe'],check=True,timeout=45)
            for mode,buffered,short in trials:
                env=dict(os.environ)
                env.pop('SHORT_TEST',None)
                if short:
                    env['SHORT_TEST']='1'
                run=subprocess.run([root/'probe',root/f'local {mode}-{buffered}-{short}.gguf',
                                    root/'memory.current',mode,buffered],check=False,timeout=45,
                                    stderr=subprocess.PIPE,text=True,env=env)
                self.assertEqual(run.returncode,0,run.stderr)
                local=ns['local_io'](run.stderr)
                counters=ns['snapshot_io'](run.stderr)
                self.assertLessEqual(counters['payload'],local['bytes'])
                self.assertEqual(counters['prepared'],counters['direct']+counters['buffered'])
                if not local['fallbacks']:
                    self.assertLess(local['calls'],counters['prepared'])
                    self.assertEqual(local['bytes'],counters['bytes'])

    def test_patched_engine(self):
        self._compile_engine(self.ns)

    def test_final_local_engine(self):
        from k3local_prepare import payload as local_payload
        self._compile_engine(declarations(local_payload()))

    def test_final_local_pressure(self):
        from k3local_prepare import payload as local_payload
        self._exercise(declarations(local_payload()),pressure_fixture(),[('3','0',False),('3','1',False)])

    def _compile_engine(self,ns):
        src=Path(os.environ.get('K3_LLAMA_SRC',Path(__file__).resolve().parents[2]/'upstream'))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for f in ('ggml/src/ggml-cpu/ggml-cpu.c','ggml/src/ggml-cpu/arch/x86/quants.c',
                      'src/llama-model-loader.cpp'):
                (root/f).parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(src/f,root/f)
            ns['patch_moe37'](root)
            ns['pool_patch'](root)
            cpu=src/'ggml/src/ggml-cpu'
            flags=['-I'+str(d) for d in (src/'ggml/include',src/'ggml/src',cpu,cpu/'arch/x86')]
            source=root/'ggml/src/ggml-cpu/ggml-cpu.c'
            cache=ns['K3_DISPATCH'].split('\n'+read('k3reuse_dispatch.inc'))[0]
            self.assertTrue(cache.strip() in source.read_text())
            subprocess.run(['gcc','-D_GNU_SOURCE','-mavx2','-mf16c','-mfma','-pthread','-c',
                            *flags,source,'-o',root/'ggml-cpu.o'],check=True,timeout=60)

    def test_duplicate_patch(self):
        with self.assertRaises(ValueError):
            patch_local_reads(self.source)


if __name__=='__main__':
    unittest.main()
