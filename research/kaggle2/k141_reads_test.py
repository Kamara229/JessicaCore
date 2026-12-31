"""Offline byte-for-byte checks against generated Kamara 1.4.1 C code."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import k11p_native_test
import k14_prepare
import k141_reads
from k3local_reads_test import declarations, fixture


PILOT = r"""
#include <assert.h>

static unsigned char buf[K13_WIDTH] __attribute__((aligned(4096)));

static void block(int fd,unsigned page,size_t n) {
    memset(buf,0x55,n);
    assert(take_block(fd,buf,n,page*4096,1)==(ssize_t)n);
    for (size_t j=0;j<n;++j) assert(buf[j]==(unsigned char)(page+j/4096));
}

int main(int argc, char **argv) {
    assert(argc==3);
    int fd=open(argv[1],O_RDONLY|O_DIRECT);
    assert(fd>=0);
    cache_start();
    int expected=atoi(argv[2]);
    if (expected==0) {
        assert(cache_bind(fd)==0 && k13_errors);
        return 0;
    }
    assert(cache_bind(fd)==expected);
    assert(!!(fcntl(k141_reader,F_GETFL)&O_DIRECT)==(expected==1));
    block(fd,0,K13_WIDTH);
    uint64_t stats[5];
    counters(stats);
    assert(!stats[0] && !stats[1] && !stats[2] && !stats[3] && !stats[4]);
    block(fd,0,K13_WIDTH);
    assert(k13_write==(k141_admit ? K13_WIDTH : 0));
    block(fd,0,K13_WIDTH);
    assert(k13_hits==(unsigned)k141_admit);
    assert(k13_read==k13_write);
    // A one-pass scan wider than the cache must write nothing and
    // preserve a frequently used block even when the set is contested.
    for (int i=1;i<600;i++) block(fd,i,4096);
    block(fd,0,K13_WIDTH);
    assert(k13_hits==2u*k141_admit && k13_write==(k141_admit ? K13_WIDTH : 0));
    // Wholly different lengths at one offset must never share tags.
    block(fd,0,4096);
    assert(k13_hits==2u*k141_admit);
    atomic_store(&k14_pressure,1);
    block(fd,0,4096);
    assert(k13_write==(k141_admit ? K13_WIDTH : 0));
    assert(!k13_errors && k141_source_bytes>0);
    assert(k141_released==(expected==2 ? k141_source_bytes : 0));
    if (k141_admit) {
        struct stat st;
        assert(!fstat(k13_fd,&st) && st.st_size<=K13_SLOTS*K13_WIDTH);
        // No corrupt bytes may enter the caller on a cache hit.
        assert(!ftruncate(k13_fd,0));
        block(fd,0,K13_WIDTH);
        assert(k13_errors==1);
    }
    int bad=open(argv[1],O_RDONLY);
    assert(bad>=0 && take_block(bad,buf,4096,0,1)<0);
}
"""


QUEUE = r"""
    int32_t mixed[144];
    for (int i=0;i<144;i++) mixed[i]=i;
    run(0,a,s0,mixed,12,12,4);
    for (int t=0;t<6;t++) {
        for (int i=0;i<128;i++) mixed[i]=2*i+256*(t%2);
        run(143,b,s1,mixed,16,8,4);
    }
    assert(lean_workers==16 && kl_vectors && kl_joined && !k13_errors);
    assert(kio_prepared==k3_misses);
    assert(kl_bytes==observed_bytes && kl_calls==read_calls);
    assert(kl_bytes==k141_source_bytes+k13_read);
    if (k141_admit) assert(k13_hits && k13_write);
    else assert(!k13_hits && !k13_write);
    kio_calls=144;
    kio_report();
    assert(!munmap(data,bytes));
    return 0;
}
"""


def compile_test(root,source):
    (root/'test.c').write_text(source)
    subprocess.run(['gcc','-std=c11','-O2','-Wall','-Wextra','-Werror','-pthread',
                    root/'test.c','-o',root/'probe'],check=True,timeout=45)


class Reads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code=k141_reads.patch(k14_prepare.payload())
        cls.ns=declarations(cls.code)

    def test_pilot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            data=b''.join(bytes([n%256])*4096 for n in range(600))
            src=root/'source'
            src.write_bytes(data)
            cache=root/'cache'
            cache.touch(mode=0o600)
            compile_test(root,'#define _GNU_SOURCE\n'+self.ns['K13_CACHE_C']+self.ns['K13_SHIM']+PILOT)
            for mode,expected in [('direct',1),('buffered',2),('bad',0)]:
                for admit in ('0','1'):
                    env=dict(os.environ,K13_CACHE=str(cache),K141_MODE=mode,K141_ADMIT=admit)
                    subprocess.run([root/'probe',src,str(expected)],env=env,check=True,timeout=30)
            # A private name must not alias the immutable shard.
            src.chmod(0o600)
            env.update(K13_CACHE=str(src),K141_MODE='direct')
            subprocess.run([root/'probe',src,'0'],env=env,check=True,timeout=30)
            self.assertEqual(src.read_bytes(),data)

    def test_aligned_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            dispatch=self.ns['K3_DISPATCH'].split('// One CPU server per arm.')[0]
            (root/'assembled.inc').write_text(dispatch)
            compile_test(root,fixture().split('    int32_t hot[]')[0]+QUEUE)
            cache=root/'cache'
            cache.touch(mode=0o600)
            for mode in ('direct','buffered'):
                for admit in (0,1):
                    env=dict(os.environ,K3_LEAN_IO='16',K13_CACHE=str(cache),
                             K141_MODE=mode,K141_ADMIT=str(admit))
                    env.pop('SHORT_TEST',None)
                    result=subprocess.run([root/'probe',root/f'{mode}{admit}.gguf',root/'memory.current','3','0'],
                                          env=env,capture_output=True,text=True,timeout=30)
                    self.assertEqual(result.returncode,0,result.stderr)
                    logs=result.stderr
                    local=self.ns['local_io'](logs)
                    policy=dict(mode=mode,admit=admit)
                    witness=self.ns['k141_witness']
                    self.assertTrue(witness(logs,local,policy)['verified'],logs)
                    self.assertFalse(witness(logs,local,dict(policy,admit=1-admit))['verified'])
                    self.assertFalse(witness(logs,dict(local,bytes=0),policy)['verified'])
                    self.assertFalse(witness('',local,policy)['verified'])
                    counts=self.ns['snapshot_io'](logs)
                    self.assertEqual(counts[mode],counts['prepared'])

    def test_generated_engine(self):
        source=self.code.replace('_k13_moe = None',"_k13_moe = Path('/input/offline.gguf')")
        with patch.object(k11p_native_test.k11_prepare,'payload',return_value=source):
            k11p_native_test.Native().test_generated_engine()


if __name__=='__main__':
    unittest.main()
