"""Offline replay of two MoE blocks using the emitted CPU queue and real pthreads."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from k37prepare import read, replace
import k3local_reads_test as local


REPLAY = r'''
    const int order[]={1,2,0,4,5,3};
    unsigned char *base[6];
    base[0]=data+head;
    for (int i=1;i<6;i++) base[i]=base[i-1]+512*stride[i-1];
    const int mismatch=!!getenv("CHANGE_ROUTE");
    uint64_t route_hash=0;
    for (int step=0;step<40;++step) {
        // The pressure controller samples every 144 projections.
        if (step==20) pressure(argv[2],"16500000000");
        const int batch=step==7 || step==29 ? 64 : 1;
        // At least one span is cold, and the two sibling projections
        // are eligible. Any worker may be first to hit the injection.
        if (step==1 && force_short) atomic_store(&inject,1);
        for (int pos=0;pos<6;++pos) {
            int slot=order[pos], layer=slot/3;
            int32_t ids[512];
            for (int j=0;j<8*batch;j++) {
                // Four shared hot IDs and four new IDs for each token.
                ids[j]=batch>1 ? (j*17+layer)%512 :
                       j<4 ? j : 8+4*step+(j-4)+layer*180;
            }
            // Invalidate a pending up or down slice without altering
            // the addresses of the other siblings. Some have identical
            // strides, but different packed bytes at every file offset.
            if (mismatch && pos==1 && step==3) ids[5]=501;
            if (mismatch && pos==5 && step==5) ids[7]=511;
            if (mismatch && pos==2 && step==26) {
                ids[1]=-1;
                ids[3]=ids[2];
                ids[4]=487;
            }
            for (int j=0;j<8*batch;j++) {
                if (ids[j]>=0)
                    route_hash=(route_hash^((uint64_t)slot*512+ids[j]+1))*UINT64_C(1099511628211);
            }
            run(slot,base[slot],stride[slot],ids,8,batch,step%2 ? 4 : 7);
            assert(k3_route==route_hash);
            assert(kio_direct_reads==k3_misses && !kio_buffered_reads);
            assert(kio_prepared==k3_misses && k3_first+k3_reload==k3_misses);
            assert(k3_hits+k3_misses==k3_first+k3_repeats);
            assert(lean_used<=lean_issued);
        }
        if (!step) assert(!lean_issued);
        if (step==2) assert(lean_used>0);
    }
    for (int i=0;i<6;i++) {
        assert(kio_slots[i].limit==112);
        assert((uint64_t)k3_slots[i].offset==page+(size_t)(base[i]-data));
    }
    assert(kio_checks==6 && !k3_probe_errors && !k3_advice_errors);
    assert(kio_bypass && k3_drops && k3_reload && kio_shrinks);
    assert(lean_workers==16 && lean_issued && lean_used);
    assert(kl_bytes==observed_bytes && kl_calls==read_calls && kl_vectors==observed_vectors);
    if (force_short) {
        assert(!inject && kl_fallbacks==1);
        assert(kl_bytes>kio_read_bytes+lean_discard_bytes);
    } else {
        assert(!kl_fallbacks && lean_issued==lean_used+lean_skipped);
        assert(kl_bytes==kio_read_bytes+lean_discard_bytes);
    }
    if (mismatch) assert(lean_skipped>0);
    else assert(!lean_skipped);
    printf("SYNTHETIC_SIBLINGS changed=%d short=%d issued=%" PRIu64 " used=%" PRIu64
           " direct=%" PRIu64 " reloads=%" PRIu64 "\n",mismatch,force_short,
           lean_issued,lean_used,atomic_load(&kio_direct_reads),k3_reload);
    assert(!munmap(data,bytes));
    return 0;
}
'''


def replay_source():
    # Reuse the mapped-file and byte-for-byte oracle. Small queues also
    # need concurrent workers, and a hit may trigger speculative I/O.
    s=local.fixture().split('    unsigned char *a=data+head')[0]
    start=s.index('    if (kio_n<8) {')
    s=s[:start]+s[s.index('    assert(workers<=8);',start):]
    s=replace(s,'    uint64_t calls=read_calls, bytes=atomic_load(&kio_read_bytes);','')
    s=replace(s,'    if (!misses) assert(calls==read_calls && bytes==atomic_load(&kio_read_bytes));','')
    s=replace(s,'static int force_short;', 'static int force_short;\nstatic _Atomic int inject;')
    s=replace(s,'int limit=atomic_fetch_add(&observed_vectors,1)==0 && force_short ? 1 : count;',
              '++observed_vectors;\n    int limit=atomic_exchange(&inject,0) ? 1 : count;')
    s=replace(s,'    const size_t bytes=head+512*(s0+s1);',r'''
    const size_t stride[]={s0,s1,s0+64,s1,s1+224,s0};
    size_t bytes=head;
    for (int i=0;i<6;i++) bytes+=512*stride[i];''')
    return s+REPLAY


class Fetch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from k3lean_prepare import payload
        cls.ns=local.declarations(payload())

    def test_engine(self):
        local.LocalReads._compile_engine(self,self.ns)

    def test_siblings(self):
        suffix='\n'+read('k3reuse_dispatch.inc')
        source=self.ns['K3_DISPATCH']
        self.assertTrue(source.endswith(suffix))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'assembled.inc').write_text(source.removesuffix(suffix))
            (root/'test.c').write_text(replay_source())
            subprocess.run(['gcc','-std=c11','-O2','-Wall','-Wextra','-Werror','-pthread',
                            root/'test.c','-o',root/'probe'],check=True,timeout=60)
            for change,short in [(False,False),(True,False),(True,True)]:
                env=dict(os.environ,K3_LEAN_IO='16')
                env.pop('SHORT_TEST',None)
                env.pop('CHANGE_ROUTE',None)
                if short:
                    env['SHORT_TEST']='1'
                if change:
                    env['CHANGE_ROUTE']='1'
                run=subprocess.run([root/'probe',root/f'block {change}-{short}.gguf',
                                    root/'memory.current','3','0'],env=env,
                                   stderr=subprocess.PIPE,text=True,timeout=60)
                self.assertEqual(run.returncode,0,run.stderr)


if __name__=='__main__':
    unittest.main()
