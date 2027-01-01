"""Real unaligned mmap, direct reads, verified peer and eviction paths."""
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest

from k17_prepare import payload
from k17_victim_test import victim_fixture
from k3local_reads_test import declarations
from k141_reads_test import compile_test
from k37prepare import replace
import k18_core

DRIVER=r"""
    int32_t ids[124], peers[8], first[2]={20,21};
    for (int i=0;i<124;i++) ids[i]=i;
    for (int i=0;i<8;i++) peers[i]=i;
    run(0,a,s0,first,2,1,4);
    assert(k18_enabled && k18_acc.groups==1 && k18_acc.verified==8);
    assert(k18_acc.sparse==(skew?7u:0u));
    assert(k18_acc.loaded>=8*s0 && k18_acc.stored<=8*s0);
    uint64_t before=read_calls;
    memset(&k17_stats,0,sizeof k17_stats);
    run(0,a,s0,peers,4,2,4);
    assert(k18_acc.first==8 && k18_acc.corrections==7);
    assert(read_calls==before && k3_hits==8 && k3_misses==2 && !k17_stats.misses);
    run(0,a,s0,ids+24,10,10,4);
    pressure(argv[2],"14500000000");
    kio_calls=12;
    run(0,a,s0,ids+10,10,1,4);
    for (unsigned i=0;i<8;i++) assert(!k17_has(0,i) && !kio_slots[0].cell_of[i]);
    before=read_calls;
    run(0,a,s0,peers,8,1,4);
    assert(k18_acc.first==8 && k18_acc.repeats==8 && k18_acc.corrections==14);
    assert(k18_acc.restored==16*s0 && read_calls==before);
    assert(k18_spill.offers>0 && (skew ? k18_spill.kept>0 : k18_spill.kept==0));
    // Demand all secondary entries in one graph. No live victim may be
    // displaced by the evictions this very request causes.
    int32_t demand[K17_WAYS];
    assert(k17_live==K17_WAYS && k18_spill.live==(skew ? K17_WAYS : 0u));
    for (int j=0;j<K17_WAYS;j++) {
        struct k17_entry *e=&k17_sets[0].cells[j];
        assert(e->tag && e->delta18==(unsigned)skew);
        demand[j]=(int32_t)e->tag-1;
        assert(k17_has(0,demand[j])==e && !k18_has(0,demand[j]));
        assert(!kio_slots[0].cell_of[demand[j]] && k3_slots[0].seen[demand[j]]);
        if (skew) assert(e->len>s0/8 && e->len<s0);
    }
    if (getenv("K18_TEST_DAMAGE")) {
        // Preserve the masks and length. Only the payload checksum can
        // catch this bit flip before the reconstructed record reaches GGML.
        assert(skew);
        k17_sets[0].cells[0].buf[s0/8]^=1;
    }
    before=read_calls;
    uint64_t old_hits=k3_hits, old_reloads=k3_reload, old_bytes=observed_bytes;
    memset(&k17_stats,0,sizeof k17_stats);
    run(0,a,s0,demand,8,2,4);
    assert(read_calls==before && observed_bytes==old_bytes && k3_reload==old_reloads);
    assert(k3_hits-old_hits==K17_WAYS && k17_served==K17_WAYS);
    assert(k17_served_bytes==K17_WAYS*s0 && !k17_live && !k17_pages);
    assert(!k18_spill.live && k18_spill.restored==(skew ? K17_WAYS : 0u));
    assert(k18_spill.restored_bytes==k18_spill.restored*s0);
    assert(!k17_stats.misses && !k18_has(0,demand[0]));
    for (int j=0;j<K17_WAYS;j++) assert(!k17_has(0,demand[j]));
    assert(k3_misses+k18_acc.first==k3_first+k3_reload);
    assert(k3_first+k3_repeats==k3_misses+k3_hits);
    assert(k12_actual[1]+k12_actual[0]==k3_reload_bytes);
    assert(kl_calls+1==read_calls && kl_bytes+k18_acc.loaded==observed_bytes);
    kio_calls=144;
    kio_report();
    assert(!munmap(data,bytes));
    return 0;
}
"""

def harness():
    s=victim_fixture().split('    int32_t ids[128]')[0]+DRIVER
    s=replace(s,'|| k17_has(slot,e))','|| k17_has(slot,e) || k18_has(slot,e))')
    s=replace(s,'skew && j%97 ? rng%9 : rng','skew && j%97 ? (j-head)%s0%251 : rng')
    return s


class Core(unittest.TestCase):
    def test_exact(self):
        ns=declarations(k18_core.patch(payload()))
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            (root/'assembled.inc').write_text(ns['K3_DISPATCH'].split('// One CPU server per arm.')[0])
            compile_test(root,harness())
            for stride in (460800,422400,524800):
                for skew in (0,1):
                    with self.subTest(stride=stride,skew=skew):
                        env=dict(os.environ,K3_LEAN_IO='16',K16_POOL='1',K17_BANK='1',K17_PREDICT='1',
                                 K18_CORE='1',STRIDE=str(stride),COMPRESS=str(skew))
                        env.pop('SHORT_TEST',None)
                        env.pop('K18_TEST_DAMAGE',None)
                        path=root/f'{stride}-{skew}.gguf'
                        cmd=[root/'probe',path,root/'memory.current','3','0']
                        proc=subprocess.run(cmd,env=env,cwd=root,text=True,capture_output=True,timeout=60)
                        self.assertEqual(proc.returncode,0,proc.stderr[-1200:])
                        path.unlink()
                        rec=ns['k18_stats'](proc.stderr)
                        self.assertTrue(ns['k18_check'](rec,False))
                        self.assertEqual(rec['corrections'],14)
                        self.assertEqual(rec['sparse'],7*skew)
                        self.assertEqual(rec['extra_hits'],16*skew)
                        self.assertEqual(rec['extra_bytes'],16*stride*skew)
                        self.assertEqual(rec['extra_live'],0)
                        victims=ns['k17_stats'](proc.stderr)
                        self.assertTrue(victims['verified'])
                        self.assertEqual(victims['hits'],16)
                        self.assertEqual(victims['hit_bytes'],16*stride)
                        if skew:
                            damaged=subprocess.run(cmd,env=dict(env,K18_TEST_DAMAGE='1'),cwd=root,
                                                   text=True,capture_output=True,timeout=60)
                            path.unlink()
                            self.assertEqual(damaged.returncode,-signal.SIGABRT,damaged.stderr[-1200:])
                            self.assertIn('k141_check(dst,n)==e->check',damaged.stderr.replace(' ',''))
                            for bad in (dict(extra_hits=0),dict(extra_bytes=0),dict(extra_kept=0)):
                                with self.assertRaises(ValueError):
                                    ns['k18_check'](dict(rec,**bad),False)
                        with self.assertRaises(ValueError):
                            ns['k18_check'](rec)
                        for bad in ('loaded','records','verified','raw','directory','apply_ns'):
                            with self.assertRaises(ValueError):
                                ns['k18_check'](dict(rec,**{bad:0}),False)


if __name__=='__main__':
    unittest.main()
