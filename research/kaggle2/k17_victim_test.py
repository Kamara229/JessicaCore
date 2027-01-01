"""Real mmap + worker reads for the K17 two-tier pool, with no model data."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import k16_prepare
import k17_predict
import k17_victim
from k37prepare import replace
from k3local_reads_test import declarations,fixture
from k141_reads_test import compile_test


SEQUENCE=r"""
    int32_t ids[128], demand[16];
    for (int i=0;i<128;i++) ids[i]=i;
    const int compressible=atoi(getenv("COMPRESS"));
    run(0,a,s0,ids,12,8,4);
    assert(k17_enabled && k17_shadow() && kio_slots[0].limit==96);
    assert(k3_misses==96 && !k3_hits && !k17_live);
    run(0,a,s0,ids+96,4,1,4);
    assert(k17_live==4 && k17_records==4 && k17_checked==4);
    assert(k17_packed==(compressible ? 4u : 0u));
    for (int j=0;j<4;j++) {
        const struct k17_entry *e=&k17_sets[0].cells[j];
        assert(e->tag && !kio_slots[0].cell_of[e->tag-1]);
        assert(compressible ? (e->len>K17_MAIN && e->len<K17_Q) : e->len==s0);
        demand[j]=(int32_t)e->tag-1;
        assert(!k17_missing(0,demand[j]));
    }
    // Every victim is simultaneously requested. A new eviction may not
    // overwrite any one of them before its destination has been assigned.
    uint64_t prev=read_calls;
    memset(&k17_stats,0,sizeof k17_stats);
    run(0,a,s0,demand,4,1,4);
    assert(read_calls==prev && !k17_live && !k17_pages && k17_served==4);
    assert(!k17_stats.misses && k17_stats.ready==1 && !k3_reload);
    assert(k3_hits==4 && k3_misses==100 && k17_qhits==(compressible ? 4u : 0u));
    // Trip the actual pressure controller, shrink the main bank and
    // exercise wraparound of all sixteen secondary cells.
    pressure(argv[2],"14500000000");
    kio_calls=12;
    run(0,a,s0,ids+100,12,1,4);
    assert(atomic_load(&k14_pressure) && kio_slots[0].limit==48);
    assert(k17_live==16 && k17_high==k17_pages && k17_records==64);
    assert(k17_pages<=16*((s0+4095)&~(size_t)4095));
    for (int j=0;j<16;j++) {
        const struct k17_entry *e=&k17_sets[0].cells[j];
        assert(e->tag && k17_has(0,e->tag-1)==e);
        demand[j]=(int32_t)e->tag-1;
    }
    prev=read_calls;
    run(0,a,s0,demand,8,2,4);
    assert(read_calls==prev && !k17_pages && !k17_live);
    assert(k17_served==20 && k17_served_bytes==20*s0 && k3_hits==20);
    assert(k17_qhits==(compressible ? 20u : 0u));
    // One lost victim and one brand-new projection must go to disk.
    int lost=-1;
    for (int i=0;i<112;i++)
        if (k3_slots[0].seen[i] && k17_missing(0,i)) { lost=i; break; }
    assert(lost>=0);
    int32_t last[2]={lost,127};
    memset(&k17_stats,0,sizeof k17_stats);
    run(0,a,s0,last,2,1,4);
    assert(read_calls>prev && k3_misses==114 && k3_reload==1);
    assert(k17_stats.misses==2 && k17_stats.first==1 && k17_stats.bytes==2*s0);
    assert(k12_actual[1]==s0 && !k12_actual[0]);
    assert(kio_prepared==k3_misses && k17_served==20);
    assert(kl_calls==read_calls && kl_bytes==observed_bytes);
    assert(k17_checked==k17_records && k17_raw==k17_records*s0);
    assert(k17_qtrials==(s0==K17_Q ? k17_records : 0));
    kio_calls=144;
    kio_report();
    assert(!munmap(data,bytes));
    return 0;
}
"""


def victim_fixture():
    s=fixture().split('    int32_t hot[]')[0]+SEQUENCE
    s=replace(s,'s0=2*page+94, s1=3*page-112','s0=(size_t)atoi(getenv("STRIDE")), s1=0')
    s=replace(s,', *b=a+512*s0;',';')
    # Only the first 128 records are touched. Rare quads in the compressible
    # case exercise actual two-bit corrections and partially filled tails.
    s=replace(s,'    for (size_t j=0;j<bytes;j++) {','''    const int skew=atoi(getenv("COMPRESS"));
    for (size_t j=0;j<head+128*s0;j++) {''')
    s=replace(s,'        data[j]=(unsigned char)rng;',
              '        data[j]=(unsigned char)(skew && j%97 ? rng%9 : rng);')
    s=replace(s,'if (c->cell_of[e]) ++hits;','if (c->cell_of[e] || k17_has(slot,e)) ++hits;')
    s=replace(s,'assert(packed==c->arena+(c->cell_of[i]-1)*c->cell+skip);',
              'assert(packed==c->arena+(c->cell_of[i]-1)*stride); (void)skip;')
    return s


class Victim(unittest.TestCase):
    def test_real_eviction(self):
        ns=declarations(k17_predict.patch(k17_victim.patch(k16_prepare.payload())))
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            (root/'assembled.inc').write_text(ns['K3_DISPATCH'].split('// One CPU server per arm.')[0])
            compile_test(root,victim_fixture())
            for stride,skew in ((460800,1),(460800,0),(422400,0),(524800,0)):
                with self.subTest(stride=stride,skew=skew):
                    env=dict(os.environ,K3_LEAN_IO='16',K16_POOL='1',K17_BANK='1',K17_PREDICT='1',
                             STRIDE=str(stride),COMPRESS=str(skew))
                    env.pop('SHORT_TEST',None)
                    src=root/f'{stride}-{skew}.gguf'
                    res=subprocess.run([root/'probe',src,root/'memory.current','3','0'],env=env,
                                       capture_output=True,text=True,timeout=40)
                    self.assertEqual(res.returncode,0,res.stderr)
                    src.unlink()
                    info=ns['k17_stats'](res.stderr)
                    self.assertTrue(info['enabled'] and info['verified'],res.stderr)
                    self.assertEqual(info['hits'],20)
                    self.assertEqual(info['hit_bytes'],20*stride)
                    self.assertEqual(info['packed_hits'],20*skew)
                    self.assertEqual(info['packed'],skew*info['records'])
                    self.assertEqual(info['saved_bytes']>0,bool(skew))
                    self.assertTrue(ns['k16_pool_stats'](res.stderr)['verified'])
                    for bad in (dict(info,hits=info['records']+1),dict(info,checked=0),
                                dict(info,pages=11),dict(info,peak_pages=0),
                                dict(info,saved_bytes=info['records']*51200+1)):
                        self.assertFalse(ns['k17_stats_check'](bad))
        self.assertFalse(ns['k17_stats']('')['verified'])


if __name__=='__main__':
    unittest.main()
