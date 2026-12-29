"""Offline C tests of packed bytes, pressure transitions, and synthetic cache misses."""

import os
from pathlib import Path
import random
import subprocess
import tempfile
import unittest

from k37prepare import read, replace
from k3lean_cache import patch_cache
import k3local_reads_test as local
from k3local_prepare import payload


def stress_fixture():
    s=local.pressure_fixture()
    # This is the intentional difference from LRU. The hot expert at the
    # highest index survives a scan that ties all 512 last-touch stamps.
    s=replace(s,'assert(!!kio_slots[0].cell_of[511]==(mode==4));',
              'assert(kio_slots[0].cell_of[511]);')
    s=replace(s,'    int32_t evicted=0;',r'''    size_t overflow=kl_scratch_bytes;
    assert(overflow==(512-max_keep)*kio_slots[143].cell);
    int32_t evicted=0;''')
    s=replace(s,'    assert(kio_n==1 && k3_reload_bytes==s0);',r'''
    assert(kio_n==1 && k3_reload_bytes==s0);
    assert(!kl_scratch_bytes && kio_slots[0].cell_of[evicted]);
    unsigned char pages_left[4096];
    assert(overflow/page<=sizeof pages_left && !mincore(kio_scratch,overflow,pages_left));
    for (size_t i=0;i<overflow/page;++i) assert(!(pages_left[i]&1));''')
    s=replace(s,'    assert(k3_drops &&',r'''    pressure(argv[2],"1000000000");
    for (int i=0;i<144*29;i++) run(0,a,s0,hot,3,2,4);
    assert(kio_slots[0].limit==max_keep);
    assert(k3_drops &&''')
    # In addition to the injected short vector, truncate its scalar
    # retry and split subsequent buffered transfers into short pieces.
    return replace(s,'return watch(pread(fd,buf,n,off));',r'''
    if (force_short && observed_vectors && n>4096) n=4096;
    return watch(pread(fd,buf,n,off));''')


def mixed_trace(seed):
    """Three prompts followed by 128 single-token steps each, over 512 IDs."""
    rng=random.Random(seed)
    ids=list(range(512))
    rng.shuffle(ids)
    routes=[]
    for query,tokens in enumerate((56,50,66)):
        # Four shared hot experts, two from a shifting working set,
        # and two from the remaining long tail. No recorded routes used.
        start=56+query*36
        def token():
            return (rng.sample(ids[:56],4)+rng.sample(ids[start:start+48],2)
                    +rng.sample(ids[176:],2))
        routes.append([e for _ in range(tokens) for e in token()])
        routes.extend(token() for _ in range(128))
    return ''.join(str(len(row)//8)+' '+' '.join(map(str,row))+'\n' for row in routes)


def replay_source():
    s=local.fixture().split('    int32_t hot[]')[0]
    s=replace(s,'pressure(argv[2],"1000000000");',
              'pressure(argv[2],getenv("PRESSURE_BYTES"));')
    return s+r'''
    (void)b;
    assert(buffered && mode==3);
    int32_t route[8*66];
    int batch, steps=0;
    while (scanf("%d",&batch)==1) {
        assert(batch>0 && batch<=66);
        for (int i=0;i<8*batch;i++) assert(scanf("%" SCNd32,&route[i])==1);
        run(0,a,s0,route,8,batch,4);
        ++steps;
    }
    assert(steps==3*129 && !k3_probe_errors && !k3_advice_errors);
    assert(kio_prepared==k3_first+k3_reload && kio_read_bytes==kio_prepared*s0);
    assert(kl_bytes==observed_bytes && kl_calls==read_calls);
    printf("%u %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
           kio_slots[0].limit,k3_route,k3_first,k3_repeats,k3_reload,k3_hits);
    assert(!munmap(data,bytes));
    return 0;
}
'''


def replay(ns):
    suffix='\n'+read('k3reuse_dispatch.inc')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/'assembled.inc').write_text(ns['K3_DISPATCH'].removesuffix(suffix))
        (root/'test.c').write_text(replay_source())
        subprocess.run(['gcc','-std=c11','-O2','-Wall','-Wextra','-Werror','-pthread',
                        root/'test.c','-o',root/'probe'],check=True,timeout=45)
        rows=[]
        for limit,pressure in [(112,'16500000000'),(140,'1000000000')]:
            for seed in range(3):
                env=dict(os.environ,PRESSURE_BYTES=pressure)
                env.pop('SHORT_TEST',None)
                run=subprocess.run([root/'probe',root/f'{limit}-{seed}.gguf',root/'memory.current','3','1'],
                                   input=mixed_trace(seed),text=True,stdout=subprocess.PIPE,
                                   check=True,env=env,timeout=30)
                rows.append(tuple(map(int,run.stdout.split())))
        return rows


class LeanCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base=payload()
        cls.base=local.declarations(base)
        cls.lean=local.declarations(patch_cache(base))

    def test_patched_engine(self):
        local.LocalReads._compile_engine(self,self.lean)

    def test_pressure_short_reads_and_overflow(self):
        local.LocalReads._exercise(self,self.lean,stress_fixture(),
                                   [('3',b,s) for b in ('0','1') for s in (False,True)])

    def test_aligned_cells(self):
        fixture=replace(stress_fixture(),'head=96, s0=2*page+94','head=0, s0=2*page')
        fixture=replace(fixture,'    assert(k3_first==3','    assert(kio_slots[0].cell==s0);\n    assert(k3_first==3')
        local.LocalReads._exercise(self,self.lean,fixture,[('3','0',False)])

    def test_mixed_trace(self):
        lru,lean=replay(self.base),replay(self.lean)
        for limit in (112,140):
            a=[r for r in lru if r[0]==limit]
            b=[r for r in lean if r[0]==limit]
            self.assertEqual(len(a),3)
            self.assertEqual([r[:4] for r in a],[r[:4] for r in b])
            before,after=(sum(r[4] for r in rows) for rows in (a,b))
            print(f'SYNTHETIC ONLY slots={limit} LRU_reloads={before} lean_reloads={after}')
            self.assertLess(after,before)


if __name__=='__main__':
    unittest.main()
