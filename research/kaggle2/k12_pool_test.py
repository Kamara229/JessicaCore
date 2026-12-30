"""Replay identical synthetic routes against both emitted C caches, no model."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch as mock_patch

import k11p_native_test
import k11p_prepare
import k12_pool
import k3lean_fetch_test as fetch
import k3local_reads_test as local
from k37prepare import read, replace


REPLAY = r"""
    unsigned char *bank[72]={data};
    int copy=open(argv[1],O_RDONLY);
    assert(copy>=0);
    for (int n=1;n<72;++n) {
        bank[n]=mmap(NULL,bytes,PROT_READ,MAP_SHARED,copy,page);
        assert(bank[n]!=MAP_FAILED);
    }
    assert(!close(copy));
    uint64_t single=0, batch=0;
    for (int step=0; step<128; ++step) {
        const int tokens=step==0 || step==90 ? 16 : 1;
        uint64_t start=k3_reload_bytes;
        for (int slot=0;slot<144;++slot) {
            int32_t ids[160];
            int width=slot/3<24 ? 128 : 48;
            for (int i=0;i<10*tokens;++i)
                ids[i]=tokens!=1 ? (i*17+step)%512 : (step*10+i+slot/3)%width;
            run(slot,bank[slot/2]+((slot%2 ? b : a)-data),slot%2 ? s1 : s0,ids,10,tokens,1);
        }
        if (tokens==1) single+=k3_reload_bytes-start;
        else batch+=k3_reload_bytes-start;
    }
    uint64_t cap=0;
    for (int s=0;s<144;++s) cap+=96*kio_slots[s].cell;
    assert(!k3_probe_errors && !k3_advice_errors && kio_max_resident<=cap);
    assert(kio_checks==144 && kio_prepared==k3_misses);
    assert(kl_bytes==observed_bytes && kl_calls==read_calls);
    kio_report();
    printf("%" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",k3_route,k3_first,single,batch);
    for (int n=0;n<72;++n) assert(!munmap(bank[n],bytes));
    return 0;
}
"""


def replay(ns):
    suffix='\n'+read('k3reuse_dispatch.inc')
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        (root/'assembled.inc').write_text(ns['K3_DISPATCH'].removesuffix(suffix))
        code=local.fixture().split('    int32_t hot[]')[0]
        code=replace(code,'pressure(argv[2],"1000000000");','pressure(argv[2],"32000000000");')
        code=replace(code,'if (kio_n<8) {','if (workers==1) {')
        (root/'test.c').write_text(code+REPLAY)
        subprocess.run(['gcc','-std=c11','-O2','-Wall','-Wextra','-Werror','-pthread',
                        root/'test.c','-o',root/'probe'],check=True,timeout=45)
        env=dict(os.environ,K3_LEAN_IO='0')
        env.pop('SHORT_TEST',None)
        r=subprocess.run([root/'probe',root/'probe.gguf',root/'memory.current','3','1'],
                         env=env,text=True,capture_output=True,timeout=45)
        if r.returncode:
            raise AssertionError(r.stderr[-1024:])
        return list(map(int,r.stdout.split())),r.stderr


class Pool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original=k11p_prepare.payload()
        cls.source=k12_pool.patch(original)
        cls.prior=local.declarations(original)
        cls.trial=local.declarations(cls.source)

    def test_balanced_budget_and_exact_shadow(self):
        old,_=replay(self.prior)
        new,log=replay(self.trial)
        self.assertEqual(old[:2],new[:2])
        self.assertLess(new[2],old[2])
        _,record=self.trial['k12_state'](log,{},dict(reload_bytes=sum(new[2:])))
        self.assertEqual([record[k] for k in self.trial['K12_FIELDS']],new[2:]+old[2:])
        self.assertGreaterEqual(record['updates'],3)
        limits=record['planned_cells_per_projection']
        self.assertGreater(sum(limits[:24]),sum(limits[24:]))
        with self.assertRaises(ValueError):
            self.trial['k12_state'](log,{},dict(reload_bytes=0))
        print('SYNTHETIC_ONLY single_reload_bytes',old[2],new[2])

    def test_read_queue(self):
        fixture=replace(fetch.replay_source(),'limit==112','limit==96')
        fixture=replace(fixture,'k3_reload && kio_shrinks','k3_reload && !kio_shrinks')
        case=fetch.Fetch()
        case.ns=self.trial
        with mock_patch.object(fetch,'replay_source',return_value=fixture):
            case.test_siblings()

    def test_native_with_timers(self):
        with mock_patch.object(k11p_native_test.k11_prepare,'payload',return_value=self.source):
            k11p_native_test.Native().test_generated_engine()

    def test_no_double_injection(self):
        with self.assertRaises(ValueError):
            k12_pool.patch(self.source)


if __name__=='__main__':
    unittest.main()
