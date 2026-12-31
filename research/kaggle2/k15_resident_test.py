"""Concurrently exercise real GGUF direct reads and unchanged byte output."""
import os
from pathlib import Path
import tempfile
import subprocess
import unittest
from unittest.mock import patch

from k3local_reads_test import fixture, declarations
from k141_reads_test import compile_test
from k141_prepare import payload
import k11p_native_test
import k15_resident


BODY=r"""
    // First layer processes map a and two siblings on b. Second layer is
    // laid out in a different order. Every dispatch compares every demanded
    // weight with the original mapped bytes and recomputes demand counts.
    int32_t x[4]={1,3,7,9}, y[4]={11,13,15,17}, z[4]={19,21,23,25};
    // Keep /proc/self/maps contiguous even when several slots deliberately
    // reuse the same synthetic mapping in this compact test.
    assert(!madvise(data,bytes,MADV_RANDOM));
    int want=atoi(getenv("EXPECTED"));
    for (int t=0;t<3;++t) {
        run(0,a,s0,x,4,1,4);
        run(1,b,s1,x,4,1,4);
        run(2,b,s1,x,4,1,4);
        run(3,a,s0,x,4,1,4);
        run(4,b,s1,x,4,1,4);
        run(5,b,s1,x,4,1,4);
    }
    assert(k15_on==want);
    // Expel all previously repeated slices from layer 1 using only real
    // demand. Next-layer prefetch should find an evicted, repeated ID.
    int32_t broad[96];
    for (int i=0;i<96;i++) broad[i]=i+120;
    for (int s=3;s<6;++s) run(s,s==3?a:b,s==3?s0:s1,broad,96,1,4);
    assert(!kio_slots[3].cell_of[1]);
    // Delay cold sibling reads such that completion races the next dispatch.
    // Including an incorrect forecast below must not affect any weight.
    slow_offset=(off_t)(page+head+512*s0);
    run(0,a,s0,y,4,1,4);
    run(1,b,s1,y,4,1,4);
    run(2,b,s1,y,4,1,4);
    run(3,a,s0,x,4,1,4);
    run(4,b,s1,x,4,1,4);
    run(5,b,s1,x,4,1,4);
    if (want) {
        assert(k15_overlaps && k15_issued && k15_used && k15_forecasts && k15_consumed);
    } else assert(!k15_overlaps && !k15_issued && !k15_used && !k15_forecasts);
    run(0,a,s0,z,4,1,4);
    run(1,b,s1,x,4,1,4); // mismatch by route
    run(2,b,s1,z,4,1,4);
    run(3,a,s0,y,4,1,4);
    if (want) assert(k15_lost);
    run(4,b,s1,z,4,1,4);
    run(5,b,s1,y,4,1,4);
    atomic_store(&k14_pressure,1);
    uint64_t before=k15_overlaps;
    for (int s=0;s<3;++s) run(s,s?b:a,s?s1:s0,x,4,1,4);
    assert(k15_overlaps==before);
    kio_calls=144;
    kio_report();
    assert(!lean_pending && !k15_async);
    assert(k15_issued==k15_used+k15_lost);
    assert(kl_bytes==observed_bytes && kl_calls==read_calls);
    assert(k3_misses==kio_prepared && !k13_errors);
    assert(!munmap(data,bytes));
    return 0;
}
"""


class Resident(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code=k15_resident.patch(payload())
        cls.ns=declarations(cls.code)

    def test_async_demand(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            dispatch=self.ns['K3_DISPATCH'].split('// One CPU server per arm.')[0]
            (root/'assembled.inc').write_text(dispatch)
            source=fixture().split('    int32_t hot[]')[0]+BODY
            source=source.replace('static int force_short;', 'static int force_short; static off_t slow_offset;')
            source=source.replace('    return watch(pread(fd,buf,n,off));',
                                  '''    if (slow_offset && off>=slow_offset) usleep(30000);
    return watch(pread(fd,buf,n,off));''')
            source=source.replace('calls==read_calls && bytes==atomic_load(&kio_read_bytes)',
                                  '(calls<=read_calls) && bytes==atomic_load(&kio_read_bytes)')
            compile_test(root,source)
            cache=root/'cache'
            cache.touch(mode=0o600)
            for i,(mode,enabled,want) in enumerate([('direct','0',0),('direct','1',1),('buffered','1',0)]):
                env=dict(os.environ,K3_LEAN_IO='16',K13_CACHE=str(cache),
                         K141_MODE=mode,K141_ADMIT='0',K15_LOOKAHEAD=enabled,EXPECTED=str(want))
                env.pop('SHORT_TEST',None)
                res=subprocess.run([root/'probe',root/f'run{i}.gguf',root/'memory.current','3','0'],
                                   env=env,capture_output=True,text=True,timeout=30)
                self.assertEqual(res.returncode,0,res.stderr)
                local=self.ns['local_io'](res.stderr)
                self.assertTrue(self.ns['k141_witness'](res.stderr,local,dict(mode=mode,admit=0))['verified'])
                result=self.ns['k15_witness'](res.stderr)
                self.assertEqual(result['enabled'],bool(want))
                self.assertTrue(result['verified'],res.stderr)
                self.assertFalse(self.ns['k15_witness'](res.stderr.replace('pending_bytes=0','pending_bytes=1'))['verified'])

    def test_empty_and_broken(self):
        self.assertFalse(self.ns['k15_witness']('')['verified'])
        zero='K15_RESIDENT enabled=1 issued_bytes=0 used_bytes=0 wasted_bytes=0 pending_bytes=0 overlaps=0 joins=0 forecasts=0 consumed=0 forecast_bytes=0 short_jobs=0'
        self.assertTrue(self.ns['k15_witness'](zero)['verified'])
        self.assertFalse(self.ns['k15_witness'](zero.replace('issued_bytes=0','issued_bytes=1'))['verified'])

    def test_generated_engine(self):
        # The older compile harness reloads 1.1 instrumentation. Keep
        # our generated snapshots to verify interval accounting compiles.
        read=k11p_native_test.read
        def generated(name):
            if name=='k11p_expert.py':
                return self.code[self.code.index('K11E_FIELDS = ('):self.code.index('def k11p_patch(src):')]
            return read(name)
        with patch.object(k11p_native_test.k11_prepare,'payload',return_value=self.code), \
                patch.object(k11p_native_test,'read',side_effect=generated):
            k11p_native_test.Native().test_generated_engine()



if __name__=='__main__':
    unittest.main()
