"""Exercise the emitted C predictor and compare its aggregate claims with demand."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import k16_prepare
import k17_predict
from k3local_reads_test import declarations,fixture
from k141_reads_test import compile_test


DRIVER=r"""
    (void)b;
    assert(!madvise(data,bytes,MADV_RANDOM));
    // Exercise real demand on one mapped slot. Prediction must leave
    // queue counts, the source and filled records unchanged.
    int32_t keys[10]={0,1,2,3,4,5,6,7,8,9};
    for (int i=0;i<3;++i) run(0,a,s0,keys,10,1,4);
    assert(k3_misses==kio_prepared && k3_hits==20 && k3_misses==10);
    assert(kl_bytes==observed_bytes && kl_calls==read_calls);
    memset(&k17_stats,0,sizeof k17_stats);
    memset(kio_slots,0,sizeof kio_slots);
    memset(k3_slots,0,sizeof k3_slots);
    // Synthetic whole-model series A A B A C. The recurrence favors
    // A after B, while the one-step repeat predictor still favors B.
    for (int t=-1;t<5;++t) {
        for (int slot=0;slot<144;++slot) {
            int n=(slot/3==24 ? 12 : 10);
            int base=t==2 ? 30 : t==4 ? 60 : 0;
            uint8_t active[512]={0};
            struct k3_cache_slot *s=k3_slots+slot;
            s->stride=460800;
            for (int i=base;i<base+n;++i) active[i]=1;
            k17_observe(slot,active,t>=0);
            // Evict A after the second occurrence so the next A is a reload.
            for (int i=0;i<512;++i) {
                assert(!kio_slots[slot].cell_of[i] || (t==1 && i<n));
                kio_slots[slot].cell_of[i]=t==0 && active[i];
                if (t>=0 && active[i]) s->seen[i]=1;
            }
        }
        k17_snapshot();
    }
    assert(!munmap(data,bytes));
    return 0;
}
"""


class Predict(unittest.TestCase):
    def test_native(self):
        p=k17_predict.patch(k16_prepare.payload())
        ns=declarations(p)
        self.assertEqual(p.count("row['predict17']=k17_predict("),2)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            (root/'assembled.inc').write_text(ns['K3_DISPATCH'].split('// One CPU server per arm.')[0])
            compile_test(root,fixture().split('    int32_t hot[]')[0]+DRIVER)
            for enabled in ('0','1'):
                env=dict(os.environ,K3_LEAN_IO='16',K3_REUSE='3',K17_PREDICT=enabled,
                         K3_GROUP_USAGE=str(root/'group'),K16_POOL='0')
                proc=subprocess.run([root/'probe',root/(enabled+'.gguf'),root/'group','3','0'],env=env,
                                    capture_output=True,timeout=30,text=True)
                self.assertEqual(proc.returncode,0,proc.stderr[-800:])
                if enabled=='0':
                    self.assertNotIn('K17_SHADOW',proc.stderr)
                    continue
                steps=[dict(hits=h,misses=1446-h,reloads=r)
                       for h,r in [(0,0),(1446,0),(0,0),(0,1446),(0,0)]]
                info=ns['k17_predict'](proc.stderr,steps,6)
                self.assertEqual(info['opportunities'],4*1446)
                self.assertEqual(info['recurrent_hits'],2*1446)
                self.assertEqual(info['last_hits'],1446)
                self.assertEqual(info['recurrent_misses_found'],1446)
                self.assertEqual(info['recurrent_miss_bytes_found'],1446*460800)
                self.assertEqual(info['last_misses_found'],0)
                self.assertEqual(info['first'],2*1446)
                for bad in [dict(info,shadow=False),dict(info,last_hits=1447),
                            dict(info,first=3*1446),dict(info,recurrent_miss_bytes_found=3)]:
                    with self.assertRaises(ValueError):
                        ns['k17_predict_check'](bad,6)
                steps[-1]['reloads']=1
                with self.assertRaises(ValueError):
                    ns['k17_predict'](proc.stderr,steps,6)

    def test_fresh_suffix_only(self):
        row='K17_SHADOW 144 1446 0 0 844 810 0 0 0 0 0\n'
        steps=[dict(hits=1446,misses=0,reloads=0)]*16
        info=k17_predict.k17_predict(row.replace('844','200')*8+row*8,steps,17)
        self.assertEqual(info['recurrent_hits'],844*8)
        self.assertEqual(info['steps'],8)
        self.assertEqual(info['miss_bytes'],0)
        with self.assertRaises(ValueError):
            k17_predict.k17_predict(row*15,steps,17)


if __name__=='__main__':
    unittest.main()
