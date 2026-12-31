"""Offline dispatch, bit equality, diagnostics and CPU-only scheduling tests."""
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import k3io_patch
import k3io_patch_test as harness
import k13_kernel_test as kernel
import k13_prepare
import k14_compute
from k37prepare import replace
from k3local_reads_test import declarations


class Compute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload=k14_compute.patch(k13_prepare.payload())
        cls.ns=declarations(cls.payload)

    def test_kernel_oracle(self):
        # The 1.4 probe checks every tail size with -128, random activation
        # signs and independent scales before returning any of the 6 trials.
        case=kernel.Kernel()
        case.source=self.payload
        case.ns=self.ns
        case.test_probe()

    def test_protected_dispatch(self):
        fn=self.ns['patch_moe37']
        support=replace(harness.SUPPORT,'K=1024','K=2560')
        driver=replace(harness.DRIVER,
                'for(int i=0;i<3;i++){check(types[i],1);check(types[i],TOKENS);}',
                'for(int n=1;n<=7;++n) check(types[1],n); check(types[1],TOKENS);')
        run=harness.subprocess.run
        seen=[]
        def record(args,**kwargs):
            if Path(args[0]).name!='test':
                return run(args,**kwargs)
            proc=run(args,stderr=harness.subprocess.PIPE,text=True,**kwargs)
            seen.append((proc.stderr.count('K14_TILE_EXACT kind=1'),'K14_TILE_EXACT kind=0' in proc.stderr))
            return proc
        with patch.dict(os.environ,K3_LLAMA_SRC=str(kernel.SRC),K13_CPU_MASK='63',K14_QUAD='1'), \
             patch.multiple(harness,SUPPORT=support,DRIVER=driver), \
             patch.object(harness.subprocess,'run',record), \
             patch.dict(fn.__globals__,K3_DISPATCH=harness.HOOKS), \
             patch.object(k3io_patch,'patch_moe37',fn):
            harness.Dispatch.test_protected_mapping(self)
        self.assertGreater(seen[0][0],0)
        self.assertTrue(seen[0][1])

    def test_launch_arguments(self):
        base='--threads 4 --threads-batch 4 --parallel 1 --n-gpu-layers 0'.split()
        with patch.dict(self.ns,r={'kernel_trial':{'trials':[{}]*6}}):
            for arm in 'ABCDEA':
                self.ns['k14_configure'](arm)
                args=base.copy()
                env={'K14_QUAD':'1'}
                self.ns['k14_flags'](args,env,'--poll N\n--poll-batch N')
                obs=self.ns['k14_check_cmd'](args,'K14_QUAD' in env)
                self.assertEqual(obs['quad'],arm in 'BE')
                self.assertEqual(obs['threads'],3 if arm in 'CE' else 4)
                self.assertEqual(obs['poll_batch'],0 if arm in 'CE' else None)
                args[args.index('--n-gpu-layers')+1]='1'
                with self.assertRaises(ValueError):
                    self.ns['k14_check_cmd'](args,'K14_QUAD' in env)
            self.ns['k14_configure']('B')
            self.ns['r']={}
            with self.assertRaises(ValueError):
                self.ns['k14_flags'](base,{},'')
            with self.assertRaises(ValueError):
                self.ns['k14_configure']('AB')

    def test_private_trace(self):
        fn=self.ns['k14_focus']
        with tempfile.TemporaryDirectory() as td:
            focus=Path(td)/'focus'
            routes=Path(td)/'routes'
            focus.write_text('77123 81234 0.001 50 50')
            hashes=list(range(96))
            routes.write_bytes(struct.pack('=96Q',*hashes))
            ref=fn(focus,routes,None,{})
            hashes[50]=271
            routes.write_bytes(struct.pack('=96Q',*hashes))
            focus.write_text('81234 77123 0.002 55 55')
            item={}
            fn(focus,routes,ref,item)
            diag=item['position19']
            self.assertTrue(diag['pair_inverted'] and diag['kv_matches'] and diag['prefix_routes_equal'])
            self.assertEqual(diag['first_route_change'],19)
            self.assertFalse(diag['routes_equal'])
            self.assertNotIn('77123',json.dumps(diag))
            routes.write_bytes(b'')
            with self.assertRaises(ValueError):
                fn(focus,routes,ref,{})


if __name__=='__main__':
    unittest.main()
