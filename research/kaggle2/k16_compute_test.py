"""b12966 dispatch tests, oracle comparisons and untrusted timing gates."""
import json
import os
from pathlib import Path
import tempfile
import shutil
import unittest
from unittest.mock import patch

import k3io_patch
import k3io_patch_test as fixture
from k37prepare import replace
from k13_kernel_test import SRC
from k3local_reads_test import declarations
import k15_prepare
import k16_compute


class Compute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=k16_compute.patch(k15_prepare.payload())
        cls.ns=declarations(cls.p)

    def test_select(self):
        def raw(exact=1,clocks=None):
            data=clocks or [100,90]*7
            return '\n'.join(' '.join(map(str,[i,2560 if i else 640,int(i==2),
                                exact if i==0 else 1,4704,32768]+data)) for i in range(3))
        choose=self.ns['k16_choose']
        complete=json.loads(json.dumps(choose(raw(),60)))
        self.assertEqual(complete['mask'],7)
        check=self.ns['k16_compute_check']
        self.assertTrue(check(complete,60))
        for bad in (dict(complete,mask=3),dict(complete,trials=[]),dict(complete,prior_mask=3),
                    choose(raw(0),60),dict(complete,repeats=5)):
            with self.assertRaises(ValueError):
                check(bad,60)
        self.assertEqual(choose(raw(0),60)['mask'],0)
        self.assertEqual(choose(raw(clocks=[100,97]*7),60)['mask'],0)
        self.assertEqual(choose(raw(clocks=[100,80]*4+[100,120]*3),60)['mask'],0)
        for bad in [raw().splitlines()[0],raw().replace('4704','16'),raw(2),
                    raw(clocks=[100,0]*7),raw().replace('640','2560')]:
            with self.assertRaises(ValueError):
                choose(bad,60)
        with self.assertRaises(ValueError):
            choose(raw(),0)
        self.assertEqual(self.ns['k16_probe_cpu'](Path('nonexistent'),60)['mask'],0)
        self.assertIn("env['K16_CPU_MASK']=str(r['compute16']['mask'])",self.p)

    def test_traces(self):
        log='K16_TILE_EXACT bit=2 used=1 rows=16\nK16_TILE_EXACT bit=4 used=0 rows=16'
        self.assertEqual(self.ns['k16_tiles'](log),dict(checked_mask=6,used_mask=2,rows=32))
        self.assertEqual(self.ns['k16_used'](''),0)
        with self.assertRaises(ValueError):
            self.ns['k16_used']('K16_TILE_EXACT bit=1 used=1 rows=17')

    def test_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            shutil.copytree(SRC/'ggml/include',root/'ggml/include')
            shutil.copytree(SRC/'ggml/src',root/'ggml/src',
                            ignore=shutil.ignore_patterns('ggml-cuda','ggml-metal','ggml-opencl','ggml-vulkan',
                                                          'ggml-sycl','ggml-webgpu','ggml-hexagon'))
            self.ns['patch_moe37'](root)
            info=self.ns['k16_probe_cpu'](root,60)
            print('K16_CPU',info,flush=True)
            self.assertEqual(len(info['trials']),3)
            self.assertTrue(all(x['exact'] for x in info['trials']))
            self.assertEqual(sum(x['checked'] for x in info['trials']),14112)

    def test_dispatch(self):
        # Four workers, reordered protected mappings, tails and mixed masks.
        # This build explicitly targets AVX2 even if the machine has AVX512.
        fn=self.ns['patch_moe37']
        run=fixture.subprocess.run
        for width,lo,hi,mask in [(640,0,1,1),(2560,1,3,6)]:
            observed=[]
            def record(args,**kwargs):
                if Path(args[0]).name!='test':
                    return run(args,**kwargs)
                for enabled,requested in [('1','7'),('1','0'),('0','7'),('1','x')]:
                    env=dict(os.environ,K16_COMPUTE=enabled,K16_CPU_MASK=requested)
                    result=run(args,stderr=fixture.subprocess.PIPE,text=True,env=env,**kwargs)
                    evidence=self.ns['k16_tiles'](result.stderr)
                    observed.append((evidence['checked_mask'],evidence['used_mask']))
                return result
            support=replace(fixture.SUPPORT,'K=1024','K='+str(width))
            driver=replace(fixture.DRIVER,'for(int i=0;i<3;i++){check(types[i],1);check(types[i],TOKENS);}',
                    'for(int i='+str(lo)+';i<'+str(hi)+';i++){check(types[i],1);check(types[i],5);check(types[i],TOKENS);}')
            with patch.dict(os.environ,K3_LLAMA_SRC=str(SRC),K13_CPU_MASK='63'), \
                 patch.multiple(fixture,SUPPORT=support,DRIVER=driver), \
                 patch.object(fixture.subprocess,'run',record), \
                 patch.dict(fn.__globals__,K3_DISPATCH=fixture.HOOKS), \
                 patch.object(k3io_patch,'patch_moe37',fn):
                fixture.Dispatch.test_protected_mapping(self)
            self.assertEqual(observed,[(mask,mask),(mask,0),(0,0),(0,0)])


if __name__=='__main__':
    unittest.main()
