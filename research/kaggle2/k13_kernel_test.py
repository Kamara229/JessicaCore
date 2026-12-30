"""Run the exact emitted AVX2 kernels and GGML dispatch, without a model."""
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import k3io_patch
import k3io_patch_test as fixture
import k11p_native_test
import k12_prepare
import k13_kernel
from k3local_reads_test import declarations
from k37prepare import replace

SRC=Path(os.environ.get('K3_LLAMA_SRC',Path(__file__).resolve().parents[2]/'upstream')).resolve()


class Kernel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=k13_kernel.patch(k12_prepare.payload())
        cls.ns=declarations(cls.source)

    def test_guard_and_selection(self):
        def run(exact,values):
            lines=[]
            for i in range(6):
                f,p=divmod(i,2)
                lines.append(' '.join(map(str,[f,640 if not f else 2560,p,exact,2352*(1+p),1]+values)))
            return self.ns['k13_choose']('\n'.join(lines))
        self.assertEqual(run(1,[100,75]*7)['mask'],63)
        self.assertEqual(run(1,[100,98]*7)['mask'],0)
        self.assertEqual(run(0,[100,75]*7)['mask'],0)
        self.assertEqual(run(1,[100,75]*4+[100,101]*3)['mask'],0)
        with self.assertRaises(ValueError):
            self.ns['k13_choose']('1 2')
        self.assertEqual(self.ns['k13_probe_cpu'](Path('nonexistent-source-tree'))['mask'],0)
        self.assertIn("env['K13_CPU_MASK']=str(r['kernel_trial']['mask'])",self.source)
        self.assertEqual(self.ns['k13_used'](''),0)
        self.assertEqual(self.ns['k13_used']('K13_KERNEL_USED bit=8\nK13_KERNEL_USED bit=8\nK13_KERNEL_USED bit=2\n'),10)

    def test_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            shutil.copytree(SRC/'ggml/include',root/'ggml/include')
            shutil.copytree(SRC/'ggml/src',root/'ggml/src',
                            ignore=shutil.ignore_patterns('ggml-cuda','ggml-metal','ggml-opencl','ggml-vulkan',
                                                          'ggml-sycl','ggml-webgpu','ggml-hexagon'))
            self.ns['patch_moe37'](root)
            info=self.ns['k13_probe_cpu'](root)
            print('K13_SYNTHETIC',info,flush=True)
            self.assertIn('trials',info)
            self.assertEqual(len(info['trials']),6)
            self.assertTrue(all(x['exact'] for x in info['trials']))

    def test_dispatch(self):
        # Force every optimized path for correctness, independent of timing.
        run=fixture.subprocess.run
        patcher=self.ns['patch_moe37']
        for width,kind in [(640,0),(2560,1)]:
            observed=[]
            def record(args,**kwargs):
                if Path(args[0]).name!='test':
                    return run(args,**kwargs)
                result=run(args,stderr=fixture.subprocess.PIPE,text=True,**kwargs)
                observed.append(self.ns['k13_used'](result.stderr))
                return result
            support=replace(fixture.SUPPORT,'K=1024','K='+str(width))
            driver=replace(fixture.DRIVER,'for(int i=0;i<3;i++){check(types[i],1);check(types[i],TOKENS);}',
                    'for(int i='+str(kind)+';i<'+str(3 if kind else 1)+';i++){check(types[i],1);check(types[i],5);check(types[i],TOKENS);}')
            with patch.dict(os.environ,K3_LLAMA_SRC=str(SRC),K13_CPU_MASK='63'), \
                 patch.multiple(fixture,SUPPORT=support,DRIVER=driver), \
                 patch.object(fixture.subprocess,'run',record), \
                 patch.dict(patcher.__globals__,K3_DISPATCH=fixture.HOOKS), \
                 patch.object(k3io_patch,'patch_moe37',patcher):
                fixture.Dispatch.test_protected_mapping(self)
            self.assertEqual(observed,[54 if kind else 9])

    def test_native_with_timers(self):
        with patch.object(k11p_native_test.k11_prepare,'payload',return_value=self.source):
            k11p_native_test.Native().test_generated_engine()


if __name__=='__main__':
    unittest.main()
