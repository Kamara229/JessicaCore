"""Exercise the assembled notebook, including kernels compiled in pinned GGML."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from k3direct_prepare import payload, runner, transport, read


class Direct(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=payload()
        cls.g=dict(__PROBE_NONCE_VALUE__='test',__BENCHMARK_SECONDS__=12000)
        exec(cls.p.split('import threading\n_stop37=')[0],cls.g)
        cls.g['emit']=lambda *a,**k:None

    def test_transport(self):
        s=transport()
        self.assertEqual(s.count('create_kernel_session(req)'),1)
        for marker in ('request.is_private=True','request.enable_gpu=False','req.machine_shape="None"',
                       'K3CAL_KERNEL_CLOSED','OTHER_BATCH_ACTIVE','PREVIOUS_RAM_STATUS_UNCONFIRMED',
                       'kamara-k3-ram-ram-t1-r1-52156787016','K3CAL_CLEANUP','cpu-checkpoint.json'):
            self.assertIn(marker,s)
        self.assertIn('k3direct_guard.py',runner())
        self.assertIn('phase=="direct"',runner())
        self.assertEqual(self.g['phase'],'direct')
        self.assertIn("for label in ('base','direct','bounded')",self.p)
        self.assertNotIn('K3RAM_TRIM',self.p)
        self.assertIn('direct_compare(base,arm,suite)',self.p)
        self.assertIn('peak_sampled_cgroup_bytes',self.p)
        self.assertEqual(self.p.count('__PROBE_NONCE_VALUE__'),1)
        self.assertEqual(self.p.count('__BENCHMARK_SECONDS__'),1)

    def test_witness(self):
        check=self.g['direct_evidence']
        good='K3_DIRECT mode=2 q2=48 xxs=71 s=25 min_decode=400 prefill=99 checked=4160 hits=55 misses=80 drops=1 hints_failed=0'
        self.assertTrue(check('bounded',good)[0])
        self.assertFalse(check('direct',good)[0])
        self.assertTrue(check('direct',good.replace('mode=2','mode=1'))[0])
        self.assertTrue(check('base','')[0])
        self.assertFalse(check('base',good)[0])
        for bad in ('',good+' K3_DIRECT_MISMATCH',good.replace('400','0'),good.replace('=48','=47'),
                    good.replace('=4160','=0'),good.replace('drops=1','drops=0')):
            self.assertFalse(check('bounded',bad)[0])

    def test_pinned_ggml(self):
        src=Path(os.environ['K3_LLAMA_SRC']).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            tree=Path(tmp)
            for path in ('ggml/src/ggml-cpu/ggml-cpu.c','ggml/src/ggml-cpu/arch/x86/quants.c',
                         'ggml/src/ggml-cpu/ops.cpp','src/models/qwen4exp.cpp'):
                (tree/path).parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(src/path,tree/path)
            for name in ('patch_runtime','patch_zip','patch_moe37'):
                self.assertEqual(len(self.g[name](tree)),64)
            folder=tree/'ggml/src/ggml-cpu'
            x86=folder/'arch/x86/quants.c'
            x86.write_text(x86.read_text()+'\n'+read('k3direct_check.c'))
            flags=['gcc','-D_GNU_SOURCE','-O3','-mf16c','-mfma','-mavx2','-fno-strict-aliasing',
                   '-ffunction-sections','-fdata-sections']
            flags += ['-I'+str(src/d) for d in ('ggml/include','ggml/src','ggml/src/ggml-cpu',
                                               'ggml/src/ggml-cpu/arch/x86')]
            subprocess.run(flags+['-c',folder/'ggml-cpu.c','-o',tree/'dispatch.o'],check=True)
            subprocess.run(flags+[x86,'-Wl,--gc-sections','-lm','-o',tree/'verify'],check=True)
            subprocess.run([tree/'verify'],check=True)


if __name__ == '__main__':
    unittest.main()
