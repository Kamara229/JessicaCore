"""Exercise the assembled notebook, including kernels compiled in pinned GGML."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from k3reuse_prepare import payload, runner, transport, read


class Reuse(unittest.TestCase):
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
        self.assertIn('k3reuse_guard.py',runner())
        self.assertIn('phase=="reuse"',runner())
        self.assertEqual(self.g['phase'],'reuse')
        self.assertIn("for label in ('base','reuse','packed')",self.p)
        self.assertNotIn('K3RAM_TRIM',self.p)
        self.assertIn('compare_reuse(base,arm,suite)',self.p)
        self.assertIn('peak_sampled_cgroup_bytes',self.p)
        self.assertEqual(self.p.count('__PROBE_NONCE_VALUE__'),1)
        self.assertEqual(self.p.count('__BENCHMARK_SECONDS__'),1)

        self.assertIn('kamara-k3-direct-direct-t1-r1-52182940836',s)
        self.assertTrue(s.index('reuse_previous_direct(1)')<s.index('reuse_previous_direct(2)')<s.index('create_kernel_session(req)'))
        self.assertIn('suite[-1]=dict(suite[-1],limit=512)',self.p)
        self.assertIn('first_difference_char=compare_text',self.p)

    def test_witness(self):
        check=self.g['reuse_evidence']
        good=('K3_REUSE mode=2 q2=48 xxs=71 s=25 single=407 prefill=99 tiled=20 packed=406 checked=4160 '
              'first=50 repeats=85 reloads=2 reload_bytes=600 hits=55 misses=80 drops=1 releases=3 '
              'hints=885 probe_errors=0 hints_failed=0 routes=1024')
        self.assertTrue(check('packed',good)[0])
        self.assertFalse(check('reuse',good)[0])
        native=good.replace('mode=2','mode=1').replace('packed=406','packed=0').replace('checked=4160','checked=0').replace('releases=3','releases=0')
        self.assertTrue(check('reuse',native)[0])
        base=native.replace('mode=1','mode=0').replace('drops=1','drops=0').replace('hints=885','hints=0')
        self.assertTrue(check('base',base)[0])
        self.assertFalse(check('base','')[0])
        for bad in ('',good+' K3_DIRECT_MISMATCH',good.replace('406','0'),good.replace('=48','=47'),
                    good.replace('=4160','=0'),good.replace('drops=1','drops=0'),good.replace('probe_errors=0','probe_errors=1')):
            self.assertFalse(check('packed',bad)[0])
        compare=self.g['compare_text']
        self.assertIsNone(compare('base','speed-1','ответ'))
        self.assertIsNone(compare('reuse','speed-1','ответ'))
        self.assertEqual(compare('packed','speed-1','отвЕт'),3)
        self.assertEqual(compare('packed','speed-1','ответы'),5)

    def test_quality_and_read_gate(self):
        from k3reuse_gate_test import TestReuse
        t=TestReuse()
        t.setUp()
        for i,arm in enumerate([t.base,t.trial]):
            arm['witness']=dict(hints_failed=0)
            for row in arm['rows']:
                row.update(route_prefix_hash64='1',expert=dict(reloads=20-i,reload_bytes=1024-i,first=2,repeats=3))
        check=self.g['compare_reuse']
        self.assertFalse(check(t.base,t.trial,t.suite)['goal_met'])
        t.trial['rows'][1]['delta_read_bytes']-=1
        self.assertTrue(check(t.base,t.trial,t.suite)['goal_met'])
        t.trial['rows'][1]['answer_sha256']='a'*64
        self.assertFalse(check(t.base,t.trial,t.suite)['goal_met'])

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
            body=(folder/'ggml-cpu.c').read_text()
            self.assertIn('if (ggml_compute_forward_mul_mat_id_tiled(params, dst,',body)
            self.assertIn("ids->ne[1] == 1 && k3_arm && k3_arm[0] == '2' ? k3_projection : -1",body)
            self.assertIn('k3_tiled(k3_projection)',body)
            self.assertIn('mode_k3',(tree/'src/models/qwen4exp.cpp').read_text())
            self.assertIn('mode_k3',(folder/'ops.cpp').read_text())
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
