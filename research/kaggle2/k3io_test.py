"""Exercise the assembled notebook, including kernels compiled in pinned GGML."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from k3io_prepare import payload, runner, transport, read


class IO(unittest.TestCase):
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
        self.assertIn('k3io_guard.py',runner())
        self.assertIn('phase=="io"',runner())
        self.assertEqual(self.g['phase'],'io')
        self.assertIn("for label in ('packed','pool','adaptive')",self.p)
        self.assertNotIn('K3RAM_TRIM',self.p)
        self.assertIn('io_compare(base,arm,suite)',self.p)
        self.assertIn('peak_sampled_cgroup_bytes',self.p)
        self.assertEqual(self.p.count('__PROBE_NONCE_VALUE__'),1)
        self.assertEqual(self.p.count('__BENCHMARK_SECONDS__'),1)

        self.assertIn('kamara-k3-direct-direct-t1-r1-52182940836',s)
        self.assertTrue(s.index('reuse_previous_direct(1)')<s.index('reuse_previous_direct(2)')<s.index('create_kernel_session(req)'))
        self.assertIn('suite[-1]=dict(suite[-1],limit=768)',self.p)
        self.assertIn('first_difference_char=compare_text',self.p)

        self.assertIn('kamara-k3-reuse-reuse-t1-r1-52240767040',s)
        self.assertTrue(s.index('io_previous_reuse(1)')<s.index('io_previous_reuse(2)')<s.index('create_kernel_session(req)'))
        self.assertIn("k3_fill(k3_projection, ith, nth)",self.p)
        self.assertIn("io_reset()",self.p)
        self.assertEqual(self.p.count('io_file_digest(f,"sha256")'),3)
        self.assertEqual(self.g['phase'],'io')

    def test_witness(self):
        check=self.g['io_evidence']
        ref=('K3_REUSE mode=2 q2=48 xxs=71 s=25 single=407 prefill=99 tiled=20 packed=406 checked=4160 '
             'first=150 repeats=185 reloads=30 reload_bytes=600 hits=155 misses=180 drops=1 releases=0 '
             'hints=0 probe_errors=0 hints_failed=0 routes=1024')
        report=('\nK3_IO prepared=180 direct=165 buffered=15 bytes=82000 payload=80000 bypass=1 checks=144 '
                'probe_bytes=2000 resident=3000 peak=5000 shrinks=0 target=145')
        self.assertTrue(check('packed',ref)[0])
        self.assertFalse(check('packed',ref+report)[0])
        for label,mode in [('pool',3),('adaptive',4)]:
            good=ref.replace('mode=2','mode='+str(mode))+report
            self.assertTrue(check(label,good)[0])
            for bad in ('',good+' K3_DIRECT_MISMATCH',good.replace('prepared=180','prepared=179'),
                        good.replace('checks=144','checks=143'),good.replace('probe_errors=0','probe_errors=1'),
                        good.replace('buffered=15','buffered=0'),good.replace('=48','=47'),
                        good.replace('=4160','=0'),good.replace('drops=1','drops=0')):
                self.assertFalse(check(label,bad)[0])
        compare=self.g['compare_text']
        self.assertIsNone(compare('packed','s1','ответ'))
        self.assertIsNone(compare('pool','s1','ответ'))
        self.assertEqual(compare('adaptive','s1','отвЕт'),3)

    def test_setup_and_stream(self):
        import hashlib
        from types import SimpleNamespace as Obj
        g=dict(self.g)
        exec(self.p.split('import threading\n_stop37=')[0],g)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            g.update(root=root,md=root,archive=root/'test.k37',entries=[],manifest=[])
            data=b'abc'*25010
            for i in range(3):
                file=root/('test-%d.gguf'%i)
                file.write_bytes(data)
                g['entries'].append(Obj(rfilename=file.name,size=len(data)))
                g['manifest'].append(dict(path=file.name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
            g['archive'].write_bytes(data)
            g['ple']=dict(bytes=len(data))
            self.assertTrue(g['check37']())
            self.assertEqual(len(g['io_reset']()['files']),4)
            self.assertEqual(len(g['io_residency']()),4)
            g['fetch37']=lambda cmd, env: self.assertTrue(Path(env['HF_XET_CACHE']).is_relative_to(root))
            g['io_download'](['python','-c','code','repo',file.name,'sha',str(root)],{})
        stream=[b'data: {"choices":[{"delta":{"content":"test"},"finish_reason":"stop"}],"timings":{"predicted_n":1,"predicted_ms":100,"prompt_n":70}}',
                b'data: {"choices":[],"usage":{"prompt_tokens":120}}',b'data: [DONE]']
        self.assertEqual(g['ram_parse'](stream,0,clock=lambda:1)[1]['prompt_tokens'],120)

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
            self.assertIn('if (ggml_compute_forward_mul_mat_id_tiled(params, k3_cached ? &k3_output : dst,',body)
            self.assertIn("ids->ne[1] == 1 && k3_packed ? k3_projection : -1",body)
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
