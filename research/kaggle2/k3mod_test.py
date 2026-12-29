"""Offline integration tests. Never use an API or load real model data."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace as Obj

from k3mod_prepare import payload,assembly,standalone,transport,runner,read
import k3mod_drive as drive
from k3mod_guard import verified_inputs
from k3mod_catalog import discover,GGUF


class TestModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=payload()
        cls.build=assembly()

    def test_separation(self):
        for p in (self.source,self.build):
            self.assertEqual(p.count('__PROBE_NONCE_VALUE__'),1)
            self.assertEqual(p.count('__BENCHMARK_SECONDS__'),1)
            self.assertNotIn('KAGGLE_API_TOKEN',p)
        self.assertIn('def mod_restore_once(',self.build)
        self.assertIn('def split_modules(',self.build)
        for marker in ('hf_hub_url','_p37_write','def ple37','mod_restore_once','def mod_upload',
                       'stream_download(','def split_modules','get_encoder(','hf_hub_download'):
            self.assertNotIn(marker,self.source)
        self.assertIn("io_arm('pool',deadline-900,suite)",self.source)
        self.assertIn("'K3MOD_ARCHIVE_ONLY' in logs",self.source)
        self.assertIn('mod_check_after()',self.source)
        self.assertIn('verify_ple(archive,seed)',self.source)
        self.assertIn('mod_storage_ready',runner())
        src=standalone()
        compile(src,'standalone','exec')
        self.assertNotIn('__PROBE_NONCE_VALUE__',src)
        self.assertNotIn('mod_restore_once',src)

    def test_transport(self):
        for build in (False,True):
            s=transport(build)
            self.assertEqual(s.count('create_kernel_session(req)'),1)
            self.assertLess(s.index('mod_previous_stream(2)'),s.index('create_kernel_session(req)'))
            for v in ('request.is_private=True','request.enable_gpu=False','req.machine_shape="None"',
                      'K3CAL_KERNEL_CLOSED','K3CAL_CLEANUP','"store_history":False','"allow_stdin":False'):
                self.assertIn(v,s)
            self.assertEqual('return assemble(api,owner,plan' in s,build)
            self.assertEqual('request.dataset_data_sources=' in s,not build)
            if not build:
                self.assertIn('report.get("modules_unchanged")',s)

    def test_archive_only_and_counts(self):
        g=dict(__PROBE_NONCE_VALUE__='offline',__BENCHMARK_SECONDS__=9000)
        exec(self.source.split('import threading\n_stop37=')[0],g)
        marker=g['mod_descriptor_bytes']()
        parts=[dict(name=k,bytes=n,sha256='a'*64) for k,n in zip(GGUF,(4182000000,33397198000,384))]
        parts[-1]['sha256']=hashlib.sha256(marker).hexdigest()
        ple=dict(name='ple.k37',bytes=g['MOD_PLE_BYTES'],sha256=g['MOD_PLE_SHA256'])
        doc=dict(format=g['MOD_FORMAT'],pool=dict(mode=3,slots=140),parts=parts,ple=ple,source=g['MOD_SOURCE'],
                 total_bytes=sum(x['bytes'] for x in parts)+ple['bytes'],parameters=176943899520)
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,KAMARA_MODULES=folder):
            root=Path(folder)
            inp=root/'kamara-modules.json'
            inp.write_text(json.dumps(doc))
            with self.assertRaises(FileNotFoundError):
                g['mod_inputs']()
            (root/'ple.k37').write_bytes(b'bad')
            self.assertEqual(g['mod_inputs'](),(root,root/'ple.k37',doc))
            with self.assertRaises(ValueError):
                g['verify_ple'](root/'ple.k37',g['inputs']['seed'])
            parts[2]['bytes']=28800138432
            with self.assertRaises(ValueError):
                g['mod_validate'](doc)

    def test_bootstrap(self):
        g=dict(__PROBE_NONCE_VALUE__='offline',__BENCHMARK_SECONDS__=9000)
        with tempfile.TemporaryDirectory() as folder:
            source=self.build.replace('dir=choose_stream_root()', 'dir='+repr(folder))
            source=source.replace("assert r['cpu_only']","assert True")
            exec(source,g)
            self.assertEqual(g['mod_marker']['bytes'],384)
            self.assertNotIn('mod_restore_once',g['mod_standalone'])
            g['mod_recovery_started']=True
            with self.assertRaises(RuntimeError):
                g['mod_restore_once']()
            self.assertTrue(g['mod_release']())

    def test_discovery(self):
        dataset=Obj(ref='owner/module-ple',is_private=True)
        api=Obj(dataset_list_with_response=lambda **kw:Obj(datasets=[dataset]),
                dataset_list_files=lambda *a,**k:Obj(files=[Obj(name='ple.k37',total_bytes=8320040728)]))
        with patch('time.sleep'):
            self.assertEqual(discover(api,'owner'),dict(core=None,ple=dataset.ref))
            dataset.is_private=False
            self.assertIsNone(discover(api,'owner')['ple'])

    def test_one_time_assembly(self):
        for present in (False,True):
            issued=[]
            saved={}
            marker=dict(name=GGUF[2],bytes=384)
            ple=dict(name='ple.k37',bytes=8320040728,sha256='a4f89e182f93fdd5ef30309d7ab4e0ffb11238a0bebd0c44e3b34edd7e38b061')
            meta=[dict(name=x,bytes=123) for x in (*GGUF,'kamara-modules.json','kamara-run.py')]
            def execute(code,expr,timeout):
                issued.append(code)
                if code=='init':
                    return repr(json.dumps(['nonce',marker]))
                if '_released' in code:
                    return 'True'
                return repr(json.dumps(dict(ok=True,files=meta if 'mod_core_files' in code else [ple])))
            def publish(api,owner,execute,files,slug,probe=None):
                return dict(verified=True,private=True,bytes=1,slug=slug)
            import contextlib
            api=Obj(build_kaggle_client=lambda:contextlib.nullcontext(None))
            plan=dict(core=None,ple='owner/module-ple' if present else None)
            with patch.dict(os.environ,GITHUB_RUN_ID='123456',GITHUB_RUN_ATTEMPT='1',K3MOD_RECOVER='once'), \
                    patch.object(drive,'publish',publish),patch.object(drive,'probe_upload'), \
                    patch.object(drive,'_private',return_value=True):
                answer=drive.assemble(api,'owner',plan,execute,'init','nonce',15000,saved.__setitem__,lambda v:None)
            self.assertEqual(answer,'CAPABILITY_BENCHMARK_RECORDED')
            self.assertEqual(sum('mod_restore_once' in x for x in issued),int(not present))
            self.assertEqual(set(verified_inputs(saved['cpu-report.json'],saved['cpu-checkpoint.json'])),{'core','ple'})


if __name__=='__main__':
    unittest.main()
