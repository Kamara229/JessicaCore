"""Test the generated single-session code with small synthetic modules only."""
import contextlib
import hashlib
import mmap
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import k3local_prepare as make


class Local(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code = make.payload()
        cls.ns = dict(__PROBE_NONCE_VALUE__='offline', __BENCHMARK_SECONDS__=6000)
        exec(cls.code.split('import threading\n_stop37=')[0], cls.ns)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = self.root/'source'
        self.src.mkdir()
        self.ple = self.src/'ple.k37'
        records = []
        for i,n in enumerate((8192, (8<<20)+1237,384,4123)):
            name = self.ns['MOD_NAMES'][i] if i<3 else self.ple.name
            raw = os.urandom(n)
            (self.src/name).write_bytes(raw)
            records.append(dict(name=name,bytes=n,sha256=hashlib.sha256(raw).hexdigest()))
        self.doc = dict(parts=records[:3],ple=records[-1],total_bytes=sum(x['bytes'] for x in records))
        self.events = []
        mocks = patch.dict(self.ns, r={},emit=lambda stage,**kw:self.events.append((stage,kw)),
                           stream_sample=Mock(),_io_group=lambda:dict(current=1,file=2))
        mocks.start()
        self.addCleanup(mocks.stop)

    def row(self,direct=True, **fields):
        base=dict(label='tmp',cost=0,dev=1,capacity=1<<30,parent=str(self.root),direct=direct)
        return {**base,**fields}

    def stage(self,stack,direct=True):
        with patch.dict(self.ns,_STREAM_DIRS=(('tmp',str(self.root)),),
                        local_probe=lambda *args:[self.row(direct)]):
            return self.ns['local_stage'](stack,self.src,self.ple,self.doc)

    def test_copy_and_mapping(self):
        for direct in (True,False):
            self.ns['r']={}
            with contextlib.ExitStack() as stack:
                folder,archive,stamps = self.stage(stack,direct)
                self.assertTrue(self.ns['r']['local_copy']['verified'])
                self.assertEqual(self.ns['r']['local_copy']['bytes'],self.doc['total_bytes'])
                for src,original in stamps.items():
                    file = folder/src.name
                    self.assertEqual(file.read_bytes(),src.read_bytes())
                    self.assertFalse(src.samefile(file))
                    self.assertEqual(self.ns['local_stamp'](src.lstat()),original)
                    self.assertEqual(file.stat().st_mode & 0o777,0o400)
                    if file.name!=self.doc['parts'][2]['name']:
                        with file.open('rb') as handle:
                            stack.enter_context(mmap.mmap(handle.fileno(),0,access=mmap.ACCESS_READ))
                self.assertTrue(all(self.ns['local_mappings'](os.getpid(),folder,archive,self.doc,stamps).values()))
                with self.ple.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ):
                    with self.assertRaisesRegex(ValueError,'mappings'):
                        self.ns['local_mappings'](os.getpid(),folder,archive,self.doc,stamps)
                self.ns.update(md=folder,archive=archive,document=self.doc)
                self.assertEqual(len(self.ns['io_residency']()),4)
                self.assertTrue(self.ns['mod_check_after']())
                self.assertEqual(len(self.ns['r']['disk_checks']),4)
                if not direct:
                    self.assertTrue(all(x['write']['buffered_bytes']==x['bytes']
                                        for x in self.ns['r']['local_copy']['files']))
            self.assertFalse(folder.exists())
            self.assertTrue(self.ple.exists())

    def test_fails_closed(self):
        self.ple.write_bytes(bytes(self.doc['ple']['bytes']))
        with self.assertRaisesRegex(ValueError,'SHA256'), contextlib.ExitStack() as stack:
            self.stage(stack)
        self.assertFalse(self.ns['r']['local_copy']['verified'])
        self.assertNotIn('local_ready',[s for s,_ in self.events])
        self.assertEqual(list(self.root.iterdir()),[self.src])
        self.ple.rename(self.src/'raw')
        self.ple.symlink_to(self.src/'raw')
        with self.assertRaises(ValueError),contextlib.ExitStack() as stack:
            self.stage(stack)
        self.assertEqual(list(self.root.iterdir()),[self.src])

    def test_space_and_cache(self):
        plan=self.ns['local_plan']
        direct=self.row(cost=64<<20,capacity=80)
        buffered=self.row(False,cost=3<<20,capacity=80)
        small=self.row(label='working',dev=2,capacity=19)
        self.assertEqual(plan([direct,buffered,small],35,8),(buffered,small))
        with self.assertRaises(OSError):
            plan([self.row(capacity=40),self.row(False,capacity=40)],35,8)
        with self.assertRaises(OSError):
            plan([],35,8)
        with patch.dict(self.ns,_stream_mount=lambda path:'tmpfs'):
            self.assertEqual(self.ns['local_probe']('tmp',str(self.root),1),[])
        with patch.dict(self.ns,_stream_mount=lambda path:'ext4',_STREAM_PROBE_BYTES=2<<20), \
                patch('shutil.disk_usage',return_value=Mock(free=10**12)):
            rows=self.ns['local_probe']('tmp',str(self.root),1)
            self.assertTrue(any(not x['direct'] for x in rows))
            self.assertEqual(list(self.root.iterdir()),[self.src])

    def test_transport_and_gate(self):
        p,s,runner=self.code,make.transport(),make.runner()
        for label in ('mod_restore_once','KAGGLE_API_TOKEN','split_modules(', 'def mod_upload',
                      'get_encoder(', 'hf_hub_download', 'hf_hub_url', 'def ple37('):
            self.assertNotIn(label,p)
        self.assertEqual(p.count("io_arm('pool',deadline-900,suite)"),1)
        self.assertEqual(s.count('create_kernel_session(req)'),1)
        self.assertNotIn('assemble',runner)
        self.assertIn('"volume":"local_begin","copy":"local_ready"',runner)
        self.assertIn('52496207526',s)
        self.assertLess(s.index('pool_previous_attempt(2)'),s.index('create_kernel_session(req)'))
        self.assertIn('cpu-local.jsonl',s)
        self.assertIn('cpu-layers.jsonl',s)
        self.assertIn('request.is_private=True',s)
        self.assertIn('request.enable_gpu=False',s)
        self.assertIn('K3CAL_KERNEL_CLOSED',s)
        self.assertEqual(self.ns['POOL_SERVER_SECONDS'],2400)
        self.assertLess(p.index('source_stamps=local_stage('),p.index("stream_sample('build')"))
        self.assertLess(p.index('ple=verify_ple(archive,seed)'),p.index("arm=io_arm('pool'"))
        self.assertIn('16_000_000_000',p)
        self.assertIn("len(r.get('disk_checks', [])) == 8",p)
        with self.assertRaisesRegex(ValueError,'inference error'):
            self.ns['ram_parse']([b'data: {"error":{"code":500,"message":"private"}}'],0)
        self.assertEqual(self.events[-1][1]['code'],500)
        self.assertNotIn('private',repr(self.events))


if __name__=='__main__':
    unittest.main()
