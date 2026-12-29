"""Offline tests with synthetic replies and metadata only."""
import contextlib
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import k3pool_prepare as make
from k3pool_wire import Events, measure, inputs, PLE, session_updates
from k3mod_publish import _confirm


class Pool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code = make.payload()
        cls.ns = dict(__BENCHMARK_SECONDS__=900,__PROBE_NONCE_VALUE__='offline')
        exec(cls.code.split('import threading\n_stop37=')[0],cls.ns)

    def test_separation(self):
        p = self.code
        for label in ('mod_restore_once','KAGGLE_API_TOKEN','split_modules(', 'def mod_upload',
                      'get_encoder(', 'hf_hub_download', 'hf_hub_url', 'def ple37('):
            self.assertNotIn(label,p)
        self.assertEqual(p.count("io_arm('pool',deadline-900,suite)"),1)
        self.assertIn('mod_check_after()',p)
        self.assertIn('verify_ple(archive,seed)',p)
        self.assertIn('16_000_000_000',p)
        self.assertNotIn('assemble',make.runner())
        s=make.transport()
        for label in ('request.is_private=True','request.enable_gpu=False','req.machine_shape="None"',
                      'K3CAL_KERNEL_CLOSED','K3CAL_CLEANUP','"store_history":False','"allow_stdin":False',
                      'request.dataset_data_sources=sorted(set(plan.values()))','events.accept(parsed)'):
            self.assertIn(label,s)
        self.assertEqual(s.count('create_kernel_session(req)'),1)
        self.assertNotIn('mod_plan(',s)
        self.assertLess(s.index('pool_previous_ple(2)'),s.index('create_kernel_session(req)'))
        self.assertLess(s.index('pool_previous_attempt(2)'),s.index('create_kernel_session(req)'))
        self.assertNotIn('range(113)',s)
        self.assertNotIn('OPERATION_POLL_LIMIT',s)
        for event in ('pool_requested','ram_start','mod_inputs','pool_engine_ready'):
            self.assertIn(event,make.runner())

    def test_delayed_allocation(self):
        for target, budget, end, complete in [(2600,18000,2600,True),(3600,18000,3600,True),
                                              (3700,18000,3600,False),(4000,2000,500,False)]:
            now=[0]
            def wait(s):
                now[0]+=s
            def poll(*,name):
                self.assertEqual(name,'one')
                return SimpleNamespace(name=name,error=None,done=now[0]>=target)
            ops=list(session_updates(poll(name='one'),poll,budget,lambda:now[0],wait))
            self.assertEqual(now[0],end)
            self.assertEqual(ops[-1].done,complete)
            self.assertTrue(all(not op.done for op in ops[:-1]))

    def test_normal_reply_repairs_stream(self):
        rows=[]
        events=Events(rows.append)
        journal=[dict(pool_seq=i,stage='step') for i in (1,2,3)]
        events.accept(journal[0])
        events.accept(journal[2])
        execute=Mock(return_value=repr(json.dumps([dict(nonce='n'),list(map(json.dumps,journal))])))
        measure(execute,None,'run()','n',300,events,(OSError,))
        execute.assert_called_once()
        self.assertEqual(rows,journal)

    def test_inputs(self):
        def verify(api,owner,slug,files,timeout):
            return dict(verified=True,private=True,slug=slug,bytes=sum(files.values()))
        with patch('k3mod_publish._confirm',side_effect=verify) as check:
            self.assertEqual(inputs(None,'me'),dict(core='me/'+make.CORE,ple='me/'+PLE))
            self.assertEqual(check.call_count,2)
        with patch('k3mod_publish._confirm',side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                inputs(None,'me')

    def test_poll_keeps_channel_active(self):
        api=Mock()
        api.dataset_status.side_effect=['processing','ready']
        api.build_kaggle_client.return_value=contextlib.nullcontext()
        api.dataset_list_files.return_value=SimpleNamespace(files=[],error_message='',next_page_token='')
        pulse=Mock()
        with patch('k3mod_publish._private',return_value=True),patch('time.sleep'):
            self.assertTrue(_confirm(api,'me','archive',{},pulse=pulse)['verified'])
        self.assertEqual(pulse.call_count,3)

    def test_mount_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/'datasets'/'me'/PLE
            path.mkdir(parents=True)
            (path/'ple.k37').touch()
            (root/PLE).symlink_to(path)
            find=self.ns['pool_find']
            self.assertEqual(find(root,PLE,'ple.k37'),path/'ple.k37')
            other=root/'datasets'/'other'/PLE
            other.mkdir(parents=True)
            (other/'ple.k37').touch()
            with self.assertRaises(ValueError):
                find(root,PLE,'ple.k37')

    def test_manifest_pin(self):
        ns=self.ns
        names=ns['MOD_NAMES']
        parts=[dict(name=names[0],bytes=4181885888,sha256='0df7f4af7c7289b3baddf35957f83f571b82ef5a888484203fcfb47a2c6167b1'),
               dict(name=names[1],bytes=33397156384,sha256='f5125ed31306f9b81aa7fcff39fa271e9704993c5b03e1f18fc1978d7b356c14'),
               dict(name=names[2],bytes=384,sha256=hashlib.sha256(ns['mod_descriptor_bytes']()).hexdigest())]
        doc=dict(format=ns['MOD_FORMAT'],source=ns['MOD_SOURCE'],model='Kamara 1.0',source_repository=ns['repo'],
                 revision=ns['rev'],source_terms='Retain upstream model license and terms. Private research use.',
                 runtime='ggml-org/llama.cpp@9a811bab3c4242226acfcdff4b75e64d590a1e0f + Kamara K37A Pool',
                 parameters=176943899520,parts=parts,pool=dict(mode=3,slots=140),
                 roles=dict(core=names[0],experts=names[1],descriptor=names[2]),
                 ple=dict(name='ple.k37',bytes=ns['MOD_PLE_BYTES'],sha256=ns['MOD_PLE_SHA256']),
                 total_bytes=45899083384)
        ns['mod_validate'](doc)
        raw=json.dumps(doc,sort_keys=True,indent=2).encode()
        self.assertEqual(len(raw),1912)
        self.assertIn(hashlib.sha256(raw).hexdigest(),self.code)

    def test_single_execution(self):
        calls=[]
        rows=[]
        events=Events(rows.append)
        saved=dict(nonce='test')
        journal=[dict(pool_seq=i,stage='step') for i in (1,2,3)]
        def execute(code,expr,seconds):
            calls.append(code)
            if code:
                events.accept(journal[0])
                raise ConnectionResetError()
            events.accept(journal[2])
            env=dict(json=json,r=saved,pool_events=list(map(json.dumps,journal)),pool_finished=True)
            return repr(eval(expr,env))
        reconnect=Mock()
        self.assertEqual(measure(execute,reconnect,'test()','test',300,events,(OSError,)),saved)
        self.assertEqual(calls,['test()',''])
        reconnect.assert_called_once()
        self.assertEqual(rows,journal)

    def test_reject_error_or_unrelated_report(self):
        fail=Mock(side_effect=ValueError)
        with self.assertRaises(ValueError):
            measure(fail,None,'test()','test',300,None,(OSError,))
        fail.assert_called_once()
        foreign=Mock(side_effect=[ConnectionResetError(),repr(json.dumps([dict(nonce='wrong'),[]]))])
        with self.assertRaises(ValueError):
            measure(foreign,Mock(),'test()','test',300,None,(OSError,))
        self.assertEqual(foreign.call_args.args[0],'')


if __name__=='__main__':
    unittest.main()
