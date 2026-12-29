"""Offline release checks for Kamara 1.1. No credentials, sessions or model files."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import yaml
import k11_prepare as build
import k11_guard
import k11_gate_test
import k3lean_fetch_test as fetch
import k3local_reads_test as local
from k11_fit import k11_fit, k11_loss_grad
from k3lean_compare import SUITE


def toy():
    gen=np.random.default_rng(2341)
    return [(str(i),('code','data','engineering','logic')[i%4],gen.normal(size=2560),
             gen.normal(size=2560)*.03) for i in range(48)]


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=build.payload()
        cls.ns=local.declarations(cls.p)
        cls.suite=cls.ns['ram_suite']()+[cls.ns['EXAM_CAL'][i] for i in (4,21,6,7)]
        cls.suite[-1]=dict(cls.suite[-1],limit=1536)

    def test_gradients(self):
        rng=np.random.default_rng(11)
        x=rng.normal(size=(8,7))
        y=rng.normal(size=(8,7))
        base=rng.normal(size=8)
        w=[rng.normal(size=shape)*.2 for shape in [(7,4),(4,4),(4,7)]]
        loss,grads=k11_loss_grad(x,y,base,w)
        self.assertGreater(loss,0)
        for v,g in zip(w,grads):
            d=rng.normal(size=v.shape)
            origin=v.copy()
            v[:]=origin+1.e-6*d
            plus=k11_loss_grad(x,y,base,w)[0]
            v[:]=origin-1.e-6*d
            minus=k11_loss_grad(x,y,base,w)[0]
            v[:]=origin
            self.assertAlmostEqual((plus-minus)/2.e-6,np.sum(g*d),places=7)

    def test_fit(self):
        bank=toy()
        blob,summary=k11_fit(bank[:32],bank[-16:])
        self.assertEqual(summary['sha256'],hashlib.sha256(blob).hexdigest())
        self.assertLess(summary['final_train_loss'],summary['initial_train_loss'])
        self.assertEqual(len(blob),32+4*(2560*66+1024))
        self.assertEqual(sum(summary['adaptive_dev']['hist']),16)
        self.assertGreater(summary['adaptive_dev']['changes'],0)
        self.assertEqual(set(summary['fixed_dev']),{'0','1','2','4'})
        with self.assertRaises(ValueError):
            k11_fit(bank[:32],bank[:16])

    def test_calibration_and_switch(self):
        samples=toy()
        with tempfile.TemporaryDirectory() as folder:
            wd=Path(folder)
            r=dict(checkpoint={},pool_startup={},arms=[])
            trace=[]
            (wd/'pool.log').write_text('')
            def arm(label,end,suite,variant):
                trace.append((variant,(wd/'mode').read_text()))
                return dict(witness={},rows=[],runtime_ok=True,elapsed_s=1)
            def capture(prefix,mode,timeout):
                self.assertEqual(prefix,[1,2,3])
                self.assertEqual(mode,'T')
                np.ones(2560,dtype='<f4').tofile(wd/'capture')
            ns=self.ns
            with patch.dict(ns,root=wd,emit=lambda *args,**kw:None,r=r,ram_probe=lambda pid:{},
                            suite=self.suite,local_mappings=lambda *args:True,md=None,archive=None,document=None,
                            source_stamps=None,ram_start=lambda *args:123,ram_stop=lambda:None,
                            stream_sample=lambda *args:None,io_arm=arm,k11_projector=lambda:None,
                            prefix38=lambda q:[1,2],one38=capture,tokens38=lambda v:[3,ord(v[0])]):
                _,_,h,contrast=ns['k11_feature'](dict(prompt='?',id='a',domain='code',good='x',bad='y'),
                    lambda i:np.array([i]),ns['deadline'])
                self.assertEqual(h.sum(),2560)
                self.assertEqual(contrast[0],-1)
                self.assertFalse((wd/'capture').exists())
                def feature(task,d,end):
                    a=task['id']
                    i=(int(a[-2:])-1)*4+['code','data','engineering','logic'].index(task['domain'])
                    return a,task['domain'],*samples[(i+('dev' in a)*32)%48][2:]
                ns['k11_feature']=feature
                ns['k11_cycle']()
                self.assertEqual(trace,[('baseline','O'),('adaptive','A')])
                self.assertEqual(r['training']['fit'],64)
                self.assertEqual((wd/'mode').read_text(),'O')
                self.assertNotIn('adapter_b64',json.dumps(r))
                np.array([[0,0,1],[4,.02,5]],dtype='<f4').tofile(wd/'counter')
                self.assertEqual(ns['k11_counts']('adaptive')['hist'],[1,0,0,0,1])
                with self.assertRaises(ValueError):
                    ns['k11_counts']('baseline')

    def test_pinned_graph(self):
        src=Path(os.environ.get('K3_LLAMA_SRC',Path(__file__).resolve().parents[2]/'upstream'))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'src/models/qwen4exp.cpp'
            p.parent.mkdir(parents=True)
            shutil.copyfile(src/'src/models/qwen4exp.cpp',p)
            self.ns['patch_runtime'](Path(tmp))
            s=p.read_text()
            seam='cur = ggml_map_custom1(ctx0, cur, k11_apply, 1, nullptr);'
            self.assertEqual(s.count(seam),1)
            self.assertLess(s.index('ggml_tensor * cur = head_mix.cur;'),s.index(seam))
            self.assertLess(s.index(seam),s.index('cur = build_lora_mm(model.output, cur);'))
            self.assertIn('K37A',s)
            if (src/'src/models/models.h').exists():
                subprocess.run(['g++','-std=c++17','-fsyntax-only',*[f'-I{src/d}' for d in
                    ['include','src','src/models','ggml/include','ggml/src','vendor','.']],p],
                    timeout=90,check=True)

    def test_local_queue(self):
        local.LocalReads._compile_engine(self,self.ns)
        with patch.object(fetch,'REPLAY',fetch.REPLAY.replace('.limit==112','.limit==96')):
            fetch.Fetch.test_siblings(self)

    def test_pair_replay(self):
        t=k11_gate_test.TestK11()
        t.setUp()
        r=t.report
        r.update(phase='modular',adapter=True,checkpoint_saved=True,verified=True)
        r['training'].update(fit=32,dev=16,width=32,steps=4,max_relative=.02,
                             sha256='1'*64,stored_in_session_only=True)
        stages='startup scratch_probe local_copy build initial_sha256 inventory server_start calibration fit final_sha256 cleanup'.split()
        cp=dict(phase='modular',suite=SUITE,ple_sha256=r['ple_sha256'],training=r['training'],evidence={})
        for arm in r['arms']:
            name=arm['variant']
            stages.extend(name+'_'+k for k in ('startup','warmup','speed','controls','extra','logic'))
            cp['evidence'][name]=arm['witness']
        r['session_cgroup']['stages']=dict.fromkeys(stages,{})
        gate=t.gate()
        r.update(quality_passed=gate['quality_passed'],goal_met=gate['goal_met'],whole_session_goal_met=gate['goal_met'])
        r['comparisons']=cp['comparisons']=dict(pool=gate)
        report,checkpoint=json.loads(json.dumps([r,cp],allow_nan=False))
        self.assertTrue(k11_guard.verify(report,checkpoint)['technical'])
        report['arms'][1]['rows'][1]['tokens']=127
        with self.assertRaises(AssertionError):
            k11_guard.verify(report,checkpoint)

    def test_protocol(self):
        self.assertEqual(hashlib.sha256(json.dumps(self.suite,sort_keys=True).encode()).hexdigest(),SUITE)
        for item in ('KAGGLE_API_TOKEN','mod_restore_once','split_modules(','get_encoder(',
                     'hf_hub_download','def ple37(','drop_caches','adapter_b64'):
            self.assertNotIn(item,self.p)
        s=build.transport()
        self.assertIn('kamara-k3-lean-modular-t1-r1-52548294925',s)
        self.assertEqual(s.count('create_kernel_session(req)'),1)
        self.assertIn('request.is_private=True',s)
        self.assertIn('request.enable_gpu=False',s)
        self.assertLess(s.index('pool_previous_attempt(2)'),s.index('create_kernel_session(req)'))
        y=Path(__file__).resolve().parents[2]/'.github/workflows/kamara-k11.yml'
        job=yaml.safe_load(y.read_text())['jobs']['compare']
        self.assertEqual(job['concurrency'],{'group':'qwen-kaggle-k01a','cancel-in-progress':False})
        names=[a['run'].split()[-1] for a in job['steps'] if 'k11_steps.py modular ' in a.get('run','')]
        self.assertEqual(names,list(build.MILESTONES))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            script=root/'steps.py'
            script.write_text(build.runner())
            (root/'.k3cal.pid').write_text('1')
            (root/'.k3cal.exit').write_text('0')
            (root/'.k3cal.log').write_text(''.join('K2_CPU_PROGRESS '+json.dumps(dict(stage=x))+'\n'
                                         for x in build.MILESTONES.values() if x))
            for mode in names[1:-1]:
                out=subprocess.check_output([sys.executable,script,'modular',mode],cwd=root,timeout=5,text=True)
                self.assertIn('K3CAL_REMOTE_CONFIRMED '+build.MILESTONES[mode],out)


if __name__=='__main__':
    unittest.main()
