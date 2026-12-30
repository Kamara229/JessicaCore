"""No credentials, no network, no production weights. Test the exact emitted payload."""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import yaml
import k11p_native_test
from k12_gate import K12_MODULES
from k13_prepare import MILESTONES, payload, transport, runner, prepared
from k13_prior import RUN,JOB,SHA,release
from k13_report import summarize
from k3lean_compare import REFERENCE,FIELDS,SUITE
from k3local_reads_test import declarations

SRC=Path(os.environ.get('K3_LLAMA_SRC',Path(__file__).resolve().parents[2]/'upstream'))


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=payload()
        cls.ns=declarations(cls.p)

    def test_offline_native(self):
        with patch.object(k11p_native_test.k11_prepare,'payload',return_value=self.p):
            k11p_native_test.Native().test_generated_engine()
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)
            name='tools/server/server-context.cpp'
            (src/name).parent.mkdir(parents=True)
            shutil.copyfile(SRC/name,src/name)
            for op in ('k11p_patch_server','k13_patch_blocks','k13_spec_patch_server'):
                self.assertEqual(self.ns[op](src),hashlib.sha256((src/name).read_bytes()).hexdigest())
            with self.assertRaises(ValueError):
                self.ns['k13_patch_blocks'](src)
            flags=['-I'+str(SRC/d) for d in ('tools/server','common','include','ggml/include',
                                             'tools/mtmd','vendor','vendor/nlohmann','.','src')]
            subprocess.run(['g++','-std=c++17','-fsyntax-only',*flags,src/name],check=True,timeout=100)

    def test_steps(self):
        f=Path(__file__).resolve().parents[2]/'.github/workflows/kamara-k13-cpu.yml'
        wf=yaml.safe_load(f.read_text())
        job=wf['jobs']['compare']
        self.assertEqual(job['concurrency'],{'group':'qwen-kaggle-k01a','cancel-in-progress':False})
        self.assertEqual(job['needs'],'preflight')
        steps=job['steps']
        self.assertEqual([x['id'] for x in steps if 'KAGGLE_API_TOKEN' in x.get('env',{})],['connect'])
        cmds=[x.get('run','') for x in steps]
        self.assertEqual([s.split()[-1] for s in cmds if 'k13_steps.py' in s],
            'start cpu mount volume copy engine inventory boot server warmup first second third controls extras blocks draft check finish'.split())
        self.assertEqual(set(MILESTONES),{s.split()[-1] for s in cmds if 'k13_steps.py' in s})
        self.assertIn('always()',steps[-3]['if'])
        self.assertIn('k13_guard.py',runner())
        self.assertIn(f'kamara-12-pool-modular-t1-r1-{RUN}',transport())
        self.assertNotIn('def train38(',self.p)
        self.assertNotIn("ctl38('A')",self.p)
        self.assertEqual(self.p.count('                k12_cycle()'),1)
        self.assertIn('k13_diagnostics()',self.p)

    def test_pins_and_release(self):
        run=dict(status='completed',conclusion='success',head_sha=SHA,run_attempt=1)
        job=dict(run,id=JOB,run_id=RUN,name='compare')
        run.update(id=RUN,head_branch='research/kamara-moe-pool-test',path='.github/workflows/kamara-k12-pool.yml')
        rows=[dict(id=q,**dict(zip(FIELDS,v))) for q,v in REFERENCE.items()]
        r=dict(verified=True,arms=[dict(rows=rows,variant='baseline')],suite_sha256=SUITE,modules_unchanged=True,
               source_unchanged=True,manifest=[dict(bytes=n,sha256=h) for n,h in K12_MODULES[:3]],
               ple_sha256=K12_MODULES[-1][1],comparisons={'pool':dict(recurrence_off=True,trial={})},
               session_peak_bytes=22000000000)
        c=dict(kernel_closed=True,cancel_accepted=True,verified=True,closed=True)
        p=dict(closure=c,profile_verified=True,arms={'baseline':dict(budget={},worst_mean_ms=500)},
               hardware={},stages={},shadow={})
        def pack():
            blob=io.BytesIO()
            with zipfile.ZipFile(blob,'w') as z:
                for k,v in [('report',r),('profile',p),('closure',c)]:
                    z.writestr('cpu-'+k+'.json',json.dumps(v))
            data=blob.getvalue()
            return dict(id=1,name=f'kamara-12-measurements-{RUN}',expired=False,
                        digest='sha256:'+hashlib.sha256(data).hexdigest()),data
        art,data=pack()
        prior=release(run,job,art,data)
        prepared(prior)
        for args in [(dict(run,run_attempt=2),job,art,data),(run,dict(job,id=99),art,data),
                     (run,job,art,data+b'!')]:
            with self.assertRaises(ValueError):
                release(*args)
        c['kernel_closed']=False
        with self.assertRaises(ValueError):
            release(run,job,*pack())
        with self.assertRaises(ValueError):
            prepared(dict(prior,closed=False))

    def test_exact_coverage(self):
        analyze=self.ns['k13_analyze_blocks']
        trials=[]
        for n in (1,2,4,8,16):
            graphs=[]
            records=[]
            expected=list(range(64))
            for i in range(0,64,n):
                t=1+i*1000
                records.append([32+i,n,t,t+300,t+301,*expected[i:i+n]])
                buckets=dict.fromkeys(self.ns['K11P_OPS'],0)
                buckets['moe']=200
                e=dict.fromkeys(self.ns['K11E_FIELDS'],0)
                e.update(projections=144,hits=1446,compute_ns=180)
                graphs.append(dict(start_ns=t+1,end_ns=t+201,ns=200,k11e=list(e.values()),output=1,
                                   buckets=buckets,batch=n,experts=144))
            trials.append(analyze(n,expected,records,graphs))
            self.assertTrue(trials[-1]['exact'])
            with self.assertRaises(ValueError):
                analyze(n,expected,records[1:],graphs)
            records[0][-1]=9999
            self.assertFalse(analyze(n,expected,records,graphs)['exact'])
            graphs[0]['experts']=143
            with self.assertRaises(ValueError):
                analyze(n,expected,records,graphs)
        self.assertEqual(self.ns['k13_choose_block'](trials),16)
        trials[-1]['exact']=False
        self.assertEqual(self.ns['k13_choose_block'](trials),8)
        trials[0]['exact']=False
        self.assertFalse(self.ns['k13_choose_block'](trials))

    def test_gates(self):
        ctl=self.ns['K13_EXTRA']
        for task,ans in zip(ctl,['6 3','7 3','10','900','DBAC','321'],strict=True):
            self.assertTrue(self.ns['grade38'](task,ans)['correct'])
        rows=[dict(id=t['id'],tokens=1,correct=True,answer_sha256='a'*64,finish='stop',
                   recurrence=dict(hist=[1,0,0,0,0])) for t in ctl]
        speeds=[dict(tokens=128,predicted_ms=12690,finish='length') for i in range(3)]
        r=dict(extra_controls=dict(reference=rows,candidate=copy.deepcopy(rows)),
               block_trials=[dict(width=i,verified=True,positions=64,exact=True,ideal_ms_per_position=200)
                             for i in (1,2,4,8,16)],arms=[dict(rows=[{}]+speeds)],
               hybrid=dict(reason='slow_input'),kernel_trial=dict(trials=[dict(selected=False)]*6))
        def result():
            return self.ns['k13_extended'](r,dict(goal_met=True,speed_target=True,quality_passed=True))
        self.assertTrue(result()['goal_met'])
        speeds[0]['predicted_ms']=12750
        self.assertFalse(result()['goal_met'])
        speeds[0]['predicted_ms']=12600
        r['block_trials'][2]['ideal_ms_per_position']=80
        self.assertFalse(result()['goal_met'])
        r['extra_controls']['candidate'][0].update(correct=False)
        self.assertFalse(result()['quality_passed'])
        self.assertEqual(result()['extra_regressions'],[ctl[0]['id']])
        r['extra_controls']['candidate'].pop()
        self.assertFalse(result()['extra_paired'])
        summary,raw=summarize({},{},{},[dict(stage='k13_block',width=8)])
        self.assertFalse(summary['goal_on_controls_only'])
        self.assertEqual(summary['probes']['block_trials'][0]['width'],8)
        self.assertEqual(raw,[])


if __name__=='__main__':
    unittest.main()
