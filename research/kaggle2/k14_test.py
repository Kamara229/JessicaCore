"""Preflight for the complete Kamara 1.4 workflow. No Kaggle access."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import yaml

from k12_gate import K12_MODULES
from k3lean_compare import REFERENCE, FIELDS, SUITE
from k3local_reads_test import declarations
import k14_prior as prior
from k14_prepare import MILESTONES, phase_config, payload, runner, transport
from k14_report import decide


class Workflow(unittest.TestCase):
    def test_steps(self):
        path=Path(__file__).resolve().parents[2]/'.github/workflows/kamara-k14-cpu.yml'
        wf=yaml.safe_load(path.read_text())
        self.assertEqual(wf['permissions'],{'actions':'read','contents':'read'})
        self.assertEqual(wf[True]['push']['paths'],['.github/workflows/kamara-k14-cpu.yml'])
        a,b=[wf['jobs'][name] for name in ('compare','replay')]
        self.assertEqual((a['needs'], b['needs']), ('preflight','compare'))
        for job in a,b:
            self.assertEqual(job['concurrency'],{'group':'qwen-kaggle-k01a','cancel-in-progress':False})
            self.assertIn('github.run_attempt == 1',job['if'])
            steps=job['steps']
            self.assertEqual(['connect'],[s['id'] for s in steps if 'KAGGLE_API_TOKEN' in s.get('env',{})])
            for step in steps[-3:]:
                self.assertIn('always()',step['if'])
        steps=[s['run'].split()[-1] for s in a['steps'] if 'k14_steps.py' in s.get('run','')]
        self.assertEqual(set(steps),set(MILESTONES))
        self.assertEqual(steps[-7:],['blocks','draft','speeds','quality','variants','check','finish'])
        previous,=[s['with']['name'] for s in b['steps'] if 'download-artifact' in s.get('uses','')]
        self.assertEqual(previous,a['steps'][-1]['with']['name'])
        self.assertNotEqual(previous,b['steps'][-1]['with']['name'])
        self.assertIn('k14_guard.py',runner())

    def test_payload(self):
        p=payload()
        ns=declarations(p)
        for name in ('k14_gate','k14_verify_process','_k14_observe','k14_token_patch','k14_cycle'):
            self.assertIn(name,ns)
        self.assertNotIn('def train38(',p)
        self.assertNotIn("ctl38('A')",p)
        self.assertEqual(p.count('                k14_cycle()'),1)
        self.assertIn('K14_REPLAY=\'B\'', payload('B'))
        self.assertEqual(len(ns['ram_suite']()[4:])+4+len(ns['K13_EXTRA'])+len(ns['k14_tasks']()),30)
        for second in (True,False):
            t=transport(second)
            self.assertIn('request.enable_gpu=False',t)
            self.assertIn('request.is_private=True',t)
            self.assertEqual(t.count('pool_previous_attempt('),3)
            self.assertIn('prior_pool=owner+"/kamara-14-cpu-' if second else
                          'prior_pool=owner+"/kamara-13-cpu-modular-t1-r1-52747575301"',t)

    def test_predecessor(self):
        job=dict(status='completed',conclusion='success',head_sha=prior.SHA,run_attempt=1,
                 id=prior.JOB,run_id=prior.RUN,name='compare')
        run=dict(job,id=prior.RUN,head_branch=prior.BRANCH,path='.github/workflows/kamara-k13-cpu.yml')
        rows=[dict(id=q,**dict(zip(FIELDS,v))) for q,v in REFERENCE.items()]
        r=dict(verified=True,arms=[dict(rows=rows,variant='baseline')],suite_sha256=SUITE,
               extra_controls={'candidate':[dict(id=str(i),answer_sha256='d'*64) for i in range(6)]},
               experiment='Kamara 1.3 Local Pool',source_unchanged=True,modules_unchanged=True,
               manifest=[dict(bytes=n,sha256=h) for n,h in K12_MODULES[:3]],
               ple_sha256=K12_MODULES[-1][1],comparisons={'pool':dict(recurrence_off=True,exact=True,trial={})},
               session_peak_bytes=32212484096)
        closure=dict(kernel_closed=True,cancel_accepted=True,verified=True,closed=True,quality_passed=True)
        profile=dict(closure=closure,profile_verified=True,diagnostics_complete=True,
                     arms={'baseline':dict(budget={},worst_mean_ms=810)},hardware={},stages={},shadow={})
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w') as z:
            for k,v in [('report',r),('profile',profile),('closure',closure)]:
                z.writestr('cpu-'+k+'.json',json.dumps(v))
        archive=buf.getvalue()
        digest=hashlib.sha256(archive).hexdigest()
        art=dict(name=f'kamara-13-measurements-{prior.RUN}',id=prior.ARTIFACT,expired=False,digest='sha256:'+digest)
        with patch.object(prior,'DIGEST',digest):
            prior.prepared(prior.release(run,job,art,archive))
            for bad,change in [(dict(job,run_attempt=2),archive),(job,archive+b'x')]:
                with self.assertRaises(ValueError):
                    prior.release(run,bad,art,change)
        with self.assertRaises(ValueError):
            prior.release(run,job,art,archive)

    @patch.dict(os.environ,K14_REPLAY='',GITHUB_RUN_ID='123',GITHUB_SHA='abc')
    def test_retry_boundary(self):
        profile=dict(profile_verified=True,session_peak_or_lower_bound=15_000_000_000)
        ok=dict(closed=True,verified=True,quality_passed=True)
        m=dict(min_tps=2,median_tps=3,speed_passed=True,rows=[],controls=[])
        cycle=dict(replay='',selected='B',modes={'A':m,'B':m})
        gate=dict(k14_complete=True,memory_target=True,quality_passed=True,k14_candidate='B')
        r=dict(cycle14=cycle,comparisons={'pool':gate})
        first=decide(r,profile,ok)
        self.assertEqual(first['request_replay'],'B')
        self.assertFalse(first['goal_met'])
        self.assertFalse(decide(r,profile,dict(ok,closed=False))['request_replay'])
        self.assertFalse(decide(r,dict(profile,session_peak_or_lower_bound=16_000_000_001),ok)['request_replay'])
        self.assertFalse(decide(r,profile,dict(ok,quality_passed=False))['request_replay'])
        with patch.dict(os.environ,K14_REPLAY='B'),patch('k14_prepare.Path.read_text',return_value=json.dumps(first)):
            cycle['replay']='B'
            self.assertEqual(phase_config(),'B')
            self.assertTrue(decide(r,profile,ok,first)['reproduced'])
            self.assertFalse(decide(r,profile,ok,first)['goal_met'])
            self.assertFalse(decide(r,profile,ok,dict(first,setup={}))['reproduced'])
            with patch.dict(os.environ,GITHUB_RUN_ID='456'),self.assertRaises(ValueError):
                phase_config()


if __name__=='__main__':
    unittest.main()
