"""Preflight for the complete Kamara 1.4.1 workflow. No Kaggle access."""
import hashlib
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import zipfile

import yaml

from k14_prior import IDENTITY
from k3local_reads_test import declarations
import k141_prior as prior
from k141_prepare import MILESTONES, phase_config, payload, runner, transport
from k141_report import decide


class Workflow(unittest.TestCase):
    def test_steps(self):
        path=Path(__file__).resolve().parents[2]/'.github/workflows/kamara-k141-cpu.yml'
        wf=yaml.safe_load(path.read_text())
        self.assertEqual(wf['permissions'],{'actions':'read','contents':'read'})
        self.assertEqual(wf[True]['push']['paths'],['.github/workflows/kamara-k141-cpu.yml'])
        a,b=[wf['jobs'][name] for name in ('compare','replay')]
        self.assertEqual((a['needs'], b['needs']), ('preflight','compare'))
        for job in a,b:
            self.assertEqual(job['concurrency'],{'group':'qwen-kaggle-k01a','cancel-in-progress':False})
            self.assertIn('github.run_attempt == 1',job['if'])
            steps=job['steps']
            self.assertEqual(['connect'],[s['id'] for s in steps if 'KAGGLE_API_TOKEN' in s.get('env',{})])
            for step in steps[-3:]:
                self.assertIn('always()',step['if'])
        steps=[s['run'].split()[-1] for s in a['steps'] if 'k141_steps.py' in s.get('run','')]
        self.assertEqual(set(steps),set(MILESTONES))
        self.assertEqual(steps[-7:],['blocks','draft','speeds','quality','variants','check','finish'])
        previous,=[s['with']['name'] for s in b['steps'] if 'download-artifact' in s.get('uses','')]
        self.assertEqual(previous,a['steps'][-1]['with']['name'])
        self.assertNotEqual(previous,b['steps'][-1]['with']['name'])
        self.assertIn('k141_guard.py',runner())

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
            self.assertIn('prior_pool=owner+"/kamara-141-cpu-' if second else
                          'prior_pool=owner+"/kamara-14-cpu-modular-t1-r1-52975064348"',t)

        self.assertIn("k141_screen()",p)
        self.assertIn("Kamara 1.4.1 Local Pool",p)
        self.assertLess(p.index('                k141_screen()'),p.index('                k12_cycle()'))
        self.assertEqual(p.count('n_predict=9,ignore_eos=True'),1)
        self.assertIn('n_predict=32,ignore_eos=True',p)

    def test_predecessor(self):
        job=dict(status='completed',conclusion='failure',head_sha=prior.SHA,run_attempt=1,
                 id=prior.JOB,run_id=prior.RUN,name='compare')
        run=dict(job,id=prior.RUN,head_branch=prior.BRANCH,path='.github/workflows/kamara-k14-cpu.yml')
        r=dict(cpu_only=True,modules_unchanged=True,source_unchanged=True,local_removed=True,
               experiment='Kamara 1.4 Local Pool')
        ref=dict(IDENTITY,closed=True,verified=True,extra_reference={str(i):'x' for i in range(6)})
        c=dict(closed=True,kernel_closed=True,cancel_accepted=True,verified=False,goal_met=False,quality_passed=False)
        d=dict(c,sha=prior.SHA,run_id=str(prior.RUN),request_replay='')
        def trial(job,proof,original):
            buf=io.BytesIO()
            with zipfile.ZipFile(buf,'w') as z:
                for k,v in [('report',r),('decision',d),('closure',proof),('prior',original)]:
                    z.writestr('cpu-'+k+'.json',json.dumps(v))
            archive=buf.getvalue()
            digest=hashlib.sha256(archive).hexdigest()
            art=dict(name=f'kamara-14-measurements-{prior.RUN}',id=prior.ARTIFACT,expired=False,digest='sha256:'+digest)
            with patch.object(prior,'DIGEST',digest):
                with self.assertRaises(ValueError):
                    prior.release(run,job,art,archive+b'x')
                return prior.release(run,job,art,archive)
        self.assertEqual(trial(job,c,ref)['run'],IDENTITY['run'])
        for bad,proof,original in [(dict(job,run_attempt=2),c,ref),(job,dict(c,closed=False),ref),
                                    (job,c,dict(ref,verified=False)),(job,dict(c,goal_met=True),ref)]:
            with self.assertRaises(ValueError):
                trial(bad,proof,original)

    def test_screen(self):
        ns=declarations(payload())
        def make(milliseconds):
            steps=[]
            for ms in milliseconds:
                x=dict.fromkeys(ns['K11P_AUX']+ns['K11P_TABLE'],0)
                x.update(io_path=ms*10**6,interval_ns=ms*10**6)
                steps.append(x)
            return dict(tokens=9,drafted=0,accepted=0,max_decode_batch=1,
                token_sha256='0'*64,output_sha256='2'*64,
                recurrence=dict(hist=[9,0,0,0,0],changed=0,peak_relative=0),
                process=dict(matched=True),native=dict(verified=True),ple={'requests':32},
                steps=steps,decode=ns['k11p_stats'](steps),rate=ns['k141_rate'](steps),observed_peak=16_000_000_000)
        a,b=make([16000]*8),make([8000]*4+[850]*4)
        self.assertFalse(a['rate']['proceed'])
        self.assertTrue(b['rate']['proceed'])
        self.assertEqual(ns['k141_pick']([a,b]),1)
        for wrong in [dict(b,output_sha256='8'*64),dict(b,native={'verified':False}),
                      dict(b,observed_peak=16_000_000_001),dict(b,steps=a['steps'])]:
            with self.assertRaises(ValueError):
                ns['k141_pick']([a,wrong])
        policy=dict(selected=True,mode='direct',admit=0,alternate=dict(mode='buffered',admit=0,blind_ms_110mb=50))
        ns.update(r=dict(hybrid=policy),deadline=5000,emit=lambda *a,**k:None,
                  k141_measure=lambda i,p,t:dict([a,b][i],policy=p))
        ns['k141_screen']()
        self.assertEqual(ns['r']['hybrid']['mode'],'buffered')
        ns['r']=dict(hybrid=dict(selected=False))
        with self.assertRaisesRegex(RuntimeError,'SLOW_DIAGNOSTIC'):
            ns['k141_screen']()

    @patch.dict(os.environ,K14_REPLAY='',GITHUB_RUN_ID='123',GITHUB_SHA='abc')
    def test_goal(self):
        profile=dict(prior_reproduced=True,profile_verified=True,session_peak_or_lower_bound=16_000_000_000)
        ok=dict(closed=True,kernel_closed=True,cancel_accepted=True,verified=True,quality_passed=True)
        m=dict(min_tps=10,median_tps=10.4,speed_passed=True,rows=[],controls=[])
        cycle=dict(replay='',selected='B',modes={'A':m,'B':m})
        gate=dict(k14_complete=True,memory_target=True,quality_passed=True,k14_candidate='B')
        r=dict(cycle14=cycle,comparisons={'pool':gate},cpu_only=True,modules_unchanged=True,source_unchanged=True,
               session_cgroup={'kernel_peak_bytes':16_000_000_000},
               screen141=dict(proceed=True,policy=dict(mode='direct',admit=0)))
        first=decide(r,profile,ok)
        self.assertEqual(first['request_replay'],'B')
        self.assertFalse(first['goal_met'])
        self.assertFalse(decide(r,profile,dict(ok,closed=False))['request_replay'])
        self.assertFalse(decide(r,dict(profile,session_peak_or_lower_bound=16_000_000_001),ok)['request_replay'])
        self.assertFalse(decide(r,profile,dict(ok,quality_passed=False))['request_replay'])
        self.assertFalse(decide(r,dict(profile,prior_reproduced=False),ok)['request_replay'])
        self.assertFalse(decide(dict(r,screen141={}),profile,ok)['request_replay'])
        with patch.dict(os.environ,K14_REPLAY='B'),patch('k14_prepare.Path.read_text',return_value=json.dumps(first)):
            cycle['replay']='B'
            self.assertEqual(phase_config(),'B')
            self.assertTrue(decide(r,profile,ok,first)['goal_met'])
            self.assertFalse(decide(r,profile,ok,dict(first,access={}))['goal_met'])
            m['min_tps']=9.99
            self.assertFalse(decide(r,profile,ok,first)['goal_met'])

        cycle.update(replay='')
        cycle['modes']['A']=dict(m,min_tps=10.1,eligible=True)
        cycle['modes']['B']=dict(m,speed_passed=False)
        gate.update(server_min_tps=10.2,exact=True,k14_candidate='')
        profile.update(arms={'baseline':{'min_interval_tps':10.1}})
        first=decide(r,profile,ok)
        self.assertTrue(first['storage_pass'])
        self.assertFalse(first['goal_met'])
        self.assertEqual(first['request_replay'],'B')
        with patch.dict(os.environ,K14_REPLAY='B'):
            cycle.update(replay='B')
            self.assertEqual(decide(r,profile,ok,first)['confirmed_mode'],'A')
            gate.update(server_min_tps=9.9)
            self.assertFalse(decide(r,profile,ok,first)['goal_met'])


if __name__=='__main__':
    unittest.main()
