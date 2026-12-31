"""Preflight for the complete Kamara 1.5 workflow. No Kaggle access."""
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
import k141_prior
from k15_guard import verify_diagnostic
from k12_gate import K12_MODULES
from k3local_reads_test import declarations
import k15_prior as prior
from k15_prepare import MILESTONES, phase_config, payload, runner, transport
from k15_report import decide


class Workflow(unittest.TestCase):
    def test_steps(self):
        path=Path(__file__).resolve().parents[2]/'.github/workflows/kamara-k15-cpu.yml'
        wf=yaml.safe_load(path.read_text())
        self.assertEqual(wf['permissions'],{'actions':'read','contents':'read'})
        self.assertEqual(wf[True]['push']['paths'],['.github/workflows/kamara-k15-cpu.yml'])
        a,b=[wf['jobs'][name] for name in ('compare','replay')]
        self.assertEqual((a['needs'], b['needs']), ('preflight','compare'))
        for job in a,b:
            self.assertEqual(job['concurrency'],{'group':'qwen-kaggle-k01a','cancel-in-progress':False})
            self.assertIn('github.run_attempt == 1',job['if'])
            steps=job['steps']
            self.assertEqual(['connect'],[s['id'] for s in steps if 'KAGGLE_API_TOKEN' in s.get('env',{})])
            for step in steps[-3:]:
                self.assertIn('always()',step['if'])
        steps=[s['run'].split()[-1] for s in a['steps'] if 'k15_steps.py' in s.get('run','')]
        self.assertEqual(set(steps),set(MILESTONES))
        self.assertEqual(steps[-8:],['cold','warm','blocks','suffix','draft','route','check','finish'])
        previous,=[s['with']['name'] for s in b['steps'] if 'download-artifact' in s.get('uses','')]
        self.assertEqual(previous,a['steps'][-1]['with']['name'])
        self.assertNotEqual(previous,b['steps'][-1]['with']['name'])
        self.assertIn('k15_guard.py',runner())

    @classmethod
    def setUpClass(cls):
        cls.source=payload()
        cls.ns=declarations(cls.source)

    def test_payload(self):
        p=self.source
        self.assertIn('Kamara 1.5 Resident Pool',p)
        self.assertNotIn("ctl38('A')",p)
        self.assertNotIn('def train38(',p)
        self.assertIn("plans=[('direct',0)]",p)
        self.assertIn("env['K15_LOOKAHEAD']='1'",p)
        self.assertNotIn('                k141_screen()',p)
        self.assertEqual(p.count('                if k15_cycle():'),1)
        self.assertIn("K14_REPLAY='B'",payload('B'))
        ns=self.ns
        self.assertEqual(len(ns['ram_suite']()[4:])+4+len(ns['K13_EXTRA'])+len(ns['k14_tasks']()),30)
        for second in (True,False):
            t=transport(second)
            self.assertIn('request.enable_gpu=False',t)
            self.assertIn('request.is_private=True',t)
            self.assertEqual(t.count('pool_previous_attempt('),3)
            self.assertIn('prior_pool=owner+"/kamara-15-cpu-' if second else
                          'prior_pool=owner+"/kamara-141-cpu-modular-t1-r1-53034769752"',t)

    def test_predecessor(self):
        job=dict(status='completed',conclusion='failure',head_sha=prior.SHA,run_attempt=1,
                 id=prior.JOB,run_id=prior.RUN,name='compare')
        run=dict(job,id=prior.RUN,head_branch=prior.BRANCH,path='.github/workflows/kamara-k141-cpu.yml')
        r=dict(cpu_only=True,modules_unchanged=True,source_unchanged=True,local_removed=True,
               experiment='Kamara 1.4.1 Local Pool')
        r['screen141']=dict(rows=[dict(tokens=9,token_sha256=prior.TOKEN_SHA,output_sha256=prior.OUTPUT_SHA,
            native=dict(mode='direct',admit=0,verified=True),recurrence=dict(hist=[9,0,0,0,0]),
            decode=dict(intervals=8,mean_ms=prior.identity()['mean_ms']))])
        ref=dict(IDENTITY,previous_diagnostic=k141_prior.identity(),closed=True,verified=True,extra_reference={str(i):'x' for i in range(6)})
        c=dict(closed=True,kernel_closed=True,cancel_accepted=True,verified=False,goal_met=False,quality_passed=False)
        d=dict(c,sha=prior.SHA,run_id=str(prior.RUN),request_replay='')
        def trial(job,proof,original):
            buf=io.BytesIO()
            with zipfile.ZipFile(buf,'w') as z:
                for k,v in [('report',r),('decision',d),('closure',proof),('prior',original)]:
                    z.writestr('cpu-'+k+'.json',json.dumps(v))
            archive=buf.getvalue()
            digest=hashlib.sha256(archive).hexdigest()
            art=dict(name=f'kamara-141-measurements-{prior.RUN}',id=prior.ARTIFACT,expired=False,digest='sha256:'+digest)
            with patch.object(prior,'DIGEST',digest):
                with self.assertRaises(ValueError):
                    prior.release(run,job,art,archive+b'x')
                return prior.release(run,job,art,archive)
        self.assertEqual(trial(job,c,ref)['run'],IDENTITY['run'])
        for bad,proof,original in [(dict(job,run_attempt=2),c,ref),(job,dict(c,closed=False),ref),
                                    (job,c,dict(ref,verified=False)),(job,dict(c,goal_met=True),ref)]:
            with self.assertRaises(ValueError):
                trial(bad,proof,original)

    @patch.dict(os.environ,K14_REPLAY='',GITHUB_RUN_ID='123',GITHUB_SHA='abc')
    def test_goal(self):
        profile=dict(prior_reproduced=True,profile_verified=True,session_peak_or_lower_bound=16_000_000_000)
        ok=dict(diagnostic_verified=True,route="full",closed=True,kernel_closed=True,cancel_accepted=True,verified=True,quality_passed=True)
        m=dict(min_tps=10,median_tps=10.4,speed_passed=True,rows=[],controls=[])
        cycle=dict(replay='',selected='B',modes={'A':m,'B':m})
        gate=dict(k14_complete=True,memory_target=True,quality_passed=True,k14_candidate='B')
        r=dict(cycle14=cycle,comparisons={'pool':gate},cpu_only=True,modules_unchanged=True,source_unchanged=True,
               session_cgroup={'kernel_peak_bytes':16_000_000_000},
               cycle15=dict(complete=True,route='full',policy=dict(mode='direct',admit=0)))
        first=decide(r,profile,ok)
        self.assertEqual(first['request_replay'],'B')
        self.assertFalse(first['goal_met'])
        self.assertFalse(decide(r,profile,dict(ok,closed=False))['request_replay'])
        self.assertFalse(decide(r,dict(profile,session_peak_or_lower_bound=16_000_000_001),ok)['request_replay'])
        self.assertFalse(decide(r,profile,dict(ok,quality_passed=False))['request_replay'])
        self.assertFalse(decide(r,dict(profile,prior_reproduced=False),ok)['request_replay'])
        self.assertFalse(decide(dict(r,cycle15={}),profile,ok)['request_replay'])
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


    def trace(self,ms,n=9):
        ns=self.ns
        steps=[]
        for _ in range(n-1):
            x=dict.fromkeys(ns['K11P_AUX']+ns['K11P_TABLE'],0)
            x.update(io_path=ms*10**6,interval_ns=ms*10**6)
            steps.append(x)
        return dict(tokens=n,first9=prior.TOKEN_SHA,token_sha256=prior.TOKEN_SHA,
                    output_sha256=prior.OUTPUT_SHA,max_decode_batch=1,drafted=0,accepted=0,
                    recurrence=dict(hist=[n,0,0,0,0],changed=0,peak_relative=0),
                    process=dict(matched=True,threads=4),ple={'requests':1},
                    scheduler=dict(enabled=True,verified=True,pending_bytes=0,
                                   issued_bytes=10,used_bytes=8,wasted_bytes=2),
                    native=dict(verified=True,source_bytes=10),prefill=dict(expert_bytes=0),observed_peak=15_000_000_000,steps=steps,
                    server_decode_ms=ms*(n-1),decode=ns['k11p_stats'](steps),
                    last8=ns['k11p_stats'](steps[-8:]))

    def test_worker_publication(self):
        check=self.ns['_k141_ple_stats']
        first='K141_PLE requests=1 cached=1 fetched=0 bytes=8388608\n'
        last='K141_PLE requests=128 cached=23 fetched=105 bytes=8388608'
        self.assertIsNone(check(first))
        self.assertEqual(check(first+last)['fetched'],105)
        self.assertIsNone(check(last+'\n'+first))

    def test_only_new_positions(self):
        ns=self.ns
        cold=self.trace(27000)
        suffix=self.trace(19000,17)
        suffix['steps'][:8]=self.trace(1)['steps']
        suffix.update(server_decode_ms=19001*8,decode=ns['k11p_stats'](suffix['steps']))
        out=dict(cold=cold,warm=self.trace(1),suffix=suffix)
        decision=ns['k15_route'](out,{'rows':[]},{'active':True,'exact':True,'live_tps':500})
        self.assertEqual(decision['route'],'diagnostic_only')
        self.assertAlmostEqual(decision['new_suffix_tps'],1/19)
        out['suffix']=self.trace(100,17)
        self.assertEqual(ns['k15_route'](out,{'rows':[]},{})['route'],'full')
        for change in (dict(first9='x'),dict(observed_peak=16_000_000_001),
                       dict(accepted=2),dict(steps=cold['steps'][:-1]),dict(server_decode_ms=3)):
            with self.assertRaises(ValueError):
                ns['k15_check_trace'](dict(cold,**change),9)

    def test_greedy_protocol(self):
        ns=self.ns
        events=[[0,2,1,3],[2,1,8,9],[1,1,12,15]]
        for n in (9,17):
            ids=list(range(n))
            value=dict(tokens=ids,timings=dict(predicted_n=n,predicted_ms=100*(n-1),cache_n=0),
                       tokens_predicted=n,truncated=False,stop_type='limit',content='abc')
            row=ns['k15_greedy_row'](value,3,events,n)[1]
            self.assertEqual(row['server_decode_tps'],10)
            value['timings']['cache_n']=1
            with self.assertRaises(ValueError):
                ns['k15_greedy_row'](value,3,events,n)

    def test_independent_closure(self):
        ns=self.ns
        def pair(mode):
            base=dict(tokens=9,intervals=8,live=False,recurrence=dict(changed=0,peak_relative=0,
                    hist=[9,0,0,0,0]),max_decode_batch=1,request_sha256='1'*64,verification=[],
                    drafted=0,rejected=0,accepted=0,tps=8,interval_ms=1000,wall_s=2,end_to_end_tps=4.5,
                    token_sha256=prior.TOKEN_SHA,output_sha256=prior.OUTPUT_SHA,width=8)
            return ns['k15_draft_summary'](base,dict(base,live=True),8)
        out=dict(complete=True,scored=False,cold=self.trace(27000),warm=self.trace(100),
                 suffix=self.trace(19000,17),route='diagnostic_only',policy=dict(mode='local',admit=0),
                 mapped=dict(a=True,b=True,c=True),natural=pair('text'),rollback=dict(scored=False,verified=False))
        out['prime']=out['natural']['rows'][0]
        out['final']=out['cold']
        rows=[dict(width=w,positions=8,verified=True,scored=False,exact=True,ideal_ms_per_position=1,
                   token_sha256='a'*64,final_sample_matches=True,routes_sha256='b'*64,
                   coverage=[dict(projections=144,verify_ns=w*1000000,select_ns=0)]*(8//w))
              for w in (1,8,2,4)]
        blocks=dict(rows=rows,seed_sha256=prior.TOKEN_SHA,expected_sha256='a'*64,
                    complete=True,selected=0,scored=False)
        out['assessment']=ns['k15_route'](out,blocks,out['natural'])
        stages='startup build initial_sha256 inventory server_start k15_cold k15_warm k15_suffix k15_live final_sha256 cleanup'
        old=dict(last_screen=prior.identity())
        cp=dict(phase='modular',suite=IDENTITY['suite_sha256'],
                ple_sha256=K12_MODULES[-1][1])
        session=dict(includes_setup=True,samples=42,missing=0,peak_bytes=15000000000,
                     kernel_peak_bytes=15100000000,stages=dict.fromkeys(stages.split()))
        r=dict(phase='modular',experiment='Kamara 1.5 Resident Pool',errors=[],cpu_only=True,shards_ok=True,
               promotion=False,modules_unchanged=True,source_unchanged=True,local_removed=True,
               session_under_16gb=True,checkpoint_saved=True,ple_rebuilt=False,source_ple_loaded=False,
               adapter=False,session_peak_bytes=15100000000,suite_sha256=cp['suite'],ple_sha256=cp['ple_sha256'],
               session_cgroup=session,hybrid=dict(selected=False),k14_storage={},module_bytes=sum(x[0] for x in K12_MODULES),
               local_copy=dict(verified=True,files=[dict(bytes=n,source_sha256=h) for n,h in K12_MODULES]),
               disk_checks=[dict(bytes=n,sha256=h) for n,h in K12_MODULES]*2,
               cycle15=out,draft15=pair('fixture'),blocks15=blocks)
        self.assertEqual(verify_diagnostic(r,cp,old,ns),'diagnostic_only')
        out['warm']['native']['source_bytes']+=1
        with self.assertRaises(AssertionError):
            verify_diagnostic(r,cp,old,ns)
        out['warm']['native']['source_bytes']-=1
        closure=dict(closed=True,route='diagnostic_only',diagnostic_verified=True)
        result=decide(r,{},closure)
        self.assertTrue(result['diagnostic_verified'])
        self.assertFalse(result['quality_passed'] or result['goal_met'] or result['request_replay'])
        for bad in [dict(session_peak_bytes=16100000000),dict(modules_unchanged=False),dict(disk_checks=[])]:
            with self.assertRaises(AssertionError):
                verify_diagnostic(dict(r,**bad),cp,old,ns)


if __name__=='__main__':
    unittest.main()
