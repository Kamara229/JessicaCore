"""Model-free test of the full two-process protocol and rejection conditions."""
import copy
import hashlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import zipfile

import yaml
import k15_test
import k16_prior as prior
from k16_prepare import NAME, MILESTONES, payload, transport, runner
from k16_guard import verify_diagnostic
from k16_report import decide
from k3local_reads_test import declarations
from k12_gate import K12_MODULES
from k14_prior import IDENTITY


class Cycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=payload()
        cls.ns=declarations(cls.p)

    def test_workflow(self):
        wf=yaml.safe_load((Path(__file__).resolve().parents[2]/'.github/workflows/kamara-k16-cpu.yml').read_text())
        self.assertEqual(wf[True]['push']['paths'],['.github/workflows/kamara-k16-cpu.yml'])
        self.assertEqual(wf['permissions'],dict(contents='read',actions='read'))
        a,b=[wf['jobs'][k] for k in ('compare','replay')]
        self.assertEqual((a['needs'],b['needs']),('preflight','compare'))
        for job in (a,b):
            self.assertEqual(job['concurrency'],{'group':'qwen-kaggle-k01a','cancel-in-progress':False})
            self.assertIn('github.run_attempt == 1',job['if'])
            self.assertEqual(['connect'],[s['id'] for s in job['steps'] if 'KAGGLE_API_TOKEN' in s.get('env',{})])
            for s in job['steps'][-3:]:
                self.assertIn('always()',s['if'])
        steps=[s['run'].split()[-1] for s in a['steps'] if 'k16_steps.py' in s.get('run','')]
        self.assertEqual(steps,('start cpu mount volume copy engine inventory codec boot refcold refsuffix '
                               'reference cold warm blocks suffix pair draft route check finish').split())
        self.assertEqual(set(steps),set(MILESTONES))
        previous,=[s['with']['name'] for s in b['steps'] if 'download-artifact' in s.get('uses','')]
        self.assertEqual(previous,a['steps'][-1]['with']['name'])
        self.assertIn('k16_guard.py',runner())
        for second in (False,True):
            t=transport(second)
            self.assertIn('request.enable_gpu=False',t)
            self.assertIn('request.is_private=True',t)
            self.assertEqual(t.count('pool_previous_attempt('),3)
            self.assertIn('prior_pool=owner+"/kamara-16-cpu-' if second else
                          'prior_pool=owner+"/kamara-15-cpu-modular-t1-r1-53046282278"',t)
            self.assertIn('"k16_"',t)

    def test_immutable(self):
        self.assertIn(NAME,self.p)
        self.assertIn("maps[t.name]['offset']=int(t.data_offset)",self.p)
        self.assertIn("K14_REPLAY='B'",payload('B'))
        self.assertNotIn("ctl38('A')",self.p)
        self.assertNotIn('def train38(',self.p)
        self.assertIn("K3_LEAN_IO=str(r.get('queue16'",self.p)
        self.assertEqual(len(self.ns['ram_suite']()[4:])+4+len(self.ns['K13_EXTRA'])+len(self.ns['k14_tasks']()),30)
        keys=['                k16_codec(maps','                k16_reference(deadline',
              '                env.update(K16_POOL','                if k15_cycle():','                    k12_cycle()']
        self.assertEqual([self.p.index(k) for k in keys],sorted(self.p.index(k) for k in keys))

    def test_previous(self):
        job=dict(status='completed',conclusion='success',head_sha=prior.SHA,run_attempt=1,
                 id=prior.JOB,run_id=prior.RUN,name='compare')
        run=dict(job,id=prior.RUN,head_branch=prior.BRANCH,path='.github/workflows/kamara-k15-cpu.yml')
        m=prior.identity()
        out={k:dict(last8=dict(interval_tps=m[k])) for k in ('cold','warm','suffix')}
        out['complete']=True
        out['cold'].update(token_sha256=prior.anchor.TOKEN_SHA,output_sha256=prior.anchor.OUTPUT_SHA)
        out['suffix'].update(token_sha256=m['token_sha256'],output_sha256=m['output_sha256'])
        r=dict(experiment='Kamara 1.5 Resident Pool',cycle15=out,cpu_only=True,modules_unchanged=True,
               source_unchanged=True,local_removed=True,session_peak_bytes=m['peak_bytes'],errors=[],
               blocks15=dict(rows=[dict(width=1,exact=True,routes_sha256=m['routes_sha256'])]))
        ref=dict(IDENTITY,previous_diagnostic=prior.anchor.anchor.identity(),closed=True,verified=True,
                 extra_reference={str(i):'x' for i in range(6)},last_screen=prior.anchor.identity())
        c=dict(closed=True,kernel_closed=True,cancel_accepted=True,verified=False,goal_met=False,quality_passed=False,
               diagnostic_verified=True,route='diagnostic_only')
        d=dict(c,sha=prior.SHA,run_id=str(prior.RUN),request_replay='')
        def trial(job,c):
            mem=io.BytesIO()
            with zipfile.ZipFile(mem,'w') as z:
                for k,v in [('report',r),('decision',d),('closure',c),('prior',ref)]:
                    z.writestr('cpu-'+k+'.json',json.dumps(v))
            blob=mem.getvalue()
            digest=hashlib.sha256(blob).hexdigest()
            art=dict(name=f'kamara-15-measurements-{prior.RUN}',id=prior.ARTIFACT,expired=False,digest='sha256:'+digest)
            with patch.object(prior,'DIGEST',digest):
                with self.assertRaises(ValueError):
                    prior.release(run,job,art,blob+b'0')
                value=prior.release(run,job,art,blob)
                self.assertEqual(value['resident15']['digest'],digest)
                return value
        self.assertEqual(trial(job,c)['resident15']['run'],m['run'])
        for j,k in [(dict(job,run_attempt=2),c),(job,dict(c,closed=False)),(job,dict(c,verified=True))]:
            with self.assertRaises(ValueError):
                trial(j,k)

    def trace(self,ms,n=9):
        x=k15_test.Workflow.trace(self,ms,n)
        if n==17:
            x.update(token_sha256=prior.SUFFIX[0],output_sha256=prior.SUFFIX[1])
        x.update(layout16=dict(on=1,workers=16,verified=True,checks=144,dense=8192,charge=12288,
                               copies=2,records=1,bytes=16384,saved_payload_padding=4096),
                 tile16=dict(checked_mask=7,used_mask=6,rows=48),gather16=dict(enabled=False))
        return x

    def test_closure(self):
        ns=self.ns.copy()
        extras=[]
        for key,prompt in ns['K16_TASKS']:
            row=self.trace(8000,6)
            row.update(id=key,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                       peak=14_000_000_000,scored=False)
            extras.append(row)
        out=dict(complete=True,scored=False,cold=self.trace(27000),warm=self.trace(90),
                 suffix=self.trace(19000,17),route='diagnostic_only',policy=dict(mode='local',admit=0),
                 mapped=dict(a=True,b=True,c=True),controls16=extras,rollback=dict(scored=False,verified=False,skipped=True))
        out['final']=out['suffix']
        rows=[dict(width=w,positions=8,verified=True,scored=False,exact=True,ideal_ms_per_position=1,
                   token_sha256='a'*64,final_sample_matches=True,routes_sha256=prior.ROUTES,
                   coverage=[dict(projections=144,verify_ns=w*1000000,select_ns=0)]*(8//w))
              for w in (1,8,2,4)]
        blocks=dict(rows=rows,seed_sha256=prior.anchor.TOKEN_SHA,expected_sha256='a'*64,
                    complete=True,selected=0,scored=False)
        out['assessment']=ns['k15_route'](out,blocks,{})
        ctrl=copy.deepcopy(dict(out,blocks=blocks))
        for key in ('cold','warm','suffix'):
            ctrl[key]['tile16'].update(checked_mask=0,used_mask=0)
            ctrl[key]['layout16'].update(on=0)
        stages=('startup build initial_sha256 inventory server_start k15_cold k15_warm k15_suffix '
                'k16_codec k16_reference_done k16_reference_ru k16_reference_code k16_candidate_ru '
                'k16_candidate_code final_sha256 cleanup')
        old=dict(last_screen=prior.anchor.identity(),resident15=prior.identity())
        cp=dict(phase='modular',suite=IDENTITY['suite_sha256'],ple_sha256=K12_MODULES[-1][1])
        session=dict(includes_setup=True,samples=42,missing=0,peak_bytes=15000000000,
                     kernel_peak_bytes=15100000000,stages=dict.fromkeys(stages.split()))
        # Separate tests exercise real codec data and the arithmetic probe.
        ns.update(k16_codec_check=lambda d: d['complete'],k16_compute_check=lambda d,m: d['mask']==6)
        r=dict(phase='modular',experiment=NAME,errors=[],cpu_only=True,shards_ok=True,
               promotion=False,modules_unchanged=True,source_unchanged=True,local_removed=True,
               session_under_16gb=True,checkpoint_saved=True,ple_rebuilt=False,source_ple_loaded=False,
               adapter=False,session_peak_bytes=15100000000,suite_sha256=cp['suite'],ple_sha256=cp['ple_sha256'],
               session_cgroup=session,hybrid=dict(selected=False),k14_storage={},module_bytes=sum(x[0] for x in K12_MODULES),
               local_copy=dict(verified=True,files=[dict(bytes=n,source_sha256=h) for n,h in K12_MODULES]),
               disk_checks=[dict(bytes=n,sha256=h) for n,h in K12_MODULES]*2,
               cycle15=out,reference16=ctrl,paired16=ns['k16_pair'](ctrl,out),draft15=dict(skipped=True),blocks15=blocks,
               compute16=dict(mask=6),kernel_trial=dict(mask=60),codec16=dict(complete=True))
        self.assertEqual(verify_diagnostic(r,cp,old,ns),'diagnostic_only')
        closure=dict(closed=True,route='diagnostic_only',diagnostic_verified=True)
        result=decide(r,{},closure)
        self.assertTrue(result['diagnostic_verified'] and result['pair_exact'])
        self.assertFalse(result['quality_passed'] or result['goal_met'] or result['request_replay'])
        self.assertGreater(result['sample_speeds']['warm']['candidate'],10)
        for bad in [dict(session_peak_bytes=16100000000),dict(modules_unchanged=False),dict(disk_checks=[]),
                    dict(codec16=dict(complete=False)),dict(compute16=dict(mask=7))]:
            with self.assertRaises(AssertionError):
                verify_diagnostic(dict(r,**bad),cp,old,ns)
        out['controls16'][1]['token_sha256']='a'*64
        self.assertFalse(ns['k16_pair'](ctrl,out)['exact'])
        with self.assertRaises(AssertionError):
            verify_diagnostic(r,cp,old,ns)
        out['suffix']['output_sha256']='c'*64
        with self.assertRaises(ValueError):
            ns['k16_compare_anchor'](out,blocks)


if __name__=='__main__':
    unittest.main()
