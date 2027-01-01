"""Model-free test of the full two-process protocol and rejection conditions."""
import copy
import hashlib
from pathlib import Path
import unittest

import yaml
import k15_test
import k17_prior as prior
import k16_calibri
import k17_bank
from k17_prepare import NAME, MILESTONES, payload, transport, runner
from k17_guard import verify_diagnostic
from k17_report import decide
from k3local_reads_test import declarations
from k12_gate import K12_MODULES
from k14_prior import IDENTITY


class Cycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=payload()
        cls.ns=declarations(cls.p)

    def test_workflow(self):
        wf=yaml.safe_load((Path(__file__).resolve().parents[2]/'.github/workflows/kamara-k17-cpu.yml').read_text())
        self.assertEqual(wf[True]['push']['paths'],['.github/workflows/kamara-k17-cpu.yml'])
        self.assertEqual(wf['permissions'],dict(contents='read',actions='read'))
        a,b=[wf['jobs'][k] for k in ('compare','replay')]
        self.assertEqual((a['needs'],b['needs']),('preflight','compare'))
        for job in (a,b):
            self.assertEqual(job['concurrency'],{'group':'qwen-kaggle-k01a','cancel-in-progress':False})
            self.assertIn('github.run_attempt == 1',job['if'])
            self.assertEqual(['connect'],[s['id'] for s in job['steps'] if 'KAGGLE_API_TOKEN' in s.get('env',{})])
            for s in job['steps'][-3:]:
                self.assertIn('always()',s['if'])
        steps=[s['run'].split()[-1] for s in a['steps'] if 'k17_steps.py' in s.get('run','')]
        self.assertEqual(steps,('start cpu mount volume copy engine inventory codec boot refcold refsuffix '
                               'reference cold warm blocks suffix pair draft route check finish').split())
        self.assertEqual(set(steps),set(MILESTONES))
        previous,=[s['with']['name'] for s in b['steps'] if 'download-artifact' in s.get('uses','')]
        self.assertEqual(previous,a['steps'][-1]['with']['name'])
        self.assertIn('k17_guard.py',runner())
        for second in (False,True):
            t=transport(second)
            self.assertIn('request.enable_gpu=False',t)
            self.assertIn('request.is_private=True',t)
            self.assertEqual(t.count('pool_previous_attempt('),3)
            self.assertIn('prior_pool=owner+"/kamara-17-cpu-' if second else
                          'prior_pool=owner+"/kamara-16-cpu-modular-t1-r1-53063506985"',t)
            self.assertIn('"k17_"',t)

    def test_immutable(self):
        self.assertIn(NAME,self.p)
        self.assertIn("maps[t.name]['offset']=int(t.data_offset)",self.p)
        self.assertIn("K14_REPLAY='B'",payload('B'))
        self.assertNotIn("ctl38('A')",self.p)
        self.assertNotIn('def train38(',self.p)
        self.assertIn("K3_LEAN_IO=str(r.get('queue16'",self.p)
        self.assertEqual(len(self.ns['ram_suite']()[4:])+4+len(self.ns['K13_EXTRA'])+len(self.ns['k14_tasks']()),30)
        keys=['                k16_codec(maps','                k16_reference(deadline',
              '                env.update(K17_BANK','                qualify17=k15_cycle()','                    k12_cycle()']
        self.assertEqual([self.p.index(k) for k in keys],sorted(self.p.index(k) for k in keys))

    def trace(self,ms,n=9):
        x=k15_test.Workflow.trace(self,ms,n)
        if n==17:
            x.update(token_sha256=prior.SUFFIX[0],output_sha256=prior.SUFFIX[1])
        x.update(layout16=dict(on=1,workers=16,verified=True,checks=144,dense=8192,charge=12288,
                               copies=2,records=1,bytes=16384,saved_payload_padding=4096),
                 tile16=dict(checked_mask=7,used_mask=6,rows=48),gather16=dict(enabled=False))
        for step in x['steps']:
            step['hits']=1446
        count=min(8,n-2)
        z=dict.fromkeys(self.ns['_K17_KEYS'],0)
        z.update(shadow=True,steps=count,ready=144*count,opportunities=1446*count)
        x.update(routes17='a'*64,predict17=z,decode=self.ns['k11p_stats'](x['steps']),
                 last8=self.ns['k11p_stats'](x['steps'][-8:]),
                 victim17=self.ns['k17_stats']('K17_VICTIM '+'0 '*11+'0\n'),
                 ple17=self.ns['k17_ple_stats']('K17_PLE rows=32 checked=32 bytes=131072\n'))
        return x

    def test_closure(self):
        ns=self.ns.copy()
        extras=[]
        for key,prompt in ns['K16_TASKS']:
            row=self.trace(8000,6)
            row.update(id=key,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                       peak=14_000_000_000,scored=False)
            row['token_sha256'],row['output_sha256']=prior.CONTROLS[key]
            extras.append(row)
        out=dict(complete=True,scored=False,cold=self.trace(27000),warm=self.trace(90),
                 suffix=self.trace(19000,17),route='diagnostic_only',policy=dict(mode='local',admit=0),
                 mapped=dict(a=True,b=True,c=True),controls16=extras,rollback=dict(scored=False,verified=False,skipped=True))
        out['final']=out['suffix']
        rows=[dict(width=w,positions=8,verified=True,scored=False,exact=True,ideal_ms_per_position=1,
                   token_sha256='a'*64,final_sample_matches=True,routes_sha256=prior.ROUTES,
                   coverage=[dict(projections=144,verify_ns=w*1000000,select_ns=0)]*(8//w))
              for w in (1,8,2,4)]
        blocks=dict(rows=rows,seed_sha256=prior.TOKEN_SHA,expected_sha256='a'*64,
                    complete=True,selected=0,scored=False)
        out['assessment']=ns['k15_route'](out,blocks,{})
        ctrl=copy.deepcopy(dict(out,blocks=blocks))
        for row in (ctrl['cold'],ctrl['warm'],ctrl['suffix'],*ctrl['controls16']):
            row.pop('predict17')
            row['victim17']=row['ple17']=dict(enabled=False)
        raw=b''.join(bytes(2)+bytes(range(j*16,j*16+16)) for j in range(16))*1600
        samples=[dict(format='Q2_0',heldout=12,raw_bytes=12*len(raw),
                      calibri=k16_calibri.kc_study([raw]*4,[raw]*12,None))]
        for fmt,n in [('IQ2_XXS',422400),('IQ2_S',524800)]:
            samples.append(dict(format=fmt,calibration=4,heldout=12,raw_bytes=n*12,
                                calibri=k17_bank.kb_study(1 if fmt=="IQ2_XXS" else 2,[bytes(n)]*4,[bytes(n)]*12)))
        stages=('startup build initial_sha256 inventory server_start k15_cold k15_warm k15_suffix '
                'k16_codec k16_reference_done k16_reference_ru k16_reference_code k16_candidate_ru '
                'k16_candidate_code final_sha256 cleanup')
        old=dict(last_screen=prior.anchor.anchor.identity(),resident15=prior.anchor.identity(),packed16=prior.identity())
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
               compute16=dict(mask=6),kernel_trial=dict(mask=60),codec16=dict(complete=True,rows=samples))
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
        ctrl['suffix']['routes17']='c'*64
        self.assertFalse(ns['k16_pair'](ctrl,out)['exact'])
        with self.assertRaises(AssertionError):
            verify_diagnostic(r,cp,old,ns)
        ctrl['suffix']['routes17']='a'*64
        out['controls16'][1]['token_sha256']='a'*64
        self.assertFalse(ns['k16_pair'](ctrl,out)['exact'])
        with self.assertRaises(ValueError):
            verify_diagnostic(r,cp,old,ns)
        out['suffix']['output_sha256']='c'*64
        with self.assertRaises(ValueError):
            ns['k16_compare_anchor'](out,blocks)


if __name__=='__main__':
    unittest.main()
