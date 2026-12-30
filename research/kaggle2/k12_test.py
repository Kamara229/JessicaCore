"""Exercise the exact emitted OFF gate, runner and failed-session paths offline."""
from pathlib import Path
import tempfile
import unittest

import yaml

import k11_gate_test as fixtures
from k12_gate import K12_MODULES, k12_gate
from k12_prepare import payload, transport, runner, prepared, MILESTONES
from k12_prior import IDENTITY, RUN, JOB, SHA, release
from k12_report import summarize
from k3lean_compare import REFERENCE
from k3local_reads_test import declarations


class Cycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code=payload()
        cls.ns=declarations(cls.code)

    def setUp(self):
        seed=fixtures.TestK11()
        seed.setUp()
        self.suite=seed.suite
        self.r=seed.report
        r=self.r
        self.a,=r['arms']=r['arms'][:1]
        self.rows=self.a['rows']
        r.pop('training')
        r.update(session_peak_bytes=fixtures.CAP,session_under_16gb=True,adapter=False)
        r['profiles']=[dict(id=x['id'],tokens=x['tokens'],variant='baseline',valid=True,
                            steps=x['tokens']-1,decode={'mean_ms':97.0}) for x in self.rows]
        for item,(_,digest) in zip(r['manifest'],K12_MODULES[:3]):
            item['sha256']=digest
        r['local_copy']['files']=[dict(bytes=n,source_sha256=h) for n,h in K12_MODULES]
        for item,(_,digest) in zip(r['disk_checks'],2*K12_MODULES):
            item['sha256']=digest

    def check(self):
        g=k12_gate(self.r,self.suite,fixtures.stream_gate,REFERENCE)
        self.assertEqual(g,self.ns['k12_gate'](self.r,self.suite,self.ns['stream_gate'],REFERENCE))
        return g

    def test_exact_and_quality(self):
        g=self.check()
        self.assertTrue(g['goal_met'])
        self.assertEqual((g['paired_controls'],g['correct_total'],g['scores']['code']['correct']),(12,7,3))
        self.rows[12].update(correct=False,passed=0)
        self.assertFalse(self.check()['quality_passed'])
        self.assertEqual(self.check()['regressions'],['cal-code-02'])

    def test_no_false_positive(self):
        r=self.r
        for obj,key,value in [(r,'adapter',True),(r,'source_unchanged',False),
                              (r['profiles'][1]['decode'],'mean_ms',100.01),
                              (r['profiles'][2],'steps',126),(r['session_cgroup'],'missing',1),
                              (r['disk_checks'][-1],'sha256','a'*64),
                              (r['local_copy']['files'][1],'source_sha256','f'*64),
                              (self.rows[8],'route_prefix_hash64','1'),(self.rows[0],'answer_sha256','e'*64),
                              (self.rows[5]['recurrence'],'changed',1)]:
            old,obj[key]=obj[key],value
            self.assertFalse(self.check()['goal_met'],key)
            obj[key]=old
        self.rows[1]['tokens']=127
        self.assertIsNone(self.check()['trial']['min_decode_tps'])
        self.assertFalse(self.check()['goal_met'])

    def test_setup_peak_and_partial(self):
        self.r['session_cgroup']['kernel_peak_bytes']=self.r['session_peak_bytes']=fixtures.CAP+1
        self.r['session_under_16gb']=False
        g=self.check()
        self.assertTrue(g['quality_passed'] and g['speed_target'])
        self.assertFalse(g['goal_met'])
        p,raw=summarize({}, {}, {}, [dict(stage='k11p_partial',variant='baseline',id='speed-1'),
                                      dict(stage='stream_memory',section='build',peak_bytes=fixtures.CAP+1)])
        self.assertEqual(p['over_cap_bytes'],1)
        self.assertTrue(p['partial_requests'])
        self.assertFalse(p['profile_verified'] or raw or p['goal_on_controls_only'])

    def test_release(self):
        prior=dict(**IDENTITY,verified=True,closed=True)
        prepared(prior)
        for field in prior:
            with self.assertRaises(ValueError):
                prepared(dict(prior,**{field:None}))
        meta=dict(head_sha=SHA,status='completed',conclusion='success',run_attempt=1)
        run=dict(meta,id=RUN,path='.github/workflows/kamara-k11-profile.yml',head_branch='research/kamara-moe-pool-test')
        job=dict(meta,id=JOB,name='compare',run_id=RUN)
        with self.assertRaisesRegex(ValueError,'artifact'):
            release(run,job,b'')
        for k,v in [('id',1),('status','in_progress'),('run_attempt',2),('head_sha','x')]:
            with self.assertRaisesRegex(ValueError,'predecessor'):
                release(run,dict(job,**{k:v}),b'')

    def test_single_server(self):
        ns=declarations(self.code)
        events=[]
        with tempfile.TemporaryDirectory() as tmp:
            def arm(label,until,suite,variant):
                events.append((label,variant))
                self.assertEqual((Path(tmp)/'mode').read_text(),'O')
                return dict(rows=self.rows,elapsed_s=1,witness={'mode':3},runtime_ok=True)
            ns.update(root=Path(tmp),suite=self.suite,io_arm=arm,emit=lambda *a,**kw:None,
                      stream_sample=lambda phase:None,r=dict(checkpoint={}))
            ns['k12_cycle']()
            self.assertEqual(events,[('pool','baseline')])
        for item in ('k11_fit(', 'k11_calibrate(', 'k11_cycle(', 'get_encoder(', 'hf_hub_download',
                     'mod_restore_once', 'KAGGLE_API_TOKEN', 'drop_caches', 'split_modules('):
            self.assertNotIn(item,self.code)
        for item in ('k12_rebalance','K12Limit','k11p_collect(root,r,variant,row,emit)',
                     "'--parallel','1'", "'--threads','4'", "'--n-gpu-layers','0'"):
            self.assertIn(item,self.code)
        s=transport()
        self.assertEqual(s.count('.create_kernel_session('),1)
        self.assertIn('kamara-11-profile-modular-t1-r1-52564005036',s)
        self.assertIn('k12_guard.py',runner())

    def test_job_order(self):
        path=Path(__file__).resolve().parents[2]/'.github/workflows/kamara-k12-pool.yml'
        workflow=yaml.safe_load(path.read_text())
        job=workflow['jobs']['compare']
        self.assertEqual(job['needs'],'preflight')
        self.assertEqual(job['concurrency'],{'group':'qwen-kaggle-k01a','cancel-in-progress':False})
        self.assertEqual(workflow['permissions'],{'contents':'read','actions':'read'})
        steps=job['steps']
        self.assertEqual([x['id'] for x in steps if 'KAGGLE_API_TOKEN' in x.get('env',{})],['connect'])
        runs=[x.get('run','') for x in steps]
        self.assertEqual([s.split()[-1] for s in runs if 'k12_steps.py' in s],list(MILESTONES))
        self.assertLess(runs.index('python research/kaggle2/k12_prior.py'),
                        runs.index('python research/kaggle2/k12_steps.py modular start'))
        self.assertIn('always()',steps[-3]['if'])


if __name__=='__main__':
    unittest.main()
