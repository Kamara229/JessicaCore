"""Exercise the complete generated code without allocating a session."""
from pathlib import Path
import unittest
from unittest.mock import patch

import yaml
from k19_prepare import NAME, MILESTONES, payload, transport, runner
import k19_guard
import k19_prior


class Cycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=payload()
        cls.ns=dict(__PROBE_NONCE_VALUE__='verify',__BENCHMARK_SECONDS__=1)
        exec(cls.p.split('import threading\n_stop37=')[0],cls.ns)

    def test_workflow(self):
        wf=yaml.safe_load((Path(__file__).resolve().parents[2]/'.github/workflows/kamara-k19-cpu.yml').read_text())
        self.assertEqual(wf[True]['push']['paths'],['.github/workflows/kamara-k19-cpu.yml'])
        self.assertEqual(wf['permissions'],dict(contents='read',actions='read'))
        a,b=[wf['jobs'][k] for k in ('compare','replay')]
        self.assertEqual((a['needs'],b['needs']),('preflight','compare'))
        for job in (a,b):
            self.assertEqual(job['concurrency'],{'group':'qwen-kaggle-k01a','cancel-in-progress':False})
            self.assertIn('github.run_attempt == 1',job['if'])
            self.assertEqual(['connect'],[s['id'] for s in job['steps'] if 'KAGGLE_API_TOKEN' in s.get('env',{})])
            for s in job['steps'][-3:]:
                self.assertIn('always()',s['if'])
        steps=[s['run'].split()[-1] for s in a['steps'] if 'k19_steps.py' in s.get('run','')]
        self.assertEqual(steps,('start cpu mount volume placement copy engine inventory codec boot refcold refsuffix '
                               'reference cold warm blocks suffix pair draft route check finish').split())
        self.assertEqual(set(steps),set(MILESTONES))
        previous,=[s['with']['name'] for s in b['steps'] if 'download-artifact' in s.get('uses','')]
        self.assertEqual(previous,a['steps'][-1]['with']['name'])
        self.assertIn('k19_guard.py',runner())
        self.assertEqual(a['env']['K19_CYCLE_STOP'],'${{ needs.preflight.outputs.stop }}')
        self.assertEqual(b['timeout-minutes'],145)
        self.assertIn("K17_PREDICT='0'",self.p)
        for second in (False,True):
            t=transport(second)
            self.assertIn('request.enable_gpu=False',t)
            self.assertIn('request.is_private=True',t)
            self.assertEqual(t.count('pool_previous_attempt('),3)
            self.assertIn('prior_pool=owner+"/kamara-19-cpu-' if second else
                          'prior_pool=owner+"/kamara-18-cpu-modular-t1-r1-53259981828"',t)
            self.assertIn('"k19_"',t)
        self.assertIn('480*60',wf['jobs']['preflight']['steps'][0]['run'])
        self.assertLessEqual(sum(x['timeout-minutes'] for x in wf['jobs'].values()),480)

    def test_loader_and_routes(self):
        for replay,p in [('',self.p),('C',payload('C'))]:
            self.assertEqual(p.count(NAME),2)
            self.assertIn('if (idx==1) paths[idx]=',p)
            self.assertIn("expected = {archive} if r['placement19']['selected']",p)
            self.assertIn('k13_pilot(_k14_disk,_k13_moe,ple)',p)
            self.assertIn("emit('local_k19_placement'",p)
            self.assertIn("emit('k19_long_sample',scored=False",p)
            self.assertNotIn("K17_PREDICT='1'",p)
            self.assertNotIn('K18_CORE',p)
            self.assertLess(p.index('                k16_reference(deadline-900)'),p.index('                qualify17=k15_cycle()'))
            self.assertIn("if qualify17:",p)
            self.assertIn('                    k14_cycle()',p)
            self.assertIn("item['min_tps']>=10",p)
        self.assertRaises(ValueError,payload,'A')

    def test_prior_requires_full_identity(self):
        with patch.object(k19_prior.k18_prior,'prepared'):
            ref=k19_prior.identity()
            k19_prior.prepared({'local18':ref})
            for changed in [dict(closed=False),dict(digest='a'*64),dict(peak_bytes=17000000000),
                            dict(speeds=dict(ref['speeds'],suffix=ref['speeds']['warm']))]:
                with self.assertRaises(ValueError):
                    k19_prior.prepared({'local18':dict(ref,**changed)})

    def test_no_credit_for_repeat(self):
        rate=self.ns['k141_rate']
        def sample(ms):
            return [dict(interval_ns=ms*10**6)]*8
        self.assertFalse(rate(sample(15451))['proceed'])
        self.assertTrue(rate(sample(2500))['proceed'])
        self.assertTrue(rate(sample(800))['proceed'])
        self.assertRaises(ValueError,rate,sample(100)[:-1])
        route=self.p.split('def k15_route(')[1].split('def k15_cycle(')[0]
        self.assertIn("possible=estimate['proceed'] or k141_rate(cold['steps'])['proceed']",route)
        self.assertNotIn('k141_rate(warm',route)

    def test_reject_accounting_and_hash_drift(self):
        def arm():
            sample=dict(native=dict(verified=True,source_bytes=10,mode='direct',cache_write=0),
                        victim17=dict(enabled=False),ple17=dict(enabled=False), routes17='c'*64)
            return dict(cold=sample.copy(),warm=sample.copy(),suffix=sample.copy(),
                        controls16=[sample.copy(),sample.copy()],final=sample.copy())
        r=dict(cycle15=arm(),reference16=arm())
        prev=dict(calibri17=dict(routes=k19_guard.routes(r['reference16'])))
        with patch.object(k19_guard,'check_placement',return_value=True), \
             patch.object(k19_guard,'layout_check'),patch.object(k19_guard,'check_live'):
            k19_guard.check_comparison(r,prev,self.ns)
            for edit in [dict(routes17='f'*64),dict(predict17={}),
                         dict(native=dict(verified=True,mode='direct',source_bytes=9,cache_write=0))]:
                with patch.dict(r['cycle15']['suffix'],edit):
                    with self.assertRaises(AssertionError):
                        k19_guard.check_comparison(r,prev,self.ns)


if __name__=='__main__':
    unittest.main()
