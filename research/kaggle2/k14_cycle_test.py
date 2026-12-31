"""Offline tests. No network requests, models, or Kaggle sessions."""
import contextlib
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import k14_cycle as live


def fixture(name,tokens=128,rate=1.,speed=True):
    row=dict(id=name,tokens=tokens,finish='length' if speed else 'stop',
             answer_sha256='a'*64,token_sha256='b'*64,predicted_ms=(tokens-1)*1000/rate,
             interval_ms=(tokens-1)*1000/rate,tps=rate,ttft_s=10.,wall_s=10+(tokens-1)/rate,
             intervals=tokens-1,peak_sampled_cgroup_bytes=11_000_000_000,decode=dict(read_bytes=127_000_000),
             recurrence=dict(changed=0),process=dict(matched=True),kernel_tiles=1,drafted=2,max_batch=4)
    if not speed:
        row['correct']=True
    return row


def speed_rows(rate):
    return [fixture('speed-'+str(i),rate=rate) for i in range(1,4)]


class CycleTests(unittest.TestCase):
    def test_trace(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'tmp'
            path.write_text('10000000 89 0 0\n110000000 4096 3 2\n110000001 29 3 2\n')
            row=dict(tokens=3)
            live.k14_read_tokens(path,row)
            self.assertFalse(path.exists())
            self.assertEqual(row['token_sha256'],hashlib.sha256(json.dumps([89,4096,29]).encode()).hexdigest())
            self.assertAlmostEqual(row['tps'],20.,places=5)
            self.assertEqual(row['p95_ms'],100.)
            self.assertEqual(row['intervals'],2)
            self.assertEqual(row['accepted'],2)
            path.write_text('3 1 0 0\n1 2 0 0\n')
            with self.assertRaises(ValueError):
                live.k14_read_tokens(path,dict(tokens=2))
            self.assertFalse(path.exists())
            path.write_text('5 2 0 0\n')
            with self.assertRaises(ValueError):
                live.k14_read_tokens(path,dict(tokens=2))

    def test_gate_needs_independent_time_and_full_sequence(self):
        m={k:dict(rows=speed_rows(v)) for k,v in zip('ABCDE',[1,1.2,1.5,2,1.25])}
        m['C']['rows'][0]['token_sha256']='f'*64
        for x in m['D']['rows']:
            x['drafted']=0
        for x in m['E']['rows']:
            x['wall_s']=145
        self.assertEqual(live.k14_select(m,''),'B')
        self.assertFalse(m['C']['exact'])
        self.assertFalse(m['D']['eligible'])
        self.assertFalse(m['E']['speed_passed'])
        self.assertEqual(live.k14_select(m,'C'),'C')
        self.assertFalse(m['C']['speed_passed'])
        broken=speed_rows(2)
        broken[1]['tokens']=126
        self.assertFalse(live.k14_speed_stats(broken,m['A']['rows'],'B')['valid'])
        broken=speed_rows(1.3)
        broken[1]['tps']=2.
        self.assertFalse(live.k14_speed_stats(broken,m['A']['rows'],'B')['valid'])
        self.assertEqual(m['A']['read_MB_per_step'],1.)

    def test_controls(self):
        ids=[str(i) for i in range(18)]+[x['id'] for x in live.k14_tasks()]
        self.assertEqual(len(set(ids)),30)
        self.assertEqual([x['domain'] for x in live.k14_tasks()],['logic']*6+['engineering']*6)
        a=[fixture(q,tokens=3,speed=False) for q in ids]
        b=copy.deepcopy(a)
        self.assertTrue(live.k14_control_diff(a,b,ids)['control_parity'])
        b[0]['token_sha256']='c'*64
        b[1]['correct']=False
        out=live.k14_control_diff(a,b,ids)
        self.assertEqual(out['changed'],['0','1'])
        self.assertEqual(out['regressions'],['1'])
        self.assertFalse(live.k14_control_diff(a[:-1],a[:-1],ids)['control_parity'])
        a[5]['finish']='length'
        self.assertFalse(live.k14_control_diff(a,a,ids)['controls_complete'])

    def test_replay_gate(self):
        g=dict(diagnostics_complete=True,quality_passed=True,technical=True,
               memory_target=True,timing_complete=True)
        v=dict(complete=True,selected='B',quality_passed=True,replay='',
               speed_passed=True,repeatable_candidate='B',
               modes={'B':dict(eligible=True,min_tps=11.,median_tps=13.)})
        result=live.k14_gate({'cycle14':v},g.copy())
        self.assertFalse(result['goal_met'])
        self.assertEqual(result['k14_candidate'],'B')
        v['replay']='B'
        self.assertTrue(live.k14_gate({'cycle14':v},g.copy())['goal_met'])
        for field in g:
            bad=live.k14_gate({'cycle14':v},dict(g,**{field:False}))
            self.assertFalse(bad['goal_met'])
            self.assertFalse(bad['k14_candidate'])

    def test_full_and_clean_round(self):
        # Exercise the actual orchestration, mocking only heavyweight engine calls.
        @contextlib.contextmanager
        def server(mode,stage,until,width=0):
            yield 1,dict(matched=True)
        def request(pid,task,mode,until,speed=False):
            rate=dict(A=1.,B=1.1,C=1.15,D=1.3,E=1.5)[mode]
            return fixture(task['id'],task['limit'],rate,task['limit'] in (32,128))
        def blocks(out,until):
            out.update(block_complete=True)
            return 8
        old=[dict(id=str(i),limit=4) for i in range(18)]
        prior=[fixture(x['id'],4,speed=False) for x in old]
        doc=dict(arms=[dict(rows=[{}]+speed_rows(1.)+prior[:12])],extra_controls=dict(candidate=prior[12:]))
        suite=[dict(id='warmup',limit=32)]+[dict(id='speed-'+str(i),limit=128) for i in range(1,4)]+old[:12]
        for replay,winner,order in [('', 'E','ABCDE'),('C','C','AC')]:
            with patch.multiple(live,create=True,suite=suite,r=doc,K14_REPLAY=replay,K13_EXTRA=old[12:],
                emit=lambda *a,**k:None,k14_server=server,k14_budget=lambda *a:None,
                k14_block_checks=blocks,k14_request=request):
                out=doc['cycle14']=dict(request_peak=0)
                live.k14_run(out,time.monotonic()+6000)
                self.assertTrue(out['complete'])
                self.assertEqual(out['repeatable_candidate'],winner)
                self.assertEqual(out['scores'],[[12,6,6,6]]*2)
                self.assertEqual(out['order'],[order,order[::-1],order])
                for state in out['modes'].values():
                    self.assertEqual(len(state['rows']),3)

    def test_reject_invalid_replay(self):
        with self.assertRaises(ValueError):
            live.patch('','A')


if __name__=='__main__':
    unittest.main()
