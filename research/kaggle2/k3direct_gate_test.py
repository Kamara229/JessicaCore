"""Exercise the real K3-RAM suite and pairing logic with synthetic measurements."""
import copy
import hashlib
import json
from pathlib import Path
import runpy
import time
import unittest

from k38exam import EXAM38
from k3cal_exam import EXAM_CAL
from k3direct_gate import direct_gate

RAM = runpy.run_path(str(Path(__file__).with_name('k3ram_bench.py')),
                     init_globals=dict(time=time, EXAM38=EXAM38, EXAM_CAL=EXAM_CAL))


class TestDirectGate(unittest.TestCase):
    def setUp(self):
        self.suite = RAM['ram_suite']() + [EXAM_CAL[i] for i in (4, 21, 6, 7)]
        rows = []
        for i, t in enumerate(self.suite):
            n = t['limit'] if i < 4 else 12
            row = dict(id=t['id'], answer_sha256=hashlib.sha256(t['id'].encode()).hexdigest(),
                       tokens=n, finish='length' if i < 4 else 'stop',
                       ttft_s=1, wall_s=1+n/10, predicted_ms=n*100, decode_tps=10,
                       memory=dict(peak_rss_kib=14_000_000, rss_kib=13_000_000,
                                   cgroup_current_bytes=14_000_000_000),
                       peak_sampled_rss_kib=13_500_000, peak_sampled_cgroup_bytes=16_000_000_000,
                       p95_cgroup_current_bytes=15_000_000_000, p95_rss_kib=13_200_000, samples=5)
            if i >= 4:
                row.update(domain=t['domain'], correct=i in (4, 5, 6, 8, 9, 12, 13, 14), failure=None)
            rows.append(row)
        self.trial = dict(rows=rows, runtime_ok=True)
        self.base = copy.deepcopy(self.trial)
        for row in self.base['rows']:
            row['memory']['peak_rss_kib'] = 22_000_000
            row['peak_sampled_cgroup_bytes'] = 32_000_000_000

    def check(self):
        paired = RAM['ram_compare'](self.base, self.trial, self.suite)
        gate = direct_gate(self.base, self.trial, self.suite, paired)
        json.dumps(gate, allow_nan=False)
        return gate

    def test_exact_limits(self):
        self.trial['rows'][0]['memory']['peak_rss_kib'] = 15_625_000
        gate = self.check()
        self.assertTrue(gate['goal_met'])
        self.assertEqual(gate['trial']['max_request_p95_rss_bytes'], 13_200_000*1024)
        self.assertEqual(gate['trial']['peak_rss_bytes'], 16_000_000_000)
        self.trial['rows'][0]['memory']['peak_rss_kib'] += 1
        self.assertFalse(self.check()['memory_target'])

    def test_missing_or_over_limit(self):
        row = self.trial['rows'][0]
        for k, v in [('peak_sampled_cgroup_bytes', 16_000_000_001),
                     ('peak_sampled_rss_kib', 15_625_001), ('p95_cgroup_current_bytes', None),
                     ('peak_sampled_rss_kib', None), ('peak_sampled_cgroup_bytes', None), ('samples', 0)]:
            old, row[k] = row[k], v
            self.assertFalse(self.check()['goal_met'], k)
            row[k] = old
        self.trial['runtime_ok'] = False
        self.assertFalse(self.check()['technical'])

    def test_bad_queries(self):
        for i, k, v in [(2,'tokens',127), (1,'decode_tps',float('nan')), (3,'predicted_ms',0),
                        (4,'finish','length'), (10,'failure','worker_error'), (0,'answer_sha256','a'*64),
                        (5,'correct',False), (7,'domain','data')]:
            row = self.trial['rows'][i]
            old, row[k] = row[k], v
            self.assertFalse(self.check()['goal_met'], k)
            row[k] = old
        self.trial['rows'].pop()
        self.assertFalse(self.check()['technical'])

    def test_historical_floor(self):
        # Both arms lose an old code answer. The new code answer must not hide this.
        for arm in (self.base, self.trial):
            arm['rows'][4]['correct'] = False
        gate = self.check()
        self.assertEqual(gate['trial']['correct']['code'], 1)
        self.assertEqual(gate['trial']['extra_correct']['code'], 1)
        self.assertFalse(gate['quality_passed'])

    def test_extra_regression(self):
        row = self.trial['rows'][13]
        row['correct'] = False
        gate = self.check()
        self.assertEqual(gate['losses'], ['cal-data-06'])
        self.assertFalse(gate['quality_passed'])
        row.update(correct=True, answer_sha256='0'*64)
        gate = self.check()
        self.assertEqual(gate['changed'], ['cal-data-06'])
        self.assertFalse(gate['goal_met'])
        self.base['rows'][13]['answer_sha256'] = row['answer_sha256'] = 'invalid'
        self.assertFalse(self.check()['technical'])

    def test_extra_must_be_complete(self):
        self.trial['rows'][15]['finish'] = 'length'
        self.assertFalse(self.check()['technical'])
        self.suite = self.suite[:12]
        for arm in (self.base, self.trial):
            del arm['rows'][12:]
        self.assertFalse(self.check()['technical'])

    def test_rate_and_regression(self):
        row = self.trial['rows'][2]
        row.update(predicted_ms=12_801, decode_tps=128_000/12_801)
        self.assertFalse(self.check()['speed_target'])
        row.update(predicted_ms=12_800, decode_tps=10)
        for row in self.base['rows'][1:4]:
            row.update(predicted_ms=6400, decode_tps=20)
        self.assertFalse(self.check()['goal_met'])


if __name__ == '__main__':
    unittest.main()
