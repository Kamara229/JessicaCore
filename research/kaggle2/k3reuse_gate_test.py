"""Offline checks against the 16 frozen prompts, with synthetic counters."""
import copy
import hashlib
import json
import unittest

from k3direct_gate_test import RAM, EXAM_CAL
from k3reuse_gate import reuse_gate


class TestReuse(unittest.TestCase):
    def setUp(self):
        self.suite = RAM['ram_suite']()+[EXAM_CAL[i] for i in (4,21,6,7)]
        self.suite[-1] = dict(self.suite[-1], limit=512)
        rows = []
        for i, t in enumerate(self.suite):
            n = t['limit'] if i < 4 else 12
            rate = 10+i
            row = dict(id=t['id'], answer_sha256=hashlib.sha256(t['id'].encode()).hexdigest(),
                       tokens=n, finish='length' if i < 4 else 'stop',
                       ttft_s=1+i, wall_s=1+i+n/rate, predicted_ms=1000*n/rate, decode_tps=rate,
                       memory=dict(peak_rss_kib=14_000_000, rss_kib=13_000_000,
                                   cgroup_current_bytes=14_000_000_000),
                       peak_sampled_rss_kib=13_500_000, peak_sampled_cgroup_bytes=15_500_000_000,
                       p95_cgroup_current_bytes=15_000_000_000, p95_rss_kib=13_200_000, samples=5,
                       delta_read_bytes=1000, delta_major_faults=2)
            if i >= 4:
                row.update(domain=t['domain'], correct=i in (4, 5, 6, 8, 9, 12, 13), failure=None)
            rows.append(row)
        self.trial = dict(rows=rows, runtime_ok=True, peak_arm_cgroup_bytes=16_000_000_000)
        self.base = copy.deepcopy(self.trial)
        self.base['peak_arm_cgroup_bytes'] = 32_000_000_000

    def check(self):
        gate = reuse_gate(self.base, self.trial, self.suite)
        json.dumps(gate, allow_nan=False)
        return gate

    def test_read_delta_not_required_for_goal(self):
        g = self.check()
        self.assertTrue(g['goal_met'])
        self.assertFalse(g['speed_reads_reduced'])
        self.trial['rows'][0].update(delta_read_bytes=0, delta_major_faults=0)
        self.trial['rows'][2].update(delta_read_bytes=200, delta_major_faults=1, ttft_s=2)
        self.trial['rows'][9].update(delta_read_bytes=3500, delta_major_faults=9)
        g = self.check()
        self.assertTrue(g['speed_reads_reduced'])
        self.assertEqual(g['trial']['speed_tokens'], [128,128,128])
        self.assertEqual(g['trial']['speed_read_bytes'], 2200)
        self.assertEqual(g['trial']['all_read_bytes'], 16700)
        self.assertEqual(g['delta']['all_major_faults'], 6)
        self.assertEqual(g['delta']['speed_major_faults'], -1)
        self.assertEqual(g['query_delta']['speed-2']['read_bytes'], -800)
        self.assertEqual(g['query_delta']['speed-2']['ttft_s'], -1)
        self.assertEqual(g['trial']['max_request_p95_rss_bytes'], 13_200_000*1024)

    def test_truncated_control_retains_metrics(self):
        for arm in (self.base, self.trial):
            arm['rows'][-1].update(finish='length', failure='length', tokens=512,
                                   decode_tps=10, predicted_ms=51_200, wall_s=67.2)
        g = self.check()
        self.assertTrue(g['technical'] and g['exact'])
        self.assertFalse(g['quality_passed'] or g['goal_met'])
        self.assertEqual(g['base']['truncated'], ['cal-logic-02'])
        self.assertEqual(g['trial']['median_decode_tps'], 12)
        self.assertEqual(g['trial']['median_ttft_s'], 3)
        self.assertEqual(g['trial']['peak_arm_cgroup_bytes'], 16_000_000_000)
        self.assertEqual(g['trial']['speed_major_faults'], 6)
        self.assertEqual(g['base']['correct'], dict(code=2, data=2, engineering=1, logic=0))
        self.assertEqual(g['trial']['extra_correct'], dict(code=1, data=1, engineering=0, logic=0))

    def test_historical_floors_and_peer_regression(self):
        for arm in (self.base, self.trial):
            arm['rows'][12]['correct'] = False
            arm['rows'][14]['correct'] = True
        self.assertFalse(self.check()['quality_passed'])
        for arm in (self.base, self.trial):
            arm['rows'][12]['correct'] = True
            arm['rows'][6]['correct'] = False
        self.assertFalse(self.check()['quality_passed'])
        for arm in (self.base, self.trial):
            arm['rows'][6]['correct'] = True
        self.trial['rows'][14]['correct'] = False
        self.assertEqual(self.check()['losses'], ['cal-engineering-02'])
        self.assertFalse(self.check()['quality_passed'])

    def test_peak_includes_warmup_and_idle(self):
        row = self.trial['rows'][0]
        row['memory']['peak_rss_kib'] = 15_625_000
        self.assertTrue(self.check()['goal_met'])
        row['memory']['peak_rss_kib'] += 1
        self.assertFalse(self.check()['rss_target'])
        row['memory']['peak_rss_kib'] -= 1
        self.trial['peak_arm_cgroup_bytes'] += 1
        self.assertFalse(self.check()['cgroup_target'])
        self.trial['peak_arm_cgroup_bytes'] -= 1
        row['peak_sampled_cgroup_bytes'] = 16_000_000_001
        self.assertFalse(self.check()['memory_target'])
        self.trial['peak_arm_cgroup_bytes'] = None
        self.assertFalse(self.check()['technical'])

    def test_incomplete_or_invalid(self):
        for i, k, v in [(0,'answer_sha256','a'*64), (2,'decode_tps',float('nan')), (2,'tokens',127),
                        (4,'answer_sha256','invalid'), (5,'domain','logic'), (7,'failure','worker_error'),
                        (1,'delta_read_bytes',None), (0,'delta_major_faults',-1), (3,'samples',0),
                        (4,'p95_cgroup_current_bytes',None), (9,'peak_sampled_rss_kib',None)]:
            row = self.trial['rows'][i]
            old, row[k] = row[k], v
            self.assertFalse(self.check()['goal_met'], k)
            row[k] = old
        self.suite[-1]['limit'] = 224
        self.assertFalse(self.check()['technical'])
        self.suite[-1]['limit'] = 512
        self.trial['rows'].pop()
        g = self.check()
        self.assertFalse(g['technical'])
        self.assertEqual(g['trial']['missing'], ['cal-logic-02'])
        self.assertIsNone(g['trial']['all_read_bytes'])
        self.assertEqual(g['trial']['speed_read_bytes'], 3000)

    def test_missing_io_preserves_timings(self):
        self.trial['rows'][1]['delta_read_bytes'] = None
        g = self.check()
        self.assertFalse(g['technical'] or g['speed_reads_reduced'] or g['goal_met'])
        self.assertEqual(g['trial']['full_speed_count'], 3)
        self.assertEqual(g['trial']['median_decode_tps'], 12)
        self.assertIsNone(g['trial']['speed_read_bytes'])
        self.assertIsNone(g['delta']['speed_read_bytes'])

    def test_speed_minimum_and_regression(self):
        row = self.trial['rows'][1]
        row.update(predicted_ms=12801, decode_tps=128000/12801)
        self.assertFalse(self.check()['speed_target'])
        row.update(predicted_ms=12800, decode_tps=10)
        self.assertTrue(self.check()['speed_target'])
        self.assertFalse(self.check()['goal_met'])
        self.trial['rows'][1] = copy.deepcopy(self.base['rows'][1])
        self.trial['runtime_ok'] = False
        self.assertFalse(self.check()['technical'])


if __name__ == '__main__':
    unittest.main()
