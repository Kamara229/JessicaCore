"""Synthetic paired-arm tests. No model, network access or launcher required."""
from copy import deepcopy
import json
import unittest

from k11_gate import k11_gate
from k3lean_compare import FIELDS, REFERENCE, SUITE
from k3mod_ple import MOD_PLE_BYTES, MOD_PLE_SHA256
from k3stream_gate_test import CAP, EXAM_CAL, RAM, stream_control, stream_gate


class TestK11(unittest.TestCase):
    def setUp(self):
        self.suite = RAM['ram_suite']()+[EXAM_CAL[i] for i in (4, 21, 6, 7)]
        self.suite[-1] = dict(self.suite[-1], limit=1536)
        self.base = stream_control()
        self.base.update(label='pool', variant='baseline', archive_only=True, local_io={'calls': 100},
                         local_mapped=dict(core=True, experts=True, ple=True), peak_arm_cgroup_bytes=CAP)
        for row in self.base['rows']:
            row.update(zip(FIELDS, REFERENCE[row['id']]))
            row.update(peak_sampled_cgroup_bytes=CAP, p95_cgroup_current_bytes=CAP-5000, failure=None,
                       recurrence=dict(hist=[row['tokens'], 0, 0, 0, 0], changed=0, peak_relative=0.))
            row['memory']['cgroup_current_bytes'] = CAP-10_000
            self.rate(row, 10.)
        self.trial = deepcopy(self.base)
        self.trial['variant'] = 'adaptive'
        self.rows = self.trial['rows']
        for row in self.rows:
            row['recurrence'] = dict(hist=[0, 0, row['tokens'], 0, 0], changed=1, peak_relative=.02)
        self.rate(self.rows[2], 12.)
        self.rate(self.rows[3], 11.)
        sizes = [4181885888, 33397156384, 384, MOD_PLE_BYTES]
        self.report = dict(arms=[self.base, self.trial], suite_sha256=SUITE, promotion=False, errors=[],
                           cpu_only=True, modules_unchanged=True, source_unchanged=True, local_removed=True,
                           shards_ok=True, ple_rebuilt=False, source_ple_loaded=False, ple_sha256=MOD_PLE_SHA256,
                           disk_checks=[dict(bytes=x) for x in sizes*2], module_bytes=sum(sizes),
                           manifest=[dict(bytes=x) for x in sizes[:3]], training=dict(dev_passed=True),
                           local_copy=dict(verified=True, bytes=sum(sizes)),
                           session_cgroup=dict(includes_setup=True, includes_control=False, peak_bytes=CAP,
                                               kernel_peak_bytes=None, samples=10, missing=0))

    @staticmethod
    def rate(row, rate):
        row.update(decode_tps=rate, predicted_ms=row['tokens']*1000/rate,
                   wall_s=row['ttft_s']+row['tokens']/rate)

    def gate(self):
        out = k11_gate(self.report, self.suite, stream_gate, REFERENCE)
        json.dumps(out, allow_nan=False)
        return out

    def test_same_answers(self):
        g = self.gate()
        self.assertTrue(g['goal_met'] and g['quality_passed'] and g['comparable_all'])
        self.assertFalse(g['promotion'])
        self.assertEqual(g['adaptive']['correct_total'], 7)
        self.assertEqual(g['baseline']['scores']['logic'], dict(attempted=3, correct=0))
        self.assertEqual(g['delta']['median_decode_tps'], 1.)
        self.assertEqual(g['adaptive']['recurrence']['changed'], 16)
        self.assertEqual(self.gate(), g)

    def test_shorter_logic_and_individual_loss(self):
        row = self.rows[-1]
        row.update(tokens=9, answer_sha256='f'*64, route_prefix_hash64='15', correct=True, passed=1)
        row['recurrence']['hist'][2] = 9
        self.rate(row, 10.)
        g = self.gate()
        self.assertTrue(g['goal_met'] and g['comparable_speed'])
        self.assertEqual(g['gains'], ['cal-logic-02'])
        self.assertEqual(g['changed_answers'], g['gains'])
        self.assertIsNone(g['delta']['all_expert_reload_bytes'])
        self.rows[4].update(correct=False, passed=5, answer_sha256='0'*64)
        g = self.gate()
        self.assertEqual(g['adaptive']['correct_total'], 7)
        self.assertEqual(g['regressions'], ['cal-code-01'])
        self.assertTrue(g['technical'])
        self.assertFalse(g['quality_passed'] or g['goal_met'])

    def test_calibration_drift_and_unmatched_rates(self):
        self.base['rows'][7]['route_prefix_hash64'] = '2'
        g = self.gate()
        self.assertTrue(g['technical'])
        self.assertFalse(g['baseline_parity'] or g['quality_passed'] or g['goal_met'])
        self.assertEqual(g['baseline_drift']['route_prefix_hash64'], ['cal-logic-01'])
        self.rows[1].update(answer_sha256='c'*64)
        self.assertIsNone(self.gate()['delta']['min_decode_tps'])

    def test_missing_incomplete_slow_or_truncated(self):
        self.rate(self.rows[1], 9.999)
        self.assertFalse(self.gate()['speed_target'])
        self.rows[1].update(tokens=127, finish='stop')
        self.rate(self.rows[1], 15.)
        g = self.gate()
        self.assertFalse(g['technical'] or g['goal_met'])
        self.assertIsNone(g['adaptive']['median_decode_tps'])
        self.rows[1]['tokens'], self.rows[1]['finish'] = 128, 'length'
        self.rate(self.rows[1], 15.)
        self.rows[-1].update(tokens=1536, finish='length', failure='length')
        self.rows[-1]['recurrence']['hist'][2] = 1536
        self.rate(self.rows[-1], 10.)
        self.assertFalse(self.gate()['quality_passed'])
        self.rows.pop()
        self.assertFalse(self.gate()['technical'])
        self.report['arms'] = []
        self.assertFalse(self.gate()['goal_met'])

    def test_fails_closed_on_bad_evidence(self):
        r = self.report
        rec = self.rows[1]['recurrence']
        for obj, key, bad in [(r, 'cpu_only', False), (r, 'source_unchanged', False),
                              (r, 'ple_rebuilt', True), (r, 'disk_checks', r['disk_checks'][:4]),
                              (r, 'ple_sha256', '0'*64), (r, 'errors', ['failure']), (r, 'promotion', True),
                              (r['session_cgroup'], 'missing', 1), (self.trial, 'archive_only', False),
                              (self.base, 'runtime_ok', False), (self.trial, 'variant', 'baseline'),
                              (self.base['rows'][1]['recurrence'], 'changed', 1),
                              (rec, 'hist', [126, 0, 0, 0, 0]), (rec, 'hist', [0, 0, 128, 0, -1]),
                              (rec, 'changed', 129), (rec, 'peak_relative', .0202),
                              (rec, 'peak_relative', float('nan'))]:
            old, obj[key] = obj[key], bad
            self.assertFalse(self.gate()['technical'], key)
            obj[key] = old
        for row in self.rows:
            row['recurrence'].update(changed=0, peak_relative=0.)
        self.assertFalse(self.gate()['technical'])

    def test_training_rejection_and_setup_peak(self):
        self.report['training']['dev_passed'] = False
        self.assertFalse(self.gate()['quality_passed'])
        self.report['training']['dev_passed'] = True
        self.report['session_cgroup']['kernel_peak_bytes'] = CAP+1
        g = self.gate()
        self.assertTrue(g['technical'] and g['quality_passed'] and g['speed_target'])
        self.assertFalse(g['memory_target'] or g['goal_met'])


if __name__ == '__main__':
    unittest.main()
