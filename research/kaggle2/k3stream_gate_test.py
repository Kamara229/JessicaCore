"""Offline K3-STREAM checks. All trial measurements are synthetic."""
import hashlib
import json
from pathlib import Path
import unittest

from k3direct_gate_test import RAM, EXAM_CAL


def load_gate():
    here = Path(__file__).parent
    src = (here/'k3reuse_gate.py').read_text()
    src = src.replace('160, 160, 160, 512]', '160, 160, 160, 1536]')
    src = src.replace('or n == limits[i])', 'or n == (768 if arm is base and i == 15 else limits[i]))')
    ns = {}
    exec(src+'\n'+(here/'k3stream_gate.py').read_text(), ns)
    return ns['stream_gate'], ns['stream_control']


stream_gate, stream_control = load_gate()
CAP = 16_000_000_000


class TestStream(unittest.TestCase):
    def setUp(self):
        self.suite = RAM['ram_suite']()+[EXAM_CAL[i] for i in (4, 21, 6, 7)]
        self.suite[-1] = dict(self.suite[-1], limit=1536)
        self.arm = stream_control()
        self.arm.update(label='stream', peak_arm_cgroup_bytes=CAP)
        self.rows = self.arm['rows']
        for row in self.rows:
            row.update(peak_sampled_cgroup_bytes=CAP, p95_cgroup_current_bytes=CAP-5000)
            row['memory']['cgroup_current_bytes'] = CAP-10_000
        for row, tps in zip(self.rows[1:4], (10, 12, 11)):
            row.update(decode_tps=tps, predicted_ms=128_000/tps, wall_s=row['ttft_s']+128/tps)
        self.last = self.rows[-1]
        self.last.update(historical_prefix_match=True, tokens=800, finish='stop', correct=True,
                         answer_sha256='f'*64, route_prefix_hash64='123', passed=1, total=1,
                         predicted_ms=500_000, decode_tps=1.6, failure=None)
        self.session = dict(peak_bytes=CAP, kernel_peak_bytes=None, samples=10, missing=0)

    def gate(self):
        g = stream_gate(self.arm, self.suite, self.session)
        json.dumps(g, allow_nan=False)
        return g

    def test_frozen_pool(self):
        digest = hashlib.sha256(json.dumps(stream_control(), sort_keys=True).encode()).hexdigest()
        self.assertEqual(digest, '231d9ace70a50144188e8096f4b9afa437f21be98ab29bfbf1448c3a6676f2d1')
        a = self.gate()['base']
        self.assertTrue(a['technical'])
        self.assertEqual(a['truncated'], ['cal-logic-02'])
        self.assertEqual(sum(a['correct'].values()), 5)
        self.assertEqual(sum(a['extra_correct'].values()), 2)
        self.assertEqual(a['speed_tokens'], [128]*3)
        self.assertAlmostEqual(a['min_decode_tps'], 1.1581007787802498)
        self.assertAlmostEqual(a['median_decode_tps'], 1.4595851699304931)
        self.assertEqual(a['median_ttft_s'], 32.9687)
        self.assertEqual(a['peak_rss_bytes'], 13_621_882_880)
        self.assertEqual(a['max_request_p95_rss_bytes'], 13_620_789_248)
        self.assertEqual(a['peak_arm_cgroup_bytes'], 32_212_258_816)
        self.assertEqual(a['speed_read_bytes'], 41_773_146_112)
        self.assertEqual(a['speed_expert_reload_bytes'], 27_344_998_400)
        self.assertEqual(a['all_read_bytes'], 207_272_923_136)
        self.assertEqual(a['all_expert_reload_bytes'], 182_744_115_200)

    def test_goal_without_io_requirement(self):
        row = self.rows[1]
        row['delta_read_bytes'] += 8192
        row['expert']['reload_bytes'] -= 1024
        self.last['expert']['reload_bytes'] += 2048
        g = self.gate()
        self.assertTrue(g['goal_met'] and g['fixed_exact'] and g['routes_match'])
        self.assertTrue(g['logic_passed'] and g['expert_reload_reduced'])
        self.assertFalse(g['exact'] or g['speed_reads_reduced'])
        self.assertEqual(g['changed'], ['cal-logic-02'])
        self.assertEqual(g['trial']['min_decode_tps'], 10)
        self.assertEqual(g['trial']['median_decode_tps'], 11)
        self.assertEqual(g['delta']['speed_read_bytes'], 8192)
        self.assertEqual(g['delta']['speed_expert_reload_bytes'], -1024)
        self.assertEqual(g['delta']['all_expert_reload_bytes'], 1024)
        self.assertEqual(g['query_delta']['speed-1']['expert_reload_bytes'], -1024)
        self.assertEqual(g['query_delta']['cal-logic-02']['tokens'], 32)

    def test_logic_requirements(self):
        for key, bad in [('historical_prefix_match', False), ('historical_prefix_match', None),
                         ('correct', False), ('failure', 'grader'), ('prompt_tokens', 513),
                         ('answer_sha256', stream_control()['rows'][-1]['answer_sha256'])]:
            old, self.last[key] = self.last[key], bad
            self.assertFalse(self.gate()['quality_passed'], key)
            self.last[key] = old
        self.last.update(tokens=768, predicted_ms=480_000)
        self.assertFalse(self.gate()['logic_extended'])
        self.last.update(tokens=1536, predicted_ms=960_000, wall_s=1100, finish='length',
                         failure='length', correct=False)
        g = self.gate()
        self.assertTrue(g['technical'] and g['speed_target'] and g['memory_target'])
        self.assertFalse(g['quality_passed'] or g['goal_met'])
        self.assertEqual(g['trial']['truncated'], ['cal-logic-02'])

    def test_fixed_drift(self):
        for i, k, bad in [(0, 'route_prefix_hash64', '12'), (14, 'answer_sha256', '0'*64),
                          (3, 'finish', 'stop'), (5, 'correct', False), (4, 'passed', 3)]:
            r = self.rows[i]
            old, r[k] = r[k], bad
            g = self.gate()
            self.assertTrue(g['technical'])
            self.assertFalse(g['quality_passed'] or g['goal_met'], k)
            r[k] = old
        self.suite[-1]['prompt'] += ' '
        self.assertFalse(self.gate()['suite_ok'])

    def test_arm_and_final_session(self):
        before = self.gate()
        self.assertTrue(before['goal_met'])
        for k, bad in [('missing', 1), ('samples', 0), ('peak_bytes', None),
                       ('peak_bytes', CAP+1), ('kernel_peak_bytes', CAP+1), ('kernel_peak_bytes', 0)]:
            old, self.session[k] = self.session[k], bad
            g = self.gate()
            self.assertTrue(g['arm_memory_target'] and g['rss_target'])
            self.assertFalse(g['memory_target'] or g['goal_met'], k)
            self.session[k] = old
        self.session['kernel_peak_bytes'] = CAP+10
        self.assertEqual(self.gate()['session_peak_bytes'], CAP+10)
        self.assertIsNone(before['session']['kernel_peak_bytes'])
        self.session = None
        self.assertFalse(self.gate()['memory_target'])

    def test_memory_includes_warmup_and_between_requests(self):
        self.rows[0]['memory']['peak_rss_kib'] = 15_625_001
        self.assertFalse(self.gate()['rss_target'])
        self.rows[0]['memory']['peak_rss_kib'] -= 1
        self.assertTrue(self.gate()['memory_target'])
        self.rows[0]['peak_sampled_cgroup_bytes'] += 1
        self.assertFalse(self.gate()['memory_target'])
        self.rows[0]['peak_sampled_cgroup_bytes'] -= 1
        self.arm['peak_arm_cgroup_bytes'] += 1
        self.assertFalse(self.gate()['memory_target'])

    def test_incomplete_or_slow(self):
        self.rows[1].update(decode_tps=9.99, predicted_ms=128_000/9.99)
        self.assertFalse(self.gate()['speed_target'])
        self.rows[1].update(tokens=127, finish='stop', decode_tps=10, predicted_ms=12_700)
        g = self.gate()
        self.assertEqual(g['trial']['full_speed_count'], 2)
        self.assertFalse(g['technical'] or g['speed_target'] or g['goal_met'])

    def test_missing_or_inconsistent_measurements(self):
        for obj, key, bad in [(self.arm['witness'], 'mode', 2), (self.arm, 'runtime_ok', False),
                              (self.last, 'route_prefix_hash64', str(2**64)),
                              (self.rows[1]['expert'], 'reloads', 0),
                              (self.rows[1], 'delta_read_bytes', None)]:
            old, obj[key] = obj[key], bad
            self.assertFalse(self.gate()['technical'])
            obj[key] = old
        self.rows.pop()
        g = self.gate()
        self.assertFalse(g['goal_met'] or g['quality_passed'])
        self.assertIsNone(g['delta']['all_expert_reload_bytes'])
        self.assertEqual(g['trial']['full_speed_count'], 3)


if __name__ == '__main__':
    unittest.main()
