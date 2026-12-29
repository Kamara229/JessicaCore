"""Offline tests for the supplemental Local Pool comparison."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import k3lean_compare as local


class Compare(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(zip(local.FIELDS, values), id=key, stage='ram_result',
                          decode_tps=1.+i, ttft_s=i, delta_read_bytes=5000,
                          memory=dict(peak_rss_kib=100), peak_sampled_rss_kib=110,
                          p95_rss_kib=90, p95_cgroup_current_bytes=1000000,
                          expert=dict(reloads=2, reload_bytes=3000),
                          local_io=dict(bytes=4000, calls=3, vectors=1, joined=1, fallbacks=0),
                          cache=dict(direct=4, buffered=0))
                     for i,(key,values) in enumerate(local.REFERENCE.items())]
        self.report = dict(verified=True, cpu_only=True, suite_sha256=local.SUITE,
                           arms=[dict(rows=self.rows)], quality_passed=False,
                           whole_session_goal_met=False, session_peak_bytes=32100000000)

    def test_exact_does_not_override_quality(self):
        for strategy in ('disk','ram_pool'):
            self.report['local_copy'] = dict(strategy=strategy)
            result = local.compare(self.report)
            self.assertTrue(result['exact'])
            self.assertFalse(result['quality_passed'])
            self.assertFalse(result['whole_session_goal_met'])
            self.assertEqual(sum(v['correct'] for v in result['scores'].values()),7)
            self.assertEqual(result['strategy'], strategy)
            t = result['trial']
            self.assertEqual(t['min_decode_tps'],2)
            self.assertEqual(t['median_decode_tps'],3)
            self.assertEqual(t['peak_rss_bytes'],110*1024)
            self.assertEqual(t['max_request_p95_rss_bytes'],90*1024)
            self.assertEqual(t['session_peak_bytes'],32100000000)
            self.assertEqual(t['speed_read_bytes'],15000)
            self.assertEqual(t['speed_local_io_bytes'],12000)
            self.assertEqual(t['speed_expert_reload_bytes'],9000)
            self.assertEqual(t['all_expert_reload_bytes'],45000)
            self.assertEqual(result['delta']['speed_expert_reload_bytes'],9000-38972211200)

    def test_drift(self):
        self.rows[-1]['correct'] = True
        result = local.compare(self.report)
        self.assertFalse(result['exact'])
        self.assertTrue(result['comparable_speed'])
        self.assertEqual(result['changed']['correct'],['cal-logic-02'])
        self.assertIsNone(result['delta']['all_expert_reload_bytes'])
        self.rows[2]['route_prefix_hash64'] = '4'
        self.rows[3]['answer_sha256'] = 'b'*64
        result = local.compare(self.report)
        self.assertFalse(result['comparable_speed'])
        self.assertEqual(result['changed']['answer_sha256'],['speed-3'])
        self.assertEqual(result['changed']['route_prefix_hash64'],['speed-2'])
        self.assertIsNone(result['delta']['speed_expert_reload_bytes'])

    def test_partial(self):
        self.rows[3]['tokens'] = 127
        self.assertIsNone(local.compare(self.report)['trial']['median_decode_tps'])
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder/'cpu-progress.jsonl').write_text(
                '\n'.join(json.dumps(x) for x in self.rows[:3])+'\n{"stage":')
            (folder/'cpu-report.json').write_text('{')
            with patch('builtins.print'):
                local.main(folder)
            out = json.loads((folder/'cpu-local-comparison.json').read_text())
            self.assertFalse(out['verified'])
            self.assertEqual(out['full_speed_count'],2)
            self.assertIsNone(out['trial']['min_decode_tps'])
            self.assertIsNone(out['trial']['speed_local_io_bytes'])
            self.assertIsNone(out['whole_session_goal_met'])
            self.assertIn('speed-3',out['missing'])


if __name__=='__main__':
    unittest.main()
