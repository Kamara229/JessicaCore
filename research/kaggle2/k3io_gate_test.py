"""Offline K3-IO tests using the same gate source as the generated notebook."""
import json
from pathlib import Path
import unittest

import k3reuse_gate_test as prior


def load_gate():
    here = Path(__file__).parent
    src = (here/'k3reuse_gate.py').read_text().replace('160, 160, 160, 512]', '160, 160, 160, 768]')
    ns = {}
    exec(src+'\n'+(here/'k3io_gate.py').read_text(), ns)
    return ns['io_gate']


io_gate = load_gate()


class TestIO(unittest.TestCase):
    def setUp(self):
        old = prior.TestReuse()
        old.setUp()
        self.base, self.trial, self.suite = old.base, old.trial, old.suite
        self.suite[-1]['limit'] = 768
        for i, run in enumerate((self.base, self.trial)):
            run.update(label=('packed', 'pool')[i], witness=dict(mode=2+i, hints_failed=0))
            for j, row in enumerate(run['rows']):
                row.update(prompt_tokens=100, first_difference_char=None,
                           route_prefix_hash64=str(2**64-1-j),
                           expert=dict(first=10, repeats=30, reloads=5, reload_bytes=500-i*100,
                                       hits=25, misses=15, drops=5, releases=0, hints=0, tiled=2))
                row['delta_read_bytes'] = 1000-i*100

    def check(self):
        g = io_gate(self.base, self.trial, self.suite)
        json.dumps(g, allow_nan=False)
        return g

    def test_goal_and_modes(self):
        for label, mode in [('pool',3), ('adaptive',4)]:
            self.trial.update(label=label, witness=dict(mode=mode, hints_failed=0))
            g = self.check()
            self.assertTrue(g['goal_met'] and g['io_improved'] and g['routes_match'])
            self.assertNotEqual(g['trial']['reload_source'], g['base']['reload_source'])
            self.assertEqual(g['delta']['speed_expert_reload_bytes'], -300)
            self.assertEqual(g['query_delta']['speed-1']['expert_reload_bytes'], -100)
            self.assertTrue(g['all_reads_reduced'] and g['all_expert_reload_reduced'])
        self.trial['witness']['mode'] = 2
        self.assertFalse(self.check()['technical'])

    def test_speed_vs_all(self):
        row = self.trial['rows'][-1]
        row['delta_read_bytes'] += 20_000
        row['expert']['reload_bytes'] += 20_000
        g = self.check()
        self.assertFalse(g['all_reads_reduced'] or g['all_expert_reload_reduced'])
        self.assertTrue(g['io_improved'] and g['goal_met'])
        self.trial['rows'][1]['delta_read_bytes'] += 300
        self.assertFalse(self.check()['goal_met'])
        self.trial['rows'][1]['delta_read_bytes'] -= 300
        self.trial['rows'][2]['expert']['reload_bytes'] += 300
        self.assertFalse(self.check()['io_improved'])

    def test_absolute_history_separate(self):
        self.trial['rows'][2]['delta_read_bytes'] = 21_186_359_296-1800
        self.base['rows'][2]['delta_read_bytes'] = 71_000_000_000
        g = self.check()
        self.assertFalse(g['below_historical_base'])
        self.assertTrue(g['below_historical_packed'] and g['goal_met'])
        self.trial['rows'][2]['delta_read_bytes'] = 60_997_742_592-1800
        self.assertFalse(self.check()['below_historical_packed'])

    def test_route_or_answer_drift(self):
        self.trial['rows'][0]['route_prefix_hash64'] = '18446744073709551614'
        g = self.check()
        self.assertEqual(g['first_route_difference'], 'warmup')
        self.assertFalse(g['routes_match'] or g['quality_passed'] or g['goal_met'])
        self.trial['rows'][0]['route_prefix_hash64'] = self.base['rows'][0]['route_prefix_hash64']
        self.trial['rows'][8]['first_difference_char'] = 0
        self.assertFalse(self.check()['goal_met'])
        self.trial['rows'][8]['first_difference_char'] = None
        self.trial['rows'][8]['answer_sha256'] = '0'*64
        self.assertFalse(self.check()['quality_passed'])

    def test_cap_and_truncation(self):
        for arm in (self.base, self.trial):
            arm['rows'][-1]['prompt_tokens'] = 256
        self.assertTrue(self.check()['goal_met'])
        self.trial['rows'][-1]['prompt_tokens'] = 257
        self.assertFalse(self.check()['goal_met'])
        del self.trial['rows'][-1]['prompt_tokens']
        self.assertTrue(self.check()['goal_met'])
        for arm in (self.base, self.trial):
            arm['rows'][-1].update(tokens=768, predicted_ms=76800, decode_tps=10,
                                   wall_s=95, finish='length', failure='length')
        g = self.check()
        self.assertTrue(g['technical'] and g['speed_reads_reduced'])
        self.assertEqual(g['trial']['truncated'], ['cal-logic-02'])
        self.assertFalse(g['quality_passed'] or g['goal_met'])

    def test_bad_observations(self):
        row = self.trial['rows'][1]
        for key, value in [('repeats', -1), ('reload_bytes', None), ('reloads', 31), ('hits', 0)]:
            old, row['expert'][key] = row['expert'][key], value
            self.assertFalse(self.check()['technical'])
            row['expert'][key] = old
        self.trial['witness']['hints_failed'] = 1
        self.assertFalse(self.check()['goal_met'])
        self.trial['witness']['hints_failed'] = 0
        self.trial['peak_arm_cgroup_bytes'] += 1
        self.assertFalse(self.check()['memory_target'])
        self.trial['peak_arm_cgroup_bytes'] -= 1
        row['route_prefix_hash64'] = str(2**64)
        self.assertFalse(self.check()['technical'])
        self.trial['rows'].pop()
        self.assertFalse(self.check()['goal_met'])


if __name__ == '__main__':
    unittest.main()
