"""Offline decision tests. No model, credentials or job submission."""
from copy import deepcopy
import os
import unittest
from unittest.mock import patch

from k3lean_compare import FIELDS, REFERENCE
from k14_cycle import k14_control_diff, k14_speed_stats
from k19_report import CAP, NAME, decide


def fixture(speed=11):
    fixed = [dict(zip(FIELDS, values), id=key, token_sha256=f'{i:064x}', recurrence=dict(changed=0))
             for i,(key,values) in enumerate(REFERENCE.items())]
    for row in fixed[1:4]:
        row.update(predicted_ms=101600)
    controls = fixed[4:]+[dict(fixed[4], id=f'other-{i}') for i in range(18)]
    modes = {}
    for key, rate in [('A',1.25), ('C',speed)]:
        ms = 127000/rate
        rows = [dict(x, interval_ms=ms, intervals=127, tps=rate, wall_s=ms/1000+1, ttft_s=1,
                     process=dict(matched=True), peak_sampled_cgroup_bytes=CAP, decode=dict(read_bytes=1))
                for x in fixed[1:4]]
        modes[key] = dict(rows=rows, controls=deepcopy(controls), width=0, speed_passed=key=='C',
                          **k14_speed_stats(rows, modes.get('A',{}).get('rows',rows), key))
    cycle = dict(modes=modes, replay='', selected='C', complete=True, baseline_repeat=True,
                 suite_sha256='1'*64, quality_passed=True,
                 **k14_control_diff(controls, controls, [x['id'] for x in controls]))
    gate = dict(technical=True, timing_complete=True, exact=True, memory_target=True, k14_complete=True,
                k14_candidate='C', quality_passed=True, server_min_tps=1.25, server_median_tps=1.25,
                paired_controls=12, regressions=[], extra_paired=True, extra_changed=[])
    final = dict(victim17=dict(verified=True), ple17=dict(verified=True,checked=32),
                 tile16=dict(checked_mask=7,used_mask=3), layout16=dict(verified=True))
    probe = dict(tokens=9)
    short = dict(route='full', complete=True, final=final, cold=probe, warm=probe, suffix=probe,
                 controls16=[probe,probe], policy=dict(mode='direct',admit=0))
    r = dict(experiment=NAME, cpu_only=True, modules_unchanged=True, source_unchanged=True, verified=True,
             local_copy=dict(verified=True,moe_volume='tmp'), session_under_16gb=True, session_peak_bytes=CAP,
             session_cgroup=dict(includes_setup=True, missing=0, samples=100, kernel_peak_bytes=CAP, peak_bytes=CAP-1),
             placement19=dict(moe='tmp', dense='private_shmem', ple='input', attempted=True, selected=True,
                              probe=dict(verified=True, source_ns=100, tmp_ns=65)),
             arms=[dict(variant='baseline', rows=fixed)], extra_controls=dict(candidate=controls[12:18]),
             compute16=dict(mask=3), paired16=dict(exact=True), cycle14=cycle, cycle15=short,
             reference16=deepcopy(short), comparisons=dict(pool=gate),
             codec16=dict(rows=[dict(format=k, calibri=dict(records=12)) for k in ('Q2_0','IQ2_S','IQ2_XXS')]))
    profile = dict(profile_verified=True, prior_reproduced=True, session_peak_or_lower_bound=CAP,
                   arms=dict(baseline=dict(budget=dict(mean_ms=800),min_interval_tps=1.25,invalid=[])))
    closure = dict(route='full', closed=True, kernel_closed=True, cancel_accepted=True, diagnostic_verified=True,
                   verified=True, extra_reference=True, quality_passed=True)
    return r,profile,closure


@patch.dict(os.environ, K14_REPLAY='', GITHUB_RUN_ID='19', GITHUB_SHA='test')
class Report(unittest.TestCase):
    def test_replay(self):
        r,p,c = fixture()
        first = decide(r,p,c)
        self.assertEqual(first['request_replay'],'C')
        self.assertTrue(first['baseline_125_reached'])
        self.assertFalse(first['goal_met'])
        self.assertEqual(first['baseline19']['correct_total'],7)
        self.assertEqual(first['baseline19']['server_median_tps'],1.25)
        self.assertAlmostEqual(first['baseline19']['legacy_median_128_tps'],128/101.6)
        os.environ['K14_REPLAY'] = r['cycle14']['replay'] = 'C'
        self.assertTrue(decide(r,p,c,first)['goal_met'])
        for bad in (dict(first,run_id='20'), dict(first,paired_exact=False), dict(first,local_experts=False),
                    dict(first,peak_bytes=CAP+1), dict(first,config16={}), dict(first,request_replay='')):
            self.assertFalse(decide(r,p,c,bad)['goal_met'])
        first['modes']['C']['answer_key']='x'
        self.assertFalse(decide(r,p,c,first)['goal_met'])

    def test_subtarget_replay(self):
        r,p,c = fixture(1.5)
        first = decide(r,p,c)
        os.environ['K14_REPLAY'] = r['cycle14']['replay'] = 'C'
        d = decide(r,p,c,first)
        self.assertTrue(d['reproduced'])
        self.assertFalse(d['goal_met'])

    def test_vetoes(self):
        r,p,c = fixture()
        for obj,key,bad in [
                (r['local_copy'],'moe_volume','input'),(r['placement19'],'selected',False),
                (r['session_cgroup'],'kernel_peak_bytes',CAP+1),(r['session_cgroup'],'missing',1),
                (r['arms'][0]['rows'][2],'tokens',127),(r['arms'][0]['rows'][5],'route_prefix_hash64','changed'),
                (r['cycle14']['modes']['C']['controls'][-1],'token_sha256','a'*64),
                (r['cycle14']['modes']['C']['rows'][0],'intervals',126),
                (r['cycle14']['modes']['C'],'controls',[]),(p['arms']['baseline'],'invalid',[{}]),
                (c,'extra_reference',False),(c,'kernel_closed',False)]:
            with self.subTest(key=key),patch.dict(obj,{key:bad}):
                d = decide(r,p,c)
                self.assertFalse(d['goal_met'] or d['request_replay'] or d['baseline_125_reached'])
        for key in ('predict17','core18','compute18'):
            with patch.dict(r['cycle15']['cold'],{key:{}}):
                self.assertFalse(decide(r,p,c)['diagnostic_verified'])

    def test_partial(self):
        r,p,c = fixture()
        journal = [dict(stage='k19_long_sample', scored=False, timings=r['arms'][0]['rows'][1:4],controls=12)]
        d = decide({}, {}, {}, journal=journal)
        self.assertEqual(d['baseline19']['server_median_tps'],1.25)
        self.assertFalse(d['baseline19']['timing_381'] or d['baseline19']['exact'])
        self.assertFalse(d['baseline_125_reached'] or d['quality_passed'] or d['goal_met'] or d['request_replay'])


if __name__ == '__main__':
    unittest.main()
