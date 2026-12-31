"""One allocation, independent immutable-workload validation and mandatory release."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from k3cal_guard import launch
from k3lean_compare import REFERENCE, SUITE
from k12_gate import k12_gate
from k13_report import evidence, summarize
from k14_prepare import payload, phase_config
from k14_prior import prepared


def check_pair(ns, r, suite, prior, replay):
    out = r['cycle14']
    assert out['replay'] == replay and out['complete'] and 'error' not in out
    width = out['draft_width']
    letters = 'A'+replay if replay else ('ABCDE' if width else 'ABCE')
    assert out['order'] == [letters, letters[::-1], letters]
    modes = out['modes']
    assert set(modes) == set(letters)
    if width:
        assert r['speculation']['verified'] and r['speculation']['rollback']
        assert width == r['speculation']['width']
        for arm in ('A','B','alternate'):
            assert {1,width} <= {x['width'] for x in out['blocks'][arm] if x.get('exact') and x.get('verified')}
    for mode, info in modes.items():
        assert info['width'] == (width if mode in 'DE' else 0)
        stats = ns['k14_speed_stats'](info['rows'], modes['A']['rows'], mode)
        assert stats['valid'] and all(info[k] == v for k,v in stats.items())
        for row in info['rows']:
            obs = row['process']
            assert obs['threads'] == (3 if mode in 'CE' else 4)
            assert obs['quad'] == (mode in 'BE') and obs['matched']
            assert row['recurrence']['changed'] == 0 and row['recurrence']['peak_relative'] == 0
            assert 0 <= row['accepted'] <= row['drafted']
    winner = ns['k14_select']({m:dict(x) for m,x in modes.items()}, replay)
    assert winner and winner == out['selected'] and out['speed_passed'] == modes[winner]['speed_passed']
    tasks = suite[4:] + ns['K13_EXTRA'] + ns['k14_tasks']()
    assert out['suite_sha256'] == hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest()
    controls = modes['A']['controls']
    assert controls[:12] == r['arms'][0]['rows'][4:] and controls[12:18] == r['extra_controls']['candidate']
    anchored = prior['extra_reference'] == {x['id']:x['answer_sha256'] for x in controls[12:18]}
    diffs = ns['k14_control_diff'](controls, modes[winner]['controls'], [x['id'] for x in tasks])
    assert diffs['controls_complete'] and all(out[k] == v for k,v in diffs.items())
    repeated = all(ns['k14_same'](x,y) for x,y in zip(modes['A']['rows'], r['arms'][0]['rows'][1:4],strict=True))
    assert out['baseline_repeat'] == repeated
    assert out['quality_passed'] == (diffs['control_parity'] and repeated and modes[winner]['exact'])
    return anchored


def verify(r, checkpoint, prior, replay):
    assert r['phase'] == checkpoint['phase'] == 'modular' and r['verified'] and r['cpu_only']
    assert r['checkpoint_saved'] and r['suite_sha256'] == checkpoint['suite'] == SUITE
    assert r['ple_sha256'] == checkpoint['ple_sha256'] and r['comparisons'] == checkpoint['comparisons']
    assert list(r['comparisons']) == ['pool'] and len(r['arms']) == 1
    arm, = r['arms']
    assert checkpoint['evidence']['baseline'] == arm['witness']
    assert arm['cache_policy']['name'] == 'layer_reuse' and 0 < arm['witness']['io']['peak'] <= 6_361_055_232
    for row in arm['rows']:
        stats = row['pool_budget']
        assert stats['single']+stats['batch'] == row['expert']['reload_bytes']
        assert len(stats['planned_cells_per_projection']) == 48
    assert arm['rows'][-1]['pool_budget']['updates'] > 0
    stages = r['session_cgroup']['stages']
    assert all(k in stages for k in ('startup','scratch_probe','local_copy','build','initial_sha256',
               'inventory','server_start','baseline_startup','baseline_warmup','baseline_speed',
               'baseline_controls','baseline_extra','baseline_logic','final_sha256','cleanup'))
    ns = dict(__PROBE_NONCE_VALUE__='verify', __BENCHMARK_SECONDS__=1)
    exec(payload(replay).split('import threading\n_stop37=')[0], ns)
    suite = ns['ram_suite']()+[ns['EXAM_CAL'][i] for i in (4,21,6,7)]
    suite[-1] = dict(suite[-1], limit=1536)
    base = k12_gate(r,suite,ns['stream_gate'],REFERENCE)
    gate = ns['k14_gate'](r, ns['k13_extended'](r,base))
    assert r['promotion'] is False and r['experiment'] == 'Kamara 1.4 Local Pool'
    assert r['local_copy']['strategy'] == ('hybrid' if r['hybrid']['selected'] else 'local')
    assert r['k14_storage']['strategy'] == r['local_copy']['strategy'] and not r['k14_storage'].get('stop')
    assert not (arm['kernel_used_mask'] & ~r['kernel_trial']['mask'])
    assert gate == r['comparisons']['pool'] and gate['technical'] and gate['k14_complete']
    assert gate['goal_met'] == r['goal_met'] == r['whole_session_goal_met']
    assert gate['quality_passed'] == r['quality_passed']
    anchored = check_pair(ns,r,suite,prior,replay)
    return gate, anchored


if __name__ == '__main__':
    phase, = sys.argv[1:]
    if phase != 'modular' or os.environ.get('GITHUB_RUN_ATTEMPT') != '1' or not __debug__:
        raise SystemExit('K14_FIRST_ATTEMPT_ONLY')
    prior = evidence('cpu-prior.json')
    prepared(prior)
    replay = phase_config()
    if (Path(__file__).parent/'k3cal_payload.py').read_text() != payload(replay):
        raise SystemExit('K14_PAYLOAD_CHANGED')
    ok,state = launch(phase,1,time.time()+294*60)
    closed = state['closed'] and state['cancelled']
    status = dict(kernel_closed=state['closed'],cancel_accepted=state['cancelled'],closed=closed,
                  verified=False,goal_met=False,quality_passed=False)
    try:
        if not ok or not closed or state['terminal']:
            raise SystemExit('K14_SESSION_OR_CLEANUP_INCOMPLETE')
        report = evidence('cpu-report.json')
        gate, anchored = verify(report,evidence('cpu-checkpoint.json'),prior,replay)
        Path('cpu-paired.json').write_text(json.dumps(gate,indent=2,allow_nan=False))
        profile,_ = summarize(report,prior,dict(status,verified=True),[])
        if not profile['profile_verified']:
            raise SystemExit('K14_INVALID_TIMELINE')
        status.update(verified=True,extra_reference=anchored,quality_passed=gate['quality_passed'] and anchored)
    finally:
        Path('cpu-closure.json').write_text(json.dumps(status,indent=2))
        print('K14_VERIFICATION',json.dumps(status))
