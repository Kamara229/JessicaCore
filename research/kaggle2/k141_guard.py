"""One allocation, independent immutable-workload validation and mandatory release."""
import json
import os
from pathlib import Path
import sys
import time

from k3cal_guard import launch
from k3lean_compare import REFERENCE, SUITE
from k12_gate import k12_gate
from k13_report import evidence, summarize
from k141_prepare import payload, phase_config
from k141_prior import prepared
from k14_guard import check_pair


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
    screen = r['screen141']
    choice = ns['k141_pick'](screen['rows'])
    assert screen['selected'] == choice and screen['proceed'] and screen['rows'][choice]['rate']['proceed']
    assert screen['policy'] == screen['rows'][choice]['policy']
    assert arm['k141_ple']['requests'] and arm['k141_ple']['bytes'] == 8<<20
    if r['hybrid']['selected']:
        policy = screen['policy']
        trials = r['hybrid']['trial']
        assert all(r['hybrid'][k] == v for k,v in policy.items()) and arm['hybrid_io']['verified']
        for row in screen['rows']:
            for key in ('mode','admit'):
                assert row['policy'][key] == row['native'][key]
            for blind in (False,True):
                trial, = [t for t in trials if t['blind']==blind and all(
                    row['policy'][k]==t[k] for k in ('mode','admit'))]
                assert not trial['error'] and trial['score'] and trial['score']==ns['_k141_score'](
                    trial['rows'], trial['admit'], blind)
    suite = ns['ram_suite']()+[ns['EXAM_CAL'][i] for i in (4,21,6,7)]
    suite[-1] = dict(suite[-1], limit=1536)
    base = k12_gate(r,suite,ns['stream_gate'],REFERENCE)
    gate = ns['k14_gate'](r, ns['k13_extended'](r,base))
    assert r['promotion'] is False and r['experiment'] == 'Kamara 1.4.1 Local Pool'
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
        raise SystemExit('K141_FIRST_ATTEMPT_ONLY')
    prior = evidence('cpu-prior.json')
    prepared(prior)
    replay = phase_config()
    if (Path(__file__).parent/'k3cal_payload.py').read_text() != payload(replay):
        raise SystemExit('K141_PAYLOAD_CHANGED')
    ok,state = launch(phase,1,time.time()+294*60)
    closed = state['closed'] and state['cancelled']
    status = dict(kernel_closed=state['closed'],cancel_accepted=state['cancelled'],closed=closed,
                  verified=False,goal_met=False,quality_passed=False)
    try:
        if not ok or not closed or state['terminal']:
            raise SystemExit('K141_SESSION_OR_CLEANUP_INCOMPLETE')
        report = evidence('cpu-report.json')
        gate, anchored = verify(report,evidence('cpu-checkpoint.json'),prior,replay)
        Path('cpu-paired.json').write_text(json.dumps(gate,indent=2,allow_nan=False))
        profile,_ = summarize(report,prior,dict(status,verified=True),[])
        if not profile['profile_verified']:
            raise SystemExit('K141_INVALID_TIMELINE')
        status.update(verified=True,extra_reference=anchored,quality_passed=gate['quality_passed'] and anchored)
    finally:
        Path('cpu-closure.json').write_text(json.dumps(status,indent=2))
        print('K141_VERIFICATION',json.dumps(status))
