"""Run once, verify closure, repeat the immutable workload and time checks on the host."""
import json
import os
from pathlib import Path
import sys
import time

from k3cal_guard import launch
from k3lean_compare import REFERENCE, SUITE
from k12_gate import k12_gate
from k13_prepare import payload, prepared
from k13_report import evidence, summarize


def verify(report, checkpoint):
    assert report['phase']==checkpoint['phase']=='modular' and report['verified']
    assert report['checkpoint_saved'] and report['suite_sha256']==checkpoint['suite']==SUITE
    assert report['ple_sha256']==checkpoint['ple_sha256']
    assert report['comparisons']==checkpoint['comparisons']
    assert list(report['comparisons'])==['pool'] and len(report['arms'])==1
    arm,=report['arms']
    assert checkpoint['evidence']['baseline']==arm['witness']
    assert arm['cache_policy']['name']=='layer_reuse' and 0<arm['witness']['io']['peak']<=6_361_055_232
    assert arm['rows'][-1]['pool_budget']['updates']>0
    for row in arm['rows']:
        stats=row['pool_budget']
        assert stats['single']+stats['batch']==row['expert']['reload_bytes']
        assert len(stats['planned_cells_per_projection'])==48
    stages=report['session_cgroup']['stages']
    assert all(k in stages for k in ('startup','scratch_probe','local_copy','build','initial_sha256',
               'inventory','server_start','baseline_startup','baseline_warmup','baseline_speed',
               'baseline_controls','baseline_extra','baseline_logic','final_sha256','cleanup'))
    ns=dict(__PROBE_NONCE_VALUE__='verify',__BENCHMARK_SECONDS__=1)
    exec(payload().split('import threading\n_stop37=')[0],ns)
    suite=ns['ram_suite']()+[ns['EXAM_CAL'][i] for i in (4,21,6,7)]
    suite[-1]=dict(suite[-1],limit=1536)
    g=ns['k13_extended'](report,k12_gate(report,suite,ns['stream_gate'],REFERENCE))
    assert report.get('promotion') is False and report['experiment']=='Kamara 1.3 Local Pool'
    assert report['local_copy']['strategy']==('hybrid' if report['hybrid']['selected'] else 'local')
    assert not (arm['kernel_used_mask'] & ~report['kernel_trial']['mask'])
    assert g==report['comparisons']['pool'] and g['technical']
    assert g['goal_met']==report['goal_met']==report['whole_session_goal_met']
    assert g['quality_passed']==report['quality_passed']
    return g


if __name__=='__main__':
    phase,=sys.argv[1:]
    if phase!='modular' or os.environ.get('GITHUB_RUN_ATTEMPT')!='1' or not __debug__:
        raise SystemExit('K13_FIRST_ATTEMPT_ONLY')
    prior=evidence('cpu-prior.json')
    prepared(prior)
    ok,state=launch(phase,1,time.time()+294*60)
    closed=state['closed'] and state['cancelled']
    status=dict(kernel_closed=state['closed'],cancel_accepted=state['cancelled'],closed=closed,
                verified=False,goal_met=False)
    try:
        if not ok or not closed or state['terminal']:
            raise SystemExit('K13_SESSION_OR_CLEANUP_INCOMPLETE')
        report=evidence('cpu-report.json')
        gate=verify(report,evidence('cpu-checkpoint.json'))
        Path('cpu-paired.json').write_text(json.dumps(gate,indent=2,allow_nan=False))
        print('K13_PARITY',json.dumps(gate,allow_nan=False))
        # Rebuild all 381 intervals from the raw table before accepting the result.
        profile,_=summarize(report,prior,dict(status,verified=True),[])
        if not profile['profile_verified']:
            raise SystemExit('K13_INVALID_TIMELINE')
        status.update(verified=True,goal_met=profile['goal_on_controls_only'],quality_passed=gate['quality_passed'])
    finally:
        Path('cpu-closure.json').write_text(json.dumps(status,indent=2))
        print('K13_VERIFICATION',json.dumps(status))
