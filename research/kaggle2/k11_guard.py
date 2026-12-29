"""Guard one allocation and independently replay the host-side acceptance criteria."""
import json
import os
from pathlib import Path
import re
import sys
import time

from k3cal_guard import launch
from k3lean_compare import REFERENCE, SUITE
from k11_gate import k11_gate
from k11_prepare import payload


def verify(report,checkpoint):
    assert report['phase']==checkpoint['phase']=='modular' and report['verified']
    assert report['checkpoint_saved'] and not report['promotion']
    assert report['suite_sha256']==checkpoint['suite']==SUITE
    assert report['ple_sha256']==checkpoint['ple_sha256']
    assert report['comparisons']==checkpoint['comparisons']
    assert list(report['comparisons'])==['pool'] and len(report['arms'])==2
    assert report['adapter'] and report['training']==checkpoint['training']
    training=report['training']
    assert training['fit'] in range(32,65,4) and training['dev']==16
    assert training['width']==32 and training['steps']==4 and training['max_relative']==.02
    assert re.fullmatch('[0-9a-f]{64}',training['sha256']) and training['stored_in_session_only']
    stages=report['session_cgroup']['stages']
    assert all(k in stages for k in ('startup','scratch_probe','local_copy','build','initial_sha256',
               'inventory','server_start','calibration','fit','final_sha256','cleanup'))
    for arm,v in zip(report['arms'],('baseline','adaptive')):
        assert arm['variant']==v and arm['runtime_ok'] and arm['archive_only'] and len(arm['rows'])==16
        assert checkpoint['evidence'][v]==arm['witness']
        assert all(v+'_'+k in stages for k in ('startup','warmup','speed','controls','extra','logic'))
    ns=dict(__PROBE_NONCE_VALUE__='verify',__BENCHMARK_SECONDS__=1)
    exec(payload().split('import threading\n_stop37=')[0],ns)
    suite=ns['ram_suite']()+[ns['EXAM_CAL'][i] for i in (4,21,6,7)]
    suite[-1]=dict(suite[-1],limit=1536)
    g=k11_gate(report,suite,ns['stream_gate'],REFERENCE)
    assert g==report['comparisons']['pool'] and g['technical']
    assert g['goal_met']==report['goal_met']==report['whole_session_goal_met']
    assert g['quality_passed']==report['quality_passed']
    return g


if __name__=='__main__':
    phase,=sys.argv[1:]
    if phase!='modular' or os.environ.get('GITHUB_RUN_ATTEMPT')!='1':
        raise SystemExit('K11_FIRST_ATTEMPT_ONLY')
    ok,state=launch(phase,1,time.time()+319*60)
    closed=state['closed'] and state['cancelled']
    status=dict(kernel_closed=state['closed'],cancel_accepted=state['cancelled'],closed=closed,
                verified=False,goal_met=False)
    try:
        if not ok or not closed or state['terminal']:
            raise SystemExit('K11_SESSION_OR_CLEANUP_INCOMPLETE')
        gate=verify(json.loads(Path('cpu-report.json').read_text()),
                    json.loads(Path('cpu-checkpoint.json').read_text()))
        status.update(verified=True,goal_met=gate['goal_met'],quality_passed=gate['quality_passed'])
        Path('cpu-paired.json').write_text(json.dumps(gate,indent=2,allow_nan=False))
        print('K11_PAIRED',json.dumps(gate,allow_nan=False))
    finally:
        Path('cpu-closure.json').write_text(json.dumps(status,indent=2))
        print('K11_VERIFICATION',json.dumps(status))
