"""One private CPU session, no retry or automatic model promotion."""
import json
import os
import time
from pathlib import Path
from k3cal_guard import launch
from k3stream_prepare import payload


def verify(report, checkpoint):
    assert report['phase']==checkpoint['phase']=='stream' and report['cpu_only'] and report['verified']
    assert report['original_shards_restored'] and report['checkpoint_saved'] and not report['promotion']
    assert report['suite_sha256']==checkpoint['suite'] and report['ple_sha256']==checkpoint['ple_sha256']
    assert report['comparisons']==checkpoint['comparisons'] and not report['errors']
    assert list(report['comparisons'])==['pool'] and len(report['arms'])==1
    arm=report['arms'][0]
    assert arm['label']=='pool' and arm['runtime_ok'] and len(arm['rows'])==16
    assert checkpoint['evidence']['pool']==arm['witness']
    assert len(report['disk_checks'])==7 and len(report['transfers'])==3
    assert report['session_cgroup']['includes_setup'] and not report['session_cgroup']['includes_control']
    assert all(k in report['session_cgroup']['stages'] for k in (
        'startup','scratch_probe','build','metadata','download','initial_sha256','inventory','ple',
        'release_setup','server_start','warmup','speed','controls','extra','logic','final_sha256','cleanup'))
    # Recompute the gate locally from the raw records before announcing a result.
    ns=dict(__PROBE_NONCE_VALUE__='check',__BENCHMARK_SECONDS__=1)
    exec(payload().split('import threading\n_stop37=')[0],ns)
    suite=ns['ram_suite']()+[ns['EXAM_CAL'][i] for i in (4,21,6,7)]
    suite[-1]=dict(suite[-1],limit=1536)
    gate=ns['stream_gate'](arm,suite,report['session_cgroup'])
    g=report['comparisons']['pool']
    assert all(v==g[k] for k,v in gate.items()) and gate['technical']
    assert g['goal_met']==report['goal_met']==report['whole_session_goal_met']
    assert g['quality_passed']==report['quality_passed']
    return {k:v for k,v in g.items() if k!='query_delta'}


if __name__=='__main__':
    if os.environ.get('GITHUB_RUN_ATTEMPT')!='1':
        raise SystemExit('STREAM_FIRST_ATTEMPT_ONLY')
    stop=min(int(os.environ['K3STREAM_STOP']),time.time()+330*60)
    ok,state=launch('stream',1,stop-120)
    if not ok or not state['closed'] or not state['cancelled'] or state['terminal']:
        raise SystemExit('STREAM_SESSION_OR_CLEANUP_INCOMPLETE')
    result=verify(json.loads(Path('cpu-report.json').read_text()),json.loads(Path('cpu-checkpoint.json').read_text()))
    print('STREAM_SUMMARY',json.dumps(dict(pool=result,closed=True,weights=True),allow_nan=False))
