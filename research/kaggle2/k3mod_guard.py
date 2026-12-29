"""Require private, closed assembly before an independent CPU measurement."""
import json
import os
from pathlib import Path
import re
import sys
import time
from k3cal_guard import launch
from k3mod_prepare import payload


def verified_inputs(report,checkpoint):
    assert report['phase']==checkpoint['phase']=='assemble'
    assert report['cpu_only'] and report['released'] and report['verified']
    assert not report['errors'] and not report['promotion']
    assert checkpoint['modules']==report['modules'] and set(report['modules'])=={'core','ple'}
    assert report['recovered'] is not report['modules']['ple']['existing']
    result={}
    for name,item in report['modules'].items():
        assert item['private'] and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{1,60}',item['slug'])
        result[name]=item['slug']
    return result


def verify(report,checkpoint):
    assert report['phase']==checkpoint['phase']=='modular' and report['cpu_only'] and report['verified']
    assert report['modules_unchanged'] and report['checkpoint_saved'] and not report['promotion']
    assert report['suite_sha256']==checkpoint['suite'] and report['ple_sha256']==checkpoint['ple_sha256']
    assert report['comparisons']==checkpoint['comparisons'] and not report['errors']
    assert not report['ple_rebuilt'] and not report['source_ple_loaded']
    assert report['module_bytes']==sum(item['bytes'] for item in report['manifest'])+8320040728
    assert list(report['comparisons'])==['pool'] and len(report['arms'])==1
    arm=report['arms'][0]
    assert arm['label']=='pool' and arm['runtime_ok'] and arm['archive_only'] and len(arm['rows'])==16
    assert checkpoint['evidence']['pool']==arm['witness']
    assert len(report['disk_checks'])==8 and sum(z['bytes'] for z in report['disk_checks'])==2*report['module_bytes']
    assert report['session_cgroup']['includes_setup'] and not report['session_cgroup']['includes_control']
    assert all(k in report['session_cgroup']['stages'] for k in (
        'startup','scratch_probe','build','initial_sha256','inventory','server_start',
        'warmup','speed','controls','extra','logic','final_sha256','cleanup'))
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
    phase,=sys.argv[1:]
    if phase=='inputs':
        result=verified_inputs(json.loads(Path('cpu-report.json').read_text()),json.loads(Path('cpu-checkpoint.json').read_text()))
        with open(os.environ['GITHUB_OUTPUT'],'a') as out:
            for k,v in result.items():
                print(k+'='+v,file=out)
        raise SystemExit(0)
    if phase not in ('assemble','modular') or os.environ.get('GITHUB_RUN_ATTEMPT')!='1':
        raise SystemExit('K3MOD_FIRST_ATTEMPT_ONLY')
    ok,state=launch(phase,1,time.time()+319*60)
    if not ok or not state['closed'] or not state['cancelled'] or state['terminal']:
        raise SystemExit('K3MOD_SESSION_OR_CLEANUP_INCOMPLETE')
    report=json.loads(Path('cpu-report.json').read_text())
    checkpoint=json.loads(Path('cpu-checkpoint.json').read_text())
    if phase=='assemble':
        inputs=verified_inputs(report,checkpoint)
        print('K3MOD_PACKAGE_VERIFIED',json.dumps(dict(recovered=report['recovered'],private=True,closed=True)))
    else:
        print('K3MOD_SUMMARY',json.dumps(dict(pool=verify(report,checkpoint),closed=True,modules=True),allow_nan=False))
