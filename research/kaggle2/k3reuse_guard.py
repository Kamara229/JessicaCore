"""One session, one CPU trial. Verify the result only after shutdown."""
import json
import os
import time
from pathlib import Path
from k3cal_guard import launch


if __name__ == '__main__':
    if os.environ.get('GITHUB_RUN_ATTEMPT')!='1':
        raise SystemExit('REUSE_FIRST_ATTEMPT_ONLY')
    stop=min(int(os.environ['K3REUSE_STOP']),time.time()+290*60)
    ok,state=launch('reuse',1,stop-120)
    if not ok or not state['closed'] or not state['cancelled'] or state['terminal']:
        raise SystemExit('REUSE_SESSION_OR_CLEANUP_INCOMPLETE')
    report=json.loads(Path('cpu-report.json').read_text())
    checkpoint=json.loads(Path('cpu-checkpoint.json').read_text())
    assert report['phase']==checkpoint['phase']=='reuse' and report['cpu_only'] and report['verified']
    assert report['original_shards_restored'] and report['checkpoint_saved'] and not report['promotion']
    assert report['suite_sha256']==checkpoint['suite'] and report['ple_sha256']==checkpoint['ple_sha256']
    assert report['comparisons']==checkpoint['comparisons'] and not report['errors']
    assert list(report['comparisons'])==['reuse','packed']
    assert all(a['runtime_ok'] and len(a['rows'])==16 for a in report['arms']) and len(report['arms'])==3
    print('REUSE_SUMMARY',json.dumps(dict(results={label:{k:v for k,v in g.items() if k!='query_delta'}
          for label,g in report['comparisons'].items()},goal=report['goal_met'],
          qualifying=report['qualifying_arms'],closed=True,weights=True),allow_nan=False))
