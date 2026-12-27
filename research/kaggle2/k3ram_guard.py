"""One private Kaggle CPU session, no second kernel or automatic promotion."""
import os
import json
import time
from pathlib import Path
from k3cal_guard import launch

if __name__=='__main__':
    if os.environ.get('GITHUB_RUN_ATTEMPT')!='1':
        raise SystemExit('RAM_FIRST_ATTEMPT_ONLY')
    stop=min(int(os.environ['K3RAM_STOP']),time.time()+255*60)
    ok,state=launch('ram',1,stop-120)
    if not ok:
        raise SystemExit('RAM_SESSION_OR_CLEANUP_INCOMPLETE')
    report=json.loads(Path('cpu-report.json').read_text())
    assert report['phase']=='ram' and report['cpu_only'] and report['verified']
    assert report['original_shards_restored'] and report['checkpoint_saved'] and not report['promotion']
    print('RAM_SUMMARY',json.dumps(report['comparisons'],allow_nan=False))
