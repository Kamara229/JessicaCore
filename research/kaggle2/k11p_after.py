"""Serialize the profiler behind the pinned Kamara 1.1 job, with positive closure proof."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request
import zipfile

from k3lean_compare import IDS, SUITE

REPO = 'Kamara229/JessicaCore'
RUN, JOB = 52558576325, 162620324246
SHA = '31d2746bf852073c3556ae8001317071e836464a'
LIMIT = 16 << 20


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def download(route):
    url = 'https://api.github.com/repos/'+REPO+'/actions/'+route
    opener = build_opener(NoRedirect())
    headers = {'Authorization': 'Bearer '+os.environ['GH_TOKEN'], 'Accept':'application/vnd.github+json'}
    for _ in range(4):
        try:
            with opener.open(Request(url, headers=headers), timeout=30) as res:
                raw = res.read(LIMIT+1)
            if len(raw)>LIMIT:
                raise ValueError('prior metadata too large')
            return raw
        except HTTPError as ex:
            if ex.code not in (301,302,303,307,308):
                raise
            url = ex.headers['Location']
            parts = urlsplit(url)
            if parts.scheme!='https' or parts.username or not (parts.hostname or '').endswith(
                    ('.githubusercontent.com','.blob.core.windows.net','.github.com')):
                raise ValueError('unexpected GitHub artifact destination') from None
            # Never forward the GitHub token or echo the signed location.
            headers = {}
    raise ValueError('too many artifact redirects')


def get(route):
    for delay in (3,10,30,None):
        try:
            return download(route)
        except (URLError, OSError) as error:
            if delay is None or getattr(error,'code',500) in (401,403):
                raise RuntimeError('GitHub read failed on '+route) from None
            time.sleep(delay)


def predecessor(mode, clock=time.monotonic, sleep=time.sleep):
    if mode not in ('wait','check'):
        raise ValueError('invalid mode')
    end = clock()+(325 if mode=='wait' else 5)*60
    while True:
        run = json.loads(get(f'runs/{RUN}'))
        job = json.loads(get(f'jobs/{JOB}'))
        if (run.get('id')!=RUN or run.get('head_sha')!=SHA or run.get('run_attempt')!=1
                or run.get('head_branch')!='research/kamara-moe-pool-test'
                or run.get('path')!='.github/workflows/kamara-k11.yml'
                or job.get('id')!=JOB or job.get('run_id')!=RUN or job.get('name')!='compare'
                or job.get('head_sha')!=SHA or job.get('run_attempt',1)!=1):
            raise ValueError('unexpected Kamara predecessor or rerun')
        print('K11P_PREDECESSOR', RUN, run['status'], JOB, job['status'], flush=True)
        # GitHub only retains one pending job per group. Do not join the
        # group while 1.1 itself is pending behind the earlier CPU cycle.
        if mode=='wait' and job['status']=='in_progress':
            return
        if run['status']==job['status']=='completed' and run.get('conclusion') and job.get('conclusion'):
            return run, job
        if clock()>=end:
            raise TimeoutError('Kamara 1.1 predecessor not ready')
        sleep(min(60 if mode=='wait' else 10,end-clock()))


def evidence():
    name = 'kamara-11-measurements-'+str(RUN)
    index = json.loads(get(f'runs/{RUN}/artifacts?per_page=100'))
    matches = [x for x in index['artifacts'] if x['name']==name and not x['expired']]
    if not matches:
        return {}
    if len(matches)!=1:
        raise ValueError('ambiguous predecessor artifacts')
    artifact, = matches
    raw = get('artifacts/%d/zip'%artifact['id'])
    if artifact.get('digest') and artifact['digest']!='sha256:'+hashlib.sha256(raw).hexdigest():
        raise ValueError('invalid predecessor artifact checksum')
    files = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for info in z.infolist():
            if info.filename not in ('cpu-closure.json','cpu-report.json','cpu-checkpoint.json'):
                continue
            if info.filename in files or info.file_size>LIMIT:
                raise ValueError('invalid prior report')
            files[info.filename] = json.loads(z.read(info))
    return files


def log_proof(job):
    connect = 'Check preceding session twice and request a single private Kaggle CPU'
    if any(s.get('name')==connect and s.get('conclusion')=='skipped' for s in job.get('steps',[])):
        return 'no_session'
    text = get(f'jobs/{JOB}/logs').decode('utf-8-sig',errors='replace')
    lines = [re.sub(r'^\d{4}-\d\d-\d\dT[\d:.]+Z ', '', s) for s in text.splitlines()]
    if ('K3CAL_NO_SESSION_REQUESTED' in lines and 'K3CAL_SESSION_REQUESTING' not in lines
            and 'K3CAL_KERNEL_CLOSED' not in lines and 'JUPYTER_KERNEL_DELETE_UNCONFIRMED' not in lines):
        return 'no_session'
    cleanup = [json.loads(s.split(' ',1)[1]) for s in lines if s.startswith('K3CAL_CLEANUP ')]
    if (lines.count('K3CAL_SESSION_REQUESTING')==lines.count('K3CAL_KERNEL_CLOSED')==len(cleanup)==1
            and 'JUPYTER_KERNEL_DELETE_UNCONFIRMED' not in lines and 'K3CAL_NO_SESSION_REQUESTED' not in lines
            and cleanup[0].get('requested') is True and type(cleanup[0].get('ids')) is int
            and cleanup[0]['ids']==cleanup[0].get('accepted')>0):
        return 'log'
    raise ValueError('prior kernel closure and cancellation unconfirmed')


def prior(run,job,files):
    status = files.get('cpu-closure.json',{})
    if all(status.get(k) is True for k in ('closed','kernel_closed','cancel_accepted')):
        proof = 'artifact'
    else:
        proof = log_proof(job)
        if status and (proof!='no_session' or any(status.get(k) for k in ('closed','kernel_closed','cancel_accepted'))):
            raise ValueError('inconsistent closure evidence')
    no_session = proof=='no_session'
    report = files.get('cpu-report.json',{})
    cp = files.get('cpu-checkpoint.json',{})
    if no_session and (report or cp):
        raise ValueError('unexpected measurements without a Kaggle session')
    def sha(h):
        return isinstance(h,str) and re.fullmatch('[0-9a-f]{64}',h)
    training = report.get('training') or cp.get('training') or {}
    fit = training.get('fit')
    info = {}
    if (type(fit) is int and fit in range(32,65,4)
            and sha(training.get('sha256')) and sha(training.get('data_sha256'))):
        info = {k:training[k] for k in ('sha256','fit','data_sha256')}
    suite = report.get('suite_sha256') or cp.get('suite')
    answers = {'baseline':{},'adaptive':{}}
    if suite==SUITE:
        for arm in report.get('arms',[]):
            rows = answers[arm['variant']]
            for row in arm['rows']:
                q, h = row.get('id'), row.get('answer_sha256')
                if q in IDS and sha(h) and not row.get('error') and q not in rows:
                    rows[q] = h
    verified = bool(status.get('verified') is True and report.get('verified') is True and info
                    and not no_session and all(len(a)==len(IDS) for a in answers.values()))
    return dict(run=RUN,job=JOB,sha=SHA,conclusion=run['conclusion'],proof=proof,
                closed=not no_session,no_session=no_session,verified=verified,training=info,
                answers=answers,suite_sha256=suite if sha(suite) else None)


if __name__=='__main__':
    mode, = sys.argv[1:]
    if os.environ.get('GITHUB_REPOSITORY')!=REPO or os.environ.get('GITHUB_RUN_ATTEMPT')!='1':
        raise SystemExit('K11P_WRONG_REPOSITORY_OR_ATTEMPT')
    previous = predecessor(mode)
    if mode=='check':
        result = prior(*previous,evidence())
        Path('cpu-prior.json').write_text(json.dumps(result,indent=2)+'\n')
        print('K11P_RELEASE',result['proof'],'verified',result['verified'],'fit',result['training'].get('fit'))
