"""Read the one pinned predecessor from Actions. Never request a second Kaggle session."""
import hashlib
import io
import json
import os
from pathlib import Path
import time
import zipfile

from k11p_after import get, REPO, LIMIT
from k3lean_compare import IDS, FIELDS, REFERENCE, SUITE
from k12_gate import K12_MODULES

RUN,JOB = 52738207294,163225267180
SHA = 'a71730bac42396b016d879168ff2881ec6eab91d'
IDENTITY = dict(run=RUN,job=JOB,sha=SHA,suite_sha256=SUITE)


def release(run,job,artifact,archive):
    if not (run.get('id')==RUN and run.get('path')=='.github/workflows/kamara-k12-pool.yml'
            and run.get('head_branch')=='research/kamara-moe-pool-test' and job.get('run_id')==RUN
            and job.get('id')==JOB and job.get('name')=='compare'
            and all(x.get('status')=='completed' and x.get('conclusion')=='success'
                    and x.get('run_attempt')==1 and x.get('head_sha')==SHA for x in (run,job))):
        raise ValueError('wrong predecessor, failed job, pending run or rerun')
    digest=hashlib.sha256(archive).hexdigest()
    if (artifact.get('name')!=f'kamara-12-measurements-{RUN}' or artifact.get('expired') is not False or
            artifact.get('digest')!='sha256:'+digest or artifact.get('workflow_run',{}).get('id',RUN)!=RUN):
        raise ValueError('unexpected predecessor archive')
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        def load(name):
            if z.namelist().count(name)!=1 or z.getinfo(name).file_size>LIMIT:
                raise ValueError('missing or ambiguous measurement')
            return json.loads(z.read(name))
        prior=baseline(load('cpu-report.json'),load('cpu-profile.json'),load('cpu-closure.json'))
    return dict(prior,artifact=artifact['id'],digest=digest)


def baseline(r,p,c):
    a,=r['arms']
    if not (all(c.get(k) is True for k in ('kernel_closed','cancel_accepted','closed','verified'))
            and p.get('profile_verified') and p.get('closure')==c and r.get('verified')
            and r['suite_sha256']==SUITE and r['modules_unchanged'] and r['source_unchanged']
            and [(x['bytes'],x['sha256']) for x in r['manifest']]==K12_MODULES[:3]
            and r['ple_sha256']==K12_MODULES[-1][1] and [x['id'] for x in a['rows']]==IDS
            and a['variant']=='baseline' and r['comparisons']['pool']['recurrence_off']
            and all(tuple(x.get(k) for k in FIELDS)==REFERENCE[x['id']] for x in a['rows'])):
        raise ValueError('unverified closure, changed modules or unexpected OFF workload')
    prof=p['arms']['baseline']
    return dict(**IDENTITY,verified=True,closed=True,answers={'baseline':{q:REFERENCE[q][0] for q in IDS}},
                trial=r['comparisons']['pool']['trial'],budget=prof['budget'],worst_mean_ms=prof['worst_mean_ms'],
                hardware=p['hardware'],session_peak_bytes=r['session_peak_bytes'],
                stages=p['stages'],shadow=p['shadow'])


def read_prior():
    # The shared compare lock can be released a few seconds before run-level finalization.
    for i in range(24):
        run=json.loads(get(f'runs/{RUN}'))
        if run['status']=='completed':
            break
        time.sleep(5)
    job=json.loads(get(f'jobs/{JOB}'))
    index=json.loads(get(f'runs/{RUN}/artifacts?per_page=100'))
    art,=[a for a in index['artifacts'] if a['name']==f'kamara-12-measurements-{RUN}']
    return release(run,job,art,get('artifacts/%d/zip'%art['id']))


if __name__=='__main__':
    if os.environ.get('GITHUB_REPOSITORY')!=REPO or os.environ.get('GITHUB_RUN_ATTEMPT')!='1':
        raise SystemExit('K13_WRONG_REPO_OR_ATTEMPT')
    prior=read_prior()
    Path('cpu-prior.json').write_text(json.dumps(prior,indent=2,allow_nan=False)+'\n')
    print('K13_PREDECESSOR',RUN,JOB,'closed and verified, OFF reference matched')
