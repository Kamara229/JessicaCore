"""Require the exact verified OFF baseline and a released Kaggle session."""
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

from k11p_after import get, REPO, LIMIT
from k3lean_compare import IDS, FIELDS, REFERENCE, SUITE
from k12_gate import K12_MODULES

RUN, JOB, ARTIFACT = 52564005036, 162777807984, 18197602517
SHA = 'e74adf869bf170f3142c4cc0709e363d6d8d3b76'
DIGEST = 'e993e2ccf64e128ae7cc2a7e9680a97355b890c91c34e00ac8d49df09442e9fa'
IDENTITY = dict(run=RUN, job=JOB, sha=SHA, artifact=ARTIFACT, digest=DIGEST, suite_sha256=SUITE)


def release(run, job, archive):
    if not (run.get('id')==RUN and run.get('path')=='.github/workflows/kamara-k11-profile.yml'
            and run.get('head_branch')=='research/kamara-moe-pool-test' and job.get('run_id')==RUN
            and job.get('id')==JOB and job.get('name')=='compare'
            and all(x.get('status')=='completed' and x.get('conclusion')=='success'
                    and x.get('run_attempt')==1 and x.get('head_sha')==SHA for x in (run,job))):
        raise ValueError('wrong predecessor, pending run or rerun')
    if hashlib.sha256(archive).hexdigest()!=DIGEST:
        raise ValueError('unexpected profile artifact')
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        def load(name):
            if z.namelist().count(name)!=1 or z.getinfo(name).file_size>LIMIT:
                raise ValueError('missing or ambiguous profile document')
            return json.loads(z.read(name))
        return baseline(load('cpu-report.json'),load('cpu-profile.json'),load('cpu-closure.json'))


def baseline(r,p,c):
    a, = [arm for arm in r['arms'] if arm['variant']=='baseline']
    if not (all(c.get(k) is True for k in ('kernel_closed','cancel_accepted','closed','verified'))
            and p.get('profile_verified') and p.get('closure')==c and r.get('verified')
            and r['suite_sha256']==SUITE and r['modules_unchanged'] and r['source_unchanged']
            and [(x['bytes'],x['sha256']) for x in r['manifest']]==K12_MODULES[:3]
            and r['ple_sha256']==K12_MODULES[-1][1] and [x['id'] for x in a['rows']]==IDS
            and all(tuple(x.get(k) for k in FIELDS)==REFERENCE[x['id']] for x in a['rows'])):
        raise ValueError('unverified closure, changed modules or unexpected OFF workload')
    prof=p['arms']['baseline']
    return dict(**IDENTITY,verified=True,closed=True,answers={'baseline':{q:REFERENCE[q][0] for q in IDS}},
                trial=r['comparisons']['pool']['baseline'],budget=prof['budget'],worst_mean_ms=prof['worst_mean_ms'],
                hardware=p['hardware'],session_peak_bytes=r['session_peak_bytes'],
                stages={k:v for k,v in p['stages'].items() if not k.startswith('adaptive_')},
                order=p['order'])


if __name__=='__main__':
    if os.environ.get('GITHUB_REPOSITORY')!=REPO or os.environ.get('GITHUB_RUN_ATTEMPT')!='1':
        raise SystemExit('K12_WRONG_REPO_OR_ATTEMPT')
    prior=release(json.loads(get(f'runs/{RUN}')),json.loads(get(f'jobs/{JOB}')),get(f'artifacts/{ARTIFACT}/zip'))
    Path('cpu-prior.json').write_text(json.dumps(prior,indent=2,allow_nan=False)+'\n')
    print('K12_PREDECESSOR',RUN,JOB,'closed and verified, OFF reference matched')
