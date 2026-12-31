"""Require closed 1.4.1 and immutable input evidence. Retain the original 1.3 controls."""
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

from k11p_after import get, LIMIT, REPO
import k141_prior as anchor
from k14_prior import BRANCH

RUN, JOB, ARTIFACT = 53034769752, 164220828020, 18360959884
SHA = '1d7772450078dbf3b3413818f9b4f33eabbf5f6d'
DIGEST = 'c5b466141fb63095de516daadad3fe03413120922ec38334bed5da043e19678c'


TOKEN_SHA = '0451e4409ecc9379fc1a1cc6de4020042fa53df735f346adc40e69ed051d3425'
OUTPUT_SHA = '9caceee4665b495c3e20864e13f23d0f91eddd5e38a13c31732afdd5e672b2ef'


def identity():
    return dict(run=RUN, job=JOB, sha=SHA, artifact=ARTIFACT, digest=DIGEST,
                closed=True, verified=False, goal_met=False, token_sha256=TOKEN_SHA,
                output_sha256=OUTPUT_SHA, mean_ms=27482.692725875)


def prepared(prior):
    anchor.prepared(prior)
    if prior.get('last_screen') != identity() or len(prior.get('extra_reference',{})) != 6:
        raise ValueError('K15_EXPECTED_ANCHOR_AND_RELEASE')


def release(run, job, artifact, archive):
    if not (run.get('id') == RUN and run.get('path') == '.github/workflows/kamara-k141-cpu.yml'
            and run.get('head_branch') == BRANCH and job.get('run_id') == RUN
            and job.get('id') == JOB and job.get('name') == 'compare'
            and all(x.get('status') == 'completed' and x.get('conclusion') == 'failure'
                    and x.get('run_attempt') == 1 and x.get('head_sha') == SHA for x in (run, job))):
        raise ValueError('unexpected 1.4.1 predecessor or attempt')
    if not (artifact.get('name') == f'kamara-141-measurements-{RUN}' and artifact.get('id') == ARTIFACT
            and artifact.get('expired') is False and artifact.get('workflow_run', {}).get('id', RUN) == RUN
            and artifact.get('digest') == 'sha256:' + DIGEST and hashlib.sha256(archive).hexdigest() == DIGEST):
        raise ValueError('invalid 1.4.1 archive')
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        def load(name):
            if z.namelist().count(name) != 1 or z.getinfo(name).file_size > LIMIT:
                raise ValueError('missing or ambiguous measurement')
            return json.loads(z.read(name))
        r,c,d,prior = (load('cpu-' + k + '.json') for k in ('report','closure','decision','prior'))
    if not (r.get('experiment') == 'Kamara 1.4.1 Local Pool' and r.get('cpu_only')
            and all(r.get(k) is True for k in ('modules_unchanged','source_unchanged','local_removed'))
            and all(c.get(k) is True for k in ('closed','cancel_accepted','kernel_closed'))
            and d.get('run_id') == str(RUN) and d.get('sha') == SHA and d.get('closed') is True
            and all(x.get(k) is False for k in ('verified','goal_met','quality_passed') for x in (c,d))
            and d.get('request_replay') == ''):
        raise ValueError('1.4.1 closure or immutable files unconfirmed')
    short, = r['screen141']['rows']
    if not (short['tokens']==9 and short['token_sha256']==TOKEN_SHA and short['output_sha256']==OUTPUT_SHA
            and short['decode']['intervals']==8 and short['decode']['mean_ms']==identity()['mean_ms']
            and short['native']['mode']=='direct' and not short['native']['admit']
            and short['native']['verified'] and short['recurrence']['hist']==[9,0,0,0,0]):
        raise ValueError('1.4.1 greedy control missing')
    prior['last_screen'] = identity()
    prepared(prior)
    return prior


if __name__ == '__main__':
    if (os.environ.get('GITHUB_REPOSITORY') != REPO or os.environ.get('GITHUB_RUN_ATTEMPT') != '1'
            or os.environ.get('GITHUB_REF') != 'refs/heads/' + BRANCH):
        raise SystemExit('K15_WRONG_CONTEXT')
    prior = release(json.loads(get(f'runs/{RUN}')), json.loads(get(f'jobs/{JOB}')),
                    json.loads(get(f'artifacts/{ARTIFACT}')), get(f'artifacts/{ARTIFACT}/zip'))
    Path('cpu-prior.json').write_text(json.dumps(prior, indent=2, allow_nan=False))
    print('K15_PREDECESSOR',RUN,'closed, partial only. Frozen OFF reference',prior['run'])
