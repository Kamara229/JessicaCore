"""Use the failed 1.4 measurement solely as a closed diagnostic, retain 1.3 as the anchor."""
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

from k11p_after import get, LIMIT, REPO
import k14_prior as anchor
from k14_prior import BRANCH

RUN, JOB, ARTIFACT = 52975064348, 164021419094, 18339730661
SHA = 'bf2dd6e276cc08210b34c222f089baac1e7088f3'
DIGEST = '0a4cf1571248fd3fab0464cc594c3185beb5cf5b20f5383304306feaf5f20fbe'


def identity():
    return dict(run=RUN, job=JOB, sha=SHA, artifact=ARTIFACT, digest=DIGEST,
                closed=True, verified=False, goal_met=False)


def prepared(prior):
    anchor.prepared(prior)
    if prior.get('previous_diagnostic') != identity() or len(prior.get('extra_reference',{})) != 6:
        raise ValueError('K141_EXPECTED_ANCHOR_AND_RELEASE')


def release(run, job, artifact, archive):
    if not (run.get('id') == RUN and run.get('path') == '.github/workflows/kamara-k14-cpu.yml'
            and run.get('head_branch') == BRANCH and job.get('run_id') == RUN
            and job.get('id') == JOB and job.get('name') == 'compare'
            and all(x.get('status') == 'completed' and x.get('conclusion') == 'failure'
                    and x.get('run_attempt') == 1 and x.get('head_sha') == SHA for x in (run, job))):
        raise ValueError('unexpected 1.4 predecessor or attempt')
    if not (artifact.get('name') == f'kamara-14-measurements-{RUN}' and artifact.get('id') == ARTIFACT
            and artifact.get('expired') is False and artifact.get('workflow_run', {}).get('id', RUN) == RUN
            and artifact.get('digest') == 'sha256:' + DIGEST and hashlib.sha256(archive).hexdigest() == DIGEST):
        raise ValueError('invalid 1.4 archive')
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        def load(name):
            if z.namelist().count(name) != 1 or z.getinfo(name).file_size > LIMIT:
                raise ValueError('missing or ambiguous measurement')
            return json.loads(z.read(name))
        r,c,d,prior = (load('cpu-' + k + '.json') for k in ('report','closure','decision','prior'))
    if not (r.get('experiment') == 'Kamara 1.4 Local Pool' and r.get('cpu_only')
            and all(r.get(k) is True for k in ('modules_unchanged','source_unchanged','local_removed'))
            and all(c.get(k) is True for k in ('closed','cancel_accepted','kernel_closed'))
            and d.get('run_id') == str(RUN) and d.get('sha') == SHA and d.get('closed') is True
            and all(x.get(k) is False for k in ('verified','goal_met','quality_passed') for x in (c,d))
            and d.get('request_replay') == ''):
        raise ValueError('1.4 closure or immutable files unconfirmed')
    prior['previous_diagnostic'] = identity()
    prepared(prior)
    return prior


if __name__ == '__main__':
    if (os.environ.get('GITHUB_REPOSITORY') != REPO or os.environ.get('GITHUB_RUN_ATTEMPT') != '1'
            or os.environ.get('GITHUB_REF') != 'refs/heads/' + BRANCH):
        raise SystemExit('K141_WRONG_CONTEXT')
    prior = release(json.loads(get(f'runs/{RUN}')), json.loads(get(f'jobs/{JOB}')),
                    json.loads(get(f'artifacts/{ARTIFACT}')), get(f'artifacts/{ARTIFACT}/zip'))
    Path('cpu-prior.json').write_text(json.dumps(prior, indent=2, allow_nan=False))
    print('K141_PREDECESSOR',RUN,'closed, partial only. Frozen OFF reference',prior['run'])
