"""Read-only release proof for the pinned Kamara 1.3 CPU run."""
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

from k11p_after import get, REPO, LIMIT
from k13_prior import baseline
from k3lean_compare import SUITE

RUN, JOB, ARTIFACT = 52747575301, 163257157342, 18245172872
SHA = '98f59420ea9915879318a953fe1c469ad7033eea'
DIGEST = '4cd51640fd1b3cf058b933e129764f57434c5f19141fa2e34819d6c1b728b53f'
IDENTITY = dict(run=RUN, job=JOB, sha=SHA, artifact=ARTIFACT, digest=DIGEST, suite_sha256=SUITE)
BRANCH = 'research/kamara-moe-pool-test'


def release(run, job, artifact, archive):
    if not (run.get('id') == RUN and run.get('path') == '.github/workflows/kamara-k13-cpu.yml'
            and run.get('head_branch') == BRANCH and job.get('run_id') == RUN
            and job.get('id') == JOB and job.get('name') == 'compare'
            and all(x.get('status') == 'completed' and x.get('conclusion') == 'success'
                    and x.get('run_attempt') == 1 and x.get('head_sha') == SHA for x in (run, job))):
        raise ValueError('predecessor job identity, outcome or attempt')
    if not (artifact.get('name') == f'kamara-13-measurements-{RUN}' and artifact.get('id') == ARTIFACT
            and artifact.get('expired') is False and artifact.get('workflow_run', {}).get('id', RUN) == RUN
            and artifact.get('digest') == 'sha256:' + DIGEST and hashlib.sha256(archive).hexdigest() == DIGEST):
        raise ValueError('invalid 1.3 archive')
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        def load(name):
            if z.namelist().count(name) != 1 or z.getinfo(name).file_size > LIMIT:
                raise ValueError('missing or ambiguous measurement')
            return json.loads(z.read(name))
        r, p, c = (load('cpu-' + k + '.json') for k in ('report', 'profile', 'closure'))
    if not (r.get('experiment') == 'Kamara 1.3 Local Pool' and p.get('diagnostics_complete')
            and r['comparisons']['pool']['exact'] and c.get('quality_passed')):
        raise ValueError('incomplete 1.3 reference')
    prior = baseline(r, p, c)
    prior.update(IDENTITY)
    prior['extra_reference'] = {x['id']:x['answer_sha256'] for x in r['extra_controls']['candidate']}
    if len(prior['extra_reference']) != 6:
        raise ValueError('incomplete control set')
    return prior


def prepared(prior):
    if not (prior.get('verified') is True and prior.get('closed') is True
            and all(prior.get(k) == v for k, v in IDENTITY.items())):
        raise ValueError('K14_RELEASE_REQUIRED')


if __name__ == '__main__':
    if (os.environ.get('GITHUB_REPOSITORY') != REPO or os.environ.get('GITHUB_RUN_ATTEMPT') != '1'
            or os.environ.get('GITHUB_REF') != 'refs/heads/' + BRANCH):
        raise SystemExit('K14_WRONG_CONTEXT')
    prior = release(json.loads(get(f'runs/{RUN}')), json.loads(get(f'jobs/{JOB}')),
                    json.loads(get(f'artifacts/{ARTIFACT}')), get(f'artifacts/{ARTIFACT}/zip'))
    prepared(prior)
    Path('cpu-prior.json').write_text(json.dumps(prior, indent=2, allow_nan=False))
    print('K14_PREDECESSOR', RUN, JOB, 'immutable archive, closed session, exact OFF reference')
