"""Pin the completed unscored experiment, including its previously unseen suffix."""
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

from k11p_after import get, LIMIT, REPO
from k14_prior import BRANCH
import k15_prior as anchor

RUN, JOB, ARTIFACT = 53046282278, 164258874997, 18367240023
SHA='dc9bb29a90bc525ead6a337071d6413726753583'
DIGEST='cb2134abe2ca6959dc902651416a9e10d29a56651e5acc9c568f0b97e10b3f0c'
SUFFIX=('fdfae2dd9f8bfe431012e148b76c0fb3bae77026df94c76ad1a97f06577141bd',
        '4216c2d600e45b7493d6feb2a01b1a4ababdc819eaf4220928333d19840329e8')
ROUTES='eb4ed7cb7aeb86f91ea6617a3f7d20cec09c1712ac4f13faabe1b64c69750272'


def identity():
    return dict(run=RUN,job=JOB,artifact=ARTIFACT,sha=SHA,digest=DIGEST,
        route='diagnostic_only',closed=True,goal_met=False,verified=False,
        cold=0.0341108947684732,warm=1.9877189989191075,suffix=0.057160485873569984,
        token_sha256=SUFFIX[0],output_sha256=SUFFIX[1],routes_sha256=ROUTES,peak_bytes=14004109312)


def prepared(prior):
    anchor.prepared(prior)
    if prior.get('resident15')!=identity():
        raise ValueError('K16 prior missing')


def release(run,job,art,archive):
    if not (run['id']==RUN and run['path']=='.github/workflows/kamara-k15-cpu.yml'
            and run['head_branch']==BRANCH and job['run_id']==RUN and job['id']==JOB
            and job['name']=='compare' and all(x['head_sha']==SHA and x['run_attempt']==1
                and x['status']=='completed' and x['conclusion']=='success' for x in (run,job))
            and art['id']==ARTIFACT and art['name']==f'kamara-15-measurements-{RUN}'
            and art.get('workflow_run',{}).get('id',RUN)==RUN and art['expired'] is False
            and art['digest']=='sha256:'+DIGEST and hashlib.sha256(archive).hexdigest()==DIGEST):
        raise ValueError('unexpected Kamara 1.5 evidence')
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        def load(key):
            name='cpu-'+key+'.json'
            if z.namelist().count(name)!=1 or z.getinfo(name).file_size>LIMIT:
                raise ValueError('invalid report')
            return json.loads(z.read(name))
        r,c,d,prior=map(load,('report','closure','decision','prior'))
    out=r['cycle15']
    if not (r['experiment']=='Kamara 1.5 Resident Pool' and out['complete']
            and r['session_peak_bytes']==identity()['peak_bytes'] and not r['errors']
            and all(r[k] is True for k in ('cpu_only','source_unchanged','modules_unchanged','local_removed'))
            and all(c[k] is True for k in ('kernel_closed','cancel_accepted','closed','diagnostic_verified'))
            and d['run_id']==str(RUN) and d['sha']==SHA and d['request_replay']==''
            and all(x['route']=='diagnostic_only' and x['goal_met'] is False and x['verified'] is False
                    and x['quality_passed'] is False for x in (c,d))
            and all(out[k]['last8']['interval_tps']==identity()[k] for k in ('cold','warm','suffix'))
            and all((out[k]['token_sha256'],out[k]['output_sha256'])==expected
                for k,expected in [('cold',(anchor.TOKEN_SHA,anchor.OUTPUT_SHA)),('suffix',SUFFIX)])
            and [w['routes_sha256'] for w in r['blocks15']['rows'] if w['width']==1 and w['exact']]==[ROUTES]):
        raise ValueError('previous closure or anchor mismatch')
    prior['resident15']=identity()
    prepared(prior)
    return prior


if __name__=='__main__':
    if (os.environ.get('GITHUB_REPOSITORY')!=REPO or os.environ.get('GITHUB_RUN_ATTEMPT')!='1'
            or os.environ.get('GITHUB_REF')!='refs/heads/'+BRANCH):
        raise SystemExit('K16_WRONG_CONTEXT')
    prior=release(json.loads(get(f'runs/{RUN}')),json.loads(get(f'jobs/{JOB}')),
                  json.loads(get(f'artifacts/{ARTIFACT}')),get(f'artifacts/{ARTIFACT}/zip'))
    Path('cpu-prior.json').write_text(json.dumps(prior,indent=2,allow_nan=False))
    print('K16_PREDECESSOR',RUN,'closed. Prior 9 and 17 token anchors, 8 routes and frozen controls.')
