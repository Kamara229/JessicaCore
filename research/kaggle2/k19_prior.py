"""Pin the last completed CPU session, including the original quality suite."""
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

from k11p_after import get, LIMIT, REPO
from k14_prior import BRANCH
import k18_prior
import k18_prepare
import k18_guard

RUN, JOB, ARTIFACT = 53259981828, 164937696669, 18452084143
SHA = 'd481326f6aaf892d3dd6e52ad35a2fad0676183a'
DIGEST = '297169beb7e0db83922980682a0b995ae5186e5ed5d69d20a21eb9701ca9f2c2'


def identity():
    return dict(run=RUN, job=JOB, artifact=ARTIFACT, digest=DIGEST, sha=SHA,
                closed=True, route='diagnostic_only', goal_met=False, peak_bytes=13232103424,
                moe_volume='input', speeds=dict(cold=0.03708318564004395,
                    warm=1.8900605172428824, suffix=0.0647191048588041),
                suffix_io_ms=14829.382447125, suffix_MB=133.522432)


def prepared(prior):
    k18_prior.prepared(prior)
    if prior.get('local18') != identity():
        raise ValueError('K19 requires the verified K18 C02 measurements')


def release(run, job, art, archive):
    if not (run['id']==RUN and run['path']=='.github/workflows/kamara-k18-cpu.yml'
            and run['head_branch']==BRANCH and job['run_id']==RUN and job['id']==JOB
            and job['name']=='compare' and all(x['head_sha']==SHA and x['run_attempt']==1
                and x['status']=='completed' and x['conclusion']=='success' for x in (run,job))
            and art['id']==ARTIFACT and art['name']==f'kamara-18-measurements-{RUN}'
            and art['workflow_run']['id']==RUN and art['workflow_run']['head_sha']==SHA
            and art['expired'] is False and art['digest']=='sha256:'+DIGEST
            and hashlib.sha256(archive).hexdigest()==DIGEST):
        raise ValueError('unexpected K18 predecessor, attempt or archive')
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        def load(key):
            name='cpu-'+key+'.json'
            if z.namelist().count(name)!=1 or z.getinfo(name).file_size>LIMIT:
                raise ValueError('invalid K18 report')
            return json.loads(z.read(name))
        r,cp,c,d,prior=map(load,('report','checkpoint','closure','decision','prior'))
    ns=dict(__PROBE_NONCE_VALUE__='verify',__BENCHMARK_SECONDS__=1)
    exec(k18_prepare.payload().split('import threading\n_stop37=')[0],ns)
    route=k18_guard.verify_diagnostic(r,cp,prior,ns)
    suffix=r['paired16']['speeds']['suffix']
    fact=identity()
    if not (route==d['route']==c['route']==fact['route'] and d['sha']==SHA
            and d['run_id']==str(RUN) and d['pair_exact'] and not d['request_replay']
            and c['kernel_closed'] and c['cancel_accepted']
            and all(v['diagnostic_verified'] and v['closed'] and not v['goal_met']
                    and not v['quality_passed'] and not v['verified'] for v in (c,d))
            and r['session_peak_bytes']==d['peak_bytes']==fact['peak_bytes']
            and r['local_copy']['moe_volume']==fact['moe_volume']
            and all(r['cycle15'][key]['last8']['interval_tps']==v for key,v in fact['speeds'].items())
            and suffix['parts_ms']['io_path']==fact['suffix_io_ms'] and suffix['expert_MB']==fact['suffix_MB']):
        raise ValueError('K18 closure or measurement mismatch')
    result=dict(prior,local18=fact)
    prepared(result)
    return result


if __name__=='__main__':
    if (os.environ.get('GITHUB_REPOSITORY')!=REPO or os.environ.get('GITHUB_RUN_ATTEMPT')!='1'
            or os.environ.get('GITHUB_REF')!='refs/heads/'+BRANCH or not __debug__):
        raise SystemExit('K19_WRONG_CONTEXT')
    meta=[json.loads(get(path)) for path in (f'runs/{RUN}',f'jobs/{JOB}',f'artifacts/{ARTIFACT}')]
    prior=release(*meta,get(f'artifacts/{ARTIFACT}/zip'))
    Path('cpu-prior.json').write_text(json.dumps(prior,indent=2,allow_nan=False))
    print('K19_PREDECESSOR',json.dumps(prior['local18']))
