"""Verify the closed 1.7 run before requesting any CPU. Keep the full quality reference."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import time
import zipfile

from k11p_after import get, LIMIT, REPO
from k14_prior import BRANCH
import k17_prior as anchor
from k17_prior import check_arm,CONTROLS,ROUTES,SUFFIX,TOKEN_SHA
import k17_guard
import k17_prepare

RUN,JOB=53120213479,164495111871
SHA='c483f11ec114d236ca27441361a97a526d90c87d'
KEYS=('cold','warm','suffix','ru','code')


def routes(out):
    rows=[out[k] for k in KEYS[:3]]+out['controls16']
    return {k:v['routes17'] for k,v in zip(KEYS,rows,strict=True)}


def prepared(prior):
    anchor.prepared(prior)
    m=prior['calibri17']
    if not (m['run']==RUN and m['job']==JOB and m['sha']==SHA and m['closed'] is True
            and type(m['artifact'])==int and m['artifact']>0 and re.fullmatch('[0-9a-f]{64}',m['digest'])
            and m['route']=='diagnostic_only' and m['goal_met'] is False
            and 0<m['peak_bytes']<=16_000_000_000 and set(m['routes'])==set(m['speeds'])==set(KEYS)
            and all(re.fullmatch('[0-9a-f]{64}',v) for v in m['routes'].values())
            and all(math.isfinite(v) and v>0 for v in m['speeds'].values())
            and 0<=m['suffix_reloads']<=m['suffix_misses'] and m['suffix_MB']>=0
            and m['victim_hits']>=0 and 0<m['codec_raw'] and 0<m['codec_packed']):
        raise ValueError('K18 requires verified 1.7 evidence')


def baseline(r,cp,c,d,prior,artifact,digest):
    anchor.prepared(prior)
    if not (r['experiment']==k17_prepare.NAME and not r['arms'] and not r['comparisons']
            and r['runtime_commit']=='9a811bab3c4242226acfcdff4b75e64d590a1e0f'
            and c['kernel_closed'] is True and c['cancel_accepted'] is True
            and d['run_id']==str(RUN) and d['sha']==SHA and d['request_replay']==''
            and d['peak_bytes']==r['session_peak_bytes'] and d['pair_exact'] is True
            and all(x['closed'] is True and x['diagnostic_verified'] is True
                    and x['route']=='diagnostic_only' for x in (c,d))
            and all(x[k] is False for x in (r,c,d) for k in ('goal_met','verified','quality_passed'))):
        raise ValueError('K17 integrity or closure unconfirmed')
    ns=dict(__PROBE_NONCE_VALUE__='verify',__BENCHMARK_SECONDS__=1)
    exec(k17_prepare.payload().split('import threading\n_stop37=')[0],ns)
    if k17_guard.verify_diagnostic(r,cp,prior,ns)!='diagnostic_only':
        raise ValueError('K17 unexpected route')
    out=r['cycle15']
    steps=out['suffix']['last8']
    speeds=check_arm(out,r['blocks15'])
    if speeds!={k:v['candidate'] for k,v in d['sample_speeds'].items()}:
        raise ValueError('K17 measurements mismatch')
    codecs=[row['calibri'] for row in r['codec16']['rows']]
    evidence=dict(run=RUN,job=JOB,sha=SHA,artifact=artifact,digest=digest,closed=True,
        route=out['route'],goal_met=d['goal_met'],peak_bytes=r['session_peak_bytes'],
        routes=routes(out),speeds=speeds,suffix_MB=steps['expert_read_MB_per_step'],
        suffix_misses=steps['sums']['misses'],suffix_reloads=steps['sums']['reloads'],
        victim_hits=out['final']['victim17']['hits'],suffix_forecast=out['suffix']['predict17'],
        codec_raw=sum(v['raw_bytes'] for v in codecs),codec_packed=sum(v['packed_bytes'] for v in codecs))
    result=dict(prior,calibri17=evidence)
    prepared(result)
    return result


def release(run,job,art,archive):
    digest=hashlib.sha256(archive).hexdigest()
    if not (run['id']==RUN and run['path']=='.github/workflows/kamara-k17-cpu.yml'
            and run['head_branch']==BRANCH and job['run_id']==RUN and job['id']==JOB
            and job['name']=='compare' and all(x['head_sha']==SHA and x['run_attempt']==1
                and x['status']=='completed' and x['conclusion']=='success' for x in (run,job))
            and art['name']==f'kamara-17-measurements-{RUN}' and art['workflow_run']['id']==RUN
            and art['workflow_run']['head_sha']==SHA and art['expired'] is False
            and art['digest']=='sha256:'+digest):
        raise ValueError('unexpected K17 predecessor, attempt or archive')
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        def load(key):
            name='cpu-'+key+'.json'
            if z.namelist().count(name)!=1 or z.getinfo(name).file_size>LIMIT:
                raise ValueError('invalid K17 report')
            return json.loads(z.read(name))
        return baseline(*map(load,('report','checkpoint','closure','decision','prior')),art['id'],digest)


if __name__=='__main__':
    if (os.environ.get('GITHUB_REPOSITORY')!=REPO or os.environ.get('GITHUB_RUN_ATTEMPT')!='1'
            or os.environ.get('GITHUB_REF')!='refs/heads/'+BRANCH or not __debug__):
        raise SystemExit('K18_WRONG_CONTEXT')
    for i in range(19):
        run=json.loads(get(f'runs/{RUN}'))
        if run['status']=='completed':
            break
        time.sleep(5)
    job=json.loads(get(f'jobs/{JOB}'))
    items=json.loads(get(f'runs/{RUN}/artifacts?per_page=100'))['artifacts']
    art,=[x for x in items if x['name']==f'kamara-17-measurements-{RUN}']
    prior=release(run,job,art,get(f"artifacts/{art['id']}/zip"))
    Path('cpu-prior.json').write_text(json.dumps(prior,indent=2,allow_nan=False))
    print('K18_PREDECESSOR',json.dumps(prior['calibri17']))
