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
from k12_gate import K12_MODULES
import k17_guard
import k17_prepare

RUN,JOB=53120213479,164495111871
SHA='c483f11ec114d236ca27441361a97a526d90c87d'
KEYS=('cold','warm','suffix','ru','code')
PARTIAL_ARTIFACT=18395723937
PARTIAL_DIGEST='609ae39a3259fed70a1968111f5d1fc3879ea56d6ed95f5a3eeb03628eeb5a2e'
PARTIAL_ERROR='shadow and native demand disagree'
PARTIAL_KEYS=KEYS[:3]
SHADOW_POLICY='disabled_unreconciled_observer'


def routes(out):
    rows=[out[k] for k in KEYS[:3]]+out['controls16']
    return {k:v['routes17'] for k,v in zip(KEYS,rows,strict=True)}


def prepared(prior):
    anchor.prepared(prior)
    m=prior['calibri17']
    if m.get('route')=='incomplete':
        if not (m.get('run')==RUN and m.get('job')==JOB and m.get('sha')==SHA
                and m.get('artifact')==PARTIAL_ARTIFACT and m.get('digest')==PARTIAL_DIGEST
                and m.get('closed') is True and m.get('goal_met') is False
                and m.get('error')==PARTIAL_ERROR and m.get('peak_bytes')==14003093504
                and m.get('anchor_scope')=='K16_complete_control_in_K17_session'
                and set(m['routes'])==set(m['reference_speeds'])==set(KEYS)
                and set(m['speeds'])==set(PARTIAL_KEYS)
                and all(re.fullmatch('[0-9a-f]{64}',v) for v in m['routes'].values())
                and all(math.isfinite(v) and v>0 for v in (*m['speeds'].values(),*m['reference_speeds'].values()))
                and m['suffix_misses']==2400 and m['suffix_reloads']==0
                and m['suffix_MB']==136.182272 and 0<m['codec_packed']<=m['codec_raw']):
            raise ValueError('K18 partial predecessor integrity')
        return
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


def partial_baseline(r,cp,c,d,prior):
    # A failed observer is NOT a successful 1.7 evaluation. The independent
    # completed 1.6 control in that session supplies all five exact anchors.
    anchor.prepared(prior)
    s=r['session_cgroup']
    if not (r['experiment']==k17_prepare.NAME and r['runtime_commit']=='9a811bab3c4242226acfcdff4b75e64d590a1e0f'
            and r['suite_sha256']==cp['suite']==prior['suite_sha256']
            and r['ple_sha256']==cp['ple_sha256']==K12_MODULES[-1][1]
            and cp['phase']=='modular' and cp['incomplete']=='pool'
            and r['errors']==[dict(phase='pool',type='ValueError',message=PARTIAL_ERROR)]
            and all(r[k] is True for k in ('cpu_only','shards_ok','source_unchanged','modules_unchanged',
                  'local_removed','session_under_16gb','checkpoint_saved'))
            and not r['arms'] and not r['comparisons'] and not r['promotion']
            and not r['adapter'] and not r['ple_rebuilt'] and not r['source_ple_loaded']
            and r['local_copy']['verified']
            and [(x['bytes'],x['sha256']) for x in r['disk_checks']]==K12_MODULES*2
            and s['includes_setup'] and not s['missing'] and s['samples']>0
            and max(s['peak_bytes'],s['kernel_peak_bytes'])==r['session_peak_bytes']==d['peak_bytes']==14003093504
            and c['kernel_closed'] is True and c['cancel_accepted'] is True
            and c['closed'] is True and d['closed'] is True
            and d['run_id']==str(RUN) and d['sha']==SHA and d['route']=='incomplete'
            and not d['pair_exact'] and not d['diagnostic_verified'] and not d['request_replay']
            and all(x[k] is False for x in (r,c,d) for k in ('goal_met','verified','quality_passed'))):
        raise ValueError('K17 incomplete predecessor identity, integrity or closure mismatch')
    ref,out=r['reference16'],r['cycle15']
    ref_speeds=check_arm(ref,ref['blocks'])
    if out['complete'] or out['route']!='incomplete' or out.get('controls16'):
        raise ValueError('unexpected K17 partial control coverage')
    anchor_routes=routes(ref)
    speeds={}
    for k in PARTIAL_KEYS:
        a,b=ref[k],out[k]
        if any(a[f]!=b[f] for f in ('tokens','token_sha256','output_sha256','routes17')):
            raise ValueError('K17 partial token or route mismatch: '+k)
        speeds[k]=b['last8']['interval_tps']
    step=out['suffix']['last8']
    codecs=[row['calibri'] for row in r['codec16']['rows']]
    evidence=dict(run=RUN,job=JOB,sha=SHA,artifact=PARTIAL_ARTIFACT,digest=PARTIAL_DIGEST,
        closed=True,route='incomplete',goal_met=False,error=PARTIAL_ERROR,peak_bytes=r['session_peak_bytes'],
        anchor_scope='K16_complete_control_in_K17_session',routes=anchor_routes,
        reference_speeds=ref_speeds,speeds=speeds,suffix_MB=step['expert_read_MB_per_step'],
        suffix_misses=step['sums']['misses'],suffix_reloads=step['sums']['reloads'],
        codec_raw=sum(v['raw_bytes'] for v in codecs),codec_packed=sum(v['packed_bytes'] for v in codecs))
    result=dict(prior,calibri17=evidence)
    prepared(result)
    return result


def release_partial(run,job,art,archive):
    if not (run['id']==RUN and run['path']=='.github/workflows/kamara-k17-cpu.yml'
            and run['head_branch']==BRANCH and job['run_id']==RUN and job['id']==JOB
            and job['name']=='compare' and all(x['head_sha']==SHA and x['run_attempt']==1
                and x['status']=='completed' and x['conclusion']=='failure' for x in (run,job))
            and art['id']==PARTIAL_ARTIFACT and art['name']==f'kamara-17-measurements-{RUN}'
            and art['workflow_run']['id']==RUN and art['workflow_run']['head_sha']==SHA
            and art['expired'] is False and art['digest']=='sha256:'+PARTIAL_DIGEST
            and hashlib.sha256(archive).hexdigest()==PARTIAL_DIGEST):
        raise ValueError('unexpected partial K17 predecessor, attempt or archive')
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        def load(key):
            name='cpu-'+key+'.json'
            if z.namelist().count(name)!=1 or z.getinfo(name).file_size>LIMIT:
                raise ValueError('invalid K17 partial report')
            return json.loads(z.read(name))
        return partial_baseline(*map(load,('report','checkpoint','closure','decision','prior')))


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
    archive=get(f"artifacts/{art['id']}/zip")
    prior=(release_partial if run['conclusion']=='failure' else release)(run,job,art,archive)
    Path('cpu-prior.json').write_text(json.dumps(prior,indent=2,allow_nan=False))
    print('K18_PREDECESSOR',json.dumps(prior['calibri17']))
