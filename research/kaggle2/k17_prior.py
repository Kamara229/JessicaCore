"""Read the closed K16 diagnostics and retain the last complete reference suite."""
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

from k11p_after import get, LIMIT, REPO
from k12_gate import K12_MODULES
from k14_prior import BRANCH, SUITE
from k15_prior import TOKEN_SHA, OUTPUT_SHA
import k16_prior as anchor
from k16_prior import SUFFIX, ROUTES

RUN, JOB, ARTIFACT = 53063506985, 164315323318, 18373173178
SHA = '0d200d2621d1f8f3cb0c2510b5826425d3f2698b'
DIGEST = '4574c09e5dd8034c928547d640414a7e815a0ecf5ab2d0cf13184e5b99a39550'
CONTROLS = {
    'ru': ('5d832869353962a4fe0a9f56335e87cb705922d44dcde772f6d9eb013e2a963d',
           'ac4f4a5a397679972b686446d0fff3a82cecb9e1a7825e0a20e6c260dfd48726'),
    'code': ('d08d1294ac9b04c0e6ad17c6b4a5ec2a66e6266c8b322c952611f08774aae5cd',
             '1fe8cb28ba26f1b06da7bd296eab3bd70afa8b3105e487395dd4a55fd6d16af7'),
}
PROMPTS = {'ru': 'Столица России', 'code': 'def add(a, b):'}


def identity():
    return dict(run=RUN, job=JOB, artifact=ARTIFACT, sha=SHA, digest=DIGEST,
                route='diagnostic_only', closed=True, verified=False, goal_met=False,
                cold=0.040666271916721806, warm=2.203935324766353, suffix=0.06942454688116696,
                ru=0.06181243279422537, code=0.03269834105843806, peak_bytes=14012727296,
                token_sha256=SUFFIX[0], output_sha256=SUFFIX[1], routes_sha256=ROUTES,
                controls={k:list(v) for k,v in CONTROLS.items()}, suffix_MB=136.182272,
                suffix_io_ms=13210.842972125, suffix_misses=2400, suffix_reloads=0)


def prepared(prior):
    anchor.prepared(prior)
    if prior.get('packed16') != identity():
        raise ValueError('K17 requires closed K16 diagnostics')


def check_arm(arm, blocks):
    if not (arm['complete'] is True and arm['scored'] is False and blocks['complete'] is True
            and blocks['seed_sha256']==TOKEN_SHA
            and [v['routes_sha256'] for v in blocks['rows'] if v['width']==1 and v['exact']]==[ROUTES]
            and [row['id'] for row in arm['controls16']]==list(CONTROLS)):
        raise ValueError('K16 control or routing mismatch')
    rows={key:arm[key] for key in ('cold','warm','suffix')}
    for x in arm['controls16']:
        key=x['id']
        if x['scored'] is not False or x['prompt_sha256']!=hashlib.sha256(PROMPTS[key].encode()).hexdigest():
            raise ValueError('K16 supplementary control mismatch')
        rows[key]=x
    for key,x in rows.items():
        expected=CONTROLS.get(key,SUFFIX if key=='suffix' else (TOKEN_SHA,OUTPUT_SHA))
        if (x['tokens']!=(6 if key in CONTROLS else 17 if key=='suffix' else 9)
                or (x['token_sha256'],x['output_sha256'])!=expected):
            raise ValueError('K16 output mismatch')
    return {key:x['decode' if key in CONTROLS else 'last8']['interval_tps'] for key,x in rows.items()}


def baseline(r,c,d,prior):
    m=identity()
    s=r['session_cgroup']
    if not (r['experiment']=='Kamara 1.6 Packed CPU' and r['suite_sha256']==SUITE
            and r['runtime_commit']=='9a811bab3c4242226acfcdff4b75e64d590a1e0f'
            and r['errors']==[] and not r['arms'] and not r['comparisons']
            and all(r[k] is True for k in ('cpu_only','shards_ok','source_unchanged','modules_unchanged',
                                            'local_removed','session_under_16gb'))
            and all(r[k] is False for k in ('promotion','ple_rebuilt','source_ple_loaded','adapter'))
            and r['local_copy']['verified'] and r['ple_sha256']==K12_MODULES[-1][1]
            and r['module_bytes']==r['local_copy']['bytes']==sum(n for n,_ in K12_MODULES)
            and [(v['bytes'],v['source_sha256']) for v in r['local_copy']['files']]==K12_MODULES
            and [(v['bytes'],v['sha256']) for v in r['disk_checks']]==K12_MODULES*2
            and s['includes_setup'] and s['samples']>0 and s['missing']==0
            and max(s['peak_bytes'],s['kernel_peak_bytes'])==r['session_peak_bytes']==d['peak_bytes']==m['peak_bytes']
            and c['kernel_closed'] is True and c['cancel_accepted'] is True
            and d['run_id']==str(RUN) and d['sha']==SHA and d['request_replay']==''
            and all(x['closed'] is True and x['diagnostic_verified'] is True
                    and x['route']=='diagnostic_only' for x in (c,d))
            and all(x[k] is False for x in (r,c,d) for k in ('goal_met','verified','quality_passed'))):
        raise ValueError('K16 integrity or closure unconfirmed')
    out,ref,pair=r['cycle15'],r['reference16'],r['paired16']
    old=check_arm(ref,ref['blocks'])
    new=check_arm(out,r['blocks15'])
    step=out['suffix']['last8']
    if not (out['route']=='diagnostic_only' and pair['exact'] is True and pair['scored'] is False
            and d['pair_exact'] is True and pair['parity']==dict.fromkeys(new,True)
            and all(d['sample_speeds'][k]['candidate']==new[k]==m[k]
                    and d['sample_speeds'][k]['reference']==old[k] for k in new)
            and step['intervals']==8 and step['mean_ms_by_component']['io_path']==m['suffix_io_ms']
            and step['expert_read_MB_per_step']==m['suffix_MB']
            and all(step['sums'][k]==m['suffix_'+k] for k in ('misses','reloads'))
            and r['codec16']['complete'] is True and r['codec16']['deployed'] is False
            and r['compute16']['mask']==out['final']['tile16']['used_mask']==4
            and out['final']['layout16']['checks']==144):
        raise ValueError('K16 evidence mismatch')
    result=dict(prior,packed16=m)
    prepared(result)
    return result


def release(run,job,art,archive):
    if not (run['id']==RUN and run['path']=='.github/workflows/kamara-k16-cpu.yml'
            and run['head_branch']==BRANCH and job['run_id']==RUN and job['id']==JOB
            and job['name']=='compare' and all(x['head_sha']==SHA and x['run_attempt']==1
                and x['status']=='completed' and x['conclusion']=='success' for x in (run,job))
            and art['id']==ARTIFACT and art['name']==f'kamara-16-measurements-{RUN}'
            and art['workflow_run']['id']==RUN and art['workflow_run']['head_sha']==SHA
            and art['expired'] is False and art['digest']=='sha256:'+DIGEST
            and hashlib.sha256(archive).hexdigest()==DIGEST):
        raise ValueError('unexpected K16 predecessor, attempt or archive')
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        def load(key):
            name='cpu-'+key+'.json'
            if z.namelist().count(name)!=1 or z.getinfo(name).file_size>LIMIT:
                raise ValueError('invalid K16 report')
            return json.loads(z.read(name))
        return baseline(*map(load,('report','closure','decision','prior')))


if __name__=='__main__':
    if (os.environ.get('GITHUB_REPOSITORY')!=REPO or os.environ.get('GITHUB_RUN_ATTEMPT')!='1'
            or os.environ.get('GITHUB_REF')!='refs/heads/'+BRANCH):
        raise SystemExit('K17_WRONG_CONTEXT')
    prior=release(json.loads(get(f'runs/{RUN}')),json.loads(get(f'jobs/{JOB}')),
                  json.loads(get(f'artifacts/{ARTIFACT}')),get(f'artifacts/{ARTIFACT}/zip'))
    Path('cpu-prior.json').write_text(json.dumps(prior,indent=2,allow_nan=False))
    print('K17_PREDECESSOR',RUN,'closed. Five exact diagnostic anchors. Full suite retained from',prior['run'])
