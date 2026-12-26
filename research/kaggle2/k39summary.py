"""Read only the current K3-009 artifacts, preserving incomplete comparisons."""
import json, math, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path

PHASES = ('diagnose','combine','expand')
FIELDS = ('arm','id','domain','legacy','complete','correct','passed','total',
          'seconds','tokens','rss_kib','failure','finish','limit','answer_sha256')
INTERRUPTED = {'timeout','worker_error','worker_limit_or_failure','incomplete',
               'server_error','transport','unfinished_generation','timeouterror'}

def valid(row):
    return (row.get('complete') is True and type(row.get('correct')) is bool
            and str(row.get('failure','')).lower() not in INTERRUPTED)

def number(x):
    return x if type(x) in (int,float) and math.isfinite(x) and x>=0 else 0

def totals(rows):
    rows=list(rows)
    done=[x for x in rows if valid(x)]
    seconds=sum(number(x.get('seconds')) for x in rows)
    tokens=sum(number(x.get('tokens')) for x in rows)
    return dict(recorded=len(rows),completed=len(done),correct=sum(x['correct'] for x in done),
        incomplete=[x['id'] for x in rows if not valid(x)],
        checks_passed=sum(number(x.get('passed')) for x in done),
        checks_total=sum(number(x.get('total')) for x in done),
        seconds=round(seconds,3),tokens=tokens,
        tokens_per_second=round(tokens/seconds,5) if seconds else None,
        peak_rss_kib=max((number(x.get('rss_kib')) for x in rows),default=0),
        failures=dict(Counter(str(x['failure']) for x in rows if x.get('failure'))))

def compare(a,b,keys):
    out=dict(paired=0,gained=[],lost=[],incomplete=[],base=0,variant=0,
             base_passed=0,variant_passed=0,base_checks=0,variant_checks=0)
    for k in keys:
        x,y=a.get(k,{}),b.get(k,{})
        if not valid(x) or not valid(y):
            out['incomplete'].append(k)
            continue
        out['paired']+=1
        for label,row in [('base',x),('variant',y)]:
            out[label]+=int(row['correct'])
            out[label+'_passed']+=number(row.get('passed'))
            out[label+'_checks']+=number(row.get('total'))
        if x['correct']!=y['correct']:
            out['gained' if y['correct'] else 'lost'].append(k)
    return out

def phase_summary(folder,phase,issues):
    def warn(msg): issues.append(phase+' '+msg)
    def read(name,stream=False):
        path=folder/name
        if not path.exists():return [] if stream else {}
        try: data=path.read_text(errors='replace')
        except OSError:
            warn('unreadable '+name)
            return [] if stream else {}
        rows=[]
        for line in (data.splitlines() if stream else [data]):
            if not line.strip():continue
            try:
                obj=json.loads(line)
                if not isinstance(obj,dict): raise ValueError
                json.dumps(obj,allow_nan=False)
                rows.append(obj)
            except (ValueError,RecursionError):warn('invalid record in '+name)
        if stream:return rows
        return rows[0] if rows else {}
    report=read('cpu-report.json')
    cp=read('cpu-checkpoint.json')
    health=read('cpu-health.jsonl',True)
    progress=read('cpu-progress.jsonl',True)
    if report.get('phase',phase)!=phase:
        report={};warn('wrong phase in report')
    if cp.get('phase',phase)!=phase:
        cp={};warn('wrong phase in checkpoint')
    h=health[-1] if health else {}
    info=dict(attempt=int(folder.name.split('-')[-1]),report=bool(report),checkpoint=bool(cp),
              verified=report.get('verified') is True,
              original_shards_restored=report.get('original_shards_restored'),
              elapsed_seconds=report.get('elapsed_seconds'),errors=report.get('errors',[]),
              request_errors=report.get('request_errors',[]),closed=h.get('closed'),
              cancelled=h.get('cancelled'),health_samples=len(health),
              last_stage=h.get('last_stage'),session_attempt=h.get('attempt'))
    for k in ('codec','decision','ple_sha256','quality_passed','runtime_commit'):
        info[k]=report.get(k,cp.get(k))
    if not info.get('codec'):
        info['codec']={x['mode']:x for x in progress if x.get('stage')=='k39_format' and isinstance(x.get('mode'),str)}
    info['servers']=report.get('servers') or [x for x in progress if x.get('stage')=='k39_runtime']
    info['local_recoveries']=[x for x in progress if x.get('stage')=='k39_local_recovery']
    if not report:warn('missing report, using recovered records only')
    if not cp:warn('missing checkpoint')
    if not info['verified'] or not info['original_shards_restored'] or info['errors']:
        warn('verification incomplete or technical error')
    if not (info['closed'] is True and info['cancelled'] is True):warn('session closure unconfirmed')
    by_arm=defaultdict(dict)
    domains={}
    originals=report.get('results') or []
    if not isinstance(originals,list):
        originals=[];warn('invalid result list')
    recovered=[x for x in progress if x.get('stage')=='k39_result']
    if not recovered and not originals:recovered=cp.get('results') or []
    added=0
    for source,rows in [('report',originals),('progress',recovered)]:
        seen=set()
        for raw in rows:
            if not isinstance(raw,dict) or not all(isinstance(raw.get(k),str) and raw[k] for k in ('arm','id','domain')):
                warn('invalid result in '+source);continue
            arm,key,domain=raw['arm'],raw['id'],raw['domain']
            row={k:raw[k] for k in FIELDS if k in raw}
            if (arm,key) in seen:warn(f'duplicate result {arm} {key}')
            seen.add((arm,key))
            if key in by_arm[arm]:
                first=by_arm[arm][key]
                if any(first[k]!=row[k] for k in ('correct','complete','passed','total') if k in row and k in first):
                    warn(f'conflicting result {arm} {key}')
                continue
            if domains.setdefault(key,domain)!=domain:warn('inconsistent domain '+key)
            by_arm[arm][key]=row
            if source=='progress':added+=1
    if added and report:warn('recovered records outside report')
    info['recovered']=added
    info['observations']=dict(by_arm)
    info['arms']={}
    for arm,data in by_arm.items():
        total=totals(data.values())
        total['domains']={d:totals(x for x in data.values() if x['domain']==d)
                          for d in sorted(set(x['domain'] for x in data.values()))}
        info['arms'][arm]=total
    specs=report.get('comparisons') or cp.get('comparisons') or []
    if not isinstance(specs,list):specs=[];warn('invalid comparison list')
    if not specs:
        base='base' if phase=='diagnose' else 'ple26'
        specs=[dict(name='recovered-'+arm,base=base,variant=arm) for arm in by_arm if arm!=base]
    comparisons=info['comparisons']=[]
    for spec in specs:
        if not isinstance(spec,dict) or not all(isinstance(spec.get(k),str) for k in ('base','variant')):
            warn('invalid comparison');continue
        base,variant=spec['base'],spec['variant']
        a=by_arm.get(base,{});b=by_arm.get(variant,{})
        chosen=spec.get('ids') or spec.get('task_ids')
        if not (isinstance(chosen,list) and all(isinstance(x,str) for x in chosen)):
            chosen=sorted(set(a)|set(b))
        keys=list(dict.fromkeys(chosen))
        stats=compare(a,b,keys)
        planned=spec.get('planned')
        stats.update(name=spec.get('name'),base_arm=base,variant_arm=variant,planned=planned,
                     reported=spec,domains={d:compare(a,b,[k for k in keys if domains.get(k)==d])
                         for d in sorted({domains[k] for k in keys if k in domains})})
        stats['coverage_complete']=bool(planned and stats['paired']==planned and not stats['incomplete'])
        stats['complete']=bool(stats['coverage_complete'] and spec.get('runtime_verified') is True and info['verified'])
        stats['passed']=bool(stats['complete'] and spec.get('passed') is True and not stats['lost'] and stats['base']>0)
        for k in ('paired','gained','lost'):
            declared=spec.get(k)
            if declared is None:continue
            actual=stats[k]
            if isinstance(actual,list):
                if isinstance(declared,list):actual,declared=sorted(actual),sorted(declared)
                else:actual=len(actual)
            if actual!=declared:warn(f'{variant} {k} differs from saved comparison')
        comparisons.append(stats)
    if not by_arm:warn('no saved answers')
    return info

def summarize(root):
    out=dict(experiment='K3-009',promotion=False,full_model_packed=False,phases={},issues=[])
    for phase in PHASES:
        choices={int(p.name.rsplit('-',1)[1]):p for p in root.glob('kamara-k3-009-'+phase+'-*')
                 if p.is_dir() and re.fullmatch('kamara-k3-009-'+phase+'-[0-9]+',p.name)}
        if not choices:
            out['issues'].append(phase+' missing artifact')
            continue
        out['phases'][phase]=phase_summary(choices[max(choices)],phase,out['issues'])
    out['technical_verified']=not out['issues'] and len(out['phases'])==3
    return out

def render(out):
    lines=['## Kamara K3-009 · CPU experiment',
           'All sizes below describe measured slices only. No full model assembled or promoted.',
           'Scores count finished answers only. Paired comparisons use the same task IDs.']
    for phase,p in out['phases'].items():
        lines.extend(['',f'### {phase}',
                      f"Technical verification {p['verified']} · kernel closed {p['closed']} · cancellation accepted {p['cancelled']} · original files verified {p['original_shards_restored']}"])
        if isinstance(p.get('codec'),dict):
            lines.extend(['','| Mode | Experts | Parameters | Packed bytes | bpp | Joint mean | Joint p95 |',
                          '|---|---:|---:|---:|---:|---:|---:|'])
            for label,g in p['codec'].items():
                if not isinstance(g,dict) or 'bytes' not in g:continue
                j=g.get('joint') or {}
                lines.append(f"| {label} | {g.get('experts')} | {g.get('parameters')} | {g.get('bytes')} | {g.get('bpp')} | {j.get('mean')} | {j.get('p95')} |")
        lines.extend(['','| Arm | Correct / completed | Incomplete | Checks | Seconds | Tokens/s | Peak KiB |',
                      '|---|---:|---:|---:|---:|---:|---:|'])
        for label,t in p['arms'].items():
            lines.append(f"| {label} | {t['correct']}/{t['completed']} | {len(t['incomplete'])} | {t['checks_passed']}/{t['checks_total']} | {t['seconds']} | {t['tokens_per_second']} | {t['peak_rss_kib']} |")
        if not p['comparisons']:lines.extend(['','No paired comparison available.'])
        for c in p['comparisons']:
            lines.extend(['',f"**{c['name']}** · {c['base_arm']} → {c['variant_arm']} · paired {c['paired']}/{c['planned'] or '?'} · complete {c['complete']} · passed {c['passed']}",
                '', '| Domain | Pairs | Base | Variant | Gains | Losses | Incomplete |',
                '|---|---:|---:|---:|---:|---:|---:|'])
            for label,s in c['domains'].items():
                lines.append(f"| {label} | {s['paired']} | {s['base']} | {s['variant']} | {len(s['gained'])} | {len(s['lost'])} | {len(s['incomplete'])} |")
            if c['lost']:lines.append('\nLost tasks · '+', '.join(c['lost']))
    if out['issues']:lines.extend(['','### Verification notes']+['- '+x for x in out['issues']])
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    output=summarize(Path(sys.argv[1]))
    Path('k39-summary.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    text=render(output)
    if os.getenv('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a',encoding='utf-8') as f:f.write(text)
    print(text)
