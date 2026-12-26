"""Aggregate K3-008 only. No inference payload or task answers are read into the summary."""
import base64, hashlib, json, os, re, sys
from pathlib import Path
from collections import Counter

DOMAINS=('code','data','engineering','logic')
EXAM={d:[f'k38-{d}-{i:02}' for i in range(1,7)] for d in DOMAINS}
LEGACY=[f'k37-{d}-{i:02}' for d,ii in [('synthesis',[2,5,8,11]),('repair',[1,5,6,12]),
        ('semantics',[2,3,5,10]),('composition',[1,3,4,6])] for i in ii]
FAILED={'k37-synthesis-11','k37-repair-01','k37-semantics-03','k37-semantics-05','k37-semantics-10'}
SENTINELS=[LEGACY[i] for i in (0,5,9,12)]

def summarize(root):
    output={'experiment':'K3-008','phases':{},'domains':{},'promotion':False}
    issues=output['issues']=[]
    pairs={}; stats={'base':[],'adapted':[]}; failures=Counter()
    exports={}; digests=set(); scales=set(); active=[]
    def read(path):
        if not path.is_file(): return {}
        try: val=json.loads(path.read_text())
        except (ValueError,OSError):
            issues.append('invalid '+str(path)); return {}
        return val if isinstance(val,dict) else {}
    def stream(path):
        if path.is_file():
            for line in path.read_text(errors='replace').splitlines():
                try: val=json.loads(line)
                except ValueError:
                    issues.append('invalid line in '+str(path)); continue
                if isinstance(val,dict): yield val
    for phase in ('learn','verify'):
        folders={int(p.name.split('-')[-1]):p for p in root.glob(f'kamara-k3-008-{phase}-*')
                 if p.is_dir() and re.fullmatch(f'kamara-k3-008-{phase}-[0-9]+',p.name)}
        if not folders:
            issues.append(phase+': missing artifact'); continue
        attempt=max(folders); p=folders[attempt]
        r=read(p/'cpu-report.json'); cp=read(p/'cpu-checkpoint.json')
        if r.get('phase',phase)!=phase:
            issues.append(phase+': wrong report phase'); r={}
        if cp.get('phase',phase)!=phase:
            issues.append(phase+': wrong checkpoint phase'); cp={}
        health=list(stream(p/'cpu-health.jsonl'))
        h=health[-1] if health else {}
        training=r.get('training') or cp.get('training') or {}
        if not isinstance(training,dict): training={}
        for item in [r,cp]:
            sha=item.get('adapter_sha256')
            if sha:digests.add(sha)
            tr=item.get('training')
            if isinstance(tr,dict) and tr.get('chosen') is not None:scales.add(tr['chosen'])
            if 'active' in item:active.append(bool(item['active']))
        if cp.get('adapter_b64'):
            try:
                raw=base64.b64decode(cp['adapter_b64'],validate=True)
                sha=hashlib.sha256(raw).hexdigest()
                if raw and sha==cp.get('adapter_sha256'):exports[sha]=raw
                else:issues.append(phase+': checkpoint SHA256 mismatch')
            except (ValueError,TypeError):issues.append(phase+': invalid adapter encoding')
        rows=r.get('results')
        if not rows:
            rows=[t for t in stream(p/'cpu-progress.jsonl') if t.get('stage')=='k38_result']
        if not r:issues.append(phase+': progress only')
        ph=output['phases'][phase]=dict(attempt=attempt,report=bool(r),verified=r.get('verified',False),
            original_shards_restored=r.get('original_shards_restored'),errors=r.get('errors',[]),
            elapsed_seconds=r.get('elapsed_seconds'),adapter_sha256=r.get('adapter_sha256') or cp.get('adapter_sha256'),
            training=training,rows=len(rows),active=cp.get('active'),closed=h.get('closed'),cancelled=h.get('cancelled'))
        if h and not (h.get('closed') and h.get('cancelled')):issues.append(phase+': closure not verified')
        if not ph['verified'] or not ph['original_shards_restored'] or ph['errors']:
            issues.append(phase+': unverified or errors')
        for rec in rows:
            arm=rec.get('arm'); key=rec.get('id')
            if arm not in stats or not key:issues.append(phase+': unknown result'); continue
            if key not in LEGACY and key not in EXAM.get(rec.get('domain'),[]):
                issues.append(phase+': unknown task '+str(key));continue
            if bool(rec.get('legacy'))!=(key in LEGACY):
                issues.append(phase+': invalid legacy flag '+key);continue
            row={k:rec[k] for k in ('complete','correct','passed','total','seconds','tokens','rss_kib','failure') if k in rec}
            if arm in pairs.setdefault(key,{}):
                issues.append('duplicate '+key+' '+arm);continue
            pairs[key][arm]=row
            stats[arm].append(row)
            if row.get('failure'):failures[str(row['failure'])]+=1
    out_bin=Path('k38-adapter.bin')
    if out_bin.exists():out_bin.unlink()
    chosen=next(iter(scales)) if len(scales)==1 else None
    if len(digests)>1 or len(scales)>1:issues.append('inconsistent adapter or scale')
    if len(exports)==len(digests)==1 and set(exports)==digests and not any('checkpoint SHA' in s for s in issues):
        sha,raw=next(iter(exports.items()))
        out_bin.write_bytes(raw)
        output['adapter']=dict(path=str(out_bin),bytes=len(raw),sha256=sha,raw_unscaled=True,chosen=chosen,
            enabled=bool(chosen and chosen>0 and all(active)),instruction='Apply training.chosen once to right factor. Keep off for zero or missing scale.')
    else:issues.append('no validated raw adapter')
    output['timing']={}
    for arm,rows in stats.items():
        secs=sum((q.get('seconds') or 0) for q in rows)
        toks=sum((q.get('tokens') or 0) for q in rows)
        output['timing'][arm]=dict(n=len(rows),seconds=round(secs,3),tokens=toks,
            tokens_per_second=round(toks/secs,4) if secs else None,
            peak_rss_kib=max((q.get('rss_kib') or 0 for q in rows),default=0))
    def valid(row):
        return row.get('complete') is True and type(row.get('correct')) is bool and row.get('failure') not in ('timeout','worker_error','worker_limit_or_failure','incomplete','server_error','transport')
    sentinels_ok=all(valid(pairs.get(k,{}).get('base',{})) and
        pairs[k]['base']['correct']==(k not in FAILED) for k in SENTINELS)
    history=sentinels_ok and output['phases'].get('verify',{}).get('verified',False)
    def compare(ids,legacy=False):
        res=dict(planned=len(ids),paired=0,base=0,adapted=0,gained=[],lost=[],incomplete=[],historical=[],base_completed=0,base_correct_all=0)
        for k in ids:
            arms=pairs.get(k,{})
            b=arms.get('base',{}); a=arms.get('adapted',{})
            if valid(b):
                res['base_completed']+=1;res['base_correct_all']+=int(b['correct'])
            elif legacy and history and 'base' not in arms:
                b=dict(correct=k not in FAILED,complete=True);res['historical'].append(k)
            if not valid(b) or not valid(a):
                res['incomplete'].append(k);continue
            res['paired']+=1;res['base']+=int(b['correct']);res['adapted']+=int(a['correct'])
            if a['correct']!=b['correct']:res['gained' if a['correct'] else 'lost'].append(k)
        return res
    for d in DOMAINS:output['domains'][d]=compare(EXAM[d])
    output['legacy']=dict(compare(LEGACY,True),sentinels_match=sentinels_ok,history_allowed=history)
    output['failures']=dict(failures);output['observations']=pairs
    output['paired']=sum(d['paired'] for d in output['domains'].values())
    output['coverage_complete']=output['paired']==24 and output['legacy']['paired']==16
    output['technical_verified']=not issues and len(output['phases'])==2
    output['comparison_complete']=bool(output['technical_verified'] and output['coverage_complete'] and output.get('adapter',{}).get('enabled'))
    return output

def main(root):
    out=summarize(root)
    Path('k38-summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    lines=['## Kamara K3-008 · research only',
           f"Complete comparison: {out['comparison_complete']}. No promotion. New pairs {out['paired']}/24.",
           '', '| Domain | Paired | Base | Adapted | Gained | Lost |', '|---|---:|---:|---:|---:|---:|']
    for key,d in list(out['domains'].items())+[('Legacy',out['legacy'])]:
        lines.append(f"| {key} | {d['paired']}/{d['planned']} | {d['base']} | {d['adapted']} | {len(d['gained'])} | {len(d['lost'])} |")
    lines.extend(['',f"Historical controls used: {len(out['legacy']['historical'])}."])
    for phase,p in out['phases'].items():
        lines.append(f"- {phase}: verified={p['verified']}, closed={p['closed']}, cancelled={p['cancelled']}, elapsed={p['elapsed_seconds']} s, errors={len(p['errors'] or [])}.")
    for arm,t in out['timing'].items():
        lines.append(f"- {arm}: {t['seconds']} s, {t['tokens_per_second']} tok/s, peak {t['peak_rss_kib']} KiB.")
    if 'adapter' in out:
        d=out['adapter'];lines.append(f"- Raw adapter: {d['bytes']} bytes. Apply chosen scale {d['chosen']} once. Keep off at zero or missing scale.")
    lines.extend('- '+q for q in out['issues'])
    summary='\n'.join(lines)+'\n'
    if os.getenv('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:f.write(summary)
    print(summary)

if __name__=='__main__':main(Path(sys.argv[1]))
