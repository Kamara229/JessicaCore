"""Rebuild the budget from single-token intervals, including partial-run diagnostics."""
import json
import math
from pathlib import Path
from statistics import median

from k3lean_compare import IDS, SPEED, SUITE
from k11p_trace import K11P_AUX, K11P_TABLE, k11p_stats

ARMS=('baseline','adaptive')
CAP=16_000_000_000


def evidence(path):
    p=Path(path)
    return json.loads(p.read_text()) if p.is_file() else {}


def events():
    p=Path('cpu-progress.jsonl')
    if p.is_file():
        for line in p.read_text().splitlines():
            try:
                yield json.loads(line)
            except ValueError:
                continue


def budget(rows):
    out=k11p_stats(rows)
    ms=out['mean_ms_by_component']
    need=out['remove_ms']
    # Counterfactuals only. Waiting can migrate to another bucket when I/O
    # changes. No single-component elimination is a measured speed result.
    out.update(single_component_candidates=[k for k in out['top'] if need and ms[k]>need],
               io_fraction_to_remove=need/ms['io_path'] if ms['io_path'] else None,
               zero_io_and_packed_ms=out['optimistic_zero_io_ms']-ms['packed_compute'],
               expert_demand_GB_s_at_10=out['expert_read_MB_per_step']/100,
               reload_GB_s_at_10=out['reload_MB_per_step']/100)
    return out


def arm_profile(r,variant,rows,profiles,prior,raw):
    ids={}
    steps=[]
    invalid=[]
    layer=[[0]*8 for _ in range(48)]
    fmt={}
    for q in SPEED:
        rec=profiles.get(q,{})
        row=rows.get(q,{})
        ids[q]={k:row.get(k) for k in ('tokens','finish','ttft_s','wall_s','predicted_ms',
                   'decode_tps','delta_read_bytes','p95_rss_kib','peak_sampled_cgroup_bytes')}
        ids[q].update({k:rec[k] for k in ('valid','reason','decode','prefill','timing_gap_ms') if k in rec})
        try:
            data=r['step_data'][variant][q]
            cols=r['step_columns']
            if cols!=K11P_AUX+K11P_TABLE or len(data)!=127:
                raise ValueError('interval count or columns')
            selected=[dict(zip(cols,x,strict=True)) for x in data]
            if any(any(type(v) is not int or v<0 for v in s.values()) or s['interval_ns']<=0
                   or sum(s[k] for k in K11P_TABLE)!=s['interval_ns'] for s in selected):
                raise ValueError('interval coverage')
            summary=k11p_stats(selected)
            duration=summary['mean_ms']*127
            if (not rec['valid'] or rec['tokens']!=128 or rec['steps']!=127 or
                    row['tokens']!=128 or row['finish']!='length' or row.get('failure') or
                    abs(duration-row['predicted_ms'])>max(10.,.02*duration) or
                    not math.isclose(128000/row['predicted_ms'],row['decode_tps'],rel_tol=.001)
                    or summary!=rec['decode']):
                raise ValueError('unmatched request')
            detail=rec['by_layer_format']
            layers=detail['layers']
            formats=detail['formats']
            if (len(layers)!=48 or any(len(a)!=8 or a[0]!=381 for a in layers) or
                    set(formats)!={'Q2_0','IQ2_XXS','IQ2_S'} or any(len(a)!=8 for a in formats.values())
                    or list(map(sum,zip(*layers)))!=list(map(sum,zip(*formats.values())))
                    or list(map(sum,zip(*layers)))[1:]!=[
                        sum(s[k] for s in selected) for k in ('packed_compute','lean_wait_ns','fill_ns',
                                                               'fill_wait_ns','reload_bytes','hits','misses')]):
                raise ValueError('layers and formats')
            for dst,src in zip(layer,layers):
                for i,n in enumerate(src):
                    dst[i]+=n
            for name,src in formats.items():
                dst=fmt.setdefault(name,[0]*8)
                for i,n in enumerate(src):
                    dst[i]+=n
            steps+=selected
            raw.extend(dict(variant=variant,id=q,token=i,**s) for i,s in enumerate(selected,2))
        except (ValueError,TypeError,KeyError,ZeroDivisionError) as ex:
            invalid.append(dict(id=q,reason=str(ex)[:80]))
    old=prior.get('answers',{}).get(variant,{})
    diff=[q for q in IDS if q not in old or rows.get(q,{}).get('answer_sha256')!=old[q]]
    out=dict(speed=ids,invalid=invalid,prior_answer_mismatch_or_missing=diff,
             controls_observed=sum(q in rows for q in IDS[4:]),
             unprofiled=[q for q in IDS if not profiles.get(q,{}).get('valid')])
    if len(steps)==381 and not invalid:
        byq=[ids[q]['decode'] for q in SPEED]
        out.update(budget=budget(steps),worst_mean_ms=max(x['mean_ms'] for x in byq),
                   min_interval_tps=min(x['interval_tps'] for x in byq),
                   min_decode_tps=min(ids[q]['decode_tps'] for q in SPEED),
                   median_decode_tps=median(ids[q]['decode_tps'] for q in SPEED),
                   median_ttft_s=median(ids[q]['ttft_s'] for q in SPEED),
                   max_ttft_s=max(ids[q]['ttft_s'] for q in SPEED))
        def fields(a):
            n=len(steps)
            return dict(packed_ms=a[1]/n/1e6,read_wait_ms=a[2]/n/1e6,fill_ms=a[3]/n/1e6,
                        fill_wait_ms=a[4]/n/1e6,reload_MB=a[5]/n/1e6,hits=a[6],misses=a[7])
        out['layers']=[dict(layer=i,**fields(a)) for i,a in enumerate(layer)]
        out['formats']={f:fields(a) for f,a in fmt.items()}
        for field in ('packed_ms','read_wait_ms','reload_MB'):
            out['top_'+field]=sorted(out['layers'],key=lambda x:x[field],reverse=True)[:5]
    return out


def summarize(r,prior,closure,journal):
    raw=[]
    gate=r.get('comparisons',{}).get('pool',{})
    session=r.get('session_cgroup',{})
    stages=dict(session.get('stages',{}))
    partial={}
    for e in journal:
        if e.get('stage')=='stream_memory':
            stages.setdefault(e['section'],e)
        if e.get('stage')=='k11p_partial':
            partial[e['variant']+'/'+e['id']]=e
    measured=max([0,r.get('session_peak_bytes') or 0,session.get('kernel_peak_bytes') or 0,
                  session.get('peak_bytes') or 0]+
                 [max(s.get('peak_bytes') or 0,s.get('kernel_peak_to_date') or 0) for s in stages.values()])
    earlier=prior.get('training',{})
    same_head=bool(earlier and all(earlier.get(k) and earlier[k]==r.get('training',{}).get(k)
                                   for k in ('sha256','data_sha256','fit')))
    comparable=(prior.get('verified') is True and same_head and prior.get('suite_sha256')==r.get('suite_sha256')==SUITE)
    profiles=r.get('profiles') or [e for e in journal if e.get('stage')=='k11p_profile']
    arms={}
    for v in ARMS:
        records={e['id']:e for e in profiles if e['variant']==v}
        rows={e['id']:e for e in journal if e.get('stage')=='ram_result' and e.get('variant')==v}
        for arm in r.get('arms',[]):
            if arm.get('variant')==v:
                rows.update({x['id']:x for x in arm.get('rows',[])})
        for q in rows:
            partial.pop(v+'/'+q,None)
        arms[v]=arm_profile(r,v,rows,records,prior,raw)
        comparable=comparable and not arms[v]['prior_answer_mismatch_or_missing']
    complete=all('budget' in a and not a['unprofiled'] for a in arms.values())
    verified=bool(complete and gate.get('technical') and closure.get('verified')
                  and all(closure.get(k) for k in ('closed','kernel_closed','cancel_accepted')))
    goal=bool(verified and comparable and closure.get('goal_met') and gate.get('quality_passed')
              and gate.get('goal_met') and gate.get('paired_controls')==12 and not gate.get('regressions')
              and 0<measured<=CAP and arms['adaptive']['min_interval_tps']>=10
              and arms['adaptive']['min_decode_tps']>=10)
    return dict(arms=arms,order=r.get('profile_order'),profile_verified=verified,prior_reproduced=comparable,same_head=same_head,
                goal_on_controls_only=goal,session_peak_or_lower_bound=measured or None,
                over_cap_bytes=max(0,measured-CAP) if measured else None,hardware=r.get('profile_hardware'),
                stages=stages,comparison=gate,closure=closure,partial_requests=partial,
                scope='Whole CPU session; file cache included. No general intelligence claim.',
                wall='Intervals between sampled tokens 1..128. Nested waits and CPU are not additive.',
                io='Issued expert bytes, logical reloads and OS reads overlap. I/O path includes copies.',
                packed='Fused unpack and dot under worker 0. Other workers may finish under sync.',
                what_if='Hold all other spans fixed. Eliminations are diagnostics, not measured speeds.'),raw


if __name__=='__main__':
    report,raw=summarize(evidence('cpu-report.json'),evidence('cpu-prior.json'),
                         evidence('cpu-closure.json'),list(events()))
    Path('cpu-profile.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with open('cpu-tokens.jsonl','w') as f:
        for item in raw:
            print(json.dumps(item,allow_nan=False),file=f)
    for v,arm in report['arms'].items():
        print('K11P_BUDGET',v,json.dumps({k:x for k,x in arm.items()
            if k not in ('speed','layers','top_packed_ms','top_read_wait_ms','top_reload_MB')}))
        for key in ('top_packed_ms','top_read_wait_ms','top_reload_MB'):
            if key in arm:
                print('K11P_LAYERS',v,key,json.dumps(arm[key]))
    print('K11P_FINAL',json.dumps({k:x for k,x in report.items() if k not in
                                  ('arms','comparison','stages','partial_requests')}))
    if not report['profile_verified']:
        raise SystemExit('K11P_INCOMPLETE_SEE_PROGRESS_AND_CLOSURE')
