"""Independent, one-arm CPU timeline verification and comparison to the pinned profile."""
import json
from pathlib import Path
from statistics import median

from k11p_report import arm_profile, evidence, events, CAP
from k3lean_compare import IDS, SPEED
from k13_prior import IDENTITY


def summarize(r,prior,closure,journal):
    raw=[]
    rows={}
    stages=dict(r.get('session_cgroup',{}).get('stages',{}))
    partial={}
    records={}
    for item in journal:
        kind=item.get('stage')
        if kind=='stream_memory':
            stages.setdefault(item['section'],item)
        elif item.get('variant')=='baseline':
            if kind=='k11p_partial':
                partial[item['id']]=item
            elif kind=='ram_result':
                rows[item['id']]=item
            elif kind=='k11p_profile':
                records[item['id']]=item
    for item in r.get('profiles',[]):
        if item.get('variant')=='baseline':
            records[item['id']]=item
    for arm in r.get('arms',[]):
        if arm.get('variant')=='baseline':
            rows.update({x['id']:x for x in arm['rows']})
    for q in rows:
        partial.pop(q,None)
    a=arm_profile(r,'baseline',rows,records,prior,raw)
    if 'budget' in a:
        a['median_prompt_ms']=median(rows[q]['prompt_ms'] for q in SPEED)
        a['median_prefill_ms']=median(records[q]['prefill']['server_ms'] for q in SPEED)
    session=r.get('session_cgroup',{})
    peak=max([0,r.get('session_peak_bytes') or 0,session.get('kernel_peak_bytes') or 0,
              session.get('peak_bytes') or 0]+[max(s.get('peak_bytes') or 0,
              s.get('kernel_peak_to_date') or 0) for s in stages.values()])
    gate=r.get('comparisons',{}).get('pool',{})
    complete=(len(raw)==381 and 'budget' in a and not a['unprofiled'] and not partial
              and all(closure.get(k) is True for k in ('closed','cancel_accepted','kernel_closed','verified'))
              and r.get('verified') is True and gate.get('technical') and gate.get('timing_complete'))
    equal=bool(complete and gate.get('exact') and prior.get('verified') and prior.get('closed')
               and all(prior.get(k)==v for k,v in IDENTITY.items()) and not a['prior_answer_mismatch_or_missing'])
    goal=bool(equal and gate.get('quality_passed') and gate.get('goal_met') and gate.get('paired_controls')==12
              and 0<peak<=CAP and a['min_decode_tps']>=10 and a['worst_mean_ms']<=100)
    savings={}
    for name,group in [('speed',SPEED),('all',IDS[1:])]:
        if all(q in rows and 'pool_budget' in rows[q] for q in group):
            def total(k):
                return sum(rows[q]['pool_budget'][k] for q in group)
            actual=total('single')+total('batch')
            shadow=total('shadow96_single')+total('shadow96_batch')
            savings[name]=dict(measured_reload_bytes=actual,estimated_uniform96_bytes=shadow,
                               estimated_saving_bytes=shadow-actual,
                               matches_previous_estimate=shadow==prior.get('shadow',{}).get(name,{}).get('estimated_uniform96_bytes') if equal else None)
    delta={}
    if equal:
        for k in ('min_decode_tps','median_decode_tps','median_ttft_s','speed_read_bytes',
                  'speed_expert_reload_bytes','all_expert_reload_bytes','peak_rss_bytes','max_request_p95_rss_bytes'):
            delta[k]=gate['trial'][k]-prior['trial'][k]
        for k in ('mean_ms','median_ms','p95_ms','hit_fraction','expert_read_MB_per_step','reload_MB_per_step'):
            delta[k]=a['budget'][k]-prior['budget'][k]
        delta['worst_mean_ms']=a['worst_mean_ms']-prior['worst_mean_ms']
        delta['session_peak_bytes']=peak-prior['session_peak_bytes']
    if equal:
        for stat in ('min','median'):
            delta['server_'+stat+'_tps']=gate['server_'+stat+'_tps']-prior['trial'][stat+'_decode_tps']*127/128
    details={k:r.get(k) for k in ('kernel_trial','hybrid','block_trials','extra_controls','speculation',
                                   'block_kernel_used_mask','probe_error')}
    if r.get('arms'):
        details.update(kernel_used_mask=r['arms'][0].get('kernel_used_mask'),hybrid_io=r['arms'][0].get('hybrid_io'))
    for item in journal:
        if item.get('stage')=='k13_block' and not r.get('block_trials'):
            details['block_trials']=(details['block_trials'] or [])+[item]
    return dict(probes=details,server_min_tps=gate.get('server_min_tps'),server_median_tps=gate.get('server_median_tps'),
                rates='server: 127 intervals / predicted_s; legacy decode_tps: 128 / predicted_s',
                diagnostics_complete=gate.get('diagnostics_complete',False),profile_verified=bool(complete),prior_reproduced=equal,goal_on_controls_only=goal,
                session_peak_or_lower_bound=peak or None,over_cap_bytes=max(0,peak-CAP) if peak else None,
                arms={'baseline':a},comparison=gate,closure=closure,hardware=r.get('profile_hardware'),
                stages=stages,cache_watch=r.get('cache_watch'),partial_requests=partial,
                missing=[q for q in IDS if q not in rows],shadow=savings,delta_vs_52738207294=delta,
                scope='OFF vs 1.2 across sessions. Warmup, 3x128 and 12 controls. Probes excluded from decode but included in session peak.',
                shadow_scope='Metadata replay only. Logical bytes include prefill. No measured shadow speed.',
                wall='Intervals 2..128. Timers included. Nested waits, CPU time and IO counters overlap.'),raw


if __name__=='__main__':
    report,raw=summarize(evidence('cpu-report.json'),evidence('cpu-prior.json'),
                         evidence('cpu-closure.json'),list(events()))
    Path('cpu-profile.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with open('cpu-tokens.jsonl','w') as f:
        for item in raw:
            print(json.dumps(item,allow_nan=False),file=f)
    Path('cpu-k13.json').write_text(json.dumps(report['probes'],indent=2,allow_nan=False)+'\n')
    a=report['arms']['baseline']
    print('K13_BUDGET',json.dumps({k:v for k,v in a.items() if k not in ('speed','layers') and not k.startswith('top_')}))
    for key in ('top_packed_ms','top_read_wait_ms','top_reload_MB'):
        if key in a:
            print('K13_LAYERS',key,json.dumps(a[key]))
    print('K13_FINAL',json.dumps({k:x for k,x in report.items() if k not in
                                 ('arms','comparison','stages','partial_requests','cache_watch','probes')}))
    if not report['profile_verified']:
        raise SystemExit('K13_INCOMPLETE_SEE_PROGRESS_AND_CLOSURE')
