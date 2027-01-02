"""Reconcile K18 timing and read evidence independently of benchmark success."""
import json
import os
from pathlib import Path

from k11p_report import evidence,events
from k13_report import summarize
from k14_report import save
from k16_report import decide as previous_decision
from k18_prior import SHADOW_POLICY


def breakdown(r):
    """Exclusive timing categories for new positions. No credit for hypothetical savings."""
    result={}
    for name,source in [('reference','reference16'),('candidate','cycle15')]:
        arm=r.get(source,{})
        step=arm.get('suffix',{}).get('last8',{})
        if not step or not arm.get('complete'):
            continue
        parts=step['mean_ms_by_component']
        io,mm=parts['io_path'],parts['packed_compute']
        remaining=step['mean_ms']-io-mm
        requests=[arm[k] for k in ('cold','warm','suffix')]+arm['controls16']
        result[name]=dict(mean_ms=step['mean_ms'],io_ms=io,packed_compute_ms=mm,
            ple_ms=parts['ple'],attention_ms=parts['attention'],remaining_ms=remaining,
            other_factor_if_free_io_and_packed_compute=max(1,remaining/100),
            misses=step['sums']['misses'],reloads=step['sums']['reloads'],
            startup_s=arm.get('startup_s'),five_requests_s=sum(x['wall_s'] for x in requests),
            cold_first_sample_ms=arm['cold']['server_first_sample_ms'])
    return result


def reads(r):
    """Same pair through the last code probe, including startup and known blocks."""
    last=[]
    for arm in ('reference16','cycle15'):
        controls=r.get(arm,{}).get('controls16') or []
        if len(controls)!=2 or controls[-1].get('id')!='code':
            return {}
        last.append(controls[-1])
    a,b=last
    ref=a.get('native',{}).get('source_bytes')
    demand=b.get('native',{}).get('source_bytes')
    extra=b.get('core18',{}).get('loaded')
    if not all(type(n)==int and n>0 for n in (ref,demand,extra)):
        return {}
    return dict(reference=ref,candidate_without_preload=demand,preload=extra,
                candidate=demand+extra,net_saved=ref-demand-extra,
                scope='Expert source requests from process start through code. Excludes independent codec tests.')


def decide(r,profile,closure,first=None):
    decision=previous_decision(r,profile,closure,first)
    out=r.get('cycle15',{})
    rows=r.get('codec16',{}).get('rows',[])
    final=out.get('final',{})
    bank=final.get('victim17',{})
    ple=final.get('ple17',{})
    keys=('cold','warm','suffix')
    probes=[out.get(k,{}) for k in keys]+out.get('controls16',[])
    shadow={k:x.get('predict17',{}) for k,x in zip((*keys,'ru','code'),probes)}
    banks={row.get('format'):row.get('calibri',{}) for row in rows}
    core=final.get('core18',{})
    tiles=final.get('compute18',{})
    study=r.get('study18',{})
    evidence=reads(r)
    decision.update(core18=core,compute18={k:v for k,v in tiles.items() if k!='records'},
                    study18=study.get('summary',{}),reads18=evidence,breakdown18=breakdown(r))
    shadow_disabled=r.get('k18_shadow_policy')==SHADOW_POLICY
    shadow_valid=(len(probes)==5 and all(not x for x in shadow.values())) if shadow_disabled else (
        len(shadow)==5 and all(x.get('shadow') for x in shadow.values()))
    decision.update(victim17=bank,ple17=ple,shadow17={} if shadow_disabled else shadow,calibri17=banks,
                    shadow_policy=r.get('k18_shadow_policy','legacy'),
                    pressure_step=r.get('k14_storage',{}).get('pressure_stage'))
    if not (r.get('experiment')=='Kamara 1.8 Shared Expert Core' and bank.get('verified')
            and core.get('verified')==core.get('records')==1152 and core.get('groups')==144
            and core.get('corrections',0)>0 and tiles.get('assessed_all') and tiles.get('scored') is False
            and study.get('exact') and study.get('summary',{}).get('verified_records')==72 and evidence
            and ple.get('verified') and ple.get('checked')==32
            and len(banks)==3 and all(v.get('records')==12 for v in banks.values())
            and shadow_valid):
        decision.update(diagnostic_verified=False,verified=False,goal_met=False,quality_passed=False,
                        request_replay='',reproduced=False,confirmed_mode='')
    if not tiles.get('complete'):
        decision.update(goal_met=False,request_replay='',reproduced=False,confirmed_mode='')
    if (not first or not first.get('ple17',{}).get('verified') or not first.get('victim17',{}).get('verified')
            or first.get('core18',{}).get('verified')!=1152 or not first.get('compute18',{}).get('complete')
            or any(first['core18'].get(k)!=core.get(k) for k in ('raw','stored','sparse','nonzero'))):
        decision.update(goal_met=False,reproduced=False,confirmed_mode='')
    return decision


def main():
    report,prior,closure=map(evidence,('cpu-report.json','cpu-prior.json','cpu-closure.json'))
    journal=list(events())
    profile,raw=summarize(report,prior,closure,journal)
    profile={k:profile[k] for k in ('arms','stages','profile_verified','session_peak_or_lower_bound',
              'over_cap_bytes','cache_watch','partial_requests','missing','probes','closure','hardware','shadow')}
    profile.update(reference_run=prior.get('calibri17',{}).get('run'),
        prior_reproduced=bool(profile['profile_verified'] and not profile['arms']['baseline']['prior_answer_mismatch_or_missing']),
        previous=prior.get('calibri17'),storage=report.get('k14_storage',{}),
        execution_events=[x for x in journal if x.get('stage','').startswith(('k15_','k16_','k17_','k18_','local_k14_stop','k11_error'))])
    save('profile',profile)
    save('cycle14',report.get('cycle14',{}))
    save('execution18',{k:report.get(k) for k in
            ('reference16','cycle15','paired16','compute16','codec16','queue16','blocks15','draft15','study18')})
    with open('cpu-tokens.jsonl','w') as f:
        for x in raw:
            print(json.dumps(x,allow_nan=False),file=f)
    d=decide(report,profile,closure,evidence('first/cpu-decision.json'))
    save('decision',d)
    print('K18_FINAL',json.dumps(d,allow_nan=False))
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:
            print('## Kamara 1.8 Shared Expert Core on Kaggle CPU',file=f)
            print('\n**Target confirmed**',d['goal_met'],file=f)
            print('\n**Full evaluation verified**',d['verified'],file=f)
            print('\n**Observed peak in bytes**',d['peak_bytes'],file=f)
            print('\n### Short comparisons only\n',file=f)
            print('| Test | 1.7 tokens/s | 1.8 tokens/s | Ratio | Expert MB per step |',file=f)
            print('|---|---:|---:|---:|---:|',file=f)
            for key,v in d['sample_speeds'].items():
                print('|',key,'|',' | '.join(f'{x:.5f}' for x in v.values()),'|',file=f)
            print('\n### Shared expert core, same-host diagnostic\n',file=f)
            print('| New positions | Total ms | Expert I/O ms | Packed math ms | Remaining ms | Startup s | Five requests s |',file=f)
            print('|---|---:|---:|---:|---:|---:|---:|',file=f)
            for key,v in d['breakdown18'].items():
                print('|',key,'|',' | '.join(f'{v[k]:.3f}' for k in ('mean_ms','io_ms','packed_compute_ms',
                      'remaining_ms','startup_s','five_requests_s')),'|',file=f)
            print('\nThe remaining time includes PLE, attention and scheduling. Request times exclude the known-block study.',file=f)
            io=d['reads18']
            if io:
                print('Expert source bytes through the code probe, including startup and known blocks',file=f)
                print('\n| Reference | Candidate excluding preload | Preload | All candidate | Net saved |',file=f)
                print('|---:|---:|---:|---:|---:|',file=f)
                print('|',' | '.join(str(io[k]) for k in ('reference','candidate_without_preload','preload','candidate','net_saved')),'|',file=f)
            c=d['core18']
            if c.get('verified'):
                print('\nShared groups',c['groups'],'verified records',c['verified'],'raw bytes',c['raw'],
                      'stored bytes',c['stored'],'allocated pages in bytes',c['pages'],'directory bytes',c['directory'],file=f)
                print('\nFirst requests served',c['first'],'repeats',c['repeats'],'with correction',c['corrections'],
                      'additional evicted records encoded',c['extra_kept'],'additional restores',c['extra_hits'],file=f)
                print('\nRead, build and restore time (ms)',*[round(c[k]/1e6,3) for k in ('read_ns','build_ns','apply_ns')],file=f)
            study=d['study18']
            if study.get('methods'):
                print('\n### Disjoint test of 72 projections, including shared metadata\n',file=f)
                print('| Method | Bytes saved | Aligned bytes saved | Decode ms per record |',file=f)
                print('|---|---:|---:|---:|',file=f)
                for key,v in study['methods'].items():
                    print(f"| {key} | {v['storage_saving']:.2%} | {v['read_saving']:.2%} | {v['decode_ms_per_record']:.4f} |",file=f)
                print('\nFraction of changed weights',study['residual_weight_fraction'],
                      'relative L2 without corrections',study['core_only_relative_l2'],file=f)
            print('\n### Shared arithmetic, shadow tiles only\n',file=f)
            print('Tested slots',d['compute18'].get('slots'),'without shared input',d['compute18'].get('unmatched'),file=f)
            print('\n| Type | Slots | Outputs | Nonzero residuals | Direct ms | Shared ms | Direct / shared |',file=f)
            print('|---|---:|---:|---:|---:|---:|---:|',file=f)
            for k,v in d['compute18'].get('by_format',{}).items():
                print(f"| {k} | {v['slots']} | {v['outputs']} | {v['nonzero']/v['coefficients']:.2%} | "
                      f"{v['direct_ns']/1e6:.3f} | {v['shared_ns']/1e6:.3f} | {v['direct_ns']/v['shared_ns']:.3f} |",file=f)
            print('\n### Held-out lossless coding study\n',file=f)
            print('| Layout | Bytes saved | Aligned bytes saved | CPU ms per record |',file=f)
            print('|---|---:|---:|---:|',file=f)
            for key,v in d['codec_sample'].items():
                print(f"| {key} | {v['storage_saving']:.2%} | {v['read_saving']:.2%} | {v['decode_ms_per_record']:.4f} |",file=f)
            print('\n### Calibri diagnostics\n',file=f)
            print('| Format | Bytes | Aligned bytes | Raw fallbacks |',file=f)
            print('|---|---:|---:|---:|',file=f)
            for key,v in d['calibri17'].items():
                print('|',key,'|',v.get('packed_bytes'),'|',v.get('page_bytes'),'|',v.get('raw_fallback'),'|',file=f)
            bank=d['victim17']
            print('\nRestored projections',bank.get('hits'), 'including compressed',bank.get('packed_hits'),file=f)
            print('\n### Route forecasts, shadow only\n',file=f)
            print('Policy:',d['shadow_policy'],file=f)
            print('| Test | First misses | All misses | Recurrent hits on misses | Previous route hits on misses |',file=f)
            print('|---|---:|---:|---:|---:|',file=f)
            for key,v in d['shadow17'].items():
                print('|',key,'|',v.get('first'),'|',v.get('misses'),'|',v.get('recurrent_misses_found'),
                      '|',v.get('last_misses_found'),'|',file=f)
    if not d['diagnostic_verified'] or (d['route']=='full' and not d['verified']):
        raise SystemExit('K18_INCOMPLETE_DIAGNOSTICS_SAVED')
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'],'a') as f:
            print('winner='+d['request_replay'],file=f)


if __name__=='__main__':
    main()
