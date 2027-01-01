"""Reconcile K17 timing and read evidence independently of benchmark success."""
import json
import os
from pathlib import Path

from k11p_report import evidence,events
from k13_report import summarize
from k14_report import save
from k16_report import decide as previous_decision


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
    decision.update(victim17=bank,ple17=ple,shadow17=shadow,calibri17=banks,
                    pressure_step=r.get('k14_storage',{}).get('pressure_stage'))
    if not (r.get('experiment')=='Kamara 1.7 Calibri CPU' and bank.get('verified')
            and ple.get('verified') and ple.get('checked')==32
            and len(banks)==3 and all(v.get('records')==12 for v in banks.values())
            and len(shadow)==5 and all(x.get('shadow') for x in shadow.values())):
        decision.update(diagnostic_verified=False,verified=False,goal_met=False,quality_passed=False,
                        request_replay='',reproduced=False,confirmed_mode='')
    if not first or not first.get('ple17',{}).get('verified') or not first.get('victim17',{}).get('verified'):
        decision.update(goal_met=False,reproduced=False,confirmed_mode='')
    return decision


def main():
    report,prior,closure=map(evidence,('cpu-report.json','cpu-prior.json','cpu-closure.json'))
    journal=list(events())
    profile,raw=summarize(report,prior,closure,journal)
    profile={k:profile[k] for k in ('arms','stages','profile_verified','session_peak_or_lower_bound',
              'over_cap_bytes','cache_watch','partial_requests','missing','probes','closure','hardware','shadow')}
    profile.update(reference_run=prior.get('packed16',{}).get('run'),
        prior_reproduced=bool(profile['profile_verified'] and not profile['arms']['baseline']['prior_answer_mismatch_or_missing']),
        previous=prior.get('packed16'),storage=report.get('k14_storage',{}),
        execution_events=[x for x in journal if x.get('stage','').startswith(('k15_','k16_','k17_','local_k14_stop','k11_error'))])
    save('profile',profile)
    save('cycle14',report.get('cycle14',{}))
    save('execution17',{k:report.get(k) for k in
            ('reference16','cycle15','paired16','compute16','codec16','queue16','blocks15','draft15')})
    with open('cpu-tokens.jsonl','w') as f:
        for x in raw:
            print(json.dumps(x,allow_nan=False),file=f)
    d=decide(report,profile,closure,evidence('first/cpu-decision.json'))
    save('decision',d)
    print('K17_FINAL',json.dumps(d,allow_nan=False))
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:
            print('## Kamara 1.7 Calibri on Kaggle CPU',file=f)
            print('\n**Target confirmed**',d['goal_met'],file=f)
            print('\n**Full evaluation verified**',d['verified'],file=f)
            print('\n**Observed peak in bytes**',d['peak_bytes'],file=f)
            print('\n### Short comparisons only\n',file=f)
            print('| Test | 1.6 tokens/s | 1.7 tokens/s | Ratio | Expert MB per step |',file=f)
            print('|---|---:|---:|---:|---:|',file=f)
            for key,v in d['sample_speeds'].items():
                print('|',key,'|',' | '.join(f'{x:.5f}' for x in v.values()),'|',file=f)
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
            print('| Test | First misses | All misses | Recurrent hits on misses | Previous route hits on misses |',file=f)
            print('|---|---:|---:|---:|---:|',file=f)
            for key,v in d['shadow17'].items():
                print('|',key,'|',v.get('first'),'|',v.get('misses'),'|',v.get('recurrent_misses_found'),
                      '|',v.get('last_misses_found'),'|',file=f)
    if not d['diagnostic_verified'] or (d['route']=='full' and not d['verified']):
        raise SystemExit('K17_INCOMPLETE_DIAGNOSTICS_SAVED')
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'],'a') as f:
            print('winner='+d['request_replay'],file=f)


if __name__=='__main__':
    main()
