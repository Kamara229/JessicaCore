"""Reconcile K16 timing and read evidence independently of benchmark success."""
import json
import os
from pathlib import Path

from k11p_report import evidence,events
from k13_report import summarize
from k14_report import save
from k15_report import decide as previous_decision


def decide(r,profile,closure,first=None):
    decision=previous_decision(r,profile,closure,first)
    trial=r.get('cycle15',{}).get('final',{})
    cpu=r.get('compute16',{})
    pair=r.get('paired16',{})
    q=r.get('queue16',{})
    layout=trial.get('layout16',{})
    gather=trial.get('gather16',{})
    tiles=trial.get('tile16',{})
    configuration=dict(used=tiles.get('used_mask'),requested=cpu.get('mask'),
                gather=gather.get('workers'),workers=layout.get('workers'),format=layout.get('on'))
    decision.update(config16=configuration,pair_exact=bool(pair.get('exact')),
        sample_speeds={k:{field:v.get(field) for field in ('reference','candidate','ratio','expert_MB')}
                       for k,v in pair.get('speeds',{}).items()},
        codec_sample=r.get('codec16',{}).get('summary',{}),
        session_observed_under_cap=bool(r.get('session_under_16gb')),
        queue_verified=q.get('verified'),layout16=layout,tiles=tiles,gather16=gather)
    if not (pair.get('exact') and decision['diagnostic_verified'] and layout.get('verified')
            and tiles.get('checked_mask')==7 and configuration['used']==configuration['requested']):
        decision.update(diagnostic_verified=False,verified=False,goal_met=False,quality_passed=False,
                        request_replay='',reproduced=False,confirmed_mode='')
    if not first or first.get('config16')!=configuration or not first.get('pair_exact'):
        decision.update(goal_met=False,reproduced=False,confirmed_mode='')
        if 'storage_reproduced' in decision:
            decision.update(storage_reproduced=False)
    return decision


def main():
    report,prior,closure=map(evidence,('cpu-report.json','cpu-prior.json','cpu-closure.json'))
    journal=list(events())
    profile,raw=summarize(report,prior,closure,journal)
    profile={k:profile[k] for k in ('arms','stages','profile_verified','session_peak_or_lower_bound',
              'over_cap_bytes','cache_watch','partial_requests','missing','probes','closure','hardware','shadow')}
    profile.update(reference_run=prior.get('resident15',{}).get('run'),
        prior_reproduced=bool(profile['profile_verified'] and not profile['arms']['baseline']['prior_answer_mismatch_or_missing']),
        previous=prior.get('resident15'),storage=report.get('k14_storage',{}),
        execution_events=[x for x in journal if x.get('stage','').startswith(('k15_','k16_','local_k14_stop','k11_error'))])
    save('profile',profile)
    save('cycle14',report.get('cycle14',{}))
    save('execution16',{k:report.get(k) for k in
            ('reference16','cycle15','paired16','compute16','codec16','queue16','blocks15','draft15')})
    with open('cpu-tokens.jsonl','w') as f:
        for x in raw:
            print(json.dumps(x,allow_nan=False),file=f)
    d=decide(report,profile,closure,evidence('first/cpu-decision.json'))
    save('decision',d)
    print('K16_FINAL',json.dumps(d,allow_nan=False))
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:
            print('## Kamara 1.6 on Kaggle CPU',file=f)
            print('\n**Target confirmed**',d['goal_met'],file=f)
            print('\n**Full evaluation verified**',d['verified'],file=f)
            print('\n**Observed peak in bytes**',d['peak_bytes'],file=f)
            print('\n### Short comparisons only\n',file=f)
            print('| Test | 1.5 tokens/s | 1.6 tokens/s | Ratio | Expert MB per step |',file=f)
            print('|---|---:|---:|---:|---:|',file=f)
            for key,v in d['sample_speeds'].items():
                print('|',key,'|',' | '.join(f'{x:.5f}' for x in v.values()),'|',file=f)
            print('\n### Held-out lossless coding study\n',file=f)
            print('| Layout | Bytes saved | Aligned bytes saved | CPU ms per record |',file=f)
            print('|---|---:|---:|---:|',file=f)
            for key,v in d['codec_sample'].items():
                print(f"| {key} | {v['storage_saving']:.2%} | {v['read_saving']:.2%} | {v['decode_ms_per_record']:.4f} |",file=f)
    if not d['diagnostic_verified'] or (d['route']=='full' and not d['verified']):
        raise SystemExit('K16_INCOMPLETE_DIAGNOSTICS_SAVED')
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'],'a') as f:
            print('winner='+d['request_replay'],file=f)


if __name__=='__main__':
    main()
