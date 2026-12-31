"""Persist partial evidence even if copy, server launch, or the benchmark fails."""
import json
import os
from pathlib import Path

from k11p_report import evidence, events
from k13_report import summarize
from k14_report import decide as paired_decision, save


def decide(r, profile, closure, first=None):
    decision = paired_decision(r,profile,closure,first)
    short = r.get('cycle15',{})
    valid = bool(closure.get('diagnostic_verified') and closure.get('closed') and
                 short.get('complete') and short.get('route')==closure.get('route'))
    decision.update(diagnostic_verified=valid,route=short.get('route','incomplete'),
                    diagnostic=short.get('assessment',{}),
                    rollback_verified=short.get('rollback',{}).get('verified',False),
                    confirmed_mode='')
    if not valid or short['route']!='full':
        decision.update(goal_met=False,verified=False,quality_passed=False,request_replay='',
                        reproduced=False,pass_memory=False)
        return decision
    policy = short.get('policy',{})
    access = {k:policy.get(k) for k in ('mode','admit')}
    decision['access'] = access
    decision['screen_passed'] = valid
    verified = bool(decision['verified'] and decision['screen_passed'] and profile['prior_reproduced']
                    and r.get('cpu_only') and r.get('modules_unchanged') and r.get('source_unchanged')
                    and r.get('session_cgroup',{}).get('kernel_peak_bytes')
                    and all(closure.get(k) for k in ('closed','kernel_closed','cancel_accepted')))
    if not verified:
        decision.update(verified=False,quality_passed=False,request_replay='')
    if not verified or not first or first.get('access')!=access:
        decision.update(reproduced=False,goal_met=False)
    # Storage alone can make the original compute arm the winner. Keep
    # the same independent comparator for the replay and its 30 controls.
    base = decision['modes'].get('A',{})
    comparator = decision['selected']
    gate = r.get('comparisons',{}).get('pool',{})
    storage_pass = bool(verified and decision['pass_memory'] and decision['quality_passed']
                        and gate.get('quality_passed') and gate.get('exact') and base.get('eligible')
                        and comparator and (base.get('min_tps') or 0)>=10
                        and (gate.get('server_min_tps') or 0)>=10
                        and (profile['arms']['baseline'].get('min_interval_tps') or 0)>=10)
    decision['storage_pass'] = storage_pass
    if storage_pass and not decision['replay']:
        decision['request_replay'] = comparator
    if (storage_pass and first and decision['replay']==first['request_replay']==comparator
            and first.get('storage_pass') and first.get('access')==access
            and first['setup']==decision['setup'] and all(
                first['modes'][key][field]==decision['modes'][key][field]
                for key in ('A',comparator) for field in ('answer_key','width'))):
        decision.update(storage_reproduced=True,goal_met=True)
    decision['confirmed_mode'] = ('A' if decision.get('storage_reproduced') else
                                  comparator if decision['goal_met'] else '')
    # A speculative candidate also needs exact draft acceptance and correction.
    selected=decision['confirmed_mode'] or decision['selected']
    info=decision['modes'].get(selected,{})
    if info.get('width') and not (decision['rollback_verified'] and r['draft15']['verified']
            and short['natural']['exact'] and info['width']==r['draft15']['width']
            and info['width'] in short['assessment']['exact_widths']):
        decision.update(request_replay='',goal_met=False,reproduced=False,confirmed_mode='')
    return decision


def main():
    r, prior, closure = map(evidence, ('cpu-report.json','cpu-prior.json','cpu-closure.json'))
    journal = list(events())
    profile, raw = summarize(r,prior,closure,journal)
    # Only borrow the baseline interval reconciler from 1.3, not its 1.2 delta.
    profile = {k:profile[k] for k in ('arms','stages','profile_verified','session_peak_or_lower_bound',
                'over_cap_bytes','cache_watch','partial_requests','missing','probes','closure','hardware','shadow')}
    profile.update(reference_run=prior.get('run'),scope='1.5 OFF baseline. Additional modes in cpu-cycle14.json.',
                   prior_reproduced=bool(profile['profile_verified'] and not profile['arms']['baseline']['prior_answer_mismatch_or_missing']))
    profile['storage'] = r.get('k14_storage',{})
    profile['stop_events'] = [x for x in journal if x.get('stage') in ('local_k14_stop','k14_cycle_error',
                              'k11_error','ram_exception','k3large_error','local_k14_pressure')]
    profile.update(placement=r.get('k141_placement'),previous=prior.get('last_screen'),
                   short_events=[x for x in journal if x.get('stage') in
                      ('k141_short','k141_screen_done','local_k141_selected','local_k141_plan')])
    profile['execution_events']=[x for x in journal if x.get('stage','').startswith('k15_')]
    save('resident',{k:r.get(k) for k in ('cycle15','blocks15','draft15')})
    save('profile',profile)
    save('cycle14',r.get('cycle14',{}))
    with open('cpu-tokens.jsonl','w') as f:
        for row in raw:
            print(json.dumps(row,allow_nan=False),file=f)
    decision = decide(r,profile,closure,evidence('first/cpu-decision.json'))
    save('decision',decision)
    print('K15_FINAL',json.dumps(decision,allow_nan=False))
    if not decision['diagnostic_verified'] or (decision['route']=='full' and not decision['verified']):
        raise SystemExit('K15_INCOMPLETE_DIAGNOSTICS_SAVED')
    print('K15_VERDICT', 'confirmed' if decision['goal_met'] else 'target unconfirmed')
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:
            print('## Kamara 1.5 CPU',file=f)
            print('\n**Target confirmed**',decision['goal_met'],file=f)
            print('\n**Full suite verified**',decision['verified'],file=f)
            print('\n**Peak session bytes**',decision['peak_bytes'],file=f)
            print('\n### Short diagnostic only\n',file=f)
            print('| Test | Tokens/s |\n|---|---:|',file=f)
            for name,key in [('First request','cold_tps'),('Repeated request','warm_tps'),
                             ('New continuation','new_suffix_tps')]:
                print('|',name,'|',round(decision['diagnostic'][key],5),'|',file=f)
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'],'a') as f:
            print('winner='+decision['request_replay'],file=f)


if __name__=='__main__':
    main()
