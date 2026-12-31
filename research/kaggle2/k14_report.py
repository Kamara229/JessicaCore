"""Persist partial evidence even if copy, server launch, or the benchmark fails."""
import hashlib
import json
import os
from pathlib import Path

from k11p_report import evidence, events, CAP
from k13_report import summarize


def fingerprint(rows):
    return hashlib.sha256(json.dumps([(x['id'],x.get('token_sha256'),x.get('answer_sha256'),
                                      x.get('tokens'),x.get('finish')) for x in rows]).encode()).hexdigest()


def decide(r, profile, closure, first=None):
    c = r.get('cycle14',{})
    gate = r.get('comparisons',{}).get('pool',{})
    replay = os.environ.get('K14_REPLAY','')
    selected = c.get('selected','')
    metrics = {}
    for key,mode in c.get('modes',{}).items():
        metrics[key] = {k:mode.get(k) for k in ('min_tps','median_tps','median_wall_s','median_ttft_s',
                            'read_MB_per_step','width','valid','eligible','exact','used','speed_passed')}
        metrics[key].update(answer_key=fingerprint(mode.get('rows',[])+mode.get('controls',[])))
    verified = bool(closure.get('verified') and closure.get('closed') and profile.get('profile_verified')
                    and gate.get('k14_complete') and selected and selected in metrics
                    and c.get('replay') == replay and not r.get('errors'))
    peak = profile.get('session_peak_or_lower_bound')
    memory = bool(peak and 0<peak<=CAP and gate.get('memory_target') and not r.get('k14_storage',{}).get('stop'))
    eligible = bool(verified and memory and closure.get('quality_passed') and gate.get('quality_passed')
                    and gate.get('k14_candidate') == selected and metrics[selected]['speed_passed'])
    machine = {k:r.get('profile_hardware',{}).get(k) for k in ('affinity_cpus','cpu.max','model')}
    setup = dict(machine=machine, placement=r.get('k14_storage',{}).get('strategy'),
                 dense=r.get('k14_storage',{}).get('dense'), suite=c.get('suite_sha256'),
                 cpu_mask=r.get('kernel_trial',{}).get('mask'))
    repeat = bool(eligible and replay and first and first['request_replay']==replay==selected and
                  first['setup']==setup and all(first['modes'][k]['answer_key']==metrics[k]['answer_key'] and
                  first['modes'][k]['width']==metrics[k]['width'] for k in ('A',replay)))
    goal = bool(repeat and min(metrics[replay]['min_tps'],first['modes'][replay]['min_tps'])>=10)
    return dict(run_id=os.environ.get('GITHUB_RUN_ID'),sha=os.environ.get('GITHUB_SHA'),
            closed=bool(closure.get('closed')),verified=verified,pass_memory=memory,peak_bytes=peak,
            storage_stop=r.get('k14_storage',{}).get('stop'),setup=setup,replay=replay,selected=selected,
            modes=metrics, scores=c.get('scores'),regressions=c.get('regressions'),changed=c.get('changed'),
            quality_passed=bool(verified and closure.get('quality_passed')),request_replay=selected if eligible and not replay else '',
            reproduced=repeat,goal_met=goal,promotion=False)


def save(name, value):
    Path('cpu-'+name+'.json').write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def main():
    r, prior, closure = map(evidence, ('cpu-report.json','cpu-prior.json','cpu-closure.json'))
    journal = list(events())
    profile, raw = summarize(r,prior,closure,journal)
    # Only borrow the baseline interval reconciler from 1.3, not its 1.2 delta.
    profile = {k:profile[k] for k in ('arms','stages','profile_verified','session_peak_or_lower_bound',
                'over_cap_bytes','cache_watch','partial_requests','missing','probes','closure','hardware','shadow')}
    profile.update(reference_run=prior.get('run'),scope='1.4 OFF baseline. Additional modes in cpu-cycle14.json.',
                   prior_reproduced=bool(profile['profile_verified'] and not profile['arms']['baseline']['prior_answer_mismatch_or_missing']))
    profile['storage'] = r.get('k14_storage',{})
    profile['stop_events'] = [x for x in journal if x.get('stage') in ('local_k14_stop','k14_cycle_error',
                              'k11_error','ram_exception','k3large_error','local_k14_pressure')]
    save('profile',profile)
    save('cycle14',r.get('cycle14',{}))
    with open('cpu-tokens.jsonl','w') as f:
        for row in raw:
            print(json.dumps(row,allow_nan=False),file=f)
    decision = decide(r,profile,closure,evidence('first/cpu-decision.json'))
    save('decision',decision)
    print('K14_FINAL',json.dumps(decision,allow_nan=False))
    if not decision['verified']:
        raise SystemExit('K14_INCOMPLETE_DIAGNOSTICS_SAVED')
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'],'a') as f:
            print('winner='+decision['request_replay'],file=f)


if __name__=='__main__':
    main()
