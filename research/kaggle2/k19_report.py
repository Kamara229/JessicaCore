"""Reconcile local expert placement, the fixed OFF workload and the paired replay."""
import json
import math
import os
from statistics import median

from k3lean_compare import CONTROLS, FIELDS, IDS, REFERENCE, SPEED
from k11p_report import CAP, evidence, events
from k13_report import summarize
from k14_cycle import k14_control_diff, k14_same, k14_speed_stats
from k14_report import save
from k16_report import decide as previous_decision
from k19_prepare import NAME


def baseline(r, profile, journal=()):
    """The journal can show progress on an interrupted job. Only raw traces prove timing."""
    rows = {x['id']:x for x in journal if x.get('stage') == 'ram_result'
            and x.get('variant') == 'baseline' and x.get('id') in IDS}
    arms = r.get('arms', [])
    for arm in arms:
        if arm.get('variant') == 'baseline':
            rows.update({x['id']:x for x in arm.get('rows', [])})
    sample = next((x for x in journal if x.get('stage')=='k19_long_sample' and x.get('scored') is False), {})
    partial = {x.get('id'):x for x in sample.get('timings', [])}
    rates = {}
    for key in SPEED:
        x = rows.get(key, partial.get(key, {}))
        ms = x.get('predicted_ms')
        if (x.get('tokens') == 128 and x.get('finish') == 'length' and not x.get('failure')
                and not x.get('error') and type(ms) in (int, float) and math.isfinite(ms) and ms > 0):
            rates[key] = 127000 / ms
    controls = [k for k in CONTROLS if k in rows and rows[k].get('finish') == 'stop'
                and not rows[k].get('failure') and not rows[k].get('error')
                and type(rows[k].get('correct')) is bool]
    changed = [k for k in IDS if k in rows and tuple(rows[k].get(f) for f in FIELDS) != REFERENCE[k]]
    a = profile.get('arms', {}).get('baseline', {})
    timed = bool(len(rates) == 3 and all(q in rows for q in SPEED) and a.get('budget') and not a.get('invalid')
                 and (a.get('min_interval_tps') or 0) > 0)
    return dict(server_tps=rates, server_min_tps=min(rates.values()) if len(rates)==3 else None,
                server_median_tps=median(rates.values()) if len(rates)==3 else None,
                legacy_median_128_tps=median(rates.values())*128/127 if len(rates)==3 else None,
                timing_381=timed, min_interval_tps=a.get('min_interval_tps'),
                controls_observed=len(controls), controls_reported=sample.get('controls'),
                correct_total=sum(rows[k]['correct'] for k in controls),
                regressions=[k for k in controls if REFERENCE[k][5] and not rows[k]['correct']],
                changed=changed, missing=[k for k in IDS if k not in rows],
                exact=not changed and len(arms)==1 and arms[0].get('variant')=='baseline'
                and [x.get('id') for x in arms[0].get('rows', [])] == IDS and len(controls)==12)


def paired(r):
    """Recompute speed, 30-control parity and exact repeat of the three baseline outputs."""
    cycle = r.get('cycle14', {})
    key = cycle.get('selected', '')
    modes = cycle.get('modes', {})
    base, trial = modes.get('A', {}), modes.get(key, {})
    a, b = base.get('controls', []), trial.get('controls', [])
    ref = base.get('rows', [])
    rows = r['arms'][0]['rows'] if r.get('arms') else []
    if (key not in ('B','C','D','E') or len(rows)!=16 or len(ref)!=3 or len(a)!=30 or len(b)!=30
            or a[:12]!=rows[4:] or a[12:18]!=r.get('extra_controls', {}).get('candidate')):
        return False
    for mode, arm in (('A', base), (key, trial)):
        stats = k14_speed_stats(arm.get('rows', []), ref, mode)
        if not stats['valid'] or not stats['exact'] or any(arm.get(k)!=v for k,v in stats.items()):
            return False
    diff = k14_control_diff(a, b, [x['id'] for x in a])
    return bool(diff['control_parity'] and not diff['regressions']
                and all(cycle.get(k)==v for k,v in diff.items())
                and all(k14_same(x,y) for x,y in zip(ref,rows[1:4]))
                and cycle.get('complete') and cycle.get('quality_passed') and cycle.get('baseline_repeat'))


def replay_source(first, placement):
    replay = os.environ.get('K14_REPLAY', '')
    if (not first or replay not in ('B','C','D','E') or first.get('replay')!=''
            or first.get('request_replay')!=replay or first.get('selected')!=replay
            or first.get('run_id')!=os.environ.get('GITHUB_RUN_ID')
            or first.get('sha')!=os.environ.get('GITHUB_SHA')
            or not all(first.get(k) for k in ('verified','closed','quality_passed','pass_memory',
                       'local_experts','pair_exact','paired_exact','diagnostic_verified','setup'))
            or not 0 < (first.get('peak_bytes') or 0) <= CAP
            or any(first.get('placement19',{}).get(k)!=placement.get(k) for k in ('dense','moe','ple'))
            or not all(first.get('modes',{}).get(k,{}).get('answer_key') and
                       'width' in first['modes'][k] and (first['modes'][k].get('min_tps') or 0)>0
                       for k in ('A',replay))):
        return None
    return first


def decide(r, profile, closure, first=None, journal=()):
    placement = r.get('placement19', {})
    first = replay_source(first, placement)
    d = previous_decision(r, profile, closure, first)
    local = r.get('local_copy', {})
    out = r.get('cycle15', {})
    final = out.get('final', {})
    bank, ple = final.get('victim17', {}), final.get('ple17', {})
    codecs = {x.get('format'):x.get('calibri', {}) for x in r.get('codec16', {}).get('rows', [])}
    probes = [arm.get(k, {}) for arm in (out, r.get('reference16', {}))
              for k in ('cold', 'warm', 'suffix')]
    probes += out.get('controls16', []) + r.get('reference16', {}).get('controls16', [])
    diagnostic = bool(d['diagnostic_verified'] and r.get('experiment')==NAME
                      and bank.get('verified') and ple.get('verified') and ple.get('checked')==32
                      and len(codecs)==3 and all(v.get('records')==12 for v in codecs.values())
                      and len(probes)==10 and all(x and 'predict17' not in x and 'core18' not in x
                      and 'compute18' not in x for x in probes+[final]))
    tmp = bool(local.get('verified') and local.get('moe_volume')==placement.get('moe')=='tmp'
               and placement.get('selected') and placement.get('attempted')
               and (placement.get('probe') or {}).get('verified'))
    session = r.get('session_cgroup', {})
    kernel, observed = session.get('kernel_peak_bytes') or 0, session.get('peak_bytes') or 0
    memory = bool(d['pass_memory'] and r.get('session_under_16gb') and session.get('includes_setup')
                  and session.get('missing')==0 and (session.get('samples') or 0)>0
                  and min(kernel, observed)>0 and max(kernel, observed)==r.get('session_peak_bytes')
                  ==d['peak_bytes']<=CAP)
    gate = r.get('comparisons', {}).get('pool', {})
    b = baseline(r, profile, journal)
    verified = bool(d['verified'] and diagnostic and b['timing_381'] and r.get('verified')
                    and gate.get('technical') and gate.get('timing_complete')
                    and gate.get('server_min_tps')==b['server_min_tps']
                    and gate.get('server_median_tps')==b['server_median_tps'])
    match = paired(r)
    quality = bool(verified and d['quality_passed'] and b['exact'] and match and closure.get('extra_reference')
                   and gate.get('paired_controls')==12 and gate.get('exact') and gate.get('quality_passed')
                   and gate.get('extra_paired') and gate.get('extra_changed')==[] and gate.get('regressions')==[])
    eligible = quality and memory and tmp
    d.update(placement19=placement, local_experts=tmp, victim17=bank, ple17=ple, calibri17=codecs,
             pressure_step=r.get('k14_storage', {}).get('pressure_stage'), diagnostic_verified=diagnostic,
             verified=verified, pass_memory=memory, quality_passed=quality, paired_exact=match,
             baseline19=b, baseline_125_reached=bool(eligible and b['server_median_tps']>=1.25))
    if not eligible:
        d.update(request_replay='', storage_pass=False)
    if not eligible or not first or first.get('config16')!=d['config16']:
        d.update(goal_met=False, reproduced=False, storage_reproduced=False, confirmed_mode='')
    return d


def summary(f, d):
    def fmt(value):
        return '—' if value is None else f'{value:.5f}'

    place = d['placement19']
    print('## Kamara 1.9 CPU', file=f)
    print('\n**10 tokens/s confirmed on replay**', d['goal_met'], file=f)
    print('\nRoute', d['route'], '· diagnostic verified', d['diagnostic_verified'],
          '· full evaluation verified', d['verified'], file=f)
    print('\nObserved cgroup peak in bytes', d['peak_bytes'] or 'unavailable',
          '· full memory gate', d['pass_memory'] if d['verified'] else 'unconfirmed',
          '· full quality gate', d['quality_passed'] if d['verified'] else 'unconfirmed', file=f)
    print('\nExpert storage', place.get('moe', 'unknown'), '·', place.get('reason', 'unavailable'),
          '· local placement verified', d['local_experts'], file=f)
    probe = place.get('probe')
    if probe:
        print('\nSame-offset read probe, input and local milliseconds',
              fmt(probe['source_ns']/1e6), 'and', fmt(probe['tmp_ns']/1e6), file=f)
    print('\n### Short diagnostics only, tokens/s\n', file=f)
    print('| Request | 1.8 archive | 1.9 reference | 1.9 candidate |', file=f)
    print('|---|---:|---:|---:|', file=f)
    for key, label in [('cold','First request'),('warm','Repeated request'),('suffix','Eight new positions')]:
        pair = d['sample_speeds'].get(key, {})
        print('|', label, '|', fmt(d['previous18'].get('speeds', {}).get(key)), '|',
              fmt(pair.get('reference')), '|', fmt(pair.get('candidate')), '|', file=f)
    print('\nExpert I/O per new position was', fmt(d['previous18'].get('suffix_io_ms')), 'ms in 1.8 and',
          fmt(d['suffix_io_ms']), 'ms in 1.9.', file=f)
    b = d['baseline19']
    if d['route']=='diagnostic_only' and not b['server_tps']:
        print('\nThe short screen stopped the run before 3×128 and the paired controls. No replay requested.', file=f)
        return
    print('\n### Fixed OFF workload', '(partial observations)' if not d['verified'] else '', file=f)
    print('\nCompleted 128-token outputs', len(b['server_tps']), '/ 3 · 381 intervals reconciled',
          b['timing_381'], '· exact baseline including 12 controls', b['exact'], file=f)
    print('\n| Speed 1 | Speed 2 | Speed 3 | Minimum | Median | Legacy median |', file=f)
    print('|---:|---:|---:|---:|---:|---:|', file=f)
    values = [b['server_tps'].get(k) for k in SPEED]+[b['server_min_tps'],b['server_median_tps'],b['legacy_median_128_tps']]
    print('|', ' | '.join(map(fmt, values)), '|', file=f)
    print('\nRates use 127 post-first-token intervals per server decode time. The legacy median counts 128 tokens.',
          'Local baseline at 1.25 tokens/s with quality and memory checks', d['baseline_125_reached'], file=f)
    if b['controls_observed']:
        print('\nControls correct', b['correct_total'], '/', b['controls_observed'], 'observed of 12 · regressions',
              len(b['regressions']), file=f)
    else:
        print('\nNo control scores available. Control count reported by the runner',
              b['controls_reported'] if b['controls_reported'] is not None else 'unknown', file=f)
    print('\nPaired 30-control parity and repeated speed outputs', d['paired_exact'], file=f)
    if d['scores']:
        print('\nCorrect answers by group (12, 6, 6, 6), reference and candidate', d['scores'], file=f)
    if d['modes']:
        print('\n### Paired speed runs, tokens/s\n', file=f)
        print('| Mode | Minimum | Median | Exact outputs |', file=f)
        print('|---|---:|---:|---|', file=f)
        for key, item in d['modes'].items():
            print('|', key, '|', fmt(item['min_tps']), '|', fmt(item['median_tps']), '|', item['exact'], '|', file=f)
    print('\nRequested replay', d['request_replay'] or 'none', '· confirmed mode', d['confirmed_mode'] or 'none', file=f)


def main():
    report, prior, closure = map(evidence, ('cpu-report.json','cpu-prior.json','cpu-closure.json'))
    journal = list(events())
    profile, raw = summarize(report, prior, closure, journal)
    profile = {k:profile[k] for k in ('arms','stages','profile_verified','session_peak_or_lower_bound',
               'over_cap_bytes','cache_watch','partial_requests','missing','probes','closure','hardware',
               'server_min_tps','server_median_tps','rates')}
    previous = prior.get('local18', {})
    profile.update(reference_run=previous.get('run'), previous=previous, storage=report.get('k14_storage', {}),
                   prior_reproduced=bool(profile['profile_verified'] and
                                         not profile['arms']['baseline']['prior_answer_mismatch_or_missing']),
                   execution_events=[x for x in journal if x.get('stage','').startswith(
                       ('k15_','k16_','k17_','k19_','local_k19','local_k14_stop','k11_error','k14_cycle_error'))])
    save('profile', profile)
    save('cycle14', report.get('cycle14', {}))
    save('execution19', {k:report.get(k) for k in ('placement19','reference16','cycle15','paired16',
                        'compute16','codec16','queue16','blocks15','draft15')})
    with open('cpu-tokens.jsonl','w') as f:
        for row in raw:
            print(json.dumps(row, allow_nan=False), file=f)
    d = decide(report, profile, closure, evidence('first/cpu-decision.json'), journal)
    suffix = report.get('paired16', {}).get('speeds', {}).get('suffix', {})
    d.update(previous18=previous, suffix_io_ms=suffix.get('parts_ms', {}).get('io_path'))
    save('decision', d)
    print('K19_FINAL', json.dumps(d, allow_nan=False))
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:
            summary(f, d)
    if not d['diagnostic_verified'] or (d['route']=='full' and not d['verified']):
        raise SystemExit('K19_INCOMPLETE_DIAGNOSTICS_SAVED')
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'],'a') as f:
            print('winner='+d['request_replay'], file=f)


if __name__ == '__main__':
    main()
