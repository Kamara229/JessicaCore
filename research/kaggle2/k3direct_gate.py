"""Strict full-model gates, evaluated before final shard and session checks."""
import math
import re
import statistics


def direct_gate(base, trial, suite, paired):
    # Decimal GB. cgroup.current includes file cache and overlaps process RSS.
    cap = 16_000_000_000
    floor = dict(code=2, data=2, engineering=1, logic=0)
    result = dict(technical=False, quality_passed=False, memory_target=False,
                  speed_target=False, goal_met=False, memory_limit_bytes=cap,
                  baseline_floor=floor)
    expected = (['warmup', 'speed-1', 'speed-2', 'speed-3']
                + [f'cal-{d}-01' for d in floor] + [f'k38-{d}-02' for d in floor]
                + ['cal-code-02', 'cal-data-06', 'cal-engineering-02', 'cal-logic-02'])
    if (not paired.get('paired') or [t.get('id') for t in suite] != expected
            or [t.get('domain') for t in suite[4:]] != list(floor)*3
            or any([r.get('id') for r in arm.get('rows', [])] != expected
                   for arm in (base, trial))):
        return dict(result, reason='incomplete_or_unpaired_suite')

    def positive(x):
        return type(x) in (float, int) and math.isfinite(x) and x > 0

    def summarize(arm):
        rows = arm['rows']
        speed = rows[1:4]
        for i, (row, task) in enumerate(zip(rows, suite)):
            n = row['tokens']
            if (type(n) is not int or not 0 < n <= task['limit']
                    or row['finish'] not in ('stop', 'length')
                    or (row['finish'] == 'length' and n != task['limit'])
                    or row.get('failure') or row.get('error')
                    or not re.fullmatch('[0-9a-f]{64}', row['answer_sha256'])
                    or not all(positive(row[k]) for k in ('ttft_s', 'wall_s', 'predicted_ms', 'decode_tps'))
                    or row['ttft_s'] > row['wall_s']
                    or not math.isclose(row['decode_tps'], 1000*n/row['predicted_ms'])
                    or (1 <= i <= 3 and n != 128)
                    or (i >= 4 and (row['finish'] != 'stop' or row['domain'] != task['domain']
                                    or type(row['correct']) is not bool))):
                raise ValueError('invalid_result')
            memory = row['memory']
            counts = (row['samples'], row['peak_sampled_cgroup_bytes'], row['peak_sampled_rss_kib'],
                      row['p95_rss_kib'], row['p95_cgroup_current_bytes'], memory['peak_rss_kib'],
                      memory['rss_kib'], memory['cgroup_current_bytes'])
            if not all(type(v) is int and v > 0 for v in counts):
                raise ValueError('missing_counters')

        def maximum(key):
            return max(row[key] for row in rows)

        def median(key):
            return statistics.median(row[key] for row in speed)

        return dict(min_decode_tps=min(row['decode_tps'] for row in speed),
                    median_decode_tps=median('decode_tps'), median_ttft_s=median('ttft_s'),
                    max_ttft_s=max(row['ttft_s'] for row in speed), median_wall_s=median('wall_s'),
                    peak_rss_bytes=1024*max(maximum('peak_sampled_rss_kib'), maximum('p95_rss_kib'),
                        max(max(row['memory']['peak_rss_kib'], row['memory']['rss_kib']) for row in rows)),
                    peak_sampled_cgroup_bytes=max(maximum('peak_sampled_cgroup_bytes'),
                        maximum('p95_cgroup_current_bytes'), max(row['memory']['cgroup_current_bytes'] for row in rows)),
                    max_request_p95_rss_bytes=1024*maximum('p95_rss_kib'),
                    max_request_p95_cgroup_bytes=maximum('p95_cgroup_current_bytes'),
                    correct={d: sum(r['correct'] for r in rows[4:12] if r['domain'] == d) for d in floor},
                    extra_correct={r['domain']: int(r['correct']) for r in rows[12:]})

    try:
        a, b = summarize(base), summarize(trial)
    except (KeyError, TypeError, ValueError, OverflowError) as err:
        return dict(result, reason='invalid_measurement', detail=str(err)[:100])
    technical = (paired.get('technical') is True and base.get('runtime_ok') is True
                 and trial.get('runtime_ok') is True)
    changed = [x['id'] for x, y in zip(base['rows'], trial['rows'])
               if any(x.get(k) != y.get(k) for k in ('answer_sha256', 'tokens', 'finish'))]
    losses = [x['id'] for x, y in zip(base['rows'][4:], trial['rows'][4:])
              if x['correct'] and not y['correct']]
    quality = (technical and paired.get('quality_passed') is True and not changed and not losses
               and all(b['correct'][d] >= a['correct'][d] >= floor[d] for d in floor)
               and all(b['extra_correct'][d] >= a['extra_correct'][d] for d in floor))
    rss = technical and b['peak_rss_bytes'] <= cap
    cgroup = technical and b['peak_sampled_cgroup_bytes'] <= cap
    speed = technical and b['min_decode_tps'] >= 10
    no_regression = technical and all(b[k] >= a[k] for k in ('min_decode_tps', 'median_decode_tps'))
    return dict(result, technical=technical, quality_passed=quality, memory_target=rss and cgroup,
                rss_target=rss, cgroup_target=cgroup, exact=not changed, losses=losses, changed=changed,
                speed_target=speed, no_regression=no_regression, base=a, trial=b,
                goal_met=quality and rss and cgroup and speed and no_regression)
