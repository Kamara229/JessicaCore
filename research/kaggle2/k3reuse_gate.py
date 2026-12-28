"""Paired CPU comparison. All deltas are trial minus base in the stated units."""
import math
import re
import statistics


def reuse_gate(base, trial, suite):
    """Keep measured diagnostics independent of the answer and deployment gates."""
    cap = 16_000_000_000
    floor = dict(code=2, data=2, engineering=1, logic=0)
    extra_floor = dict(code=1, data=1, engineering=0, logic=0)
    ids = (['warmup', 'speed-1', 'speed-2', 'speed-3']
           + [f'cal-{d}-01' for d in floor] + [f'k38-{d}-02' for d in floor]
           + ['cal-code-02', 'cal-data-06', 'cal-engineering-02', 'cal-logic-02'])
    domains = [None]*4 + list(floor)*3
    limits = [32, 128, 128, 128, 224, 160, 160, 224, 224, 224, 224, 224, 160, 160, 160, 512]
    suite_ok = (len(suite) == len(ids) and
                all((t.get('id'), t.get('domain'), t.get('limit')) == spec
                    for t, spec in zip(suite, zip(ids, domains, limits))))

    def integer(x, minimum=1):
        return type(x) is int and x >= minimum

    def positive(x):
        return type(x) in (int, float) and x > 0 and math.isfinite(x)

    def difference(x, y):
        if x is None or y is None:
            return None
        return round(y-x, 6)

    def summarize(arm):
        rows = arm.get('rows') or []
        by_id = {r.get('id'): r for r in rows}
        measured = {}
        missing, invalid, truncated, failed, speed = [], [], [], [], []
        scores = [dict.fromkeys(floor, 0), dict.fromkeys(floor, 0)]
        for i, q in enumerate(ids):
            if q not in by_id:
                missing.append(q)
                continue
            row = by_id[q]
            mem = row.get('memory') or {}
            n, finish = row.get('tokens'), row.get('finish')
            tps, ms = row.get('decode_tps'), row.get('predicted_ms')
            ttft, wall = row.get('ttft_s'), row.get('wall_s')
            reads, faults = row.get('delta_read_bytes'), row.get('delta_major_faults')
            # Peak RSS includes the process high-water mark. Query deltas use
            # per-query samples, so a previous peak does not pollute later rows.
            rss = (row.get('peak_sampled_rss_kib'), row.get('p95_rss_kib'), mem.get('rss_kib'))
            cg = (row.get('peak_sampled_cgroup_bytes'), row.get('p95_cgroup_current_bytes'),
                  mem.get('cgroup_current_bytes'))
            hwm = mem.get('peak_rss_kib')
            timed = (integer(n) and n <= limits[i] and finish in ('length', 'stop')
                     and (finish != 'length' or n == limits[i]) and not row.get('error')
                     and all(positive(v) for v in (ttft, wall, ms, tps)) and ttft <= wall
                     and math.isclose(tps, 1000*n/ms))
            if 1 <= i <= 3 and timed and n == 128 and not row.get('failure'):
                speed.append(q)
            ok = (timed and isinstance(row.get('answer_sha256'), str)
                  and re.fullmatch('[0-9a-f]{64}', row['answer_sha256'])
                  and all(integer(v) for v in (*rss, *cg, hwm, row.get('samples')))
                  and integer(reads, 0) and integer(faults, 0)
                  and row.get('domain') == domains[i])
            if i >= 4:
                if finish != 'stop':
                    truncated.append(q)
                if type(row.get('correct')) is not bool:
                    ok = False
                if finish == 'stop' and row.get('correct') is True and not row.get('failure'):
                    scores[int(i >= 12)][domains[i]] += 1
            if row.get('failure') or row.get('error'):
                failed.append(q)
            if not ok:
                invalid.append(q)
            measured[q] = dict(tokens=n if integer(n) else None,
                               decode_tps=tps if positive(tps) else None,
                               ttft_s=ttft if positive(ttft) else None, wall_s=wall if positive(wall) else None,
                               read_bytes=reads if integer(reads, 0) else None,
                               major_faults=faults if integer(faults, 0) else None,
                               sampled_rss_bytes=max(rss)*1024 if all(map(integer, rss)) else None,
                               sampled_cgroup_bytes=max(cg) if all(map(integer, cg)) else None)

        def aggregate(values, op=max):
            values = list(values)
            return op(values) if values and None not in values else None

        # Never report a partial sum as the total. The speed distribution uses
        # only complete 128-token runs. Its denominator is explicit even on failure.
        def speed_stat(key, op):
            return aggregate((measured[q][key] for q in speed), op)

        def total(key, prompts):
            return aggregate((measured.get(q, {}).get(key) for q in prompts), sum)

        arm_peak = arm.get('peak_arm_cgroup_bytes')
        arm_peak = arm_peak if integer(arm_peak) else None
        def peak_counter(values, multiplier):
            values = list(values)
            return max(values)*multiplier if values and all(map(integer, values)) else None

        peak = peak_counter(((r.get('memory') or {}).get('peak_rss_kib') for r in rows), 1024)
        rss_peak = aggregate([peak] + [m['sampled_rss_bytes'] for m in measured.values()])
        cg_peak = aggregate([m['sampled_cgroup_bytes'] for m in measured.values()])
        technical = (arm.get('runtime_ok') is True and arm_peak is not None and not missing
                     and not invalid and [r.get('id') for r in rows] == ids and len(speed) == 3)
        summary = dict(technical=technical, missing=missing, invalid=invalid, failed=failed, truncated=truncated,
                       full_speed_count=len(speed), speed_tokens=[measured.get(q, {}).get('tokens') for q in ids[1:4]],
                       min_decode_tps=speed_stat('decode_tps', min),
                       median_decode_tps=speed_stat('decode_tps', statistics.median),
                       median_ttft_s=speed_stat('ttft_s', statistics.median), max_ttft_s=speed_stat('ttft_s', max),
                       median_wall_s=speed_stat('wall_s', statistics.median), max_wall_s=speed_stat('wall_s', max),
                       peak_rss_bytes=rss_peak, peak_sampled_cgroup_bytes=cg_peak, peak_arm_cgroup_bytes=arm_peak,
                       elapsed_s=arm.get('elapsed_s') if positive(arm.get('elapsed_s')) else None,
                       max_request_p95_rss_bytes=peak_counter((r.get('p95_rss_kib') for r in rows), 1024),
                       max_request_p95_cgroup_bytes=peak_counter((r.get('p95_cgroup_current_bytes') for r in rows), 1),
                       correct=scores[0], extra_correct=scores[1])
        # "all" is the three speed prompts and twelve controls. Include warmup
        # for the memory limit and output check, but report its IO separately.
        for prefix, prompts in [('speed', ids[1:4]), ('all', ids[1:])]:
            for field in ('read_bytes', 'major_faults', 'wall_s', 'tokens'):
                if prefix == 'speed' and field == 'tokens':
                    continue
                summary[prefix+'_'+field] = total(field, prompts)
        return summary, by_id, measured

    a, ref, x = summarize(base)
    b, alt, y = summarize(trial)
    delta = {k: difference(a[k], b[k]) for k in a
             if type(a[k]) in (int, float) or type(b[k]) in (int, float)}
    query_delta = {q: {k: difference(x[q][k], y[q][k]) for k in x[q]}
                   for q in ids if q in x and q in y}
    changed = [q for q in ids if q not in ref or q not in alt or
               any(ref[q].get(k) != alt[q].get(k) for k in ('answer_sha256', 'tokens', 'finish'))]
    losses = [q for q in ids[4:] if ref.get(q, {}).get('correct') and not alt.get(q, {}).get('correct')]
    technical = suite_ok and a['technical'] and b['technical']
    exact = technical and not changed
    quality = (exact and not losses and not a['failed'] and not b['failed']
               and not a['truncated'] and not b['truncated']
               and all(b['correct'][d] >= a['correct'][d] >= floor[d]
                       and b['extra_correct'][d] >= a['extra_correct'][d] >= extra_floor[d] for d in floor))
    rss = technical and b['peak_rss_bytes'] <= cap
    cgroup = technical and max(b['peak_arm_cgroup_bytes'], b['peak_sampled_cgroup_bytes']) <= cap
    speed = technical and b['min_decode_tps'] >= 10
    no_regression = technical and all(b[k] >= a[k] for k in ('min_decode_tps', 'median_decode_tps'))
    return dict(technical=technical, suite_ok=suite_ok, quality_passed=quality, exact=exact,
                changed=changed, losses=losses, speed_target=speed, no_regression=no_regression,
                memory_limit_bytes=cap, rss_target=rss, cgroup_target=cgroup, memory_target=rss and cgroup,
                speed_reads_reduced=technical and b['speed_read_bytes'] < a['speed_read_bytes'],
                goal_met=quality and speed and no_regression and rss and cgroup,
                base=a, trial=b, delta=delta, query_delta=query_delta)
