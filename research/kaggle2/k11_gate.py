"""Kamara 1.1. Replay the same paired measurement gate in Kaggle and on the host."""


def k11_gate(r, suite, stream_gate, reference):
    import hashlib
    import json
    import math

    ids = [task['id'] for task in suite]
    speed, controls = ids[1:4], ids[4:]
    domains = ('code', 'data', 'engineering', 'logic')
    session = r.get('session_cgroup') or {}
    arms = r.get('arms') or []
    checks = r.get('disk_checks') or []
    source = r.get('local_copy') or {}
    sizes = [x.get('bytes') for x in r.get('manifest') or []] + [8_320_040_728]
    digest = hashlib.sha256(json.dumps(suite, sort_keys=True).encode()).hexdigest()
    intact = (r.get('cpu_only') is True and r.get('promotion') is False and r.get('errors') == []
              and all(r.get(k) is True for k in ('shards_ok', 'modules_unchanged', 'source_unchanged',
                                                   'local_removed'))
              and source.get('verified') is True and r.get('ple_rebuilt') is False
              and r.get('source_ple_loaded') is False
              and r.get('ple_sha256') == 'a4f89e182f93fdd5ef30309d7ab4e0ffb11238a0bebd0c44e3b34edd7e38b061'
              and len(sizes) == 4 and all(type(n) is int and n > 0 for n in sizes)
              and sum(sizes) == source.get('bytes') == r.get('module_bytes')
              and [x.get('bytes') for x in checks] == sizes * 2)
    dev = (r.get('training') or {}).get('dev_passed') is True
    historical_ok = (set(reference) == set(ids) and len(controls) == 12
                     and sum(reference[q][5] is True for q in controls) == 7)

    def summarize(index, variant):
        arm = arms[index] if index < len(arms) else {}
        rows = {row['id']: row for row in arm.get('rows', [])}
        # Reuse the instrumentation checks. Legacy exactness and the historical
        # minimum length of the logic answer are deliberately not quality criteria.
        gate = stream_gate(arm, suite, session)
        stats = dict(gate['trial'])
        hist, changed, peak, invalid = [0]*5, 0, 0., []
        for q, row in rows.items():
            rec = row.get('recurrence') or {}
            h, n, p = rec.get('hist'), rec.get('changed'), rec.get('peak_relative')
            if not (isinstance(h, list) and len(h) == 5 and all(type(x) is int and x >= 0 for x in h)
                    and type(row.get('tokens')) is int and sum(h) >= max(1, row['tokens']-1)
                    and type(n) is int and 0 <= n <= sum(h[1:])
                    and type(p) in (int, float) and math.isfinite(p) and 0 <= p <= .0201
                    and (index or (n == 0 and sum(h[1:]) == 0 and p == 0))):
                invalid.append(q)
                continue
            hist = [x+y for x, y in zip(hist, h)]
            changed += n
            peak = max(peak, p)
        mapped = arm.get('local_mapped') or {}
        runtime = (arm.get('label') == 'pool' and arm.get('variant') == variant
                   and arm.get('archive_only') is True and len(mapped) == 3 and all(mapped.values())
                   and (arm.get('local_io') or {}).get('calls', 0) > 0)
        full = stats['full_speed_count'] == 3 and all(
            rows[q]['tokens'] == 128 and rows[q]['finish'] == 'length' for q in speed)
        if not full:
            for field in ('min_decode_tps', 'median_decode_tps', 'median_ttft_s', 'max_ttft_s'):
                stats[field] = None
        complete = not stats['truncated'] and not stats['failed'] and all(
            q in rows and rows[q].get('finish') == 'stop' for q in controls)
        scores = {}
        for domain in domains:
            group = [rows[q] for q in controls if q in rows and rows[q].get('domain') == domain]
            scores[domain] = dict(attempted=len(group), correct=sum(
                row.get('finish') == 'stop' and not row.get('failure') and row.get('correct') is True
                for row in group))
        stats.update(technical=bool(gate['technical'] and full and runtime and not invalid
                                    and (not index or (changed > 0 and sum(hist[2:]) > 0))),
                     complete=complete, scores=scores, correct_total=sum(v['correct'] for v in scores.values()),
                     recurrence=dict(hist=hist, changed=changed, peak_relative=peak, invalid=invalid,
                                     different_depths=sum(v>0 for v in hist),
                                     multi_step_rows=sum(hist[2:])))
        return rows, stats, gate

    off, a, ga = summarize(0, 'baseline')
    on, b, gb = summarize(1, 'adaptive')
    fields = ('answer_sha256', 'route_prefix_hash64', 'tokens', 'finish', 'domain', 'correct', 'passed', 'total')
    drift = {field: [q for q in ids if q not in off or q not in reference
                     or off[q].get(field) != reference[q][i]] for i, field in enumerate(fields)}
    common = [q for q in ids if q in off and q in on]
    changed = [q for q in common if off[q].get('answer_sha256') != on[q].get('answer_sha256')]
    routes = [q for q in common if off[q].get('route_prefix_hash64') != on[q].get('route_prefix_hash64')]
    paired = [q for q in controls if q in common and all(
        x[q].get('finish') == 'stop' and not x[q].get('failure') and type(x[q].get('correct')) is bool
        for x in (off, on))]
    gains = [q for q in paired if not off[q]['correct'] and on[q]['correct']]
    losses = [q for q in paired if off[q]['correct'] and not on[q]['correct']]
    technical = (intact and historical_ok and digest == r.get('suite_sha256') and len(arms) == 2
                 and a['technical'] and b['technical'] and gb['session_ok']
                 and session.get('includes_setup') is True and session.get('includes_control') is False)
    parity = historical_ok and not any(drift.values())
    quality = (technical and dev and parity and a['complete'] and b['complete']
               and len(paired) == 12 and not losses)
    memory = technical and ga['memory_target'] and gb['memory_target']
    speed_ok = technical and gb['speed_target']
    # Delta of fixed-workload metrics only where the generated text and routes match.
    same_speed = technical and parity and not any(q in changed or q in routes for q in ids[:4])
    same_all = same_speed and not changed and not routes and all(
        off[q]['tokens'] == on[q]['tokens'] and off[q]['finish'] == on[q]['finish'] for q in ids)
    delta = {}
    for field in ('min_decode_tps', 'median_decode_tps', 'median_ttft_s', 'max_ttft_s',
                  'speed_read_bytes', 'speed_expert_reload_bytes', 'all_expert_reload_bytes',
                  'peak_rss_bytes', 'max_request_p95_rss_bytes', 'peak_arm_cgroup_bytes'):
        comparable = same_speed if field.startswith('speed_') or field.endswith(('_tps', '_ttft_s')) else same_all
        delta[field] = b[field]-a[field] if comparable else None
    return dict(technical=technical, quality_passed=quality, promotion=False, dev_passed=dev,
                memory_target=memory, speed_target=speed_ok, goal_met=quality and memory and speed_ok,
                inputs_intact=intact, session_peak_bytes=gb['session_peak_bytes'],
                baseline=a, adaptive=b, baseline_parity=parity, baseline_drift=drift,
                changed_answers=changed, route_drift=routes, paired_controls=len(paired),
                gains=gains, regressions=losses, comparable_speed=same_speed, comparable_all=same_all,
                delta=delta)
