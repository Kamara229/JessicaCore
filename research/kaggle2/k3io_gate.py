"""Paired K3-IO gates. Included after reuse_gate with the 768-token final cap."""
import re


def io_gate(base, trial, suite):
    """Keep OS reads, per-expert counters, and historical references distinct."""
    g = reuse_gate(base, trial, suite)
    fields = ('first', 'repeats', 'reloads', 'reload_bytes', 'hits', 'misses',
              'drops', 'releases', 'hints', 'tiled')
    history = dict(base=21_186_359_296, packed=60_997_742_592)
    ids = [t['id'] for t in suite]
    control = {r['id']: r for r in base['rows']}
    candidate = {r['id']: r for r in trial['rows']}

    def unsigned(v):
        return type(v) is int and v >= 0

    def route_hash(row):
        h = row.get('route_prefix_hash64')
        if isinstance(h, str) and re.fullmatch(r'[0-9]{1,20}', h) and int(h) < 2**64:
            return h
        return None

    def counters(row):
        e = row.get('expert')
        if not isinstance(e, dict) or not all(unsigned(e.get(k)) for k in fields):
            return False
        touches = e['first'] + e['repeats']
        return (touches > 0 and touches == e['hits'] + e['misses']
                and e['reloads'] <= e['repeats'] and bool(e['reloads']) == bool(e['reload_bytes']))

    def inspect_arm(key, run, records, modes, source):
        summary = g[key]
        witness = run.get('witness') or {}
        summary['reload_source'] = source
        summary['mode_ok'] = run.get('label') in modes and witness.get('mode') == modes.get(run.get('label'))
        summary['invalid_expert'] = [q for q in ids if not counters(records.get(q, {}))]
        summary['invalid_route'] = [q for q in ids if route_hash(records.get(q, {})) is None]
        # A missing optional prompt count is not evidence of overflow. Reject
        # known overflow or a non-positive count, even if the text is identical.
        n = records.get('cal-logic-02', {}).get('prompt_tokens')
        summary['logic_prompt_tokens'] = n if unsigned(n) else None
        summary['context_ok'] = n is None or (unsigned(n) and 0 < n <= 1024-768)
        summary['technical'] = bool(summary['technical'] and summary['mode_ok']
                                    and not summary['invalid_expert'] and not summary['invalid_route'])
        for prefix, queries in [('speed', ids[1:4]), ('all', ids[1:])]:
            complete = not any(q in summary['invalid_expert'] for q in queries)
            for field in ('first', 'repeats', 'reloads', 'reload_bytes', 'hits', 'misses'):
                summary[prefix+'_expert_'+field] = (
                    sum(records[q]['expert'][field] for q in queries) if complete else None)

    inspect_arm('base', base, control, {'packed': 2}, 'mincore_missing_repeated_slice_bytes')
    inspect_arm('trial', trial, candidate, {'pool': 3, 'adaptive': 4}, 'repeated_direct_cache_miss_bytes')
    a, b = g['base'], g['trial']
    technical = g['technical'] and a['technical'] and b['technical']
    for k in a:
        if '_expert_' in k:
            g['delta'][k] = b[k]-a[k] if None not in (a[k], b[k]) else None
    for q, delta in g['query_delta'].items():
        if q not in a['invalid_expert'] and q not in b['invalid_expert']:
            for k in ('reloads', 'reload_bytes'):
                delta['expert_'+k] = candidate[q]['expert'][k]-control[q]['expert'][k]

    drift = [q for q in ids if route_hash(control.get(q, {})) != route_hash(candidate.get(q, {}))]
    routes_match = technical and not drift
    text_drift = [q for q in ids if candidate.get(q, {}).get('first_difference_char') is not None]
    exact = technical and g['exact'] and not text_drift
    quality = (g['quality_passed'] and exact and routes_match and a['context_ok'] and b['context_ok'])
    # Timing and I/O can still be reported if a later control truncates. The
    # first four rows (including warmup) must describe identical work to pair I/O.
    comparable = technical and not any(q in g['changed'] or q in text_drift or q in drift for q in ids[:4])
    speed_reads = comparable and b['speed_read_bytes'] < a['speed_read_bytes']
    reload_bytes = comparable and b['speed_expert_reload_bytes'] < a['speed_expert_reload_bytes']
    improved = speed_reads and reload_bytes
    clean = all((run.get('witness') or {}).get('hints_failed') == 0 for run in (base, trial))
    g.update(technical=technical, quality_passed=quality, exact=exact, text_drift=text_drift,
             routes_match=routes_match, first_route_difference=next(iter(drift), None),
             speed_reads_reduced=speed_reads, expert_reload_reduced=reload_bytes,
             speed_reload_count_reduced=comparable and b['speed_expert_reloads'] < a['speed_expert_reloads'],
             io_improved=improved, hints_ok=clean,
             all_reads_reduced=exact and routes_match and b['all_read_bytes'] < a['all_read_bytes'],
             all_expert_reload_reduced=exact and routes_match and b['all_expert_reload_bytes'] < a['all_expert_reload_bytes'],
             historical_speed_read_bytes=history,
             below_historical_base=comparable and b['speed_read_bytes'] < history['base'],
             below_historical_packed=comparable and b['speed_read_bytes'] < history['packed'],
             goal_met=g['goal_met'] and quality and improved and clean)
    return g
