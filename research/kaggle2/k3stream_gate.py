"""K3-STREAM vs the frozen Pool measurements, without rerunning the control."""
import hashlib
import json
import re


# K3-IO ram_result and ram_arm records from
# https://github.com/Kamara229/JessicaCore/actions/runs/52350541103/job/161917147917
# Keep route hashes as decimal strings. Columns 5 and 6 are nested counters.
_STREAM_SOURCE = dict(run=52350541103, job=161917147917, label='pool',
                      sha='cf272da6e37268d77460f51514f92beca865497b', logic_cap=768)
_STREAM_COLUMNS = (
    'id answer_sha256 route_prefix_hash64',
    'tokens prompt_tokens finish domain correct passed total failure',
    'ttft_s wall_s predicted_ms decode_tps delta_read_bytes delta_major_faults',
    'peak_sampled_rss_kib peak_sampled_cgroup_bytes p95_rss_kib p95_cgroup_current_bytes samples',
    'rss_kib peak_rss_kib cgroup_current_bytes',
    'first repeats reloads reload_bytes hits misses drops releases hints tiled',
)
_STREAM_POOL = (
    ("warmup", "2e9317b341b831cee82c90228ade9c918896dd42e12f9a53570d5865397db0c8", "3628907161444430010",
     32, 30, "length", None, None, None, None, None,
     64.5812, 92.0183, 27438.607, 1.1662399625462037, 11353079808, 19997,
     12343628, 32212254720, 12139168, 32212230144, 367,
     12343628, 12343628, 32212176896,
     18717, 44976, 33, 14464000, 44943, 18750, 654, 0, 0, 546),
    ("speed-1", "34fea2109f12984af7c1d1356b2ddcca751612a297ae70bcc57b462265cf55cd", "15797028650713363",
     128, 56, "length", None, None, None, None, None,
     32.9687, 143.4955, 110525.787, 1.1581007787802498, 14524420096, 2954,
     13269496, 32212254720, 13268832, 32212246528, 571,
     13269448, 13269448, 32212131840,
     19746, 197124, 12336, 5482393600, 184788, 32082, 30018, 0, 0, 1230),
    ("speed-2", "c1b8f027a6e966a8c0117526f97b654e5d700ef073bb890bf0d397493a634502", "16026021107774821115",
     128, 50, "length", None, None, None, None, None,
     27.7411, 112.7845, 85043.313, 1.505115399255436, 12093943808, 2492,
     13281524, 32212254720, 13280796, 32212250624, 450,
     13281508, 13281508, 32212180992,
     4395, 209121, 22143, 9905331200, 186978, 26538, 26538, 0, 0, 940),
    ("speed-3", "c81aeb9cc3e7296cebc25506a4462d25ddc853926c898a0e678aed200c466648", "12932363639833605752",
     128, 66, "length", None, None, None, None, None,
     38.9212, 126.6194, 87696.15, 1.4595851699304931, 15154782208, 2950,
     13281508, 32212254720, 13280124, 32212246528, 505,
     13281060, 13281240, 32212148224,
     6834, 213567, 26697, 11957273600, 186870, 33531, 33531, 0, 0, 1512),
    ("cal-code-01", "097393496e3b2a16504351694601876c211139999ad424cabf24479ab2859b04", "16397947321452921092",
     122, 66, "stop", "code", True, 6, 6, None,
     41.2916, 134.9504, 93669.738, 1.3024483958735957, 17705730048, 20089,
     13287704, 32212254720, 13287596, 32212250624, 538,
     13287584, 13287584, 32212160512,
     5697, 208398, 31635, 14195174400, 176763, 37332, 37332, 0, 0, 1266),
    ("cal-data-01", "06d486a29782339175840b048024568f3bb4f1334745448eacb1ccb9d955b509", "411575340548528855",
     29, 93, "stop", "data", True, 1, 1, None,
     75.8275, 103.0792, 27252.936, 1.0641055334368377, 13481840640, 1933,
     13291856, 32212254720, 13291700, 32212230144, 410,
     13289848, 13291552, 32212131840,
     2112, 95724, 27651, 12427443200, 68073, 29763, 29763, 0, 0, 1546),
    ("cal-engineering-01", "a285d2899fd0466c5e7f223fbf4eb6e6124e916a862683048b3b7e08ef1b8855", "13694778872175278549",
     6, 67, "stop", "engineering", True, 1, 1, None,
     34.2373, 38.3247, 4086.755, 1.468157499042639, 6911520768, 1030,
     13289916, 32212250624, 13289768, 32212246528, 154,
     13289024, 13291552, 32212201472,
     900, 43791, 14349, 6450304000, 29442, 15249, 15249, 0, 0, 1520),
    ("cal-logic-01", "e9c0f8b575cbfcb42ab3b78ecc87efa3b011d9a5d10b09fa4e96f240bf6a82f5", "1459173512415670294",
     3, 60, "stop", "logic", False, 0, 1, None,
     27.059, 28.5226, 1464.702, 2.048198200043422, 4299452416, 808,
     13289024, 32212254720, 13287756, 32212250624, 115,
     13287840, 13291552, 32212156416,
     522, 37302, 8973, 4036736000, 28329, 9495, 9495, 0, 0, 1270),
    ("k38-code-02", "e57acc10f53c55bd65c8462f1402834edd30e4f41203988a0cac5aff6122a614", "7570493941436145867",
     4, 68, "stop", "code", True, 1, 1, None,
     30.1869, 32.488, 2298.85, 1.7400004350001088, 5305053184, 935,
     13287840, 32212254720, 13287056, 32212250624, 131,
     13287224, 13291552, 32212148224,
     333, 42579, 11403, 5120384000, 31176, 11736, 11736, 0, 0, 1452),
    ("k38-data-02", "bad1e155eafe1ab2cc95f5d5c357b1a6f271228475df7a02b3b99cf97f565603", "4366791744316235761",
     23, 57, "stop", "data", True, 1, 1, None,
     34.1252, 52.4044, 18280.154, 1.258195089603731, 8745463808, 102167,
     13288648, 32212254720, 13288468, 32212246528, 210,
     13288648, 13291552, 32212221952,
     471, 69528, 17904, 8033894400, 51624, 18375, 18375, 0, 0, 760),
    ("k38-engineering-02", "85daaf6f7055cd5736287faed9603d712920092c4f8fd0097ec3b650bf27530e", "5588048250436989115",
     4, 54, "stop", "engineering", False, 0, 1, None,
     30.9443, 33.1985, 2255.12, 1.7737415303841926, 5812334592, 895,
     13289616, 32212254720, 13289460, 32212250624, 133,
     13289616, 13291552, 32212172800,
     615, 35844, 12252, 5485260800, 23592, 12867, 12867, 0, 0, 1184),
    ("k38-logic-02", "3958de59a1ae60b4330e99d6a5b791897717cdd2347260d0f71df22d60b01062", "18299772565878488769",
     5, 63, "stop", "logic", False, 0, 1, None,
     31.0205, 33.591, 2569.88, 1.9456161377184926, 5552435200, 888,
     13290744, 32212250624, 13290636, 32212246528, 135,
     13290744, 13291552, 32212189184,
     405, 46560, 11913, 5317657600, 34647, 12318, 12318, 0, 0, 972),
    ("cal-code-02", "f6aa26b3ae8867f3882977edbd235458a6a94d2060534c323d23d5d2709ee7cd", "1319987030585092641",
     6, 69, "stop", "code", True, 1, 1, None,
     33.6753, 37.3007, 3629.892, 1.6529417404154174, 6120505344, 7673,
     13291932, 32212254720, 13291768, 32212242432, 150,
     13291932, 13291932, 32212160512,
     279, 48144, 12963, 5822438400, 35181, 13242, 13242, 0, 0, 1268),
    ("cal-data-06", "eb4490bf3569ce3a53df1b8f8a3f3f180ef65c84b1f40d90794bf939752c5d0c", "17416255434643125592",
     23, 69, "stop", "data", True, 1, 1, None,
     39.2863, 59.9963, 20712.382, 1.1104468814837423, 9857802240, 2380,
     13293148, 32212254720, 13293064, 32212246528, 240,
     13293060, 13293060, 32212148224,
     444, 76041, 21411, 9596390400, 54630, 21855, 21855, 0, 0, 1040),
    ("cal-engineering-02", "43fddb3cc919ae997c8dbbfd4c75cd052888cd0c2499ed941f4f2fe7e7b57e92", "13504219365078541267",
     8, 75, "stop", "engineering", False, 0, 1, None,
     41.1461, 45.9707, 4824.059, 1.6583545101749377, 8022020096, 904,
     13294456, 32212254720, 13294124, 32212246528, 184,
     13293696, 13294108, 32212160512,
     474, 54366, 17331, 7749811200, 37035, 17805, 17805, 0, 0, 1282),
    ("cal-logic-02", "16cb68afa8a7059399a2061187d605d803bbe0627b0b9eaca621465d8d8631ff", "9245984254598867668",
     768, 88, "length", "logic", False, None, None, "length",
     39.4681, 609.2518, 569778.35, 1.3478925620813778, 73685618688, 8397,
     13302620, 32212254720, 13301552, 32212246528, 2421,
     13302620, 13302620, 32212193280,
     3873, 1158621, 159321, 71163622400, 999300, 163194, 163194, 0, 0, 1476),
)
STREAM_LOGIC_SHA256 = _STREAM_POOL[-1][1]


def stream_control():
    """Return a fresh historical arm on each call, without text or the original prompts."""
    cols = ' '.join(_STREAM_COLUMNS).split()
    rows = []
    for values in _STREAM_POOL:
        row = dict(zip(cols, values, strict=True))
        for name, fields in zip(('memory', 'expert'), _STREAM_COLUMNS[-2:]):
            row[name] = {key: row.pop(key) for key in fields.split()}
        rows.append(row)
    return dict(label='pool', rows=rows, runtime_ok=True, witness=dict(mode=3),
                elapsed_s=1719.63, peak_arm_cgroup_bytes=32212258816)


def stream_gate(arm, suite, session):
    """Compare with K3-IO Pool. Re-evaluate with final session counters after cleanup."""
    # The notebook includes reuse_gate with 768 for the historical final answer
    # and 1536 for the new one. Do not alter the old failure to make it pass.
    base = stream_control()
    g = reuse_gate(base, arm, suite)
    a, b = g['base'], g['trial']
    ref = {r['id']: r for r in base['rows']}
    trial = {r.get('id'): r for r in arm.get('rows') or []}
    ids = list(ref)
    fixed, logic = ids[:-1], ids[-1]
    suite_digest = hashlib.sha256(json.dumps(suite, sort_keys=True).encode()).hexdigest()
    g['suite_ok'] &= suite_digest == '4fe800e37f2885437ee5e0633b76e540b223eb6666761121c00a132c27dbff49'

    def count(v, minimum=0):
        return type(v) is int and v >= minimum

    def counters(row):
        e = row.get('expert')
        if not isinstance(e, dict) or not all(count(e.get(k)) for k in _STREAM_COLUMNS[-1].split()):
            return False
        return (e['first'] + e['repeats'] == e['hits'] + e['misses'] > 0
                and e['misses'] == e['first'] + e['reloads']
                and bool(e['reloads']) == bool(e['reload_bytes']))

    def route_ok(h):
        return isinstance(h, str) and re.fullmatch('[0-9]{1,20}', h) and int(h) < 2**64

    # OS bytes are process read_bytes deltas from reuse_gate. Expert reloads
    # count repeated misses in the pool, without first loads or read padding.
    for summary, run, records in ((a, base, ref), (b, arm, trial)):
        summary['mode_ok'] = (run.get('witness') or {}).get('mode') == 3
        summary['invalid_route'] = [q for q in ids if not route_ok(records.get(q, {}).get('route_prefix_hash64'))]
        summary['invalid_expert'] = [q for q in ids if not counters(records.get(q, {}))]
        summary['technical'] &= (summary['mode_ok'] and not summary['invalid_route']
                                 and not summary['invalid_expert'])
        for prefix, queries in (('speed', ids[1:4]), ('all', ids[1:])):
            complete = not any(q in summary['invalid_expert'] for q in queries)
            for field in ('reloads', 'reload_bytes'):
                summary[prefix+'_expert_'+field] = (
                    sum(records[q]['expert'][field] for q in queries) if complete else None)
    for key in ('speed_expert_reloads', 'speed_expert_reload_bytes', 'all_expert_reloads', 'all_expert_reload_bytes'):
        g['delta'][key] = b[key]-a[key] if None not in (a[key], b[key]) else None
    for q, d in g['query_delta'].items():
        if q not in b['invalid_expert']:
            for key in ('reloads', 'reload_bytes'):
                d['expert_'+key] = trial[q]['expert'][key] - ref[q]['expert'][key]

    technical = g['suite_ok'] and a['technical'] and b['technical']
    changed = [q for q in fixed if q in g['changed'] or trial.get(q, {}).get('first_difference_char') is not None]
    routes = [q for q in fixed if trial.get(q, {}).get('route_prefix_hash64') != ref[q]['route_prefix_hash64']]
    scores = [q for q in fixed[4:] if any(trial.get(q, {}).get(k) != ref[q][k]
                                         for k in ('correct', 'passed', 'total'))]
    # The last control hit the old cap. Only its exact 768-token text prefix
    # has a reference. A longer completion naturally changes its route hash.
    last = trial.get(logic, {})
    prompt = last.get('prompt_tokens')
    context_ok = prompt is None or (count(prompt, 1) and prompt+1536 <= 2048)
    extended = (count(last.get('tokens'), 769) and last.get('answer_sha256') != STREAM_LOGIC_SHA256)
    prefix_match = last.get('historical_prefix_match') is True
    correct = last.get('correct') is True
    logic_ok = (extended and prefix_match and correct and context_ok and last.get('finish') == 'stop'
                and not last.get('failure') and not last.get('error'))
    quality = (technical and not changed and not routes and not scores and not g['losses']
               and not b['failed'] and not b['truncated'] and logic_ok)

    # Track the entire cgroup, including setup, cache and final verification.
    # An unavailable kernel high-water mark is allowed only with intact samples.
    observed = {k: (session or {}).get(k) for k in ('peak_bytes', 'samples', 'missing', 'kernel_peak_bytes')}
    sampled, kernel = observed['peak_bytes'], observed['kernel_peak_bytes']
    session_ok = (count(sampled, 1) and count(observed['samples'], 1)
                  and count(observed['missing']) and observed['missing'] == 0
                  and (kernel is None or count(kernel, 1)))
    peak = max((x for x in (sampled, kernel) if count(x, 1)), default=None)
    arm_memory = technical and g['memory_target']
    cgroup = technical and g['cgroup_target'] and session_ok and peak <= g['memory_limit_bytes']
    memory = arm_memory and cgroup
    speed = technical and g['speed_target']
    comparable = technical and not any(q in changed or q in routes for q in ids[:4])
    g.update(historical=dict(_STREAM_SOURCE), technical=technical, exact=technical and g['exact'],
             changed_fixed=changed, fixed_exact=technical and not changed, route_drift=routes,
             routes_match=technical and not routes, score_drift=scores,
             logic_extended=extended, logic_prefix_match=prefix_match, logic_correct=correct,
             logic_context_ok=context_ok, logic_passed=logic_ok, quality_passed=quality,
             session=observed, session_ok=session_ok, session_peak_bytes=peak,
             rss_target=technical and g['rss_target'], arm_memory_target=arm_memory,
             cgroup_target=cgroup, memory_target=memory, speed_target=speed,
             speed_reads_reduced=comparable and g['speed_reads_reduced'],
             expert_reload_reduced=comparable and g['delta']['speed_expert_reload_bytes'] < 0,
             goal_met=quality and speed and g['no_regression'] and memory)
    return g
