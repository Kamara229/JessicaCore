"""Compare CPU measurements to Local Pool without touching the acceptance gates."""
import json
import math
from pathlib import Path
from statistics import median

# K2_CPU_PROGRESS records in the archived compare log and cpu-report.json.
SOURCE = dict(run=52528227066, job=162515182259, sha='4760946426140bd99a2caa3890d3d95e023df7ba')
SUITE = '4fe800e37f2885437ee5e0633b76e540b223eb6666761121c00a132c27dbff49'
FIELDS = 'answer_sha256 route_prefix_hash64 tokens finish domain correct passed total'.split()
REFERENCE = {
    'warmup': ('2e9317b341b831cee82c90228ade9c918896dd42e12f9a53570d5865397db0c8', '3628907161444430010', 32, 'length', None, None, None, None),
    'speed-1': ('34fea2109f12984af7c1d1356b2ddcca751612a297ae70bcc57b462265cf55cd', '15797028650713363', 128, 'length', None, None, None, None),
    'speed-2': ('c1b8f027a6e966a8c0117526f97b654e5d700ef073bb890bf0d397493a634502', '16026021107774821115', 128, 'length', None, None, None, None),
    'speed-3': ('c81aeb9cc3e7296cebc25506a4462d25ddc853926c898a0e678aed200c466648', '12932363639833605752', 128, 'length', None, None, None, None),
    'cal-code-01': ('097393496e3b2a16504351694601876c211139999ad424cabf24479ab2859b04', '16397947321452921092', 122, 'stop', 'code', True, 6, 6),
    'cal-data-01': ('06d486a29782339175840b048024568f3bb4f1334745448eacb1ccb9d955b509', '411575340548528855', 29, 'stop', 'data', True, 1, 1),
    'cal-engineering-01': ('a285d2899fd0466c5e7f223fbf4eb6e6124e916a862683048b3b7e08ef1b8855', '13694778872175278549', 6, 'stop', 'engineering', True, 1, 1),
    'cal-logic-01': ('e9c0f8b575cbfcb42ab3b78ecc87efa3b011d9a5d10b09fa4e96f240bf6a82f5', '1459173512415670294', 3, 'stop', 'logic', False, 0, 1),
    'k38-code-02': ('e57acc10f53c55bd65c8462f1402834edd30e4f41203988a0cac5aff6122a614', '7570493941436145867', 4, 'stop', 'code', True, 1, 1),
    'k38-data-02': ('bad1e155eafe1ab2cc95f5d5c357b1a6f271228475df7a02b3b99cf97f565603', '4366791744316235761', 23, 'stop', 'data', True, 1, 1),
    'k38-engineering-02': ('85daaf6f7055cd5736287faed9603d712920092c4f8fd0097ec3b650bf27530e', '5588048250436989115', 4, 'stop', 'engineering', False, 0, 1),
    'k38-logic-02': ('3958de59a1ae60b4330e99d6a5b791897717cdd2347260d0f71df22d60b01062', '18299772565878488769', 5, 'stop', 'logic', False, 0, 1),
    'cal-code-02': ('f6aa26b3ae8867f3882977edbd235458a6a94d2060534c323d23d5d2709ee7cd', '1319987030585092641', 6, 'stop', 'code', True, 1, 1),
    'cal-data-06': ('eb4490bf3569ce3a53df1b8f8a3f3f180ef65c84b1f40d90794bf939752c5d0c', '17416255434643125592', 23, 'stop', 'data', True, 1, 1),
    'cal-engineering-02': ('43fddb3cc919ae997c8dbbfd4c75cd052888cd0c2499ed941f4f2fe7e7b57e92', '13504219365078541267', 8, 'stop', 'engineering', False, 0, 1),
    'cal-logic-02': ('09a823e3f46c3eebd9b496b39e12f7946f4522cef9e5f42e40f3052a1d48e186', '7686250874809014198', 1102, 'stop', 'logic', False, 0, 1),
}
IDS = list(REFERENCE)
SPEED, CONTROLS = IDS[1:4], IDS[4:]

# Separate scopes: speed only, all 15 measured requests (no warmup), entire server.
# OS reads, issued I/O and payload rereads overlap and must never be summed.
# local_io counts expert read syscalls regardless of the backing strategy.
BASE = dict(
    min_decode_tps=1.2234246128525381, median_decode_tps=1.3581503333633045,
    median_ttft_s=34.8445, max_ttft_s=44.9544,
    peak_rss_bytes=11825844224, max_request_p95_rss_bytes=11825065984,
    max_request_p95_cgroup_bytes=32212250624, session_peak_bytes=32212504576,
    speed_peak_cgroup_bytes=31749062656, speed_peak_file_bytes=23226400768,
    speed_read_bytes=53488054272, speed_expert_reloads=87000, speed_expert_reload_bytes=38972211200,
    speed_local_io_bytes=53458993152, speed_local_io_calls=115125, speed_local_io_vectors=2652,
    speed_local_io_joined=2850, speed_local_io_fallbacks=0, speed_direct=117975, speed_buffered=0,
    all_read_bytes=319014531072, all_expert_reloads=655314, all_expert_reload_bytes=293660416000,
    all_local_io_bytes=318294765568, all_local_io_calls=686190, all_local_io_vectors=15936,
    all_local_io_joined=17289, all_local_io_fallbacks=0, all_direct=703479, all_buffered=0,
    server_expert_reloads=655671, server_expert_reload_bytes=293819878400,
    server_local_io_bytes=326969532416, server_local_io_calls=704391)


def compare(report, progress=()):
    def events(stage):
        return [x for x in progress if x.get('stage') == stage]

    arm = (report.get('arms') or events('ram_arm') or [{}])[-1]
    rows = arm.get('rows') or events('ram_result')
    data = {x['id']: x for x in rows if x.get('id') in REFERENCE}
    ordered = [x.get('id') for x in rows] == IDS
    missing = [k for k in IDS if k not in data]
    changed = {f: [k for k, x in data.items() if x.get(f) != REFERENCE[k][i]]
               for i, f in enumerate(FIELDS)}
    verified = (ordered and report.get('verified') is True and report.get('cpu_only') is True
                and report.get('suite_sha256') == SUITE and not report.get('errors'))
    exact = verified and not any(changed.values())
    same_speed = verified and not any(k in SPEED for diff in changed.values() for k in diff)
    scores = {}
    for k in CONTROLS:
        if k in data and type(data[k].get('correct')) is bool:
            score = scores.setdefault(REFERENCE[k][4], dict(correct=0, attempted=0))
            score['correct'] += int(data[k]['correct'])
            score['attempted'] += 1

    def numbers(ids, group, key, fn=sum, positive=False):
        values = [(data.get(k, {}).get(group) or {}).get(key) if group else data.get(k, {}).get(key)
                  for k in ids]
        if values and all(type(x) in (int, float) and math.isfinite(x) and
                          (x > 0 if positive else x >= 0) for x in values):
            return fn(values)

    full = [k for k in SPEED if data.get(k, {}).get('tokens') == 128
            and data[k].get('finish') == 'length' and not data[k].get('error')]
    speed = full if full == SPEED else []
    session = (events('stream_session') or [{}])[-1]
    stages = (report.get('session_cgroup') or {}).get('stages') or {
        x['section']: x for x in events('stream_memory') if 'section' in x}
    trial = dict(min_decode_tps=numbers(speed, '', 'decode_tps', min, True),
                 median_decode_tps=numbers(speed, '', 'decode_tps', median, True),
                 median_ttft_s=numbers(speed, '', 'ttft_s', median),
                 max_ttft_s=numbers(speed, '', 'ttft_s', max),
                 session_peak_bytes=report.get('session_peak_bytes', session.get('observed_peak')),
                 speed_peak_cgroup_bytes=stages.get('speed', {}).get('peak_bytes'),
                 speed_peak_file_bytes=stages.get('speed', {}).get('max_file_bytes'),
                 max_request_p95_cgroup_bytes=numbers(data, '', 'p95_cgroup_current_bytes', max, True))
    for dest, group, key in [('peak_rss_bytes', 'memory', 'peak_rss_kib'),
                             ('max_request_p95_rss_bytes', '', 'p95_rss_kib')]:
        kib = numbers(data, group, key, max, True)
        if dest == 'peak_rss_bytes':
            sampled = numbers(data, '', 'peak_sampled_rss_kib', max, True)
            kib = max(kib, sampled) if kib and sampled else None
        trial[dest] = kib*1024 if kib else None
    for prefix, ids in [('speed_', speed), ('all_', IDS[1:] if ordered else [])]:
        trial[prefix+'read_bytes'] = numbers(ids, '', 'delta_read_bytes')
        for group, keys in [('expert', ('reloads','reload_bytes')), ('cache', ('direct','buffered')),
                            ('local_io', ('calls','bytes','vectors','joined','fallbacks'))]:
            for key in keys:
                name = key if group=='cache' else group+'_'+key
                trial[prefix+name] = numbers(ids, group, key)
    for field, name, keys in [('witness','expert',('reloads','reload_bytes')),
                              ('local_io','local_io',('calls','bytes'))]:
        for key in keys:
            trial['server_'+name+'_'+key] = (arm.get(field) or {}).get(key)
    delta = {k: trial[k]-v if trial[k] is not None and
             (exact or (same_speed and (k.startswith('speed_') or k.endswith(('_tps','_s'))))) else None
             for k,v in BASE.items()}
    return dict(source=SOURCE, strategy=(report.get('local_copy') or {}).get('strategy'),
                verified=verified, exact=exact, missing=missing, changed=changed,
                scores=scores, full_speed_count=len(full), comparable_speed=same_speed,
                quality_passed=report.get('quality_passed'),
                whole_session_goal_met=report.get('whole_session_goal_met'),
                base=BASE, trial=trial, delta=delta)


def main(folder=Path('.')):
    def read_json(line):
        try:
            value = json.loads(line)
            return value if isinstance(value, dict) else {}
        except ValueError:
            return {}

    path = folder/'cpu-report.json'
    report = read_json(path.read_bytes()) if path.exists() else {}
    path = folder/'cpu-progress.jsonl'
    progress = [read_json(line) for line in path.read_bytes().splitlines()] if path.exists() else []
    result = compare(report, progress)
    (folder/'cpu-local-comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    summary = {k:result[k] for k in ('strategy','verified','exact','full_speed_count','scores',
                                    'quality_passed','whole_session_goal_met')}
    summary.update({k:result['trial'][k] for k in ('min_decode_tps','median_decode_tps',
                    'session_peak_bytes','speed_expert_reload_bytes','speed_local_io_bytes')})
    print('K3LEAN_VS_LOCAL',json.dumps(summary,allow_nan=False))


if __name__=='__main__':
    main()
