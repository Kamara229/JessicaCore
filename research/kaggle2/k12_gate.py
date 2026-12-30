"""Kamara 1.2. Same frozen OFF workload, one new CPU session, no refit."""

K12_MODULES = [
    (4181885888, '0df7f4af7c7289b3baddf35957f83f571b82ef5a888484203fcfb47a2c6167b1'),
    (33397156384, 'f5125ed31306f9b81aa7fcff39fa271e9704993c5b03e1f18fc1978d7b356c14'),
    (384, 'fbc0597f9f48a89caedc87e00829b90c2182234f21944af2397a011581fe864e'),
    (8320040728, 'a4f89e182f93fdd5ef30309d7ab4e0ffb11238a0bebd0c44e3b34edd7e38b061'),
]


def k12_gate(r, suite, stream_gate, reference):
    import hashlib
    import json
    ids = [t['id'] for t in suite]
    arm = r['arms'][0]
    session = r.get('session_cgroup') or {}
    check = stream_gate(arm, suite, session)
    m = check['trial']
    rows = {x['id']:x for x in arm.get('rows', [])}
    fields = 'answer_sha256 route_prefix_hash64 tokens finish domain correct passed total'.split()
    drift = {key:[q for q in ids if q not in rows or q not in reference or
                  rows[q].get(key) != reference[q][i]] for i,key in enumerate(fields)}
    old = [q for q in ids[4:] if q in reference and reference[q][5] is True]
    done = [q for q in ids[4:] if q in rows and rows[q].get('finish')=='stop' and
            not rows[q].get('failure') and not rows[q].get('error') and type(rows[q].get('correct')) is bool]
    passed = [q for q in done if rows[q]['correct']]
    scores = {d:dict(attempted=sum(rows[q]['domain']==d for q in done),
                     correct=sum(rows[q]['domain']==d for q in passed))
              for d in ('code','data','engineering','logic')}
    full = m['full_speed_count']==3 and all(q in rows and rows[q]['finish']=='length' and
                                            rows[q]['tokens']==128 for q in ids[1:4])
    if not full:
        for k in ('min_decode_tps','median_decode_tps','median_ttft_s','max_ttft_s'):
            m[k] = None
    off = (r.get('adapter') is False and 'training' not in r and arm.get('variant')=='baseline'
           and all(x.get('recurrence',{}).get('hist')==[x.get('tokens'),0,0,0,0]
                   and x['recurrence'].get('changed')==x['recurrence'].get('peak_relative')==0
                   for x in rows.values()))
    def stamps(items, key='sha256'):
        return [(x.get('bytes'),x.get(key)) for x in items]
    local = r.get('local_copy') or {}
    intact = (r.get('cpu_only') is True and r.get('promotion') is False and r.get('errors')==[]
              and all(r.get(k) is True for k in ('shards_ok','modules_unchanged','source_unchanged','local_removed'))
              and r.get('ple_rebuilt') is False and r.get('source_ple_loaded') is False
              and r.get('module_bytes')==local.get('bytes')==sum(n for n,_ in K12_MODULES)
              and r.get('ple_sha256')==K12_MODULES[-1][1] and local.get('verified') is True
              and stamps(r.get('manifest',[]))==K12_MODULES[:3]
              and stamps(local.get('files',[]),'source_sha256')==K12_MODULES
              and stamps(r.get('disk_checks',[]))==K12_MODULES*2)
    mapped = arm.get('local_mapped') or {}
    runtime = (arm.get('label')=='pool' and arm.get('archive_only') is True and len(mapped)==3
               and all(mapped.values()) and (arm.get('local_io') or {}).get('calls',0)>0 and off)
    technical = bool(check['technical'] and check['session_ok'] and full and runtime and intact
                     and list(reference)==ids and len(old)==7 and len(r['arms'])==1
                     and r.get('suite_sha256')==hashlib.sha256(json.dumps(suite,sort_keys=True).encode()).hexdigest()
                     and session.get('includes_setup') is True and session.get('includes_control') is False
                     and r.get('session_peak_bytes')==check['session_peak_bytes'])
    equal = technical and not any(drift.values())
    quality = equal and len(done)==12 and not m['failed'] and not m['truncated']
    memory = technical and check['memory_target'] and r.get('session_under_16gb') is True
    # Require all 3 sets of 127 post-first-token intervals in addition to server speed.
    profiles = r.get('profiles',[])
    times = [p.get('decode',{}).get('mean_ms',0) for p in profiles[1:4]]
    timing = (len(profiles)==len(ids) and all(p.get('id')==q and p.get('variant')=='baseline'
              and p.get('tokens')==rows.get(q,{}).get('tokens') and p.get('valid') is True
              for p,q in zip(profiles,ids)) and all(p.get('steps')==127 for p in profiles[1:4]))
    speed = technical and timing and check['speed_target'] and all(0<t<=100 for t in times)
    return dict(technical=technical, inputs_intact=intact, recurrence_off=off, trial=m, exact=equal,
                changed=drift, paired_controls=len(done), scores=scores, correct_total=len(passed),
                gains=[q for q in passed if q not in old], regressions=[q for q in old if q in done and q not in passed],
                quality_passed=quality, memory_target=memory, session_peak_bytes=check['session_peak_bytes'],
                timing_complete=timing, speed_target=speed, goal_met=quality and memory and speed, promotion=False)
