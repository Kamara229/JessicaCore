"""One private CPU process, fresh KV per request, causal drafts only while armed."""
from k37prepare import read, replace


def patch(p):
    marker='import threading\n_stop37='
    source=read('k15_draft.py').split('\n# RUNTIME\n',1)[1]
    # Keep the existing nine-token API, identical deterministic sampler and
    # timer. Measure commit stamps in addition to the native API timings.
    req=p[p.index('def k141_short_request('):p.index('def k141_rate(')]
    req=replace(req,'k141_short_request(', '_k15_http(')
    req=replace(req,'min(600,','min(900,')
    req=replace(req,"dict(id='k141-short')","dict(id='k15-draft')")
    p=replace(p,marker,req+source+'\n\n'+marker)
    # Hook the same source patch used by the b12966 compile test. With
    # K15_LIVE absent all original paths including the forced rollback remain.
    p=replace(p, '    for anchor,code in [(\'            slot.stats.n_draft_tokens += draft.size();\',K13_TEST_DRAFT),',
              """    gate='                const int n_draft_max = slot.get_n_draft_max();'
    if s.count(gate)!=1:
        raise ValueError('unexpected K15 draft gate')
    s=s.replace(gate,K15_GATE)
    for anchor,code in [('            slot.stats.n_draft_tokens += draft.size();',K13_TEST_DRAFT),""")
    p=replace(p,"        if s.count(anchor)!=1 or code in s:\n            raise ValueError('unexpected speculative server ABI')",
              """        if code==K13_TEST_DRAFT:
            code=K15_FORCE+code
        if code==K13_TEST_RESULT:
            code=K15_AUDIT+code
        if s.count(anchor)!=1 or code in s:
            raise ValueError('unexpected speculative server ABI')""")
    # The switch and audit only need K11_DIR. Keep the 1.3 fixture inactive
    # even if a stale rollback file were present.
    p=replace(p,"        e['K13_REJECTION_DIR']=str(root)", """        if 'K15_LIVE' not in e:
            e['K13_REJECTION_DIR']=str(root)""")
    compile(p,'k15-live','exec')
    return p


# RUNTIME
# Period eight gives a 3-gram match with up to 7 following tokens on b12966.
# This intentionally favourable probe cannot establish workload throughput.
K15_DRAFT_PROMPT=' A B C D E F G H'*2

K15_GATE=r"""
                const bool k15_live = std::getenv("K15_LIVE") != nullptr;
                const char * k15_dir = std::getenv("K11_DIR");
                const bool k15_allow = !k15_live || (k15_dir &&
                    std::filesystem::exists(std::string(k15_dir) + "/k15-live.once"));
                const int n_draft_max = k15_allow ? slot.get_n_draft_max() : 0;
"""

# Private, deliberately incorrect proposal. This runs only after the
# paired measurements, and only if a real n-gram draft was produced.
# Requesting ignore_eos excludes this token from the greedy target output.
K15_FORCE=r"""
            if (std::getenv("K15_LIVE") && !draft.empty() && !slot.spec_is_replay) {
                const char * dir = std::getenv("K11_DIR");
                GGML_ASSERT(dir);
                const std::string flag = std::string(dir) + "/k15-rollback.once";
                if (std::filesystem::exists(flag)) {
                    const auto wrong = llama_vocab_eos(vocab);
                    if (wrong >= 0 && llama_vocab_is_eog(vocab,wrong) && std::remove(flag.c_str())==0) {
                        draft[0]=wrong;
                        FILE * f = std::fopen((std::string(dir)+"/k15-rollback.tmp").c_str(),"w");
                        GGML_ASSERT(f);
                        GGML_ASSERT(std::fprintf(f,"%d %zu %d\n",(int)slot.stats.n_gen,
                            draft.size(),(int)wrong)>0);
                        GGML_ASSERT(std::fclose(f)==0);
                    }
                }
            }
"""

# Count original proposals once. On a recurrent checkpoint replay the
# already-verified prefix is evaluated again, but is not a new proposal.
K15_AUDIT=r"""
                if (std::getenv("K15_LIVE") && !slot.spec_is_replay) {
                    const char * root = std::getenv("K11_DIR");
                    GGML_ASSERT(root && synth_probs.empty() && !use_rejection);
                    FILE * f = std::fopen((std::string(root)+"/k15-verify.tmp").c_str(),"a");
                    GGML_ASSERT(f);
                    GGML_ASSERT(std::fprintf(f,"%d %zu %u %d\n",(int)slot.stats.n_gen,
                        n_draft,(unsigned)n_rollback,(int)use_ckpt_tgt)>0);
                    GGML_ASSERT(std::fclose(f)==0);
                }
"""


def k15_validate_draft(row,width):
    if (type(width)!=int or width not in (2,4,8,16) or row['width']!=width
            or row['tokens']!=9 or row['intervals']!=8 or row['live'] not in (True,False)
            or not 1<=row['max_decode_batch']<=width
            or row['recurrence']['changed'] or row['recurrence']['peak_relative']
            or not all(type(row[k]) in (float,int) and math.isfinite(row[k]) and row[k]>0
                       for k in ('tps','wall_s','interval_ms','end_to_end_tps'))
            or not math.isclose(row['tps'],8000/row['interval_ms'],rel_tol=1e-8)
            or not math.isclose(row['end_to_end_tps'],9/row['wall_s'],rel_tol=1e-8)
            or row['wall_s']*1000+1<row['interval_ms']):
        raise ValueError('invalid committed clock or recurrence')
    proposed=rejected=0
    last=0
    maximum=1
    for pos,n,rollback,ckpt in row['verification']:
        if not (last<pos<=8 and 0<n<width and pos+n<9 and 0<=rollback<=n and ckpt in (0,1)):
            raise ValueError('invalid causal verification')
        proposed+=n
        rejected+=rollback
        maximum=max(maximum,n+1)
        last=pos+n-rollback
    if (row['drafted']!=proposed or row['accepted']!=proposed-rejected
            or row['rejected']!=rejected or maximum!=row['max_decode_batch']
            or (not row['live'] and (proposed or row['recurrence']['hist']!=[9,0,0,0,0]))):
        raise ValueError('draft counters disagree')


def k15_draft_request(prompt,until,live=False):
    if not isinstance(prompt,str) or not prompt or type(live)!=bool or env.get('K15_LIVE')!='1':
        raise ValueError('K15 private server required')
    marker=root/'k15-live.once'
    audit=root/'k15-verify.tmp'
    stamp=root/'k14-token.tmp'
    if any((root/k).exists() for k in ('k13-width','k13-reject.once','k13-reject.audit',
                                        'k15-rollback.once','k15-rollback.tmp',
                                        marker.name,stamp.name,audit.name)):
        raise ValueError('incompatible private control')
    k14_budget(until,90)
    _k14_safe('k15_live')
    try:
        stamp.touch(mode=0o600,exist_ok=False)
        audit.touch(mode=0o600,exist_ok=False)
        if live:
            marker.touch(mode=0o600,exist_ok=False)
        # Input is just the prompt. No teacher answer, KV prefix or forced
        # rejection fixture is sent to the server.
        ids,row=_k15_http(prompt,until)
        event=[list(map(int,s.split())) for s in (root/'k11-server.txt').read_text().splitlines()]
        boundary,=[e[3] for e in event if e[:2]==[2,1]]
        graphs=[json.loads(line) for line in (root/'k11-graphs.jsonl').read_text().splitlines()]
        decode=[g for g in graphs if g['start_ns']>=boundary]
        if not decode or max(g['batch'] for g in decode)!=row['max_decode_batch']:
            raise ValueError('missing speculative graph clock')
        ops,expert=k11p_totals(decode)
        commit=dict(tokens=row['tokens'])
        k14_read_tokens(stamp,commit)
        if any(commit[k]!=row[k] for k in ('token_sha256','drafted','accepted')):
            raise ValueError('output differs from committed token trace')
        row.update(commit)
        row.update(live=live,width=k13_spec_width,recurrence=k11_counts('baseline'),
                   request_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                   verification=[list(map(int,s.split())) for s in audit.read_text().splitlines()],
                   rejected=row['drafted']-row['accepted'],
                   decode_calls=sum(e[0]==1 for e in event),
                   read_bytes=expert['bytes'],reload_bytes=expert['reload_bytes'],
                   attention_ms=ops['attention']/1e6,packed_ms=expert['compute_ns']/1e6)
        k15_validate_draft(row,k13_spec_width)
        k14_budget(until,10)
        emit('k15_draft_row',**row)
        return ids,row
    finally:
        for path in (marker,audit,stamp):
            path.unlink(missing_ok=True)


def k15_draft_summary(base,trial,width):
    for row in (base,trial):
        k15_validate_draft(row,width)
    if base['live'] or not trial['live'] or base['request_sha256']!=trial['request_sha256']:
        raise ValueError('mismatched speculative requests')
    exact=all(base[k]==trial[k] and len(base[k])==64 for k in ('token_sha256','output_sha256'))
    active=trial['drafted']>0 and trial['max_decode_batch']>1
    verified=bool(exact and active)
    accepted=trial['accepted']
    return dict(width=width,active=active,exact=exact,verified=verified,
                drafted=trial['drafted'],accepted=accepted,rejected=trial['rejected'],
                acceptance=accepted/trial['drafted'] if active else None,
                baseline_tps=base['tps'],live_tps=trial['tps'],
                baseline_wall_tps=base['end_to_end_tps'],live_wall_tps=trial['end_to_end_tps'],
                speedup=trial['tps']/base['tps'] if verified else None,
                wall_speedup=base['wall_s']/trial['wall_s'] if verified else None,
                rows=[base,trial],scored=False,
                scope='Nine greedy tokens. Shared process, fresh KV, order and residency may affect timing.')


def k15_draft_compare(base_ids,base_row,draft_ids,draft_row,width):
    for ids,row in ((base_ids,base_row),(draft_ids,draft_row)):
        if len(ids)!=9 or hashlib.sha256(json.dumps(ids).encode()).hexdigest()!=row['token_sha256']:
            raise ValueError('missing private generation proof')
    result=k15_draft_summary(base_row,draft_row,width)
    if result['exact'] and base_ids!=draft_ids:
        raise ValueError('committed tokens changed')
    emit('k15_draft_done',**{k:v for k,v in result.items() if k!='rows'})
    return result


def k15_rollback(until,base_ids,base_row):
    """Check correction on an independent request. Never return rates or latency."""
    if (env.get('K15_LIVE')!='1' or base_row['live'] or len(base_ids)!=9
            or base_row['request_sha256']!=hashlib.sha256(K15_DRAFT_PROMPT.encode()).hexdigest()
            or base_row['token_sha256']!=hashlib.sha256(json.dumps(base_ids).encode()).hexdigest()):
        raise ValueError('rollback requires the matching greedy fixture')
    k15_validate_draft(base_row,k13_spec_width)
    marker=root/'k15-live.once'
    audit=root/'k15-verify.tmp'
    stamp=root/'k14-token.tmp'
    force=root/'k15-rollback.once'
    proof=root/'k15-rollback.tmp'
    private=(marker,audit,stamp,force,proof)
    if any(p.exists() for p in private) or any((root/k).exists() for k in
            ('k13-width','k13-reject.once','k13-reject.audit')):
        raise ValueError('incompatible private control')
    k14_budget(until,90)
    _k14_safe('k15_rollback')
    try:
        # Only empty files arm the probe. No reference answer is transmitted.
        for path in private:
            path.touch(mode=0o600,exist_ok=False)
        ids,row=_k15_http(K15_DRAFT_PROMPT,until)
        commit=dict(tokens=row['tokens'])
        k14_read_tokens(stamp,commit)
        if any(commit[k]!=row[k] for k in ('token_sha256','drafted','accepted')):
            raise ValueError('rollback commit mismatch')
        row.update(commit)
        row.update(live=True,width=k13_spec_width,recurrence=k11_counts('baseline'),
                   verification=[list(map(int,s.split())) for s in audit.read_text().splitlines()],
                   rejected=row['drafted']-row['accepted'])
        k15_validate_draft(row,k13_spec_width)
        exact=bool(ids==base_ids and row['output_sha256']==base_row['output_sha256']
                   and row['token_sha256']==base_row['token_sha256'])
        out=dict(verified=False,attempted=False,exact=exact,scored=False,
                 token_sha256=row['token_sha256'],output_sha256=row['output_sha256'])
        if not row['drafted']:
            out['reason']='no_causal_draft'
        elif force.exists() or not proof.stat().st_size:
            out['reason']='injection_unavailable'
        else:
            pos,n,wrong=map(int,proof.read_text().split())
            start,count,rejected,ckpt=row['verification'][0]
            if (pos,n)!=(start,count) or wrong<0 or wrong==base_ids[pos]:
                raise ValueError('invalid private rejection proof')
            passed=bool(exact and rejected==n and 9-pos-1>0)
            out.update(attempted=True,verified=passed,position=pos,draft=n,rejected=rejected,
                       checkpoint=bool(ckpt),tokens_after_correction=9-pos-1,
                       reason='corrected' if passed else 'rollback_not_confirmed')
        emit('k15_rollback',**out)
        return out
    finally:
        for path in private:
            path.unlink(missing_ok=True)
