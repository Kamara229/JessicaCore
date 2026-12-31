"""A single CPU executor. Separate warm reuse, new work and causal verification."""
from k37prepare import replace,read
from k15_prior import TOKEN_SHA,OUTPUT_SHA


def patch(p):
    marker='import threading\n_stop37='
    source=read('k15_cycle.py').split('\n# RUNTIME\n',1)[1]
    # Generate a genuinely new continuation from the original two-word
    # prompt. Neither the old nor the newly generated IDs enter a request.
    i=p.index('def k141_short_row(')
    j=p.index('def k141_rate(',i)
    short=p[i:j]
    short=short.replace('k141_short_', 'k15_greedy_').replace('k141-short','k15-greedy')
    short=short.replace('row(result,elapsed,events)', 'row(result,elapsed,events,n)')
    for a,b in [('request(prompt,until):','request(prompt,until,n):'),('n_predict=9','n_predict=n'),
                ('len(ids)!=9','len(ids)!=n'),("times.get('predicted_n')!=9","times.get('predicted_n')!=n"),
                ("result.get('tokens_predicted')!=9","result.get('tokens_predicted')!=n"),
                ('accepted>=9','accepted>=n'),('8000/ms','1000*(n-1)/ms'),('9/elapsed','n/elapsed'),
                ('min(600,','min(1050,')]:
        short=replace(short,a,b)
    p=replace(p,marker,short+'K15_ANCHOR='+repr((TOKEN_SHA,OUTPUT_SHA))+'\n'+source+'\n\n'+marker)
    # The fallback in 1.4.1 spent 600 s on three tokens. Verify the one
    # selected direct path on source samples and independent holdouts.
    p=replace(p,"plans=[('direct',0),('buffered',0),('buffered',1),('direct',1)]",
               "plans=[('direct',0)]")
    # Keep the native pipeline active in scored runs as well, but never
    # let the private draft switch leak into the normal workload.
    start=p.index('                k141_screen()')
    finish=p.index('            except Exception as problem:',start)
    p=replace(p,p[start:finish],"""                env['K15_LOOKAHEAD']='1'
                if k15_cycle():
                    k12_cycle()
                    k13_diagnostics()
                    k14_cycle()
""")
    # Verify the new scheduler on the independent unassisted benchmark too.
    p=replace(p,"        run['read_queue']=lean_counts(logs)", """        run['read_queue']=lean_counts(logs)
        run['scheduler15']=k15_witness(logs)
        if not (run['scheduler15']['enabled'] and run['scheduler15']['verified']):
            packed=False""")
    # The first concurrent PLE snapshot can be a cache hit before
    # the populating worker records its fetch. Require the final fetch.
    p=replace(p,'if n!=c+f or not f or b!=(8<<20)','if n!=c+f or b!=(8<<20)')
    p=replace(p,'    return result\n\n\ndef _k141_choices',
              "    return result if result and result['fetched'] else None\n\n\ndef _k141_choices")
    compile(p,'k15-cycle','exec')
    return p


# RUNTIME
K15_PROMPT='Once upon'
K15_WIDTH=8


def k15_note_memory(stage):
    stream_sample(stage)
    _k14_safe(stage)
    return max(io_session['peak_bytes'],io_session.get('kernel_peak_bytes') or 0)


def k15_read_stats():
    log=(root/'pool.log').read_text(errors='replace')
    physical=local_io(log)
    native=(k141_witness(log,physical,r['hybrid']) if _k13_moe is not None
            else dict(verified=bool(physical.get('bytes')),source_bytes=physical.get('bytes')))
    return dict(native=native,scheduler=k15_witness(log),ple=_k141_ple_stats(log))


def k15_check_trace(row,n):
    steps=row['steps']
    if (len(steps)!=n-1 or row['tokens']!=n or row['max_decode_batch']!=1
            or row['drafted'] or row['accepted'] or row['recurrence']['hist']!=[n,0,0,0,0]
            or row['recurrence']['changed'] or row['recurrence']['peak_relative']
            or not row['process']['matched'] or row['process']['threads']!=4
            or not row['scheduler']['enabled'] or not row['scheduler']['verified']
            or not row['native']['verified'] or not row['ple']
            or not 0<row['observed_peak']<=16_000_000_000):
        raise ValueError('incomplete K15 trace')
    for s in steps:
        if (set(s)!=set(K11P_AUX+K11P_TABLE) or any(type(v)!=int or v<0 for v in s.values())
                or s['interval_ns']<=0 or sum(s[k] for k in K11P_TABLE)!=s['interval_ns']):
            raise ValueError('invalid single-step ledger')
    if (k11p_stats(steps)!=row['decode'] or k11p_stats(steps[-8:])!=row['last8']
            or not math.isclose(sum(s['interval_ns'] for s in steps)/1e6,
                                row['server_decode_ms'],rel_tol=.02,abs_tol=10)):
        raise ValueError('times do not reconcile')
    if row['first9']!=K15_ANCHOR[0] or n==9 and (
            row['token_sha256'],row['output_sha256'])!=K15_ANCHOR:
        raise ValueError('1.4.1 OFF fingerprint mismatch')


def k15_greedy(stage,until,process,n=9):
    k15_note_memory('k15_'+stage)
    k14_budget(until,120)
    ids,row=k15_greedy_request(K15_PROMPT,until,n)
    graphs=[json.loads(line) for line in (root/'k11-graphs.jsonl').read_text().splitlines()]
    events=[list(map(int,line.split())) for line in (root/'k11-server.txt').read_text().splitlines()]
    pre,steps,_=k11p_clock(graphs,events,len(ids))
    row.update(first9=k15_digest(ids[:9]),process=process,recurrence=k11_counts('baseline'),
               steps=steps,prefill=pre,decode=k11p_stats(steps),last8=k11p_stats(steps[-8:]),
               observed_peak=k15_note_memory('k15_after_'+stage),**k15_read_stats())
    r['cycle15'][stage]=row
    emit('k15_'+stage,first9=row['first9'],stage_tokens=n,matched=row['first9']==K15_ANCHOR[0],
         last8=row['last8'],scheduler=row['scheduler'],native=row['native'],peak=row['observed_peak'],
         first_ms=row['server_first_sample_ms'],wall_s=row['wall_s'],scored=False)
    k15_check_trace(row,n)
    return ids


def k15_route(out,blocks,draft):
    cold,warm,suffix=[out[k] for k in ('cold','warm','suffix')]
    for row,n in ((cold,9),(warm,9),(suffix,17)):
        k15_check_trace(row,n)
    complete,choice=k15_block_choice(blocks['rows'])
    reference=next((x for x in blocks['rows'] if x['width']==1 and x.get('exact')),None)
    parity=[x['width'] for x in blocks['rows'] if reference and x.get('verified') and x.get('exact')
            and x['routes_sha256']==reference['routes_sha256']]
    # Only new positions can decide whether to run the large suite. The
    # repeated prefix, known-block argmax and easy live prompt never qualify.
    fresh=suffix['steps'][-8:]
    estimate=k141_rate(fresh)
    possible=estimate['proceed'] or k141_rate(cold['steps'])['proceed']
    return dict(route='full' if possible else 'diagnostic_only',
                reason='ordinary_decode' if possible else 'both_short_and_new_suffix_slow',
                cold_tps=cold['decode']['interval_tps'],warm_tps=warm['decode']['interval_tps'],
                new_suffix_tps=suffix['last8']['interval_tps'],
                new_suffix_MB=suffix['last8']['expert_read_MB_per_step'],
                warm_MB=warm['decode']['expert_read_MB_per_step'],
                block_complete=complete,exact_widths=parity,block_choice=choice,
                draft_exact=draft.get('exact',False),draft_active=draft.get('active',False),
                diagnostic_only_sample=True)


def k15_cycle():
    until=deadline-900
    k14_budget(until,1800)
    conf=r['hybrid']
    if conf['selected'] and (conf['mode']!='direct' or conf['admit']!=0):
        raise ValueError('K15 verified direct reads required')
    policy=dict(mode='direct' if conf['selected'] else 'local',admit=0)
    out=r['cycle15']=dict(policy=policy,scored=False,complete=False,route='incomplete')
    env['K15_LIVE']='1'
    try:
        # Keep the same pool throughout. Each request disables prompt reuse.
        # The speculative generator is armed only on a live request.
        with k14_server('A','resident',until,width=K15_WIDTH,blocks=True) as (pid,config):
            out['startup_s']=r['pool_startup']['elapsed_s']
            seed=k15_greedy('cold',until,config)
            out['mapped']=local_mappings(pid,md,archive,document,source_stamps)
            warm=k15_greedy('warm',until,config)
            if warm!=seed:
                raise ValueError('resident replay changed committed IDs')
            blocks=k15_blocks(K15_PROMPT,seed,until)
            if not blocks['complete']:
                emit('k15_incomplete_blocks',rows=len(blocks['rows']))
            suffix=k15_greedy('suffix',until,config,17)
            if suffix[:9]!=seed:
                raise ValueError('unseen suffix changed its prefix')
            k15_note_memory('k15_live')
            # Prime a separate easy fixture only for the paired draft test.
            # Both timed arms see it after the first untimed pass.
            ids0,row0=k15_draft_request(K15_DRAFT_PROMPT,until)
            out['prime']=row0
            ids1,row1=k15_draft_request(K15_DRAFT_PROMPT,until)
            if ids0!=ids1:
                raise ValueError('unstable draft baseline')
            ids2,row2=k15_draft_request(K15_DRAFT_PROMPT,until,live=True)
            draft=r['draft15']=k15_draft_compare(ids1,row1,ids2,row2,K15_WIDTH)
            # Check live speculative behavior on ordinary prose as well.
            natural,ordinary=k15_draft_request(K15_PROMPT,until)
            proposed,live=k15_draft_request(K15_PROMPT,until,live=True)
            if natural!=seed:
                raise ValueError('external anchor changed after live test')
            out['natural']=k15_draft_compare(natural,ordinary,proposed,live,K15_WIDTH)
            out['rollback']=k15_rollback(until,ids1,row1)
            if ram_server.pid!=pid or ram_server.poll() is not None:
                raise RuntimeError('executor changed')
            emit('k15_live_done',fixture_active=draft['active'],fixture_exact=draft['exact'],
                 natural_active=out['natural']['active'],natural_exact=out['natural']['exact'],
                 rollback_verified=out['rollback']['verified'],
                 scored=False)
    finally:
        env.pop('K15_LIVE',None)
    out['final']=k15_read_stats()
    assessment=k15_route(out,blocks,draft)
    out.update(assessment=assessment,route=assessment['route'],
               complete=bool(blocks['complete'] and out['final']['scheduler']['verified']
                             and out['final']['native']['verified']))
    if not out['complete']:
        raise ValueError('K15 incomplete experimental evidence')
    emit('k15_route',**assessment)
    return out['route']=='full'
