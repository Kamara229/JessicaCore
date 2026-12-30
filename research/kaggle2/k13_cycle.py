"""Independent paired holdouts, then single-dialogue verification diagnostics."""

K13_EXTRA=[
    dict(id='py-bind',domain='code',kind='numbers',target=[6,3],limit=64,
         prompt='Python 3. What two integers does this print? Answer with just the two integers.\na = [lambda: i for i in range(3)]\nb = [lambda i=i: i for i in range(3)]\nprint(sum(f() for f in a), sum(f() for f in b))'),
    dict(id='py-alias',domain='code',kind='numbers',target=[7,3],limit=64,
         prompt='Python 3. Give only the two printed integers.\nx = [[1]] * 3\ny = [r[:] for r in x]\nx[0].append(6)\ny[1] += [2]\nprint(sum(x[2]), sum(map(len, y)) - 1)'),
    dict(id='math-seats',domain='math',kind='numbers',target=[10],limit=64,
         prompt='Сколькими способами можно выбрать 3 места в ряду из 7 мест, если никакие два выбранных места не соседние? Ответь только одним числом.'),
    dict(id='math-change',domain='math',kind='numbers',target=[900],limit=64,
         prompt='После повышения цены на 25 процентов и последующей скидки 12 процентов товар стоит 990 рублей. Сколько рублей он стоил изначально? Ответь только числом.'),
    dict(id='logic-line',domain='logic',kind='output',target='DBAC',limit=64,
         prompt='Place A, B, C, D in a line. B is immediately before A. C comes after A. D is before B. Give just the four letters, no spaces.'),
    dict(id='logic-match',domain='logic',kind='output',target='321',limit=64,
         prompt='У Алисы, Бориса и Веры разные номера от 1 до 3. У Бориса чётный номер. Номер Алисы больше номера Веры. Напиши номера Алисы, Бориса, Веры в этом порядке подряд без пробелов и пояснений.'),
]


def k13_diagnostics():
    global k11p_variant
    until=deadline-900
    startup=r['pool_startup']
    mask=str(r['kernel_trial']['mask'])
    r['extra_controls']=dict(reference=[],candidate=[])
    width=0
    log=root/'pool.log'
    saved=root/'k13-main.log'
    log.replace(saved)
    try:
        if ram_server is not None and ram_server.poll() is None:
            raise RuntimeError('primary server still active')
        for mode in ('reference','candidate'):
            k11p_variant='extra_'+mode
            stream_sample(k11p_variant)
            if until-time.monotonic()<600:
                raise TimeoutError('diagnostics time')
            env['K13_CPU_MASK']='0' if mode=='reference' else mask
            env['K13_BLOCKS']='1'
            ctl38('O')
            try:
                pid=ram_start('pool',until)
                for task in K13_EXTRA:
                    ctl38('O')
                    k11p_clear(root)
                    row=ram_ask(pid,task,until,'pool')
                    row['recurrence']=k11_counts('baseline')
                    r['extra_controls'][mode].append(row)
                    emit('k13_extra',variant=mode,**{k:row.get(k) for k in
                         ('id','tokens','correct','finish','answer_sha256','failure')})
                if mode=='candidate':
                    emit('k13_extra_done',pairs=6)
                    width=k13_blocks(until)
                    r['block_kernel_used_mask']=k13_used(log.read_text(errors='replace'))
                    emit('k13_blocks_done',selected=width,used=r['block_kernel_used_mask'])
            finally:
                ram_stop()
    except Exception as exc:
        import traceback
        r['probe_error']=dict(kind=type(exc).__name__,frames=[(f.name,f.lineno)
            for f in traceback.extract_tb(exc.__traceback__)[-6:]])
        emit('k13_diagnostic_error',**r['probe_error'])
    finally:
        env.pop('K13_BLOCKS',None)
        env['K13_CPU_MASK']=mask
        r['pool_startup']=startup
        saved.replace(log)
        k11p_variant='baseline'
    if width:
        k13_speculate(width,until)
    else:
        r['speculation']=dict(attempted=False,verified=False,skip='no_eligible_block',promotion=False)
    emit('k13_diagnostics_done',width=width,verified=r['speculation']['verified'])


def k13_extended(report,gate):
    extra=report.get('extra_controls',{})
    def valid(row):
        return (row.get('finish')=='stop' and not row.get('failure') and not row.get('error')
                and type(row.get('correct')) is bool and 0<row.get('tokens',0)<=64
                and len(row.get('answer_sha256',''))==64 and
                row.get('recurrence',{}).get('hist')==[row['tokens'],0,0,0,0])
    ids=[x['id'] for x in K13_EXTRA]
    a,b=[extra.get(k,[]) for k in ('reference','candidate')]
    paired=all([x.get('id') for x in seq]==ids and all(map(valid,seq)) for seq in (a,b))
    delta=[x['id'] for x,y in zip(a,b) if any(x.get(k)!=y.get(k)
           for k in ('answer_sha256','tokens','finish','correct'))] if paired else None
    losses=[x['id'] for x,y in zip(a,b) if x['correct'] and not y['correct']] if paired else None
    trials=report.get('block_trials',[])
    width=k13_choose_block(trials)
    blocks=sorted(x.get('width',0) for x in trials if x.get('verified') and x.get('positions')==64)==[1,2,4,8,16]
    pilot=report.get('speculation',{})
    live=bool(width and pilot.get('width')==width and pilot.get('verified') and pilot.get('rollback')
              and pilot.get('real_drafted',0)>0 and len(pilot.get('rows',[]))==6
              and all(x.get('exact') for x in pilot['rows']))
    kernels=report.get('kernel_trial',{})
    measured=bool(report.get('hybrid',{}).get('reason') and len(kernels.get('trials',[]))==6
                  and all(not t['selected'] or t['exact'] for t in kernels['trials']))
    complete=bool(not report.get('probe_error') and blocks and measured and paired and (not width or live))
    quality=bool(gate['quality_passed'] and paired and not delta)
    rates=[127000/x['predicted_ms'] for x in report['arms'][0]['rows'][1:4]
           if x.get('tokens')==128 and x.get('finish')=='length' and (x.get('predicted_ms') or 0)>0]
    full=len(rates)==3
    gate.update(server_min_tps=min(rates) if full else None,
                server_median_tps=statistics.median(rates) if full else None,
                speed_target=bool(full and min(rates)>=10 and gate['speed_target']))
    gate.update(extra_paired=paired,extra_changed=delta,extra_regressions=losses,
                extra_correct=[sum(x.get('correct') is True for x in seq) for seq in (a,b)],
                quality_passed=quality,blocks_complete=blocks,selected_width=width,live_verified=live,
                diagnostics_complete=complete,goal_met=bool(gate['goal_met'] and gate['speed_target'] and quality and complete))
    return gate
