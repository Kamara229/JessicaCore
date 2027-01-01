"""Side-by-side causal controls on distinct CPU processes, one at a time."""
from k37prepare import read,replace
from k16_prior import SUFFIX,ROUTES


def patch(p):
    marker='import threading\n_stop37='
    source=read('k16_cycle.py').split('\n# RUNTIME\n',1)[1]
    p=replace(p,marker,'K16_EXPECT='+repr((SUFFIX,ROUTES))+'\n'+source+'\n\n'+marker)
    p=replace(p,'maps[t.name]=dict(shape=shape,quant=q,parameters=n,bytes=b)',
              '''maps[t.name]=dict(shape=shape,quant=q,parameters=n,bytes=b)
                if number==2:
                    maps[t.name]['offset']=int(t.data_offset)''')
    p=replace(p,"    return dict(native=native,scheduler=k15_witness(log),ple=_k141_ple_stats(log))",
              """    return dict(native=native,scheduler=k15_witness(log),ple=_k141_ple_stats(log),
                tile16=k16_tiles(log),layout16=k16_pool_stats(log),gather16=k16_ple_stats(log))""")
    # Keep the original three timings and the width test unchanged. A
    # diagnostic stop uses two new causal comparisons in place of another
    # favourable repetitive fixture. Full qualification still requires it.
    start=p.index("            k15_note_memory('k15_live')",p.index('def k15_cycle():'))
    end=p.index("            if ram_server.pid!=pid",start)
    probe=p[start:end]
    indented=''.join('    '+line for line in probe.splitlines(keepends=True))
    p=replace(p,probe,'''            k16_compare_anchor(out,blocks)
            out['controls16']=k16_controls(until,'candidate')
            r['paired16']=k16_pair(r['reference16'],out)
            emit('k16_pair',**r['paired16'])
            if not r['paired16']['exact']:
                raise ValueError('K16 output mismatch')
            if k15_route(out,blocks,{})['route']=='full':
'''+indented+'''            else:
                draft=r['draft15']=dict(skipped=True,active=False,exact=False,verified=False)
                out['natural']=dict(skipped=True,active=False,exact=False)
                out['rollback']=dict(scored=False,skipped=True,verified=False)
''')
    p=replace(p,"                if k15_cycle():",'''                k16_codec(maps,deadline-900)
                k16_reference(deadline-900)
                env.update(K16_POOL='1',K16_COMPUTE='1',K16_PLE='1')
                if k15_cycle():''')
    p=replace(p,"    emit('k15_'+stage,first9=", """    tag='k16_ref_' if env.get('K16_POOL')!='1' else 'k15_'
    emit(tag+stage,tile16=row['tile16'],layout16=row['layout16'],gather16=row['gather16'],first9=""")
    # Preserve the meaning of the separate legacy quad comparison.
    p=replace(p, "        e['K14_QUAD']='1'", """        e['K14_QUAD']='1'
        e.pop('K16_COMPUTE',None)""")
    # Record actual dispatch for the full single-token baseline as well.
    p=replace(p,"        run['scheduler15']=k15_witness(logs)", """        run['scheduler15']=k15_witness(logs)
        run.update(layout16=k16_pool_stats(logs),gather16=k16_ple_stats(logs),tile16=k16_tiles(logs))""")
    compile(p,'k16-cycle','exec')
    return p


# RUNTIME
K16_TASKS=(('ru','Столица России'),('code','def add(a, b):'))


def k16_compare_anchor(out,blocks):
    x=out['suffix']
    routes=[w.get('routes_sha256') for w in blocks['rows'] if w['width']==1 and w.get('exact')]
    if (not blocks['complete'] or routes!=[K16_EXPECT[1]]
            or (x['token_sha256'],x['output_sha256'])!=K16_EXPECT[0]):
        raise ValueError('K16 prior output or routing mismatch')


def k16_controls(until,arm):
    rows=[]
    for label,prompt in K16_TASKS:
        k14_budget(until,120)
        stage='k16_'+arm+'_'+label
        k15_note_memory(stage)
        ids,row=k15_greedy_request(prompt,until,6)
        graphs=[json.loads(line) for line in (root/'k11-graphs.jsonl').read_text().splitlines()]
        events=[list(map(int,line.split())) for line in (root/'k11-server.txt').read_text().splitlines()]
        pre,steps,_=k11p_clock(graphs,events,len(ids))
        row.update(id=label,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                   decode=k11p_stats(steps),steps=steps,prefill=pre,recurrence=k11_counts('baseline'),
                   peak=k15_note_memory(stage+'_done'),scored=False)
        rows.append(row)
        emit('k16_control',arm=arm,task=label,tokens=len(ids),fingerprint=row['token_sha256'],
             interval_tps=row['decode']['interval_tps'],peak=row['peak'],scored=False)
    return rows


def k16_pair(old,new):
    speeds={}
    parity={}
    def add(key,a,b,metric):
        parity[key]=all(a[x]==b[x] and len(a[x])==64 for x in ('token_sha256','output_sha256'))
        left,right=a[metric],b[metric]
        if min(left['interval_tps'],right['interval_tps'])<=0:
            raise ValueError('K16 invalid rate')
        speeds[key]=dict(reference=left['interval_tps'],candidate=right['interval_tps'],
                  ratio=right['interval_tps']/left['interval_tps'],mean_ms=right['mean_ms'],
                  expert_MB=right['expert_read_MB_per_step'],parts_ms=right['mean_ms_by_component'])
    for k,n in [('cold',9),('warm',9),('suffix',17)]:
        for report in (old,new):
            x=report[k]
            k15_check_trace(x,n)
            if n==17 and (x['token_sha256'],x['output_sha256'])!=K16_EXPECT[0]:
                raise ValueError('incorrect greedy continuation')
        add(k,old[k],new[k],'last8')
    for (key,prompt),a,b in zip(K16_TASKS,old['controls16'],new['controls16'],strict=True):
        for row in (a,b):
            steps=row['steps']
            if (row['id']!=key or row['prompt_sha256']!=hashlib.sha256(prompt.encode()).hexdigest()
                    or row['tokens']!=6 or len(steps)!=5 or row['max_decode_batch']!=1
                    or row['drafted'] or row['accepted'] or row['scored'] is not False
                    or row['recurrence']['hist']!=[6,0,0,0,0] or row['recurrence']['changed']
                    or not 0<row['peak']<=16_000_000_000 or row['decode']!=k11p_stats(steps)
                    or any(s['interval_ns']<=0 or sum(s[k] for k in K11P_TABLE)!=s['interval_ns'] for s in steps)
                    or not math.isclose(sum(s['interval_ns'] for s in steps)/1e6,
                                        row['server_decode_ms'],rel_tol=.02,abs_tol=10)):
                raise ValueError('K16 control trace')
        add(key,a,b,'decode')
    return dict(speeds=speeds,parity=parity,exact=all(parity.values()),scored=False,
         order=['reference','candidate'],scope='Same host, fresh process and KV, storage and OS cache may persist.')


def k16_reference(until):
    k14_budget(until,3000)
    for k in ('K16_POOL','K16_COMPUTE','K16_PLE'):
        env.pop(k,None)
    out=r['reference16']=r['cycle15']=dict(scored=False,complete=False)
    env['K15_LIVE']='1'
    try:
        with k14_server('A','control16',until,width=K15_WIDTH,blocks=True) as (pid,config):
            seed=k15_greedy('cold',until,config)
            out['mapped']=local_mappings(pid,md,archive,document,source_stamps)
            if k15_greedy('warm',until,config)!=seed:
                raise ValueError('K16 baseline replay')
            out['blocks']=k15_blocks(K15_PROMPT,seed,until)
            if k15_greedy('suffix',until,config,17)[:9]!=seed:
                raise ValueError('K16 baseline continuation')
            k16_compare_anchor(out,out['blocks'])
            out['controls16']=k16_controls(until,'reference')
            if ram_server.pid!=pid or ram_server.poll() is not None:
                raise RuntimeError('K16 reference disappeared')
    finally:
        env.pop('K15_LIVE',None)
    out['complete']=True
    r.pop('cycle15')
    r.pop('blocks15')
    stream_sample('k16_reference_done')
    emit('k16_reference_done',rates=[out[k]['last8']['interval_tps'] for k in ('cold','warm','suffix')],
         controls=len(out['controls16']),memory=_k12_mem(),scored=False)
