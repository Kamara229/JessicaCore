"""Kamara 1.4. Paired single-dialogue measurements; no weights or generated text exported."""
import hashlib
import json
import math
import statistics
import time
from contextlib import contextmanager


def patch(p,replay=''):
    from k37prepare import read, replace
    if replay not in ('','B','C','D','E'):
        raise ValueError('invalid replay mode')
    source=read('k14_cycle.py').split('\n# K14_CYCLE_RUNTIME\n',1)[1]
    seam='import threading\n_stop37='
    p=replace(p,seam,"K14_REPLAY="+repr(replay)+"\n"+source+"\n"+seam)
    p=replace(p,'Kamara 1.3 Local Pool','Kamara 1.4 Local Pool')
    seam='                r["block_patch_sha256"]=k13_patch_blocks(src)'
    p=replace(p,seam,seam+'\n                r["token_patch_sha256"]=k14_token_patch(src)')
    seam='    before = ram_probe(pid)\n    samples = [before]'
    p=replace(p,seam,"""
    (root/'k14-token.tmp').unlink(missing_ok=True)
    (root/'k14-token.tmp').touch(mode=0o600,exist_ok=False)
"""+seam)
    seam='            answer, row = ram_parse(reply,stamp)'
    p=replace(p,seam,seam+"\n            k14_read_tokens(root/'k14-token.tmp',row)")
    # Pilot keeps a separate forced-rejection fixture that never enters throughput.
    seam="              ('rollback','amber cobalt silver navy orange violet"
    p=replace(p,seam,"              ('logic','If every red item is numbered and no numbered item is heavy, then a red item'),\n"+seam)
    p=replace(p,"('prose','A city built beside a tidal river must plan for the next flood. Its first priority is')",
                "('prose','На берегу старой реки стоял дом, в котором каждую весну')")
    p=replace(p,'Two held-out 32-token completions.','Three held-out 32-token completions.')
    p=replace(p,"len(pilot.get('rows',[]))==6","len(pilot.get('rows',[]))==8")
    # A separate holdout compares the auto-mask with the original kernels.
    p=replace(p,"                k12_cycle()\n                k13_diagnostics()",
              """                k14_configure('A')
                k12_cycle()
                k13_diagnostics()
                k14_cycle()""")
    seam="    g=k13_extended(r,k12_gate(r,suite,stream_gate,K11_REFERENCE))"
    p=replace(p,seam,"    g=k14_gate(r,k13_extended(r,k12_gate(r,suite,stream_gate,K11_REFERENCE)))")
    seam="    peaks = [io_session['peak_bytes']]"
    p=replace(p,seam,seam+"\n    peaks.append(r.get('cycle14',{}).get('request_peak',0))")
    compile(p,'k14-cycle','exec')
    return p


# K14_CYCLE_RUNTIME
from contextlib import contextmanager

# Frozen before any probing; these are never used to choose the fastest configuration.
K14_NEW=[
    ('logic','order','В очереди ровно четверо. T стоит перед P, R сразу за P, S последний. Напиши порядок четырьмя латинскими буквами без пробелов.','TPRS'),
    ('logic','code','A 3-digit code uses 1, 2, 3 once each. The first digit exceeds the second. The last is twice the first minus 1. Give only the code.',[213]),
    ('logic','truth','Ровно одно из утверждений верно. А говорит «приз в B». B говорит «приз не в C». C говорит «приз не в B». В какой из коробок A, B, C приз? Только латинская буква.','C'),
    ('logic','days','The day before yesterday was Monday. How many days from today to the next Saturday? Integer only.',[3]),
    ('logic','sets','Из 28 человек 17 знают Python, 14 знают SQL, трое не знают ни одного из этих языков. Сколько знают оба? Только число.',[6]),
    ('logic','chain','Each of four jobs K,L,M,N has a distinct rank 1..4. K ranks higher than M, M higher than L, N ranks second. Rank 1 is highest. Give ranks in K,L,M,N order, four digits.',[1432]),
    ('engineering','gear','Шестерня с 18 зубьями вращается со скоростью 900 об/мин и приводит колесо с 54 зубьями. Частота вращения колеса в об/мин по модулю? Только число.',[300]),
    ('engineering','flow','Two pumps deliver 18 and 12 litres per minute. A drain removes 5 litres per minute. Minutes to fill 500 litres from empty? Number only.',[20]),
    ('engineering','power','Два резистора 6 Ом и 12 Ом параллельно подключены к 12 В. Общая мощность в ваттах? Выведи только число.',[36]),
    ('engineering','time','Task X takes 6 h. Task Y takes 4 h and starts with X. Z takes 5 h after Y. W needs both X and Z complete and takes 2 h. Earliest finish hour? Number only.',[11]),
    ('engineering','tolerance','Диаметр отверстия от 20,04 до 20,07 мм, диаметр вала от 19,99 до 20,01 мм. Минимальный диаметральный зазор в мкм? Только число.',[30]),
    ('engineering','rate','A machine makes 120 parts per hour. 5 percent fail inspection. At a constant rate, how many good parts after 3 hours? Integer only.',[342])
]


def k14_tasks():
    return [dict(id='new-'+d+'-'+k,domain=d,prompt=p,target=v,limit=96,
                 kind='output' if isinstance(v,str) else 'numbers') for d,k,p,v in K14_NEW]


def k14_token_patch(src):
    path=src/'tools/server/server-context.cpp'
    text=path.read_text()
    marker='    bool process_token(completion_token_output & result, server_slot & slot) {'
    if text.count(marker)!=1:
        raise ValueError('unexpected emitted token hook')
    # This function sees only committed tokens, including accepted draft tokens.
    # Same timer and private file in every arm. Keep only the hash and summary.
    body=r"""
        if (const char * dir = std::getenv("K11_DIR")) {
            const auto path = std::string(dir)+"/k14-token.tmp";
            if (std::filesystem::exists(path)) {
                auto tick = k11timing::now();
                FILE * f = std::fopen(path.c_str(), "a");
                GGML_ASSERT(f);
                std::fprintf(f,"%lld %d %lld %lld\n", (long long)tick, (int)result.tok,
                             (long long)slot.stats.n_draft_tokens, (long long)slot.stats.n_draft_accepted);
                std::fclose(f);
            }
        }
"""
    path.write_text(text.replace(marker,marker+body))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def k14_read_tokens(path,row):
    try:
        stamps=[list(map(int,line.split())) for line in path.read_text().splitlines()]
    finally:
        path.unlink(missing_ok=True)
    if not stamps or len(stamps)!=row['tokens'] or any(len(x)!=4 or min(x)<0 for x in stamps):
        raise ValueError('incomplete committed token clock')
    ids=[s[1] for s in stamps]
    gaps=[(b[0]-a[0])/1e6 for a,b in zip(stamps,stamps[1:])]
    draft,accept=stamps[-1][2:]
    if (gaps and (min(gaps)<0 or sum(gaps)<=0)) or accept>draft:
        raise ValueError('invalid committed token evidence')
    row.update(token_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
               interval_ms=sum(gaps),p95_ms=sorted(gaps)[math.ceil(.95*len(gaps))-1] if gaps else None,
               drafted=draft,accepted=accept,intervals=len(gaps),
               tps=1000*len(gaps)/sum(gaps) if gaps else None)


def k14_same(a,b):
    return (all(a.get(k)==b.get(k) for k in
            ('id','answer_sha256','token_sha256','finish','tokens','correct','passed','total','domain'))
            and all(len(a.get(k,''))==64 for k in ('answer_sha256','token_sha256')))


def k14_budget(until,reserve):
    if until-time.monotonic()<reserve:
        raise TimeoutError('K14 preserving readback and shutdown reserve')
    if io_session.get('missing') or max(io_session['peak_bytes'],io_session.get('kernel_peak_bytes') or 0)>16_000_000_000:
        raise RuntimeError('K14 incomplete or over memory limit')


@contextmanager
def k14_server(mode,stage,until,width=0,blocks=False,mask=None):
    global k13_spec_width,k11p_variant
    k14_budget(until,120)
    if ram_server is not None and ram_server.poll() is None:
        raise RuntimeError('concurrent server forbidden')
    startup=r.get('pool_startup')
    prior=env['K13_CPU_MASK']
    k11p_variant='k14_'+stage
    try:
        stream_sample(k11p_variant)
        if blocks:
            env['K13_BLOCKS']='1'
        if mask is not None:
            env['K13_CPU_MASK']=str(mask)
        k13_spec_width=width
        ctl38('O')
        k14_configure(mode)
        pid=ram_start('pool',until)
        if (Path('/proc')/str(pid)/'cgroup').read_bytes()!=Path('/proc/self/cgroup').read_bytes():
            raise ValueError('server outside session')
        evidence=k14_verify_process(pid)
        emit('k14_server',mode=mode,phase=stage,width=width,config=evidence)
        yield pid,evidence
    finally:
        ram_stop()
        k11p_variant='baseline'
        r['pool_startup']=startup
        env.pop('K13_BLOCKS',None)
        env['K13_CPU_MASK']=prior
        k13_spec_width=0
        (root/'k14-token.tmp').unlink(missing_ok=True)


def k14_request(pid,task,mode,until,speed=False):
    k14_budget(until,30)
    ctl38('O')
    k11p_clear(root)
    x=ram_ask(pid,task,until,'pool')
    counter=k11_counts('baseline')
    x['recurrence']=counter
    if not k13_spec_width and counter['hist']!=[x['tokens'],0,0,0,0]:
        raise ValueError('incomplete ordinary OFF trace')
    if counter['changed'] or counter['peak_relative']:
        raise ValueError('recurrence enabled')
    if not x.get('peak_sampled_cgroup_bytes') or x['peak_sampled_cgroup_bytes']>16_000_000_000:
        raise ValueError('unconfirmed memory limit')
    cycle=r['cycle14']
    cycle['request_peak']=max(cycle['request_peak'],x['peak_sampled_cgroup_bytes'])
    if speed:
        graphs=[json.loads(line) for line in (root/'k11-graphs.jsonl').read_text().splitlines()]
        events=[list(map(int,line.split())) for line in (root/'k11-server.txt').read_text().splitlines()]
        first=next(e[3] for e in events if e[:2]==[2,1])
        for name,g in [('prefill',[a for a in graphs if a['end_ns']<=first]),
                       ('decode',[a for a in graphs if a['start_ns']>=first])]:
            if not g:
                raise ValueError('missing request profile')
            ops,e=k11p_totals(g)
            x[name]=dict(attention_ms=ops['attention']/1e6,sync_ms=ops['sync']/1e6,
                         compute_ms=e['compute_ns']/1e6,read_bytes=e['bytes'],reload_bytes=e['reload_bytes'],
                         wait_ms=e['lean_wait_ns']/1e6)
        x['max_batch']=max([0]+[e[1] for e in events if e[0]==1])
        x['kernel_tiles']=k14_used((root/'pool.log').read_text(errors='replace'))
        x['server_tps']=127000/x['predicted_ms'] if x.get('predicted_ms') else None
    emit('k14_result',mode=mode,**{k:x.get(k) for k in ('id','finish','tokens','correct','answer_sha256',
         'token_sha256','tps','server_tps','p95_ms','ttft_s','wall_s','drafted','accepted','max_batch',
         'peak_sampled_cgroup_bytes','kernel_tiles')})
    return x


def k14_block_checks(out,until):
    global k14_block_prompt
    original=r.get('block_trials',[])
    diagnostics=out['blocks']={'A':original}
    width=k13_choose_block(original)
    try:
        for key,arm,mask,prompt in (
           ('off','A',0,None),('B','B',None,None),
           ('alternate','A',None,'В исследовательском отделе работают три инженера. Каждый должен проверить чертежи соседнего участка. Для составления подробного плана проверки сначала необходимо ')):
            k14_block_prompt=prompt
            k14_budget(until,600)
            with k14_server(arm,'blocks_'+key,until,blocks=True,mask=mask):
                k13_blocks(until)
                diagnostics[key]=r['block_trials']
                emit('k14_block_pass',arm=key,exact=[x['width'] for x in r['block_trials'] if x.get('exact')])
    finally:
        k14_block_prompt=None
        r['block_trials']=original
    pilot=r.get('speculation',{})
    out['block_complete']=all(sorted(x['width'] for x in v if x.get('verified')
                               and x.get('positions')==64)==[1,2,4,8,16] for v in diagnostics.values())
    ok=bool(width and out['block_complete'] and pilot.get('verified') and pilot.get('rollback')
            and pilot.get('width')==width and pilot.get('real_drafted',0)>0)
    def passed(key):
        return all(any(x.get('exact') and x['width']==w for x in diagnostics[key]) for w in (1,width))
    return width if ok and all(passed(k) for k in ('A','alternate','B')) else 0


def k14_speed_stats(rows,reference,mode):
    ids=['speed-1','speed-2','speed-3']
    valid=bool([x.get('id') for x in rows]==ids and all(
        x.get('tokens')==128 and x.get('finish')=='length' and x.get('intervals')==127
        and all(type(x.get(k)) in (float,int) and 0<x[k]<1e8 for k in
                ('interval_ms','tps','predicted_ms','wall_s','ttft_s'))
        and math.isclose(x['tps'],127000/x['interval_ms'],rel_tol=1e-8)
        and x['wall_s']*1000+1>=x['interval_ms']
        and x.get('process',{}).get('matched') is True and 0<x.get('peak_sampled_cgroup_bytes',0)<=16_000_000_000
        for x in rows))
    if not valid:
        return dict(valid=False,exact=False,eligible=False)
    exact=len(reference)==3 and all(k14_same(a,b) for a,b in zip(reference,rows))
    # Require a positive witness before crediting any nontrivial optimized path.
    used=bool((mode not in ('B','E') or any(x.get('kernel_tiles',0)>0 for x in rows))
              and (mode!='D' or any(x.get('drafted',0)>0 and x.get('max_batch',0)>1 for x in rows)))
    return dict(valid=True,exact=exact,eligible=exact and used,used=used,
                median_tps=statistics.median(x['tps'] for x in rows),
                min_tps=min(x['tps'] for x in rows),
                median_wall_s=statistics.median(x['wall_s'] for x in rows),
                median_ttft_s=statistics.median(x['ttft_s'] for x in rows),
                read_MB_per_step=sum(x['decode']['read_bytes'] for x in rows)/381e6)


def k14_select(modes,replay):
    for mode,item in modes.items():
        item.update(k14_speed_stats(item['rows'],modes['A']['rows'],mode))
    if not modes['A']['eligible']:
        raise ValueError('invalid 1.4 paired baseline')
    base=modes['A']
    for mode,item in modes.items():
        item['speed_passed']=bool(mode!='A' and item['eligible'] and
            item['median_tps']>=1.1*base['median_tps'] and item['median_wall_s']<=base['median_wall_s'])
    options=[k for k,v in modes.items() if k!='A' and v['valid'] and (not replay or k==replay)]
    # Also test the strongest diagnostic comparator if no gain clears 10%.
    return max(options,key=lambda k:(modes[k]['speed_passed'],modes[k]['eligible'],
                                    modes[k]['exact'],modes[k]['median_tps']),default='')


def k14_control_diff(base,trial,ids):
    def ok(seq):
        return ([x.get('id') for x in seq]==ids and len(ids)==len(set(ids))==30 and all(
                x.get('finish')=='stop' and not x.get('error') and not x.get('failure') and
                type(x.get('correct')) is bool and x.get('tokens',0)>0
                and x.get('recurrence',{}).get('changed')==0 for x in seq))
    valid=ok(base) and ok(trial)
    changed=[a['id'] for a,b in zip(base,trial) if not k14_same(a,b)]
    losses=[a['id'] for a,b in zip(base,trial) if a.get('correct') and not b.get('correct')]
    return dict(controls_complete=valid,control_parity=valid and not changed,changed=changed,
                regressions=losses,scores=[[sum(x.get('correct') is True for x in rows[i:j])
                    for i,j in ((0,12),(12,18),(18,24),(24,30))] for rows in (base,trial)])


def k14_run(out,until):
    k14_budget(until,1800)
    width=out['draft_width']=k14_block_checks(out,until)
    if K14_REPLAY=='D' and not width:
        raise ValueError('cannot reproduce D without verified draft')
    letters='A'+K14_REPLAY if K14_REPLAY else ('ABCDE' if width else 'ABCE')
    if not width:
        out['draft_skip']='no verified, exact and repeatable block'
    modes=out['modes']={m:dict(rows=[],controls=[],width=width if m in 'DE' else 0) for m in letters}
    out['order']=[letters,letters[::-1],letters]
    for idx,order in enumerate(out['order'],1):
        for mode in order:
            item=modes[mode]
            with k14_server(mode,'speed_'+str(idx)+'_'+mode,until,item['width']) as (pid,evidence):
                warm=k14_request(pid,suite[0],mode,until)
                if warm['tokens']!=32 or warm['finish']!='length':
                    raise ValueError('short warmup')
                row=k14_request(pid,suite[idx],mode,until,True)
                row.update(process=evidence,warmup_sha256=warm['token_sha256'])
                item['rows'].append(row)
    best=out['selected']=k14_select(modes,K14_REPLAY)
    out['speed_passed']=bool(best and modes[best]['speed_passed'])
    emit('k14_speed_done',selected=best,passed=out['speed_passed'],width=width,
         modes={k:{name:v.get(name) for name in ('min_tps','median_tps','median_wall_s',
              'median_ttft_s','read_MB_per_step','exact','eligible','speed_passed')} for k,v in modes.items()})
    if not best:
        raise ValueError('no valid comparator')
    tasks=suite[4:]+K13_EXTRA+k14_tasks()
    ids=[t['id'] for t in tasks]
    out['suite_sha256']=hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest()
    a=modes['A']['controls']
    a.extend(r['arms'][0]['rows'][4:]+r['extra_controls']['candidate'])
    if len(a)!=18:
        raise ValueError('missing original controls')
    for mode in ('A',best):
        k14_budget(until,300)
        with k14_server(mode,'controls_'+mode,until,modes[mode]['width']) as (pid,evidence):
            for task in (tasks[18:] if mode=='A' else tasks):
                row=k14_request(pid,task,mode,until)
                modes[mode]['controls'].append(row)
    out.update(k14_control_diff(a,modes[best]['controls'],ids))
    # Also detect drift introduced by a process restart or timing-dependent cache.
    out['baseline_repeat']=all(k14_same(x,y) for x,y in zip(
        modes['A']['rows'],r['arms'][0]['rows'][1:4]))
    out['quality_passed']=out['control_parity'] and out['baseline_repeat'] and modes[best]['exact']
    emit('k14_controls_done',pairs=len(a),exact=out['quality_passed'],changed=out['changed'],
         regressions=out['regressions'],scores=out['scores'])
    out['complete']=bool(out['block_complete'] and out['controls_complete'] and
                         all(x.get('valid') for x in modes.values()))
    if out['complete'] and out['quality_passed'] and out['speed_passed']:
        out['repeatable_candidate']=best


def k14_cycle():
    import traceback
    out=r['cycle14']=dict(replay=K14_REPLAY,selected='',repeatable_candidate='',modes={},
        request_peak=0,complete=False,quality_passed=False,speed_passed=False)
    log=root/'pool.log'
    backup=root/'k14-original.log'
    log.replace(backup)
    try:
        k14_run(out,deadline-900)
    except Exception as exc:
        out['error']=dict(kind=type(exc).__name__,frames=[(f.name,f.lineno)
                for f in traceback.extract_tb(exc.__traceback__)[-6:]])
        emit('k14_cycle_error',**out['error'])
    finally:
        ram_stop()
        k14_configure('A')
        backup.replace(log)
        emit('k14_cycle_done',**{k:out[k] for k in ('replay','selected','repeatable_candidate',
                                         'complete','quality_passed','speed_passed','request_peak')})


def k14_gate(report,g):
    out=report.get('cycle14',{})
    modes=out.get('modes',{})
    candidate=out.get('selected','')
    winner=modes.get(candidate,{})
    complete=bool(g.get('diagnostics_complete') and out.get('complete') and candidate)
    quality=bool(g['quality_passed'] and complete and out.get('quality_passed'))
    # The first session may nominate a replay but cannot promote a configuration.
    eligible=bool(quality and g.get('technical') and g.get('memory_target') and g.get('timing_complete')
                  and out.get('speed_passed') and candidate==out.get('repeatable_candidate') and winner.get('eligible'))
    speed=bool(eligible and winner.get('min_tps',0)>=10)
    g.update(k14_complete=complete,k14_replay=out.get('replay',''),k14_selected=candidate,
             k14_candidate=candidate if eligible else '',k14_median=winner.get('median_tps'),
             k14_min=winner.get('min_tps'),k14_speed_passed=bool(out.get('speed_passed')),
             quality_passed=quality,speed_target=speed,goal_met=bool(speed and out.get('replay')==candidate),
             promotion=False)
    return g
