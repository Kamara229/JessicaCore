"""Join sampler boundaries with CPU graphs, and keep only counters in reports."""
import json
import math
import statistics

K11P_OPS='moe attention router shared output ple norm recur other sync overhead'.split()
K11P_MOE='plan_ns lean_plan_ns fill_ns sync_ns compute_ns setup_ns'.split()
K11P_TABLE='io_path packed_compute expert_sync expert_plan expert_setup expert_other attention router shared output ple norm recur other sync overhead engine sampler server'.split()
K11P_AUX='interval_ns process_cpu_ns inblock majflt voluntary involuntary actual_io_bytes reload_bytes calls hits misses reloads lean_used fill_ns lean_wait_ns fill_wait_ns moe_wait_ns other_mm_ns'.split()


def k11p_totals(graphs):
    ops=dict.fromkeys(K11P_OPS,0)
    sub=dict.fromkeys(K11E_FIELDS,0)
    for g in graphs:
        if (set(g['buckets'])!=set(ops) or sum(g['buckets'].values())!=g['ns']
            or g['ns']!=g['end_ns']-g['start_ns'] or len(g['k11e'])!=len(sub)
            or min(list(g['buckets'].values())+g['k11e'])<0):
            raise ValueError('invalid graph accounting')
        for k in ops:
            ops[k]+=g['buckets'][k]
        for name,value in zip(K11E_FIELDS,g['k11e']):
            sub[name]+=value
    if (sum(sub[k] for k in K11P_MOE)>ops['moe'] or sub['lean_wait_ns']>sub['lean_plan_ns']
            or sub['fill_wait_ns']>sub['sync_ns']):
        raise ValueError('overlapping MoE timing')
    return ops,sub


def k11p_clock(graphs,events,tokens):
    # Kind 0 is prefill (including a 1-token tail), 1 decode, 2 sampler+accept.
    # The first prediction comes from the prompt, leaving N-1 decode intervals.
    if (not events or any(len(e)!=9 or e[0] not in (0,1,2) or e[3]<e[2] for e in events)
        or any(a[3]>b[2] for a,b in zip(events,events[1:]))
        or any(a['end_ns']>b['start_ns'] for a,b in zip(graphs,graphs[1:]))):
        raise ValueError('missing or unordered CPU timeline')
    samples=[i for i,e in enumerate(events) if e[0]==2]
    if (not samples or samples[-1]!=len(events)-1 or samples[0]==0 or
            [events[i][1] for i in samples]!=list(range(1,tokens+1))
            or any(e[0]!=0 for e in events[:samples[0]])):
        raise ValueError('incomplete server sample boundaries')
    first=events[samples[0]]
    split=next((i for i,g in enumerate(graphs) if g['end_ns']>first[3]),len(graphs))
    if not split or graphs[split-1]['end_ns']>first[2]:
        raise ValueError('missing prefill graphs or sampler overlap')
    if (any(e[1]<=0 for e in events[:samples[0]]) or any(
            not any(e[2]<=g['start_ns']<=g['end_ns']<=e[3] for e in events[:samples[0]])
            for g in graphs[:split])):
        raise ValueError('graph outside synchronous prefill')
    prompt,pio=k11p_totals(graphs[:split])
    prefill=dict(batch_tokens=sum(e[1] for e in events[:samples[0]]),graphs=split,
                 server_ms=(first[3]-events[0][2])/1e6,graph_ms={k:v/1e6 for k,v in prompt.items()},
                 expert_bytes=pio['bytes'],expert_reload_bytes=pio['reload_bytes'])
    steps=[]
    j=split
    for i,p in zip(samples[1:],samples):
        if i!=p+2 or events[i-1][:2]!=[1,1]:
            raise ValueError('unexpected batch or sampling mode')
        prev,call,now=events[p],events[i-1],events[i]
        start=j
        while j<len(graphs) and graphs[j]['end_ns']<=now[3]:
            j+=1
        group=graphs[start:j]
        if not group or group[0]['start_ns']<call[2] or group[-1]['end_ns']>call[3]:
            raise ValueError('graph outside synchronous decode')
        ops,e=k11p_totals(group)
        if (e['projections']!=144 or sum(g['experts'] for g in group)!=144
                or max(g['batch'] for g in group)!=1):
            raise ValueError('missing single-token packed projection coverage')
        duration=now[3]-prev[3]
        stats=dict(interval_ns=duration,process_cpu_ns=now[4]-prev[4],
                   inblock=now[5]-prev[5],majflt=now[6]-prev[6],
                   voluntary=now[7]-prev[7],involuntary=now[8]-prev[8],
                   actual_io_bytes=e['bytes'],reload_bytes=e['reload_bytes'],
                   moe_wait_ns=sum(g['moe_wait_ns'] for g in group),
                   other_mm_ns=sum(g['other_mm_ns'] for g in group))
        for key in ('calls','hits','misses','reloads','lean_used','fill_ns','lean_wait_ns','fill_wait_ns'):
            stats[key]=e[key]
        engine=call[3]-call[2]
        sample=now[3]-now[2]
        cpu=engine-sum(ops.values())
        moe=ops.pop('moe')
        # The I/O path includes enqueue, prefetch, payload copies and the
        # post-fill barrier. It is an optimistic elimination scenario, NOT
        # a measure of physical disk latency. Both waits are nested in it.
        spans=dict(ops,io_path=e['lean_plan_ns']+e['fill_ns']+e['fill_wait_ns'],
                   packed_compute=e['compute_ns'],expert_sync=e['sync_ns']-e['fill_wait_ns'],
                   expert_plan=e['plan_ns'],expert_setup=e['setup_ns'],
                   expert_other=moe-sum(e[k] for k in K11P_MOE),engine=cpu,
                   sampler=sample,server=duration-engine-sample)
        if (set(spans)!=set(K11P_TABLE) or sum(spans.values())!=duration or duration<=0
                or min(spans.values())<0 or min(stats.values())<0):
            raise ValueError('invalid token ledger')
        steps.append(dict(stats,**spans))
    if j!=len(graphs):
        raise ValueError('unassigned graph')
    return prefill,steps,[i>=split for i in range(len(graphs))]


def k11p_stats(steps):
    if not steps:
        raise ValueError('no decode intervals')
    n=len(steps)
    times=sorted(row['interval_ns']/1e6 for row in steps)
    def mean_ns(k):
        return sum(row[k] for row in steps)/n/1e6
    ms={k:mean_ns(k) for k in K11P_TABLE}
    total=mean_ns('interval_ns')
    if not math.isclose(sum(ms.values()),total,abs_tol=1e-6):
        raise ValueError('token interval not conserved')
    io_free=total-ms['io_path']
    active=sum(row['hits']+row['misses'] for row in steps)
    return dict(intervals=n,mean_ms=total,median_ms=statistics.median(times),
                p95_ms=times[math.ceil(.95*n)-1],max_ms=times[-1],interval_tps=1000/total,
                mean_ms_by_component=ms,top=sorted(ms,key=ms.get,reverse=True)[:5],
                cpu_equivalent_cores=mean_ns('process_cpu_ns')/total,
                nested_ms={k:mean_ns(k) for k in ('fill_ns','lean_wait_ns','fill_wait_ns','moe_wait_ns','other_mm_ns')},
                sums={k:sum(x[k] for x in steps) for k in K11P_AUX[2:-5]},
                hit_fraction=sum(x['hits'] for x in steps)/active if active else None,
                expert_read_MB_per_step=sum(x['actual_io_bytes'] for x in steps)/n/1e6,
                reload_MB_per_step=sum(x['reload_bytes'] for x in steps)/n/1e6,
                target_ms=100,remove_ms=max(0,total-100),required_factor=total/100,
                optimistic_zero_io_ms=io_free,
                other_work_speedup_if_free_io=max(1,io_free/100),
                optimistic_zero_packed_compute_ms=total-ms['packed_compute'])


def k11p_clear(root):
    for name in ('k11-graphs.jsonl','k11-server.txt','k11detail.bin'):
        (root/name).unlink(missing_ok=True)


def k11p_collect(root,report,variant,row,emit):
    q=row['id']
    speed=q in ('speed-1','speed-2','speed-3')
    rec=dict(id=q,variant=variant,tokens=row.get('tokens'),finish=row.get('finish'),valid=False)
    report.setdefault('profiles',[]).append(rec)
    try:
        graphs=[json.loads(s) for s in (root/'k11-graphs.jsonl').read_text().splitlines()]
        events=[list(map(int,s.split())) for s in (root/'k11-server.txt').read_text().splitlines()]
        pre,steps,keep=k11p_clock(graphs,events,row['tokens'])
        rec.update(prefill=pre,steps=len(steps))
        detail=k11p_expert_detail(root,keep)
        if any(v[0]!=3*len(steps) for v in detail['layers']):
            raise ValueError('incomplete layer counts')
        if speed and (row['tokens']!=128 or row['finish']!='length' or len(steps)!=127):
            raise ValueError('partial generation')
        if steps:
            summary=k11p_stats(steps)
            duration=sum(x['interval_ns'] for x in steps)/1e6
            drift=duration-row['predicted_ms']
            rec.update(decode=summary,timing_gap_ms=drift)
            if speed:
                rec['by_layer_format']=detail
                report.setdefault('step_columns',K11P_AUX+K11P_TABLE)
                report.setdefault('step_data',{}).setdefault(variant,{})[q]=[
                    [s[k] for k in report['step_columns']] for s in steps]
                if abs(drift)>max(10.,.02*duration):
                    raise ValueError('unequal timing windows or partial generation')
        rec['valid']=True
    except Exception as ex:
        rec.update(error=type(ex).__name__,reason=str(ex)[:160] if type(ex) is ValueError else 'trace unavailable')
    brief={k:v for k,v in rec.items() if k!='by_layer_format'}
    emit('k11p_profile',**brief)


def k11p_partial(root,task,emit):
    # Keep only complete sample-to-sample intervals. A partial request must
    # never satisfy the benchmark or replace the final measured row.
    try:
        events=[list(map(int,s.split())) for s in (root/'k11-server.txt').read_text().splitlines() if len(s.split())==9]
        stop=max(i for i,e in enumerate(events) if e[0]==2)
        n=events[stop][1]
        if n<2:
            return
        graphs=[]
        with (root/'k11-graphs.jsonl').open() as f:
            for line in f:
                if not line.endswith('\n'):
                    break
                g=json.loads(line)
                if g['end_ns']>events[stop][3]:
                    break
                graphs.append(g)
        _,steps,_=k11p_clock(graphs,events[:stop+1],n)
        emit('k11p_partial',id=task['id'],variant=k11p_variant,tokens=n,decode=k11p_stats(steps))
    except (OSError,ValueError,KeyError,IndexError):
        pass


def k11p_hardware():
    import os
    from pathlib import Path
    cpu={'affinity_cpus':len(os.sched_getaffinity(0))}
    for name in ('cpu.max','memory.max'):
        path=Path('/sys/fs/cgroup')/name
        if path.is_file():
            cpu[name]=path.read_text().strip()[:60]
    for line in Path('/proc/cpuinfo').read_text().splitlines():
        if line.startswith('model name'):
            cpu['model']=line.split(':',1)[-1].strip()[:100]
            break
    return cpu


def k11p_pack(report,journal):
    import zlib,base64
    raw=json.dumps([report,journal],separators=(',',':')).encode()
    return base64.b64encode(zlib.compress(raw,3)).decode()
