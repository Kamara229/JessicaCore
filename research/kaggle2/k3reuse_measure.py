"""Measurements inside the private CPU session. No answers in the public logs."""
import platform


def direct_inventory(tensors):
    counts = Counter(v["quant"] for name,v in tensors.items() if "_exps." in name)
    flags = set(next((l for l in Path('/proc/cpuinfo').read_text().splitlines()
                      if l.startswith('flags')), '').split())
    info = dict(arch=platform.machine(), workers=len(os.sched_getaffinity(0)),
                flags=sorted(flags.intersection(('avx2','fma','f16c','avx512f','avx512_vnni'))),
                counts=dict(counts))
    emit('direct_inventory', **info)
    if counts != Counter(Q2_0=48,IQ2_XXS=71,IQ2_S=25):
        raise ValueError("unexpected expert tensor types")
    if not {'avx2','fma'} <= flags:
        raise ValueError("need x86 AVX2+FMA")
    return info


REUSE_FIELDS = ('mode q2 xxs s single prefill tiled packed checked first repeats reloads reload_bytes '
                'hits misses drops releases hints probe_errors hints_failed routes').split()
REUSE_PATTERN = re.compile('K3_REUSE ' + ' '.join(k+r'=(\d+)' for k in REUSE_FIELDS))
REUSE_COUNTS = ('first','repeats','reloads','reload_bytes','hits','misses','drops','releases','hints','tiled')
REFERENCE_TEXT = {}


def snapshot_reuse(logs):
    found=REUSE_PATTERN.findall(logs)
    return dict(zip(REUSE_FIELDS,map(int,found[-1]))) if found else {}


def compare_text(label,idx,answer):
    # Compare exact response text. Keep it only in notebook RAM.
    if label=='base':
        REFERENCE_TEXT[idx]=answer
    ref=REFERENCE_TEXT[idx]
    if ref==answer:
        return None
    return next((i for i,(a,b) in enumerate(zip(ref,answer)) if a!=b),min(len(ref),len(answer)))


def reuse_evidence(label,logs):
    info=snapshot_reuse(logs)
    ok=bool(info and info['mode']=={'base':0,'reuse':1,'packed':2}[label]
            and (info['q2'],info['xxs'],info['s'])==(48,71,25)
            and info['single']>=384 and info['prefill']>0 and info['repeats']>0
            and info['probe_errors']==0 and info['reloads']<=info['repeats']
            and 'K3_REUSE_INVALID' not in logs and 'K3_DIRECT_MISMATCH' not in logs)
    if ok and label=='packed':
        ok=info['packed']>=384 and info['checked']>=144*16
    elif ok:
        ok=info['packed']==info['checked']==0
    if ok and label=='base':
        ok=info['drops']==info['hints']==info['releases']==0
    elif ok:
        ok=(info['drops']>0 and info['hits']>0 and info['misses']>0
            and info['hits']+info['misses']==info['first']+info['repeats']
            and (label!='reuse' or info['releases']==0))
    return ok, info


def reuse_arm(label, until, suite):
    run = dict(label=label, rows=[], runtime_ok=False)
    r['arms'].append(run)
    stamp = time.monotonic()
    # Also observe cgroup use during server startup and between requests.
    stop = threading.Event()
    group = []
    own = Path('/proc')/str(os.getpid())
    def monitor():
        while not stop.is_set():
            group.append(_ram_group(own, Path('/sys/fs/cgroup'))[0])
            stop.wait(.25)
    monitor_thread=threading.Thread(target=monitor,daemon=True)
    monitor_thread.start()
    try:
        pid = ram_start(label,until)
        proc=Path('/proc')/str(pid)
        if (proc/'cgroup').read_bytes() != (own/'cgroup').read_bytes():
            raise ValueError('unexpected server cgroup')
        emit('ram_server',label=label,**ram_probe(pid),**ram_maps(pid,archive))
        previous={}
        for idx,task in enumerate(suite):
            row=ram_ask(pid,task,until,label)
            stat=snapshot_reuse((root/(label+'.log')).read_text(errors='replace'))
            if not stat:
                raise ValueError('missing routing witness')
            row['expert']={k:stat[k]-previous.get(k,0) for k in REUSE_COUNTS}
            row['route_prefix_hash64']=str(stat['routes'])
            previous=stat
            run['rows'].append(row)
            if idx in (0,3,11,len(suite)-1):
                row.update(ram_maps(pid,archive))
            emit('ram_result',label=label,**row)
            if ram_server.poll() is not None:
                raise RuntimeError('server stopped')
    finally:
        ram_stop()
        stop.set()
        monitor_thread.join(5)
        logs=(root/(label+'.log')).read_text(errors='replace') if (root/(label+'.log')).exists() else ''
        run['elapsed_s']=round(time.monotonic()-stamp,2)
        packed,run['witness']=reuse_evidence(label,logs)
        run['peak_arm_cgroup_bytes']=max(group) if group and all(group) else None
        if len(run['rows'])!=len(suite):
            emit('reuse_partial',label=label,completed=len(run['rows']),
                 elapsed_s=run['elapsed_s'],witness=run['witness'],
                 mismatch='K3_DIRECT_MISMATCH' in logs,exit_code=ram_server.poll() if ram_server else None,
                 fault=[x[:240] for x in logs.splitlines() if
                        re.search(r'GGML_ASSERT|K3_REUSE_INVALID|K3_DIRECT_MISMATCH|failed to load|error loading',x)][-3:])
    hits=re.findall(r'K37_PLE requests=(\d+) hits=(\d+) misses=(\d+)',logs)
    run.update(ple=hits[-1] if hits else None,
               runtime_ok=bool(packed and not monitor_thread.is_alive() and run['peak_arm_cgroup_bytes']
                   and hits and all(int(a)==int(b)>0 and int(m)==0 for a,b,m in hits)
                   and 'K3RAM_DECODER base' in logs and 'KAMARA_ROUTER_ACTIVE layer=24 k=12' in logs))
    emit('ram_arm', **{k:v for k,v in run.items() if k!='rows'})
    return run


def compare_reuse(base,arm,suite):
    g=reuse_gate(base,arm,suite)
    for key,run in [('base',base),('trial',arm)]:
        for prefix,rows in [('speed',run['rows'][1:4]),('all',run['rows'][1:])]:
            for field in ('reloads','reload_bytes','first','repeats'):
                g[key][prefix+'_expert_'+field]=sum(x['expert'][field] for x in rows)
    for k,v in g['base'].items():
        if '_expert_' in k:
            g['delta'][k]=g['trial'][k]-v
    g['first_route_difference']=next((b['id'] for a,b in zip(base['rows'],arm['rows'])
        if a['route_prefix_hash64']!=b['route_prefix_hash64']),None)
    g['expert_reload_reduced']=bool(g['exact'] and g['delta']['speed_expert_reload_bytes']<0
                                   and g['delta']['speed_expert_reloads']<0)
    g['io_improved']=bool(g['expert_reload_reduced'] and g['speed_reads_reduced'])
    g['goal_met']=bool(g['goal_met'] and g['io_improved'] and not arm['witness']['hints_failed'])
    return g


def reuse_reset():
    # Only session-owned, already verified shards and generated archive.
    # Use bounded ranges. Fadvise is advisory. Observe the actual cgroup
    # before and after, without subtracting file cache from the memory gate.
    files=[md/x.rfilename for x in entries]+[archive]
    before=ram_probe(os.getpid())
    results=[]
    for path in files:
        with path.open('rb') as f:
            try:
                os.fdatasync(f.fileno())
                synced=True
            except OSError:
                synced=False
            n=path.stat().st_size
            step=64<<20
            flags=[ram_advise(f,i,min(i+step,n)) for i in range(0,n,step)]
            results.append(dict(sync=synced,ranges=len(flags),failed=flags.count(False)))
    after=ram_probe(os.getpid())
    return dict(files=results,before=before['cgroup_current_bytes'],after=after['cgroup_current_bytes'],
                file_after=after['cgroup_file_bytes'],anon_after=after['cgroup_anon_bytes'])


def group_usage_path():
    root=Path('/sys/fs/cgroup')
    for line in _ram_read(Path('/proc/self/cgroup')).splitlines():
        parts=line.split(':',2)
        if len(parts)!=3:
            continue
        ident,controllers,path=parts
        if not path.startswith('/') or '..' in path.split('/'):
            continue
        if ident=='0' and not controllers:
            f=root/path.lstrip('/')/'memory.current'
        elif 'memory' in controllers.split(','):
            f=root/'memory'/path.lstrip('/')/'memory.usage_in_bytes'
        else:
            continue
        if _ram_num(_ram_read(f)) is not None:
            return f
    return None
