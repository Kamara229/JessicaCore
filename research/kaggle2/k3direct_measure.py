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


def direct_evidence(label, logs):
    fields = ('mode','q2','xxs','s','min_decode','prefill','checked','hits','misses','drops','hints_failed')
    found = re.findall('K3_DIRECT ' + ' '.join(k+r'=(\d+)' for k in fields),logs)
    info = dict(zip(fields,map(int,found[-1]))) if found else {}
    if label=='base':
        return not found and 'K3_DIRECT_MISMATCH' not in logs, info
    # The low-water mark is across all 144 projections, only single-token
    # matmuls count. A missing path or just running a prefill cannot pass.
    ok = bool(info and info['mode']=={'direct':1,'bounded':2}[label] and
              (info['q2'],info['xxs'],info['s'])==(48,71,25)
              and info['min_decode']>=384 and info['checked']>=144*16
              and 'K3_DIRECT_MISMATCH' not in logs and
              (label!='bounded' or info['drops']>0 and info['hits']>0 and info['misses']>0))
    return ok, info


def direct_arm(label, until, suite):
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
        for idx,task in enumerate(suite):
            row=ram_ask(pid,task,until)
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
        packed,run['witness']=direct_evidence(label,logs)
        run['peak_arm_cgroup_bytes']=max(group) if group and all(group) else None
        if len(run['rows'])!=len(suite):
            emit('direct_partial',label=label,completed=len(run['rows']),
                 elapsed_s=run['elapsed_s'],witness=run['witness'],
                 mismatch='K3_DIRECT_MISMATCH' in logs,exit_code=ram_server.poll() if ram_server else None,
                 fault=[x[:240] for x in logs.splitlines() if
                        re.search(r'GGML_ASSERT|K3_DIRECT_CACHE_INVALID|K3_DIRECT_MISMATCH|failed to load|error loading',x)][-3:])
    hits=re.findall(r'K37_PLE requests=(\d+) hits=(\d+) misses=(\d+)',logs)
    run.update(ple=hits[-1] if hits else None,
               runtime_ok=bool(packed and not monitor_thread.is_alive() and run['peak_arm_cgroup_bytes']
                   and hits and all(int(a)==int(b)>0 and int(m)==0 for a,b,m in hits)
                   and 'K3RAM_DECODER base' in logs and 'KAMARA_ROUTER_ACTIVE layer=24 k=12' in logs))
    emit('ram_arm', **{k:v for k,v in run.items() if k!='rows'})
    return run


def direct_compare(base,arm,suite):
    g=direct_gate(base,arm,suite,ram_compare(base,arm,suite))
    if g['technical']:
        for key,run in [('base',base),('trial',arm)]:
            g[key]['peak_arm_cgroup_bytes']=run['peak_arm_cgroup_bytes']
        if arm['peak_arm_cgroup_bytes']>g['memory_limit_bytes']:
            g.update(cgroup_target=False,memory_target=False,goal_met=False)
    return g
