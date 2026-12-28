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
    if label=='packed':
        REFERENCE_TEXT[idx]=answer
    ref=REFERENCE_TEXT[idx]
    if ref==answer:
        return None
    return next((i for i,(a,b) in enumerate(zip(ref,answer)) if a!=b),min(len(ref),len(answer)))


IO_FIELDS = 'prepared direct buffered bytes payload bypass checks probe_bytes resident peak shrinks target'.split()
IO_PATTERN = re.compile('K3_IO ' + ' '.join(k+r'=(\d+)' for k in IO_FIELDS))


def snapshot_io(logs):
    found=IO_PATTERN.findall(logs)
    return dict(zip(IO_FIELDS,map(int,found[-1]))) if found else {}


def io_evidence(label,logs):
    info=snapshot_reuse(logs)
    cached=snapshot_io(logs)
    ok=bool(info and info['mode']=={'packed':2,'pool':3,'adaptive':4}[label]
            and (info['q2'],info['xxs'],info['s'])==(48,71,25)
            and info['single']>=384 and info['prefill']>0 and info['repeats']>0
            and info['probe_errors']==0 and info['reloads']<=info['repeats']
            and info['packed']>=384 and info['checked']>=144*16
            and info['hits']>0 and info['misses']>0 and info['drops']>0
            and info['hits']+info['misses']==info['first']+info['repeats']
            and 'K3_REUSE_INVALID' not in logs and 'K3_DIRECT_MISMATCH' not in logs)
    if label=='packed':
        return ok and not cached,info
    if cached:
        info['io']=cached
    return bool(ok and cached and cached['checks']==144
                and cached['prepared']==info['misses']==cached['direct']+cached['buffered']
                and info['first']+info['reloads']==info['misses']
                and cached['bytes']>=cached['payload']>0
                and 0<cached['peak']<10_100_000_000),info


def io_arm(label, until, suite):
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
            stop.wait(.10)
    monitor_thread=threading.Thread(target=monitor,daemon=True)
    monitor_thread.start()
    try:
        pid = ram_start(label,until)
        proc=Path('/proc')/str(pid)
        if (proc/'cgroup').read_bytes() != (own/'cgroup').read_bytes():
            raise ValueError('unexpected server cgroup')
        run['file_residency_at_start']=io_residency()
        emit('ram_server',label=label,resident=run['file_residency_at_start'],**ram_probe(pid),**ram_maps(pid,archive))
        previous={}
        last_io={}
        for idx,task in enumerate(suite):
            row=ram_ask(pid,task,until,label)
            log=(root/(label+'.log')).read_text(errors='replace')
            stat=snapshot_reuse(log)
            counters=snapshot_io(log)
            if label!='packed':
                if not counters or counters['prepared']!=counters['direct']+counters['buffered']:
                    raise ValueError('missing completed expert reads')
                row['cache']={k:counters[k]-last_io.get(k,0) for k in IO_FIELDS[:8]}
                row['cache'].update(target=counters['target'],resident=counters['resident'])
                last_io=counters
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
        packed,run['witness']=io_evidence(label,logs)
        run['peak_arm_cgroup_bytes']=max(group) if group and all(group) else None
        run['cgroup_samples']=len(group)
        if len(run['rows'])!=len(suite):
            emit('io_partial',label=label,completed=len(run['rows']),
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


# K3-REUSE 52240767040, 463180d. Only an independent check of the
# control after generation. The final task now has a higher length cap.
PREVIOUS_PACKED = {
    'warmup': '2e9317b341b831cee82c90228ade9c918896dd42e12f9a53570d5865397db0c8',
    'speed-1': '34fea2109f12984af7c1d1356b2ddcca751612a297ae70bcc57b462265cf55cd',
    'speed-2': 'c1b8f027a6e966a8c0117526f97b654e5d700ef073bb890bf0d397493a634502',
    'speed-3': 'c81aeb9cc3e7296cebc25506a4462d25ddc853926c898a0e678aed200c466648',
    'cal-code-01': '097393496e3b2a16504351694601876c211139999ad424cabf24479ab2859b04',
    'cal-data-01': '06d486a29782339175840b048024568f3bb4f1334745448eacb1ccb9d955b509',
    'cal-engineering-01': 'a285d2899fd0466c5e7f223fbf4eb6e6124e916a862683048b3b7e08ef1b8855',
    'cal-logic-01': 'e9c0f8b575cbfcb42ab3b78ecc87efa3b011d9a5d10b09fa4e96f240bf6a82f5',
    'k38-code-02': 'e57acc10f53c55bd65c8462f1402834edd30e4f41203988a0cac5aff6122a614',
    'k38-data-02': 'bad1e155eafe1ab2cc95f5d5c357b1a6f271228475df7a02b3b99cf97f565603',
    'k38-engineering-02': '85daaf6f7055cd5736287faed9603d712920092c4f8fd0097ec3b650bf27530e',
    'k38-logic-02': '3958de59a1ae60b4330e99d6a5b791897717cdd2347260d0f71df22d60b01062',
    'cal-code-02': 'f6aa26b3ae8867f3882977edbd235458a6a94d2060534c323d23d5d2709ee7cd',
    'cal-data-06': 'eb4490bf3569ce3a53df1b8f8a3f3f180ef65c84b1f40d90794bf939752c5d0c',
    'cal-engineering-02': '43fddb3cc919ae997c8dbbfd4c75cd052888cd0c2499ed941f4f2fe7e7b57e92',
}


def io_compare(base,trial,suite):
    g=io_gate(base,trial,suite)
    hashes={row['id']:row['answer_sha256'] for row in base['rows']}
    g['previous_control_changes']=[q for q,v in PREVIOUS_PACKED.items() if hashes.get(q)!=v]
    if g['previous_control_changes']:
        g.update(quality_passed=False,goal_met=False)
    for label,rows in [('speed',trial['rows'][1:4]),('all',trial['rows'][1:])]:
        if rows and all('cache' in row for row in rows):
            g['trial'][label+'_cache_totals']={k:sum(row['cache'][k] for row in rows) for k in IO_FIELDS[:8]}
    # Read-through requests are logical misses. Keep physical server I/O
    # separate. A filesystem which declines O_DIRECT must be visible.
    io=trial.get('witness',{}).get('io',{})
    g['direct_only']=bool(io.get('direct') and io.get('buffered')==0)
    g['trial']['reload_source']='repeated_pool_miss_payload_bytes'
    return g


def io_file_digest(f, algorithm):
    # Stream SHA-256 using a small buffer. Release fully consumed, clean
    # pages on the private verified input during long sequential scans.
    d=hashlib.new(algorithm)
    buf=bytearray(4<<20)
    view=memoryview(buf)
    offset=0
    while True:
        n=f.readinto(buf)
        if not n:
            break
        d.update(view[:n])
        if offset%4096==0 and n>=4096:
            ram_advise(f,offset,offset+n)
        offset+=n
    return d


def io_download(cmd, env):
    # Keep downloader scratch inside this private run. Model data goes into md.
    with tempfile.TemporaryDirectory(dir=root,prefix='client-cache-') as client:
        child=dict(env,HF_HUB_CACHE=str(Path(client)/'hub'),HF_XET_CACHE=str(Path(client)/'xet'))
        fetch37(cmd,child)
        dest=Path(cmd[-1])/cmd[-3]
        if not dest.resolve().is_relative_to(md.resolve()) or not dest.is_file() or dest.is_symlink():
            raise ValueError('unexpected model download location')


def io_monitor():
    # This trace includes setup and the reference. Per-arm gates separately
    # include the complete server lifetime and every request in that arm.
    while not _stop37.is_set():
        current=_ram_group(Path('/proc/self'),Path('/sys/fs/cgroup'))[0]
        if current is not None:
            io_session['peak_bytes']=max(io_session['peak_bytes'],current)
            io_session['samples']+=1
        _stop37.wait(.5)
