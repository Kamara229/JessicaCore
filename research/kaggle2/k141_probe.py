"""Cross-check real expert windows before committing to a storage path."""
from k37prepare import read,replace


def patch(p):
    # Reuse the pinned GGUF geometry parser only. The trial itself runs the
    # actual native routine, not the old always-write cache implementation.
    i=p.index('def trace(raw,size):',p.index('K13_TRIAL = r"""'))
    parser=p[i:p.index('def trial(so,moe,ple):',i)].replace('def trace(', 'def _k141_trace(')
    i=p.index('def k13_pilot(local,src,ple):')
    j=p.index('class _K14Switch(',i)
    body=read('k141_probe.py').split('\n# PROBE_RUNTIME\n',1)[1]
    p=replace(p,p[i:j],parser+'\n'+body+'\n\n')
    i=p.index('def k13_source(src,rec):')
    j=p.index('K13_SHIM',i)
    source=p[i:j]
    new=replace(source,'    h = hashlib.sha256()',"""    h = hashlib.sha256()
    plan = _K141References(size) if rec['name']==MOD_NAMES[1] else None""")
    new=replace(new,'                h.update(block)',"""                h.update(block)
                if plan is not None:
                    plan.consume(pos,block)""")
    new=replace(new,"    return dict(name=rec['name']", """    if plan is not None:
        global _k141_reference
        _k141_reference = (stamp,plan.finish())
    return dict(name=rec['name']""")
    p=replace(p,source,new)
    p=replace(p,"emit('local_hybrid',**r['hybrid'])",
                "emit('local_hybrid',**{k:v for k,v in r['hybrid'].items() if k!='trial'})")
    compile(p,'k141-probe','exec')
    return p


# PROBE_RUNTIME
_k141_reference=None


class _K141References:
    """Bind the sampling oracle to the same bytes used for the pinned full SHA."""
    def __init__(self,size):
        self.size=size
        self.windows={}
        self.jobs={}
        self.seen=0

    def consume(self,pos,block):
        if pos!=self.seen:
            raise ValueError('nonsequential expert source')
        if pos==0:
            self.layers=_k141_trace(bytes(block[:65536]),self.size)
            for layer in self.layers:
                for off,n in layer:
                    if not (off>=0 and n>0 and off+n<=self.size):
                        raise ValueError('expert probe range')
                    key=(off,n)
                    if key not in self.windows:
                        self.windows[key]=hashlib.sha256()
                        for b in range(off//_PLE_WINDOW,(off+n-1)//_PLE_WINDOW+1):
                            self.jobs.setdefault(b,[]).append(key)
        for off,n in self.jobs.pop(pos//_PLE_WINDOW,[]):
            self.windows[(off,n)].update(block[max(off-pos,0):off+n-pos])
        self.seen+=len(block)

    def finish(self):
        if self.seen!=self.size or self.jobs:
            raise ValueError('incomplete expert window reference')
        return [[(off,n,self.windows[(off,n)].hexdigest()) for off,n in row] for row in self.layers]


# Each phase uses six aligned reads per layer. Fresh processes isolate tags,
# descriptors, and prior failures. No source bytes or hashes enter the journal.
_K141_DRIVER=r"""
import os,sys,ctypes as ct,hashlib,mmap,json,time,math
from concurrent.futures import ThreadPoolExecutor

def pilot(so,source):
    groups=json.load(sys.stdin)
    lib=ct.CDLL(so,use_errno=True)
    lib.take_block.argtypes=[ct.c_int,ct.c_void_p,ct.c_size_t,ct.c_long,ct.c_int]
    lib.take_block.restype=ct.c_ssize_t
    lib.cache_start()
    fd=os.open(source,os.O_RDONLY|os.O_DIRECT|os.O_NOFOLLOW)
    target=2 if os.environ['K141_MODE']=='buffered' else 1
    if lib.cache_bind(fd)!=target:
        raise ValueError('bind')
    buffers=[mmap.mmap(-1,544*1024,flags=mmap.MAP_PRIVATE) for _ in range(6)]
    pointers=[ct.addressof(ct.c_char.from_buffer(buf)) for buf in buffers]
    def read(data):
        i,(off,n,expected)=data
        if n>len(buffers[i]):
            raise ValueError('size')
        start=time.perf_counter_ns()
        if lib.take_block(fd,pointers[i],n,off,1)!=n:
            raise ValueError('short_read')
        return time.perf_counter_ns()-start
    counts=(ct.c_uint64*5)()
    with ThreadPoolExecutor(max_workers=len(buffers)) as pool:
        for name,layers in groups:
            n=sum(item[1] for layer in layers for item in layer)
            times=[]
            elapsed=0
            for layer in layers:
                start=time.perf_counter_ns()
                times.extend(pool.map(read,enumerate(layer)))
                elapsed+=time.perf_counter_ns()-start
                for buf,(_,size,expected) in zip(buffers,layer):
                    if hashlib.sha256(memoryview(buf)[:size]).hexdigest()!=expected:
                        raise ValueError('digest')
            ms=elapsed/1e6
            prev=list(counts)
            lib.counters(counts)
            hits,cached,written,errors,busy=[x-y for x,y in zip(counts,prev)]
            if errors or cached>n:
                raise ValueError('io')
            print(json.dumps(dict(phase=name,blocks=len(times),ms=ms,ms_110mb=ms*110000000/n,
                p95_us=sorted(times)[math.ceil(.95*len(times))-1]/1000,bytes=n,
                source_bytes=n-cached,cache_bytes=cached,write_bytes=written,hits=hits,
                errors=errors,conflicts=busy,verified=True)),flush=True)
    os.close(fd)

try:
    pilot(*sys.argv[1:])
except Exception as exc:
    print(json.dumps(dict(phase='error',kind=type(exc).__name__,
           reason=str(exc) if type(exc) is ValueError and str(exc) in
                 ('bind','size','short_read','digest','io') else 'native')),flush=True)
    sys.exit(1)
"""


def _k141_groups(layers,idx,blind=False):
    # Each mode samples one of four neighbouring layers per band, rotating
    # within each band. Hold back the fourth band of every group of four.
    order=[i*4+(i+idx)%4 for i in range(12)]
    unseen=order[3::4]+[order[10]]
    study=[x for x in order if x not in unseen]
    trace=[('blind',unseen)] if blind else [
        ('cold',[study[i] for i in (0,2,4,6)]),
        ('mixed',[study[i] for i in (0,1,2,3)]),
        ('repeat',[study[i] for i in (0,2,4,6)]),
        ('churn',[study[i] for i in (0,5,4,7)])]
    return [[phase,[layers[i] for i in ids]] for phase,ids in trace]


def _k141_score(rows,admit,blind=False):
    names=['blind'] if blind else ['cold','mixed','repeat','churn']
    if [v.get('phase') for v in rows]!=names:
        return None
    for v in rows:
        if (v.get('verified') is not True or v['errors'] or v['blocks']!=24
                or not 0<v['ms_110mb']<1e10 or v['bytes']!=v['cache_bytes']+v['source_bytes']
                or not 0<=v['cache_bytes']<=v['bytes'] or not 0<=v['hits']<=24
                or not admit and (v['cache_bytes'] or v['write_bytes'] or v['hits'])
                or v['phase'] in ('cold','blind') and (v['cache_bytes'] or v['hits'])):
            return None
    if blind:
        return rows[0]['ms_110mb']
    cold,mixed,repeat,churn=rows
    if admit and (not (repeat['hits']+churn['hits']) or not sum(x['write_bytes'] for x in rows)):
        return None
    # Do not let a perfect repeat hide miss latency. No repeat time in score.
    return .60*cold['ms_110mb']+.20*mixed['ms_110mb']+.20*churn['ms_110mb']


def _k141_choose(options):
    candidates=[x for x in options if x.get('score') is not None]
    if not candidates:
        return None
    best=min(candidates,key=lambda x:x['score'])
    bypass=[x for x in candidates if not x['admit']]
    if best['admit'] and bypass:
        direct=min(bypass,key=lambda x:x['score'])
        if best['score']>=direct['score']*.90:
            return direct
    return best


def _k141_run(so,src,cache,layers,idx,mode,admit,blind=False):
    import sys
    before=_k14_safe('k141_probe')
    groups=_k141_groups(layers,idx,blind)
    error=None
    try:
        job=subprocess.run([sys.executable,'-c',_K141_DRIVER,so,str(src)],
                       input=json.dumps(groups).encode(),capture_output=True,timeout=45 if blind else 55,
                       env=dict(os.environ,K13_CACHE=str(cache),K141_MODE=mode,K141_ADMIT=str(admit)))
        raw=job.stdout
        if job.returncode:
            error='subprocess'
    except subprocess.TimeoutExpired as e:
        raw=e.stdout or b''
        error='timeout'
    rows=[json.loads(line) for line in raw.splitlines() if line.endswith(b'}')]
    if rows and rows[-1].get('phase')=='error':
        error=rows.pop()['reason']
    if error in ('digest','io'):
        raise ValueError('pilot digest mismatch')
    after=_k14_safe('k141_probe_end')
    score=None if error else _k141_score(rows,admit,blind)
    item=dict(idx=idx,mode=mode,admit=admit,blind=blind,score=score,rows=rows,
              before=before,after=after,error=error if error else ('invalid' if score is None else None))
    emit('local_k141_trial',**item)
    return item


def k13_pilot(local,src,ple):
    import sys
    global _k141_reference
    if _k141_reference is None:
        raise ValueError('missing expert sample reference')
    stamp,layers=_k141_reference
    _k141_reference=None
    if stamp!=local_stamp(src.lstat()):
        raise ValueError('expert input changed')
    cache=local/'.k13-cache'
    cache.touch(mode=0o600,exist_ok=False)
    outcome=dict(selected=False,reason='unavailable',before=_k14_safe('k141_begin'),trial=[],alternate=None,
                 cap_bytes=512*544*1024)
    start=time.monotonic()
    try:
        with tempfile.TemporaryDirectory(dir=local) as tmp:
            so=str(Path(tmp)/'trial.so')
            subprocess.run(['gcc','-x','c','-','-D_GNU_SOURCE','-std=c11','-O3','-shared','-fPIC','-o',so],
                             input=(K13_CACHE_C+K13_SHIM).encode(),capture_output=True,check=True,timeout=20)
            plans=[('direct',0),('buffered',0),('buffered',1),('direct',1)]
            for idx,(mode,admit) in enumerate(plans):
                outcome['trial'].append(_k141_run(so,src,cache,layers,idx,mode,admit))
            best=_k141_choose(outcome['trial'])
            if best is None:
                outcome['reason']='no_valid_read_path'
                return outcome
            alternate=_k141_choose([x for x in outcome['trial'] if x['mode']!=best['mode']])
            valid=[]
            for chosen in (best,alternate):
                if chosen is None:
                    continue
                idx,mode,admit=(chosen[k] for k in ('idx','mode','admit'))
                check=_k141_run(so,src,cache,layers,idx,mode,admit,True)
                outcome['trial'].append(check)
                if check['score'] is not None:
                    valid.append(dict(mode=mode,admit=admit,cache=bool(admit),
                                      score_ms_110mb=max(chosen['score'],check['score']),
                                      cold_ms_110mb=chosen['rows'][0]['ms_110mb'],
                                      blind_ms_110mb=check['score']))
            if not valid:
                outcome['reason']='blind_check'
                return outcome
            ple_test="""import sys,mmap,time
with open(sys.argv[1],'rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
    t=time.perf_counter_ns()
    for i in range(32):
        _=data[(len(data)//32)*i]
    print((time.perf_counter_ns()-t)/1e6)
"""
            try:
                ple_ms=float(subprocess.run([sys.executable,'-c',ple_test,str(ple)],
                                             capture_output=True,check=True,timeout=25).stdout)
            except subprocess.TimeoutExpired:
                ple_ms=None
            if stamp!=local_stamp(src.lstat()) or cache.stat().st_blocks*512>outcome['cap_bytes']:
                raise ValueError('expert input or cache bounds')
            # Use the independent check to penalize optimistic training runs.
            valid.sort(key=lambda x:x['score_ms_110mb']/(.9 if x['admit'] else 1))
            summary=dict(valid[0],ple_ms=ple_ms,alternate=valid[1] if len(valid)>1 else None)
            emit('local_k141_selected',**summary)
            outcome.update(selected=True,reason='hybrid',**summary)
    except (OSError,ValueError,subprocess.SubprocessError) as e:
        outcome['reason']='pilot_'+type(e).__name__
        if str(e)=='pilot digest mismatch':
            outcome['reason']='integrity_failure'
    finally:
        outcome.update(elapsed_s=round(time.monotonic()-start,3),allocated=cache.stat().st_blocks*512,
                       after=_k12_mem())
        if not outcome['selected']:
            cache.unlink()
    return outcome
