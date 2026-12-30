"""Bounded, reversible Local Pool staging pilot. No source content is exported."""
import ast
from k37prepare import read, replace


def patch(payload: str) -> str:
    p = payload
    line, = [x for x in p.splitlines() if x.startswith('K3_DISPATCH=')]
    c = ast.literal_eval(line.split('=',1)[1])
    native = read('k13_cache.inc')
    c = replace(c,'static ssize_t kl_pread(',native+'\nstatic ssize_t kl_pread(')
    c = replace(c,'    ssize_t n=pread(fd,buf,len,off);\n    atomic_fetch_add_explicit(&kl_calls',
                '    ssize_t n=fd==kio_dfd ? k13_read_block(fd,buf,len,off) : pread(fd,buf,len,off);\n'
                '    atomic_fetch_add_explicit(&kl_calls')
    c = replace(c,'static void kio_open(void) {','static void kio_open(void) {\n    k13_open();')
    probe = '    if (kio_calls%144) return;'
    c = replace(c,probe,probe+r"""
    if (k13_fd>=0 || atomic_load(&k13_errors))
        fprintf(stderr,"K13_HYBRID hits=%" PRIu64 " read=%" PRIu64 " write=%" PRIu64
                " errors=%" PRIu64 " conflicts=%" PRIu64 "\n",atomic_load(&k13_hits),
                atomic_load(&k13_read),atomic_load(&k13_write),atomic_load(&k13_errors),
                atomic_load(&k13_conflicts));""")
    p = replace(p,line,'K3_DISPATCH='+repr(c))
    at = 'def local_stage(stack, folder, ple, doc):'
    extra = read('k13_storage.py').split('\n# RUNTIME\n',1)[1]
    p = replace(p,at,'K13_CACHE_C='+repr(native)+'\n'+extra+'\n'+at+"""
    global _k13_side, _k13_moe
    _k13_moe = None""")
    p = replace(p,'    archive = side/doc[\'ple\'][\'name\']','''    _k13_side = side
    archive = side/doc['ple']['name']''')
    p = replace(p,"    r['local_copy'] = stage","""    stage.update(strategy='local',copied_bytes=0)
    r['local_copy'] = stage""")
    p = replace(p,"""        result = local_copy_file(src,dest,rec,volume['direct'])
        stage['files'].append(result)
        _k12_limit.register(dest, rec)""","""        if rec['name']==MOD_NAMES[1]:
            stream_sample('hybrid_probe')
            r['hybrid'] = k13_pilot(local,src,ple)
            stream_sample('local_copy')
            emit('local_hybrid',**r['hybrid'])
            if r['hybrid']['selected']:
                _k13_moe = src
                archive = ple
                stage.update(strategy='hybrid',ple_volume='input',moe_volume='input')
        if _k13_moe is not None and src in (_k13_moe,ple):
            result = k13_source(src,rec)
        else:
            result = local_copy_file(src,dest,rec,volume['direct'])
            stage['copied_bytes'] += result['bytes']
            _k12_limit.register(dest, rec)
        stage['files'].append(result)""")
    for field in ("part['name']","record['name']","x.rfilename","x['name']"):
        p = replace(p,'md/'+field,'_k13_path(md,'+field+')')
    p = replace(p,"[folder/x['name'] for x in doc['parts'][:2]]",
                "[_k13_path(folder,x['name']) for x in doc['parts'][:2]]")
    p = replace(p,"    foreign = any(key(p.lstat()) in mapped for p in sources)\n"
                  "    emit('local_mapped',files=result,source_mapped=foreign)",
                """    inputs = {p for p in sources if key(p.lstat()) in mapped}
    expected = set() if _k13_moe is None else {_k13_moe,archive}
    foreign = inputs != expected
    emit('local_mapped',files=result,source_mapped=bool(inputs),unexpected=foreign)""")
    p = replace(p,'not md.exists() and not archive.parent.exists()',
                'not md.exists() and not _k13_side.exists()')
    p = replace(p,'private_scratch_weights=True,local_only=True)',
                'private_scratch_weights=True,local_only=_k13_moe is None)')
    # Only the second split moves. Do not redirect the descriptor or Core.
    base = '    body = insert(loader.read_text(), binding, binding+POOL_MAP_BEGIN)'
    p = replace(p,base,base+r"""
    if _k13_moe is not None:
        split = '            const char * fname_split = paths[idx].c_str();'
        body = insert(body,split,'            if (idx==1) paths[idx]='+json.dumps(str(_k13_moe))+';\n'+split)""")
    pos = "    e.pop('K3_GROUP_USAGE',None)"
    p = replace(p,pos,pos+"""
    e.pop('K13_CACHE',None)
    if _k13_moe is not None:
        e['K13_CACHE']=str(md/'.k13-cache')""")
    pos = "        run['local_io']=local_io(logs)"
    p = replace(p,pos,pos+r"""
        if _k13_moe is not None:
            rows=re.findall(r'K13_HYBRID hits=(\d+) read=(\d+) write=(\d+) errors=(\d+) conflicts=(\d+)',logs)
            stats=dict(zip(('hits','cache_read','cache_write','errors','conflicts'),
                           map(int,rows[-1] if rows else (0,0,0,1,0))))
            stats['source_bytes']=run['local_io'].get('bytes',0)-stats['cache_read']
            run['hybrid_io']=stats
            emit('local_hybrid_io',**stats)
            if stats['errors'] or stats['source_bytes']<0 or not stats['cache_write']:
                packed=False""")
    compile(p,'k13_storage','exec')
    return p


# RUNTIME
_k13_moe = None


def _k13_path(folder,name):
    return _k13_moe if _k13_moe is not None and name==MOD_NAMES[1] else folder/name


def k13_source(src,rec):
    """Digest uncopied modules once here and again in both independent readbacks."""
    stamp = local_stamp(src.lstat())
    size = rec['bytes']
    if src.is_symlink() or not src.is_file() or size!=src.lstat().st_size:
        raise ValueError('invalid hybrid module')
    h = hashlib.sha256()
    with contextlib.ExitStack() as stack:
        f = stack.enter_context(src.open('rb',buffering=0))
        _k12_one_pass(f)
        reader = _PleFile(stack,f,False)
        for pos in range(0,size,_PLE_WINDOW):
            budget(900)
            n = min(_PLE_WINDOW,size-pos)
            reader.transfer(pos,n)
            with memoryview(reader.buf)[:n] as block:
                h.update(block)
            if _k12_checkpoint(pos+n,size):
                emit('local_progress',name=rec['name'],done=pos+n,bytes=size,copied=False,memory=_k12_mem())
        if (stamp!=local_stamp(os.fstat(f.fileno())) or stamp!=local_stamp(src.lstat()) or
                reader.direct+reader.buffered!=size or h.hexdigest()!=rec['sha256']):
            raise ValueError('hybrid source SHA256 or identity mismatch')
    return dict(name=rec['name'],bytes=size,source_sha256=h.hexdigest(),read=reader.stats(),copied=False)


K13_SHIM = r"""
void cache_start(void) { k13_open(); }
ssize_t take_block(int fd,void *buf,size_t size,off_t off,int cache) {
    return cache ? k13_read_block(fd,buf,size,off) : pread(fd,buf,size,off);
}
void counters(uint64_t *r) {
    r[0]=k13_hits; r[1]=k13_read; r[2]=k13_write; r[3]=k13_errors; r[4]=k13_conflicts;
}
"""

# Isolate stalls in the mounted input. A matched synthetic sequence of real
# packed blocks tests storage only. Cold means empty secondary-cache tags.
K13_TRIAL = r"""
import os,sys,mmap,ctypes as ct,struct,time,json,threading,re,hashlib
from concurrent.futures import ThreadPoolExecutor


def trace(raw,size):
    pos = 0
    def get(fmt):
        nonlocal pos
        data = struct.unpack_from('<'+fmt,raw,pos)
        pos += struct.calcsize('<'+fmt)
        return data
    def string():
        n, = get('Q')
        if n>4096:
            raise ValueError('string')
        return get(str(n)+'s')[0].decode('ascii')
    magic,v,n,kv=get('4sIQQ')
    if (magic,v,n)!=(b'GGUF',3,144) or kv>32:
        raise ValueError('header')
    align=32
    for _ in range(kv):
        key=string()
        tag,=get('I')
        val=string() if tag==8 else get('BbHhIif?xxQqd'[tag])[0]
        if key=='general.alignment':
            align=val
    blocks=[]
    for _ in range(n):
        name=string()
        dims,=get('I')
        a,b,experts,q,offset=get('QQQIQ')
        match=re.fullmatch(r'blk\.(\d+)\.ffn_(down|gate|up)_exps\.weight',name)
        if dims!=3 or experts!=512 or not match:
            raise ValueError('tensor')
        width,group={16:(66,256),22:(82,256),42:(18,64)}[q]
        blocks.append((offset,int(match[1]),match[2],a*b*width//group))
    start=(pos+align-1)//align*align
    layers=[[] for _ in range(48)]
    end=0
    for off,layer,kind,stride in sorted(blocks):
        if off!=end or stride<=0:
            raise ValueError('bad offset')
        end=off+512*stride
        for i in ((layer*173+7)%255,255+(layer*233+16)%255):
            addr=start+off+stride*i
            length=(addr%4096+stride+4095)//4096*4096
            if length>544*1024:
                raise ValueError('width')
            layers[layer].append((addr-addr%4096,length))
    if start+end!=size or any(len(row)!=6 for row in layers):
        raise ValueError('layout')
    return layers


def trial(so,moe,ple):
    with open(moe,'rb',buffering=0) as f:
        layers=trace(f.read(65536),os.fstat(f.fileno()).st_size)
    total=sum(n for row in layers for off,n in row)
    lib=ct.CDLL(so,use_errno=True)
    lib.take_block.argtypes=[ct.c_int,ct.c_void_p,ct.c_size_t,ct.c_long,ct.c_int]
    lib.take_block.restype=ct.c_ssize_t
    lib.cache_start()
    direct=True
    try:
        fd=os.open(moe,os.O_RDONLY|os.O_DIRECT|os.O_NOFOLLOW)
        with mmap.mmap(-1,4096,flags=mmap.MAP_PRIVATE) as header:
            if os.preadv(fd,[header],0)!=4096:
                raise ValueError('short header')
    except OSError:
        if 'fd' in locals():
            os.close(fd)
        direct=False
        fd=os.open(moe,os.O_RDONLY|os.O_NOFOLLOW)
        os.posix_fadvise(fd,0,0,os.POSIX_FADV_RANDOM)
    tls=threading.local()
    def read(item):
        off,n=item
        if not hasattr(tls,'buf'):
            tls.buf=mmap.mmap(-1,544*1024,flags=mmap.MAP_PRIVATE)
        ptr=ct.addressof(ct.c_char.from_buffer(tls.buf))
        t=time.perf_counter_ns()
        if lib.take_block(fd,ptr,n,off,mode)!=n:
            raise OSError(ct.get_errno(),'direct')
        ns=time.perf_counter_ns()-t
        return hashlib.sha256(memoryview(tls.buf)[:n]).digest(),ns
    cnt=(ct.c_uint64*5)()
    base=None
    with ThreadPoolExecutor(max_workers=16) as workers:
        for name,mode in (('source',0),('source_repeat',0),('cold',1),('repeat',1)):
            t=time.perf_counter_ns()
            rows=[y for layer in layers for y in workers.map(read,layer)]
            ms=(time.perf_counter_ns()-t)/1e6
            checks=[x[0] for x in rows]
            if base is None:
                base=checks
            if checks!=base:
                raise ValueError('block digest')
            lat=sorted(x[1] for x in rows)
            before=list(cnt)
            lib.counters(cnt)
            hits,cached,written,errors,busy=[x-y for x,y in zip(cnt,before)]
            print(json.dumps(dict(phase=name,direct=direct,blocks=len(rows),ms=ms,ms_110mb=ms*110000000/total,
                p95_us=lat[int(.95*len(lat))]/1000,source_bytes=total-cached,
                cache_bytes=cached,write_bytes=written,hits=hits,errors=errors,conflicts=busy)),flush=True)
    os.close(fd)
    with open(ple,'rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        t=time.perf_counter_ns()
        for j in range(32):
            _=m[j*(len(m)//32)]
        print(json.dumps(dict(phase='ple',pages=32,ms=(time.perf_counter_ns()-t)/1e6)),flush=True)


if __name__=='__main__':
    try:
        trial(*sys.argv[1:])
    except Exception as e:
        print(json.dumps(dict(phase='error',kind=type(e).__name__,errno=getattr(e,'errno',None),
            reason=str(e)[:40] if type(e) is ValueError else None)),flush=True)
"""


def k13_select(trials,mem):
    if [x['phase'] for x in trials]!=['source','source_repeat','cold','repeat','ple']:
        return 'unsupported_or_incomplete'
    src,warm,cold,repeat,ple=trials
    if not src['direct']:
        return 'no_direct_source'
    if any(x['errors'] for x in trials[:4]) or repeat['hits']<1:
        return 'cache'
    if max(src['ms_110mb'],cold['ms_110mb'])>260 or ple['ms']>30:
        return 'slow_input'
    if repeat['ms_110mb']>=min(src['ms_110mb'],warm['ms_110mb']):
        return 'no_speedup'
    if not 0<(mem.get('current') or 0)<6000000000:
        return 'headroom'
    return 'hybrid'


def k13_pilot(local,src,ple):
    import sys
    cache=local/'.k13-cache'
    before=_k12_mem()
    trials=[]
    reason='unavailable'
    start=time.monotonic()
    cache.touch(mode=0o600,exist_ok=False)
    try:
        with tempfile.TemporaryDirectory(dir=local) as tmp:
            so=str(Path(tmp)/'trial.so')
            subprocess.run(['gcc','-x','c','-','-D_GNU_SOURCE','-std=c11','-O3','-shared','-fPIC','-o',so],
                           input=(K13_CACHE_C+K13_SHIM).encode(),capture_output=True,check=True,timeout=20)
            try:
                run=subprocess.run([sys.executable,'-c',K13_TRIAL,so,str(src),str(ple)],
                                    env=dict(os.environ,K13_CACHE=str(cache)),capture_output=True,timeout=90)
                raw=run.stdout
                reason='trial_exit' if run.returncode else ''
            except subprocess.TimeoutExpired as exc:
                raw=exc.stdout or b''
                reason='timeout'
            for line in raw.splitlines():
                trial=json.loads(line)
                trials.append(trial)
                emit('local_hybrid_trial',**trial)
            reason=reason or k13_select(trials,_k12_mem())
    except (OSError,subprocess.SubprocessError,ValueError) as exc:
        reason=type(exc).__name__
    allocated=cache.stat().st_blocks*512
    if reason!='hybrid':
        cache.unlink()
    return dict(selected=reason=='hybrid',reason=reason,trial=trials,cap_bytes=512*544*1024,
                allocated=allocated,elapsed_s=round(time.monotonic()-start,3),before=before,after=_k12_mem())
