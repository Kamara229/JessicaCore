"""Kamara 1.4.1. Measure private backing before selecting a placement."""
import ast
from k37prepare import read, replace


def _hook(payload):
    line, = [x for x in payload.splitlines() if 'struct k37_ref' in x]
    node, = [x for x in ast.walk(ast.parse(line.strip()))
             if isinstance(x, ast.Constant) and 'struct k37_ref' in str(x.value)]
    return node.value


def _packed_rows(c):
    # Keep the reference K37A header validation, scale table, arithmetic,
    # termination on invalid rows and existing K37_PLE counters. Cache only
    # exact packed bytes from the validated immutable archive. One instance
    # per process, with no thread-local allocations or added I/O workers.
    c = replace(c, '    uint64_t requests = 0, hits = 0, misses = 0;', r'''
    uint64_t requests = 0, hits = 0, misses = 0, cached = 0;
    std::once_flag ready;
    struct cell {
        uint32_t tag;
        uint8_t bytes[26];
    };
    static_assert(sizeof(cell) == 32, "unexpected K37 row layout");
    cell rows[1u<<18] = {};
    std::mutex stripes[256];
    bool copy_row(uint32_t id, uint8_t *dst) {
        const unsigned slot = (id * 2654435761u) >> 14;
        cell &entry = rows[slot];
        std::mutex &stripe = stripes[slot & 255u];
        {
            std::lock_guard<std::mutex> guard(stripe);
            if (entry.tag == id+1u) {
                std::memcpy(dst,entry.bytes,26);
                return true;
            }
        }
        // Never hold a mutex across a fault on the remote mapping. Another
        // worker may fill the same slot. Both copies have immutable contents.
        std::memcpy(dst,data+792ULL+26ULL*id,26);
        {
            std::lock_guard<std::mutex> guard(stripe);
            std::memcpy(entry.bytes,dst,26);
            entry.tag = id+1u;
        }
        return false;
    }''')
    c = replace(c, '    void report() const {',r'''    void report() const {
        std::fprintf(stderr, "K141_PLE requests=%llu cached=%llu fetched=%llu bytes=%zu\n",
            (unsigned long long)requests, (unsigned long long)cached,
            (unsigned long long)(hits-cached), sizeof(rows));''')
    c = replace(c, '        ++misses;', '''        std::lock_guard<std::mutex> guard(lock);
        ++requests;
        ++misses;''')
    i = c.index('        // Keep counters coherent')
    j = c.index('        const float scale', i)
    c = replace(c, c[i:j], '''        std::call_once(ready, [this,path](){ init(path); });
        if (id>=n || !out) fail();
        uint8_t bytes[26];
        const bool reused = copy_row(id,bytes);
        const uint8_t *p = bytes;
''')
    return replace(c, '        ++hits;', '''        std::lock_guard<std::mutex> guard(lock);
        ++requests;
        cached += reused;
        ++hits;''')


def patch(payload):
    hook = _hook(payload)
    p = replace(payload, repr(hook), repr(_packed_rows(hook)))
    code = read('k141_placement.py').split('\n# RUNTIME\n',1)[1]
    seam = 'def local_stage(stack, folder, ple, doc):'
    p = replace(p,seam,code+'\n\n'+seam)
    p = replace(p, '''    choices = [v for label,parent in _STREAM_DIRS for v in local_probe(label,parent,n)]
    a,b = local_plan(choices,doc['total_bytes']-n,n)''', '''    choices = _k141_choices(n)
    a,b = _k141_plan(choices,doc,folder/parts[1]['name'])''')
    p = replace(p, "    hybrid = probe['hybrid']", """    hybrid = (probe['hybrid'] or a.get('hybrid_only',False) or b['cost']>_STREAM_PROBE_BYTES//4 or
              (bool(a.get('sync32')) and probe['direct_write']!=probe['bytes']))
    r['k141_placement'].update(hybrid=bool(hybrid),sync_bytes=a.get('sync32') or _PLE_WINDOW)
    emit('local_k141_plan', **r['k141_placement'])""")
    # Keep the original independent 8 MiB readback verification as a second
    # veto, even if the 32 MiB probe showed low retention on this device.
    p = replace(p,'                if size >= page and not ram_advise(self.file, pos, pos + size):',
                "                if size >= page and not getattr(self,'keep_input',False) and not ram_advise(self.file, pos, pos + size):")
    p = replace(p,'def local_copy_file(src, dest, rec, direct):',
                'def local_copy_file(src, dest, rec, direct, sync_bytes=_PLE_WINDOW):')
    p = replace(p,"result = local_copy_file(src,dest,rec,volume['direct'])",
                "result = local_copy_file(src,dest,rec,volume['direct'],volume.get('sync32') or _PLE_WINDOW)")
    p = replace(p,'            if end-begin >= _PLE_WINDOW or end==size:',
                '            if end-begin >= sync_bytes or end==size:')
    p = replace(p,"    run.update(ple=hits[-1] if hits else None,",
                """    placement = _k141_ple_stats(logs)
    run.update(ple=hits[-1] if hits else None, k141_ple=placement,""")
    p = replace(p,"                   and hits and all(int(a)==int(b)>0 and int(m)==0 for a,b,m in hits)",
                """                   and hits and all(int(a)==int(b)>0 and int(m)==0 for a,b,m in hits)
                   and placement and placement['requests']>=int(hits[-1][0])""")
    compile(p,'k141-placement','exec')
    return p


# RUNTIME
def _k141_ple_stats(logs):
    rows = re.findall(r'K141_PLE requests=(\d+) cached=(\d+) fetched=(\d+) bytes=(\d+)',logs)
    last = (0,0,0)
    result = None
    for row in rows:
        n,c,f,b = map(int,row)
        if n!=c+f or not f or b!=(8<<20) or any(x<y for x,y in zip((n,c,f),last)):
            return None
        last = n,c,f
        result = dict(requests=n,cached=c,fetched=f,bytes=b)
    return result


def _k141_choices(need):
    # Only existing local scratch roots. Exclude aliases of already tested
    # devices, remote inputs and symlinks. Do not log paths from the host.
    paths = _STREAM_DIRS
    if ('tmp','/tmp') in paths:
        paths = paths+(('var_tmp','/var/tmp'),)
    choices = []
    for label,parent in paths:
        _k14_safe('volume_probe')
        try:
            dev = os.stat(parent,follow_symlinks=False).st_dev
            if any(row['dev']==dev for row in choices):
                emit('local_volume',candidate=label,skip='alias')
                continue
        except OSError:
            pass
        choices.extend(local_probe(label,parent,need))
    return choices


def _k141_trial(src,volume):
    # Keep the file live and verify the actual input bytes after each 32 MiB
    # group. The buffer, source faults, dirty pages and hidden backing are all
    # included in memory.current. Only the private scratch copy gets advice.
    size = _STREAM_PROBE_BYTES
    stride = 4*_PLE_WINDOW
    if size!=2*stride or src.lstat().st_size<size:
        raise ValueError('K141 invalid trial geometry')
    stamp = local_stamp(src.lstat())
    with tempfile.TemporaryDirectory(prefix='.k141-trial-',dir=volume['parent']) as tmp, contextlib.ExitStack() as stack:
        fd = os.open(src,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
        f = stack.enter_context(os.fdopen(fd,'rb',buffering=0))
        if stamp!=local_stamp(os.fstat(fd)):
            raise ValueError('K141 input changed before trial')
        out = stack.enter_context((Path(tmp)/'trial').open('x+b',buffering=0))
        reader = _PleFile(stack,f,False)
        reader.keep_input = True
        writer = _PleFile(stack,out,True,reader.buf)
        check = _PleFile(stack,out,False,reader.buf)
        _k12_one_pass(f)
        _k12_one_pass(out)
        reader.buf[:] = bytes(_PLE_WINDOW)
        before = _k14_safe('trial_start')
        observations = []
        advised = True
        for start in range(0,size,stride):
            digests = []
            for off in range(start,start+stride,_PLE_WINDOW):
                _k14_safe('trial_write')
                reader.transfer(off,_PLE_WINDOW)
                digests.append(hashlib.sha256(reader.buf).digest())
                writer.transfer(off,_PLE_WINDOW)
            os.fdatasync(out.fileno())
            advised &= ram_advise(out,start,start+stride)
            for i,digest in enumerate(digests):
                _k14_safe('trial_check')
                check.transfer(start+i*_PLE_WINDOW,_PLE_WINDOW)
                if hashlib.sha256(check.buf).digest()!=digest:
                    raise ValueError('K141 trial readback mismatch')
            advised &= ram_advise(out,start,start+stride)
            time.sleep(.25)
            observations.append(_k14_safe('trial_settle'))
        if stamp!=local_stamp(os.fstat(fd)) or stamp!=local_stamp(src.lstat()):
            raise ValueError('K141 input changed during trial')
        resident = _k12_residency(out,size)
        direct = writer.direct==check.direct==size
        # Reject sustained charge in either counter. A zero mincore count
        # alone did not identify retained overlay backing in Kamara 1.4.
        cost = max([0,resident or 0]+[snap[k]-before[k] for k in ('current','file')
                                      for snap in observations])
        return dict(label=volume['label'],bytes=size,sync_bytes=stride,retained=cost,
                    direct=direct,advice=advised,resident=resident,
                    before=before,observations=observations,
                    eligible=bool(direct and advised and cost<=size//8))


def _k141_plan(choices,doc,src):
    n = doc['ple']['bytes']
    total = doc['total_bytes']
    state = r['k141_placement'] = dict(trials=[],hybrid_only=False)
    try:
        a,b = local_plan(choices,total-n,n)
    except OSError as err:
        # A working disk can fit the dense file and the bounded private
        # scratch cache even if no device could ever fit a full GGUF.
        need = total-n-doc['parts'][1]['bytes']+(1<<30)
        candidates = [v for v in choices if v['capacity']>=need]
        if err.errno!=errno.ENOSPC or not candidates:
            raise
        chosen = min(candidates,key=lambda v:(_k12_cost(v),not v['direct']))
        state.update(hybrid_only=True,required_bytes=need)
        return dict(chosen,hybrid_only=True),chosen
    if doc['parts'][1]['bytes']>=_STREAM_PROBE_BYTES:
        for volume in choices:
            if not volume['direct'] or volume['capacity']<total:
                continue
            try:
                trial = _k141_trial(src,volume)
            except OSError as err:
                trial = dict(label=volume['label'],eligible=False,error=err.errno)
            state['trials'].append(trial)
            emit('local_k141_trial',**trial)
            if trial['eligible'] and trial['retained']<max(a['cost'],b['cost']):
                chosen = dict(volume,cost=trial['retained'],sync32=trial['sync_bytes'])
                a,b = chosen,chosen
    return a,b
