"""Budgeted Kamara 1.4 staging. Only private scratch replicas may be evicted."""
import ast

from k37prepare import read, replace


def patch(payload):
    code = read('k14_storage.py').split('\n# RUNTIME\n', 1)[1]
    p = replace(payload, 'def local_stage(stack, folder, ple, doc):',
                code + '\n\ndef local_stage(stack, folder, ple, doc):')
    # No writes to memory.reclaim, even when a delegated leaf is present.
    begin = p.index('    def reclaim(self, snap, excess):')
    end = p.index('    def tick(self, phase, snap):', begin)
    p = replace(p, p[begin:end], '')
    p = replace(p, '            self.reclaim(snap, excess)', '')
    p = replace(p, '            stream_sample()\n    except Exception:',
                '            stream_sample()\n            _k14_observe()\n    except Exception:')
    p = replace(p, "    global _k13_side, _k13_moe", "    global _k13_side, _k13_moe, _k14_disk")
    seam = "    _k13_side = side"
    p = replace(p, seam, seam+"""
    _k14_disk = local
    _k14_safe('before_probe')
    probe = _k14_probe(local, folder/parts[1]['name'], a)
    hybrid = probe['hybrid']
    if hybrid and _k14_shm_ok(parts[0]['bytes']):
        # A single tmpfs copy is both the dense mmap and its backing. Its
        # entire charge remains in memory.current, including shmem pages.
        local = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='.k14-core-',dir='/dev/shm')))
        a = dict(a,label='private_shmem',direct=False)
    r['k14_storage']['dense'] = a['label']""")
    i = p.index("        if rec['name']==MOD_NAMES[1]:", p.index('def local_stage('))
    j = p.index("        stage['files'].append(result)", i)
    p = replace(p, p[i:j], """        _k14_safe('staging')
        if not hybrid or src not in (folder/parts[1]['name'],ple):
            try:
                result = local_copy_file(src,dest,rec,volume['direct'])
            except _K14Switch:
                # Only an exclusive, newly created private staging file.
                if rec['name'] != MOD_NAMES[1]:
                    _k14_stop('copy_growth')
                dest.unlink()
                hybrid = True
                emit('local_k14_switch',reason='measured_growth',memory=_k12_mem())
            else:
                stage['copied_bytes'] += result['bytes']
                _k12_limit.register(dest, rec)
        if hybrid and src in (folder/parts[1]['name'],ple):
            _k13_moe = folder/parts[1]['name']
            archive = ple
            stage.update(strategy='hybrid',ple_volume='input',moe_volume='input')
            result = k13_source(src,rec)
""")
    p = replace(p, "    stage['verified'] = True", """    if hybrid:
        # Verify the pinned input first. Probe the real grouped miss path
        # after the sequential passes rather than cold random I/O first.
        stream_sample('hybrid_probe')
        _k14_safe('before_hybrid')
        r['hybrid'] = k13_pilot(_k14_disk,_k13_moe,ple)
        emit('local_hybrid',**r['hybrid'])
        if not r['hybrid']['selected']:
            _k14_stop('hybrid_'+r['hybrid']['reason'])
        stream_sample('local_copy')
    else:
        r['hybrid'] = dict(selected=False,reason='local_fit')
    _k14_safe('staged')
    r['k14_storage'].update(strategy=stage['strategy'],staged=_k12_mem())
    emit('local_k14_placement',**{k:v for k,v in r['k14_storage'].items() if k!='probe'})
    stage['verified'] = True""")
    p = replace(p, "e['K13_CACHE']=str(md/'.k13-cache')",
                "e['K13_CACHE']=str(_k14_disk/'.k13-cache')")
    p = replace(p, 'not md.exists() and not _k13_side.exists()',
                'not md.exists() and not _k13_side.exists() and not _k14_disk.exists()')
    # The probe remains a data-integrity check, not an implicit speed gate.
    p = replace(p, 'layers=trace(f.read(65536),os.fstat(f.fileno()).st_size)',
                'layers=trace(f.read(65536),os.fstat(f.fileno()).st_size)[::6]')
    p = replace(p, 'capture_output=True,timeout=90)\n                raw=run.stdout',
                'capture_output=True,timeout=180)\n                raw=run.stdout')
    i = p.index("    if max(src['ms_110mb'],cold['ms_110mb'])")
    j = p.index("    return 'hybrid'",i)
    p = replace(p, p[i:j], """    if not 0<(mem.get('current') or 0)<14_000_000_000:
        return 'headroom'
""")
    # Observe every transfer window. Each 8 MiB window is synced
    # before releasing just the private copy. Never drop unrelated source pages.
    p = replace(p, '            if end-begin >= 32<<20 or end==size:',
                '            if end-begin >= _PLE_WINDOW or end==size:')
    p = replace(p, '            write_ns += time.monotonic_ns()-stamp', """            write_ns += time.monotonic_ns()-stamp
            _k14_window(rec,initial,end)""")
    p = replace(p, '            reader.transfer(pos,n)\n            with memoryview(reader.buf)[:n] as block:',
                "            _k14_safe('input_sha')\n            reader.transfer(pos,n)\n            with memoryview(reader.buf)[:n] as block:")
    p = replace(p, '            reader.transfer(pos, count)\n            with memoryview(reader.buf)[:count] as block:',
                "            _k14_safe('readback')\n            reader.transfer(pos, count)\n            with memoryview(reader.buf)[:count] as block:")
    p = replace(p, "    global ram_server\n    args = [str(server)",
                "    global ram_server\n    _k14_safe('server_start')\n    args = [str(server)")
    p = replace(p, "def ram_ask(pid, task, until, label):",
                "def ram_ask(pid, task, until, label):\n    _k14_safe('request')")
    # Pressure mode is latched per server. Ranking and selected experts are
    # untouched. kio already frees vacated cells before admitting any new ones.
    dispatch, = [x for x in p.splitlines() if x.startswith('K3_DISPATCH=')]
    c = ast.literal_eval(dispatch.split('=',1)[1])
    c = replace(c, 'static _Atomic int kio_no_direct;',
                'static _Atomic int kio_no_direct;\nstatic _Atomic int k14_pressure;')
    c = replace(c, 'if (pwrite(k13_fd,buf,len,pos)==n) {', '''if (atomic_load(&k14_pressure)) {
            /* Keep servicing reads without allocating any further cache lines. */
        } else if (pwrite(k13_fd,buf,len,pos)==n) {''')
    c = replace(c, '    const unsigned want=k12_updates ? k12_layers[slot/3] : 96;', r'''    if (!atomic_load(&k14_pressure) && (kio_calls%12)==0) {
        const char *path=getenv("K3_GROUP_USAGE");
        FILE *usage=path ? fopen(path,"r") : NULL;
        uint64_t used=0;
        if (usage) {
            if (fscanf(usage,"%" SCNu64,&used)==1 && used>=UINT64_C(14000000000)) {
                atomic_store(&k14_pressure,1);
                ++kio_shrinks;
                fprintf(stderr,"K14_PRESSURE used=%" PRIu64 "\n",used);
            }
            fclose(usage);
        }
    }
    const unsigned want=atomic_load(&k14_pressure) ? K12_MIN :
                        (k12_updates ? k12_layers[slot/3] : 96);''')
    c = replace(c, 'k12_updates ? k12_layers[l] : 96);',
                'atomic_load(&k14_pressure) ? K12_MIN : (k12_updates ? k12_layers[l] : 96));')
    c = replace(c, 'k3_mode()==3 ? kl_target : kio_target);',
                'k3_mode()==3 ? (atomic_load(&k14_pressure) ? K12_MIN : kl_target) : kio_target);')
    p = replace(p, dispatch, 'K3_DISPATCH='+repr(c))
    compile(p,'k14-storage','exec')
    return p


# RUNTIME
class _K14Switch(Exception):
    pass


def _k14_note_stop(reason, snap):
    state = r.setdefault('k14_storage', {})
    if 'stop' not in state:
        state['stop'] = reason
        state['last'] = snap
        emit('local_k14_stop',reason=reason,memory=snap)


def _k14_stop(reason):
    _k14_note_stop(reason,_k12_mem())
    raise RuntimeError('K14_STORAGE_STOP:'+reason)


def _k14_observe():
    # The independent stream monitor still records all raw samples and
    # the kernel's high-water mark, including peaks before this function.
    snap = _k12_mem()
    used = snap.get('current') or 0
    state = r.setdefault('k14_storage', {})
    if used >= 14_000_000_000 and 'pressure' not in state:
        state.update(pressure=snap,pressure_stage=io_session['phase'])
        emit('local_k14_pressure',memory=snap,section=io_session['phase'])
    if used >= 15_500_000_000 or (io_session.get('kernel_peak_bytes') or 0)>16_000_000_000:
        _k14_note_stop('session_pressure',snap)
        if not state.get('terminated'):
            child=globals().get('ram_server')
            if child is not None and child.poll() is None:
                try:
                    child.terminate()
                    state['terminated'] = True
                except ProcessLookupError:
                    pass


def _k14_safe(phase):
    state = r.setdefault('k14_storage', {})
    if state.get('stop'):
        raise RuntimeError('K14_STORAGE_STOP:'+state['stop'])
    snap = _k12_mem()
    used = snap.get('current')
    if not used or snap.get('file') is None:
        _k14_stop('missing_memory_'+phase)
    if used>=14_000_000_000:
        # Allow private mapping and arena eviction to finish, without
        # initiating another transfer or a new request in the meantime.
        if used<15_500_000_000:
            time.sleep(.2)
        if used>=15_500_000_000 or (_k12_mem().get('current') or 16_000_000_000)>=14_000_000_000:
            _k14_stop('pressure_'+phase)
    return snap


def _k14_window(rec,initial,end):
    snap = _k14_safe('copy')
    if (rec['name']==MOD_NAMES[1] and end>=64<<20 and
        (snap['current']>=5_500_000_000 or
         snap['current']-initial['current']>max(128<<20,end//4))):
        raise _K14Switch


def _k14_shm_ok(size):
    # Never place the large expert or PLE files on tmpfs. Refuse if the
    # dense file cannot fit without a margin. All bytes count against RAM.
    try:
        path='/dev/shm'
        return (os.path.realpath(path)==path and _stream_mount(path)=='tmpfs'
                and os.access(path,os.W_OK|os.X_OK) and
                shutil.disk_usage(path).free>size+1_000_000_000 and
                0<(_k12_mem().get('current') or 0)<14_000_000_000-size-7_000_000_000)
    except OSError:
        return False


def _k14_probe(local,src,volume):
    # Use actual 8 MiB expert windows. Preserve a fresh full digest of all
    # modules for the real transfer and independent post-transfer checks.
    before=_k14_safe('probe')
    size=min(src.lstat().st_size,64<<20)
    rows=[]
    stamp=local_stamp(src.lstat())
    with tempfile.TemporaryDirectory(dir=local) as directory, contextlib.ExitStack() as stack:
        path=Path(directory)/'trial'
        f=stack.enter_context(src.open('rb',buffering=0))
        if stamp!=local_stamp(os.fstat(f.fileno())):
            raise ValueError('source changed before pilot')
        dest=stack.enter_context(path.open('x+b',buffering=0))
        _k12_one_pass(f)
        _k12_one_pass(dest)
        reader=_PleFile(stack,f,False)
        writer=_PleFile(stack,dest,True,reader.buf)
        check=_PleFile(stack,dest,False,reader.buf)
        if not volume['direct']:
            writer.fd=check.fd=None
        for pos in range(0,size,_PLE_WINDOW):
            n=min(_PLE_WINDOW,size-pos)
            row=dict(offset=pos,bytes=n,before=_k14_safe('probe_window'))
            reader.transfer(pos,n)
            row['read']=_k12_mem()
            with memoryview(reader.buf)[:n] as data:
                expected=hashlib.sha256(data).digest()
            writer.transfer(pos,n)
            os.fdatasync(dest.fileno())
            row['write']=_k12_mem()
            ram_advise(dest,pos,pos+n)
            check.transfer(pos,n)
            with memoryview(check.buf)[:n] as data:
                if hashlib.sha256(data).digest()!=expected:
                    raise ValueError('K14 readback mismatch')
            row['reread']=_k12_mem()
            t=time.monotonic()
            row['advice']=ram_advise(dest,pos,pos+n)
            row['post_advice']=_k12_mem()
            row['advice_ms']=round((time.monotonic()-t)*1000,3)
            rows.append(row)
        if stamp!=local_stamp(os.fstat(f.fileno())) or stamp!=local_stamp(src.lstat()):
            raise ValueError('source changed during pilot')
        time.sleep(.25)
        after=_k14_safe('probe_end')
        # A shared read-only mount may deliberately mask mincore; never use
        # that count to subtract bytes or make a placement decision.
        delta=after['current']-before['current']
        probe=dict(before=before,after=after,bytes=size,rise=delta,windows=rows,
                   source_resident_hint=_io_resident(f,size),source_hint_untrusted=True,
                   scratch_resident=_io_resident(dest,size),settle_ms=250,
                   direct_read=reader.direct,direct_write=writer.direct,
                   hybrid=(delta>max(24<<20,size//2) or volume['cost']>_STREAM_PROBE_BYTES//2))
    r.setdefault('k14_storage',{})['probe']=probe
    for row in rows:
        emit('local_k14_window',**row)
    emit('local_k14_probe',**{k:v for k,v in probe.items() if k!='windows'})
    return probe
