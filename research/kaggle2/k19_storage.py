"""Try a private, verified expert replica without copying PLE or changing inference."""
from k37prepare import read, replace


def patch(p):
    marker = 'def local_stage(stack, folder, ple, doc):'
    code = read('k19_storage.py').split('\n# RUNTIME\n', 1)[1]
    p = replace(p, marker, code+'\n\n'+marker)
    # Retain the private disk and BOTH K141 placement vetoes. Hybrid refers to
    # the loader/probe protocol. Only the original PLE must always stay mapped.
    p = replace(p, "    r['k141_placement'].update(hybrid=bool(hybrid)", """    disk19, veto19 = a, hybrid
    hybrid = True
    r['k141_placement'].update(hybrid=bool(hybrid)""")
    p = replace(p, "    if hybrid and _k14_shm_ok(parts[0]['bytes']):", """    if _k14_shm_ok(parts[0]['bytes']+parts[2]['bytes']):""")
    p = replace(p, """        local = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='.k14-core-',dir='/dev/shm')))
        a = dict(a,label='private_shmem',direct=False)""", """        try:
            local = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='.k14-core-',dir='/dev/shm')))
        except OSError as err:
            if err.errno not in (errno.ENOSPC,errno.EDQUOT,errno.EACCES,errno.EROFS):
                raise
        else:
            a = dict(a,label='private_shmem',direct=False)""")
    p = replace(p, "    archive = side/doc['ple']['name']", """    archive = ple
    b = dict(b,label='input')""")
    p = replace(p, "    stage.update(strategy='local',copied_bytes=0)",
                "    stage.update(strategy='hybrid',copied_bytes=0,moe_volume='input')")
    start = p.index('        if not hybrid or src not in (',p.index(marker))
    end = p.index("        stage['files'].append(result)",start)
    p = replace(p,p[start:end],"""        if src==ple:
            result = k13_source(src,rec)
        elif rec['name']==MOD_NAMES[1]:
            _k13_moe,result = _k19_stage(stack,src,rec,disk19,veto19,stage)
        else:
            # Recompute the descriptor destination if tmpfs filled during dense staging.
            dest = local/rec['name']
            try:
                result = local_copy_file(src,dest,rec,a['direct'],a.get('sync32') or _PLE_WINDOW)
            except OSError as err:
                if (err.errno not in (errno.ENOSPC,errno.EDQUOT,errno.EFBIG)
                        or a['label']!='private_shmem' or rec is not parts[0]):
                    raise
                dest.unlink(missing_ok=True)
                local,a = _k14_disk,disk19
                dest = local/rec['name']
                r['k14_storage']['dense'] = a['label']
                stage.update(gguf_volume=a['label'],gguf_direct=a['direct'])
                result = local_copy_file(src,dest,rec,a['direct'],a.get('sync32') or _PLE_WINDOW)
            stage['copied_bytes'] += result['bytes']
            _k12_limit.register(dest,rec)
""")
    p = replace(p, '    expected = set() if _k13_moe is None else {_k13_moe,archive}',
                "    expected = {archive} if r['placement19']['selected'] else {_k13_moe,archive}")
    p = replace(p, 'def k13_source(src,rec):','def k13_source(src,rec,private19=False):')
    p = replace(p, "            _k14_safe('input_sha')", """            snap = _k14_safe('input_sha')
            if private19 and (snap['current']>=5_500_000_000 or reader.fd is None):
                raise _K14Switch""")
    compile(p,'k19-storage','exec')
    return p


def check_placement(r):
    """Recompute the choice on the host using the recorded, paired observations."""
    s,stage,h = r['placement19'],r['local_copy'],r['hybrid']
    files = stage['files']
    item = files[1]
    chosen = s['selected']
    if (type(chosen) is not bool or type(s['attempted']) is not bool
            or not stage['verified'] or stage['strategy']!='hybrid'
            or not h['selected'] or h['mode']!='direct' or h['admit']!=0
            or s['dense']!=stage['gguf_volume'] or s['dense']!=r['k14_storage']['dense']
            or s['moe']!=stage['moe_volume'] or s['moe']!=('tmp' if chosen else 'input')
            or s['ple']!='input' or stage['ple_volume']!='input' or files[3]['copied'] is not False
            or s['bytes']!=(item['bytes'] if chosen else 0) or item['copied'] is not chosen
            or stage['copied_bytes']!=files[0]['bytes']+files[2]['bytes']+s['bytes']):
        raise ValueError('K19 inconsistent storage evidence')
    reason = s['reason']
    if (reason not in ('dense_disk','probe_veto','space','headroom','growth','direct','slower','faster')
            or s['attempted'] and s['dense']!='private_shmem'
            or reason in ('growth','direct','slower','faster') and not s['attempted']
            or (s['probe'] is not None)!=(reason in ('slower','faster'))
            or chosen!=(reason=='faster') or chosen!=(s['probe'] is not None and _k19_wins(s['probe']))):
        raise ValueError('K19 placement decision')
    if chosen:
        if (not _k19_written(item) or item['readback19']['direct_bytes']!=item['bytes']
                or item['readback19']['fallback'] is not None):
            raise ValueError('K19 incomplete direct replica')
    return True


# RUNTIME
def _k19_written(item):
    w = item['write']
    return (w['fallback'] is None and w['buffered_bytes']==item['bytes']%4096
            and w['direct_bytes']+w['buffered_bytes']==item['bytes'])


def _k19_wins(probe):
    rows = probe['rounds']
    if (probe['verified'] is not True or len(rows)!=6 or probe['reads']!=36
            or any(v['first']!=('tmp' if i%2 else 'source') or not 0<v['bytes']<=6*544*1024
                   or v['bytes']%4096 or min(v['source_ns'],v['tmp_ns'])<=0 for i,v in enumerate(rows))
            or any(probe[k]!=sum(v[k] for v in rows) for k in ('bytes','source_ns','tmp_ns'))):
        raise ValueError('K19 incomplete paired probe')
    return (10*probe['tmp_ns']<=9*probe['source_ns']
            and sum(v['tmp_ns']<v['source_ns'] for v in rows)>=4)


def _k19_probe(src,dest,stamp):
    # Use the six layers untouched by the K141 trial, blind test and K16
    # queue sweep. Both descriptors see exactly the same six windows per wave.
    from concurrent.futures import ThreadPoolExecutor
    import threading
    local,layers = _k141_reference
    used = {j for blind in (False,True) for _,ids in _k141_groups(list(range(48)),0,blind) for j in ids}
    used.update(j for ids in _k16_queue_layers() for j in ids)
    spare = sorted(set(range(48))-used)
    if len(spare)!=6 or len(layers)!=48:
        raise ValueError('K19 layer partition')
    rows = []
    with contextlib.ExitStack() as stack:
        paths = {'source':(src,stamp),'tmp':(dest,local)}
        fds = {}
        for key,(path,expected) in paths.items():
            fd = os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_DIRECT)
            stack.callback(os.close,fd)
            if local_stamp(os.fstat(fd))!=expected:
                raise ValueError('K19 changed input')
            fds[key] = fd
        buffers = [stack.enter_context(mmap.mmap(-1,544*1024,flags=mmap.MAP_PRIVATE)) for _ in range(6)]
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=6))
        gate = threading.Barrier(6,timeout=10)
        list(pool.map(lambda _:gate.wait(),range(6)))
        def take(arg):
            fd,i,off,n = arg
            with memoryview(buffers[i])[:n] as view:
                if os.preadv(fd,[view],off)!=n:
                    raise ValueError('K19 short direct read')
        for i,index in enumerate(spare):
            group = layers[index]
            if len(group)!=6 or any(off<0 or off+n>stamp[2] or off%4096 or n%4096
                                    or not 0<n<=544*1024 for off,n,_ in group):
                raise ValueError('K19 invalid direct ranges')
            order = ('tmp','source') if i%2 else ('source','tmp')
            row = dict(first=order[0],bytes=sum(n for _,n,_ in group))
            for key in order:
                if _k14_safe('k19_probe')['current']>=5_500_000_000:
                    raise _K14Switch
                jobs = [(fds[key],j,off,n) for j,(off,n,_) in enumerate(group)]
                start = time.perf_counter_ns()
                list(pool.map(take,jobs))
                row[key+'_ns'] = time.perf_counter_ns()-start
                for buf,(_,n,want) in zip(buffers,group):
                    if hashlib.sha256(memoryview(buf)[:n]).hexdigest()!=want:
                        raise ValueError('K19 direct sample mismatch')
            rows.append(row)
        for key,(path,expected) in paths.items():
            if local_stamp(os.fstat(fds[key]))!=expected or local_stamp(path.lstat())!=expected:
                raise ValueError('K19 identity changed during probe')
    return dict(rounds=rows,verified=True,reads=36,
                **{k:sum(v[k] for v in rows) for k in ('source_ns','tmp_ns','bytes')})


def _k19_stage(stack,src,rec,disk,veto,stage):
    state = r['placement19'] = dict(dense=stage['gguf_volume'],moe='input',ple='input',
                                   attempted=False,selected=False,bytes=0,probe=None)
    def fallback(reason):
        # Rebuild the SHA-bound sampling reference against the original inode.
        state.update(reason=reason)
        emit('local_k19_placement',**state)
        return src,k13_source(src,rec)
    if state['dense']!='private_shmem':
        return fallback('dense_disk')
    if (veto or disk['label']!='tmp' or not disk['direct'] or disk.get('sync32')!=32<<20
            or not getattr(os,'O_DIRECT',0) or not hasattr(os,'preadv') or mmap.PAGESIZE!=4096):
        return fallback('probe_veto')
    if min(disk['capacity'],shutil.disk_usage(_k14_disk).free-5_000_000_000)<rec['bytes']:
        return fallback('space')
    if _k14_safe('k19_stage')['current']>=5_500_000_000:
        return fallback('headroom')
    state['attempted'] = True
    stamp = local_stamp(src.lstat())
    with contextlib.ExitStack() as attempt:
        try:
            # Cleanup on rejection is restricted to this new private subdirectory.
            root = Path(attempt.enter_context(tempfile.TemporaryDirectory(prefix='.k19-',dir=_k14_disk)))
            dest = root/rec['name']
            result = local_copy_file(src,dest,rec,True,disk['sync32'])
            if not _k19_written(result):
                reason = 'direct'
            else:
                checked = k13_source(dest,rec,private19=True)
                if checked['read']['direct_bytes']!=rec['bytes'] or checked['read']['fallback'] is not None:
                    reason = 'direct'
                else:
                    state['probe'] = _k19_probe(src,dest,stamp)
                    reason = 'faster' if _k19_wins(state['probe']) else 'slower'
        except _K14Switch:
            reason = 'growth'
        except OSError as err:
            if err.errno in (errno.ENOSPC,errno.EDQUOT,errno.EFBIG):
                reason = 'space'
            elif err.errno in (errno.EINVAL,errno.EOPNOTSUPP,errno.ENOSYS,errno.ENODEV):
                reason = 'direct'
            else:
                raise
        if reason=='faster':
            stack.enter_context(attempt.pop_all())
            _k12_limit.register(dest,rec)
            result.update(copied=True,readback19=checked['read'])
            stage['moe_volume'] = 'tmp'
            stage['copied_bytes'] += rec['bytes']
            state.update(reason=reason,moe='tmp',selected=True,bytes=rec['bytes'])
            emit('local_k19_placement',**state)
            return dest,result
    return fallback(reason)
