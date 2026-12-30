"""Patch the Local Pool copy and both independent SHA-256 passes for Kamara 1.2."""
from k37prepare import replace


_HELPERS = r'''
def _k12_mem():
    # Counts overlap. Do not infer the origin of a cache page from mincore
    # or charge the sum of a file delta and a memory.current delta.
    g = _io_group()
    return {key:g.get(key) for key in ('current','file','anon','file_dirty','file_writeback')}


def _k12_one_pass(handle):
    # Both hints are local to this open file description. This also limits
    # implicit read-ahead if direct I/O has to fall back part way through.
    for key in ('POSIX_FADV_RANDOM','POSIX_FADV_NOREUSE'):
        flag = getattr(os,key,None)
        if flag is not None:
            try:
                os.posix_fadvise(handle.fileno(),0,0,flag)
            except (AttributeError,OSError):
                pass


def _k12_checkpoint(end, size):
    # Capture real, sequential I/O at startup, at each GiB and at EOF,
    # including the unaligned tail. No second read to gather diagnostics.
    return end in (min(_PLE_WINDOW,size),64<<20,256<<20,size) or end % (1<<30)==0


def _k12_residency(f, size):
    # Only the local, private replicas have meaningful mincore accounting.
    st = os.fstat(f.fileno())
    if st.st_uid == os.geteuid() and st.st_nlink == 1 and st.st_size == size:
        return _io_resident(f,size)
    return None


def _k12_cost(row):
    # Small differences on a background of hundreds of MB are noise.
    # Round to the nearest 8 MiB and prefer direct reads and writes on ties.
    return (row['cost']+(4<<20)) >> 23
'''


def patch(payload: str) -> str:
    """Apply once to k11p_prepare.payload(), before the single-arm patches."""
    p = replace(payload, 'def local_probe(label, parent, need):',
                _HELPERS+'\n\ndef local_probe(label, parent, need):')
    # Keep the first probe file alive up to the end of the second one.
    # Reusing the freed blocks on an overlay can mask retained backing pages.
    p = replace(p, '        for direct in (True,False):',
                '''        with tempfile.TemporaryDirectory(prefix='.k12-check-', dir=parent) as tmp:
            _k12_probe_pair(tmp, rows, item, label, parent, dev, reserve)
    except OSError as e:
        emit('local_volume', **item, skip='probe', error=e.errno)
    return rows


def _k12_probe_pair(tmp, rows, item, label, parent, dev, reserve):
    for direct in (True,False):''')
    begin = p.index('            if direct and not getattr(os,',p.index('def _k12_probe_pair('))
    end = p.index('\n\n\ndef local_plan(',begin)
    probe = p[begin:end]
    p = replace(p, probe, '''        if direct and not getattr(os,'O_DIRECT',0):
            continue
        try:
            flags = os.O_RDWR|os.O_CLOEXEC|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW
            path = Path(tmp)/('aligned' if direct else 'buffered')
            fd = os.open(path, flags | (os.O_DIRECT if direct else 0), 0o600)
            with os.fdopen(fd,'r+b',buffering=0) as handle:
                probe = _stream_transfer(handle,_STREAM_PROBE_BYTES,direct)
            delta = probe['delta']
            cost = max([0]+[v for v in delta.values() if v is not None])
            if delta['file'] is None or delta['current'] is None:
                cost = max(cost, _STREAM_PROBE_BYTES)
            emit('local_volume', **item, **probe, retained=cost, paired_live=True)
            rows.append(dict(label=label, parent=parent, dev=dev, direct=direct,
                             capacity=item['free_bytes']-reserve, cost=cost))
        except OSError as e:
            emit('local_volume', **item, direct=direct, error=e.errno)''')
    p = replace(p, '''            # Ignore sub-MiB noise before breaking ties in favor of direct I/O.
            score = ((a['cost'] >> 20)*gguf + (b['cost'] >> 20)*ple,''',
                '''            score = (_k12_cost(a)*gguf + _k12_cost(b)*ple,''')
    # Synchronous preadv -> SHA -> pwritev shares a single aligned window.
    # The two descriptors still have independent fallback and byte counters.
    p = replace(p, 'def __init__(self, stack, file, writing):',
                'def __init__(self, stack, file, writing, block=None):')
    p = replace(p, 'self.buf = stack.enter_context(mmap.mmap(-1, _PLE_WINDOW))',
                '''self.buf = block if block is not None else stack.enter_context(
            mmap.mmap(-1, _PLE_WINDOW, flags=mmap.MAP_PRIVATE))''')
    p = replace(p, '''        reader = _PleFile(stack, f, False)
        if hasattr(os,'POSIX_FADV_NOREUSE'):
            try:
                os.posix_fadvise(out.fileno(),0,0,os.POSIX_FADV_NOREUSE)
            except OSError:
                pass
        writer = _PleFile(stack, out, True)''',
                '''        _k12_one_pass(f)
        _k12_one_pass(out)
        reader = _PleFile(stack, f, False)
        writer = _PleFile(stack, out, True, reader.buf)
        read_ns = write_ns = hash_ns = 0
        initial = _k12_mem()''')
    p = replace(p, '''            reader.transfer(pos,count)
            with memoryview(reader.buf)[:count] as data:
                digest.update(data)
                writer.buf[:count] = data
            writer.transfer(pos,count)
            end = pos+count''', '''            end = pos+count
            sample = _k12_checkpoint(end,size)
            if sample:
                before_read = _k12_mem()
            stamp = time.monotonic_ns()
            reader.transfer(pos,count)
            read_ns += time.monotonic_ns()-stamp
            if sample:
                after_read = _k12_mem()
            stamp = time.monotonic_ns()
            with memoryview(reader.buf)[:count] as data:
                digest.update(data)
            hash_ns += time.monotonic_ns()-stamp
            stamp = time.monotonic_ns()
            writer.transfer(pos,count)''')
    p = replace(p, '''            if end % (1<<30)==0:
                snap = _io_group()
                emit('local_progress',name=rec['name'],done=end,bytes=size,
                     elapsed_s=round(time.monotonic()-started,2),current=snap['current'],file=snap['file'])''',
                '''            write_ns += time.monotonic_ns()-stamp
            if sample:
                snap = _k12_mem()
                emit('local_progress',name=rec['name'],done=end,bytes=size,
                     elapsed_s=round(time.monotonic()-started,2),current=snap['current'],file=snap['file'],
                     window_bytes=count,before_read=before_read,after_read=after_read,after_write=snap,
                     read_direct=reader.direct,write_direct=writer.direct)''')
    p = replace(p, '''        os.fsync(out.fileno())
    return dict(name=rec['name'],bytes=size,source_sha256=digest.hexdigest(),''',
                '''        os.fsync(out.fileno())
        with dest.open('rb',buffering=0) as check:
            if not os.path.samestat(os.fstat(check.fileno()),os.fstat(out.fileno())):
                raise ValueError('changed local copy')
            resident = _k12_residency(check,size)
    return dict(name=rec['name'],bytes=size,source_sha256=digest.hexdigest(),
                before=initial,local_resident_bytes=resident,read_ns=read_ns,
                write_sync_ns=write_ns,sha256_ns=hash_ns,''')
    p = replace(p, '''         gguf_probe_residual=a['cost'],ple_probe_residual=b['cost'])''',
                '''         gguf_probe_residual=a['cost'],ple_probe_residual=b['cost'],
         gguf_direct=a['direct'],ple_direct=b['direct'],window_bytes=_PLE_WINDOW)''')
    p = replace(p, '''        reader = _PleFile(stack, f, False)
        for pos in range(0, size, _PLE_WINDOW):''',
                '''        _k12_one_pass(f)
        reader = _PleFile(stack, f, False)
        stamp = local_stamp(os.fstat(f.fileno()))
        before = _k12_mem()
        pass_number = len(r.get('disk_checks',[]))//4 + 1
        for pos in range(0, size, _PLE_WINDOW):''')
    p = replace(p, '''        if os.fstat(f.fileno()).st_size != size or reader.direct+reader.buffered != size:
            raise ValueError('short or changed file on digest pass')
        stats = dict(bytes=size, **reader.stats())''',
                '''            if _k12_checkpoint(pos+count,size):
                emit('local_digest',pass_number=pass_number,bytes=size,done=pos+count,
                     direct_bytes=reader.direct,buffered_bytes=reader.buffered,memory=_k12_mem())
        if stamp != local_stamp(os.fstat(f.fileno())) or reader.direct+reader.buffered != size:
            raise ValueError('short or changed file on digest pass')
        stats = dict(bytes=size, **reader.stats(),pass_number=pass_number,
                     before=before,after=_k12_mem(),sha256=digest.hexdigest(),
                     local_resident_bytes=_k12_residency(f,size))''')
    p = replace(p, '''        emit('ram_inventory',groups=groups,cpu_only=r['cpu_only'])''',
                '''        emit('local_inventory',resident=io_residency(),memory=_io_group())
        emit('ram_inventory',groups=groups,cpu_only=r['cpu_only'])''')
    compile(p, 'k12-storage', 'exec')
    return p
