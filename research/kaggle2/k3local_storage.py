"""Local copies of the four immutable modules. Included in the Pool CPU probe."""
import contextlib
import stat


def local_probe(label, parent, need):
    # Compare *live* cache costs including the backing store of an overlay.
    # A zero mincore count by itself does not imply zero cgroup charge.
    rows = []
    item = dict(candidate=label)
    try:
        if not os.path.isdir(parent) or os.path.realpath(parent) != parent or not os.access(parent, os.W_OK|os.X_OK):
            emit('local_volume', **item, skip='unavailable')
            return rows
        item.update(fs=_stream_mount(parent), free_bytes=shutil.disk_usage(parent).free)
        if item['fs'] not in ('ext2','ext3','ext4','xfs','overlay','btrfs','zfs','aufs'):
            emit('local_volume', **item, skip='not_local_disk')
            return rows
        dev = os.stat(parent).st_dev
        reserve = 5_000_000_000 if dev == os.stat('/tmp').st_dev else 1_000_000_000
        if item['free_bytes'] < need + reserve:
            emit('local_volume', **item, skip='space')
            return rows
        for direct in (True,False):
            if direct and not getattr(os,'O_DIRECT',0):
                continue
            try:
                with tempfile.TemporaryDirectory(prefix='.k3-check-', dir=parent) as tmp:
                    flags = os.O_RDWR|os.O_CLOEXEC|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW
                    fd = os.open(Path(tmp)/'sample', flags | (os.O_DIRECT if direct else 0), 0o600)
                    with os.fdopen(fd,'r+b',buffering=0) as handle:
                        probe = _stream_transfer(handle,_STREAM_PROBE_BYTES,direct)
                delta = probe['delta']
                cost = max([0]+[v for v in delta.values() if v is not None])
                if delta['file'] is None or delta['current'] is None:
                    cost = max(cost, _STREAM_PROBE_BYTES)
                emit('local_volume', **item, **probe, retained=cost)
                rows.append(dict(label=label, parent=parent, dev=dev, direct=direct,
                                 capacity=item['free_bytes']-reserve, cost=cost))
            except OSError as e:
                emit('local_volume', **item, direct=direct, error=e.errno)
    except OSError as e:
        emit('local_volume', **item, skip='probe', error=e.errno)
    return rows


def local_plan(rows, gguf, ple):
    # Keep all GGUF shards together for the standard contiguous split loader.
    # K37A has its own path. Two aliases on one filesystem share the budget.
    options = []
    for a in rows:
        for b in rows:
            if a['capacity'] < gguf or b['capacity'] < ple:
                continue
            if a['dev']==b['dev'] and min(a['capacity'],b['capacity']) < gguf+ple:
                continue
            # Ignore sub-MiB noise before breaking ties in favor of direct I/O.
            score = ((a['cost'] >> 20)*gguf + (b['cost'] >> 20)*ple,
                     not a['direct'], not b['direct'], a['dev']!=b['dev'])
            options.append((score,a,b))
    if not options:
        raise OSError(errno.ENOSPC,'no verified local disk space for complete Pool and K37A')
    return min(options,key=lambda x:x[0])[1:]


def local_stamp(st):
    if not stat.S_ISREG(st.st_mode):
        raise ValueError('expected regular module')
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def local_copy_file(src, dest, rec, direct):
    digest = hashlib.sha256()
    size = rec['bytes']
    started = time.monotonic()
    before = local_stamp(src.lstat())
    if before[2]!=size:
        raise ValueError('source size changed')
    with contextlib.ExitStack() as stack:
        fd = os.open(src, os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW|os.O_NONBLOCK)
        f = stack.enter_context(os.fdopen(fd, 'rb', buffering=0))
        if before != local_stamp(os.fstat(fd)):
            raise ValueError('source changed during open')
        out = stack.enter_context(dest.open('xb',buffering=0))
        if os.path.samestat(os.fstat(fd),os.fstat(out.fileno())):
            raise ValueError('aliased local output')
        reader = _PleFile(stack, f, False)
        writer = _PleFile(stack, out, True)
        if not direct:
            writer.fd = None
            writer.reason = 'buffered_probe_selected'
        begin = 0
        for pos in range(0,size,_PLE_WINDOW):
            budget(900)
            count = min(size-pos,_PLE_WINDOW)
            reader.transfer(pos,count)
            with memoryview(reader.buf)[:count] as data:
                digest.update(data)
                writer.buf[:count] = data
            writer.transfer(pos,count)
            end = pos+count
            if end-begin >= 64<<20 or end==size:
                os.fdatasync(out.fileno())
                if end-begin >= mmap.PAGESIZE and not ram_advise(out,begin,end):
                    writer.advice_errors += 1
                begin = end
            if end % (1<<30)==0:
                snap = _io_group()
                emit('local_progress',name=rec['name'],done=end,bytes=size,
                     elapsed_s=round(time.monotonic()-started,2),current=snap['current'],file=snap['file'])
        if (before!=local_stamp(os.fstat(fd)) or before!=local_stamp(src.lstat()) or
                reader.direct+reader.buffered!=size or writer.direct+writer.buffered!=size or
                os.fstat(out.fileno()).st_size!=size or digest.hexdigest()!=rec['sha256']):
            raise ValueError('Pool copy length, source identity or SHA256 mismatch')
        os.fchmod(out.fileno(),0o400)
        os.fsync(out.fileno())
    return dict(name=rec['name'],bytes=size,source_sha256=digest.hexdigest(),
                elapsed_s=round(time.monotonic()-started,3),read=reader.stats(),write=writer.stats())


def local_stage(stack, folder, ple, doc):
    parts = doc['parts']
    n = doc['ple']['bytes']
    choices = [v for label,parent in _STREAM_DIRS for v in local_probe(label,parent,n)]
    a,b = local_plan(choices,doc['total_bytes']-n,n)
    local = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='.k3-local-',dir=a['parent'])))
    side = local if a['parent']==b['parent'] else Path(stack.enter_context(
        tempfile.TemporaryDirectory(prefix='.k3-local-',dir=b['parent'])))
    archive = side/doc['ple']['name']
    stage = dict(gguf_volume=a['label'],ple_volume=b['label'],gguf_direct=a['direct'],
                 ple_direct=b['direct'],files=[],bytes=0,verified=False)
    r['local_copy'] = stage
    stream_sample('local_copy')
    emit('local_begin',gguf=a['label'],ple=b['label'],total=doc['total_bytes'],
         gguf_probe_residual=a['cost'],ple_probe_residual=b['cost'])
    jobs = [(folder/x['name'],local/x['name'],x,a) for x in parts]+[(ple,archive,doc['ple'],b)]
    stamps = {src:local_stamp(src.lstat()) for src,_,_,_ in jobs}
    for src,dest,rec,volume in jobs:
        result = local_copy_file(src,dest,rec,volume['direct'])
        stage['files'].append(result)
        stage['bytes'] += result['bytes']
        emit('local_file', **result, memory=_io_group())
    if len(stamps)!=4 or stage['bytes']!=doc['total_bytes']:
        raise ValueError('incomplete local copy')
    stage['verified'] = True
    emit('local_ready',bytes=stage['bytes'],source_hashes=len(stamps),rebuild=False)
    return local,archive,stamps


def local_mappings(pid, folder, archive, doc, sources):
    # The server gets only private local paths. Check the mapped inodes
    # independently of the command line, including the external archive.
    def key(st):
        return os.major(st.st_dev),os.minor(st.st_dev),st.st_ino
    mapped = set()
    with (Path('/proc')/str(pid)/'maps').open() as lines:
        for line in lines:
            fields = line.split(None,5)
            major,minor = fields[3].split(':')
            mapped.add((int(major,16),int(minor,16),int(fields[4])))
    result = {p.name:key(p.lstat()) in mapped for p in
              [folder/x['name'] for x in doc['parts'][:2]]+[archive]}
    foreign = any(key(p.lstat()) in mapped for p in sources)
    emit('local_mapped',files=result,source_mapped=foreign)
    if foreign or not all(result.values()):
        raise ValueError('expected local Core, experts and K37A mappings')
    return result
