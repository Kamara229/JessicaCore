"""Bounded, sequential I/O for the pinned K37A archive builder."""
from k37prepare import replace


_STREAM = r'''
import errno

_PLE_WINDOW = 8 << 20


class _PleFile:
    """One page-aligned window and an independent fallback per open file."""
    def __init__(self, stack, file, writing):
        self.file = file
        self.writing = writing
        self.direct = self.buffered = self.advice_errors = 0
        self.reason = self.fd = None
        self.buf = stack.enter_context(mmap.mmap(-1, _PLE_WINDOW))
        self.op = getattr(os, 'pwritev' if writing else 'preadv', None)
        if self.op is None or not hasattr(os, 'O_DIRECT'):
            self.reason = 'unavailable'
            return
        access = os.O_WRONLY if writing else os.O_RDONLY
        # Reopen this exact inode without changing flags on GGUFReader or the
        # fallback file. Never truncate the archive when switching strategies.
        try:
            fd = os.open('/proc/self/fd/%d' % file.fileno(), access | os.O_DIRECT | os.O_CLOEXEC)
        except OSError as exc:
            self.reason = 'open:%d' % exc.errno
            return
        stack.callback(os.close, fd)
        if not os.path.samestat(os.fstat(fd), os.fstat(file.fileno())):
            raise ValueError('PLE descriptor mismatch')
        self.fd = fd

    def transfer(self, pos, size):
        # All windows start at page boundaries. The last source read may
        # extend at most one partial page beyond the table. Never pad output.
        page = mmap.PAGESIZE
        assert pos % page == 0 and 0 < size <= _PLE_WINDOW
        request = (size // page if self.writing else (size + page - 1) // page) * page
        done = 0
        with memoryview(self.buf) as view:
            if self.fd is not None and request:
                try:
                    with view[:request] as block:
                        done = self.op(self.fd, [block], pos)
                except OSError as exc:
                    if exc.errno not in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS,
                                         errno.ENODEV, errno.EPERM, errno.EACCES):
                        raise
                    self.reason = 'operation:%d' % exc.errno
                    self.fd = None
                else:
                    self.direct += done
                    if done < min(request, size):
                        self.reason = 'short'
                        self.fd = None
            if done < size:
                self.file.seek(pos + done)
                op = self.file.write if self.writing else self.file.readinto
                while done < size:
                    with view[done:size] as block:
                        count = op(block)
                    if not count:
                        raise OSError('short PLE write' if self.writing else 'short PLE read')
                    self.buffered += count
                    done += count
                if self.writing:
                    os.fdatasync(self.file.fileno())
                if size >= page and not ram_advise(self.file, pos, pos + size):
                    self.advice_errors += 1

    def stats(self):
        return dict(direct_bytes=self.direct, buffered_bytes=self.buffered,
                    fallback=self.reason, advice_errors=self.advice_errors)


def _ple_source(file, offset, n, chunk):
    """Consume every page once, even when the tensor and rows are unaligned."""
    page = mmap.PAGESIZE
    pos, end = offset - offset % page, offset + 90*n
    skip = offset - pos
    rowbuf = bytearray(chunk * 90)
    used = available = 0
    for i in range(0, n, chunk):
        budget(1800)
        count = min(chunk, n-i)
        need = 90*count
        copied = 0
        while copied < need:
            if used == available:
                available = min(_PLE_WINDOW, end-pos)
                file.transfer(pos, available)
                pos += available
                used, skip = skip, 0
            take = min(need-copied, available-used)
            with memoryview(file.buf) as view:
                rowbuf[copied:copied+take] = view[used:used+take]
            used += take
            copied += take
        yield i, count, memoryview(rowbuf)[:need]
    assert pos == end and used == available


def _ple_append(file, pos, data):
    # Coalesce the 792-byte header and variable-size payloads before writing.
    with memoryview(data) as view:
        copied = 0
        while copied < len(view):
            used = pos % _PLE_WINDOW
            take = min(len(view)-copied, _PLE_WINDOW-used)
            file.buf[used:used+take] = view[copied:copied+take]
            pos += take
            copied += take
            if pos % _PLE_WINDOW == 0:
                file.transfer(pos-_PLE_WINDOW, _PLE_WINDOW)
    return pos
'''


def patch_stream_ple(p):
    """Patch only the I/O of k3io_prepare.payload(). The caller supplies io_file_digest."""
    signature = 'def _p37_write(root, shard, offset, n, book, levels, pack, decode, chunk=16384):'
    p = replace(p, signature, _STREAM + '\n\n' + signature)
    p = replace(p, '''    with shard.open("rb") as f, archive.open("wb") as w:
        f.seek(offset)
        w.write(h)
        for i in range(0,n,chunk):
            budget(1800)
            count = min(chunk,n-i)
            x = decode(f.read(count*90),count)''', '''    budget(1800)
    chunk = min(chunk, 16384)
    if chunk <= 0 or offset < 0 or n <= 0 or offset + 90*n > shard.stat().st_size:
        raise ValueError('invalid PLE range')
    with contextlib.ExitStack() as stack:
        f = _PleFile(stack, stack.enter_context(shard.open('rb', buffering=0)), False)
        w = _PleFile(stack, stack.enter_context(archive.open('xb', buffering=0)), True)
        pos = _ple_append(w, 0, h)
        for i, count, raw in _ple_source(f, offset, n, chunk):
            x = decode(raw,count)''')
    p = replace(p, '''            w.write(buf)
            digest.update(buf)
            del x, old, buf
            if (i+count)%(chunk*64)==0 or i+count==n:
                # Private, verified source shard. Only hint away fully consumed PLE pages.
                window = chunk*64
                begin = offset + (i//window)*window*90
                ram_advise(f,begin,offset+(i+count)*90)
                if (i+count)%(chunk*512)==0 or i+count==n:
                    w.flush()
                    os.fdatasync(w.fileno())
                    ram_advise(w, max(0,w.tell()-256*1024**2),w.tell())
            if i%(chunk*512)==0:
                emit("k37_pack", rows=i+count, bytes=w.tell())''', '''            pos = _ple_append(w, pos, buf)
            digest.update(buf)
            del x, old, buf
            if i%(chunk*512)==0:
                emit("k37_pack", rows=i+count, bytes=pos)
        assert pos == size
        tail = pos % _PLE_WINDOW
        if tail:
            w.transfer(pos-tail, tail)
        os.fdatasync(w.file.fileno())
        stats = dict(window_bytes=_PLE_WINDOW, rows=n, source=f.stats(), archive=w.stats())
        assert 0 <= f.direct+f.buffered-n*90 < 2*mmap.PAGESIZE
        assert w.direct+w.buffered == size
    budget(1800)''')
    p = replace(p, '''        assert io_file_digest(f,"sha256").digest()==digest.digest()
    return archive,digest.hexdigest(),parent.hexdigest()''', '''        assert io_file_digest(f,"sha256").digest()==digest.digest()
    budget(1800)
    r['stream_ple'] = stats
    emit('stream_ple', **stats)
    return archive,digest.hexdigest(),parent.hexdigest()''')
    compile(p, 'k3stream_ple_payload', 'exec')
    return p
