"""Select temporary storage for a single private Kaggle CPU run."""
import errno
import hashlib
import mmap
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import time


_STREAM_DIRS = (('tmp', '/tmp'), ('temp', '/kaggle/temp'), ('working', '/kaggle/working'))
_STREAM_MIN_FREE = 80_000_000_000
_STREAM_PROBE_BYTES = 64 << 20
_STREAM_BLOCK = 1 << 20


def _stream_mount(parent):
    # Resolve the longest matching mount point. Never emit source names,
    # options, host paths or the contents of mountinfo.
    best, fs = -1, 'unknown'
    try:
        with open('/proc/self/mountinfo', encoding='utf-8', errors='replace') as lines:
            for line in lines:
                prefix, sep, suffix = line.partition(' - ')
                fields = prefix.split()
                if not sep or len(fields) < 5 or not suffix.strip():
                    continue
                point = re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), fields[4])
                if len(point) > best and (parent == point or parent.startswith(point.rstrip('/') + '/')):
                    best = len(point)
                    fs = suffix.split()[0].split('.')[0]
    except OSError:
        return 'unknown'
    return fs if fs in ('ext2', 'ext3', 'ext4', 'xfs', 'overlay', 'tmpfs', 'ramfs',
                        'virtiofs', 'btrfs', 'fuse', 'fuseblk', '9p', 'zfs', 'nfs',
                        'nfs4', 'ceph', 'aufs', 'gfs2', 'squashfs') else 'other'


def _stream_snapshot(f, n):
    resident = _io_resident(f, n)
    g = _io_group()
    return dict(current=g.get('current'), file=g.get('file'), resident=resident)


def _stream_transfer(f, n, direct):
    # A single anonymous page-aligned buffer and aligned file offsets. Vary
    # every block to avoid measuring sparse zero pages or repeated content.
    if n % _STREAM_BLOCK or _STREAM_BLOCK % mmap.PAGESIZE:
        raise ValueError('invalid storage probe alignment')
    fd = f.fileno()
    os.ftruncate(fd, n)
    with mmap.mmap(-1, _STREAM_BLOCK, flags=mmap.MAP_PRIVATE,
                   prot=mmap.PROT_READ | mmap.PROT_WRITE) as block:
        rng = random.Random(0x4B335354)
        block[:] = rng.randbytes(_STREAM_BLOCK)
        sent, received = hashlib.sha256(), hashlib.sha256()
        before = _stream_snapshot(f, n)
        start = time.monotonic()
        for off in range(0, n, _STREAM_BLOCK):
            block[:] = rng.randbytes(_STREAM_BLOCK)
            sent.update(block)
            if os.pwritev(fd, [block], off) != _STREAM_BLOCK:
                raise OSError(errno.EIO, 'short storage probe write')
        written = _stream_snapshot(f, n)
        os.fdatasync(fd)
        advised_write = ram_advise(f, 0, n)
        time.sleep(.2)
        synced = _stream_snapshot(f, n)
        for off in range(0, n, _STREAM_BLOCK):
            if os.preadv(fd, [block], off) != _STREAM_BLOCK:
                raise OSError(errno.EIO, 'short storage probe read')
            received.update(block)
        if sent.digest() != received.digest():
            raise OSError(errno.EIO, 'storage probe mismatch')
        read = _stream_snapshot(f, n)
        advised_read = ram_advise(f, 0, n)
        time.sleep(.25)
        after = _stream_snapshot(f, n)
    # The file still exists here. A drop caused only by unlink would not
    # predict usage with the live model. Counters overlap, so do not add them.
    growth = {key: after[key] - before[key] if None not in (before[key], after[key])
              else None for key in ('current', 'file', 'resident')}
    return dict(direct=direct, bytes=n, before=before, written=written, synced=synced,
                read=read, after=after, delta=growth, advice=[advised_write, advised_read],
                seconds=round(time.monotonic() - start, 3))


def _stream_probe(parent):
    # All probes live inside this new mode-0700 directory. The file is
    # unlinked on close even if a transfer or its verification fails.
    with tempfile.TemporaryDirectory(prefix='.k3-probe-', dir=parent) as tmp:
        direct_error = None
        for direct in (True, False):
            if direct and not getattr(os, 'O_DIRECT', 0):
                direct_error = errno.ENOSYS
                continue
            flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW
            if direct:
                flags |= os.O_DIRECT
            path = Path(tmp) / ('aligned' if direct else 'buffered')
            try:
                fd = os.open(path, flags, 0o600)
                try:
                    with os.fdopen(fd, 'r+b', buffering=0) as f:
                        result = _stream_transfer(f, _STREAM_PROBE_BYTES, direct)
                finally:
                    path.unlink()
                result['direct_errno'] = direct_error
                return result
            except OSError as exc:
                if not direct or exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.ENOSYS,
                                                   errno.EPERM, errno.ENODEV):
                    raise
                direct_error = exc.errno


def _stream_rank(report):
    d = report['delta']
    measured = d['current'] is not None and d['file'] is not None
    # Background reclaim can make a delta negative. Cap the benefit at zero.
    residual = max([0] + [v for v in d.values() if v is not None])
    return (not report['direct'], not measured, residual,
            report['after']['resident'] is None, report['after']['resident'] or 0)


def choose_stream_root():
    choices = []
    for label, parent in _STREAM_DIRS:
        item = dict(candidate=label)
        try:
            if (not os.path.isdir(parent) or os.path.realpath(parent) != parent or
                    not os.access(parent, os.W_OK | os.X_OK)):
                item['skip'] = 'unavailable'
            else:
                item['fs'] = _stream_mount(parent)
                item['free_bytes'] = shutil.disk_usage(parent).free
                if item['free_bytes'] <= _STREAM_MIN_FREE:
                    item['skip'] = 'space'
                elif item['fs'] in ('tmpfs', 'ramfs'):
                    item['skip'] = 'memory_backed'
                elif os.statvfs(parent).f_flag & getattr(os, 'ST_NOEXEC', 0):
                    item['skip'] = 'noexec'
                else:
                    item.update(_stream_probe(parent))
                    choices.append((_stream_rank(item), label, parent))
        except OSError as exc:
            item.update(skip='probe_failed', error=exc.errno)
        emit('stream_storage_probe', **item)
    if not choices:
        raise RuntimeError('no usable private scratch volume above 80 GB')
    _, selected, parent = min(choices, key=lambda x: x[0])
    emit('stream_storage_selection', candidate=selected, eligible=len(choices))
    return parent
