"""Read the four validated input files in place. Only the dense shard is warmed."""
import contextlib
import hashlib
import mmap
import os
from pathlib import Path
import stat
import time


def _lean_inputs(folder, ple, doc):
    # mod_inputs already resolved both private mounts beneath /kaggle/input.
    # Recheck identities, rather than assuming a particular dataset layout.
    parts = doc['parts']
    if tuple(x['name'] for x in parts) != MOD_NAMES or ple.name != doc['ple']['name']:
        raise ValueError('unexpected Pool files')
    return [(folder / x['name'], x) for x in parts] + [(ple, doc['ple'])]


def _lean_stamps(folder, ple, doc):
    stamps = {}
    for path, rec in _lean_inputs(folder, ple, doc):
        stamp = local_stamp(path.lstat())
        if stamp[2] != rec['bytes'] or stamp[2] <= 0:
            raise ValueError('unexpected Pool module length')
        stamps[path] = stamp
    if len({s[:2] for s in stamps.values()}) != 4 or sum(s[2] for s in stamps.values()) != doc['total_bytes']:
        raise ValueError('aliased or incomplete Pool modules')
    return stamps


def _lean_memory():
    snap = _io_group()
    current = snap.get('current')
    limit = min(snap.get('limit') or 16_000_000_000, 16_000_000_000)
    if not current or current <= 0:
        raise RuntimeError('missing cgroup usage during Pool preparation')
    # Allow for a read window, kernel readahead and background activity.
    if current + (64 << 20) > limit:
        raise MemoryError('insufficient cgroup headroom for Pool preparation')
    return snap


@contextlib.contextmanager
def _lean_open(path, expected, direct=False):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
    if direct:
        if not getattr(os, 'O_DIRECT', 0) or not hasattr(os, 'preadv'):
            raise RuntimeError('direct Pool reads unavailable')
        flags |= os.O_DIRECT
    with os.fdopen(os.open(path, flags), 'rb', buffering=0 if direct else -1) as f:
        if local_stamp(os.fstat(f.fileno())) != expected:
            raise ValueError('Pool module changed before open')
        yield f
        if local_stamp(os.fstat(f.fileno())) != expected or local_stamp(path.lstat()) != expected:
            raise ValueError('Pool module changed during read')


def lean_stage(folder, ple, doc):
    stamps = _lean_stamps(folder, ple, doc)
    state = dict(strategy='ram_pool', bytes=0, verified=False, direct_probe_bytes={},
                 module_bytes=doc['total_bytes'], before=_lean_memory())
    r['local_copy'] = state
    # Confirm actual aligned reads, not just that open() accepted O_DIRECT.
    # These small reads are diagnostics, independent of the eight full digests.
    with mmap.mmap(-1, 32*mmap.PAGESIZE, flags=mmap.MAP_PRIVATE) as block:
        for path in (folder / MOD_NAMES[1], ple):
            with _lean_open(path, stamps[path], direct=True) as f:
                count = os.preadv(f.fileno(), [block], 0)
                if count != min(len(block), stamps[path][2]):
                    raise OSError('short direct Pool probe')
                state['direct_probe_bytes'][path.name] = count
    state['after_probe'] = _lean_memory()
    emit('lean_storage', **state)
    return stamps


def lean_warm(folder, ple, doc, stamps):
    stream_sample('dense_warm')
    state = r['local_copy']
    state['verified'] = False
    if _lean_stamps(folder, ple, doc) != stamps:
        raise ValueError('Pool modules changed before warmup')
    path, rec = _lean_inputs(folder, ple, doc)[0]
    before = _lean_memory()
    peak = before['current']
    started = time.monotonic()
    digest = hashlib.sha256()
    done = 0
    # Read into the kernel page cache via an ordinary, sequential descriptor.
    # Leave its pages available to the server without a second file or mlock.
    with _lean_open(path, stamps[path]) as f, memoryview(bytearray(_PLE_WINDOW)) as block:
        while done < rec['bytes']:
            budget(900)
            count = f.readinto(block[:min(len(block), rec['bytes'] - done)])
            if not count:
                raise OSError('short dense Pool read')
            digest.update(block[:count])
            done += count
            after = _lean_memory()
            peak = max(peak, after['current'])
            if done % (1 << 30) == 0:
                emit('lean_progress', warmed_bytes=done, current=after['current'], file=after.get('file'))
    if digest.hexdigest() != rec['sha256']:
        raise ValueError('dense Pool SHA256 mismatch')
    if _lean_stamps(folder, ple, doc) != stamps:
        raise ValueError('Pool modules changed during warmup')
    state.update(verified=True, warmed_bytes=done, dense_sha256=digest.hexdigest(),
                 warm_seconds=round(time.monotonic()-started, 3), warm_peak_bytes=peak,
                 before_warm=before, after_warm=after)
    emit('lean_ready', **state)


def lean_mappings(pid, folder, archive, doc, sources):
    if _lean_stamps(folder, archive, doc) != sources:
        raise ValueError('Pool input identities changed')
    mapped = set()
    with (Path('/proc') / str(pid) / 'maps').open() as lines:
        for line in lines:
            fields = line.split(None, 5)
            if not fields[1].startswith('r-'):
                continue
            major, minor = fields[3].split(':')
            mapped.add((int(major, 16), int(minor, 16), int(fields[4])))
    result = {}
    # The tiny third GGUF is a descriptor; it need not remain mapped.
    for path in (folder / MOD_NAMES[0], folder / MOD_NAMES[1], archive):
        dev, ino = sources[path][:2]
        result[path.name] = (os.major(dev), os.minor(dev), ino) in mapped
    emit('lean_mapped', files=result, source_mapped=all(result.values()))
    if not all(result.values()):
        raise ValueError('missing original Pool mappings')
    return result


def lean_residency(folder, ple, doc):
    # On shared mounts, mincore may be disabled or return a synthetic all-ones
    # bitmap. Even trustworthy values are file residency, never private RSS.
    result = dict.fromkeys(('gguf1', 'gguf2', 'gguf3', 'ple26'))
    for key, (path, rec) in zip(result, _lean_inputs(folder, ple, doc)):
        try:
            st = path.lstat()
            if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or st.st_nlink != 1
                    or st.st_size != rec['bytes'] or _stream_mount(str(path.parent)) not in
                    ('ext2', 'ext3', 'ext4', 'xfs', 'btrfs')):
                continue
            with _lean_open(path, local_stamp(st)) as f:
                result[key] = _io_resident(f, st.st_size)
        except (OSError, ValueError):
            result[key] = None
    return result
