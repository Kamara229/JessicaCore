"""K3-IO setup. Inserted in the notebook after the Linux RAM helpers."""

import contextlib
import ctypes
import gc
import mmap
import os
import stat
import time


def _io_group():
    # memory.current already includes page cache. mincore is a diagnostic
    # about these particular files, not a deduction from the measured total.
    probe = ram_probe(os.getpid())
    snap = {k: probe.get('cgroup_' + k + '_bytes') for k in ('current', 'file', 'anon', 'limit')}
    usage = group_usage_path()
    if usage:
        counters = _ram_fields(_ram_read(usage.parent / 'memory.stat'))
        for key in ('file_mapped', 'file_dirty', 'file_writeback', 'shmem',
                    'active_file', 'inactive_file', 'workingset_refault_file', 'pgmajfault'):
            snap[key] = counters.get(key)
    return snap


def _io_resident(f, size):
    """Return resident file bytes, or None if Linux cannot provide the bitmap.

    Map no more than 256 MiB of address space at once. PROT_NONE avoids
    faulting in file data, allocating copies or changing the server's mappings.
    """
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        ptr, length, integer = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
        libc.mmap.argtypes = [ptr, length, integer, integer, integer, ctypes.c_long]
        libc.mmap.restype = ptr
        libc.mincore.argtypes = [ptr, length, ptr]
        libc.mincore.restype = integer
        libc.munmap.argtypes = [ptr, length]
        libc.munmap.restype = integer
        if ctypes.sizeof(ctypes.c_long) < 8:
            return None
        page, step = mmap.PAGESIZE, 256 << 20
        vec = (ctypes.c_ubyte * (step // page))()
        mask = bytes(i & 1 for i in range(256))
        resident = 0
        for off in range(0, size, step):
            n = min(size - off, step)
            addr = libc.mmap(None, n, 0, mmap.MAP_PRIVATE, f.fileno(), off)
            if addr == ptr(-1).value:
                return None
            try:
                if libc.mincore(addr, n, vec):
                    return None
                pages = (n + page - 1) // page
                bits = ctypes.string_at(vec, pages).translate(mask)
                resident += bits.count(b'\x01') * page
                if bits[-1]:
                    resident -= pages * page - n
            finally:
                libc.munmap(addr, n)
        return resident
    except (AttributeError, OSError, OverflowError, MemoryError, ValueError):
        return None


def _io_handles(stack):
    # Use only the four private files whose hashes the payload already
    # checked. Never walk the host cache or follow a link out of this run.
    if len(entries) != 3 or len(manifest) != 3:
        raise ValueError('unexpected GGUF inventory')
    files = []
    for i, (entry, record) in enumerate(zip(entries, manifest), 1):
        if entry.rfilename != record['path'] or entry.size != record['bytes']:
            raise ValueError('unverified GGUF inventory')
        files.append(('gguf' + str(i), md / entry.rfilename, record['bytes']))
    files.append(('ple26', archive, ple['bytes']))
    base = root.resolve()
    for label, path, size in files:
        if not path.resolve().is_relative_to(base):
            raise ValueError('file outside private run')
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
        f = stack.enter_context(os.fdopen(fd, 'rb', buffering=0))
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size != size or size <= 0:
            raise ValueError('unexpected private file type or size')
        # mincore can deliberately return an all-ones vector on files
        # belonging to other users. Do not count that or advise shared links.
        owned = st.st_uid == os.geteuid() and st.st_nlink == 1
        yield label, f, size, owned


def io_residency():
    """Optional per-file snapshot, in bytes. No fadvise and no weight reads."""
    with contextlib.ExitStack() as stack:
        return {key: _io_resident(f, size) if owned else None
                for key, f, size, owned in _io_handles(stack)}


def io_reset():
    started = time.monotonic()
    before = _io_group()
    gc.collect()
    with contextlib.ExitStack() as stack:
        handles = list(_io_handles(stack))
        results = []
        for key, f, size, owned in handles:
            resident = _io_resident(f, size) if owned else None
            results.append(dict(key=key, bytes=size, private=owned, resident_before=resident,
                                resident_after=None, sync=False, ranges=0, failed=0, retried=False))
        for (_, f, size, owned), item in zip(handles, results):
            if not owned:
                continue
            try:
                os.fdatasync(f.fileno())
                item['sync'] = True
            except (AttributeError, OSError):
                pass
            step = 64 << 20
            for off in range(0, size - size % mmap.PAGESIZE, step):
                item['ranges'] += 1
                if not ram_advise(f, off, min(off + step, size)):
                    item['failed'] += 1
        # Give outstanding reads/writeback a chance to settle. Retry only
        # files with material residency left, never evict unrelated cache.
        time.sleep(.25)
        for (_, f, size, owned), item in zip(handles, results):
            if not owned:
                continue
            left = _io_resident(f, size)
            if left is not None and left > (8 << 20):
                item['retried'] = True
                item['resident_before_retry'] = left
                item['ranges'] += 1
                try:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except (AttributeError, OSError):
                    item['failed'] += 1
                left = _io_resident(f, size)
            item['resident_after'] = left
    time.sleep(.25)
    after = _io_group()
    return dict(files=results, before=before['current'], after=after['current'],
                file_after=after['file'], anon_after=after['anon'],
                cgroup_before=before, cgroup_after=after,
                elapsed_s=round(time.monotonic()-started, 3))
