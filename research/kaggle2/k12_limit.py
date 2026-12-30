"""Attach session-local cache advice to the existing, independent peak monitor."""
from k37prepare import read, replace


def patch(payload):
    code = read('k12_limit.py').split('\n# RUNTIME\n', 1)[1]
    seam = 'import threading\n_stop37='
    p = replace(payload, seam, code + '\n' + seam)
    p = replace(p, 'stream_initialize()\ndef pulse37():',
                'stream_initialize()\n_k12_limit = K12Limit(group_usage_path())\n_k12_limit.start()\ndef pulse37():')
    seam = "        stage['files'].append(result)"
    p = replace(p, seam, seam + '\n        _k12_limit.register(dest, rec)')
    p = replace(p, '    io_thread.join(5)', '    _k12_limit.finish()\n    io_thread.join(5)')
    compile(p, 'k12-limit', 'exec')
    return p


# RUNTIME
import errno
import stat


class K12Limit:
    # Soft thresholds trigger limited action. The unmodified session monitor
    # still scores the maximum of actual cgroup samples and the kernel peak.
    def __init__(self, usage):
        self.usage = usage
        self.files = ()
        self.next_trim = {}
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.info = dict(file_threshold=7_000_000_000, total_threshold=14_000_000_000,
                         registration_errors=0, samples=0, stages={}, requested_bytes=0,
                         attempts=0, accepted=0, partial=0, advice=0, failures=0)
        self.info['scope'] = self.scope()

    def scope(self):
        # Never request host, parent or shared reclaim. Fail closed unless
        # the kernel has already delegated a non-root cgroup v2 leaf to us.
        u = self.usage
        if not u or u.name != 'memory.current':
            return 'no_v2'
        root = Path('/sys/fs/cgroup')
        base = u.parent
        if base == root or not base.is_relative_to(root) or '..' in base.parts:
            return 'no_private_leaf'
        uid = os.geteuid()
        if uid == 0:
            return 'privileged_uid_excluded'
        try:
            if _ram_read(Path('/proc/self/cgroup')).strip() != '0::/' + str(base.relative_to(root)):
                return 'membership_changed'
            if base.resolve(strict=True) != base or os.statvfs(base).f_flag & os.ST_RDONLY:
                return 'not_writable'
            if _ram_read(base/'cgroup.type').strip() != 'domain':
                return 'not_domain'
            children = _ram_fields(_ram_read(base/'cgroup.stat'))
            if children.get('nr_descendants') != 0 or children.get('nr_dying_descendants') != 0:
                return 'not_leaf'
            if _ram_read(base/'memory.swap.max').strip() != '0':
                return 'swap_not_disabled'
            for path in (base, base/'cgroup.procs', base/'memory.reclaim'):
                st = path.lstat()
                if (stat.S_ISLNK(st.st_mode) or st.st_uid != uid or
                        not st.st_mode & stat.S_IWUSR or not os.access(path, os.W_OK)):
                    return 'not_delegated'
            # During builds and process transitions, skip rather than
            # making assumptions about unfamiliar processes.
            allowed = {os.getpid()}
            server = globals().get('ram_server')
            if server is not None and server.poll() is None:
                allowed.add(server.pid)
            members = set(map(int, _ram_read(base/'cgroup.procs').split()))
            if members != allowed:
                return 'not_exclusive'
            return 'delegated'
        except (OSError, ValueError, RuntimeError):
            return 'unavailable'

    def register(self, path, record):
        # Called only for completed, private local replicas. Keep identities,
        # not open descriptors, so cleanup never depends on this observer.
        try:
            st = path.lstat()
            parent = path.parent.lstat()
            if (path.name != record['name'] or path.name not in MOD_NAMES + ('ple.k37',)
                    or st.st_size != record['bytes'] or st.st_nlink != 1
                    or st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) != 0o400
                    or not stat.S_ISDIR(parent.st_mode) or parent.st_mode & 0o077
                    or parent.st_uid != st.st_uid):
                raise ValueError('not a private local replica')
            if st.st_size >= mmap.PAGESIZE:
                self.files += ((path, local_stamp(st)),)
        except (OSError, ValueError):
            self.info['registration_errors'] += 1

    def trim(self, phase, row):
        # A late writeback can leave clean pages after immediate DONTNEED.
        # Avoid sweeping live dense/PLE mappings or rescanning cold shards
        # on every tick. Never assume advice removed the cgroup charge.
        now = time.monotonic()
        for path, saved in self.files:
            if phase not in ('local_copy','build','initial_sha256','final_sha256'):
                if path.name != MOD_NAMES[1]:
                    continue
            if now < self.next_trim.get(path, 0):
                continue
            self.next_trim[path] = now + 45
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
                with os.fdopen(fd, 'rb', buffering=0) as f:
                    st = os.fstat(fd)
                    if local_stamp(st) != saved or st.st_nlink != 1:
                        raise ValueError('identity changed')
                    before = _io_resident(f, st.st_size)
                    row['probes'] += 1
                    if before is None:
                        row['missing_residency'] += 1
                    elif before >= (2 << 20):
                        if not ram_advise(f, 0, st.st_size):
                            row['advice_errors'] += 1
                        else:
                            self.info['advice'] += 1
                            row['last_advice'] = dict(before=before, after=_io_resident(f, st.st_size),
                                                      expert=path.name == MOD_NAMES[1])
            except (OSError, ValueError):
                row['advice_errors'] += 1
            break

    def reclaim(self, snap, excess):
        info = self.info
        if info['scope'] != 'delegated' or info['partial'] >= 3:
            return
        # Request at most 128 MiB from an ample cold file cache, never
        # anonymous memory. No fallback to a less restrictive interface.
        n = min(excess, 128 << 20, (snap.get('inactive_file') or 0) - (512 << 20))
        if n < 32 << 20 or _stop37.is_set():
            return
        status = self.scope()
        if status != 'delegated':
            info['last_skip'] = status
            return
        info['attempts'] += 1
        try:
            fd = os.open(self.usage.parent/'memory.reclaim', os.O_WRONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
            try:
                if os.fstat(fd).st_uid != os.geteuid() or self.scope() != 'delegated' or _stop37.is_set():
                    info['last_skip'] = 'scope_changed'
                    return
                data = f'{n} swappiness=0\n'.encode()
                info['requested_bytes'] += n
                if os.write(fd, data) != len(data):
                    raise OSError(errno.EIO, 'short reclaim request')
                info['accepted'] += 1
            finally:
                os.close(fd)
        except OSError as issue:
            if issue.errno == errno.EAGAIN:
                info['partial'] += 1
            else:
                info.update(scope='rejected', reclaim_errno=issue.errno)

    def tick(self, phase, snap):
        info = self.info
        info['samples'] += 1
        row = info['stages'].setdefault(phase, dict(samples=0, high=0, probes=0,
                                                  missing_residency=0, advice_errors=0, peak={}))
        row['samples'] += 1
        if not snap.get('current') or snap.get('file') is None:
            info['failures'] += 1
            return
        if snap['current'] >= row['peak'].get('current',0):
            row['peak'] = snap
        row.setdefault('refault_begin', snap.get('workingset_refault_file'))
        row['refault_end'] = snap.get('workingset_refault_file')
        excess = max(snap['current'] - info['total_threshold'], snap['file'] - info['file_threshold'])
        if excess > 0 and phase not in ('cleanup','end'):
            row['high'] += 1
            self.trim(phase, row)
            self.reclaim(snap, excess)

    def loop(self):
        cpu_start = time.thread_time_ns()
        self.info['max_tick_ns'] = 0
        try:
            while not _stop37.wait(.4):
                start_ns = time.monotonic_ns()
                self.tick(io_session['phase'], _io_group())
                self.info['max_tick_ns'] = max(self.info['max_tick_ns'], time.monotonic_ns() - start_ns)
        except Exception as exc:
            self.info['observer_error'] = type(exc).__name__
        finally:
            # Concurrent observer CPU, never added to wall-clock decode.
            self.info['observer_cpu_ns'] = time.thread_time_ns() - cpu_start

    def start(self):
        emit('local_limit_start', scope=self.info['scope'], total=self.info['total_threshold'],
             file=self.info['file_threshold'])
        self.thread.start()

    def finish(self):
        self.thread.join(3)
        result = self.info if not self.thread.is_alive() else dict(observer_error='join_timeout')
        r['cache_watch'] = result
        emit('local_limit_end', **{k:v for k,v in result.items() if k != 'stages'})
