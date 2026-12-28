"""Collect cgroup counters from startup through release of private scratch space."""
import threading


def stream_prefix(answer):
    # The old response ended at the cap. Check its entire text as an exact
    # prefix, without exporting either completion or assuming token boundaries.
    state = hashlib.sha256()
    for c in answer:
        state.update(c.encode())
        if state.hexdigest() == STREAM_LOGIC_SHA256:
            return True
    return False


def stream_sample(next_stage=None):
    with stream_lock:
        session = io_session
        phase = session['phase']
        now = round(time.monotonic()-start, 3)
        current, limit, file, anon = _ram_group(Path('/proc/self'), Path('/sys/fs/cgroup'))
        kernel = _ram_num(_ram_read(peak_path)) if peak_path else None
        if kernel is not None:
            session['kernel_peak_bytes'] = max(session['kernel_peak_bytes'] or 0, kernel)
        if not session['samples']:
            session.update(initial_bytes=current, initial_kernel_peak_bytes=kernel, limit_bytes=limit)
        row = session['stages'].setdefault(phase, dict(begin_s=now, samples=0, peak_bytes=0,
                                                       max_file_bytes=None, max_anon_bytes=None))
        session['samples'] += 1
        row['samples'] += 1
        if not current:
            session['missing'] += 1
        for label, value in (('max_file_bytes', file), ('max_anon_bytes', anon)):
            if value is not None:
                row[label] = max(row[label] or 0, value)
        if current and current >= row['peak_bytes']:
            row.update(peak_bytes=current, at_s=now, file_at_peak=file, anon_at_peak=anon)
            if current >= session['peak_bytes']:
                session.update(peak_bytes=current, at_s=now, at_stage=phase,
                               file_at_peak=file, anon_at_peak=anon)
        if next_stage:
            row.update(end_s=now, end_bytes=current, end_file_bytes=file, end_anon_bytes=anon,
                       kernel_peak_to_date=kernel)
            emit('stream_memory', section=phase, **row)
            session['phase'] = next_stage
            if next_stage != 'end':
                session['stages'].setdefault(next_stage, dict(begin_s=now, samples=0, peak_bytes=0,
                                                               max_file_bytes=None, max_anon_bytes=None))


def stream_monitor():
    try:
        while not _stop37.wait(.15):
            stream_sample()
    except Exception:
        with stream_lock:
            io_session['missing'] += 1
            io_session['monitor_failed'] = True


def stream_initialize():
    global io_session, stream_lock, peak_path, io_thread
    io_session = dict(peak_bytes=0, samples=0, missing=0, kernel_peak_bytes=None, stages={},
                      includes_setup=True, includes_control=False, phase='startup')
    stream_lock = threading.Lock()
    usage = group_usage_path()
    peak_path = usage.with_name('memory.peak' if usage.name == 'memory.current' else
                                'memory.max_usage_in_bytes') if usage else None
    stream_sample()
    io_thread = threading.Thread(target=stream_monitor, daemon=True)
    io_thread.start()


def stream_cold_ranges(index):
    # Only the fully contained pages of the private source PLE and MoE tensors
    # are cold after the loader. Leave dense GGUF and the packed PLE live.
    before = _io_group()
    if index > 0 and (before['current'] or 0) < 14_500_000_000:
        return
    attempted = failed = 0
    with contextlib.ExitStack() as stack:
        for label, f, size, owned in _io_handles(stack):
            if not owned or label == 'ple26':
                continue
            for lo, hi in cold_ranges.get(label, ()):
                if not 0 <= lo < hi <= size:
                    raise ValueError('invalid private tensor range')
                attempted += 1
                failed += int(not ram_advise(f, lo, hi))
    emit('stream_advice', before_request=index, ranges=attempted, failed=failed,
         current=before['current'], after=_io_group()['current'])


def stream_finish():
    _stop37.set()
    io_thread.join(5)
    stream_sample('end')
    if io_thread.is_alive():
        io_session['missing'] += 1
    # Include short spikes also seen by the independent server and query samplers.
    peaks = [io_session['peak_bytes']]
    for arm in r.get('arms', []):
        peaks.append(arm.get('peak_arm_cgroup_bytes') or 0)
        peaks.extend(row.get('peak_sampled_cgroup_bytes') or 0 for row in arm['rows'])
    io_session['peak_bytes'] = max(peaks)
    r['session_cgroup'] = io_session
    high = max(io_session['peak_bytes'], io_session['kernel_peak_bytes'] or 0)
    under = not io_session['missing'] and 0 < high <= 16_000_000_000
    r.update(goal_met=False, whole_session_goal_met=False, verified=False,
             session_under_16gb=under, session_peak_bytes=high, quality_passed=False)
    emit('stream_session', sampled_bytes=io_session['peak_bytes'], kernel_bytes=io_session['kernel_peak_bytes'],
         observed_peak=high, missing=io_session['missing'], under_limit=under)
    if not r.get('arms'):
        return
    arm = r['arms'][0]
    g = stream_gate(arm, suite, io_session)
    intact = bool(r.get('shards_ok') and r.get('original_shards_restored') and
                  len(r.get('disk_checks', [])) == 7 and not r['errors'])
    g['technical'] = g['technical'] and intact
    g['quality_passed'] = g['quality_passed'] and intact
    g['goal_met'] = g['goal_met'] and intact and under
    g['direct_only'] = bool(arm.get('witness', {}).get('io', {}).get('direct') and
                            arm['witness']['io']['buffered'] == 0)
    r['comparisons']['pool'] = g
    r['checkpoint']['comparisons']['pool'] = g
    r.update(verified=g['technical'], quality_passed=g['quality_passed'], goal_met=g['goal_met'],
             whole_session_goal_met=g['goal_met'], packed_expert_decode=arm['runtime_ok'])
    emit('ram_comparison', label='pool', **{k:v for k,v in g.items() if k!='query_delta'})
    emit('k3cal_checkpoint', checkpoint=r['checkpoint'])
