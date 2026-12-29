"""One benchmark submission. Reconnect only to collect its original result."""
import ast
import json
import time

PLE = 'kamara-10-ple-k37a-52424687800'


def session_updates(first, get, deadline, clock=time.monotonic, sleep=time.sleep):
    """Poll one allocation only, including any final reply at the deadline."""
    started = clock()
    end = min(started+3600, deadline-1500)
    op = first
    while True:
        yield op
        if op.done or op.error or not op.name:
            return
        remaining = end-clock()
        if remaining <= 0:
            return
        sleep(min(remaining, 8 if clock()-started < 120 else 20))
        op = get(name=op.name)


def inputs(api, owner):
    from k3mod_saved import saved_core
    from k3mod_publish import _confirm
    core = saved_core(api, owner)
    ple = _confirm(api, owner, PLE, {'ple.k37': 8320040728}, timeout=450)
    if not (ple['verified'] and ple['private'] and ple['slug'] == PLE):
        raise ValueError('invalid archive metadata')
    print('K3POOL_PRIVATE_INPUTS_CONFIRMED', ple['bytes'], flush=True)
    return dict(core=core, ple=owner+'/'+PLE)


class Events:
    def __init__(self, write):
        self.write = write
        self.next = 1
        self.pending = {}

    def accept(self, row):
        seq = row.get('pool_seq')
        if type(seq) is not int or seq < 1:
            raise ValueError('invalid progress index')
        if seq >= self.next:
            self.pending[seq] = row
        while self.next in self.pending:
            self.write(self.pending.pop(self.next))
            self.next += 1


def measure(execute, reconnect, code, nonce, seconds, events, errors):
    end = time.monotonic()+seconds
    try:
        # This is the only place where we submit nonempty code.
        value = execute(code, 'json.dumps([r,pool_events])', seconds)
    except errors:
        pass
    else:
        if value is None:
            return None
        return restore(value, nonce, events)

    # An empty request queues behind the original on the same shell.
    # The notebook snapshots progress so a reconnect cannot lose milestones.
    expr = ('json.dumps([r,pool_events]) if globals().get("pool_finished") '
            'and r.get("nonce")=='+repr(nonce)+' else "null"')
    for attempt in range(1,4):
        if time.monotonic()+30 >= end:
            break
        print('K3POOL_RECONNECT_SAME_KERNEL', attempt, flush=True)
        try:
            reconnect()
            value = execute('', expr, max(1,int(end-time.monotonic())))
        except errors:
            time.sleep(2*attempt)
            continue
        report = restore(value, nonce, events)
        if report is not None:
            print('K3POOL_REPORT_RECOVERED', flush=True)
        return report
    raise ConnectionError('same kernel unreachable')


def restore(value, nonce, events):
    pair = json.loads(ast.literal_eval(value)) if value else None
    if not pair:
        return None
    report, journal = pair
    if report.get('nonce') != nonce:
        raise ValueError('foreign kernel response')
    for item in journal:
        events.accept(json.loads(item))
    if events.next != len(journal)+1 or events.pending:
        raise ValueError('incomplete progress journal')
    return report
