"""Startup telemetry for the fixed 48-block CPU Pool. Never export raw server logs."""
import hashlib
import http.client
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

POOL_SERVER_SECONDS = 40 * 60

# Measurements concern tensor binding, not resident pages. The mmap operation
# may leave individual weights untouched until the graph needs them.
POOL_MAP_BEGIN = r'''
        int pool_layer_id = -1;
        int pool_dot = 0;
        const bool pool_block = std::sscanf(ggml_get_name(cur), "blk.%2d.%n",
                &pool_layer_id, &pool_dot) == 1 && pool_dot && pool_layer_id >= 0 && pool_layer_id < 48;
        const long long pool_bind_us = ggml_time_us();
        if (pool_block) {
            std::fprintf(stderr, "K3PL bind %d %lld %zu %d\n", pool_layer_id, pool_bind_us, n_size, (int)from_mapping);
        }
'''
POOL_MAP_END = r'''
        if (pool_block) {
            std::fprintf(stderr, "K3PL bound %d %lld %zu %d\n", pool_layer_id, (long long)ggml_time_us(),
                         n_size, (int)from_mapping);
        }
'''

# Only worker 0 writes the diagnostic state. A slot is one down, gate or up
# projection in one block. No extra barriers or reads from model pages.
POOL_FIRST = r'''
static unsigned char pool_seen[144];
static void pool_first_load(int slot, int64_t tokens) {
    if (pool_seen[slot]) return;
    pool_seen[slot] = 1;
    fprintf(stderr, "K3PL read %d %lld %lld %llu\n", slot, (long long)ggml_time_us(),
            (long long)tokens, (unsigned long long)atomic_load(&kio_read_bytes));
}
static void pool_first_ready(int slot) {
    if (pool_seen[slot] != 1) return;
    pool_seen[slot] = 2;
    fprintf(stderr, "K3PL filled %d %lld %d %llu\n", slot, (long long)ggml_time_us(),
            (int)kio_n, (unsigned long long)atomic_load(&kio_read_bytes));
}
'''


def pool_patch(src):
    """Instrument only the pinned engine in temporary storage, after the Pool patches."""
    def insert(text, at, value):
        if text.count(at) != 1:
            raise ValueError('unexpected layer trace anchor: '+at[:70])
        return text.replace(at, value)
    loader = src/'src/llama-model-loader.cpp'
    binding = '        const bool from_mapping = use_mmap || lazy.has(cur);'
    bound = '        size_done += n_size;'
    body = insert(loader.read_text(), binding, binding+POOL_MAP_BEGIN)
    loader.write_text('#include <cstdio>\n'+insert(body,bound,POOL_MAP_END+bound))
    cpu = src/'ggml/src/ggml-cpu/ggml-cpu.c'
    begin = 'static void k3_before(const struct ggml_tensor *w, const struct ggml_tensor *ids, int slot) {'
    body = insert(cpu.read_text(),begin,POOL_FIRST+begin+'\n    pool_first_load(slot, ids->ne[1]);')
    # All workers have completed k3_fill and its existing barrier here.
    body = insert(body,'        if (ith == 0) kio_report();',
                  '        if (ith == 0) { pool_first_ready(k3_projection); kio_report(); }')
    cpu.write_text(body)
    return {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (loader,cpu)}


class PoolLayers:
    pattern = re.compile(rb'K3PL (bind|bound|read|filled) (\d{1,3}) (\d{1,20}) (\d{1,20}) (\d{1,20})$')

    def __init__(self):
        self.partial = b''
        self.rows = {}
        self.waiting = {}
        self.last = None
        self.archive = False
        self.bad_pairs = 0
        self.io_passes = 0
        self.last_io = {}

    def consume(self, data):
        lines = (self.partial+data).split(b'\n')
        self.partial = lines.pop()[-256:]
        changed = set()
        for line in lines:
            if b'K3MOD_ARCHIVE_ONLY' in line:
                self.archive = True
            if b'K3_IO prepared=' in line:
                self.io_passes += 1
                self.last_io = {k.decode():int(v) for k,v in re.findall(
                    rb'\b(prepared|direct|buffered|bytes|resident|peak)=(\d{1,20})\b',
                    line[line.index(b'K3_IO prepared='):])}
            match = self.pattern.search(line.rstrip())
            if not match:
                continue
            action = match[1].decode()
            n, at, arg, count = map(int, match.groups()[1:])
            moe = action in ('read','filled')
            layer = n//3 if moe else n
            if layer >= 48:
                continue
            part = ('down','gate','up')[n%3] if moe else 'tensor'
            key = (layer,part)
            row = self.rows.setdefault(layer,dict(layer=layer,bound=0,logical_bytes=0,mapped_bytes=0,
                                                  bind_us=0,first_fill={}))
            self.last = dict(layer=layer,part=part,action=action,at_us=at)
            changed.add(layer)
            if action in ('bind','read'):
                self.waiting[key]=(at,arg,count)
                continue
            prev = self.waiting.pop(key,None)
            if not prev or at < prev[0] or (moe and count < prev[2]):
                self.bad_pairs += 1
                continue
            if moe:
                row['first_fill'][part]=dict(tokens=prev[1],loads=arg,read_bytes=count-prev[2],
                                             fill_us=at-prev[0],start_us=prev[0],end_us=at)
            else:
                row['bound']+=1
                row['logical_bytes']+=arg
                row['mapped_bytes']+=arg if count else 0
                row['bind_us']+=at-prev[0]
        return changed

    def update(self, stream, elapsed, emit):
        touched=set()
        while True:
            block=stream.read(65536)
            if not block:
                break
            touched.update(self.consume(block))
        for layer in sorted(touched):
            emit('pool_layer',elapsed_s=elapsed,**self.rows[layer])

    def summary(self):
        return dict(blocks_seen=len(self.rows),
                    blocks_bound=sum(x['bound']>0 for x in self.rows.values()),
                    blocks_with_three_fills=sum(len(x['first_fill'])==3 for x in self.rows.values()),
                    pending=[dict(layer=k[0],part=k[1],start_us=v[0]) for k,v in self.waiting.items()],
                    bad_pairs=self.bad_pairs,last=self.last,archive_seen=self.archive,
                    io_passes=self.io_passes,last_io=self.last_io)


def pool_health(timeout):
    try:
        with urllib.request.urlopen('http://127.0.0.1:18089/health',timeout=timeout) as res:
            return res.status
    except urllib.error.HTTPError as err:
        err.close()
        return err.code
    except (OSError, http.client.HTTPException) as err:
        return type(err).__name__


def pool_cpu_s(pid):
    try:
        stat=Path('/proc/%d/stat'%pid).read_text().rpartition(')')[2].split()
        return round((int(stat[11])+int(stat[12]))/os.sysconf('SC_CLK_TCK'),3)
    except (OSError,IndexError,ValueError):
        return None


def pool_wait(proc, path, until, report, emit, probe, clock=time.monotonic, sleep=time.sleep, health=pool_health):
    started=clock()
    end=min(until-60,started+POOL_SERVER_SECONDS)
    status=report['pool_startup']=dict(timeout_s=POOL_SERVER_SECONDS,available_s=round(end-started,2))
    trace=PoolLayers()
    next_info=started
    checks=0
    http=None
    with path.open('rb') as stream:
        while True:
            remaining=end-clock()
            if proc.poll() is None and remaining>0:
                http=health(min(4,remaining))
                checks+=1
            now=clock()
            elapsed=round(now-started,3)
            trace.update(stream,elapsed,emit)
            code=proc.poll()
            outcome=('exited' if code is not None else
                     'ready' if http==200 and now<=end else
                     'timeout' if now>=end else 'starting')
            if now>=next_info or outcome!='starting':
                status.update(outcome=outcome,elapsed_s=elapsed,health=http,checks=checks,cpu_s=pool_cpu_s(proc.pid),
                              exit_before_cleanup=code,**trace.summary())
                memory=probe(proc.pid) if code is None else {}
                emit('pool_boot',**status,**memory)
                next_info=now+30
            if outcome!='starting':
                status['layers']=[trace.rows[i] for i in sorted(trace.rows)]
                if outcome=='ready':
                    return proc.pid
                if outcome=='exited':
                    raise RuntimeError('Pool server exited before readiness: code=%s'%code)
                raise TimeoutError('Pool /health timeout after %.1fs, last=%s'%(elapsed,http))
            sleep(min(2,max(0,end-clock())))
