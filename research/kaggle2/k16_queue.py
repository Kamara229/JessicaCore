"""Private paired direct-I/O probe. No router predictions or generated tokens."""
from k37prepare import read,replace


def patch(p):
    marker='def k13_pilot(local,src,ple):'
    body=read('k16_queue.py').split('\n# RUNTIME\n',1)[1]
    p=replace(p,marker,body+'\n\n'+marker)
    p=replace(p,"            emit('local_k141_selected',**summary)", """            r['queue16']=_k16_queue_run(src,stamp,layers)
            emit('k16_queue',**r['queue16'])
            emit('local_k141_selected',**summary)""")
    compile(p,'k16-queue','exec')
    return p


# RUNTIME
def _k16_queue_layers():
    # Keep every sample disjoint from the direct trial and its blind checks.
    old={j for b in (False,True) for _,ids in _k141_groups(list(range(48)),0,b) for j in ids}
    spare=sorted(set(range(48))-old)
    if len(spare)!=36:
        raise ValueError('unexpected K141 probes')
    return [[spare[(6*band+i)*len(spare)//30] for band in range(5)] for i in range(6)]


def _k16_queue_groups(layers,size):
    groups=[[x for j in pick for x in layers[j]] for pick in _k16_queue_layers()]
    spans=sorted((off,off+n) for group in groups for off,n,_ in group)
    if (len(layers)!=48 or any(len(row)!=6 for row in layers)
            or any(a[1]>b[0] for a,b in zip(spans,spans[1:]))
            or any(a<0 or b>size or a%4096 or b%4096 or not 0<b-a<=544*1024 for a,b in spans)):
        raise ValueError('invalid K16 direct read ranges')
    return groups


# The child holds 30 aligned buffers and a single read-only descriptor.
# Synchronize a full first wave before timing. Validate every buffer after
# timing. Both capacities see identical ranges with reversed order each pair.
_K16_QUEUE_CHILD=r"""
import concurrent.futures,hashlib,json,mmap,os,sys,threading,time
threading.stack_size(512*1024)
fd=os.open(sys.argv[1],os.O_RDONLY|os.O_DIRECT|os.O_NOFOLLOW|os.O_CLOEXEC)
stamp,groups=json.load(sys.stdin)
st=os.fstat(fd)
if [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]!=stamp:
    os._exit(41)
buffers=[mmap.mmap(-1,544*1024,flags=mmap.MAP_PRIVATE) for _ in range(30)]
for buf in buffers:
    buf[:]=bytes(len(buf))
def leg(pool,workers,items):
    state=[0,0,0]
    lock=threading.Lock()
    ready=min(workers,len(items))
    def mark():
        state[0]=time.perf_counter_ns()
    gate=threading.Barrier(ready+1,action=mark,timeout=12)
    def take(i):
        off,n,_=items[i]
        if i<ready:
            gate.wait()
        with lock:
            state[1]+=1
            state[2]=max(state[2],state[1])
        got=os.preadv(fd,[memoryview(buffers[i])[:n]],off)
        if got!=n:
            os._exit(41)
        with lock:
            state[1]-=1
    futures=[pool.submit(take,i) for i in range(len(items))]
    gate.wait()
    for f in futures:
        f.result()
    ns=time.perf_counter_ns()-state[0]
    size=0
    for buf,(_,n,want) in zip(buffers,items):
        if hashlib.sha256(memoryview(buf)[:n]).hexdigest()!=want:
            os._exit(41)
        size+=n
    return dict(workers=workers,reads=len(items),bytes=size,ns=ns,
                ready=ready,peak=state[2],verified=True)
records=[]
with concurrent.futures.ThreadPoolExecutor(16) as a,concurrent.futures.ThreadPoolExecutor(32) as b:
    for i,items in enumerate(groups):
        order=[(a,16),(b,32)]
        if i%2:
            order.reverse()
        records.append([leg(p,w,items) for p,w in order])
os.close(fd)
print(json.dumps(records))
"""


def _k16_queue_decide(records,reason=None):
    import statistics
    if reason in ('timeout','unavailable','budget') and records==[]:
        return dict(workers=16,verified=False,reason=reason,records=[],wins=0,
                    speedup=None,median_ratio=None,checked=0)
    if reason is not None or not isinstance(records,list) or len(records)!=6:
        raise ValueError('missing K16 read pairs')
    ratios=[]
    a=b=0
    for i,pair in enumerate(records):
        if (not isinstance(pair,list) or [x['workers'] for x in pair]!=([32,16] if i%2 else [16,32])
                or pair[0]['bytes']!=pair[1]['bytes']):
            raise ValueError('unpaired K16 reads')
        for x in pair:
            if (x['verified'] is not True or x['reads']!=30 or x['ready']!=min(30,x['workers'])
                    or not 1<=x['peak']<=x['ready'] or not 0<x['ns']<120_000_000_000
                    or x['bytes']%4096 or not 30*4096<=x['bytes']<=30*544*1024
                    or any(type(x[k])!=int for k in ('ns','bytes','peak','workers','reads','ready'))):
                raise ValueError('invalid K16 read witness')
        slow,wide=sorted(pair,key=lambda v:v['workers'])
        a+=slow['ns']
        b+=wide['ns']
        ratios.append(wide['ns']/slow['ns'])
    wins=sum(v<1 for v in ratios)
    med=statistics.median(ratios)
    # A total and median reduction of 10%, at least five wins out of
    # six, and observed wider queues in both trial orders are required.
    busy=[any(x['workers']==32 and x['peak']>16 for x in pair) for pair in records]
    use=10*b<=9*a and med<=.90 and wins>=5 and min(sum(busy[::2]),sum(busy[1::2]))>=2
    return dict(workers=32 if use else 16,verified=True,reason='faster' if use else 'retain',
                records=records,wins=wins,speedup=a/b,median_ratio=med,checked=360)


def k16_queue_check(result):
    why=result['reason'] if result['verified'] is False else None
    if result!=_k16_queue_decide(result['records'],why):
        raise ValueError('K16 read decision mismatch')
    return True


def _k16_queue_run(src,stamp,layers):
    import sys
    groups=_k16_queue_groups(layers,stamp[2])
    if not enough(1050):
        return _k16_queue_decide([],'budget')
    _k14_safe('k16_queue')
    try:
        job=subprocess.run([sys.executable,'-c',_K16_QUEUE_CHILD,str(src)],
                           input=json.dumps([stamp,groups]).encode(),
                           capture_output=True,timeout=100)
    except subprocess.TimeoutExpired:
        job=None
    _k14_safe('k16_queue_done')
    if stamp!=local_stamp(src.lstat()) or (job is not None and job.returncode==41):
        raise ValueError('pilot digest mismatch')
    if job is None or job.returncode:
        return _k16_queue_decide([],'timeout' if job is None else 'unavailable')
    result=_k16_queue_decide(json.loads(job.stdout))
    for group,pair in zip(groups,result['records']):
        if sum(x[1] for x in group)!=pair[0]['bytes']:
            raise ValueError('K16 read size mismatch')
    k16_queue_check(result)
    return result
