"""Deterministic native experiment parallelism; real runner benchmark selects layout."""
import os,time,json,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

def capacity():
    cpu=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
    f=Path('/sys/fs/cgroup/cpu.max')
    if f.exists():
        a,b=f.read_text().split()
        if a!='max':cpu=min(cpu,max(1,int(a)//int(b)))
    return max(1,min(8,cpu))

def ordered(fn,items,workers):
    items=list(items)
    if workers==1:return [fn(i) for i in items]
    with ThreadPoolExecutor(max_workers=min(workers,max(1,len(items)))) as ex:
        return list(ex.map(fn,items))

def configure(call,items,reference,out):
    # Same native workload across layouts; exact scores, not merely argmax.
    # Never exceed available CPU or run more than four candidate processes.
    cpu=capacity();configs=list(dict.fromkeys([(1,1),(1,min(2,cpu)),(min(2,cpu),1),(min(4,cpu),1),(1,min(4,cpu))]))
    rows=[]
    for workers,threads in configs:
        os.environ['OMP_NUM_THREADS']=str(threads)
        os.environ['OMP_DYNAMIC']='FALSE'
        t=time.perf_counter()
        values=ordered(call,[(workers,threads,i) for i in items],workers)
        sec=time.perf_counter()-t
        assert all(np.array_equal(a,b) for a,b in zip(values,reference)),(workers,threads)
        rows.append({'workers':workers,'threads':threads,'seconds':sec})
    best=min(rows,key=lambda x:x['seconds'])
    os.environ['OMP_NUM_THREADS']=str(best['threads'])
    report={'cpu_budget':cpu,'layouts':rows,'selected':best,'exact_parity':True}
    (out/'TRAIN_SPEED_LAYOUT.json').write_text(json.dumps(report,indent=2))
    print('TRAIN_SPEED_LAYOUT',json.dumps(report),flush=True)
    return best['workers'],report
