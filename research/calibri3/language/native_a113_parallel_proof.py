"""A10.13: exact candidate-evaluation layout proof, no model edits."""
import hashlib
import json
import os
import time
from pathlib import Path
from .native_experiment_parallel import capacity,ordered
from .native_text_bridge import TextRuntime
from .native_c3p4_audit import extract
from .native_route_learning import sha

def available_memory():
    info=Path('/proc/meminfo').read_text().splitlines()
    avail=int(next(x.split()[1] for x in info if x.startswith('MemAvailable:')))*1024
    limit=Path('/sys/fs/cgroup/memory.max')
    used=Path('/sys/fs/cgroup/memory.current')
    if limit.exists() and used.exists() and limit.read_text().strip()!='max':
        avail=min(avail,max(0,int(limit.read_text())-int(used.read_text())))
    return avail

def digest_rows(rows):
    h=hashlib.sha256()
    for row in rows:
        for a in row:
            h.update(a.tobytes(order='C'))
    return h.hexdigest()

def prove(parent,trial,recipe,tokenizer,head,copy,role,prefixes,out,full):
    out=Path(out).resolve()
    assert len(prefixes)==846 and len(parent)==len(trial)==8
    assert sha(parent[0])!=sha(trial[0])
    assert [sha(p) for p in parent[1:]]==[sha(p) for p in trial[1:]]
    frozen={p:sha(p) for p in (*parent,*trial,recipe,tokenizer,head,copy,role,full)}
    banks=[parent,trial]
    cpu=capacity()
    memory=available_memory()
    # Conservative proof-only budget; do not infer runtime RAM from this.
    workers=2 if cpu>=2 and memory>=6*1024**3 else 1
    threads=max(1,min(2,cpu))
    def run_layout(label,n,t):
        def call(i):
            rt=TextRuntime(full,banks[i],out,{'C3_A910_ROLE_PLAN':str(role),
                'OMP_NUM_THREADS':str(t),'OMP_DYNAMIC':'FALSE'})
            rows=extract(rt,'a113_'+label+'_'+str(i),prefixes,tokenizer,recipe,head,'context_scores',copy)
            return digest_rows(rows)
        start=time.perf_counter()
        values=ordered(call,range(2),n)
        return dict(workers=n,threads=t,seconds=time.perf_counter()-start,digests=values)
    baseline=run_layout('serial',1,threads)
    results=[baseline]
    if workers==2:
        parallel=run_layout('parallel',2,max(1,min(threads,cpu//2)))
        assert parallel['digests']==baseline['digests'],parallel
        results.append(parallel)
    assert all(sha(p)==s for p,s in frozen.items())
    best=min(results,key=lambda x:x['seconds'])
    report=dict(stage='A10.13',prefixes=len(prefixes),cpu_budget=cpu,
        available_memory_bytes=memory,layouts=results,selected=best,
        parallel_tested=workers==2,exact_parity=workers==2,
        speedup=baseline['seconds']/best['seconds'],
        parent_bank_sha=sha(parent[0]),trial_bank_sha=sha(trial[0]),
        immutable=True,training_performed=False,candidate_accepted=False,
        limitations='Two verified banks; proof only. No parallel claim if resource gate skips it.')
    raw=json.dumps(report,allow_nan=False)
    (out/'A113_REPORT.json').write_text(raw+'\n')
    print('A113_REPORT',raw,flush=True)
    return report
