"""Independent native evaluation lanes on training hosts only.
No changes to native inference operators or checkpoint format. Keep full
generation checks; preserve row order and record wall time separately."""
import os,time
from concurrent.futures import ThreadPoolExecutor

def evaluate_modes(rt,arm,rows,tk,recipe,head,hf,backend):
    modes=("sequential","parallel")
    cpu=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 2)
    # Each native process has two OpenMP threads. No oversubscription on a
    # two-core host; both complete suites run independently on four cores.
    workers=min(2,max(1,cpu//2))
    def evaluate(mode):
        return rt.generate(arm+"_"+mode,rows,tk,recipe,head,hf,backend,mode)
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results=dict(zip(modes,pool.map(evaluate,modes)))
    elapsed=time.perf_counter()-start
    assert all(len(results[m][0])==len(rows) for m in modes)
    return results,{"wall_seconds":elapsed,"workers":workers,"cpu_affinity_count":cpu,
                    "sum_process_seconds":sum(results[m][1]["seconds"] for m in modes)}
