"""Measured real-model training acceleration: same objective, samples and parameters.
Each worker runs in an isolated process for independent peak RSS. No promotion."""
import argparse,json,os,resource,statistics,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .native_full_ffn_model import FullFFN
from .native_training_acceleration import FastFullFFN,FrozenHeadBatch
from .native_late_model import WIDTH
from .native_late_train import parity

def run(plans,recipe,trace,meta,out,arm,threads,batch):
    torch.set_num_threads(threads);torch.manual_seed(20270208)
    torch.set_float32_matmul_precision("highest")
    m=json.loads(meta.read_text())
    data=np.memmap(trace,dtype="<f4",mode="r",offset=4,shape=(m["prefixes"],640+2*53248+WIDTH))
    samples=m["samples"];active=m["active"]
    idx=torch.tensor([s[0] for s in samples]);slot=torch.tensor([s[1] for s in samples])
    y=torch.tensor([s[2] for s in samples]);w=torch.tensor([s[3] for s in samples])
    traces=torch.from_numpy(np.array(data[:,-WIDTH:]))
    core=arm in ("reference","readout_cache","fast")
    start=time.perf_counter()
    if arm in ("reference","head_reference"):
        model=FullFFN(plans,recipe,active,core)
    else:
        model=FastFullFFN(plans,recipe,active,core,fast_matrices=arm=="fast")
    parameters=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([{"params":model.heads.parameters(),"lr":.005}]+([{"params":model.core_parameters(),"lr":.001}] if core else []),weight_decay=0.)
    pre=parity(model,data,[0,31,64,len(data)-1])
    cache=None
    if arm=="head_cached":
        # Use identical differentiable-model base, not subtly different C
        # rounding. Compute once, then discard full inactive scores.
        with torch.no_grad():
            h=torch.cat([model.hidden(traces[idx[b]],slot[b]) for b in torch.arange(len(y)).split(64)])
            z=torch.cat([model.base(b) for b in h.split(64)])
            cache=FrozenHeadBatch(h,z,active,y,w,slot);del z
    setup=time.perf_counter()-start
    def loss(b):
        if cache is not None:return cache.loss(model.heads,b)
        z=model(traces[idx[b]],slot[b])
        ce=F.cross_entropy(z,y[b],reduction="none")
        gold=z.gather(1,y[b,None])[:,0]
        rival=z.scatter(1,y[b,None],-torch.inf).amax(-1)
        return ((ce+.5*(w[b]>=4).float()*F.relu(2.+rival-gold))*w[b]).sum()/w[b].sum()
    rng=torch.Generator().manual_seed(20270209)
    probe=torch.randperm(len(y),generator=rng)[:32]
    opt.zero_grad(set_to_none=True);l=loss(probe);l.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
    grad=torch.cat([p.grad.detach().reshape(-1) for p in parameters]).numpy()
    np.save(out/"initial_grad.npy",grad)
    initial_loss=float(l.detach())
    # Warm up using the same initial objective; no optimizer step.
    for _ in range(2):
        opt.zero_grad(set_to_none=True);loss(probe).backward()
    times=[];losses=[];seen=0
    rng=torch.Generator().manual_seed(20270210)
    for i in range(32):
        b=torch.randperm(len(y),generator=rng)[:batch]
        t=time.perf_counter();opt.zero_grad(set_to_none=True)
        l=loss(b);assert torch.isfinite(l);l.backward()
        torch.nn.utils.clip_grad_norm_(parameters,5.,error_if_nonfinite=True)
        opt.step();times.append(time.perf_counter()-t);losses.append(float(l.detach()));seen+=len(b)
    report={"arm":arm,"threads":threads,"batch":batch,"setup_seconds":setup,"steps":32,
        "seconds":sum(times),"median_step_seconds":statistics.median(times),"samples_per_second":seen/sum(times),
        "initial_loss":initial_loss,"losses":losses,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "native_parity":pre,"trainable_scalars":sum(p.numel() for p in parameters),
        "derived_tied_cache_bytes":getattr(model,"training_tied_cache",torch.empty(0)).numel()*4,
        "cuda_available":torch.cuda.is_available(),"cpu_count":os.cpu_count(),
        "no_dense_trainable_master":True}
    (out/"REPORT.json").write_text(json.dumps(report,indent=2))
    print("TRAIN_SPEED_WORKER",json.dumps(report),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--plans",nargs=8,type=Path,required=True)
    for k in ("recipe","trace","meta","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",required=True,choices=("reference","readout_cache","fast","head_reference","head_cached"))
    p.add_argument("--threads",type=int,required=True);p.add_argument("--batch",type=int,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    run(a.plans,a.recipe,a.trace,a.meta,a.out,a.arm,a.threads,a.batch)
