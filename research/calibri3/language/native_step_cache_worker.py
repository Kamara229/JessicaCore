"""Isolated full-architecture CPU minibatch sizing and length bucketing.
Each arm trains the exact same physical parameters and target exposures.
Only partition of independent prefixes within each optimizer step changes."""
import hashlib,json,time,resource
import numpy as np
import torch
from torch.nn import functional as F
from .native_architecture_model import ArchitectureModel
from .native_step_decode_cache import StepDecodeCache

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def worker(plans,recipe,prefixes,targets,refs,out,name,size,bucket,reuse):
    torch.set_num_threads(2);torch.manual_seed(20270208)
    start=time.perf_counter()
    model=ArchitectureModel(plans,recipe)
    ps=[p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in ps)==597703
    ids=[torch.tensor(p) for p in prefixes]
    cache=StepDecodeCache(model) if reuse else None
    cache_bytes=0;decode_seconds=0.;vjp_seconds=0.
    opt=torch.optim.AdamW(ps,lr=.0001,weight_decay=0.,foreach=False)
    rng=np.random.default_rng(20270209)
    times=[];losses=[];real=0;padded=0;slots=0
    maxerr=0.
    # Native reference parity on all real prefixes, including the shortest
    # and longest sequences, under the proposed partition.
    order=list(range(len(ids)))
    if bucket:order.sort(key=lambda i:len(ids[i]))
    with torch.no_grad():
        for off in range(0,len(order),size):
            part=order[off:off+size];h,z=model.batch_forward([ids[i] for i in part])
            for j,i in enumerate(part):
                r=torch.from_numpy(refs[i][640:].reshape(2,53248))
                err=float((z[j]-r).abs().max())
                assert err<.002 and torch.equal(z[j].argmax(-1),r.argmax(-1)),(name,i,err)
                maxerr=max(maxerr,err)
    setup=time.perf_counter()-start
    for step in range(4):
        order=rng.permutation(len(ids)).tolist()
        if bucket:order.sort(key=lambda i:len(ids[i]))
        denom=sum(w for i in order for s,k,w in targets[i])
        opt.zero_grad(set_to_none=True);t=time.perf_counter();value=0.
        if cache:
            t0=time.perf_counter();cache_bytes=cache.begin();decode_seconds+=time.perf_counter()-t0
        for off in range(0,len(order),size):
            part=order[off:off+size];_,z=model.batch_forward([ids[i] for i in part])
            terms=[]
            for j,i in enumerate(part):
                for s,k,w in targets[i]:
                    v=z[j,s];y=torch.tensor([k])
                    ce=F.cross_entropy(v[None],y)
                    rival=v.scatter(0,y,-torch.inf).amax()
                    terms.append((ce+.5*float(w>=4)*F.relu(2.+rival-v[k]))*w)
            loss=torch.stack(terms).sum()/denom
            assert torch.isfinite(loss);loss.backward();value+=float(loss.detach())
            real+=sum(len(ids[i]) for i in part)
            padded+=len(part)*max(len(ids[i]) for i in part)
            slots+=sum(len(targets[i]) for i in part)
        if cache:
            t0=time.perf_counter();cache.finish();vjp_seconds+=time.perf_counter()-t0
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in ps)
        if step==0:
            np.save(out/(name+"_GRAD.npy"),torch.cat([p.grad.detach().reshape(-1) for p in ps]).numpy())
        torch.nn.utils.clip_grad_norm_(ps,5.,error_if_nonfinite=True)
        opt.step();times.append(time.perf_counter()-t);losses.append(value)
        print("STEP_CACHE_STEP",name,step+1,value,times[-1],flush=True)
    report={"step_decode_reuse":reuse,"derived_cache_bytes":cache_bytes,"decode_seconds":decode_seconds,"vjp_seconds":vjp_seconds,"microbatch":size,"length_bucketed":bucket,"steps":4,"prefixes_per_step":len(ids),
            "trainable_scalars":sum(p.numel() for p in ps),"fit_seconds":sum(times),"setup_seconds":setup,
            "step_seconds":times,"losses":losses,"native_maxabs":maxerr,"supervised_slots":slots,
            "real_prefix_tokens":real,"padded_prefix_tokens":padded,"padding_fraction":1-real/padded,
            "slots_per_second":slots/sum(times),"real_prefix_tokens_per_second":real/sum(times),
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (out/(name+".json")).write_text(json.dumps(report,indent=2))
    print("STEP_CACHE_ARM",name,json.dumps(report),flush=True)
