"""Matched L12 down-projection experiment: fixed assignments versus adaptive
assignments with identical continuous updates, TRAIN data and budget.
The late trace is exact for the six target matrices; the C3P4 pointer is not
differentiated in this first screening experiment. Native end-to-end evaluation
uses the entire C3P4 model, including the frozen pointer."""
import time,copy
import numpy as np
import torch
from torch.nn import functional as F
from .native_late_model import LateModel,WIDTH
from .native_full_ffn_model import ScaledMatrix
from .native_late_weights import records
from .native_late_train import parity
from .native_adaptive_codes import decode,reassign,export

def fit(plans,recipe,data,samples,warm,path,adaptive):
    torch.set_num_threads(2);torch.manual_seed(20270217)
    model=LateModel(plans,recipe,[],False)
    rec=records(model.raw)
    model.down=torch.nn.ModuleList([ScaledMatrix(model.raw,rec[i],True) for i in model.down_ids])
    for m in model.down:
        m.initial_codes=m.codes.clone()
    for p in warm.parameters():p.requires_grad_(False)
    for p in model.parameters():p.requires_grad_(False)
    params=[p for m in model.down for p in (m.centers,m.log_gain)]
    for p in params:p.requires_grad_(True)
    native_parity=parity(model,data,[0,len(data)//2,len(data)-1])
    traces=torch.from_numpy(np.array(data[:,-WIDTH:]))
    ids=torch.tensor([s[0] for s in samples]);slots=torch.tensor([s[1] for s in samples])
    y=torch.tensor([s[2] for s in samples]);weights=torch.tensor([s[3] for s in samples])
    def forward(j):
        h=model.hidden(traces[ids[j]],slots[j])
        z=model.base(h)
        a,b=[head(h) for head in warm.heads]
        d=torch.where(slots[j,None].bool(),b,a)
        z=z.index_add(1,warm.ids,d)
        gold=z.gather(1,y[j,None])[:,0]
        margin=gold-z.scatter(1,y[j,None],-torch.inf).amax(-1)
        return z.logsumexp(-1)-gold,margin
    @torch.no_grad()
    def measure():
        parts=[forward(j) for j in torch.arange(len(y)).split(64)]
        ce,margin=[torch.cat([p[k] for p in parts]) for k in (0,1)]
        return ce,margin
    ce,old_margin=measure()
    protected=(weights>=4)|(old_margin>0)
    # Keep actual old correct token margins up to two logits; imperfect
    # native retention is assessed separately after serialization.
    floor=torch.minimum(old_margin,torch.full_like(old_margin,2.))
    def summary(ce,margin):
        return {"weighted_ce":float((ce*weights).sum()/weights.sum()),
                "correct":int((margin>0).sum()),"protected_correct_lost":int(((old_margin>0)&(margin<=0)).sum()),
                "replay_correct":int(((weights>=4)&(margin>0)).sum())}
    before=summary(ce,old_margin);start=time.perf_counter()
    opt=torch.optim.AdamW(params,lr=0.0003,weight_decay=0.)
    rng=torch.Generator().manual_seed(20270218)
    updates=[0]*len(model.down);history=[]
    # Interleave protected and new data so every update has a replay signal.
    rp=torch.where(protected)[0];lp=torch.where(~protected)[0]
    assert len(rp)>0 and len(lp)>0
    def perm(pool,n):
        return torch.cat([pool[torch.randperm(len(pool),generator=rng)] for _ in range((n+len(pool)-1)//len(pool))])[:n]
    count=(max(len(rp),len(lp))+31)//32
    for epoch in range(2):
        a,b=perm(rp,32*count),perm(lp,32*count)
        for i in range(count):
            j=torch.cat((a[32*i:32*i+32],b[32*i:32*i+32]))
            opt.zero_grad(set_to_none=True)
            dense=[decode(m) for m in model.down]
            fns=[m.forward for m in model.down]
            for m,d in zip(model.down,dense):m.forward=lambda x,d=d:F.linear(x,d);d.retain_grad()
            try:
                ce,margin=forward(j)
                guard=ce[:32].mean()+F.relu(floor[j[:32]]-margin[:32]).mean()
                g=torch.autograd.grad(guard,dense,retain_graph=True) if adaptive else None
                penalty=F.relu(floor[j]-margin)*protected[j]
                loss=((ce+penalty)*weights[j]).sum()/weights[j].sum()
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
                opt.step()
                if adaptive:
                    for k,(m,d,r) in enumerate(zip(model.down,dense,g)):
                        assert d.grad is not None and torch.isfinite(d.grad).all() and torch.isfinite(r).all()
                        n,_,_=reassign(m,d.grad,r,min(32,max(0,m.codes.numel()//50-updates[k])))
                        updates[k]+=n
            finally:
                for m,fn in zip(model.down,fns):m.forward=fn
        ce,margin=measure();history.append({"epoch":epoch+1,**summary(ce,margin)})
        print("ADAPTIVE_CODES_EPOCH",adaptive,history[-1],updates,flush=True)
    physical=export(model.raw,model.down,model.down_ids,path,adaptive)
    ce,margin=measure()
    report={"adaptive":adaptive,"before":before,"after":summary(ce,margin),"history":history,
            "moves":updates,"physical":physical,"parity":native_parity,"seconds":time.perf_counter()-start,
            "train_prefixes":len(traces),"samples":len(samples),"continuous_updates":2*count,
            "pointer_gradient":False,"dense_master":False}
    return report
