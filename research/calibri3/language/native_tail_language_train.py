"""Matched L12-only vs L11-L12 language learning on cached full sequences.
All output IDs remain eligible; replay margin follows L7."""
import json,time
import numpy as np
import torch
from torch.nn import functional as F
from .native_tail_language_model import TailLanguageModel

def compare(model,states,refs,pick):
    errs=[]
    with torch.no_grad():
        for j in pick:
            x,z=model(*states[j]);r=refs[j]
            a=torch.from_numpy(r[:640].reshape(2,320));b=torch.from_numpy(r[640:].reshape(2,53248))
            e=[float((x-a).abs().max()),float((z-b).abs().max())]
            assert max(e)<.002 and torch.equal(z.argmax(-1),b.argmax(-1)),e
            errs.append(e)
    return np.max(errs,axis=0).tolist()

def fit(plans,recipe,states,refs,samples,active,out,joint):
    torch.manual_seed(20270208);torch.set_num_threads(2)
    name="joint" if joint else "L12_only"
    model=TailLanguageModel(plans,recipe,active,joint)
    probe=[0,31,64,len(states)-1];before=compare(model,states,refs,probe)
    lookup={}
    for i,s,k,w in samples:lookup.setdefault(i,[]).append((s,k,w))
    assert len(lookup)==len(states)
    core=[p for l in model.layers for p in l.parameters() if p.requires_grad]
    assert len(core)==(72 if joint else 36)
    heads=list(model.readout.heads.parameters())
    opt=torch.optim.AdamW([{"params":core,"lr":.0003},{"params":heads,"lr":.005}],weight_decay=0.)
    rng=torch.Generator().manual_seed(20270209)
    history=[];grads=[0.,0.];steps=0;start=time.perf_counter()
    for epoch in range(8):
        total=denom=0.
        for batch in torch.randperm(len(states),generator=rng).split(8):
            opt.zero_grad(set_to_none=True);losses=[];ws=[]
            for j in batch.tolist():
                z=model.language(*states[j])
                for s,k,w in lookup[j]:
                    v=z[s:s+1];y=torch.tensor([k])
                    ce=F.cross_entropy(v,y)
                    gold=v[0,k];rival=v.scatter(1,y[:,None],-torch.inf).amax()
                    losses.append((ce+.5*float(w>=4)*F.relu(2.+rival-gold))*w);ws.append(w)
            loss=torch.stack(losses).sum()/sum(ws);assert torch.isfinite(loss)
            loss.backward()
            for j,l in enumerate(model.layers):
                g=[p.grad for p in l.parameters() if p.requires_grad]
                if g:
                    assert all(v is not None and torch.isfinite(v).all() for v in g)
                    grads[j]=max(grads[j],max(float(v.abs().max()) for v in g))
            torch.nn.utils.clip_grad_norm_(core+heads,5.,error_if_nonfinite=True);opt.step()
            total+=float(loss.detach())*sum(ws);denom+=sum(ws);steps+=1
        history.append(total/denom)
        print("TAIL_LANGUAGE_EPOCH",name,epoch+1,history[-1],flush=True)
    assert grads[1]>0 and (grads[0]>0 if joint else grads[0]==0)
    bp=out/(name+"_BANK.c3pk");hp=out/(name+"_HEAD.bin")
    physical=model.save(bp);model.save_head(hp)
    return bp,hp,{"name":name,"epochs":8,"steps":steps,"weighted_objective":history,"fit_seconds":time.perf_counter()-start,"before_parity":before,"physical":physical,"grad_max":grads,"trainable_core_scalars":sum(p.numel() for p in core),"trainable_head_scalars":sum(p.numel() for p in heads),"supervised_positions":len(samples)}
