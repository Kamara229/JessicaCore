"""Fit only the existing secondary head against native frozen features."""
import time
import numpy as np
import torch
from torch.nn import functional as F

def fit_secondary(head,features,samples,path):
    started=time.perf_counter()
    selected=[(i,k,w) for i,s,k,w in samples if s==1]
    assert len(selected)==176 and sum(w>=4 for _,_,w in selected)==32
    rows=np.array([i for i,_,_ in selected])
    active=torch.tensor(head.active,dtype=torch.long)
    x=torch.from_numpy(np.array(features[rows,320:640],copy=True))
    logits=torch.from_numpy(np.array(features[rows,640+53248:640+2*53248],copy=True))
    base=logits[:,active].contiguous()
    mask=torch.ones(53248,dtype=torch.bool);mask[active]=False
    other=logits[:,mask]
    lse=other.logsumexp(-1);omax=other.amax(-1)
    del other,logits
    ids={k:i for i,k in enumerate(head.active)}
    y=torch.tensor([ids[k] for _,k,_ in selected])
    protected=torch.tensor([w>=4 for _,_,w in selected])
    weight=torch.where(protected,4.,1.)
    slot=head.heads[1]
    for p in head.heads[0].parameters():p.requires_grad_(False)
    opt=torch.optim.AdamW(slot.parameters(),lr=.001,weight_decay=0.)
    def values(idx):
        z=base[idx]+slot(x[idx])
        target=y[idx,None];gold=z.gather(1,target)[:,0]
        rival=torch.maximum(z.scatter(1,target,-torch.inf).amax(-1),omax[idx])
        ce=torch.logaddexp(z.logsumexp(-1),lse[idx])-gold
        return ce,gold-rival
    def loss(idx):
        ce,margin=values(idx)
        goal=torch.where(protected[idx],3.,1.)
        return ((ce+F.relu(goal-margin))*weight[idx]).sum()/weight[idx].sum()
    all_idx=torch.arange(len(y))
    @torch.no_grad()
    def measure():
        ce,margin=values(all_idx)
        return {name:{"n":int(m.sum()),"correct":int((margin[m]>0).sum()),"mean_ce":float(ce[m].mean()),
                      "min_margin":float(margin[m].min())} for name,m in (("REPLAY",protected),("TRAIN",~protected))}
    before=measure()
    assert before["REPLAY"]["correct"]==32 and before["TRAIN"]["correct"]==72,before
    rng=torch.Generator().manual_seed(20270212)
    history=[]
    for epoch in range(120):
        for idx in torch.randperm(len(y),generator=rng).split(44):
            opt.zero_grad(set_to_none=True);l=loss(idx);assert torch.isfinite(l)
            l.backward();torch.nn.utils.clip_grad_norm_(slot.parameters(),5.,error_if_nonfinite=True);opt.step()
        if (epoch+1)%20==0:
            history.append({"epoch":epoch+1,"scores":measure()})
            print("SECONDARY_EPOCH",history[-1],flush=True)
    head.round_physical();head.save(path)
    return {"before":before,"after":measure(),"epochs":120,"steps":480,"history":history,
            "seconds":time.perf_counter()-started,"trainable_scalars":sum(p.numel() for p in slot.parameters()),
            "full_vocab_partition":True,"frozen_primary":True}
