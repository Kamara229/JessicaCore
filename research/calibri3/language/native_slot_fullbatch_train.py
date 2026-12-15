"""Full-batch continuation with TRAIN-only physical candidate selection."""
import time,copy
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
    opt=torch.optim.AdamW(slot.parameters(),lr=.003,weight_decay=0.)
    def values(idx):
        z=base[idx]+slot(x[idx])
        target=y[idx,None];gold=z.gather(1,target)[:,0]
        rival=torch.maximum(z.scatter(1,target,-torch.inf).amax(-1),omax[idx])
        ce=torch.logaddexp(z.logsumexp(-1),lse[idx])-gold
        return ce,gold-rival
    def loss(idx):
        ce,margin=values(idx)
        goal=torch.where(protected[idx],3.,2.)
        return ((ce+.5*F.relu(goal-margin))*weight[idx]).sum()/weight[idx].sum()
    all_idx=torch.arange(len(y))
    @torch.no_grad()
    def measure():
        ce,margin=values(all_idx)
        return {name:{"n":int(m.sum()),"correct":int((margin[m]>0).sum()),"mean_ce":float(ce[m].mean()),
                      "min_margin":float(margin[m].min())} for name,m in (("REPLAY",protected),("TRAIN",~protected))}
    before=measure()
    assert before["REPLAY"]["correct"]==32 and before["TRAIN"]["correct"]==78,before
    # Exact feature collisions and nearest conflicting normalized feature pairs.
    with torch.no_grad():
        norm=F.layer_norm(x,(320,))
        sim=F.normalize(norm)@F.normalize(norm).T
        conflicts=y[:,None]!=y[None,:]
        nearest=sim.masked_fill(~conflicts,-1.).amax(1)
        collision={"cosine_ge_09999":int((nearest>=.9999).sum()),
                   "cosine_ge_0999":int((nearest>=.999).sum()),
                   "median_nearest_conflict":float(nearest.median())}
    best=copy.deepcopy(slot.state_dict());best_epoch=0
    key=lambda m:(m["TRAIN"]["correct"],-m["TRAIN"]["mean_ce"])
    best_key=key(before);history=[]
    for epoch in range(1600):
        # Full batch gives deterministic gradients, avoids replay-poor minibatches.
        opt.zero_grad(set_to_none=True);l=loss(all_idx);assert torch.isfinite(l)
        l.backward();torch.nn.utils.clip_grad_norm_(slot.parameters(),5.,error_if_nonfinite=True);opt.step()
        if epoch in (799,1199):
            opt.param_groups[0]["lr"]*=.3
        if (epoch+1)%50==0:
            fp32=copy.deepcopy(slot.state_dict())
            head.round_physical();m=measure()
            if m["REPLAY"]["correct"]==32 and m["REPLAY"]["min_margin"]>=2. and key(m)>best_key:
                best_key=key(m);best=copy.deepcopy(slot.state_dict());best_epoch=epoch+1
            slot.load_state_dict(fp32)
            history.append({"epoch":epoch+1,"physical_scores":m})
    slot.load_state_dict(best);head.round_physical();head.save(path)
    return {"before":before,"after":measure(),"epochs":1600,"steps":1600,"selected_epoch":best_epoch,
            "history":history,"feature_conflicts":collision,"seconds":time.perf_counter()-started,
            "trainable_scalars":sum(p.numel() for p in slot.parameters()),
            "full_vocab_partition":True,"frozen_primary":True}
