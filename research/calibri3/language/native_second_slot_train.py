"""Isolate second-slot calibration without changing the primary head or core.

Use actual even block starts; full-vocabulary CE and margin against all
competitors. Balanced replay/language means each receives equal aggregate
weight. All tuning and diagnostic targets come from TRAIN/replay only.
"""
import copy,time
import torch
from torch.nn import functional as F

def diagnostics(head,cache,samples):
    report={}
    with torch.no_grad():
        for slot in (0,1):
            for kind in ("REPLAY","TRAIN"):
                ix=torch.tensor([i for i,(_,s,k,w) in enumerate(samples) if s==slot and (w>=4)==(kind=="REPLAY")],dtype=torch.long)
                if not len(ix):continue
                z=cache.base[ix]+head.heads[slot](cache.hidden[ix])
                y=cache.y[ix,None];gold=z.gather(1,y)[:,0]
                rival=torch.maximum(z.scatter(1,y,-torch.inf).amax(-1),cache.other_max[ix])
                key=f"{kind}/slot{slot}"
                report[key]={"n":len(ix),"correct":int((gold>rival).sum()),"margin_mean":float((gold-rival).mean()),"margin_positive2":int((gold-rival>=2).sum())}
    return report

def fit_second(warm,cache,samples,out):
    head=copy.deepcopy(warm)
    for p in head.heads[0].parameters():p.requires_grad_(False)
    rp=torch.tensor([i for i,(_,s,k,w) in enumerate(samples) if s==1 and w>=4],dtype=torch.long)
    lang=torch.tensor([i for i,(_,s,k,w) in enumerate(samples) if s==1 and w<4],dtype=torch.long)
    assert len(rp)>0 and len(lang)>0
    frozen=[p.detach().clone() for p in head.heads[0].parameters()]
    opt=torch.optim.AdamW(head.heads[1].parameters(),lr=.002,weight_decay=0.)
    rng=torch.Generator().manual_seed(20270212)
    def loss(ix):
        z=cache.base[ix]+head.heads[1](cache.hidden[ix])
        y=cache.y[ix,None];gold=z.gather(1,y)[:,0]
        rival=torch.maximum(z.scatter(1,y,-torch.inf).amax(-1),cache.other_max[ix])
        ce=torch.logaddexp(z.logsumexp(-1),cache.other_lse[ix])-gold
        return (ce+F.relu(3.+rival-gold)).mean()
    initial=diagnostics(head,cache,samples)
    steps=0;history=[];start=time.perf_counter()
    # Compare a fixed 160-epoch continuation against the warm head, with
    # independent second-slot optimizer and no primary interference.
    for epoch in range(160):
        a=rp[torch.randperm(len(rp),generator=rng)]
        b=lang[torch.randperm(len(lang),generator=rng)]
        n=max((len(a)+31)//32,(len(b)+31)//32)
        for j in range(n):
            ia=a[(torch.arange(32)+32*j)%len(a)]
            ib=b[(torch.arange(32)+32*j)%len(b)]
            opt.zero_grad(set_to_none=True)
            l=.5*(loss(ia)+loss(ib))
            assert torch.isfinite(l);l.backward()
            torch.nn.utils.clip_grad_norm_(head.heads[1].parameters(),5.,error_if_nonfinite=True)
            opt.step();steps+=1
        if (epoch+1)%20==0:
            with torch.no_grad():history.append(float(.5*(loss(rp)+loss(lang))))
            print("SECOND_SLOT_EPOCH",epoch+1,history[-1],flush=True)
    head.round_physical()
    assert all(torch.equal(a,b) for a,b in zip(head.heads[0].parameters(),frozen))
    path=out/"SECOND_SLOT_HEAD.bin";head.save(path)
    return head,path,{"epochs":160,"steps":steps,"fit_seconds":time.perf_counter()-start,"history":history,"before":initial,"after":diagnostics(head,cache,samples),"primary_head_unchanged":True,"secondary_replay_samples":len(rp),"secondary_language_samples":len(lang)}
