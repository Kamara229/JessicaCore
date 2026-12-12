"""Align secondary slot with the frozen primary model after the first token.
Training only: teacher distributions on actual gold causal continuations.
Full vocabulary KL, including inactive rows, and identical supervised margin
objective in control and distillation arms. No changes to inference."""
import copy,time
import numpy as np
import torch
from torch.nn import functional as F

def pairs(prefixes,samples):
    ix={tuple(p):i for i,p in enumerate(prefixes)}
    first={}
    for i,s,k,w in samples:
        if s==0:
            assert i not in first or first[i]==k
            first[i]=k
    result=[]
    for i,s,k,w in samples:
        if s!=1:continue
        assert first[i]!=2
        j=ix[tuple(prefixes[i])+(first[i],)]
        assert first[j]==k
        result.append((i,j,k,w))
    assert result
    return result

def prepare_pairs(data,prefixes,samples,warm):
    ps=pairs(prefixes,samples)
    h=torch.from_numpy(np.array(data[[i for i,j,k,w in ps],320:640]))
    z=torch.from_numpy(np.array(data[[i for i,j,k,w in ps],640+53248:]))
    th=torch.from_numpy(np.array(data[[j for i,j,k,w in ps],:320]))
    tz=torch.from_numpy(np.array(data[[j for i,j,k,w in ps],640:640+53248]))
    y=torch.tensor([k for i,j,k,w in ps]);w=torch.tensor([w for i,j,k,w in ps])
    with torch.no_grad():
        tz=tz.index_add(1,warm.ids,warm.heads[0](th))
    return h,z,tz,y,w

def fit(warm,data,out,distill):
    h,z,tz,y,w=data
    head=copy.deepcopy(warm)
    for p in head.heads[0].parameters():p.requires_grad_(False)
    name="distilled" if distill else "hard_target"
    rp=torch.where(w>=4)[0];lang=torch.where(w<4)[0]
    assert len(rp)>0 and len(lang)>0
    opt=torch.optim.AdamW(head.heads[1].parameters(),lr=.002,weight_decay=0.)
    rng=torch.Generator().manual_seed(20270212)
    temperature=2.
    # Teacher is fixed; preserve all 53248 probabilities, no top-k mask.
    teacher=(tz/temperature).softmax(-1)
    def logits(ix):
        return z[ix].index_add(1,head.ids,head.heads[1](h[ix]))
    def loss(ix):
        q=logits(ix);gold=q.gather(1,y[ix,None])[:,0]
        rival=q.scatter(1,y[ix,None],-torch.inf).amax(-1)
        hard=(F.cross_entropy(q,y[ix],reduction="none")+F.relu(3.+rival-gold)).mean()
        if not distill:return hard
        soft=F.kl_div((q/temperature).log_softmax(-1),teacher[ix],reduction="batchmean")*temperature**2
        return hard+.5*soft
    def audit():
        with torch.no_grad():
            q=logits(torch.arange(len(y)))
            out={}
            for k,ix in (("REPLAY",rp),("TRAIN",lang)):
                p=q[ix].argmax(-1);t=tz[ix].argmax(-1)
                out[k]={"n":len(ix),"teacher_correct":int((t==y[ix]).sum()),"second_correct":int((p==y[ix]).sum()),"teacher_agreement":int((p==t).sum()),"KL_T2":float(F.kl_div((q[ix]/temperature).log_softmax(-1),teacher[ix],reduction="batchmean"))}
            return out
    before=audit();hist=[];steps=0;start=time.perf_counter()
    for epoch in range(80):
        a=rp[torch.randperm(len(rp),generator=rng)];b=lang[torch.randperm(len(lang),generator=rng)]
        n=max((len(a)+31)//32,(len(b)+31)//32)
        for j in range(n):
            ia=a[(torch.arange(32)+32*j)%len(a)]
            ib=b[(torch.arange(32)+32*j)%len(b)]
            opt.zero_grad(set_to_none=True);l=.5*(loss(ia)+loss(ib))
            assert torch.isfinite(l);l.backward()
            torch.nn.utils.clip_grad_norm_(head.heads[1].parameters(),5.,error_if_nonfinite=True)
            opt.step();steps+=1
        if (epoch+1)%20==0:
            with torch.no_grad():hist.append(float(.5*(loss(rp)+loss(lang))))
            print("SLOT_DISTILL_EPOCH",name,epoch+1,hist[-1],flush=True)
    elapsed=time.perf_counter()-start;head.round_physical()
    assert all(torch.equal(a,b) for a,b in zip(head.heads[0].parameters(),warm.heads[0].parameters()))
    path=out/(name+"_HEAD.bin");head.save(path)
    return path,{"distill":distill,"temperature":temperature,"KL_weight":.5 if distill else 0.,"epochs":80,"steps":steps,"seconds":elapsed,"history":hist,"before":before,"after":audit(),"primary_unchanged":True}
