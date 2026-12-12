"""C3P3 centered causal query, frozen accepted primary pointer and heads."""
import copy,struct,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class Pointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q=nn.Linear(320,32,bias=False)
        self.k=nn.Linear(320,32,bias=False)
        self.gate=nn.Linear(320,1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias,-10.)
    def forward(self,x,ctx,pos,valid,n):
        a=(self.q(x)[:,None,:]*self.k(ctx)).sum(-1)/(32**.5)
        p=a.masked_fill(~valid,-torch.inf).softmax(-1)
        mass=x.new_zeros((len(x),n)).scatter_add(1,pos,p)
        return mass,self.gate(x).clamp(-20.,20.)

def fit_centered_pointer(warm,base,context,prefixes,samples,rows,hf,backend,parent,path):
    torch.manual_seed(20270212);torch.set_num_threads(2)
    start=time.perf_counter()
    v=53248
    active=sorted(set(warm.active)|{k for p in prefixes for k in p})
    ix={k:i for i,k in enumerate(active)}
    mask=torch.ones(v,dtype=torch.bool);mask[active]=False
    headix=[ix[k] for k in warm.active]
    n=len(prefixes);t=max(map(len,prefixes))
    ctx=torch.zeros(n,t,320);pos=torch.zeros(n,t,dtype=torch.long)
    valid=torch.zeros(n,t,dtype=torch.bool)
    for i,p in enumerate(prefixes):
        assert np.array_equal(context[i][-1],base[i][:320])
        ctx[i,:len(p)]=F.layer_norm(torch.from_numpy(context[i].copy()),(320,))
        pos[i,:len(p)]=torch.tensor([ix[k] for k in p]);valid[i,:len(p)]=True
    lookup={p:i for i,p in enumerate(prefixes)}
    kinds={}
    for row in rows:
        assert row["split"] in ("TRAIN","REPLAY")
        chat=hf.apply_chat_template([{"role":"user","content":row["q"]}],tokenize=False,add_generation_prompt=True)
        p=backend.encode(chat,add_special_tokens=False).ids
        g=backend.encode(chat+row["answer"],add_special_tokens=False).ids[len(p):]+[2]
        kind="REPLAY" if row["split"]=="REPLAY" else "AUG" if "-alt-" in row["id"] else "OLD"
        for j in range(len(g)):
            i=lookup[tuple(p+g[:j])]
            assert i not in kinds or kinds[i]==kind
            kinds[i]=kind
    raw=parent.read_bytes();stride=2*(2*32*320+320+1)
    assert raw[:8]==struct.pack("<4sI",b"C3P2",v) and len(raw)==8+2*stride
    models=[];reports=[]
    for s in (1,):
        selected=[(i,k) for i,slot,k,_ in samples if slot==s]
        ids=torch.tensor([i for i,k in selected])
        y=torch.tensor([ix[k] for i,k in selected])
        x=torch.from_numpy(np.asarray([base[i][320*s:320*(s+1)].copy() for i,k in selected]))
        bs=[];ls=[];ms=[]
        with torch.no_grad():
            for part in ids.split(32):
                z=torch.from_numpy(np.asarray([base[int(i)][640+s*v:640+(s+1)*v].copy() for i in part]))
                b=z[:,active].clone()
                offset=len(bs)*32
                b[:,headix]+=warm.heads[s](x[offset:offset+len(part)])
                other=z[:,mask];bs.append(b);ls.append(other.logsumexp(-1));ms.append(other.amax(-1))
        b=torch.cat(bs);z=torch.cat(ls);m=torch.cat(ms)
        logz=torch.logaddexp(b.logsumexp(-1),z)
        x=F.layer_norm(torch.from_numpy(np.asarray([base[i][:320].copy() for i,k in selected])),(320,))
        x=x-(ctx[ids]*valid[ids,:,None]).sum(1)/valid[ids].sum(1,keepdim=True)
        gold=b.gather(1,y[:,None])[:,0]
        margin=gold-torch.maximum(b.scatter(1,y[:,None],-torch.inf).amax(-1),m)
        aug=torch.tensor([kinds[i]=="AUG" for i,k in selected])
        replay=torch.tensor([kinds[i]=="REPLAY" for i,k in selected])
        protect=margin>0
        cover=torch.tensor([k>=17 and k in prefixes[i] for i,k in selected])
        weight=torch.where(replay,8.,torch.where(aug,1.,4.))
        model=Pointer()
        # Original secondary pointer selected epoch zero (near-zero gate).
        # Train from a new near-zero gate, preserving all mastered tokens.
        def values(j):
            mass,gate=model(x[j],ctx[ids[j]],pos[ids[j]],valid[ids[j]],len(active))
            pointer=logz[j,None]+gate+mass.clamp_min(1e-30).log()
            scores=torch.logaddexp(b[j],pointer.masked_fill(mass==0,-torch.inf))
            g=scores.gather(1,y[j,None])[:,0]
            mar=g-torch.maximum(scores.scatter(1,y[j,None],-torch.inf).amax(-1),m[j])
            ce=logz[j]+F.softplus(gate[:,0])-g
            return ce,mar,mass.gather(1,y[j,None])[:,0],gate[:,0]
        @torch.no_grad()
        def measure():
            vals=[values(j) for j in torch.arange(len(y)).split(64)]
            ce=torch.cat([a[0] for a in vals]);mar=torch.cat([a[1] for a in vals])
            return {"protected_lost":int((protect&(mar<=0)).sum()),"aug_correct":int((aug&(mar>0)).sum()),"aug_ce":float(ce[aug].mean()),"replay_min_margin":float(mar[replay].min())}
        # Near-zero gate is a valid serialized fallback. No heldout data enters selection.
        before=measure();best=copy.deepcopy(model.state_dict());best_epoch=0
        key=lambda a:(-a["protected_lost"],a["aug_correct"],-a["aug_ce"])
        best_key=key(before);history=[]
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.003)
        for epoch in range(160):
            for j in torch.randperm(len(y)).split(32):
                opt.zero_grad(set_to_none=True)
                ce,mar,mass,gate=values(j)
                need=cover[j]&(margin[j]<=0)
                # Learned pointer evidence, not hand-coded linguistic roles.
                aux=-.25*need.float()*mass.clamp_min(1e-9).log()
                gate_loss=.15*F.binary_cross_entropy_with_logits(gate,need.float(),reduction="none")
                barrier=.5*protect[j].float()*F.relu(torch.minimum(margin[j],torch.ones_like(mar))-mar)
                loss=((ce+aux+gate_loss+barrier)*weight[j]).sum()/weight[j].sum()
                assert torch.isfinite(loss);loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
            if epoch in (99,129):opt.param_groups[0]["lr"]*=.3
            if (epoch+1)%5==0:
                state=copy.deepcopy(model.state_dict())
                with torch.no_grad():
                    for p in model.parameters():p.copy_(p.half().float())
                a=measure();history.append({"epoch":epoch+1,**a})
                if a["protected_lost"]==0 and key(a)>best_key:
                    best=copy.deepcopy(model.state_dict());best_key=key(a);best_epoch=epoch+1
                model.load_state_dict(state)
        model.load_state_dict(best)
        with torch.no_grad():
            for p in model.parameters():p.copy_(p.half().float())
        models.append(model);reports.append({"slot":s,"before":before,"after":measure(),"selected_epoch":best_epoch,"history":history})
    with path.open("wb") as f:
        f.write(struct.pack("<4sI",b"C3P3",v))
        f.write(raw[8:8+stride])
        for model in models:
            for p in (model.q.weight,model.k.weight,model.gate.weight,model.gate.bias):
                f.write(p.detach().numpy().astype("<f2").tobytes())
    assert path.stat().st_size==8+4*(2*32*320+320+1)
    return {"slots":reports,"seconds":time.perf_counter()-start,"frozen_primary_pointer":True,"frozen_head":True,"frozen_core":True,"full_vocab_partition":True,"copy_bytes":path.stat().st_size}
