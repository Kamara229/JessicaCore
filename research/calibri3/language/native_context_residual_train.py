"""Train-only context attention residual after the frozen C3P2 mixture."""
import copy,struct,time
import numpy as np
import torch
from torch.nn import functional as F
from .native_pointer_retention_train import Pointer
from torch import nn

class Residual(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.q=nn.Linear(320,32,bias=False)
        self.k=nn.Linear(320,32,bias=False)
        self.v=nn.Linear(320,32,bias=False)
        self.up=nn.Linear(32,n)
        nn.init.zeros_(self.up.weight);nn.init.zeros_(self.up.bias)
    def forward(self,ctx,valid):
        n=valid.sum(1)
        mean=ctx.sum(1)/n[:,None]
        q=self.q(ctx[torch.arange(len(ctx)),n-1]-mean)
        a=(q[:,None,:]*self.k(ctx)).sum(-1)/(32**.5)
        a=a.masked_fill(~valid,-torch.inf).softmax(-1)
        pool=(a[:,:,None]*ctx).sum(1)-mean
        return self.up(torch.tanh(self.v(pool)+q))


def fit_context_residual(warm,base,context,prefixes,samples,rows,hf,backend,pointer_path,path):
    torch.set_num_threads(2);torch.manual_seed(20270213)
    start=time.perf_counter();v=53248
    raw=pointer_path.read_bytes()
    assert raw[:8]==struct.pack("<4sI",b"C3P2",v)
    assert len(raw)==8+4*(2*32*320+320+1)
    ptr=[]
    off=8
    for s in (0,1):
        model=Pointer()
        with torch.no_grad():
            for p in (model.q.weight,model.k.weight,model.gate.weight,model.gate.bias):
                a=np.frombuffer(raw,dtype="<f2",count=p.numel(),offset=off).astype(np.float32)
                off+=2*p.numel();p.copy_(torch.from_numpy(a).reshape_as(p))
        ptr.append(model)
    assert off==len(raw)
    active=sorted(set(warm.active)|{k for p in prefixes for k in p})
    ix={k:i for i,k in enumerate(active)}
    headix=torch.tensor([ix[k] for k in warm.active])
    mask=torch.ones(v,dtype=torch.bool);mask[active]=False
    t=max(map(len,prefixes));n=len(prefixes)
    ctx=torch.zeros(n,t,320);pos=torch.zeros(n,t,dtype=torch.long);valid=torch.zeros(n,t,dtype=torch.bool)
    for i,p in enumerate(prefixes):
        assert np.array_equal(context[i][-1],base[i][:320])
        ctx[i,:len(p)]=F.layer_norm(torch.from_numpy(context[i].copy()),(320,))
        pos[i,:len(p)]=torch.tensor([ix[k] for k in p]);valid[i,:len(p)]=True
    data=[];context_ids=[]
    slot=Residual(len(warm.active))
    for s in (0,1):
        selected=[(i,k) for i,slot,k,_ in samples if slot==s]
        ids=torch.tensor([i for i,k in selected])
        context_ids.append(ids)
        x=torch.from_numpy(np.asarray([base[i][320*s:320*(s+1)].copy() for i,k in selected]))
        bs=[];ls=[];ms=[];ps=[];gs=[]
        with torch.no_grad():
            for part in ids.split(32):
                z=torch.from_numpy(np.asarray([base[int(i)][640+s*v:640+(s+1)*v].copy() for i in part]))
                bs.append(z[:,active].contiguous());other=z[:,mask]
                ls.append(other.logsumexp(-1));ms.append(other.amax(-1))
            for j in torch.arange(len(ids)).split(32):
                mass,gate=ptr[s](F.layer_norm(x[j],(320,)),ctx[ids[j]],pos[ids[j]],valid[ids[j]],len(active))
                ps.append((gate+mass.clamp_min(1e-30).log()).masked_fill(mass==0,-torch.inf));gs.append(gate[:,0])
        data.append((x,torch.cat(bs),torch.cat(ls),torch.cat(ms),torch.tensor([ix[k] for i,k in selected]),torch.cat(ps),torch.cat(gs),{z:j for j,z in enumerate(selected)}))
    frozen=[]
    with torch.no_grad():
        for s in (0,1):
            x,b,lse,m,y,p,g,_=data[s]
            z=b.index_add(1,headix,warm.heads[s](x))
            logz=torch.logaddexp(z.logsumexp(-1),lse)
            frozen.append(torch.logaddexp(z,logz[:,None]+p))
    def values(s,j=None):
        x,b,lse,m,y,p,g,_=data[s]
        if j is None:j=torch.arange(len(y))
        scores=frozen[s][j]
        if s==1:
            ids=context_ids[s][j]
            scores=scores.index_add(1,headix,slot(ctx[ids],valid[ids]))
        y=y[j];gold=scores.gather(1,y[:,None])[:,0]
        rival=torch.maximum(scores.scatter(1,y[:,None],-torch.inf).amax(-1),m[j])
        return torch.logaddexp(scores.logsumexp(-1),lse[j])-gold,gold-rival
    with torch.no_grad():first=values(0)[1]>0;old_margin=values(1)[1].clone()
    index={p:i for i,p in enumerate(prefixes)};groups=[]
    weights=torch.ones(len(old_margin));replay=torch.zeros(len(old_margin),dtype=torch.bool)
    for row in rows:
        assert row["split"] in ("TRAIN","REPLAY")
        chat=hf.apply_chat_template([{"role":"user","content":row["q"]}],tokenize=False,add_generation_prompt=True)
        p=backend.encode(chat,add_special_tokens=False).ids
        g=backend.encode(chat+row["answer"],add_special_tokens=False).ids[len(p):]+[2]
        a=[data[0][7][index[tuple(p+g[:k])],g[k]] for k in range(0,len(g),2)]
        b=[data[1][7][index[tuple(p+g[:k-1])],g[k]] for k in range(1,len(g),2)]
        kind="REPLAY" if row["split"]=="REPLAY" else "AUG" if "-alt-" in row["id"] else "OLD"
        weights[b]=8. if kind=="REPLAY" else 4. if kind=="OLD" else 1.
        if kind=="REPLAY":replay[b]=True
        groups.append((kind,row["id"],bool(first[a].all()),b))
    @torch.no_grad()
    def measure():
        ce,margin=values(1);correct=margin>0
        got={k:set() for k in ("REPLAY","OLD","AUG")}
        for kind,rid,ok,b in groups:
            if ok and bool(correct[b].all()):got[kind].add(rid)
        return got,{"counts":{k:len(v) for k,v in got.items()},"correct":int(correct.sum()),"ce":float(ce.mean()),"replay_margin":float(margin[replay].min())}
    needed,before=measure()
    assert before["counts"]=={"REPLAY":32,"OLD":50,"AUG":5},before
    protect=torch.zeros(len(old_margin),dtype=torch.bool)
    for kind,rid,ok,b in groups:
        if rid in needed[kind]:protect[b]=True
    best=copy.deepcopy(slot.state_dict());best_step=0;history=[]
    key=lambda m:(m["counts"]["AUG"],m["counts"]["OLD"],m["correct"],-m["ce"])
    best_key=key(before)
    opt=torch.optim.AdamW(slot.parameters(),lr=.003,weight_decay=.001)
    for step in range(240):
        for j in torch.randperm(len(old_margin)).split(32):
            opt.zero_grad(set_to_none=True)
            ce,margin=values(1,j)
            goal=torch.where(protect[j],torch.minimum(old_margin[j],torch.full_like(margin,3.)),torch.ones_like(margin))
            loss=((ce+1.0*F.relu(goal-margin))*weights[j]).sum()/weights[j].sum()
            assert torch.isfinite(loss);loss.backward()
            torch.nn.utils.clip_grad_norm_(slot.parameters(),5.,error_if_nonfinite=True);opt.step()
        if step in (149,199):opt.param_groups[0]["lr"]*=.3
        if (step+1)%5==0:
            state=copy.deepcopy(slot.state_dict())
            with torch.no_grad():
                for p in slot.parameters():p.copy_(p.half().float())
            got,m=measure()
            if all(needed[k]<=got[k] for k in needed) and m["replay_margin"]>=2 and key(m)>best_key:
                best=copy.deepcopy(slot.state_dict());best_step=step+1;best_key=key(m)
            slot.load_state_dict(state);history.append({"epoch":step+1,**m})
    slot.load_state_dict(best)
    with torch.no_grad():
        for p in slot.parameters():p.copy_(p.half().float())
    with path.open("wb") as f:
        f.write(b"C3P4"+raw[4:])
        f.write(struct.pack("<I",len(warm.active)))
        for p in (slot.q.weight,slot.k.weight,slot.v.weight):f.write(p.detach().numpy().astype("<f2").tobytes())
        for k,a,b in zip(warm.active,slot.up.weight,slot.up.bias):
            f.write(struct.pack("<H",k));f.write(a.detach().numpy().astype("<f2").tobytes());f.write(b.detach().numpy().astype("<f2").tobytes())
    assert path.stat().st_size==len(raw)+4+2*(96*320+34*len(warm.active))
    return {"before":before,"after":measure()[1],"epochs":240,"selected_epoch":best_step,"history":history,"seconds":time.perf_counter()-start,"frozen_pointer":True,"frozen_heads":True,"full_vocab_partition":True}
