"""Optimize only the second generative slot with the accepted pointer frozen."""
import copy,struct,time
import numpy as np
import torch
from torch.nn import functional as F
from .native_pointer_retention_train import Pointer

def fit_secondary_pointer(warm,base,context,prefixes,samples,rows,hf,backend,pointer_path,path):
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
    data=[]
    for s in (0,1):
        selected=[(i,k) for i,slot,k,_ in samples if slot==s]
        ids=torch.tensor([i for i,k in selected])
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
    def values(s):
        x,b,lse,m,y,p,g,_=data[s]
        z=b.index_add(1,headix,warm.heads[s](x))
        logz=torch.logaddexp(z.logsumexp(-1),lse)
        scores=torch.logaddexp(z,logz[:,None]+p)
        gold=scores.gather(1,y[:,None])[:,0]
        rival=torch.maximum(scores.scatter(1,y[:,None],-torch.inf).amax(-1),m)
        return logz+F.softplus(g)-gold,gold-rival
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
    slot=warm.heads[1]
    best=copy.deepcopy(slot.state_dict());best_step=0;history=[]
    key=lambda m:(m["counts"]["AUG"],m["counts"]["OLD"],m["correct"],-m["ce"])
    best_key=key(before)
    opt=torch.optim.AdamW(slot.parameters(),lr=.0015,weight_decay=0.)
    for step in range(4800):
        opt.zero_grad(set_to_none=True)
        ce,margin=values(1)
        goal=torch.where(replay,3.,1.)
        loss=((ce+.5*F.relu(goal-margin))*weights).sum()/weights.sum()
        assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(slot.parameters(),5.,error_if_nonfinite=True);opt.step()
        if step in (2399,3599):opt.param_groups[0]["lr"]*=.3
        if (step+1)%50==0:
            state=copy.deepcopy(slot.state_dict());warm.round_physical();got,m=measure()
            if all(needed[k]<=got[k] for k in needed) and m["replay_margin"]>=2 and key(m)>best_key:
                best=copy.deepcopy(slot.state_dict());best_step=step+1;best_key=key(m)
            slot.load_state_dict(state);history.append({"step":step+1,**m})
    slot.load_state_dict(best);warm.round_physical();warm.save(path)
    return {"before":before,"after":measure()[1],"steps":4800,"selected_step":best_step,"history":history,"seconds":time.perf_counter()-start,"frozen_pointer":True,"frozen_primary":True,"full_vocab_partition":True}
