"""Frozen-core full-batch continuation; old TRAIN and REPLAY are hard selection gates."""
import copy,time
import numpy as np
import torch
from torch.nn import functional as F

def fit_augmented(head,features,samples,rows,prefixes,hf,backend,path):
    start=time.perf_counter()
    ids={k:i for i,k in enumerate(head.active)}
    active=torch.tensor(head.active);mask=torch.ones(53248,dtype=torch.bool);mask[active]=False
    data=[];index={p:i for i,p in enumerate(prefixes)}
    kinds={}
    groups=[]
    for r in rows:
        chat=hf.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
        p=backend.encode(chat,add_special_tokens=False).ids
        g=backend.encode(chat+r["answer"],add_special_tokens=False).ids[len(p):]+[2]
        kind="REPLAY" if r["split"]=="REPLAY" else "AUG" if "-alt-" in r["id"] else "OLD"
        for k in range(len(g)):
            idx=index[tuple(p+g[:k])]
            assert idx not in kinds or kinds[idx]==kind
            kinds[idx]=kind
        groups.append((kind,[(index[tuple(p+g[:k])],y) for k,y in enumerate(g)],
                       [(index[tuple(p+g[:k-1])],g[k]) for k in range(1,len(g),2)]))
    for s in (0,1):
        selected=[(i,k) for i,t,k,w in samples if t==s]
        ix=np.array([i for i,k in selected])
        x=torch.from_numpy(np.array(features[ix,s*320:(s+1)*320],copy=True))
        # Compact exact partition in chunks rather than duplicating all dense vocabulary rows.
        bases=[];lses=[];maxes=[]
        for part in np.array_split(ix,max(1,(len(ix)+31)//32)):
            z=torch.from_numpy(np.array(features[part,640+s*53248:640+(s+1)*53248],copy=True))
            bases.append(z[:,active].contiguous());other=z[:,mask]
            lses.append(other.logsumexp(-1));maxes.append(other.amax(-1))
        y=torch.tensor([ids[k] for _,k in selected])
        protected=torch.tensor([kinds[i]=="REPLAY" for i,_ in selected])
        weight=torch.tensor([8. if kinds[i]=="REPLAY" else 4. if kinds[i]=="OLD" else 1. for i,_ in selected])
        data.append((x,torch.cat(bases),torch.cat(lses),torch.cat(maxes),y,protected,weight,{v:j for j,v in enumerate(selected)}))
    def values(s):
        x,b,lse,omax,y,_,_,_=data[s]
        z=b+head.heads[s](x);gold=z.gather(1,y[:,None])[:,0]
        rival=torch.maximum(z.scatter(1,y[:,None],-torch.inf).amax(-1),omax)
        return torch.logaddexp(z.logsumexp(-1),lse)-gold,gold-rival
    grouped=[(kind,[data[0][7][x] for x in seq],[data[1][7][x] for x in par]) for kind,seq,par in groups]
    @torch.no_grad()
    def measure():
        vm=[values(s) for s in (0,1)]
        ok=[m>0 for _,m in vm]
        counts={k:{"sequential":0,"parallel":0} for k in ("REPLAY","OLD","AUG")}
        for kind,seq,par in grouped:
            counts[kind]["sequential"]+=int(ok[0][seq].all())
            counts[kind]["parallel"]+=int(ok[0][seq[::2]].all() and ok[1][par].all())
        return {"counts":counts,"replay_min_margin":min(float(vm[s][1][data[s][5]].min()) for s in (0,1)),
                "mean_ce":sum(float(x[0].mean()) for x in vm)}
    before=measure();assert before["counts"]["REPLAY"]=={"sequential":32,"parallel":32}
    assert before["counts"]["OLD"]=={"sequential":52,"parallel":50},before
    key=lambda m:(sum(m["counts"]["AUG"].values()),m["counts"]["AUG"]["parallel"],sum(m["counts"]["OLD"].values()),-m["mean_ce"])
    best=copy.deepcopy(head.state_dict());best_key=key(before);best_step=0;history=[]
    opt=torch.optim.AdamW(head.parameters(),lr=.0015,weight_decay=0.)
    for step in range(3200):
        opt.zero_grad(set_to_none=True)
        terms=[]
        for s in (0,1):
            ce,margin=values(s);protected,weight=data[s][5:7]
            goal=torch.where(protected,3.,2.)
            terms.append(((ce+.5*F.relu(goal-margin))*weight).sum()/weight.sum())
        loss=sum(terms);assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True);opt.step()
        if step in (1599,2399):opt.param_groups[0]["lr"]*=.3
        if (step+1)%50==0:
            fp32=copy.deepcopy(head.state_dict());head.round_physical();m=measure()
            if m["counts"]["REPLAY"]==before["counts"]["REPLAY"] and m["replay_min_margin"]>=2 and m["counts"]["OLD"]["sequential"]==52 and m["counts"]["OLD"]["parallel"]>=50 and key(m)>best_key:
                best_key=key(m);best=copy.deepcopy(head.state_dict());best_step=step+1
            head.load_state_dict(fp32);history.append({"step":step+1,"physical":m})
    head.load_state_dict(best);head.round_physical();head.save(path)
    return {"before":before,"after":measure(),"steps":3200,"selected_step":best_step,"history":history,"seconds":time.perf_counter()-start,"full_vocab_partition":True,"trainable_scalars":sum(p.numel() for p in head.parameters())}
