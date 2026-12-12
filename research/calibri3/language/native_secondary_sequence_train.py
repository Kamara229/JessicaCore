"""Full-batch secondary training with gold-prefix sequence selection and immutable primary head."""
import copy,time
import numpy as np
import torch
from torch.nn import functional as F

def fit_secondary(head,features,samples,rows,prefixes,hf,backend,path):
    start=time.perf_counter()
    ids={k:i for i,k in enumerate(head.active)}
    active=torch.tensor(head.active)
    mask=torch.ones(53248,dtype=torch.bool);mask[active]=False
    data=[]
    for s in (0,1):
        selected=[(i,k,w) for i,t,k,w in samples if t==s]
        ix=np.array([i for i,_,_ in selected])
        x=torch.from_numpy(np.array(features[ix,s*320:(s+1)*320],copy=True))
        z=torch.from_numpy(np.array(features[ix,640+s*53248:640+(s+1)*53248],copy=True))
        base=z[:,active].contiguous();other=z[:,mask]
        y=torch.tensor([ids[k] for _,k,_ in selected])
        protected=torch.tensor([w>=4 for _,_,w in selected])
        data.append((x,base,other.logsumexp(-1),other.amax(-1),y,protected,{(i,k):j for j,(i,k,_) in enumerate(selected)}))
        del z,other
    assert len(data[0][4])==378 and len(data[1][4])==176
    def values(s):
        x,b,lse,omax,y,_,_=data[s]
        z=b+head.heads[s](x);gold=z.gather(1,y[:,None])[:,0]
        rival=torch.maximum(z.scatter(1,y[:,None],-torch.inf).amax(-1),omax)
        return torch.logaddexp(z.logsumexp(-1),lse)-gold,gold-rival
    with torch.no_grad():first=values(0)[1]>0
    index={p:i for i,p in enumerate(prefixes)}
    groups=[]
    for r in rows:
        chat=hf.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
        p=backend.encode(chat,add_special_tokens=False).ids
        g=backend.encode(chat+r["answer"],add_special_tokens=False).ids[len(p):]+[2]
        seq=[data[0][6][index[tuple(p+g[:k])],y] for k,y in enumerate(g)]
        par=[data[1][6][index[tuple(p+g[:k-1])],g[k]] for k in range(1,len(g),2)]
        groups.append((r["split"],seq,seq[::2],par))
    protected=data[1][5];weight=torch.where(protected,4.,1.)
    slot=head.heads[1]
    for p in head.heads[0].parameters():p.requires_grad_(False)
    @torch.no_grad()
    def measure():
        ce,margin=values(1);correct=margin>0
        counts={k:{"sequential":0,"parallel":0} for k in ("TRAIN","REPLAY")}
        for split,seq,par0,par1 in groups:
            counts[split]["sequential"]+=int(first[seq].all())
            counts[split]["parallel"]+=int(first[par0].all() and correct[par1].all())
        return {name:{"n":int(m.sum()),"correct":int(correct[m].sum()),"mean_ce":float(ce[m].mean()),"min_margin":float(margin[m].min()),**counts[name]} for name,m in (("REPLAY",protected),("TRAIN",~protected))}
    before=measure()
    assert before["TRAIN"]["correct"]==126 and before["TRAIN"]["sequential"]==52 and before["TRAIN"]["parallel"]==34,before
    assert before["REPLAY"]["sequential"]==before["REPLAY"]["parallel"]==32
    best=copy.deepcopy(slot.state_dict());best_epoch=0;history=[]
    key=lambda m:(m["TRAIN"]["parallel"],m["TRAIN"]["correct"],-m["TRAIN"]["mean_ce"])
    best_key=key(before)
    opt=torch.optim.AdamW(slot.parameters(),lr=.003,weight_decay=0.)
    for step in range(6400):
        opt.zero_grad(set_to_none=True)
        ce,margin=values(1)
        goal=torch.where(protected,3.,2.)
        loss=((ce+.5*F.relu(goal-margin))*weight).sum()/weight.sum()
        assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(slot.parameters(),5.,error_if_nonfinite=True);opt.step()
        if step in (3199,4799):opt.param_groups[0]["lr"]*=.3
        if (step+1)%50==0:
            fp32=copy.deepcopy(slot.state_dict());head.round_physical();m=measure()
            if m["REPLAY"]["correct"]==32 and m["REPLAY"]["min_margin"]>=2 and m["TRAIN"]["parallel"]>=34 and m["TRAIN"]["correct"]>=126 and key(m)>best_key:
                best_key=key(m);best=copy.deepcopy(slot.state_dict());best_epoch=step+1
            slot.load_state_dict(fp32);history.append({"step":step+1,"physical":m})
    slot.load_state_dict(best);head.round_physical();head.save(path)
    return {"before":before,"after":measure(),"steps":6400,"selected_step":best_epoch,"history":history,"seconds":time.perf_counter()-start,"frozen_primary":True,"full_vocab_partition":True,"trainable_scalars":sum(p.numel() for p in slot.parameters())}
