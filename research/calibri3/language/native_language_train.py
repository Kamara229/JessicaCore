"""Learn an additive compact rank32 head using physical native frozen-core features.
The inactive vocabulary stays in the CE denominator exactly, not a masked classifier.
No DEV feature or target is used for fitting or choosing correction rows."""
import struct,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def curriculum(hf,backend,rows):
    prefixes=[];lookup={};samples=[]
    for r in rows:
        assert r["split"] in ("TRAIN","REPLAY")
        chat=hf.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
        p=backend.encode(chat,add_special_tokens=False).ids
        full=backend.encode(chat+r["answer"],add_special_tokens=False).ids
        assert full[:len(p)]==p and len(full)>len(p)
        g=full[len(p):]+[2]
        assert 2 not in g[:-1] and backend.decode(g,skip_special_tokens=True).strip()==r["answer"]
        assert len(p)+len(g)<=256
        w=8. if r["split"]=="REPLAY" else 1.
        for i,y in enumerate(g):
            prefix=tuple(p+g[:i])
            if prefix not in lookup:lookup[prefix]=len(prefixes);prefixes.append(prefix)
            idx=lookup[prefix]
            samples.append((idx,0,y,w))
            if i+1<len(g):samples.append((idx,1,g[i+1],w*.5))
    return prefixes,samples

class LanguageHead(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.down=nn.Linear(320,32,bias=False)
        self.up=nn.Linear(32,n)
        nn.init.zeros_(self.up.weight);nn.init.zeros_(self.up.bias)
    def forward(self,h):
        return self.up(F.gelu(self.down(F.layer_norm(h,(320,)))))

def fit(data,samples,vocab,path,seed=20270208):
    torch.set_num_threads(2);torch.manual_seed(seed)
    start=time.perf_counter()
    # Choose rows only from actual TRAIN targets and interfering native TRAIN logits.
    active={s[2] for s in samples}
    for i,slot,y,w in samples:
        v=data[i,640+slot*vocab:640+(slot+1)*vocab]
        assert np.isfinite(v).all()
        active.update(map(int,np.argpartition(v,-8)[-8:]))
    active=sorted(active);assert 1<=len(active)<=4096
    ix={k:i for i,k in enumerate(active)}
    inactive=np.ones(vocab,dtype=bool);inactive[active]=False
    h=[];base=[];other=[];target=[];weights=[]
    for i,slot,y,w in samples:
        h.append(data[i,320*slot:320*(slot+1)].copy())
        v=data[i,640+slot*vocab:640+(slot+1)*vocab]
        base.append(v[active].copy())
        other.append(float(torch.from_numpy(v[inactive].copy()).logsumexp(0)))
        target.append(ix[y]);weights.append(w)
    x=torch.tensor(np.asarray(h));b=torch.tensor(np.asarray(base));z=torch.tensor(other)
    y=torch.tensor(target);w=torch.tensor(weights)
    assert torch.isfinite(x).all() and torch.isfinite(b).all() and torch.isfinite(z).all()
    head=LanguageHead(len(active));opt=torch.optim.AdamW(head.parameters(),lr=.005,weight_decay=.001)
    def loss(ids):
        scores=b[ids]+head(x[ids])
        # Exact full vocabulary partition, with unchanged rows aggregated as one logsumexp.
        l=torch.logaddexp(scores.logsumexp(-1),z[ids])-scores.gather(1,y[ids,None])[:,0]
        return (l*w[ids]).sum()/w[ids].sum()
    all_ids=torch.arange(len(y))
    before=float(loss(all_ids).detach());steps=0;history=[]
    for epoch in range(100):
        for ids in torch.randperm(len(y)).split(64):
            opt.zero_grad(set_to_none=True);l=loss(ids)
            assert torch.isfinite(l);l.backward()
            nn.utils.clip_grad_norm_(head.parameters(),5.)
            opt.step();steps+=1
        if epoch%10==9:
            value=float(loss(all_ids).detach());history.append(value)
            print("LANGUAGE_TRAIN",json.dumps({"epoch":epoch+1,"steps":steps,"weighted_full_ce":value}),flush=True)
    # Round to physical half fields and evaluate actual serialized parameter values.
    with torch.no_grad():
        for p in head.parameters():p.copy_(p.half().float())
        after=float(loss(all_ids));scores=b+head(x)
        correct=(scores.argmax(-1)==y)&(scores.gather(1,y[:,None])[:,0]>z)
    with path.open("wb") as f:
        f.write(struct.pack("<4sII",b"C3L1",vocab,len(active)))
        f.write(head.down.weight.detach().numpy().astype("<f2").tobytes())
        for i,k in enumerate(active):
            f.write(struct.pack("<H",k))
            f.write(head.up.weight[i].detach().numpy().astype("<f2").tobytes())
            f.write(head.up.bias[i:i+1].detach().numpy().astype("<f2").tobytes())
    assert path.stat().st_size==12+2*(320*32+34*len(active))
    report={"active_rows":len(active),"supervised_slots":len(samples),"epochs":100,"steps":steps,
      "weighted_full_ce_before":before,"weighted_full_ce_after_fp16":after,"conservative_teacher_forced_correct":int(correct.sum()),
      "bytes":path.stat().st_size,"seconds":time.perf_counter()-start,"history":history,
      "inactive_vocabulary_unmasked":True,"frozen_core":True}
    print("LANGUAGE_FIT",json.dumps(report),flush=True)
    return report
