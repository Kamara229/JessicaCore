"""T4096 L2: two independent compact heads, same immutable base, no L1 reuse.
Train second slot on actual block-start parity, retain primary at every position.
Measure interference directly from TRAIN feature pairs, never use DEV labels."""
import struct,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .native_language_train import curriculum

class SlotHead(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.down=nn.Linear(320,64,bias=False)
        self.up=nn.Linear(64,n)
        nn.init.zeros_(self.up.weight);nn.init.zeros_(self.up.bias)
    def forward(self,h):
        return self.up(F.gelu(self.down(F.layer_norm(h,(320,)))))

def fit_split(hf,backend,rows,data,prefixes,samples,vocab,path):
    torch.set_num_threads(2);torch.manual_seed(20270208)
    start=time.perf_counter()
    # Audit original curriculum and identify actual parallel block starts.
    expected,orig=curriculum(hf,backend,rows)
    assert expected==prefixes and orig==samples
    lookup={tuple(p):i for i,p in enumerate(prefixes)}
    secondary=set()
    for r in rows:
        assert r["split"] in ("TRAIN","REPLAY")
        chat=hf.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
        p=backend.encode(chat,add_special_tokens=False).ids
        g=backend.encode(chat+r["answer"],add_special_tokens=False).ids[len(p):]+[2]
        for i in range(0,len(g)-1,2):
            secondary.add((lookup[tuple(p+g[:i])],g[i+1]))
    selected=[s for s in samples if s[1]==0 or (s[0],s[2]) in secondary]
    active={s[2] for s in samples}
    for i,slot,y,w in samples:
        v=data[i,640+slot*vocab:640+(slot+1)*vocab]
        assert np.isfinite(v).all()
        active.update(map(int,np.argpartition(v,-8)[-8:]))
    active=sorted(active);assert 1<=len(active)<=4096
    ix={k:i for i,k in enumerate(active)}
    inactive=np.ones(vocab,dtype=bool);inactive[active]=False
    # Audit similarity of slot features on identical actual prefix, and
    # contradictory token targets for one shared readout.
    conflicts=[];cosines=[]
    primary={i:y for i,s,y,w in samples if s==0}
    for i,s,y,w in samples:
        if s!=1:continue
        a=data[i,:320];b=data[i,320:640]
        cosines.append(float(np.dot(a,b)/(max(1e-12,np.linalg.norm(a)*np.linalg.norm(b)))))
        conflicts.append(primary[i]!=y)
    heads=[];reports=[]
    for slot in (0,1):
        x=[];b=[];z=[];max_other=[];y=[];w=[]
        for i,s,k,weight in selected:
            if s!=slot:continue
            x.append(data[i,320*s:320*(s+1)].copy())
            v=data[i,640+s*vocab:640+(s+1)*vocab]
            b.append(v[active].copy());other=v[inactive].copy()
            z.append(float(torch.from_numpy(other).logsumexp(0)));max_other.append(float(other.max()))
            y.append(ix[k]);w.append(weight)
        x=torch.from_numpy(np.asarray(x));b=torch.from_numpy(np.asarray(b))
        z=torch.tensor(z);max_other=torch.tensor(max_other);y=torch.tensor(y);w=torch.tensor(w)
        head=SlotHead(len(active));opt=torch.optim.AdamW(head.parameters(),lr=.005,weight_decay=.001)
        def loss(ids):
            scores=b[ids]+head(x[ids])
            l=torch.logaddexp(scores.logsumexp(-1),z[ids])-scores.gather(1,y[ids,None])[:,0]
            return (l*w[ids]).sum()/w[ids].sum()
        all_ids=torch.arange(len(y));before=float(loss(all_ids).detach());steps=0
        for epoch in range(160):
            for ids in torch.randperm(len(y)).split(64):
                opt.zero_grad(set_to_none=True);l=loss(ids)
                assert torch.isfinite(l);l.backward()
                nn.utils.clip_grad_norm_(head.parameters(),5.);opt.step();steps+=1
            if (epoch+1)%20==0:
                print("SLOT_TRAIN",json.dumps({"slot":slot,"epoch":epoch+1,"steps":steps,"weighted_full_ce":float(loss(all_ids).detach())}),flush=True)
        with torch.no_grad():
            for p in head.parameters():p.copy_(p.half().float())
            after=float(loss(all_ids));scores=b+head(x)
            correct=(scores.argmax(-1)==y)&(scores.gather(1,y[:,None])[:,0]>max_other)
        heads.append(head)
        reports.append({"slot":slot,"samples":len(y),"steps":steps,"epochs":160,"before":before,"after_fp16":after,"teacher_forced_correct":int(correct.sum())})
    with path.open("wb") as f:
        f.write(struct.pack("<4sII",b"C3L2",vocab,len(active)))
        for head in heads:
            f.write(head.down.weight.detach().numpy().astype("<f2").tobytes())
            for i,k in enumerate(active):
                f.write(struct.pack("<H",k))
                f.write(head.up.weight[i].detach().numpy().astype("<f2").tobytes())
                f.write(head.up.bias[i:i+1].detach().numpy().astype("<f2").tobytes())
    assert path.stat().st_size==12+4*(320*64+66*len(active))
    report={"active_rows":len(active),"rank_per_slot":64,"slots":reports,"shared_head_target_conflict_count":sum(conflicts),
        "paired_prefix_count":len(conflicts),"slot_feature_cosine_mean":float(np.mean(cosines)),
        "slot_feature_cosine_min":float(np.min(cosines)),"slot_feature_cosine_max":float(np.max(cosines)),
        "secondary_even_positions_only":True,"bytes":path.stat().st_size,"seconds":time.perf_counter()-start,
        "inactive_vocabulary_unmasked":True,"frozen_core":True,"L1_weights_reused":False}
    print("SPLIT_LANGUAGE_FIT",json.dumps(report),flush=True)
    return report
