"""TRAIN-only protection warmup and matched head vs full-core continuation."""
import copy,struct,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .native_split_language_train import SlotHead
from .native_training_acceleration import FrozenHeadBatch
from .native_architecture_model import ArchitectureModel

class Heads(nn.Module):
    def __init__(self,active):
        super().__init__()
        self.active=tuple(active)
        self.register_buffer("ids",torch.tensor(active,dtype=torch.long))
        self.heads=nn.ModuleList([SlotHead(len(active)),SlotHead(len(active))])
    def forward(self,h,z):
        delta=torch.stack([head(h[:,s]) for s,head in enumerate(self.heads)],1)
        return z.index_add(2,self.ids,delta)
    @torch.no_grad()
    def save(self,path):
        with path.open("wb") as f:
            f.write(struct.pack("<4sII",b"C3L2",53248,len(self.active)))
            for head in self.heads:
                f.write(head.down.weight.detach().numpy().astype("<f2").tobytes())
                for i,k in enumerate(self.active):
                    f.write(struct.pack("<H",k))
                    f.write(head.up.weight[i].detach().numpy().astype("<f2").tobytes())
                    f.write(head.up.bias[i:i+1].detach().numpy().astype("<f2").tobytes())
        assert path.stat().st_size==12+4*(320*64+66*len(self.active))
    @torch.no_grad()
    def round_physical(self):
        for p in self.parameters():p.copy_(p.half().float())

def prepare(data,samples):
    active={s[2] for s in samples}
    hs=[];zs=[];targets=[];weights=[];slots=[];lookup={}
    for j,(i,s,k,w) in enumerate(samples):
        v=data[i,640+s*53248:640+(s+1)*53248]
        active.update(map(int,np.argpartition(v,-8)[-8:]))
        hs.append(data[i,s*320:(s+1)*320].copy());zs.append(v.copy())
        targets.append(k);weights.append(w);slots.append(s)
        lookup.setdefault(i,[]).append(j)
    active=sorted(active);assert 0<len(active)<=4096
    cache=FrozenHeadBatch(torch.from_numpy(np.asarray(hs)),torch.from_numpy(np.asarray(zs)),active,targets,torch.tensor(weights),torch.tensor(slots))
    return active,cache,lookup

def warmup(active,cache,out):
    torch.manual_seed(20270208);model=Heads(active)
    opt=torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=0.)
    rng=torch.Generator().manual_seed(20270209);n=len(cache.w)
    hist=[];start=time.perf_counter();steps=0
    for epoch in range(160):
        for idx in torch.randperm(n,generator=rng).split(64):
            opt.zero_grad(set_to_none=True);l=cache.loss(model.heads,idx)
            assert torch.isfinite(l);l.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();steps+=1
        if (epoch+1)%20==0:
            with torch.no_grad():hist.append(float(cache.loss(model.heads,torch.arange(n))))
            print("ARCH_WARMUP",epoch+1,hist[-1],flush=True)
    model.round_physical();path=out/"WARM_HEAD.bin";model.save(path)
    return model,path,{"epochs":160,"steps":steps,"history":hist,"fit_seconds":time.perf_counter()-start}

def continue_fit(plans,recipe,prefixes,samples,cache,lookup,warm,out,joint):
    name="joint" if joint else "head_only"
    head=copy.deepcopy(warm)
    model=ArchitectureModel(plans,recipe) if joint else None
    optgroups=[{"params":list(head.parameters()),"lr":.001}]
    groups=model.groups() if joint else {}
    for k,params in groups.items():optgroups.append({"params":params,"lr":.00003 if k=="embedding" else .0001})
    opt=torch.optim.AdamW(optgroups,weight_decay=0.)
    params=[p for g in optgroups for p in g["params"]]
    rng=torch.Generator().manual_seed(20270210)
    hist=[];steps=0;grads={k:0. for k in groups};start=time.perf_counter()
    # Same prefix minibatches and same supervised slots in both arms.
    # Split joint backward into microbatches of four with exact normalization.
    ids=[torch.tensor(p) for p in prefixes]
    for epoch in range(2):
        numerator=denominator=0.
        for batch in torch.randperm(len(prefixes),generator=rng).split(8):
            b=batch.tolist();idx=[j for i in b for j in lookup[i]]
            denom=sum(samples[j][3] for j in idx)
            opt.zero_grad(set_to_none=True)
            value=0.
            if not joint:
                loss=cache.loss(head.heads,torch.tensor(idx));loss.backward();value=float(loss.detach())
            else:
                for part in (b[:4],b[4:]):
                    if not part:continue
                    h,z=model.batch_forward([ids[i] for i in part])
                    z=head(h,z);terms=[]
                    for pos,i in enumerate(part):
                        for j in lookup[i]:
                            _,s,k,w=samples[j];v=z[pos,s]
                            y=torch.tensor([k])
                            ce=F.cross_entropy(v[None],y)
                            rival=v.scatter(0,y,-torch.inf).amax()
                            terms.append((ce+.5*float(w>=4)*F.relu(2.+rival-v[k]))*w)
                    loss=torch.stack(terms).sum()/denom
                    assert torch.isfinite(loss);loss.backward();value+=float(loss.detach())
                for k,g in groups.items():
                    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in g),k
                    grads[k]=max(grads[k],max(float(p.grad.abs().max()) for p in g))
            assert np.isfinite(value)
            nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True);opt.step();steps+=1
            numerator+=value*denom;denominator+=denom
            if steps%32==0:print("ARCH_CONTINUE_STEP",name,steps,value,flush=True)
        hist.append(numerator/denominator);print("ARCH_CONTINUE_EPOCH",name,epoch+1,hist[-1],flush=True)
    elapsed=time.perf_counter()-start
    head.round_physical();hp=out/(name+"_HEAD.bin");head.save(hp)
    if joint:
        assert all(x>0 for x in grads.values())
        candidate_dir=out/name;candidate_dir.mkdir()
        cand,physical=model.export(plans,candidate_dir)
    else:cand,physical=plans,{"original_bank":True}
    return cand,hp,{"epochs":2,"steps":steps,"fit_seconds":elapsed,"history":hist,"gradients":grads,"physical":physical,"trainable_scalars":sum(p.numel() for p in params)}
