"""Matched secondary-head vs secondary-head + existing physical rank8 slot.
Primary hidden states remain exactly frozen, so caching them is legitimate.
Full vocabulary objective; native FP16 slot plan, no new runtime fields."""
import copy,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .native_late_weights import ste
from .native_training_acceleration import FastFullFFN

class Slot(nn.Module):
    def __init__(self,plans,recipe,joint):
        super().__init__()
        self.raw=plans[3].read_bytes()
        self.readout=FastFullFFN(plans,recipe,[],False,fast_matrices=False)
        for p in self.readout.parameters():p.requires_grad_(False)
        self.down=nn.Parameter(self.readout.slot_down.clone(),requires_grad=joint)
        self.up=nn.Parameter(self.readout.slot_up.clone(),requires_grad=joint)
    def forward(self,h):
        x=h+F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),ste(self.down))),ste(self.up))
        return x,self.readout.base(x)
    @torch.no_grad()
    def save(self,path):
        a,b=10240,20480
        z=torch.cat((self.down.flatten(),self.up.flatten())).detach().numpy().astype("<f2").tobytes()
        assert len(z)==b-a and np.isfinite(np.frombuffer(z,dtype="<f2")).all()
        raw=self.raw[:a]+z+self.raw[b:]
        assert len(raw)==len(self.raw)
        path.write_bytes(raw)
        changes=int(np.count_nonzero(np.frombuffer(self.raw[a:b],dtype="<u2")!=np.frombuffer(z,dtype="<u2")))
        return {"slot_fields_changed":changes,"adapter_bytes":len(raw),"outside_slot_identical":True}

def fit(plans,recipe,warm,active,h0,ref,samples,out,joint):
    torch.manual_seed(20270208)
    name="slot_joint" if joint else "slot_head"
    model=Slot(plans,recipe,joint);head=copy.deepcopy(warm)
    for p in head.heads[0].parameters():p.requires_grad_(False)
    rp=torch.tensor([j for j,(_,s,k,w) in enumerate(samples) if s==1 and w>=4])
    lang=torch.tensor([j for j,(_,s,k,w) in enumerate(samples) if s==1 and w<4])
    assert len(rp)>0 and len(lang)>0
    idx=torch.tensor([i for i,s,k,w in samples]);y=torch.tensor([k for i,s,k,w in samples])
    probe=torch.cat((rp[:8],lang[:9]));pi=idx[probe]
    with torch.no_grad():
        h,z=model(h0[pi])
        target=ref[pi]
        err=float((z-target).abs().max())
        assert err<.002 and torch.equal(z.argmax(-1),target.argmax(-1)),err
    groups=[{"params":list(head.heads[1].parameters()),"lr":.002}]
    if joint:groups.append({"params":[model.down,model.up],"lr":.0003})
    opt=torch.optim.AdamW(groups,weight_decay=0.)
    params=[p for g in groups for p in g["params"]]
    rng=torch.Generator().manual_seed(20270212)
    active_ids=torch.tensor(active);hist=[];steps=0;grad=[0.,0.];start=time.perf_counter()
    for epoch in range(40):
        a=rp[torch.randperm(len(rp),generator=rng)];b=lang[torch.randperm(len(lang),generator=rng)]
        n=max((len(a)+31)//32,(len(b)+31)//32)
        total=0.
        for j in range(n):
            ix=torch.cat((a[(torch.arange(32)+32*j)%len(a)],b[(torch.arange(32)+32*j)%len(b)]))
            opt.zero_grad(set_to_none=True)
            h,z=model(h0[idx[ix]])
            z=z.index_add(1,active_ids,head.heads[1](h))
            target=y[ix,None];gold=z.gather(1,target)[:,0]
            rival=z.scatter(1,target,-torch.inf).amax(-1)
            loss=(F.cross_entropy(z,target[:,0],reduction="none")+F.relu(3.+rival-gold)).mean()
            assert torch.isfinite(loss);loss.backward()
            if joint:
                for k,p in enumerate((model.down,model.up)):
                    assert p.grad is not None and torch.isfinite(p.grad).all()
                    grad[k]=max(grad[k],float(p.grad.abs().max()))
            nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True);opt.step();steps+=1
            total+=float(loss.detach())
        hist.append(total/n)
        if (epoch+1)%10==0:print("SLOT_ADAPTER_EPOCH",name,epoch+1,hist[-1],flush=True)
    elapsed=time.perf_counter()-start
    head.round_physical()
    assert all(torch.equal(a,b) for a,b in zip(head.heads[0].parameters(),warm.heads[0].parameters()))
    hp=out/(name+"_HEAD.bin");head.save(hp)
    ap=out/(name+"_ADAPTER.bin");physical=model.save(ap)
    if joint:assert all(g>0 for g in grad) and physical["slot_fields_changed"]>0
    else:assert ap.read_bytes()==plans[3].read_bytes()
    with torch.no_grad():h,z=model(h0[pi])
    return ap,hp,pi.tolist(),h.detach().numpy(),z.detach().numpy(),{"epochs":40,"steps":steps,"history":hist,"fit_seconds":elapsed,"before_native_error":err,"slot_grad_max":grad,"physical":physical}
