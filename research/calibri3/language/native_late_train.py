"""Matched head-only vs actual compact L12 learning, from identical V009c.
No rejected weights or DEV targets used. All 53248 vocabulary scores participate.
TRAIN traces remain valid because no earlier operator is changed."""
import json,struct,time
import numpy as np
import torch
from torch.nn import functional as F
from .native_late_model import LateModel,WIDTH

def extract(rt,prefixes,tokenizer,recipe,name):
    req=rt.out/(name+"_req.bin");dest=rt.out/(name+"_trace.bin")
    with req.open("wb") as f:
        f.write(struct.pack("<I",len(prefixes)))
        for p in prefixes:f.write(struct.pack("<"+"I"*(len(p)+1),len(p),*p))
    stats=rt.call(name,tokenizer,recipe,"-","late",req,dest)
    assert stats["core_forwards"]==len(prefixes) and stats["vocab"]==53248
    with dest.open("rb") as f:assert struct.unpack("<I",f.read(4))[0]==len(prefixes)
    width=640+2*53248+WIDTH
    assert dest.stat().st_size==4+len(prefixes)*width*4
    data=np.memmap(dest,mode="r",dtype="<f4",offset=4,shape=(len(prefixes),width))
    req.unlink()
    return data,dest,stats

@torch.no_grad()
def parity(model,data,indices):
    max_h=0.;max_z=0.
    for slot in (0,1):
        for i in indices:
            row=data[i]
            x=torch.from_numpy(row[-WIDTH:].copy()).reshape(1,-1)
            h=model.hidden(x,torch.tensor([slot]));z=model.base(h)
            hh=torch.from_numpy(row[320*slot:320*(slot+1)].copy()).reshape(1,-1)
            zz=torch.from_numpy(row[640+53248*slot:640+53248*(slot+1)].copy()).reshape(1,-1)
            max_h=max(max_h,float((h-hh).abs().max()))
            max_z=max(max_z,float((z-zz).abs().max()))
            assert int(z.argmax())==int(zz.argmax())
    report={"max_hidden_abs":max_h,"max_logits_abs":max_z,"prefixes":len(indices),"both_slots":True}
    assert max_h<.002 and max_z<.002,report
    return report

def train_arm(plans,recipe,data,selected,active,out,train_core):
    torch.manual_seed(20270208);torch.set_num_threads(2)
    name="joint" if train_core else "head_only"
    model=LateModel(plans,recipe,active,train_core)
    before=parity(model,data,[0,31,64,len(data)-1])
    print("L6_BEFORE_PARITY",name,json.dumps(before),flush=True)
    # Same exact TRAIN sample order, objective, initialization and optimizer
    # for both arms; only six physical codebooks and GT L12 gate differ.
    idx=torch.tensor([s[0] for s in selected]);slots=torch.tensor([s[1] for s in selected])
    y=torch.tensor([s[2] for s in selected]);w=torch.tensor([s[3] for s in selected])
    traces=torch.from_numpy(np.array(data[:,-WIDTH:]))
    group=[{"params":model.heads.parameters(),"lr":.005}]
    if train_core:group.append({"params":model.core_parameters(),"lr":.0003})
    opt=torch.optim.AdamW(group,weight_decay=0.)
    rng=torch.Generator().manual_seed(20270209)
    history=[];steps=0;grad_max=[0.]*7;start=time.perf_counter()
    for epoch in range(24):
        sums=0.;denom=0.
        for batch in torch.randperm(len(y),generator=rng).split(32):
            opt.zero_grad(set_to_none=True)
            logits=model(traces[idx[batch]],slots[batch])
            ce=F.cross_entropy(logits,y[batch],reduction="none")
            loss=(ce*w[batch]).sum()/w[batch].sum()
            assert torch.isfinite(loss);loss.backward()
            if train_core:
                for j,p in enumerate(model.core_parameters()):
                    assert p.grad is not None and torch.isfinite(p.grad).all()
                    grad_max[j]=max(grad_max[j],float(p.grad.abs().max()))
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step();steps+=1;sums+=float((ce.detach()*w[batch]).sum());denom+=float(w[batch].sum())
        history.append(sums/denom)
        print("L6_TRAIN",name,json.dumps({"epoch":epoch+1,"steps":steps,"weighted_ce":history[-1]}),flush=True)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:p.copy_(p.half().float())
    bp=out/(name+"_BANK.c3pk");gt=out/(name+"_GT.bin");head=out/(name+"_HEAD.bin")
    physical=model.save(bp,gt,head)
    if train_core:
        assert physical["centroid_fields_changed"]>0 and all(v>0 for v in grad_max)
    else:
        assert physical["centroid_fields_changed"]==0 and not physical["GT_gate_changed"]
        assert bp.read_bytes()==plans[0].read_bytes() and gt.read_bytes()==plans[2].read_bytes()
    report={"arm":name,"train_core":train_core,"epochs":24,"steps":steps,"weighted_ce_history":history,
        "core_gradient_max":grad_max,"physical":physical,"before_parity":before,"seconds":time.perf_counter()-start,
        "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
        "no_dense_FP32_master":True}
    print("L6_FIT",name,json.dumps(report),flush=True)
    return model,bp,gt,head,report
