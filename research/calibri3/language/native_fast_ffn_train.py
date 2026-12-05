"""RAM-assisted full L12 training, same 96-epoch schedule and compact export as L7."""
import json,time
import numpy as np
import torch
from torch.nn import functional as F
from .native_late_train import extract,parity
from .native_late_model import WIDTH
from .native_training_acceleration import FastFullFFN,FrozenHeadBatch

def train_arm(plans,recipe,data,selected,active,out,train_core):
    torch.manual_seed(20270208);torch.set_num_threads(2)
    name="joint" if train_core else "head_only"
    setup_start=time.perf_counter()
    model=FastFullFFN(plans,recipe,active,train_core,fast_matrices=train_core)
    before=parity(model,data,[0,31,64,len(data)-1])
    print("FAST_L7_BEFORE_PARITY",name,json.dumps(before),flush=True)
    # Keep L7 sample order, loss, batch size, epochs and learning rates.
    idx=torch.tensor([s[0] for s in selected]);slots=torch.tensor([s[1] for s in selected])
    y=torch.tensor([s[2] for s in selected]);w=torch.tensor([s[3] for s in selected])
    traces=torch.from_numpy(np.array(data[:,-WIDTH:]))
    cache=None
    if not train_core:
        with torch.no_grad():
            h=torch.cat([model.hidden(traces[idx[b]],slots[b]) for b in torch.arange(len(y)).split(64)])
            z=torch.cat([model.base(b) for b in h.split(64)])
            cache=FrozenHeadBatch(h,z,active,y,w,slots);del z
    group=[{"params":model.heads.parameters(),"lr":.005}]
    if train_core:group.append({"params":model.core_parameters(),"lr":.001})
    opt=torch.optim.AdamW(group,weight_decay=0.)
    rng=torch.Generator().manual_seed(20270209)
    setup_seconds=time.perf_counter()-setup_start
    history=[];steps=0;grad_max=[0.]*len(model.core_parameters());start=time.perf_counter()
    for epoch in range(96):
        sums=0.;denom=0.
        for batch in torch.randperm(len(y),generator=rng).split(32):
            opt.zero_grad(set_to_none=True)
            if cache is not None:
                loss,ce=cache.loss(model.heads,batch,return_ce=True)
            else:
                logits=model(traces[idx[batch]],slots[batch])
                ce=F.cross_entropy(logits,y[batch],reduction="none")
            # Same replay margin in both arms, against every other vocabulary ID.
                target=logits.gather(1,y[batch,None])[:,0]
                competitor=logits.scatter(1,y[batch,None],-torch.inf).amax(-1)
                replay=(w[batch]>=4).float()
                loss=((ce+.5*replay*F.relu(2.+competitor-target))*w[batch]).sum()/w[batch].sum()
            assert torch.isfinite(loss);loss.backward()
            if train_core:
                for j,p in enumerate(model.core_parameters()):
                    assert p.grad is not None and torch.isfinite(p.grad).all()
                    grad_max[j]=max(grad_max[j],float(p.grad.abs().max()))
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step();steps+=1;sums+=float((ce.detach()*w[batch]).sum());denom+=float(w[batch].sum())
        history.append(sums/denom)
        print("FAST_L7_TRAIN",name,json.dumps({"epoch":epoch+1,"steps":steps,"weighted_ce":history[-1]}),flush=True)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:p.copy_(p.half().float())
    bp=out/(name+"_BANK.c3pk");gt=out/(name+"_GT.bin");head=out/(name+"_HEAD.bin")
    physical=model.save(bp,gt,head)
    if train_core:
        assert physical["centroid_fields_changed"]>0 and physical["scale_fields_changed"]>0 and all(v>0 for v in grad_max)
    else:
        assert physical["centroid_fields_changed"]==physical["scale_fields_changed"]==0 and not physical["GT_gate_changed"]
        assert bp.read_bytes()==plans[0].read_bytes() and gt.read_bytes()==plans[2].read_bytes()
    report={"arm":name,"train_core":train_core,"epochs":96,"steps":steps,"weighted_ce_history":history,
        "core_gradient_max":grad_max,"physical":physical,"before_parity":before,"seconds":time.perf_counter()-start,
        "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
        "setup_seconds":setup_seconds,"RAM_acceleration":True,"batch_size":32,"no_dense_FP32_master":True,"trainable_core_parameters":sum(p.numel() for p in model.core_parameters() if p.requires_grad),"replay_margin":2.0}
    print("FAST_L7_FIT",name,json.dumps(report),flush=True)
    return model,bp,gt,head,report
