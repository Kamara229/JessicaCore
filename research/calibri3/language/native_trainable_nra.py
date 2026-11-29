"""Train existing NRA3/NPA1 physical fields, preserving native layout.
NPA event readout is diagnostic only and deliberately remains frozen."""
import numpy as np
import torch
from torch import nn
from .native_late_weights import f32

def activate(module,skip=()):
    for name,v in list(module.named_buffers(recurse=False)):
        if name in skip:continue
        delattr(module,name)
        module.register_parameter(name,nn.Parameter(v.detach().clone()))

def flat(module):
    # Explicit original field order; parameters and buffers may now interleave.
    return torch.cat([getattr(module,n).detach().reshape(-1) for n in module.physical_order])

def prepare(module,skip=()):
    module.physical_order=tuple(n for n,_ in module.named_buffers(recurse=False))
    activate(module,skip)

class PhysicalNRA:
    def __init__(self,model,plans):
        self.model=model
        self.raw=[p.read_bytes() for p in plans[5:8]]
        self.modules={"projector":model.early.project,"graph":model.nra.graph,"structure":model.nra.structure,"planner":model.nra.planner}
        for name,m in self.modules.items():prepare(m,("event_w","event_b") if name=="planner" else ())
        v=model.nra.gates.detach().clone();delattr(model.nra,"gates")
        model.nra.register_parameter("gates",nn.Parameter(v))
        # Keep balance as raw physical scalar rather than invert sigmoid.
        v=f32(self.raw[2]).clone()
        assert v.numel()==1
        model.nra.register_parameter("balance_logit",nn.Parameter(v))
        delattr(model.nra,"budget")
        initial=self.blobs()
        assert all(a==b for a,b in zip(initial,self.raw))
    def blobs(self):
        m=self.modules;n=self.model.nra
        v=[torch.cat((flat(m["projector"]),flat(m["graph"]))),
           torch.cat((flat(m["structure"]),flat(m["planner"]),n.gates.detach())),
           n.balance_logit.detach().reshape(-1)]
        assert all(torch.isfinite(x).all() for x in v)
        return [x.cpu().numpy().astype("<f4").tobytes() for x in v]
    def groups(self):
        r={name:list(m.parameters()) for name,m in self.modules.items()}
        r["gates_balance"]=[self.model.nra.gates,self.model.nra.balance_logit]
        return r
    def save(self,paths,require_changes=True):
        b=self.blobs()
        counts={}
        for name,old,new,path in zip(("graph_plan","joint_plan","balance"),self.raw,b,paths):
            assert len(old)==len(new)
            counts[name]=int(np.count_nonzero(np.frombuffer(old,dtype="<u4")!=np.frombuffer(new,dtype="<u4")))
            assert not require_changes or counts[name]>0
            path.write_bytes(new)
        planner=self.modules["planner"]
        offset=self.modules["structure"].end
        cursor=offset
        old=np.frombuffer(self.raw[1],dtype="<u4");new=np.frombuffer(b[1],dtype="<u4")
        for name in planner.physical_order:
            n=getattr(planner,name).numel()
            if name in ("event_w","event_b"):assert np.array_equal(old[cursor:cursor+n],new[cursor:cursor+n])
            cursor+=n
        return {"changed_fields":counts,"plan_bytes":[len(x) for x in b],"event_readout_unchanged":True,"matrix_bank_unchanged":True}
