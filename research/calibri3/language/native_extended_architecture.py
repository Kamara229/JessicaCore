"""Activate existing FP16 L6, slot2, rank4 readout and balance fields.
No extra deployed parameters. Every field is exported in original ABI order."""
import numpy as np
import torch
from torch import nn
from .native_late_weights import f16
from .native_architecture_model import ArchitectureModel

class PhysicalAdapters:
    def __init__(self,model,path):
        self.raw=path.read_bytes()
        self.early=model.early;self.readout=model.upper.readout
        self.layout=[("L6_adapter",self.early,("l6_down","l6_up")),
                     ("slot_adapter",self.readout,("slot_down","slot_up")),
                     ("legacy_readout",self.readout,("head_down","head_up","head_bias"))]
        for _,m,names in self.layout:
            for n in names:
                v=getattr(m,n).detach().clone()
                delattr(m,n);m.register_parameter(n,nn.Parameter(v))
        self.early.register_parameter("balance_raw",nn.Parameter(f16(self.raw[-2:]).clone()))
        assert self.blob()==self.raw
    def groups(self):
        g={k:[getattr(m,n) for n in names] for k,m,names in self.layout}
        g["L6_balance"]=[self.early.balance_raw]
        assert sum(p.numel() for ps in g.values() for p in ps)==257281
        return g
    @torch.no_grad()
    def blob(self):
        x=torch.cat([p.detach().flatten() for ps in self.groups().values() for p in ps])
        assert torch.isfinite(x).all()
        a=x.cpu().numpy().astype("<f2")
        assert np.isfinite(a).all()
        return a.tobytes()
    @torch.no_grad()
    def save(self,path,require_changes):
        raw=self.blob();assert len(raw)==len(self.raw)==514562
        a=np.frombuffer(self.raw,dtype="<u2");b=np.frombuffer(raw,dtype="<u2")
        off=0;counts={}
        for k,ps in self.groups().items():
            n=sum(p.numel() for p in ps)
            counts[k]=int((a[off:off+n]!=b[off:off+n]).sum());off+=n
        assert off==len(a)
        if require_changes:assert all(counts[k]>0 for k in ("L6_adapter","slot_adapter","legacy_readout")),counts
        path.write_bytes(raw)
        return {"changed_fields":counts,"bytes":len(raw),"same_layout":True}

class ExtendedArchitecture(ArchitectureModel):
    def __init__(self,plans,recipe):
        super().__init__(plans,recipe)
        self.physical_adapters=PhysicalAdapters(self,plans[3])
        assert sum(p.numel() for p in self.parameters() if p.requires_grad)==854984
        assert sum(len(ps) for ps in self.groups().values())==len([p for p in self.parameters() if p.requires_grad])
    def groups(self):
        base=super().groups()
        if hasattr(self,"physical_adapters"):base.update(self.physical_adapters.groups())
        return base
    @torch.no_grad()
    def export(self,plans,out,require_changes=True):
        new,report=super().export(plans,out,require_changes)
        path=out/"ADAPTER_CANDIDATE.bin"
        report["adapters"]=self.physical_adapters.save(path,require_changes)
        new[3]=path
        assert all(a.stat().st_size==b.stat().st_size for a,b in zip(plans,new))
        return new,report
