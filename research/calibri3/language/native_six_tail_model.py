"""Two-layer differentiable physical FFN with frozen attention and GT.
Re-use the previously verified tied vocabulary and slot readout."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .native_late_weights import records,f32
from .native_training_acceleration import FastFullFFN
from .native_tail_layer import TailLayer,rms

class SixTailModel(nn.Module):
    def __init__(self,plans,recipe,active):
        super().__init__()
        self.readout=FastFullFFN(plans,recipe,active,False,fast_matrices=False)
        self.raw=plans[0].read_bytes()
        rec=records(self.raw);core=plans[1].read_bytes()
        gt=f32(plans[2].read_bytes());legacy=f32(plans[4].read_bytes())
        self.layers=nn.ModuleList([TailLayer(self.raw,rec,core,legacy,gt,l) for l in range(6,12)])
        assert len({i for l in self.layers for i in l.ff_ids})==108
        for p in self.readout.parameters():p.requires_grad_(False)
    def features(self,h,carry):
        for l in self.layers:h,carry=l(h,carry)
        h=rms(h[-1:],self.readout.final_norm,self.readout.eps)
        second=h+F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),self.readout.slot_down)),self.readout.slot_up)
        return torch.cat((h,second),0)
    def forward(self,h,carry):
        x=self.features(h,carry)
        return x,self.readout.base(x)
    @torch.no_grad()
    def save(self,path):
        raw=bytearray(self.raw);allowed=np.zeros(len(raw),dtype=bool);counts=[]
        for l in self.layers:
            n=0
            for m in l.ff:
                for offset,values in ((m.center_offset,m.centers),(m.scale_offset,m.actual_scales())):
                    b=values.detach().numpy().astype("<f2").tobytes()
                    assert np.isfinite(np.frombuffer(b,dtype="<f2")).all()
                    n+=int(np.count_nonzero(np.frombuffer(b,dtype="<u2")!=np.frombuffer(self.raw[offset:offset+len(b)],dtype="<u2")))
                    allowed[offset:offset+len(b)]=True;raw[offset:offset+len(b)]=b
            counts.append(n)
        diff=np.frombuffer(raw,dtype=np.uint8)!=np.frombuffer(self.raw,dtype=np.uint8)
        assert not np.any(diff&~allowed) and len(raw)==len(self.raw) and all(n>0 for n in counts)
        path.write_bytes(raw)
        return {"changed_fields_L7_L12":counts,"changed_bytes":int(diff.sum()),"bank_bytes":len(raw)}
