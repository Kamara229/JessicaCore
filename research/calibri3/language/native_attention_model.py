"""Isolated full-depth attention physical preflight; FFN frozen."""
import numpy as np
import torch
from .native_full_model import FullModel
from .native_late_weights import records
from .native_physical_attention import attach

class AttentionModel(FullModel):
    def __init__(self,plans,recipe):
        super().__init__(plans,recipe)
        for p in self.parameters():p.requires_grad_(False)
        rec=records(self.raw);core=plans[1].read_bytes()
        for j,l in enumerate(self.layers):attach(l,self.raw,rec,core,j)
        ids=[i for l in self.layers for i in l.att_ids]
        assert len(set(ids))==192
        assert not set(ids)&{i for l in self.layers for i in l.ff_ids}
        assert len([p for p in self.parameters() if p.requires_grad])==384
    @torch.no_grad()
    def save(self,path):
        raw=bytearray(self.raw);allowed=np.zeros(len(raw),dtype=bool);counts=[]
        for l in self.layers:
            n=0
            for m in l.att_compact:
                for offset,values in ((m.center_offset,m.centers),(m.scale_offset,m.actual_scales())):
                    b=values.detach().numpy().astype("<f2").tobytes()
                    assert np.isfinite(np.frombuffer(b,dtype="<f2")).all()
                    n+=int(np.count_nonzero(np.frombuffer(b,dtype="<u2")!=np.frombuffer(self.raw[offset:offset+len(b)],dtype="<u2")))
                    allowed[offset:offset+len(b)]=True;raw[offset:offset+len(b)]=b
            counts.append(n)
        diff=np.frombuffer(raw,dtype=np.uint8)!=np.frombuffer(self.raw,dtype=np.uint8)
        assert not np.any(diff&~allowed) and len(raw)==len(self.raw) and all(n>0 for n in counts)
        path.write_bytes(raw)
        return {"changed_attention_fields_L1_L12":counts,"changed_bytes":int(diff.sum()),"bank_bytes":len(raw),"FFN_and_other_fields_unchanged":True}
