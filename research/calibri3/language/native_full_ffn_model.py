"""Train all eighteen physical L12 FFN matrices, including existing row scales.
Same packed index assignments, no added matrix fields. L12 attention output
and L11 Green Tunnel carry are the only cached boundary inputs used."""
import struct
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..weights.compact import compact_linear
from .native_late_weights import Matrix,records,f32,ste
from .native_late_model import LateModel,WIDTH

class ScaledMatrix(Matrix):
    def __init__(self,raw,record,trainable):
        super().__init__(raw,record,trainable)
        self.scale_offset=record[5]
        self.log_gain=nn.Parameter(torch.zeros_like(self.scales),requires_grad=trainable)
    def actual_scales(self):
        return ste(self.scales*self.log_gain.clamp(-2.,2.).exp())
    def forward(self,x):
        return compact_linear(x,ste(self.centers),self.actual_scales(),self.codes,self.shape)

class FullFFN(LateModel):
    def __init__(self,plans,recipe,active,train_core):
        super().__init__(plans,recipe,active,train_core)
        rec=records(self.raw);raw=plans[1].read_bytes()
        offset=12+11*(34+640)*4
        ids=struct.unpack_from("<34I",raw,offset)
        self.ff_ids=list(ids[16:]);assert len(set(self.ff_ids))==18
        self.down=nn.ModuleList([ScaledMatrix(self.raw,rec[i],train_core) for i in self.down_ids])
        self.gates=nn.ModuleList([ScaledMatrix(self.raw,rec[ids[16+3*i]],train_core) for i in range(6)])
        self.ups=nn.ModuleList([ScaledMatrix(self.raw,rec[ids[17+3*i]],train_core) for i in range(6)])
        assert all(m.shape==(1536,320) for m in [*self.gates,*self.ups])
        self.register_buffer("norm2",f32(raw[offset+(34+320)*4:offset+(34+640)*4]))
    def hidden(self,trace,slot):
        h=trace[:,:320]
        x=(h*torch.rsqrt(h.square().mean(-1,keepdim=True)+self.eps))*self.norm2
        g=[]
        for gate,up in zip(self.gates,self.ups):
            a=gate(x);g.append((a/(1+(-a).exp()))*up(x))
        # Reconstruct the differentiable last-layer input, not a cached
        # activation of any trainable matrix.
        derived=torch.cat([h,*g,trace[:,-32:]],dim=-1)
        assert derived.shape[1]==WIDTH
        return super().hidden(derived,slot)
    def physical_matrices(self):
        return [*self.down,*self.gates,*self.ups]
    def core_parameters(self):
        return [p for m in self.physical_matrices() for p in (m.centers,m.log_gain)]+[self.gate]
    @torch.no_grad()
    def save(self,bank_path,gt_path,head_path):
        report=super().save(bank_path,gt_path,head_path)
        buf=bytearray(self.raw);allowed=np.zeros(len(buf),dtype=bool);centers=scales=0
        for m in self.physical_matrices():
            for offset,values,is_scale in ((m.center_offset,m.centers,False),(m.scale_offset,m.actual_scales(),True)):
                b=values.detach().numpy().astype("<f2").tobytes()
                assert np.isfinite(np.frombuffer(b,dtype="<f2")).all()
                changed=int(np.count_nonzero(np.frombuffer(b,dtype="<u2")!=np.frombuffer(self.raw[offset:offset+len(b)],dtype="<u2")))
                if is_scale:scales+=changed
                else:centers+=changed
                allowed[offset:offset+len(b)]=True;buf[offset:offset+len(b)]=b
        diff=np.frombuffer(buf,dtype=np.uint8)!=np.frombuffer(self.raw,dtype=np.uint8)
        assert not np.any(diff&~allowed)
        bank_path.write_bytes(buf)
        report.update({"centroid_fields_changed":centers,"scale_fields_changed":scales,
             "bank_bytes_changed":int(diff.sum()),"L12_FFN_matrix_ids":self.ff_ids,
             "same_bank_size":len(buf)==len(self.raw)})
        return report
