"""Differentiable physical L12 FFN-down operators, GT and tied native readout.
Frozen trace boundary is after L12 attention and before all six down matrices.
All earlier layers including NRA are computed by the real native model."""
import struct
import torch
from torch import nn
from torch.nn import functional as F
from .native_late_weights import Matrix,records,appended,FrozenReadout,f32,f16,ste,export_bank
from .native_split_language_train import SlotHead

WIDTH=320+6*1536+32

class LateModel(nn.Module):
    def __init__(self,plans,recipe,active,train_core):
        super().__init__()
        self.raw=plans[0].read_bytes();rec=records(self.raw)
        core=plans[1].read_bytes();stride=(34+640)*4
        assert len(core)==12+12*stride+320*4
        layer=12+11*stride
        ids=struct.unpack_from("<34I",core,layer)
        self.down_ids=[ids[16+3*i+2] for i in range(6)]
        all_ids=[struct.unpack_from('<I',core)[0]]+[k for j in range(12) for k in struct.unpack_from('<34I',core,12+j*stride)]
        assert len(set(all_ids))==len(all_ids)==409, 'no earlier source aliases permitted in cached trace'
        assert len(set(self.down_ids))==6 and all(rec[i][:2]==(320,1536) for i in self.down_ids)
        self.down=nn.ModuleList([Matrix(self.raw,rec[i],train_core) for i in self.down_ids])
        embed,eps,theta=struct.unpack_from("<Iff",core)
        assert rec[embed][:2]==(49152,320) and theta==100000.
        self.embedding=Matrix(self.raw,rec[embed])
        self.eps=eps
        self.register_buffer("final_norm",f32(core[-1280:]))
        self.register_buffer("new_rows",appended(self.embedding,recipe))
        gt=f32(plans[2].read_bytes());assert gt.numel()==2*32*320+24
        self.register_buffer("encoder",gt[:10240].reshape(32,320))
        self.register_buffer("decoder",gt[10240:20480].reshape(320,32))
        self.gate=nn.Parameter(gt[20491].clone(),requires_grad=train_core)
        self.register_buffer("mix",gt[-1].sigmoid())
        self.gt_raw=plans[2].read_bytes()
        legacy=f32(plans[4].read_bytes());size=12*48*320;offset=2*2*8*320
        assert legacy.numel()==offset+2*size
        self.register_buffer("legacy_down",legacy[offset+11*48*320:offset+size].reshape(48,320))
        self.register_buffer("legacy_up",legacy[offset+size+11*48*320:].reshape(320,48))
        a=f16(plans[3].read_bytes());assert a.numel()==514562//2
        self.register_buffer("slot_down",a[5120:7680].reshape(8,320))
        self.register_buffer("slot_up",a[7680:10240].reshape(320,8))
        self.register_buffer("head_down",a[10240:11520].reshape(4,320))
        self.register_buffer("head_up",a[11520:11520+49152*4].reshape(49152,4))
        self.register_buffer("head_bias",a[11520+49152*4:-1])
        self.active=tuple(active)
        self.register_buffer("active_ids",torch.tensor(active,dtype=torch.long))
        self.heads=nn.ModuleList([SlotHead(len(active)),SlotHead(len(active))])

    def hidden(self,trace,slot):
        assert trace.ndim==2 and trace.shape[1]==WIDTH
        a,b,c,d,e,f=[m(trace[:,320+i*1536:320+(i+1)*1536]) for i,m in enumerate(self.down)]
        h=trace[:,:320]+(((.25*(a+f)+.25*b)+.125*c)+.0625*(d+e))
        z=F.linear(F.layer_norm(h,(320,)),self.encoder).tanh()
        carry=self.mix*trace[:,-32:]+(1-self.mix)*z
        h=h+ste(self.gate).tanh()*F.linear(carry,self.decoder)
        h=h+F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),self.legacy_down)),self.legacy_up)
        h=(h*torch.rsqrt(h.square().mean(-1,keepdim=True)+self.eps))*self.final_norm
        second=h+F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),self.slot_down)),self.slot_up)
        return torch.where(slot[:,None].bool(),second,h)
    def base(self,h):
        old=FrozenReadout.apply(h,self.embedding)+.25*F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),self.head_down)),self.head_up,self.head_bias)
        return torch.cat((old,F.linear(h,self.new_rows)),dim=-1)
    def forward(self,trace,slot):
        h=self.hidden(trace,slot);z=self.base(h)
        a,b=[head(h) for head in self.heads]
        delta=torch.where(slot[:,None].bool(),b,a)
        return z.index_add(1,self.active_ids,delta)
    def core_parameters(self):
        return [m.centers for m in self.down]+[self.gate]

    def save(self,bank_path,gt_path,head_path):
        fields,bytes_changed=export_bank(self.raw,self.down,bank_path)
        gt=bytearray(self.gt_raw);v=float(self.gate.detach().half().float())
        struct.pack_into("<f",gt,20491*4,v)
        gt_path.write_bytes(gt)
        assert gt[:20491*4]==self.gt_raw[:20491*4] and gt[20492*4:]==self.gt_raw[20492*4:]
        with head_path.open("wb") as f:
            f.write(struct.pack("<4sII",b"C3L2",53248,len(self.active)))
            for head in self.heads:
                f.write(head.down.weight.detach().numpy().astype("<f2").tobytes())
                for i,k in enumerate(self.active):
                    f.write(struct.pack("<H",k))
                    f.write(head.up.weight[i].detach().numpy().astype("<f2").tobytes())
                    f.write(head.up.bias[i:i+1].detach().numpy().astype("<f2").tobytes())
        return {"centroid_fields_changed":fields,"bank_bytes_changed":bytes_changed,
                "GT_gate_changed":gt!=self.gt_raw,"L12_down_matrix_ids":self.down_ids,
                "same_bank_size":bank_path.stat().st_size==len(self.raw),"head_bytes":head_path.stat().st_size}
