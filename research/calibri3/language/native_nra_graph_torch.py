"""Exact differentiable frozen native NRA graph: physical layout, no proxy."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .native_late_weights import f32
from .native_nra_projector_torch import Projector

def fields(module,v,offset,spec):
    for name,shape in spec:
        n=math.prod(shape)
        module.register_buffer(name,v[offset:offset+n].reshape(shape));offset+=n
    return offset

class Graph(nn.Module):
    def __init__(self,path):
        super().__init__()
        v=f32(path.read_bytes())
        end=fields(self,v,Projector(path).plan_floats,[
            ("router",(4,12)),("project",(24,320)),("combine",(32,96)),
            ("query",(16,32)),("key",(16,32)),("bilinear",(8,16,16)),("role_mix",(8,)),
            ("memory",(16,32)),("memory_query",(32,32)),("state_w",(6,96)),("state_b",(6,)),
            ("mini_w1",(8,8,96)),("mini_b1",(8,8)),("mini_w2",(8,8)),("mini_b2",(8,)),
            ("morph_fuse",(32,96)),("morph_mini",(8,32)),("morph_q",(12,32)),("morph_k",(12,32)),
            ("morph_bilinear",(8,12,12)),("morph_dist",(33,8)),("morph_scale",(8,)),
            ("upos_w",(17,32)),("upos_b",(17,)),("case_w",(9,32)),("case_b",(9,)),
            ("number_w",(3,32)),("number_b",(3,)),("voice_w",(3,32)),("voice_b",(3,)),
            ("affinity",(8,32,32)),("affinity_gate",(8,)),("struct_q",(32,128)),("struct_k",(32,128)),
            ("struct_bilinear",(8,32,32)),("struct_dist",(33,8)),("trust",(8,))])
        assert end==v.numel()
    def forward(self,h):
        t=h.shape[1]
        flat=F.linear(torch.einsum("sl,lth->tsh",self.router.softmax(-1),h),self.project).reshape(t,96)
        base=F.linear(flat,self.combine)
        q=F.linear(base,self.query);k=F.linear(base,self.key)
        arcs=torch.einsum("ti,rij,uj->rtu",q,self.bilinear,k)/4.
        pooled=arcs.softmax(-1)@base
        role=torch.einsum("r,rtj->tj",self.role_mix.softmax(-1),pooled)
        memory=(F.linear(base,self.memory_query)@self.memory.T/math.sqrt(32)).softmax(-1)
        joint=torch.cat((base,role,memory@self.memory),-1)
        states=F.linear(joint,self.state_w,self.state_b)
        mini=F.gelu(torch.einsum("ti,rji->trj",joint,self.mini_w1)+self.mini_b1)
        minis=torch.einsum("trj,rj->tr",mini,self.mini_w2)+self.mini_b2
        morph=F.gelu(F.linear(flat,self.morph_fuse))
        minis=minis+F.linear(morph,self.morph_mini)
        mp=torch.cat([F.linear(morph,getattr(self,n+"_w"),getattr(self,n+"_b")).softmax(-1) for n in ("upos","case","number","voice")],-1)
        feat=torch.cat((flat,mp),-1)
        bins=(16-(t-1-torch.arange(t,device=h.device))).clamp_min(0)
        def bilinear(q,w,k):
            return torch.einsum("i,rij,tj->rt",q,w,k)/math.sqrt(q.numel())
        a=arcs[:,-1,:]+self.morph_scale.tanh()[:,None]*(bilinear(F.linear(morph[-1],self.morph_q),self.morph_bilinear,F.linear(morph,self.morph_k))+self.morph_dist[bins].T)
        a=a+self.affinity_gate.tanh()[:,None]*bilinear(mp[-1],self.affinity,mp)
        z=bilinear(F.linear(feat[-1],self.struct_q),self.struct_bilinear,F.linear(feat,self.struct_k))+self.struct_dist[bins].T
        a=a+self.trust.tanh()[:,None]*(z.log_softmax(-1)-a.log_softmax(-1)).tanh()
        return states,minis,memory,a
