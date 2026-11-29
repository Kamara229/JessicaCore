"""Early physical FFN layers with exact pre-NRA L6 adapter and projector."""
import torch
from torch import nn
from torch.nn import functional as F
from .native_late_weights import records,f32,f16
from .native_training_acceleration import FastFullFFN
from .native_tail_layer import TailLayer
from .native_nra_projector_torch import Projector

class EarlyModel(nn.Module):
    def __init__(self,plans,recipe):
        super().__init__()
        self.embedding=FastFullFFN(plans,recipe,[],False,fast_matrices=False)
        for p in self.embedding.parameters():p.requires_grad_(False)
        raw=plans[0].read_bytes();rec=records(raw);core=plans[1].read_bytes()
        gt=f32(plans[2].read_bytes());legacy=f32(plans[4].read_bytes())
        self.layers=nn.ModuleList([TailLayer(raw,rec,core,legacy,gt,l) for l in range(6)])
        assert len({i for l in self.layers for i in l.ff_ids})==108
        a=f16(plans[3].read_bytes())
        self.register_buffer("l6_down",a[:2560].reshape(8,320))
        self.register_buffer("l6_up",a[2560:5120].reshape(320,8))
        self.register_buffer("budget",.5*a[-1].sigmoid())
        self.project=Projector(plans[5])
    def forward(self,ids):
        return self.from_embeddings(torch.cat((self.embedding.training_tied_cache,self.embedding.new_rows),0)[ids])
    def from_embeddings(self,h):
        c=h.new_zeros((h.shape[0],32));states=[]
        for j,l in enumerate(self.layers):
            h,c=l(h,c)
            if j==5:
                delta=F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),self.l6_down)),self.l6_up)
                limit=self.budget*h.norm(dim=-1,keepdim=True).clamp_min(1e-6)
                h=h+limit/(limit+delta.norm(dim=-1,keepdim=True)+1e-6)*delta
            states.append(h)
        early=torch.stack(states)
        return early,c,self.project(early)
