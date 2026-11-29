"""Differentiable exact NRA virtual-state projector, frozen physical plans."""
import torch
from torch import nn
from torch.nn import functional as F
from .native_late_weights import f32

class Projector(nn.Module):
    def __init__(self,path):
        super().__init__()
        v=f32(path.read_bytes());offset=0
        for name,shape in (("down",(8,320)),("up",(320,8)),("mix",(6,6)),("gain",(6,)),("extra_down",(2,16,8)),("extra_up",(2,320,16))):
            n=1
            for x in shape:n*=x
            self.register_buffer(name,v[offset:offset+n].reshape(shape));offset+=n
        self.plan_floats=offset
    def forward(self,early):
        x=torch.einsum("sl,lth->sth",self.mix.softmax(-1),early)
        z=F.gelu(F.linear(F.layer_norm(x,(320,)),self.down))
        y=F.linear(z,self.up)
        for d,u in zip(self.extra_down,self.extra_up):
            y=y+F.linear(F.gelu(F.linear(z,d)),u)
        return torch.cat((early,early[-1:]+.05*self.gain.tanh()[:,None,None]*y),0)
