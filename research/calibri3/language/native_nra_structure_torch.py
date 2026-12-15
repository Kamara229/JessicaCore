"""Frozen physical NRA structured interface and rank-four growth."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .native_nra_graph_torch import fields

class Structure(nn.Module):
    def __init__(self,v):
        super().__init__()
        self.end=fields(self,v,0,[
            ("norm_w",(320,)),("norm_b",(320,)),("query",(32,320)),("key",(32,320)),("value",(32,320)),
            ("semantic",(32,30)),("role_mix",(8,)),("fuse",(320,32)),
            ("sem_down",(2,16,30)),("sem_up",(2,32,16)),("bind_down",(2,16,32)),("bind_up",(2,320,16)),
            ("core_down",(12,320,4)),("core_up",(12,4,320)),("reason_gate",(8,))])
    def forward(self,h,g,role_contrast=None,independent_roles=None):
        states,minis,memory,arcs=g
        prior=self.role_mix.softmax(-1)@arcs.softmax(-1)
        x=F.layer_norm(h[0],(320,),self.norm_w,self.norm_b)
        q=F.linear(x[-1],self.query);k=F.linear(x,self.key)
        content=k@q/math.sqrt(32)
        score=(content+.5*prior.clamp_min(1e-8).log()).softmax(-1)
        f=torch.cat((states[-1].softmax(-1),minis[-1].sigmoid(),memory[-1]))
        sem=F.linear(f,self.semantic)
        for d,u in zip(self.sem_down,self.sem_up):sem=sem+F.linear(F.gelu(F.linear(f,d)),u)
        values=F.linear(x,self.value)
        mixed=score@values+sem
        if role_contrast is not None:mixed=mixed+role_contrast(values,content,arcs)
        if independent_roles is not None:
            assert role_contrast is None
            mixed=mixed+independent_roles(x,values,arcs)
        z=F.gelu(mixed)
        delta=F.linear(z,self.fuse)
        for d,u in zip(self.bind_down,self.bind_up):delta=delta+F.linear(F.gelu(F.linear(z,d)),u)
        return delta
    def grow(self,h):
        return h+F.gelu(h@self.core_down)@self.core_up
    def relational(self,g):
        states,_,_,arcs=g
        p=states.softmax(-1)
        return states[-1]+self.reason_gate.tanh()@(arcs.softmax(-1)@p-p[-1])
