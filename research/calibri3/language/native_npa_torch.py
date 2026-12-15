"""Frozen exact NPA1 three-step recurrent planner."""
import torch
from torch import nn
from torch.nn import functional as F
from .native_nra_graph_torch import fields

class Planner(nn.Module):
    def __init__(self,v,offset):
        super().__init__()
        self.end=fields(self,v,offset,[
            ("input_w",(32,670)),("input_b",(32,)),("extra_down",(2,16,670)),("extra_up",(2,32,16)),
            ("gru_ih",(96,32)),("gru_hh",(96,32)),("gru_bi",(96,)),("gru_bh",(96,)),
            ("action_w",(4,32)),("action_b",(4,)),("action_m",(4,32,32)),("norm_w",(32,)),("norm_b",(32,)),
            ("event_w",(6,32)),("event_b",(6,)),("next_w",(320,32))])
    def forward(self,h,g):
        states,minis,memory,arcs=g
        mixed=h.mean(0)
        w=arcs.softmax(-1);w=w/w.sum(-1,keepdim=True).clamp_min(1e-9)
        f=torch.cat((mixed[-1],(w@mixed).mean(0),states[-1].softmax(-1),minis[-1].sigmoid(),memory[-1]))
        emb=F.linear(f,self.input_w,self.input_b)
        for d,u in zip(self.extra_down,self.extra_up):emb=emb+F.linear(F.gelu(F.linear(f,d)),u)
        gi=F.linear(F.gelu(emb),self.gru_ih,self.gru_bi);state=gi.new_zeros(32)
        actions=[];trace=[]
        for _ in range(3):
            gh=F.linear(state,self.gru_hh,self.gru_bh)
            r=(gi[:32]+gh[:32]).sigmoid();z=(gi[32:64]+gh[32:64]).sigmoid()
            n=(gi[64:]+r*gh[64:]).tanh()
            proposed=(1-z)*n+z*state
            choice=F.linear(proposed,self.action_w,self.action_b);actions.append(choice)
            mix=choice.softmax(-1)@torch.einsum("aij,j->ai",self.action_m,proposed)
            state=F.layer_norm(proposed+.2*mix.tanh(),(32,),self.norm_w,self.norm_b);trace.append(state)
        return F.linear(state,self.next_w),torch.stack(actions),torch.stack(trace),F.linear(state,self.event_w,self.event_b)
