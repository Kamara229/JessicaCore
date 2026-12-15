"""Physical joint NRA/NPA path; exact graph recomputation, no detach."""
import torch
from torch import nn
from .native_late_weights import f32
from .native_nra_graph_torch import Graph
from .native_nra_structure_torch import Structure
from .native_npa_torch import Planner

class Joint(nn.Module):
    def __init__(self,plans):
        super().__init__()
        self.graph=Graph(plans[5])
        v=f32(plans[6].read_bytes())
        self.structure=Structure(v);self.planner=Planner(v,self.structure.end)
        assert self.planner.end+3==v.numel()
        self.register_buffer("gates",v[-3:])
        self.register_buffer("budget",.5*f32(plans[7].read_bytes())[0].sigmoid())
    def forward(self,projected,early_last,role_contrast=None,*,independent_roles=None):
        g=self.graph(projected);delta=self.structure(projected,g,role_contrast,independent_roles)
        first=projected[0,-1];last=projected[-1,-1]
        # Native structured delta is measured after the actual addition.
        changed=first+delta;delta=changed-first
        h0=torch.cat((projected[0,:-1],changed[None,:]),0)
        h=torch.cat((h0[None,:,:],projected[1:]),0)
        h=self.structure.grow(h)
        growth=h[-1,-1]-last
        g2=self.graph(h)
        rel=self.structure.relational(g2)
        structured=delta+torch.cat((.01*rel,delta.new_zeros(314)))
        planned,actions,trace,event=self.planner(h,g2)
        components=torch.stack((growth,structured,planned))
        raw=self.gates.tanh()@components
        budget=.5*self.balance_logit[0].sigmoid() if hasattr(self,'balance_logit') else self.budget
        lim=budget*early_last[-1].norm().clamp_min(1e-6)
        applied=lim/(lim+raw.norm()+1e-6)*raw
        boundary=torch.cat((early_last[:-1],(early_last[-1]+applied)[None,:]),0)
        return boundary,raw,applied,g,g2,components,actions,trace,event
