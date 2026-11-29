"""Shared physical adapter operations, FP16 STE only for active fields."""
import torch
from torch import nn
from torch.nn import functional as F
from .native_late_weights import ste

def field(x):
    return ste(x) if isinstance(x,nn.Parameter) and x.requires_grad else x

def l6(m,h):
    delta=F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),field(m.l6_down))),field(m.l6_up))
    budget=.5*field(m.balance_raw).sigmoid() if hasattr(m,"balance_raw") else m.budget
    limit=budget*h.norm(dim=-1,keepdim=True).clamp_min(1e-6)
    return h+limit/(limit+delta.norm(dim=-1,keepdim=True)+1e-6)*delta

def second(m,h):
    return h+F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),field(m.slot_down))),field(m.slot_up))

def legacy_logits(m,h):
    return .25*F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),field(m.head_down))),field(m.head_up),field(m.head_bias))
