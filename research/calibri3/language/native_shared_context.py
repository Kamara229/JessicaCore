"""Training-only reuse of differentiable contextual states for both slots.
No cross-update cache: autograd graph is created anew on each call.
Requires LateModel.hidden(slot=0) and its unchanged slot adapter fields.
"""
import torch
from torch.nn import functional as F

def shared_context(late, traces, prefixes, slots):
    if not traces or len(traces)!=len(prefixes) or len(traces)!=len(slots):
        raise ValueError('inconsistent batch')
    unique=[]; lookup={}; reverse=[]
    # Distinct trace objects are never coalesced, even if token IDs match.
    for t,p in zip(traces,prefixes):
        if len(t)!=len(p) or t.ndim!=2 or len(t)<2:
            raise ValueError('bad trace')
        k=(tuple(p),id(t))
        if k not in lookup:
            lookup[k]=len(unique);unique.append(t)
        reverse.append(lookup[k])
    cat=torch.cat(unique,0)
    hidden=late.hidden(cat,torch.zeros(len(cat),dtype=torch.long,device=cat.device))
    states=list(hidden.split([len(t) for t in unique]))
    idx=torch.as_tensor(reverse,dtype=torch.long,device=cat.device)
    last=torch.stack([s[-1] for s in states]).index_select(0,idx)
    second=last+F.linear(F.gelu(F.linear(F.layer_norm(last,(320,)),late.slot_down)),late.slot_up)
    query=torch.where(slots[:,None].bool(),second,last)
    return query,[states[i] for i in reverse]
