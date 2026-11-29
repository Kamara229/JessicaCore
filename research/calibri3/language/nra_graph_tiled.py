"""Exact inference-only NRA3 graph reduction: bounded query tiles; only last corrected arc row retained."""
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F

@dataclass(frozen=True)
class LastGraph:
    event_state_logits:torch.Tensor
    mini_area_logits:torch.Tensor
    memory_slot_attention:torch.Tensor
    last_arcs:torch.Tensor
    native_valid:torch.Tensor

@torch.no_grad()
def last_graph(m,h,valid,tile=64):
    assert h.ndim==4 and h.shape[0]==1 and h.shape[1]==12 and h.shape[-1]==320
    assert valid.shape==(1,h.shape[2]) and bool(valid.all()) and not h.requires_grad
    assert not m.output_gate and not m.candidate_accepted and not m.activation_allowed
    t=h.shape[2];assert t>=2 and tile>0
    mix=F.softmax(m.layer_router_logits,dim=-1)
    streams=torch.einsum("sl,blth->bsth",mix,h)
    projected=m.shared_hidden_projector(streams)
    flat=projected.permute(0,2,1,3).reshape(1,t,-1)
    base=m.combine_streams(flat)
    q=m.role_query(base);k=m.role_key(base)
    contexts=[];last=None
    weights=F.softmax(m.role_attention_mix,dim=-1)
    # All event states depend on original S91 relations, so compute every row
    # with all keys. No approximation, no causal mask added to old semantics.
    for start in range(0,t,tile):
        stop=min(start+tile,t)
        arcs=torch.einsum("bti,rij,bsj->brts",q[:,start:stop],m.role_bilinear,k)/math.sqrt(16)
        relation=torch.einsum("brts,bsc->brtc",F.softmax(arcs.float(),dim=-1).to(base.dtype),base)
        contexts.append(torch.einsum("r,brtc->btc",weights,relation))
        if stop==t:last=arcs[:,:,-1,:].clone()
    assert last is not None
    role_context=torch.cat(contexts,dim=1)
    memory_logits=torch.einsum("btc,mc->btm",m.memory_query(base),m.event_memory_slots)/math.sqrt(32)
    memory=F.softmax(memory_logits,dim=-1)
    joint=torch.cat((base,role_context,torch.einsum("btm,mc->btc",memory,m.event_memory_slots)),dim=-1)
    states=m.event_state_head(joint)
    minis=torch.stack([head(joint).squeeze(-1) for head in m.mini_areas.values()],dim=-1)
    morph=F.gelu(m.morphology_fuse(flat))
    minis=minis+m.morph_to_nra2_miniareas(morph)
    mq=m.morph_role_q(morph[:,-1:]);mk=m.morph_role_k(morph)
    distance=(torch.arange(t,device=h.device)-(t-1)).clamp(-16,16)+16
    def pair(q,k,bilinear,dim):
        return (torch.einsum("bti,rij,bsj->brts",q,bilinear,k)/math.sqrt(dim))[:,:,0,:]
    new=pair(mq,mk,m.morph_role_bilinear,12)+m.source_relative_distance(distance).T[None]
    last=last+torch.tanh(m.morph_role_scale)[None,:,None]*new
    mp=torch.cat([head(morph).float().softmax(-1) for head in (m.morph_upos,m.morph_case,m.morph_number,m.morph_voice)],dim=-1)
    residual=pair(mp[:,-1:],mp,m.role_morph_affinity,32)
    last=last+torch.tanh(m.role_morph_affinity_gate)[None,:,None]*residual
    feat=torch.cat((flat,mp),dim=-1)
    structural=pair(m.structural_predicate_query(feat[:,-1:]),m.structural_argument_key(feat),m.structural_role_bilinear,32)
    structural=structural+m.structural_native_BPE_distance(distance).T[None]
    last=last+torch.tanh(m.structural_trust_gate)[None,:,None]*torch.tanh(F.log_softmax(structural.float(),-1)-F.log_softmax(last.float(),-1))
    assert last.shape==(1,8,t) and all(torch.isfinite(x).all() for x in (last,states,minis,memory))
    return LastGraph(states,minis,memory,last,valid)
