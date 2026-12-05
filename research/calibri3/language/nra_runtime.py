"""Compose exact last-row NRA3 runtime on the original physical parameters.
No new learned weights, no change in old graph training ABI."""
from contextlib import contextmanager
from types import MethodType
from types import SimpleNamespace
import math
import torch
from torch.nn import functional as F
from .nra_graph_tiled import last_graph

def structured_last(m,h,g):
    # S119i uses the last query and all keys; old prefix unchanged.
    norm=m.norm(h)
    v=m.value(norm)
    q=m.query(norm[:,-1]).unsqueeze(1)
    k=m.key(norm)
    pair=(q*k).sum(-1)/math.sqrt(q.shape[-1])
    attention=g.last_arcs.float().softmax(-1)
    prior=torch.einsum("r,brt->bt",m.role_mix.softmax(-1),attention)
    weights=(pair+.5*prior.clamp_min(1e-8).log()).softmax(-1)
    context=torch.einsum("bt,btd->bd",weights,v).unsqueeze(1)
    features=torch.cat((g.event_state_logits[:,-1].float().softmax(-1),
        g.mini_area_logits[:,-1].float().sigmoid(),g.memory_slot_attention[:,-1].float()),dim=-1)
    delta=m.fuse(F.gelu(context+m.semantic(features).unsqueeze(1)))
    out=h.clone();out[:,-1]+=delta[:,0]
    return out

@torch.no_grad()
def components(mid,h,*,contextual,tile=64):
    assert contextual is True and h.shape[0]==1 and h.shape[1]==12
    assert not mid.output_gate and not mid.candidate_accepted and not mid.activation_allowed
    u=mid.shadow.unified
    valid=torch.ones((1,h.shape[2]),dtype=torch.bool,device=h.device)
    old=last_graph(u.nra3_neural_weights,h,valid,tile)
    adapted=structured_last(u.structured_interface,h[:,0],old)
    structure_delta=adapted[:,-1]-h[:,0,-1]
    del old
    enhanced=torch.cat((adapted.unsqueeze(1),h[:,1:]),dim=1)
    grown=u.core_growth(enhanced)
    del enhanced
    g=last_graph(u.nra3_neural_weights,grown,valid,tile)
    probs=g.event_state_logits.softmax(-1)
    relation=torch.einsum("brs,bsc->brc",g.last_arcs.softmax(-1),probs)
    rel=g.event_state_logits[:,-1]+torch.einsum("r,brc->bc",u.reasoning_role_gate.tanh(),relation-probs[:,-1,None,:])
    # Original NPA1 reads only last arc row; expanded view is nonallocating.
    # Scope this view to the original planner only, never expose as a full graph.
    graph=SimpleNamespace(role_arc_logits=g.last_arcs.unsqueeze(2).expand(-1,-1,h.shape[2],-1),
             event_state_logits=g.event_state_logits,mini_area_logits=g.mini_area_logits,
             memory_slot_attention=g.memory_slot_attention)
    plan=u.planning_action_area(grown,graph,valid)
    planned=u.next_state_projector(plan.state_trace[:,-1])
    core_delta=u.core_growth(h[:,:,-1:])[:,-1,-1]-h[:,-1,-1]
    return torch.stack([core_delta,structure_delta+.01*F.pad(rel,(0,314)),planned],dim=1)

@contextmanager
def tiled_nra(st,tile=64):
    mid=st[5].child.child
    original=mid.delta_components
    def forward(self,h,*,contextual):
        return components(self,h,contextual=contextual,tile=tile)
    mid.delta_components=MethodType(forward,mid)
    try:yield
    finally:mid.delta_components=original
