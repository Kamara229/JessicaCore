"""Physical exporter and reference for the native structured/NPA1 increment."""
from types import SimpleNamespace
import torch
from .nra_graph_tiled import last_graph
from .nra_runtime import structured_last,components

@torch.no_grad()
def export_joint(st,mid,path):
    u=mid.shadow.unified;s=u.structured_interface;p=u.planning_action_area
    banks=[st[0].model.g03_expanded_regions,st[0].model.g05_expanded_regions]
    fields=[]
    def add(w,shape):
        assert tuple(w.shape)==shape,(tuple(w.shape),shape)
        assert torch.isfinite(w).all()
        fields.append(w)
    def linear(m,ni,no,bias=False):
        add(m.weight,(no,ni))
        if bias:add(m.bias,(no,))
        else:assert m.bias is None
    def extras(name,ni,no,layer):
        assert len(layer._forward_hooks)==2
        for bank in banks:add(bank[name].down.weight,(16,ni))
        for bank in banks:add(bank[name].up.weight,(no,16))
    add(s.norm.weight,(320,));add(s.norm.bias,(320,))
    assert s.norm.eps==1e-5 and p.state_norm.eps==1e-5
    for m in (s.query,s.key,s.value):linear(m,320,32)
    linear(s.semantic,30,32);add(s.role_mix,(8,));linear(s.fuse,32,320)
    extras("semantic",30,32,s.semantic);extras("binding",32,320,s.fuse)
    add(u.core_growth.down,(12,320,4));add(u.core_growth.up,(12,4,320));add(u.reasoning_role_gate,(8,))
    linear(p.input_projection,670,32,True);extras("planning",670,32,p.input_projection)
    for w,shape in ((p.state_update.weight_ih,(96,32)),(p.state_update.weight_hh,(96,32)),(p.state_update.bias_ih,(96,)),(p.state_update.bias_hh,(96,))):add(w,shape)
    linear(p.action_selector,32,4,True);add(p.internal_action_matrices,(4,32,32))
    add(p.state_norm.weight,(32,));add(p.state_norm.bias,(32,))
    linear(p.pred_next_event,32,6,True);linear(u.next_state_projector,32,320)
    add(mid.midlayer_gates,(3,))
    with path.open("wb") as f:
        for w in fields:f.write(w.detach().cpu().numpy().astype("<f4").tobytes())
    return path.stat().st_size

@torch.no_grad()
def joint_reference(mid,h,valid):
    u=mid.shadow.unified
    # Independently compare the original, non-tiled component computation.
    original=mid.delta_components(h,contextual=True)
    tiled=components(mid,h,contextual=True)
    error=float((original-tiled).abs().max())
    assert error<.002,error
    old=last_graph(u.nra3_neural_weights,h,valid)
    adapted=structured_last(u.structured_interface,h[:,0],old)
    grown=u.core_growth(torch.cat((adapted.unsqueeze(1),h[:,1:]),dim=1))
    g=last_graph(u.nra3_neural_weights,grown,valid)
    graph=SimpleNamespace(role_arc_logits=g.last_arcs.unsqueeze(2).expand(-1,-1,h.shape[2],-1),event_state_logits=g.event_state_logits,mini_area_logits=g.mini_area_logits,memory_slot_attention=g.memory_slot_attention)
    plan=u.planning_action_area(grown,graph,valid)
    delta=torch.einsum("bnh,n->bh",original,mid.midlayer_gates.tanh())
    return [original,delta,plan.action_logits,plan.state_trace,plan.next_event_logits],error
