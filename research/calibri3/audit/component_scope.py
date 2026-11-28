"""Temporary intervention on three learned output gates and causal projector."""
from contextlib import contextmanager
from itertools import product
import torch

COMPONENTS=("core_growth","structured_NRA3","NPA1_planning")
MASKS=tuple(product((0,1),repeat=3))
FULL=(1,1,1)

@contextmanager
def components(child,mask,projection=True):
    assert mask in MASKS and type(projection) is bool
    projector=child.child
    inner=projector.child
    gates=inner.midlayer_gates
    assert gates.shape==(3,) and projector.projection_enabled is True
    assert not inner.candidate_accepted and inner.output_gate==0
    original=gates.detach().clone()
    original_projection=projector.projection_enabled
    try:
        with torch.no_grad():
            if mask!=FULL:gates.copy_(original*original.new_tensor(mask))
        projector.projection_enabled=projection
        yield
    finally:
        projector.projection_enabled=original_projection
        with torch.no_grad():
            if mask!=FULL:gates.copy_(original)
        assert torch.equal(gates.detach(),original)
        assert projector.projection_enabled is original_projection

def factorial_effects(values):
    """Exact baseline-referenced marginal effects, all 8 masks required."""
    assert set(values)==set(MASKS)
    return {name:sum(values[m]-values[tuple(0 if j==i else b for j,b in enumerate(m))]
                     for m in MASKS if m[i])/4 for i,name in enumerate(COMPONENTS)}

def self_test():
    from torch import nn
    inner=nn.Module();inner.midlayer_gates=nn.Parameter(torch.tensor([.1,-.3,.7]))
    inner.candidate_accepted=False;inner.output_gate=0
    projector=nn.Module();projector.child=inner;projector.projection_enabled=True
    child=nn.Module();child.child=projector
    old=inner.midlayer_gates.detach().clone()
    for mask in MASKS:
        with components(child,mask,False):
            assert torch.equal(inner.midlayer_gates,old*old.new_tensor(mask))
            assert not projector.projection_enabled
        assert torch.equal(inner.midlayer_gates,old) and projector.projection_enabled
    try:
        with components(child,(0,0,0),False):raise RuntimeError("abort")
    except RuntimeError:pass
    assert torch.equal(inner.midlayer_gates,old) and projector.projection_enabled
    assert factorial_effects({m:sum(m) for m in MASKS})==dict.fromkeys(COMPONENTS,1.)
if __name__=="__main__":self_test()
