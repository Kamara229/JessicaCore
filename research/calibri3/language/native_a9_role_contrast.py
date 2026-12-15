"""A9.1: role-separated NRA3 readout, experimental differentiable component.

The existing structured readout mixes all eight arcs into one token prior
before attention. Retain the individual role contexts and learn a signed
contrast before the existing 32-dimensional fusion. Zero initialization
is an exact identity; no role index is assumed to be subject or object.
All features come from the input prefix, never from target tokens.
"""
import math
import torch
from torch import nn

class RoleContrast(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(8))

    def forward(self, values, content_scores, arcs):
        # values [t,32], content_scores [t], arcs [8,t].
        assert values.ndim == 2 and values.shape[1] == 32
        t = values.shape[0]
        assert t >= 2 and content_scores.shape == (t,) and arcs.shape == (8,t)
        # Match the existing per-token attention prior coefficient.
        scores = content_scores[None,:] + .5 * arcs.log_softmax(-1)
        contexts = scores.softmax(-1) @ values
        # The signed coefficients sum to zero. A common role context
        # cancels, preserving only differences between roles.
        weights = self.logits.tanh()
        weights = (weights - weights.mean()) / 8.
        return weights @ contexts

def self_test():
    m = RoleContrast().double()
    values = torch.zeros(3,32,dtype=torch.float64)
    values[0,0], values[1,0] = 1., -1.
    scores = torch.zeros(3,dtype=torch.float64)
    arcs = torch.zeros(8,3,dtype=torch.float64)
    arcs[0,0], arcs[1,1] = 12., 12.
    assert torch.equal(m(values,scores,arcs),torch.zeros(32,dtype=torch.float64))
    m(values,scores,arcs)[0].backward()
    assert m.logits.grad[0] > 0 and m.logits.grad[1] < 0
    with torch.no_grad():
        m.logits[0],m.logits[1] = 1.,-1.
    out = m(values,scores,arcs)
    swap = arcs.clone()
    swap[[0,1]] = arcs[[1,0]]
    assert out[0] > .1
    assert torch.allclose(out,-m(values,scores,swap),atol=1e-12,rtol=0.)
    assert torch.allclose(m(values,scores,arcs[0:1].expand(8,-1)),torch.zeros_like(out),atol=1e-12,rtol=0.)
    idx=torch.tensor([2,0,1])
    assert torch.allclose(out,m(values[idx],scores[idx],arcs[:,idx]),atol=1e-12,rtol=0.)
    assert torch.isfinite(out).all()
    print("A9_ROLE_CONTRAST_SELF_TEST_OK")

if __name__ == "__main__":
    self_test()
