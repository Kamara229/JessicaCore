"""A9.9a: independent bounded role channels, experimental Torch component.

A9.8 found a collapsed shared-content attention. Keep independent role
queries on token features, rather than multiplying tiny legacy arc
differences. Zero output gains preserve the existing network exactly.
No linguistic meaning is assigned to an untrained channel.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

class IndependentRoles(nn.Module):
    def __init__(self,width=320,roles=8,rank=32):
        super().__init__()
        assert width>=rank>=roles
        self.width=width;self.roles=roles;self.rank=rank
        # Deterministic orthogonal low-rank query seeds; no target data.
        n=torch.arange(width,dtype=torch.float64)+.5
        k=torch.arange(1,rank+1,dtype=torch.float64)[:,None]
        basis=(math.sqrt(2./width)*torch.cos(math.pi*k*n/width)).float()
        self.register_buffer('basis',basis)
        self.query=nn.Parameter(torch.eye(roles,rank))
        self.gain=nn.Parameter(torch.zeros(roles))

    def channels(self,features,values,arcs):
        t=features.shape[0]
        assert features.shape==(t,self.width) and values.shape==(t,32) and arcs.shape==(self.roles,t)
        assert t>=2
        keys=F.linear(F.layer_norm(features,(self.width,)),self.basis)
        keys=keys-keys.mean(0)
        # Bound each independent score; avoid normalizing near-zero noise
        # into a strong signal. Legacy arcs contribute only bounded evidence.
        q=F.normalize(self.query,dim=-1,eps=1e-6)
        evidence=keys@q.T
        prior=arcs-arcs.mean(-1,keepdim=True)
        scores=2.*(evidence.T/2.).tanh()+.5*prior.tanh()
        probs=scores.softmax(-1)
        # Center values first to avoid subtracting two large contexts.
        contexts=probs@(values-values.mean(0))
        return probs,contexts-contexts.mean(0)

    def forward(self,features,values,arcs):
        _,context=self.channels(features,values,arcs)
        return self.gain.tanh()@context/self.roles

def self_test():
    m=IndependentRoles().double()
    # Synthetic collapsed arcs and common content, but distinct token keys.
    features=3.*m.basis[:4].clone()
    values=torch.zeros(4,32,dtype=torch.float64)
    values[0,0]=1.;values[1,0]=-1.
    arcs=torch.zeros(8,4,dtype=torch.float64)
    p,c=m.channels(features,values,arcs)
    assert (p-p.mean(0)).norm()>.01
    assert c.norm()>.01
    y=m(features,values,arcs)
    assert torch.equal(y,torch.zeros_like(y))
    y[0].backward()
    assert m.gain.grad.abs().max()>1e-4
    with torch.no_grad():m.gain[0]=1.
    idx=torch.tensor([2,0,3,1])
    y=m(features,values,arcs)
    assert torch.allclose(y,m(features[idx],values[idx],arcs[:,idx]),atol=1e-12,rtol=0.)
    assert torch.equal(m(features,values[:1].expand(4,-1),arcs),torch.zeros_like(y))
    assert torch.isfinite(y).all()
    print('A99_INDEPENDENT_ROLE_SELF_TEST_OK',float(c.norm()))

if __name__=='__main__':self_test()
