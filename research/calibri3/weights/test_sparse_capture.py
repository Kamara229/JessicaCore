import torch
from torch import nn
from torch.nn import functional as F
from .sparse_capture import SparseEvidence,capture_linear

def run():
    torch.manual_seed(83)
    class Source(nn.Module):
        def __init__(self):
            super().__init__();self.shape=(6,32);self.centroids=nn.Parameter(torch.randn(8,8));self.register_buffer('codes',torch.randint(8,(24,)));self.register_buffer('scales',torch.rand(6)+.5)
        def fields(self):return self.centroids,self.scales
    class Linear(nn.Module):
        def __init__(self,source):super().__init__();self.source=source
        def forward(self,x):
            c,s=self.source.fields();return F.linear(x,c[self.source.codes].reshape(self.source.shape)*s[:,None])
    s=Source();m=Linear(s);m2=Linear(s);ev=SparseEvidence(s,torch.arange(24));dense_grad=torch.zeros(6,32)
    for n in (3,7,4):
        x=torch.randn(n,32);x2=torch.randn(n,32);target=torch.randn(n,6)
        w=(s.centroids[s.codes].reshape(s.shape)*s.scales[:,None]).detach().requires_grad_(True)
        ref=(F.linear(x,w)+.3*F.linear(x2,w)-target).square().mean()/3
        dense_grad+=torch.autograd.grad(ref,w)[0]
        with capture_linear([m,m2],ev) as collect:
            loss=(m(x)+.3*m2(x2)-target).square().mean()/3;collect(loss)
    expected=dense_grad.reshape(24,8)*s.scales.repeat_interleave(4)[:,None]
    torch.testing.assert_close(ev.total,expected,rtol=1e-5,atol=1e-6)
    ix,new,delta=ev.rank(8)
    assert len(ix)>0 and (delta<0).all()
    assert ev.calls==6 and ev.examples==3 and not m._forward_hooks and not m2._forward_hooks
    with torch.no_grad():s.codes[0]=(s.codes[0]+1)%8
    try:ev.rank(8)
    except AssertionError:pass
    else:raise AssertionError('stale evidence accepted')
    print({'graphs':ev.examples,'linear_calls':ev.calls,'sampled_coordinates':24,'ranked':len(ix),'max_gradient_error':float((ev.total-expected).abs().max()),'stale_evidence_rejected':True,'hooks_removed':True})
if __name__=='__main__':run()
