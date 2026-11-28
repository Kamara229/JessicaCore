"""Synthetic CPU proof only, not a whole-model experiment."""
import torch
from .discrete import propose,trial_codes
from torch.nn import functional as F

def run():
    torch.manual_seed(20261128)
    n,o,g,k=12,8,5,8
    x=torch.randn(n,g*8);c=torch.randn(k,8);s=torch.rand(o)+.5
    codes=torch.randint(k,(o,g));target_codes=codes.clone();target_codes[2,3]=(codes[2,3]+1)%k
    def linear(q):return F.linear(x,c[q].reshape(o,-1)*s[:,None])
    target=linear(target_codes);y=linear(codes).detach().requires_grad_(True)
    loss=(y-target).square().mean();dy,=torch.autograd.grad(loss,y)
    idx,val,pred=propose(x,dy,c,s,codes,torch.arange(o*g),o*g)
    assert len(idx)>0
    for i,v,p in zip(idx,val,pred):
        alt=codes.clone();alt.view(-1)[i]=v
        exact=((linear(alt)-y.detach())*dy).sum()
        torch.testing.assert_close(p,exact,rtol=1e-5,atol=1e-6)
    class Source:
        def __init__(self):self.codes=codes;self.centroids=c;self.clears=0
        def clear(self):self.clears+=1
    src=Source();v0=codes._version
    accepted=0
    for i,v in zip(idx,val):
        with trial_codes(src,i.reshape(1),v.reshape(1),lambda:None) as txn:
            if (linear(codes)-target).square().mean()<loss.detach():txn['commit']=True;accepted+=1
        if accepted:break
    assert accepted==1 and codes._version>v0
    after=float((linear(codes)-target).square().mean())
    kept=codes.clone()
    with trial_codes(src,torch.tensor([0]),((codes.view(-1)[0]+1)%k).reshape(1),lambda:None):pass
    assert torch.equal(codes,kept)
    try:
        with trial_codes(src,torch.tensor([0]),((codes.view(-1)[0]+1)%k).reshape(1),lambda:None) as txn:
            txn['commit']=True;raise RuntimeError('abort')
    except RuntimeError:pass
    assert torch.equal(codes,kept)
    print({'ranked':len(idx),'accepted':accepted,'before':float(loss.detach()),'after':after,'rollback':True,'exception_rollback':True,'version_invalidation':True})
if __name__=='__main__':run()
