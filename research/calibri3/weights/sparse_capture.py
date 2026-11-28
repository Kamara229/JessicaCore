"""Bounded sparse gradient evidence from actual linear outputs, no dense dW."""
from contextlib import contextmanager
import torch

class SparseEvidence:
    def __init__(self,source,coordinates,width=8):
        o,i=source.shape
        assert i%8==0 and width in (8,16,32) and width<=len(source.centroids)
        assert coordinates.ndim==1 and coordinates.dtype==torch.long
        assert 0<len(coordinates)<=1024 and len(coordinates)==len(coordinates.unique())
        assert int(coordinates.min())>=0 and int(coordinates.max())<o*(i//8)
        self.source=source;self.coordinates=coordinates.clone();self.width=width
        self.g=i//8;self.o=o
        self.r=coordinates//self.g;self.j=coordinates%self.g
        self.total=torch.zeros((len(coordinates),8),device=coordinates.device)
        self.calls=0;self.examples=0
        self.codes=source.codes.detach().clone()
        c,s=source.fields();self.centers=c[:width].detach().clone();self.scales=s.detach().clone()
        assert int(self.codes.min())>=0 and int(self.codes.max())<width
    def check_unchanged(self):
        c,s=self.source.fields()
        assert torch.equal(self.source.codes,self.codes)
        assert torch.equal(c[:self.width].detach(),self.centers) and torch.equal(s.detach(),self.scales)
    def add(self,x,dy):
        assert x.shape[:-1]==dy.shape[:-1] and x.shape[-1]==self.g*8 and dy.shape[-1]==self.o
        x=x.detach().float().reshape(-1,self.g,8);dy=dy.detach().float().reshape(-1,self.o)
        # Chunk over sampled coordinates so no O x I gradient is allocated.
        for a in range(0,len(self.r),128):
            b=min(a+128,len(self.r));r=self.r[a:b];j=self.j[a:b]
            self.total[a:b]+=torch.einsum('nc,ncd->cd',dy[:,r],x[:,j,:])*self.scales[r,None]
        self.calls+=1
    def rank(self,budget):
        self.check_unchanged()
        assert self.examples>0 and 0<budget<=len(self.coordinates)
        score=self.total@self.centers.float().T
        current=self.codes.reshape(-1)[self.coordinates]
        delta=score-score.gather(1,current[:,None]);delta.scatter_(1,current[:,None],float('inf'))
        best,new=delta.min(1);v,ix=best.topk(budget,largest=False)
        keep=torch.isfinite(v)&(v<0);ix=ix[keep]
        return self.coordinates[ix],new[ix],v[keep]

@contextmanager
def capture_linear(modules,evidence):
    """Call collect(loss) once per graph, before any parameter or code mutation."""
    pending=[];handles=[]
    def hook(module,args,out):
        assert module.source is evidence.source
        assert out.requires_grad and isinstance(args[0],torch.Tensor)
        pending.append((args[0].detach(),out))
    def collect(loss):
        assert pending and loss.ndim==0
        evidence.check_unchanged()
        grads=torch.autograd.grad(loss,[y for _,y in pending],allow_unused=True)
        for (x,_),dy in zip(pending,grads):
            if dy is not None:evidence.add(x,dy)
        evidence.examples+=1;pending.clear()
    try:
        for m in modules:handles.append(m.register_forward_hook(hook))
        yield collect
        assert not pending,'unconsumed captured graph'
    finally:
        pending.clear()
        for h in handles:h.remove()
