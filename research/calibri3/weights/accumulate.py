"""Sparse gradients across TRAIN prefixes; no dense matrix gradient."""
import torch

class SparseGradient:
    def __init__(self,source,coordinates,width=8,token_chunk=32):
        self.source=source;self.width=width;self.token_chunk=token_chunk
        o,i=source.shape
        assert i%8==0 and 0<token_chunk and width in (8,16,32)
        self.o,self.g=o,i//8
        self.coords=coordinates.to(device=source.codes.device,dtype=torch.long).clone()
        assert self.coords.ndim==1 and self.coords.numel()>0
        assert self.coords.unique().numel()==self.coords.numel()
        assert int(self.coords.min())>=0 and int(self.coords.max())<o*self.g
        self.r=self.coords//self.g;self.j=self.coords%self.g
        self.stamp=self._stamp()
        c,s=source.fields()
        assert width<=len(c) and int(source.codes.min())>=0 and int(source.codes.max())<width
        self.centers=c[:width].detach().float().clone();self.scales=s.detach().float().clone()
        self.current=source.codes.reshape(o,self.g)[self.r,self.j].clone()
        self.grad=torch.zeros((len(self.coords),8),device=self.coords.device)
        self.calls=0;self.tokens=0
    def _stamp(self):
        return tuple((id(t),t.data_ptr(),t._version) for t in (self.source.codes,self.source.centroids,self.source.base_scales,self.source.log_scales))
    def _check(self):
        if self._stamp()!=self.stamp:raise RuntimeError('source changed during sparse gradient collection')
    @torch.no_grad()
    def add(self,x,dy):
        self._check()
        assert x.shape[:-1]==dy.shape[:-1] and x.shape[-1]==self.g*8 and dy.shape[-1]==self.o
        x=x.detach().float().reshape(-1,self.g,8);dy=dy.detach().float().reshape(-1,self.o)
        for i in range(0,len(x),self.token_chunk):
            a=x[i:i+self.token_chunk, self.j,:];b=dy[i:i+self.token_chunk,self.r]
            self.grad+=torch.einsum('tc,tcd->cd',b,a)*self.scales[self.r,None]
        self.calls+=1;self.tokens+=len(x)
    @torch.no_grad()
    def rank(self,budget):
        self._check()
        assert self.calls>0 and 0<budget<=len(self.coords) and torch.isfinite(self.grad).all()
        scores=self.grad@self.centers.T
        delta=scores-scores.gather(1,self.current[:,None])
        delta.scatter_(1,self.current[:,None],float('inf'))
        best,choice=delta.min(1)
        values,ix=best.topk(budget,largest=False)
        keep=torch.isfinite(values)&(values<0);ix=ix[keep]
        return self.coords[ix],choice[ix],values[keep]

class CaptureOperator:
    """Wrap only the target compact source, consume once per causal loss."""
    def __init__(self,accumulator,operator):
        self.acc=accumulator;self.operator=operator;self.pending=[]
    def __call__(self,x,source):
        y=self.operator(x,source)
        if source is self.acc.source:
            # A frozen source can receive an output gradient even when its
            # upstream activations do not require grad.
            if not y.requires_grad:y.requires_grad_(True)
            self.pending.append((x.detach(),y))
        return y
    def consume(self,loss):
        pending=self.pending;self.pending=[]
        assert pending and loss.ndim==0 and loss.requires_grad
        gradients=torch.autograd.grad(loss,tuple(y for _,y in pending),allow_unused=True)
        used=0
        for (x,_),dy in zip(pending,gradients):
            if dy is not None:self.acc.add(x,dy);used+=1
        assert used>0,'target source disconnected from TRAIN loss'
        return used
