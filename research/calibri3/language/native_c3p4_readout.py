"""Frozen differentiable C3P4 readout; full vocabulary and live causal states."""
import struct
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class C3P4Readout(nn.Module):
    def __init__(self,raw):
        super().__init__()
        magic,self.vocab=struct.unpack_from('<4sI',raw)
        assert magic==b'C3P4'
        off=8
        def take(name,shape):
            nonlocal off
            n=int(np.prod(shape))
            a=np.frombuffer(raw,dtype='<f2',count=n,offset=off).astype(np.float32).reshape(shape)
            assert np.isfinite(a).all()
            self.register_buffer(name,torch.from_numpy(a));off+=2*n
        for s in (0,1):
            for name,shape in [('q',(32,320)),('k',(32,320)),('g',(1,320)),('b',(1,))]:
                take(f'{name}{s}',shape)
        n,=struct.unpack_from('<I',raw,off);off+=4
        assert 0<n<=4096
        for name in ('rq','rk','rv'):take(name,(32,320))
        ids=[];rows=[];bias=[]
        for _ in range(n):
            k,=struct.unpack_from('<H',raw,off);off+=2
            a=np.frombuffer(raw,dtype='<f2',count=33,offset=off).astype(np.float32);off+=66
            assert k<self.vocab and (not ids or k>ids[-1]) and np.isfinite(a).all()
            ids.append(k);rows.append(a[:32]);bias.append(a[32])
        assert off==len(raw)
        self.register_buffer('rids',torch.tensor(ids,dtype=torch.long))
        self.register_buffer('rup',torch.from_numpy(np.array(rows)))
        self.register_buffer('rb',torch.tensor(bias,dtype=torch.float32))
    def forward(self,logits,hidden,context,ids,valid,slot):
        assert slot in (0,1) and logits.shape==(len(hidden),self.vocab)
        assert hidden.shape==(len(hidden),320) and context.shape==(*ids.shape,320)
        counts=valid.sum(1)
        assert bool(valid.any(1).all()) and bool(((ids>=0)&(ids<self.vocab)).all())
        assert torch.equal(valid,torch.arange(ids.shape[1],device=ids.device)[None,:]<counts[:,None])
        ctx=F.layer_norm(context,(320,));x=F.layer_norm(hidden,(320,))
        q=F.linear(x,getattr(self,f'q{slot}'));key=F.linear(ctx,getattr(self,f'k{slot}'))
        att=((key*q[:,None]).sum(-1)/32**.5).masked_fill(~valid,-torch.inf).softmax(-1)
        gate=F.linear(x,getattr(self,f'g{slot}'),getattr(self,f'b{slot}')).clamp(-20,20)
        mass=torch.zeros_like(logits).scatter_add(1,ids,att)
        branch=(logits.logsumexp(-1,keepdim=True)+gate+mass.clamp_min(torch.finfo(mass.dtype).tiny).log()).masked_fill(mass==0,-torch.inf)
        z=torch.logaddexp(logits,branch)
        if slot==1:
            clean=ctx.masked_fill(~valid[:,:,None],0.)
            mean=clean.sum(1)/counts[:,None]
            query=F.linear(ctx[torch.arange(len(ctx),device=ctx.device),counts-1]-mean,self.rq)
            a=((F.linear(ctx,self.rk)*query[:,None]).sum(-1)/32**.5).masked_fill(~valid,-torch.inf).softmax(-1)
            pool=(a[:,:,None]*clean).sum(1)-mean
            z=z.index_add(1,self.rids,F.linear(torch.tanh(F.linear(pool,self.rv)+query),self.rup,self.rb))
        return z
