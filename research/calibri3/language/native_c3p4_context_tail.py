"""Full-prefix late boundary and contextual readout for six L12 down matrices."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from .native_shared_context import shared_context

@torch.no_grad()
def prepare_l12_trace(l11,l12,h,carry):
    assert h.ndim==2 and h.shape[1]==320 and carry.shape==(len(h),32)
    assert not l12.has_donor and not l12.first
    assert not any(p.requires_grad for p in l11.parameters())
    assert not any(p.requires_grad for j in range(6) for m in (l12.ff[3*j],l12.ff[3*j+1]) for p in m.parameters())
    h,carry=l11(h,carry)
    def rms(x,w):return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+l12.eps)*w
    x=rms(h,l12.norm1)
    a,b,c,d=[l12.attention(x,j) for j in range(4)]
    h=h+.25*((a+d)+(b+c));x=rms(h,l12.norm2)
    gates=[F.silu(l12.ff[3*j](x))*l12.ff[3*j+1](x) for j in range(6)]
    trace=torch.cat((h,*gates,carry),-1)
    assert trace.shape==(len(h),320+6*1536+32) and torch.isfinite(trace).all()
    return trace

class ContextualLate(nn.Module):
    def __init__(self,late,warm,pointer,shared=False):
        super().__init__();self.late=late;self.warm=warm;self.pointer=pointer;self.shared=shared
        assert not any(p.requires_grad for p in warm.parameters())
    def forward(self,traces,prefixes,slots):
        lengths=[len(t) for t in traces];device=traces[0].device
        assert len(prefixes)==len(traces)==len(slots)
        assert all(len(p)==n for p,n in zip(prefixes,lengths))
        if self.shared:
            query,seq=shared_context(self.late,traces,prefixes,slots)
        else:
            cat=torch.cat(traces,0)
            states=self.late.hidden(cat,torch.zeros(len(cat),dtype=torch.long,device=device))
            seq=list(states.split(lengths))
            last=torch.stack([t[-1] for t in traces]);query=self.late.hidden(last,slots)
        context=pad_sequence(seq,batch_first=True)
        z=self.late.base(query)
        a,b=[head(query) for head in self.warm.heads]
        z=z.index_add(1,self.warm.ids,torch.where(slots[:,None].bool(),b,a))
        ids=pad_sequence([torch.as_tensor(p,dtype=torch.long,device=device) for p in prefixes],batch_first=True)
        valid=torch.arange(ids.shape[1],device=device)[None,:]<torch.tensor(lengths,device=device)[:,None]
        out=torch.zeros_like(z)
        for s in (0,1):
            ix=torch.where(slots==s)[0]
            if ix.numel():out=out.index_copy(0,ix,self.pointer(z[ix],query[ix],context[ix],ids[ix],valid[ix],s))
        return out,query,seq
