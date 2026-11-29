"""Training-only parallel full causal sequences, right padding never reaches
a real query. Flatten the B*T dimension for compact FFN gradient reductions."""
import torch
from torch.nn import functional as F
from .native_tail_layer import rms,rotary
from .native_six_tail_model import SixTailModel

def linear(m,x):
    return m(x.reshape(-1,x.shape[-1])).reshape(*x.shape[:-1],-1)

def attention(l,x,j,mask):
    q,k,v,o=[getattr(l,"att"+str(4*j+i)) for i in range(4)]
    b,t,_=x.shape
    # RoPE treats each sample's positions independently.
    def rot(z,n):
        z=z.reshape(b,t,n,64).transpose(0,1).reshape(t,b*n,64)
        return rotary(z,l.theta).reshape(t,b,n,64).permute(1,2,0,3)
    q=rot(F.linear(x,q),5);k=rot(F.linear(x,k),1)
    v=F.linear(x,v).reshape(b,t,1,64).transpose(1,2)
    a=(q@k.transpose(-2,-1)/8.).masked_fill(mask,-torch.inf).softmax(-1)
    z=(a@v).transpose(1,2).reshape(b,t,320)
    return F.linear(z,o)

def layer(l,h,carry,mask):
    x=rms(h,l.norm1,l.eps);a,b,c,d=[attention(l,x,j,mask) for j in range(4)]
    h=h+.25*((a+d)+(b+c));x=rms(h,l.norm2,l.eps)
    a,b,c,d,e,f=[linear(l.ff[3*j+2],F.silu(linear(l.ff[3*j],x))*linear(l.ff[3*j+1],x)) for j in range(6)]
    h=h+(((.25*(a+f)+.25*b)+.125*c)+.0625*(d+e))
    if l.has_donor:
        h=h+.5*F.linear(F.linear(F.layer_norm(h,(320,)),l.donor_down).tanh(),l.donor_up)
    enc=F.linear(F.layer_norm(h,(320,)),l.enc).tanh()
    carry=enc if l.first else l.mix*carry+(1-l.mix)*enc
    h=h+l.gain*F.linear(carry,l.dec)
    h=h+F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),l.down)),l.up)
    return h,carry

class SixBatchModel(SixTailModel):
    def __init__(self,plans,recipe,active):
        super().__init__(plans,recipe,active)
        for p in self.readout.heads.parameters():p.requires_grad_(True)
    def language(self,h,c):
        x,z=self(h,c)
        delta=torch.cat([head(x[s:s+1]) for s,head in enumerate(self.readout.heads)],0)
        return z.index_add(1,self.readout.active_ids,delta)
    def batch_base(self,states):
        lengths=torch.tensor([a.shape[0] for a,c in states],device=states[0][0].device)
        h=torch.nn.utils.rnn.pad_sequence([a for a,c in states],batch_first=True)
        carry=torch.nn.utils.rnn.pad_sequence([c for a,c in states],batch_first=True)
        mask=torch.ones((h.shape[1],h.shape[1]),device=h.device,dtype=torch.bool).triu(1)
        for l in self.layers:h,carry=layer(l,h,carry,mask)
        h=h[torch.arange(len(states),device=h.device),lengths-1]
        h=rms(h,self.readout.final_norm,self.readout.eps)
        second=h+F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),self.readout.slot_down)),self.readout.slot_up)
        z=torch.stack((self.readout.base(h),self.readout.base(second)),1)
        return h,second,z
    def batch_language(self,states):
        h,s,z=self.batch_base(states)
        a=self.readout.heads[0](h);b=self.readout.heads[1](s)
        return z.index_add(2,self.readout.active_ids,torch.stack((a,b),1))
