"""Differentiable full-sequence tail. Only existing FFN codebooks and row
scales are optimized; frozen attention still propagates input gradients."""
import struct
import torch
from torch import nn
from torch.nn import functional as F
from .native_late_weights import Matrix,records,f32
from .native_full_ffn_model import ScaledMatrix
from .native_training_acceleration import multiply

def rms(h,w,eps):
    return (h*torch.rsqrt(h.square().mean(-1,keepdim=True)+eps))*w

def rotary(x,theta):
    t=x.shape[0];a=torch.arange(t,dtype=x.dtype,device=x.device)[:,None]/(theta**(torch.arange(32,dtype=x.dtype,device=x.device)/32))
    c=a.cos()[:,None,:];s=a.sin()[:,None,:]
    u,v=x.split(32,dim=-1)
    return torch.cat((u*c-v*s,v*c+u*s),-1)

class TailLayer(nn.Module):
    def __init__(self,raw,rec,core,legacy,gt,l):
        super().__init__()
        assert 0<=l<12
        self.has_donor=l in (3,9)
        self.first=(l==0)
        off=12+l*(34+640)*4
        ids=struct.unpack_from("<34I",core,off)
        self.ff_ids=ids[16:]
        self.eps,self.theta=struct.unpack_from("<ff",core,4)
        self.register_buffer("norm1",f32(core[off+136:off+136+1280]))
        self.register_buffer("norm2",f32(core[off+136+1280:off+136+2560]))
        for j,i in enumerate(ids[:16]):
            m=Matrix(raw,rec[i]);self.register_buffer("att"+str(j),m.slab(0,m.shape[0]))
        self.ff=nn.ModuleList([ScaledMatrix(raw,rec[i],True) for i in self.ff_ids])
        for m in self.ff:m.forward=multiply.__get__(m,ScaledMatrix)
        self.register_buffer("enc",gt[:10240].reshape(32,320))
        self.register_buffer("dec",gt[10240:20480].reshape(320,32))
        self.register_buffer("gain",gt[20480+l].tanh())
        self.register_buffer("mix",gt[20492+l].sigmoid())
        if self.has_donor:
            # DonorPlan is down[8][320],up[320][8]; second donor at L10.
            k=5120*int(l==9)
            self.register_buffer('donor_down',legacy[k:k+2560].reshape(8,320))
            self.register_buffer('donor_up',legacy[k+2560:k+5120].reshape(320,8))
        offset=2*2*8*320;size=12*48*320
        self.register_buffer("down",legacy[offset+l*48*320:offset+(l+1)*48*320].reshape(48,320))
        self.register_buffer("up",legacy[offset+size+l*48*320:offset+size+(l+1)*48*320].reshape(320,48))
    def attention(self,x,j):
        q,k,v,o=[getattr(self,"att"+str(4*j+i)) for i in range(4)]
        t=x.shape[0]
        q=rotary(F.linear(x,q).reshape(t,5,64),self.theta).transpose(0,1)
        k=rotary(F.linear(x,k).reshape(t,1,64),self.theta).transpose(0,1)
        v=F.linear(x,v).reshape(t,1,64).transpose(0,1)
        s=q@k.transpose(-2,-1)/8.
        mask=torch.ones((t,t),device=x.device,dtype=torch.bool).triu(1)
        z=(s.masked_fill(mask,-torch.inf).softmax(-1)@v).transpose(0,1).reshape(t,320)
        return F.linear(z,o)
    def tunnel(self,h,carry):
        enc=F.linear(F.layer_norm(h,(320,)),self.enc).tanh()
        carry=enc if self.first else self.mix*carry+(1-self.mix)*enc
        return h+self.gain*F.linear(carry,self.dec),carry
    def forward(self,h,carry):
        x=rms(h,self.norm1,self.eps);a,b,c,d=[self.attention(x,j) for j in range(4)]
        h=h+.25*((a+d)+(b+c));x=rms(h,self.norm2,self.eps)
        if hasattr(self,'fused_gate_up'):
            a,b,c,d,e,f=[self.ff[3*j+2](v) for j,v in enumerate(self.fused_gate_up(x))]
        else:
            a,b,c,d,e,f=[self.ff[3*j+2](F.silu(self.ff[3*j](x))*self.ff[3*j+1](x)) for j in range(6)]
        h=h+(((.25*(a+f)+.25*b)+.125*c)+.0625*(d+e))
        if self.has_donor:
            h=h+.5*F.linear(F.linear(F.layer_norm(h,(320,)),self.donor_down).tanh(),self.donor_up)
        h,carry=self.tunnel(h,carry)
        h=h+F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),self.down)),self.up)
        return h,carry
