"""Read the physical C3PK representation. Only selected centroid fields are trainable.
No full reconstructed dense matrix or dense FP32 master is retained."""
import struct
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..weights.compact import compact_linear

def f32(buf):
    return torch.from_numpy(np.frombuffer(buf,dtype="<f4").copy())
def f16(buf):
    return torch.from_numpy(np.frombuffer(buf,dtype="<f2").astype(np.float32))
def ste(p):
    return p+(p.half().float()-p).detach()

class Matrix(nn.Module):
    def __init__(self,raw,record,trainable=False):
        super().__init__()
        o,i,b,start,cent,scale,end=record
        self.shape=(o,i);self.center_offset=cent
        groups=o*(i//8);pos=np.arange(groups,dtype=np.int64)*b
        packed=np.frombuffer(raw[start:cent],dtype=np.uint8).astype(np.uint16)
        padded=np.append(packed,0).astype(np.uint16)
        byte=pos>>3
        idx=((padded[byte]|(padded[byte+1]<<8))>>(pos&7))&((1<<b)-1)
        self.register_buffer("codes",torch.from_numpy(idx.astype(np.int64)).reshape(o,i//8))
        self.centers=nn.Parameter(f16(raw[cent:scale]).reshape(1<<b,8),requires_grad=trainable)
        self.register_buffer("scales",f16(raw[scale:end]))
    def forward(self,x):
        return compact_linear(x,ste(self.centers),self.scales,self.codes,self.shape)
    def slab(self,a,b):
        return self.centers.detach()[self.codes[a:b]].reshape(b-a,self.shape[1])*self.scales[a:b,None]
    def rows(self,ids):
        return self.centers.detach()[self.codes[ids]].reshape(len(ids),self.shape[1])*self.scales[ids,None]

def records(raw):
    assert raw[:12]==struct.pack("<4sII",b"C3PK",1,409)
    out=[];p=12
    for _ in range(409):
        o,i,b,n=struct.unpack_from("<IIII",raw,p)
        assert i%8==0 and 1<=b<=5 and n==(o*(i//8)*b+7)//8
        start=p+16;cent=start+n;scale=cent+(1<<b)*16;end=scale+o*2
        out.append((o,i,b,start,cent,scale,end));p=end
    assert p==len(raw) and sum(r[0]*r[1] for r in out)==133693440
    return out

def appended(embedding,recipe):
    raw=recipe.read_bytes();magic,version,n=struct.unpack_from("<4sII",raw)
    assert magic==b"C3VX" and version==1 and n==4096
    rows=[];off=12
    for i in range(n):
        k,p=struct.unpack_from("<HH",raw,off);off+=4
        ids=list(struct.unpack_from("<"+"H"*k,raw,off));off+=2*k
        x=embedding.rows(ids).numpy()
        mean=np.zeros(320,np.float64)
        for r in x:mean+=r.astype(np.float64)
        bits=(mean/k).astype(np.float32).astype(np.float16).view(np.uint16)
        for j in range(p):
            idx,val=struct.unpack_from("<HH",raw,off);off+=4;bits[idx]=val
        rows.append(bits.view(np.float16).astype(np.float32))
    assert off==len(raw)
    return torch.from_numpy(np.asarray(rows))

class FrozenReadout(torch.autograd.Function):
    """Frozen tied head, bounded decoded slab. Backprop only to hidden states."""
    @staticmethod
    def forward(ctx,x,embedding):
        ctx.embedding=embedding
        return torch.cat([F.linear(x,embedding.slab(a,min(a+1024,49152))) for a in range(0,49152,1024)],-1)
    @staticmethod
    def backward(ctx,grad):
        result=grad.new_zeros((grad.shape[0],320))
        for a in range(0,49152,1024):
            b=min(a+1024,49152)
            result.add_(grad[:,a:b]@ctx.embedding.slab(a,b))
        return result,None

def export_bank(raw,matrices,path):
    buf=bytearray(raw);allowed=np.zeros(len(raw),dtype=bool);changed=0
    for m in matrices:
        a=m.center_offset;v=m.centers.detach().numpy().astype("<f2").tobytes()
        allowed[a:a+len(v)]=True
        before=np.frombuffer(raw[a:a+len(v)],dtype="<u2")
        after=np.frombuffer(v,dtype="<u2")
        changed+=int(np.count_nonzero(before!=after));buf[a:a+len(v)]=v
    diff=np.frombuffer(raw,dtype=np.uint8)!=np.frombuffer(buf,dtype=np.uint8)
    assert not np.any(diff&~allowed)
    path.write_bytes(buf)
    assert path.stat().st_size==len(raw)
    return changed,int(diff.sum())
