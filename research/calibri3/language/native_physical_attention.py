"""Physical Q/K/V/O attention training, compact codebooks and row scales.
Use existing causal attention and rotary positions; never optimize a dense
independent attention matrix."""
import struct
import torch
from torch import nn
from .native_late_weights import records
from .native_full_ffn_model import ScaledMatrix
from .native_training_acceleration import multiply
from .native_tail_layer import rotary

def physical_attention(l,x,j):
    q,k,v,o=l.att_compact[4*j:4*j+4]
    t=x.shape[0]
    q=rotary(q(x).reshape(t,5,64),l.theta).transpose(0,1)
    k=rotary(k(x).reshape(t,1,64),l.theta).transpose(0,1)
    v=v(x).reshape(t,1,64).transpose(0,1)
    score=q@k.transpose(-2,-1)/8.
    mask=torch.ones((t,t),device=x.device,dtype=torch.bool).triu(1)
    z=(score.masked_fill(mask,-torch.inf).softmax(-1)@v).transpose(0,1).reshape(t,320)
    return o(z)

def attach(l,raw,rec,core,j):
    off=12+j*(34+640)*4
    l.att_ids=struct.unpack_from("<16I",core,off)
    l.att_compact=nn.ModuleList([ScaledMatrix(raw,rec[i],True) for i in l.att_ids])
    for m in l.att_compact:m.forward=multiply.__get__(m,ScaledMatrix)
    for k in range(16):delattr(l,"att"+str(k))
    l.attention=physical_attention.__get__(l,type(l))
