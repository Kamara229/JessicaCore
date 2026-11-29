"""Batched full twelve-layer training. Each NRA/NPA graph sees exactly its
own unpadded prefix. Padding is causal-only and cannot affect real positions."""
import torch
from torch.nn import functional as F
from .native_full_model import FullModel
from .native_six_batch_model import layer
from .native_tail_layer import rms

class FullBatchModel(FullModel):
    def batch_base(self,ids):
        lengths=[len(i) for i in ids];dev=ids[0].device
        tokens=torch.nn.utils.rnn.pad_sequence(ids,batch_first=True)
        e=self.early.embedding
        h=torch.cat((e.training_tied_cache,e.new_rows),0)[tokens]
        x=self.batch_features(h,lengths,dev)
        return x,self.upper.readout.base(x.reshape(-1,320)).reshape(len(ids),2,-1)
    def batch_features(self,h,lengths,dev):
        c=h.new_zeros((*h.shape[:2],32))
        mask=torch.ones((h.shape[1],h.shape[1]),device=dev,dtype=torch.bool).triu(1)
        early=[]
        for j,l in enumerate(self.early.layers):
            h,c=layer(l,h,c,mask)
            if j==5:
                delta=F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),self.early.l6_down)),self.early.l6_up)
                limit=self.early.budget*h.norm(dim=-1,keepdim=True).clamp_min(1e-6)
                h=h+limit/(limit+delta.norm(dim=-1,keepdim=True)+1e-6)*delta
            early.append(h)
        states=torch.stack(early)
        boundaries=[]
        for j,t in enumerate(lengths):
            s=states[:,j,:t]
            b,*_=self.nra(self.early.project(s),s[-1])
            boundaries.append(b)
        h=torch.nn.utils.rnn.pad_sequence(boundaries,batch_first=True)
        for l in self.upper.layers:h,c=layer(l,h,c,mask)
        h=h[torch.arange(len(lengths),device=dev),torch.tensor(lengths,device=dev)-1]
        r=self.upper.readout
        h=rms(h,r.final_norm,r.eps)
        s=h+F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),r.slot_down)),r.slot_up)
        return torch.stack((h,s),1)
