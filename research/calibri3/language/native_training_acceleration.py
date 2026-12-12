"""Training-only RAM acceleration. Optimizer owns compact fields, not dense weights.
Frozen tied readout may be cached in RAM; selected FFN matrices are transient
differentiable views of FP16-rounded compact fields. No change to C runtime,
checkpoint format, index assignments, or runtime memory requirements."""
import torch
from torch.nn import functional as F
from .native_full_ffn_model import FullFFN,ScaledMatrix
from .native_late_weights import ste

class FastFullFFN(FullFFN):
    def __init__(self,plans,recipe,active,train_core,fast_matrices=True):
        super().__init__(plans,recipe,active,train_core)
        # Derived, read-only buffer, never a parameter or optimizer state.
        with torch.no_grad():
            tied=torch.empty((49152,320),dtype=torch.float32)
            for a in range(0,49152,1024):
                b=min(a+1024,49152);tied[a:b].copy_(self.embedding.slab(a,b))
        self.register_buffer("training_tied_cache",tied,persistent=False)
        self.fast_matrices=fast_matrices
        if fast_matrices:
            for m in self.physical_matrices():
                # Only fixed index layout, no independently learned dense copy.
                m.forward=multiply.__get__(m,ScaledMatrix)
        assert not self.training_tied_cache.requires_grad

    def base(self,h):
        old=F.linear(h,self.training_tied_cache)+.25*F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),self.head_down)),self.head_up,self.head_bias)
        return torch.cat((old,F.linear(h,self.new_rows)),dim=-1)

def multiply(m,x):
    # Temporary derived matrix, gradients flow to codebook via index_select
    # and to existing row scales via STE. Released with each autograd graph.
    w=ste(m.centers).index_select(0,m.codes.reshape(-1)).reshape(m.shape)
    w=w*m.actual_scales()[:,None]
    return F.linear(x,w)

class FrozenHeadBatch:
    """Exact full-vocabulary loss for head-only arm without repeated readout.
    Frozen inactive IDs are represented by logsumexp and maximum, both
    calculated from the real native scores, not by a vocabulary mask."""
    def __init__(self,hidden,base,active,targets,weights,slots):
        self.hidden=hidden;self.slots=slots;self.w=weights
        self.active=torch.as_tensor(active,dtype=torch.long,device=base.device)
        lookup={v:i for i,v in enumerate(active)}
        self.y=torch.tensor([lookup[int(v)] for v in targets],device=base.device)
        mask=torch.ones(base.shape[1],dtype=torch.bool,device=base.device);mask[self.active]=False
        self.base=base[:,self.active].contiguous()
        self.other_lse=base[:,mask].logsumexp(-1)
        self.other_max=base[:,mask].amax(-1)
    def loss(self,heads,idx,return_ce=False):
        h=self.hidden[idx];s=self.slots[idx]
        z=self.base[idx]+torch.where(s[:,None].bool(),heads[1](h),heads[0](h))
        y=self.y[idx];w=self.w[idx]
        gold=z.gather(1,y[:,None])[:,0]
        ce=torch.logaddexp(z.logsumexp(-1),self.other_lse[idx])-gold
        rival=torch.maximum(z.scatter(1,y[:,None],-torch.inf).amax(-1),self.other_max[idx])
        loss=((ce+.5*(w>=4).float()*F.relu(2.+rival-gold))*w).sum()/w.sum()
        return (loss,ce) if return_ce else loss
