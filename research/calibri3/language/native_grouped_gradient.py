"""Training-only grouped codebook gradient reduction.
The fixed one-hot incidence matrix is a derived RAM buffer, not a parameter.
Forward uses unchanged codebook/scale reconstruction; backward replaces
repeated-index atomic scatter by a BLAS reduction over code groups."""
import torch
from torch.nn import functional as F
from .native_training_acceleration import FastFullFFN
from .native_late_weights import ste

class GroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,centers,scales,codes,incidence):
        unscaled=centers.index_select(0,codes.reshape(-1)).reshape(scales.numel(),-1)
        weight=unscaled*scales[:,None]
        ctx.save_for_backward(x,unscaled,weight,scales,incidence)
        return F.linear(x,weight)
    @staticmethod
    def backward(ctx,dy):
        x,u,w,s,a=ctx.saved_tensors
        dx=dy@w
        dw=dy.T@x
        ds=(dw*u).sum(dim=1)
        dc=a@((dw*s[:,None]).reshape(-1,8))
        return dx,dc,ds,None,None

def grouped(m,x):
    return GroupedLinear.apply(x,ste(m.centers),m.actual_scales(),m.codes,m.training_incidence)

class GroupedFFN(FastFullFFN):
    def __init__(self,plans,recipe,active,train_core):
        super().__init__(plans,recipe,active,train_core)
        assert train_core
        for m in self.physical_matrices():
            a=F.one_hot(m.codes.reshape(-1),num_classes=m.centers.shape[0]).T.contiguous().float()
            m.register_buffer("training_incidence",a,persistent=False)
            m.forward=grouped.__get__(m,type(m))
        assert all(not m.training_incidence.requires_grad for m in self.physical_matrices())
