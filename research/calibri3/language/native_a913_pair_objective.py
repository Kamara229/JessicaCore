"""A9.12: directly target incorrect role-binding first-token margins.

Static weights from TRAIN native margins only. Pair distance weights favour
the nearest attainable complete pair without dropping the difficult pairs.
No labels or extra state in inference.
"""
import numpy as np
import torch
from torch.nn import functional as F

def pair_margin_weights(native_margin,pairs):
    m=np.asarray(native_margin,dtype=np.float64)
    pairs=np.asarray(pairs,dtype=int)
    assert pairs.ndim==2 and pairs.shape[1]==2 and len(np.unique(pairs))==pairs.size
    assert np.isfinite(m).all()
    weights=np.zeros_like(m)
    for pair in pairs:
        wrong=pair[m[pair]<=0]
        if len(wrong):
            distance=float(np.maximum(.15-m[wrong],0.).sum())
            weights[wrong]=(0.1+1./(1.+distance))/len(wrong)
    assert weights.sum()>0
    return weights/weights.sum()

def direct_margin_loss(margin,weights):
    w=torch.as_tensor(weights,dtype=margin.dtype,device=margin.device)
    assert w.shape==margin.shape
    return (.5*F.softplus((.15-margin)/.5)*w).sum()
