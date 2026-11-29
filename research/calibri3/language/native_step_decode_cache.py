"""Step-scoped training-only decoded-weight reuse, exact compact VJP.

No independent dense optimizer weights. All microbatches of one update share
the same derived leaves, accumulate dense adjoints, then recompute one compact
decode VJP per record. The cache MUST be flushed before optimizer.step().
"""
import torch
from torch.nn import functional as F
from .native_late_weights import ste

def decode(m):
    return ste(m.centers).index_select(0,m.codes.reshape(-1)).reshape(m.shape)*m.actual_scales()[:,None]

class StepDecodeCache:
    def __init__(self,model):
        self.model=model
        self.matrices=[m for l in model.layers for m in (*l.ff,*l.att_compact)]
        assert len(self.matrices)==408
        self.entries=[]
        self.embedding=None
    def begin(self):
        assert not self.entries and self.embedding is None
        with torch.no_grad():
            for m in self.matrices:
                w=decode(m).detach().requires_grad_(True)
                self.entries.append((m,m.forward,w))
                m.forward=lambda x,w=w:F.linear(x,w)
            tied=self.model.tied
            old,new=tied.weights()
            leaves=tuple(x.detach().requires_grad_(True) for x in (old,new))
            self.embedding=(tied,tied.weights,leaves)
            tied.weights=lambda:leaves
        return sum(w.numel()*w.element_size() for _,_,w in self.entries)+sum(x.numel()*x.element_size() for x in leaves)
    def checkpoint_replay(self):
        # Transfer replay adjoints to compact parameters before projection captures them.
        # Keep decoded leaves for language forward, but clear replay leaf gradients.
        assert self.entries and self.embedding is not None
        with torch.enable_grad():
            for m,fn,w in self.entries:
                assert w.grad is not None
                torch.autograd.backward(decode(m),w.grad)
                w.grad=None
            tied,fn,leaves=self.embedding
            assert all(x.grad is not None for x in leaves)
            torch.autograd.backward(fn(),tuple(x.grad for x in leaves))
            for x in leaves:x.grad=None

    def finish(self):
        # Reconstruct one record at a time so the whole differentiable decode
        # graph is not resident simultaneously. VJP uses the same STE as base.
        assert self.entries and self.embedding is not None
        with torch.enable_grad():
            for m,fn,w in self.entries:
                m.forward=fn
                assert w.grad is not None
                torch.autograd.backward(decode(m),w.grad)
                w.grad=None
            self.entries.clear()
            tied,fn,leaves=self.embedding
            tied.weights=fn
            assert all(x.grad is not None for x in leaves)
            torch.autograd.backward(fn(),tuple(x.grad for x in leaves))
            for x in leaves:x.grad=None
            self.embedding=None
