"""A10.16 isolated training-only FFN projection fusion candidate.

Keep all six expert down matrices independent and all trainable gradients.
Only concatenate frozen gate/up projections sharing the same input. No
persistent dense weights or changes to the native inference path.
"""
import torch
from torch.nn import functional as F

def fused_projection(weights):
    assert len(weights)==12
    assert all(w.shape==(1536,320) and w.dtype==torch.float32 and not w.requires_grad for w in weights)
    with torch.no_grad():
        packed=torch.cat(weights,dim=0).contiguous()
    def apply(x):
        assert x.ndim==2 and x.shape[-1]==320
        parts=F.linear(x,packed).split(1536,dim=-1)
        return tuple(F.silu(parts[2*j])*parts[2*j+1] for j in range(6))
    return apply

def separate_projection(weights,x):
    return tuple(F.silu(F.linear(x,weights[2*j]))*F.linear(x,weights[2*j+1]) for j in range(6))

def install(layers):
    """Attach fused frozen projections to the six differentiable tail layers."""
    from .native_adaptive_codes import decode
    assert len(layers)==6
    for layer in layers:
        assert len(layer.ff)==18
        modules=[layer.ff[3*j+k] for j in range(6) for k in (0,1)]
        assert all(not p.requires_grad for m in modules for p in m.parameters())
        with torch.no_grad():
            weights=[decode(m).detach() for m in modules]
        layer.fused_gate_up=fused_projection(weights)
        # Reuse the fused storage instead of retaining the separate decoded
        # copies attached by build_tail. These modules are no longer called
        # on the fused path; an unexpected call fails closed.
        def disabled(x):
            raise RuntimeError('separate gate/up called with A116 fusion enabled')
        for m in modules:
            m.forward=disabled

def gate_up(layer,x):
    if hasattr(layer,'fused_gate_up'):
        return layer.fused_gate_up(x)
    return tuple(F.silu(layer.ff[3*j](x))*layer.ff[3*j+1](x) for j in range(6))

def self_test():
    # Deterministic isolated algebra/gradient proof; full real TRAIN
    # native parity and exact candidate guards are still mandatory.
    import time
    generator=torch.Generator().manual_seed(20261202)
    weights=[torch.randn((1536,320),generator=generator)*.02 for _ in range(12)]
    fused=fused_projection(weights)
    for n in (1,8,32,128):
        x=torch.randn((n,320),generator=generator).requires_grad_(True)
        y=x.detach().clone().requires_grad_(True)
        a=separate_projection(weights,x);b=fused(y)
        for u,v in zip(a,b):
            torch.testing.assert_close(u,v,atol=2e-6,rtol=2e-5)
        seeds=[torch.randn(t.shape,generator=generator) for t in a]
        da,=torch.autograd.grad(a,x,grad_outputs=seeds)
        db,=torch.autograd.grad(b,y,grad_outputs=seeds)
        torch.testing.assert_close(da,db,atol=2e-5,rtol=2e-4)
    print('A116_FUSED_FFN_SYNTHETIC_PARITY_OK',flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    self_test()
