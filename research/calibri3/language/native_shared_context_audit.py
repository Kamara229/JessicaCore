"""Compare real CALIBRI logits, margins and gradients before enabling FAST-7."""
import time,statistics
import torch
from torch.nn import functional as F

def audit_shared(model,scores,params,indices,targets,weights,dense_views,matrices,positions):
    def run(shared):
        model.shared=shared
        start=time.perf_counter()
        with dense_views(matrices):
            z=scores(indices)
            gold=z.gather(1,targets[indices,None])[:,0]
            m=gold-z.scatter(1,targets[indices,None],-torch.inf).amax(-1)
            ce=z.logsumexp(-1)-gold
            loss=((ce+F.relu(2.-m))*weights[indices]).sum()/weights[indices].sum()
            g=torch.autograd.grad(loss,params)
            result=(z.detach(),m.detach(),loss.detach(),[v.detach() for v in g])
        return result,time.perf_counter()-start
    # Alternating timings to reduce warm-up bias, with no parameter changes.
    old,fast=[],[]
    try:
        run(False);run(True)
        for _ in range(3):
            a,ta=run(False);b,tb=run(True)
            old.append(ta);fast.append(tb)
            assert all(torch.isfinite(v).all() for v in (*a[:3],*b[:3],*a[3],*b[3]))
            assert torch.equal(a[0].argmax(-1),b[0].argmax(-1))
            assert torch.equal(a[1]>0,b[1]>0)
            assert torch.allclose(a[0],b[0],rtol=0.,atol=.0005)
            assert torch.allclose(a[1],b[1],rtol=0.,atol=.001)
            assert torch.allclose(a[2],b[2],rtol=0.,atol=.0001)
            for x,y in zip(a[3],b[3]):
                # Different batch GEMM reduction order can change FP32 rounding.
                assert torch.allclose(x,y,rtol=.002,atol=.00002)
        report={'sample_count':len(indices),'positions':positions,
                'max_logits_abs':float((a[0]-b[0]).abs().max()),
                'max_margin_abs':float((a[1]-b[1]).abs().max()),
                'max_gradient_abs':max(float((x-y).abs().max()) for x,y in zip(a[3],b[3])),
                'baseline_seconds':statistics.median(old),'shared_seconds':statistics.median(fast),
                'speedup':statistics.median(old)/statistics.median(fast),
                'top1_equal':True,'margin_sign_equal':True,'gradient_parity':True}
        return report
    finally:
        model.shared=True
