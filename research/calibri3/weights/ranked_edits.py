"""Bounded deterministic alternatives from sparse TRAIN gradient evidence."""
import math
import torch
from .guarded_trial import guarded_edit

def alternatives(evidence, max_trials=8):
    assert 1<=max_trials<=16
    evidence._check()
    assert evidence.calls>0 and torch.isfinite(evidence.grad).all()
    with torch.no_grad():
        scores=evidence.grad@evidence.centers.T
        delta=scores-scores.gather(1,evidence.current[:,None])
        # Keep all alternative codes, not only the most aggressive per coordinate.
        # Work on sampled coordinates only (never a dense weight gradient).
        flat=delta.detach().cpu()
        coords=evidence.coords.detach().cpu().tolist()
        current=evidence.current.detach().cpu().tolist()
        choices=[(float(flat[i,k]),idx,k) for i,idx in enumerate(coords)
                 for k in range(evidence.width) if k!=current[i]
                 and math.isfinite(float(flat[i,k])) and float(flat[i,k])<0]
    return sorted(choices)[:max_trials]

def search(evidence,parent_sha,clear_all,evaluate,protected_gold,max_trials=8):
    source=evidence.source
    proposals=alternatives(evidence,max_trials)
    original=source.codes.detach().clone()
    attempts=[]
    # Pre-rank once against the unchanged source. Rejecting a trial restores
    # values but changes tensor versions, so do not reuse the accumulator.
    for estimate,index,code in proposals:
        assert torch.equal(source.codes,original)
        ix=torch.tensor([index],device=source.codes.device,dtype=torch.long)
        value=torch.tensor([code],device=source.codes.device,dtype=torch.long)
        result,packet=guarded_edit(source,ix,value,evidence.width,parent_sha,
                                   clear_all,evaluate,protected_gold)
        attempts.append(dict(result,index=index,code=code,first_order=estimate))
        if packet is not None:
            return {"accepted":True,"attempts":attempts},packet
        assert torch.equal(source.codes,original)
    return {"accepted":False,"attempts":attempts},None
