"""Single bounded index transaction, gated by actual TRAIN loss and replay.
No optimizer, codebook changes, or dense matrix reconstruction here.
"""
import math
import torch
from .discrete import trial_codes
from .index_patch import encode_patch,apply_patch,HEADER,ENTRY

def guarded_edit(source,indices,replacements,width,parent_sha,clear_all,evaluate,protected_gold,
                 max_edits=8,max_patch_bytes=256,min_gain=1e-6):
    assert source.codes.is_contiguous() and source.codes.dtype==torch.long
    assert indices.ndim==replacements.ndim==1
    assert indices.dtype==replacements.dtype==torch.long
    assert indices.device==replacements.device==source.codes.device
    assert 0<len(indices)<=max_edits and len(indices)==len(replacements)
    assert len(indices)==len(indices.unique())
    assert math.isfinite(min_gain) and min_gain>0
    assert HEADER.size+len(indices)*ENTRY.size+32<=max_patch_bytes
    assert protected_gold
    o,i=source.shape
    assert i%8==0
    original=source.codes.detach().clone().view(o,i//8)
    centers=source.centroids.detach().clone()
    c,s=source.fields();scales=s.detach().clone()
    def immutable():
        c,s=source.fields()
        assert torch.equal(source.centroids,centers) and torch.equal(s,scales)
    def measure():
        with torch.no_grad():loss,replay=evaluate()
        loss=float(loss);replay=tuple(tuple(x) for x in replay)
        assert math.isfinite(loss) and len(replay)==len(protected_gold)
        immutable()
        return loss,replay
    base,baseline=measure()
    assert baseline==protected_gold and torch.equal(source.codes.view_as(original),original)
    assert torch.all(original.reshape(-1)[indices]!=replacements)
    packet=None
    with trial_codes(source,indices,replacements,clear_all,width) as txn:
        after,replay=measure()
        if base-after>=min_gain and replay==protected_gold:
            revised=source.codes.detach().view_as(original)
            packet=encode_patch(parent_sha,original,revised,width)
            assert len(packet)<=max_patch_bytes
            assert torch.equal(apply_patch(packet,parent_sha,original.cpu(),width),revised.cpu())
            txn["commit"]=True
    immutable()
    if packet is None:assert torch.equal(source.codes.view_as(original),original)
    else:assert torch.equal(source.codes.view_as(original).cpu(),apply_patch(packet,parent_sha,original.cpu(),width))
    return {"accepted":packet is not None,"before":base,"trial":after,
            "replay_preserved":replay==protected_gold,"patch_bytes":len(packet or b"")},packet
