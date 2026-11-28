"""Existing interlayer gate alignment; no new neural parameters."""
import torch
from v176.operators import clear

KEY="interlayer.midlayer_gates"

def existing_gates(st):
    inner=st[5].child.child
    p=inner.midlayer_gates
    assert isinstance(p,torch.nn.Parameter) and p.shape==(3,)
    assert not inner.candidate_accepted and inner.output_gate==0
    return p

def add_existing(st,selected,old):
    p=existing_gates(st)
    assert id(p) not in {id(x) for x in selected.values()}
    # Parent stores gates in the pinned region; keep that copy immutable.
    # The experimental packet contains a paid replacement (not free bytes).
    original=p.detach().cpu().clone()
    assert torch.equal(original,original.half().float())
    if KEY in old:
        assert torch.equal(original,old[KEY].float()), "reload previous accepted physical gate values first"
    else:old[KEY]=original.half().contiguous()
    selected[KEY]=p.requires_grad_(True)

def restore_existing(st,fields):
    p=existing_gates(st)
    v=fields[KEY]
    assert v.dtype==torch.float16 and v.shape==p.shape and torch.isfinite(v).all()
    with torch.no_grad():p.copy_(v.to(p))
    assert torch.equal(p.detach().cpu(),v.float())
    clear(st[1])
