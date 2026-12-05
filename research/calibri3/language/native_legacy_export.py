"""Exact physical S87/S132 bridge. No new trained fields or full expansion export."""
import torch
from calibri2.s87.internal_green_tunnel import InternalTunnelBlock

@torch.no_grad()
def export_legacy(st,path):
    model,_,bridge,_,expansion,_,_=st
    assert bridge.allowed_profile=="S93" and torch.count_nonzero(bridge.coefficients)==0
    assert tuple(bridge.original_layers)==(3,9)
    donors={}
    tensors=[]
    for i in (3,9):
        blocks=[getattr(h,"__kwdefaults__",{}).get("adapter") for h in model.model.layers[i]._forward_hooks.values() if getattr(h,"__kwdefaults__",None)]
        blocks=[b for b in blocks if isinstance(b,InternalTunnelBlock)]
        assert len(blocks)==1,(i,len(blocks))
        b=blocks[0];assert b.down.weight.shape==(8,320) and b.up.weight.shape==(320,8)
        assert not torch.count_nonzero(b.gate.weight) and not torch.count_nonzero(b.gate.bias)
        donors[i]=b;tensors.extend((b.down.weight,b.up.weight))
    assert expansion.rank==896 and len(expansion.active_indices)==48
    expansion.assert_inactive_zero()
    idx=list(expansion.active_indices)
    down=expansion.down[:,idx,:];up=expansion.up[:,:,idx]
    assert down.shape==(12,48,320) and up.shape==(12,320,48)
    tensors.extend((down,up))
    with path.open("wb") as f:
        for w in tensors:
            assert torch.isfinite(w).all()
            f.write(w.detach().cpu().numpy().astype("<f4").tobytes())
    assert path.stat().st_size==4*(2*2*8*320+2*12*48*320)
    return donors,{"legacy_plan_bytes":path.stat().st_size,
                   "active_expansion_channels":len(idx),"structural_expansion_channels":expansion.rank,
                   "zero_bridge_coefficients":True,"donor_layers_zero_based":[3,9],
                   "nonzero_expansion_up":int(up.count_nonzero())}
