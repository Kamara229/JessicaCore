"""A9.11b: exact serialized query-only proposals from guarded warmup.
The parent role gains and deterministic basis are never changed here.
"""
import numpy as np
import torch
from .native_a99_independent_roles import IndependentRoles

def load_role(path):
    raw=path.read_bytes()
    assert len(raw)==42016
    x=np.frombuffer(raw,dtype='<f4').copy()
    assert np.isfinite(x).all()
    m=IndependentRoles()
    with torch.no_grad():
        assert np.array_equal(x[:10240],m.basis.numpy().ravel())
        m.query.copy_(torch.from_numpy(x[10240:10496].reshape(8,32)))
        m.gain.copy_(torch.from_numpy(x[10496:]))
    assert bool(m.gain.abs().max()>0)
    assert bool((m.query.norm(dim=-1)>.01).all())
    return m,raw

def propose_queries(roles,raw,dg,gg,guards):
    assert len(dg)==len(gg)==2 and dg[0].numel()==8 and dg[1].numel()==256
    assert len(raw)==42016
    q=roles.query.detach().double()
    unit=q/q.norm(dim=-1,keepdim=True)
    def tangent(x):
        x=x.reshape(8,32).double()
        return (x-(x*unit).sum(-1,keepdim=True)*unit).flatten()
    obj=tangent(dg[1]);protect=tangent(gg[1])
    assert torch.isfinite(obj).all() and obj.abs().max()>0
    normals=[(0.,-protect)]+[(max(0.,s)*.25,tangent(v[8:])) for s,v in guards]
    assert all(torch.isfinite(n).all() for _,n in normals)
    direction=-obj/obj.abs().max()
    safe=direction.clone()
    for _ in range(64):
        for slack,n in normals:
            dot=torch.dot(safe,n)
            if dot < -slack:safe=safe+(-slack-dot)*n/(n.square().sum()+1e-30)
        safe=tangent(safe)
        safe=safe/safe.abs().max().clamp_min(1.)
    result=[];seen=set()
    for label,d in [('descent',direction),('protected',safe)]:
        for step in (.0625,.25,.5,1.):
            x=(q+d.reshape(8,32)*step).numpy().astype('<f4')
            if not np.isfinite(x).all() or (np.linalg.norm(x,axis=1)<.01).any():continue
            delta=torch.from_numpy(x.astype(np.float64))-q
            if float(torch.dot(delta.flatten(),obj))>=0:continue
            candidate=raw[:40960]+x.tobytes()+raw[41984:]
            assert len(candidate)==42016 and candidate[:40960]==raw[:40960] and candidate[41984:]==raw[41984:]
            if candidate==raw or candidate in seen:continue
            seen.add(candidate)
            result.append((f'{label}_{step:g}',candidate,int(np.count_nonzero(x!=q.numpy()))))
    return result
