"""A9.12: joint gain and query updates, bounded and guarded.
Only the 264 learned floats may change; deterministic basis is immutable.
"""
import numpy as np
import torch

def propose_joint(roles,raw,dg,gg,guards):
    assert len(raw)==42016 and len(dg)==len(gg)==2
    assert dg[0].numel()==8 and dg[1].numel()==256
    q=roles.query.detach().double()
    gain=roles.gain.detach().double()
    unit=q/q.norm(dim=-1,keepdim=True)
    def project(x):
        a,b=x[:8],x[8:].reshape(8,32)
        return torch.cat((a,(b-(b*unit).sum(-1,keepdim=True)*unit).flatten()))
    obj=project(torch.cat([x.flatten().double() for x in dg]))
    guard=project(torch.cat([x.flatten().double() for x in gg]))
    assert torch.isfinite(obj).all() and obj.abs().max()>0
    normals=[(0.,-guard)]+[(max(0.,s)*.25,project(v.double())) for s,v in guards]
    assert all(torch.isfinite(n).all() for _,n in normals)
    # Compare joint and query-only directions. The gain block is capped
    # to avoid saturating tanh and drowning out changes in role attention.
    seen=set();result=[]
    for label in ('joint','query'):
        active=torch.ones_like(obj)
        if label=='query':active[:8]=0
        o=obj*active
        d=-o/o.abs().max().clamp_min(1e-30)
        ns=[(s,n*active) for s,n in normals]
        for _ in range(96):
            for slack,n in ns:
                dot=torch.dot(d,n)
                if dot < -slack:d=d+(-slack-dot)*n/(n.square().sum()+1e-30)
            d=project(d)*active
            d=d/max(1.,float(d.abs().max()),4.*float(d[:8].abs().max()))
        for step in (.25,1.,2.,4.):
            a=(gain+step*d[:8]).numpy().astype('<f4')
            b=(q+step*d[8:].reshape(8,32)).numpy().astype('<f4')
            if not np.isfinite(a).all() or not np.isfinite(b).all():continue
            if (np.linalg.norm(b,axis=1)<.01).any() or (np.abs(a)>4.).any():continue
            delta=torch.cat((torch.from_numpy(a.astype(np.float64))-gain,(torch.from_numpy(b.astype(np.float64))-q).flatten()))
            if torch.dot(delta,obj)>=0:continue
            data=raw[:40960]+b.tobytes()+a.tobytes()
            if data==raw or data in seen:continue
            assert len(data)==len(raw) and data[:40960]==raw[:40960]
            seen.add(data)
            result.append((f'{label}_{step:g}',data,int(np.count_nonzero(np.frombuffer(data[40960:],dtype='<f4')!=np.frombuffer(raw[40960:],dtype='<f4')))))
    return result
