"""Read-only gradient interference audit on real compact architecture.
Replay and language losses normalized separately. Measure first-order
gradient conflict, not actual AdamW update effects or protection guarantees.
"""
import time
import numpy as np
import torch
from torch.nn import functional as F
from .native_architecture_model import ArchitectureModel

def audit(plans,recipe,prefixes,samples,lookup,head):
    model=ArchitectureModel(plans,recipe)
    groups={"head":list(head.parameters()),**model.groups()}
    # More granular disjoint per-layer FFN/attention groups.
    for k,attr in (("FFN","ff"),("attention","att_compact")):
        original=groups.pop(k)
        layers={f"{k}_L{j+1}":[p for m in getattr(l,attr) for p in m.parameters()] for j,l in enumerate(model.layers)}
        assert {id(p) for p in original}=={id(p) for ps in layers.values() for p in ps}
        groups.update(layers)
    params=[p for ps in groups.values() for p in ps]
    assert len({id(p) for p in params})==len(params)
    before=[p.detach().clone() for p in params]
    rp=[i for i in range(len(prefixes)) if any(samples[j][3]>=4 for j in lookup[i])]
    lang=[i for i in range(len(prefixes)) if all(samples[j][3]<4 for j in lookup[i])]
    assert len(rp)>=24 and len(lang)>=24
    rng=np.random.default_rng(20270211)
    rp=rng.permutation(rp)[:24];lang=rng.permutation(lang)[:24]
    ids=[torch.tensor(p) for p in prefixes]
    def grads(part,replay):
        part=sorted(part.tolist(),key=lambda i:len(ids[i]))
        h,z=model.batch_forward([ids[i] for i in part]);z=head(h,z)
        terms=[];weights=[]
        for pos,i in enumerate(part):
            for j in lookup[i]:
                _,s,k,w=samples[j];v=z[pos,s];y=torch.tensor([k])
                ce=F.cross_entropy(v[None],y)
                rival=v.scatter(0,y,-torch.inf).amax()
                terms.append(w*(ce+float(replay)*F.relu(3.+rival-v[k])))
                weights.append(w)
        loss=torch.stack(terms).sum()/sum(weights)
        g=torch.autograd.grad(loss,params)
        assert all(torch.isfinite(x).all() for x in g)
        vec={};off=0
        for k,ps in groups.items():
            vec[k]=torch.cat([x.detach().flatten().double() for x in g[off:off+len(ps)]])
            off+=len(ps)
        return float(loss.detach()),vec
    records=[];start=time.perf_counter()
    for i in range(0,24,4):
        a,r=grads(rp[i:i+4],True);b,l=grads(lang[i:i+4],False)
        m={}
        for name in groups:
            x,y=r[name],l[name]
            nx=float(x.norm());ny=float(y.norm());dot=float(x@y)
            cosine=dot/max(nx*ny,1e-30)
            # For equal-weight SGD descent, replay loss change is
            # proportional to -(||g_replay||^2 + dot).
            projected=y-min(dot,0.)/max(nx*nx,1e-30)*x
            m[name]={"replay_norm":nx,"language_norm":ny,"dot":dot,"cosine":cosine,
                     "equal_weight_descent_replay_derivative":-(nx*nx+dot),
                     "projected_dot":float(x@projected),
                     "language_norm_retained":float(projected.norm())/max(ny,1e-30)}
        records.append({"replay_loss":a,"language_loss":b,"groups":m})
        print("GRADIENT_CONFLICT_BATCH",i//4+1,flush=True)
    summary={}
    for name in groups:
        g=[r["groups"][name] for r in records]
        summary[name]={"negative_dot_batches":sum(x["dot"]<0 for x in g),
                       "replay_ascent_batches_equal_weight":sum(x["equal_weight_descent_replay_derivative"]>0 for x in g),
                       "mean_cosine":float(np.mean([x["cosine"] for x in g])),
                       "mean_replay_norm":float(np.mean([x["replay_norm"] for x in g])),
                       "mean_language_norm":float(np.mean([x["language_norm"] for x in g])),
                       "mean_projected_norm_retained":float(np.mean([x["language_norm_retained"] for x in g])),
                       "projected_nonnegative_dot":all(x["projected_dot"]>=-1e-10*max(x["replay_norm"]*x["language_norm"],1.) for x in g)}
    assert all(torch.equal(p,b) for p,b in zip(params,before))
    return {"batches":len(records),"replay_prefixes":24,"language_prefixes":24,"groups":summary,
            "records":records,"seconds":time.perf_counter()-start,"parameters_unchanged":True,
            "trainable_scalars":sum(p.numel() for p in params)}
