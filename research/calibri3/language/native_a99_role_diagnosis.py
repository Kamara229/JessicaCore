"""A9.9b: independent role sensitivity at zero gain on real TRAIN pairs.
No training or deployment; compare against A9.8 legacy diagnostics."""
import math
import numpy as np
import torch
from torch.nn import functional as F
from .native_nra_projector_torch import Projector
from .native_nra_joint_torch import Joint
from .native_a99_independent_roles import IndependentRoles
from .native_a65_nra_gradient import build_tail
from .native_a62_two_layer_grad import late_trace
from .native_a61_joint_learning import score_rows

def diagnose(plans,recipe,warm,copy,ps,ss,pairs,boundary,native):
    projector=Projector(plans[5]);joint=Joint(plans)
    for model in (projector,joint):
        for p in model.parameters():p.requires_grad_(False)
    layers,model=build_tail(plans,recipe,warm,copy)
    role=IndependentRoles()
    native_ce,native_m=score_rows(native,ss)
    rows=[]
    for a,b in pairs:
        assert ss[a][1]==ss[b][1]==0 and ss[a][2]==ss[b][2]
        pair=[]
        for j in (a,b):
            i,slot,y,w=ss[j]
            h,carry=[torch.from_numpy(x) for x in boundary[i]]
            projected=projector(h)
            with torch.no_grad():
                _,_,_,arcs=joint.graph(projected)
                st=joint.structure
                x=F.layer_norm(projected[0],(320,),st.norm_w,st.norm_b)
                content=F.linear(x,st.key)@F.linear(x[-1],st.query)/math.sqrt(32)
                values=F.linear(x,st.value)
                probs,ctx=role.channels(x,values,arcs)
                spread=(ctx-ctx.mean(0)).norm().item()
                attention_spread=(probs-probs.mean(0)).norm().item()
                base_norm=values.mean(0).norm().item()
            z,raw,applied,*_=joint(projected,h[-1],independent_roles=role)
            with torch.no_grad():
                legacy=joint(projected,h[-1])
                assert torch.equal(z,legacy[0]) and torch.equal(raw,legacy[1]) and torch.equal(applied,legacy[2])
            for layer in layers[:-1]:z,carry=layer(z,carry)
            trace=late_trace(layers[-1],z,carry)
            logits=model([trace],[ps[i]],torch.tensor([slot]))[0][0]
            nz=torch.from_numpy(native[i][1][slot])
            err=float((logits.detach()-nz).abs().max())
            assert err<.002 and int(logits.argmax())==int(nz.argmax()),err
            other=nz.clone();other[y]=-torch.inf;rival=int(other.argmax())
            margin=logits[y]-logits[rival]
            grad=torch.autograd.grad(margin,role.gain)[0].detach()
            assert torch.isfinite(grad).all()
            pair.append(dict(sample=int(j),target=int(y),rival=rival,margin=float(native_m[j]),
                role_context_spread=spread,role_attention_spread=attention_spread,context_norm=base_norm,
                raw_norm=float(raw.detach().norm()),applied_norm=float(applied.detach().norm()),
                margin_gradient=grad.tolist(),gradient_l1=float(grad.abs().sum()),native_error=err))
        g0,g1=[np.asarray(x['margin_gradient']) for x in pair]
        denom=float(np.linalg.norm(g0)*np.linalg.norm(g1))
        rows.append(dict(orders=pair,gradient_cosine=float(g0@g1/denom) if denom else None))
    flat=[x for r in rows for x in r['orders']]
    keys=('role_context_spread','role_attention_spread','context_norm','raw_norm','applied_norm','gradient_l1','native_error')
    return dict(pairs=rows,summary={k:dict(min=float(np.min([x[k] for x in flat])),
        median=float(np.median([x[k] for x in flat])),max=float(np.max([x[k] for x in flat]))) for k in keys},
        train_only=True,zero_gain_identity=True,training_performed=False,limitations='Local derivatives at zero; not global bounds or proof of causal bottleneck.')
