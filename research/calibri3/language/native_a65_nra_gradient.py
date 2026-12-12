"""A6.5: actual end-to-end relation-matrix gradients from language loss.
Existing projector, two NRA graphs, structured/planning path, norm-bounded
injection and all six upper layers. Frozen compact core, no dense master.
Proposed physical FP32 graph edits require exact native validation."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .native_nra_projector_torch import Projector
from .native_nra_joint_torch import Joint
from .native_a62_two_layer_grad import late_trace
from .native_a61_joint_learning import check_tail_route,score_rows
from .native_a64_relation_plan import layout
from .native_late_model import LateModel
from .native_late_weights import records,f32
from .native_tail_layer import TailLayer
from .native_full_ffn_model import ScaledMatrix
from .native_adaptive_codes import decode
from .native_c3p4_context_tail import ContextualLate
from .native_c3p4_readout import C3P4Readout
from .native_a913_pair_objective import pair_margin_weights,direct_margin_loss

FIELDS=('router','role_mix','bilinear','struct_bilinear','morph_scale','affinity_gate','trust')

def build_tail(plans,recipe,warm,copy):
    raw=plans[0].read_bytes();rec=records(raw);core=plans[1].read_bytes()
    routed=plans[2].read_bytes();gt=check_tail_route(routed)
    assert not any(routed[-48:]),'upper routed transitions not supported by this gradient path'
    layers=[TailLayer(raw,rec,core,f32(plans[4].read_bytes()),f32(gt),l) for l in range(6,12)]
    with tempfile.TemporaryDirectory(prefix='a65_tail_') as td:
        pg=Path(td)/'gt.bin';pg.write_bytes(gt)
        late=LateModel([*plans[:2],pg,*plans[3:]],recipe,[],False)
    late.down=nn.ModuleList([ScaledMatrix(raw,rec[i],False) for i in late.down_ids])
    for m in (*layers,late,warm):
        for p in m.parameters():p.requires_grad_(False)
    for m in [*[x for l in layers for x in l.ff],*late.down]:
        with torch.no_grad():z=decode(m)
        m.forward=lambda x,z=z:F.linear(x,z)
    with torch.no_grad():
        tied=torch.cat([late.embedding.slab(a,min(a+1024,49152)) for a in range(0,49152,1024)])
    def base(h):
        old=F.linear(h,tied)+.25*F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),late.head_down)),late.head_up,late.head_bias)
        return torch.cat((old,F.linear(h,late.new_rows)),-1)
    late.base=base
    return layers,ContextualLate(late,warm,C3P4Readout(copy.read_bytes()),shared=True)

def gradients(plans,recipe,warm,copy,prefixes,samples,pairs,early,native,reserve,*,extend=None,role_contrast=None,independent_roles=None,learn_queries=False,pair_margin_objective=False,frozen_independent_roles=False,focus_pair=None,global_ce_guard=False,batch_prefixes=2,skip_protected_grad=False,fused_ffn=False,core_only_grad=False):
    assert not core_only_grad or (frozen_independent_roles and extend is not None and global_ce_guard and skip_protected_grad and role_contrast is None and not fused_ffn)
    assert batch_prefixes in (2,4,8)
    assert not skip_protected_grad or global_ce_guard
    assert role_contrast is None or independent_roles is None
    assert not learn_queries or independent_roles is not None
    assert not frozen_independent_roles or (independent_roles is not None and not learn_queries)
    if frozen_independent_roles:
        for p in independent_roles.parameters():p.requires_grad_(False)
    projector=Projector(plans[5]);joint=Joint(plans)
    for model in (projector,joint):
        for p in model.parameters():p.requires_grad_(False)
    params=[]
    if core_only_grad:
        names=[]
    elif independent_roles is not None and not frozen_independent_roles:
        assert extend is None
        assert independent_roles.gain.shape==(8,) and independent_roles.query.shape==(8,32)
        params=[independent_roles.gain];names=['independent_gain']
        if learn_queries:
            assert bool(independent_roles.gain.detach().abs().max()>0)
            params.append(independent_roles.query);names.append('independent_query')
        assert all(v.is_leaf and v.requires_grad for v in params)
    elif role_contrast is None:
        for field in FIELDS:
            v=getattr(joint.graph,field).detach().clone().requires_grad_(True)
            setattr(joint.graph,field,v);params.append(v)
        names=list(FIELDS)
    else:
        assert extend is None
        assert role_contrast.logits.shape==(8,) and role_contrast.logits.is_leaf
        assert role_contrast.logits.requires_grad
        params=[role_contrast.logits];names=['role_contrast']
    layers,model=build_tail(plans,recipe,warm,copy)
    if fused_ffn:
        from .native_a116_fused_ffn import install
        install(layers)
    if extend is not None:
        extra,extra_names=extend(layers,model)
        assert len(extra)==len(extra_names) and all(v.is_leaf and v.requires_grad for v in extra)
        params.extend(extra);names.extend(extra_names)
    native_ce,native_m=score_rows(native,samples)
    assert len(early)==len(prefixes) and len(reserve)==len(samples)
    focus=set(np.asarray(pairs).ravel().tolist())
    assert len(focus)==2*len(pairs)
    boost=np.ones(len(samples))
    for a,b in pairs:
        assert samples[a][1]==samples[b][1]==0 and samples[a][2]==samples[b][2]
        boost[a]=boost[b]=4.
        boost[a if native_ce[a]>=native_ce[b] else b]=8.
    weights=np.asarray([s[3] for s in samples]);den=float((weights*boost).sum())
    direct=pair_margin_weights(native_m,pairs) if pair_margin_objective else None
    if focus_pair is not None:
        if not pair_margin_objective:
            raise ValueError('focused pair requires direct margin objective')
        from .native_a103_pair_focus import focused_margin_weights
        direct=focused_margin_weights(native_m,pairs,focus_pair)
    anchor=native_m>0
    fragile=sorted(np.where(anchor)[0],key=lambda j:float(native_m[j]-reserve[j]))[:16]
    fragile=set(fragile);constraints=[]
    dg=[torch.zeros_like(p) for p in params];gg=[torch.zeros_like(p) for p in params]
    cg=[torch.zeros_like(p) for p in params] if global_ce_guard else None
    by_prefix={i:[] for i in range(len(prefixes))}
    for j,(i,s,y,w) in enumerate(samples):by_prefix[i].append(j)
    assert all(by_prefix.values())
    error=0.;top=True;sign=True
    for start in range(0,len(prefixes),batch_prefixes):
        ix=list(range(start,min(start+batch_prefixes,len(prefixes))));traces={}
        for i in ix:
            h,carry=[torch.from_numpy(a) for a in early[i]]
            boundary,*_=joint(projector(h),h[-1],role_contrast,independent_roles=independent_roles)
            for layer in layers[:-1]:boundary,carry=layer(boundary,carry)
            traces[i]=late_trace(layers[-1],boundary,carry)
        js=[j for i in ix for j in by_prefix[i]]
        ii=[samples[j][0] for j in js];sl=torch.tensor([samples[j][1] for j in js])
        y=torch.tensor([samples[j][2] for j in js]);w=torch.tensor(weights[js],dtype=torch.float32)
        z=model([traces[i] for i in ii],[prefixes[i] for i in ii],sl)[0]
        nz=torch.from_numpy(np.stack([native[i][1][int(s)] for i,s in zip(ii,sl)]))
        error=max(error,float((z.detach()-nz).abs().max()))
        top=top and bool(torch.equal(z.argmax(-1),nz.argmax(-1)))
        gold=z.gather(1,y[:,None])[:,0]
        margin=gold-z.scatter(1,y[:,None],-torch.inf).amax(-1)
        nm=torch.tensor(native_m[js],dtype=margin.dtype);protect=nm>0
        sign=sign and bool(torch.equal(margin>0,protect))
        ce=z.logsumexp(-1)-gold
        penalty=F.relu(nm.clamp(max=2.)-margin)*protect
        loss=((ce+penalty)*w*torch.tensor(boost[js],dtype=w.dtype)).sum()/den
        if direct is not None:
            loss=.1*loss+direct_margin_loss(margin,direct[js])
        guard=((ce+penalty)*w*protect).sum()/float(weights[anchor].sum())
        for k,j in enumerate(js):
            if j in fragile:
                g=torch.autograd.grad(margin[k],params,retain_graph=True)
                constraints.append((float(native_m[j]-reserve[j]),torch.cat([v.flatten() for v in g]).detach()))
        if cg is not None:
            ce_grad=torch.autograd.grad((ce*w).sum()/float(weights.sum()),params,retain_graph=True)
            for a,b in zip(cg,ce_grad):a.add_(b)
        if not skip_protected_grad:
            g=torch.autograd.grad(guard,params,retain_graph=True)
            for a,b in zip(gg,g):a.add_(b)
        d=torch.autograd.grad(loss,params)
        for a,b in zip(dg,d):a.add_(b)
    assert top and sign and error<.002,(error,top,sign)
    assert len(constraints)==len(fragile)
    if cg is not None:
        assert all(torch.isfinite(g).all() for g in cg)
        # A nonnegative change along -grad(CE) means nonincreasing CE.
        constraints.append((0.,-torch.cat([g.flatten() for g in cg]).detach()))
    assert all(torch.isfinite(g).all() and float(g.abs().max())>0 for g in dg)
    return dg,gg,constraints,{'native_max_abs':error,'native_top1_equal':top,'margin_sign_equal':sign,
           'fields':{f:{'coefficients':g.numel(),'max_abs_gradient':float(g.abs().max())} for f,g in zip(names,dg)},
           'objective':'focused_pair_margin' if focus_pair is not None else ('pair_margin' if pair_margin_objective else 'weighted_ce'),
           'target_pair':None if focus_pair is None else list(map(int,focus_pair)),
           'global_ce_guard':global_ce_guard,'fused_ffn':fused_ffn,'core_only_grad':core_only_grad,'batch_prefixes':batch_prefixes,'protected_grad_computed':not skip_protected_grad,'prefixes':len(prefixes),'samples':len(samples),'focus_pairs':len(pairs),'constraints':len(constraints)}

def propose(plans,out,dg,gg,constraints):
    raw=plans[5].read_bytes();size,offsets=layout(out);assert len(raw)==size
    objective=torch.cat([g.flatten() for g in dg]).double()
    protected=torch.cat([g.flatten() for g in gg]).double()
    assert objective.abs().max()>0
    assert all(torch.isfinite(x).all() for x in (objective,protected))
    # A single global scale can effectively freeze relation matrices when a
    # small gate has much larger gradient. Compare three descent geometries
    # under the same exact guard and the same maximum coefficient change.
    blocks=[];off=0
    for field,g in zip(FIELDS,dg):
        blocks.append((field,slice(off,off+g.numel())));off+=g.numel()
    assert off==objective.numel()
    scales=torch.ones_like(objective)
    relation=torch.zeros_like(objective,dtype=torch.bool)
    for field,sl in blocks:
        scales[sl]=objective[sl].abs().max().clamp_min(1e-12)
        if field in ('bilinear','struct_bilinear'):relation[sl]=True
    # Do not let normalization magnify a numerically negligible field without
    # limit. Matrix-only direction remains separately testable.
    scales=scales.clamp_min(float(objective.abs().max())*.0001)
    variants=(('joint',-objective,torch.ones_like(relation)),
              ('balanced',-objective/scales,torch.ones_like(relation)),
              ('relations',-objective/scales,relation))
    result=[];seen=set()
    for label,initial,active in variants:
        d=initial*active
        if not bool(d.abs().max()>0):continue
        d=d/d.abs().max()
        normals=[(0.,-protected*active)]+[(max(0.,s)*.25,v.double()*active) for s,v in constraints]
        # Project within the chosen subspace; matrix-only candidates must not
        # silently modify router or gates when satisfying a guard.
        for _ in range(32):
            for slack,n in normals:
                dot=torch.dot(d,n);bound=-slack
                if dot<bound:d=d+(bound-dot)/(n.square().sum()+1e-30)*n
        d=d/d.abs().max().clamp_min(1.)
        assert not bool(d[~active].any())
        for step in (.0625,.0078125):
            delta=d*step
            if any(float(torch.dot(delta,n)) < -slack-1e-9 for slack,n in normals):continue
            if float(torch.dot(delta,objective))>=0:continue
            candidate=bytearray(raw);off=0;changed=0;actual=[]
            for field,g in zip(FIELDS,dg):
                pos,n=offsets[field];v=np.frombuffer(raw[pos:pos+n],dtype='<f4')
                x=(v+delta[off:off+g.numel()].numpy()).astype('<f4');off+=g.numel()
                assert np.isfinite(x).all()
                diff=torch.from_numpy(x.astype(np.float64)-v.astype(np.float64))
                actual.append(diff);changed+=int((x!=v).sum())
                candidate[pos:pos+n]=x.tobytes()
            assert off==delta.numel() and len(candidate)==len(raw)
            actual=torch.cat(actual)
            # Guard the real serialized FP32 update, not just its FP64
            # proposal. Exact native scoring is still authoritative.
            if not changed or bool(actual[~active].any()):continue
            if any(float(torch.dot(actual,n)) < -slack-1e-9 for slack,n in normals):continue
            if float(torch.dot(actual,objective))>=0:continue
            data=bytes(candidate)
            if data not in seen:
                seen.add(data);result.append((f'{label}_{step:g}',data,changed))
    assert len(result)<=6
    return result
