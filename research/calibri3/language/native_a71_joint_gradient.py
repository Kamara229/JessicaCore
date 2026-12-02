"""A7.1: one actual language-loss gradient for NRA, upper GT and six
physical L12 FFN-down matrices. Dense views are ephemeral gradient scratch.
All committed model weights remain in their existing physical formats."""
import numpy as np
import torch
from torch.nn import functional as F
from .native_a65_nra_gradient import FIELDS,gradients
from .native_adaptive_codes import decode,export
from .native_margin_feasible_moves import feasible_moves,delta
from .native_a64_relation_plan import layout

GT_INDICES=tuple(range(20486,20491))+tuple(range(20498,20503))
NRA_N=10320
GT_N=len(GT_INDICES)

def joint_gradients(plans,recipe,warm,copy,prefixes,samples,pairs,early,native,reserve,*,first_layer=12,independent_roles=None,pair_margin_objective=False,focus_pair=None,global_ce_guard=False,batch_prefixes=2,skip_protected_grad=False,fused_ffn=False,core_only_grad=False):
    assert not core_only_grad or (first_layer==7 and independent_roles is not None and global_ce_guard and skip_protected_grad and not fused_ffn)
    assert 7<=first_layer<=12
    state={}
    def extend(layers,model):
        gt=np.frombuffer(plans[2].read_bytes()[:82016],dtype='<f4')
        assert len(gt)==20504
        control=torch.from_numpy(gt[list(GT_INDICES)].copy()).requires_grad_(not core_only_grad)
        # Recompute sigmoid/tanh in each forward. A single shared graph
        # created outside the minibatch loop would be freed after backward.
        for j,layer in enumerate(layers[:5]):
            def tunnel(h,carry,layer=layer,j=j):
                enc=F.linear(F.layer_norm(h,(320,)),layer.enc).tanh()
                mix=control[5+j].sigmoid()
                carry=mix*carry+(1-mix)*enc
                return h+control[j].tanh()*F.linear(carry,layer.dec),carry
            layer.tunnel=tunnel
        matrices=[];ids=[];layer_ids=[]
        for l in range(first_layer,12):
            layer=layers[l-7]
            matrices.extend(layer.ff[2::3]);ids.extend(layer.ff_ids[2::3]);layer_ids.extend([l]*6)
        matrices.extend(model.late.down);ids.extend(model.late.down_ids);layer_ids.extend([12]*6)
        views=[]
        for m in matrices:
            with torch.no_grad():v=decode(m)
            v=v.detach().requires_grad_(True)
            m.forward=lambda x,v=v:F.linear(x,v)
            m.initial_codes=m.codes.clone()
            views.append(v)
        count=6*(13-first_layer)
        assert len(matrices)==len(ids)==len(layer_ids)==count and len(set(ids))==count
        state.update(matrices=matrices,ids=ids,control=control,layer_ids=layer_ids,core_gradient_offset=0 if core_only_grad else len(FIELDS)+1)
        names=[f'L{l}_down_{i}' for l,i in zip(layer_ids,ids)]
        if core_only_grad:
            return views,names
        return [control,*views],['GT_L7_L11_gate_mix',*names]
    dg,gg,guards,report=gradients(plans,recipe,warm,copy,prefixes,samples,pairs,early,native,reserve,extend=extend,independent_roles=independent_roles,frozen_independent_roles=independent_roles is not None,pair_margin_objective=pair_margin_objective,focus_pair=focus_pair,global_ce_guard=global_ce_guard,batch_prefixes=batch_prefixes,skip_protected_grad=skip_protected_grad,fused_ffn=fused_ffn,core_only_grad=core_only_grad)
    assert len(dg)==len(gg)==state['core_gradient_offset']+6*(13-first_layer)
    report.update({'joint_loss':True,'core_matrix_ids':state['ids'],'core_layers':list(range(first_layer,13)),'gt_layers':list(range(7,12)),
                   'gt_fields':0 if core_only_grad else GT_N,'nra_fields':0 if core_only_grad else NRA_N,'dense_master':False})
    return dg,gg,guards,report,state

def split_guard(v,grads):
    return [x.reshape_as(g) for x,g in zip(v.split([g.numel() for g in grads]),grads)]

@torch.no_grad()
def physical_candidates(plans,out,dg,gg,guards,state,*,compensated=False):
    """Use exact native screens as final arbiter, not an overconstrained
    first-order intersection. Rank by predicted language loss and individual
    risk; compare independently scaled continuous blocks and discrete moves."""
    n=len(FIELDS);mats=state['matrices'];ids=state['ids'];raw=plans[0].read_bytes()
    split=[(s,split_guard(v,dg)) for s,v in guards]
    layers=state['layer_ids'];assert len(layers)==len(mats)
    moves=[]
    for j,(m,k) in enumerate(zip(mats,ids)):
        z=n+1+j
        score=delta(m,dg[z]);cost=delta(m,gg[z])
        margins=[delta(m,v[z]) for _,v in split]
        risk=torch.zeros_like(score)
        for (slack,_),change in zip(split,margins):
            risk+=(torch.relu(-change-.25*max(0.,slack))/(max(0.,slack)+.001))
        # Prefer zero individual linearized deficit; do not make approximate
        # aggregate CE a hard gate. All 1232 real margins are tested later.
        rank=score+2.*torch.relu(cost)+.001*risk
        rank=rank.masked_fill(score>=0,torch.inf)
        ranks=[rank.clone()]
        if min(layers)==7:
            # Keep moves that do not consume more than 25% of any fragile margin.
            safe=(score<0)
            for (slack,_),change in zip(split,margins):safe &= change>=-.25*max(0.,slack)
            ranks.append((score+2.*torch.relu(cost)).masked_fill(~safe,torch.inf))
            ranks.append((score+ .05*risk+2.*torch.relu(cost)).masked_fill(score>=0,torch.inf))
        local_seen=set()
        for rank in ranks:
            for _ in range(3):
                val,idx=rank.flatten().min(0)
                if not torch.isfinite(val):break
                group,code=divmod(int(idx),score.shape[-1]);row=group//m.codes.shape[1]
                rank[row].fill_(torch.inf)
                if (group,code) in local_seen:continue
                local_seen.add((group,code))
                moves.append({'matrix_index':j,'matrix':k,'layer':layers[j],'group':group,'new_code':code,
                    'predicted':float(score.flatten()[idx]),'guard_cost':float(cost.flatten()[idx]),
                    'risk_rank':float(val),'individual_margin_delta':[float(v.flatten()[idx]) for v in margins]})
    moves.sort(key=lambda x:(x['risk_rank'],x['matrix'],x['group']))
    best=[];seen=set()
    for mv in moves:
        if mv['matrix'] not in seen:best.append(mv);seen.add(mv['matrix'])
    print('A71_CODE_POOL',{'moves':len(moves),'matrices':len(best),'best':best[:4]},flush=True)
    if not best:return []
    # Multi-layer proposals should not be dominated by a single layer's
    # larger absolute gradients. Keep one best code move per layer.
    layer_best={}
    for mv in best:layer_best.setdefault(mv['layer'],mv)
    layer_balanced=list(layer_best.values())
    g=torch.cat([v.flatten() for v in dg[:n+1]]).double()
    p=torch.cat([v.flatten() for v in gg[:n+1]]).double()
    gc=[torch.cat([x.flatten() for x in v[:n+1]]).double() for _,v in split]
    assert g.numel()==NRA_N+GT_N
    graph=plans[5].read_bytes();gt=plans[2].read_bytes();size,offsets=layout(out);assert len(graph)==size
    result=[]
    # Tiny GT steps first: its maximum gradient in A7.1 was 89x that
    # of NRA. Reuse the successful NRA scale, and explore code budgets.
    specs=((1,.0625,2**-16),(1,.015625,2**-18),
           (2,.0625,2**-16),(2,.015625,2**-18),
           (4,.03125,2**-17),(1,.0078125,2**-20))
    if min(layers)==7:
        from .native_a73_code_beam import beam_moves
        pool=beam_moves(moves,[s for s,_ in split])
        specs=((1,.015625,2**-18),(2,.015625,2**-18),(4,.015625,2**-18),
               (8,.0078125,2**-20),(16,.0078125,2**-20),(8,.00390625,2**-21),
               (1,.0078125,2**-20),(4,.0078125,2**-20))
    else:pool=None
    compensation_choices=None
    if compensated:
        from .native_a102_move_pool import propose_sets
        combined=propose_sets(dg,gg,guards,state)
        compensation_choices=[(budget,choice) for budget,choices in sorted(combined.items())
                              for choice in choices]
        specs=tuple((budget,.015625 if budget<=4 else .0078125,
                     2**-18 if budget<=4 else 2**-20)
                    for budget,_ in compensation_choices)
    for variant,(budget,nra_step,gt_step) in enumerate(specs):
        chosen=best[:budget] if variant!=5 else best[1:2] or best[:1]
        if len(layer_balanced)>1 and budget>1:
            chosen=layer_balanced[:budget]
            used={m['matrix'] for m in chosen}
            chosen.extend(m for m in best if m['matrix'] not in used and len(chosen)<budget)
        if compensation_choices is not None:
            chosen=compensation_choices[variant][1]
            assert len({(m['matrix'],m['group']) for m in chosen})==len(chosen)
        elif pool is not None:
            if budget not in pool:continue
            chosen=pool[budget][2 if variant>=6 else int(variant in (3,5))]
        if len(chosen)!=budget:continue
        loss_code=sum(m['predicted'] for m in chosen);guard_code=sum(m['guard_cost'] for m in chosen)
        cm=np.sum([m['individual_margin_delta'] for m in chosen],axis=0)
        scale=torch.cat((torch.full((NRA_N,),nra_step,dtype=torch.float64),torch.full((GT_N,),gt_step,dtype=torch.float64)))
        direction=-g*scale
        direction[:NRA_N]/=direction[:NRA_N].abs().max().clamp_min(1e-20)
        direction[NRA_N:]/=direction[NRA_N:].abs().max().clamp_min(1e-20)
        u=direction.clone()
        # If code moves alone use more slack than a local linear prediction
        # allows, preserve the unprojected descent alternative for native
        # screening rather than silently yielding no candidate.
        bounds=[(-guard_code,p*scale)]+[(float(.5*max(0.,s)+c),-v*scale) for (s,_),c,v in zip(split,cm,gc)]
        for _ in range(32):
            for bound,a in bounds:
                excess=torch.dot(u,a)-bound
                if excess>0:u=u-excess/(a.square().sum()+1e-30)*a
            u=u.clamp(-1.,1.)
        projected=all(float(torch.dot(u,a))<=bound+1e-9 for bound,a in bounds)
        if not projected or not bool(u[:NRA_N].any()) or not bool(u[NRA_N:].any()):u=direction
        d=u*scale
        if float(torch.dot(d,g))+loss_code>=0:d=direction*scale
        gb=bytearray(graph);off=0;actual=[]
        for field,v in zip(FIELDS,dg[:n]):
            pos,k=offsets[field];old=np.frombuffer(graph[pos:pos+k],dtype='<f4')
            x=(old+d[off:off+v.numel()].numpy()).astype('<f4');off+=v.numel()
            assert np.isfinite(x).all()
            gb[pos:pos+k]=x.tobytes();actual.append(x.astype('f8')-old.astype('f8'))
        assert off==NRA_N
        tb=bytearray(gt)
        old=np.frombuffer(gt[:82016],dtype='<f4')[list(GT_INDICES)]
        x=(old+d[off:].numpy()).astype('<f4');assert np.isfinite(x).all()
        for i,v in zip(GT_INDICES,x):tb[4*i:4*i+4]=v.tobytes()
        actual.append(x.astype('f8')-old.astype('f8'))
        real=torch.from_numpy(np.concatenate(actual))
        if not bool(real[:NRA_N].any()) or not bool(real[NRA_N:].any()):continue
        if float(torch.dot(real,g))+loss_code>=0:continue
        label=f'{"comp" if compensated else "joint"}_{variant+1}_{budget}';bank=out/(label+'_BANK.c3pk')
        for mv in chosen:mats[mv['matrix_index']].codes.flatten()[mv['group']]=mv['new_code']
        try:
            physical=export(raw,mats,ids,bank,True)
            assert sum(v['reassigned_groups'] for v in physical)==budget
            assert bank.stat().st_size==len(raw)
        finally:
            for m in mats:m.codes.copy_(m.initial_codes)
        assert len(gb)==len(graph) and len(tb)==len(gt) and tb[-100:]==gt[-100:]
        gp=out/(label+'_NRA.bin');tp=out/(label+'_GT.bin')
        gp.write_bytes(gb);tp.write_bytes(tb)
        result.append((label,[bank,plans[1],tp,*plans[3:5],gp,*plans[6:]],{
            'moves':chosen,'physical':physical,'layers_changed':sorted({m['layer'] for m in chosen}),'predicted_joint_loss_delta':float(torch.dot(real,g))+loss_code,
            'predicted_protected_delta':float(torch.dot(real,p))+guard_code,
            'linear_projection_feasible':projected,'nra_step':nra_step,'gt_step':gt_step,
            'predicted_margin_deficit':int(sum(bool(float(torch.dot(real,v))+c<-.5*s) for (s,_),c,v in zip(split,cm,gc))),
            'nra_changed':int(np.count_nonzero(real[:NRA_N].numpy())),
            'gt_changed':int(np.count_nonzero(real[NRA_N:].numpy()))}))
    return result
