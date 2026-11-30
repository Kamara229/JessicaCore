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

def joint_gradients(plans,recipe,warm,copy,prefixes,samples,pairs,early,native,reserve):
    state={}
    def extend(layers,model):
        gt=np.frombuffer(plans[2].read_bytes()[:82016],dtype='<f4')
        assert len(gt)==20504
        control=torch.from_numpy(gt[list(GT_INDICES)].copy()).requires_grad_(True)
        # Recompute sigmoid/tanh in each forward. A single shared graph
        # created outside the minibatch loop would be freed after backward.
        for j,layer in enumerate(layers[:5]):
            def tunnel(h,carry,layer=layer,j=j):
                enc=F.linear(F.layer_norm(h,(320,)),layer.enc).tanh()
                mix=control[5+j].sigmoid()
                carry=mix*carry+(1-mix)*enc
                return h+control[j].tanh()*F.linear(carry,layer.dec),carry
            layer.tunnel=tunnel
        matrices=list(model.late.down);ids=list(model.late.down_ids)
        views=[]
        for m in matrices:
            with torch.no_grad():v=decode(m)
            v=v.detach().requires_grad_(True)
            m.forward=lambda x,v=v:F.linear(x,v)
            m.initial_codes=m.codes.clone()
            views.append(v)
        assert len(matrices)==len(ids)==6 and len(set(ids))==6
        state.update(matrices=matrices,ids=ids,control=control)
        return [control,*views],['GT_L7_L11_gate_mix',*[f'L12_down_{i}' for i in ids]]
    dg,gg,guards,report=gradients(plans,recipe,warm,copy,prefixes,samples,pairs,early,native,reserve,extend=extend)
    assert len(dg)==len(gg)==len(FIELDS)+1+6
    report.update({'joint_loss':True,'core_matrix_ids':state['ids'],'gt_layers':list(range(7,12)),
                   'gt_fields':GT_N,'nra_fields':NRA_N,'dense_master':False})
    return dg,gg,guards,report,state

def split_guard(v,grads):
    return [x.reshape_as(g) for x,g in zip(v.split([g.numel() for g in grads]),grads)]

@torch.no_grad()
def physical_candidates(plans,out,dg,gg,guards,state):
    """Choose feasible discrete moves, then project continuous gradient
    against the remaining individual slack, including the code contribution.
    Exact native scores, not this linear approximation, decide promotion."""
    n=len(FIELDS);mats=state['matrices'];ids=state['ids'];raw=plans[0].read_bytes()
    split=[(s,split_guard(v,dg)) for s,v in guards]
    moves=[]
    for j,(m,k) in enumerate(zip(mats,ids)):
        z=n+1+j
        for mv in feasible_moves(m,dg[z],gg[z],[(s,v[z]) for s,v in split],j,k,limit=2):
            row,code=mv['group'],mv['new_code']
            def impact(g):
                d=delta(m,g).reshape(-1,len(m.centers))
                return float(d[row,code])
            mv['individual_margin_delta']=[impact(v[z]) for s,v in split]
            moves.append(mv)
    moves.sort(key=lambda x:(x['predicted'],x['matrix'],x['group']))
    # Distinct physical matrices; permit the native guard to compare
    # several budgets rather than assuming a larger edit is always better.
    best=[];seen=set()
    for mv in moves:
        if mv['matrix'] not in seen:best.append(mv);seen.add(mv['matrix'])
    if not best:return []
    g=torch.cat([v.flatten() for v in dg[:n+1]]).double()
    p=torch.cat([v.flatten() for v in gg[:n+1]]).double()
    gc=[torch.cat([x.flatten() for x in v[:n+1]]).double() for s,v in split]
    assert g.numel()==NRA_N+GT_N
    # Distinct trust-region sizes: GT controls influence all hidden channels.
    scale=torch.cat((torch.full((NRA_N,),.0625,dtype=torch.float64),torch.full((GT_N,),.00390625,dtype=torch.float64)))
    graph=plans[5].read_bytes();gt=plans[2].read_bytes();size,offsets=layout(out);assert len(graph)==size
    result=[]
    for budget,step in ((1,1.),(2,1.),(4,1.),(2,.25)):
        chosen=best[:budget]
        if len(chosen)!=budget:continue
        loss_code=sum(m['predicted'] for m in chosen);guard_code=sum(m['guard_cost'] for m in chosen)
        cm=np.sum([m['individual_margin_delta'] for m in chosen],axis=0)
        # The total approximate loss must decrease and protected objective
        # cannot increase. Spend at most half the available individual slack.
        # For normals a, require dot(u,a)<=bound. For protected CE:
        # dot(u,p*scale)<=-guard_code; for individual margin:
        # dot(u,-grad*scale)<=.5*slack+code_delta.
        bounds=[(-guard_code,p*scale)]+[(float(.5*s+c),-v*scale) for (s,_),c,v in zip(split,cm,gc)]
        direction=-g*scale
        direction[:NRA_N]/=direction[:NRA_N].abs().max().clamp_min(1e-20)
        direction[NRA_N:]/=direction[NRA_N:].abs().max().clamp_min(1e-20)
        u=direction*step
        for _ in range(32):
            for bound,a in bounds:
                excess=torch.dot(u,a)-bound
                if excess>0:u=u-excess/(a.square().sum()+1e-30)*a
            u=u.clamp(-step,step)
        if any(float(torch.dot(u,a))>bound+1e-9 for bound,a in bounds):continue
        d=u*scale
        if float(torch.dot(d,g))+loss_code>=0:continue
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
        if float(torch.dot(real,p))+guard_code>1e-9:continue
        if float(torch.dot(real,g))+loss_code>=0:continue
        if any(float(torch.dot(real,v))+c<-.5*s-1e-9 for (s,_),c,v in zip(split,cm,gc)):continue
        label=f'joint_{budget}_{step:g}';bank=out/(label+'_BANK.c3pk')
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
            'moves':chosen,'physical':physical,'predicted_joint_loss_delta':float(torch.dot(real,g))+loss_code,
            'predicted_protected_delta':float(torch.dot(real,p))+guard_code,
            'nra_changed':int(np.count_nonzero(real[:NRA_N].numpy())),
            'gt_changed':int(np.count_nonzero(real[NRA_N:].numpy()))}))
    return result
