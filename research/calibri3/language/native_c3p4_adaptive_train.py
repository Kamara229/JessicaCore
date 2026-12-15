"""A1.4: full TRAIN guard, matched transactional learning through full C3P4 causal readout.
Full TRAIN-only pilot, exact native full-suite evaluation outside selection.
Only existing six L12 down codebooks, row scales and packed indices may change."""
import copy,time
from contextlib import contextmanager
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .native_late_model import LateModel
from .native_late_weights import records,f32
from .native_full_ffn_model import ScaledMatrix
from .native_tail_layer import TailLayer
from .native_adaptive_codes import decode,reassign,export
from .native_c3p4_context_tail import prepare_l12_trace,ContextualLate
from .native_c3p4_readout import C3P4Readout
from .native_c3p4_audit import extract,build_audit
from .native_text_bridge import TextRuntime
from .native_context_guard import ContextGuard,batch_pools,sample_batch

def prepare(rt,plans,recipe,tokenizer,head,copy_path,prefixes,samples,out):
    # Full guard, no random subsampling of protected TRAIN prefixes.
    replay=sorted({i for i,s,k,w in samples if w>=4})
    chosen=list(range(len(prefixes)))
    ix={i:j for j,i in enumerate(chosen)}
    ps=[prefixes[i] for i in chosen]
    selected=[(ix[i],s,k,w) for i,s,k,w in samples if i in ix]
    boundary=extract(rt,'a14_boundary',ps,tokenizer,recipe,'-','tail11')
    raw=plans[0].read_bytes();rec=records(raw);core=plans[1].read_bytes()
    legacy=f32(plans[4].read_bytes());gt=f32(plans[2].read_bytes())
    l11,l12=[TailLayer(raw,rec,core,legacy,gt,l) for l in (10,11)]
    for p in (*l11.parameters(),*l12.parameters()):p.requires_grad_(False)
    traces=[prepare_l12_trace(l11,l12,*[torch.from_numpy(v.copy()) for v in row[2]]) for row in boundary]
    del boundary,l11,l12
    # Native full C3P4 scores for parent parity on the very same TRAIN slice.
    audit=TextRuntime(build_audit(out),plans,out)
    native=extract(audit,'a14_parent',ps,tokenizer,recipe,head,'context_scores',copy_path)
    report={'prefixes':len(ps),'replay_prefixes':len(replay),'other_prefixes':len(ps)-len(replay),
            'samples':len(selected),'full_train_prefixes':len(prefixes),'all_train_prefixes':True}
    return (traces,ps,selected,native),report

@contextmanager
def dense_views(matrices):
    # Training scratch only. Gradients reach compact centers/scales; the
    # optimizer has no independent dense master or dense state.
    dense=[decode(m) for m in matrices]
    fns=[m.forward for m in matrices]
    try:
        for m,w in zip(matrices,dense):m.forward=lambda x,w=w:F.linear(x,w)
        yield dense
    finally:
        for m,fn in zip(matrices,fns):m.forward=fn

def fit_context(plans,recipe,prepared,warm,copy_path,path,adaptive,head_path=None,steps=16,threads=2,shared=False,guard_schedule=False):
    torch.set_num_threads(threads);torch.manual_seed(20270221)
    traces,prefixes,samples,native=prepared
    raw=plans[0].read_bytes();rec=records(raw)
    late=LateModel(plans,recipe,[],False)
    late.down=nn.ModuleList([ScaledMatrix(raw,rec[i],True) for i in late.down_ids])
    for m in late.down:m.initial_codes=m.codes.clone()
    for p in (*late.parameters(),*warm.parameters()):p.requires_grad_(False)
    params=[p for m in late.down for p in (m.centers,m.log_gain)]
    for p in params:p.requires_grad_(True)
    # Frozen readout RAM acceleration, identical decoded values.
    with torch.no_grad():
        tied=torch.cat([late.embedding.slab(a,min(a+1024,49152)) for a in range(0,49152,1024)])
    late.register_buffer('a13_tied_cache',tied,persistent=False)
    def base(h):
        old=F.linear(h,tied)+.25*F.linear(F.gelu(F.linear(F.layer_norm(h,(320,)),late.head_down)),late.head_up,late.head_bias)
        return torch.cat((old,F.linear(h,late.new_rows)),dim=-1)
    late.base=base
    model=ContextualLate(late,warm,C3P4Readout(copy_path.read_bytes()),shared=shared)
    core_params=list(params)
    head_params=list(warm.parameters()) if head_path is not None else []
    for p in head_params:p.requires_grad_(True)
    params=core_params+head_params
    ids=torch.tensor([s[0] for s in samples]);slots=torch.tensor([s[1] for s in samples])
    y=torch.tensor([s[2] for s in samples]);weights=torch.tensor([s[3] for s in samples])
    full=torch.arange(len(y));replay=torch.where(weights>=4)[0];new=torch.where(weights<4)[0]
    assert len(replay) and len(new)
    def scores(j):
        ps=ids[j].tolist()
        return model([traces[i] for i in ps],[prefixes[i] for i in ps],slots[j])[0]
    def values(j):
        z=scores(j);gold=z.gather(1,y[j,None])[:,0]
        return z.logsumexp(-1)-gold,gold-z.scatter(1,y[j,None],-torch.inf).amax(-1)
    guard_order=list(full.split(16))
    @torch.no_grad()
    def measure(parity=False,batches=None):
        cs=torch.empty(len(y));ms=torch.empty_like(cs);seen=torch.zeros(len(y),dtype=torch.bool)
        error=0.;match=True
        with dense_views(late.down):
            for j in guard_order if batches is None else batches:
                if seen[j].any() or j.unique().numel()!=j.numel():raise ValueError('duplicate guard sample')
                z=scores(j);gold=z.gather(1,y[j,None])[:,0]
                cs[j]=z.logsumexp(-1)-gold;ms[j]=gold-z.scatter(1,y[j,None],-torch.inf).amax(-1)
                seen[j]=True
                if parity:
                    nz=torch.from_numpy(np.stack([native[int(ids[k])][1][int(slots[k])] for k in j]))
                    error=max(error,float((z-nz).abs().max()))
                    match=match and bool(torch.equal(z.argmax(-1),nz.argmax(-1)))
        assert seen.all() and torch.isfinite(cs).all() and torch.isfinite(ms).all()
        return cs,ms,error,match
    speed_report=None
    if shared:
        from .native_shared_context_audit import audit_shared
        from collections import defaultdict
        groups=defaultdict(list)
        for j,s in enumerate(samples):groups[s[0]].append(j)
        pairs=[v for v in groups.values() if len(v)>1]
        assert pairs
        indices=torch.tensor([j for v in pairs[:12] for j in v])
        pp=ids[indices].tolist()
        positions={'baseline':sum(len(traces[i])+1 for i in pp),
                   'shared':sum(len(traces[i]) for i in set(pp))}
        speed_report=audit_shared(model,scores,params,indices,y,weights,dense_views,late.down,positions)
        print('FAST7_REAL_CONTEXT',speed_report,flush=True)
    c,m,error,match=measure(True)
    guard_report=None
    if guard_schedule:
        assert shared,'FAST-8 requires shared prefix states'
        from .native_guard_batches import guard_batches,cost
        from statistics import median
        lengths=[len(t) for t in traces]
        proposed=guard_batches(ids.tolist(),lengths)
        nc,nm,ne,nmatch=measure(True,proposed)
        # Compare every original sample in original order, and native top1.
        parity_ok=(nmatch and match and ne<.002 and
                   torch.equal(m>0,nm>0) and
                   torch.allclose(c,nc,atol=.0005,rtol=0.) and
                   torch.allclose(m,nm,atol=.001,rtol=0.))
        # Verify margin reserve classification against original guard as well.
        reserve=torch.minimum(m*.5,torch.full_like(m,.02))
        parity_ok=bool(parity_ok and not ((m>0)&(nm<reserve)).any())
        old_times=[];new_times=[]
        if parity_ok:
            for i in range(2):
                for schedule,times in ((guard_order,old_times),(proposed,new_times)) if not i else ((proposed,new_times),(guard_order,old_times)):
                    t=time.perf_counter();measure(False,schedule);times.append(time.perf_counter()-t)
        speedup=median(old_times)/median(new_times) if old_times else None
        enabled=bool(parity_ok and speedup>1.)
        guard_report={'full_samples':len(y),'native_top1_equal':bool(nmatch),
            'parity':parity_ok,'enabled':enabled,'speedup':speedup,
            'max_ce_abs':float((c-nc).abs().max()),'max_margin_abs':float((m-nm).abs().max()),
            'old':cost(guard_order,ids.tolist(),lengths),'new':cost(proposed,ids.tolist(),lengths),
            'old_seconds':old_times,'new_seconds':new_times}
        if enabled:
            guard_order=proposed;c,m,error,match=nc,nm,ne,nmatch
        print('FAST8_REAL_GUARD',guard_report,flush=True)
    guard_policy=ContextGuard(m,weights)
    objective=guard_policy.objective
    pools=batch_pools(m,weights)
    assert error<.002 and match,(error,match)
    anchor=m>0;floor=torch.minimum(m,torch.full_like(m,2.))
    current_c,current_m=c,m
    def summary(c,m):
        return {'weighted_ce':objective(c),'correct':int((m>0).sum()),
                'lost_parent_tokens':int((anchor&(m<=0)).sum()),
                'replay_correct':int(((weights>=4)&(m>0)).sum())}
    before=summary(c,m);start=time.perf_counter()
    def accept(c,m):
        return guard_policy.accepts(c,m,current_c,current_m)
    groups=[{'params':core_params,'lr':.00015}]
    if head_params:groups.append({'params':head_params,'lr':.0003})
    opt=torch.optim.AdamW(groups,weight_decay=0.)
    rng=torch.Generator().manual_seed(20270222)
    def loss(j):
        c,m=values(j);penalty=F.relu(floor[j]-m)*anchor[j]
        return ((c+penalty)*weights[j]).sum()/weights[j].sum(),c,m
    stats={'continuous_committed':0,'continuous_rejected':0,'code_committed':0,
           'code_rejected':0,'proposed_groups':0,'committed_groups':0}
    history=[]
    for step in range(steps):
        a,j=sample_batch(pools,rng)
        saved=[p.detach().clone() for p in params];state=copy.deepcopy(opt.state_dict())
        ok=False
        try:
            opt.zero_grad(set_to_none=True)
            with dense_views(late.down):
                l,_,_=loss(j);assert torch.isfinite(l);l.backward()
            nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True);opt.step()
            if head_params:warm.round_physical()
            c,m,_,_=measure()
            if accept(c,m):current_c,current_m=c,m;ok=True
        finally:
            if not ok:
                with torch.no_grad():
                    for p,v in zip(params,saved):p.copy_(v)
                opt.load_state_dict(state)
        stats['continuous_committed' if ok else 'continuous_rejected']+=1
        if adaptive:
            with dense_views(late.down) as dense:
                l,c,m=loss(j)
                guard=c[:len(a)].mean()+F.relu(floor[a]-m[:len(a)]).mean()
                rg=torch.autograd.grad(guard,dense,retain_graph=True)
                dg=torch.autograd.grad(l,dense)
                assert all(torch.isfinite(v).all() for v in (*rg,*dg))
            for budget in (4,1,0):
                saved=[m.codes.clone() for m in late.down];ok=False
                try:
                    n=(sum(reassign(m,d,g,budget)[0] for m,d,g in zip(late.down,dg,rg)) if budget else reassign(late.down[step%6],dg[step%6],rg[step%6],1)[0])
                    stats['proposed_groups']+=n
                    if not n:continue
                    c,m,_,_=measure()
                    if accept(c,m):
                        current_c,current_m=c,m;ok=True
                        stats['code_committed']+=1;stats['committed_groups']+=n
                    else:stats['code_rejected']+=1
                finally:
                    if not ok:
                        with torch.no_grad():
                            for m,v in zip(late.down,saved):m.codes.copy_(v)
                if ok:break
        history.append({'step':step+1,**summary(current_c,current_m)})
        print('A14_CONTEXT_TRANSACTION',adaptive,history[-1],stats,flush=True)
    physical=export(raw,late.down,late.down_ids,path,adaptive)
    if head_path is not None:warm.save(head_path)
    assert summary(current_c,current_m)['lost_parent_tokens']==0
    return {'adaptive':adaptive,'before':before,'after':summary(current_c,current_m),
            'history':history,'physical':physical,'transaction':stats,'seconds':time.perf_counter()-start,
            'parent_parity':{'max_logits_abs':error,'top1_equal':match},'pointer_gradient':True,
            'shared_context':shared,'fast7_parity':speed_report,'fast8_guard':guard_report,'dense_master':False,'samples':len(samples),'prefixes':len(prefixes),'steps':steps,'joint_head':bool(head_params),'threads':threads,
            'guard':'all TRAIN and REPLAY tokens with parent margin reserve; native full suite evaluated separately'}
