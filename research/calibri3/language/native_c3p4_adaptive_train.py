"""A1.3: matched transactional learning through full C3P4 causal readout.
Bounded TRAIN-only pilot, exact native full-suite evaluation outside selection.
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

def prepare(rt,plans,recipe,tokenizer,head,copy_path,prefixes,samples,out):
    # All replay prefixes and a reproducible sample of other TRAIN prefixes.
    # No validation labels or outcomes inform the selection.
    replay=sorted({i for i,s,k,w in samples if w>=4})
    other=sorted(set(range(len(prefixes)))-set(replay))
    rng=np.random.default_rng(20270220)
    chosen=sorted(replay+list(map(int,rng.choice(other,size=min(96,len(other)),replace=False))))
    ix={i:j for j,i in enumerate(chosen)}
    ps=[prefixes[i] for i in chosen]
    selected=[(ix[i],s,k,w) for i,s,k,w in samples if i in ix]
    boundary=extract(rt,'a13_boundary',ps,tokenizer,recipe,'-','tail11')
    raw=plans[0].read_bytes();rec=records(raw);core=plans[1].read_bytes()
    legacy=f32(plans[4].read_bytes());gt=f32(plans[2].read_bytes())
    l11,l12=[TailLayer(raw,rec,core,legacy,gt,l) for l in (10,11)]
    for p in (*l11.parameters(),*l12.parameters()):p.requires_grad_(False)
    traces=[prepare_l12_trace(l11,l12,*[torch.from_numpy(v.copy()) for v in row[2]]) for row in boundary]
    del boundary,l11,l12
    # Native full C3P4 scores for parent parity on the very same TRAIN slice.
    audit=TextRuntime(build_audit(out),plans,out)
    native=extract(audit,'a13_parent',ps,tokenizer,recipe,head,'context_scores',copy_path)
    report={'prefixes':len(ps),'replay_prefixes':len(replay),'other_prefixes':len(ps)-len(replay),
            'samples':len(selected),'full_train_prefixes':len(prefixes),'seed':20270220}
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

def fit_context(plans,recipe,prepared,warm,copy_path,path,adaptive):
    torch.set_num_threads(2);torch.manual_seed(20270221)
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
    model=ContextualLate(late,warm,C3P4Readout(copy_path.read_bytes()))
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
    @torch.no_grad()
    def measure(parity=False):
        cs=[];ms=[];error=0.;match=True
        with dense_views(late.down):
            for j in full.split(16):
                z=scores(j);gold=z.gather(1,y[j,None])[:,0]
                cs.append(z.logsumexp(-1)-gold);ms.append(gold-z.scatter(1,y[j,None],-torch.inf).amax(-1))
                if parity:
                    nz=torch.from_numpy(np.stack([native[int(ids[k])][1][int(slots[k])] for k in j]))
                    error=max(error,float((z-nz).abs().max()))
                    match=match and bool(torch.equal(z.argmax(-1),nz.argmax(-1)))
        return torch.cat(cs),torch.cat(ms),error,match
    def objective(c):return float((c*weights).sum()/weights.sum())
    c,m,error,match=measure(True)
    assert error<.002 and match,(error,match)
    anchor=m>0;floor=torch.minimum(m,torch.full_like(m,2.))
    current_c,current_m=c,m
    def summary(c,m):
        return {'weighted_ce':objective(c),'correct':int((m>0).sum()),
                'lost_parent_tokens':int((anchor&(m<=0)).sum()),
                'replay_correct':int(((weights>=4)&(m>0)).sum())}
    before=summary(c,m);start=time.perf_counter()
    def accept(c,m):
        return (bool(torch.isfinite(c).all() and torch.isfinite(m).all())
            and not bool(((anchor|(current_m>0))&(m<=0)).any())
            and objective(current_c)-objective(c)>1e-7)
    opt=torch.optim.AdamW(params,lr=.00015,weight_decay=0.)
    rng=torch.Generator().manual_seed(20270222)
    def draw(pool,n):
        return pool[torch.randperm(len(pool),generator=rng)[:min(n,len(pool))]]
    def loss(j):
        c,m=values(j);penalty=F.relu(floor[j]-m)*anchor[j]
        return ((c+penalty)*weights[j]).sum()/weights[j].sum(),c,m
    stats={'continuous_committed':0,'continuous_rejected':0,'code_committed':0,
           'code_rejected':0,'proposed_groups':0,'committed_groups':0}
    history=[]
    for step in range(12):
        a,b=draw(replay,8),draw(new,16);j=torch.cat((a,b))
        saved=[p.detach().clone() for p in params];state=copy.deepcopy(opt.state_dict())
        ok=False
        try:
            opt.zero_grad(set_to_none=True)
            with dense_views(late.down):
                l,_,_=loss(j);assert torch.isfinite(l);l.backward()
            nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True);opt.step()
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
            for budget in (4,1):
                saved=[m.codes.clone() for m in late.down];ok=False
                try:
                    n=sum(reassign(m,d,g,budget)[0] for m,d,g in zip(late.down,dg,rg))
                    stats['proposed_groups']+=n
                    if not n:break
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
        print('A13_CONTEXT_TRANSACTION',adaptive,history[-1],stats,flush=True)
    physical=export(raw,late.down,late.down_ids,path,adaptive)
    assert summary(current_c,current_m)['lost_parent_tokens']==0
    return {'adaptive':adaptive,'before':before,'after':summary(current_c,current_m),
            'history':history,'physical':physical,'transaction':stats,'seconds':time.perf_counter()-start,
            'parent_parity':{'max_logits_abs':error,'top1_equal':match},'pointer_gradient':True,
            'dense_master':False,'samples':len(samples),'prefixes':len(prefixes),'steps':12,
            'guard':'all selected TRAIN and REPLAY tokens; native full suite evaluated separately'}
