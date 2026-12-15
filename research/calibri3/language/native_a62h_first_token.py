"""A6.2h: existing language head, targeted first semantic token learning.
Frozen native core and C3P4 pointer. Full vocabulary, full TRAIN guard,
FP16 physical line search. No new parameters or persistent dense weights."""
import copy,time
import numpy as np
import torch
from torch.nn import functional as F
from .native_c3p4_readout import C3P4Readout
from .native_context_guard import ContextGuard

def focus_samples(prefixes,samples,evaluation,hf,backend):
    lookup={tuple(p):i for i,p in enumerate(prefixes)}
    binding={}
    for row in evaluation:
        if row['split']!='BIND_TRAIN':continue
        chat=hf.apply_chat_template([{'role':'user','content':row['q']}],tokenize=False,add_generation_prompt=True)
        p=tuple(backend.encode(chat,add_special_tokens=False).ids)
        assert p in lookup
        binding[lookup[p]]=row['id']
    ix=[j for j,(i,s,y,w) in enumerate(samples) if s==0 and i in binding]
    assert len(binding)==len(ix)==48
    return ix

def fit_head(warm,copy_path,prefixes,samples,bare,native,focus,path,steps=6):
    start=time.perf_counter();model=copy.deepcopy(warm)
    for p in model.parameters():p.requires_grad_(True)
    params=list(model.parameters());reader=C3P4Readout(copy_path.read_bytes())
    y=torch.tensor([s[2] for s in samples]);w=torch.tensor([s[3] for s in samples])
    ids=torch.tensor([s[0] for s in samples]);slots=torch.tensor([s[1] for s in samples])
    h=torch.from_numpy(np.stack([bare[i][0][s] for i,s,k,v in samples]))
    base=torch.from_numpy(np.stack([bare[i][1][s] for i,s,k,v in samples]))
    target=torch.from_numpy(np.stack([native[i][1][s] for i,s,k,v in samples]))
    focus=torch.tensor(focus);fmask=torch.zeros(len(y),dtype=torch.bool);fmask[focus]=True
    full=torch.arange(len(y));batches=[]
    # Cache only immutable context, not trainable head outputs.
    with torch.no_grad():
        for j in full.split(32):
            pp=[prefixes[i] for i in ids[j].tolist()]
            ctx=torch.nn.utils.rnn.pad_sequence([torch.from_numpy(bare[i][2]) for i in ids[j].tolist()],batch_first=True)
            tok=torch.nn.utils.rnn.pad_sequence([torch.tensor(p) for p in pp],batch_first=True)
            valid=torch.arange(tok.shape[1])[None,:]<torch.tensor([len(p) for p in pp])[:,None]
            batches.append((j,ctx,tok,valid))
    def scores(batch):
        j,ctx,tok,valid=batch
        q=h[j];a,b=[head(q) for head in model.heads]
        z=base[j].index_add(1,model.ids,torch.where(slots[j,None].bool(),b,a))
        out=torch.zeros_like(z)
        for s in (0,1):
            ix=torch.where(slots[j]==s)[0]
            if ix.numel():out=out.index_copy(0,ix,reader(z[ix],q[ix],ctx[ix],tok[ix],valid[ix],s))
        return out
    def terms(batch):
        j=batch[0];z=scores(batch);gold=z.gather(1,y[j,None])[:,0]
        return z.logsumexp(-1)-gold,gold-z.scatter(1,y[j,None],-torch.inf).amax(-1),z
    @torch.no_grad()
    def measure(parity=False):
        ce=torch.empty(len(y));m=torch.empty_like(ce);err=0.;top=True
        for b in batches:
            j=b[0];c,v,z=terms(b);ce[j]=c;m[j]=v
            if parity:
                err=max(err,float((z-target[j]).abs().max()))
                top=top and bool(torch.equal(z.argmax(-1),target[j].argmax(-1)))
        return ce,m,err,top
    c,m,err,top=measure(True);assert err<.002 and top,(err,top)
    guard=ContextGuard(m,w);anchor=m>0;parent=m.clone()
    def summary(c,m):
        return {'weighted_ce':guard.objective(c),'correct':int((m>0).sum()),
                'binding_first_correct':int((m[focus]>0).sum()),'binding_first_ce':float(c[focus].mean()),
                'lost':int((anchor&(m<=0)).sum())}
    before=summary(c,m);hist=[];trials=0;accepted=0
    # Full-corpus gradient, not one stochastic minibatch. Alternate targeted
    # and broad directions; the exact full TRAIN guard decides every update.
    for step in range(steps):
        old=[p.detach().clone() for p in params]
        for p in params:p.grad=None
        boost=4. if step%2==0 else 1.
        denom=float((w*(1+boost*fmask)).sum())
        for batch in batches:
            j=batch[0];ce,margin,_=terms(batch)
            floor=torch.minimum(parent[j],torch.full_like(parent[j],2.))
            penalty=F.relu(floor-margin)*anchor[j]
            loss=((ce+penalty)*w[j]*(1+boost*fmask[j])).sum()/denom
            loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        d=[p.grad.detach().clone() for p in params]
        norm=max(float(g.abs().max()) for g in d);assert norm>0
        best=None;old_sum=summary(c,m)
        for rate in (.002,.0005,.000125,.00003125):
            with torch.no_grad():
                for p,o,g in zip(params,old,d):p.copy_(o-g*(rate/norm))
                model.round_physical()
            nc,nm,_,_=measure();trials+=1
            q=summary(nc,nm)
            if guard.accepts(nc,nm,c,m) and q['binding_first_correct']>=old_sum['binding_first_correct'] and q['binding_first_ce']<=old_sum['binding_first_ce']+1e-6:
                key=(-q['binding_first_correct'],q['binding_first_ce'],q['weighted_ce'])
                if best is None or key<best[0]:best=(key,nc,nm,[p.detach().clone() for p in params],rate)
        with torch.no_grad():
            for p,v in zip(params,best[3] if best else old):p.copy_(v)
        if best:c,m=best[1:3];accepted+=1
        hist.append({'step':step+1,'accepted':best is not None,'rate':best[4] if best else None,**summary(c,m)})
        print('A62H_STEP',hist[-1],flush=True)
    model.save(path)
    return {'before':before,'after':summary(c,m),'history':hist,'accepted_steps':accepted,'trials':trials,
            'parent_parity':{'max_logits_abs':err,'top1_equal':top},'full_samples':len(y),'focus_samples':len(focus),
            'seconds':time.perf_counter()-start,'physical_precision':'FP16','new_parameters':0}
