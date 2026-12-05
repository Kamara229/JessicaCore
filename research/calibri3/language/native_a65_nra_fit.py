"""A6.5 gradient proposals and exact native candidate selection.
Reuse the existing paired transaction for final generation and promotion gates."""
import time
import numpy as np
import torch
from .native_a65_nra_boundary import capture
from .native_a65_nra_gradient import gradients,propose
from .native_a64_relation_plan import pair_rank,rank_key
from .native_a61_joint_learning import score_rows
from .native_route_learning import train_values,sha
from .native_text_bridge import TextRuntime
from .native_experiment_parallel import ordered

def fit_gradient(plans,recipe,tokenizer,head,copy,prefixes,samples,pairs,
                 fast,out,workers,base_ce,base_m,reserve,*,warm,early):
    start=time.perf_counter()
    weights=np.asarray([s[3] for s in samples]);anchor=base_m>0
    before=pair_rank(base_ce,base_m,pairs,weights)
    focus=set(pairs.ravel().tolist())
    rng=np.random.default_rng(20270301)
    replay=sorted({i for i,s,y,w in samples if w>=4})
    near=sorted(np.where(anchor)[0],key=lambda j:float(base_m[j]-reserve[j]))[:16]
    hard=sorted({i for (i,s,y,w),m in zip(samples,base_m) if m<=0 and w<4})
    take=lambda p,n:set(map(int,rng.choice(p,min(n,len(p)),replace=False)))
    chosen=sorted({samples[j][0] for j in focus|set(near)}|take(replay,12)|take(hard,8))
    ix={i:j for j,i in enumerate(chosen)}
    mask=np.array([i in ix for i,s,y,w in samples]);inds=np.where(mask)[0]
    remap={int(j):i for i,j in enumerate(inds)}
    local=np.asarray([[remap[int(j)] for j in pair] for pair in pairs])
    ss=[(ix[i],s,y,w) for i,s,y,w in samples if i in ix];ps=[prefixes[i] for i in chosen]
    sw=weights[mask];screen_before=pair_rank(base_ce[mask],base_m[mask],local,sw)
    boundary,native,meta=capture(plans,recipe,tokenizer,head,copy,ps,fast,early,out)
    c,m=score_rows(native,ss)
    assert np.array_equal(c,base_ce[mask]) and np.array_equal(m,base_m[mask])
    torch.set_num_threads(workers)
    t=time.perf_counter()
    dg,gg,guards,grad=gradients(plans,recipe,warm,copy,ps,ss,local,boundary,native,reserve[mask])
    grad['seconds']=time.perf_counter()-t
    print('A65_GRADIENT',grad,flush=True)
    jobs=propose(plans,out,dg,gg,guards);del boundary,native,dg,gg,guards
    raw=plans[5].read_bytes()
    def evaluate(item,full):
        label,data,n=item
        name='a65_'+('full_' if full else 'screen_')+label
        path=out/(name+'.bin');path.write_bytes(data)
        try:
            return train_values(TextRuntime(fast,[*plans[:5],path,*plans[6:]],out),name,
                prefixes if full else ps,samples if full else ss,tokenizer,recipe,head,copy)
        finally:path.unlink(missing_ok=True)
    def improved(q,ref):
        return q['both_correct']>=ref['both_correct'] and q['first_correct']>=ref['first_correct'] and q['global_ce']<ref['global_ce']-1e-7 and rank_key(q)<rank_key(ref)
    rows=[];eligible=[]
    for item,(c,m) in zip(jobs,ordered(lambda x:evaluate(x,False),jobs,workers)):
        label,data,n=item;q=pair_rank(c,m,local,sw)
        lost=int((anchor[mask]&(m<=0)).sum());fail=int((anchor[mask]&(m<reserve[mask])).sum())
        rows.append({'label':label,'changed_coefficients':n,'metrics':q,'lost':lost,'reserve_fail':fail})
        if not lost and not fail and improved(q,screen_before):eligible.append((rank_key(q),label,item))
    best=before;best_raw=raw;selected=None;final_m=base_m;final_ce=base_ce
    shortlist=sorted(eligible,key=lambda v:v[:2])[:3]
    for v,(c,m) in zip(shortlist,ordered(lambda x:evaluate(x[2],True),shortlist,workers)):
        q=pair_rank(c,m,pairs,weights);lost=int((anchor&(m<=0)).sum());fail=int((anchor&(m<reserve)).sum())
        next(x for x in rows if x['label']==v[1]).update(full=q,full_lost=lost,full_reserve_fail=fail)
        if not lost and not fail and improved(q,before) and rank_key(q)<rank_key(best):
            best=q;best_raw=v[2][1];selected=v[1];final_m=m;final_ce=c
    graph=out/'A65_NRA_GRAPH.bin';graph.write_bytes(best_raw)
    assert len(best_raw)==len(raw)
    fit={'before':before,'after':best,'selected':selected,'gradient':grad,
         'boundary_cache':meta,'proposals':rows,'screen_prefixes':len(ps),
         'full_samples':len(samples),'full_candidates':len(shortlist),
         'changed_coefficients':int(np.count_nonzero(np.frombuffer(raw,dtype='<f4')!=np.frombuffer(best_raw,dtype='<f4'))),
         'parent_graph_sha':sha(plans[5]),'graph_sha':sha(graph),'fit_seconds':time.perf_counter()-start}
    return graph,fit,final_ce,final_m
