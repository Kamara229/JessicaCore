"""A9.12: direct role-pair margin optimization from verified A9.11b."""
import numpy as np
import torch
from .native_a65_nra_boundary import capture
from .native_a65_nra_gradient import gradients
from .native_a912_query_proposals import load_role
from .native_a913_joint_proposals import propose_joint
from .native_c3p4_audit import extract
from .native_a64_relation_plan import pair_rank,rank_key
from .native_a61_joint_learning import score_rows
from .native_route_learning import train_values
from .native_text_bridge import TextRuntime

def fit_pair_margins(plans,recipe,tokenizer,head,copy,prefixes,samples,pairs,
             fast,early,experimental,out,warm,base_ce,base_m,reserve,workers,seed_role):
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
    # The lower six layers are frozen. Capture their legacy pre-NRA states,
    # then compare differentiable logits against the actual warmed role runtime.
    native=extract(TextRuntime(experimental,plans,out,{'C3_A910_ROLE_PLAN':str(seed_role)}),
                   'a913_seed_reference',ps,tokenizer,recipe,head,'context_scores',copy)
    c,m=score_rows(native,ss)
    assert np.array_equal(c,base_ce[mask]) and np.array_equal(m,base_m[mask])
    torch.set_num_threads(workers)
    roles,raw=load_role(seed_role)
    dg,gg,guards,grad=gradients(plans,recipe,warm,copy,ps,ss,local,boundary,native,reserve[mask],independent_roles=roles,learn_queries=True,pair_margin_objective=True)
    jobs=propose_joint(roles,raw,dg,gg,guards)
    print('A913_GRADIENT',grad,flush=True)
    zero=out/'A913_ROLE.bin';zero.write_bytes(raw)
    def evaluate(label,path,full):
        rt=TextRuntime(experimental,plans,out,{'C3_A910_ROLE_PLAN':str(path)})
        return train_values(rt,label,prefixes if full else ps,samples if full else ss,tokenizer,recipe,head,copy)
    zc,zm=evaluate('a913_seed',zero,False)
    assert np.array_equal(zc,base_ce[mask]) and np.array_equal(zm,base_m[mask])
    def improved(q,ref):
        return q['both_correct']>=ref['both_correct'] and q['first_correct']>=ref['first_correct'] and q['global_ce']<ref['global_ce']-1e-7 and rank_key(q)<rank_key(ref)
    rows=[];eligible=[]
    for label,data,changed in jobs:
        path=out/('A913_'+label+'.bin');path.write_bytes(data)
        c,m=evaluate('a913_screen_'+label,path,False)
        q=pair_rank(c,m,local,sw)
        lost=int((anchor[mask]&(m<=0)).sum());fail=int((anchor[mask]&(m<reserve[mask])).sum())
        rows.append(dict(label=label,changed_coefficients=changed,metrics=q,lost=lost,reserve_fail=fail))
        if not lost and not fail and improved(q,screen_before):eligible.append((rank_key(q),label,path))
    best=before;selected=None;final_ce=base_ce;final_m=base_m
    for _,label,path in sorted(eligible,key=lambda v:v[:2])[:3]:
        c,m=evaluate('a913_full_'+label,path,True)
        q=pair_rank(c,m,pairs,weights)
        lost=int((anchor&(m<=0)).sum());fail=int((anchor&(m<reserve)).sum())
        next(r for r in rows if r['label']==label).update(full=q,full_lost=lost,full_reserve_fail=fail)
        if not lost and not fail and improved(q,before) and rank_key(q)<rank_key(best):
            best=q;selected=label;final_ce=c;final_m=m;zero.write_bytes(path.read_bytes())
    for label,_,_ in jobs:(out/('A913_'+label+'.bin')).unlink()
    final=zero.read_bytes()
    assert len(final)==42016 and final[:40960]==raw[:40960]
    return zero,dict(before=before,after=best,selected=selected,gradient=grad,boundary_cache=meta,proposals=rows,
                     screen_prefixes=len(ps),full_samples=len(samples),changed_coefficients=int(np.count_nonzero(np.frombuffer(final[40960:],dtype='<f4')!=np.frombuffer(raw[40960:],dtype='<f4')))),final_ce,final_m
