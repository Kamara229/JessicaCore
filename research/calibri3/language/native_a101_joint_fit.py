"""A10.1 joint physical adaptation under a direct semantic-margin objective."""
import time
import numpy as np
import torch
from .native_a65_nra_boundary import capture
from .native_a71_joint_gradient import joint_gradients,physical_candidates
import shutil
from .native_a912_query_proposals import load_role
from .native_c3p4_audit import extract
from .native_a64_relation_plan import pair_rank,rank_key
from .native_a61_joint_learning import score_rows
from .native_route_learning import train_values,sha
from .native_text_bridge import TextRuntime
from .native_experiment_parallel import ordered

def fit_a101(plans,recipe,tokenizer,head,copy,prefixes,samples,pairs,
                 fast,out,workers,base_ce,base_m,reserve,*,warm,early,experimental,role,first_layer=7,compensated=False,focus_pair=None,staged=False,global_ce_guard=False):
    if global_ce_guard and not staged:
        raise ValueError('CE-guarded adaptation requires staged mode')
    if staged and focus_pair is None:
        raise ValueError('staged adaptation requires a TRAIN focus pair')
    if staged:
        from .native_a105_progress_gate import progress_gate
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
    local_focus=None
    if focus_pair is not None:
        from .native_a103_pair_focus import pair_deficits,exact_focus_gate
        if not any(row['indices']==list(focus_pair) for row in pair_deficits(base_m,pairs)):
            raise ValueError('focus must be a failed TRAIN pair')
        local_focus=[remap[int(j)] for j in focus_pair]
    ss=[(ix[i],s,y,w) for i,s,y,w in samples if i in ix];ps=[prefixes[i] for i in chosen]
    sw=weights[mask];screen_before=pair_rank(base_ce[mask],base_m[mask],local,sw)
    boundary,native,meta=capture(plans,recipe,tokenizer,head,copy,ps,fast,early,out)
    native=extract(TextRuntime(experimental,plans,out,{'C3_A910_ROLE_PLAN':str(role)}),'a101_seed_reference',ps,tokenizer,recipe,head,'context_scores',copy)
    roles,_=load_role(role)
    c,m=score_rows(native,ss)
    assert np.array_equal(c,base_ce[mask]) and np.array_equal(m,base_m[mask])
    torch.set_num_threads(workers)
    t=time.perf_counter()
    dg,gg,guards,grad,state=joint_gradients(plans,recipe,warm,copy,ps,ss,local,boundary,native,reserve[mask],first_layer=first_layer,independent_roles=roles,pair_margin_objective=True,focus_pair=local_focus,global_ce_guard=global_ce_guard)
    grad['seconds']=time.perf_counter()-t
    print('A101_GRADIENT',grad,flush=True)
    jobs=physical_candidates(plans,out,dg,gg,guards,state,compensated=compensated);del boundary,native,dg,gg,guards,state
    print('A101_PROPOSALS',len(jobs),flush=True)
    def evaluate(item,full):
        label,candidate,details=item
        name='a101_'+('full_' if full else 'screen_')+label
        return train_values(TextRuntime(experimental,candidate,out,{'C3_A910_ROLE_PLAN':str(role)}),name,
            prefixes if full else ps,samples if full else ss,tokenizer,recipe,head,copy)
    def improved(q,ref):
        return q['both_correct']>=ref['both_correct'] and q['first_correct']>=ref['first_correct'] and q['global_ce']<ref['global_ce']-1e-7 and rank_key(q)<rank_key(ref)
    rows=[];eligible=[]
    for item,(c,m) in zip(jobs,ordered(lambda x:evaluate(x,False),jobs,workers)):
        label,candidate,details=item;q=pair_rank(c,m,local,sw)
        lost=int((anchor[mask]&(m<=0)).sum());fail=int((anchor[mask]&(m<reserve[mask])).sum())
        rows.append({'label':label,'physical_update':details,'metrics':q,'lost':lost,'reserve_fail':fail})
        if local_focus is not None:
            rows[-1]['focus_gate']=exact_focus_gate(base_m[mask],m,local,reserve[mask],local_focus)
        if staged:
            pg=progress_gate(base_m[mask],base_m[mask],m,local,reserve[mask],local_focus)
            rows[-1]['progress_gate']=pg
            if pg['research_step_eligible'] and q['first_correct']>=screen_before['first_correct'] and (not global_ce_guard or q['global_ce']<=screen_before['global_ce']):
                eligible.append(((-pg['gain'],*rank_key(q)),label,item))
        elif not lost and not fail and improved(q,screen_before) and (local_focus is None or rows[-1]['focus_gate']['eligible']):eligible.append((rank_key(q),label,item))
    best=before;best_plans=plans;selected=None;final_m=base_m;final_ce=base_ce
    best_gain=0.0
    shortlist=sorted(eligible,key=lambda v:v[:2])[:3]
    for v,(c,m) in zip(shortlist,ordered(lambda x:evaluate(x[2],True),shortlist,workers)):
        q=pair_rank(c,m,pairs,weights);lost=int((anchor&(m<=0)).sum());fail=int((anchor&(m<reserve)).sum())
        next(x for x in rows if x['label']==v[1]).update(full=q,full_lost=lost,full_reserve_fail=fail)
        focus_ok=True
        if focus_pair is not None:
            gate=exact_focus_gate(base_m,m,pairs,reserve,focus_pair)
            next(x for x in rows if x['label']==v[1])['full_focus_gate']=gate
            focus_ok=gate['eligible']
        if staged:
            pg=progress_gate(base_m,base_m,m,pairs,reserve,focus_pair)
            next(x for x in rows if x['label']==v[1])['full_progress_gate']=pg
            choose=pg['research_step_eligible'] and q['first_correct']>=before['first_correct'] and (not global_ce_guard or q['global_ce']<=before['global_ce']) and (pg['gain']>best_gain or (pg['gain']==best_gain and rank_key(q)<rank_key(best)))
            if choose:best_gain=pg['gain']
        else:
            choose=not lost and not fail and focus_ok and improved(q,before) and rank_key(q)<rank_key(best)
        if choose:
            best=q;best_plans=v[2][1];selected=v[1];final_m=m;final_ce=c
    candidate=list(best_plans)
    tag='A106' if global_ce_guard else ('A105' if staged else ('A104' if focus_pair is not None else ('A102' if compensated else 'A101')))
    for i,name in ((0,tag+'_BANK.c3pk'),(2,tag+'_GT.bin'),(5,tag+'_NRA_GRAPH.bin')):
        dest=out/name;shutil.copyfile(candidate[i],dest)
        assert sha(dest)==sha(candidate[i]) and dest.stat().st_size==plans[i].stat().st_size
        candidate[i]=dest
    for _,trial,_ in jobs:
        for i in (0,2,5):trial[i].unlink(missing_ok=True)
    fit={'global_ce_guard':global_ce_guard,'staged_research_only':staged,'selected_margin_gain':best_gain if staged else None,'compensated':compensated,'target_pair':None if focus_pair is None else list(map(int,focus_pair)),'before':before,'after':best,'selected':selected,'gradient':grad,
         'boundary_cache':meta,'proposals':rows,'screen_prefixes':len(ps),
         'full_samples':len(samples),'full_candidates':len(shortlist),
         'selected_update':next((row['physical_update'] for row in rows if row['label']==selected),None),
         'parent_graph_sha':sha(plans[5]),'graph_sha':sha(candidate[5]),'fit_seconds':time.perf_counter()-start}
    return candidate,fit,final_ce,final_m
