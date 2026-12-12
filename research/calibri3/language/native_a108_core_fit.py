"""A10.8 core-only TRAIN adaptation after the A10.7 intervention.
Full-TRAIN gradients, packed-code transactions, frozen GT/NRA/role.
The first-order screen is not a guarantee: exact native validation decides.
"""
import json,time,shutil
import numpy as np
import torch
from .native_a65_nra_boundary import capture
from .native_a71_joint_gradient import FIELDS,joint_gradients,split_guard
from .native_margin_feasible_moves import delta
from .native_a102_compensating_search import compensated_sets
from .native_adaptive_codes import export
from .native_a912_query_proposals import load_role
from .native_c3p4_audit import extract
from .native_a61_joint_learning import score_rows
from .native_a64_relation_plan import pair_rank
from .native_a105_progress_gate import progress_gate
from .native_route_learning import train_values,sha
from .native_text_bridge import TextRuntime

@torch.no_grad()
def core_pool(dg,guards,state):
    offset=state.get('core_gradient_offset',len(FIELDS)+1)
    assert offset in (0,len(FIELDS)+1) and len(dg)==offset+len(state['matrices'])
    split=[(s,split_guard(g,dg)) for s,g in guards]
    assert split[-1][0]==0.
    slack=[max(0.,s) for s,_ in split[:-1]]
    pool={}
    for j,(m,k,layer) in enumerate(zip(state['matrices'],state['ids'],state['layer_ids'])):
        z=offset+j
        loss=delta(m,dg[z]);ce=-delta(m,split[-1][1][z])
        margins=[delta(m,v[z]) for _,v in split[:-1]]
        valid=torch.ones_like(loss,dtype=torch.bool)
        valid.scatter_(-1,m.codes.long()[...,None],False)
        safe=valid&(ce<=0)&(loss<0)
        risk=torch.zeros_like(loss)
        for s,change in zip(slack,margins):
            safe &= change>=-.25*s
            risk+=torch.relu(-change-.25*s)/(s+.001)
        ranks=[((loss+2*torch.relu(ce)+.001*risk).masked_fill(~(valid&(loss<0)),torch.inf),3),
               (loss.masked_fill(~safe,torch.inf),3),
               ((ce+.1*torch.relu(loss)).masked_fill(~(valid&(ce<0)),torch.inf),3)]
        for change in margins:
            ranks.append(((-change+.1*torch.relu(loss)+.1*torch.relu(ce)).masked_fill(~(valid&(change>0)),torch.inf),1))
        for rank,limit in ranks:
            for _ in range(limit):
                value,idx=rank.flatten().min(0)
                if not torch.isfinite(value):break
                group,code=divmod(int(idx),loss.shape[-1])
                rank[group//m.codes.shape[1]].fill_(torch.inf)
                pool[(k,group,code)]=dict(matrix_index=j,matrix=k,layer=layer,group=group,new_code=code,
                    predicted=float(loss.flatten()[idx]),guard_cost=float(ce.flatten()[idx]),
                    individual_margin_delta=[float(v.flatten()[idx]) for v in margins])
    return list(pool.values()),slack

def feasible_sets(pool,slack):
    # Keep compensation moves even when they worsen the focused objective.
    # Require the *combined* predicted full-TRAIN CE to improve.
    sets=compensated_sets(pool,slack,budgets=(1,2,4,8),width=12)
    out=[]
    for budget,choices in sorted(sets.items()):
        valid=[x for x in choices if sum(r['predicted'] for r in x)<0 and
               sum(r['guard_cost'] for r in x)<0 and
               np.all(np.sum([r['individual_margin_delta'] for r in x],axis=0)>=-.25*np.asarray(slack))]
        if valid:out.append(min(valid,key=lambda x:sum(r['predicted'] for r in x)))
    return out

def self_test():
    def mv(i,l,c,d):
        return dict(matrix=1,group=i,new_code=1,predicted=l,guard_cost=c,individual_margin_delta=[d])
    a,b=mv(0,-2.,.3,-1.),mv(1,.2,-.4,1.)
    result=feasible_sets([a,b],[.01])
    assert len(result)==1 and result[0]==[a,b]
    assert feasible_sets([a],[.01])==[]
    print('A108_CORE_SELF_TEST_OK',flush=True)

def fit_core(plans,recipe,tokenizer,head,copy,prefixes,samples,pairs,fast,out,workers,c,v,reserve,*,warm,early,experimental,role,focus_pair,root=None,tag='A108',optimized=False,parallel_eval=False,cache_session=None):
    self_test()
    assert tag in ('A108','A109','A110_1','A110_2','A111_1','A111_2','A114_1','A114_2','A115_1','A115_2')
    assert optimized==tag.startswith(('A111_','A114_','A115_'))
    assert parallel_eval==tag.startswith(('A114_','A115_'))
    assert (cache_session is not None)==tag.startswith('A115_')
    assert (root is None)==(tag=='A108')
    root_plans,root_c,root_v=(plans,c,v) if root is None else root
    start=time.perf_counter()
    weights=np.asarray([s[3] for s in samples])
    before=pair_rank(c,v,pairs,weights)
    proof_path=out.parent.parent/'inputs'/'a107'/'A107_REPORT.json'
    proof=json.loads(proof_path.read_text())
    assert proof['stage']=='A10.7' and proof['immutable'] and not proof['candidate_accepted']
    assert proof['parent_run']==46509263403 and proof['role_run']==46547581249
    assert proof['role_sha']==sha(role) and proof['parent_plan_shas']==[sha(p) for p in root_plans]
    assert proof['target']==list(focus_pair)==[1200,1204] and proof['rows'][0]['metrics']==pair_rank(root_c,root_v,pairs,weights)
    assert proof['rows'][0]['target_margins']==root_v[focus_pair].tolist()
    assert len(proof['rows'])==8 and all(x['global_ce_delta']>0 for x in proof['rows'][1:])
    assert proof['factorial_ce']['core']>.99*proof['rows'][7]['global_ce_delta']
    frozen={p:sha(p) for p in (*root_plans,*plans,head,copy,recipe,tokenizer,role,proof_path)}
    assert len(samples)==1232
    assert set(s[0] for s in samples)==set(range(len(prefixes)))
    phase_start=time.perf_counter()
    if cache_session is None:
        boundary,reference,meta=capture(plans,recipe,tokenizer,head,copy,prefixes,fast,early,out)
        del reference
        native=extract(TextRuntime(experimental,plans,out,{'C3_A910_ROLE_PLAN':str(role)}),tag.lower()+'_reference',prefixes,tokenizer,recipe,head,'context_scores',copy)
    else:
        baseline=None
        if cache_session.meta is None:
            baseline,reference,_=capture(plans,recipe,tokenizer,head,copy,prefixes,fast,early,out)
            del reference
        boundary,native,meta=cache_session.reference(plans,tag.lower(),baseline)
        del baseline
    nc,nm=score_rows(native,samples)
    assert np.array_equal(nc,c) and np.array_equal(nm,v)
    timings={'capture_reference_seconds':time.perf_counter()-phase_start}
    phase_start=time.perf_counter()
    roles,_=load_role(role)
    torch.set_num_threads(workers)
    dg,gg,guards,grad,state=joint_gradients(plans,recipe,warm,copy,prefixes,samples,pairs,boundary,native,reserve,
        first_layer=7,independent_roles=roles,pair_margin_objective=True,focus_pair=focus_pair,global_ce_guard=True,batch_prefixes=4 if optimized else 2,skip_protected_grad=optimized)
    timings['gradient_seconds']=time.perf_counter()-phase_start
    phase_start=time.perf_counter()
    del boundary,native,gg
    assert grad['samples']==len(samples)
    print(tag+'_FULL_GRADIENT',grad,flush=True)
    pool,slack=core_pool(dg,guards,state)
    choices=feasible_sets(pool,slack)
    del dg,guards
    timings['search_seconds']=time.perf_counter()-phase_start
    phase_start=time.perf_counter()
    raw=plans[0].read_bytes();mats=state['matrices'];ids=state['ids']
    rows=[];best_gain=0.;best=before;best_c=c;best_m=v;selected=None
    dest=out/(tag+'_BANK.c3pk')
    shutil.copyfile(plans[0],dest)
    pending=[]
    for i,chosen in enumerate(choices):
        label=f'core_{i+1}_{len(chosen)}'
        bank=out/(label+'_BANK.c3pk')
        assert len({(r['matrix'],r['group']) for r in chosen})==len(chosen)
        try:
            for r in chosen:mats[r['matrix_index']].codes.flatten()[r['group']]=r['new_code']
            physical=export(raw,mats,ids,bank,True)
            assert sum(x['reassigned_groups'] for x in physical)==len(chosen)
            assert bank.stat().st_size==len(raw)
        finally:
            for m in mats:m.codes.copy_(m.initial_codes)
        trial=[bank,*plans[1:]]
        pending.append((label,bank,chosen,physical,trial))
    if cache_session is not None:
        values,layout=cache_session.evaluate([x[4] for x in pending],tag.lower())
    elif parallel_eval:
        from .native_a114_candidate_eval import evaluate
        values,layout=evaluate([x[4] for x in pending],recipe,tokenizer,head,copy,role,prefixes,samples,experimental,out,tag.lower())
    else:
        layout=None
        values=[train_values(TextRuntime(experimental,trial,out,{'C3_A910_ROLE_PLAN':str(role)}),
            tag.lower()+'_'+label,prefixes,samples,tokenizer,recipe,head,copy) for label,bank,chosen,physical,trial in pending]
    for (label,bank,chosen,physical,trial),(nc,nm) in zip(pending,values):
        q=pair_rank(nc,nm,pairs,weights)
        pg=progress_gate(root_v,v,nm,pairs,reserve,focus_pair)
        row=dict(label=label,moves=chosen,physical=physical,metrics=q,progress_gate=pg,
                 predicted_ce_delta=sum(r['guard_cost'] for r in chosen))
        rows.append(row)
        print(tag+'_EXACT',json.dumps(row,allow_nan=False),flush=True)
        if pg['research_step_eligible'] and q['first_correct']>=before['first_correct'] and q['global_ce']<before['global_ce']-1e-7 and pg['gain']>best_gain:
            best_gain=pg['gain'];best=q;best_c=nc;best_m=nm;selected=label
            shutil.copyfile(bank,dest)
            assert sha(bank)==sha(dest)
        bank.unlink()
    timings['native_candidates_seconds']=time.perf_counter()-phase_start
    assert all(sha(p)==s for p,s in frozen.items())
    candidate=[dest,*plans[1:]]
    fit=dict(mode='full_train_core_only',optimized=optimized,parallel_eval_layout=layout,phase_seconds=timings,root_plan_shas=[sha(p) for p in root_plans],diagnosis_run=46767350736,global_ce_guard=True,staged_research_only=True,
        target_pair=list(focus_pair),selected=selected,selected_margin_gain=best_gain,before=before,after=best,
        gradient=grad,boundary_cache=meta,pool_size=len(pool),full_samples=len(samples),full_candidates=len(choices),
        proposals=rows,fit_seconds=time.perf_counter()-start)
    return candidate,fit,best_c,best_m

if __name__=='__main__':
    self_test()
