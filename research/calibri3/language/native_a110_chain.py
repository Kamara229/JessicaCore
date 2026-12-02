"""A10.10: bounded sequential packed transactions in one CI.
Every transaction recomputes full TRAIN gradients and validates exact native
scores, cache and generation before advancing. Rejection stops the chain.
"""
import json,shutil,time
import numpy as np
from .native_a108_core_fit import fit_core
from .native_a109_checkpoint import extend_reserve
from .native_a105_progress_gate import progress_gate
from .native_a64_relation_plan import pair_rank
from .native_route_learning import sha,train_values
from .native_route_audit import compare
from .native_c3p4_audit import extract
from .native_text_bridge import TextRuntime
from .native_language_pilot import totals
from .native_skill_retention import retained

MODES=('sequential','parallel')
PROTECTED=('TRAIN','AUG','REPLAY','BIND_TRAIN')

def self_test():
    from .native_a109_checkpoint import self_test as checkpoint_test
    checkpoint_test()
    # Root validity must be judged with the original reserve, not a later
    # tightened reserve. The current transaction uses the tightened reserve.
    a=np.array([.012,-1.67,.6,.7])
    b=np.array([.08,-1.47,.6,.7])
    c=np.array([.06,-1.33,.6,.7])
    r=np.array([.006,0,.02,.02])
    rr=extend_reserve(a,b,r)
    pairs=[[0,1],[2,3]]
    assert progress_gate(a,b,c,pairs,rr,pairs[0])['research_step_eligible']
    assert progress_gate(a,a,c,pairs,r,pairs[0])['research_step_eligible']
    assert not progress_gate(a,a,c,pairs,rr,pairs[0])['original_valid']
    print('A110_TRANSACTION_SELF_TEST_OK',flush=True)

def run_chain(plans,c,v,reserve,root,root_reserve,checkpoint,checkpoint_dir,immutable,
              recipe,tokenizer,head,copy,prefixes,samples,pairs,evaluation,hf,backend,warm,
              fast,early,experimental,normal,plain,role,out,workers,denom,focus_pair,root_previous,optimized=False,parallel_eval=False,cached_eval=False,gradient_proof=False,core_gradient_proof=False):
    assert not core_gradient_proof or (gradient_proof and not cached_eval)
    assert not gradient_proof or (parallel_eval and not cached_eval)
    assert not cached_eval or parallel_eval
    assert not parallel_eval or optimized
    self_test()
    start=time.perf_counter()
    weights=np.asarray([s[3] for s in samples])
    source=out.parent.parent/'inputs'/'a109'
    proof_path=source/'A109_REPORT.json';bank=source/'A109_BANK.c3pk'
    proof=json.loads(proof_path.read_text())
    assert proof['stage']=='A10.9' and proof['source_run']==46773859236
    assert proof['parent_run']==46509263403 and proof['role_run']==46547581249
    assert proof['role_sha']==sha(role) and proof['head_sha']==sha(head)
    assert proof['root_plan_shas']==[sha(p) for p in root[0]]
    assert proof['parent_plan_shas']==[sha(p) for p in plans]
    assert proof['research_checkpoint_eligible'] and not proof['candidate_accepted']
    assert {k for k,x in proof['gates'].items() if not x}=={'pair_accuracy_gain','focused_pair_crossing'}
    assert proof['fit']['target_pair']==list(focus_pair) and proof['fit']['selected']=='core_4_8'
    assert bank.stat().st_size==plans[0].stat().st_size and sha(bank)!=sha(plans[0])
    current=[bank,*plans[1:]]
    assert [sha(p) for p in current]==proof['plan_shas']
    def rt(exe,ps):return TextRuntime(exe,ps,out,{'C3_A910_ROLE_PLAN':str(role)})
    nc,nm=train_values(rt(normal,current),'a110_source',prefixes,samples,tokenizer,recipe,head,copy)
    assert pair_rank(c,v,pairs,weights)==proof['paired_train']['before']
    assert pair_rank(nc,nm,pairs,weights)==proof['paired_train']['after']
    assert progress_gate(root[2],v,nm,pairs,reserve,focus_pair)==proof['progress_gate']
    corrected=progress_gate(root[2],root[2],nm,pairs,root_reserve,focus_pair)
    assert corrected['research_step_eligible']
    assert proof['native_train']['lost']==proof['native_train']['reserve_fail']==0
    assert int((nm>0).sum())==proof['native_train']['correct_after']
    assert proof['paired_train']['after']['global_ce']<proof['paired_train']['before']['global_ce']
    previous={}
    for mode in MODES:
        path=source/(mode+'_candidate.json')
        previous[mode]=json.loads(path.read_text())
        assert totals(previous[mode])==proof['after'][mode]
        assert [x['id'] for x in previous[mode]]==[x['id'] for x in evaluation]
        immutable[path]=sha(path)
    assert checkpoint['after']==proof['before']
    immutable[proof_path]=sha(proof_path);immutable[bank]=sha(bank)
    reserve=extend_reserve(v,nm,reserve)
    required={k:{x['id'] for x in previous[k]+root_previous[k] if x['split'] in PROTECTED and x['exact_EOS']} for k in MODES}
    if optimized:
        from .native_a111_resume import resume
        current,nc,nm,reserve,previous,required=resume(current,nc,nm,reserve,root,root_reserve,proof,previous,required,immutable,
            recipe,tokenizer,head,copy,prefixes,samples,pairs,normal,role,out,focus_pair)
    if parallel_eval:
        source110=json.loads((out.parent.parent/'inputs'/'a110'/'A110_REPORT.json').read_text())
        current,nc,nm,reserve,previous,required=resume(current,nc,nm,reserve,root,root_reserve,source110,previous,required,immutable,
            recipe,tokenizer,head,copy,prefixes,samples,pairs,normal,role,out,focus_pair,stage='A111')
    cache_session=None
    if cached_eval:
        source111=json.loads((out.parent.parent/'inputs'/'a111'/'A111_REPORT.json').read_text())
        current,nc,nm,reserve,previous,required=resume(current,nc,nm,reserve,root,root_reserve,source111,previous,required,immutable,
            recipe,tokenizer,head,copy,prefixes,samples,pairs,normal,role,out,focus_pair,stage='A114')
        assert sha(current[0])=='588062724946f355a534454e3b62d2fa3ca0f55d1f03e091b4139de9e42992c9'
        from .native_a115_cached_eval import CacheSession
        cache_session=CacheSession(current,recipe,tokenizer,head,copy,role,prefixes,samples,experimental,out)
    if gradient_proof:
        from .native_a65_nra_boundary import capture
        if core_gradient_proof:
            from .native_a117_core_gradient_proof import prove
        else:
            from .native_a116_gradient_proof import prove
        boundary,reference,_=capture(current,recipe,tokenizer,head,copy,prefixes,fast,early,out)
        del reference
        native=extract(rt(experimental,current),'a117_reference' if core_gradient_proof else 'a116_reference',prefixes,tokenizer,recipe,head,'context_scores',copy)
        from .native_a61_joint_learning import score_rows
        pc,pm=score_rows(native,samples)
        assert np.array_equal(pc,nc) and np.array_equal(pm,nm)
        prove(current,recipe,warm,copy,role,prefixes,samples,pairs,boundary,native,reserve,focus_pair,workers,out)
        assert all(sha(p)==s for p,s in immutable.items())
        return
    initial_c,initial_m=nc.copy(),nm.copy()
    initial_shas=[sha(p) for p in current]
    initial_totals={k:totals(previous[k]) for k in MODES}
    rows=[];accepted=0;stop='budget'
    stage_tag='A115' if cached_eval else ('A114' if parallel_eval else ('A111' if optimized else 'A110'))
    dest=out/(stage_tag+'_BANK.c3pk')
    def publish():
        shutil.copyfile(current[0],dest)
        assert sha(dest)==sha(current[0])
        for k in MODES:(out/(k+'_candidate.json')).write_text(json.dumps(previous[k],ensure_ascii=False,indent=2))
    publish()
    for step in (1,2):
        tag=f'{stage_tag}_{step}'
        candidate,fit,expected_c,expected_m=fit_core(current,recipe,tokenizer,head,copy,prefixes,samples,pairs,
            fast,out,workers,nc,nm,reserve,warm=warm,early=early,experimental=experimental,role=role,
            focus_pair=focus_pair,root=root,tag=tag,optimized=optimized,parallel_eval=parallel_eval,cache_session=cache_session)
        if fit['selected'] is None:
            rows.append(dict(step=step,committed=False,reason='no_train_candidate',fit=fit))
            stop='no_train_candidate';break
        tc,tm=train_values(rt(normal,candidate),tag+'_final',prefixes,samples,tokenizer,recipe,head,copy)
        assert np.array_equal(tc,expected_c) and np.array_equal(tm,expected_m)
        a,b=pair_rank(nc,nm,pairs,weights),pair_rank(tc,tm,pairs,weights)
        pg=progress_gate(root[2],nm,tm,pairs,reserve,focus_pair)
        cache=compare(extract(rt(normal,candidate),tag+'_cache',prefixes[:12],tokenizer,recipe,head,'context_scores',copy),
                      extract(rt(plain,candidate),tag+'_plain',prefixes[:12],tokenizer,recipe,head,'context_scores',copy))
        gen={k:rt(normal,candidate).generate(tag+'_'+k,evaluation,tokenizer,recipe,head,hf,backend,k,copy=copy) for k in MODES}
        before={k:totals(previous[k]) for k in MODES};after={k:totals(gen[k][0]) for k in MODES}
        bpp=8*(sum(p.stat().st_size for p in candidate)+sum(p.stat().st_size for p in (head,copy,recipe,tokenizer,normal,role)))/denom
        missed=retained(gen,required)
        changed=[i for i in range(len(current)) if sha(candidate[i])!=sha(current[i])]
        gates=dict(physical_change=changed==[0] and candidate[0].stat().st_size==current[0].stat().st_size,
            global_ce=b['global_ce']<a['global_ce']-1e-7,
            pair_nonregression=b['both_correct']>=a['both_correct'] and b['first_correct']>=a['first_correct'],
            progress=pg['research_step_eligible'],root_guard=progress_gate(root[2],root[2],tm,pairs,root_reserve,focus_pair)['research_step_eligible'],
            cache=cache['bitwise_equal'],mastered=not any(missed.values()),
            replay=all(after[k]['REPLAY']['exact_EOS']==32 for k in MODES),
            generation_nonregression=all(after[k][s]['exact_EOS']>=before[k][s]['exact_EOS'] for k in MODES for s in before[k]),
            eos_utf8=all(after[k][s]['EOS']>=before[k][s]['EOS'] and after[k][s]['invalid_utf8']<=before[k][s]['invalid_utf8'] and after[k][s]['empty']<=before[k][s]['empty'] for k in MODES for s in before[k]),
            bpp=bpp<=.7,immutable=all(sha(p)==s for p,s in immutable.items()))
        ok=all(gates.values())
        row=dict(step=step,committed=ok,fit=fit,gates=gates,before=a,after=b,progress=pg,bpp=bpp,
                 plan_shas=[sha(p) for p in candidate],generation_before=before,generation_after=after,missed=missed)
        rows.append(row)
        print(stage_tag+'_TRANSACTION',json.dumps(row,allow_nan=False),flush=True)
        assert gates['immutable']
        if not ok:stop='guard_rejected';break
        reserve=extend_reserve(nm,tm,reserve)
        nc,nm=tc,tm;current=candidate;accepted+=1
        immutable[current[0]]=sha(current[0])
        previous={k:gen[k][0] for k in MODES}
        for k in MODES:required[k].update(x['id'] for x in previous[k] if x['split'] in PROTECTED and x['exact_EOS'])
        publish()
        if pg['target_complete']:stop='target_crossed';break
    assert all(sha(p)==s for p,s in immutable.items())
    assert sha(dest)==sha(current[0])
    if cache_session is not None:
        cache_session.check(current)
        cache_session.close()
    cumulative=progress_gate(root[2],root[2],nm,pairs,root_reserve,focus_pair)
    assert cumulative['research_step_eligible']
    result=dict(stage='A10.15' if cached_eval else ('A10.14' if parallel_eval else ('A10.11' if optimized else 'A10.10')),source_run=46859063221 if cached_eval else (46826971894 if parallel_eval else (46806922943 if optimized else 46795335011)),root_plan_shas=[sha(p) for p in root[0]],
        parent_plan_shas=initial_shas,plan_shas=[sha(p) for p in current],role_sha=sha(role),head_sha=sha(head),
        parent_run=46509263403,role_run=46547581249,focus_pair=list(focus_pair),
        transactions=rows,committed_transactions=accepted,stop_reason=stop,
        paired_train=dict(before=pair_rank(initial_c,initial_m,pairs,weights),after=pair_rank(nc,nm,pairs,weights)),
        root_paired_train=pair_rank(root[1],root[2],pairs,weights),cumulative_progress=cumulative,
        corrected_a109_cumulative=corrected,native_train=dict(correct_before=int((initial_m>0).sum()),correct_after=int((nm>0).sum()),
            lost=int(((initial_m>0)&(nm<=0)).sum()),reserve_fail=int(((nm>0)&(nm<reserve)).sum())),
        before=initial_totals,after={k:totals(previous[k]) for k in MODES},
        bpp=8*(sum(p.stat().st_size for p in current)+sum(p.stat().st_size for p in (head,copy,recipe,tokenizer,normal,role)))/denom,
        optimized=optimized,parallel_eval=parallel_eval,cached_eval=cached_eval,elapsed_seconds=time.perf_counter()-start,immutable=True,research_checkpoint_eligible=accepted>0,
        candidate_accepted=False,research_promotion_eligible=False,
        limitations='Two sequential TRAIN transactions at most; no new holdout, J7, CPU benchmark or runtime RAM result.')
    raw=json.dumps(result,allow_nan=False)
    (out/(stage_tag+'_REPORT.json')).write_text(raw+'\n')
    print(stage_tag+'_REPORT',raw,flush=True)

if __name__=='__main__':
    self_test()
