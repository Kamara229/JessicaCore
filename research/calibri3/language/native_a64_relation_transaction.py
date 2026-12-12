"""A6.4 native transaction: select NRA edits on TRAIN, independently verify
the physical graph with ordinary compact inference and both generation modes.
The caller supplies the verified accepted parent and inherited margin floor."""
import json,time
import numpy as np
from .native_a64_relation_learning import binding_pairs,train_relations
from .native_a64_relation_plan import pair_rank,rank_key
from .native_route_learning import sha,train_values
from .native_route_audit import compare
from .native_c3p4_audit import extract
from .native_text_bridge import TextRuntime
from .native_experiment_parallel import ordered,capacity
from .native_language_pilot import totals
from .native_skill_retention import retained

def run_relation_transaction(plans,recipe,tokenizer,head,copy,prefixes,samples,
                             evaluation,hf,backend,prior,previous,parent_report,
                             parent_version,parent_run,normal,plain,fast,out,denom,
                             base_ce,base_m,legacy_floor,workers,*,stage='A6.4',fit_fn=train_relations):
    start=time.perf_counter()
    inputs={p:sha(p) for p in (*plans,recipe,tokenizer,head,copy)}
    modes=('sequential','parallel')
    before={m:totals(previous[m]) for m in modes}
    assert before==parent_report['after']
    assert all([x['id'] for x in previous[m]]==[x['id'] for x in evaluation] for m in modes)
    weights=np.asarray([s[3] for s in samples]);anchor=base_m>0
    assert len(base_m)==len(base_ce)==len(legacy_floor)==len(samples)
    assert np.isfinite(legacy_floor).all() and np.all(legacy_floor>=0)
    assert abs(float(np.average(base_ce,weights=weights))-parent_report['native_train']['weighted_ce_after'])<1e-9
    assert int(anchor.sum())==parent_report['native_train']['correct_after']
    # Preserve the exact inherited floor, or the current margin if a single
    # already documented deficit exists. Never allow a new deficit.
    old_deficit=anchor&(base_m<legacy_floor)
    reserve=np.maximum(np.where(anchor,np.minimum(base_m*.5,.02),0.),np.minimum(legacy_floor,base_m))
    reserve=np.where(anchor,reserve,0.)
    assert int(old_deficit.sum())<=1
    pairs=binding_pairs(prefixes,samples,evaluation,hf,backend)
    physical,fit,expected_ce,expected_m=fit_fn(plans,recipe,tokenizer,head,copy,prefixes,samples,pairs,fast,out,workers,base_ce,base_m,reserve)
    candidate=list(physical) if isinstance(physical,(tuple,list)) else [*plans[:5],physical,*plans[6:]]
    graph=candidate[5]
    assert len(candidate)==len(plans)==8
    assert all(candidate[i]==plans[i] for i in (1,3,4,6,7))
    assert all(a.stat().st_size==b.stat().st_size for a,b in zip(candidate,plans))
    rt=TextRuntime(normal,candidate,out)
    ce,m=train_values(rt,'a64_final_native',prefixes,samples,tokenizer,recipe,head,copy)
    assert np.array_equal(ce,expected_ce) and np.array_equal(m,expected_m)
    ps=prefixes[:12]
    a=extract(rt,'a64_cached',ps,tokenizer,recipe,head,'context_scores',copy)
    b=extract(TextRuntime(plain,candidate,out),'a64_plain',ps,tokenizer,recipe,head,'context_scores',copy)
    parity=compare(a,b);assert parity['bitwise_equal']
    def generate(mode):
        return TextRuntime(normal,candidate,out).generate('a64_'+mode,evaluation,tokenizer,recipe,head,hf,backend,mode,copy=copy)
    gen=dict(zip(modes,ordered(generate,modes,min(2,max(1,capacity()//2)))))
    after={mode:totals(v[0]) for mode,v in gen.items()}
    for mode,(rows,_) in gen.items():
        (out/(mode+'_candidate.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    required={mode:{v['id'] for v in previous[mode] if v['split'] in ('TRAIN','AUG','REPLAY','BIND_TRAIN') and v['exact_EOS']} for mode in modes}
    missed=retained(gen,required)
    independent=('COMPOSE','PARAPHRASE','FRESH','BIND_TEST')
    splits=('REPLAY','TRAIN','COMPOSE','PARAPHRASE','AUG','FRESH','BIND_TRAIN','BIND_TEST')
    count=lambda a,mode,k:a[mode][k]['exact_EOS']
    total=lambda a,ks:sum(count(a,mode,k) for mode in modes for k in ks)
    bpp=8*(sum(p.stat().st_size for p in candidate)+recipe.stat().st_size+tokenizer.stat().st_size+normal.stat().st_size+head.stat().st_size+copy.stat().st_size)/denom
    p0=pair_rank(base_ce,base_m,pairs,weights);p1=pair_rank(ce,m,pairs,weights)
    new_deficit=anchor&(m<legacy_floor)
    gates={'parent_reproduced':True,'physical_graph_change':sha(graph)!=sha(plans[5]),
           'full_native_train_improved':p1['global_ce']<p0['global_ce']-1e-7,
           'paired_semantic_progress':rank_key(p1)<rank_key(p0),
           'first_token_nonregression':p1['first_correct']>=p0['first_correct'],
           'both_orders_nonregression':p1['both_correct']>=p0['both_correct'],
           'native_train_tokens_retained':not bool((anchor&(m<reserve)).any()),
           'no_accumulated_legacy_margin_deficit':not bool((new_deficit&~old_deficit).any()) and not bool((old_deficit&(m<base_m)).any()),
           'cache_parity':parity['bitwise_equal'],'mastered_rows_retained':not any(missed.values()),
           'replay32':all(count(after,mode,'REPLAY')==32 for mode in modes),
           'no_eos_utf8_regression':all(after[mode][k]['EOS']>=before[mode][k]['EOS'] and after[mode][k]['invalid_utf8']<=before[mode][k]['invalid_utf8'] and after[mode][k]['empty']<=before[mode][k]['empty'] for mode in modes for k in splits),
           'overall_nonregression':total(after,splits)>=total(before,splits),
           'bounded_independent_dev':all(count(after,mode,k)>=count(ref,mode,k)-1 for ref in (before,prior['before']) for mode in modes for k in independent) and all(total(after,independent)>=total(ref,independent)-1 for ref in (before,prior['before'])),
           'bpp':bpp<=.7,'immutable_inputs':all(sha(p)==h for p,h in inputs.items())}
    if stage in ('A7.1','A7.2','A7.3'):
        gates.update(physical_core_change=sha(candidate[0])!=sha(plans[0]),physical_gt_change=sha(candidate[2])!=sha(plans[2]),joint_gradient=fit['gradient']['joint_loss'])
    if stage=='A8':
        gates.pop('physical_graph_change')
        gates.update(physical_core_change=sha(candidate[0])!=sha(plans[0]),
                     frozen_sidecars=all(sha(candidate[i])==sha(plans[i]) for i in range(1,len(plans))),
                     actual_pair_accuracy_gain=p1['both_correct']>p0['both_correct'] or p1['first_correct']>p0['first_correct'])
    result={'stage':stage,'accepted_parent':parent_version,'parent_run':parent_run,
            'parent_bank_sha':sha(plans[0]),'bank_sha':sha(candidate[0]),'head_sha':sha(head),'parent_gt_sha':sha(plans[2]),'gt_sha':sha(candidate[2]),
            'parent_graph_sha':sha(plans[5]),'graph_sha':sha(graph),'fit':fit,
            'paired_train':{'before':p0,'after':p1,'pairs':len(pairs)},
            'native_train':{'weighted_ce_before':p0['global_ce'],'weighted_ce_after':p1['global_ce'],'correct_before':int(anchor.sum()),'correct_after':int((m>0).sum()),'lost':int((anchor&(m<=0)).sum()),'reserve_fail':int((anchor&(m<reserve)).sum())},
            'legacy_margin':{'deficit_before':int(old_deficit.sum()),'deficit_after':int(new_deficit.sum()),'repaired':int((old_deficit&~new_deficit).sum())},
            'before':before,'after':after,'missed':missed,'bpp':bpp,'gates':gates,
            'native_eval':{mode:v[1] for mode,v in gen.items()},'wall_seconds':time.perf_counter()-start,
            'research_promotion_eligible':all(gates.values()),'candidate_accepted':False,
            'limitations':('Joint upper-layer FFN code, GT and NRA updates; no fresh holdout or J7.' if stage in ('A7.1','A7.2','A7.3') else 'Existing NRA graph coefficients only; paired TRAIN objective and exact native guard. No fresh holdout or J7.')}
    if stage=='A8':
        result['parent_research_only']=True
        result['limitations']='Core-only physical group reassignment on research-eligible A7.3; no fresh holdout or J7. A CE-only improvement is not sufficient for promotion.'
    label=stage.replace('.','')+'_REPORT'
    def numpy_scalar(v):
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v).__name__)
    serialized=json.dumps(result,default=numpy_scalar,allow_nan=False)
    (out/(label+'.json')).write_text(serialized+'\n')
    print(label,serialized,flush=True)
    assert gates['immutable_inputs']
    return result
