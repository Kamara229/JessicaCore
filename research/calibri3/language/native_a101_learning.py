"""A10.1: joint physical adaptation with fixed independent-role channels."""
import json,os
import numpy as np
from .native_accepted_a71 import load_a71
from .native_a74_physical_audit import audit
from .native_route_learning import sha,train_values
from .native_route_audit import build_routes,compare
from .native_c3p4_audit import extract
from .native_text_bridge import TextRuntime
from .native_a64_relation_learning import binding_pairs
from .native_a64_relation_plan import pair_rank
from .native_experiment_parallel import capacity
from .native_language_pilot import totals
from .native_skill_retention import retained
from .native_a101_joint_fit import fit_a101

def run_a101(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64,a65,a71,a73,a74c,out,denom):
    out=out.resolve()
    assert audit(a71,a73)['physical_scope_verified']
    plans,head,prior,p,run,ancestor,old_head=load_a71(plans,head,copy,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64,a65,a71)
    report=json.loads((a73/'A73_REPORT.json').read_text())
    assert report['research_promotion_eligible'] and all(report['gates'].values())
    assert report['parent_run']==run and report['head_sha']==sha(head)
    for i,k,suffix in ((0,'bank','BANK.c3pk'),(2,'gt','GT.bin'),(5,'graph','NRA_GRAPH.bin')):
        path=a73/('A73_'+suffix)
        assert sha(path)==report[k+'_sha'] and sha(plans[i])==report['parent_'+k+'_sha']
        assert path.stat().st_size==plans[i].stat().st_size
        plans[i]=path
    immutable={p:sha(p) for p in (*plans,head,copy,recipe,tokenizer)}
    assert not os.environ.get('C3_A9_ROLE_PLAN')
    assert not os.environ.get('C3_A910_ROLE_PLAN')
    os.environ['OMP_NUM_THREADS']='1';os.environ['OMP_DYNAMIC']='FALSE'
    proof=json.loads((out.parent.parent/'inputs'/'a910'/'A910_REPORT.json').read_text())
    assert proof['stage']=='A9.10c' and proof['parent_run']==46509263403 and all(proof['gates'].values())
    warm_dir=out.parent.parent/'inputs'/'a911'
    warm_report=json.loads((warm_dir/'A911_REPORT.json').read_text())
    warm_role=warm_dir/'A911_ROLE.bin'
    assert warm_report['stage']=='A9.11a' and warm_report['parent_run']==46509263403
    assert sha(warm_role)==warm_report['role_sha']=='a6ea10d2c0945c40af9b95e3ba77be85f9e10d26747ea9aed59cb118a66891f6'
    assert set(k for k,v in warm_report['gates'].items() if not v)=={'pair_accuracy_gain'}
    seed_dir=out.parent.parent/'inputs'/'a912'
    seed=json.loads((seed_dir/'A912_REPORT.json').read_text())
    assert seed['stage']=='A9.11b' and seed['parent_run']==46509263403
    assert seed['proof_run']==46539084209 and seed['warmup_run']==46539840009 and not seed['candidate_accepted']
    assert seed['seed_role_sha']==sha(warm_role)
    assert set(k for k,v in seed['gates'].items() if not v)=={'pair_accuracy_gain'}
    seed_role=seed_dir/'A912_ROLE.bin'
    assert sha(seed_role)==seed['role_sha']=='c762ceb87f8dff19b1e36908fa74051dfccdcc39983a60993402a99d361faf13'
    assert seed_role.stat().st_size==42016
    immutable[seed_role]=sha(seed_role)
    immutable[warm_role]=sha(warm_role)
    fast=build_routes(out,True,training_fast=True)
    experimental=build_routes(out,True,training_fast=True,independent_roles=True)
    normal=build_routes(out,True,independent_roles=True)
    def rt(exe,role=None):
        return TextRuntime(exe,plans,out,None if role is None else {'C3_A910_ROLE_PLAN':str(role)})
    orig_ce,orig_m=train_values(rt(fast),'a913_base',prefixes,samples,tokenizer,recipe,head,copy)
    _,old=train_values(TextRuntime(fast,ancestor,out),'a913_ancestor',prefixes,samples,tokenizer,recipe,old_head,copy)
    weights=np.asarray([s[3] for s in samples]);original=orig_m>0
    assert int(original.sum())==report['native_train']['correct_after']
    assert abs(float(np.average(orig_ce,weights=weights))-report['native_train']['weighted_ce_after'])<1e-9
    floor=np.where(old>0,np.minimum(old*.5,.02),0.)
    assert not (original&(orig_m<floor)).any()
    old_reserve=np.where(original,np.maximum(np.minimum(orig_m*.5,.02),np.minimum(floor,orig_m)),0.)
    wc,wm=train_values(rt(experimental,warm_role),'a913_warmup',prefixes,samples,tokenizer,recipe,head,copy)
    wa=wm>0
    assert not (original&(wm<old_reserve)).any()
    assert int(wa.sum())==warm_report['native_train']['correct_after']
    old_reserve=np.where(wa,np.maximum(old_reserve,np.maximum(np.minimum(wm*.5,.02),np.minimum(floor,wm))),0.)
    ce,m=train_values(rt(experimental,seed_role),'a913_seed',prefixes,samples,tokenizer,recipe,head,copy)
    anchor=m>0
    assert not (wa&(m<old_reserve)).any()
    assert int(anchor.sum())==seed['native_train']['correct_after']
    reserve=np.where(anchor,np.maximum(old_reserve,np.maximum(np.minimum(m*.5,.02),np.minimum(floor,m))),0.)
    pairs=binding_pairs(prefixes,samples,evaluation,hf,backend)
    assert pair_rank(orig_ce,orig_m,pairs,weights)==warm_report['paired_train']['before']
    assert pair_rank(wc,wm,pairs,weights)==warm_report['paired_train']['after']==seed['paired_train']['before']
    assert pair_rank(ce,m,pairs,weights)==seed['paired_train']['after']
    final_dir=out.parent.parent/'inputs'/'a913'
    final=json.loads((final_dir/'A913_REPORT.json').read_text())
    role=final_dir/'A913_ROLE.bin'
    assert final['stage']=='A9.12' and final['parent_run']==46509263403 and final['seed_run']==46542698705
    assert final['seed_role_sha']==sha(seed_role)
    assert sha(role)==final['role_sha']=='797634f8381f489fd86099879cba1a79eb08f1d6cd956e2c6f68a1ec3c6d375f'
    assert role.stat().st_size==42016 and not final['candidate_accepted']
    assert {k for k,v in final['gates'].items() if not v}=={'pair_accuracy_gain'}
    immutable[role]=sha(role)
    c,v=train_values(rt(normal,role),'a914_final',prefixes,samples,tokenizer,recipe,head,copy)
    assert pair_rank(ce,m,pairs,weights)==final['paired_train']['before']
    assert pair_rank(c,v,pairs,weights)==final['paired_train']['after']
    assert not (anchor&(v<reserve)).any()
    assert int((v>0).sum())==final['native_train']['correct_after']
    diagnosis=json.loads((out.parent.parent/'inputs'/'a914'/'A914_REPORT.json').read_text())
    assert diagnosis['stage']=='A9.13' and diagnosis['parent_run']==46547581249 and diagnosis['immutable']
    assert diagnosis['role_sha']==sha(role) and diagnosis['summary']['wrong_first_tokens']==31
    for row,pair in zip(diagnosis['pairs'],pairs):
        assert row['indices']==pair.tolist() and row['margins']['joint']==v[pair].tolist()
    anchor=v>0
    reserve=np.where(anchor,np.maximum(reserve,np.maximum(np.minimum(v*.5,.02),np.minimum(floor,v))),0.)
    assert not (anchor&(v<reserve)).any()
    if os.environ.get('C3_A107_FACTORIAL')=='1':
        from .native_a107_factorial import diagnose
        diagnose(plans,recipe,tokenizer,head,copy,prefixes,samples,pairs,normal,role,out,c,v,reserve,immutable)
        return
    early=build_routes(out,True,training_fast=True,early_cache=True)
    if os.environ.get('C3_A103_DIAGNOSTIC')=='1':
        from .native_a103_layer_sensitivity import diagnose
        from .native_a103_pair_focus import from_a914
        from .native_a65_nra_boundary import capture
        from .native_a912_query_proposals import load_role
        selected=sorted(set(int(j) for j in pairs.ravel()))
        chosen=sorted({samples[j][0] for j in selected})
        remap={i:j for j,i in enumerate(chosen)}
        sample_map={i:j for j,i in enumerate(selected)}
        ps=[prefixes[i] for i in chosen]
        ss=[(remap[samples[j][0]],*samples[j][1:]) for j in selected]
        local=np.asarray([[sample_map[int(j)] for j in pair] for pair in pairs])
        boundary,_,meta=capture(plans,recipe,tokenizer,head,copy,ps,fast,early,out)
        native=extract(rt(normal,role),'a103_role_reference',ps,tokenizer,recipe,head,'context_scores',copy)
        roles,_=load_role(role)
        layer_report=diagnose(plans,recipe,warm,copy,ps,ss,local,boundary,native,roles)
        for row in layer_report['rows']:
            row['sample_index']=selected[row['sample_index']]
            row['prefix_index']=chosen[row['prefix_index']]
            assert abs(row['native_margin']-float(v[row['sample_index']]))<1e-9
        focus_report=from_a914(diagnosis)
        assert layer_report['wrong_tokens']==focus_report['wrong_tokens']==31
        assert layer_report['failed_pairs']==focus_report['failed_pairs']==20
        assert {row['sample_index'] for row in layer_report['rows']}=={j for row in focus_report['ranked'] for j in row['wrong_indices']}
        assert all(sha(path)==digest for path,digest in immutable.items())
        result=dict(stage='A10.3',parent_run=46509263403,role_run=46547581249,
                    role_sha=sha(role),focus=focus_report,sensitivity=layer_report,
                    boundary_cache=meta,immutable=True,candidate_accepted=False)
        raw=json.dumps(result,allow_nan=False)
        (out/'A103_REPORT.json').write_text(raw+'\n')
        print('A103_REPORT',raw,flush=True)
        return
    focus_pair=None
    core_gradient_proof=os.environ.get('C3_A117_CORE_GRADIENT_PROOF')=='1'
    assert not (core_gradient_proof and os.environ.get('C3_A116_GRADIENT_PROOF')=='1')
    gradient_proof=core_gradient_proof or os.environ.get('C3_A116_GRADIENT_PROOF')=='1'
    cached_eval=os.environ.get('C3_A115_CACHED_EVAL')=='1'
    assert not (gradient_proof and cached_eval)
    parallel_eval=gradient_proof or cached_eval or os.environ.get('C3_A114_PARALLEL_EVAL')=='1'
    optimized=parallel_eval or os.environ.get('C3_A111_OPTIMIZED')=='1'
    chain=optimized or os.environ.get('C3_A110_CHAIN')=='1'
    parallel_proof=os.environ.get('C3_A113_PARALLEL_PROOF')=='1'
    assert not (parallel_proof and os.environ.get('C3_A112_CACHE_PROOF')=='1')
    cache_proof=parallel_proof or os.environ.get('C3_A112_CACHE_PROOF')=='1'
    assert not (cache_proof and chain)
    continued=cache_proof or chain or os.environ.get('C3_A109_CONTINUE')=='1'
    core_only=continued or os.environ.get('C3_A108_CORE_ONLY')=='1'
    ce_guard=core_only or os.environ.get('C3_A106_CE_GUARD')=='1'
    staged=ce_guard or os.environ.get('C3_A105_STAGED')=='1'
    if staged or os.environ.get('C3_A104_FOCUSED')=='1':
        from .native_a103_pair_focus import pair_deficits,exact_focus_gate
        proof=json.loads((out.parent.parent/'inputs'/'a103'/'A103_REPORT.json').read_text())
        assert proof['stage']=='A10.3' and proof['immutable'] and not proof['candidate_accepted']
        assert proof['parent_run']==46509263403 and proof['role_run']==46547581249 and proof['role_sha']==sha(role)
        ranked=pair_deficits(v,pairs)
        assert ranked==proof['focus']['ranked'] and ranked[0]['indices']==[1200,1204]
        focus_pair=ranked[0]['indices']
        if staged:
            from .native_a105_progress_gate import progress_gate,self_test
            self_test()
            prior104=json.loads((out.parent.parent/'inputs'/'a104'/'A104_REPORT.json').read_text())
            assert prior104['stage']=='A10.4' and prior104['gates']['immutable'] and not prior104['candidate_accepted']
            assert prior104['parent_run']==46509263403 and prior104['role_run']==46547581249 and prior104['role_sha']==sha(role)
            assert prior104['parent_plan_shas']==[sha(p) for p in plans]
            assert prior104['fit']['target_pair']==focus_pair and prior104['fit']['selected'] is None
            assert prior104['paired_train']['before']==pair_rank(c,v,pairs,weights)
            assert prior104['native_train']['correct_before']==int(anchor.sum())
    root=None;checkpoint=None;checkpoint_dir=None
    root_reserve=reserve.copy()
    if continued:
        from .native_a109_checkpoint import load_checkpoint
        plans,c,v,reserve,root,checkpoint,checkpoint_dir=load_checkpoint(plans,recipe,tokenizer,head,copy,prefixes,samples,pairs,normal,role,out,c,v,reserve,focus_pair,immutable)
        anchor=v>0
    if cache_proof:
        if parallel_proof:
            from .native_a113_parallel_proof import prove
        else:
            from .native_a112_cache_proof import prove
        # Root and A10.8 are immutable, already verified physical banks.
        assert len(prefixes)==846 and len(samples)==1232
        prove(root[0],plans,recipe,tokenizer,head,copy,role,prefixes,out,experimental)
        assert all(sha(p)==digest for p,digest in immutable.items())
        return
    plain=build_routes(out,False,independent_roles=True)
    if chain:
        from .native_a110_chain import run_chain
        root_previous={k:json.loads((final_dir/(k+'_candidate.json')).read_text()) for k in ('sequential','parallel')}
        assert {k:totals(x) for k,x in root_previous.items()}==final['after']==report['after']
        run_chain(plans,c,v,reserve,root,root_reserve,checkpoint,checkpoint_dir,immutable,
            recipe,tokenizer,head,copy,prefixes,samples,pairs,evaluation,hf,backend,warm,
            fast,early,experimental,normal,plain,role,out,min(4,capacity()),denom,focus_pair,root_previous,optimized=optimized,parallel_eval=parallel_eval,cached_eval=cached_eval,gradient_proof=gradient_proof,core_gradient_proof=core_gradient_proof)
        return
    if core_only:
        from .native_a108_core_fit import fit_core
        candidate,fit,expected_ce,expected_m=fit_core(plans,recipe,tokenizer,head,copy,prefixes,samples,pairs,
            fast,out,min(4,capacity()),c,v,reserve,warm=warm,early=early,experimental=experimental,role=role,focus_pair=focus_pair,root=root,tag='A109' if continued else 'A108')
    else:
        candidate,fit,expected_ce,expected_m=fit_a101(plans,recipe,tokenizer,head,copy,prefixes,samples,pairs,
            fast,out,min(4,capacity()),c,v,reserve,warm=warm,early=early,experimental=experimental,role=role,compensated=True,focus_pair=focus_pair,staged=staged,global_ce_guard=ce_guard)
    def crt(exe):return TextRuntime(exe,candidate,out,{'C3_A910_ROLE_PLAN':str(role)})
    nc,nm=train_values(crt(normal),'a101_final',prefixes,samples,tokenizer,recipe,head,copy)
    assert np.array_equal(nc,expected_ce) and np.array_equal(nm,expected_m)
    ps=prefixes[:12]
    cache=compare(extract(crt(normal),'a101_cache',ps,tokenizer,recipe,head,'context_scores',copy),
                  extract(crt(plain),'a101_plain',ps,tokenizer,recipe,head,'context_scores',copy))
    modes=('sequential','parallel')
    previous={k:json.loads((final_dir/(k+'_candidate.json')).read_text()) for k in modes}
    before={k:totals(previous[k]) for k in modes}
    assert before==final['after'] and before==report['after']
    root_previous=previous
    if continued:
        assert checkpoint['before']==before
        previous={k:json.loads((checkpoint_dir/(k+'_candidate.json')).read_text()) for k in modes}
        before={k:totals(previous[k]) for k in modes}
        assert before==checkpoint['after']
    assert all([x['id'] for x in previous[k]]==[x['id'] for x in evaluation] for k in modes)
    gen={k:crt(normal).generate('a101_'+k,evaluation,tokenizer,recipe,head,hf,backend,k,copy=copy) for k in modes}
    after={k:totals(gen[k][0]) for k in modes}
    for k in modes:(out/(k+'_candidate.json')).write_text(json.dumps(gen[k][0],ensure_ascii=False,indent=2))
    required={k:{x['id'] for x in previous[k]+root_previous[k] if x['split'] in ('TRAIN','AUG','REPLAY','BIND_TRAIN') and x['exact_EOS']} for k in modes}
    missed=retained(gen,required)
    a,b=pair_rank(c,v,pairs,weights),pair_rank(nc,nm,pairs,weights)
    bpp=8*(sum(p.stat().st_size for p in candidate)+sum(p.stat().st_size for p in (head,copy,recipe,tokenizer,normal,role)))/denom
    splits=tuple(before[modes[0]])
    changed=[i for i in range(len(plans)) if sha(candidate[i])!=sha(plans[i])]
    gates=dict(physical_change=changed==([0] if core_only else [0,2,5]),global_ce=b['global_ce']<a['global_ce']-1e-7,
        pair_accuracy_gain=b['both_correct']>a['both_correct'] or b['first_correct']>a['first_correct'],
        pair_nonregression=b['both_correct']>=a['both_correct'] and b['first_correct']>=a['first_correct'],
        token_retention=not bool((anchor&(nm<reserve)).any()),legacy_floor=not bool((anchor&(nm<floor)).any()),
        cache=cache['bitwise_equal'],mastered=not any(missed.values()),
        replay=all(after[k]['REPLAY']['exact_EOS']==32 for k in modes),
        generation_nonregression=all(after[k][s]['exact_EOS']>=before[k][s]['exact_EOS'] for k in modes for s in splits),
        eos_utf8=all(after[k][s]['EOS']>=before[k][s]['EOS'] and after[k][s]['invalid_utf8']<=before[k][s]['invalid_utf8'] and after[k][s]['empty']<=before[k][s]['empty'] for k in modes for s in splits),
        bpp=bpp<=.7,immutable=all(sha(path)==digest for path,digest in immutable.items()))
    focus_gate=None
    if focus_pair is not None:
        focus_gate=exact_focus_gate(v,nm,pairs,reserve,focus_pair)
        gates['focused_pair_crossing']=focus_gate['eligible']
    progress=None
    if staged:
        progress=progress_gate(root[2] if continued else v,v,nm,pairs,reserve,focus_pair)
        gates['staged_margin_progress']=progress['research_step_eligible']
    result=dict(stage='A10.9' if continued else 'A10.8' if core_only else 'A10.6' if ce_guard else ('A10.5' if staged else ('A10.4' if focus_pair is not None else 'A10.2')),progress_gate=progress,focus_gate=focus_gate,parent_run=46509263403,role_run=46547581249,diagnosis_run=46552762594,
        role_sha=sha(role),parent_plan_shas=[sha(p) for p in plans],plan_shas=[sha(p) for p in candidate],
        head_sha=sha(head),fit=fit,paired_train={'before':a,'after':b,'pairs':len(pairs)},
        native_train={'correct_before':int(anchor.sum()),'correct_after':int((nm>0).sum()),'lost':int((anchor&(nm<=0)).sum()),'reserve_fail':int((anchor&(nm<reserve)).sum())},
        before=before,after=after,missed=missed,cache=cache,bpp=bpp,gates=gates,
        research_promotion_eligible=not staged and all(gates.values()),candidate_accepted=False,
        staged_research_only=staged,
        limitations=('Full-TRAIN core-only gradient and exact packed native evaluation; GT/NRA/role frozen; existing codes; research-only; no new holdout, J7 or CPU speed result.' if core_only else 'TRAIN-only compensated packed-group adaptation with exact native screening; matched A10.1 starting point; independent-role plan frozen; six upper layers, existing compact codes; no new holdout, J7 or CPU speed result.'))
    if continued:
        result.update(source_run=46773859236,root_plan_shas=[sha(p) for p in root[0]],root_paired_train=pair_rank(root[1],root[2],pairs,weights),
            cumulative_progress=progress_gate(root[2],root[2],nm,pairs,root_reserve,focus_pair),
            research_checkpoint_eligible=all(x for k,x in gates.items() if k not in ('pair_accuracy_gain','focused_pair_crossing')),
            limitations='One sequential full-TRAIN packed core update from verified A10.8; cumulative reserve, GT/NRA/role frozen; no new holdout, J7 or CPU speed result.')
    raw=json.dumps(result,allow_nan=False)
    tag='A109' if continued else 'A108' if core_only else 'A106' if ce_guard else ('A105' if staged else ('A104' if focus_pair is not None else 'A102'))
    (out/(tag+'_REPORT.json')).write_text(raw+'\n')
    print(tag+'_REPORT',raw,flush=True)
    assert gates['immutable']
