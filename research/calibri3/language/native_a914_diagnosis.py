"""A9.13: exact TRAIN margin diagnosis across independent-role adaptation. No fitting."""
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

def run_a914(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64,a65,a71,a73,a74c,out,denom):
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
    # Pair completion requires BOTH margins to cross zero. Record the actual
    # deficits and signed improvements rather than extrapolating CE gains.
    rows=[]
    for a,b in pairs:
        ix=np.asarray([a,b],dtype=int)
        stages={k:x[ix].tolist() for k,x in [('base',orig_m),('gain',wm),('query',m),('joint',v)]}
        deficit=np.maximum(0.,-v[ix])
        change=v[ix]-orig_m[ix]
        rows.append(dict(indices=ix.tolist(),prefix_indices=[int(samples[j][0]) for j in ix],
            target_ids=[int(samples[j][2]) for j in ix],margins=stages,
            deficit=deficit.tolist(),total_change=change.tolist(),
            joint_change=(v[ix]-m[ix]).tolist(),both_correct=bool((v[ix]>0).all())))
    wrong=pairs.ravel()[v[pairs.ravel()]<=0]
    assert len(wrong)>0
    deficit=-v[wrong];change=v[wrong]-orig_m[wrong]
    summary=dict(wrong_first_tokens=len(wrong),deficit_quantiles=np.quantile(deficit,[0,.25,.5,.75,1]).tolist(),
        cumulative_improvement_quantiles=np.quantile(change,[0,.25,.5,.75,1]).tolist(),
        improved_wrong=int((change>0).sum()),worsened_wrong=int((change<0).sum()),
        near_boundary=int((deficit<=.1).sum()),one_wrong_pairs=int(((v[pairs]>0).sum(1)==1).sum()),
        two_wrong_pairs=int(((v[pairs]>0).sum(1)==0).sum()),
        nearest_failed_pairs=sorted([r for r in rows if not r['both_correct']],key=lambda r:(sum(r['deficit']),r['indices']))[:5])
    result=dict(stage='A9.13',parent_run=46547581249,role_sha=sha(role),summary=summary,pairs=rows,
        protected_tokens=int(anchor.sum()),minimum_protected_slack=float((v-reserve)[anchor].min()),
        immutable=all(sha(path)==digest for path,digest in immutable.items()),candidate_accepted=False,
        limitations='TRAIN-only exact margins; no new fit, no extrapolated causal bound, no new holdout.')
    assert result['immutable']
    raw=json.dumps(result,allow_nan=False)
    (out/'A914_REPORT.json').write_text(raw+'\n')
    print('A914_REPORT',raw,flush=True)
