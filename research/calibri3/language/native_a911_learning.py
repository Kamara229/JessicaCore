"""A9.11a: warm up eight independent role gains on TRAIN; exact native validation."""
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
from .native_a911_gain_fit import fit_independent
from .native_experiment_parallel import capacity
from .native_language_pilot import totals
from .native_skill_retention import retained

def run_a911(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64,a65,a71,a73,a74c,out,denom):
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
    fast=build_routes(out,True,training_fast=True)
    early=build_routes(out,True,training_fast=True,early_cache=True)
    experimental=build_routes(out,True,training_fast=True,independent_roles=True)
    normal=build_routes(out,True,independent_roles=True)
    plain=build_routes(out,False,independent_roles=True)
    def rt(exe,role=None):
        return TextRuntime(exe,plans,out,None if role is None else {'C3_A910_ROLE_PLAN':str(role)})
    ce,m=train_values(rt(fast),'a911_base',prefixes,samples,tokenizer,recipe,head,copy)
    _,old=train_values(TextRuntime(fast,ancestor,out),'a911_ancestor',prefixes,samples,tokenizer,recipe,old_head,copy)
    weights=np.asarray([s[3] for s in samples]);anchor=m>0
    assert int(anchor.sum())==report['native_train']['correct_after']
    assert abs(float(np.average(ce,weights=weights))-report['native_train']['weighted_ce_after'])<1e-9
    floor=np.where(old>0,np.minimum(old*.5,.02),0.)
    assert not (anchor&(m<floor)).any()
    reserve=np.where(anchor,np.maximum(np.minimum(m*.5,.02),np.minimum(floor,m)),0.)
    pairs=binding_pairs(prefixes,samples,evaluation,hf,backend)
    role,fit,expected_ce,expected_m=fit_independent(plans,recipe,tokenizer,head,copy,prefixes,samples,pairs,
        fast,early,experimental,out,warm,ce,m,reserve,min(4,capacity()))
    c,v=train_values(rt(normal,role),'a911_final',prefixes,samples,tokenizer,recipe,head,copy)
    assert np.array_equal(c,expected_ce) and np.array_equal(v,expected_m)
    ps=prefixes[:12]
    cache=compare(extract(rt(normal,role),'a911_cache',ps,tokenizer,recipe,head,'context_scores',copy),
                  extract(rt(plain,role),'a911_plain',ps,tokenizer,recipe,head,'context_scores',copy))
    modes=('sequential','parallel')
    previous={k:json.loads((a73/(k+'_candidate.json')).read_text()) for k in modes}
    before={k:totals(previous[k]) for k in modes}
    assert before==report['after']
    assert all([x['id'] for x in previous[k]]==[x['id'] for x in evaluation] for k in modes)
    gen={k:rt(normal,role).generate('a911_'+k,evaluation,tokenizer,recipe,head,hf,backend,k,copy=copy) for k in modes}
    after={k:totals(gen[k][0]) for k in modes}
    for k in modes:(out/(k+'_candidate.json')).write_text(json.dumps(gen[k][0],ensure_ascii=False,indent=2))
    required={k:{x['id'] for x in previous[k] if x['split'] in ('TRAIN','AUG','REPLAY','BIND_TRAIN') and x['exact_EOS']} for k in modes}
    missed=retained(gen,required)
    a,b=pair_rank(ce,m,pairs,weights),pair_rank(c,v,pairs,weights)
    bpp=8*(sum(p.stat().st_size for p in plans)+sum(p.stat().st_size for p in (head,copy,recipe,tokenizer,normal,role)))/denom
    splits=tuple(before[modes[0]])
    gates=dict(physical_change=fit['changed_coefficients']>0,global_ce=b['global_ce']<a['global_ce']-1e-7,
        pair_accuracy_gain=b['both_correct']>a['both_correct'] or b['first_correct']>a['first_correct'],
        pair_nonregression=b['both_correct']>=a['both_correct'] and b['first_correct']>=a['first_correct'],
        token_retention=not bool((anchor&(v<reserve)).any()),legacy_floor=not bool((anchor&(v<floor)).any()),
        cache=cache['bitwise_equal'],mastered=not any(missed.values()),
        replay=all(after[k]['REPLAY']['exact_EOS']==32 for k in modes),
        generation_nonregression=all(after[k][s]['exact_EOS']>=before[k][s]['exact_EOS'] for k in modes for s in splits),
        eos_utf8=all(after[k][s]['EOS']>=before[k][s]['EOS'] and after[k][s]['invalid_utf8']<=before[k][s]['invalid_utf8'] and after[k][s]['empty']<=before[k][s]['empty'] for k in modes for s in splits),
        bpp=bpp<=.7,immutable=all(sha(p)==s for p,s in immutable.items()))
    result=dict(stage='A9.11a',parent_run=46509263403,proof_run=46539084209,
        role_sha=sha(role),fit=fit,paired_train={'before':a,'after':b,'pairs':len(pairs)},
        native_train={'correct_before':int(anchor.sum()),'correct_after':int((v>0).sum()),'lost':int((anchor&(v<=0)).sum()),'reserve_fail':int((anchor&(v<reserve)).sum())},
        before=before,after=after,missed=missed,cache=cache,bpp=bpp,gates=gates,
        research_promotion_eligible=all(gates.values()),candidate_accepted=False,
        limitations='Eight independent gains only, query and basis frozen, all base weights frozen; CPU speed not yet measured; no fresh holdout or J7.')
    raw=json.dumps(result,allow_nan=False)
    (out/'A911_REPORT.json').write_text(raw+'\n')
    print('A911_REPORT',raw,flush=True)
    assert gates['immutable']
