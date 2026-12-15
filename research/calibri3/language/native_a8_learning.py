"""A8 core-only group adaptation from verified A7.3 research candidate."""
import json,os
import numpy as np
from functools import partial
from .native_accepted_a71 import load_a71
from .native_a74_physical_audit import audit
from .native_a8_group_fit import fit_groups
from .native_route_learning import sha,train_values
from .native_route_audit import build_routes,compare
from .native_c3p4_audit import extract
from .native_text_bridge import TextRuntime
from .native_experiment_parallel import capacity
from .native_a64_relation_transaction import run_relation_transaction

def run_a8(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64,a65,a71,a73,a74c,out,denom):
    out=out.resolve()
    physical=audit(a71,a73)
    assert physical['physical_scope_verified']
    factorial=json.loads((a74c/'A74C_REPORT.json').read_text())
    assert factorial['stage']=='A7.4c' and factorial['source_run']==46509263403
    assert factorial['parent_run']==46502528681 and factorial['endpoints_reproduced'] and factorial['native_fast_parity']
    assert factorial['metrics']['111']['both_correct']==4 and factorial['pairs']==24
    assert factorial['factorial_effects']['global_ce']['100']<-.0008
    plans,head,prior,p,run,ancestor,old_head=load_a71(plans,head,copy,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64,a65,a71)
    report=json.loads((a73/'A73_REPORT.json').read_text())
    assert report['research_promotion_eligible'] and all(report['gates'].values())
    assert report['parent_run']==run and report['head_sha']==sha(head)
    assert not report['candidate_accepted']
    for i,k,suffix in ((0,'bank','BANK.c3pk'),(2,'gt','GT.bin'),(5,'graph','NRA_GRAPH.bin')):
        path=a73/('A73_'+suffix)
        assert sha(path)==report[k+'_sha'] and sha(plans[i])==report['parent_'+k+'_sha']
        assert path.stat().st_size==plans[i].stat().st_size
        plans[i]=path
    inputs={p:sha(p) for p in (*plans,head,copy,*ancestor,old_head,recipe,tokenizer)}
    normal=build_routes(out,True);plain=build_routes(out,False);fast=build_routes(out,True,training_fast=True)
    early=build_routes(out,True,training_fast=True,early_cache=True)
    workers=min(4,capacity());os.environ['OMP_NUM_THREADS']='1';os.environ['OMP_DYNAMIC']='FALSE'
    rt=TextRuntime(normal,plans,out);frt=TextRuntime(fast,plans,out)
    ps=prefixes[:24]
    assert compare(extract(rt,'a8_parent_compact',ps,tokenizer,recipe,head,'context_scores',copy),extract(frt,'a8_parent_fast',ps,tokenizer,recipe,head,'context_scores',copy))['bitwise_equal']
    previous={m:json.loads((a73/(m+'_candidate.json')).read_text()) for m in ('sequential','parallel')}
    sel=[i*(len(evaluation)-1)//15 for i in range(16)]
    for m in previous:
        rr,_=rt.generate('a8_parent_spot_'+m,[evaluation[i] for i in sel],tokenizer,recipe,head,hf,backend,m,copy=copy)
        assert [(v['id'],v['ids'],v['exact_EOS']) for v in rr]==[(previous[m][i]['id'],previous[m][i]['ids'],previous[m][i]['exact_EOS']) for i in sel]
    ce,margin=train_values(frt,'a8_parent_full',prefixes,samples,tokenizer,recipe,head,copy)
    _,old=train_values(TextRuntime(fast,ancestor,out),'a8_ancestral_floor',prefixes,samples,tokenizer,recipe,old_head,copy)
    floor=np.where(old>0,np.minimum(old*.5,.02),0.)
    assert not ((old>0)&(margin<floor)).any()
    assert int((margin>0).sum())==factorial['metrics']['111']['correct']
    result=run_relation_transaction(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,prior,previous,report,'A7.3',46509263403,normal,plain,fast,out,denom,ce,margin,floor,workers,stage='A8',fit_fn=partial(fit_groups,warm=warm,early=early))
    assert all(sha(p)==v for p,v in inputs.items())
    assert result['gt_sha']==report['gt_sha'] and result['graph_sha']==report['graph_sha']
