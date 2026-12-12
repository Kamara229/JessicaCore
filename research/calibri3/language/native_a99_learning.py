"""A9.9b: independent TRAIN-only role sensitivity on the immutable A7.3 model."""
import json,os
import numpy as np
import torch
from .native_accepted_a71 import load_a71
from .native_a74_physical_audit import audit
from .native_route_learning import sha
from .native_route_audit import build_routes
from .native_a64_relation_learning import binding_pairs
from .native_a65_nra_boundary import capture
from .native_a99_role_diagnosis import diagnose
from .native_experiment_parallel import capacity

def run_a99(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64,a65,a71,a73,a74c,out,denom):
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
    os.environ['OMP_NUM_THREADS']='1';os.environ['OMP_DYNAMIC']='FALSE'
    proof=json.loads((out.parent.parent/'inputs'/'a96'/'A96_REPORT.json').read_text())
    assert proof['stage']=='A9.6' and proof['parent_run']==46509263403 and all(proof['gates'].values())
    fast=build_routes(out,True,training_fast=True)
    early=build_routes(out,True,training_fast=True,early_cache=True)
    previous=out.parent.parent/'inputs'/'a97'
    prior97=json.loads((previous/'A97_REPORT.json').read_text())
    assert prior97['stage']=='A9.7' and prior97['parent_run']==46509263403
    assert not prior97['candidate_accepted'] and prior97['fit']['selected'] is None
    assert sha(previous/'A97_ROLE.bin')==prior97['role_sha']
    assert (previous/'A97_ROLE.bin').read_bytes()==bytes(32)
    pairs=binding_pairs(prefixes,samples,evaluation,hf,backend)
    indices=sorted(set(pairs.ravel().tolist()))
    chosen=sorted({samples[j][0] for j in indices})
    lookup={i:j for j,i in enumerate(chosen)}
    remap={j:i for i,j in enumerate(indices)}
    ps=[prefixes[i] for i in chosen]
    ss=[(lookup[samples[j][0]],*samples[j][1:]) for j in indices]
    local=np.asarray([[remap[int(j)] for j in pair] for pair in pairs])
    boundary,native,meta=capture(plans,recipe,tokenizer,head,copy,ps,fast,early,out)
    torch.set_num_threads(min(4,capacity()))
    result=diagnose(plans,recipe,warm,copy,ps,ss,local,boundary,native)
    for row in result['pairs']:
        for order in row['orders']:order['sample']=indices[order['sample']]
    previous98=json.loads((out.parent.parent/'inputs'/'a98'/'A98_REPORT.json').read_text())
    assert previous98['stage']=='A9.8' and previous98['immutable']
    assert [[v['sample'] for v in x['orders']] for x in result['pairs']]==[[v['sample'] for v in x['orders']] for x in previous98['pairs']]
    result['legacy_summary']=previous98['summary']
    result['gradient_median_ratio']=result['summary']['gradient_l1']['median']/max(previous98['summary']['gradient_l1']['median'],1e-12)
    result.update(stage='A9.9b',parent_run=46509263403,diagnostic_parent_run=46536148490,
        boundary_cache=meta,immutable=all(sha(p)==s for p,s in immutable.items()),candidate_accepted=False)
    assert result['immutable']
    raw=json.dumps(result,allow_nan=False)
    (out/'A99_REPORT.json').write_text(raw+'\n')
    print('A99_REPORT',raw,flush=True)
