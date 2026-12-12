"""A6.5 on accepted A6.4: actual language gradients through NRA and upper core."""
import json,os,shutil,time
import numpy as np
from .native_accepted_a64 import load_a64
from .native_a65_nra_fit import fit_gradient
from functools import partial
from .native_route_learning import sha,train_values
from .native_route_audit import build_routes,compare
from .native_c3p4_audit import extract
from .native_text_bridge import TextRuntime
from .native_experiment_parallel import capacity
from .native_a64_relation_transaction import run_relation_transaction

def run_a65(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64,out,denom):
    out=out.resolve();start=time.perf_counter()
    plans,head,prior,report,run,ancestor,old_head=load_a64(plans,head,copy,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64)
    inputs={p:sha(p) for p in (*plans,head,copy,*ancestor,old_head,recipe,tokenizer)}
    for src,name in ((plans[0],'ACCEPTED_A63_BANK.c3pk'),(plans[2],'ACCEPTED_GT.bin'),(plans[5],'ACCEPTED_NRA.bin'),(head,'ACCEPTED_HEAD.bin')):
        shutil.copyfile(src,out/name);assert sha(out/name)==sha(src)
    normal=build_routes(out,True);plain=build_routes(out,False);fast=build_routes(out,True,training_fast=True)
    early=build_routes(out,True,training_fast=True,early_cache=True)
    workers=min(4,capacity());os.environ['OMP_NUM_THREADS']='1';os.environ['OMP_DYNAMIC']='FALSE'
    rt=TextRuntime(normal,plans,out);frt=TextRuntime(fast,plans,out)
    ps=prefixes[:24]
    assert compare(extract(rt,'a65_parent_compact',ps,tokenizer,recipe,head,'context_scores',copy),extract(frt,'a65_parent_fast',ps,tokenizer,recipe,head,'context_scores',copy))['bitwise_equal']
    previous={m:json.loads((a64/(m+'_candidate.json')).read_text()) for m in ('sequential','parallel')}
    sel=[i*(len(evaluation)-1)//15 for i in range(16)]
    for m in previous:
        rr,_=rt.generate('a65_parent_spot_'+m,[evaluation[i] for i in sel],tokenizer,recipe,head,hf,backend,m,copy=copy)
        assert [(v['id'],v['ids'],v['exact_EOS']) for v in rr]==[(previous[m][i]['id'],previous[m][i]['ids'],previous[m][i]['exact_EOS']) for i in sel]
    ce,margin=train_values(frt,'a65_parent_full',prefixes,samples,tokenizer,recipe,head,copy)
    _,old=train_values(TextRuntime(fast,ancestor,out),'a65_ancestral_floor',prefixes,samples,tokenizer,recipe,old_head,copy)
    floor=np.where(old>0,np.minimum(old*.5,.02),0.)
    assert not ((old>0)&(margin<floor)).any()
    print('A65_PARENT_READY',json.dumps({'samples':len(samples),'ancestral_deficit':0,'seconds':time.perf_counter()-start}),flush=True)
    run_relation_transaction(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,prior,previous,report,'A6.4',run,normal,plain,fast,out,denom,ce,margin,floor,workers,stage='A6.5',fit_fn=partial(fit_gradient,warm=warm,early=early))
    assert all(sha(p)==v for p,v in inputs.items())
