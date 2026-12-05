"""A7.4c: exact native 2^3 intervention on A7.3 physical updates.
No weights are fitted, no arm is promoted, no development labels are used.
Effects refer to the specific A7.1 -> A7.3 updates, not whole subsystems.
"""
import json
import os
from itertools import product
import numpy as np
from .native_accepted_a71 import load_a71
from .native_a74_physical_audit import audit
from .native_route_learning import sha,train_values
from .native_route_audit import build_routes,compare
from .native_c3p4_audit import extract
from .native_text_bridge import TextRuntime
from .native_a64_relation_learning import binding_pairs
from .native_a64_relation_plan import pair_rank

def run_factorial(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64,a65,a71,a73,out,denom):
    out=out.resolve()
    physical=audit(a71,a73)
    plans,head,prior,p,run,ancestor,old_head=load_a71(plans,head,copy,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64,a65,a71)
    r=json.loads((a73/"A73_REPORT.json").read_text())
    updated=list(plans)
    for i,k,suffix in ((0,"bank","BANK.c3pk"),(2,"gt","GT.bin"),(5,"graph","NRA_GRAPH.bin")):
        path=a73/("A73_"+suffix)
        assert sha(path)==r[k+"_sha"] and sha(plans[i])==r["parent_"+k+"_sha"]
        assert path.stat().st_size==plans[i].stat().st_size
        updated[i]=path
    assert sha(head)==r["head_sha"] and run==r["parent_run"]
    hashes={path:sha(path) for path in (*plans,*updated,recipe,tokenizer,head,copy)}
    os.environ["OMP_NUM_THREADS"]="2"
    os.environ["OMP_DYNAMIC"]="FALSE"
    normal=build_routes(out,True)
    fast=build_routes(out,True,training_fast=True)
    ps=prefixes[:24]
    pairs=binding_pairs(prefixes,samples,evaluation,hf,backend)
    weights=np.asarray([s[3] for s in samples])
    metrics={}; margins={}
    for bits in product((0,1),repeat=3):
        label="".join(map(str,bits))
        arm=list(plans)
        for i,b in zip((0,2,5),bits):
            if b:arm[i]=updated[i]
        n=TextRuntime(normal,arm,out)
        f=TextRuntime(fast,arm,out)
        a=extract(n,"a74c_native_"+label,ps,tokenizer,recipe,head,"context_scores",copy)
        b=extract(f,"a74c_fast_"+label,ps,tokenizer,recipe,head,"context_scores",copy)
        assert compare(a,b)["bitwise_equal"],label
        ce,m=train_values(f,"a74c_full_"+label,prefixes,samples,tokenizer,recipe,head,copy)
        assert np.isfinite(ce).all() and np.isfinite(m).all()
        q=pair_rank(ce,m,pairs,weights)
        q["correct"]=int((m>0).sum())
        q["lost_parent"]=int(((margins["000"]>0)&(m<=0)).sum()) if label!="000" else 0
        q["mean_binding_margin"]=float(m[pairs].mean())
        q["min_order_margin_mean"]=float(m[pairs].min(1).mean())
        metrics[label]=q;margins[label]=m
        print("A74C_ARM",label,json.dumps(q,allow_nan=False),flush=True)
    for label,suffix in (("000","before"),("111","after")):
        assert abs(metrics[label]["global_ce"]-r["native_train"]["weighted_ce_"+suffix])<1e-9
        assert metrics[label]["correct"]==r["native_train"]["correct_"+suffix]
        assert all(abs(metrics[label][k]-v)<1e-9 for k,v in r["paired_train"][suffix].items())
    assert metrics["111"]["lost_parent"]==0
    effects={}
    for metric in ("global_ce","worst_order_ce","mean_focus_ce","mean_binding_margin","min_order_margin_mean","both_correct","first_correct"):
        v={k:q[metric] for k,q in metrics.items()}
        effects[metric]={}
        for mask in ("100","010","001","110","101","011","111"):
            ix=[i for i,c in enumerate(mask) if c=="1"]
            # Difference of differences averaged over all remaining factor levels.
            effects[metric][mask]=sum(val*((-1)**sum(key[i]=="0" for i in ix)) for key,val in v.items())/(2**(3-len(ix)))
    assert all(sha(path)==h for path,h in hashes.items())
    report={"stage":"A7.4c","source_run":46509263403,"parent_run":run,"factors":["bank","gt","nra"],
            "metrics":metrics,"factorial_effects":effects,"samples":len(samples),"pairs":len(pairs),
            "native_fast_parity":True,"endpoints_reproduced":True,"physical_scope_verified":physical["physical_scope_verified"],
            "training_performed":False,"candidate_accepted":False,
            "limitations":"TRAIN teacher-forced scores only; no free-generation or new holdout. Causal effect of these particular updates, not architectural subsystem importance."}
    payload=json.dumps(report,allow_nan=False)
    (out/"A74C_REPORT.json").write_text(payload+"\n")
    print("A74C_REPORT",payload,flush=True)
