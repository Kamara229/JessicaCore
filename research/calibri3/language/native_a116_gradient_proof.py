"""A10.16 paired full-TRAIN gradient proof, before any fused-path training.

Run both implementations on the same immutable checkpoint, inputs, threads
and objective. Compare every gradient and constraint, including candidate
identities. Baseline tensors are stored in temporary training scratch only.
"""
import gc,json,time
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from .native_a71_joint_gradient import joint_gradients
from .native_a108_core_fit import core_pool,feasible_sets
from .native_a912_query_proposals import load_role
from .native_route_learning import sha

def compare_tensor(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype==torch.float32
    a,b=a.reshape(-1),b.reshape(-1)
    peak=err=energy=diff_energy=0.
    for i in range(0,a.numel(),1<<20):
        x=a[i:i+(1<<20)].double()
        y=b[i:i+(1<<20)].double()
        assert bool(torch.isfinite(x).all() and torch.isfinite(y).all())
        d=x-y
        peak=max(peak,float(x.abs().max()),float(y.abs().max()))
        err=max(err,float(d.abs().max()))
        energy+=float(x.square().sum())
        diff_energy+=float(d.square().sum())
    return dict(max_abs=err,normalized_max=err/max(peak,1e-12),
                relative_l2=(diff_energy/max(energy,1e-24))**.5)

def self_test():
    x=torch.tensor([1.,-2.,3.])
    assert compare_tensor(x,x)['relative_l2']==0.
    assert compare_tensor(x,x+.01)['normalized_max']>5e-4

def prove(plans,recipe,warm,copy,role,prefixes,samples,pairs,boundary,native,reserve,focus_pair,workers,out):
    self_test()
    assert len(prefixes)==846 and len(samples)==1232
    assert list(focus_pair)==[1200,1204]
    frozen={p:sha(p) for p in (*plans,recipe,copy,role)}
    torch.set_num_threads(workers)
    def run(fused):
        roles,_=load_role(role)
        start=time.perf_counter()
        dg,gg,guards,report,state=joint_gradients(plans,recipe,warm,copy,prefixes,samples,pairs,boundary,native,reserve,
            first_layer=7,independent_roles=roles,pair_margin_objective=True,focus_pair=focus_pair,
            global_ce_guard=True,batch_prefixes=4,skip_protected_grad=True,fused_ffn=fused)
        seconds=time.perf_counter()-start
        assert report['native_top1_equal'] and report['margin_sign_equal'] and report['native_max_abs']<.002
        assert report['constraints']==17
        pool,slack=core_pool(dg,guards,state)
        choices=feasible_sets(pool,slack)
        keys=[[tuple(m[k] for k in ('matrix','group','new_code')) for m in choice] for choice in choices]
        assert keys
        del gg,state,pool
        return dg,guards,report,seconds,keys
    with TemporaryDirectory(prefix='a116_gradient_',dir=out) as td:
        path=Path(td)/'baseline.pt'
        dg,guards,base,t0,keys0=run(False)
        torch.save((dg,guards),path)
        del dg,guards
        gc.collect()
        dg,guards,fused,t1,keys1=run(True)
        ref,ref_guards=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        assert len(ref)==len(dg) and len(ref_guards)==len(guards)==17
        objective=[compare_tensor(a,b) for a,b in zip(ref,dg)]
        constraints=[]
        for (s,a),(t,b) in zip(ref_guards,guards):
            assert s==t
            constraints.append(compare_tensor(a,b))
        del ref,ref_guards,dg,guards
    parity=all(x['normalized_max']<=5e-4 and x['relative_l2']<=2e-4 for x in objective+constraints)
    assert all(sha(p)==s for p,s in frozen.items())
    result=dict(stage='A10.16',prefixes=len(prefixes),samples=len(samples),threads=workers,
        plan_shas=[sha(p) for p in plans],role_sha=sha(role),baseline_seconds=t0,fused_seconds=t1,
        speedup=t0/t1,baseline=base,fused=fused,objective_errors=objective,constraint_errors=constraints,
        gradient_parity=parity,baseline_candidates=keys0,fused_candidates=keys1,candidate_identity_equal=keys0==keys1,
        eligible=parity and keys0==keys1 and t1<t0,immutable=True,training_performed=False,candidate_accepted=False,
        limitations='Paired same-runner full TRAIN gradient proof; no native inference or deployment claim.')
    raw=json.dumps(result,allow_nan=False)
    (Path(out)/'A116_REPORT.json').write_text(raw+'\n')
    print('A116_REPORT',raw,flush=True)
    return result
