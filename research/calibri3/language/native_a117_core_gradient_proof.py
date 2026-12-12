"""A10.17: paired proof of removing frozen GT/NRA gradient targets.

Both paths use the same checkpoint and full TRAIN objective. The optimized
path must match the core slices of every objective/constraint gradient and
propose identical packed code moves. No weights are committed by this test.
"""
import gc,json,time
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from .native_a71_joint_gradient import joint_gradients,FIELDS
from .native_a108_core_fit import core_pool,feasible_sets
from .native_a912_query_proposals import load_role
from .native_a116_gradient_proof import compare_tensor
from .native_route_learning import sha

def core_slice(dg,guards,offset):
    assert len(dg)==offset+36 and len(guards)==17
    skip=sum(g.numel() for g in dg[:offset])
    assert skip==(10330 if offset else 0)
    return dg[offset:],[(s,v[skip:]) for s,v in guards]

def prove(plans,recipe,warm,copy,role,prefixes,samples,pairs,boundary,native,reserve,focus_pair,workers,out):
    assert len(prefixes)==846 and len(samples)==1232
    assert list(focus_pair)==[1200,1204]
    frozen={p:sha(p) for p in (*plans,recipe,copy,role)}
    torch.set_num_threads(workers)
    def run(core_only):
        roles,_=load_role(role)
        start=time.perf_counter()
        dg,gg,guards,report,state=joint_gradients(plans,recipe,warm,copy,prefixes,samples,pairs,boundary,native,reserve,
            first_layer=7,independent_roles=roles,pair_margin_objective=True,focus_pair=focus_pair,
            global_ce_guard=True,batch_prefixes=4,skip_protected_grad=True,core_only_grad=core_only)
        seconds=time.perf_counter()-start
        assert report['native_top1_equal'] and report['margin_sign_equal'] and report['native_max_abs']<.002
        assert report['constraints']==17
        offset=state['core_gradient_offset']
        assert offset==(0 if core_only else len(FIELDS)+1)
        pool,slack=core_pool(dg,guards,state)
        choices=feasible_sets(pool,slack)
        keys=[[tuple(m[k] for k in ('matrix','group','new_code')) for m in choice] for choice in choices]
        assert keys
        core,checks=core_slice(dg,guards,offset)
        del dg,gg,guards,state,pool
        return core,checks,report,seconds,keys
    with TemporaryDirectory(prefix='a117_gradient_',dir=out) as td:
        path=Path(td)/'baseline.pt'
        dg,guards,base,t0,keys0=run(False)
        torch.save((dg,guards),path)
        del dg,guards
        gc.collect()
        dg,guards,optimized,t1,keys1=run(True)
        ref,ref_guards=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        assert len(ref)==len(dg)==36 and len(ref_guards)==len(guards)==17
        objective=[compare_tensor(a,b) for a,b in zip(ref,dg)]
        constraints=[]
        for (s,a),(t,b) in zip(ref_guards,guards):
            assert s==t
            constraints.append(compare_tensor(a,b))
        del ref,ref_guards,dg,guards
    parity=all(x['normalized_max']<=5e-4 and x['relative_l2']<=2e-4 for x in objective+constraints)
    assert all(sha(p)==s for p,s in frozen.items())
    result=dict(stage='A10.17',prefixes=len(prefixes),samples=len(samples),threads=workers,
        plan_shas=[sha(p) for p in plans],role_sha=sha(role),baseline_seconds=t0,core_only_seconds=t1,
        speedup=t0/t1,baseline=base,core_only=optimized,objective_errors=objective,constraint_errors=constraints,
        gradient_parity=parity,baseline_candidates=keys0,core_only_candidates=keys1,candidate_identity_equal=keys0==keys1,
        eligible=parity and keys0==keys1 and t1<t0,immutable=True,training_performed=False,candidate_accepted=False,
        limitations='Paired same-runner full TRAIN gradient proof; GT/NRA forward unchanged; no inference or deployment claim.')
    raw=json.dumps(result,allow_nan=False)
    (Path(out)/'A117_REPORT.json').write_text(raw+'\n')
    print('A117_REPORT',raw,flush=True)
    return result
