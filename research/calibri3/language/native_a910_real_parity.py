"""A9.10c: real A7.3 model, independent role plan, no learning or promotion."""
import json,os,subprocess
import numpy as np
import torch
from .native_a99_independent_roles import IndependentRoles
from .native_accepted_a71 import load_a71
from .native_a74_physical_audit import audit
from .native_route_learning import sha
from .native_route_audit import build_routes,compare
from .native_c3p4_audit import extract
from .native_text_bridge import TextRuntime

def run_a910(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m,a63,a64,a65,a71,a73,a74c,out,denom):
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
    proof=json.loads((out.parent.parent/'inputs'/'a99'/'A99_REPORT.json').read_text())
    assert proof['stage']=='A9.9b' and proof['immutable'] and proof['zero_gain_identity']
    assert proof['gradient_median_ratio']>100 and len(proof['pairs'])==24
    os.environ['OMP_NUM_THREADS']='1';os.environ['OMP_DYNAMIC']='FALSE'
    base=build_routes(out,True)
    cached=build_routes(out,True,independent_roles=True)
    plain=build_routes(out,False,independent_roles=True)
    m=IndependentRoles()
    def packed():return torch.cat([v.detach().flatten() for v in (m.basis,m.query,m.gain)]).numpy().astype('<f4').tobytes()
    zero=out/'A910_ZERO.bin';zero.write_bytes(packed())
    with torch.no_grad():m.gain.copy_(torch.tensor([1,-1,.7,-.7,.3,-.3,0,0]))
    role=out/'A910_DIAGNOSTIC.bin';role.write_bytes(packed())
    ix=sorted(set(list(range(min(12,len(prefixes))))+[i*(len(prefixes)-1)//15 for i in range(16)]))
    ps=[prefixes[i] for i in ix]
    def rt(exe,plan=None):
        return TextRuntime(exe,plans,out,None if plan is None else {'C3_A910_ROLE_PLAN':str(plan)})
    def get(label,exe,plan=None):
        return extract(rt(exe,plan),label,ps,tokenizer,recipe,head,'context_scores',copy)
    b=get('a910_base',base)
    disabled=compare(b,get('a910_disabled',cached))
    z=compare(b,get('a910_zero',cached,zero))
    d=get('a910_diagnostic',cached,role)
    change=compare(b,d);parity=compare(d,get('a910_plain',plain,role))
    bad=out/'A9_BAD.bin';bad.write_bytes(role.read_bytes()[:-1])
    invalid=out/'A9_NAN.bin';invalid.write_bytes(role.read_bytes()[:-4]+np.array([np.nan],dtype='<f4').tobytes())
    rejected=[]
    for label,path in [('short',bad),('nan',invalid)]:
        try:get('a910_bad_'+label,cached,path)
        except subprocess.CalledProcessError:rejected.append(label)
        finally:
            for suffix in ('_req.bin','_res.bin'):(out/('a910_bad_'+label+suffix)).unlink(missing_ok=True)
    bpp=8*(sum(p.stat().st_size for p in plans)+sum(p.stat().st_size for p in (head,copy,recipe,tokenizer,cached,role)))/denom
    gates=dict(disabled_bitwise=disabled['bitwise_equal'],zero_bitwise=z['bitwise_equal'],
        cache_parity=parity['top1_equal'] and max(parity[k] for k in ('max_logits_abs','max_hidden_abs','max_context_abs'))<.002,
        actual_effect=change['max_logits_abs']>1e-6,reject_bad_plans=len(rejected)==2,
        budget=bpp<=.7,immutable=all(sha(p)==s for p,s in immutable.items()))
    result=dict(stage='A9.10c',parent_run=46509263403,prefixes=len(ps),disabled=disabled,zero=z,
        diagnostic=change,cache=parity,rejected=rejected,bpp=bpp,gates=gates,
        research_gate_pass=all(gates.values()),candidate_accepted=False,
        limitations='Diagnostic coefficients only; no training, generation or J7.')
    (out/'A910_REPORT.json').write_text(json.dumps(result,indent=2))
    print('A910_REPORT',json.dumps(result),flush=True)
    assert all(gates.values()),result
