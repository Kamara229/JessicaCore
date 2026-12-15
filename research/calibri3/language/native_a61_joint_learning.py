"""A6.1: jointly adapt the physical compact L12 bank and existing language head.
All accepted A4.1 upstream weights are fixed. Native routed boundary is captured
before L11; the final two transitions must be unchanged. The Python scratch
view only omits the route trailer, not any learned floating-point GT fields.
Final promotion is based on full ordinary native TRAIN and generation checks."""
import json,shutil,time,tempfile,copy as pycopy
from pathlib import Path
import numpy as np
import torch
from .native_gt_adaptive_learning import load_parent
from .native_route_learning import sha,train_values
from .native_route_audit import build_routes,compare
from .native_c3p4_audit import extract
from .native_c3p4_context_tail import prepare_l12_trace
from .native_c3p4_adaptive_train import fit_context
from .native_late_weights import records,f32
from .native_tail_layer import TailLayer
from .native_text_bridge import TextRuntime
from .native_language_pilot import totals
from .native_skill_retention import retained
from .native_experiment_parallel import capacity,ordered

def check_tail_route(raw):
    assert len(raw)==82116 and raw[82016:82020]==b'C3R2'
    # Routes for transitions to L11/L12 must be zero; early learned routes
    # are represented exactly in the native pre-L11 boundary.
    assert not any(raw[-16:])
    return raw[:82016]

def score_rows(rows,samples):
    ce=[];m=[]
    for i,s,y,w in samples:
        v=rows[i][1][s];gold=float(v[y])
        rival=max(float(v[:y].max()) if y else -np.inf,float(v[y+1:].max()) if y+1<len(v) else -np.inf)
        ce.append(float(np.logaddexp.reduce(v.astype(np.float64)))-gold);m.append(gold-rival)
    return np.asarray(ce),np.asarray(m)

def prepare_routed(rt,plans,recipe,tokenizer,head,copy,prefixes,samples,out):
    native=extract(rt,'a61_parent_native',prefixes,tokenizer,recipe,head,'context_scores',copy)
    boundary=extract(rt,'a61_tail_boundary',prefixes,tokenizer,recipe,'-','tail11')
    raw=plans[0].read_bytes();rec=records(raw);core=plans[1].read_bytes()
    legacy=f32(plans[4].read_bytes());gt=f32(check_tail_route(plans[2].read_bytes()))
    l11,l12=[TailLayer(raw,rec,core,legacy,gt,l) for l in (10,11)]
    for p in (*l11.parameters(),*l12.parameters()):p.requires_grad_(False)
    traces=[prepare_l12_trace(l11,l12,*[torch.from_numpy(v.copy()) for v in row[2]]) for row in boundary]
    del boundary,l11,l12
    return (traces,prefixes,samples,native)

def run_a61(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,warm,a14,a24,a31,a41,out,denom):
    out=out.resolve();start=time.perf_counter()
    plans,prior,nr,manifest=load_parent(plans,head,copy,a14,a24,a31)
    assert manifest['accepted_version']=='A4.1'
    ga=manifest['gt_artifact'];rp=a41/ga['report'];prev=json.loads(rp.read_text())
    gt=a41/ga['file']
    assert prev['stage']=='A4.1' and prev['research_promotion_eligible'] and all(prev['gates'].values())
    assert sha(gt)==ga['sha256']==prev['gt_sha'] and sha(plans[2])==prev['parent_gt_sha']
    assert sha(plans[5])==prev['parent_graph_sha'] and sha(plans[0])==prev['parent_bank_sha']
    assert gt.read_bytes()[-100:]==plans[2].read_bytes()[-100:]
    plans=[*plans[:2],gt,*plans[3:]]
    inputs={p:sha(p) for p in (*plans,recipe,tokenizer,head,copy,rp)}
    for src,name in ((plans[0],'ACCEPTED_A14_BANK.c3pk'),(gt,'ACCEPTED_A41_GT.bin'),(plans[5],'ACCEPTED_A31_NRA.bin')):
        shutil.copyfile(src,out/name);assert sha(out/name)==sha(src)
    normal=build_routes(out,True);plain=build_routes(out,False)
    fast=build_routes(out,True,training_fast=True)
    rt=TextRuntime(normal,plans,out)
    modes=('sequential','parallel')
    previous={m:json.loads((a41/(m+'_candidate.json')).read_text()) for m in modes}
    before={m:totals(previous[m]) for m in modes};assert before==prev['after']
    assert all([x['id'] for x in previous[m]]==[x['id'] for x in evaluation] for m in modes)
    sel=[i*(len(evaluation)-1)//23 for i in range(24)]
    for m in modes:
        rr,_=rt.generate('a41_spot_'+m,[evaluation[i] for i in sel],tokenizer,recipe,head,hf,backend,m,copy=copy)
        assert [(x['id'],x['ids'],x['exact_EOS']) for x in rr]==[(previous[m][i]['id'],previous[m][i]['ids'],previous[m][i]['exact_EOS']) for i in sel]
    threads=min(4,capacity());torch.set_num_threads(threads)
    ps=prefixes[:24]
    a=extract(rt,'a61_normal_probe',ps,tokenizer,recipe,head,'context_scores',copy)
    b=extract(TextRuntime(fast,plans,out),'a61_fast_probe',ps,tokenizer,recipe,head,'context_scores',copy)
    assert compare(a,b)['bitwise_equal']
    prepared=prepare_routed(rt,plans,recipe,tokenizer,head,copy,prefixes,samples,out)
    base_ce,base_m=score_rows(prepared[3],samples)
    weights=np.array([s[3] for s in samples]);objective=lambda c:float(np.average(c,weights=weights))
    assert abs(objective(base_ce)-prev['fit']['weighted_ce_after'])<1e-9
    assert int((base_m>0).sum())==prev['fit']['correct_after']
    # Preserve the physical routed GT on native paths. The old differentiable
    # L12 operator needs its float-only view; check_tail_route proves the
    # stripped routes cannot affect either of the two differentiable layers.
    bank=out/'A61_BANK.c3pk';hp=out/'A61_HEAD.bin'
    with tempfile.TemporaryDirectory(prefix='c3_a61_') as td:
        float_gt=Path(td)/'gt_float.bin';float_gt.write_bytes(check_tail_route(gt.read_bytes()))
        pyplans=[*plans[:2],float_gt,*plans[3:]]
        fit=fit_context(pyplans,recipe,prepared,pycopy.deepcopy(warm),copy,bank,True,head_path=hp,steps=8,threads=threads,shared=True)
    del prepared
    assert bank.stat().st_size==plans[0].stat().st_size and hp.stat().st_size==head.stat().st_size
    candidate=[bank,*plans[1:]]
    anchor=base_m>0;reserve=np.where(anchor,np.minimum(base_m*.5,.02),0.)
    native_ce,native_m=train_values(TextRuntime(normal,candidate,out),'a61_native_guard',prefixes,samples,tokenizer,recipe,hp,copy)
    protected_lost=int((anchor&(native_m<=0)).sum());reserve_fail=int((anchor&(native_m<reserve)).sum())
    ps=prefixes[:12]
    a=extract(TextRuntime(normal,candidate,out),'a61_cache',ps,tokenizer,recipe,hp,'context_scores',copy)
    b=extract(TextRuntime(plain,candidate,out),'a61_plain',ps,tokenizer,recipe,hp,'context_scores',copy)
    parity=compare(a,b);assert parity['bitwise_equal']
    def generate(m):
        return TextRuntime(normal,candidate,out).generate('a61_'+m,evaluation,tokenizer,recipe,hp,hf,backend,m,copy=copy)
    gen=dict(zip(modes,ordered(generate,modes,min(2,max(1,capacity()//2)))))
    after={m:totals(x[0]) for m,x in gen.items()}
    for m,(rows,_) in gen.items():(out/(m+'_candidate.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    required={m:{r['id'] for r in previous[m] if r['split'] in ('TRAIN','AUG','REPLAY','BIND_TRAIN') and r['exact_EOS']} for m in modes}
    missed=retained(gen,required)
    independent=('COMPOSE','PARAPHRASE','FRESH','BIND_TEST');splits=('REPLAY','TRAIN','COMPOSE','PARAPHRASE','AUG','FRESH','BIND_TRAIN','BIND_TEST')
    count=lambda a,m,k:a[m][k]['exact_EOS']
    total=lambda a,ks:sum(count(a,m,k) for m in modes for k in ks)
    original=prior['before']
    bpp=8*(sum(p.stat().st_size for p in candidate)+recipe.stat().st_size+tokenizer.stat().st_size+normal.stat().st_size+hp.stat().st_size+copy.stat().st_size)/denom
    gates={'parent_spot_full_train':True,'fast7_gradient_parity':fit['fast7_parity']['gradient_parity'],'cache_parity':parity['bitwise_equal'],
           'physical_bank_change':sha(bank)!=sha(plans[0]),'physical_head_change':sha(hp)!=sha(head),
           'full_native_train_improved':objective(native_ce)<objective(base_ce)-1e-7,
           'native_train_tokens_retained':protected_lost==0 and reserve_fail==0,
           'mastered_rows_retained':not any(missed.values()),'replay32':all(count(after,m,'REPLAY')==32 for m in modes),
           'no_eos_utf8_regression':all(after[m][k]['EOS']>=before[m][k]['EOS'] and after[m][k]['invalid_utf8']<=before[m][k]['invalid_utf8'] and after[m][k]['empty']<=before[m][k]['empty'] for m in modes for k in splits),
           'overall_nonregression':total(after,splits)>=total(before,splits),
           'bounded_independent_dev':all(count(after,m,k)>=count(ref,m,k)-1 for ref in (before,original) for m in modes for k in independent) and all(total(after,independent)>=total(ref,independent)-1 for ref in (before,original)),
           'bpp':bpp<=.7,'immutable_inputs':all(sha(p)==h for p,h in inputs.items())}
    result={'stage':'A6.1-FAST7','accepted_parent':'A4.1','parent_run':ga['run_id'],'parent_bank_sha':sha(plans[0]),'bank_sha':sha(bank),'parent_head_sha':sha(head),'head_sha':sha(hp),'gt_sha':sha(gt),'graph_sha':sha(plans[5]),
            'fit':fit,'native_train':{'weighted_ce_before':objective(base_ce),'weighted_ce_after':objective(native_ce),'correct_before':int(anchor.sum()),'correct_after':int((native_m>0).sum()),'lost':protected_lost,'reserve_fail':reserve_fail},
            'before':before,'after':after,'missed':missed,'bpp':bpp,'gates':gates,'cache_parity':parity,'native_eval':{m:x[1] for m,x in gen.items()},
            'wall_seconds':time.perf_counter()-start,'research_promotion_eligible':all(gates.values()),'candidate_accepted':False,
            'limitations':'Eight joint transactions in L12 down matrices and existing FP16 language heads, no dense master. A5.1 optional decoding remains separate and must be recalibrated for changed weights. Full J7/fresh holdout pending.'}
    (out/'A61_FAST7_JOINT_REPORT.json').write_text(json.dumps(result,indent=2))
    print('A61_FAST7_JOINT_REPORT',json.dumps(result),flush=True)
    assert gates['immutable_inputs']
