"""A3.1: update existing NRA graph router logits; same binary size.
All proposal selection uses TRAIN only. The accepted A2.4 route plan is frozen."""
import json,shutil,subprocess
from pathlib import Path
import numpy as np
from .native_route_learning import load_accepted,train_values,sha
from .native_route_audit import build_routes,compare
from .native_c3p4_audit import extract
from .native_text_bridge import TextRuntime
from .native_language_pilot import totals
from .native_skill_retention import retained
from .native_experiment_parallel import ordered,configure
import time

def router_offset(out):
    root=Path(__file__).resolve().parent
    src=out/'router_layout.c';exe=out/'router_layout'
    src.write_text('#include "native_nra_graph.h"\n#include <stdio.h>\nint main(void){printf("%zu %zu %zu\\n",sizeof(NraProjector)+offsetof(NraGraphPlan,router),sizeof(NraProjector)+sizeof(NraGraphPlan),sizeof(((NraGraphPlan*)0)->router));return 0;}\n')
    try:
        subprocess.run(['cc','-I',str(root),str(src),'-o',str(exe)],check=True)
        a,b,c=map(int,subprocess.check_output([str(exe)],text=True).split())
        assert a==62632 and c==192
        return a,b
    finally:
        src.unlink(missing_ok=True);exe.unlink(missing_ok=True)

def edit(raw,offset,group,source,target,delta):
    assert 0<=group<4 and 0<=source<12 and 0<=target<12 and source!=target
    assert np.isfinite(delta) and 0<delta<=.125
    block=np.frombuffer(raw[offset:offset+192],dtype='<f4').copy().reshape(4,12)
    assert np.isfinite(block).all()
    block[group,source]-=delta;block[group,target]+=delta
    changed=raw[:offset]+block.tobytes()+raw[offset+192:]
    assert len(changed)==len(raw) and changed!=raw and np.isfinite(block).all()
    return changed

def train_nra(plans,tokenizer,recipe,head,copy,prefixes,samples,exe,out,workers=1):
    raw=plans[5].read_bytes();offset,size=router_offset(out)
    assert len(raw)==size
    weights=np.array([s[3] for s in samples])
    def obj(c,w):return float(np.average(c,weights=w))
    def runtime(path):return TextRuntime(exe,[*plans[:5],path,*plans[6:]],out)
    base_ce,base_m=train_values(runtime(plans[5]),'nra_full_parent',prefixes,samples,tokenizer,recipe,head,copy)
    anchor=base_m>0;reserve=np.where(anchor,np.minimum(base_m*.5,.02),0.)
    rng=np.random.default_rng(20270224)
    hard=sorted({s[0] for s,m in zip(samples,base_m) if m<=0 and s[3]<4})
    replay=sorted({s[0] for s in samples if s[3]>=4})
    near=sorted({s[0] for s,m in zip(samples,base_m) if 0<m<.25})
    take=lambda p,n:list(map(int,rng.choice(p,size=min(n,len(p)),replace=False)))
    chosen=sorted(set(take(hard,24)+take(replay,16)+take(near,16)))
    assert hard and replay and chosen
    ix={i:j for j,i in enumerate(chosen)}
    mask=np.array([s[0] in ix for s in samples]);ps=[prefixes[i] for i in chosen]
    ss=[(ix[i],s,y,w) for i,s,y,w in samples if i in ix]
    sw=weights[mask];ref=base_m[mask];ref_loss=obj(base_ce[mask],sw)
    rows=[];shortlist=[]
    block=np.frombuffer(raw[offset:offset+192],dtype='<f4').reshape(4,12)
    best=obj(base_ce,weights);best_m=base_m;best_raw=raw;selected=None
    jobs=[]
    for g in range(4):
        real=int(np.argmax(block[g,:6]));virtual=6+int(np.argmax(block[g,6:]))
        for source,target in ((real,virtual),(virtual,real)):
            for delta in (.0625,.015625):
                jobs.append((len(jobs),g,source,target,delta,edit(raw,offset,g,source,target,delta)))
    def eval_one(item,full):
        i,g,source,target,delta,candidate=item
        label=('nra_guard_' if full else 'nra_screen_')+str(i)
        trial=out/(label+'_plan.bin')
        try:
            trial.write_bytes(candidate)
            return train_values(runtime(trial),label,prefixes if full else ps,samples if full else ss,tokenizer,recipe,head,copy)
        finally:trial.unlink(missing_ok=True)
    for item,(c,m) in zip(jobs,ordered(lambda job:eval_one(job,False),jobs,workers)):
        i,g,source,target,delta,candidate=item
        loss=obj(c,sw);lost=int(((ref>0)&(m<=0)).sum())
        rows.append({'group':g,'source':source,'target':target,'delta':delta,'screen_ce':loss,'screen_lost':lost})
        if lost==0 and loss<ref_loss-1e-7:shortlist.append((loss,i))
    selected_jobs=[jobs[i] for _,i in sorted(shortlist)[:4]]
    for item,(c,m) in zip(selected_jobs,ordered(lambda job:eval_one(job,True),selected_jobs,workers)):
        i,g,source,target,delta,candidate=item
        loss=obj(c,weights);lost=int((anchor&(m<=0)).sum());fail=int((anchor&(m<reserve)).sum())
        rows[i].update(full_ce=loss,full_lost=lost,reserve_fail=fail)
        if np.isfinite(loss) and not lost and not fail and loss<best-1e-7:
            best=loss;best_m=m;best_raw=candidate;selected=i
    path=out/'NRA_GRAPH_LEARNED.bin';path.write_bytes(best_raw)
    assert best_raw[:offset]==raw[:offset] and best_raw[offset+192:]==raw[offset+192:]
    assert len(best_raw)==len(raw)
    return path,{'method':'TRAIN-only bounded pairwise NRA router logit transfer','prefixes':len(prefixes),'samples':len(samples),'screen_prefixes':len(ps),'proposals':rows,'selected':selected,'router_offset':offset,'changed_coefficients':int(np.count_nonzero(np.frombuffer(best_raw,dtype='<f4')!=np.frombuffer(raw,dtype='<f4'))),'weighted_ce_before':obj(base_ce,weights),'weighted_ce_after':best,'correct_before':int(anchor.sum()),'correct_after':int((best_m>0).sum()),'lost_parent_tokens':int((anchor&(best_m<=0)).sum())}

def run_nra_learning(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,a14,a24,out,denom):
    out=out.resolve()
    plans,prior,manifest=load_accepted(plans,head,copy,a14)
    assert manifest['accepted_version']=='A2.4'
    ra=manifest['route_artifact'];report_path=a24/ra['report']
    prev=json.loads(report_path.read_text());gt=a24/ra['file']
    assert prev['stage']=='A2.4' and prev['research_promotion_eligible'] and all(prev['gates'].values())
    assert sha(gt)==ra['sha256']==prev['gt_sha'] and sha(plans[0])==prev['parent_bank_sha']
    assert gt.read_bytes()[:-100]==plans[2].read_bytes()
    plans=[*plans[:2],gt,*plans[3:]]
    inputs={p:sha(p) for p in (*plans,recipe,tokenizer,head,copy,report_path)}
    for src,name in ((plans[0],'ACCEPTED_A14_BANK.c3pk'),(gt,'ACCEPTED_A24_GT.bin')):
        shutil.copyfile(src,out/name);assert sha(out/name)==sha(src)
    start=time.perf_counter()
    exe=build_routes(out,True);plain=build_routes(out,False);fast=build_routes(out,True,training_fast=True)
    modes=('sequential','parallel')
    # Baseline and scratch kernel compare full logits, hidden and context.
    ps=prefixes[:24]
    reference=extract(TextRuntime(exe,plans,out),'speed_reference',ps,tokenizer,recipe,head,'context_scores',copy)
    groups=[ps[i:i+6] for i in range(0,len(ps),6)]
    ref_groups=[]
    for i,group in enumerate(groups):
        rr=extract(TextRuntime(exe,plans,out),f'speed_ref_{i}',group,tokenizer,recipe,head,'context_scores',copy)
        ref_groups.append(np.concatenate([v.ravel() for row in rr for v in row]))
    def probe(arg):
        workers,threads,i=arg
        rr=extract(TextRuntime(fast,plans,out),f'speed_{workers}_{threads}_{i}',groups[i],tokenizer,recipe,head,'context_scores',copy)
        return np.concatenate([v.ravel() for row in rr for v in row])
    workers,speed=configure(probe,list(range(len(groups))),ref_groups,out)
    fast_full=extract(TextRuntime(fast,plans,out),'speed_full_parity',ps,tokenizer,recipe,head,'context_scores',copy)
    assert compare(reference,fast_full)['bitwise_equal']
    def generate(rt,label,parallel_jobs):
        return dict(zip(modes,ordered(lambda m:rt.generate(label+'_'+m,evaluation,tokenizer,recipe,head,hf,backend,m,copy=copy),modes,parallel_jobs)))
    old=generate(TextRuntime(fast,plans,out),'a24_reproduced',workers)
    before={m:totals(x[0]) for m,x in old.items()}
    assert before==prev['after']
    for m in modes:
        ref=json.loads((a24/(m+'_candidate.json')).read_text())
        assert [(r['id'],r['ids'],r['exact_EOS']) for r in old[m][0]]==[(r['id'],r['ids'],r['exact_EOS']) for r in ref]
    graph,fit=train_nra(plans,tokenizer,recipe,head,copy,prefixes,samples,fast,out,workers)
    candidate=[*plans[:5],graph,*plans[6:]]
    ps=prefixes[:12]
    a=extract(TextRuntime(exe,candidate,out),'a31_cache',ps,tokenizer,recipe,head,'context_scores',copy)
    b=extract(TextRuntime(plain,candidate,out),'a31_plain',ps,tokenizer,recipe,head,'context_scores',copy)
    parity=compare(a,b);assert parity['bitwise_equal']
    f=extract(TextRuntime(fast,candidate,out),'a31_fast_parity',ps,tokenizer,recipe,head,'context_scores',copy)
    fast_parity=compare(a,f);assert fast_parity['bitwise_equal']
    # Final full generation uses the original compact kernel, so runtime metrics
    # and deployment checks do not count training scratch memory as inference.
    gen=generate(TextRuntime(exe,candidate,out),'a31_candidate',1)
    after={m:totals(x[0]) for m,x in gen.items()}
    for m,(rows,_) in gen.items():(out/(m+'_candidate.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    required={m:{r['id'] for r in rows if r['split'] in ('TRAIN','AUG','REPLAY','BIND_TRAIN') and r['exact_EOS']} for m,(rows,_) in old.items()}
    missed=retained(gen,required)
    independent=('COMPOSE','PARAPHRASE','FRESH','BIND_TEST')
    splits=('REPLAY','TRAIN','COMPOSE','PARAPHRASE','AUG','FRESH','BIND_TRAIN','BIND_TEST')
    count=lambda a,m,k:a[m][k]['exact_EOS']
    total=lambda a,ks:sum(count(a,m,k) for m in modes for k in ks)
    anchor=prior['before']
    bpp=8*(sum(p.stat().st_size for p in candidate)+recipe.stat().st_size+tokenizer.stat().st_size+exe.stat().st_size+head.stat().st_size+copy.stat().st_size)/denom
    gates={'parent_reproduced':True,'training_fast_parity':fast_parity['bitwise_equal'],'cache_parity':parity['bitwise_equal'],'physical_change':fit['changed_coefficients']>0,
           'full_train_improved':fit['weighted_ce_after']<fit['weighted_ce_before']-1e-7,
           'parent_train_tokens_retained':fit['lost_parent_tokens']==0,'mastered_rows_retained':not any(missed.values()),
           'replay32':all(count(after,m,'REPLAY')==32 for m in modes),
           'no_eos_utf8_regression':all(after[m][k]['EOS']>=before[m][k]['EOS'] and after[m][k]['invalid_utf8']<=before[m][k]['invalid_utf8'] and after[m][k]['empty']<=before[m][k]['empty'] for m in modes for k in splits),
           'overall_nonregression':total(after,splits)>=total(before,splits),
           'bounded_independent_dev':all(count(after,m,k)>=count(ref,m,k)-1 for ref in (before,anchor) for m in modes for k in independent) and all(total(after,independent)>=total(ref,independent)-1 for ref in (before,anchor)),
           'bpp':bpp<=.7,'immutable_inputs':all(sha(p)==h for p,h in inputs.items())}
    result={'stage':'A3.1','accepted_parent':'A2.4','parent_run':ra['run_id'],'parent_bank_sha':sha(plans[0]),'parent_gt_sha':sha(gt),'parent_graph_sha':sha(plans[5]),'graph_sha':sha(graph),
            'speed':speed,'training_fast_parity':fast_parity,'wall_seconds':time.perf_counter()-start,'fit':fit,'before':before,'after':after,'missed':missed,'bpp':bpp,'cache_parity':parity,'gates':gates,
            'research_promotion_eligible':all(gates.values()),'candidate_accepted':False,'native_eval':{m:x[1] for m,x in gen.items()},
            'limitations':'16 pairwise router proposals, up to 4 full TRAIN checks. Existing dev suite only; full J7 and fresh holdout not run.'}
    (out/'A31_NRA_ROUTER_REPORT.json').write_text(json.dumps(result,indent=2))
    print('A31_NRA_ROUTER_REPORT',json.dumps(result),flush=True)
    assert gates['immutable_inputs']
