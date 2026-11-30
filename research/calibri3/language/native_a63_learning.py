"""A6.3: four-layer semantic-targeted adaptation on an accepted checkpoint."""
import json,shutil,time,os
import numpy as np
import torch
from .native_a63_parent import load_parent
from .native_route_learning import sha,train_values
from .native_route_audit import build_routes,compare
from .native_c3p4_audit import extract
from .native_text_bridge import TextRuntime
from .native_a61_joint_learning import score_rows
from .native_a63_four_layer_grad import propose_four
from .native_a62h_first_token import focus_samples
from .native_experiment_parallel import ordered,capacity
from .native_language_pilot import totals
from .native_skill_retention import retained

def run_a63(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,warm,a14,a24,a31,a41,a61,a62b,a62h,out,denom,a62m=None):
    out=out.resolve();start=time.perf_counter()
    premerge_head=head
    plans,head,prior,prev,parent_version,source,parent_run=load_parent(plans,head,copy,warm,a14,a24,a31,a41,a61,a62b,a62h,a62m)
    inputs={p:sha(p) for p in (*plans,recipe,tokenizer,head,copy)}
    for src,name in ((plans[0],'ACCEPTED_PARENT_BANK.c3pk'),(plans[2],'ACCEPTED_A41_GT.bin'),(plans[5],'ACCEPTED_A31_NRA.bin'),(head,'ACCEPTED_HEAD.bin')):
        shutil.copyfile(src,out/name);assert sha(out/name)==sha(src)
    normal=build_routes(out,True);plain=build_routes(out,False);fast=build_routes(out,True,training_fast=True)
    workers=min(4,capacity());torch.set_num_threads(workers)
    os.environ['OMP_NUM_THREADS']='1';os.environ['OMP_DYNAMIC']='FALSE'
    rt=TextRuntime(normal,plans,out);frt=TextRuntime(fast,plans,out)
    modes=('sequential','parallel')
    previous={m:json.loads((source/(m+'_candidate.json')).read_text()) for m in modes}
    before={m:totals(previous[m]) for m in modes};assert before==prev['after']
    assert all([x['id'] for x in previous[m]]==[x['id'] for x in evaluation] for m in modes)
    sel=[i*(len(evaluation)-1)//15 for i in range(16)]
    for m in modes:
        rr,_=rt.generate('a63_parent_spot_'+m,[evaluation[i] for i in sel],tokenizer,recipe,head,hf,backend,m,copy=copy)
        assert [(x['id'],x['ids'],x['exact_EOS']) for x in rr]==[(previous[m][i]['id'],previous[m][i]['ids'],previous[m][i]['exact_EOS']) for i in sel]
    ps0=prefixes[:24]
    a=extract(rt,'a63_parent_compact',ps0,tokenizer,recipe,head,'context_scores',copy)
    b=extract(frt,'a63_parent_fast',ps0,tokenizer,recipe,head,'context_scores',copy)
    assert compare(a,b)['bitwise_equal']
    # Full parent token reference from fast native; verify accepted metrics.
    full_ce,full_m=train_values(frt,'a63_full_parent',prefixes,samples,tokenizer,recipe,head,copy)
    weights=np.asarray([s[3] for s in samples]);objective=lambda c,w:float(np.average(c,weights=w))
    parent_ce=objective(full_ce,weights)
    assert abs(parent_ce-prev['native_train']['weighted_ce_after'])<1e-9 and int((full_m>0).sum())==prev['native_train']['correct_after']
    anchor=full_m>0;reserve=np.where(anchor,np.minimum(full_m*.5,.02),0.)
    legacy_floor=reserve.copy();legacy_deficit=np.zeros(len(samples),dtype=bool)
    if parent_version=='A6.2m':
        # The single waived reserve shortfall must never accumulate. The old
        # A6.2b head on the same bank provides its exact, original floor.
        _,old_m=train_values(frt,'a63_premerge_floor',prefixes,samples,tokenizer,recipe,premerge_head,copy)
        assert not ((old_m>0)&~anchor).any()
        legacy_floor=np.where(old_m>0,np.minimum(old_m*.5,.02),0.)
        legacy_deficit=(old_m>0)&(full_m<legacy_floor)
        assert int(legacy_deficit.sum())==1
        reserve=np.maximum(reserve,np.minimum(legacy_floor,full_m))
        print('A63_LEGACY_MARGIN',json.dumps([{'sample':int(i),'margin':float(full_m[i]),'original_floor':float(legacy_floor[i])} for i in np.where(legacy_deficit)[0]]),flush=True)
    focus=focus_samples(prefixes,samples,evaluation,hf,backend)
    focus_set=set(focus);focus_prefixes=sorted({samples[j][0] for j in focus})
    rng=np.random.default_rng(20270227)
    hard=sorted({s[0] for s,m in zip(samples,full_m) if m<=0 and s[3]<4})
    replay=sorted({s[0] for s in samples if s[3]>=4})
    near_samples=sorted((i for i,m in enumerate(full_m) if 0<m<.5),key=lambda i:full_m[i])[:16]
    near=sorted({samples[i][0] for i in near_samples}|{samples[i][0] for i in np.where(legacy_deficit)[0]})
    take=lambda p,n:list(map(int,rng.choice(p,min(n,len(p)),replace=False)))
    chosen=sorted(set(take(hard,16)+take(replay,12)+near+focus_prefixes))
    assert hard and replay and chosen
    ix={i:j for j,i in enumerate(chosen)}
    ps=[prefixes[i] for i in chosen]
    ss=[(ix[i],s,y,w) for i,s,y,w in samples if i in ix]
    mask=np.array([s[0] in ix for s in samples]);sw=weights[mask]
    native=extract(frt,'a63_gradient_native',ps,tokenizer,recipe,head,'context_scores',copy)
    c,m=score_rows(native,ss);assert np.array_equal(c,full_ce[mask]) and np.array_equal(m,full_m[mask])
    focus_local=[k for k,j in enumerate(np.where(mask)[0]) if int(j) in focus_set]
    assert len(focus_local)==len(focus)==48
    boundary=extract(frt,'a63_l7_boundary',ps,tokenizer,recipe,'-','tail7')
    proposals,grad=propose_four(plans,recipe,warm,copy,ps,ss,boundary,native,out,focus_local)
    print('A63_GRADIENT',json.dumps(grad),flush=True)
    del boundary,native
    def eval_one(item,full):
        label,path,moves=item
        pp,sp=(prefixes,samples) if full else (ps,ss)
        return train_values(TextRuntime(fast,[path,*plans[1:]],out),'a63_'+('guard_' if full else 'screen_')+label,pp,sp,tokenizer,recipe,head,copy)
    screens=[];eligible=[]
    for item,(ce,m) in zip(proposals,ordered(lambda v:eval_one(v,False),proposals,workers)):
        label,path,moves=item;lost=int(((full_m[mask]>0)&(m<=0)).sum());loss=objective(ce,sw)
        failed=np.where((full_m[mask]>0)&(m<reserve[mask]))[0]
        row={'label':label,'moves':moves,'screen_ce':loss,'screen_lost':lost,'screen_reserve_fail':len(failed),
             'failed_samples':[{'sample':int(np.where(mask)[0][i]),'before':float(full_m[mask][i]),'after':float(m[i])} for i in failed]}
        row['focus_correct']=int((m[focus_local]>0).sum())
        row['focus_ce']=float(ce[focus_local].mean())
        screens.append(row)
        if not lost and not len(failed) and loss<objective(full_ce[mask],sw)-1e-7 and row['focus_ce']<=float(full_ce[focus].mean())+1e-7:
            # Rank actual semantic accuracy first, then target CE, then global CE.
            eligible.append(((-row['focus_correct'],row['focus_ce'],loss),label,item))
    # One best joint and one best single, plus third overall if distinct.
    ranked=sorted(eligible,key=lambda v:v[:2]);short=[]
    for predicate in (lambda x:x.startswith('joint4'),lambda x:x.startswith('joint_lower') or x.startswith('layer9') or x.startswith('layer10'),lambda x:x.startswith('joint_upper') or x.startswith('layer11') or x.startswith('layer12')):
        best=next((v for v in ranked if predicate(v[1])),None)
        if best and best not in short:short.append(best)
    for v in ranked:
        if len(short)>=4:break
        if v not in short:short.append(v)
    selected=None;best_loss=parent_ce;best_m=full_m;best_ce=full_ce
    first_before=int((full_m[focus]>0).sum());focus_ce_before=float(full_ce[focus].mean())
    best_rank=(-first_before,focus_ce_before,parent_ce)
    for v,(ce,m) in zip(short,ordered(lambda x:eval_one(x[2],True),short,workers)):
        loss=objective(ce,weights);lost=int((anchor&(m<=0)).sum());fail=int((anchor&(m<reserve)).sum())
        first=int((m[focus]>0).sum());fc=float(ce[focus].mean())
        next(x for x in screens if x['label']==v[1]).update(full_ce=loss,full_lost=lost,reserve_fail=fail,full_focus_correct=first,full_focus_ce=fc)
        rank=(-first,fc,loss)
        if np.isfinite(loss) and not lost and not fail and loss<parent_ce-1e-7 and first>=first_before and fc<=focus_ce_before+1e-7 and rank<best_rank:
            best_loss=loss;best_m=m;best_ce=ce;selected=v[2];best_rank=rank
    bank=out/'A63_BANK.c3pk';shutil.copyfile(selected[1] if selected else plans[0],bank)
    candidate=[bank,*plans[1:]]
    # Full independent native verification, using the ordinary compact kernel.
    nc,nm=train_values(TextRuntime(normal,candidate,out),'a63_final_native_guard',prefixes,samples,tokenizer,recipe,head,copy)
    assert np.array_equal(nc,best_ce) and np.array_equal(nm,best_m)
    ps0=prefixes[:12]
    a=extract(TextRuntime(normal,candidate,out),'a63_cached',ps0,tokenizer,recipe,head,'context_scores',copy)
    b=extract(TextRuntime(plain,candidate,out),'a63_plain',ps0,tokenizer,recipe,head,'context_scores',copy)
    parity=compare(a,b);assert parity['bitwise_equal']
    def generate(m):
        return TextRuntime(normal,candidate,out).generate('a63_'+m,evaluation,tokenizer,recipe,head,hf,backend,m,copy=copy)
    gen=dict(zip(modes,ordered(generate,modes,min(2,max(1,capacity()//2)))))
    after={m:totals(v[0]) for m,v in gen.items()}
    for m,(rows,_) in gen.items():(out/(m+'_candidate.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    required={m:{v['id'] for v in previous[m] if v['split'] in ('TRAIN','AUG','REPLAY','BIND_TRAIN') and v['exact_EOS']} for m in modes}
    missed=retained(gen,required)
    independent=('COMPOSE','PARAPHRASE','FRESH','BIND_TEST');splits=('REPLAY','TRAIN','COMPOSE','PARAPHRASE','AUG','FRESH','BIND_TRAIN','BIND_TEST')
    count=lambda a,m,k:a[m][k]['exact_EOS'];total=lambda a,ks:sum(count(a,m,k) for m in modes for k in ks)
    bpp=8*(sum(p.stat().st_size for p in candidate)+recipe.stat().st_size+tokenizer.stat().st_size+normal.stat().st_size+head.stat().st_size+copy.stat().st_size)/denom
    moves=selected[2] if selected else []
    gates={'parent_reproduced':True,'gradient_parity':grad['top1_equal'] and grad['margin_sign_equal'],
           'physical_bank_change':sha(bank)!=sha(plans[0]),'full_native_train_improved':best_loss<parent_ce-1e-7,
           'native_train_tokens_retained':not bool((anchor&(nm<reserve)).any()),'no_accumulated_legacy_margin_deficit':not bool(((nm<legacy_floor)&anchor&~legacy_deficit).any()) and not bool((legacy_deficit&(nm<full_m)).any()),'binding_first_nonregression':int((nm[focus]>0).sum())>=first_before and float(nc[focus].mean())<=focus_ce_before+1e-7,'cache_parity':parity['bitwise_equal'],
           'mastered_rows_retained':not any(missed.values()),'replay32':all(count(after,m,'REPLAY')==32 for m in modes),
           'no_eos_utf8_regression':all(after[m][k]['EOS']>=before[m][k]['EOS'] and after[m][k]['invalid_utf8']<=before[m][k]['invalid_utf8'] and after[m][k]['empty']<=before[m][k]['empty'] for m in modes for k in splits),
           'overall_nonregression':total(after,splits)>=total(before,splits),
           'bounded_independent_dev':all(count(after,m,k)>=count(ref,m,k)-1 for ref in (before,prior['before']) for m in modes for k in independent) and all(total(after,independent)>=total(ref,independent)-1 for ref in (before,prior['before'])),
           'bpp':bpp<=.7,'immutable_inputs':all(sha(p)==h for p,h in inputs.items())}
    result={'stage':'A6.3','accepted_parent':parent_version,'parent_run':parent_run,'parent_bank_sha':sha(plans[0]),'bank_sha':sha(bank),'head_sha':sha(head),'gt_sha':sha(plans[2]),'graph_sha':sha(plans[5]),
            'gradient':grad,'proposals':screens,'selected':selected[0] if selected else None,'physical_moves':moves,
            'layers_changed':sorted({9+x['matrix_index']//6 for x in moves}),
            'binding_first_native':{'before':first_before,'after':int((nm[focus]>0).sum()),'n':len(focus),'ce_before':focus_ce_before,'ce_after':float(nc[focus].mean())},
            'native_train':{'weighted_ce_before':parent_ce,'weighted_ce_after':best_loss,'correct_before':int(anchor.sum()),'correct_after':int((nm>0).sum()),'lost':int((anchor&(nm<=0)).sum()),'reserve_fail':int((anchor&(nm<reserve)).sum())},
            'legacy_margin':{'deficit_before':int(legacy_deficit.sum()),'deficit_after':int(((nm<legacy_floor)&anchor).sum()),'repaired':int((legacy_deficit&(nm>=legacy_floor)).sum())},
            'before':before,'after':after,'missed':missed,'bpp':bpp,'gates':gates,'native_eval':{m:x[1] for m,x in gen.items()},'wall_seconds':time.perf_counter()-start,
            'research_promotion_eligible':all(gates.values()),'candidate_accepted':False,
            'limitations':'Four-layer semantic-targeted gradient proposals across L9-L12. Exact native ranking prioritizes correct first tokens, then focus CE, then total CE. Single and pair fallback allowed and explicitly reported. No permanent dense master, no head change, no fresh release holdout or J7.'}
    (out/'A63_REPORT.json').write_text(json.dumps(result,indent=2));print('A63_REPORT',json.dumps(result),flush=True)
    assert gates['immutable_inputs']
