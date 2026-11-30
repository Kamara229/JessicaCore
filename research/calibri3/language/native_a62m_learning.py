"""A6.2m: validate sibling head improvement on accepted A6.2b bank."""
import json,shutil,time,os
import numpy as np
import torch
from .native_accepted_a62 import load_a62
from .native_route_learning import sha,train_values
from .native_route_audit import build_routes,compare
from .native_c3p4_audit import extract
from .native_text_bridge import TextRuntime
from .native_a61_joint_learning import score_rows
from .native_experiment_parallel import ordered,capacity
from .native_language_pilot import totals
from .native_skill_retention import retained

def run_a62m(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,warm,a14,a24,a31,a41,a61,a62b,a62h,out,denom):
    out=out.resolve();start=time.perf_counter()
    plans,head,hp,prior,prev,head_report,manifest=load_a62(plans,head,copy,a14,a24,a31,a41,a61,a62b,a62h)
    inputs={p:sha(p) for p in (*plans,recipe,tokenizer,head,hp,copy)}
    for src,name in ((plans[0],'ACCEPTED_A62B_BANK.c3pk'),(plans[2],'ACCEPTED_A41_GT.bin'),(plans[5],'ACCEPTED_A31_NRA.bin'),(head,'ACCEPTED_HEAD.bin')):
        shutil.copyfile(src,out/name);assert sha(out/name)==sha(src)
    normal=build_routes(out,True);plain=build_routes(out,False);fast=build_routes(out,True,training_fast=True)
    workers=min(4,capacity());torch.set_num_threads(workers)
    os.environ['OMP_NUM_THREADS']='1';os.environ['OMP_DYNAMIC']='FALSE'
    rt=TextRuntime(normal,plans,out);frt=TextRuntime(fast,plans,out)
    modes=('sequential','parallel')
    previous={m:json.loads((a62b/(m+'_candidate.json')).read_text()) for m in modes}
    before={m:totals(previous[m]) for m in modes};assert before==prev['after']
    assert all([x['id'] for x in previous[m]]==[x['id'] for x in evaluation] for m in modes)
    sel=[i*(len(evaluation)-1)//15 for i in range(16)]
    for m in modes:
        rr,_=rt.generate('a62_parent_spot_'+m,[evaluation[i] for i in sel],tokenizer,recipe,head,hf,backend,m,copy=copy)
        assert [(x['id'],x['ids'],x['exact_EOS']) for x in rr]==[(previous[m][i]['id'],previous[m][i]['ids'],previous[m][i]['exact_EOS']) for i in sel]
    ps0=prefixes[:24]
    a=extract(rt,'a62_parent_compact',ps0,tokenizer,recipe,head,'context_scores',copy)
    b=extract(frt,'a62_parent_fast',ps0,tokenizer,recipe,head,'context_scores',copy)
    assert compare(a,b)['bitwise_equal']
    from .native_a62h_first_token import focus_samples
    full_ce,full_m=train_values(frt,'a62m_full_parent',prefixes,samples,tokenizer,recipe,head,copy)
    weights=np.asarray([s[3] for s in samples]);objective=lambda c:float(np.average(c,weights=weights))
    parent_ce=objective(full_ce)
    assert abs(parent_ce-prev['native_train']['weighted_ce_after'])<1e-9 and int((full_m>0).sum())==prev['native_train']['correct_after']
    anchor=full_m>0;reserve=np.where(anchor,np.minimum(full_m*.5,.02),0.)
    focus=focus_samples(prefixes,samples,evaluation,hf,backend)
    candidate=plans
    nc,nm=train_values(TextRuntime(normal,candidate,out),'a62m_native_merge',prefixes,samples,tokenizer,recipe,hp,copy)
    best_loss=objective(nc)
    print('A62M_NATIVE_MERGE',json.dumps({'ce_before':parent_ce,'ce_after':best_loss,'lost':int((anchor&(nm<=0)).sum()),'reserve_fail':int((anchor&(nm<reserve)).sum()),'first_before':int((full_m[focus]>0).sum()),'first_after':int((nm[focus]>0).sum())}),flush=True)
    shutil.copyfile(hp,out/'A62M_HEAD.bin')
    ps0=prefixes[:12]
    a=extract(TextRuntime(normal,candidate,out),'a62h_cached',ps0,tokenizer,recipe,hp,'context_scores',copy)
    b=extract(TextRuntime(plain,candidate,out),'a62_plain',ps0,tokenizer,recipe,hp,'context_scores',copy)
    parity=compare(a,b);assert parity['bitwise_equal']
    def generate(m):
        return TextRuntime(normal,candidate,out).generate('a62h_'+m,evaluation,tokenizer,recipe,hp,hf,backend,m,copy=copy)
    gen=dict(zip(modes,ordered(generate,modes,min(2,max(1,capacity()//2)))))
    after={m:totals(v[0]) for m,v in gen.items()}
    for m,(rows,_) in gen.items():(out/(m+'_candidate.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    required={m:{v['id'] for v in previous[m] if v['split'] in ('TRAIN','AUG','REPLAY','BIND_TRAIN') and v['exact_EOS']} for m in modes}
    missed=retained(gen,required)
    independent=('COMPOSE','PARAPHRASE','FRESH','BIND_TEST');splits=('REPLAY','TRAIN','COMPOSE','PARAPHRASE','AUG','FRESH','BIND_TRAIN','BIND_TEST')
    count=lambda a,m,k:a[m][k]['exact_EOS'];total=lambda a,ks:sum(count(a,m,k) for m in modes for k in ks)
    bpp=8*(sum(p.stat().st_size for p in candidate)+recipe.stat().st_size+tokenizer.stat().st_size+normal.stat().st_size +hp.stat().st_size+copy.stat().st_size)/denom
    gates={'parent_reproduced':True,'verified_head_lineage':True,
           'physical_head_change':sha(hp)!=sha(head),'full_native_train_improved':best_loss<min(parent_ce,head_report['native_train']['weighted_ce_after'])-1e-7,
           'native_train_tokens_retained':not bool((anchor&(nm<reserve)).any()),'binding_first_nonregression':int((nm[focus]>0).sum())>=int((full_m[focus]>0).sum()),'cache_parity':parity['bitwise_equal'],
           'mastered_rows_retained':not any(missed.values()),'replay32':all(count(after,m,'REPLAY')==32 for m in modes),
           'no_eos_utf8_regression':all(after[m][k]['EOS']>=before[m][k]['EOS'] and after[m][k]['invalid_utf8']<=before[m][k]['invalid_utf8'] and after[m][k]['empty']<=before[m][k]['empty'] for m in modes for k in splits),
           'overall_nonregression':total(after,splits)>=total(before,splits),
           'bounded_independent_dev':all(count(after,m,k)>=count(ref,m,k)-1 for ref in (before,prior['before']) for m in modes for k in independent) and all(total(after,independent)>=total(ref,independent)-1 for ref in (before,prior['before'])),
           'bpp':bpp<=.7,'immutable_inputs':all(sha(p)==h for p,h in inputs.items())}
    result={'stage':'A6.2m','accepted_parent':'A6.2b','parent_run':manifest['two_layer_artifact']['run_id'],'head_source_run':manifest['head_merge_candidate']['run_id'],'parent_bank_sha':sha(plans[0]),'bank_sha':sha(plans[0]),'parent_head_sha':sha(head),'head_sha':sha(hp),'gt_sha':sha(plans[2]),'graph_sha':sha(plans[5]),
            'head_source_ce':head_report['native_train']['weighted_ce_after'],'binding_first_native':{'before':int((full_m[focus]>0).sum()),'after':int((nm[focus]>0).sum()),'n':len(focus)},
            'native_train':{'weighted_ce_before':parent_ce,'weighted_ce_after':best_loss,'correct_before':int(anchor.sum()),'correct_after':int((nm>0).sum()),'lost':int((anchor&(nm<=0)).sum()),'reserve_fail':int((anchor&(nm<reserve)).sum())},
            'before':before,'after':after,'missed':missed,'bpp':bpp,'gates':gates,'native_eval':{m:x[1] for m,x in gen.items()},'wall_seconds':time.perf_counter()-start,
            'research_promotion_eligible':all(gates.values()),'candidate_accepted':False,
            'limitations':'Combination of independently verified A6.2b bank and A6.2h FP16 head. No further training or new parameters. Full native guard required before research promotion; no fresh holdout or J7.'}
    (out/'A62M_REPORT.json').write_text(json.dumps(result,indent=2));print('A62M_REPORT',json.dumps(result),flush=True)
    assert gates['immutable_inputs']
