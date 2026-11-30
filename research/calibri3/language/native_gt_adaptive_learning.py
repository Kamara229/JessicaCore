"""A4.1: learn existing late Green Tunnel gate/mix coefficients on A3.1.
Pre-NRA activations are reused only when every upstream byte is identical.
Full native guard and both generation modes remain mandatory."""
import hashlib,json,shutil,tempfile,time
from pathlib import Path
import numpy as np
from .native_route_learning import load_accepted,train_values,sha
from .native_route_audit import build_routes,compare
from .native_c3p4_audit import extract
from .native_text_bridge import TextRuntime
from .native_early_cache_key import late_gt_key,seal,verify
from .native_language_pilot import totals
from .native_skill_retention import retained

FIELDS={'gate':81920,'mix':81968}
def edit_gt(raw,field,layer,delta):
    if len(raw)!=82116 or raw[82016:82020]!=b'C3R2' or field not in FIELDS or layer not in range(6,12):
        raise ValueError('only late gate/mix edits in accepted routed plan')
    if not np.isfinite(delta) or not 0<abs(delta)<=.125:raise ValueError('step')
    i=FIELDS[field]+4*layer
    value=np.frombuffer(raw[i:i+4],dtype='<f4').copy()
    value[0]+=delta
    if not np.isfinite(value).all():raise ValueError('nonfinite parameter')
    result=raw[:i]+value.tobytes()+raw[i+4:]
    assert result!=raw and len(result)==len(raw)
    return result

def load_parent(plans,head,copy,a14,a24,a31):
    plans,prior,manifest=load_accepted(plans,head,copy,a14)
    assert manifest['accepted_version'] in ('A3.1','A4.1','A6.1-bank','A6.2b','A6.2m','A6.3','A6.4','A6.5','A7.1')
    ra=manifest['route_artifact'];na=manifest['nra_artifact']
    prev=json.loads((a24/ra['report']).read_text());nr=json.loads((a31/na['report']).read_text())
    gt=a24/ra['file'];graph=a31/na['file']
    assert all(prev['gates'].values()) and all(nr['gates'].values()) and nr['research_promotion_eligible']
    assert sha(gt)==ra['sha256']==prev['gt_sha']==nr['parent_gt_sha']
    assert sha(plans[0])==nr['parent_bank_sha']
    assert sha(plans[5])==nr['parent_graph_sha']==na['parent_sha256']
    assert sha(graph)==nr['graph_sha']==na['sha256']
    assert gt.read_bytes()[:-100]==plans[2].read_bytes()
    return [*plans[:2],gt,*plans[3:5],graph,*plans[6:]],prior,nr,manifest

def train_gt(plans,recipe,tokenizer,head,copy,prefixes,samples,normal,early,out):
    raw=plans[2].read_bytes()
    weights=np.array([s[3] for s in samples])
    obj=lambda c,w:float(np.average(c,weights=w))
    start=time.perf_counter()
    # Full ordinary native reference provides a hard, independent parity check.
    base_ce,base_m=train_values(TextRuntime(normal,plans,out),'gt_full_reference',prefixes,samples,tokenizer,recipe,head,copy)
    anchor=base_m>0;reserve=np.where(anchor,np.minimum(base_m*.5,.02),0.)
    rng=np.random.default_rng(20270225)
    hard=sorted({s[0] for s,m in zip(samples,base_m) if m<=0 and s[3]<4})
    replay=sorted({s[0] for s in samples if s[3]>=4})
    near=sorted({s[0] for s,m in zip(samples,base_m) if 0<m<.25})
    take=lambda p,n:list(map(int,rng.choice(p,size=min(n,len(p)),replace=False)))
    chosen=sorted(set(take(hard,28)+take(replay,16)+take(near,16)))
    assert hard and replay and chosen
    ix={i:j for j,i in enumerate(chosen)}
    mask=np.array([s[0] in ix for s in samples]);ps=[prefixes[i] for i in chosen]
    ss=[(ix[i],s,y,w) for i,s,y,w in samples if i in ix]
    sw=weights[mask];ref=base_m[mask];ref_loss=obj(base_ce[mask],sw)
    rows=[];shortlist=[];best=obj(base_ce,weights);best_m=base_m;best_raw=raw;selected=None
    with tempfile.TemporaryDirectory(prefix='c3_a41_') as td:
        tmp=Path(td);trial=tmp/'gt_trial.bin'
        def rt(pl,cache,mode):
            return TextRuntime(early,pl,out,{'C3_EARLY_'+mode:str(cache)})
        full=tmp/'full.bin';screen=tmp/'screen.bin'
        for c,pp,sp,ce0,m0,label in ((full,prefixes,samples,base_ce,base_m,'full'),(screen,ps,ss,base_ce[mask],ref,'screen')):
            ce,m=train_values(rt(plans,c,'WRITE'),'gt_capture_'+label,pp,sp,tokenizer,recipe,head,copy)
            assert np.array_equal(ce,ce0) and np.array_equal(m,m0)
            seal(c,late_gt_key(early,plans,recipe,tokenizer,pp),pp)
            assert verify(c,late_gt_key(early,plans,recipe,tokenizer,pp),pp)
        def evaluate(candidate,full_eval,label):
            trial.write_bytes(candidate);pl=[*plans[:2],trial,*plans[3:]]
            pp,sp,c=(prefixes,samples,full) if full_eval else (ps,ss,screen)
            assert late_gt_key(early,pl,recipe,tokenizer,pp)==late_gt_key(early,plans,recipe,tokenizer,pp)
            return train_values(rt(pl,c,'READ'),label,pp,sp,tokenizer,recipe,head,copy)
        # 24 independent low-amplitude physical proposals, all six late layers.
        for layer in range(6,12):
            for field in ('gate','mix'):
                for delta in (-.03125,.03125):
                    cand=edit_gt(raw,field,layer,delta);i=len(rows)
                    ce,m=evaluate(cand,False,f'gt_screen_{i}')
                    loss=obj(ce,sw);lost=int(((ref>0)&(m<=0)).sum())
                    rows.append({'layer':layer+1,'field':field,'delta':delta,'screen_ce':loss,'screen_lost':lost})
                    if lost==0 and loss<ref_loss-1e-7:shortlist.append((loss,i,cand))
        for _,i,cand in sorted(shortlist,key=lambda x:x[:2])[:4]:
            ce,m=evaluate(cand,True,f'gt_guard_{i}')
            loss=obj(ce,weights);lost=int((anchor&(m<=0)).sum());fail=int((anchor&(m<reserve)).sum())
            rows[i].update(full_ce=loss,full_lost=lost,reserve_fail=fail)
            if np.isfinite(loss) and not lost and not fail and loss<best-1e-7:
                best=loss;best_m=m;best_raw=cand;selected=i
        for c,pp in ((full,prefixes),(screen,ps)):
            assert verify(c,late_gt_key(early,plans,recipe,tokenizer,pp),pp)
    path=out/'GT_ADAPTIVE.bin';path.write_bytes(best_raw)
    candidate=[*plans[:2],path,*plans[3:]]
    # Every selected candidate must reproduce on the ordinary packed runtime,
    # including every TRAIN token margin, not only a small sample.
    ce,m=train_values(TextRuntime(normal,candidate,out),'gt_final_reference',prefixes,samples,tokenizer,recipe,head,copy)
    assert np.array_equal(m,best_m) and obj(ce,weights)==best
    changed=int(np.count_nonzero(np.frombuffer(raw[:82016],dtype='<f4')!=np.frombuffer(best_raw[:82016],dtype='<f4')))
    assert raw[82016:]==best_raw[82016:] and len(raw)==len(best_raw)
    return path,{'proposals':rows,'selected':selected,'changed_coefficients':changed,
                 'weighted_ce_before':obj(base_ce,weights),'weighted_ce_after':best,
                 'correct_before':int(anchor.sum()),'correct_after':int((best_m>0).sum()),
                 'lost_parent_tokens':int((anchor&(best_m<=0)).sum()),'prefixes':len(prefixes),'samples':len(samples),
                 'full_native_guard_parity':True,'seconds':time.perf_counter()-start}

def run_a41(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,a14,a24,a31,out,denom):
    out=out.resolve();start=time.perf_counter()
    plans,prior,nr,manifest=load_parent(plans,head,copy,a14,a24,a31)
    inputs={p:sha(p) for p in (*plans,recipe,tokenizer,head,copy)}
    for src,name in ((plans[0],'ACCEPTED_A14_BANK.c3pk'),(plans[2],'ACCEPTED_A24_GT.bin'),(plans[5],'ACCEPTED_A31_NRA.bin')):
        shutil.copyfile(src,out/name);assert sha(out/name)==sha(src)
    normal=build_routes(out,True);plain=build_routes(out,False);early=build_routes(out,True,early_cache=True)
    modes=('sequential','parallel');base_rt=TextRuntime(normal,plans,out)
    old={m:json.loads((a31/(m+'_candidate.json')).read_text()) for m in modes}
    before={m:totals(old[m]) for m in modes};assert before==nr['after']
    # Preserve full prior evaluation from accepted immutable artifact; re-run a
    # deterministic subset of 24 rows in each mode and the full TRAIN reference.
    sel=[i*(len(evaluation)-1)//23 for i in range(24)]
    for m in modes:
        rr,_=base_rt.generate('a31_spot_'+m,[evaluation[i] for i in sel],tokenizer,recipe,head,hf,backend,m,copy=copy)
        assert [(x['id'],x['ids'],x['exact_EOS']) for x in rr]==[(old[m][i]['id'],old[m][i]['ids'],old[m][i]['exact_EOS']) for i in sel]
    gt,fit=train_gt(plans,recipe,tokenizer,head,copy,prefixes,samples,normal,early,out)
    assert abs(fit['weighted_ce_before']-nr['fit']['weighted_ce_after'])<1e-9 and fit['correct_before']==nr['fit']['correct_after']
    candidate=[*plans[:2],gt,*plans[3:]]
    ps=prefixes[:12]
    a=extract(TextRuntime(normal,candidate,out),'a41_cache',ps,tokenizer,recipe,head,'context_scores',copy)
    b=extract(TextRuntime(plain,candidate,out),'a41_plain',ps,tokenizer,recipe,head,'context_scores',copy)
    parity=compare(a,b);assert parity['bitwise_equal']
    rt=TextRuntime(normal,candidate,out)
    gen={m:rt.generate('a41_'+m,evaluation,tokenizer,recipe,head,hf,backend,m,copy=copy) for m in modes}
    after={m:totals(x[0]) for m,x in gen.items()}
    for m,(rows,_) in gen.items():(out/(m+'_candidate.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    required={m:{r['id'] for r in old[m] if r['split'] in ('TRAIN','AUG','REPLAY','BIND_TRAIN') and r['exact_EOS']} for m in modes}
    missed=retained(gen,required)
    independent=('COMPOSE','PARAPHRASE','FRESH','BIND_TEST');splits=('REPLAY','TRAIN','COMPOSE','PARAPHRASE','AUG','FRESH','BIND_TRAIN','BIND_TEST')
    count=lambda a,m,k:a[m][k]['exact_EOS']
    total=lambda a,ks:sum(count(a,m,k) for m in modes for k in ks)
    anchor=prior['before']
    bpp=8*(sum(p.stat().st_size for p in candidate)+recipe.stat().st_size+tokenizer.stat().st_size+normal.stat().st_size+head.stat().st_size+copy.stat().st_size)/denom
    gates={'parent_spot_and_full_train':True,'cache_parity':parity['bitwise_equal'],'full_native_guard_parity':fit['full_native_guard_parity'],
           'physical_change':fit['changed_coefficients']>0,'full_train_improved':fit['weighted_ce_after']<fit['weighted_ce_before']-1e-7,
           'parent_train_tokens_retained':fit['lost_parent_tokens']==0,'mastered_rows_retained':not any(missed.values()),
           'replay32':all(count(after,m,'REPLAY')==32 for m in modes),
           'no_eos_utf8_regression':all(after[m][k]['EOS']>=before[m][k]['EOS'] and after[m][k]['invalid_utf8']<=before[m][k]['invalid_utf8'] and after[m][k]['empty']<=before[m][k]['empty'] for m in modes for k in splits),
           'overall_nonregression':total(after,splits)>=total(before,splits),
           'bounded_independent_dev':all(count(after,m,k)>=count(ref,m,k)-1 for ref in (before,anchor) for m in modes for k in independent) and all(total(after,independent)>=total(ref,independent)-1 for ref in (before,anchor)),
           'bpp':bpp<=.7,'immutable_inputs':all(sha(p)==h for p,h in inputs.items())}
    report={'stage':'A4.1','accepted_parent':'A3.1','parent_run':manifest['nra_artifact']['run_id'],
            'parent_bank_sha':sha(plans[0]),'parent_gt_sha':sha(plans[2]),'parent_graph_sha':sha(plans[5]),'gt_sha':sha(gt),
            'fit':fit,'before':before,'after':after,'missed':missed,'bpp':bpp,'gates':gates,'cache_parity':parity,
            'research_promotion_eligible':all(gates.values()),'candidate_accepted':False,'native_eval':{m:x[1] for m,x in gen.items()},
            'wall_seconds':time.perf_counter()-start,
            'limitations':'24 single late GT proposals. Prior immutable full generation reused with spot reproduction; complete candidate generation and TRAIN guard. No full J7 or fresh holdout.'}
    (out/'A41_GT_ADAPTIVE_REPORT.json').write_text(json.dumps(report,indent=2))
    print('A41_GT_ADAPTIVE_REPORT',json.dumps(report),flush=True)
    assert gates['immutable_inputs']
