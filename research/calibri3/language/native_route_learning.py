"""A2.4: bounded-strength discrete route learning, starting from accepted A1.4.
Only TRAIN scores select routes. The existing independent suite is now a
development regression guard; a fresh holdout is required for release."""
import hashlib,json,shutil
from pathlib import Path
import numpy as np
from .native_route_audit import build_routes,route_bytes
from .native_c3p4_audit import extract
from .native_text_bridge import TextRuntime
from .native_language_pilot import totals
from .native_skill_retention import retained

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_accepted(plans,head,copy,a14):
    manifest=json.loads(Path(__file__).with_name('accepted_research_baseline.json').read_text())
    report=json.loads((a14/manifest['artifact']['report']).read_text())
    bank=a14/manifest['artifact']['file']
    assert report['stage']=='A1.4' and report['immutable_inputs']
    assert [sha(p) for p in plans]==report['parent_plan_shas']
    assert sha(plans[0])==manifest['parent_bank_sha256']
    assert sha(head)==report['parent_head_sha']==manifest['inherited_head_sha256']
    assert sha(copy)==report['parent_copy_sha']==manifest['inherited_copy_sha256']
    arm=report['arms']['adaptive']
    assert sha(bank)==arm['bank_sha']==manifest['artifact']['sha256']
    assert bank.stat().st_size==plans[0].stat().st_size
    assert not any(arm['missed'].values()) and arm['bpp']<=.7
    assert {k for k,v in report['gates'].items() if not v}==set(manifest['waived_strict_gates'])
    assert arm['fit']['after']['lost_parent_tokens']==0
    return [bank,*plans[1:]],report,manifest

def train_values(rt,label,prefixes,samples,tokenizer,recipe,head,copy):
    rows=extract(rt,label,prefixes,tokenizer,recipe,head,'context_scores',copy)
    ce=[];margin=[]
    for i,s,y,w in samples:
        v=rows[i][1][s]
        gold=float(v[y]);other=max(float(v[:y].max()) if y else -np.inf,float(v[y+1:].max()) if y+1<len(v) else -np.inf)
        ce.append(float(np.logaddexp.reduce(v.astype(np.float64)))-gold)
        margin.append(gold-other)
    return np.asarray(ce),np.asarray(margin)

def train_routes(plans,tokenizer,recipe,head,copy,prefixes,samples,exe,out):
    original=plans[2].read_bytes()
    assert len(original)==4*(2*32*320+24)
    routes=np.zeros((11,32),dtype=np.uint8)
    weights=np.array([s[3] for s in samples])
    def objective(ce,w):return float(np.average(ce,weights=w))
    def runtime(path):return TextRuntime(exe,[*plans[:2],path,*plans[3:]],out)
    base_ce,base_margin=train_values(runtime(plans[2]),'route_full_parent',prefixes,samples,tokenizer,recipe,head,copy)
    base_loss=objective(base_ce,weights)
    anchor=base_margin>0
    reserve=np.where(anchor,np.minimum(base_margin*.5,.02),0.)
    # Select difficult TRAIN prefixes plus protected examples, without
    # consulting any independent/dev prompts.
    rng=np.random.default_rng(20270223)
    hard=sorted({s[0] for s,m in zip(samples,base_margin) if m<=0 and s[3]<4})
    replay=sorted({s[0] for s in samples if s[3]>=4})
    take=lambda p,n:list(map(int,rng.choice(p,size=min(n,len(p)),replace=False)))
    chosen=sorted(set(take(hard,32)+take(replay,16)))
    assert chosen and hard and replay
    lookup={i:j for j,i in enumerate(chosen)}
    mask=np.array([s[0] in lookup for s in samples])
    ps=[prefixes[i] for i in chosen]
    ss=[(lookup[i],s,y,w) for i,s,y,w in samples if i in lookup]
    w=weights[mask];ref=base_margin[mask];ref_loss=objective(base_ce[mask],w)
    proposals=[];shortlist=[]
    trial=out/'ROUTE_TRIAL.bin'
    # A2.3 found beneficial but over-large changes. Retry the same physical
    # channels at 1/8 and 1/32 strength. Include all eleven transitions.
    channels=(28,10,5,16,12,23,0,12,14,7,26)
    try:
        # A no-op encoded plan must preserve all CPU scores exactly.
        trial.write_bytes(original+route_bytes(routes,5))
        c,m=train_values(runtime(trial),'route_zero_check',ps,ss,tokenizer,recipe,head,copy)
        assert np.array_equal(c,base_ce[mask]) and np.array_equal(m,ref)
        for shift in (3,5):
            for layer,ch in enumerate(channels):
                mode=1+layer%3
                a=routes.copy();a[layer,ch]=mode
                trial.write_bytes(original+route_bytes(a,shift))
                i=len(proposals)
                c,m=train_values(runtime(trial),f'route_screen_{i}',ps,ss,tokenizer,recipe,head,copy)
                loss=objective(c,w);lost=int(((ref>0)&(m<=0)).sum())
                row={'layer_transition':layer+1,'channel':ch,'mode':mode,'shift':shift,
                     'strength':2.**-shift,'screen_ce':loss,'screen_lost':lost}
                proposals.append(row)
                if lost==0 and loss<ref_loss-1e-7:shortlist.append((loss,i,a,shift))
        best_loss=base_loss;best_margin=base_margin;selected=None;best_shift=5
        # Include the best candidate of each strength, not only the largest changes.
        selected_for_guard=[]
        for shift in (3,5):
            selected_for_guard.extend(sorted([p for p in shortlist if p[3]==shift],key=lambda x:x[:2])[:3])
        for _,i,a,shift in selected_for_guard:
            trial.write_bytes(original+route_bytes(a,shift))
            c,m=train_values(runtime(trial),f'route_guard_{i}',prefixes,samples,tokenizer,recipe,head,copy)
            loss=objective(c,weights)
            lost=int((anchor&(m<=0)).sum())
            reserve_fail=int((anchor&(m<reserve)).sum())
            proposals[i].update(full_ce=loss,full_lost=lost,reserve_fail=reserve_fail)
            if np.isfinite(loss) and not lost and not reserve_fail and loss<best_loss-1e-7:
                best_loss=loss;best_margin=m;selected=i;routes=a.copy();best_shift=shift
        gt=out/'GT_LEARNED_ROUTES.bin';gt.write_bytes(original+route_bytes(routes,best_shift))
    finally:
        if trial.exists():trial.unlink()
    return gt,{'method':'discrete TRAIN-only residual route search','train_prefixes':len(prefixes),'train_samples':len(samples),
               'screen_prefixes':len(ps),'proposals':proposals,'selected_proposal':selected,
               'selected_transition':None if selected is None else proposals[selected]['layer_transition'],
               'route_strength':2.**-best_shift,'changed_routes':int((routes!=0).sum()),
               'weighted_ce_before':base_loss,'weighted_ce_after':best_loss,
               'correct_before':int(anchor.sum()),'correct_after':int((best_margin>0).sum()),
               'lost_parent_tokens':int((anchor&(best_margin<=0)).sum())}

def run_route_learning(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,a14,out,denom):
    out=out.resolve()
    plans,prior,manifest=load_accepted(plans,head,copy,a14)
    inputs={p:sha(p) for p in (*plans,recipe,tokenizer,head,copy,a14/manifest['artifact']['report'])}
    bank=out/'ACCEPTED_A14_BANK.c3pk';shutil.copyfile(plans[0],bank)
    assert sha(bank)==manifest['artifact']['sha256']
    exe=build_routes(out,True)
    plain=build_routes(out,False)
    parent=TextRuntime(exe,plans,out)
    modes=('sequential','parallel')
    def generate(rt,label):
        return {m:rt.generate(label+'_'+m,evaluation,tokenizer,recipe,head,hf,backend,m,copy=copy) for m in modes}
    old=generate(parent,'a14_reproduced')
    before={m:totals(x[0]) for m,x in old.items()}
    assert before==prior['arms']['adaptive']['after'], 'Accepted weights failed exact metric reproduction'
    for m in modes:
        reference=json.loads((a14/('adaptive_'+m+'.json')).read_text())
        assert [(r['id'],r['ids'],r['exact_EOS']) for r in old[m][0]]==[(r['id'],r['ids'],r['exact_EOS']) for r in reference]
    gt,fit=train_routes(plans,tokenizer,recipe,head,copy,prefixes,samples,exe,out)
    candidate=[*plans[:2],gt,*plans[3:]]
    from .native_route_audit import compare
    ps=prefixes[:12]
    a=extract(TextRuntime(exe,candidate,out),'a24_cache',ps,tokenizer,recipe,head,'context_scores',copy)
    b=extract(TextRuntime(plain,candidate,out),'a24_plain',ps,tokenizer,recipe,head,'context_scores',copy)
    cache_parity=compare(a,b)
    assert cache_parity['bitwise_equal']
    gen=generate(TextRuntime(exe,candidate,out),'a24_candidate')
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
    gates={'parent_reproduced':True,'cache_parity':cache_parity['bitwise_equal'],'physical_route_change':fit['changed_routes']>0,
           'full_train_improved':fit['weighted_ce_after']<fit['weighted_ce_before']-1e-7,
           'parent_train_tokens_retained':fit['lost_parent_tokens']==0,
           'mastered_rows_retained':not any(missed.values()),
           'replay32':all(count(after,m,'REPLAY')==32 for m in modes),
           'no_eos_utf8_regression':all(after[m][k]['EOS']>=before[m][k]['EOS'] and after[m][k]['invalid_utf8']<=before[m][k]['invalid_utf8'] and after[m][k]['empty']<=before[m][k]['empty'] for m in modes for k in splits),
           'overall_nonregression':total(after,splits)>=total(before,splits),
           'bounded_independent_dev':all(count(after,m,k)>=count(ref,m,k)-1 for ref in (before,anchor) for m in modes for k in independent) and all(total(after,independent)>=total(ref,independent)-1 for ref in (before,anchor)),
           'bpp':bpp<=.7,'immutable_inputs':all(sha(p)==h for p,h in inputs.items())}
    report={'stage':'A2.4','accepted_parent':'A1.4-adaptive','parent_bank_sha':sha(bank),
            'parent_run':manifest['artifact']['run_id'],'fit':fit,'before':before,'after':after,'missed':missed,
            'bpp':bpp,'cache_parity':cache_parity,'gt_sha':sha(gt),'gates':gates,'research_promotion_eligible':all(gates.values()),
            'candidate_accepted':False,'native_eval':{m:x[1] for m,x in gen.items()},
            'limitations':'Search of 22 residual single-route proposals at two strengths, full TRAIN guard for at most 6; independent suite is dev now; full J7 and fresh holdout not run.'}
    (out/'A24_ROUTE_LEARNING_REPORT.json').write_text(json.dumps(report,indent=2))
    print('A24_ROUTE_LEARNING_REPORT',json.dumps(report),flush=True)
    assert gates['immutable_inputs']
