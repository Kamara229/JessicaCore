"""A5.1: calibrate confidence-gated two-token generation on accepted A4.1.
Select threshold on TRAIN generation only; freeze before full development evaluation.
Never replace the existing sequential/parallel modes or modify model weights."""
import json,shutil,time,os,struct
from pathlib import Path
from .native_gt_adaptive_learning import load_parent
from .native_route_learning import sha
from .native_route_audit import build_routes,compare
from .native_c3p4_audit import extract
from .native_text_bridge import TextRuntime
from .native_language_pilot import totals
from .native_experiment_parallel import ordered,capacity

def run_a51(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,a14,a24,a31,a41,out,denom):
    out=out.resolve();start=time.perf_counter()
    plans,prior,nr,manifest=load_parent(plans,head,copy,a14,a24,a31)
    assert manifest['accepted_version']=='A4.1'
    ga=manifest['gt_artifact'];report_path=a41/ga['report'];prev=json.loads(report_path.read_text())
    gt=a41/ga['file']
    assert prev['stage']=='A4.1' and prev['research_promotion_eligible'] and all(prev['gates'].values())
    assert sha(gt)==ga['sha256']==prev['gt_sha']
    assert sha(plans[2])==prev['parent_gt_sha'] and sha(plans[5])==prev['parent_graph_sha'] and sha(plans[0])==prev['parent_bank_sha']
    assert len(gt.read_bytes())==len(plans[2].read_bytes()) and gt.read_bytes()[-100:]==plans[2].read_bytes()[-100:]
    plans=[*plans[:2],gt,*plans[3:]]
    inputs={p:sha(p) for p in (*plans,recipe,tokenizer,head,copy,report_path)}
    for src,name in ((plans[0],'ACCEPTED_A14_BANK.c3pk'),(gt,'ACCEPTED_A41_GT.bin'),(plans[5],'ACCEPTED_A31_NRA.bin')):
        shutil.copyfile(src,out/name);assert sha(out/name)==sha(src)
    normal=build_routes(out,True);fast=build_routes(out,True,training_fast=True)
    workers=min(4,capacity());os.environ['OMP_NUM_THREADS']='1';os.environ['OMP_DYNAMIC']='FALSE'
    ps=prefixes[:24]
    a=extract(TextRuntime(normal,plans,out),'a51_compact',ps,tokenizer,recipe,head,'context_scores',copy)
    b=extract(TextRuntime(fast,plans,out),'a51_fast',ps,tokenizer,recipe,head,'context_scores',copy)
    parity=compare(a,b);assert parity['bitwise_equal']
    modes=('sequential','parallel')
    previous={m:json.loads((a41/(m+'_candidate.json')).read_text()) for m in modes}
    assert {m:totals(previous[m]) for m in modes}==prev['after']
    assert all([x['id'] for x in previous[m]]==[x['id'] for x in evaluation] for m in modes)
    train_splits=('TRAIN','AUG','REPLAY','BIND_TRAIN')
    ix=[i for i,x in enumerate(evaluation) if x['split'] in train_splits]
    train=[evaluation[i] for i in ix]
    refs={m:[previous[m][i] for i in ix] for m in modes}
    required={x['id'] for x in refs['sequential'] if x['exact_EOS']}
    exact=lambda rows:sum(x['exact_EOS'] for x in rows)
    forwards=lambda rows:sum(x['calls'] for x in rows)
    seq_calls=forwards(refs['sequential'])
    par_exact=exact(refs['parallel'])
    # Predeclared thresholds; only TRAIN outputs determine selection.
    thresholds=(.25,1.,4.,16.,64.)
    def trial(item):
        i,t=item
        rows,stats=TextRuntime(fast,plans,out).generate(f'a51_train_{i}',train,tokenizer,recipe,head,hf,backend,'adaptive',copy=copy,adaptive_margin=t)
        missed=len(required-{x['id'] for x in rows if x['exact_EOS']})
        safe=not missed and exact(rows)>=par_exact and all(x['EOS'] and x['answer'] and '\ufffd' not in x['answer'] for x in rows)
        return {'threshold':t,'exact':exact(rows),'missed_sequential_train':missed,'calls':forwards(rows),'eligible':safe,'seconds':stats['seconds']}
    trials=ordered(trial,list(enumerate(thresholds)),workers)
    eligible=[x for x in trials if x['eligible'] and x['calls']<seq_calls]
    # Fallback is deliberately sequential-equivalent; no improvement claim.
    selected=min(eligible,key=lambda x:(-x['exact'],x['calls'],x['threshold'])) if eligible else None
    threshold=selected['threshold'] if selected else 1e6
    (out/'ADAPTIVE_MARGIN.bin').write_bytes(struct.pack('<f',threshold))
    rt=TextRuntime(normal,plans,out)
    # Matched compact runtime comparisons, no fast scratch or concurrent
    # tasks during timing; all full development rows remain untouched.
    gen={m:rt.generate('a51_'+m,evaluation,tokenizer,recipe,head,hf,backend,m,copy=copy) for m in modes}
    for m in modes:
        assert [(x['id'],x['ids'],x['exact_EOS']) for x in gen[m][0]]==[(x['id'],x['ids'],x['exact_EOS']) for x in previous[m]]
    rows,stats=rt.generate('a51_adaptive',evaluation,tokenizer,recipe,head,hf,backend,'adaptive',copy=copy,adaptive_margin=threshold)
    gen['adaptive']=(rows,stats)
    after={m:totals(v[0]) for m,v in gen.items()}
    for m,(rr,_) in gen.items():(out/(m+'_candidate.json')).write_text(json.dumps(rr,ensure_ascii=False,indent=2))
    seq=gen['sequential'][0];par=gen['parallel'][0]
    required_full={x['id'] for x in seq if x['split'] in train_splits and x['exact_EOS']}
    missed=len(required_full-{x['id'] for x in rows if x['exact_EOS']})
    independent=('COMPOSE','PARAPHRASE','FRESH','BIND_TEST')
    independent_exact=lambda rr:sum(x['exact_EOS'] for x in rr if x['split'] in independent)
    # An additional decoding mode must preserve sequential mastered rows,
    # exceed fixed parallel quality, and save forwards relative to sequential.
    bpp=8*(sum(p.stat().st_size for p in plans)+recipe.stat().st_size+tokenizer.stat().st_size+normal.stat().st_size+head.stat().st_size+copy.stat().st_size+4)/denom
    gates={'parent_reproduced':True,'fast_parity':parity['bitwise_equal'],'train_threshold_selected':selected is not None,
           'mastered_sequential_retained':missed==0,'replay32':after['adaptive']['REPLAY']['exact_EOS']==32,
           'no_eos_utf8_regression':all(x['EOS'] and x['answer'] and '\ufffd' not in x['answer'] for x in rows),
           'quality_at_least_parallel':exact(rows)>=exact(par),
           'bounded_independent_vs_sequential':independent_exact(rows)>=independent_exact(seq)-1 and all(after['adaptive'][k]['exact_EOS']>=after['sequential'][k]['exact_EOS']-1 for k in independent),
           'fewer_core_forwards':forwards(rows)<forwards(seq),
           'bpp':bpp<=.7,'immutable_inputs':all(sha(p)==h for p,h in inputs.items())}
    result={'stage':'A5.1','accepted_parent':'A4.1','parent_run':ga['run_id'],'threshold':threshold,'trials':trials,'train_rows':len(train),
            'train_seq_calls':seq_calls,'train_parallel_exact':par_exact,'selected':selected,'after':after,'missed_sequential':missed,
            'exact':{m:exact(v[0]) for m,v in gen.items()},'forwards':{m:forwards(v[0]) for m,v in gen.items()},
            'bpp':bpp,'gates':gates,'native_eval':{m:v[1] for m,v in gen.items()},'wall_seconds':time.perf_counter()-start,
            'research_promotion_eligible':all(gates.values()),'candidate_accepted':False,
            'limitations':'Adaptive mode only, no weight changes. Training-only threshold search; existing development suite not independent release holdout. Full J7 pending. Fewer forwards do not guarantee lower latency.'}
    (out/'A51_ADAPTIVE_GENERATION_REPORT.json').write_text(json.dumps(result,indent=2))
    print('A51_ADAPTIVE_GENERATION_REPORT',json.dumps(result),flush=True)
    assert gates['immutable_inputs']
