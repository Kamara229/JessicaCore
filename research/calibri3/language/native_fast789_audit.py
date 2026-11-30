"""Real-model FAST-7/8/9 verification on immutable A4.1.
This is a no-training benchmark, separate from the running A6.1 arms.
No candidate promotion and no release changes."""
import copy as pycopy,json,time,tempfile,os
from pathlib import Path
import numpy as np
import torch
from .native_gt_adaptive_learning import load_parent
from .native_a61_joint_learning import check_tail_route,prepare_routed,score_rows
from .native_c3p4_adaptive_train import fit_context
from .native_route_learning import sha
from .native_route_audit import build_routes,compare
from .native_c3p4_audit import extract
from .native_trace_capture import audit_capture,capture
from .native_text_bridge import TextRuntime
from .native_experiment_parallel import capacity

def run_fast789(plans,recipe,tokenizer,head,copy,prefixes,samples,evaluation,hf,backend,warm,a14,a24,a31,a41,out,denom):
    out=out.resolve();start=time.perf_counter()
    plans,prior,nr,manifest=load_parent(plans,head,copy,a14,a24,a31)
    assert manifest['accepted_version'] in ('A4.1','A6.1-bank')  # audit intentionally uses A4.1 lineage
    ga=manifest['gt_artifact'];rp=a41/ga['report'];prev=json.loads(rp.read_text());gt=a41/ga['file']
    assert prev['stage']=='A4.1' and prev['research_promotion_eligible'] and all(prev['gates'].values())
    assert sha(gt)==ga['sha256']==prev['gt_sha'] and sha(plans[2])==prev['parent_gt_sha']
    assert sha(plans[0])==prev['parent_bank_sha'] and sha(plans[5])==prev['parent_graph_sha']
    assert gt.read_bytes()[-100:]==plans[2].read_bytes()[-100:]
    plans=[*plans[:2],gt,*plans[3:]]
    inputs={p:sha(p) for p in (*plans,recipe,tokenizer,head,copy,rp)}
    threads=min(4,capacity());torch.set_num_threads(threads)
    os.environ['OMP_NUM_THREADS']='2';os.environ['OMP_DYNAMIC']='FALSE'
    normal=build_routes(out,True);tracer=build_routes(out,True,trace_capture=True)
    audit=audit_capture(normal,tracer,plans,recipe,tokenizer,head,copy,prefixes,out)
    print('FAST9_PROBE',json.dumps(audit),flush=True)
    # Compare complete old vs new preparation on a fixed, representative subset.
    ix=list(dict.fromkeys([i*(len(prefixes)-1)//23 for i in range(24)]+list(range(24))))
    ix.sort();ps=[prefixes[i] for i in ix];mapping={i:j for j,i in enumerate(ix)}
    ss=[(mapping[i],s,y,w) for i,s,y,w in samples if i in mapping]
    rt=TextRuntime(normal,plans,out)
    t=time.perf_counter();old=prepare_routed(rt,plans,recipe,tokenizer,head,copy,ps,ss,out);old_seconds=time.perf_counter()-t
    traces,native,small=capture(tracer,plans,recipe,tokenizer,head,copy,ps,out,'fast9_small')
    assert compare(old[3],native)['bitwise_equal']
    delta=max(float((x-y).abs().max()) for x,y in zip(old[0],traces))
    assert np.isfinite(delta)
    del old,traces,native
    # Full native output parity on the entire TRAIN corpus, not just argmax.
    t=time.perf_counter();reference=extract(rt,'fast9_full_reference',prefixes,tokenizer,recipe,head,'context_scores',copy);reference_seconds=time.perf_counter()-t
    traces,native,full=capture(tracer,plans,recipe,tokenizer,head,copy,prefixes,out,'fast9_full')
    parity=compare(reference,native);assert parity['bitwise_equal']
    del reference
    ce,m=score_rows(native,samples);weights=np.array([s[3] for s in samples])
    assert abs(float(np.average(ce,weights=weights))-prev['fit']['weighted_ce_after'])<1e-9
    assert int((m>0).sum())==prev['fit']['correct_after']
    # Audit gradients and the full guard, but do zero optimizer updates.
    with tempfile.TemporaryDirectory(prefix='c3_fast789_') as td:
        td=Path(td);float_gt=td/'gt_float.bin';float_gt.write_bytes(check_tail_route(gt.read_bytes()))
        pyplans=[*plans[:2],float_gt,*plans[3:]]
        scratch=td/'unchanged_bank.c3pk'
        fit=fit_context(pyplans,recipe,(traces,prefixes,samples,native),pycopy.deepcopy(warm),copy,scratch,False,steps=0,threads=threads,shared=True,guard_schedule=True)
        assert sha(scratch)==sha(plans[0])
    report={'stage':'FAST-789','accepted_parent':'A4.1','prefixes':len(prefixes),'samples':len(samples),'threads':threads,
        'probe':audit,'full_native_parity':parity,'full_capture':full,'full_reference_seconds':reference_seconds,
        'matched_subset':{'prefixes':len(ps),'old_preparation_seconds':old_seconds,'new_preparation_seconds':small['seconds'],
                          'speedup':old_seconds/small['seconds'],'max_old_python_trace_abs':delta},
        'fast7':fit['fast7_parity'],'fast8':fit['fast8_guard'],'python_native':fit['parent_parity'],
        'physical_bank_unchanged':True,'immutable_inputs':all(sha(p)==h for p,h in inputs.items()),
        'wall_seconds':time.perf_counter()-start,'candidate_accepted':False,
        'limitations':'No optimizer updates. Matched preparation speed measured on fixed subset; full capture parity verified on all TRAIN prefixes. No full experiment speed or language improvement claimed.'}
    assert report['immutable_inputs']
    (out/'FAST789_REPORT.json').write_text(json.dumps(report,indent=2))
    print('FAST789_REPORT',json.dumps(report),flush=True)
