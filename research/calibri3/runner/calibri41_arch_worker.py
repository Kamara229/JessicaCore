"""Architecture-only cycle: native audit, isolated repairs, gated candidate.
No optimizer step is persisted and no production promotion is permitted."""
import os,json,time,shutil,signal
import numpy as np
import torch as T
from torch.nn import functional as F
import calibri41_arch_base as b
from calibri41_arch_base import O,R,Path,read,save,digest,assert_inputs,left,rows_at,load,pack,DES,wn
Q=O/"calibri41_arch";Q.mkdir(exist_ok=True);b.Q=Q
SRC=O/"c4c_candidates"/"arch_source"
BANK=SRC/"BANK.c3pk";HEAD=SRC/"HEAD";REC=read(SRC/"SELECTION.json")
REPORT=Q/"REPORT.json"
report=dict(status="running",source=REC,architecture_only=True,production_promotion=False,weights_updated=False,audit={},repair={},selected=None,limitations=["Ablation is shadow-only, checked against native baseline.","Tail shadow differentiates L7-L12; early-layer state is native and frozen.","No full-model training or adaptive stopping in this cycle."])
def emit(tag,value):
    print(tag,json.dumps(value,ensure_ascii=False),flush=True)
    save(REPORT,report)
def tail(bank,ps):
    result={}
    for i in range(0,len(ps),12):
        pp=ps[i:i+12]
        v,tr=b.trace_call(lambda:b.native(b.M,bank,[list(p) for p in pp],"tail7"),len(pp))
        for p,(_,t),f in zip(pp,v[0],tr):result[p]=(t,f[:320].copy())
    assert len(result)==len(ps)
    return result
def native_scores(bank,head,ps):
    result={}
    for i in range(0,len(ps),12):
        pp=ps[i:i+12]
        result.update((p,z) for p,(_,z,_) in zip(pp,b.native_read(bank,[list(p) for p in pp],head)))
    return result
def parity(net,ps,states,native,weights):
    err=0.;same=0
    with T.no_grad():
        for p in ps:
            q=b.logits_joint(net,p,states[p],*weights).numpy()
            err=max(err,float(np.max(np.abs(q-native[p]))))
            same+=int(np.array_equal(q.argmax(-1),native[p].argmax(-1)))
    return dict(max_abs_logit_error=err,matching_argmax_prefixes=same,prefixes=len(ps))
def score_rows(scores,rows):
    ces=[];correct=0;eos_wrong=0;cont=0;eos_margins=[]
    for p,s,y,_,_ in rows:
        z=scores[p][s];ce,m=b.score(z,y);ces.append(float(ce));correct+=int(m>0)
        if y!=2:
            cont+=1;eos_wrong+=int(z.argmax()==2);eos_margins.append(float(z[2]-z[y]))
    return dict(rows=len(rows),ce=float(np.mean(ces)),correct=correct,continuation_rows=cont,premature_eos_argmax=eos_wrong,mean_eos_minus_target=float(np.mean(eos_margins)) if eos_margins else None)
def shadow_scores(net,ps,states,weights):
    with T.no_grad():
        return {p:b.logits_joint(net,p,states[p],*weights).numpy() for p in ps}
def changed_ids():
    raw=(R/"BANK.c3pk").read_bytes();cur=BANK.read_bytes()
    net=b.js.Shadow((),BANK)
    ids=[i for i,rec in enumerate(net.rec) if raw[rec[3]:rec[6]]!=cur[rec[3]:rec[6]]]
    by_layer={}
    core=(R/"CORE.bin").read_bytes()
    import struct
    for l in range(1,13):
        mids=struct.unpack_from("<34I",core,12+(l-1)*(34+640)*4)
        by_layer[str(l)]=[i for i in mids if i in ids]
    return by_layer
def greedy_check(bank,head,plan):
    rows=wn.natural_eval(bank,head,plan)
    by={i:(p,g) for i,p,g,_,_ in plan};matched_tokens=0;total=0;bad=[]
    for r in rows:
        p,_=by[r["index"]];g=r["tokens"];stride=1 if r["mode"]=="sequential" else 2
        ps=[tuple(p+g[:j]) for j in range(0,len(g),stride)]
        ns=native_scores(bank,head,ps)
        for j,pp in zip(range(0,len(g),stride),ps):
            for slot,y in enumerate(g[j:j+stride]):
                pred=int(ns[pp][slot].argmax());total+=1;matched_tokens+=int(pred==y)
                if pred!=y and len(bad)<12:bad.append(dict(index=r["index"],mode=r["mode"],position=j+slot,generated=y,uncached_argmax=pred))
    return dict(matches=matched_tokens,tokens=total,mismatches=bad,metrics=wn.natural_metrics(rows))
def gate(candidate,anchor):
    m=candidate["metrics"];a=anchor["metrics"]
    keys=("exact","first","correct_role_words","complete_sentences","utf8","exact_class")
    checks={k:m[k]>=a[k] for k in keys}
    checks.update(natural=candidate["natural"]["exact"]>=anchor["natural"]["exact"],natural_prefix=candidate["natural"]["prefix_tokens"]>=anchor["natural"]["prefix_tokens"],natural_eos=candidate["natural"]["early_eos"]<=anchor["natural"]["early_eos"],extended=candidate["extended"]["exact"]>=anchor["extended"]["exact"],augmented=candidate["augmented"]["exact"]>=anchor["augmented"]["exact"],legacy=candidate["legacy"]["correct"]>=anchor["legacy"]["correct"],causal=candidate["causal"]["gap"]>=anchor["causal"]["gap"],repeat=m["repeat"]<=a["repeat"],special=m["special"]==0 and candidate["natural"]["special"]==0 and candidate["extended"]["special"]==0 and candidate["augmented"]["special"]<=anchor["augmented"]["special"],no_lost_exact=candidate["comparison"]["lost_exact"]==0)
    return checks
def phase_timeout(_signum,_frame):
    report["status"]="phase_budget_exhausted";save(REPORT,report)
    raise TimeoutError("architecture phase time budget exhausted")
def main():
    signal.signal(signal.SIGALRM,phase_timeout)
    signal.alarm(3600)
    audit_start=time.perf_counter()
    assert_inputs()
    assert digest(BANK)==REC["bank_sha"] and digest(HEAD)==REC["head_sha"]
    assert len(rows_at(SRC/"generation"))==568
    ids,d,z,gu,beta=load(HEAD);weights=(d,z,gu,beta)
    assert pack(*weights)==HEAD.read_bytes()
    dst=Q/"selected";shutil.copytree(SRC,dst);report["selected"]=dict(bank_sha=REC["bank_sha"],head_sha=REC["head_sha"],recurrence="legacy",depth=8,metrics=REC["metrics"])
    save(REPORT,report)
    os.environ["C41_ANCHORED"]="0";os.environ["C4_BETA_DEPTH"]="8"
    rng=np.random.default_rng(411)
    rows=[DES[1][int(i)] for i in rng.choice(len(DES[1]),24,replace=False)]
    rows += [(tuple(p+g[:j]),0,g[j],1.,j==0) for _,p,g,_,_ in wn.NATURAL_TRAIN[:8] for j in sorted({0,len(g)//2,len(g)-1})]
    ps=list(dict.fromkeys(r[0] for r in rows))
    audit=report["audit"];audit["changed_matrices_by_layer"]=changed_ids()
    states=tail(BANK,ps);native=native_scores(BANK,HEAD,ps)
    net=b.js.Shadow((),BANK)
    audit["current_bank_parity"]=parity(net,ps,states,native,weights)
    assert audit["current_bank_parity"]["max_abs_logit_error"]<.008 and audit["current_bank_parity"]["matching_argmax_prefixes"]==len(ps)
    stale=tail(R/"BANK.c3pk",ps)
    audit["stale_boundary_max_abs"]=max(float(np.max(np.abs(states[p][0]-stale[p][0]))) for p in ps)
    audit["stale_tail_current_shadow"]=parity(net,ps,stale,native,weights)
    del stale
    audit["baseline"]=score_rows(native,rows)
    audit["ablations"]={}
    for flag in ("disable_sparse","disable_global","disable_beta","disable_copy"):
        setattr(net,flag,True)
        audit["ablations"][flag]=score_rows(shadow_scores(net,ps,states,weights),rows)
        setattr(net,flag,False)
        emit("C41_ABLATION",dict(component=flag,result=audit["ablations"][flag]))
    audit["native_depth"]={}
    for depth in (1,2,4,8):
        os.environ["C4_BETA_DEPTH"]=str(depth);ts=time.perf_counter()
        audit["native_depth"][str(depth)]=dict(score_rows(native_scores(BANK,HEAD,ps),rows),seconds=time.perf_counter()-ts)
    os.environ["C4_BETA_DEPTH"]="8"
    audit["native_cached_vs_uncached"]=greedy_check(BANK,HEAD,wn.NATURAL_TRAIN[:4])
    audit["elapsed_seconds"]=time.perf_counter()-audit_start
    emit("C41_AUDIT_COMPLETE",audit)
    signal.alarm(7200)
    repair_start=time.perf_counter()
    # Repair current-bank tail graph, preserving all prior early and late records.
    repair=report["repair"]
    mids,end=b.select_mids(BANK,104)
    train=b.js.Shadow(mids,BANK)
    raw=BANK.read_bytes();assert train.serialize(b.coordvec(train))==raw
    assert set(train.train)==set(mids)
    repair["current_bank_serialization_exact"]=True
    repair["trainable_tail_matrices"]=len(mids);repair["tail_layers"]=list(range(7,end+1))
    repair["preserved_early_matrices"]=sum(len(audit["changed_matrices_by_layer"][str(l)]) for l in range(1,7))
    repair["legacy_parity"]=parity(train,ps,states,native,weights)
    assert repair["legacy_parity"]["max_abs_logit_error"]<.008 and repair["legacy_parity"]["matching_argmax_prefixes"]==len(ps)
    # Backpropagation smoke test: no optimizer step and no weight writes.
    d1,z1,g1,b1=(x.detach().clone().requires_grad_() for x in weights)
    for p,s,y,_,_ in rows[:2]:
        q=b.logits_joint(train,p,states[p],d1,z1,g1,b1)[s]
        (q.logsumexp(0)-q[y]).backward()
    grads=[float(x.grad.norm()) for x in train.params if x.grad is not None]
    hgrads=[float(x.grad.norm()) for x in (d1,z1,g1,b1) if x.grad is not None]
    assert len(grads)==len(train.params) and len(hgrads)==4 and np.isfinite(grads+hgrads).all() and sum(grads)>0 and sum(hgrads)>0
    repair["gradient_smoke"]=dict(core_tensors=len(grads),core_norm_sum=sum(grads),head_norms=hgrads)
    del train,d1,z1,g1,b1
    emit("C41_DATAFLOW_REPAIRED",repair)
    # Optional bounded recurrence candidate. Same bytes, same parameter count.
    os.environ["C41_ANCHORED"]="1"
    repair["anchored_parity"]={};repair["anchored_depth"]={}
    for depth in (1,2,4,8):
        os.environ["C4_BETA_DEPTH"]=str(depth);ts=time.perf_counter()
        ns=native_scores(BANK,HEAD,ps);p=parity(net,ps,states,ns,weights)
        repair["anchored_parity"][str(depth)]=p
        assert p["max_abs_logit_error"]<.008 and p["matching_argmax_prefixes"]==len(ps)
        repair["anchored_depth"][str(depth)]=dict(score_rows(ns,rows),seconds=time.perf_counter()-ts)
    os.environ["C4_BETA_DEPTH"]="8"
    plan=wn.NATURAL_TRAIN[:12]+b.EXTRA[:12]
    os.environ["C41_ANCHORED"]="0";base_screen=wn.natural_metrics(wn.natural_eval(BANK,HEAD,plan))
    os.environ["C41_ANCHORED"]="1";candidate_screen=wn.natural_metrics(wn.natural_eval(BANK,HEAD,plan))
    repair["screen"]=dict(legacy=base_screen,anchored=candidate_screen)
    eligible=candidate_screen["exact"]>=base_screen["exact"] and candidate_screen["prefix_tokens"]>=base_screen["prefix_tokens"] and candidate_screen["early_eos"]<=base_screen["early_eos"] and candidate_screen["utf8"]>=base_screen["utf8"] and candidate_screen["special"]<=base_screen["special"]
    repair["anchored_screen_pass"]=eligible;emit("C41_RECURRENCE_SCREEN",repair["screen"])
    if eligible and left()>1800:
        cand=Q/"anchored";cand.mkdir()
        shutil.copy2(BANK,cand/"BANK.c3pk");shutil.copy2(HEAD,cand/"HEAD")
        rec=b.evaluate(cand/"BANK.c3pk",cand/"HEAD",cand,rows_at(SRC/"generation"))
        if rec is not None:
            checks=gate(rec,REC);repair["anchored_full"]=rec;repair["anchored_gate"]=checks
            gain=rec["metrics"]["exact"]>REC["metrics"]["exact"] or rec["natural"]["exact"]>REC["natural"]["exact"] or rec["natural"]["early_eos"]<REC["natural"]["early_eos"]
            if all(checks.values()) and gain:
                report["selected"]=dict(bank_sha=rec["bank_sha"],head_sha=rec["head_sha"],recurrence="anchored",depth=8,metrics=rec["metrics"])
                save(cand/"SELECTION.json",rec)
                old=Q/"selected-legacy";dst.rename(old);cand.rename(dst)
    # Final holdout is diagnostic only; not used to select architecture.
    os.environ["C41_ANCHORED"]="1" if report["selected"]["recurrence"]=="anchored" else "0"
    if left()>400:
        plan=wn.NATURAL_HOLD+b.FRESH
        report["holdout"]={}
        for depth in (1,2,4,8):
            if left()<260:break
            os.environ["C4_BETA_DEPTH"]=str(depth);ts=time.perf_counter()
            gen=wn.natural_eval(BANK,HEAD,plan)
            save(Q/f"holdout_depth_{depth}.json",gen)
            report["holdout"][str(depth)]=dict(wn.natural_metrics(gen),seconds=time.perf_counter()-ts)
            emit("C41_HOLDOUT",dict(depth=depth,metrics=report["holdout"][str(depth)]))
    assert digest(BANK)==REC["bank_sha"] and digest(HEAD)==REC["head_sha"]
    assert digest(dst/"BANK.c3pk")==REC["bank_sha"] and digest(dst/"HEAD")==REC["head_sha"]
    save(dst/"ARCH_CONFIG.json",dict(recurrence=report["selected"]["recurrence"],depth=8,required_env={"C41_ANCHORED":os.environ["C41_ANCHORED"],"C4_BETA_DEPTH":"8"},training_dataflow="current bank, tail-only trainable matrices",production=False))
    repair["elapsed_seconds"]=time.perf_counter()-repair_start
    signal.alarm(0)
    report["status"]="complete";emit("C41_RESULT",report)
    assert_inputs()
if __name__=="__main__":main()
