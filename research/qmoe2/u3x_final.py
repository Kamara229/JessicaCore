"""U2 final audit: fixed-size recovery, fresh held-out prompts, native parity.
Never promote a failing model. Historical replay tests are not independent."""
import argparse,gc,json,random,subprocess,sys
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
import u1_native_runtime as R
import q1_scale_training as Q
import c2_layerwise as C
import q1_corpus as D
def read(p):return json.loads(p.read_text())
def main(a):
    bundle=a.out/"bundle";m=read(bundle/"manifest.json");stages=read(a.out/"stages.json")
    assert len(stages)==7 and m["source_effective_bytes"]==121325284
    q1=read(a.q1_report/"candidate_reference.json");u1=read(a.initial_report/"reference.json");u2=read(a.u2_report/"native.json");parent=read(a.parent_report/"native.json")
    n1=read(a.source_report/"native.json")["rows"]
    tok=AutoTokenizer.from_pretrained(bundle,local_files_only=True);eos=Q.eos_list(bundle)
    audit=read(a.corpus/"audit.json");assert len(audit)==1000
    used={D.norm(x["prompt"]) for split in ("train","dev","audit") for x in read(a.corpus/(split+".json"))}
    used.update(D.norm(x["prompt"]) for x in read(a.u2_report/"fresh.json"))
    used.update(D.norm(x["prompt"]) for x in read(a.parent_report/"fresh.json"))
    D.SEED=20261221;raw=D.make("audit",10000);fresh=[]
    for lang in ("en","ru"):
        candidates=[x for x in raw if x["lang"]==lang and D.norm(x["prompt"]) not in used]
        random.Random(20261221).shuffle(candidates);fresh+=candidates[:250]
    assert len(fresh)==500
    for i,x in enumerate(fresh):x["id"]=f"u3x_fresh_{i:04d}"
    C.write(a.out/"fresh.json",fresh)
    lib=bundle/"n1_kernel.so"
    subprocess.run(["gcc","-O3","-march=native","-ffp-contract=off","-fopenmp","-shared","-fPIC",str(bundle/"n1_packed_kernel.c"),"-o",str(lib)],check=True)
    m["files"][lib.name]=R.sha(lib);C.write(bundle/"manifest.json",m)
    model,_,_=R.load(a.q1,lib,False)
    fq=Q.evaluate(model,tok,eos,fresh);del model;gc.collect()
    model,_,_=R.load(a.initial,lib,False)
    fu=Q.evaluate(model,tok,eos,fresh);del model;gc.collect()
    model,_,_=R.load(a.u2,lib,False)
    f2=Q.evaluate(model,tok,eos,fresh);del model;gc.collect()
    model,_,_=R.load(a.parent,lib,False)
    fp=Q.evaluate(model,tok,eos,fresh);del model;gc.collect()
    model,_,_=R.load(bundle,lib,False)
    ra=Q.evaluate(model,tok,eos,audit);rl=Q.legacy(a,model,tok,eos);rf=Q.evaluate(model,tok,eos,fresh)
    C.write(a.out/"reference.json",{"rows":ra,"legacy":rl,"fresh":rf})
    del model;gc.collect()
    # Fresh process isolates native peak RSS from reference/training allocations.
    subprocess.run([sys.executable,__file__,"--native-only","--out",str(a.out),"--corpus",str(a.corpus),"--source-report",str(a.source_report)],check=True)
    native=read(a.out/"native.json");na=native["rows"];nl=native["legacy"];nf=native["fresh"];info=native["info"]
    def exact(x,y):
        assert [r["id"] for r in x]==[r["id"] for r in y]
        return sum(r["tokens"]==s["tokens"] for r,s in zip(x,y))
    def factlost(x,y):
        assert [r["id"] for r in x]==[r["id"] for r in y]
        return [r["id"] for r,s in zip(x,y) if r["correct"] is True and s["correct"] is not True]
    def openchanged(x,y):
        return [r["id"] for r,s in zip(x,y) if r["correct"] is None and r["tokens"]!=s["tokens"]]
    active=sum(s["active_seconds"] for s in stages)
    qlost=C.protected(q1["rows"],na);ulost=C.protected(u1["rows"],na)
    u2lost=C.protected(u2["rows"],na);u2fresh=C.protected(f2,nf)
    parentlost=C.protected(parent["rows"],na);parentfresh=C.protected(fp,nf);parentfact=factlost(parent["legacy"],nl)
    qfact=factlost(q1["legacy"],nl);nfact=factlost(n1,nl)
    qopen=openchanged(q1["legacy"],nl)
    qfresh=C.protected(fq,nf);ufresh=C.protected(fu,nf)
    gates={"five_hour_budget":sum(s["active_seconds"] for s in stages[:-1])>=18000,"parent_known_no_loss":not parentlost,"parent_fresh_no_loss":not parentfresh,"parent_legacy_factual_no_loss":not parentfact,"u2_known_no_loss":not u2lost,"u2_fresh_no_loss":not u2fresh,"overall_target":Q.summary(na)["all"]["accuracy"]>=.60,"en_target":Q.summary(na)["en"]["accuracy"]>=.76,"ru_target":Q.summary(na)["ru"]["accuracy"]>=.44,"writing_target":Q.summary(na)["writing"]["accuracy"]>=.55,"q1_known_no_loss":not qlost,"u1_known_no_loss":not ulost,"q1_legacy_factual_no_loss":not qfact,"n1_legacy_factual_recovered":not nfact,"q1_legacy_open_exact":not qopen,"q1_fresh_no_loss":not qfresh,"u1_fresh_no_loss":not ufresh,"native_exact_audit":exact(ra,na)==1000,"native_exact_legacy":exact(rl,nl)==67,"native_exact_fresh":exact(rf,nf)==500,"no_dense_fp32":info["fp32_2d_parameters"]==0 and info["packed_matrices"]==210 and info["packed_vocab_shared"],"fixed_weight_budget":m["source_effective_bytes"]==121325284}
    result={"gates":gates,"candidate_pass":all(gates.values()),"promoted":False,"reason":"human-rated free-text audit still needed; historical replay tests are training-seen","active_seconds":active,"training_and_analysis_active_seconds":sum(s["active_seconds"] for s in stages[:-1]),"stages":stages,"effective_bytes":m["source_effective_bytes"],"bpp":m["source_effective_bytes"]*8/m["parameters_unique"],"quality":Q.summary(na),"parent_quality":Q.summary(parent["rows"]),"parent_lost_ids":parentlost,"parent_legacy_factual_lost":parentfact,"fresh_parent":Q.summary(fp),"fresh_parent_lost_ids":parentfresh,"u2_quality":Q.summary(u2["rows"]),"u2_lost_ids":u2lost,"fresh_u2":Q.summary(f2),"fresh_u2_lost_ids":u2fresh,"q1_quality":Q.summary(q1["rows"]),"u1_quality":Q.summary(u1["rows"]),"q1_lost_ids":qlost,"u1_lost_ids":ulost,"q1_legacy_factual_lost":qfact,"n1_legacy_factual_lost":nfact,"q1_legacy_open_changed":qopen,"fresh_q1":Q.summary(fq),"fresh_u1":Q.summary(fu),"fresh_candidate":Q.summary(nf),"fresh_q1_lost_ids":qfresh,"fresh_u1_lost_ids":ufresh,"native_exact":{"audit":exact(ra,na),"legacy":exact(rl,nl),"fresh":exact(rf,nf)},"native":info,"native_rss":native["rss"],"native_tok_s":sum(len(r["tokens"]) for r in na)/sum(r["seconds"] for r in na),"limitations":"selected vocabulary row index QAT; body scale-only; fresh synthetic tasks; no human free-text rating"}
    C.write(a.out/"U3X_FINAL.json",result);C.log("U3X_FINAL",result)
def native_only(a):
    bundle=a.out/"bundle"
    tok=AutoTokenizer.from_pretrained(bundle,local_files_only=True);eos=Q.eos_list(bundle)
    model,k,info=R.load(bundle,bundle/"n1_kernel.so",True)
    na=Q.evaluate(model,tok,eos,read(a.corpus/"audit.json"));nl=Q.legacy(a,model,tok,eos);nf=Q.evaluate(model,tok,eos,read(a.out/"fresh.json"))
    C.write(a.out/"native.json",{"rows":na,"legacy":nl,"fresh":nf,"info":info,"rss":R.rss()})
    C.log("U3X_NATIVE",{"count":len(na)+len(nl)+len(nf),"rss":R.rss(),"info":info})
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--native-only",action="store_true")
    for x in ("q1","q1-report","initial","initial-report","u2","u2-report","parent","parent-report","source-report","corpus","out"):p.add_argument("--"+x,type=Path,required=x in ("source-report","corpus","out"))
    a=p.parse_args()
    if a.native_only:native_only(a)
    else:
        assert all(getattr(a,k) is not None for k in ("q1","q1_report","initial","initial_report","u2","u2_report","parent","parent_report"))
        main(a)
