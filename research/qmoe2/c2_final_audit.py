"""C2 final audit: native parity, frozen regression set and untouched new prompts.
Fresh synthetic prompts are not independent template families; disclose scope.
"""
import argparse,json,hashlib,random,time,subprocess,gc
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
import c2_native_runtime as R
import c2_layerwise as C
import q1_scale_training as Q
import q1_corpus as D
def read(p):return json.loads(p.read_text())
def main(a):
    p=read(a.out/"progress.json");bundle=a.out/"bundle";m=read(bundle/"manifest.json")
    assert m["c2"]["processed_layers"]==list(range(1,31))
    assert m["source_effective_bytes"]==C.volume(m)<=162023108
    old=read(a.parent_report/"candidate_reference.json")
    assert not C.protected(old["rows"],p["current_audit"])
    assert not C.legacy_bad(old["legacy"],p["current_legacy"])
    # Build on current CPU; weights are never modified by rebuilding the library.
    lib=bundle/"n1_kernel.so"
    subprocess.run(["gcc","-O3","-march=native","-ffp-contract=off","-fopenmp","-shared","-fPIC",str(bundle/"n1_packed_kernel.c"),"-o",str(lib)],check=True)
    m["files"][lib.name]=R.sha(lib);C.write(bundle/"manifest.json",m)
    tok=AutoTokenizer.from_pretrained(bundle,local_files_only=True);eos=Q.eos_list(bundle)
    audit=read(a.corpus/"audit.json")
    used={D.norm(x["prompt"]) for split in ("train","dev","audit") for x in read(a.corpus/(split+".json"))}
    D.SEED=20261214
    raw=D.make("audit",2400)
    fresh=[]
    for lang in ("en","ru"):
        candidates=[x for x in raw if x["lang"]==lang and D.norm(x["prompt"]) not in used]
        rng=random.Random(20261214);rng.shuffle(candidates)
        fresh.extend(candidates[:120])
    assert len(fresh)==240
    for i,x in enumerate(fresh):x["id"]=f"c2_fresh_{i:04d}"
    C.write(a.out/"fresh.json",fresh)
    # Reference and native independently loaded, no reconstructed weights in native mode.
    ref,_,_=R.load(bundle,lib,False)
    fresh_ref=Q.evaluate(ref,tok,eos,fresh)
    C.write(a.out/"fresh_reference.json",fresh_ref)
    del ref;gc.collect()
    parent,pk,pi=R.load(a.bundle,lib,True)
    base_fresh=Q.evaluate(parent,tok,eos,fresh)
    C.write(a.out/"fresh_q1_native.json",base_fresh)
    del parent;gc.collect()
    native,k,info=R.load(bundle,lib,True)
    nat_fresh=Q.evaluate(native,tok,eos,fresh)
    nat_audit=Q.evaluate(native,tok,eos,audit)
    nat_legacy=Q.legacy(a,native,tok,eos)
    C.write(a.out/"native_fresh.json",nat_fresh);C.write(a.out/"native_audit.json",nat_audit);C.write(a.out/"native_legacy.json",nat_legacy)
    def exact(a,b):
        assert [x["id"] for x in a]==[x["id"] for x in b]
        return sum(x["tokens"]==y["tokens"] for x,y in zip(a,b))
    n1=read(a.source_report/"native.json")["rows"]
    historical=[x["id"] for x,y in zip(n1,nat_legacy) if x["correct"] is True and y["correct"] is not True]
    def speed(rows):return sum(len(r["tokens"]) for r in rows)/sum(r["seconds"] for r in rows)
    gates={"all_layers_tested":len(p["layers"])==30,"smaller_archive":m["source_effective_bytes"]<162023108,"known_regression":not C.protected(old["rows"],nat_audit),"legacy_q1_regression":not C.legacy_bad(old["legacy"],nat_legacy),"fresh_regression":not C.protected(base_fresh,nat_fresh),"native_exact_known":exact(p["current_audit"],nat_audit)==1000,"native_exact_legacy":exact(p["current_legacy"],nat_legacy)==67,"native_exact_fresh":exact(fresh_ref,nat_fresh)==240,"no_fp32_weights":info["fp32_2d_parameters"]==0 and info["packed_matrices"]==210}
    result={"gates":gates,"compression_candidate_pass":all(gates.values()),"promoted":False,"promotion_blocker":"Q1 was not fully attested; N1 retention and open-text evaluation remain separate requirements","n1_legacy_regressions":historical,"known_q1":Q.summary(old["rows"]),"known_candidate":Q.summary(nat_audit),"fresh_q1":Q.summary(base_fresh),"fresh_candidate":Q.summary(nat_fresh),"fresh_lost_ids":C.protected(base_fresh,nat_fresh),"legacy_q1_lost_ids":C.legacy_bad(old["legacy"],nat_legacy),"native_exact":{"known":exact(p["current_audit"],nat_audit),"legacy":exact(p["current_legacy"],nat_legacy),"fresh":exact(fresh_ref,nat_fresh)},"effective_bytes":m["source_effective_bytes"],"bpp":m["source_effective_bytes"]*8/m["parameters_unique"],"processed":len(p["layers"]),"accepted_layers":[x["layer"] for x in p["layers"] if x["accepted"]],"saved_bytes":162023108-m["source_effective_bytes"],"native_modes":k.calls,"fp32_2d_parameters":info["fp32_2d_parameters"],"fresh_native_speed":{"q1":speed(base_fresh),"c2":speed(nat_fresh)},"fresh_limitations":"new prompts and seed, same synthetic task families; no human open-text rating","layers":p["layers"]}
    C.write(a.out/"C2_FINAL.json",result)
    C.log("C2_FINAL",{k:v for k,v in result.items() if k!="layers"})
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("bundle","parent-report","source-report","corpus","out"):p.add_argument("--"+x,type=Path,required=True)
    main(p.parse_args())
