"""C3 final: native equivalence plus exact K2-Plane physical bundle storage."""
import argparse,gc,json,random,shutil,subprocess
from pathlib import Path
import c3_native_runtime as R
import c3_overnight as C
import c2_layerwise as G
import k2_plane_lossless as P
import q1_scale_training as Q
import q1_corpus as D
from transformers import AutoTokenizer
def read(p):return json.loads(p.read_text())
def main(a):
    bundle=a.out/"bundle";m=read(bundle/"manifest.json");p=read(a.out/"progress.json")
    assert len(p["stages"])==2 and m["source_effective_bytes"]==G.volume(m)
    parent=read(a.parent_report/"candidate_reference.json")
    assert not G.protected(parent["rows"],p["current_audit"])
    assert not G.legacy_bad(parent["legacy"],p["current_legacy"])
    lib=bundle/"n1_kernel.so"
    subprocess.run(["gcc","-O3","-march=native","-ffp-contract=off","-fopenmp","-shared","-fPIC",str(bundle/"n1_packed_kernel.c"),"-o",str(lib)],check=True)
    m["files"][lib.name]=R.sha(lib);C.write(bundle/"manifest.json",m)
    tok=AutoTokenizer.from_pretrained(bundle,local_files_only=True);eos=Q.eos_list(bundle)
    audit=read(a.corpus/"audit.json")
    used={D.norm(x["prompt"]) for split in ("train","dev","audit") for x in read(a.corpus/(split+".json"))}
    D.SEED=20261215
    raw=D.make("audit",2400);fresh=[]
    for lang in ("en","ru"):
        candidates=[x for x in raw if x["lang"]==lang and D.norm(x["prompt"]) not in used]
        random.Random(20261215).shuffle(candidates);fresh+=candidates[:120]
    assert len(fresh)==240
    for i,x in enumerate(fresh):x["id"]=f"c3_fresh_{i:04d}"
    C.write(a.out/"fresh.json",fresh)
    ref,_,_=R.load(bundle,lib,False)
    fr=Q.evaluate(ref,tok,eos,fresh)
    del ref;gc.collect()
    base,bk,bi=R.load(a.bundle,lib,True)
    bf=Q.evaluate(base,tok,eos,fresh)
    del base;gc.collect()
    # Entropy-code the exact final physical files. Includes full index and framing.
    arc=a.out/"archive";arc.mkdir();rest=a.out/"restored";rest.mkdir();rows=[]
    for f in sorted(bundle.iterdir()):
        if not f.is_file():continue
        dst=arc/(f.name+".c2p");r=P.encode_file(f,dst)
        if dst.stat().st_size>=f.stat().st_size:
            dst.unlink();dst=arc/f.name;shutil.copyfile(f,dst);shutil.copyfile(dst,rest/f.name);storage="raw"
        else:P.restore_file(dst,rest/f.name);storage="c2p1"
        assert R.sha(rest/f.name)==R.sha(f)
        rows.append({"name":f.name,"archive_file":dst.name,"storage":storage,"sha256":R.sha(f),"raw":f.stat().st_size,"encoded":dst.stat().st_size})
    (arc/"index.json").write_text(json.dumps({"format":"C2P1","files":rows},separators=(",",":")))
    # Native audit runs on restored packed integers, never dense FP32 weights.
    nat,k,info=R.load(rest,rest/"n1_kernel.so",True)
    nf=Q.evaluate(nat,tok,eos,fresh);na=Q.evaluate(nat,tok,eos,audit);nl=Q.legacy(a,nat,tok,eos)
    def exact(x,y):
        assert [r["id"] for r in x]==[r["id"] for r in y]
        return sum(r["tokens"]==s["tokens"] for r,s in zip(x,y))
    def speed(x):return sum(len(r["tokens"]) for r in x)/sum(r["seconds"] for r in x)
    active=sum(x["active_seconds"] for x in p["stages"])
    raw_size=sum(r["raw"] for r in rows);arc_size=sum(f.stat().st_size for f in arc.iterdir())
    idx=(arc/"index.json").stat().st_size;weights={l["file"] for l in m["layers"]}|{"side_bf16.npz"}
    wb=sum(r["encoded"] for r in rows if r["name"] in weights)
    gates={"active_8h":active>=28800,"known_no_regression":not G.protected(parent["rows"],na),"legacy_no_new_regression":not G.legacy_bad(parent["legacy"],nl),"fresh_no_regression":not G.protected(bf,nf),"native_exact_audit":exact(p["current_audit"],na)==1000,"native_exact_legacy":exact(p["current_legacy"],nl)==67,"native_exact_fresh":exact(fr,nf)==240,"no_dense_fp32":info["fp32_2d_parameters"]==0 and info["packed_matrices"]==210,"smaller_storage":arc_size<raw_size}
    result={"gates":gates,"candidate_pass":all(gates.values()),"promoted":False,"reason":"Q1 baseline still has eight historical N1 regressions; no human free-text audit","active_seconds":active,"stages":p["stages"],"trials":p["trials"],"accepted":p["accepted"],"effective_weight_bytes":m["source_effective_bytes"],"compute_bpp":8*m["source_effective_bytes"]/m["parameters_unique"],"packed_bundle_bytes":raw_size,"compressed_bundle_bytes":arc_size,"archive_weight_bpp_including_index":8*(wb+idx)/m["parameters_unique"],"full_bundle_bpp":8*arc_size/m["parameters_unique"],"all_files_byte_exact":True,"audit":Q.summary(na),"fresh_baseline":Q.summary(bf),"fresh_candidate":Q.summary(nf),"fresh_lost_ids":G.protected(bf,nf),"native_modes":k.calls,"native_fp32_2d_parameters":info["fp32_2d_parameters"],"speed_same_fresh_suite":{"q1":speed(bf),"c3":speed(nf)},"native_exact":{"audit":exact(p["current_audit"],na),"legacy":exact(p["current_legacy"],nl),"fresh":exact(fr,nf)},"limitations":"fresh synthetic prompts use same task families; entropy archive decodes packed codes before native generation; no runtime entropy-RAM reduction claimed"}
    C.write(a.out/"C3_FINAL.json",result);C.write(a.out/"native_audit.json",na);C.write(a.out/"native_legacy.json",nl);C.write(a.out/"native_fresh.json",nf);C.write(a.out/"fresh_q1.json",bf)
    C.log("C3_FINAL",result)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("bundle","parent-report","source-report","corpus","out"):p.add_argument("--"+x,type=Path,required=True)
    main(p.parse_args())
