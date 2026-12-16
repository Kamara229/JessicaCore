"""U4 native benchmark, exact-order head variants, and lossless transport archive."""
import argparse,gc,json,random,shutil,time,subprocess
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
import u4_native_runtime as R
import u4_train as T
import u4_compress as P
import q1_scale_training as Q
import k2_plane_lossless as K
def read(p):return json.loads(p.read_text())
def write(p,x):T.write(p,x)
def log(tag,x):T.log(tag,x)
def benchmark(a):
    a.out.mkdir(parents=True,exist_ok=True);dest=a.out/"bundle";shutil.copytree(a.previous/"bundle",dest)
    m=read(dest/"manifest.json");tok=AutoTokenizer.from_pretrained(dest,local_files_only=True);eos=Q.eos_list(dest)
    libs={}
    for name in ("base","fast","unroll"):
        lib=a.out/(name+".so")
        flags=["-DU4_FAST_HEAD"] if name!="base" else []
        if name=="unroll":flags+=["-funroll-loops"]
        subprocess.run(["gcc","-O3","-march=native","-ffp-contract=off","-fopenmp","-shared","-fPIC"]+flags+[str(dest/"n1_packed_kernel.c"),"-o",str(lib)],check=True)
        P.smoke(lib);libs[name]=lib
    dev=Q.subset(read(a.corpus/"dev.json"),24)
    active=0.;rounds=[];n=0
    while active<a.seconds:
        t=time.monotonic();n+=1
        order=list(libs);random.Random(440+n).shuffle(order)
        rows={};rates={}
        for name in order:
            model,k,info=R.load(dest,libs[name],True)
            rr=Q.evaluate(model,tok,eos,dev);rows[name]=rr
            rates[name]=sum(len(x["tokens"]) for x in rr)/sum(x["seconds"] for x in rr)
            del model,k;gc.collect()
        exact={name:all(x["tokens"]==y["tokens"] for x,y in zip(rows["base"],rr)) for name,rr in rows.items()}
        active+=time.monotonic()-t
        rec={"round":n,"active_seconds":active,"rates":rates,"exact":exact};rounds.append(rec);write(a.out/"benchmark.json",rounds);log("U4_CPU_ROUND",rec)
    med={name:float(np.median([r["rates"][name] for r in rounds])) for name in libs if all(r["exact"][name] for r in rounds)}
    chosen=max(med,key=med.get)
    # Require >=2% median improvement to use the alternative.
    if med[chosen]<1.02*med["base"]:chosen="base"
    shutil.copyfile(libs[chosen],dest/"n1_kernel.so");m["files"]["n1_kernel.so"]=R.sha(dest/"n1_kernel.so")
    m["u4_kernel"]={"variant":chosen,"compile_flags":["-DU4_FAST_HEAD"]+ (["-funroll-loops"] if chosen=="unroll" else []) if chosen!="base" else [],"same_cpu_median_tok_s":med}
    write(dest/"manifest.json",m)
    stages=read(a.previous/"stages.json");rec={"stage":"cpu","active_seconds":active,"rounds":n,"variant":chosen,"median_tok_s":med,"speedup":med[chosen]/med["base"]}
    stages.append(rec);write(a.out/"stages.json",stages);log("U4_CPU_FINAL",rec)
def archive(bundle,out):
    pack=out/"archive";pack.mkdir();restore=out/"restored";restore.mkdir()
    m=read(bundle/"manifest.json");rows=[]
    for p in sorted(bundle.iterdir()):
        if not p.is_file():continue
        dst=pack/(p.name+".c2p");r=K.encode_file(p,dst)
        if dst.stat().st_size>=p.stat().st_size:
            dst.unlink();dst=pack/p.name;shutil.copyfile(p,dst);shutil.copyfile(dst,restore/p.name);storage="raw"
        else:K.restore_file(dst,restore/p.name);storage="c2p1"
        assert R.sha(restore/p.name)==R.sha(p)
        rows.append({"name":p.name,"archive_file":dst.name,"storage":storage,"sha256":R.sha(p),"raw_bytes":p.stat().st_size,"encoded_bytes":dst.stat().st_size})
    index=pack/"index.json";index.write_text(json.dumps({"format":"C2P1","files":rows},separators=(",",":")))
    weight_names={x["file"] for x in m["layers"]}|{"side_bf16.npz","packed_vocab.npz"}
    raw=sum(x["raw_bytes"] for x in rows if x["name"] in weight_names);compressed=sum(x["encoded_bytes"] for x in rows if x["name"] in weight_names)+index.stat().st_size
    rec={"all_files_byte_exact":True,"raw_weight_archive_bytes":raw,"compressed_weight_archive_bytes_with_index":compressed,"archive_bpp":8*compressed/m["parameters_unique"],"complete_bundle_bytes":sum(x["raw_bytes"] for x in rows),"complete_archive_bytes":sum(p.stat().st_size for p in pack.iterdir()),"runtime_bpp":8*m["source_effective_bytes"]/m["parameters_unique"]}
    write(out/"U4_ARCHIVE.json",rec);log("U4_ARCHIVE",rec);shutil.rmtree(restore)
    return rec
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("previous","corpus","out"):p.add_argument("--"+x,type=Path,required=True)
    p.add_argument("--seconds",type=float,required=True);benchmark(p.parse_args())
