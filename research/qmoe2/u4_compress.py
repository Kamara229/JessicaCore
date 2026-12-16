"""U4 group-sensitive body compression. No audit data used for search.
Preserve existing unselected groups bit-exact and gate cumulative development
and historical correctness before accepting physical size reductions."""
import argparse,gc,json,random,shutil,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer
import u4_native_runtime as R
import q1_scale_training as Q
import c2_layerwise as C
import u4_train as T
torch.set_num_threads(2)
def read(p):return json.loads(p.read_text())
def write(p,x):C.write(p,x)
def log(tag,x):Q.log(tag,x)
def groups(h):
    if h.mode in (4,6,8):
        q=R.unpack4(h.lo) if h.mode==4 else R.unpack6(h.lo) if h.mode==6 else h.lo.view(np.int8)
        return q.reshape(h.n,h.g).copy(),np.full(h.n,h.mode,np.int8),h.sc.view(np.float16).copy()
    if h.mode in (46,68):
        lo,hi=(4,6) if h.mode==46 else (6,8)
        mask=h.mp>=0;q=np.empty((h.n,h.g),np.int8)
        q[mask]=(R.unpack4(h.lo) if lo==4 else R.unpack6(h.lo)).reshape(-1,h.g)
        q[~mask]=(R.unpack6(h.hi) if hi==6 else h.hi.view(np.int8)).reshape(-1,h.g)
        return q,np.where(mask,lo,hi).astype(np.int8),h.sc.view(np.float16).copy()
    return None
def encode(name,h,q,bits,sc):
    kinds=sorted(set(bits.tolist()));assert len(kinds)<=2
    low=kinds[0];meta={"shape":[h.rows,h.cols],"group":h.g,"scale_dtype":"float16"}
    if len(kinds)==1:
        meta.update(format=f"int{low}_fp16",native_bits=low)
        return {name+".scale":sc,name+(".q" if low==8 else ".packed"):q.reshape(-1) if low==8 else C.pack(q,low)},meta
    high=kinds[1];assert (low,high) in ((4,6),(6,8))
    mask=bits==high;meta.update(format=f"int{low}_int{high}_fp16",native_bits=10*low+high,group_index="bitmap")
    return {name+".scale":sc,name+".packed":C.pack(q[~mask],low),name+".high_mask":np.packbits(mask,bitorder="little"),name+(".high_q" if high==8 else ".high_packed"):q[mask].reshape(-1) if high==8 else C.pack(q[mask],high)},meta
@torch.inference_mode()
def inputs(model,tok,rows,mod):
    xs=[]
    def hook(m,args):
        x=args[0].detach().reshape(-1,mod.in_features);xs.append(x[::max(1,len(x)//12)].clone())
    hh=mod.register_forward_pre_hook(hook)
    try:
        for x in rows:model.model(input_ids=R.encode(tok,x["prompt"]),use_cache=False)
    finally:hh.remove()
    return torch.cat(xs)[:192].contiguous()
def candidate(name,h,old,x,fraction):
    data=groups(h)
    if data is None or h.mode==4:return None
    q,bits,sc=data;hi=int(bits.max());lo=6 if hi==8 else 4
    if len(set(bits.tolist())|{lo})>2:return None
    eligible=np.flatnonzero(bits==hi)
    if not len(eligible):return None
    w=old.reshape(-1,h.g).float();imp=x.square().mean(0).reshape(-1,h.g).repeat(h.rows,1).clamp_min(1e-8)
    a=w[eligible];v=imp[eligible];lim=2**(lo-1)-1
    base=(a.abs().amax(1)/lim).clamp_min(2**-24)
    err=torch.full_like(base,float("inf"));bestsc=torch.ones_like(base);bestq=torch.zeros_like(a,dtype=torch.int8)
    for k in (.78,.86,.92,.97,1.,1.04,1.10):
        scale=(base*k).half().float().clamp_min(2**-24)
        qq=(a/scale[:,None]).round().clamp(-lim,lim)
        for _ in range(2):
            scale=((a*qq*v).sum(1)/(qq.square()*v).sum(1).clamp_min(1e-20)).clamp_min(2**-24).half().float()
            qq=(a/scale[:,None]).round().clamp(-lim,lim)
        e=((a-qq*scale[:,None]).square()*v).sum(1);m=e<err
        err[m]=e[m];bestsc[m]=scale[m];bestq[m]=qq[m].to(torch.int8)
    sel=torch.argsort(err,stable=True)[:max(1,int(len(eligible)*fraction))].numpy();changed=eligible[sel]
    q[changed]=bestq[sel].numpy();sc[changed]=bestsc[sel].half().numpy();bits[changed]=lo
    base_sc=torch.from_numpy(sc.copy()).float();codes=torch.from_numpy(q.copy()).float()
    theta=torch.zeros(len(changed),requires_grad=True);idx=torch.from_numpy(changed)
    opt=torch.optim.Adam([theta],lr=.015);target=F.linear(x,old).detach();anchor=base_sc[idx].clone();best=anchor.clone()
    def weight(s):return (codes*s[:,None]).reshape_as(old)
    with torch.no_grad():besterr=float((F.linear(x,weight(base_sc))-target).square().mean())
    for _ in range(8):
        opt.zero_grad(set_to_none=True);s=anchor*(1.+.10*theta.tanh());s=s+(s.half().float()-s).detach()
        loss=(F.linear(x,weight(base_sc.index_copy(0,idx,s)))-target).square().mean()/target.square().mean().clamp_min(1e-10)
        assert torch.isfinite(loss);loss.backward();opt.step()
        with torch.no_grad():
            s=(anchor*(1.+.10*theta.tanh())).half().float()
            e=float((F.linear(x,weight(base_sc.index_copy(0,idx,s)))-target).square().mean())
            if e<besterr:besterr=e;best=s.clone()
    sc[changed]=best.half().numpy();z,t=encode(name,h,q,bits,sc)
    decoded=R.dense_reference(R.Handle(z,name,t,t["native_bits"]))
    untouched=np.ones(h.n,bool);untouched[changed]=False
    assert torch.equal(decoded.reshape(-1,h.g)[untouched],w[untouched])
    return z,t,decoded,{"converted_groups":len(changed),"from_bits":hi,"to_bits":lo,"local_mse":besterr}
def smoke(lib):
    rng=np.random.default_rng(42);x=rng.normal(size=(2,64)).astype(np.float32)
    k=R.Kernel(lib)
    for lo,hi in ((4,4),(4,6),(6,8),(6,6),(8,8)):
        g=32;n=8;q=rng.integers(-7,8,size=(n,g),dtype=np.int8);bits=np.full(n,lo,np.int8)
        if hi!=lo:bits[::2]=hi
        h=type("H",(),{"rows":4,"cols":64,"g":32})();sc=np.full(n,.013,np.float16)
        z,t=encode("w",h,q,bits,sc);hh=R.Handle(z,"w",t,t["native_bits"])
        dense=R.dense_reference(hh).numpy();np.testing.assert_allclose(dense,q.reshape(4,64).astype(np.float32)*np.float32(sc[0]),rtol=0,atol=0)
        y=R.PackedLinear(hh,k)(torch.from_numpy(x)).numpy()
        np.testing.assert_allclose(y,x@dense.T,rtol=1e-5,atol=1e-5)
    log("U4_CODEC_SMOKE",{"modes":[4,46,6,68,8],"pass":True})
def run(a):
    a.out.mkdir(parents=True,exist_ok=True);dest=a.out/"bundle";shutil.copytree(a.previous/"bundle",dest)
    m=read(dest/"manifest.json");basebytes=m["source_effective_bytes"]
    for l in m["layers"]:
        for t in l["tensors"].values():
            if isinstance(l["bits"],int):t["native_bits"]=l["bits"]
    for src,dst in [("u4_native_runtime.py","n1_native_runtime.py"),("u4_packed_kernel.c","n1_packed_kernel.c")]:
        shutil.copyfile(Path(__file__).parent/src,dest/dst);m["files"][dst]=R.sha(dest/dst)
    lib=dest/"n1_kernel.so";T.compile_lib(dest,lib);m["files"][lib.name]=R.sha(lib);write(dest/"manifest.json",m);smoke(lib)
    tok=AutoTokenizer.from_pretrained(dest,local_files_only=True);eos=Q.eos_list(dest)
    dev=Q.subset(read(a.corpus/"dev.json"),192);small=Q.subset(read(a.corpus/"dev.json"),48);mathrows=Q.subset(read(a.corpus/"dev.json"),24)
    trainrows=read(a.corpus/"train.json");model=T.load(dest)
    parent=T.load(a.parent);parentdev=Q.evaluate(parent,tok,eos,dev);parentleg=Q.legacy(a,parent,tok,eos);del parent;gc.collect()
    before=Q.evaluate(model,tok,eos,dev);current=before;smallcur=Q.evaluate(model,tok,eos,small);leg=Q.legacy(a,model,tok,eos)
    startlogits=C.logits(model,tok,mathrows);cur_logits=startlogits
    stages=read(a.previous/"stages.json");history=read(a.previous/"compression.json") if (a.previous/"compression.json").exists() else {"cursor":0,"accepted":[],"trials":[]}
    names=[(i,n) for i in [3,5,7,9,11,13,14,15,16,17,18,19,20,21,22,23,24,25,26,28,30,4,6,1,8,10,27,29,2,12] for n in sorted(next(l for l in m["layers"] if l["layer"]==i)["tensors"])]
    fractions=(.15,.30,.55,.80,1.,.10)
    active=0.;ntry=0;naccept=0
    while active<a.seconds:
        t0=time.monotonic();cursor=history["cursor"];history["cursor"]+=1
        i,n=names[cursor%len(names)];variant=cursor//len(names)
        desc=next(l for l in m["layers"] if l["layer"]==i);path=dest/desc["file"]
        with np.load(path,allow_pickle=False) as z:orig={k:z[k] for k in z.files}
        meta=desc["tensors"][n];h=R.Handle(orig,n,meta,desc["bits"])
        rec={"layer":i,"matrix":n,"mode":h.mode,"fraction":fractions[variant%len(fractions)],"accepted":False}
        if h.mode in (6,8,46,68):
            layer=model.model.layers[i-1];mod=layer.get_submodule(n.rsplit(".",1)[0]);old=mod.weight.detach().clone()
            sample=Q.subset(random.Random(4400+cursor).sample(trainrows,1200),24)
            x=inputs(model,tok,sample,mod);v=candidate(n,h,old,x,rec["fraction"])
            if v is not None:
                z,meta,decoded,details=v;rec.update(details)
                archive={k:v for k,v in orig.items() if not k.startswith(n+".")};archive.update(z)
                size=C.bytes_npz(archive);saved=desc["bytes"]-size;rec["candidate_saved_bytes"]=saved
                if saved>0:
                    with torch.no_grad():mod.weight.copy_(decoded)
                    zz=C.logits(model,tok,mathrows);p=C.compare(startlogits,zz);c=C.compare(cur_logits,zz);rec["math"]={"start":p,"current":c}
                    if C.math_pass(p) and C.math_pass(c):
                        smallnew=Q.evaluate(model,tok,eos,small)
                        if not C.protected(smallcur,smallnew):
                            full=Q.evaluate(model,tok,eos,dev);lost=sorted(set(C.protected(before,full)+C.protected(current,full)+C.protected(parentdev,full)));rec["lost_dev"]=lost
                            if not lost:
                                ll=Q.legacy(a,model,tok,eos)
                                lostleg=[r["id"] for b in (parentleg,leg) for r,s in zip(b,ll) if (r["correct"] is True and s["correct"] is not True) or (r["correct"] is None and r["tokens"]!=s["tokens"])]
                                rec["lost_legacy"]=sorted(set(lostleg))
                                if not lostleg:
                                    tmp=path.with_suffix(".tmp.npz");np.savez(tmp,**archive);assert tmp.stat().st_size==size
                                    tmp.replace(path);desc["tensors"][n]=meta;desc["bits"]="mixed";desc["bytes"]=size;desc["sha256"]=R.sha(path)
                                    m["files"][path.name]=desc["sha256"];m["source_effective_bytes"]-=saved;m["source_layer_sha256"]=C.hashes(model);write(dest/"manifest.json",m)
                                    current=full;smallcur=smallnew;leg=ll;cur_logits=zz;rec["accepted"]=True;rec["saved_bytes"]=saved;history["accepted"].append(rec.copy());naccept+=1
                    if not rec["accepted"]:
                        with torch.no_grad():mod.weight.copy_(old)
        active+=time.monotonic()-t0;ntry+=1;rec["active_seconds"]=active;rec["effective_bytes"]=m["source_effective_bytes"]
        history["trials"].append(rec);write(a.out/"compression.json",history);log("U4_COMPRESS_TRIAL",rec)
    assert m["source_effective_bytes"]<=basebytes
    rec={"stage":"compress"+str(a.part),"active_seconds":active,"trials":ntry,"accepted":naccept,"saved_bytes":basebytes-m["source_effective_bytes"],"effective_bytes":m["source_effective_bytes"],"dev":Q.summary(current)}
    stages.append(rec);write(a.out/"stages.json",stages);log("U4_COMPRESS_FINAL",rec)
    del model;gc.collect();R.load(dest,lib,False)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("parent","previous","source-report","corpus","out"):p.add_argument("--"+x,type=Path,required=True)
    p.add_argument("--part",type=int,required=True);p.add_argument("--seconds",type=float,required=True);run(p.parse_args())
