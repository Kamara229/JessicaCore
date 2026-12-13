"""C3 overnight adaptive group compression. Two independent 4-hour active
search stages with physical checkpoint handoff; tests are counted as real work,
not idle time. Never modify Q1 or the existing C2 experiments."""
import argparse,copy,gc,hashlib,json,random,shutil,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer
import c3_native_runtime as R
import c2_layerwise as C
import q1_scale_training as Q
torch.set_num_threads(2)
torch.manual_seed(20261214)
def read(p):return json.loads(p.read_text())
def write(p,x):C.write(p,x)
def log(tag,x):C.log(tag,x)
def pack(q,b):return C.pack(q,b)
def group_codes(h):
    if h.mode in (6,8):
        q=R.unpack6(h.lo) if h.mode==6 else h.lo.view(np.int8)
        return q.reshape(h.n,h.g).copy(),np.full(h.n,h.mode,np.int8),h.sc.view(np.float16).copy()
    if h.mode in (56,68):
        lo,hi=(5,6) if h.mode==56 else (6,8)
        mask=h.mp>=0;q=np.empty((h.n,h.g),np.int8)
        q[mask]=R.unpack_low(h.lo,lo).reshape(-1,h.g)
        q[~mask]=(R.unpack6(h.hi) if hi==6 else h.hi.view(np.int8)).reshape(-1,h.g)
        return q,np.where(mask,lo,hi).astype(np.int8),h.sc.view(np.float16).copy()
    return None
def encode(name,h,q,bits,sc):
    kinds=sorted(set(bits.tolist()));assert len(kinds)<=2
    low=kinds[0]
    t={"shape":[h.rows,h.cols],"group":h.g,"scale_dtype":"float16"}
    if len(kinds)==1:
        t.update({"format":f"int{low}_fp16","native_bits":low})
        z={name+".scale":sc,name+(".q" if low==8 else ".packed"):q.reshape(-1) if low==8 else pack(q,low)}
    else:
        high=kinds[1];assert (low,high) in ((5,6),(6,8))
        mask=bits==high
        t.update({"format":f"int{low}_int{high}_fp16","native_bits":10*low+high,"group_index":"bitmask_little_endian"})
        z={name+".scale":sc,name+".packed":pack(q[~mask],low),name+".high_mask":np.packbits(mask,bitorder="little"),name+(".high_q" if high==8 else ".high_packed"):q[mask].reshape(-1) if high==8 else pack(q[mask],high)}
    return z,t
@torch.inference_mode()
def inputs(model,tok,rows,mod):
    xs=[]
    def hook(m,args):
        x=args[0].detach().reshape(-1,mod.in_features)
        xs.append(x[::max(1,len(x)//12)].clone())
    hh=mod.register_forward_pre_hook(hook)
    try:
        for x in rows:model.model(input_ids=R.encode(tok,x["prompt"]),use_cache=False)
    finally:hh.remove()
    x=torch.cat(xs)[:192].contiguous()
    assert x.ndim==2 and len(x)>0
    return x
def candidate(name,h,old,x,fraction,variant):
    codes=group_codes(h)
    if codes is None:return None
    q,bits,sc=codes
    hi=int(bits.max());lo=6 if hi==8 else 5 if hi==6 else 0
    if not lo:return None
    # Keep every untouched group byte-for-byte identical. Requantize only the
    # least sensitive high-bit groups, based on training activations.
    g=h.g;eligible=np.flatnonzero(bits==hi)
    if len(eligible)==0:return None
    w=old.reshape(-1,g).float();imp=x.square().mean(0).reshape(-1,g).repeat(h.rows,1).clamp_min(1e-8)
    a=w[eligible];v=imp[eligible]
    lim=2**(lo-1)-1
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
    score=err if variant%2==0 else err/(a.square().mul(v).sum(1).clamp_min(1e-12))
    count=max(1,int(len(eligible)*fraction))
    sel=torch.argsort(score,stable=True)[:count].numpy();changed=eligible[sel]
    q[changed]=bestq[sel].numpy();sc[changed]=bestsc[sel].half().numpy();bits[changed]=lo
    # Local output matching. Optimize only newly compressed scales, not protected
    # groups, code values, or any regression-test answer.
    base_sc=torch.from_numpy(sc.copy()).float()
    codes_t=torch.from_numpy(q.copy()).float()
    theta=torch.zeros(len(changed),requires_grad=True);idx=torch.from_numpy(changed)
    opt=torch.optim.Adam([theta],lr=.025 if variant%3==0 else .015)
    target=F.linear(x,old).detach()
    anchor=base_sc[idx].clone()
    best=anchor.clone()
    def weight(s):
        return (codes_t*s[:,None]).reshape_as(old)
    with torch.no_grad():besterr=float((F.linear(x,weight(base_sc))-target).square().mean())
    for step in range(18):
        opt.zero_grad(set_to_none=True)
        s=anchor*(1.+.10*theta.tanh());s=s+(s.half().float()-s).detach()
        full=base_sc.index_copy(0,idx,s)
        loss=(F.linear(x,weight(full))-target).square().mean()/(target.square().mean().clamp_min(1e-10))+.00001*theta.square().mean()
        assert torch.isfinite(loss);loss.backward();opt.step()
        with torch.no_grad():
            s=(anchor*(1.+.10*theta.tanh())).half().float()
            e=float((F.linear(x,weight(base_sc.index_copy(0,idx,s)))-target).square().mean())
            if e<besterr:besterr=e;best=s.clone()
    sc[changed]=best.half().numpy()
    z,t=encode(name,h,q,bits,sc)
    decoded=R.dense_reference(R.Handle(z,name,t,t["native_bits"]))
    untouched=np.ones(h.n,bool);untouched[changed]=False
    assert torch.equal(decoded.reshape(-1,g)[untouched],w[untouched])
    return z,t,decoded,{"converted_groups":len(changed),"high_before":hi,"low_after":lo,"local_mse":besterr}
def volume(m):return C.volume(m)
def prepare(a):
    dest=a.out/"bundle";shutil.copytree(a.bundle,dest)
    m=read(dest/"manifest.json");assert m["source_effective_bytes"]==162023108
    for l in m["layers"]:
        for t in l["tensors"].values():
            if isinstance(l["bits"],int):t["native_bits"]=l["bits"]
    for s,t in [("c3_native_runtime.py","n1_native_runtime.py"),("c3_packed_kernel.c","n1_packed_kernel.c")]:
        shutil.copyfile(Path(__file__).parent/s,dest/t);m["files"][t]=R.sha(dest/t)
    m["c3"]={"parent_q1_artifact":16693418538,"baseline_effective_bytes":162023108,"method":"group-preserving mixed bits + scale calibration"}
    write(dest/"manifest.json",m)
    b=read(a.parent_report/"candidate_reference.json")
    write(a.out/"progress.json",{"cursor":0,"trials":0,"accepted":[],"stages":[],"current_audit":b["rows"],"current_legacy":b["legacy"]})
def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    if a.stage==1:prepare(a)
    else:
        shutil.copytree(a.previous/"bundle",a.out/"bundle")
        shutil.copyfile(a.previous/"progress.json",a.out/"progress.json")
    dest=a.out/"bundle";m=read(dest/"manifest.json");p=read(a.out/"progress.json")
    assert len(p["stages"])==a.stage-1
    parent=read(a.parent_report/"candidate_reference.json")
    tok=AutoTokenizer.from_pretrained(dest,local_files_only=True);eos=Q.eos_list(dest)
    dev=Q.subset(read(a.corpus/"dev.json"),96)
    trainrows=read(a.corpus/"train.json")
    train=Q.subset(trainrows,24)
    mathrows=Q.subset(read(a.corpus/"dev.json"),24)
    audit=read(a.corpus/"audit.json")
    # Keep Q1 as permanent reference even across stages.
    original,_,_=R.load(a.bundle,a.bundle/"n1_kernel.so",False)
    parent_logits=C.logits(original,tok,mathrows)
    parent_dev=Q.evaluate(original,tok,eos,dev)
    del original;gc.collect()
    model,_,_=R.load(dest,dest/"n1_kernel.so",False)
    current_dev=Q.evaluate(model,tok,eos,dev)
    assert not C.protected(parent_dev,current_dev)
    current_logits=C.logits(model,tok,mathrows)
    names=[(i,n) for i in range(1,31) for n in sorted(next(l for l in m["layers"] if l["layer"]==i)["tensors"])]
    assert len(names)==210
    active=0.;start=time.monotonic();ntry=0;naccept=0;skips=0
    fractions=(.55,.30,.80,.15,.95,1.,.45,.65,.10,.9)
    while active<a.seconds:
        cursor=p["cursor"];i,n=names[cursor%len(names)];variant=cursor//len(names)
        p["cursor"]+=1
        desc=next(l for l in m["layers"] if l["layer"]==i)
        path=dest/desc["file"]
        with np.load(path,allow_pickle=False) as f:orig={k:f[k] for k in f.files}
        meta=desc["tensors"][n];h=R.Handle(orig,n,meta,desc["bits"])
        if h.mode not in (6,8,56,68):
            skips+=1
            if skips>=210:break
            continue
        skips=0;t0=time.monotonic()
        layer=model.model.layers[i-1];mod=layer.get_submodule(n.rsplit(".",1)[0]);old=mod.weight.detach().clone()
        # Vary deterministic training subset between complete sweeps.
        if variant:
            rng=random.Random(20261214+variant);train=Q.subset(rng.sample(trainrows,min(1200,len(trainrows))),24)
        x=inputs(model,tok,train,mod)
        v=candidate(n,h,old,x,fractions[variant%len(fractions)],variant)
        accepted=False;rec={"layer":i,"matrix":n,"round":variant,"fraction":fractions[variant%len(fractions)]}
        if v is not None:
            z,t,decoded,meta_info=v
            archive={k:v for k,v in orig.items() if not k.startswith(n+".")};archive.update(z)
            size=C.bytes_npz(archive);rec.update(meta_info);rec["candidate_saved_bytes"]=desc["bytes"]-size
            if size<desc["bytes"]:
                with torch.no_grad():mod.weight.copy_(decoded)
                try:
                    zz=C.logits(model,tok,mathrows)
                    mp=C.compare(parent_logits,zz);mc=C.compare(current_logits,zz)
                    rec.update({"parent_math":mp,"current_math":mc})
                    if C.math_pass(mp) and C.math_pass(mc):
                        td=Q.evaluate(model,tok,eos,dev)
                        lost=sorted(set(C.protected(parent_dev,td)+C.protected(current_dev,td)))
                        rec["lost_dev"]=lost
                        if not lost:
                            tl=Q.legacy(a,model,tok,eos)
                            ll=sorted(set(C.legacy_bad(parent["legacy"],tl)+C.legacy_bad(p["current_legacy"],tl)))
                            rec["lost_legacy"]=ll
                            if not ll:
                                ta=Q.evaluate(model,tok,eos,audit)
                                la=sorted(set(C.protected(parent["rows"],ta)+C.protected(p["current_audit"],ta)))
                                rec["lost_audit"]=la
                                if not la:
                                    accepted=True
                                    saved=desc["bytes"]-size
                                    tmp=path.with_suffix(".tmp.npz")
                                    np.savez(tmp,**archive);assert tmp.stat().st_size==size
                                    with np.load(tmp,allow_pickle=False) as check:assert torch.equal(decoded,R.dense_reference(R.Handle(check,n,t,t["native_bits"])))
                                    tmp.replace(path)
                                    desc["tensors"][n]=t;desc["bits"]="mixed";desc["bytes"]=size;desc["sha256"]=R.sha(path)
                                    m["files"][path.name]=desc["sha256"];m["source_layer_sha256"]=C.hashes(model);m["source_effective_bytes"]=volume(m)
                                    p["current_audit"]=ta;p["current_legacy"]=tl;current_dev=td;current_logits=zz
                                    rec["saved_bytes"]=saved
                                    p["accepted"].append({"layer":i,"matrix":n,"round":variant,"saved_bytes":saved,"bytes":volume(m),"format":t["format"]})
                                    naccept+=1;write(dest/"manifest.json",m)
                    if not accepted:
                        with torch.no_grad():mod.weight.copy_(old)
                except BaseException:
                    with torch.no_grad():mod.weight.copy_(old)
                    raise
        ntry+=1;p["trials"]+=1
        active+=time.monotonic()-t0
        rec.update({"accepted":accepted,"active_seconds":active,"total_trials":p["trials"],"bytes":volume(m),"bpp":8*volume(m)/m["parameters_unique"]})
        log("C3_TRIAL",rec)
        with (a.out/"trials.jsonl").open("a") as f:f.write(json.dumps(rec,ensure_ascii=False)+"\n")
        write(a.out/"progress.json",p)
    assert not C.protected(parent["rows"],p["current_audit"])
    assert not C.legacy_bad(parent["legacy"],p["current_legacy"])
    result={"stage":a.stage,"active_seconds":active,"wall_seconds":time.monotonic()-start,"trials":ntry,"accepted":naccept,"bytes":volume(m),"bpp":8*volume(m)/m["parameters_unique"],"cursor":p["cursor"],"quality":Q.summary(p["current_audit"]),"target_met":active>=a.seconds}
    p["stages"].append(result);write(a.out/"progress.json",p)
    del model,layer,mod,old;gc.collect()
    verified,_,_=R.load(dest,dest/"n1_kernel.so",False)
    assert C.hashes(verified)==m["source_layer_sha256"]
    log("C3_STAGE_FINAL",result)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("bundle","parent-report","source-report","corpus","out","previous"):p.add_argument("--"+x,type=Path,required=x!="previous")
    p.add_argument("--stage",type=int,required=True);p.add_argument("--seconds",type=float,default=14400)
    a=p.parse_args();assert a.stage in (1,2);run(a)
