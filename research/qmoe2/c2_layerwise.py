"""C2 layerwise compression of Q1: sequential L1..L30, fixed parent and
cumulative per-example retention, physical packing, scale-only calibration.
No training on regression prompts. Candidate can be rejected without changing layer.
"""
import argparse,copy,gc,hashlib,io,json,random,shutil,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer
import c2_native_runtime as R
import q1_scale_training as Q
import q1_corpus as D
torch.set_num_threads(2)
torch.manual_seed(20261213)

def read(p):return json.loads(p.read_text())
def write(p,x):
    tmp=p.with_suffix(".tmp");R.dump(tmp,x);tmp.replace(p)
def log(tag,x):print(tag,json.dumps(x,ensure_ascii=False),flush=True)
def hashes(model):
    return [hashlib.sha256("".join(Q.digest(p) for p in l.parameters()).encode()).hexdigest() for l in model.model.layers]
def bytes_npz(a):
    f=io.BytesIO();np.savez(f,**a);return len(f.getvalue())
def pack(q,bits):
    q=q.reshape(-1).astype(np.int16)+(2**(bits-1)-1)
    if bits==4:
        a=q.reshape(-1,2).astype(np.uint8)
        return a[:,0]|(a[:,1]<<4)
    if bits==5:
        a=q.reshape(-1,8).astype(np.uint64)
        u=np.zeros(len(a),np.uint64)
        for k in range(8):u|=a[:,k]<<(5*k)
        return np.stack([(u>>(8*k))&255 for k in range(5)],1).astype(np.uint8).reshape(-1)
    if bits==6:
        a=q.reshape(-1,4).astype(np.uint32)
        u=a[:,0]|(a[:,1]<<6)|(a[:,2]<<12)|(a[:,3]<<18)
        return np.stack([u&255,(u>>8)&255,(u>>16)&255],1).astype(np.uint8).reshape(-1)
    raise ValueError(bits)
def quantize(name,w,bits,g,act):
    limit=2**(bits-1)-1
    a=w.detach().reshape(-1,g).float()
    # Activation-weighted least-squares group scale, rounded exactly to stored FP16.
    importance=act.reshape(-1,g).repeat(w.shape[0],1).clamp_min(1e-8)
    importance/=importance.mean().clamp_min(1e-8)
    start=(a.abs().amax(1)/limit).clamp_min(2**-24)
    besterr=torch.full_like(start,float("inf"));bestsc=torch.empty_like(start);bestq=torch.empty_like(a,dtype=torch.int8)
    for mult in (.80,.90,.96,1.,1.04,1.10):
        sc=(start*mult).half().float().clamp_min(2**-24)
        q=(a/sc[:,None]).round().clamp(-limit,limit)
        for _ in range(2):
            sc=((a*q*importance).sum(1)/(q.square()*importance).sum(1).clamp_min(1e-20)).clamp_min(2**-24).half().float()
            q=(a/sc[:,None]).round().clamp(-limit,limit)
        err=((a-q*sc[:,None]).square()*importance).sum(1)
        use=err<besterr;besterr[use]=err[use];bestsc[use]=sc[use];bestq[use]=q[use].to(torch.int8)
    assert torch.isfinite(bestsc).all() and (bestsc>0).all()
    z={name+".packed":pack(bestq.numpy(),bits),name+".scale":bestsc.half().numpy()}
    t={"shape":list(w.shape),"group":g,"format":f"int{bits}_fp16","native_bits":bits,"packing":f"signed_offset{limit}_little_endian","scale_dtype":"float16"}
    decoded=R.dense_reference(R.Handle(z,name,t,bits))
    assert torch.equal(decoded,(bestq.float()*bestsc[:,None]).reshape(w.shape))
    return z,t,decoded,float(besterr.sum()/((a.square()*importance).sum().clamp_min(1e-20)))

def protected(base,cur):
    assert [x["id"] for x in base]==[x["id"] for x in cur]
    return [a["id"] for a,b in zip(base,cur) if (a["correct"] is True and b["correct"] is not True) or (not a.get("echo",False) and b.get("echo",False)) or (not a.get("truncated",False) and b.get("truncated",False))]
def legacy_bad(base,cur):
    assert [x["id"] for x in base]==[x["id"] for x in cur]
    return [a["id"] for a,b in zip(base,cur) if (a["correct"] is True and b["correct"] is not True) or (a["correct"] is None and a["tokens"]!=b["tokens"])]
@torch.inference_mode()
def logits(model,tok,rows):
    z=[]
    for x in rows:
        p=R.encode(tok,x["prompt"])
        a=tok.encode(x["answer"],add_special_tokens=False)
        ids=torch.tensor([p[0].tolist()+a],dtype=torch.long)
        h=model.model(input_ids=ids,use_cache=False).last_hidden_state
        # Compare the same gold-prefix positions, never use test data for scale fitting.
        v=model.lm_head(h[:,p.shape[1]-1:-1]).float()
        z.append(v[0].clone())
    return z
def compare(base,cur):
    kls=[];match=0;n=0
    for a,b in zip(base,cur):
        la=a.log_softmax(-1);lb=b.log_softmax(-1)
        kls.append(float((la.exp()*(la-lb)).sum(-1).mean()))
        match+=int((a.argmax(-1)==b.argmax(-1)).sum());n+=a.shape[0]
    return {"kl":sum(kls)/len(kls),"max_kl":max(kls),"top1":match/n}
def math_pass(m):return m["kl"]<=.01 and m["max_kl"]<=.08 and m["top1"]>=.97
def changes(z,meta,name,variant):
    a,t,_,_=variant
    for k in list(z):
        if k.startswith(name+"."):del z[k]
    z.update(a);meta[name]=t
def volume(m):return 2*m["parameters_unique"]-sum(x["dense_bytes"]-x["bytes"] for x in m["layers"])
def prepare(a):
    m=read(a.bundle/"manifest.json")
    assert m["q1"]["parent_artifact"]==16678969186
    assert m["source_effective_bytes"]==162023108
    assert read(a.parent_report/"Q1_FINAL.json")["exact_audit"]==1000
    assert read(a.parent_report/"Q1_FINAL.json")["exact_legacy"]==67
    shutil.copytree(a.bundle,a.out/"bundle")
    dest=a.out/"bundle";m=read(dest/"manifest.json")
    for x in m["layers"]:
        for t in x["tensors"].values():
            if isinstance(x["bits"],int):t["native_bits"]=x["bits"]
    for source,target in [("c2_native_runtime.py","n1_native_runtime.py"),("c2_packed_kernel.c","n1_packed_kernel.c")]:
        shutil.copyfile(Path(__file__).parent/source,dest/target)
        m["files"][target]=R.sha(dest/target)
    m["c2"]={"parent_q1_artifact":16693418538,"baseline_effective_bytes":162023108,"processed_layers":[]}
    write(dest/"manifest.json",m)
    write(a.out/"progress.json",{"layers":[],"current_audit":read(a.parent_report/"candidate_reference.json")["rows"],"current_legacy":read(a.parent_report/"candidate_reference.json")["legacy"],"current_dev":None})
def run_stage(a):
    a.out.mkdir(exist_ok=True,parents=True)
    if a.stage==1:prepare(a)
    else:
        shutil.copytree(a.previous/"bundle",a.out/"bundle")
        shutil.copyfile(a.previous/"progress.json",a.out/"progress.json")
    dest=a.out/"bundle";m=read(dest/"manifest.json");p=read(a.out/"progress.json")
    assert m["c2"]["processed_layers"]==list(range(1,1+5*(a.stage-1)))
    model,_,_=R.load(dest,dest/"n1_kernel.so",False)
    tok=AutoTokenizer.from_pretrained(dest,local_files_only=True);eos=Q.eos_list(dest)
    dev=Q.subset(read(a.corpus/"dev.json"),96)
    train=Q.subset(read(a.corpus/"train.json"),48)
    mathrows=Q.subset(read(a.corpus/"dev.json"),24)
    audit=read(a.corpus/"audit.json");assert len(audit)==1000
    q1=read(a.parent_report/"candidate_reference.json")
    # Regression baselines: original Q1 and most recently accepted layer.
    bdev=Q.evaluate(model,tok,eos,dev)
    if p["current_dev"] is not None:assert [x["tokens"] for x in bdev]==[x["tokens"] for x in p["current_dev"]]
    else:p["current_dev"]=bdev
    if "parent_dev" not in p:p["parent_dev"]=bdev
    log("C2_STAGE_BASE",{"stage":a.stage,"processed":m["c2"]["processed_layers"],"bytes":volume(m),"dev":Q.summary(bdev)})
    for i in range(1+5*(a.stage-1),1+5*a.stage):
        desc=next(x for x in m["layers"] if x["layer"]==i)
        path=dest/desc["file"]
        with np.load(path,allow_pickle=False) as f:orig={k:f[k] for k in f.files}
        meta=copy.deepcopy(desc["tensors"])
        layer=model.model.layers[i-1]
        params=dict(layer.named_parameters())
        names=list(meta);assert len(names)==7
        old={n:params[n].detach().clone() for n in names}
        # Only training split activations are used for weighted scale calibration.
        accum={n:torch.zeros(old[n].shape[1]) for n in names};count={n:0 for n in names}
        hooks=[]
        for n in names:
            def hook(mod,args,n=n):
                x=args[0].detach().reshape(-1,old[n].shape[1]).float()
                accum[n]+=x.square().sum(0);count[n]+=len(x)
            hooks.append(layer.get_submodule(n.rsplit(".",1)[0]).register_forward_pre_hook(hook))
        with torch.inference_mode():
            for x in train:model.model(input_ids=R.encode(tok,x["prompt"]),use_cache=False)
        for h in hooks:h.remove()
        accum={n:accum[n]/max(count[n],1) for n in names}
        base_logits=logits(model,tok,mathrows)
        variants={};sens=[]
        for n in names:
            h=R.Handle(orig,n,meta[n],desc["bits"])
            # Existing INT6 -> INT4 or INT5. INT8/mixed -> INT6. Never increase storage.
            choices=[(4,64),(5,64),(5,32)] if h.mode in (4,5,6) else [(6,64),(6,32)]
            if h.mode==4:choices=[]
            old_payload=sum(v.nbytes for k,v in orig.items() if k.startswith(n+"."))
            opts=[]
            for bits,g in choices:
                if old[n].shape[1]%g:continue
                v=quantize(n,old[n],bits,g,accum[n])
                if sum(x.nbytes for x in v[0].values())>=old_payload:continue
                with torch.no_grad():params[n].copy_(v[2])
                metric=compare(base_logits,logits(model,tok,mathrows))
                with torch.no_grad():params[n].copy_(old[n])
                opts.append((v,metric))
            opts.sort(key=lambda t:(sum(x.nbytes for x in t[0][0].values()),t[1]["kl"]))
            variants[n]=[v for v,k in opts if math_pass(k)]
            if variants[n]:
                v=variants[n][0];sens.append((min(k["kl"] for v,k in opts if math_pass(k)),n))
            log("C2_MATRIX_ISOLATED",{"layer":i,"matrix":n,"previous_mode":h.mode,"variants":[{"bits":v[1]["native_bits"],"group":v[1]["group"],"weighted_error":v[3],"math":k,"pass":math_pass(k)} for v,k in opts]})
        selected={};screens=[]
        for _,n in sorted(sens):
            for v in variants[n]:
                with torch.no_grad():params[n].copy_(v[2])
                metric=compare(base_logits,logits(model,tok,mathrows))
                if math_pass(metric):
                    trial=Q.evaluate(model,tok,eos,dev)
                    lost=sorted(set(protected(p["parent_dev"],trial)+protected(p["current_dev"],trial)))
                    if not lost:
                        selected[n]=v;screens.append({"name":n,"bits":v[1]["native_bits"],"group":v[1]["group"],"math":metric})
                        break
                with torch.no_grad():params[n].copy_(old[n])
        # Full regression gate. If any loss, retry a conservative half of matrices.
        accepted=False;attempts=[];final_dev=None;final_audit=None;final_legacy=None
        for attempt in range(2):
            if not selected:break
            metric=compare(base_logits,logits(model,tok,mathrows))
            if math_pass(metric):
                trial_legacy=Q.legacy(a,model,tok,eos)
                lost_leg=sorted(set(legacy_bad(q1["legacy"],trial_legacy)+legacy_bad(p["current_legacy"],trial_legacy)))
                if not lost_leg:
                    trial_audit=Q.evaluate(model,tok,eos,audit)
                    lost=sorted(set(protected(q1["rows"],trial_audit)+protected(p["current_audit"],trial_audit)))
                    trial_dev=Q.evaluate(model,tok,eos,dev)
                    lost_dev=sorted(set(protected(p["parent_dev"],trial_dev)+protected(p["current_dev"],trial_dev)))
                    attempts.append({"attempt":attempt,"matrices":list(selected),"math":metric,"lost":lost,"lost_dev":lost_dev,"lost_legacy":lost_leg,"audit":Q.summary(trial_audit)})
                    if not lost and not lost_dev:
                        accepted=True;final_audit=trial_audit;final_dev=trial_dev;final_legacy=trial_legacy;break
                else:attempts.append({"attempt":attempt,"matrices":list(selected),"math":metric,"lost_legacy":lost_leg})
            else:attempts.append({"attempt":attempt,"matrices":list(selected),"math":metric,"failure":"math"})
            # Retain only the least sensitive half, restoring all other matrices exactly.
            keep=list(selected)[:len(selected)//2]
            for n in list(selected):
                if n not in keep:
                    with torch.no_grad():params[n].copy_(old[n])
                    del selected[n]
        saved=0
        if accepted:
            z=copy.copy(orig);newmeta=copy.deepcopy(meta)
            for n,v in selected.items():changes(z,newmeta,n,v)
            size=bytes_npz(z)
            if size>=desc["bytes"]:
                accepted=False;attempts.append({"failure":"physical_archive_not_smaller"})
            else:
                saved=desc["bytes"]-size
                np.savez(path,**z);assert path.stat().st_size==size
                desc.update({"tensors":newmeta,"bits":"mixed","bytes":size,"sha256":R.sha(path)})
                m["files"][path.name]=desc["sha256"]
                # Validate actual re-opened payload against installed reference weights.
                with np.load(path,allow_pickle=False) as zz:
                    for n,t in newmeta.items():
                        assert torch.equal(params[n],R.dense_reference(R.Handle(zz,n,t,desc["bits"]))),(i,n)
                p.update({"current_audit":final_audit,"current_legacy":final_legacy,"current_dev":final_dev})
        if not accepted:
            with torch.no_grad():
                for n,w in old.items():params[n].copy_(w)
            selected={}
            assert R.sha(path)==desc["sha256"]
        m["source_layer_sha256"]=hashes(model)
        m["source_effective_bytes"]=volume(m)
        m["c2"]["processed_layers"].append(i)
        record={"layer":i,"accepted":accepted,"saved_bytes":saved,"bytes":volume(m),"bpp":8*volume(m)/m["parameters_unique"],"selected":[{"name":n,"bits":v[1]["native_bits"],"group":v[1]["group"]} for n,v in selected.items()],"screened":screens,"attempts":attempts,"audit":Q.summary(p["current_audit"])}
        p["layers"].append(record)
        write(dest/"manifest.json",m);write(a.out/"progress.json",p)
        log("C2_LAYER_FINAL",{k:v for k,v in record.items() if k not in ("screened","attempts")})
        gc.collect()
    # Re-open every physical layer and enforce exact checkpoint hashes before handoff.
    del model,layer,params,old;gc.collect()
    verified,_,_=R.load(dest,dest/"n1_kernel.so",False)
    assert hashes(verified)==m["source_layer_sha256"]
    log("C2_STAGE_FINAL",{"stage":a.stage,"processed":m["c2"]["processed_layers"],"accepted":[x["layer"] for x in p["layers"] if x["accepted"]],"bytes":volume(m),"bpp":8*volume(m)/m["parameters_unique"],"audit":Q.summary(p["current_audit"])})
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("bundle","parent-report","source-report","corpus","out","previous"):p.add_argument("--"+x,type=Path,required=x!="previous")
    p.add_argument("--stage",type=int,required=True)
    a=p.parse_args();assert 1<=a.stage<=6;run_stage(a)
