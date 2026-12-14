"""U1 pilot: tied vocabulary low-bit quantization with calibration.
Frozen Q1 body; packed codes and FP16 scales; reference training only.
No audit prompts used for scale fitting or checkpoint selection."""
import argparse,copy,gc,json,random,shutil,subprocess,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer
import u1_native_runtime as R
import q1_scale_training as Q
import c2_layerwise as C
import q1_corpus as D
torch.set_num_threads(2)
torch.manual_seed(20261214)
def read(p):return json.loads(p.read_text())
def write(p,x):R.dump(p,x)
def log(tag,x):Q.log(tag,x)
def pack(q,bits,g):
    a=q.reshape(-1,g).astype(np.uint8)
    return np.packbits(((a[:,:,None]>>np.arange(bits,dtype=np.uint8))&1).reshape(len(a),g*bits),axis=1,bitorder="little")
def quant(w,bits,g,family):
    # Shared normalized codebook. Group scales fitted by alternating assignment
    # and least squares; original tied vocabulary weights are never modified.
    a=w.detach().reshape(-1,g)
    if family=="uniform":levels=torch.linspace(-1,1,2**bits)
    else:
        p=(torch.arange(2**bits)+.5)/(2**bits)
        levels=torch.erfinv(2*p-1);levels/=levels.abs().max().item()
    levels=levels.half().float()
    borders=(levels[:-1]+levels[1:])/2
    bestq=[];bestsc=[]
    for chunk in a.split(4096):
        base=chunk.abs().amax(1).clamp_min(2**-24)
        err=torch.full_like(base,float("inf"));qs=torch.zeros_like(chunk,dtype=torch.uint8);ss=torch.ones_like(base)
        for k in (.85,1.,1.15):
            sc=(base*k).half().float().clamp_min(2**-24)
            for _ in range(3):
                q=torch.bucketize((chunk/sc[:,None]).contiguous(),borders)
                z=levels[q]
                sc=((chunk*z).sum(1)/z.square().sum(1).clamp_min(1e-20)).clamp_min(2**-24).half().float()
            q=torch.bucketize((chunk/sc[:,None]).contiguous(),borders)
            e=(chunk-levels[q]*sc[:,None]).square().sum(1);m=e<err
            err[m]=e[m];qs[m]=q[m].to(torch.uint8);ss[m]=sc[m]
        bestq.append(qs);bestsc.append(ss)
    return torch.cat(bestq),torch.cat(bestsc),levels
def dense(q,sc,levels,shape):return (levels[q.long()]*sc[:,None]).reshape(shape)
def set_weight(model,weight):
    p=nn.Parameter(weight,requires_grad=False)
    model.model.embed_tokens.weight=p;model.lm_head.weight=p
    assert model.model.embed_tokens.weight.data_ptr()==model.lm_head.weight.data_ptr()
class SharedScales(nn.Module):
    def __init__(self,q,sc,levels,shape,g):
        super().__init__();self.shape=shape;self.g=g
        self.register_buffer("values",levels[q.long()].reshape(shape))
        self.register_buffer("base",sc.reshape(shape[0],-1))
        self.theta=nn.Parameter(torch.zeros_like(self.base))
    def scales(self):
        s=self.base*(1+.25*self.theta.tanh())
        return s+(s.half().float()-s).detach()
    def weight(self):
        return (self.values.reshape(*self.base.shape,self.g)*self.scales()[...,None]).reshape(self.shape)
class Emb(nn.Module):
    def __init__(self,s):
        super().__init__();self.s=s
    def forward(self,ids):
        x=self.s.values[ids].reshape(*ids.shape,-1,self.s.g)
        return (x*self.s.scales()[ids][...,None]).reshape(*ids.shape,self.s.shape[1])
class Head(nn.Module):
    def __init__(self,s):
        super().__init__();self.s=s
    def forward(self,x):return F.linear(x,self.s.weight())
def select_score(base,rows):
    # Minimize losses first, then maximize new correct answers.
    return (-len(C.protected(base,rows)),sum(r["correct"] for r in rows))
def export(a,q,sc,levels,shape,g):
    dest=a.out/"bundle";shutil.copytree(a.bundle,dest)
    m=read(dest/"manifest.json");side=dest/"side_bf16.npz"
    with np.load(side,allow_pickle=False) as f:
        arrays={k:f[k] for k in f.files}
    original=arrays.pop("model.embed_tokens.weight");assert tuple(original.shape)==tuple(shape)
    np.savez(side,**arrays)
    packed=pack(q.numpy(),a.bits,g)
    s=sc.detach().half().numpy().reshape(shape[0],-1)
    lv=levels.half().numpy()
    np.savez(dest/"packed_vocab.npz",packed=packed,scale=s,levels=lv)
    payload=packed.nbytes+s.nbytes+lv.nbytes
    m["packed_vocab"]={"file":"packed_vocab.npz","shape":list(shape),"group":g,"bits":a.bits,"payload_bytes":payload,"shared":True}
    m["side_names"]=[n for n in m["side_names"] if n!="model.embed_tokens.weight"]
    m["side_raw_bytes"]-=original.nbytes
    m["source_effective_bytes"]=m["source_effective_bytes"]-original.nbytes+payload
    m["u1"]={"source_q1_artifact":16693418538,"body_unchanged":True,"quantization":"shared codebook with fixed indices and learned FP16 group scales"}
    for x,y in [("u1_native_runtime.py","n1_native_runtime.py"),("u1_packed_kernel.c","n1_packed_kernel.c")]:
        shutil.copyfile(Path(__file__).parent/x,dest/y)
    subprocess.run(["gcc","-O3","-march=native","-ffp-contract=off","-fopenmp","-shared","-fPIC",str(dest/"n1_packed_kernel.c"),"-o",str(dest/"n1_kernel.so")],check=True)
    for n in ["side_bf16.npz","packed_vocab.npz","n1_native_runtime.py","n1_packed_kernel.c","n1_kernel.so"]:m["files"][n]=R.sha(dest/n)
    write(dest/"manifest.json",m)
    return m

def main(a):
    a.out.mkdir(parents=True,exist_ok=True)
    m0=read(a.bundle/"manifest.json");assert m0["source_effective_bytes"]==162023108
    parent=read(a.parent_report/"candidate_reference.json")
    model,_,_=R.load(a.bundle,a.bundle/"n1_kernel.so",False)
    tok=AutoTokenizer.from_pretrained(a.bundle,local_files_only=True);eos=Q.eos_list(a.bundle)
    old=model.model.embed_tokens.weight.detach();shape=tuple(old.shape);assert shape[0]*shape[1]>28000000
    orig_emb=model.model.embed_tokens;orig_head=model.lm_head
    assert old.data_ptr()==orig_head.weight.data_ptr()
    train=read(a.corpus/"train.json");dev=Q.subset(read(a.corpus/"dev.json"),96)
    audit=read(a.corpus/"audit.json");assert len(audit)==1000
    base_dev=Q.evaluate(model,tok,eos,dev)
    options=[];best=None;score=None
    for g in (64,32):
        if shape[1]%g:continue
        for family in ("uniform","normal"):
            q,sc,lv=quant(old,a.bits,g,family)
            w=dense(q,sc,lv,shape);set_weight(model,w)
            dr=Q.evaluate(model,tok,eos,dev);s=select_score(base_dev,dr)
            rec={"bits":a.bits,"group":g,"family":family,"lost_dev":C.protected(base_dev,dr),"dev":Q.summary(dr)}
            options.append(rec);log("U1_INIT",rec)
            if score is None or s>score:
                score=s;best=(q,sc,lv,g,family,dr)
            set_weight(model,old);del w;gc.collect()
    assert best is not None
    q,sc,lv,g,family,bestdev=best
    # Train in quantized forward; code indices stay fixed. Teacher is Q1 on
    # training-only prompts. No test-set answers or additional inference weights.
    ss=SharedScales(q,sc,lv,shape,g)
    em=Emb(ss);he=Head(ss)
    bestsc=sc.clone();beststep=0;opt=torch.optim.Adam([ss.theta],lr=.006)
    rng=random.Random(20261214)
    active=0.
    trace=[]
    for step in range(1,a.steps+1):
        t=time.monotonic()
        rows=rng.sample(train,2)
        batch=Q.batch_tensor([Q.encode_train(tok,x,eos) for x in rows],eos[0])
        model.model.embed_tokens=orig_emb;model.lm_head=orig_head;set_weight(model,old)
        with torch.no_grad():teacher,labels=Q.target_logits(model,batch)
        model.model.embed_tokens=em;model.lm_head=he
        opt.zero_grad(set_to_none=True)
        z,y=Q.target_logits(model,batch);assert torch.equal(y,labels)
        kl=F.kl_div(z.log_softmax(-1),teacher.softmax(-1),reduction="batchmean")
        ce=F.cross_entropy(z,y);loss=ce+.6*kl+.001*ss.theta.square().mean()
        assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_([ss.theta],1.)
        opt.step();active+=time.monotonic()-t
        if step%16==0:log("U1_TRAIN",{"bits":a.bits,"step":step,"active_seconds":active,"loss":float(loss.detach()),"kl":float(kl.detach())})
        if step%32==0 or step==a.steps:
            dr=Q.evaluate(model,tok,eos,dev);s=select_score(base_dev,dr)
            rec={"step":step,"active_seconds":active,"lost_dev":C.protected(base_dev,dr),"metrics":Q.summary(dr)}
            trace.append(rec);log("U1_DEV",rec)
            if s>score:
                score=s;beststep=step;bestsc=ss.scales().detach().reshape(-1).clone();bestdev=dr
            if step>=a.steps//2:
                for p in opt.param_groups:p["lr"]=.003
    model.model.embed_tokens=orig_emb;model.lm_head=orig_head;set_weight(model,old)
    del em,he,ss,opt,model;gc.collect()
    report={"bits":a.bits,"group":g,"family":family,"steps":a.steps,"active_seconds":active,"best_step":beststep,"initial_options":options,"trace":trace,"dev_parent":Q.summary(base_dev),"dev_selected":Q.summary(bestdev),"lost_dev":C.protected(base_dev,bestdev)}
    write(a.out/"training.json",report)
    m=export(a,q,bestsc,lv,shape,g)
    dest=a.out/"bundle"
    # Reference and native evaluated separately. Full audit is not used to select
    # scales; failed candidates remain research artifacts, not promoted models.
    ref,_,_=R.load(dest,dest/"n1_kernel.so",False)
    assert torch.equal(ref.model.embed_tokens.weight,dense(q,bestsc,lv,shape))
    ra=Q.evaluate(ref,tok,eos,audit);rl=Q.legacy(a,ref,tok,eos)
    write(a.out/"reference.json",{"rows":ra,"legacy":rl})
    lost=C.protected(parent["rows"],ra);lostleg=C.legacy_bad(parent["legacy"],rl)
    log("U1_REFERENCE",{"bits":a.bits,"quality":Q.summary(ra),"lost_audit":len(lost),"lost_legacy":lostleg,"effective_bytes":m["source_effective_bytes"]})
    del ref,q,old,orig_emb,orig_head;gc.collect()
    # Full native replay only when reference retention passes, otherwise a
    # deterministic 96+67 smoke audit confirms compatibility without promotion.
    nat,k,info=R.load(dest,dest/"n1_kernel.so",True)
    full=not lost and not lostleg
    subset=audit if full else Q.subset(audit,96)
    nn=Q.evaluate(nat,tok,eos,subset);nl=Q.legacy(a,nat,tok,eos)
    rr={x["id"]:x for x in ra}
    exact=sum(x["tokens"]==rr[x["id"]]["tokens"] for x in nn)
    lexact=sum(x["tokens"]==y["tokens"] for x,y in zip(nl,rl))
    gates={"reference_no_new_regression":not lost and not lostleg,"native_full_replay":full,"native_exact":exact==len(nn) and lexact==67,"tied_packed_vocab":info["packed_vocab_shared"],"no_dense_fp32":info["fp32_2d_parameters"]==0 and info["packed_matrices"]==210,"smaller_weights":m["source_effective_bytes"]<m0["source_effective_bytes"]}
    result={"bits":a.bits,"group":g,"family":family,"gates":gates,"candidate_pass":all(gates.values()),"promoted":False,"reason":"Q1 baseline is not fully quality-attested; fresh independent and human evaluation required","quality":Q.summary(ra),"lost_audit":lost,"lost_legacy":lostleg,"effective_bytes":m["source_effective_bytes"],"bpp":m["source_effective_bytes"]*8/m["parameters_unique"],"vocab_payload_bytes":m["packed_vocab"]["payload_bytes"],"original_vocab_bytes":shape[0]*shape[1]*2,"native_exact":exact,"native_tested":len(nn),"legacy_exact":lexact,"native":info,"native_rss":R.rss(),"native_head_calls":k.head_calls,"native_tok_s":sum(len(x["tokens"]) for x in nn)/sum(x["seconds"] for x in nn),"best_step":beststep}
    write(a.out/"native.json",{"rows":nn,"legacy":nl});write(a.out/"U1_FINAL.json",result);log("U1_FINAL",result)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("bundle","parent-report","source-report","corpus","out"):p.add_argument("--"+x,type=Path,required=True)
    p.add_argument("--bits",type=int,required=True,choices=[2,3,4,6]);p.add_argument("--steps",type=int,default=128)
    main(p.parse_args())
