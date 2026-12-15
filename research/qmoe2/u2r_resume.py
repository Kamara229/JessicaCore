"""U2: ten-hour INT4 recovery; two sequential five-hour active stages.
Stage 1 learns vocabulary codebook and scales; stage 2 also calibrates body
scales in L1/L2/L29/L30. Code indices and physical size are fixed. Historical
replay is explicitly training, not independent evidence. Locked audit is never
used for training or checkpoint selection."""
import argparse,copy,gc,hashlib,json,random,shutil,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer
import u1_native_runtime as R
import u1_vocab_quant as U
import q1_scale_training as Q
import c2_layerwise as C
torch.set_num_threads(2)
torch.manual_seed(20261214)
def read(p):return json.loads(p.read_text())
def write(p,x):C.write(p,x)
def log(tag,x):Q.log(tag,x)
def fp16(x):return x+(x.half().float()-x).detach()
class Shared(nn.Module):
    def __init__(self,h):
        super().__init__();self.shape=(h.rows,h.cols);self.g=h.g
        b=np.unpackbits(h.codes,axis=-1,bitorder="little").reshape(h.rows,h.ng,h.g,h.bits)
        q=(b.astype(np.uint8)*(1<<np.arange(h.bits,dtype=np.uint8))).sum(-1).astype(np.uint8)
        self.register_buffer("q",torch.from_numpy(q))
        self.register_buffer("base",torch.from_numpy(h.sc.copy()).float())
        self.register_buffer("lv",torch.from_numpy(h.levels.copy()))
        self.theta=nn.Parameter(torch.zeros_like(self.base))
        self.delta=nn.Parameter(torch.zeros_like(self.lv))
        gap=(self.lv[1:]-self.lv[:-1]).min().item()
        assert gap>0;self.level_bound=.40*gap
    def scales(self):return fp16(self.base*(1+.35*self.theta.tanh()))
    def levels(self):return fp16(self.lv+self.level_bound*self.delta.tanh())
    def weight(self):return (self.levels()[self.q.long()]*self.scales()[...,None]).reshape(self.shape)
    def gather(self,ids):return (self.levels()[self.q[ids].long()]*self.scales()[ids][...,None]).reshape(*ids.shape,self.shape[1])
class Emb(nn.Module):
    def __init__(self,s):super().__init__();self.s=s
    def forward(self,ids):return self.s.gather(ids)
class Head(nn.Module):
    def __init__(self,s):super().__init__();self.s=s
    def forward(self,x):return F.linear(x,self.s.weight())
def body_install(model,bundle,stage):
    mods={}
    if stage==1:return mods
    m=read(bundle/"manifest.json")
    for l in m["layers"]:
        if l["layer"] not in (1,2,29,30):continue
        layer=model.model.layers[l["layer"]-1]
        with np.load(bundle/l["file"],allow_pickle=False) as z:
            for n,t in l["tensors"].items():
                h=R.Handle(z,n,t,l["bits"]);path=n.rsplit(".",1)[0]
                mod=Q.ScaleLinear(layer.get_submodule(path).weight,h)
                layer.set_submodule(path,mod);mods[(l["layer"],n)]=mod
    assert len(mods)==28
    return mods
def snapshot(s,mods):
    return {"theta":s.theta.detach().clone(),"delta":s.delta.detach().clone(),"body":Q.snapshot(mods)}
def restore(s,mods,state):
    with torch.no_grad():s.theta.copy_(state["theta"]);s.delta.copy_(state["delta"])
    Q.restore(mods,state["body"])
def export(source,dest,s,mods,stage):
    if dest.exists():shutil.rmtree(dest)
    shutil.copytree(source,dest);m=read(dest/"manifest.json");p=dest/"packed_vocab.npz"
    with np.load(p,allow_pickle=False) as z:a={k:z[k] for k in z.files}
    before=p.stat().st_size
    sc=s.scales().detach().half().numpy().reshape(a["scale"].shape)
    lv=s.levels().detach().half().numpy().reshape(a["levels"].shape)
    assert np.isfinite(sc).all() and (sc>0).all() and np.all(np.diff(lv.astype(np.float32))>0)
    changed=int(np.count_nonzero(a["scale"]!=sc));changed_lv=int(np.count_nonzero(a["levels"]!=lv))
    a["scale"]=sc;a["levels"]=lv;np.savez(p,**a);assert p.stat().st_size==before
    m["files"][p.name]=R.sha(p)
    changed_body=0
    for l in m["layers"]:
        path=dest/l["file"]
        if not any(k[0]==l["layer"] for k in mods):continue
        with np.load(path,allow_pickle=False) as z:a={k:z[k] for k in z.files}
        before=path.stat().st_size
        for n in l["tensors"]:
            key=n+".scale";old=a[key]
            new=mods[(l["layer"],n)].rounded().detach().half().numpy().reshape(old.shape)
            assert np.isfinite(new).all() and (new>0).all() and old.dtype==new.dtype
            changed_body+=int(np.count_nonzero(old!=new));a[key]=new
        np.savez(path,**a);assert path.stat().st_size==before
        l["sha256"]=R.sha(path);m["files"][path.name]=l["sha256"]
    order=["self_attn.q_proj.weight","self_attn.k_proj.weight","self_attn.v_proj.weight","self_attn.o_proj.weight","mlp.gate_proj.weight","mlp.up_proj.weight","mlp.down_proj.weight"]
    hashes=[None]*30
    with np.load(dest/"side_bf16.npz",allow_pickle=False) as side:
        for l in m["layers"]:
            prefix=f'model.layers.{l["layer"]-1}.'
            with np.load(dest/l["file"],allow_pickle=False) as z:
                parts=[Q.digest(R.dense_reference(R.Handle(z,n,l["tensors"][n],l["bits"]))) for n in order]
            for n in ("input_layernorm.weight","post_attention_layernorm.weight"):
                parts.append(Q.digest(torch.from_numpy(side[prefix+n].copy()).view(torch.bfloat16).float()))
            hashes[l["layer"]-1]=hashlib.sha256("".join(parts).encode()).hexdigest()
    m["source_layer_sha256"]=hashes
    m["u2"]={"source_int4_artifact":16779142459,"source_q1_artifact":16693418538,"stage":stage,"changed_vocab_scales":changed,"changed_levels":changed_lv,"changed_body_scales":changed_body,"fixed_indices":True}
    assert m["source_effective_bytes"]==121325284
    write(dest/"manifest.json",m)
    return m["u2"]
def replay_rows(a,tok,eos):
    old=read(a.source_report/"source_generation.json")
    items=[(x["id"],x["prompt"],x["expected"]) for x in old]+list(R.FRESH)
    q1=read(a.q1_report/"candidate_reference.json")["legacy"]
    n1=read(a.source_report/"native.json")["rows"]
    assert [i for i,p,e in items]==[x["id"] for x in q1]==[x["id"] for x in n1]
    result=[]
    for (i,p,e),x,y in zip(items,q1,n1):
        # For known factual losses use the gold answer; for open-ended prompts
        # distill the Q1 answer, not an invented reference. Legacy is replay data.
        ans=(e if e is not None and (x["correct"] or y["correct"]) else x["answer"]).strip()
        if not ans:continue
        pp=R.encode(tok,p)[0].tolist();aa=tok.encode(ans,add_special_tokens=False)+[eos[0]]
        if len(pp)+len(aa)<=256:result.append((pp,aa))
    return result
def score(q1,initial,rows,legacy,q1leg,n1leg):
    qlost=len(C.protected(q1,rows));ulost=len(C.protected(initial,rows))
    # Historical factual correctness and exact open-text stability reported
    # separately. Rank recovery first; do not silently relax the final gate.
    factlost=sum(x["correct"] is True and y["correct"] is not True for x,y in zip(q1leg,legacy))
    n1lost=sum(x["correct"] is True and y["correct"] is not True for x,y in zip(n1leg,legacy))
    openchanged=sum(x["correct"] is None and x["tokens"]!=y["tokens"] for x,y in zip(q1leg,legacy))
    correct=sum(x["correct"] for x in rows)
    ru=sum(x["correct"] for x in rows if x["lang"]=="ru")
    return (-qlost-ulost,correct,ru,-factlost-n1lost,-openchanged),{"q1_dev_lost":qlost,"u1_dev_lost":ulost,"q1_legacy_factual_lost":factlost,"n1_legacy_factual_lost":n1lost,"q1_legacy_open_changed":openchanged}
def main(a):
    a.out.mkdir(parents=True,exist_ok=True)
    source=a.interrupted/"checkpoint" if a.stage==1 else a.previous/"bundle"
    assert (source/"manifest.json").is_file(), "Interrupted U2 checkpoint is missing; refuse silent restart"
    initial=read(a.initial/"manifest.json");assert initial["source_effective_bytes"]==121325284 and initial["packed_vocab"]["bits"]==4
    q1=read(a.q1_report/"candidate_reference.json")
    n1=read(a.source_report/"native.json")["rows"]
    tok=AutoTokenizer.from_pretrained(a.initial,local_files_only=True);eos=Q.eos_list(a.initial)
    teacher,_,_=R.load(a.q1,a.q1/"n1_kernel.so",False)
    dev=Q.subset(read(a.corpus/"dev.json"),192)
    q1dev=Q.evaluate(teacher,tok,eos,dev)
    if a.stage==1:
        initial_model,_,_=R.load(a.initial,a.initial/"n1_kernel.so",False)
        initdev=Q.evaluate(initial_model,tok,eos,dev);del initial_model;gc.collect()
        write(a.out/"baseline_dev.json",{"q1":q1dev,"u1":initdev})
        prior_trace=read(a.interrupted/"trace.json")
        selected=max(prior_trace,key=lambda x:tuple(x["score"]))
        assert selected["step"]==3685 and abs(selected["active_seconds"]-6300.285974976021)<.01
        stages=[{"stage":"interrupted_U2","active_seconds":13927.159030300962,"steps":8250,"selected_step":3685,"selected_active_seconds":selected["active_seconds"],"completed":False,"source_artifact":16823962309,"note":"last logged compute time; resume from saved best physical checkpoint, not last step; optimizer state unavailable"}]
        log("U2R_CHECKPOINT",{"artifact":16823962309,"selected_step":selected["step"],"selected_score":selected["score"],"source_manifest":R.sha(source/"manifest.json")})
    else:
        b=read(a.previous/"baseline_dev.json");initdev=b["u1"]
        assert [x["id"] for x in b["q1"]]==[x["id"] for x in q1dev]
        write(a.out/"baseline_dev.json",b);stages=read(a.previous/"stages.json")
    model,_,_=R.load(source,source/"n1_kernel.so",False)
    sm=read(source/"manifest.json")
    with np.load(source/"packed_vocab.npz",allow_pickle=False) as z:h=R.VocabHandle(z,sm["packed_vocab"])
    s=Shared(h)
    model.model.embed_tokens=Emb(s);model.lm_head=Head(s)
    mods=body_install(model,source,2)
    p=[{"params":[s.theta],"lr":.001},{"params":[s.delta],"lr":.0003}]
    if mods:p.append({"params":[m.theta for m in mods.values()],"lr":.0005})
    opt=torch.optim.Adam(p)
    train=read(a.corpus/"train.json");enc=[Q.encode_train(tok,x,eos) for x in train]
    replay=replay_rows(a,tok,eos);assert len(replay)>0
    pools={}
    for i,x in enumerate(train):pools.setdefault((x["lang"],x["kind"]),[]).append(i)
    kinds=sorted({x["kind"] for x in train})
    assert all((lang,k) in pools for lang in ("en","ru") for k in kinds)
    # Verify the exported original checkpoint against its logged selection
    # on the very same 96 development prompts and 67 historical queries.
    if a.stage==1:
        small=Q.subset(read(a.corpus/"dev.json"),96)
        z=Q.evaluate(model,tok,eos,small);leg=Q.legacy(a,model,tok,eos)
        prior=read(a.interrupted/"trace.json")
        chosen=max(prior,key=lambda x:tuple(x["score"]))
        assert Q.summary(z)==chosen["dev"],"Saved checkpoint does not reproduce logged development metrics"
        q1_fact=sum(x["correct"] is True and y["correct"] is not True for x,y in zip(q1["legacy"],leg))
        n1_fact=sum(x["correct"] is True and y["correct"] is not True for x,y in zip(n1,leg))
        assert q1_fact==chosen["diagnostics"]["q1_legacy_factual_lost"] and n1_fact==chosen["diagnostics"]["n1_legacy_factual_lost"]
        log("U2R_RESTORE_VERIFIED",{"step":chosen["step"],"dev":Q.summary(z),"q1_fact_lost":q1_fact,"n1_fact_lost":n1_fact})
    rng=random.Random(20261215+a.stage)
    d=Q.evaluate(model,tok,eos,dev);l=Q.legacy(a,model,tok,eos)
    bestscore,diag=score(q1dev,initdev,d,l,q1["legacy"],n1)
    best=snapshot(s,mods);beststep=0;bestdiag=diag
    log("U2R_BASE",{"stage":a.stage,"score":bestscore,"diagnostics":diag,"dev":Q.summary(d),"replay_count":len(replay)})
    active=0.;step=0;trace=[];next_eval=1500.;start=time.monotonic()
    # Persist a verified starting checkpoint even if no subsequent candidate improves.
    export(source,a.out/"checkpoint",s,mods,a.stage)
    while active<a.seconds:
        t=time.monotonic();step+=1
        # 8.33% historical replay; otherwise balanced languages and task families.
        if step%12==0:batch=Q.batch_tensor(rng.sample(replay,min(2,len(replay))),eos[0]);is_replay=True
        else:
            ids=[rng.choice(pools[(lang,rng.choice(kinds))]) for lang in ("en","ru")]
            batch=Q.batch_tensor([enc[j] for j in ids],eos[0]);is_replay=False
        with torch.no_grad():tz,labels=Q.target_logits(teacher,batch)
        opt.zero_grad(set_to_none=True)
        z,y=Q.target_logits(model,batch);assert torch.equal(labels,y)
        ce=F.cross_entropy(z,y);kl=F.kl_div(z.log_softmax(-1),tz.softmax(-1),reduction="batchmean")
        anchor=s.theta.tanh().square().mean()+s.delta.tanh().square().mean()
        if mods:anchor=anchor+sum(m.anchor() for m in mods.values())/len(mods)
        # Distill Q1 only on gold-correct teacher positions; other positions
        # learn the verified answer rather than inheriting teacher mistakes.
        mask=tz.argmax(-1)==y
        goodkl=F.kl_div(z[mask].log_softmax(-1),tz[mask].softmax(-1),reduction="batchmean") if mask.any() else z.sum()*0.
        loss=(1.0 if is_replay else .9)*ce+(0.5 if is_replay else 2.0)*goodkl+.005*anchor
        assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_([s.theta,s.delta]+[m.theta for m in mods.values()],1.)
        opt.step();active+=time.monotonic()-t
        if step%50==0:log("U2R_TRAIN",{"stage":a.stage,"step":step,"active_seconds":active,"ce":float(ce.detach()),"kl":float(kl.detach())})
        if active>=next_eval or active>=a.seconds:
            d=Q.evaluate(model,tok,eos,dev);l=Q.legacy(a,model,tok,eos)
            sc,diag=score(q1dev,initdev,d,l,q1["legacy"],n1)
            rec={"stage":a.stage,"step":step,"active_seconds":active,"score":sc,"diagnostics":diag,"dev":Q.summary(d)}
            trace.append(rec);log("U2R_DEV",rec)
            if sc>bestscore:
                bestscore=sc;beststep=step;best=snapshot(s,mods);bestdiag=diag
                # Save selected physical checkpoint during search, not just at end.
                export(source,a.out/"checkpoint",s,mods,a.stage)
            write(a.out/"trace.json",trace)
            next_eval+=1500.
            if active>=a.seconds*.75:
                for j,v in enumerate(opt.param_groups):v["lr"]=[.0003,.0001,.00015][j]
    restore(s,mods,best)
    changes=export(source,a.out/"bundle",s,mods,a.stage)
    result={"stage":a.stage,"steps":step,"active_seconds":active,"wall_seconds":time.monotonic()-start,"best_step":beststep,"score":bestscore,"diagnostics":bestdiag,"changes":changes,"budget_met":active>=a.seconds}
    stages.append(result);write(a.out/"stages.json",stages)
    if (a.out/"checkpoint").exists():shutil.rmtree(a.out/"checkpoint")
    del model,teacher,opt,s,mods,best;gc.collect()
    verified,_,_=R.load(a.out/"bundle",a.out/"bundle/n1_kernel.so",False)
    log("U2R_STAGE_FINAL",result)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("q1","q1-report","initial","source-report","corpus","out","previous","interrupted"):p.add_argument("--"+x,type=Path,required=x!="previous")
    p.add_argument("--stage",type=int,required=True,choices=[1,2,3]);p.add_argument("--seconds",type=float,default=7500)
    main(p.parse_args())
