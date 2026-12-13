"""Q1.1 pilot: fixed packed codes, physically re-encoded FP16 group scales.
Training uses a differentiable reconstructed reference only; native audit is a
separate offline process. No new inference parameters or inference adapters.
Minimum 7200 seconds of actual optimizer steps, not sleeping or setup.
"""
import argparse,copy,gc,hashlib,json,random,re,shutil,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer,AutoModelForCausalLM,GenerationConfig
import n1_native_runtime as N
import q1_corpus as D
torch.set_num_threads(2)
torch.manual_seed(D.SEED)
def read(p):return json.loads(p.read_text())
def write(p,x):N.dump(p,x)
def log(tag,x):print(tag,json.dumps(x,ensure_ascii=False),flush=True)
def eos_list(bundle):
    x=GenerationConfig.from_pretrained(bundle,local_files_only=True).eos_token_id
    return x if isinstance(x,list) else [x]
def digest(t):return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
class ScaleLinear(nn.Module):
    def __init__(self,base,h):
        super().__init__()
        self.register_buffer("base",base.detach())
        self.register_buffer("sc",torch.from_numpy(h.sc.copy()).view(torch.float16).float())
        self.theta=nn.Parameter(torch.zeros_like(self.sc))
        self.rows,self.cols,self.group,self.n=h.rows,h.cols,h.g,h.n
        self.mode=h.mode;self.enabled=True
        if h.mode==16:
            self.register_buffer("low_idx",torch.from_numpy(np.flatnonzero(h.mp>=0)).long())
        else:self.low_idx=None
    def rounded(self):
        s=self.sc*(1+.25*torch.tanh(self.theta))
        return s+(s.half().float()-s).detach()
    def forward(self,x):
        if not self.enabled:return F.linear(x,self.base)
        ratio=self.rounded()/self.sc
        if self.low_idx is not None:
            ratio=torch.ones(self.n,dtype=ratio.dtype).scatter(0,self.low_idx,ratio)
        w=(self.base.reshape(self.n,self.group)*ratio[:,None]).reshape(self.rows,self.cols)
        return F.linear(x,w)
    def anchor(self):return torch.tanh(self.theta).square().mean()
def install(model,bundle):
    m=read(bundle/"manifest.json");mods={}
    for l in m["layers"]:
        layer=model.model.layers[l["layer"]-1]
        with np.load(bundle/l["file"],allow_pickle=False) as z:
            for name,d in l["tensors"].items():
                h=N.Handle(z,name,d,l["bits"]);path=name.rsplit(".",1)[0]
                mod=ScaleLinear(layer.get_submodule(path).weight,h)
                layer.set_submodule(path,mod);mods[(l["layer"],name)]=mod
    assert len(mods)==210
    return mods
def snapshot(mods):return {k:m.theta.detach().clone() for k,m in mods.items()}
def restore(mods,st):
    with torch.no_grad():
        for k,m in mods.items():m.theta.copy_(st[k])
def encode_train(tok,row,eos):
    p=N.encode(tok,row["prompt"])[0].tolist()
    a=tok.encode(row["answer"],add_special_tokens=False)+[eos[0]]
    assert len(p)+len(a)<=256,(row["id"],len(p),len(a))
    return p,a
def batch_tensor(encoded,pad):
    length=max(len(p)+len(a) for p,a in encoded)
    ids=[];mask=[];labels=[]
    for p,a in encoded:
        d=length-len(p)-len(a)
        ids.append(p+a+[pad]*d);mask.append([1]*(len(p)+len(a))+[0]*d)
        labels.append([-100]*len(p)+a+[-100]*d)
    return torch.tensor(ids),torch.tensor(mask),torch.tensor(labels)
def target_logits(model,batch):
    ids,mask,labels=batch
    h=model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
    valid=labels[:,1:]!=-100
    return model.lm_head(h[:,:-1][valid]),labels[:,1:][valid]
def summary(rows):
    out={}
    for lang in ["en","ru","all"]:
        a=[r for r in rows if lang=="all" or r["lang"]==lang]
        out[lang]={"n":len(a),"correct":sum(r["correct"] for r in a),"accuracy":sum(r["correct"] for r in a)/len(a),"echo":sum(r["echo"] for r in a)/len(a),"truncated":sum(r["truncated"] for r in a)/len(a)}
    for kind in sorted(set(r["kind"] for r in rows)):
        a=[r for r in rows if r["kind"]==kind]
        out[kind]={"n":len(a),"accuracy":sum(r["correct"] for r in a)/len(a)}
    return out
@torch.inference_mode()
def evaluate(model,tok,eos,rows):
    result=[]
    for x in rows:
        cap=64 if x["rule"]=="slots" else 24
        tokens,secs=N.generate(model,N.encode(tok,x["prompt"]),cap,eos)
        ans=tok.decode(tokens,skip_special_tokens=True)
        result.append({"id":x["id"],"lang":x["lang"],"kind":x["kind"],"answer":ans,"tokens":tokens,"correct":D.score(x,ans),"echo":D.norm(x["prompt"]) in D.norm(ans),"truncated":len(tokens)==cap and tokens[-1] not in eos,"seconds":secs})
    return result
def score_dev(s,baseline):
    # English retention gate on development, not audit.
    return s["all"]["accuracy"]+.25*s["ru"]["accuracy"]-.1*s["all"]["echo"]-.05*s["all"]["truncated"] if s["en"]["accuracy"]>=baseline["en"]["accuracy"]-.02 else -1.
def subset(rows,n):
    rng=random.Random(D.SEED+4);groups={}
    for x in rows:groups.setdefault((x["lang"],x["kind"]),[]).append(x)
    out=[]
    for g in groups.values():
        rng.shuffle(g);out+=g[:max(1,n//len(groups))]
    return sorted(out,key=lambda x:x["id"])
def export(bundle,dest,mods):
    shutil.copytree(bundle,dest);m=read(dest/"manifest.json")
    changed=0;total=0
    for l in m["layers"]:
        p=dest/l["file"]
        with np.load(p,allow_pickle=False) as z:a={k:z[k] for k in z.files}
        for name,d in l["tensors"].items():
            key=name+".scale";old=a[key]
            new=mods[(l["layer"],name)].rounded().detach().half().numpy().reshape(old.shape)
            assert old.dtype==new.dtype and old.shape==new.shape and np.all(np.isfinite(new)) and np.all(new>0)
            changed+=int(np.count_nonzero(old!=new));total+=old.size;a[key]=new
        before=p.stat().st_size
        np.savez(p,**a)
        assert p.stat().st_size==before,(p,before,p.stat().st_size)
        l["sha256"]=N.sha(p);m["files"][p.name]=l["sha256"]
    # Recompute exact candidate reconstructed layer hashes from physical payload.
    # The N1 reference loader verifies these independently; original hashes are retained.
    m["parent_layer_sha256"]=m["source_layer_sha256"]
    hashes=[]
    with np.load(dest/"side_bf16.npz",allow_pickle=False) as side:
        for l in m["layers"]:
            layer=mods[(l["layer"],next(iter(l["tensors"])))];prefix=f'model.layers.{l["layer"]-1}.'
            # Transformers Llama/SmolLM2 parameter order: q,k,v,o,gate,up,down,input/post norms.
            order=["self_attn.q_proj.weight","self_attn.k_proj.weight","self_attn.v_proj.weight","self_attn.o_proj.weight","mlp.gate_proj.weight","mlp.up_proj.weight","mlp.down_proj.weight"]
            assert set(order)==set(l["tensors"])
            with np.load(dest/l["file"],allow_pickle=False) as z:
                parts=[digest(N.dense_reference(N.Handle(z,name,l["tensors"][name],l["bits"]))) for name in order]
            for name in ["input_layernorm.weight","post_attention_layernorm.weight"]:
                parts.append(digest(torch.from_numpy(side[prefix+name].copy()).view(torch.bfloat16).float()))
            hashes.append(hashlib.sha256("".join(parts).encode()).hexdigest())
    m["source_layer_sha256"]=hashes
    m["q1"]={"parent_artifact":16678969186,"method":"fixed_codes_fp16_scale_only","changed_scales":changed,"total_scales":total}
    assert m["source_effective_bytes"]==162023108
    write(dest/"manifest.json",m)
    return m["q1"]
def train(a):
    parent=read(a.bundle/"manifest.json");original_sha=N.sha(a.bundle/"manifest.json")
    tok=AutoTokenizer.from_pretrained(a.bundle,local_files_only=True);eos=eos_list(a.bundle)
    trainrows=read(a.corpus/"train.json");devrows=read(a.corpus/"dev.json")
    assert len(trainrows)==5000 and len(devrows)==500
    model,_,_=N.load(a.bundle,a.bundle/"n1_kernel.so",False)
    mods=install(model,a.bundle);params=[m.theta for m in mods.values()]
    assert all(not p.requires_grad for p in model.parameters() if id(p) not in {id(x) for x in params})
    encoded=[encode_train(tok,x,eos) for x in trainrows]
    rng=random.Random(D.SEED)
    bylang={lang:[i for i,x in enumerate(trainrows) if x["lang"]==lang] for lang in ("en","ru")}
    devsmall=subset(devrows,96)
    base=evaluate(model,tok,eos,devsmall);b=summary(base)
    write(a.out/"dev_parent.json",base);log("Q1_DEV_BASE",b)
    best=snapshot(mods);best_score=score_dev(b,b);best_step=0
    best_path=a.out/"best_scales.pt";torch.save(best,best_path)
    opt=torch.optim.Adam(params,lr=.003)
    active=0.;step=0;next_eval=900.;trace=[];started=time.monotonic()
    while active<a.seconds:
        t=time.monotonic()
        # Balanced bilingual examples; new samples throughout active optimizer time.
        inds=[rng.choice(bylang["en"]),rng.choice(bylang["ru"])]
        batch=batch_tensor([encoded[i] for i in inds],eos[0])
        opt.zero_grad(set_to_none=True)
        teacher=None
        if step%4==0:
            with torch.no_grad():
                for m in mods.values():m.enabled=False
                teacher,labels0=target_logits(model,batch)
                for m in mods.values():m.enabled=True
        z,labels=target_logits(model,batch);ce=F.cross_entropy(z,labels)
        kl=z.new_zeros(())
        if teacher is not None:
            valid=teacher.argmax(-1)==labels
            if valid.any():
                kl=F.kl_div(z[valid].log_softmax(-1),teacher[valid].softmax(-1),reduction="batchmean")
        anchor=torch.stack([m.anchor() for m in mods.values()]).mean()
        loss=ce+.1*kl+.001*anchor
        assert torch.isfinite(loss)
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.)
        assert torch.isfinite(norm)
        opt.step();step+=1;active+=time.monotonic()-t
        if step%25==0:log("Q1_TRAIN",{"step":step,"active_seconds":active,"loss":float(loss.detach()),"ce":float(ce.detach()),"retention_kl":float(kl.detach()),"grad_norm":float(norm),"lr":opt.param_groups[0]["lr"]})
        if active>=next_eval or active>=a.seconds:
            rows=evaluate(model,tok,eos,devsmall);s=summary(rows);v=score_dev(s,b)
            trace.append({"step":step,"active_seconds":active,"score":v,"metrics":s})
            write(a.out/"training_trace.json",trace)
            if v>best_score:
                best_score=v;best_step=step;best=snapshot(mods);torch.save(best,best_path)
            log("Q1_DEV",{"step":step,"active_seconds":active,"score":v,"best_step":best_step,"metrics":s})
            next_eval+=900
            if active>=2400:opt.param_groups[0]["lr"]=.0015
            if active>=4800:opt.param_groups[0]["lr"]=.00075
    assert active>=a.seconds and a.seconds>=7200
    restore(mods,best)
    full=evaluate(model,tok,eos,devrows);write(a.out/"dev_selected.json",full)
    del best;gc.collect()
    ex=export(a.bundle,a.candidate,mods)
    assert N.sha(a.bundle/"manifest.json")==original_sha
    report={"steps":step,"active_optimizer_seconds":active,"wall_seconds":time.monotonic()-started,"best_step":best_step,"best_dev_score":best_score,"dev_baseline":b,"dev_selected":summary(full),"export":ex,"loss":"answer CE + .1 verified N1 retention KL + .001 scale anchor; no external teacher","scale_range":"parent +/-25%; FP16 forward rounding; fixed codes and norms","parent_manifest_sha256":original_sha}
    write(a.out/"training.json",report);log("Q1_TRAIN_FINAL",report)
def legacy(a,model,tok,eos):
    old=read(a.source_report/"source_generation.json")
    items=[(x["id"],x["prompt"],x["expected"],32 if i<14 or x["expected"] is not None else 96 if i<27 else 128) for i,x in enumerate(old)]
    items.extend((i,p,e,32 if e is not None else 128) for i,p,e in N.FRESH)
    result=[]
    for i,p,e,cap in items:
        t,secs=N.generate(model,N.encode(tok,p),cap,eos);ans=tok.decode(t,skip_special_tokens=True)
        correct=None if e is None else bool(re.search(r"(?<!\w)"+re.escape(e.casefold())+r"(?!\w)",ans.casefold()))
        result.append({"id":i,"answer":ans,"tokens":t,"correct":correct,"seconds":secs})
    return result
def audit(a):
    mode=a.mode;bundle=a.candidate if mode.startswith("candidate") else a.bundle
    tok=AutoTokenizer.from_pretrained(bundle,local_files_only=True);eos=eos_list(bundle)
    if mode=="original":
        model=AutoModelForCausalLM.from_pretrained(N.MODEL,revision=N.REV,torch_dtype=torch.bfloat16).float().eval()
        k=None;info={"mode":"original"}
    else:
        model,k,info=N.load(bundle,bundle/"n1_kernel.so",mode=="candidate_native")
    rows=read(a.corpus/"audit.json");assert len(rows)==1000
    results=evaluate(model,tok,eos,rows)
    info.update({"mode":mode,"metrics":summary(results),"rows":results,"rss":N.rss()})
    if mode.startswith("candidate"):
        info["legacy"]=legacy(a,model,tok,eos)
        logits={}
        with torch.inference_mode():
            for x in subset(rows,24):
                ids=N.encode(tok,x["prompt"])
                h=model.model(input_ids=ids,use_cache=False).last_hidden_state
                logits[x["id"]]=model.lm_head(h).float().numpy().copy()
        np.savez(a.out/(mode+"_logits.npz"),**logits)
        info["kernel_calls"]=k.calls if k else {}
        info["head_calls"]=k.head_calls if k else 0
    info["tokens_per_second"]=sum(len(x["tokens"]) for x in results)/sum(x["seconds"] for x in results)
    write(a.out/(mode+".json"),info)
    log("Q1_AUDIT",{k:v for k,v in info.items() if k not in ("rows","legacy")})
def compare(a):
    tr=read(a.out/"training.json")
    p=read(a.out/"parent.json");o=read(a.out/"original.json");c=read(a.out/"candidate_reference.json");n=read(a.out/"candidate_native.json")
    old=read(a.source_report/"native.json")["rows"];assert len(old)==67
    assert [x["id"] for x in p["rows"]]==[x["id"] for x in c["rows"]]==[x["id"] for x in n["rows"]]
    exact=sum(x["tokens"]==y["tokens"] for x,y in zip(c["rows"],n["rows"]))
    lexact=sum(x["tokens"]==y["tokens"] for x,y in zip(c["legacy"],n["legacy"]))
    reg=[x["id"] for x,y in zip(old,n["legacy"]) if x["correct"] is True and y["correct"] is not True]
    kl=[];top=[]
    with np.load(a.out/"candidate_reference_logits.npz") as x,np.load(a.out/"candidate_native_logits.npz") as y:
        for key in x.files:
            u=torch.from_numpy(x[key]);v=torch.from_numpy(y[key]);la=u.log_softmax(-1);lb=v.log_softmax(-1)
            kl.append(float((la.exp()*(la-lb)).sum(-1).mean()));top.append(float((u.argmax(-1)==v.argmax(-1)).float().mean()))
    d={k:n["metrics"][k]["accuracy"]-p["metrics"][k]["accuracy"] for k in ("en","ru","all")}
    gate={"active_2h":tr["active_optimizer_seconds"]>=7200,"improved_dev":tr["best_step"]>0,"en_retention":d["en"]>=-.02,"ru_gain":d["ru"]>=.15,"overall_gain":d["all"]>=.05,"legacy_no_regression":not reg,"native_exact_audit":exact==1000,"native_exact_legacy":lexact==67,"native_kl":max(kl)<=1e-5,"no_dense_fp32":n["fp32_2d_parameters"]==0 and n["packed_matrices"]==210,"all_modes":set(n["kernel_calls"])=={"6","8","16","68"},"weight_budget":read(a.candidate/"manifest.json")["source_effective_bytes"]==162023108}
    report={"status":"pilot_only_not_full_quality_attestation","gates":gate,"pilot_numeric_gates_pass":all(gate.values()),"accepted":False,"reason":"human-rated open-text audit and same-suite native parent speed/RAM comparison still required","original":o["metrics"],"parent":p["metrics"],"candidate":n["metrics"],"deltas":d,"legacy_regressions":reg,"exact_audit":exact,"exact_legacy":lexact,"max_mean_kl":max(kl),"min_top1":min(top),"native_tok_s":n["tokens_per_second"],"native_rss":n["rss"],"training":tr}
    write(a.out/"Q1_FINAL.json",report);log("Q1_FINAL",report)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["train","parent","original","candidate_reference","candidate_native","compare"])
    for k in ["bundle","candidate","corpus","out","source-report"]:p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--seconds",type=int,default=7200);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    if a.mode=="train":train(a)
    elif a.mode=="compare":compare(a)
    else:audit(a)
