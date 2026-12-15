"""U3X: five additional hours, starting only from the selected U3 artifact. Sparse one-level INT4 index QAT, sequential scale calibration, targeted bilingual retention. No audit-based selection."""
import argparse, copy, gc, json, random, shutil, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer
import u1_native_runtime as R
import u1_vocab_quant as U
import u2r_resume as B
import q1_scale_training as Q
import q1_corpus as D
import c2_layerwise as C
torch.set_num_threads(2)
torch.manual_seed(20261215)
def read(p):return json.loads(p.read_text())
def write(p,x):C.write(p,x)
def log(tag,x):Q.log(tag,x)
def load(p):return R.load(p,p/"n1_kernel.so",False)[0]
def handle(p):
    m=read(p/"manifest.json");assert m["source_effective_bytes"]==121325284 and m["packed_vocab"]["bits"]==4
    with np.load(p/"packed_vocab.npz",allow_pickle=False) as z:return R.VocabHandle(z,m["packed_vocab"])
class Adaptive(B.Shared):
    def __init__(self,h,rows):
        super().__init__(h)
        self.register_buffer("rows",torch.as_tensor(rows,dtype=torch.long))
        init=self.lv[self.q[self.rows].long()]
        self.register_buffer("latent_base",init.clone())
        self.latent=nn.Parameter(init.clone())
    def hard(self):
        lv=self.levels()
        with torch.no_grad():
            idx=torch.bucketize(self.latent.contiguous(),((lv[1:]+lv[:-1])/2).detach())
            original=self.q[self.rows].long()
            idx=torch.maximum(torch.minimum(idx,original+1),original-1).clamp(0,15)
            moved=idx!=original
            # At most 16384 simultaneous index changes per stage, one level per index.
            if int(moved.sum())>16384:
                margin=(self.latent-self.latent_base).abs().masked_fill(~moved,-1).flatten()
                keep=torch.zeros_like(margin,dtype=torch.bool)
                keep[torch.topk(margin,16384,sorted=False).indices]=True
                idx=torch.where(keep.reshape_as(idx),idx,original)
        hard=lv[idx]
        return idx,hard+(self.latent-self.latent.detach())
    def weight(self):
        base=self.levels()[self.q.long()]
        if self.rows.numel():base=base.index_copy(0,self.rows,self.hard()[1])
        return (base*self.scales()[...,None]).reshape(self.shape)
    def gather(self,ids):
        # Shared exact quantized forward for both input and output.
        return F.embedding(ids,self.weight())
    def codes(self):
        q=self.q.clone()
        if self.rows.numel():q[self.rows]=self.hard()[0].to(torch.uint8)
        return q
    def constrain(self):
        with torch.no_grad():
            gap=(self.lv[1:]-self.lv[:-1]).min()
            self.latent.copy_(torch.maximum(torch.minimum(self.latent,self.latent_base+gap),self.latent_base-gap))
            self.latent.clamp_(float(self.lv[0]),float(self.lv[-1]))
    def anchor(self):
        return self.theta.tanh().square().mean()+self.delta.tanh().square().mean()+(self.latent-self.latent_base).square().mean()
def train_data(a,tok,eos):
    rows=read(a.corpus/"train.json")
    used={D.norm(x["prompt"]) for x in rows}
    # Additional original training-only wording; balanced bilingual and varied
    # instruction families, no audit examples. Tags/ranges unique to U3 train.
    for lang in ("en","ru"):
        for i in range(600):
            n=2100+i;v=12+i%71;w=1+i%9;name=["Lina","Mara","Tara"][i%3] if lang=="en" else ["Лина","Мара","Тара"][i%3]
            k=i%6
            if k==0:
                kind="writing";p=f"Create a short note containing {name}, the word garden and code {n}. Use two sentences." if lang=="en" else f"Составь короткую записку из двух предложений. Упомяни {name}, слово сад и код {n}."
                ans=f"{name} visited the garden. The code is {n}." if lang=="en" else f"{name} посетила сад. Код {n}.";need=[name,"garden" if lang=="en" else "сад",str(n)];rule="slots"
            elif k==1:
                kind="context";p=f"Order {n}: {name} has {v} notebooks and {w} pens. How many notebooks? Only the number." if lang=="en" else f"Заказ {n}: у {name} {v} тетрадей и {w} ручек. Сколько тетрадей? Одно число."
                ans=str(v);need=[ans];rule="number"
            elif k==2:
                kind="math";p=f"Task {n}. Subtract {w} from {v}. Return the integer only." if lang=="en" else f"Задача {n}. Из {v} вычти {w}. Напиши одно число."
                ans=str(v-w);need=[ans];rule="number"
            elif k==3:
                kind="logic";p=f"Case {n}: all tulips are flowers. Is a tulip a flower? Say yes or no." if lang=="en" else f"Случай {n}: все тюльпаны — цветы. Тюльпан является цветком? Ответь да или нет."
                ans="yes" if lang=="en" else "да";need=[ans];rule="exact"
            elif k==4:
                kind="format";p=f"Record {n}: output {w} then {v} separated by a comma, nothing else." if lang=="en" else f"Запись {n}: выведи {w}, затем {v} через запятую, без текста."
                ans=f"{w}, {v}";need=[ans];rule="pair"
            else:
                kind="dialogue";p=f"{name} offers a meeting at {w}:00, reference {n}. Thank them and accept." if lang=="en" else f"{name} предлагает встречу в {w}:00, код {n}. Поблагодари и подтверди."
                ans=f"Thank you, {name}. I will arrive at {w}:00." if lang=="en" else f"Спасибо, {name}. Я приду в {w}:00.";need=[name,"thank" if lang=="en" else "спасибо",f"{w}:00"];rule="slots"
            assert D.norm(p) not in used;used.add(D.norm(p))
            rows.append(D.row("u3train",lang,kind,i,p,ans,need,rule))
    pools={}
    for x in rows:pools.setdefault((x["lang"],x["kind"]),[]).append(Q.encode_train(tok,x,eos))
    replay=B.replay_rows(a,tok,eos)
    return pools,replay,rows
KIND=["writing","context","math","logic","dialogue","format"]
WEIGHTS=[30,25,10,10,10,10]
def sample(pools,replay,rng,step,eos):
    if step%20==0:return Q.batch_tensor(rng.sample(replay,2),eos[0]),"legacy"
    kind=rng.choices(KIND,weights=WEIGHTS,k=1)[0]
    return Q.batch_tensor([rng.choice(pools[(lang,kind)]) for lang in ("en","ru")],eos[0]),kind
def metrics(rows):return Q.summary(rows)
def quality_score(rows,bases):
    m=metrics(rows);n=len(rows)
    losses=[len(C.protected(b,rows)) for b in bases]
    # Balanced general capability; no legacy-only checkpoint selection.
    return (-(sum(losses)), min(m["en"]["accuracy"],m["ru"]["accuracy"]), m["all"]["accuracy"], m.get("writing",{}).get("accuracy",0)),losses
def body_mod(model,source,layerid):
    m=read(source/"manifest.json");l=next(x for x in m["layers"] if x["layer"]==layerid)
    layer=model.model.layers[layerid-1];mods={};orig={}
    with np.load(source/l["file"],allow_pickle=False) as z:
        for name,t in l["tensors"].items():
            h=R.Handle(z,name,t,l["bits"]);path=name.rsplit(".",1)[0]
            old=layer.get_submodule(path);new=Q.ScaleLinear(old.weight,h)
            orig[path]=old;layer.set_submodule(path,new);mods[(layerid,name)]=new
    return mods,orig,layer
def export(source,dest,s,mods,stage):
    rec=B.export(source,dest,s,mods,stage)
    p=dest/"packed_vocab.npz";m=read(dest/"manifest.json")
    with np.load(p,allow_pickle=False) as z:a={k:z[k] for k in z.files}
    before=p.stat().st_size
    q=s.codes().detach().cpu().numpy()
    packed=U.pack(q,4,s.g).reshape(a["packed"].shape)
    flips=int((s.codes()!=s.q).sum().item())
    a["packed"]=packed;np.savez(p,**a);assert p.stat().st_size==before
    m["files"][p.name]=R.sha(p)
    m["u3x"]={"parent_run":49565997485,"stage":stage,"changed_int4_indices":flips,"selected_rows":int(s.rows.numel()),"changed_scales":rec,"fixed_weight_budget":True}
    write(dest/"manifest.json",m)
    with np.load(p,allow_pickle=False) as z:h=R.VocabHandle(z,m["packed_vocab"])
    # Verify physical bits decode to the exact quantized training representation.
    assert torch.equal(h.dense(),s.weight().detach())
    return m["u3x"]
def state(s,mods,opt,step,active,rng):
    return {"theta":s.theta.detach().clone(),"delta":s.delta.detach().clone(),"latent":s.latent.detach().clone(),"body":Q.snapshot(mods),"optimizer":copy.deepcopy(opt.state_dict()),"step":step,"active_seconds":active,"rng":rng.getstate()}
def restore(s,mods,st):
    with torch.no_grad():
        s.theta.copy_(st["theta"]);s.delta.copy_(st["delta"]);s.latent.copy_(st["latent"])
    Q.restore(mods,st["body"])
def train_step(model,teacher,batch,opt,s,mods):
    with torch.no_grad():tz,labels=Q.target_logits(teacher,batch)
    opt.zero_grad(set_to_none=True)
    z,y=Q.target_logits(model,batch);assert torch.equal(labels,y)
    ce=F.cross_entropy(z,y);mask=tz.argmax(-1)==y
    kl=F.kl_div(z[mask].log_softmax(-1),tz[mask].softmax(-1),reduction="batchmean") if mask.any() else z.sum()*0
    anchor=s.anchor() if s.latent.requires_grad else z.sum()*0
    if mods:anchor=anchor+sum(m.anchor() for m in mods.values())/len(mods)
    loss=ce+2.5*kl+.02*anchor
    assert torch.isfinite(loss);loss.backward()
    pars=[p for g in opt.param_groups for p in g["params"]]
    torch.nn.utils.clip_grad_norm_(pars,1.);opt.step()
    if s.latent.requires_grad:s.constrain()
    return float(ce.detach()),float(kl.detach())
def sensitivity(a,tok,eos,pools,replay):
    model=load(a.parent);p=model.model.embed_tokens.weight
    assert p.data_ptr()==model.lm_head.weight.data_ptr()
    p.requires_grad_(True);rng=random.Random(310)
    stats=torch.zeros(p.shape[0]);freq=torch.zeros_like(stats)
    active=0.;step=0
    while active<a.seconds:
        t=time.monotonic();step+=1
        batch,kind=sample(pools,replay,rng,step,eos)
        z,y=Q.target_logits(model,batch);loss=F.cross_entropy(z,y)
        grad=torch.autograd.grad(loss,p)[0]
        stats+=grad.detach().abs().mean(1)
        freq+=torch.bincount(batch[0].flatten(),minlength=len(stats)).float()
        del grad,z,loss
        active+=time.monotonic()-t
        if step%100==0:log("U3X_SENS",{"step":step,"active_seconds":active})
    # Protect 128 most sensitive rows plus special tokens. Train high-sensitivity
    # remaining rows and frequently observed input rows, capped at 4096.
    ranked=torch.argsort(stats,descending=True).tolist()
    protected=set(ranked[:128])|set(tok.all_special_ids)
    selected=[]
    for i in ranked[128:3200]+torch.argsort(freq,descending=True).tolist():
        if i not in protected and i not in selected:selected.append(i)
        if len(selected)==1024:break
    assert len(selected)==1024
    write(a.out/"sensitivity.json",{"selected":selected,"protected":sorted(protected),"ranked_top256":ranked[:256],"steps":step,"active_seconds":active,"metric":"mean absolute gradient on verified train-only tasks"})
    write(a.out/"stages.json",[{"stage":"sensitivity","active_seconds":active,"steps":step,"budget_met":active>=a.seconds}])
    log("U3X_SENS_FINAL",{"active_seconds":active,"steps":step,"selected":len(selected),"protected":len(protected)})
def setup_models(a,tok,eos,source,selected):
    model=load(source);teacher1=load(a.q1);teacher2=load(a.u1)
    s=Adaptive(handle(source),selected);model.model.embed_tokens=B.Emb(s);model.lm_head=B.Head(s)
    dev=Q.subset(read(a.corpus/"dev.json"),192)
    base=[Q.evaluate(x,tok,eos,dev) for x in (teacher1,teacher2)]
    parent=load(a.parent);base.append(Q.evaluate(parent,tok,eos,dev));del parent;gc.collect()
    return model,teacher1,teacher2,s,dev,base
def optimize_vocab(a,tok,eos,pools,replay,source,selected,stages):
    model,t1,t2,s,dev,base=setup_models(a,tok,eos,source,selected)
    opt=torch.optim.Adam([{"params":[s.latent],"lr":.0006 if a.mode=="codes" else .0003},{"params":[s.theta],"lr":.00025},{"params":[s.delta],"lr":.00008}])
    rng=random.Random(313 if a.mode=="codes" else 317)
    rows=Q.evaluate(model,tok,eos,dev);before=rows;bestscore,_=quality_score(rows,base)
    best=state(s,{},opt,0,0,rng);bestmetrics=metrics(rows)
    export(source,a.out/"checkpoint",s,{},a.mode);torch.save(best,a.out/"optimizer.pt")
    active=0.;step=0;next_eval=1200.;trace=[]
    while active<a.seconds:
        t=time.monotonic();step+=1
        batch,kind=sample(pools,replay,rng,step,eos)
        ce,kl=train_step(model,t2 if kind=="writing" else t1,batch,opt,s,{})
        active+=time.monotonic()-t
        if step%50==0:log("U3X_TRAIN",{"mode":a.mode,"step":step,"active_seconds":active,"ce":ce,"kl":kl})
        if active>=next_eval or active>=a.seconds:
            rows=Q.evaluate(model,tok,eos,dev);score,lost=quality_score(rows,base)
            rec={"mode":a.mode,"step":step,"active_seconds":active,"score":score,"losses":lost,"dev":metrics(rows),"flips":int((s.codes()!=s.q).sum())}
            trace.append(rec);log("U3X_DEV",rec)
            if score>bestscore and not C.protected(before,rows) and not C.protected(base[-1],rows):
                bestscore=score;best=state(s,{},opt,step,active,rng);bestmetrics=metrics(rows)
                export(source,a.out/"checkpoint",s,{},a.mode);torch.save(best,a.out/"optimizer.pt")
            write(a.out/"trace.json",trace);next_eval+=1200.
    restore(s,{},best);rec=export(source,a.out/"bundle",s,{},a.mode);torch.save(best,a.out/"optimizer.pt")
    result={"stage":a.mode,"active_seconds":active,"steps":step,"best_step":best["step"],"dev":bestmetrics,"changes":rec,"budget_met":active>=a.seconds}
    stages.append(result);write(a.out/"stages.json",stages)
    log("U3X_STAGE_FINAL",result)
def body(a,tok,eos,pools,replay,source,stages):
    model,t1,t2,s,dev,base=setup_models(a,tok,eos,source,[])
    for p in s.parameters():p.requires_grad_(False)
    small=Q.subset(read(a.corpus/"dev.json"),48)
    base_small=[Q.evaluate(t,tok,eos,small) for t in (t1,t2)]
    parent=load(a.parent);base_small.append(Q.evaluate(parent,tok,eos,small));del parent;gc.collect()
    before=Q.evaluate(model,tok,eos,dev);initial_score,_=quality_score(before,base)
    current=Q.evaluate(model,tok,eos,small);accepted={};selected_opts={};records=[];total=0.
    rng=random.Random(319+a.part)
    order=[1,3,29,2,30]+[i for i in range(4,29)]
    ids=order[(a.part-1)*10:a.part*10]
    for layerid in ids:
        mods,orig,layer=body_mod(model,source,layerid)
        opt=torch.optim.Adam([m.theta for m in mods.values()],lr=.00025)
        active=0.;step=0
        while active<a.seconds/len(ids):
            t=time.monotonic();step+=1
            batch,kind=sample(pools,replay,rng,step,eos)
            train_step(model,t2 if kind=="writing" else t1,batch,opt,s,mods)
            active+=time.monotonic()-t
        total+=active
        after=Q.evaluate(model,tok,eos,small)
        old_score,_=quality_score(current,base_small);new_score,_=quality_score(after,base_small)
        passed=not C.protected(current,after) and new_score>old_score
        if passed:
            current=after
            for m in mods.values():m.theta.requires_grad_(False)
            accepted.update(mods);selected_opts[layerid]=copy.deepcopy(opt.state_dict())
        else:
            for path,old in orig.items():layer.set_submodule(path,old)
        rec={"layer":layerid,"steps":step,"active_seconds":active,"accepted":passed,"score":new_score}
        records.append(rec);log("U3X_LAYER",rec);write(a.out/"layers.json",records)
    after=Q.evaluate(model,tok,eos,dev);new_score,_=quality_score(after,base)
    rollback=bool(C.protected(before,after)) or bool(C.protected(base[-1],after)) or new_score<initial_score
    if rollback:
        shutil.copytree(source,a.out/"bundle");rec={"rolled_back":True};after=before
    else:rec=export(source,a.out/"bundle",s,accepted,"body"+str(a.part));torch.save(selected_opts,a.out/"body_optimizer.pt")
    result={"stage":"body"+str(a.part),"active_seconds":total,"steps":sum(x["steps"] for x in records),"layers":records,"accepted_layers":[] if rollback else sorted({k[0] for k in accepted}),"stage_rollback":rollback,"dev":metrics(after),"changes":rec,"budget_met":total>=a.seconds}
    stages.append(result);write(a.out/"stages.json",stages);log("U3X_STAGE_FINAL",result)
def select(a,tok,eos):
    dev=read(a.corpus/"dev.json");assert len(dev)==500
    t=time.monotonic()
    models={"Q1":a.q1,"U1":a.u1,"U2":a.u2,"U3":a.parent,"codes":a.code_candidate/"bundle","body":a.body_candidate/"bundle","recovery":a.previous/"bundle"}
    results={}
    for name,p in models.items():
        model=load(p);results[name]=Q.evaluate(model,tok,eos,dev);del model;gc.collect()
        log("U3X_SELECT_METRICS",{"name":name,"dev":metrics(results[name])})
    bases=[results["Q1"],results["U1"],results["U2"],results["U3"]]
    scores={name:quality_score(rows,bases)[0] for name,rows in results.items() if name not in ("Q1","U1","U2") and not C.protected(results["U3"],rows)}
    chosen=max(scores,key=scores.get)
    shutil.copytree(models[chosen],a.out/"bundle")
    elapsed=time.monotonic()-t
    stages=read(a.previous/"stages.json");stages.append({"stage":"selection","active_seconds":elapsed,"budget_target":a.seconds,"selected":chosen,"scores":scores})
    write(a.out/"stages.json",stages);write(a.out/"selection.json",{"selected":chosen,"scores":scores,"metrics":{k:metrics(v) for k,v in results.items()}})
    log("U3X_SELECTION",{"selected":chosen,"scores":scores,"active_seconds":elapsed})
def main(a):
    a.out.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(a.parent,local_files_only=True);eos=Q.eos_list(a.parent)
    if a.mode=="select":select(a,tok,eos);return
    if a.mode=="recovery":
        WEIGHTS[:]=[40,25,10,5,10,5]  # 5% historical replay separately
    pools,replay,rows=train_data(a,tok,eos)
    write(a.out/"train_manifest.json",{"rows":len(rows),"new_rows":1200,"prompt_sha256":__import__("hashlib").sha256("\n".join(D.norm(x["prompt"]) for x in rows).encode()).hexdigest()})
    if a.mode=="sensitivity":sensitivity(a,tok,eos,pools,replay);return
    stages=read(a.previous/"stages.json")
    source=a.parent if a.mode=="codes" else a.previous/"bundle"
    selected=read(a.sensitivity/"sensitivity.json")["selected"]
    if a.mode=="body":body(a,tok,eos,pools,replay,source,stages)
    else:optimize_vocab(a,tok,eos,pools,replay,source,selected,stages)
    if (a.out/"checkpoint").exists():shutil.rmtree(a.out/"checkpoint")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("q1","q1-report","u1","u2","parent","source-report","corpus","out","previous","sensitivity","code-candidate","body-candidate"):p.add_argument("--"+x,type=Path,required=x in ("q1","q1-report","u1","u2","parent","source-report","corpus","out"))
    p.add_argument("--mode",required=True,choices=["sensitivity","codes","body","recovery","select"]);p.add_argument("--seconds",type=float,required=True);p.add_argument("--part",type=int,default=1)
    main(p.parse_args())
