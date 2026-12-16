"""U4 fixed-budget micro-QAT and retention. Development-only selection."""
import argparse,copy,gc,json,random,shutil,time,subprocess
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
import u3x_train as T
import u4_native_runtime as R
import q1_scale_training as Q
import q1_corpus as D
import c2_layerwise as C
from torch.nn import functional as F
T.R=R;T.B.R=R
torch.set_num_threads(2)
def read(p):return json.loads(p.read_text())
def write(p,x):C.write(p,x)
def log(tag,x):Q.log(tag,x)
def load(p):return R.load(p,p/"n1_kernel.so",False)[0]
def export(source,dest,s,stage):
    if dest.exists():shutil.rmtree(dest)
    shutil.copytree(source,dest)
    m=read(dest/"manifest.json");p=dest/"packed_vocab.npz"
    with np.load(p,allow_pickle=False) as z:a={k:z[k] for k in z.files}
    before=p.stat().st_size
    sc=s.scales().detach().half().numpy().reshape(a["scale"].shape)
    lv=s.levels().detach().half().numpy().reshape(a["levels"].shape)
    q=s.codes().detach().cpu().numpy()
    packed=T.U.pack(q,4,s.g).reshape(a["packed"].shape)
    rec={"changed_indices":int((s.codes()!=s.q).sum()),"changed_scales":int(np.count_nonzero(a["scale"]!=sc)),"changed_levels":int(np.count_nonzero(a["levels"]!=lv))}
    a.update(packed=packed,scale=sc,levels=lv);np.savez(p,**a);assert p.stat().st_size==before
    m["files"][p.name]=R.sha(p);m["u4_vocab"]={"stage":stage,**rec};write(dest/"manifest.json",m)
    with np.load(p,allow_pickle=False) as z:h=R.VocabHandle(z,m["packed_vocab"])
    assert torch.equal(h.dense(),s.weight().detach())
    return rec
class Sparse(T.Adaptive):
    def __init__(self,h,rows,cap):
        super().__init__(h,rows);self.cap=cap
    def hard(self):
        lv=self.levels()
        with torch.no_grad():
            idx=torch.bucketize(self.latent.contiguous(),((lv[1:]+lv[:-1])/2).detach())
            original=self.q[self.rows].long()
            idx=torch.maximum(torch.minimum(idx,original+1),original-1).clamp(0,15)
            moved=idx!=original
            if int(moved.sum())>self.cap:
                margin=(self.latent-self.latent_base).abs().masked_fill(~moved,-1).flatten()
                keep=torch.zeros_like(margin,dtype=torch.bool)
                keep[torch.topk(margin,self.cap,sorted=False).indices]=True
                idx=torch.where(keep.reshape_as(idx),idx,original)
        return idx,lv[idx]+(self.latent-self.latent.detach())
def corpus(a,tok,eos):
    pools,replay,rows=T.train_data(a,tok,eos)
    used={D.norm(x["prompt"]) for x in rows}
    # 8,800 additional examples, disjoint wording from frozen splits.
    # Multiple operations, variable records, balanced true/false and language.
    for lang in ("en","ru"):
        for i in range(4400):
            tag=31000+i;v=20+i%79;w=1+i%19;kind=T.KIND[i%6]
            name=["Rina","Nadia","Olga","Eva"][i%4] if lang=="en" else ["Рина","Надя","Ольга","Ева"][i%4]
            obj=["key","map","letter","ticket"][(i//6)%4] if lang=="en" else ["ключ","карта","письмо","билет"][(i//6)%4]
            if kind=="writing":
                p=f"Note {tag}: compose two short sentences containing {name}, {obj}, and the number {v}." if lang=="en" else f"Запись {tag}: составь два коротких предложения со словами {name}, {obj} и числом {v}."
                ans=f"{name} found a {obj}. The number is {v}." if lang=="en" else f"{name} увидела предмет «{obj}». Номер {v}.";need=[name,obj,str(v)];rule="slots"
            elif kind=="context":
                ans=str(w if i//6%2 else v)
                p=f"Record {tag}: shelf A holds {v} books; shelf B holds {w}. Give only the count on shelf {'B' if i//6%2 else 'A'}." if lang=="en" else f"Запись {tag}: на полке А {v} книг, на полке Б {w}. Укажи только число книг на полке {'Б' if i//6%2 else 'А'}."
                need=[ans];rule="number"
            elif kind=="math":
                op=i//6%3;ans=str([v+w,v-w,v*w][op]);sign=["+","-","×"][op]
                p=f"Exercise {tag}: {v} {sign} {w}. Output only the integer." if lang=="en" else f"Пример {tag}: {v} {sign} {w}. Ответь одним целым числом."
                need=[ans];rule="number"
            elif kind=="logic":
                yes=i//6%2==0;ans=("yes" if yes else "no") if lang=="en" else ("да" if yes else "нет")
                p=f"Case {tag}: is {v if yes else w} greater than {w if yes else v}? Answer yes or no." if lang=="en" else f"Случай {tag}: число {v if yes else w} больше числа {w if yes else v}? Ответь да или нет."
                need=[ans];rule="exact"
            elif kind=="format":
                ans=f"{w}, {v}";p=f"Entry {tag}: print {w} followed by {v}, comma-separated, no other text." if lang=="en" else f"Строка {tag}: напиши {w}, затем {v}, через запятую, без другого текста."
                need=[ans];rule="pair"
            else:
                h=1+i%12;p=f"Message {tag}: {name} invites you at {h}:00. Thank them and confirm." if lang=="en" else f"Сообщение {tag}: {name} приглашает тебя в {h}:00. Поблагодари и подтверди."
                ans=f"Thank you, {name}. I will arrive at {h}:00." if lang=="en" else f"Спасибо, {name}. Я приду в {h}:00."
                need=[name,"thank" if lang=="en" else "спасибо",f"{h}:00"];rule="slots"
            assert D.norm(p) not in used;used.add(D.norm(p))
            x=D.row("u4train",lang,kind,i,p,ans,need,rule);rows.append(x)
            pools[(lang,kind)].append(Q.encode_train(tok,x,eos))
    assert len(rows)==15000
    assert not used.intersection(D.norm(x["prompt"]) for split in ("dev","audit") for x in read(a.corpus/(split+".json")))
    write(a.out/"train_manifest.json",{"count":len(rows),"new":8800,"languages":{"en":7500,"ru":7500},"source":"original synthetic templates; not general natural language corpus"})
    return pools,replay,rows
def compile_lib(bundle,out,fast=False):
    subprocess.run(["gcc","-O3","-march=native","-ffp-contract=off","-fopenmp","-shared","-fPIC"]+(["-DU4_FAST_HEAD"] if fast else [])+[str(bundle/"n1_packed_kernel.c"),"-o",str(out)],check=True)
def diagnose(a,tok,eos,pools,replay):
    t=time.monotonic();bench=[]
    dev=Q.subset(read(a.corpus/"dev.json"),24)
    for name,p in (("U3",a.u3),("U3X",a.parent)):
        lib=a.out/(name+".so");compile_lib(p,lib)
        model,k,info=R.load(p,lib,True);rr=Q.evaluate(model,tok,eos,dev)
        rec={"model":name,"tok_s":sum(len(r["tokens"]) for r in rr)/sum(r["seconds"] for r in rr),"rss":R.rss(),"info":info}
        bench.append(rec);del model,k;gc.collect()
    elapsed=time.monotonic()-t
    write(a.out/"matched_cpu.json",{"cpu":Path("/proc/cpuinfo").read_text().split("model name",1)[1].splitlines()[0],"bench":bench,"seconds":elapsed})
    log("U4_MATCHED_CPU",bench)
    a.seconds=max(1.,a.seconds-elapsed)
    T.sensitivity(a,tok,eos,pools,replay)
    stages=read(a.out/"stages.json");stages[0]["active_seconds"]+=elapsed;stages[0]["benchmark_seconds"]=elapsed
    write(a.out/"stages.json",stages)
def score(rows,base):
    m=Q.summary(rows);loss=[len(C.protected(x,rows)) for x in base]
    return (-sum(loss),m["all"]["accuracy"],min(m["en"]["accuracy"],m["ru"]["accuracy"]),m["context"]["accuracy"],m["writing"]["accuracy"])
def optimize(a,tok,eos,pools,replay):
    source=a.parent if a.mode=="micro" else a.previous/"bundle"
    model=load(source);t1=load(a.q1);t2=load(a.u1);t3=load(a.u3)
    dev=Q.subset(read(a.corpus/"dev.json"),192)
    base=[Q.evaluate(x,tok,eos,dev) for x in (t1,t2,t3)]
    pmodel=load(a.parent);parentdev=Q.evaluate(pmodel,tok,eos,dev);del pmodel;gc.collect()
    selected=read(a.sensitivity/"sensitivity.json")["selected"]
    cap,lr=[(4096,.0001),(8192,.0002),(16384,.0003),(32768,.0006)][a.trial-1] if a.mode=="micro" else (8192,.0002)
    h=T.handle(source) if read(source/"manifest.json")["source_effective_bytes"]==121325284 else vocab_handle(source)
    s=Sparse(h,selected,cap);model.model.embed_tokens=T.B.Emb(s);model.lm_head=T.B.Head(s)
    opt=torch.optim.Adam([{"params":[s.latent],"lr":lr},{"params":[s.theta],"lr":.00018},{"params":[s.delta],"lr":.00006}])
    rng=random.Random(440+a.trial+100*a.part)
    before=Q.evaluate(model,tok,eos,dev);base.append(parentdev);bestscore=score(before,base);best=T.state(s,{},opt,0,0,rng);bestmetrics=Q.summary(before)
    export(source,a.out/"checkpoint",s,a.mode);torch.save(best,a.out/"optimizer.pt")
    active=0.;step=0;next_eval=900.;trace=[]
    T.WEIGHTS[:]=[25,30,15,10,10,5]
    while active<a.seconds:
        t=time.monotonic();step+=1
        batch,kind=T.sample(pools,replay,rng,step,eos)
        teacher=t2 if kind=="writing" else t3 if kind=="context" else t1
        ce,kl=T.train_step(model,teacher,batch,opt,s,{})
        active+=time.monotonic()-t
        if step%50==0:log("U4_TRAIN",{"step":step,"mode":a.mode,"active_seconds":active,"ce":ce,"kl":kl})
        if active>=next_eval or active>=a.seconds:
            rows=Q.evaluate(model,tok,eos,dev);sc=score(rows,base)
            lost=C.protected(before,rows)+C.protected(parentdev,rows)
            rec={"mode":a.mode,"step":step,"active_seconds":active,"score":sc,"dev":Q.summary(rows),"lost":len(set(lost)),"flips":int((s.codes()!=s.q).sum())}
            trace.append(rec);log("U4_DEV",rec);write(a.out/"trace.json",trace)
            if sc>bestscore and not lost:
                bestscore=sc;best=T.state(s,{},opt,step,active,rng);bestmetrics=Q.summary(rows)
                export(source,a.out/"checkpoint",s,a.mode);torch.save(best,a.out/"optimizer.pt")
            next_eval+=900.
    T.restore(s,{},best);changes=export(source,a.out/"bundle",s,a.mode);torch.save(best,a.out/"optimizer.pt")
    rec={"stage":a.mode+str(a.trial if a.mode=="micro" else a.part),"active_seconds":active,"steps":step,"best_step":best["step"],"cap":cap,"lr":lr,"changes":changes,"dev":bestmetrics}
    stages=[] if a.mode=="micro" else read(a.previous/"stages.json")
    stages.append(rec);write(a.out/"stages.json",stages);log("U4_STAGE_FINAL",rec);shutil.rmtree(a.out/"checkpoint")
def vocab_handle(p):
    m=read(p/"manifest.json")
    with np.load(p/"packed_vocab.npz",allow_pickle=False) as z:return R.VocabHandle(z,m["packed_vocab"])
def select(a,tok,eos):
    dev=read(a.corpus/"dev.json");assert len(dev)==500
    models={"parent":a.parent,**{f"micro{i}":p/"bundle" for i,p in enumerate(a.candidates,1)}}
    base=[]
    for p in (a.q1,a.u1,a.u3,a.parent):
        model=load(p);base.append(Q.evaluate(model,tok,eos,dev));del model;gc.collect()
    results={};scores={}
    for name,p in models.items():
        model=load(p);rr=Q.evaluate(model,tok,eos,dev);del model;gc.collect()
        results[name]=Q.summary(rr)
        if not C.protected(base[-1],rr):scores[name]=score(rr,base)
    chosen=max(scores,key=scores.get);shutil.copytree(models[chosen],a.out/"bundle")
    stages=read(a.sensitivity/"stages.json")
    for p in a.candidates:stages+=read(p/"stages.json")
    write(a.out/"stages.json",stages);write(a.out/"selection.json",{"selected":chosen,"scores":scores,"metrics":results})
    log("U4_SELECTION",{"selected":chosen,"scores":scores,"metrics":results})
def main(a):
    a.out.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(a.parent,local_files_only=True);eos=Q.eos_list(a.parent)
    if a.mode=="select":select(a,tok,eos);return
    pools,replay,rows=corpus(a,tok,eos)
    if a.mode=="diagnose":diagnose(a,tok,eos,pools,replay)
    else:optimize(a,tok,eos,pools,replay)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("q1","q1-report","u1","u3","parent","source-report","corpus","out","previous","sensitivity"):p.add_argument("--"+x,type=Path,required=x not in ("previous","sensitivity"))
    p.add_argument("--candidates",type=Path,nargs="+");p.add_argument("--mode",required=True,choices=["diagnose","micro","select","recovery","calibrate"]);p.add_argument("--seconds",type=float,required=True);p.add_argument("--trial",type=int,default=1);p.add_argument("--part",type=int,default=1)
    main(p.parse_args())
