"""QMoE2 R3: INT4 only for R2C calibrated L10/L27/L29; strict cumulative rollback."""
import hashlib, json, os, re, time, sys, shutil
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REV = "02e84e7cc564d9c3ca090f978a4da4698ccaac29"
OUT = Path("qmoe2-r3-int4")
OUT.mkdir(exist_ok=True)
torch.set_num_threads(2)
torch.manual_seed(0)
# English primary (model card); Russian explicitly diagnostic.
PROBES = [
 ("en_math","What is 7 + 5? Answer with just the number.","12"),
 ("en_capital","What is the capital of France? Give only the city name.","Paris"),
 ("en_color","What color is a ripe banana? Answer with one word.","yellow"),
 ("en_week","How many days are in a week? Answer with one number.","7"),
 ("en_animal","Which animal says meow? Answer with one word.","cat"),
 ("en_math2","What is 3 times 4? Answer with just the number.","12"),
 ("en_explain","Explain in two short sentences why plants need sunlight.",None),
 ("en_story","Write two short sentences about a dog finding its way home.",None),
 ("en_rewrite","Rewrite politely: Give me the book.",None),
 ("en_instruction","List three fruits, separated by commas.",None),
 ("ru_math","Сколько будет 7 + 5? Ответь только числом.","12"),
 ("ru_capital","Назови столицу Франции одним словом.","Париж"),
 ("ru_explain","Объясни простыми словами, зачем растениям нужен свет.",None),
 ("ru_story","Напиши два предложения о собаке, которая нашла дорогу домой.",None),
]
REFS = [
 "Water freezes at zero degrees Celsius under standard atmospheric pressure.",
 "A library is a place where people can borrow books and read quietly.",
 "The child opened the window and saw birds in the garden.",
 "Дети вернулись домой после прогулки в парке.",
]
def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)
def json_digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def match_answer(s, expected):
    return bool(re.search(r"(?<!\w)" + re.escape(expected.casefold()) + r"(?!\w)", s.casefold()))
def clean(s):
    return " ".join(s.casefold().split())
def encode(prompt):
    return tok.apply_chat_template([{"role":"user","content":prompt}], tokenize=True, add_generation_prompt=True, return_tensors="pt")
@torch.inference_mode()
def generate():
    results = []
    for key,prompt,expected in PROBES:
        ids = encode(prompt)
        y = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
             max_new_tokens=32, pad_token_id=tok.eos_token_id, use_cache=True)
        suffix = y[0,ids.shape[1]:]
        ans = tok.decode(suffix, skip_special_tokens=True)
        results.append({"id":key,"prompt":prompt,"answer":ans,"tokens":suffix.tolist(),
                        "expected":expected,"correct":None if expected is None else match_answer(ans,expected)})
    return results
@torch.inference_mode()
def logits_for(inputs):
    return [model(x).logits[0,:-1].float().cpu() for x in inputs]
def compare(base, cand, seqs):
    kls=[]; matches=0; positions=0; base_nll=0.; new_nll=0.
    for a,b,ids in zip(base,cand,seqs):
        la=a.log_softmax(-1); lb=b.log_softmax(-1)
        kls.append(float((la.exp()*(la-lb)).sum(-1).mean()))
        matches += int((a.argmax(-1)==b.argmax(-1)).sum())
        positions += a.shape[0]
        labels=ids[0,1:].view(-1,1)
        base_nll -= float(la.gather(1,labels).sum())
        new_nll -= float(lb.gather(1,labels).sum())
    return {"mean_kl":sum(kls)/len(kls),"max_sequence_mean_kl":max(kls),
            "top1_agreement":matches/positions,"delta_nll":(new_nll-base_nll)/positions}
def layer_hashes():
    return [hashlib.sha256("".join(digest(p) for p in l.parameters()).encode()).hexdigest() for l in model.model.layers]
def counts(rows):
    return {lang:{"correct":sum(x["correct"] is True for x in rows if x["id"].startswith(lang)),
                  "total":sum(x["correct"] is not None for x in rows if x["id"].startswith(lang))}
            for lang in ("en","ru")}



TARGETS=[10,27,29]
SRC=Path(sys.argv[1])
prior=json.loads((SRC/"report.json").read_text())
assert prior["complete"] and prior["accepted_layers"]==TARGETS
assert prior["model"]==MODEL and prior["revision"]==REV
tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=torch.float32).eval()
for p in model.parameters():p.requires_grad_(False)
n=sum(p.numel() for p in model.parameters())
assert n==134515008
assert model.model.embed_tokens.weight.data_ptr()==model.lm_head.weight.data_ptr()
TRAIN=[
"The baker mixed flour and water, kneaded the dough and waited for it to rise before putting it into the oven.",
"Earth orbits the Sun approximately once every year. The changing seasons depend on the tilt of Earth's axis.",
"When a person learns a musical instrument, regular practice helps develop coordination and confidence.",
"A train travels along tracks and stops at stations where passengers can board or leave.",
"During a storm, strong winds may damage trees and buildings. People should seek shelter indoors.",
"The gardener planted seeds in moist soil and watered them regularly until small green shoots appeared.",
"Дождь закончился, и на улицах города снова появились прохожие. В парке пели птицы.",
"Сначала нужно прочитать условия задания, затем последовательно выполнить необходимые действия."
]
DEV=[
"A microscope helps scientists observe objects that are too small to see with the naked eye.",
"The river flows through a valley before reaching the sea, carrying sediment along the way.",
"Reading a little every day is one way to develop vocabulary and improve comprehension.",
"At the market she bought bread, cheese and a bag of fresh oranges for her family.",
"An electric motor converts electrical energy into mechanical motion.",
"Зимой температура воздуха часто опускается ниже нуля, а весной становится теплее."
]
TEST=[
"Bees collect nectar from flowers and help pollinate plants as they move from one flower to another.",
"The old clock stopped working, so its owner took it to a repair shop.",
"To save a document, choose a filename and select a folder where it can be found again.",
"A bicycle has two wheels, a frame, pedals and handlebars that allow the rider to steer.",
"Sound travels through air as vibrations, which the human ear can detect.",
"Вечером семья собралась за столом и обсудила планы на следующий день.",
"В библиотеке можно найти книги по истории, литературе и естественным наукам.",
"After finishing the experiment, the researcher wrote down the observations and checked the measurements."
]
HOLD=[
("en_h1","What is 9 plus 6? Answer with the number only.","15"),
("en_h2","What is the capital of Italy? Give only the city name.","Rome"),
("en_h3","How many legs does a spider have? Answer with a number.","8"),
("en_h4","What gas do humans need to breathe to survive? Answer in one word.","oxygen"),
("en_h5","What is the opposite of hot? Answer with one word.","cold"),
("en_h6","How many months are in one year? Answer with a number.","12"),
("en_h7","Explain in two short sentences why a shadow forms.",None),
("en_h8","Write a short three-sentence story about a lost umbrella that is found again.",None),
("en_h9","List three useful ways to keep a room tidy.",None),
("en_h10","Rewrite this politely: Close the door now.",None),
("ru_h1","Сколько будет девять плюс шесть? Ответь числом.","15"),
("ru_h2","Назови столицу Италии одним словом.","Рим"),
("ru_h3","Объясни двумя предложениями, почему появляется тень.",None)]
def text_ids(items):return [tok(t,return_tensors="pt").input_ids for t in items]
tr,dev,test,refs=map(text_ids,(TRAIN,DEV,TEST,REFS))
teacher_train=logits_for(tr);teacher_dev=logits_for(dev);teacher_test=logits_for(test);teacher_refs=logits_for(refs)
train_lp=[x.log_softmax(-1).clone() for x in teacher_train]
train_prob=[x.exp() for x in train_lp]
@torch.inference_mode()
def hold_generate():
    out=[]
    for key,prompt,expected in HOLD:
        ids=encode(prompt)
        y=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=96 if expected is None else 32,pad_token_id=tok.eos_token_id,use_cache=True)
        suffix=y[0,ids.shape[1]:]
        ans=tok.decode(suffix,skip_special_tokens=True)
        out.append({"id":key,"prompt":prompt,"answer":ans,"expected":expected,"correct":None if expected is None else match_answer(ans,expected),"tokens":suffix.tolist(),"eos":int(suffix[-1])==tok.eos_token_id})
    return out

# Previously held-out prompts are now regression tests; new data are reserved for the final audit.
FRESH_TEXTS=[
"A compass points approximately north because its needle aligns with Earth's magnetic field.",
"The carpenter measured the wooden board twice before cutting it to the required length.",
"Different species of birds migrate at different times of year in search of food and suitable weather.",
"The doctor explained that regular exercise and sufficient sleep can support general health.",
"A glass of water left in a warm room slowly loses water through evaporation.",
"На берегу озера стоял небольшой дом, окружённый высокими деревьями."
]
FRESH=[
("en_f1","What is 8 plus 7? Answer with a number.","15"),
("en_f2","What is the capital of Germany?","Berlin"),
("en_f3","How many hours are in one day?","24"),
("en_f4","Which planet do humans live on?","Earth"),
("en_f5","What is the opposite of empty?","full"),
("en_f6","What do bees make from nectar?","honey"),
("en_f7","Explain in two simple sentences why a wet towel dries in the sun.",None),
("en_f8","Write a three-sentence story about a child who returns a lost book to its owner.",None),
("en_f9","List three different ways to save water at home.",None),
("en_f10","Rewrite politely: Give me your pen.",None),
("ru_f1","Сколько часов в сутках? Ответь числом.","24"),
("ru_f2","Объясни, почему мокрое полотенце высыхает на солнце.",None)]
fresh_ids=text_ids(FRESH_TEXTS)
teacher_fresh=logits_for(fresh_ids)
@torch.inference_mode()
def fresh_generate():
    out=[]
    for key,prompt,expected in FRESH:
        ids=encode(prompt)
        y=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=128 if expected is None else 32,pad_token_id=tok.eos_token_id,use_cache=True)
        suffix=y[0,ids.shape[1]:]
        ans=tok.decode(suffix,skip_special_tokens=True)
        out.append({"id":key,"prompt":prompt,"answer":ans,"expected":expected,"correct":None if expected is None else match_answer(ans,expected),"tokens":suffix.tolist(),"eos":int(suffix[-1])==tok.eos_token_id})
    return out
base_short=generate();base_hold=hold_generate();base_fresh=fresh_generate()
def unpack6(packed,shape):
    a,b,c=packed.reshape(-1,3).T
    u=np.stack((a&63,((a>>6)|(b<<2))&63,((b>>4)|(c<<4))&63,c>>2),axis=1)
    return (u.astype(np.int16)-31).astype(np.int8).reshape(shape)
manifest={int(m["layer"]):dict(m) for m in prior["manifest"]}
with torch.no_grad():
    for i,m in manifest.items():
        path=SRC/m["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==m["sha256"]
        shutil.copyfile(path,OUT/path.name)
        with np.load(path,allow_pickle=False) as packed:
            for name,p in model.model.layers[i-1].named_parameters():
                if p.ndim!=2:continue
                q=torch.from_numpy(unpack6(packed[name+".packed"],m["tensors"][name]["q_shape"]) if m["bits"]==6 else packed[name+".q"]).float()
                sc=torch.from_numpy(packed[name+".scale"]).float()
                p.copy_((q*sc.unsqueeze(-1)).reshape(p.shape[0],-1)[:,:p.shape[1]])
assert layer_hashes()==prior["final_layer_sha256"]

r2c_hash=layer_hashes()
r2c_short=generate();r2c_hold=hold_generate();r2c_fresh=fresh_generate()
assert r2c_short==prior["final_short"] and r2c_hold==prior["final_holdout_generation"]
def metrics():
    return {"legacy":compare(teacher_refs,logits_for(refs),refs),"dev":compare(teacher_dev,logits_for(dev),dev)}
def audit():
    return {"previous_test":compare(teacher_test,logits_for(test),test),"fresh":compare(teacher_fresh,logits_for(fresh_ids),fresh_ids)}
def volume():return 2*n-sum(m["dense_bytes"]-m["bytes"] for m in manifest.values())
assert volume()==prior["effective_mixed_weight_bytes"]
def pack4(q):
    u=(q.astype(np.int16)+7).astype(np.uint8).reshape(-1,2)
    return u[:,0]|(u[:,1]<<4)
def unpack4(p,shape):
    return (np.stack((p&15,p>>4),axis=1).astype(np.int16)-7).astype(np.int8).reshape(shape)
def quantize4(w):
    rows,cols=w.shape;group=64
    v=torch.nn.functional.pad(w,(0,(-cols)%group)).reshape(rows,-1,group)
    sc=(v.abs().amax(-1)/7).clamp_min(1e-8).half().clamp_min(torch.finfo(torch.float16).tiny)
    q=(v/sc.float().unsqueeze(-1)).round().clamp(-7,7).to(torch.int8).numpy()
    packed=pack4(q)
    assert packed.nbytes*2==q.nbytes and np.array_equal(unpack4(packed,q.shape),q)
    return packed,sc.numpy(),list(q.shape)
before=metrics();before_audit=audit()
report={"model":MODEL,"revision":REV,"parameters_unique":n,"source_run":48968001721,"source_artifact":16613943675,"r2c_verified":True,
 "method":"INT4 group64 signed symmetric fixed codes, FP16 scales, scale-only teacher KL calibration, 16 steps; quantize calibrated R2C matrices",
 "targets":TARGETS,"r2c_metrics":before,"r2c_audit":before_audit,"base_fresh_generation":base_fresh,"r2c_fresh_generation":r2c_fresh,"steps":[],"complete":False}
def checkpoint():
    report["manifest"]=list(manifest.values())
    report["effective_mixed_weight_bytes"]=volume()
    report["effective_mixed_bpp"]=8*volume()/n
    report["final_layer_sha256"]=layer_hashes()
    report["accepted_int4"]=[m["layer"] for m in manifest.values() if m["bits"]==4]
    save_json(OUT/"report.json",report)
checkpoint()
print("R2C_BEFORE",json.dumps({"metrics":before,"audit":before_audit,"short":counts(r2c_short),"regression":counts(r2c_hold),"fresh":counts(r2c_fresh),"bpp":report["effective_mixed_bpp"]}),flush=True)
last_short=r2c_short;last_hold=r2c_hold
for i in TARGETS:
    start=time.monotonic()
    layer=model.model.layers[i-1]; m=manifest[i]
    orig_hash=layer_hashes()
    old={name:p.detach().clone() for name,p in layer.named_parameters() if p.ndim==2}
    arrays={};desc={};states=[]
    for name,p in layer.named_parameters():
        if p.ndim!=2:continue
        mod=layer.get_submodule(name.rsplit(".",1)[0])
        assert isinstance(mod,torch.nn.Linear)
        packed,sc,qs=quantize4(old[name])
        arrays[name+".packed"]=packed
        arrays[name+".scale"]=sc
        desc[name]={"shape":list(p.shape),"q_shape":qs,"group":64,"packing":"signed_offset7_2x4_le","scale_dtype":"float16"}
        q=torch.from_numpy(unpack4(packed,qs)).float()
        sc=torch.from_numpy(sc.copy()).float()
        theta=torch.nn.Parameter(torch.zeros_like(sc))
        states.append((name,p,mod,mod.forward,q,sc,theta))
    def scale(s):
        return s[5]*(1+0.12*torch.tanh(s[6]))
    def fake_scale(s):
        x=scale(s)
        return x+(x.half().float()-x).detach()
    def attach():
        for state in states:
            name,p,mod,forward,q,sc,theta=state
            def patched(x,s=state):
                w=(s[4]*fake_scale(s).unsqueeze(-1)).reshape(s[1].shape[0],-1)[:,:s[1].shape[1]]
                return torch.nn.functional.linear(x,w,s[2].bias)
            mod.forward=patched
    def detach():
        for state in states:state[2].forward=state[3]
    def materialize():
        with torch.no_grad():
            for st in states:
                p=st[1]
                p.copy_((st[4]*scale(st).half().float().unsqueeze(-1)).reshape(p.shape[0],-1)[:,:p.shape[1]])

    materialize()
    raw_metrics=metrics()
    raw_short=generate();raw_hold=hold_generate()
    optimizer=torch.optim.Adam([x[6] for x in states],lr=0.025)
    candidates=[{"step":0,"metrics":raw_metrics,"theta":[x[6].detach().clone() for x in states]}]
    history=[]
    for step in range(1,17):
        attach()
        optimizer.zero_grad(set_to_none=True)
        j=(step-1)%len(tr)
        lp=model(tr[j],use_cache=False).logits[0,:-1].float().log_softmax(-1)
        loss=(train_prob[j]*(train_lp[j]-lp)).sum(-1).mean()
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([x[6] for x in states],1.0)
        optimizer.step()
        detach()
        if step in (4,8,12,16):
            materialize()
            val=metrics()
            history.append({"step":step,"train_kl":float(loss.detach()),"metrics":val})
            candidates.append({"step":step,"metrics":val,"theta":[x[6].detach().clone() for x in states]})
    # Evaluate raw and best calibrated candidate, not fresh audit prompts.
    best=min(candidates[1:],key=lambda x:x["metrics"]["dev"]["mean_kl"])
    def evaluate(c):
        with torch.no_grad():
            for st,t in zip(states,c["theta"]):st[6].copy_(t)
        materialize()
        short=raw_short if c["step"]==0 else generate()
        hold=raw_hold if c["step"]==0 else hold_generate()
        losses=sorted({a["id"] for ref,now in [(base_short,short),(r2c_short,short),(last_short,short),(base_hold,hold),(r2c_hold,hold),(last_hold,hold)] for a,b in zip(ref,now) if a["correct"] is True and b["correct"] is not True})
        en=[(a,b) for a,b in zip(base_short,short) if a["id"].startswith("en")]
        exact=sum(clean(a["answer"])==clean(b["answer"]) for a,b in en)/len(en)
        l=c["metrics"]["legacy"];d=c["metrics"]["dev"]
        ok=(not losses and exact>=.70 and l["mean_kl"]<=.02 and l["max_sequence_mean_kl"]<=.10 and l["top1_agreement"]>=.90 and l["delta_nll"]<=.05 and d["mean_kl"]<=.02 and d["top1_agreement"]>=.90 and d["delta_nll"]<=.05 and all(x["answer"].strip() for x in short+hold))
        return {"step":c["step"],"metrics":c["metrics"],"regressions":losses,"english_exact":exact,"short_counts":counts(short),"regression_counts":counts(hold),"pass":ok,"short":short,"hold":hold}
    raw=evaluate(candidates[0]);cal=evaluate(best)
    eligible=[(raw,candidates[0]),(cal,best)]
    eligible=[x for x in eligible if x[0]["pass"]]
    accepted=bool(eligible)
    row={"layer":i,"accepted":accepted,"raw":raw,"calibrated":cal,"history":history}
    if accepted:
        selected,chosen=min(eligible,key=lambda x:x[0]["metrics"]["dev"]["mean_kl"])
        with torch.no_grad():
            for st,t in zip(states,chosen["theta"]):st[6].copy_(t)
        materialize()
        for st in states:arrays[st[0]+".scale"]=scale(st).detach().half().numpy()
        path=OUT/f"L{i:02d}-int4.npz"
        np.savez(path,**arrays)
        assert path.stat().st_size<m["bytes"]
        with np.load(path,allow_pickle=False) as z:
            for st in states:
                p=st[1];q=torch.from_numpy(unpack4(z[st[0]+".packed"],desc[st[0]]["q_shape"])).float()
                sc=torch.from_numpy(z[st[0]+".scale"]).float()
                assert torch.equal(p,(q*sc.unsqueeze(-1)).reshape(p.shape[0],-1)[:,:p.shape[1]])
        (OUT/m["file"]).unlink()
        manifest[i]={"layer":i,"bits":4,"file":path.name,"bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"dense_bytes":m["dense_bytes"],"tensors":desc}
        last_short=selected["short"];last_hold=selected["hold"]
        row["selected_step"]=selected["step"]
    else:
        with torch.no_grad():
            for name,p in layer.named_parameters():
                if name in old:p.copy_(old[name])
        assert layer_hashes()==orig_hash
        row["rollback_verified"]=True
    after=layer_hashes()
    assert all(orig_hash[j]==after[j] for j in range(30) if j!=i-1)
    assert all(r2c_hash[j]==after[j] for j in range(30) if j+1 not in TARGETS)
    row["seconds"]=time.monotonic()-start
    report["steps"].append(row);checkpoint()
    print("STEP",i,accepted,json.dumps({"raw":{k:v for k,v in raw.items() if k not in ("short","hold")},"cal":{k:v for k,v in cal.items() if k not in ("short","hold")},"selected_step":row.get("selected_step"),"bpp":report["effective_mixed_bpp"],"rollback":row.get("rollback_verified",False)}),flush=True)
final_short=generate();final_hold=hold_generate();final_fresh=fresh_generate()
report.update({"complete":True,"final_metrics":metrics(),"final_audit":audit(),"final_short":final_short,"final_holdout_generation":final_hold,"final_fresh_generation":final_fresh,
"final_short_counts":counts(final_short),"final_regression_counts":counts(final_hold),"fresh_counts":{"original":counts(base_fresh),"r2c":counts(r2c_fresh),"r3":counts(final_fresh)},
"fresh_regressions":[a["id"] for a,b in zip(r2c_fresh,final_fresh) if a["correct"] is True and b["correct"] is not True]})
checkpoint()
for a,b,c in zip(base_fresh,r2c_fresh,final_fresh):
    print("FRESH",json.dumps({"id":a["id"],"prompt":a["prompt"],"original":a["answer"],"r2c":b["answer"],"r3":c["answer"],"correct":[a["correct"],b["correct"],c["correct"]]},ensure_ascii=False),flush=True)
print("FINAL",json.dumps({k:report[k] for k in ("accepted_int4","effective_mixed_bpp","effective_mixed_weight_bytes","r2c_metrics","final_metrics","r2c_audit","final_audit","final_short_counts","final_regression_counts","fresh_counts","fresh_regressions")}),flush=True)
