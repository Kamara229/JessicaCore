"""QMoE2 R2C: fixed-code, FP16-scale calibration with teacher KL and held-out generation."""
import hashlib, json, os, re, time, sys, shutil
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REV = "02e84e7cc564d9c3ca090f978a4da4698ccaac29"
OUT = Path("qmoe2-r2-calibration")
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


TARGETS=[1,8,10,27,29]
SRC=Path(sys.argv[1])
prior=json.loads((SRC/"report.json").read_text())
assert prior["complete"] and prior["accepted_int6"]==TARGETS
assert prior["model"]==MODEL and prior["revision"]==REV
tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=torch.float32).eval()
for p in model.parameters():p.requires_grad_(False)
n=sum(p.numel() for p in model.parameters())
assert n==prior["parameters_unique"]==134515008
assert layer_hashes()==prior["baseline"]["layer_sha256"]
# Disjoint calibration, selection, and held-out test sets.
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
base_short=generate()
assert base_short==prior["baseline"]["generation"]
base_hold=hold_generate()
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
r2_hash=layer_hashes()
r2_short=generate()
assert r2_short==prior["final_generation"]
r2_hold=hold_generate()
def metrics():
    return {"legacy":compare(teacher_refs,logits_for(refs),refs),
            "dev":compare(teacher_dev,logits_for(dev),dev)}
before=metrics()
r2_test=compare(teacher_test,logits_for(test),test)
def volume():return 2*n-sum(m["dense_bytes"]-m["bytes"] for m in manifest.values())
assert volume()==prior["effective_mixed_weight_bytes"]
report={"model":MODEL,"revision":REV,"source_run":48961320246,"source_artifact":16611503245,"r2_verified":True,
        "method":"teacher KL, fixed INT6 codes, bounded FP16 per-group scale adjustment, Adam, 16 steps per layer",
        "train_texts":TRAIN,"selection_texts":DEV,"heldout_texts":TEST,
        "baseline_holdout_generation":base_hold,"r2_holdout_generation":r2_hold,"r2_short":r2_short,
        "r2_metrics":before,"r2_heldout_metrics":r2_test,"steps":[],"complete":False}
def checkpoint():
    report["manifest"]=list(manifest.values())
    report["effective_mixed_weight_bytes"]=volume()
    report["effective_mixed_bpp"]=8*volume()/n
    report["final_layer_sha256"]=layer_hashes()
    save_json(OUT/"report.json",report)
checkpoint()
print("R2_BEFORE",json.dumps({"metrics":before,"holdout":r2_test,"short":counts(r2_short),"new":counts(r2_hold)}),flush=True)
current=before
for i in TARGETS:
    start=time.monotonic()
    layer=model.model.layers[i-1]; m=manifest[i]; path=OUT/m["file"]
    orig_hash=layer_hashes()
    old={name:p.detach().clone() for name,p in layer.named_parameters() if p.ndim==2}
    with np.load(path,allow_pickle=False) as z: arrays={k:z[k].copy() for k in z.files}
    states=[]
    for name,p in layer.named_parameters():
        if p.ndim!=2:continue
        mod=layer.get_submodule(name.rsplit(".",1)[0])
        assert isinstance(mod,torch.nn.Linear)
        q=torch.from_numpy(unpack6(arrays[name+".packed"],m["tensors"][name]["q_shape"])).float()
        sc=torch.from_numpy(arrays[name+".scale"]).float()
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
    optimizer=torch.optim.Adam([x[6] for x in states],lr=0.025)
    best=None; history=[]
    # Train on teacher probabilities only; select checkpoints by separate dev KL.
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
            if best is None or val["dev"]["mean_kl"]<best["metrics"]["dev"]["mean_kl"]:
                best={"step":step,"metrics":val,"theta":[x[6].detach().clone() for x in states]}
    with torch.no_grad():
        for st,t in zip(states,best["theta"]):st[6].copy_(t)
    materialize()
    assert all(orig_hash[j]==layer_hashes()[j] for j in range(30) if j!=i-1)
    candidate=generate()
    val=best["metrics"]
    losses=sorted({a["id"] for ref in (base_short,r2_short) for a,b in zip(ref,candidate) if a["correct"] is True and b["correct"] is not True})
    en=[(a,b) for a,b in zip(base_short,candidate) if a["id"].startswith("en")]
    exact=sum(clean(a["answer"])==clean(b["answer"]) for a,b in en)/len(en)
    legacy=val["legacy"]; d=val["dev"]
    accept=(d["mean_kl"]<current["dev"]["mean_kl"] and d["delta_nll"]<=current["dev"]["delta_nll"]+.005
            and legacy["mean_kl"]<=.02 and legacy["max_sequence_mean_kl"]<=.10 and legacy["top1_agreement"]>=.90
            and legacy["delta_nll"]<=.05 and exact>=.70 and not losses)
    row={"layer":i,"accepted":accept,"selected_step":best["step"],"history":history,"candidate_metrics":val,"short_counts":counts(candidate),"regressions":losses,"english_exact":exact,"seconds":time.monotonic()-start}
    if accept:
        for st in states:arrays[st[0]+".scale"]=scale(st).detach().half().numpy()
        tmp=path.with_name(path.stem+".candidate.npz")
        np.savez(tmp,**arrays)
        assert tmp.stat().st_size==m["bytes"]
        with np.load(path,allow_pickle=False) as oldz,np.load(tmp,allow_pickle=False) as newz:
            for st in states:
                assert np.array_equal(oldz[st[0]+".packed"],newz[st[0]+".packed"])
                p=st[1]; q=st[4];sc=torch.from_numpy(newz[st[0]+".scale"]).float()
                assert torch.equal(p,(q*sc.unsqueeze(-1)).reshape(p.shape[0],-1)[:,:p.shape[1]])
        tmp.replace(path)
        m["sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
        current=val
    else:
        with torch.no_grad():
            for name,p in layer.named_parameters():
                if name in old:p.copy_(old[name])
        assert layer_hashes()==orig_hash
        row["rollback_verified"]=True
    assert volume()==prior["effective_mixed_weight_bytes"]
    assert all(r2_hash[j]==layer_hashes()[j] for j in range(30) if j+1 not in TARGETS)
    report["steps"].append(row);checkpoint()
    print("CAL_STEP",i,accept,json.dumps({k:v for k,v in row.items() if k!="history"}),flush=True)
# Held-out tests are not used in acceptance decisions above.
final_short=generate();final_hold=hold_generate()
report.update({"complete":True,"accepted_layers":[x["layer"] for x in report["steps"] if x["accepted"]],
               "final_metrics":metrics(),"final_heldout_metrics":compare(teacher_test,logits_for(test),test),
               "final_short":final_short,"final_holdout_generation":final_hold,
               "final_short_counts":counts(final_short),"baseline_holdout_counts":counts(base_hold),
               "r2_holdout_counts":counts(r2_hold),"final_holdout_counts":counts(final_hold)})
checkpoint()
for a,b,c in zip(base_hold,r2_hold,final_hold):
    print("HELDOUT",json.dumps({"id":a["id"],"prompt":a["prompt"],"expected":a["expected"],"base":a["answer"],"r2":b["answer"],"calibrated":c["answer"],"correct":[a["correct"],b["correct"],c["correct"]]},ensure_ascii=False),flush=True)
print("FINAL",json.dumps({k:report[k] for k in ("accepted_layers","effective_mixed_bpp","effective_mixed_weight_bytes","r2_metrics","final_metrics","r2_heldout_metrics","final_heldout_metrics","final_short_counts","baseline_holdout_counts","r2_holdout_counts","final_holdout_counts")}),flush=True)
