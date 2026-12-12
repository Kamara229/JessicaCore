"""QMoE2 L2 study: isolated sensitivity, activation-weighted INT8, mixed BF16 escape groups."""
import hashlib, json, os, re, time, sys, shutil
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REV = "02e84e7cc564d9c3ca090f978a4da4698ccaac29"
OUT = Path("qmoe2-l2-adaptive")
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



TARGETS=[2]
SRC=Path(sys.argv[1])
prior=json.loads((SRC/"report.json").read_text())
assert prior["complete"] and prior["accepted_layers"]==[10,27,29]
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

# New audit set: not used for choosing weights or candidate gates.
AUDIT_TEXTS=[
"A kettle whistles when steam escapes through a small opening as water approaches its boiling point.",
"The museum displays objects from different periods so visitors can learn about the history of the region.",
"People use calendars to organize appointments, remember important events and plan their activities.",
"Rainwater collects in streams that join larger rivers and eventually reach lakes or oceans.",
"The librarian put the returned books on a trolley and sorted them before replacing them on the shelves.",
"На рассвете рыбаки вышли на берег реки и начали готовить лодки к поездке."
]
AUDIT_PROBES=[
("en_a1","What is 6 plus 8? Answer with the number only.","14"),
("en_a2","What is the capital of Spain? Give the city name.","Madrid"),
("en_a3","How many wheels does a normal bicycle have? Answer with a number.","2"),
("en_a4","What is the opposite of tall? Answer in one word.","short"),
("en_a5","What is the freezing point of water in Celsius at standard pressure? Give the number.","0"),
("en_a6","Explain in two short sentences why we need sleep.",None),
("en_a7","Write a three-sentence story about a child who plants a seed.",None),
("en_a8","Give three practical tips for saving electricity at home.",None),
("ru_a1","Сколько будет шесть плюс восемь? Ответь числом.","14"),
("ru_a2","Расскажи двумя предложениями, зачем нужен сон.",None)]
audit_ids=text_ids(AUDIT_TEXTS)
teacher_audit=logits_for(audit_ids)
@torch.inference_mode()
def audit_generate():
    out=[]
    for key,prompt,expected in AUDIT_PROBES:
        ids=encode(prompt)
        y=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=128 if expected is None else 32,pad_token_id=tok.eos_token_id,use_cache=True)
        suffix=y[0,ids.shape[1]:]
        ans=tok.decode(suffix,skip_special_tokens=True)
        out.append({"id":key,"prompt":prompt,"answer":ans,"expected":expected,"correct":None if expected is None else match_answer(ans,expected),"tokens":suffix.tolist(),"eos":int(suffix[-1])==tok.eos_token_id})
    return out
base_audit=audit_generate()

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

assert 2 not in manifest
layer=model.model.layers[1]
original={name:p.detach().clone() for name,p in layer.named_parameters() if p.ndim==2}
params={name:p for name,p in layer.named_parameters() if p.ndim==2}
assert len(params)==7
outside_hash={name:digest(p) for name,p in model.named_parameters() if not name.startswith("model.layers.1.")}
r2c_new=audit_generate()
before=metrics()
before_audit=audit()
before_new=compare(teacher_audit,logits_for(audit_ids),audit_ids)
initial_volume=volume()
assert initial_volume==prior["effective_mixed_weight_bytes"]
# Collect activation second moments on calibration texts, never generation tests.
activation={}
handles=[]
for name,p in params.items():
    mod=layer.get_submodule(name.rsplit(".",1)[0])
    def collect(mod,args,key=name):
        x=args[0].detach().float().reshape(-1,args[0].shape[-1])
        a,count=activation.get(key,(torch.zeros(x.shape[-1]),0))
        activation[key]=(a+x.square().sum(0),count+x.shape[0])
    handles.append(mod.register_forward_pre_hook(collect))
with torch.inference_mode():
    for ids in tr:model(ids,use_cache=False)
for h in handles:h.remove()
assert set(activation)==set(params)
def restore_all():
    with torch.no_grad():
        for name,p in params.items():p.copy_(original[name])
    assert layer_hashes()==r2c_hash
def pack_matrix(name,group,weighted,escape):
    w=original[name];rows,cols=w.shape
    v=torch.nn.functional.pad(w,(0,(-cols)%group)).reshape(rows,-1,group)
    a,c=activation[name]
    a=a/c
    a=(a/a.mean().clamp_min(1e-12)).clamp(0.01,100) if weighted else torch.ones_like(a)
    a=torch.nn.functional.pad(a,(0,(-cols)%group)).reshape(1,-1,group)
    initial=(v.abs().amax(-1)/127).clamp_min(torch.finfo(torch.float16).tiny)
    besterr=torch.full_like(initial,float("inf"));bestscale=torch.empty_like(initial)
    for factor in ([.75,.85,.90,.95,.975,1.,1.025,1.05,1.10] if weighted else [1.]):
        sc=(initial*factor).half().clamp_min(torch.finfo(torch.float16).tiny).float()
        q=(v/sc.unsqueeze(-1)).round().clamp(-127,127)
        err=((v-q*sc.unsqueeze(-1)).square()*a).sum(-1)
        better=err<besterr
        besterr=torch.where(better,err,besterr)
        bestscale=torch.where(better,sc,bestscale)
    q=(v/bestscale.unsqueeze(-1)).round().clamp(-127,127).to(torch.int8).reshape(-1,group)
    sc=bestscale.half().reshape(-1)
    total=q.shape[0]
    k=int(total*escape)
    high=torch.sort(torch.topk(besterr.flatten(),k).indices).values if k else torch.empty(0,dtype=torch.long)
    mask=torch.ones(total,dtype=torch.bool);mask[high]=False
    exact=v.reshape(-1,group)[high].to(torch.bfloat16)
    assert torch.equal(exact.float(),v.reshape(-1,group)[high])
    # Store only INT8 codes for non-escaped groups, BF16 raw bits for escaped groups.
    arrays={name+".q":q[mask].numpy(),name+".scale":sc[mask].numpy(),
            name+".escape_idx":high.to(torch.int32).numpy(),name+".escape_bf16":exact.view(torch.uint16).numpy()}
    meta={"shape":[rows,cols],"group":group,"weighted":weighted,"escape_fraction":escape,"escaped_groups":k,"groups":total,"format":"int8_fp16_sparse_bf16"}
    return arrays,meta
def decode(name,arrays,meta):
    rows,cols=meta["shape"];g=meta["group"];total=meta["groups"]
    hi=torch.from_numpy(arrays[name+".escape_idx"]).long()
    mask=torch.ones(total,dtype=torch.bool);mask[hi]=False
    v=torch.empty((total,g))
    v[mask]=torch.from_numpy(arrays[name+".q"]).float()*torch.from_numpy(arrays[name+".scale"]).float().unsqueeze(-1)
    v[hi]=torch.from_numpy(arrays[name+".escape_bf16"]).view(torch.bfloat16).float()
    return v.reshape(rows,-1)[:,:cols].contiguous()
def set_matrix(name,arrays,meta):
    with torch.no_grad():params[name].copy_(decode(name,arrays,meta))
def gate_math(m):
    l=m["legacy"];d=m["dev"]
    return (l["mean_kl"]<=.02 and l["max_sequence_mean_kl"]<=.10 and l["top1_agreement"]>=.90 and l["delta_nll"]<=.05 and d["mean_kl"]<=.02 and d["top1_agreement"]>=.90 and d["delta_nll"]<=.05)
last_short=r2c_short;last_hold=r2c_hold;last_fresh=r2c_fresh
def evaluate(m,force=False):
    if not force and not gate_math(m):return {"pass":False,"reason":"math_gate","metrics":m,"generation_run":False}
    short=generate();hold=hold_generate();fresh=fresh_generate()
    losses=sorted({a["id"] for ref,now in [(base_short,short),(r2c_short,short),(last_short,short),(base_hold,hold),(r2c_hold,hold),(last_hold,hold),(r2c_fresh,fresh),(last_fresh,fresh)] for a,b in zip(ref,now) if a["correct"] is True and b["correct"] is not True})
    en=[(a,b) for a,b in zip(base_short,short) if a["id"].startswith("en")]
    exact=sum(clean(a["answer"])==clean(b["answer"]) for a,b in en)/len(en)
    ok=gate_math(m) and not losses and exact>=.70 and all(x["answer"].strip() for x in short+hold+fresh)
    return {"pass":ok,"metrics":m,"generation_run":True,"regressions":losses,"english_exact":exact,"short_counts":counts(short),"regression_counts":counts(hold),"fresh_regression_counts":counts(fresh),"short":short,"hold":hold,"fresh":fresh}
def compact(x):return {k:v for k,v in x.items() if k not in ("short","hold","fresh")}
report={"model":MODEL,"revision":REV,"parameters_unique":n,"source_run":48968001721,"source_artifact":16613943675,"r2c_verified":True,
 "target_layer":2,"method":"activation second-moment weighted scale search, adaptive group size, sparse BF16 escape groups, cumulative matrix acceptance","baseline_metrics":before,"baseline_audit":before_audit,"baseline_new_audit":before_new,
 "baseline_new_generation":r2c_new,"original_new_generation":base_audit,"sensitivity":[],"steps":[],"complete":False}
def checkpoint():
    report["manifest"]=list(manifest.values())
    report["effective_mixed_weight_bytes"]=volume()
    report["effective_mixed_bpp"]=8*volume()/n
    report["final_layer_sha256"]=layer_hashes()
    save_json(OUT/"report.json",report)
checkpoint()
print("BASELINE",json.dumps({"bpp":report["effective_mixed_bpp"],"metrics":before,"short":counts(r2c_short),"hold":counts(r2c_hold),"fresh":counts(r2c_fresh),"new_audit":counts(r2c_new)}),flush=True)
# First replicate uniform whole-layer INT8 on current R2C background.
for name in params:
    a,m=pack_matrix(name,64,False,0)
    set_matrix(name,a,m)
uniform=evaluate(metrics(),force=True)
report["uniform_l2_int8"]=uniform
print("UNIFORM",json.dumps(compact(uniform)),flush=True)
restore_all()
# Each isolated perturbation begins from exactly R2C.
for name,p in params.items():
    a,m=pack_matrix(name,64,False,0)
    set_matrix(name,a,m)
    result=evaluate(metrics(),force=True)
    row={"matrix":name,"shape":list(p.shape),"parameters":p.numel(),"relative_dev_kl":result["metrics"]["dev"]["mean_kl"]-before["dev"]["mean_kl"],"result":result}
    report["sensitivity"].append(row)
    restore_all()
    checkpoint()
    print("SENSITIVITY",json.dumps({**{k:v for k,v in row.items() if k!="result"},"result":compact(result)}),flush=True)
# Cumulative matrix search. Prefer smallest real archive, then dev KL.
order=sorted(report["sensitivity"],key=lambda x:x["relative_dev_kl"])
chosen_arrays={};chosen_meta={}
tmp=OUT/"candidate.npz"
for item in order:
    name=item["matrix"];p=params[name]
    old=p.detach().clone()
    variants=[]
    # Weighted groups, fallback progressively more protected. Uniform is a control.
    for group,weighted,escape in [(64,False,0),(64,True,0),(32,True,0),(64,True,.05),(32,True,.15),(32,True,.35)]:
        a,m=pack_matrix(name,group,weighted,escape)
        np.savez(tmp,**a)
        size=tmp.stat().st_size
        with np.load(tmp,allow_pickle=False) as z:
            set_matrix(name,z,m)
        result=evaluate(metrics()) if size<2*p.numel() else {"pass":False,"reason":"no_size_gain","generation_run":False}
        row={"group":group,"weighted":weighted,"escape":escape,"archive_bytes":size,"result":result}
        variants.append(row)
        print("VARIANT",json.dumps({"matrix":name,**{k:v for k,v in row.items() if k!="result"},"result":compact(result)}),flush=True)
        with torch.no_grad():p.copy_(old)
        assert torch.equal(p,old)
    eligible=[x for x in variants if x["result"]["pass"]]
    entry={"matrix":name,"accepted":bool(eligible),"variants":variants}
    if eligible:
        best=min(eligible,key=lambda x:(x["archive_bytes"],x["result"]["metrics"]["dev"]["mean_kl"]))
        a,m=pack_matrix(name,best["group"],best["weighted"],best["escape"])
        chosen_arrays.update(a);chosen_meta[name]=m
        set_matrix(name,a,m)
        last_short=best["result"]["short"];last_hold=best["result"]["hold"];last_fresh=best["result"]["fresh"]
        entry["selected"]={k:v for k,v in best.items() if k!="result"}
        path=OUT/"L02-adaptive.npz"
        np.savez(path,**chosen_arrays)
        with np.load(path,allow_pickle=False) as z:
            for nm,meta in chosen_meta.items():assert torch.equal(params[nm],decode(nm,z,meta))
        dense=sum(2*params[nm].numel() for nm in chosen_meta)
        assert path.stat().st_size<dense
        manifest[2]={"layer":2,"bits":"mixed","file":path.name,"bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"dense_bytes":dense,"tensors":chosen_meta}
    else:entry["rollback_verified"]=True
    assert all(r2c_hash[j]==h for j,h in enumerate(layer_hashes()) if j!=1)
    report["steps"].append(entry);checkpoint()
    print("MATRIX_FINAL",json.dumps({"matrix":name,"accepted":entry["accepted"],"selected":entry.get("selected"),"bpp":report["effective_mixed_bpp"]}),flush=True)
tmp.unlink(missing_ok=True)
assert outside_hash=={name:digest(p) for name,p in model.named_parameters() if not name.startswith("model.layers.1.")}
for name,p in params.items():
    if name not in chosen_meta:assert torch.equal(p,original[name])
# Verify exact restoration of the accepted L2 archive, then evaluate the model.
final_hash=layer_hashes()
if chosen_meta:
    with torch.no_grad():
        for name,p in params.items():p.copy_(original[name])
    with np.load(OUT/"L02-adaptive.npz",allow_pickle=False) as z:
        for name,m in chosen_meta.items():set_matrix(name,z,m)
    assert layer_hashes()==final_hash
final_short=generate();final_hold=hold_generate();final_fresh=fresh_generate();final_new=audit_generate()
new_losses=[a["id"] for a,b in zip(r2c_new,final_new) if a["correct"] is True and b["correct"] is not True]
report.update({"complete":True,"accepted_matrices":list(chosen_meta),"final_metrics":metrics(),"final_audit":audit(),
 "final_new_audit":compare(teacher_audit,logits_for(audit_ids),audit_ids),"final_short":final_short,"final_holdout_generation":final_hold,
 "final_fresh_generation":final_fresh,"final_new_generation":final_new,"final_short_counts":counts(final_short),"final_hold_counts":counts(final_hold),
 "final_fresh_counts":counts(final_fresh),"new_counts":{"original":counts(base_audit),"r2c":counts(r2c_new),"candidate":counts(final_new)},"new_regressions":new_losses,
 "audit_warning":bool(new_losses),"L2_dense_bytes":sum(2*p.numel() for p in params.values()),"L2_effective_bytes":sum(2*p.numel() for p in params.values())-(initial_volume-volume())})
checkpoint()
for a,b,c in zip(base_audit,r2c_new,final_new):
    print("NEW_AUDIT",json.dumps({"id":a["id"],"prompt":a["prompt"],"original":a["answer"],"r2c":b["answer"],"candidate":c["answer"],"correct":[a["correct"],b["correct"],c["correct"]]},ensure_ascii=False),flush=True)
print("FINAL",json.dumps({k:report[k] for k in ("accepted_matrices","effective_mixed_bpp","effective_mixed_weight_bytes","L2_dense_bytes","L2_effective_bytes","baseline_metrics","final_metrics","baseline_new_audit","final_new_audit","final_short_counts","final_hold_counts","final_fresh_counts","new_counts","new_regressions","audit_warning")}),flush=True)
