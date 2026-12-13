"""QMoE2 ASC sweep of remaining BF16 layers, chained cumulative checkpoints."""
import hashlib, json, os, re, time, sys, shutil
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REV = "02e84e7cc564d9c3ca090f978a4da4698ccaac29"
OUT = Path("qmoe2-asc-sweep")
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
assert prior["complete"]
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
# New independent assessment, not used to train, select, or gate individual candidates.
NEW_TEXTS=[
"A small solar panel produces electrical energy when sunlight reaches its surface.",
"On Saturday the family walked through a quiet garden and watched ducks swimming in a pond.",
"A mechanic uses measuring instruments to check whether a component has been made to the correct dimensions.",
"Most plants absorb water through their roots and transport it to their leaves.",
"The teacher asked the students to read the instructions carefully before beginning the exercise.",
"После окончания рабочего дня сотрудники выключили оборудование и закрыли окна."
]
NEW_PROBES=[
("en_g1","What is 4 plus 9? Give the number only.","13"),
("en_g2","What is the capital of Portugal?","Lisbon"),
("en_g3","How many minutes are in one hour?","60"),
("en_g4","Which animal is known for barking? Answer in one word.","dog"),
("en_g5","What is the opposite of fast? Answer in one word.","slow"),
("en_g6","Explain in two short sentences why we wear warm clothes in winter.",None),
("en_g7","Write a short story in three sentences about a girl helping a bird.",None),
("en_g8","List three useful ways to prepare for a school exam.",None),
("ru_g1","Сколько минут в одном часе? Ответь числом.","60"),
("ru_g2","Объясни двумя предложениями, зачем нужна тёплая одежда зимой.",None)]
@torch.inference_mode()
def new_generate():
    out=[]
    for key,prompt,expected in NEW_PROBES:
        ids=encode(prompt)
        y=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=128 if expected is None else 32,pad_token_id=tok.eos_token_id,use_cache=True)
        suffix=y[0,ids.shape[1]:]
        ans=tok.decode(suffix,skip_special_tokens=True)
        out.append({"id":key,"prompt":prompt,"answer":ans,"expected":expected,"correct":None if expected is None else match_answer(ans,expected),"tokens":suffix.tolist(),"eos":int(suffix[-1])==tok.eos_token_id})
    return out
new_ids=text_ids(NEW_TEXTS)
teacher_new=logits_for(new_ids)
base_new=new_generate()
base_audit=audit_generate()

base_short=generate();base_hold=hold_generate();base_fresh=fresh_generate()
def unpack6(packed,shape):
    a,b,c=packed.reshape(-1,3).T
    u=np.stack((a&63,((a>>6)|(b<<2))&63,((b>>4)|(c<<4))&63,c>>2),axis=1)
    return (u.astype(np.int16)-31).astype(np.int8).reshape(shape)


TARGETS=[3,4,5,6,7,9,12,13,14,15,17,18,20,23,25]
CHUNK=int(sys.argv[2])
assert 0<=CHUNK<5
TODO=TARGETS[CHUNK*3:CHUNK*3+3]
manifest={int(m["layer"]):dict(m) for m in prior["manifest"]}
assert set(manifest).issuperset({1,2,8,10,11,16,19,21,22,24,26,27,28,29,30})
assert all(i not in manifest for i in TODO)
if CHUNK==0:assert len(prior["accepted_l2_matrices"])==5 and len(manifest)==15
else:assert prior["chunk"]==CHUNK-1 and prior["processed_layers"]==TARGETS[:CHUNK*3]
def decode(name,arrays,meta):
    rows,cols=meta["shape"];g=meta["group"];total=meta["groups"]
    hi=torch.from_numpy(arrays[name+".escape_idx"]).long()
    mask=torch.ones(total,dtype=torch.bool);mask[hi]=False
    v=torch.empty((total,g))
    v[mask]=torch.from_numpy(arrays[name+".q"]).float()*torch.from_numpy(arrays[name+".scale"]).float().unsqueeze(-1)
    v[hi]=torch.from_numpy(arrays[name+".escape_bf16"]).view(torch.bfloat16).float()
    return v.reshape(rows,-1)[:,:cols].contiguous()
def pack6(q):
    u=(q.astype(np.int16)+31).astype(np.uint8).reshape(-1,4)
    a,b,c,d=u.T
    return np.stack((a|(b<<6),(b>>2)|(c<<4),(c>>4)|(d<<2)),axis=1).reshape(-1)
def decode_groups(name,z,m,bits):
    g=m["group"]
    if m.get("format")=="int6_int8_fp16":
        high=torch.from_numpy(z[name+".high_idx"]).long()
        mask=torch.ones(m["groups"],dtype=torch.bool);mask[high]=False
        q=torch.empty((m["groups"],g))
        q[mask]=torch.from_numpy(unpack6(z[name+".packed"],(-1,g))).float()
        q[high]=torch.from_numpy(z[name+".high_q"]).float()
        sc=torch.from_numpy(z[name+".scale"]).float().reshape(-1)
    else:
        if bits==6:
            q=torch.from_numpy(unpack6(z[name+".packed"],m["q_shape"])).float().reshape(-1,g)
        else:
            assert m.get("escaped_groups",0)==0
            q=torch.from_numpy(z[name+".q"]).float().reshape(-1,g)
        sc=torch.from_numpy(z[name+".scale"]).float().reshape(-1)
    assert q.shape[0]==sc.numel()
    return q,sc
def weight(p,q,sc):
    return (q*sc.reshape(-1,1)).reshape(p.shape[0],-1)[:,:p.shape[1]].contiguous()
def restore(source,man):
    with torch.no_grad():
        for i,m in man.items():
            path=source/m["file"]
            assert hashlib.sha256(path.read_bytes()).hexdigest()==m["sha256"]
            with np.load(path,allow_pickle=False) as z:
                for name,p in model.model.layers[i-1].named_parameters():
                    if name not in m["tensors"]:continue
                    meta=m["tensors"][name]
                    if meta.get("format")=="int8_fp16_sparse_bf16":p.copy_(decode(name,z,meta))
                    else:
                        q,sc=decode_groups(name,z,meta,m["bits"])
                        p.copy_(weight(p,q,sc))
for m in manifest.values():shutil.copyfile(SRC/m["file"],OUT/m["file"])
restore(OUT,manifest)
assert layer_hashes()==prior["final_layer_sha256"]

def volume():return 2*n-sum(m["dense_bytes"]-m["bytes"] for m in manifest.values())
assert volume()==prior["effective_mixed_weight_bytes"]
def gen_all():return generate()+hold_generate()+fresh_generate()+audit_generate()+new_generate()
reference=base_short+base_hold+base_fresh+base_audit+base_new
start_gen=gen_all()
assert start_gen==prior["final_generation"]+prior["final_new_generation"] if CHUNK==0 else start_gen==prior["final_generation"]
last_gen=start_gen
def metrics():
    return {"legacy":compare(teacher_refs,logits_for(refs),refs),"dev":compare(teacher_dev,logits_for(dev),dev)}
def audits():
    return {"prior_test":compare(teacher_test,logits_for(test),test),"prior_fresh":compare(teacher_fresh,logits_for(fresh_ids),fresh_ids),"prior_audit":compare(teacher_audit,logits_for(audit_ids),audit_ids),"prior_new":compare(teacher_new,logits_for(new_ids),new_ids)}
def gate_math(m):
    l=m["legacy"];d=m["dev"]
    return l["mean_kl"]<=.02 and l["max_sequence_mean_kl"]<=.10 and l["top1_agreement"]>=.90 and l["delta_nll"]<=.05 and d["mean_kl"]<=.02 and d["top1_agreement"]>=.90 and d["delta_nll"]<=.05
def losses(ref,cur):
    assert [x["id"] for x in ref]==[x["id"] for x in cur]
    return [a["id"] for a,b in zip(ref,cur) if a["correct"] is True and b["correct"] is not True]

def evaluate(m,short_only=False):
    if not gate_math(m):return {"pass":False,"metrics":m,"reason":"math_gate"}
    g=generate() if short_only else gen_all()
    length=len(g)
    reg=sorted(set(losses(start_gen[:length],g)+losses(last_gen[:length],g)+losses(reference[:min(27,length)],g[:min(27,length)])))
    en=[(a,b) for a,b in zip(base_short,g[:14]) if a["id"].startswith("en")]
    exact=sum(clean(a["answer"])==clean(b["answer"]) for a,b in en)/len(en)
    return {"pass":not reg and exact>=.70 and all(x["answer"].strip() for x in g),"metrics":m,"regressions":reg,"english_exact":exact,"counts":counts(g),"generation":g}
def compact(x):return {k:v for k,v in x.items() if k!="generation"}
before=metrics()
report={"model":MODEL,"revision":REV,"parameters_unique":n,"source_run":49022836264,"source_artifact":16638836357,
"method":"sequential ASC BF16 to INT8, six variants, activation-weighted scale search, optional sparse BF16 escape groups, 16-step layer scale calibration",
"chunk":CHUNK,"source_verified":True,"initial_metrics":before,"initial_audits":audits(),"layers":list(prior.get("layers",[])),"processed_layers":TARGETS[:CHUNK*3],"complete":False}
def checkpoint():
    report["manifest"]=list(manifest.values())
    report["effective_mixed_weight_bytes"]=volume()
    report["effective_mixed_bpp"]=8*volume()/n
    report["final_layer_sha256"]=layer_hashes()
    report["final_generation"]=last_gen
    save_json(OUT/"report.json",report)
checkpoint()
print("INITIAL",json.dumps({"chunk":CHUNK,"targets":TODO,"metrics":before,"counts":counts(start_gen),"bpp":report["effective_mixed_bpp"]}),flush=True)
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

def calibration(i,arrays,meta,pre):
    # Optimize scales of INT8 groups only. Escaped BF16 values and integer codes stay fixed.
    states=[]
    for name,m in meta.items():
        p=params[name];g=m["group"]
        hi=torch.from_numpy(arrays[name+".escape_idx"]).long()
        mask=torch.ones(m["groups"],dtype=torch.bool);mask[hi]=False
        q=torch.from_numpy(arrays[name+".q"]).float()
        sc=torch.from_numpy(arrays[name+".scale"]).float()
        exact=torch.from_numpy(arrays[name+".escape_bf16"]).view(torch.bfloat16).float()
        mod=layer.get_submodule(name.rsplit(".",1)[0])
        states.append({"name":name,"p":p,"mask":mask,"q":q,"sc":sc,"exact":exact,"g":g,"groups":m["groups"],"mod":mod,"forward":mod.forward,"theta":torch.nn.Parameter(torch.zeros_like(sc))})
    def scale(st):return st["sc"]*(1+.12*torch.tanh(st["theta"]))
    def w(st,fake):
        sc=scale(st)
        sc=sc+(sc.half().float()-sc).detach() if fake else sc.half().float()
        v=torch.zeros((st["groups"],st["g"]))
        v[st["mask"]]=st["q"]*sc.unsqueeze(-1)
        v[~st["mask"]]=st["exact"]
        p=st["p"]
        return v.reshape(p.shape[0],-1)[:,:p.shape[1]].contiguous()
    def materialize():
        with torch.no_grad():
            for st in states:st["p"].copy_(w(st,False))
    opt=torch.optim.Adam([st["theta"] for st in states],lr=.025)
    candidates=[];hist=[]
    for step in range(1,17):
        for st in states:
            def patch(x,s=st):return torch.nn.functional.linear(x,w(s,True),s["mod"].bias)
            st["mod"].forward=patch
        try:
            opt.zero_grad(set_to_none=True)
            j=(step-1)%len(tr)
            lp=model(tr[j],use_cache=False).logits[0,:-1].float().log_softmax(-1)
            loss=(train_prob[j]*(train_lp[j]-lp)).sum(-1).mean()
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([st["theta"] for st in states],1.)
            opt.step()
        finally:
            for st in states:st["mod"].forward=st["forward"]
        if step in (4,8,12,16):
            materialize()
            val=metrics()
            hist.append({"step":step,"metrics":val})
            candidates.append({"step":step,"metrics":val,"theta":[st["theta"].detach().clone() for st in states]})
    checks=[]
    for c in sorted(candidates,key=lambda x:x["metrics"]["dev"]["mean_kl"]):
        if c["metrics"]["dev"]["mean_kl"]>=pre["dev"]["mean_kl"]:continue
        with torch.no_grad():
            for st,t in zip(states,c["theta"]):st["theta"].copy_(t)
        materialize()
        ev=evaluate(c["metrics"]);checks.append({"step":c["step"],**compact(ev)})
        if ev["pass"]:
            new=dict(arrays)
            for st in states:new[st["name"]+".scale"]=scale(st).detach().half().numpy()
            return new,ev,{"accepted":True,"step":c["step"],"history":hist,"checks":checks}
    for name,m in meta.items():
        with torch.no_grad():params[name].copy_(decode(name,arrays,m))
    return arrays,None,{"accepted":False,"history":hist,"checks":checks,"rollback_verified":True}
for i in TODO:
    layer=model.model.layers[i-1]
    params={name:p for name,p in layer.named_parameters() if p.ndim==2}
    assert len(params)==7
    original={name:p.detach().clone() for name,p in params.items()}
    old_hash=layer_hashes()
    outside={name:digest(p) for name,p in model.named_parameters() if not name.startswith(f"model.layers.{i-1}.") or p.ndim!=2}
    initial_metrics=metrics();initial_gen=last_gen;initial_volume=volume()
    activation={};handles=[]
    for name,p in params.items():
        mod=layer.get_submodule(name.rsplit(".",1)[0])
        def collect(mod,args,key=name):
            x=args[0].detach().float().reshape(-1,args[0].shape[-1])
            a,c=activation.get(key,(torch.zeros(x.shape[-1]),0))
            activation[key]=(a+x.square().sum(0),c+x.shape[0])
        handles.append(mod.register_forward_pre_hook(collect))
    with torch.inference_mode():
        for ids in tr:model(ids,use_cache=False)
    for h in handles:h.remove()
    assert set(activation)==set(params)
    sensitivity=[]
    for name,p in params.items():
        a,m=pack_matrix(name,64,False,0)
        with torch.no_grad():p.copy_(decode(name,a,m))
        val=metrics();ev=evaluate(val,short_only=True)
        sensitivity.append({"matrix":name,"relative_dev_kl":val["dev"]["mean_kl"]-initial_metrics["dev"]["mean_kl"],"result":compact(ev)})
        with torch.no_grad():p.copy_(original[name])
    assert layer_hashes()==old_hash
    print("SENSITIVITY",i,json.dumps(sensitivity),flush=True)
    arrays={};meta={};steps=[]
    for row in sorted(sensitivity,key=lambda x:x["relative_dev_kl"]):
        name=row["matrix"];p=params[name];variants=[]
        for group,weighted,escape in [(64,False,0),(64,True,0),(32,True,0),(64,True,.05),(32,True,.15),(32,True,.35)]:
            a,m=pack_matrix(name,group,weighted,escape)
            tmp=OUT/"candidate.npz";np.savez(tmp,**a);size=tmp.stat().st_size
            with np.load(tmp,allow_pickle=False) as z:
                with torch.no_grad():p.copy_(decode(name,z,m))
            val=metrics()
            variants.append({"group":group,"weighted":weighted,"escape":escape,"bytes":size,"metrics":val,"arrays":a,"meta":m})
            with torch.no_grad():p.copy_(original[name])
        selected=None;checks=[]
        # Same six L2 variants; evaluate actual generation in archive-size order, stop at first passing.
        for v in sorted(variants,key=lambda x:(x["bytes"],x["metrics"]["dev"]["mean_kl"])):
            if v["bytes"]>=2*p.numel() or not gate_math(v["metrics"]):continue
            with torch.no_grad():p.copy_(decode(name,v["arrays"],v["meta"]))
            short=evaluate(v["metrics"],short_only=True)
            ev=evaluate(v["metrics"]) if short["pass"] else short
            checks.append({"group":v["group"],"weighted":v["weighted"],"escape":v["escape"],**compact(ev)})
            if ev["pass"]:
                selected=v
                arrays.update(v["arrays"]);meta[name]=v["meta"];last_gen=ev["generation"];break
            with torch.no_grad():p.copy_(original[name])
        entry={"matrix":name,"accepted":selected is not None,"variants":[{k:v[k] for k in ("group","weighted","escape","bytes","metrics")} for v in variants],"checks":checks}
        if selected:entry["selected"]={k:selected[k] for k in ("group","weighted","escape","bytes")}
        else:
            assert torch.equal(p,original[name]);entry["rollback_verified"]=True
        steps.append(entry)
        print("MATRIX",i,json.dumps({"matrix":name,"accepted":entry["accepted"],"selected":entry.get("selected"),"checks":checks}),flush=True)
    cal={"accepted":False,"reason":"no_accepted_matrix"}
    if meta:
        pre=metrics()
        arrays,ev,cal=calibration(i,arrays,meta,pre)
        if ev:last_gen=ev["generation"]
        path=OUT/f"L{i:02d}-asc.npz";np.savez(path,**arrays)
        dense=sum(2*params[name].numel() for name in meta)
        assert path.stat().st_size<dense
        with np.load(path,allow_pickle=False) as z:
            for name,m in meta.items():assert torch.equal(params[name],decode(name,z,m))
        manifest[i]={"layer":i,"bits":"mixed","file":path.name,"bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"dense_bytes":dense,"tensors":meta}
        final_eval=evaluate(metrics())
        if final_eval["pass"]:
            last_gen=final_eval["generation"]
        else:
            with torch.no_grad():
                for name,p in params.items():p.copy_(original[name])
            del manifest[i];path.unlink();last_gen=initial_gen
            assert layer_hashes()==old_hash
            meta={}
    else:final_eval={"pass":False,"reason":"no_accepted_matrix"}
    assert outside=={name:digest(p) for name,p in model.named_parameters() if name in outside}
    assert all(old_hash[j]==h for j,h in enumerate(layer_hashes()) if j!=i-1)
    row={"layer":i,"accepted_matrices":list(meta),"matrix_steps":steps,"calibration":cal,"final_eval":compact(final_eval),"saved_bytes":initial_volume-volume(),"metrics":metrics(),"counts":counts(last_gen)}
    report["layers"].append(row);report["processed_layers"].append(i);checkpoint()
    print("LAYER_FINAL",json.dumps({k:v for k,v in row.items() if k not in ("matrix_steps","calibration")}|{"calibration_accepted":cal["accepted"],"bpp":report["effective_mixed_bpp"]}),flush=True)
(OUT/"candidate.npz").unlink(missing_ok=True)
final_hash=layer_hashes();restore(OUT,manifest);assert layer_hashes()==final_hash
last_gen=gen_all()
report.update({"complete":True,"final_metrics":metrics(),"final_audits":audits(),"final_counts":counts(last_gen),"compressed_layers":sorted(manifest)})
checkpoint()
print("FINAL",json.dumps({"chunk":CHUNK,"processed_layers":report["processed_layers"],"compressed_layers":report["compressed_layers"],"effective_mixed_bpp":report["effective_mixed_bpp"],"effective_mixed_weight_bytes":volume(),"final_metrics":report["final_metrics"],"final_audits":report["final_audits"],"final_counts":report["final_counts"],"layers":[{"layer":x["layer"],"accepted_matrices":x["accepted_matrices"],"saved_bytes":x["saved_bytes"],"calibration_accepted":x["calibration"]["accepted"]} for x in report["layers"]]}),flush=True)
