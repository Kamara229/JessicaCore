"""QMoE2 R2: cumulative INT6 sweep from verified R1, actual packed 6-bit weights."""
import hashlib, json, os, re, time, sys, shutil
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REV = "02e84e7cc564d9c3ca090f978a4da4698ccaac29"
OUT = Path("qmoe2-r2-int6")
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

TARGETS=[1,8,10,11,16,19,21,22,24,26,27,28,29,30]
SOURCE=Path(sys.argv[1])
prior=json.loads((SOURCE/"report.json").read_text())
assert prior["complete"] and prior["accepted_layers"]==TARGETS
assert prior["model"]==MODEL and prior["revision"]==REV
tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=torch.float32).eval()
n=sum(p.numel() for p in model.parameters())
assert n==prior["parameters_unique"]==134515008
assert model.model.embed_tokens.weight.data_ptr()==model.lm_head.weight.data_ptr()
seqs=[tok(t,return_tensors="pt").input_ids for t in REFS]
baseline_hashes=layer_hashes()
assert baseline_hashes==prior["baseline"]["layer_sha256"]
base=generate()
assert base==prior["baseline"]["generation"]
base_logits=logits_for(seqs)
# Re-quantize original matrices, not already rounded INT8 values.
source_matrices={i:{name:p.detach().clone() for name,p in model.model.layers[i-1].named_parameters() if p.ndim==2} for i in TARGETS}
manifest={}
with torch.no_grad():
    for step in prior["steps"]:
        if not step["accepted"]:continue
        i=step["layer"]
        path=SOURCE/f"L{i:02d}-int8.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==step["archive_sha256"]
        with np.load(path,allow_pickle=False) as packed:
            for name,p in model.model.layers[i-1].named_parameters():
                if p.ndim!=2:continue
                q=torch.from_numpy(packed[name+".q"]).float()
                sc=torch.from_numpy(packed[name+".scale"]).float()
                p.copy_((q*sc.unsqueeze(-1)).reshape(p.shape[0],-1)[:,:p.shape[1]])
        shutil.copyfile(path,OUT/path.name)
        manifest[i]={"layer":i,"bits":8,"file":path.name,"bytes":path.stat().st_size,"sha256":step["archive_sha256"],"dense_bytes":step["dense_source_matrix_bytes"],"tensors":step["tensors"]}
assert layer_hashes()==prior["final_layer_sha256"]
r1=generate()
assert r1==prior["final_generation"]
r1_hashes=layer_hashes()
r1_logits=logits_for(seqs)
LONG=[
("dialogue","Hello! Tell me in one short sentence what you can help me with."),
("explain","Explain why ice melts when it gets warm. Use two simple sentences."),
("story","Write a short story in four sentences about a child who finds a lost kitten and helps it."),
("reason","Anna has three apples. She gives one to Tom and buys two more. How many apples does she have now? Explain briefly."),
("instruction","Give three practical tips for learning a new language. Use a numbered list.")]
@torch.inference_mode()
def long_generate():
    out=[]
    for key,prompt in LONG:
        ids=encode(prompt)
        y=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=128,pad_token_id=tok.eos_token_id,use_cache=True)
        suffix=y[0,ids.shape[1]:]
        out.append({"id":key,"answer":tok.decode(suffix,skip_special_tokens=True),"tokens":suffix.tolist(),"eos":int(suffix[-1])==tok.eos_token_id})
    return out
r1_long=long_generate()
def pack6(q):
    u=(q.astype(np.int16)+31).astype(np.uint8).reshape(-1,4)
    a,b,c,d=u.T
    return np.stack((a|(b<<6),(b>>2)|(c<<4),(c>>4)|(d<<2)),axis=1).reshape(-1)
def unpack6(packed,shape):
    a,b,c=packed.reshape(-1,3).T
    u=np.stack((a&63,((a>>6)|(b<<2))&63,((b>>4)|(c<<4))&63,c>>2),axis=1)
    return (u.astype(np.int16)-31).astype(np.int8).reshape(shape)
def quantize6(w):
    rows,cols=w.shape;group=64
    v=torch.nn.functional.pad(w,(0,(-cols)%group)).reshape(rows,-1,group)
    scale=(v.abs().amax(-1)/31).clamp_min(1e-8).half().clamp_min(torch.finfo(torch.float16).tiny)
    q=(v/scale.float().unsqueeze(-1)).round().clamp(-31,31).to(torch.int8).numpy()
    packed=pack6(q)
    assert packed.nbytes*4==q.nbytes*3
    assert np.array_equal(unpack6(packed,q.shape),q)
    return packed,scale.numpy(),list(q.shape)
def reconstruct(packed,scale,qshape,shape):
    q=torch.from_numpy(unpack6(packed,qshape)).float()
    return (q*torch.from_numpy(scale).float().unsqueeze(-1)).reshape(shape[0],-1)[:,:shape[1]].contiguous()
def mixed_bytes():
    return 2*n-sum(m["dense_bytes"]-m["bytes"] for m in manifest.values())
assert mixed_bytes()==prior["effective_mixed_weight_bytes"]
report={"model":MODEL,"revision":REV,"parameters_unique":n,"source_run":48948336943,"source_artifact":16605744602,"r1_verified":True,"r1_bpp":prior["effective_mixed_bpp"],"r1_generation":r1,"r1_long_generation":r1_long,"baseline":prior["baseline"],"gates":prior["gates"],"extra_gate":"no losses of R1-correct short answers; nonempty long answers (diagnostic, not semantic attestation)","quantization":"signed symmetric INT6 group64, FP16 scale, four codes in three bytes, source matrices","complete":False,"steps":[]}
last= r1
last_long=r1_long
def checkpoint():
    report["manifest"]=list(manifest.values())
    report["effective_mixed_weight_bytes"]=mixed_bytes()
    report["effective_mixed_bpp"]=8*mixed_bytes()/n
    report["accepted_int6"]=[m["layer"] for m in manifest.values() if m["bits"]==6]
    report["retained_int8"]=[m["layer"] for m in manifest.values() if m["bits"]==8]
    report["final_layer_sha256"]=layer_hashes()
    report["final_generation"]=last
    report["final_long_generation"]=last_long
    report["final_task_counts"]=counts(last)
    save_json(OUT/"report.json",report)
checkpoint()
print("R1_VERIFIED",json.dumps({"bpp":report["effective_mixed_bpp"],"counts":counts(r1)}),flush=True)
for i in TARGETS:
    start=time.monotonic()
    layer=model.model.layers[i-1]; before=layer_hashes()
    old={name:p.detach().clone() for name,p in layer.named_parameters() if p.ndim==2}
    packed={};desc={}
    path=OUT/f"L{i:02d}-int6.npz"
    for name,p in layer.named_parameters():
        if p.ndim!=2:continue
        q,sc,qs=quantize6(source_matrices[i][name])
        packed[name+".packed"]=q;packed[name+".scale"]=sc
        desc[name]={"shape":list(p.shape),"q_shape":qs,"group":64,"packing":"signed_offset31_4x6_le","scale_dtype":"float16"}
    np.savez(path,**packed)
    with torch.no_grad(),np.load(path,allow_pickle=False) as reopened:
        for name,p in layer.named_parameters():
            if p.ndim!=2:continue
            d=desc[name]
            p.copy_(reconstruct(reopened[name+".packed"],reopened[name+".scale"],d["q_shape"],d["shape"]))
    after=layer_hashes()
    assert all(before[j]==after[j] for j in range(30) if j!=i-1)
    cand=generate(); longs=long_generate(); cand_logits=logits_for(seqs)
    metrics=compare(base_logits,cand_logits,seqs)
    relative=compare(r1_logits,cand_logits,seqs)
    regressions=sorted({a["id"] for ref in (base,r1) for a,b in zip(ref,cand) if a["correct"] is True and b["correct"] is not True})
    en_pairs=[(a,b) for a,b in zip(base,cand) if a["id"].startswith("en")]
    exact=sum(clean(a["answer"])==clean(b["answer"]) for a,b in en_pairs)/len(en_pairs)
    nonempty=all(x["answer"].strip() for x in longs)
    accepted=(metrics["mean_kl"]<=.02 and metrics["max_sequence_mean_kl"]<=.10 and metrics["top1_agreement"]>=.90 and metrics["delta_nll"]<=.05 and not regressions and exact>=.70 and nonempty and path.stat().st_size<manifest[i]["bytes"])
    step={"layer":i,"accepted":accepted,"metrics_vs_original":metrics,"metrics_vs_r1":relative,"regressions":regressions,"english_exact":exact,"generation":cand,"long_generation":longs,"candidate_bytes":path.stat().st_size,"prior_bytes":manifest[i]["bytes"],"candidate_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"seconds":time.monotonic()-start}
    if accepted:
        (OUT/manifest[i]["file"]).unlink()
        manifest[i]={"layer":i,"bits":6,"file":path.name,"bytes":path.stat().st_size,"sha256":step["candidate_sha256"],"dense_bytes":manifest[i]["dense_bytes"],"tensors":desc}
        last=cand;last_long=longs
    else:
        with torch.no_grad():
            for name,p in layer.named_parameters():
                if name in old:p.copy_(old[name])
        assert layer_hashes()==before
        step["rollback_verified"]=True
        path.unlink()
    assert all(layer_hashes()[j]==r1_hashes[j] for j in range(30) if j+1 not in TARGETS)
    report["steps"].append(step);checkpoint()
    print("STEP",i,accepted,json.dumps({"metrics":metrics,"regressions":regressions,"english_exact":exact,"bpp":report["effective_mixed_bpp"],"bytes":report["effective_mixed_weight_bytes"],"rollback_verified":step.get("rollback_verified",False)}),flush=True)
report["complete"]=True
checkpoint()
print("FINAL",json.dumps({k:report[k] for k in ("accepted_int6","retained_int8","effective_mixed_bpp","effective_mixed_weight_bytes","final_task_counts")}),flush=True)
