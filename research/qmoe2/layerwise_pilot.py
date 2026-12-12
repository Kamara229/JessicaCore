"""QMoE2 clean cumulative INT8 sweep: verify pilot L1, defer L2, evaluate L3-L30."""
import hashlib, json, os, re, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REV = "02e84e7cc564d9c3ca090f978a4da4698ccaac29"
OUT = Path("qmoe2-layerwise")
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
# Per-row group-64 symmetric quantization. Saved INT8 plus FP16 scales.
def quantize(p):
    w=p.detach().float().cpu()
    rows,cols=w.shape; group=64
    padded=torch.nn.functional.pad(w,(0,(-cols)%group))
    v=padded.reshape(rows,-1,group)
    scale=(v.abs().amax(-1)/127).clamp_min(1e-8).half()
    scale=scale.clamp_min(torch.finfo(torch.float16).tiny)
    q=(v/scale.float().unsqueeze(-1)).round().clamp(-127,127).to(torch.int8)
    restored=(q.float()*scale.float().unsqueeze(-1)).reshape(rows,-1)[:,:cols].contiguous()
    return q.numpy(),scale.numpy(),restored
def counts(rows):
    return {lang:{"correct":sum(x["correct"] is True for x in rows if x["id"].startswith(lang)),
                  "total":sum(x["correct"] is not None for x in rows if x["id"].startswith(lang))}
            for lang in ("en","ru")}
tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=torch.float32).eval()
n=sum(p.numel() for p in model.parameters())
assert len(model.model.layers)==30
assert model.model.embed_tokens.weight.data_ptr()==model.lm_head.weight.data_ptr()
# FP32 inference is a common comparison backend; source storage is BF16.
seqs=[tok(t,return_tensors="pt").input_ids for t in REFS]
baseline_hashes=layer_hashes()
base=generate()
base_logits=logits_for(seqs)
assert n==134515008
assert json_digest(baseline_hashes)=="29a2d250f42180aa406777fac8bfd1ddb04f5e5137036fe0c68e0af318484766", "original model differs from pilot"
assert json_digest(base)=="32d85b9bd319cecb4dca5c7f92d24cf21e79fe3e1964f28dd2d3bc8b5c1c6d44", "baseline generation differs from pilot"
report={"model":MODEL,"revision":REV,"parameters_unique":n,"source_storage_bits":16,
        "backend":"CPU float32; dequantized candidate weights, not native INT8 execution",
        "baseline":{"generation":base,"task_counts":counts(base),"layer_sha256":baseline_hashes},
        "gates":{"mean_kl_max":0.02,"max_sequence_mean_kl_max":0.10,"top1_agreement_min":0.90,
                 "delta_nll_max":0.05,"baseline_correct_regressions_max":0,"english_exact_text_agreement_min":0.70},
        "prior_pilot_run":48947823042,"prior_pilot_artifact":16605442256,
        "deferred_layers":[2],"deferred_reason":"L2 INT8 group64 rejected in pilot; leave source weights unchanged",
        "planned_layers":[1]+list(range(3,31)), "complete":False,"steps":[]}
save_json(OUT/"report.json",report)
print("BASELINE",json.dumps(counts(base)),flush=True)
# Reproduce exact accepted L1; never re-quantize L2 during this sweep.
# Each next candidate is tested on the cumulative accepted state.
last_accepted=base
for idx in [0]+list(range(2,30)):
    start=time.monotonic()
    layer=model.model.layers[idx]
    before=layer_hashes()
    original={name:p.detach().clone() for name,p in layer.named_parameters() if p.ndim==2}
    packed={}; descriptions={}; dense_bytes=0
    with torch.no_grad():
        for name,p in layer.named_parameters():
            if p.ndim!=2: continue
            q,s,w=quantize(p)
            p.copy_(w)
            packed[name+".q"]=q; packed[name+".scale"]=s
            descriptions[name]={"shape":list(p.shape),"group":64,"q_dtype":"int8","scale_dtype":"float16"}
            dense_bytes+=p.numel()*2
    after=layer_hashes()
    assert all(before[j]==after[j] for j in range(30) if j!=idx)
    # Save real packed bytes; quality evaluated using values reconstructed from these codes.
    path=OUT/f"L{idx+1:02d}-int8.npz"
    np.savez(path,**packed)
    reopened=np.load(path,allow_pickle=False)
    for name,p in layer.named_parameters():
        if p.ndim!=2: continue
        q=torch.from_numpy(reopened[name+".q"]).float()
        scale=torch.from_numpy(reopened[name+".scale"]).float()
        rebuilt=(q*scale.unsqueeze(-1)).reshape(p.shape[0],-1)[:,:p.shape[1]]
        assert torch.equal(p,rebuilt)
    reopened.close()
    cand=generate()
    if idx==0:
        assert hashlib.sha256(path.read_bytes()).hexdigest()=="457f42dbb5c3b9209fe3a7424deffc20c46cb8f80c9d4bf403aa1bc6e0b5d513", "L1 packed bytes differ from pilot"
        assert json_digest(cand)=="32d85b9bd319cecb4dca5c7f92d24cf21e79fe3e1964f28dd2d3bc8b5c1c6d44", "L1 generation differs from pilot"
    metrics=compare(base_logits,logits_for(seqs),seqs)
    regressions=[a["id"] for a,b in zip(base,cand) if a["correct"] is True and b["correct"] is not True]
    en_pairs=[(a,b) for a,b in zip(base,cand) if a["id"].startswith("en")]
    exact=sum(clean(a["answer"])==clean(b["answer"]) for a,b in en_pairs)/len(en_pairs)
    accepted=(metrics["mean_kl"]<=.02 and metrics["max_sequence_mean_kl"]<=.10
              and metrics["top1_agreement"]>=.90 and metrics["delta_nll"]<=.05 and not regressions and exact>=.70)
    step={"layer":idx+1,"accepted":accepted,"metrics_vs_original":metrics,"generation":cand,
          "task_counts":counts(cand),"regressions":regressions,"english_exact_text_agreement":exact,
          "dense_source_matrix_bytes":dense_bytes,"packed_archive_bytes":path.stat().st_size,
          "archive_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"tensors":descriptions,
          "other_layers_unchanged":True,"seconds":time.monotonic()-start}
    if idx==0:
        assert accepted, "previously accepted L1 failed reproduction"
        step["prior_pilot_reproduced"]=True
    if not accepted:
        with torch.no_grad():
            for name,p in layer.named_parameters():
                if name in original: p.copy_(original[name])
        assert layer_hashes()==before
        step["rollback_verified"]=True
        path.rename(OUT/f"L{idx+1:02d}-rejected-int8.npz")
    else:
        last_accepted=cand
    assert layer_hashes()[1]==baseline_hashes[1], "deferred L2 modified"
    report["steps"].append(step)
    accepted_steps=[x for x in report["steps"] if x["accepted"]]
    report["effective_mixed_weight_bytes"]=2*n-sum(x["dense_source_matrix_bytes"]-x["packed_archive_bytes"] for x in accepted_steps)
    report["effective_mixed_bpp"]=8*report["effective_mixed_weight_bytes"]/n
    save_json(OUT/"report.json",report)
    report["accepted_layers"]=[x["layer"] for x in accepted_steps]
    report["rejected_layers"]=[x["layer"] for x in report["steps"] if not x["accepted"]]
    report["complete"]=idx==29
    save_json(OUT/"report.json",report)
    print("STEP",idx+1,accepted,json.dumps({"metrics":metrics,"regressions":regressions,"english_exact":exact,"mixed_bpp":report["effective_mixed_bpp"],"mixed_bytes":report["effective_mixed_weight_bytes"],"rollback_verified":step.get("rollback_verified",False)}),flush=True)
    # Continue after rollback; never stop the sweep merely because a layer failed.
assert report["complete"]
report["final_generation"]=last_accepted
report["final_layer_sha256"]=layer_hashes()
report["final_task_counts"]=counts(last_accepted)
save_json(OUT/"report.json",report)
print("FINAL",json.dumps({k:report[k] for k in ("accepted_layers","rejected_layers","deferred_layers","effective_mixed_bpp","effective_mixed_weight_bytes","final_task_counts")}),flush=True)
