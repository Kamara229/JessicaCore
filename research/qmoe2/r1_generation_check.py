"""Independent fresh-prompt generation check of exact QMoE2 R1 archive."""
import hashlib, json, time, sys, zipfile, io
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(2)
torch.manual_seed(0)
OUT=Path("qmoe2-r1-generation")
OUT.mkdir(exist_ok=True)
archive=Path(sys.argv[1])
r=json.loads((archive/"report.json").read_text())
assert r["complete"] and r["accepted_layers"]==[1,8,10,11,16,19,21,22,24,26,27,28,29,30]
assert r["parameters_unique"]==134515008
model=AutoModelForCausalLM.from_pretrained(r["model"],revision=r["revision"],torch_dtype=torch.float32).eval()
tok=AutoTokenizer.from_pretrained(r["model"],revision=r["revision"])
def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def hashes():
    return [hashlib.sha256("".join(digest(p) for p in l.parameters()).encode()).hexdigest() for l in model.model.layers]
assert hashes()==r["baseline"]["layer_sha256"]
probes=[
("en_dialogue","Hello! Tell me in one short sentence what you can help me with."),
("en_explain","Explain why ice melts when it gets warm. Use two simple sentences."),
("en_story","Write a short story in four sentences about a child who finds a lost kitten and helps it."),
("en_reason","Anna has three apples. She gives one to Tom and buys two more. How many apples does she have now? Explain briefly."),
("en_instruction","Give three practical tips for learning a new language. Use a numbered list."),
("ru_dialogue","Привет! Расскажи одним предложением, чем ты можешь помочь."),
("ru_explain","Почему лёд тает в тепле? Объясни двумя простыми предложениями."),
("ru_story","Напиши короткий рассказ из четырёх предложений о ребёнке, который нашёл котёнка и помог ему."),
]
def save(d):
    (OUT/"report.json").write_text(json.dumps(d,ensure_ascii=False,indent=2))
@torch.inference_mode()
def run(label):
    records=[]
    for key,prompt in probes:
        ids=tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=True,add_generation_prompt=True,return_tensors="pt")
        t=time.perf_counter()
        y=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=128,pad_token_id=tok.eos_token_id,use_cache=True)
        elapsed=time.perf_counter()-t
        suffix=y[0,ids.shape[1]:]
        row={"id":key,"prompt":prompt,"answer":tok.decode(suffix,skip_special_tokens=True),"tokens":suffix.numel(),"seconds":elapsed,"tokens_per_second":suffix.numel()/elapsed,"eos":int(suffix[-1])==tok.eos_token_id}
        records.append(row)
        print("GEN "+label+" "+json.dumps(row,ensure_ascii=False),flush=True)
    return records
report={"source_run":48948336943,"source_artifact":16605744602,"mixed_bpp":r["effective_mixed_bpp"],"max_new_tokens":128,"backend":"CPU FP32 dequantized reference, two threads, greedy","baseline":run("BASE")}
save(report)
with torch.no_grad():
    for step in r["steps"]:
        if not step["accepted"]:continue
        idx=step["layer"]-1
        path=archive/f"L{idx+1:02d}-int8.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==step["archive_sha256"]
        with np.load(path,allow_pickle=False) as packed:
            for name,p in model.model.layers[idx].named_parameters():
                if p.ndim!=2:continue
                q=torch.from_numpy(packed[name+".q"]).float()
                s=torch.from_numpy(packed[name+".scale"]).float()
                p.copy_((q*s.unsqueeze(-1)).reshape(p.shape[0],-1)[:,:p.shape[1]])
assert hashes()==r["final_layer_sha256"],"R1 restoration differs"
report["restored_sha256_verified"]=True
report["r1"]=run("R1")
save(report)
print("FINAL",json.dumps({"verified":True,"prompts":len(probes),"exact":sum(a["answer"]==b["answer"] for a,b in zip(report["baseline"],report["r1"]))}),flush=True)
