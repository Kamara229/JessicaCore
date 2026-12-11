"""Quick recovery of the exact previously packed QMoE2 candidate.
Full decoder distillation via direct integer code updates; no float master.
The compressed conditioning bridge is kept bit-identical, not used in standalone test.
"""
import json,os,math,time,hashlib,zipfile,io,copy
from pathlib import Path
import numpy as np
import torch as T
import torch.nn.functional as F
import qmoe2_worker as q
from sfl_recover import api,download
from transformers import AutoModelForCausalLM,AutoTokenizer
from huggingface_hub import snapshot_download
T.set_num_threads(2);T.manual_seed(20261211)
ROOT=Path(os.environ["GITHUB_WORKSPACE"]);O=ROOT/"qmoe2-recovery";O.mkdir(exist_ok=True)
REQ=json.loads((ROOT/"research/calibri3/runner/QMOE2_RECOVERY_REQUEST.json").read_text())
DEAD=int(os.environ["DIRECT_DEADLINE"])
AID=16567712565;DIG="89e534485cbaae0bad65db37345cd66887577366fcd5801f815c304ff7fcfa8f"
RUN=48870461917;COMMIT="6361eef76735e0de48e9d8ba5a4cff9d174c2680"
HEAD="03ea7ae26f71c56cc2151b2c27c7f42f63999c6822fbfddb12e05c1079a4537f"
def left():return DEAD-time.time()
def save(r):
 p=O/"REPORT.json";tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(r,ensure_ascii=False,indent=2,sort_keys=True));os.replace(tmp,p)
def restore():
 assert REQ["budget_minutes"]==8 and REQ["source_artifact"]==AID and REQ["source_head"]==HEAD and REQ["train_only"] and not REQ["production_promotion"]
 assert int(os.environ["GITHUB_RUN_ATTEMPT"])==1
 meta=json.loads(api(f"/actions/runs/{RUN}"));assert meta["head_sha"]==COMMIT and meta["status"]=="completed" and meta["conclusion"]=="success"
 raw=download(AID,DIG,RUN,COMMIT)
 with zipfile.ZipFile(io.BytesIO(raw)) as z:
  old=json.loads(z.read("qmoe2-result/REPORT.json"));b=z.read("qmoe2-result/head-final.qm2")
 assert hashlib.sha256(b).hexdigest()==HEAD==old["final_archive"]["sha256"]
 states={};small={}
 with zipfile.ZipFile(io.BytesIO(b)) as z:
  assert z.testzip() is None
  m=json.loads(z.read("manifest.json"));assert m["model"]==q.MODEL and m["revision"]==q.REV and m["group_size"]==32
  for name,a in m["matrices"].items():
   n=a["groups"];p=a["prefix"];mask=np.unpackbits(np.frombuffer(z.read(p+".m"),np.uint8),bitorder="little")[:n].astype(bool)
   assert mask.sum()==a["five_level"]
   codes=np.empty((n,32),np.int8);codes[~mask]=q.unpack(z.read(p+".t"),int((~mask).sum()),2).astype(np.int8)-1;codes[mask]=q.unpack(z.read(p+".p"),int(mask.sum()),3).astype(np.int8)-2
   scales=np.frombuffer(z.read(p+".s"),"<f2").reshape(n,1).copy()
   assert np.isfinite(scales).all() and (scales>0).all() and np.abs(codes[~mask]).max()<=1 and np.abs(codes[mask]).max()<=2
   states[name]=dict(q=codes,s=scales,mask=mask,shape=a["shape"],n=a["n"])
  for name,a in m["small"].items():
   small[name]=np.frombuffer(z.read(a["path"]),"<f2").reshape(a["shape"]).copy()
 assert sum(a["n"] for a in states.values())+sum(x.size for x in small.values())==134883648
 return states,small,old
TRAIN=[
"Question: Why does ice melt? Answer: Heat changes ice from a solid to liquid water.",
"Question: What color is grass? Answer: Healthy grass is usually green.",
"Question: How many days are in a week? Answer: There are seven days in a week.",
"The library is a quiet place where people can read and borrow books.",
"Вопрос: почему идёт дождь? Ответ: Водяной пар превращается в капли воды.",
"Вопрос: сколько будет два плюс два? Ответ: Четыре.",
"Мама читает книгу. Папа готовит обед. Дети играют во дворе.",
"Утром Олег пошёл в школу. Вечером он вернулся домой.",
"Question: What is a triangle? Answer: A triangle has three sides.",
"The train stopped at a small station. Passengers got off and walked toward the town.",
"Вопрос: какое животное мяукает? Ответ: Кошка.",
"Анна держит яблоко. Мальчик несёт портфель. Учитель объясняет правило."
]
TEST=[
("What is the capital of France?","Paris."),
("How many legs does a cat have?","Four."),
("Complete the sentence: The sun rises in the","east."),
("Write a short sentence about a dog.","A dog runs in the park."),
("Сколько будет три плюс два?","Пять."),
("Напиши предложение о девочке, которая читает книгу.","Девочка читает книгу."),
("Кто: Врач. Действие: берёт. Объект: ручку. Напиши одно предложение.","Врач берёт ручку."),
("Объясни, зачем растениям нужна вода.","Вода необходима для роста растений.")
]
@T.no_grad()
def evaluate(m,t):
 out=[];loss=0.;n=0;correct=0
 for prompt,ref in TEST:
  x=t.apply_chat_template([dict(role="user",content=prompt)],tokenize=True,add_generation_prompt=True,return_tensors="pt")
  ids=m.generate(x,attention_mask=T.ones_like(x),do_sample=False,max_new_tokens=24,pad_token_id=t.eos_token_id)
  text=t.decode(ids[0,x.shape[1]:],skip_special_tokens=True)
  y=T.tensor([t.encode(ref,add_special_tokens=False)+[t.eos_token_id]])
  z=m(T.cat((x,y),1),use_cache=False).logits[:,x.shape[1]-1:-1]
  loss+=float(F.cross_entropy(z.reshape(-1,z.shape[-1]),y.flatten(),reduction="sum"));n+=y.numel()
  correct+=int((z.argmax(-1)==y).sum())
  out.append(dict(prompt=prompt,reference=ref,text=text))
 return dict(ce=loss/n,target_tokens=n,correct=correct,examples=out)
def kl(m,items):
 total=0.;nt=0
 for ids,target in items:
  z=m(ids,use_cache=False).logits[:,:-1].float()
  v=F.kl_div(F.log_softmax(z/2,dim=-1),target,reduction="sum")*4
  total=total+v;nt+=z.shape[1]
 return total/nt
@T.no_grad()
def capture_teacher(m,t):
 out=[]
 for text in TRAIN:
  ids=T.tensor([t.encode(text,add_special_tokens=False)])
  target=F.softmax(m(ids,use_cache=False).logits[:,:-1].float()/2,dim=-1).detach()
  out.append((ids,target))
 return out
def update(p,a,acc):
 # Integer error feedback accumulates small steps. Sign-normalized group gradients.
 # All matrix weights remain on their original ternary/five-level lattice.
 g=p.grad.detach().numpy().reshape(-1,32)
 n=np.sqrt((g*g).mean(1,keepdims=True))+1e-12
 inc=np.clip(np.rint(-5*g/n),-16,16).astype(np.int16)
 v=acc.astype(np.int16)+inc;move=np.where(v>=64,1,np.where(v<=-64,-1,0)).astype(np.int8)
 old=a["q"];lim=np.where(a["mask"],2,1)[:,None]
 new=np.clip(old.astype(np.int16)+move,-lim,lim).astype(np.int8)
 acc[:]=np.clip(np.where((new==old)&(move!=0),0,v-64*(new.astype(np.int16)-old.astype(np.int16))),-127,127).astype(np.int8)
 sg=(g*new).sum(1,keepdims=True);den=(np.abs(g)*np.abs(new)).sum(1,keepdims=True)+1e-12
 a["s"]=np.maximum((a["s"].astype(np.float32)*np.exp(-.004*sg/den)).astype(np.float16),np.float16(6e-8))
 a["q"]=new
 with T.no_grad():p.copy_(q.decoded(a))
 p.grad=None
 return int((new!=old).sum())
def main():
 report=dict(status="restore",source_artifact=AID,source_digest=DIG,seed_head=HEAD,train_only=True,production_promotion=False,limitations="Small standalone bilingual distillation pilot on synthetic TRAIN texts. No native compressed CPU kernel; temporary dequantized runtime tensors, no persistent float master. Conditioning bridge frozen, conditioned generation not evaluated.")
 save(report)
 states,small,old=restore();report["seed_bpp"]=old["final_archive"]["bpp"]
 path=snapshot_download(q.MODEL,revision=q.REV,allow_patterns=["*.safetensors","config.json","generation_config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.json","merges.txt"],max_workers=2)
 assert Path(path).name==q.REV
 # Validate teacher weights against original pilot file hashes.
 for f in old["source_files"]:
  p=Path(path)/f["name"]
  if p.is_file():assert q.sha(p)==f["sha256"]
 tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
 m=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=T.float32,attn_implementation="eager").eval()
 for p in m.parameters():p.requires_grad_(False)
 assert sum(p.numel() for p in m.parameters())==134515008
 # Teacher logits are computed once; the teacher model is then overwritten by
 # exact decoded compressed weights. No retained full teacher/master weights.
 report["teacher"]=evaluate(m,tok);targets=capture_teacher(m,tok)
 params=dict(m.named_parameters());trainable={k:p for k,p in params.items() if k in states}
 assert set(states)-set(trainable)=={"calibri_bridge.weight"}
 assert set(params)==set(trainable)|set(small)
 with T.no_grad():
  for k,p in trainable.items():p.copy_(q.decoded(states[k]));p.requires_grad_(True)
  for k,p in params.items():
   if k in small:p.copy_(T.from_numpy(small[k]))
 report["before"]=evaluate(m,tok)
 with T.no_grad():report["train_kl_before"]=float(kl(m,targets))
 report.update(status="learning",trainable_matrices=len(trainable),trainable_parameters=sum(p.numel() for p in trainable.values()),history=[])
 save(report)
 accum={k:np.zeros_like(states[k]["q"],np.int8) for k in trainable}
 orig={k:states[k]["q"].copy() for k in trainable}
 # One lineage, two-step accumulated minibatches. Evaluate actual end-to-end
 # distillation objective, not per-layer reconstruction. Small fixed budget.
 rng=np.random.default_rng(20261211);steps=0
 for i in range(12):
  if left()<100:break
  items=[targets[int(j)] for j in rng.choice(len(targets),2,replace=False)]
  loss=kl(m,items);loss.backward()
  count=0;changed_matrices=0
  for k,p in trainable.items():
   assert p.grad is not None
   c=update(p,states[k],accum[k]);count+=c;changed_matrices+=c>0
  steps+=1
  report["history"].append(dict(step=steps,batch_kl=float(loss.detach()),code_changes=count,matrices_with_code_changes=changed_matrices))
  save(report)
  print("RECOVERY_STEP",report["history"][-1],flush=True)
 with T.no_grad():report["train_kl_after"]=float(kl(m,targets))
 report["after"]=evaluate(m,tok)
 report.update(status="complete" if steps else "no_training",steps=steps,net_code_changes=sum(int((states[k]["q"]!=orig[k]).sum()) for k in trainable),matrices_changed=sum(bool((states[k]["q"]!=orig[k]).any()) for k in trainable),accumulator_bytes=sum(x.nbytes for x in accum.values()))
 report["final_archive"]=q.archive(O/"head-recovered.qm2",states,small,extra=dict(bridge_input=320,bridge_prefix_tokens=2,hidden=576,raw_prompt_input=False,source_head=HEAD))
 save(report)
 print("QMOE2_RECOVERY_RESULT",json.dumps({k:report[k] for k in ("status","steps","teacher","before","after","train_kl_before","train_kl_after","net_code_changes","matrices_changed","trainable_parameters","final_archive")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
