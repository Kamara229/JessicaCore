"""Calibri QMoE 2.0 experimental adaptive discrete decoder.
One pinned public model, actual packed weight file, no persistent float master
for quantized decoder weights. Reference CPU execution temporarily expands weights.
Only TRAIN cached Calibri representations are used for conditioned decoder training.
"""
import json,os,math,time,hashlib,zipfile,io,struct
from pathlib import Path
import numpy as np
import torch as T
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
from huggingface_hub import snapshot_download
T.set_num_threads(2);T.manual_seed(20261211)
OUT=Path(os.environ["GITHUB_WORKSPACE"])/"qmoe2-result";OUT.mkdir(exist_ok=True)
REQ=json.loads((Path(os.environ["GITHUB_WORKSPACE"])/"research/calibri3/runner/QMOE2_REQUEST.json").read_text())
MODEL=REQ["model"];REV=REQ["revision"];DEAD=int(os.environ["DIRECT_DEADLINE"])
assert REQ["train_only"] and not REQ["production_promotion"] and REQ["budget_minutes"]==20
def left():return DEAD-time.time()
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def save(n,obj):
 p=OUT/n;t=p.with_suffix(".tmp");t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True)+"\n");os.replace(t,p)
def pack(q,bits):
 a=q.astype(np.uint8,copy=False)
 if bits==2:
  a=a.reshape(-1,8,4);return (a[:,:,0]|(a[:,:,1]<<2)|(a[:,:,2]<<4)|(a[:,:,3]<<6)).tobytes()
 return np.packbits(((a[:,:,None]>>np.arange(bits,dtype=np.uint8))&1).reshape(len(a),-1),axis=1,bitorder="little").tobytes()
def unpack(raw,n,bits):
 a=np.frombuffer(raw,np.uint8)
 if bits==2:
  return ((a.reshape(n,8,1)>>np.array([0,2,4,6],np.uint8))&3).reshape(n,32)
 b=np.unpackbits(a.reshape(n,12),axis=1,bitorder="little").reshape(n,32,3)
 return (b*np.array([1,2,4],np.uint8)).sum(-1).astype(np.uint8)
def fit(x,k):
 s=np.maximum(np.sqrt((x*x).mean(1,keepdims=True))/(1.0 if k==1 else 1.7),1e-8)
 for _ in range(3):
  q=np.clip(np.rint(x/s),-k,k).astype(np.int8)
  s=np.maximum((x*q).sum(1,keepdims=True)/np.maximum((q.astype(np.float32)**2).sum(1,keepdims=True),1),1e-8)
 s=np.maximum(s.astype(np.float16),np.float16(6e-8));q=np.clip(np.rint(x/s.astype(np.float32)),-k,k).astype(np.int8)
 e=((x-q*s.astype(np.float32))**2).sum(1)
 return q,s,e
def quant(w):
 x=w.detach().cpu().float().numpy().reshape(-1,32)
 q,s,e=fit(x,1);q5,s5,e5=fit(x,2)
 # Energy-weighted reconstruction error benefit is a heuristic, not GPTQ Hessian.
 count=max(1,int(len(x)*.15));ii=np.argpartition(e-e5,-count)[-count:]
 mask=np.zeros(len(x),bool);mask[ii]=True;q[mask]=q5[mask];s[mask]=s5[mask]
 return dict(q=q,s=s,mask=mask,shape=list(w.shape),n=w.numel(),err=float(np.mean((x-q*s.astype(np.float32))**2)))
def decoded(a):
 return T.from_numpy((a["q"]*a["s"].astype(np.float32)).reshape(a["shape"]))
def archive(path,states,small,extra=None):
 tmp=path.with_suffix(".tmp");manifest=dict(schema="calibri-qmoe2-v0.1",model=MODEL,revision=REV,group_size=32,matrices={},small={},extra=extra or {})
 with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  for i,(name,a) in enumerate(states.items()):
   q,s,m=a["q"],a["s"],a["mask"];n=len(q);p=f"q/{i}"
   v=pack(q[~m]+1,2);u=pack(q[m]+2,3)
   assert np.array_equal(unpack(v,int((~m).sum()),2).astype(np.int8)-1,q[~m])
   assert np.array_equal(unpack(u,int(m.sum()),3).astype(np.int8)-2,q[m])
   z.writestr(p+".t",v);z.writestr(p+".p",u);z.writestr(p+".s",s.astype("<f2").tobytes());z.writestr(p+".m",np.packbits(m,bitorder="little").tobytes())
   manifest["matrices"][name]=dict(prefix=p,shape=a["shape"],n=a["n"],groups=n,five_level=int(m.sum()))
  for i,(name,a) in enumerate(small.items()):
   p=f"f/{i}";z.writestr(p,a.astype("<f2").tobytes());manifest["small"][name]=dict(path=p,shape=list(a.shape),n=int(a.size))
  z.writestr("manifest.json",json.dumps(manifest,sort_keys=True))
 os.replace(tmp,path)
 with zipfile.ZipFile(path) as z:assert z.testzip() is None
 n=sum(a["n"] for a in states.values())+sum(a.size for a in small.values())
 return dict(bytes=path.stat().st_size,parameters=int(n),bpp=8*path.stat().st_size/n,sha256=sha(path),matrix_count=len(states),fp16_small_parameters=int(sum(a.size for a in small.values())))
def features():
 # Import original native reader solely to recover exactly indexed cached vectors.
 import head_direct_worker as h
 assert h.S4=="b33e521a630631318453ad1d7600a2b685c2162fb7e453173916701714ac4d59"
 a=h.all_data("AD4",1);ps,ts,by,order=h.groups(1)
 keys=[(i,j) for i in order for j in by[i]];assert len(keys)==len(a[0])==3784
 rowmap={tuple(ps[i]):k for k,(i,j) in enumerate(keys) if ts[j][1]==0 and bool(a[11][k])}
 out=[]
 for idx,p,g,prompt,cap in h.PLAN:
  x=a[0][rowmap[tuple(p)]].clone();ref=h.DEC(g,True).decode("utf8")
  out.append(dict(index=idx,prompt=prompt,reference=ref,x=x))
 assert len(out)==284 and len({r["index"] for r in out})==284
 # Distinct text prompts, fixed TRAIN-only pilot split. Not an independent corpus.
 rng=np.random.default_rng(20261211);idx=rng.permutation(len(out))[:32]
 return [out[int(i)] for i in idx[:24]],[out[int(i)] for i in idx[24:]]
def batch(rows,tok,model,bridge):
 x=T.stack([r["x"] for r in rows]);prefix=bridge(x).reshape(len(rows),2,-1)
 seq=[tok.encode(r["reference"],add_special_tokens=False)+[tok.eos_token_id] for r in rows];n=max(map(len,seq))
 y=T.full((len(rows),n),-100,dtype=T.long);ids=T.full_like(y,tok.eos_token_id)
 for i,s in enumerate(seq):ids[i,:len(s)]=T.tensor(s);y[i,:len(s)]=T.tensor(s)
 emb=model.get_input_embeddings()(ids)
 # Target token t is predicted from previous target tokens and CORE prefix only.
 logits=model(inputs_embeds=T.cat((prefix,emb[:,:-1]),1),use_cache=False).logits[:,1:1+n]
 assert logits.shape[:2]==y.shape
 loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.flatten(),ignore_index=-100)
 return loss,logits,y
@T.no_grad()
def evaluation(rows,tok,model,bridge,generate=True):
 loss,logits,y=batch(rows,tok,model,bridge);m=y!=-100
 out=dict(ce=float(loss),correct=int(((logits.argmax(-1)==y)&m).sum()),tokens=int(m.sum()),rows=len(rows),first=int((logits[:,0].argmax(-1)==y[:,0]).sum()))
 if generate:
  samples=[]
  for r in rows:
   emb=bridge(r["x"][None]).reshape(1,2,-1);ids=[]
   for step in range(24):
    token=int(model(inputs_embeds=emb,use_cache=False).logits[0,-1].argmax());ids.append(token)
    if token==tok.eos_token_id:break
    emb=T.cat((emb,model.get_input_embeddings()(T.tensor([[token]]))),1)
   text=tok.decode(ids,skip_special_tokens=True)
   samples.append(dict(index=r["index"],prompt=r["prompt"],reference=r["reference"],text=text,eos=ids[-1]==tok.eos_token_id,exact=text.strip()==r["reference"].strip()))
  out["examples"]=samples;out["exact"]=sum(r["exact"] for r in samples)
 return out
@T.no_grad()
def standalone(model,tok,rows):
 out=[]
 for r in rows[:4]:
  prompt=tok.apply_chat_template([dict(role="user",content=r["prompt"])],tokenize=True,add_generation_prompt=True,return_tensors="pt")
  # Actual unforced greedy response; the same texts at FP32/packed weight stages.
  ids=model.generate(prompt,attention_mask=T.ones_like(prompt),do_sample=False,max_new_tokens=24,pad_token_id=tok.eos_token_id)
  out.append(dict(index=r["index"],reference=r["reference"],text=tok.decode(ids[0,prompt.shape[-1]:],skip_special_tokens=True)))
 return out
def update_discrete(p,a,acc):
 g=p.grad.detach().cpu().numpy().reshape(-1,32)
 # Per-group normalized fixed-point residual. No float master weights.
 norm=np.sqrt((g*g).mean(1,keepdims=True))+1e-12
 inc=np.clip(np.rint(-8*g/norm),-24,24).astype(np.int16)
 v=acc.astype(np.int16)+inc;move=np.where(v>=64,1,np.where(v<=-64,-1,0)).astype(np.int8)
 lim=np.where(a["mask"],2,1)[:,None];old=a["q"];new=np.clip(old.astype(np.int16)+move,-lim,lim).astype(np.int8)
 residual=np.where((new==old)&(move!=0),0,v-64*(new.astype(np.int16)-old.astype(np.int16)))
 acc[:]=np.clip(residual,-127,127).astype(np.int8)
 # Positive group scales adapt via bounded normalized scale gradient.
 sg=(g*new).sum(1,keepdims=True);den=(np.abs(g)*np.abs(new)).sum(1,keepdims=True)+1e-12
 a["s"]=np.maximum((a["s"].astype(np.float32)*np.exp(-.002*sg/den)).astype(np.float16),np.float16(6e-8))
 a["q"]=new
 with T.no_grad():p.copy_(decoded(a))
 p.grad=None
 return int((new!=old).sum())
def main():
 report=dict(status="started",model=MODEL,revision=REV,train_only=True,production_promotion=False,limitations="Reference PyTorch CPU runtime materializes decoded FP32 weights temporarily. No persistent FP32 master for discrete decoder updates. Pilot split comes from existing Calibri TRAIN. No proof of Russian quality, native compressed inference, or <=0.7 bpp.")
 save("REPORT.json",report)
 train,test=features()
 modeldir=snapshot_download(MODEL,revision=REV,allow_patterns=["*.safetensors","config.json","generation_config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.json","merges.txt"],max_workers=2)
 p=Path(modeldir);assert p.name==REV
 files=[dict(name=f.name,bytes=f.stat().st_size,sha256=sha(f)) for f in p.iterdir() if f.is_file()]
 tok=AutoTokenizer.from_pretrained(modeldir,local_files_only=True)
 model=AutoModelForCausalLM.from_pretrained(modeldir,local_files_only=True,torch_dtype=T.float32,attn_implementation="eager").eval()
 total=sum(v.numel() for v in model.parameters());assert total>=130_000_000 and total<180_000_000
 for v in model.parameters():v.requires_grad_(False)
 report.update(source_files=files,source_parameters=total,source_fp16_bytes=2*total,source_examples=standalone(model,tok,test));save("REPORT.json",report)
 states={};small={}
 for name,v in model.named_parameters():
  if v.ndim==2 and v.numel()%32==0:
   a=quant(v);states[name]=a
   with T.no_grad():v.copy_(decoded(a))
  else:
   a=v.detach().cpu().numpy().astype(np.float16);small[name]=a
   with T.no_grad():v.copy_(T.from_numpy(a))
 initial=archive(OUT/"decoder-initial.qm2",states,small)
 assert initial["parameters"]==total
 report.update(status="compressed",initial=initial,compressed_examples=standalone(model,tok,test));save("REPORT.json",report)
 # Learned conditioning bridge sees no raw prompt or source model text input.
 hidden=model.config.hidden_size;assert hidden==576
 bridge=T.nn.Linear(320,2*hidden,bias=False);T.nn.init.normal_(bridge.weight,std=.003)
 opt=T.optim.AdamW(bridge.parameters(),lr=.002);rng=np.random.default_rng(571)
 report["bridge_before"]=evaluation(test,tok,model,bridge,False);save("REPORT.json",report)
 bridge_history=[]
 for i in range(16):
  if left()<200:break
  a=[train[int(j)] for j in rng.choice(len(train),4,replace=False)]
  opt.zero_grad();loss,_,_=batch(a,tok,model,bridge);loss.backward();T.nn.utils.clip_grad_norm_(bridge.parameters(),1.);opt.step()
  bridge_history.append(float(loss))
 # Quantize bridge as well; no FP32 bridge master remains after this point.
 b=quant(bridge.weight);states["calibri_bridge.weight"]=b
 with T.no_grad():bridge.weight.copy_(decoded(b))
 bridge.weight.requires_grad_(False);del opt
 report.update(status="conditioned",bridge_training_loss=bridge_history,conditioned_before_train=evaluation(train[:8],tok,model,bridge,False),conditioned_before_test=evaluation(test,tok,model,bridge,left()>140))
 report["conditioned_archive"]=archive(OUT/"head-conditioned.qm2",states,small,extra=dict(bridge_input=320,bridge_prefix_tokens=2,hidden=576,raw_prompt_input=False))
 save("REPORT.json",report)
 # Direct discrete updates on the real last transformer down projection.
 # Keep the compressed bridge fixed so change is attributable to decoder codes/scales.
 name=f"model.layers.{model.config.num_hidden_layers-1}.mlp.down_proj.weight"
 param=dict(model.named_parameters())[name];state=states[name];param.requires_grad_(True);acc=np.zeros_like(state["q"],np.int8)
 initial_codes=state["q"].copy();history=[]
 for i in range(24):
  if left()<180:break
  rows=[train[int(j)] for j in rng.choice(len(train),4,replace=False)]
  loss,_,_=batch(rows,tok,model,bridge);loss.backward()
  n=update_discrete(param,state,acc);history.append(dict(step=i+1,loss=float(loss.detach()),code_changes=n))
  if (i+1)%4==0:
   report["direct_history"]=history;save("REPORT.json",report)
 param.requires_grad_(False)
 report.update(status="complete" if history else "compressed_only",direct_history=history,direct_matrix=name,direct_parameters=state["n"],accumulator_bytes=acc.nbytes,net_code_changes=int((state["q"]!=initial_codes).sum()),conditioned_after_train=evaluation(train[:8],tok,model,bridge,False),conditioned_after_test=evaluation(test,tok,model,bridge,left()>100))
 report["final_archive"]=archive(OUT/"head-final.qm2",states,small,extra=dict(bridge_input=320,bridge_prefix_tokens=2,hidden=576,raw_prompt_input=False))
 # Keep optimizer state only for selected directly trainable matrix (not inference weights).
 np.savez_compressed(OUT/"direct-optimizer.npz",accumulator=acc)
 save("REPORT.json",report)
 # Include source config and tokenizer for repeatability; exclude from weight bpp.
 for f in p.iterdir():
  if f.is_file() and f.suffix==".json":(OUT/f.name).write_bytes(f.read_bytes())
 print("QMOE2_RESULT",json.dumps({k:report.get(k) for k in ("status","source_parameters","initial","final_archive","net_code_changes","direct_parameters","conditioned_before_test","conditioned_after_test")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
