"""Eight-hour QMoE2/Calibri research-only single lineage.
Pinned actual recovered decoder, actual cached native AD4 vectors, quantized bridge.
Local teacher activation repair plus bounded direct integer conditional training.
No production promotion. Only existing TRAIN and small synthetic teacher calibration.
"""
import os,time,json,zipfile,io,hashlib,copy,re,collections,math
from pathlib import Path
import numpy as np
import torch as T
import torch.nn.functional as F
import qmoe2_worker as q
import qmoe2_recovery_worker as recovery
from sfl_recover import api,download
from transformers import AutoModelForCausalLM,AutoTokenizer
from huggingface_hub import snapshot_download
T.set_num_threads(2);T.manual_seed(20261212)
ROOT=Path(os.environ["GITHUB_WORKSPACE"]);O=ROOT/"qmoe2-night";O.mkdir(exist_ok=True)
REQ=json.loads((ROOT/"research/calibri3/runner/QMOE2_NIGHT_REQUEST.json").read_text())
STAGE=int(os.environ["QMOE_NIGHT_STAGE"]);DEAD=int(os.environ["DIRECT_DEADLINE"])
AID=16568497070;DIG="c8006072c4b5f42df43c812953bf90a1c64c346eaa43af6d0c2b531db9284c93"
RUN=48873795087;COMMIT="83d2d6740420f623651c3efc2b79f635fd022f85"
SEED="aff516030b7f92a22acd149cfe656ef682ceea031ee12f882ca2f66f943f13e2"
BANK="b33e521a630631318453ad1d7600a2b685c2162fb7e453173916701714ac4d59"
def left():return DEAD-time.time()
def sha(b):return hashlib.sha256(b).hexdigest()
def save(name,r):
 p=O/name;t=p.with_suffix(".tmp");t.write_text(json.dumps(r,ensure_ascii=False,indent=2,sort_keys=True));os.replace(t,p)
def parse(b):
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
 return states,small
def restore():
 assert REQ["seed_head"]==SEED and REQ["bank"]==BANK and REQ["total_budget_minutes"]==480 and REQ["train_only"] and not REQ["production_promotion"]
 assert STAGE in range(1,5) and int(os.environ["GITHUB_RUN_ATTEMPT"])==1
 if STAGE==1:
  raw=download(AID,DIG,RUN,COMMIT)
  with zipfile.ZipFile(io.BytesIO(raw)) as z:b=z.read("qmoe2-recovery/head-recovered.qm2");old=json.loads(z.read("qmoe2-recovery/REPORT.json"))
  assert sha(b)==SEED==old["final_archive"]["sha256"]
  history=[];parent=SEED
 else:
  run=int(os.environ["GITHUB_RUN_ID"]);commit=os.environ["GITHUB_SHA"]
  a=json.loads(api(f"/actions/runs/{run}/artifacts?per_page=100"))["artifacts"]
  # Resume the most recent successfully exported checkpoint from this run only.
  found=[x for x in a if x["name"]==f"qmoe2-night-stage-{STAGE-1}" and not x["expired"]];assert len(found)==1
  f=found[0];raw=download(f["id"],f["digest"].removeprefix("sha256:"),run,commit)
  with zipfile.ZipFile(io.BytesIO(raw)) as z:
   b=z.read("BEST.qm2");old=json.loads(z.read("REPORT.json"))
  assert old["seed_head"]==SEED and old["bank"]==BANK and old["stage"]==STAGE-1
  assert sha(b)==old["best_archive"]["sha256"]
  history=old["history"];parent=sha(b)
 (O/"BEST.qm2").write_bytes(b)
 states,small=parse(b);return states,small,history,parent
def features():
 import head_direct_worker as h
 assert h.S4==BANK
 a=h.all_data("AD4",1);ps,ts,by,order=h.groups(1)
 keys=[(i,j) for i in order for j in by[i]];assert len(keys)==len(a[0])==3784
 rowmap={tuple(ps[i]):k for k,(i,j) in enumerate(keys) if ts[j][1]==0 and bool(a[11][k])}
 rows=[dict(index=i,prompt=p,reference=h.DEC(g,True).decode("utf8"),x=a[0][rowmap[tuple(ids)]].clone()) for i,ids,g,p,cap in h.PLAN]
 assert len(rows)==284 and len({r["index"] for r in rows})==284 and all(r["x"].shape==(320,) for r in rows)
 # Fixed TRAIN-only split. Keep prior 8 pilot test rows in screen, not gradient batches.
 perm=np.random.default_rng(20261211).permutation(len(rows));screen=list(perm[24:32])+list(perm[32:40]);audit=list(perm[40:80]);train=list(perm[:24])+list(perm[80:])
 assert len(train)==228 and len(screen)==16 and len(audit)==40
 assert len(set(train+screen+audit))==284
 return [[rows[int(i)] for i in x] for x in (train,screen,audit)]
def chunks(rows,n=8):
 for i in range(0,len(rows),n):yield rows[i:i+n]
def copy_state(a):
 return dict(q=a["q"].copy(),s=a["s"].copy(),mask=a["mask"],shape=a["shape"],n=a["n"])
def load_params(model,bridge,states,small):
 params=dict(model.named_parameters());params["calibri_bridge.weight"]=bridge.weight
 assert set(params)==set(states)|set(small)
 with T.no_grad():
  for k,p in params.items():
   p.requires_grad_(False);p.grad=None
   p.copy_(q.decoded(states[k]) if k in states else T.from_numpy(small[k]))
 return params
def word(s):return re.findall(r"[а-яёa-z]+",s.lower())
def summarize(items,tok):
 exact=words=allroles=lcp=bad=0;repeats=0;unique=set()
 for r in items:
  a=word(r["reference"]);b=word(r["text"]);exact+=r["exact"];unique.add(r["text"])
  words+=sum((collections.Counter(a)&collections.Counter(b)).values())
  allroles+=bool(a) and all(x in b for x in a)
  x=tok.encode(r["reference"],add_special_tokens=False);y=tok.encode(r["text"],add_special_tokens=False)
  for u,v in zip(x,y):
   if u!=v:break
   lcp+=1
  bad+=("\ufffd" in r["text"]) or not bool(b)
  pairs=list(zip(y,y[1:]));repeats+=len(pairs)-len(set(pairs))
 return dict(exact=exact,matched_words=words,all_reference_words=allroles,lcp=lcp,bad_text=bad,repeat_excess=repeats,distinct_outputs=len(unique),rows=len(items),eos=sum(r["eos"] for r in items))
@T.no_grad()
def evaluate(rows,tok,m,b,generate=True):
 total=0.;n=0;correct=0;first=0;samples=[]
 for rr in chunks(rows):
  a=q.evaluation(rr,tok,m,b,generate);total+=a["ce"]*a["tokens"];n+=a["tokens"];correct+=a["correct"];first+=a["first"]
  if generate:samples+=a["examples"]
 out=dict(ce=total/n,tokens=n,correct=correct,first=first,rows=len(rows))
 if generate:out.update(summarize(samples,tok));out["examples"]=samples
 return out
def rank(a):
 # Actual free text dominates; CE only breaks ties in useful generation.
 # Distinct output count alone never rewards random gibberish.
 return (a["exact"],a["all_reference_words"],a["matched_words"],a["lcp"],-a["bad_text"],-a["repeat_excess"],-a["ce"])
def loss(rows,tok,m,b):
 z,logits,y=q.batch(rows,tok,m,b)
 # Give the first token a little extra weight; use full word sequences and EOS.
 return z+.35*F.cross_entropy(logits[:,0],y[:,0])
@T.no_grad()
def probe(rows,tok,m,b):
 return float(loss(rows,tok,m,b))
@T.no_grad()
def get_teacher_inputs(teacher,tok,train):
 # Cache actual teacher inputs, shared for repeated q/k/v and gate/up projections.
 modules={n+".weight":v for n,v in teacher.named_modules() if isinstance(v,T.nn.Linear)}
 names={id(p):k for k,p in teacher.named_parameters()}
 samples={};hooks=[]
 for n,v in modules.items():
  key=names.get(id(v.weight))
  if key is None:continue
  def hook(mod,inp,key=key):
   x=inp[0].detach().reshape(-1,inp[0].shape[-1]).float()
   # Deterministic evenly spaced sample. At most 128 real activations per matrix.
   if len(x)>16:x=x[T.linspace(0,len(x)-1,16).long()]
   if sum(len(s) for s in samples.get(key,[]))<128:samples.setdefault(key,[]).append(x.clone())
  hooks.append(v.register_forward_pre_hook(hook))
 texts=recovery.TRAIN+[r["prompt"]+"\n"+r["reference"] for r in train[:20]]
 for text in texts[:16]:
  ids=T.tensor([tok.encode(text,add_special_tokens=False)])
  teacher(ids,use_cache=False)
 for h in hooks:h.remove()
 result={k:T.cat(v,0)[:128].contiguous() for k,v in samples.items()}
 return result
@T.no_grad()
def local_repair(a,p,target,x,strength):
 # Minimize output error on actual teacher activation samples. The teacher
 # matrix is immutable, never used as a mutable master weight of the student.
 # Select direct +/-1 code moves on the existing lattice using exact local
 # quadratic cost; accept each output row only if measured MSE decreases.
 rows,cols=a["shape"];assert cols%32==0
 assert x.shape[1]==cols
 xx=x.T.contiguous();diag=(x*x).sum(0).clamp_min(1e-12)
 codes=a["q"].reshape(rows,cols);sc=a["s"].reshape(rows,cols//32);mask=a["mask"].reshape(rows,cols//32)
 changed=0;oldloss=0.;newloss=0.;step=256
 for i in range(0,rows,step):
  j=min(i+step,rows)
  old=T.from_numpy(codes[i:j].copy()).float();s=T.from_numpy(sc[i:j].copy()).float();lim=T.from_numpy(np.where(mask[i:j],2,1)).repeat_interleave(32,1)
  scale=s.repeat_interleave(32,1);w=old*scale;wt=target[i:j].detach().float()
  e=(w-wt)@xx;err=(e*e).sum(1);g=e@x
  plus=2*g*scale+diag*scale.square();minus=-2*g*scale+diag*scale.square()
  plus=T.where(old<lim,plus,float("inf"));minus=T.where(old>-lim,minus,float("inf"))
  cost=T.minimum(plus,minus);sign=T.where(plus<=minus,1.,-1.)
  v,idx=cost.reshape(j-i,-1,32).min(-1)
  # One coordinate per group, sparse group subset when steps are aggressive.
  moves=T.zeros_like(cost).reshape(j-i,-1,32)
  pick=(v<0)
  if strength<1:
   group_order=T.argsort(v,dim=1);keep=max(1,int(v.shape[1]*strength))
   keepmask=T.zeros_like(pick);keepmask.scatter_(1,group_order[:,:keep],True);pick=pick&keepmask
  sg=sign.reshape(j-i,-1,32).gather(2,idx[:,:,None]).squeeze(2)
  moves.scatter_(2,idx[:,:,None],(sg*pick)[:,:,None]);new=old+moves.reshape(j-i,cols)
  e2=(new*scale-wt)@xx;err2=e2.square().sum(1)
  accept=err2<err
  new=T.where(accept[:,None],new,old)
  # Small scale update on actual residual (one scalar per group), exact row acceptance.
  er=(new*scale-wt)@xx;gg=(er@x*new).reshape(j-i,-1,32).sum(-1)
  dg=(new.square()*diag).reshape(j-i,-1,32).sum(-1).clamp_min(1e-12)
  s2=(s-(gg/dg).clamp(-.03*s,.03*s)).clamp_min(6e-8).half().float()
  er2=(new*s2.repeat_interleave(32,1)-wt)@xx
  s=T.where((er2.square().sum(1)<er.square().sum(1))[:,None],s2,s)
  final=(new*s.repeat_interleave(32,1)-wt)@xx
  oldloss+=float(err.sum());newloss+=float(final.square().sum())
  changed+=int((new!=old).sum())
  codes[i:j]=new.to(T.int8).numpy();sc[i:j]=s.half().numpy()
 p.copy_(q.decoded(a))
 return dict(code_changes=changed,local_mse_before=oldloss/(rows*len(x)),local_mse_after=newloss/(rows*len(x)))
def direct_update(p,a,acc,rate):
 # INT8 residual, gradient-normalized. Limit to one move per group and
 # require a negative first-order direction; scales remain FP16.
 g=p.grad.detach().numpy().reshape(-1,32)
 n=np.sqrt((g*g).mean(1,keepdims=True))+1e-12
 inc=np.clip(np.rint(-rate*g/n),-16,16).astype(np.int16)
 v=acc.astype(np.int16)+inc;old=a["q"];lim=np.where(a["mask"],2,1)[:,None]
 eligible=((v>=64)&(old<lim)&(g<0))|((v<=-64)&(old>-lim)&(g>0))
 scores=np.where(eligible,np.abs(v),-1);idx=scores.argmax(1);r=np.arange(len(old));moves=np.zeros_like(old)
 good=scores[r,idx]>=64;moves[r[good],idx[good]]=np.sign(v[r[good],idx[good]]).astype(np.int8)
 new=(old+moves).astype(np.int8);assert (np.abs(new)<=lim).all()
 acc[:]=np.clip(v-64*moves.astype(np.int16),-127,127).astype(np.int8)
 sg=(g*new).sum(1,keepdims=True);den=(np.abs(g)*np.abs(new)).sum(1,keepdims=True)+1e-12
 a["s"]=np.maximum((a["s"].astype(np.float32)*np.exp(-.001*sg/den)).astype(np.float16),np.float16(6e-8));a["q"]=new
 with T.no_grad():p.copy_(q.decoded(a))
 p.grad=None;return int((new!=old).sum())
def direct_train(model,bridge,params,states,train,tok,group,acc,rng,steps,rate):
 keys=["calibri_bridge.weight"]+[k for k in group if k!="calibri_bridge.weight"]
 for p in params.values():p.requires_grad_(False);p.grad=None
 for k in keys:params[k].requires_grad_(True)
 for k in keys:
  if k not in acc:acc[k]=np.zeros_like(states[k]["q"],np.int8)
 accepted=0;changes=0;rejected=0
 for i in range(steps):
  if left()<100:break
  rr=[train[int(j)] for j in rng.choice(len(train),4,replace=False)]
  # Accept step only if measured loss on this minibatch does not rise.
  z=loss(rr,tok,model,bridge);before=float(z.detach());z.backward()
  backups={k:copy_state(states[k]) for k in keys};n=0
  for k in keys:
   assert params[k].grad is not None
   n+=direct_update(params[k],states[k],acc[k],rate)
  after=probe(rr,tok,model,bridge)
  if math.isfinite(after) and after<=before+1e-5:
   accepted+=1;changes+=n
  else:
   rejected+=1
   for k in keys:
    states[k]=backups[k];acc[k]//=2
    with T.no_grad():params[k].copy_(q.decoded(states[k]))
  for k in keys:params[k].grad=None
 for k in keys:params[k].requires_grad_(False)
 return dict(steps=accepted+rejected,accepted=accepted,rejected=rejected,code_changes=changes,group=keys)
def checkpoint(states,small,report,metrics):
 a=q.archive(O/"BEST.qm2",states,small,extra=dict(bridge_input=320,bridge_prefix_tokens=2,hidden=576,raw_prompt_input=False,source_head=SEED,core_bank=BANK))
 report.update(best_archive=a,best_screen=metrics);save("REPORT.json",report)
 return a
def main():
 states,small,history,parent=restore()
 report=dict(status="initializing",stage=STAGE,seed_head=SEED,parent_head=parent,bank=BANK,train_only=True,production_promotion=False,history=history,limitations="Reference PyTorch CPU decoder, frozen native CORE TRAIN cached representations. No native compressed kernel, no independent DEV/EXAM. Teacher original SmolLM2 weak in Russian. Weights remain same ternary/five-level lattice; FP16 scales; optimizer INT8 transient. Physical bpp is measured, not fixed exactly.")
 # Ensure a resumable report immediately after seed restoration.
 report["best_archive"]=dict(sha256=q.sha(O/"BEST.qm2"),bytes=(O/"BEST.qm2").stat().st_size,parameters=134883648,bpp=8*(O/"BEST.qm2").stat().st_size/134883648)
 save("REPORT.json",report)
 train,screen,audit=features();report["split"]={k:[r["index"] for r in v] for k,v in (("train",train),("screen",screen),("audit",audit))}
 path=snapshot_download(q.MODEL,revision=q.REV,allow_patterns=["*.safetensors","config.json","generation_config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.json","merges.txt"],max_workers=2)
 assert Path(path).name==q.REV
 tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
 teacher=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=T.float32,attn_implementation="eager").eval()
 for p in teacher.parameters():p.requires_grad_(False)
 teacher_params=dict(teacher.named_parameters());xs=get_teacher_inputs(teacher,tok,train)
 model=AutoModelForCausalLM.from_config(teacher.config,attn_implementation="eager").eval();bridge=T.nn.Linear(320,1152,bias=False)
 params=load_params(model,bridge,states,small)
 assert len(params)==len(states)+len(small) and set(teacher_params)==set(params)-{"calibri_bridge.weight"}
 # All decoder matrices have actual teacher activations (tied embedding via lm_head).
 assert set(states)-{"calibri_bridge.weight"}<=set(xs),(set(states)-set(xs))
 report["teacher_activation_matrices"]=len(xs);report["status"]="running"
 best=evaluate(screen,tok,model,bridge);report["stage_initial"]=best
 report["initial_audit"]=evaluate(audit,tok,model,bridge)
 report["initial_standalone"]=recovery.evaluate(model,tok)
 report["best_screen"]=best;save("REPORT.json",report)
 # Single active candidate. No parallel branches; accepted best is the next parent.
 layer_groups=[]
 for i in range(model.config.num_hidden_layers):
  layer_groups.append([k for k in states if k.startswith(f"model.layers.{i}.")])
 layer_groups.append([k for k in states if k in teacher_params and not k.startswith("model.layers.")])
 assert sum(map(len,layer_groups))==211 and all(layer_groups)
 rng=np.random.default_rng(20261212+STAGE);acc={};epoch=0;stale=0;groupcursor=0
 while left()>210:
  epoch+=1;tick=time.time();record=dict(stage=STAGE,round=epoch,parent=report["best_archive"]["sha256"])
  # Early stages repair sequential layers, later stages emphasize CORE-conditioned language.
  # Each trial is composed of a bounded set of local layer repairs and direct training.
  do_local=(epoch%3==1 if STAGE<=2 else epoch%6==1)
  local=[];totalchanges=0
  if do_local:
   # Iterate every layer in order across windows. Use all matrices in a group.
   for _ in range(3 if STAGE==1 else 2):
    if left()<160:break
    grp=layer_groups[groupcursor%len(layer_groups)];groupcursor+=1
    for k in grp:
     if left()<150:break
     a=local_repair(states[k],params[k],teacher_params[k],xs[k],.25 if stale<4 else .10)
     local.append(dict(matrix=k,**a));totalchanges+=a["code_changes"]
     acc.pop(k,None)
  group=layer_groups[groupcursor%len(layer_groups)];groupcursor+=1
  # Alternate bridge-only and one decoder block + bridge. Avoid simultaneous full-model instability.
  if epoch%4==0:group=[]
  rec=direct_train(model,bridge,params,states,train,tok,group,acc,rng,12 if STAGE<=2 else 20,8 if stale<4 else 4)
  totalchanges+=rec["code_changes"];record.update(local=local,direct=rec,total_code_changes=totalchanges)
  trial=evaluate(screen,tok,model,bridge);record["screen"]={k:v for k,v in trial.items() if k!="examples"}
  accepted=rank(trial)>rank(best)
  record.update(accepted=accepted,seconds=time.time()-tick)
  history.append(record)
  if accepted:
   stale=0;best=trial
   checkpoint(states,small,report,best)
   record["accepted_sha"]=report["best_archive"]["sha256"]
  else:
   stale+=1
   states,small=parse((O/"BEST.qm2").read_bytes());load_params(model,bridge,states,small)
   # Reset residuals on rollback; rejected states must not influence next parent.
   acc={}
  report.update(rounds=epoch,accepted_total=sum(x["accepted"] for x in history),remaining_seconds=max(0,int(left())),history=history)
  save("REPORT.json",report)
  print("NIGHT_ROUND",STAGE,epoch,"accepted",accepted,"exact",trial["exact"],"words",trial["matched_words"],"ce",trial["ce"],"changes",totalchanges,flush=True)
 # Assess the selected exact serialized HEAD and CORE dependence. No test row used in gradients.
 states,small=parse((O/"BEST.qm2").read_bytes());load_params(model,bridge,states,small)
 report["final_screen"]=evaluate(screen,tok,model,bridge)
 report["final_audit"]=evaluate(audit,tok,model,bridge)
 report["final_standalone"]=recovery.evaluate(model,tok)
 shuffled=[dict(r,x=audit[(i+7)%len(audit)]["x"]) for i,r in enumerate(audit)]
 zero=[dict(r,x=T.zeros_like(r["x"])) for r in audit]
 report["causal_control"]={"real":evaluate(audit,tok,model,bridge,False),"shuffled":evaluate(shuffled,tok,model,bridge,False),"zero":evaluate(zero,tok,model,bridge,False)}
 report["status"]="complete";save("REPORT.json",report)
 print("QMOE2_NIGHT_RESULT",json.dumps({k:report[k] for k in ("stage","status","rounds","accepted_total","best_archive","final_screen","final_audit","causal_control") if k in report},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
