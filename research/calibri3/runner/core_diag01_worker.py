"""CORE-DIAG-01: no training. Exact cached full vocabulary counterfactuals,
native free-generation controls with zero/constant HEAD input equivalent.
All interventions are diagnostic; no replacement of source model.
"""
from head_direct_worker import *
import re
O2=O/"core_diag";O2.mkdir(exist_ok=True)
GI=read(O/"GFL_IDENTITY.json");SEED=GI["seed_head"];S=O/"candidates"/SEED
assert digest(S/"HEAD")==SEED and digest(A4)==GI["bank"]==S4
H=parse_head((S/"HEAD").read_bytes());assert all(q[0]==IDS for q in H)
D=T.tensor(np.stack([v[1] for v in H]));Z=T.tensor(np.stack([v[2] for v in H]))
NAMES=["x","base","ol","om","lp","rr","slot"]
def clone(a):return list(a)
def stats(a,d=D,z=Z,head=True):
 v,lse,om=logits(tuple(a),d,z)
 y=a[7];gy=v.gather(1,y[:,None])[:,0]
 rival=T.maximum(v.masked_fill(F.one_hot(y,len(U)).bool(),-1e9).max(1).values,om)
 ce=lse-gy;m=gy-rival
 winner=v.argmax(1);inside=v.max(1).values>om
 # Actual ID of a winner outside U not reconstructed from aggregate.
 pred=T.where(inside,winner,T.full_like(winner,-1))
 return dict(ce=ce,margin=m,pred=pred)
def summarize(a,s):
 c,m=s["ce"],s["margin"];w=a[8]
 return dict(rows=len(c),ce=float((c*w).sum()/w.sum()),correct=int((m>0).sum()),median_margin=float(m.median()),outside_U=int((s["pred"]<0).sum()))
def score_condition(a,base,b,d=D,z=Z,donor=None):
 v=stats(b,d,z)
 out=summarize(a,v)
 out.update(lost=int(((base["margin"]>0)&(v["margin"]<=0)).sum()),gained=int(((base["margin"]<=0)&(v["margin"]>0)).sum()),changed_known_winner=int(((base["pred"]>=0)&(v["pred"]!=base["pred"])).sum()))
 if donor is not None:
  valid=(a[7]!=a[7][donor])
  out["donor_target_diff"]=int(valid.sum())
  out["donor_target_wins"]=int(((v["pred"]==a[7][donor])&valid).sum())
 return out
def context_off(b):
 b[4]=T.full_like(b[4],-1e9);b[5]=T.zeros_like(b[5])
def base_off(b):
 b[1]=T.zeros_like(b[1]);b[2]=T.full_like(b[2],math.log(int(OUT.sum())));b[3]=T.zeros_like(b[3])
def permute(a,seed):
 gen=T.Generator().manual_seed(seed);p=T.arange(len(a[0]))
 for k in (0,1):
  ix=T.where(a[6]==k)[0]
  if len(ix)>1:
   order=ix[T.randperm(len(ix),generator=gen)];p[order]=order.roll(1)
 return p
def const_inputs(a,seed=None):
 x=a[0];out=T.empty_like(x);g=T.Generator().manual_seed(7401 if seed is None else seed)
 for k in (0,1):
  ix=T.where(a[6]==k)[0]
  if not len(ix):continue
  q=x[ix].mean(0) if seed is None else T.randn(320,generator=g)
  q=q-q.mean();q=q/q.norm().clamp_min(1e-10)
  out[ix]=q*x[ix].norm(dim=1).median()
 return out
def analyze(a):
 a=list(a);base=stats(a);r={"original":summarize(a,base)}
 zero=T.zeros_like(Z)
 for label,head,ctx,bas in [("without_HEAD",False,True,True),("base_only",False,False,True),("HEAD_only",True,False,False),("without_CONTEXT",True,False,True),("CONTEXT_only",False,True,False)]:
  b=clone(a)
  if not ctx:context_off(b)
  if not bas:base_off(b)
  r[label]=score_condition(a,base,b,D,Z if head else zero)
 b=clone(a);b[0]=const_inputs(a);r["constant_HEAD_input"]=score_condition(a,base,b)
 b=clone(a);b[0]=const_inputs(a);base_off(b);context_off(b);r["constant_HEAD_only"]=score_condition(a,base,b)
 r["random_HEAD_input"]=[];r["shuffled_HEAD_input"]=[];r["shuffled_base_only"]=[];r["shuffled_CONTEXT_only"]=[];r["shuffled_all_CORE_outputs"]=[];r["shuffled_HEAD_only"]=[]
 for seed in range(5):
  p=permute(a,20261211+seed)
  b=clone(a);b[0]=const_inputs(a,seed+5500);r["random_HEAD_input"].append(score_condition(a,base,b))
  b=clone(a);b[0]=a[0][p];r["shuffled_HEAD_input"].append(score_condition(a,base,b,donor=p))
  b=clone(a)
  for j in (1,2,3):b[j]=a[j][p]
  r["shuffled_base_only"].append(score_condition(a,base,b,donor=p))
  b=clone(a)
  for j in (4,5):b[j]=a[j][p]
  r["shuffled_CONTEXT_only"].append(score_condition(a,base,b,donor=p))
  b=clone(a)
  for j in range(6):b[j]=a[j][p]
  r["shuffled_all_CORE_outputs"].append(score_condition(a,base,b,donor=p))
  b=clone(a);b[0]=a[0][p];base_off(b);context_off(b);r["shuffled_HEAD_only"].append(score_condition(a,base,b,donor=p))
 return r
def parity():
 # Check the restored learned HEAD against native context_scores, not just
 # the historical zero-expansion parity.
 sample=PLAN[:12]+PLAN[100:112];ps=[r[1] for r in sample]
 actual=native_read(A4,ps,S/"HEAD");base=native_read(A4,ps);err=0.;n=0
 for row,(_,nz,_),(q,bz,ctx) in zip(sample,actual,base):
  for k in (0,1):
   x,lp,rr=pointer(row[1],q,ctx,k);v=T.tensor(bz[k])
   delta=F.linear(F.gelu(F.linear(T.tensor(x),D[k])),Z[k,:,:64],Z[k,:,64])
   v=v.index_add(0,T.tensor(IDS),delta)
   logz=v.logsumexp(0);v[UI]=T.logaddexp(v[UI],logz+T.tensor(lp))+T.tensor(rr)
   err=max(err,float(np.max(np.abs(v.numpy()-nz[k]))));n+=1
   assert int(v.argmax())==int(nz[k].argmax()),("native argmax mismatch",row[0],k)
 assert err<.003,("native parity",err)
 return dict(contexts=len(ps),slots=n,max_logit_error=err)
def metrics(rows):
 out=dict(rows=len(rows),first=0,exact=0,utf8=0,repeat=0,sentences=0,subject=0,action=0,object=0,complete_sentences=0)
 for r in rows:
  out["first"]+=bool(r["first_correct"]);out["exact"]+=bool(r["exact_tokens"]);out["utf8"]+=bool(r["utf8_strict"]);out["repeat"]+=r["repeat_bigram_excess"]>0
  g=re.findall(r"[а-яё]+",r["reference"].casefold());w=re.findall(r"[а-яё]+",r["text"].casefold()) if r["utf8_strict"] and not r["unexpected_special"] else []
  if len(g)==3:
   out["sentences"]+=1;out["subject"]+=bool(w and w[0]==g[0]);out["action"]+=g[1] in w;out["object"]+=g[2] in w
   out["complete_sentences"]+=bool(w==g and r["text"].strip().casefold()==" ".join(g)+"." and r["raw_eos"] and r["utf8_strict"] and not r["unexpected_special"])
 return out
def load_rows(p,hs):
 rows={}
 for f in sorted(p.glob("batch_*.json")):
  q=read(f);assert q["head_sha"]==hs and q["bank_sha"]==S4
  for r in q["rows"]:
   key=(r["index"],r["mode"]);assert key not in rows;rows[key]=r
 return rows
def variants(school):
 # Physically represent fixed input HEAD as a bias-only module (round bias
 # once to FP16). CORE, base scores, and CONTEXT remain exactly as before.
 # This is NOT a full removal of the compressed model.
 ds=T.zeros_like(D);zs=T.zeros_like(Z)
 out={"zero_HEAD":head_bytes(ds,zs)}
 for label,seed in (("constant_HEAD",None),("random_fixed_HEAD",7401)):
  # Use initial contexts for slot 0; all actual slot 1 training contexts for
  # slot 1 to avoid relying on absent slot1 first-row labels.
  ix=school[11]|(school[6]==1);a=[v[ix] for v in school];q=const_inputs(a,seed)
  z=T.zeros_like(Z)
  for k in (0,1):
   x=q[T.where(a[6]==k)[0][0]]
   z[k,:,64]=F.linear(F.gelu(F.linear(x,D[k])),Z[k,:,:64],Z[k,:,64])
  out[label]=head_bytes(ds,z)
 for k,raw in out.items():
  p=O2/k;p.mkdir(exist_ok=True);atomic(p/"HEAD",raw)
 return {k:sha(v) for k,v in out.items()}
def report(vs,terminal=False):
 original=load_rows(S/"generation",SEED);assert len(original)==568
 r={}
 for name,hs in {"native_control":SEED,**vs}.items():
  p=O2/name/"generation";a=load_rows(p,hs);assert set(a)<=set(original)
  keys=sorted(a);b=[original[k] for k in keys];x=[a[k] for k in keys]
  r[name]=dict(head_sha=hs,baseline=metrics(b),intervention=metrics(x),full=len(a)==568,changed=sum(a[k]["tokens"]!=original[k]["tokens"] for k in keys),examples=[dict(index=k[0],mode=k[1],reference=original[k]["reference"],original=original[k]["text"],intervention=a[k]["text"]) for k in keys if a[k]["tokens"]!=original[k]["tokens"]][:16])
  if name=="native_control":assert not r[name]["changed"],"native free-generation control mismatch"
 common=set(original)
 for name,hs in vs.items():common&=set(load_rows(O2/name/"generation",hs))
 paired={"original":metrics([original[k] for k in sorted(common)])}
 for name,hs in vs.items():
  a=load_rows(O2/name/"generation",hs);paired[name]=metrics([a[k] for k in sorted(common)])
 save(O2/"REPORT.json",dict(status="terminal" if terminal else "running",train_only=True,training=False,production_promotion=False,seed_head=SEED,bank_sha=S4,static=read(O2/"STATIC.json"),native=r,common_native_rows=len(common),common_native=paired,remaining_seconds=max(0,int(left())),limitations="No learning, TRAIN only. Static interventions use gold prefixes; shuffled all paths are feature counterfactuals, not an actual runtime without CORE. Native fixed-input HEAD is FP16 bias-only with original base logits and CONTEXT active. Necessity of learned CORE representations is not proof of semantic generalization. No independent new-task test."))
def main():
 assert_inputs();assert digest(A4)==S4
 aa=[all_data("AD4",k) for k in (0,1)]
 with T.no_grad():
  if not (O2/"STATIC.json").exists():
   pr=parity();r={}
   for k,a in enumerate(aa):r[("legacy","school")[k]]=analyze(a)
   a=aa[1];r["school_first"]=analyze(tuple(v[a[11]] for v in a))
   assert r["school_first"]["original"]["rows"]==284
   assert r["school"]["original"]["correct"]==1512 and r["legacy"]["original"]["correct"]==1023
   save(O2/"STATIC.json",dict(parity=pr,conditions=r,method="Five seeded same-slot derangements, mean and norm-matched fixed random vectors; full vocab logsumexp and outside maximum retained. HEAD-only and CONTEXT-only are zero-base diagnostic ablations."))
  vs=variants(aa[1])
  save(O2/"VARIANTS.json",vs)
  # Reproduce unmodified native control first. Then round-robin identical
  # representative batches across every intervention, preserving matched rows.
  for b in (0,7,18,35,52,70):
   if left()<160:break
   generation(A4,S/"HEAD",O2/"native_control"/"generation",b);report(vs)
  priority=[0,7,18,35,52,70];order=priority+[i for i in range(71) if i not in priority]
  for b in order:
   if left()<200:break
   for name,hs in vs.items():
    if left()<160:break
    try:generation(A4,O2/name/"HEAD",O2/name/"generation",b)
    except subprocess.TimeoutExpired as e:
     save(O2/"TIMEOUT.json",dict(name=name,batch=b,seconds=e.timeout));report(vs,True);return
    report(vs)
  report(vs,True)
 assert_inputs();assert digest(S/"HEAD")==SEED and digest(A4)==S4
if __name__=="__main__":main()
