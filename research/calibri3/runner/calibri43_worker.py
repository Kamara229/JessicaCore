"""C43: distinct training objectives, on-policy errors, exploratory lineage.
Only a fully attested, no-regression physical pair can replace selected.
"""
import os,time,hashlib,struct,math,gc,json
import numpy as np
import torch as T
import calibri42_night_worker as w
import calibri42_night_base as b
from calibri43_joint import joint
from calibri43_full_shadow import Shadow
Q=w.Q;C=w.C;ST=w.ST
def save(report):w.update_report(report)
def actual_errors(bank,head,rng):
 # Real greedy prefixes; after first divergence do not assign an arbitrary
 # gold suffix. Only an unambiguous duplicate insertion has a recovery label.
 items=w.balanced(w.UP,rng,6);active=[(r,list(r["p"]),0) for r in items]
 rows=[];trace=[]
 for _ in range(6):
  if not active:break
  vals=[]
  for j in range(0,len(active),12):
   vals+=b.native_read(bank,[p for r,p,k in active[j:j+12]],head)
  nxt=[]
  for (r,p,k),(_,z,_) in zip(active,vals):
   y=int(r["g"][k]);bad=int(z[0].argmax())
   trace.append(dict(prefix=p,expected=y,generated=bad))
   if bad!=y:
    rows.append((tuple(p),0,y,"actual_error",bad))
    if k>0 and bad==p[-1] and bad!=2 and y!=2:
     rows.append((tuple(p+[bad]),0,y,"duplicate_recovery",None))
   elif y!=2 and k+1<len(r["g"]):
    nxt.append((r,p+[bad],k+1))
  active=nxt
 return rows,trace
def sample(bank,head,rng):
 err,trace=actual_errors(bank,head,rng);rng.shuffle(err)
 rows=err[:24]
 for i in rng.choice(len(b.DES[0]),12,replace=False):
  p,s,y,_,_=b.DES[0][int(i)];rows.append((p,s,y,"replay",None))
 for i in rng.choice(len(b.DES[1]),12,replace=False):
  p,s,y,_,_=b.DES[1][int(i)];rows.append((p,s,y,"replay",None))
 for kind,n in (("corpus",20),("logic",12)):
  pool=[r for r in w.UP if (r["cat"]=="logic")==(kind=="logic")]
  for r in [pool[int(i)] for i in rng.choice(len(pool),n,replace=False)]:
   k=int(rng.integers(len(r["g"]))) if rng.random()>.25 else len(r["g"])-1
   p,s,y,_,_=w.desc(r,k);rows.append((p,s,y,kind,None))
 return rows,trace
def screen(bank,head,depth,path):
 return w.generation_depth(bank,head,w.wn.NATURAL_TRAIN[:4]+b.EXTRA[:4],depth,path)["all"]
def skey(q,s):
 return q["score"]+8*s["exact"]+.2*s["prefix_tokens"]-.8*s["early_eos"]-.5*s["repeat"]
def gate(r,a):
 m=r["metrics"];am=a["metrics"];n=r["natural"];an=a["natural"]
 return (w.fullgood(r,a) and all(m[k]>=am[k] for k in ("exact","utf8","correct_role_words","complete_sentences","exact_class"))
 and n["exact"]>=an["exact"] and n["early_eos"]<=an["early_eos"]
 and r["legacy"]["correct"]>=a["legacy"]["correct"] and r["extended"]["exact"]>=a["extended"]["exact"]
 and r["augmented"]["exact"]>=a["augmented"]["exact"] and r["objective"]>=a["objective"])
def ablation(bank,head,depth):
 os.environ["C4_BETA_DEPTH"]=str(depth)
 rng=np.random.default_rng(411)
 rows=[b.DES[1][int(i)] for i in rng.choice(len(b.DES[1]),24,replace=False)]
 rows += [(tuple(p+g[:j]),0,g[j],1.,j==0) for _,p,g,_,_ in w.wn.NATURAL_TRAIN[:8] for j in sorted({0,len(g)//2,len(g)-1})]
 ps=list(dict.fromkeys(r[0] for r in rows));tail={};native={}
 for j in range(0,len(ps),12):
  pp=ps[j:j+12];v,tr=b.trace_call(lambda:b.native(b.M,bank,[list(p) for p in pp],"tail7"),len(pp))
  for p,(_,t),f in zip(pp,v[0],tr):tail[p]=(t,f[:320].copy())
  native.update(zip(pp,b.native_read(bank,[list(p) for p in pp],head)))
 net=Shadow((),bank,first_layer=6);_,*weights=b.load(head)
 out={};err=0.
 with T.no_grad():
  for scale in (1.,.5,0.):
   correct=0;ce=[];eos=0;net.sparse_scale=scale
   for p,s,y,_,_ in rows:
    z=b.logits_joint(net,p,tail[p],*weights).numpy()
    if scale==1.:
     nz=native[p][1];err=max(err,float(np.max(np.abs(z-nz))));assert np.array_equal(z.argmax(-1),nz.argmax(-1))
    c,m=b.score(z[s],y);ce.append(c);correct+=int(m>0);eos+=int(y!=2 and z[s].argmax()==2)
   out[str(scale)]=dict(rows=len(rows),correct=correct,ce=float(np.mean(ce)),premature_eos=eos)
 assert err<=.001,err
 return dict(scores=out,parity=err)
def physical(bank,head):
 names=("ADAPTER.bin","CONTEXT","CORE.bin","GT.bin","LEGACY.bin","NRA_BALANCE.bin","NRA_GRAPH.bin","NRA_JOINT.bin","RECIPE","ROLE")
 total=bank.stat().st_size+head.stat().st_size+sum((b.R/n).stat().st_size for n in names)
 return dict(weight_bytes=total,core_parameters=133693440,physical_bpp=8*total/133693440,bank_bytes=bank.stat().st_size,head_bytes=head.stat().st_size)
def main():
 b.assert_inputs();corpus=w.read(C/"CORPUS.json");assert corpus["schema"]==1 and corpus["train_target_tokens"]>=w.REQ["corpus_min_unique_target_tokens"]
 w.shutil.copy2(C/"CORPUS.json",Q/"CORPUS.json");w.install(corpus);w.preflight(corpus)
 src=C/("arch_source" if ST==1 else "resume");anchor=w.read(src/"SELECTION.json");depth=int(anchor.get("depth",8))
 selected=Q/"selected";w.cp(src,selected,anchor)
 probe=w.sample_desc(w.SEL,np.random.default_rng(741),4);rng=np.random.default_rng(430000+ST)
 oldprobe=[b.DES[0][i] for i in np.random.default_rng(742).choice(len(b.DES[0]),48,replace=False)]+[b.NAT[i] for i in np.random.default_rng(743).choice(len(b.NAT),48,replace=False)]
 bank=selected/"BANK.c3pk";head=selected/"HEAD";q0=w.quick(bank,head,depth,probe,oldprobe);s0=screen(bank,head,depth,Q/"initial_screen.json")
 report=dict(status="running",experiment="C43",request_id=w.REQ["request_id"],stage=ST,train_only=True,production_promotion=False,corpus_sha=w.digest(Q/"CORPUS.json"),corpus_target_tokens=corpus["train_target_tokens"],rounds=[],training=dict(target_exposures={},unique_corpus_prefixes=set()),depth_comparison={},initial=anchor,selected=anchor,initial_quick=q0,initial_screen=s0,physical_initial=physical(bank,head),limitations="Native exact NRA forward and approximate clipped projected finite-difference VJP; NRA weights frozen. Full graph must pass parity and gradient checks, otherwise native boundary. Exploratory candidates never promoted without native full gate.")
 if ST==2:report["previous"]=w.read(C/"PREVIOUS.json")
 save(report);report["initial_ablation"]=ablation(bank,head,depth);save(report)
 print("C43_INITIAL",json.dumps(dict(physical=report["physical_initial"],ablation=report["initial_ablation"])),flush=True)
 explore=selected;best=selected;bestkey=skey(q0,s0);full_allowed=True
 for rnd in range(100*ST+1,100*ST+100):
  if b.left()<4300:break
  bank=explore/"BANK.c3pk";head=explore/"HEAD";os.environ["C4_BETA_DEPTH"]=str(depth)
  samples,trace=sample(bank,head,rng)
  mode=("attenuate","distill","joint")[(rnd-1)%3] if ST==1 else ("errors","joint","thinking")[(rnd-1)%3]
  dst=Q/f"round_{rnd:03d}";dst.mkdir();w.save(dst/"ON_POLICY.json",trace)
  try:
   raw,hh,info=joint(bank,head,samples,rnd,mode,depth,full_allowed)
  except (RuntimeError,AssertionError,OSError) as exc:
   print("C43_ROUND_FAILURE",rnd,str(exc),flush=True);full_allowed=False
   report["rounds"].append(dict(round=rnd,mode=mode,failed=str(exc),accepted=False,steps=0));save(report);continue
  if info["fallback"]:full_allowed=False
  w.atomic(dst/"BANK.c3pk",raw);w.atomic(dst/"HEAD",hh)
  used=info.pop("used")
  for p,s,y,kind in used:
   t=report["training"];t["target_exposures"][kind]=t["target_exposures"].get(kind,0)+1
   if kind in ("corpus","logic","actual_error","duplicate_recovery"):t["unique_corpus_prefixes"].add(hashlib.sha256(struct.pack("<"+"I"*(len(p)+2),*p,s,y)).hexdigest())
  q=w.quick(dst/"BANK.c3pk",dst/"HEAD",depth,probe,oldprobe);ss=screen(dst/"BANK.c3pk",dst/"HEAD",depth,dst/"SCREEN.json")
  key=skey(q,ss);ev=dict(round=rnd,steps=info["steps"],info=info,quick=q,screen=ss,key=key,accepted=False,bank_sha=w.digest(dst/"BANK.c3pk"),head_sha=w.digest(dst/"HEAD"))
  if w.good(q,q0) and ss["special"]==0 and ss["utf8"]>=s0["utf8"] and key>bestkey:
   explore=dst;best=dst;bestkey=key;ev["exploration_accepted"]=True
  report["rounds"].append(ev);save(report);print("C43_ROUND",json.dumps({k:v for k,v in ev.items() if k!="info"}|dict(full=info["full"],layers=info["layers"],parity=info["initial_parity"],fallback=info["fallback"])),flush=True)
  gc.collect()
 # Reserve native full validation; exploratory lineage is not a selected checkpoint.
 if best!=selected and b.left()>2000:
  full=w.eval_full(best,depth,w.rows_at(selected/"generation"))
  if full is not None:
   full.update(round=int(best.name.split("_")[-1]),depth=depth,quick=w.quick(best/"BANK.c3pk",best/"HEAD",depth,probe,oldprobe))
   report["final_proposal"]=full
   if gate(full,anchor):
    check=ablation(best/"BANK.c3pk",best/"HEAD",depth)
    if check["scores"]["0.0"]["correct"]>=report["initial_ablation"]["scores"]["0.0"]["correct"] and physical(best/"BANK.c3pk",best/"HEAD")["weight_bytes"]<=report["physical_initial"]["weight_bytes"]:
     w.cp(best,selected,full);report["selected"]=full
     for ev in report["rounds"]:
      if ev["round"]==full["round"]:ev["accepted"]=True
   save(report)
 bank=selected/"BANK.c3pk";head=selected/"HEAD";report["physical_final"]=physical(bank,head)
 if b.left()>250:report["final_ablation"]=ablation(bank,head,depth)
 if ST==2:
  report["depth_diagnostics"]={}
  for k in (1,2,4,8):
   if b.left()<300:break
   v=w.generation_depth(bank,head,w.wn.NATURAL_HOLD+b.FRESH,k,selected/f"holdout_depth_{k}.json");report["depth_diagnostics"][str(k)]=v;save(report);print("C43_DEPTH",k,json.dumps(v),flush=True)
  if b.left()>400:
   os.environ["C4_BETA_DEPTH"]=str(depth);rr=[]
   for row in w.corpus_plan(w.HOLD,999,3):
    if b.left()<160:break
    rr+=w.wn.natural_eval(bank,head,[row])
   if rr:w.save(selected/"new_independent.json",rr);report["new_independent"]=w.wn.natural_metrics(rr)
 report["status"]="complete";report["training"]["unique_corpus_count"]=len(report["training"]["unique_corpus_prefixes"])
 assert w.digest(bank)==report["selected"]["bank_sha"] and w.digest(head)==report["selected"]["head_sha"]
 save(report);print("C43_RESULT",json.dumps({k:v for k,v in report.items() if k not in ("rounds","training","previous")}),flush=True)
 print("C43_EXPOSURE",json.dumps({k:v for k,v in report["training"].items() if k!="unique_corpus_prefixes"}),flush=True)
 b.assert_inputs()
if __name__=="__main__":main()
