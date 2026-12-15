"""Adaptive physical-coordinate research on exact E3; TRAIN only.
Each iteration selects a bounded scientific task using observed results and wall time.
No auto-promotion, no changes to native runtime or original weights.
"""
from gqm_native import *
import fco_worker as fco
from adaptive_policy import select_config,route_after_screen
from sfl_milp import solve
import math
ROOT=Path(os.environ["GITHUB_WORKSPACE"])
O=ROOT/"adaptive-state";SRC=ROOT/"adaptive-source";fco.O=SRC
IDENT=json.loads((O/"IDENTITY.json").read_text());DEADLINE=min(int(IDENT["deadline"]),int(os.environ["ADAPTIVE_DEADLINE"]))
DEC=decoder();PLAN=plan_all(DEC)
assert len(PLAN)==284 and IDENT["parent"]==P and IDENT["seed"]==E
assert digest(B)==E and digest(R/"BANK.c3pk")==P
DATA,ROWS=fco.collect();G,A,SLACK,ONE,SEED_CE,PARENT_CE,REP=fco.objectives()
assert digest(SRC/"calibration/IDENTITY.json")==json.loads((SRC/"calibration/batch_000.json").read_text())["identity"]
ci=json.loads((SRC/"calibration/IDENTITY.json").read_text());assert ci["seed"]==E and ci["manifest"]==digest(R/"manifest.json") and ci["tail"]==digest(W/"tail.py") and ci["numpy"]==np.__version__ and ci["torch"]==T.__version__ and ci["source"]==digest(W/"fco_worker.py")
BADFIRST=np.array([r["first_margin"]<0 for r in ROWS]);assert BADFIRST.any()
NET=net_at(B)
assert np.array_equal(fco.physical(NET,1)[0],ONE)
FISH=np.concatenate([DATA["first"][BADFIRST],DATA["slot"],DATA["eos"]])
FISH/=max(float(np.sqrt(np.mean(np.sum(FISH*FISH,axis=1)))),1e-12)
NORM=lambda v:max(float(np.linalg.norm(v)),1e-12)
GRAD=G[3]/NORM(G[3])+.5*DATA["first"][BADFIRST].mean(0)/NORM(DATA["first"][BADFIRST].mean(0))+.5*DATA["margin"][BADFIRST].mean(0)/NORM(DATA["margin"][BADFIRST].mean(0))
GROUPS={};pos=0;books=[];scales=[]
for rec in NET.mids:
 c,s,code,shape,unit,dc,ds=NET.train[rec]
 cb=np.arange(pos,pos+dc.numel());pos+=dc.numel();sc=np.arange(pos,pos+ds.numel());pos+=ds.numel()
 GROUPS[f"cb{rec}"]=cb;GROUPS[f"scale{rec}"]=sc;books.extend(cb.tolist());scales.extend(sc.tolist())
assert pos==N
# Normalize sensitivity by actual representable one-ULP movements, not arbitrary coordinate units.
discrete=np.mean(FISH*FISH,axis=0)*np.mean(ONE*ONE,axis=1)
GROUPS["books"]=np.array(books);GROUPS["scales"]=np.array(scales)
top=sorted(NET.mids,key=lambda r:float(discrete[GROUPS[f"cb{r}"]].sum()),reverse=True)
GROUPS["top3"]=np.concatenate([GROUPS[f"cb{r}"] for r in top[:3]])
GROUPS["other3"]=np.concatenate([GROUPS[f"cb{r}"] for r in top[3:]])
GROUPS["all"]=np.arange(N)
SENS={k:float(discrete[v].sum()/max(discrete.sum(),1e-30)) for k,v in GROUPS.items()}
POOL=[(g,s,min(b,len(GROUPS[g]))) for g in GROUPS for s in (1,2,4,8) for b in (128,384,768)]
POOL=list(dict.fromkeys(c for c in POOL if not(c[0]=="all" and c[1] in (1,8) and c[2]==768)))
# Prior generation is pinned. Screen on original 24 plus a spread of the remaining prompts.
SCREEN=PLAN[:24]+[PLAN[i] for i in np.linspace(24,283,24,dtype=int)]
assert len({r[0] for r in SCREEN})==48
BASE={}
for p in (SRC/"gqm").glob("batch_*_E3.json"):
 x=json.loads(p.read_text());assert x["sha"]==E and x["model"]=="E3"
 for r in x["rows"]:
  k=(r["index"],r["mode"]);assert k not in BASE;BASE[k]=r
assert len(BASE)==568
CONFIG=O/"CONFIG.json"
cfg=dict(source_sha=IDENT["source_sha"],coordinate_sensitivity=SENS,ranked_codebooks=top,screen_indices=[r[0] for r in SCREEN],candidate_configs=len(POOL),train_only=True,candidate_accepted=False)
if CONFIG.exists():assert json.loads(CONFIG.read_text())==cfg
else:save(CONFIG,cfg)
def label(c):return "trial_"+c[0]+"_s"+str(c[1])+"_b"+str(c[2])
def trial(c):
 p=O/"trials"/label(c);return p,p/"proposals"/label(c)
def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default
def progress(p,k):return read(p/"guards"/p.name/k/"PROGRESS.json",{})
def completed_batches(p,pattern):return len(list(p.glob(pattern)))
def propose(c):
 group,steps,budget=c;p,out=trial(c);out.mkdir(parents=True,exist_ok=True)
 if (out/"PROPOSAL.json").exists():return
 d,values,offsets,mask=fco.physical(NET,steps)
 Q=(A[:,:,None]*d).reshape(len(A),-1);C=(G[:,:,None]*d).reshape(4,-1);n=2*N
 pair=csr_matrix((np.ones(n),(np.repeat(np.arange(N),2),np.arange(n))),shape=(N,n))
 allowed=np.zeros(N);allowed[GROUPS[group]]=1
 # Strict original SFL constraints, extra group selection, no larger than matched budget.
 upper=np.r_[SLACK-.0003,PARENT_CE-SEED_CE-[.00002,.0001],max(0.,(1-REP["semantic_seed"])*.5),allowed,budget]
 mat=vstack([csr_matrix(-Q),csr_matrix(C[:3]),pair,csr_matrix(np.ones((1,n)))]).tocsr()
 lin=(GRAD[:,None]*d).reshape(-1);quad=.5*(np.mean(FISH*FISH,axis=0)[:,None]*d*d).reshape(-1)
 lam=.25*float(np.max(abs(lin)))/max(float(np.max(quad)),1e-15)
 obj=lin+lam*quad
 x,h=solve(obj*1e5/max(float(np.max(abs(obj))),1e-12),mat,upper)
 save(out/"SOLVER.json",dict(attempts=h,curvature="diagonal empirical Fisher objective; full native guards required",lambda_curvature=lam))
 if x is None or not x.any() or float(lin@x)>=0:
  save(out/"PROPOSAL.json",dict(status="no_candidate",candidate_accepted=False));return
 assert np.all(mat@x<=upper)
 raw=NET.raw;buf=bytearray(B.read_bytes());sel=np.flatnonzero(x)
 assert all(allowed[k//2] for k in sel)
 for k in sel:
  off=offsets[k//2];buf[off:off+2]=values[k//2,k%2].tobytes()
 assert len(buf)==len(raw)==7232156 and not np.any((np.frombuffer(raw,"u1")!=np.frombuffer(buf,"u1"))&~mask)
 tsha=sha(buf)
 known={E,P}
 for x0 in SRC.glob("proposals/trial_*/PROPOSAL.json"):
  a=read(x0);known.add(a.get("trial_sha"))
 for x0 in O.glob("trials/*/proposals/*/PROPOSAL.json"):
  a=read(x0);known.add(a.get("trial_sha"))
 if tsha in known:
  save(out/"PROPOSAL.json",dict(status="duplicate",trial_sha=tsha,candidate_accepted=False));return
 delta=np.bitwise_xor(np.frombuffer(raw,"u1")[mask],np.frombuffer(buf,"u1")[mask])
 patch=dict(schema="F55_L8_FP16_XOR_ZLIB_V1",parent_sha=P,seed_sha=E,trial_sha=tsha,mids=list(NET.mids),bank_bytes=len(buf),xor_zlib_b64=base64.b64encode(zlib.compress(delta.tobytes())).decode())
 save(out/"PATCH.json",patch);b,check=candidate(out);assert check==tsha and b.read_bytes()==bytes(buf)
 dx=(x.reshape(N,2)*d).sum(1)
 save(out/"PROPOSAL.json",dict(status="candidate_exported",trial_sha=tsha,patch_sha=digest(out/"PATCH.json"),group=group,steps=steps,budget=budget,moves=len(sel),predicted_deltas=(C@x).tolist(),fisher_quad=float(.5*np.mean((FISH@dx)**2)),linear=float(GRAD@dx),bpp=.6560232709535514,candidate_accepted=False))
def bank_for(c):
 p,d=trial(c);a=read(d/"PROPOSAL.json");assert a["status"]=="candidate_exported" and digest(d/"PATCH.json")==a["patch_sha"]
 bank,tsha=candidate(d);assert tsha==a["trial_sha"];return bank,tsha
def screen(c,b):
 p,d=trial(c);bank,tsha=bank_for(c);out=p/"screen";out.mkdir(exist_ok=True)
 rows=SCREEN[b*12:(b+1)*12];dest=out/f"batch_{b:02d}.json"
 if dest.exists():
  v=read(dest);assert v["sha"]==tsha and [r["index"] for r in v["rows"]]==[r[0] for r in rows];return
 z,secs=native(M,bank,[r[1] for r in rows],"context_scores");v=[]
 for (i,prefix,g,q,cap),(nz,_) in zip(rows,z):
  ce,ma=score(nz[0],g[0]);bm=BASE[i,"sequential"]["first_token_score"]["margin"]
  v.append(dict(index=i,ce=ce,margin=ma,baseline_margin=bm,delta=ma-bm,first_correct=ma>0,baseline_correct=bm>0))
 save(dest,dict(sha=tsha,rows=v,seconds=secs))
def screen_report(c):
 p,d=trial(c);v=[r for b in range(4) for r in read(p/"screen"/f"batch_{b:02d}.json")["rows"]];assert len(v)==48
 return dict(n=len(v),gain=float(np.median([r["delta"] for r in v])),first_gained=sum(r["first_correct"] and not r["baseline_correct"] for r in v),first_lost=sum(r["baseline_correct"] and not r["first_correct"] for r in v))
def guard_unit(c,k,b):
 p,d=trial(c);guard(p/"proposals",p/"guards",k,b,b+1)
def gen_unit(c,b):
 p,d=trial(c);bank,tsha=bank_for(c);g=[progress(p,k) for k in ("legacy","school")]
 assert all(x["status"]=="pass" and x["full"] and x["lost"]==x["reserve_fail"]==0 and x["trial_sha"]==tsha for x in g) and sum(x["protected"] for x in g)==2240
 out=p/"generation";out.mkdir(exist_ok=True);dest=out/f"batch_{b:03d}.json";rows=PLAN[4*b:4*b+4]
 if dest.exists():
  r=read(dest);assert r["sha"]==tsha and len(r["rows"])==2*len(rows);return
 v=generate_batch(bank,rows,DEC)
 # Exact actual divergence slot is parity-specific; old auxiliary slot0 metric not interpreted causally.
 paired=[]
 for r in v:
  base=BASE[r["index"],r["mode"]]
  paired.append(dict(index=r["index"],mode=r["mode"],changed=r["tokens"]!=base["tokens"],gained_first=r["first_correct"] and not base["first_correct"],lost_first=base["first_correct"] and not r["first_correct"],gained_exact=r["exact_tokens"] and not base["exact_tokens"],lost_exact=base["exact_tokens"] and not r["exact_tokens"],margin_delta=r["first_token_score"]["margin"]-base["first_token_score"]["margin"]))
 save(dest,dict(sha=tsha,rows=v,paired=paired))
def gen_summary(c):
 p,d=trial(c);v=[r for x in sorted((p/"generation").glob("batch_*.json")) for r in read(x)["paired"]]
 assert len({(r["index"],r["mode"]) for r in v})==len(v)
 return dict(n=len(v),changed=sum(r["changed"] for r in v),gained_first=sum(r["gained_first"] for r in v),lost_first=sum(r["lost_first"] for r in v),gained_exact=sum(r["gained_exact"] for r in v),lost_exact=sum(r["lost_exact"] for r in v),median_margin_gain=float(np.median([r["margin_delta"] for r in v])) if v else None)
def prefix_probe(b):
 # Independent read-only diagnostic: compare canonical next-token margins after a wrong generated prefix vs gold prefix.
 # Same position is a proxy, not a semantic oracle; no forced text generation is counted as a valid response.
 out=O/"prefix_probe";out.mkdir(exist_ok=True);dest=out/f"batch_{b:03d}.json";rows=PLAN[4*b:4*b+4]
 if dest.exists():return
 pp=[];meta=[]
 for i,p,g,q,cap in rows:
  r=BASE[i,"sequential"];ids=r["tokens"];j=next((x for x,(a,c) in enumerate(zip(ids,g)) if a!=c),None)
  if j is None or j+1>=min(len(g),len(ids)) or ids[j]==2:continue
  pp.extend([p+g[:j+1],p+ids[:j+1]]);meta.append((i,j,g[j+1]))
 vals=[]
 if pp:
  zs,_=native(M,B,pp,"context_scores")
  for k,(i,j,y) in enumerate(meta):
   cg,mg=score(zs[2*k][0][0],y);cf,mf=score(zs[2*k+1][0][0],y)
   vals.append(dict(index=i,divergence=j,target=y,gold_prefix_margin=mg,own_prefix_margin=mf,delta=mf-mg,gold_ce=cg,own_ce=cf))
 save(dest,dict(sha=E,checked_indices=[r[0] for r in rows],rows=vals))
def head_probe(b):
 # Observe tied projection and final logits at the same states; not an intervention.
 out=O/"head_probe";out.mkdir(exist_ok=True);dest=out/f"batch_{b:03d}.json";rows=PLAN[4*b:4*b+4]
 if dest.exists():return
 data=capture(NET,[r[1] for r in rows]);v=[]
 with T.no_grad():
  for (i,p,g,q,cap),(tail,nz) in zip(rows,data):
   z,queries,ctx,state=forward(NET,p,tail)
   assert np.max(np.abs(z.numpy()-nz))<.002 and np.array_equal(z.numpy().argmax(-1),nz.argmax(-1))
   tied=T.cat((F.linear(queries,NET.tied),F.linear(queries,NET.new)),-1).numpy()
   y=g[0];_,m0=score(tied[0],y);_,m1=score(nz[0],y)
   v.append(dict(index=i,tied_rank=1+int((tied[0]>tied[0,y]).sum()),final_rank=1+int((nz[0]>nz[0,y]).sum()),tied_margin=m0,final_margin=m1,margin_delta=m1-m0))
 save(dest,dict(sha=E,rows=v))
def status(h):
 if h.get("blocked"):return "infra_blocked"
 p,d=trial((h["group"],h["step"],h["budget"]));a=read(d/"PROPOSAL.json",{})
 if a.get("status") in ("duplicate","no_candidate"):return a["status"]
 if not a:return "pending_proposal"
 if h.get("decision") in ("screen_negative","screen_only_budget"):return h["decision"]
 l,s=[progress(p,k) for k in ("legacy","school")]
 for x in (l,s):
  if x.get("status") in ("rejected_ce","rejected_reserve"):return x["status"]
 if l.get("status")==s.get("status")=="pass":return "dual_pass"
 if h.get("decision")=="guard":return "guarding"
 return "screening"
def update(h):
 h["status"]=status(h);c=(h["group"],h["step"],h["budget"]);p,d=trial(c)
 if h["status"]=="dual_pass":h["generation"]=gen_summary(c)
 return h
def state():
 return read(O/"SCHEDULER.json",dict(history=[],events=[],timing={},attempts={},interruptions=[],blocked_probes={},stop_reason=None))
def estimate(st,name,default):
 a=st["timing"].get(name,[])
 return max(default,float(np.median(a[-8:])*1.5)) if a else default
def choose(st,remaining,local):
 hist=st["history"]
 # Prioritize durable ongoing full native qualification rather than accumulating unfinished proposals.
 for h in hist:
  update(h);c=(h["group"],h["step"],h["budget"]);p,d=trial(c)
  if h["status"]=="pending_proposal":return ("propose",c,0,"Finish the current distinct physical hypothesis",estimate(st,"propose",90))
  if h["status"]=="screening":
   missing=[j for j in range(4) if not (p/"screen"/f"batch_{j:02d}.json").exists()]
   if missing:return ("screen",c,missing[0],"Measure actual first-token margins before full qualification",estimate(st,"screen",22))
   sr=screen_report(c);h["screen_gain"]=sr["gain"];h["screen"]=sr
   h["decision"]=route_after_screen(sr["gain"],sr["first_lost"],remaining,72*estimate(st,"guard",22)+120)
   update(h)
  if h["status"]=="guarding":
   for k,n in (("legacy",18),("school",54)):
    gp=progress(p,k)
    if gp.get("status")=="pass":continue
    missing=[j for j in range(n) if not (p/"guards"/p.name/k/f"batch_{j:03d}.json").exists()]
    if missing:return ("guard",c,(0 if k=="legacy" else 1,missing[0]),"Continue exact cumulative native guard; no relaxation",estimate(st,"guard",22))
    # recover interrupted summary from completed native batches
    return ("guard",c,(0 if k=="legacy" else 1,n-1),"Reconcile complete batch ledger",estimate(st,"guard",22))
  if h["status"]=="dual_pass" and not h.get("generation_blocked"):
   n=completed_batches(p/"generation","batch_*.json")
   gs=gen_summary(c)
   # Always first 24; expand if a genuine improvement occurs, not just numerical margin.
   goal=71 if gs["gained_first"]>gs["lost_first"] or gs["gained_exact"]>gs["lost_exact"] else 6
   if n<goal:return ("generate",c,next(j for j in range(goal) if not (p/"generation"/f"batch_{j:03d}.json").exists()),"Measure native free generation after complete dual guard",estimate(st,"generate",22))
 # First reserve diagnostic probes establish failure modes, then new hypotheses as time permits.
 probe_counts={k:completed_batches(O/k,"batch_*.json") for k in ("head_probe","prefix_probe")}
 probe_missing={k:[i for i in range(71) if i not in st["blocked_probes"].get(k,[]) and not (O/k/f"batch_{i:03d}.json").exists()] for k in probe_counts}
 for k in ("head_probe","prefix_probe"):
  if probe_missing[k] and probe_missing[k][0]<6:return (k,None,probe_missing[k][0],"Establish readout/own-prefix diagnostic baseline",estimate(st,k,18))
 # Replan using outcomes, normalized physical sensitivity, and available time.
 config=select_config(POOL,hist,SENS)
 if config and remaining>max(360,estimate(st,"propose",90)+4*estimate(st,"screen",22)+120):
  if remaining>72*estimate(st,"guard",22)+600 or not any(probe_missing.values()):
   c=config[1];return ("new",c,0,"Select next untested group/radius/budget from measured sensitivity and prior pass/rejection history",estimate(st,"propose",90))
 # Fill residual time with distinct actual readout and prefix diagnostic blocks rather than idle/wait.
 for k in sorted(probe_counts,key=lambda k:(probe_counts[k],k)):
  if probe_missing[k]:return (k,None,probe_missing[k][0],"Use remaining budget for unmeasured TRAIN diagnostic rows",estimate(st,k,18))
 if config and remaining>max(360,estimate(st,"propose",90)+4*estimate(st,"screen",22)+120):
  return ("new",config[1],0,"Run a new screening-only hypothesis; insufficient time for guaranteed full guard",estimate(st,"propose",90))
 # Expand already-qualified generation on remaining TRAIN prompts if no cheaper novel work remains.
 for h in hist:
  if h["status"]=="dual_pass" and not h.get("generation_blocked"):
   c=(h["group"],h["step"],h["budget"]);p,d=trial(c)
   missing=[j for j in range(71) if not (p/"generation"/f"batch_{j:03d}.json").exists()]
   if missing:return ("generate",c,missing[0],"Use spare time to complete qualified generation coverage",estimate(st,"generate",22))
 return None
def final(terminal=False):
 st=state();hist=[update(h) for h in st["history"]];guards=[]
 for h in hist:
  p,d=trial((h["group"],h["step"],h["budget"]));guards.append(dict(config=[h["group"],h["step"],h["budget"]],proposal=read(d/"PROPOSAL.json"),screen=h.get("screen"),legacy=progress(p,"legacy"),school=progress(p,"school"),generation=h.get("generation"),decision=h.get("decision"),status=h["status"],blocked=h.get("blocked"),generation_blocked=h.get("generation_blocked")))
 probes={}
 for k in ("head_probe","prefix_probe"):
  batches=[read(p) for p in (O/k).glob("batch_*.json")];r=[v for b in batches for v in b["rows"]]
  probes[k]=dict(batches=len(batches),rows=len(r),median_delta=float(np.median([v["margin_delta" if k=="head_probe" else "delta"] for v in r])) if r else None)
 save(O/"FINAL_REPORT.json",dict(status="queue_exhausted" if st.get("stop_reason")=="no_novel_task" else ("budget_checkpoint" if terminal or time.time()+60>=DEADLINE else "intermediate"),terminal=terminal,stop_reason=st.get("stop_reason"),interruptions=st["interruptions"],blocked_probes=st["blocked_probes"],deadline=DEADLINE,remaining_seconds=max(0,int(DEADLINE-time.time())),elapsed_research_seconds=sum(e.get("seconds",0) for e in st["events"]),completed_tasks=len(st["events"]),plan_revisions=len(st["events"]),history=guards,probes=probes,candidate_accepted=False,train_only=True,notes="Source gradients pinned to E3; physical L8 pilots only. Screens and probes are not qualification; semantic correctness and held-out evaluation unmeasured. No automatic promotion."))
def run_slice(seconds):
 st=state();limit=min(DEADLINE,time.time()+seconds)
 while True:
  remaining=DEADLINE-time.time();local=limit-time.time()
  if remaining<35 or local<25:break
  task=choose(st,remaining,local)
  if task is None:
   st["stop_reason"]="no_novel_task";save(O/"SCHEDULER.json",st);break
  name,c,arg,why,eta=task
  if eta+20>min(remaining,local):
   # Fit a short useful remaining diagnostic, without silently starting a long task.
   alternatives=[]
   for k in ("head_probe","prefix_probe"):
    missing=[i for i in range(71) if i not in st["blocked_probes"].get(k,[]) and not (O/k/f"batch_{i:03d}.json").exists()]
    if missing and estimate(st,k,18)+20<=min(remaining,local):alternatives.append((k,None,missing[0],"Pack a smaller diagnostic into remaining time",estimate(st,k,18)))
   if not alternatives:break
   name,c,arg,why,eta=min(alternatives,key=lambda a:a[-1])
  st["stop_reason"]=None
  if name=="new":
   h=dict(group=c[0],step=c[1],budget=c[2],status="pending_proposal");st["history"].append(h);name="propose"
  # Count interrupted attempts before execution, including a process killed by the outer watchdog.
  key=json.dumps([name,c,arg],separators=(",",":"))
  if st["attempts"].get(key,0)>=2:
   st["interruptions"].append(dict(task=name,config=c,unit=arg,reason="two_interrupted_attempts",quarantined=True))
   if c is None:st["blocked_probes"].setdefault(name,[]).append(arg)
   else:
    h=next(h for h in st["history"] if (h["group"],h["step"],h["budget"])==c)
    if name=="generate":h["generation_blocked"]=True
    else:h["blocked"]="two_interrupted_attempts"
   save(O/"SCHEDULER.json",st);continue
  st["attempts"][key]=st["attempts"].get(key,0)+1
  if st["attempts"][key]>1:st["interruptions"].append(dict(task=name,config=c,unit=arg,reason="resume_interrupted_task",quarantined=False))
  save(O/"SCHEDULER.json",st);save(O/"PLAN.json",dict(selected=name,config=c,unit=arg,reason=why,remaining_seconds=int(remaining),estimated_seconds=eta,history_count=len(st["history"]),revision=len(st["events"])+1,created_at=int(time.time())))
  print("ADAPTIVE_PLAN", (O/"PLAN.json").read_text(),flush=True)
  start=time.monotonic()
  if name=="propose":propose(c)
  elif name=="screen":screen(c,arg)
  elif name=="guard":guard_unit(c,*arg)
  elif name=="generate":gen_unit(c,arg)
  elif name=="head_probe":head_probe(arg)
  elif name=="prefix_probe":prefix_probe(arg)
  else:raise ValueError(name)
  sec=time.monotonic()-start
  st["attempts"].pop(key,None)
  st["events"].append(dict(task=name,config=c,unit=arg,reason=why,seconds=sec,remaining_seconds=max(0,int(DEADLINE-time.time()))))
  st["timing"].setdefault(name,[]).append(sec)
  for h in st["history"]:update(h)
  save(O/"SCHEDULER.json",st);final()
  print("ADAPTIVE_TASK_COMMITTED",name,c,arg,sec,flush=True)
 final();assert_inputs();assert digest(B)==E
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--slice",type=int,default=540);p.add_argument("--final",action="store_true");a=p.parse_args()
 try:
  if a.final:final(terminal=True)
  else:run_slice(a.slice)
 except subprocess.TimeoutExpired as e:
  print("ADAPTIVE_NATIVE_TIMEOUT",e.timeout,flush=True);sys.exit(75)
