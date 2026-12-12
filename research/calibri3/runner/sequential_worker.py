"""Sequential adaptive Calibri research: restart from verified AD1 -> AD2 evidence.
Fixed executable policy; no arbitrary code execution or production changes.
"""
from gqm_native import *
import ad1_worker as ad
import sfl_train as sfl
import fco_worker as fco
from sfl_milp import solve
from sequential_policy import next_guard_unit,conservative_language_gate
ROOT=Path(os.environ["GITHUB_WORKSPACE"]);O=ROOT/"ad1-state";S=O/"sequential";S.mkdir(exist_ok=True)
I=json.loads((O/"SEQUENTIAL_IDENTITY.json").read_text());DEADLINE=min(int(I["deadline"]),int(os.environ["SEQ_DEADLINE"]))
assert ad.A1==I["ad1"] and digest(ad.AD1)==ad.A1 and digest(B)==E and digest(R/"BANK.c3pk")==P
AD1=ad.AD1;ADSHA=ad.A1;ADCE=tuple(ad.ADCE);E3CE=tuple(ad.E3CE);DEC=ad.DEC;PLAN=ad.PLAN
E3ROWS=ad.base_rows()
def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default
def left():return DEADLINE-time.time()
def rows_at(out,t):
 d={}
 for p in sorted(out.glob("batch_*.json")):
  q=read(p);b=int(p.stem.split("_")[1]);assert q["sha"]==t
  exp=[(r[0],"parallel" if k else "sequential") for k in (0,1) for r in PLAN[b*4:(b+1)*4]]
  assert [(r["index"],r["mode"]) for r in q["rows"]]==exp
  for r in q["rows"]:
   key=(r["index"],r["mode"]);assert key not in d;d[key]=r
 return d
def directory(r):return O if r["id"]==0 else S/f'round_{r["id"]:03d}'
def safe_path(v):
 p=Path(v);assert not p.is_absolute() and ".." not in p.parts
 q=O/p;assert q.resolve().is_relative_to(O.resolve());return q
def rel(p):return str(p.relative_to(O))
def parent_bank(r):
 if r["parent"]==ADSHA:return AD1
 p=safe_path(r["parent_patch"]);b,t=candidate(p);assert t==r["parent"];return b
def parent_gen(r):return O/"AD1_generation" if r["parent"]==ADSHA else safe_path(r["parent_gen"])
def state():
 p=S/"STATE.json"
 if p.exists():return read(p)
 a=dict(rounds=[dict(id=0,parent=ADSHA,parent_patch=None,parent_gen=None,ce=list(ADCE),phase="attest",source="four exact AD2 proposals from interrupted run")],events=[],timing={},attempts={},interruptions=[],selected=None,accepted=None,stop_reason=None)
 save(p,a);return a
def put(st):save(S/"STATE.json",st)
def bind(r):
 ad.O=directory(r);ad.A1=r["parent"];ad.AD1=parent_bank(r);ad.ADCE=list(r["ce"]);ad.DEADLINE=DEADLINE
 sfl.B=ad.AD1;fco.B=ad.AD1
def guard_progress(d,name,k):return read(d/"guards"/name/k/"PROGRESS.json",{})
def guard_result(r,p):
 d=directory(r);a=guard_progress(d,p.name,"legacy");b=guard_progress(d,p.name,"school")
 done=lambda k:set(int(x.stem.split("_")[1]) for x in (d/"guards"/p.name/k).glob("batch_*.json"))
 task=next_guard_unit(a,b,done("legacy"),done("school"),min(E3CE[0],r["ce"][0]),r["ce"][1])
 if task[0]=="qualified":
  q=read(p/"PROPOSAL.json")
  assert all(x["parent_sha"]==P and x["trial_sha"]==q["trial_sha"] and x["lost"]==x["reserve_fail"]==0 and not x["candidate_accepted"] for x in (a,b))
  assert a["protected"]+b["protected"]==2240
 return task
def guard_unit(r,p,k,b):
 assert isinstance(k,int) and k in (0,1)
 d=directory(r);q=read(p/"PROPOSAL.json");assert digest(p/"PATCH.json")==q["patch_sha"] and q["actual_optimization_parent"]==r["parent"]
 single=d/"single"/p.name;dest=single/p.name;dest.mkdir(parents=True,exist_ok=True)
 for f in ("PATCH.json","PROPOSAL.json"):
  if (dest/f).exists():assert (dest/f).read_bytes()==(p/f).read_bytes()
  else:save(dest/f,read(p/f))
 guard(single,d/"guards",k,b,b+1)
def generation_unit(r,p,b):
 d=directory(r);assert guard_result(r,p)==("qualified",)
 q=read(p/"PROPOSAL.json");bank,t=candidate(p);assert t==q["trial_sha"]
 ad.generate(bank,t,d/"generation"/p.name,b,b+1)
def qualified_report(r,p):
 d=directory(r);q=read(p/"PROPOSAL.json");t=q["trial_sha"];a=guard_progress(d,p.name,"legacy");b=guard_progress(d,p.name,"school")
 out=d/"generation"/p.name;v=rows_at(out,t)
 result=dict(name=p.name,sha=t,patch=rel(p),gen=rel(out),ce=[a["trial_ce"],b["trial_ce"]],generation_rows=len(v),full=len(v)==568,guard_pass=True)
 if len(v)==568:
  pg=rows_at(parent_gen(r),r["parent"]);assert len(pg)==568 and set(v)==set(pg)==set(E3ROWS)
  pp=conservative_language_gate(pg,v);ee=conservative_language_gate(E3ROWS,v)
  result.update(parent_language=pp,e3_language=ee,exact=sum(x["exact_tokens"] for x in v.values()),first=sum(x["first_correct"] for x in v.values()),median_first_margin=float(np.median([x["first_token_score"]["margin"] for x in v.values()])),language_review_required=not(pp["auto_semantic_clear"] and ee["auto_semantic_clear"]))
 return result
def load_parent_ledger(r,k):
 d=directory(r);name=("legacy","school")[k]
 if r["parent"]==ADSHA:
  with np.load(O/(name+"_AD1_LEDGER.npz"),allow_pickle=False) as a:rows=a["rows"].copy()
 else:
  p=safe_path(r["parent_patch"]);g=p.parent.parent/"guards"/p.name/name
  prog=read(g/"PROGRESS.json");assert prog["status"]=="pass" and prog["full"] and prog["trial_sha"]==r["parent"]
  rows=np.array(sorted([v for b in sorted(g.glob("batch_*.json")) for v in read(b)["rows"]],key=lambda x:x[0]))
 ps,ts,by,order=groups(k);ce,ma,pr,res=L[k]
 assert rows.shape==(len(ts),8) and np.array_equal(rows[:,0],np.arange(len(ts))) and np.array_equal(rows[:,1],[t[3] for t in ts])
 assert np.array_equal(rows[:,6].astype(bool),pr) and np.array_equal(rows[:,7],res) and np.all(rows[pr,5]>=res[pr]) and np.all(rows[pr,5]>0)
 assert abs(np.average(rows[:,4],weights=rows[:,1])-r["ce"][k])<1e-10
 dest=d/(name+"_AD1_LEDGER.npz")
 if dest.exists():
  with np.load(dest,allow_pickle=False) as a:assert np.array_equal(rows,a["rows"])
 else:np_save(dest,rows=rows)
def calibration_unit(r,k,b):
 d=directory(r);bind(r);load_parent_ledger(r,k);ad.calibrate(k,b,b+1)
def anchor_objectives(r):
 bind(r);ad.objectives()
def first_calibration(r,b):
 d=directory(r);out=d/"first_calibration";out.mkdir(exist_ok=True);p=out/f"batch_{b:03d}.npz";j=p.with_suffix(".json")
 ix=np.linspace(0,283,48,dtype=int).tolist()[b*4:(b+1)*4];rows=[PLAN[i] for i in ix]
 if j.exists():
  q=read(j);assert q["sha"]==digest(p) and q["parent"]==r["parent"] and q["indices"]==ix;return
 bank=parent_bank(r);net=net_at(bank);sfl.B=bank
 data=sfl.capture(net,[x[1] for x in rows]);grad=[];margins=[]
 for (i,prefix,g,q,cap),(v,nz) in zip(rows,data):
  z=forward(net,prefix,v)[0];assert np.max(np.abs(z.detach().numpy()-nz))<.002 and np.array_equal(z.detach().numpy().argmax(-1),nz.argmax(-1))
  y=g[0];rival=int(np.argmax(np.where(np.arange(len(nz[0]))==y,-np.inf,nz[0])));ce,ma=score(nz[0],y)
  grad.append(net.vector_grad(z[0,rival]-z[0,y],True)+.5*net.vector_grad(z[0].logsumexp(0)-z[0,y]));margins.append(ma)
 q=np.stack(grad);assert q.shape==(len(rows),N) and np.isfinite(q).all()
 np_save(p,grad=q,margins=np.array(margins));save(j,dict(sha=digest(p),parent=r["parent"],indices=ix))
def first_objective(r):
 d=directory(r);o=d/"first_calibration";gs=[];ms=[]
 for b in range(12):
  p=o/f"batch_{b:03d}.npz";q=read(p.with_suffix(".json"));assert q["sha"]==digest(p) and q["parent"]==r["parent"] and q["indices"]==np.linspace(0,283,48,dtype=int).tolist()[b*4:(b+1)*4]
  with np.load(p,allow_pickle=False) as a:gs.extend(a["grad"]);ms.extend(a["margins"])
 g=np.stack(gs);m=np.array(ms);assert g.shape==(48,N) and np.isfinite(g).all() and (m<0).any()
 return g[m<0].mean(0),np.mean(g*g,axis=0)
def proposal(r,config):
 d=directory(r);name=f'trial_{config["kind"]}_s{config["steps"]}_b{config["budget"]}';o=d/"proposals"/name;o.mkdir(parents=True,exist_ok=True)
 if (o/"PROPOSAL.json").exists():return
 j=d/"objectives/REPORT.json";p=d/"objectives/OBJECTIVES.npz";report=read(j);assert report["sha"]==digest(p) and report["ad1"]==r["parent"] and report["targets"]==[1232,3784]
 with np.load(p,allow_pickle=False) as a:G,A,slack,ce,sem=[a[k].copy() for k in ("G","A","slack","ce","semantic")]
 assert G.shape==(3,N) and A.shape==(144,N) and np.isfinite(G).all() and np.isfinite(A).all()
 bank=parent_bank(r);net=net_at(bank);fco.B=bank;dlt,values,offsets,mask=fco.physical(net,config["steps"])
 f,fd=first_objective(r);n=2*N;Q=(A[:,:,None]*dlt).reshape(len(A),-1);C=(G[:,:,None]*dlt).reshape(3,-1)
 pair=csr_matrix((np.ones(n),(np.repeat(np.arange(N),2),np.arange(n))),shape=(N,n))
 allowed=np.ones(N);pos=0
 if config["kind"].startswith("books"):
  allowed[:]=0
  for rec in net.mids:
   c,s,code,shape,unit,dc,ds=net.train[rec];allowed[pos:pos+dc.numel()]=1;pos+=dc.numel()+ds.numel()
  assert pos==N
 legacy_limit=min(E3CE[0],r["ce"][0]);cushion=config["legacy_cushion"]
 upper=np.r_[slack-.0003,legacy_limit-ce[0]-cushion,-config["school_cushion"],0.,allowed,config["budget"]]
 mat=vstack([csr_matrix(-Q),csr_matrix(C),pair,csr_matrix(np.ones((1,n)))]).tocsr()
 norm=lambda v:max(float(np.linalg.norm(v)),1e-12)
 g=.6*G[1]/norm(G[1])+f/norm(f) if "first" in config["kind"] else G[1]/norm(G[1])+.25*f/norm(f)
 lin=(g[:,None]*dlt).reshape(-1);quad=.5*(fd[:,None]*dlt*dlt).reshape(-1)
 lam=.25*float(np.max(abs(lin)))/max(float(np.max(quad)),1e-15);obj=lin+lam*quad
 x,h=solve(obj*1e5/max(float(np.max(abs(obj))),1e-12),mat,upper)
 save(o/"SOLVER.json",dict(attempts=h,config=config,parent=r["parent"],objective="fresh first-token gradient plus school; curvature surrogate; original strict guard"))
 if x is None or not x.any():
  save(o/"PROPOSAL.json",dict(status="no_candidate",actual_optimization_parent=r["parent"],config=config,candidate_accepted=False));return
 assert np.all(mat@x<=upper)
 raw=net.raw;buf=bytearray(bank.read_bytes());sel=np.flatnonzero(x)
 assert all(allowed[k//2] for k in sel)
 for k in sel:
  off=offsets[k//2];buf[off:off+2]=values[k//2,k%2].tobytes()
 assert len(buf)==len(raw)==7232156 and not np.any((np.frombuffer(raw,"u1")!=np.frombuffer(buf,"u1"))&~mask)
 t=sha(buf);known={P,E,ADSHA,r["parent"]}
 for z in O.rglob("PROPOSAL.json"):
  if "/single/" not in str(z):
   v=read(z);known.add(v.get("trial_sha"))
 if t in known:
  save(o/"PROPOSAL.json",dict(status="duplicate",actual_optimization_parent=r["parent"],trial_sha=t,config=config,candidate_accepted=False));return
 delta=np.bitwise_xor(np.frombuffer(raw,"u1")[mask],np.frombuffer(buf,"u1")[mask])
 patch=dict(schema="F55_L8_FP16_XOR_ZLIB_V1",parent_sha=P,seed_sha=E,trial_sha=t,mids=list(net.mids),bank_bytes=len(buf),xor_zlib_b64=base64.b64encode(zlib.compress(delta.tobytes())).decode())
 save(o/"PATCH.json",patch);b,c=candidate(o);assert c==t and b.read_bytes()==bytes(buf)
 save(o/"PROPOSAL.json",dict(status="candidate_exported",trial_sha=t,actual_optimization_parent=r["parent"],patch_sha=digest(o/"PATCH.json"),moves=len(sel),steps=config["steps"],config=config,predicted_deltas=(C@x).tolist(),predicted_first=float((f[:,None]*dlt).reshape(-1)@x),bpp=.6560232709535514,candidate_accepted=False))
def configs(st,r):
 # Measured positive residual of linear CE prediction, conservatively absorb observed mismatch.
 d=directory(r);residual=[]
 for old in st["rounds"][:-1]:
  if old["parent"]!=r["parent"]:continue
  dd=directory(old)
  for p in (dd/"proposals").glob("trial_*"):
   a=guard_progress(dd,p.name,"legacy");q=read(p/"PROPOSAL.json",{})
   if a.get("full") and q.get("predicted_deltas"):residual.append(max(0.,a["trial_ce"]-old["ce"][0]-q["predicted_deltas"][0]))
 buf=min(.0002,max(.000005,float(np.median(residual)) if residual else .000005))
 # Different direction, radius and budget after a failed round; never repeat identical proposal config at same parent.
 base=[dict(kind=k,steps=s,budget=b,legacy_cushion=buf,school_cushion=.00002) for k,s,b in [("books_first",4,384),("all_first",1,768),("books_school",8,384),("all_first",2,768),("books_first",2,384),("all_school",4,768),("books_first",1,384),("all_first",8,768)]]
 oldcfg={(v["kind"],v["steps"],v["budget"],v["legacy_cushion"]) for old in st["rounds"][:-1] if old["parent"]==r["parent"] for v in old.get("configs",[])}
 return [v for v in base if (v["kind"],v["steps"],v["budget"],v["legacy_cushion"]) not in oldcfg][:3]
def decision(st,r,ready):
 d=directory(r)
 # First rank paired language gains; then exact native school CE, no protected or language hard losses.
 eligible=[q for q in ready if q.get("full") and q["parent_language"]["hard_pass"] and q["e3_language"]["hard_pass"]]
 q=max(eligible,key=lambda v:(v["exact"],v["first"],-v["ce"][1],-v["ce"][0],v["median_first_margin"])) if eligible else None
 if q:
  accepted=not q["language_review_required"]
  decision=dict(status="accepted_research_successor" if accepted else "selected_challenger_pending_language_review",parent=r["parent"],selected=q,previous_accepted=st.get("accepted"),production_promotion=False)
  st["selected"]=q
  if accepted:st["accepted"]=q
 else:decision=dict(status="retain_parent_no_qualified_successor",parent=r["parent"],selected=None,previous_accepted=st.get("accepted"),production_promotion=False)
 r["decision"]=decision;r["phase"]="done";save(d/"SELECTION.json",decision);put(st)
 print("SEQ_SELECTION",json.dumps(decision,sort_keys=True),flush=True)
def new_round(st,r):
 q=r.get("decision",{}).get("selected")
 if q:
  parent=q["sha"];ce=q["ce"];pp=q["patch"];pg=q["gen"];source="fresh gradients at selected successor"
 else:
  parent=r["parent"];ce=r["ce"];pp=r["parent_patch"];pg=r["parent_gen"];source="repair prior rejection using measured nonlinear residual, same exact parent"
 nr=dict(id=len(st["rounds"]),parent=parent,parent_patch=pp,parent_gen=pg,ce=ce,phase="prepare",source=source)
 # Reuse already complete gradients only when exactly same parent and source identity, never from a different model.
 same=[x for x in st["rounds"] if x["parent"]==parent and (directory(x)/"objectives/REPORT.json").exists()]
 if same:nr["reuse_objectives_from"]=same[-1]["id"]
 st["rounds"].append(nr);put(st)
def estimate(st,name,default):
 a=st["timing"].get(name,[])
 return max(default,float(np.median(a[-12:])*1.5)) if a else default
def choose(st):
 r=st["rounds"][-1];d=directory(r);d.mkdir(parents=True,exist_ok=True);remaining=left()
 if r["phase"]=="done":
  # Full gradient plus guard is expensive; residual budget goes to bounded distinct diagnostic work.
  if remaining<2400 or (r["id"]>0 and not r.get("configs") and not r.get("decision",{}).get("selected")):return ("diagnostic",r,None,None,"Remaining time too short or registered same-parent hypotheses exhausted; use distinct probes",15)
  new_round(st,r);return choose(st)
 if r["phase"]=="prepare":
  for k,name in enumerate(("legacy","school")):load_parent_ledger(r,k)
  if "reuse_objectives_from" in r:
   import shutil
   old=directory(st["rounds"][r["reuse_objectives_from"]]);p=old/"objectives/OBJECTIVES.npz";q=read(old/"objectives/REPORT.json")
   assert q["ad1"]==r["parent"] and q["sha"]==digest(p)
   target=d/"objectives";target.mkdir(exist_ok=True)
   for f in ("OBJECTIVES.npz","REPORT.json"):
    if (target/f).exists():assert digest(target/f)==digest(old/"objectives"/f)
    else:shutil.copy2(old/"objectives"/f,target/f)
   # Reuse first-token gradients only if parent and exact sampling identity match.
   src=old/"first_calibration";dst=d/"first_calibration"
   if src.exists() and len(list(src.glob("batch_*.json")))==12:
    for b in range(12):
     p=src/f"batch_{b:03d}.npz";q=read(p.with_suffix(".json"))
     assert q["parent"]==r["parent"] and q["sha"]==digest(p) and q["indices"]==np.linspace(0,283,48,dtype=int).tolist()[b*4:(b+1)*4]
    shutil.copytree(src,dst,dirs_exist_ok=True)
   r["phase"]="first_calibration"
  else:r["phase"]="calibration"
  put(st);return choose(st)
 if r["phase"]=="calibration":
  for k,n in ((0,36),(1,108)):
   name=("legacy","school")[k]
   for b in range(n):
    if not (d/"gradient"/name/f"batch_{b:03d}.json").exists():
     return ("calibrate",r,k,b,"Recompute fresh full TRAIN gradient at selected parent",estimate(st,"calibrate",35))
  return ("objectives",r,None,None,"Build verified anchors and full gradients on exact parent",estimate(st,"objectives",120))
 if r["phase"]=="first_calibration":
  for b in range(12):
   if not (d/"first_calibration"/f"batch_{b:03d}.json").exists():return ("first",r,b,None,"Measure current parent's first-token deficits and curvature",estimate(st,"first",25))
  r["configs"]=configs(st,r);r["phase"]="propose";put(st);return choose(st)
 if r["phase"]=="propose":
  for c in r["configs"]:
   name=f'trial_{c["kind"]}_s{c["steps"]}_b{c["budget"]}'
   if not (d/"proposals"/name/"PROPOSAL.json").exists():return ("propose",r,c,None,"Form physical candidate using measured curvature and actual previous CE residual",estimate(st,"propose",110))
  r["phase"]="attest";put(st);return choose(st)
 assert r["phase"]=="attest"
 items=[]
 for p in (d/"proposals").glob("trial_*"):
  q=read(p/"PROPOSAL.json",{})
  if q.get("status")=="candidate_exported":items.append((q["predicted_deltas"][1],p))
 # First complete all native guards; rank by observed, not predicted, school loss.
 qualified=[]
 for _,p in sorted(items,key=lambda x:x[0]):
  t=guard_result(r,p)
  if t[0]=="guard":return ("guard",r,p.name,list(t[1:]),"Complete full original native guards and stricter incumbent CE",estimate(st,"guard",22))
  if t[0]=="qualified":qualified.append(qualified_report(r,p))
 # Full generation for all qualifying candidates as time permits. Prefer best actual school CE.
 qualified.sort(key=lambda q:(q["ce"][1],q["ce"][0]))
 ready=[q for q in qualified if q["full"]]
 if ready and remaining<max(500,71*estimate(st,"generate",20)+240):
  decision(st,r,ready);return choose(st)
 for q in qualified:
  if q["full"]:continue
  p=d/"proposals"/q["name"];out=d/"generation"/p.name
  return ("generate",r,p.name,next(i for i in range(71) if not (out/f"batch_{i:03d}.json").exists()),"Native free generation on full identical TRAIN set",estimate(st,"generate",20))
 decision(st,r,ready);return choose(st)
def diagnostic(st,r):
 # Bounded reserve task: corrected parity-specific first-divergence diagnostic.
 # Evaluate native slot actually used, vs auxiliary sequential slot on the same answer.
 q=st.get("selected");bank,t=(AD1,ADSHA) if q is None else candidate(safe_path(q["patch"]))
 gen=rows_at(O/"AD1_generation" if q is None else safe_path(q["gen"]),t);assert len(gen)==568
 out=S/"diagnostics"/t;out.mkdir(parents=True,exist_ok=True)
 for b in range(71):
  p=out/f"batch_{b:03d}.json"
  if p.exists():continue
  tasks=[];contexts=[]
  for i,pr,g,query,cap in PLAN[b*4:(b+1)*4]:
   for mode in ("sequential","parallel"):
    v=gen[i,mode];ids=v["tokens"];j=next((k for k,(a,c) in enumerate(zip(ids,g)) if a!=c),None)
    if j is None:continue
    slot=1 if mode=="parallel" and j%2 else 0;prefix=pr+ids[:j-slot]
    contexts.append(prefix);tasks.append((i,mode,j,slot,g[j],ids[j]))
  result=[]
  if contexts:
   z,_=native(M,bank,contexts,"context_scores")
   for (i,mode,j,slot,y,actual),(nz,_) in zip(tasks,z):
    ce,ma=score(nz[slot],y);result.append(dict(index=i,mode=mode,position=j,slot=slot,correct_token=y,generated_token=actual,actual_argmax=int(nz[slot].argmax()),rank=1+int((nz[slot]>nz[slot,y]).sum()),ce=ce,margin=ma))
  save(p,dict(sha=t,rows=result));return True
 # Reserve task 2: read-only actual response comparison for the selected lineage, no synthetic success claims.
 out=S/"readout"/t;out.mkdir(parents=True,exist_ok=True)
 for b in range(71):
  p=out/f"batch_{b:03d}.json"
  if p.exists():continue
  net=net_at(bank);sfl.B=bank;rows=PLAN[4*b:4*b+4];data=sfl.capture(net,[x[1] for x in rows]);res=[]
  with T.no_grad():
   for (i,pr,g,query,cap),(tail,nz) in zip(rows,data):
    z,queries,ctx,h=forward(net,pr,tail)
    assert np.max(abs(z.numpy()-nz))<.002 and np.array_equal(z.numpy().argmax(-1),nz.argmax(-1))
    tied=T.cat((F.linear(queries,net.tied),F.linear(queries,net.new)),-1).numpy();y=g[0];_,m0=score(tied[0],y);_,m1=score(nz[0],y)
    res.append(dict(index=i,tied_rank=1+int((tied[0]>tied[0,y]).sum()),final_rank=1+int((nz[0]>nz[0,y]).sum()),tied_margin=m0,final_margin=m1))
  save(p,dict(sha=t,rows=res));return True
 return False
def report(st,terminal=False):
 rows=[]
 for r in st["rounds"]:
  d=directory(r);trials=[]
  for p in sorted((d/"proposals").glob("trial_*")):
   q=read(p/"PROPOSAL.json",{});v=dict(name=p.name,proposal=q)
   if q.get("status")=="candidate_exported":
    v["guard_status"]=guard_result(r,p)
    v["legacy"]=guard_progress(d,p.name,"legacy");v["school"]=guard_progress(d,p.name,"school")
    if v["guard_status"]==("qualified",):v["qualification"]=qualified_report(r,p)
   trials.append(v)
  rows.append(dict(round=r,trials=trials,gradient_batches={k:len(list((d/"gradient"/k).glob("batch_*.json"))) for k in ("legacy","school")}))
 save(S/"FINAL_REPORT.json",dict(status="terminal" if terminal else "running",selected=st["selected"],accepted_research=st["accepted"],immutable_reference=P,rollback=E,ad1=ADSHA,rounds=rows,completed_operations=len(st["events"]),plan_revisions=len(st["events"]),work_seconds=sum(x["seconds"] for x in st["events"]),remaining_seconds=max(0,int(left())),interruptions=st["interruptions"],stop_reason=st["stop_reason"],diagnostic_batches=len(list((S/"diagnostics").rglob("batch_*.json"))),readout_batches=len(list((S/"readout").rglob("batch_*.json"))),train_only=True,production_promotion=False,notes="No arbitrary new code execution. Accepted means research-only and conservative unchanged/exact-correction language gate, not independent linguistic validity. Noncanonical changed paths remain provisional. No DEV/EXAM."))
def run_slice(seconds):
 st=state();limit=min(DEADLINE,time.time()+seconds)
 while left()>35 and limit-time.time()>25:
  name,r,x,y,why,eta=choose(st)
  packed=False
  if eta+20>min(left(),limit-time.time()):
   if name!="diagnostic" and min(left(),limit-time.time())>estimate(st,"diagnostic",15)+20:
    name,x,y,why,eta="diagnostic",None,None,"Fit a small unmeasured diagnostic into residual time",estimate(st,"diagnostic",15);packed=True
   else:break
  key=json.dumps([name,r["id"],x,y],sort_keys=True,separators=(",",":"))
  if st["attempts"].get(key,0)>=2:
   st["stop_reason"]="repeated_native_interruption";st["interruptions"].append(dict(task=key,reason="two interrupted attempts"));put(st);report(st);raise RuntimeError("repeated native interruption; fail closed")
  st["attempts"][key]=st["attempts"].get(key,0)+1;put(st)
  save(S/"PLAN.json",dict(task=name,round=r["id"],parent=r["parent"],unit=[x,y],reason=why,remaining_seconds=int(left()),estimated_seconds=eta,revision=len(st["events"])+1))
  print("SEQ_PLAN",(S/"PLAN.json").read_text(),flush=True)
  start=time.monotonic();d=directory(r)
  if name=="guard":guard_unit(r,d/"proposals"/x,*y)
  elif name=="generate":generation_unit(r,d/"proposals"/x,y)
  elif name=="calibrate":calibration_unit(r,x,y)
  elif name=="objectives":
   anchor_objectives(r)
   if (d/"objectives/REPORT.json").exists():r["phase"]="first_calibration"
  elif name=="first":first_calibration(r,x)
  elif name=="propose":proposal(r,x)
  elif name=="diagnostic":
   if not diagnostic(st,r):
    if not packed:st["stop_reason"]="registered_diagnostics_exhausted"
    st["attempts"].pop(key,None);put(st);break
  else:raise ValueError(name)
  sec=time.monotonic()-start;st["attempts"].pop(key,None);st["events"].append(dict(task=name,round=r["id"],unit=[x,y],reason=why,seconds=sec,remaining_seconds=int(left())));st["timing"].setdefault(name,[]).append(sec);put(st);report(st)
  print("SEQ_COMMITTED",name,r["id"],sec,flush=True)
 report(st);assert_inputs();assert digest(AD1)==ADSHA and digest(B)==E
def finalize():
 st=state();r=st["rounds"][-1]
 if r["phase"]=="attest":
  d=directory(r);ready=[]
  for p in (d/"proposals").glob("trial_*"):
   q=read(p/"PROPOSAL.json",{})
   if q.get("status")=="candidate_exported" and guard_result(r,p)==("qualified",):
    v=qualified_report(r,p)
    if v["full"]:ready.append(v)
  if ready:decision(st,r,ready)
  else:r["terminal_decision"]=dict(status="retain_previous_selection_pending_full_qualification",parent=r["parent"],retained=st.get("selected"),reason="No completed dual guard and 568-row generation candidate in this round")
 elif r["phase"]!="done":r["terminal_decision"]=dict(status="retain_previous_selection_pending_work",parent=r["parent"],retained=st.get("selected"),phase=r["phase"])
 if st["stop_reason"] is None:st["stop_reason"]="wall_time_budget_or_remaining_task_does_not_fit"
 put(st);report(st,True);assert_inputs();assert digest(AD1)==ADSHA and digest(B)==E
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--slice",type=int,default=540);p.add_argument("--final",action="store_true");a=p.parse_args()
 try:
  if a.final:finalize()
  else:run_slice(a.slice)
 except subprocess.TimeoutExpired as e:
  print("SEQ_NATIVE_TIMEOUT",e.timeout,flush=True);sys.exit(75)
