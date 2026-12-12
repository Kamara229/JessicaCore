"""FCO: matched physical-coordinate pilots; TRAIN-only, immutable F55/E3.
Empirical Fisher is a PSD curvature surrogate, not an exact Hessian.
"""
from gqm_native import *
from sfl_milp import solve
import math
ARMS=[(f"trial_{step:03d}_{method}",step,method) for step in (1,8,32,128) for method in ("linear","fisher")]
O=Path(os.environ["GITHUB_WORKSPACE"])/"fco-state"
def enough(sec=180):
 return time.time()+sec<int(os.environ["FCO_DEADLINE"])
def objectives():
 p=O/"objectives.zip";assert digest(p)=="6c208f1a4839e728623f24e9c531c06955027beeaab499a4fb03de13f38a434c"
 with zipfile.ZipFile(p) as z:
  rep=json.loads(z.read("GRADIENT_REPORT.json"))
  with np.load(io.BytesIO(z.read("OBJECTIVES.npz")),allow_pickle=False) as a:
   G,A,slack,d,seed_ce,parent_ce=[a[k].copy() for k in ("G","A","slack","deltas","seed_ce","parent_ce")]
 assert G.shape==(4,N) and A.shape==(144,N) and d.shape==(N,2) and slack.shape==(144,)
 assert all(np.isfinite(v).all() for v in (G,A,slack,d,seed_ce,parent_ce))
 assert np.array_equal(seed_ce,rep["seed_ce"]) and np.array_equal(parent_ce,rep["parent_ce"]) and np.all(seed_ce<=parent_ce)
 return G,A,slack,d,seed_ce,parent_ce,rep
def calibration(first,last):
 out=O/"calibration";out.mkdir(exist_ok=True);net=net_at(B);plan=plan_all(decoder())
 ident=dict(seed=E,source=digest(Path(__file__)),tail=digest(W/"tail.py"),manifest=digest(R/"manifest.json"),torch=T.__version__,numpy=np.__version__,plan_sha=sha(json.dumps([(r[0],r[1],r[2]) for r in plan],separators=(",",":")).encode()))
 ip=out/"IDENTITY.json"
 if ip.exists():assert json.loads(ip.read_text())==ident
 else:save(ip,ident)
 for start in range(first,last,4):
  rows=plan[start:start+4];dest=out/f"batch_{start:03d}.npz";j=dest.with_suffix(".json")
  if j.exists():
   x=json.loads(j.read_text());assert x["sha"]==digest(dest) and x["indices"]==[r[0] for r in rows] and x["identity"]==digest(ip);continue
  if not enough(250):return
  pp=[r[1] for r in rows]+[r[1]+r[2][:-1] for r in rows]
  data=capture(net,pp);firsts=[];margins=[];slots=[];ends=[];meta=[]
  for k,(i,p,g,q,cap) in enumerate(rows):
   v,nz=data[k];z=forward(net,p,v)[0]
   assert np.max(np.abs(z.detach().numpy()-nz))<.002 and np.array_equal(z.detach().numpy().argmax(-1),nz.argmax(-1))
   y=g[0];rival=int(np.argmax(np.where(np.arange(len(nz[0]))==y,-np.inf,nz[0])))
   ce,ma=score(nz[0],y)
   firsts.append(net.vector_grad(z[0].logsumexp(0)-z[0,y],True))
   margins.append(net.vector_grad(z[0,rival]-z[0,y],len(g)>1))
   slots.append(net.vector_grad(z[1].logsumexp(0)-z[1,g[1]]) if len(g)>1 else np.zeros(N))
   ve,ne=data[k+len(rows)];ze=forward(net,pp[k+len(rows)],ve)[0]
   assert np.max(np.abs(ze.detach().numpy()-ne))<.002 and np.array_equal(ze.detach().numpy().argmax(-1),ne.argmax(-1))
   ends.append(net.vector_grad(ze[0].logsumexp(0)-ze[0,2]))
   # Recoverable final hidden state, not evidence of causal semantic localization.
   with T.no_grad():h=forward(net,p,v)[3].detach().numpy().reshape(-1)
   meta.append(dict(index=i,first_ce=ce,first_margin=ma,first_rank=1+int((nz[0]>nz[0,y]).sum()),second_margin=score(nz[1],g[1])[1] if len(g)>1 else None,eos_margin=score(ne[0],2)[1],state_norm=float(np.linalg.norm(h)),state=h.tolist()))
  arrays=dict(first=np.stack(firsts),margin=np.stack(margins),slot=np.stack(slots),eos=np.stack(ends))
  assert all(a.shape==(len(rows),N) and np.isfinite(a).all() for a in arrays.values())
  np_save(dest,**arrays)
  save(j,dict(sha=digest(dest),identity=digest(ip),indices=[r[0] for r in rows],rows=meta))
  print("FCO_CALIBRATION",start,len(rows),flush=True)
 assert_inputs()
def collect():
 out=O/"calibration";ip=out/"IDENTITY.json";plan=plan_all(decoder());allrows=[];arrays={k:[] for k in ("first","margin","slot","eos")}
 for start in range(0,len(plan),4):
  p=out/f"batch_{start:03d}.npz";j=p.with_suffix(".json");d=json.loads(j.read_text())
  assert d["sha"]==digest(p) and d["identity"]==digest(ip) and d["indices"]==[r[0] for r in plan[start:start+4]]
  allrows+=d["rows"]
  with np.load(p,allow_pickle=False) as a:
   for k in arrays:
    v=a[k];assert v.shape==(len(d["indices"]),N) and np.isfinite(v).all();arrays[k].append(v)
 assert len(allrows)==284 and len({r["index"] for r in allrows})==284
 return {k:np.concatenate(v) for k,v in arrays.items()},allrows
def calibration_report():
 a,rows=collect();G,*_=objectives()
 bad=np.array([r["first_margin"]<0 for r in rows]);assert bad.any()
 q=np.concatenate([a["first"][bad],a["slot"],a["eos"]])
 fdiag=np.mean(q*q,axis=0)
 net=net_at(B);off=0;groups=[]
 for i in net.mids:
  c,s,code,shape,unit,dc,ds=net.train[i]
  for name,n in [("codebook",dc.numel()),("scale",ds.numel())]:
   sl=slice(off,off+n);groups.append(dict(record=i,kind=name,coordinates=n,first_gradient_norm=float(np.linalg.norm(a["first"][bad].mean(0)[sl])),margin_gradient_norm=float(np.linalg.norm(a["margin"][bad].mean(0)[sl])),slot_gradient_norm=float(np.linalg.norm(a["slot"].mean(0)[sl])),eos_gradient_norm=float(np.linalg.norm(a["eos"].mean(0)[sl])),fisher_trace=float(fdiag[sl].sum())));off+=n
 assert off==N
 save(O/"CALIBRATION_REPORT.json",dict(status="completed",prompts=284,wrong_first=int(bad.sum()),median_first_margin=float(np.median([r["first_margin"] for r in rows])),groups=groups,curvature="empirical gradient outer products; diagnostic only, L8 six records",candidate_accepted=False))
 save(O/"STAGE_1.json",dict(status="completed",prompts=284))
def physical(net,steps):
 seed=B.read_bytes();raw=net.raw;offsets=[];d=[];values=[];mask=np.zeros(len(raw),bool)
 with T.no_grad():
  for i in net.mids:
   c,s,code,shape,unit,dc,ds=net.train[i];a,b,e=net.rec[i][4:];mask[a:e]=True
   for off,orig,coord,u,chunk in [(a,c,dc,unit,seed[a:b]),(b,s,ds,None,seed[b:e])]:
    cur=np.frombuffer(chunk,"<f2");orig=orig.numpy().flatten().astype("f8");q=coord.numpy().flatten().astype("f8");offsets.extend(range(off,off+2*len(cur),2))
    moves=[];vs=[]
    for sign in (-1,1):
     v=cur.copy()
     for _ in range(steps):v=np.nextafter(v,np.float16(sign*np.inf),dtype=np.float16)
     v=np.where(np.isfinite(v)&((v>0) if u is None else True),v,cur).astype("<f2")
     x=v.astype("f8");delta=( (x-orig)/u if u is not None else np.log(x/orig))-q
     moves.append(delta);vs.append(v)
    d.extend(np.stack(moves,1));values.extend(np.stack(vs,1))
 d=np.array(d);values=np.array(values,dtype="<f2");assert d.shape==values.shape==(N,2) and np.isfinite(d).all()
 return d,values,offsets,mask
def propose(index):
 label,steps,method=ARMS[index];out=O/"proposals"/label;out.mkdir(parents=True,exist_ok=True)
 if (out/"PROPOSAL.json").exists():
  p=json.loads((out/"PROPOSAL.json").read_text())
  if p["status"]=="candidate_exported":assert digest(out/"PATCH.json")==p["patch_sha"]
  return
 G,A,slack,one,seed_ce,parent_ce,rep=objectives();a,rows=collect();bad=np.array([r["first_margin"]<0 for r in rows]);net=net_at(B)
 d,values,offsets,mask=physical(net,steps)
 if steps==1:assert np.array_equal(d,one)
 # Common matched objective: SFL + first CE + first rival margin, same objective in both arms.
 norm=lambda v:max(float(np.linalg.norm(v)),1e-12)
 g=G[3]/norm(G[3])+.5*a["first"][bad].mean(0)/norm(a["first"][bad].mean(0))+.5*a["margin"][bad].mean(0)/norm(a["margin"][bad].mean(0))
 Q=(A[:,:,None]*d).reshape(len(A),-1);C=(G[:,:,None]*d).reshape(4,-1);n=2*N
 pair=csr_matrix((np.ones(n),(np.repeat(np.arange(N),2),np.arange(n))),shape=(N,n))
 upper=np.r_[slack-.0003,parent_ce-seed_ce-[.00002,.0001],max(0.,(1-rep["semantic_seed"])*.5),np.ones(N),768]
 mat=vstack([csr_matrix(-Q),csr_matrix(C[:3]),pair,csr_matrix(np.ones((1,n)))]).tocsr()
 fisher=np.concatenate([a["first"][bad],a["slot"],a["eos"]]);fisher=fisher/max(float(np.sqrt(np.mean(np.sum(fisher*fisher,axis=1)))),1e-12)
 diag=np.mean(fisher*fisher,axis=0)
 linear=(g[:,None]*d).reshape(-1);pen=.5*(diag[:,None]*d*d).reshape(-1)
 # Use diagonal surrogate then one bounded off-diagonal reweighting, evaluate full PSD model.
 lam=float(np.max(abs(linear))/max(np.max(pen),1e-15))*.25 if method=="fisher" else 0.
 history=[];options=[]
 def record(x,tag,solver):
  if x is None:return
  dx=(x.reshape(N,2)*d).sum(1);lin=float(g@dx);quad=float(.5*np.mean((fisher@dx)**2))
  options.append((lin+lam*quad,lin,quad,x,tag))
  history.append(dict(tag=tag,lin=lin,quad=quad,solver=solver))
 def run(c,tag):
  x,h=solve(c*1e5/max(float(np.max(abs(c))),1e-12),mat,upper)
  if x is None:history.append(dict(tag=tag,solver=h,status="infeasible"));return None
  assert np.all(mat@x<=upper);record(x,tag,h);return x
 x=run(linear+lam*pen,"diagonal" if method=="fisher" else "linear")
 if method=="fisher" and x is not None:
  dx=(x.reshape(N,2)*d).sum(1);cross=fisher.T@(fisher@dx)/len(fisher)
  run(linear+lam*((cross[:,None]*d).reshape(-1)+pen),"cross_reweighted")
 save(out/"SOLVER.json",dict(steps=steps,method=method,lambda_curvature=lam,attempts=history))
 if not options:
  save(out/"PROPOSAL.json",dict(status="no_strict_feasible_solution",candidate_accepted=False));return
 objective,lin,quad,x,tag=min(options,key=lambda y:y[0]);sel=np.flatnonzero(x)
 if not len(sel) or lin>=0:
  save(out/"PROPOSAL.json",dict(status="no_descent",candidate_accepted=False));return
 raw=net.raw;seed=B.read_bytes();buf=bytearray(seed)
 for k in sel:
  off=offsets[k//2];buf[off:off+2]=values[k//2,k%2].tobytes()
 assert len(buf)==len(raw)==7232156 and not np.any((np.frombuffer(raw,"u1")!=np.frombuffer(buf,"u1"))&~mask)
 if bytes(buf)==seed:
  save(out/"PROPOSAL.json",dict(status="no_physical_change",candidate_accepted=False));return
 delta=np.bitwise_xor(np.frombuffer(raw,"u1")[mask],np.frombuffer(buf,"u1")[mask]);trial=sha(buf)
 patch=dict(schema="F55_L8_FP16_XOR_ZLIB_V1",parent_sha=P,seed_sha=E,trial_sha=trial,mids=list(net.mids),bank_bytes=len(buf),xor_zlib_b64=base64.b64encode(zlib.compress(delta.tobytes())).decode())
 save(out/"PATCH.json",patch);bank,check=candidate(out);assert check==trial and bank.read_bytes()==bytes(buf)
 save(out/"PROPOSAL.json",dict(status="candidate_exported",trial_sha=trial,patch_sha=digest(out/"PATCH.json"),steps=steps,method=method,budget=768,moves=len(sel),predicted_deltas=(C@x).tolist(),predicted_min_anchor_slack=float((slack+Q@x).min()),linear=lin,fisher_quad=quad,objective=objective,selected_solver=tag,bpp=.6560232709535514,candidate_accepted=False))
 print("FCO_PROPOSAL",label,(out/"PROPOSAL.json").read_text(),flush=True)
def screen(index):
 label,_,_=ARMS[index];d=O/"proposals"/label;p=json.loads((d/"PROPOSAL.json").read_text())
 if p["status"]!="candidate_exported":return
 bank,tsha=candidate(d);assert tsha==p["trial_sha"];out=O/"screen"/label;out.mkdir(parents=True,exist_ok=True);dec=decoder();plan=plan_all(dec)[:24]
 for start in range(0,24,4):
  dest=out/f"batch_{start:03d}.json"
  if dest.exists():
   x=json.loads(dest.read_text());assert x["sha"]==tsha and len(x["rows"])==8;continue
  if not enough(240):return
  r=generate_batch(bank,plan[start:start+4],dec);save(dest,dict(sha=tsha,rows=r))
  print("FCO_SCREEN",label,start,flush=True)
def proposal_report():
 out=O/"proposals";r={}
 for label,_,_ in ARMS:
  d=out/label;p=json.loads((d/"PROPOSAL.json").read_text())
  if p["status"]=="candidate_exported":
   assert digest(d/"PATCH.json")==p["patch_sha"];p["screen_batches"]=len(list((O/"screen"/label).glob("batch_*.json")))
  r[label]=p
 save(O/"PROPOSAL_REPORT.json",dict(status="completed",arms=r,candidate_accepted=False))
 save(O/"STAGE_2.json",dict(status="completed",arms=len(r)))
def guard_report():
 result={};eligible=[]
 for label,_,_ in ARMS:
  p=json.loads((O/"proposals"/label/"PROPOSAL.json").read_text())
  g=[json.loads((O/"guards"/label/k/"PROGRESS.json").read_text()) for k in ("legacy","school")]
  assert all(x["status"] in ("pass","rejected_reserve","rejected_ce","skipped_legacy_not_passed","no_candidate") and not x["candidate_accepted"] for x in g)
  if all(x["status"]=="pass" and x["full"] and x["lost"]==x["reserve_fail"]==0 and x["parent_sha"]==P for x in g):
   assert sum(x["protected"] for x in g)==2240 and g[0]["trial_sha"]==g[1]["trial_sha"]==p["trial_sha"]
   eligible.append(dict(name=label,sha=p["trial_sha"]))
  result[label]=g
 save(O/"GUARD_REPORT.json",dict(status="completed",eligible=eligible,guards=result,candidate_accepted=False))
 save(O/"STAGE_3.json",dict(status="completed",eligible=eligible))
def gqm(first,last):
 out=O/"gqm";out.mkdir(exist_ok=True)
 eligible=json.loads((O/"GUARD_REPORT.json").read_text())["eligible"];source=dict(eligible=eligible)
 p=out/"SOURCE.json"
 if p.exists():assert json.loads(p.read_text())==source
 else:save(p,source)
 # Reuse existing verified GQM runner and its bounded batch/metrics logic.
 link=Path(os.environ["GITHUB_WORKSPACE"])/"sfl-source";link.mkdir(exist_ok=True)
 target=link/"proposals"
 if not target.exists():target.symlink_to(O/"proposals",target_is_directory=True)
 os.environ["GQM_DEADLINE"]=os.environ["FCO_DEADLINE"]
 import gqm_native
 gqm_native.main(first,last,out)
def final_report():
 p=O/"gqm/REPORT.json";r=json.loads(p.read_text()) if p.exists() else dict(status="not_started",results={})
 records={}
 for p in (O/"gqm").glob("batch_*.json"):
  b=json.loads(p.read_text());label=b["model"];d=records.setdefault(label,{})
  for v in b["rows"]:
   key=(v["index"],v["mode"]);assert key not in d;d[key]=v
 paired={}
 for label,vs in records.items():
  if label=="E3":continue
  base=records.get("E3",{});paired[label]={}
  for mode in ("sequential","parallel"):
   pairs=[(base[k],v) for k,v in vs.items() if k in base and k[1]==mode]
   if not pairs:continue
   paired[label][mode]=dict(n=len(pairs),changed_paths=sum(a["tokens"]!=b["tokens"] for a,b in pairs),gained_exact=sum(not a["exact_tokens"] and b["exact_tokens"] for a,b in pairs),lost_exact=sum(a["exact_tokens"] and not b["exact_tokens"] for a,b in pairs),gained_first=sum(not a["first_correct"] and b["first_correct"] for a,b in pairs),lost_first=sum(a["first_correct"] and not b["first_correct"] for a,b in pairs),mean_margin_delta=float(np.mean([b["first_token_score"]["margin"]-a["first_token_score"]["margin"] for a,b in pairs])))
 save(O/"FINAL_REPORT.json",dict(status=r["status"],gqm=r,paired_vs_E3=paired,guard=json.loads((O/"GUARD_REPORT.json").read_text()),candidate_accepted=False,train_only=True,notes="Physical pilots are constrained L8 studies, not full-model NFM attribution. No semantic/grammar labels or held-out claims."))
 save(O/"STAGE_4.json",dict(status=r["status"]))
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("phase");p.add_argument("--first",type=int,default=0);p.add_argument("--last",type=int,default=0);p.add_argument("--group",type=int,default=0);a=p.parse_args()
 try:
  if a.phase=="calibrate":calibration(a.first,a.last)
  elif a.phase=="calibration-report":calibration_report()
  elif a.phase=="propose":propose(a.first)
  elif a.phase=="screen":screen(a.first)
  elif a.phase=="proposal-report":proposal_report()
  elif a.phase=="guard":guard(O/"proposals",O/"guards",a.group,a.first,a.last)
  elif a.phase=="guard-report":guard_report()
  elif a.phase=="gqm":gqm(a.first,a.last)
  elif a.phase=="final-report":final_report()
  else:raise ValueError(a.phase)
 except subprocess.TimeoutExpired as e:
  print('FCO_RETRYABLE_NATIVE_TIMEOUT',e.timeout,flush=True);sys.exit(75)
