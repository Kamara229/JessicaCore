"""CFL-01: low-dimensional constrained gradient projection with exact FP16/native checks.
Freeze CORE and all context mechanisms. Never relax historical/AD4 reserves or CE ceilings.
Linearized constraints are proposals only; full quantized shadow and native guards decide.
"""
import head_direct_worker as h
from head_direct_worker import *
from scipy.optimize import linprog
C=O/"cfl";C.mkdir(exist_ok=True)
CI=read(O/"CFL_IDENTITY.json")
assert CI["ad4"]==S4 and CI["parent"]==P and CI["seed"]==E
# Efficient double-precision compact score: same complete vocabulary partition as direct runner.
# Everything outside U remains exact through its aggregated logsumexp and maximum.
def calc(a,d,z,quant=False):
 if quant:d=d.half().double();z=z.half().double()
 x,base,ol,om,lp,rr,slot,*_=a
 delta=T.zeros((len(x),len(IDS)),dtype=T.float64)
 for s in (0,1):
  ix=T.where(slot==s)[0]
  q=F.gelu(x[ix]@d[s].T);delta[ix]=q@z[s,:,:64].T+z[s,:,64]
 v=base.index_add(1,HI,delta);normal=T.logaddexp(v.logsumexp(1),ol)
 v=T.logaddexp(v,normal[:,None]+lp)+rr
 lse=T.logaddexp(v.logsumexp(1),ol);y=a[7];gy=v.gather(1,y[:,None])[:,0]
 rival=T.maximum(v.masked_fill(F.one_hot(y,len(U)).bool(),-1e9).max(1).values,om)
 return lse-gy,gy-rival
def load_head(p):
 v=parse_head(p.read_bytes());assert all(q[0]==IDS for q in v)
 return T.tensor(np.stack([x[1] for x in v]),dtype=T.float64),T.tensor(np.stack([x[2] for x in v]),dtype=T.float64)
def data(k):
 a=all_data("AD4",k);return tuple(x.double() if x.is_floating_point() else x for x in a)
def wc(a,c):return (a[8]*c).sum()/a[8].sum()
def loss_lang(a,c,m,mode):
 if mode=="first":w=a[8]*(1.+5.*a[11].double())
 elif mode=="continuation":w=a[8]*(1.+2.*(~a[11]).double())
 else:w=a[8]*(1.+2.*(a[7]==UM[2]).double())
 return (w*(c+.35*F.softplus(1.-m))).sum()/w.sum()
def eval_all(aa,d,z):
 return [calc(a,d,z,True) for a in aa]
def stats(a,c,m):
 pr=a[9];return dict(ce=float(wc(a,c)),correct=int((m>0).sum()),first_correct=int(((m>0)&a[11]).sum()),protected=int(pr.sum()),lost=int((pr&(m<=0)).sum()),reserve_fail=int((pr&(m<a[10])).sum()),min_reserve=float((m[pr]-a[10][pr]).min()))
def flatten(d,z):return T.cat((d.reshape(-1),z.reshape(-1)))
DN=D0.numel()
def unflat(v):return v[:DN].reshape(D0.shape),v[DN:].reshape(Z0.shape)
def grad(x,d,z):return flatten(*T.autograd.grad(x,(d,z),retain_graph=True)).detach()
def paired(d,base):
 def get(path):
  a={}
  for p in sorted(path.glob("batch_*.json")):
   q=read(p)
   for r in q["rows"]:
    key=(r["index"],r["mode"]);assert key not in a;a[key]=r
  return a
 a,b=get(d),get(base);assert set(a)<=set(b)
 out=dict(rows=len(a),changed=0,gained_first=0,lost_first=0,gained_exact=0,lost_exact=0,lost_utf8=0,extra_special=0,unreviewed=0);changes=[]
 for k,x in sorted(a.items()):
  y=b[k]
  for field,name in (("first_correct","first"),("exact_tokens","exact")):
   out["gained_"+name]+=bool(x[field] and not y[field]);out["lost_"+name]+=bool(y[field] and not x[field])
  out["lost_utf8"]+=bool(y["utf8_strict"] and not x["utf8_strict"]);out["extra_special"]+=bool(x["unexpected_special"]>y["unexpected_special"])
  if x["tokens"]!=y["tokens"]:
   out["changed"]+=1;out["unreviewed"]+=not x["exact_tokens"];changes.append(dict(index=k[0],mode=k[1],prompt=x["prompt"],reference=x["reference"],before=y["text"],after=x["text"],exact=x["exact_tokens"]))
 out["changes"]=changes;return out
def prepare():
 assert_inputs();assert digest(A4)==S4
 aa=[data(k) for k in (0,1)];d,z=load_head(O/"EXPANDED_HEAD")
 base=eval_all(aa,d,z);info=[]
 for k,(a,(c,m)) in enumerate(zip(aa,base)):
  assert len(c)==(1232,3784)[k] and T.equal(m>0,a[12]>0)
  err=float(T.max(T.abs(c-a[13])));mar=float(T.max(T.abs(m-a[12])))
  assert max(err,mar)<.003
  info.append(dict(**stats(a,c,m),max_ce_error=err,max_margin_error=mar,native_parent_ce=float(wc(a,a[13]))))
 assert sum(x["protected"] for x in info)==2242
 # Quantized cached relative score is a screening model; preserve a nontrivial
 # CE improvement margin to avoid the previous ~5e-8 native rounding rejection.
 save(C/"PREPARED.json",dict(source=CI,baseline=info,cache_rows=[1232,3784],head_bytes=len(EXPANDED),strict_native_gate=True,ce_screen_cushion=2e-6))
 print("CFL_PREPARED",info,flush=True)
def candidate_report():
 out=[]
 for p in sorted((C/"candidates").glob("*/PROPOSAL.json")):
  q=read(p);d=p.parent;assert q["sha"]==digest(d/"HEAD")
  a,b=[guard_summary(d/"native_guard",k) for k in (0,1)]
  g=gen_summary(d/"generation")
  ok=a["full"] and b["full"] and a["lost"]==a["reserve_fail"]==b["lost"]==b["reserve_fail"]==0 and a["ce"]<=min(a["parent_ce"],I["ad4_ce"][0]) and b["ce"]<=min(b["parent_ce"],I["ad4_ce"][1])
  row=dict(proposal=q,native_legacy=a,native_school=b,native_guard_pass=bool(ok),generation=g)
  if g["rows"]:row["paired"]=paired(d/"generation",O/"AD4_generation")
  out.append(row)
 return out
def parent():
 # Persist the selected lineage. A successor must preserve every positive target
 # and actual language success of the immediate predecessor, not only AD4.
 rows=candidate_report()
 old=read(C/"SELECTED.json")
 opts=[q for q in rows if q["native_guard_pass"] and q["generation"]["full"] and not any(q["paired"][k] for k in ("lost_exact","lost_first","lost_utf8","extra_special")) and (q["paired"]["gained_first"] or q["paired"]["gained_exact"])]
 rank=lambda x:(x["generation"]["exact"],x["generation"]["first"],x["generation"]["mean_lcp"],-x["native_school"]["ce"])
 if old:
  matches=[q for q in opts if q["proposal"]["sha"]==old["proposal"]["sha"]];assert len(matches)==1
  old=matches[0]
  for q in sorted(opts,key=rank,reverse=True):
   if rank(q)<=rank(old) or q["proposal"]["parent_head"]!=old["proposal"]["sha"]:continue
   if q["native_legacy"]["ce"]>old["native_legacy"]["ce"] or q["native_school"]["ce"]>old["native_school"]["ce"]:continue
   qd=C/"candidates"/q["proposal"]["sha"];od=C/"candidates"/old["proposal"]["sha"]
   diff=paired(qd/"generation",od/"generation")
   if any(diff[k] for k in ("lost_exact","lost_first","lost_utf8","extra_special")):continue
   preserved=True
   for name in ("legacy","school"):
    a={r[0]:r for p in (od/"native_guard"/name).glob("batch_*.json") for r in read(p)["rows"]}
    b={r[0]:r for p in (qd/"native_guard"/name).glob("batch_*.json") for r in read(p)["rows"]}
    assert set(a)==set(b)
    if any(v[3]>0 and b[j][3]<min(v[3]*.5,.02) for j,v in a.items()):preserved=False
   if not preserved:continue
   old=q;save(C/"SELECTED.json",old);break
  return C/"candidates"/old["proposal"]["sha"]/"HEAD",old
 if not opts:return O/"EXPANDED_HEAD",None
 q=max(opts,key=rank);save(C/"SELECTED.json",q)
 return C/"candidates"/q["proposal"]["sha"]/"HEAD",q
def propose(rnd):
 out=C/f"round_{rnd:02d}";out.mkdir(exist_ok=True)
 if (out/"REPORT.json").exists():return
 aa=[data(0),data(1)];p,inc=parent();d,z=load_head(p);pv=flatten(d,z);p_sha=digest(p)
 orig=eval_all(aa,*load_head(O/"EXPANDED_HEAD"));cur=eval_all(aa,d,z)
 # Bind all 2242 protected targets. If a successor was fully attested, add its
 # correct targets to the optimization constraints, without replacing AD4 gates.
 masks=[];res=[]
 for a,(c,m) in zip(aa,cur):
  pr=a[9]|(m>0);rr=T.maximum(a[10],T.where(m>0,T.minimum(m*.5,T.full_like(m,.02)),T.zeros_like(m)))
  masks.append(pr);res.append(rr)
 d=d.requires_grad_();z=z.requires_grad_();v0=[calc(a,d,z) for a in aa]
 directions=[];labels=[]
 def add(v,label):
  if not T.isfinite(v).all() or float(v.abs().max())<1e-14:return
  # Infinity norm caps any single parameter change at .02 per unit. The LP
  # coefficients and total trust-region bound give an explicit local step.
  v=v*(.02/v.abs().max());directions.append(v);labels.append(label)
 for mode in ("first","continuation","eos"):
  add(-grad(loss_lang(aa[1],*v0[1],mode),d,z),"gradient_"+mode)
 for k in (0,1):add(-grad(wc(aa[k],v0[k][0]),d,z),"gradient_ce_"+str(k))
 # Most vulnerable protected rows: paired gradient directions, not a penalty-only update.
 for k,a in enumerate(aa):
  m=v0[k][1];slack=m.detach()-res[k]
  ids=T.where(masks[k])[0];ids=ids[T.argsort(slack[ids])[:8]]
  for chunk in ids.split(2):
   add(grad(m[chunk].mean(),d,z),"guard_"+str(k)+"_"+str(int(chunk[0])))
 for f in CI["pins"]:
  v=flatten(*load_head(O/"source_heads"/f/"HEAD"))
  add(v-pv,"toward_"+f[:8])
 # Only meaningful coordinates are changed. Include fixed-down and full directions
 # on alternating rounds; retain actual old frozen core weights.
 if rnd%2==1:
  for i in range(len(directions)):
   directions[i]=directions[i].clone();directions[i][:DN]=0
 keep=[i for i,v in enumerate(directions) if float(v.abs().max())>0]
 directions=[directions[i] for i in keep];labels=[labels[i] for i in keep]
 A=T.stack(directions);assert A.shape[1]==len(pv)
 # Local directional derivatives of all protected margins and weighted losses.
 # Full exact FP16 scores are recomputed after solving; no claim that LP itself is exact.
 mode=("first","continuation","eos")[rnd%3];eps=.01
 def quantities(vec):
  dd,zz=unflat(vec)
  vals=[calc(a,dd,zz) for a in aa]
  m=T.cat([vals[k][1][masks[k]] for k in (0,1)])
  ces=T.stack([wc(a,vals[k][0]) for k,a in enumerate(aa)])
  obj=loss_lang(aa[1],*vals[1],mode)
  return m,ces,obj
 with T.no_grad():
  m0,c0,o0=quantities(pv);js=[];cs=[];os0=[]
  for v in A:
   m,c,o=quantities(pv+eps*v);js.append(((m-m0)/eps).numpy());cs.append(((c-c0)/eps).numpy());os0.append(float((o-o0)/eps))
  J=np.stack(js,1);CJ=np.stack(cs,1);obj=np.array(os0)
  slack=(m0-T.cat([res[k][masks[k]] for k in (0,1)])).numpy()
  basece=np.array([float(wc(a,orig[k][0])) for k,a in enumerate(aa)])
  curce=np.array([float(wc(a,cur[k][0])) for k,a in enumerate(aa)])
  ceil=np.minimum(basece,curce)
  # Maintain nonnegative protected slack. Demand a small, meaningful CE descent
  # in both sets (in cache), not a tolerance permitting a native regression.
  bound=slack-np.minimum(np.maximum(slack,0)*.10,.0005)
  ce_upper=ceil-c0.numpy()-2e-6
  rows=[];best=[]
  for trust in (.025,.05,.1,.25,.5,1.,2.,4.):
   if left()<180:break
   mat=np.vstack((-J,CJ,np.ones((1,len(A)))))
   rhs=np.r_[bound,ce_upper,trust]
   sol=linprog(obj,A_ub=mat,b_ub=rhs,bounds=(0,trust),method="highs",options={"time_limit":5.})
   entry=dict(trust=trust,status=int(sol.status),message=sol.message,feasible=bool(sol.success))
   if not sol.success:rows.append(entry);continue
   x=sol.x;assert np.max(mat@x-rhs)<1e-6
   delta=T.from_numpy(x)@A
   entry["predicted_loss_delta"]=float(obj@x);entry["max_parameter_change"]=float(delta.abs().max());entry["coefficients"]={n:float(y) for n,y in zip(labels,x) if y>1e-9}
   physical=[]
   for step in (1.,.5,.25):
    dd,zz=unflat(pv+step*delta);raw=head_bytes(dd,zz);t=sha(raw);val=eval_all(aa,dd,zz)
    info=[stats(a,c,m) for a,(c,m) in zip(aa,val)]
    safe=all(T.all(val[k][1][masks[k]]>=res[k][masks[k]]).item() for k in (0,1)) and all(info[k]["ce"]<=ceil[k]-2e-6 for k in (0,1))
    score0=float(loss_lang(aa[1],*val[1],mode));rec=dict(sha=t,step=step,stats=info,shadow_feasible=bool(safe),loss=score0)
    physical.append(rec)
    if safe and t!=p_sha and not (C/"candidates"/t/"PROPOSAL.json").exists():
     rank=(info[1]["first_correct"],info[1]["correct"],-score0,-info[1]["ce"])
     best.append((rank,t,raw,info,score0,trust,step,entry["coefficients"]))
   entry["physical"]=physical;rows.append(entry)
  # Export at most two genuinely distinct feasible proposals per round. Native
  # attestation is the bottleneck, not more thousands of weight proposals.
  seen=set();export=[]
  for rank,t,raw,info,loss,trust,step,co in sorted(best,key=lambda q:q[0],reverse=True):
   if t in seen:continue
   seen.add(t);dest=C/"candidates"/t;dest.mkdir(parents=True,exist_ok=True);atomic(dest/"HEAD",raw)
   q=dict(sha=t,bank="AD4",bank_sha=S4,round=rnd,parent_head=p_sha,shadow_feasible=True,legacy=info[0],school=info[1],rank=list(rank),objective=mode,loss=loss,trust=trust,step=step,coefficients=co,head_bytes=len(raw),added_bytes=7128,candidate_accepted=False)
   save(dest/"PROPOSAL.json",q);export.append(t)
   if len(export)>=2:break
  save(out/"REPORT.json",dict(round=rnd,parent_head=p_sha,mode=mode,directions=labels,constraints=len(bound)+2,ce_ceiling=ceil.tolist(),native_required=True,lp_trials=rows,exported=export))
 print("CFL_PROJECTION",rnd,mode,export,flush=True)
def report(terminal=False):
 rows=candidate_report();p,sel=parent()
 # Preserve distinction: no formal acceptance unless all changed paths are exact
 # corrections and there is a measured free-generation gain.
 accepted=bool(sel and not sel["paired"]["unreviewed"])
 save(C/"FINAL_REPORT.json",dict(status="terminal" if terminal else "running",train_only=True,production_promotion=False,parent_bank_sha=S4,selected=sel,accepted_research=accepted,baseline=gen_summary(O/"AD4_generation"),preparation=read(C/"PREPARED.json"),rounds=[read(p) for p in sorted(C.glob("round_*/REPORT.json"))],candidates=rows,remaining_seconds=max(0,int(left())),stop_reason=read(C/"STOP.json"),limitations="Low dimensional projected directions, not proof of global feasibility. FP16 shadow screening plus strict native guard. No independent DEV/EXAM or semantic attestation. CORE is fixed in CFL-01."))
def run_slice(seconds):
 limit=min(DEADLINE,time.time()+seconds)
 if not (C/"PREPARED.json").exists():prepare()
 while min(left(),limit-time.time())>150:
  work=False
  pp,selected=parent();parent_sha=digest(pp)
  for q in sorted(candidate_report(),key=lambda x:x["proposal"]["rank"],reverse=True):
   if q["proposal"]["parent_head"]!=parent_sha:continue
   p=q["proposal"];d=C/"candidates"/p["sha"];a,b=q["native_legacy"],q["native_school"]
   rejected=any(v["lost"] or v["reserve_fail"] or (v["full"] and v["ce"]>v["parent_ce"]) for v in (a,b))
   if rejected:continue
   # Guard before language claim. Complete one leading candidate rather than screen all.
   for k,n in ((0,18),(1,54)):
    if (a,b)[k]["full"]:continue
    dest=d/"native_guard"/("legacy","school")[k]
    i=next(i for i in range(n) if not (dest/f"batch_{i:03d}.json").exists())
    guard_one(A4,d/"HEAD",d/"native_guard",k,i);work=True;break
   if work:break
   if q["native_guard_pass"]:
    g=d/"generation";missing=[i for i in range(71) if not (g/f"batch_{i:03d}.json").exists()]
    if missing:generation(A4,d/"HEAD",g,missing[0]);work=True;break
  if work:continue
  rnd=len(list(C.glob("round_*/REPORT.json")))
  if rnd>=6:
   save(C/"STOP.json",dict(reason="registered_projection_hypotheses_exhausted"));break
  propose(rnd)
 report();assert_inputs()
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--slice",type=int,default=380);p.add_argument("--final",action="store_true");a=p.parse_args()
 if a.final:report(True)
 else:run_slice(a.slice)
