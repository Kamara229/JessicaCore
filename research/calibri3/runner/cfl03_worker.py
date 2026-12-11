"""CFL-01: low-dimensional constrained gradient projection with exact FP16/native checks.
Freeze CORE and all context mechanisms. Never relax historical/AD4 reserves or CE ceilings.
Linearized constraints are proposals only; full quantized shadow and native guards decide.
"""
import head_direct_worker as h
from head_direct_worker import *
from scipy.optimize import linprog
import functools,re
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
@functools.lru_cache(maxsize=2)
def data(k):
 a=all_data("AD4",k);return tuple(x.double() if x.is_floating_point() else x for x in a)
def wc(a,c):return (a[8]*c).sum()/a[8].sum()

# Strict structured TRAIN scoring: completed words and complete canonical sentences,
# not the shared subword "Ма". This is an evaluation/training label, never a decoder rule.
@functools.lru_cache(maxsize=1)
def role_rows():
 mapping={}
 for _,p,g,q,cap in PLAN:
  raw=DEC(g,True);words=list(re.finditer(rb"[^\s.]+",raw))
  assert len(words) in (1,3)
  off=0
  for j,y in enumerate(g):
   bs=DEC([y],True);end=off+len(bs)
   hits=[k for k,m in enumerate(words) if off<m.end() and end>m.start()]
   role=(hits[0] if len(words)==3 else 3) if hits else 4
   completion=bool(hits and end>=words[hits[-1]].end())
   # Both real slots: prefix position j for slot0 and j-1 for slot1.
   for slot in (0,1):
    if j<slot:continue
    key=(tuple(p+g[:j-slot]),slot,y);v=(role,completion)
    assert key not in mapping or mapping[key]==v
    mapping[key]=v
   off=end
  assert off==len(raw)
 ps,ts,by,order=groups(1);out=[]
 for i in order:
  for j in by[i]:
   _,slot,y,_=ts[j];key=(tuple(ps[i]),slot,y);assert key in mapping,("unmapped school row",j)
   out.append(mapping[key])
 assert len(out)==3784
 return T.tensor([r[0] for r in out]),T.tensor([r[1] for r in out])
def loss_lang(a,c,m,mode):
 roles,ends=role_rows()
 assert len(c)==len(roles)
 # Subject includes all its tokens, with extra emphasis on the word-ending
 # token which disambiguates Мама/Мальчик; action/object and EOS alternate.
 focus={"first":(0,),"continuation":(1,2),"eos":(0,1,2,4)}[mode]
 mask=T.zeros_like(ends)
 for k in focus:mask|=roles==k
 w=a[8]*(1.+3.*mask.double()+1.5*(mask&ends).double())
 # Smooth hard-token emphasis: do not let an easy first token hide a wrong word ending.
 hard=1.+.5*T.sigmoid(-m.detach()/2.)
 return (w*hard*(c+.45*F.softplus(1.-m))).sum()/(w*hard).sum()
def word_marks(r):
 ref=re.findall(r"[а-яё]+",r["reference"].casefold());out=re.findall(r"[а-яё]+",r["text"].casefold()) if r["utf8_strict"] and not r["unexpected_special"] else []
 if len(ref)==1:
  return dict(kind="class",subject=False,action=False,object=False,complete=bool(out==ref and r["utf8_strict"] and r["raw_eos"] and not r["unexpected_special"] and r["text"].strip().casefold()==ref[0]),ordered=0)
 assert len(ref)==3
 ordered=0
 for a,b in zip(ref,out):
  if a!=b:break
  ordered+=1
 normalized=" ".join(r["text"].strip().casefold().split())
 return dict(kind="sentence",subject=bool(out and out[0]==ref[0]),action=ref[1] in out,object=ref[2] in out,complete=bool(normalized==" ".join(ref)+"." and r["utf8_strict"] and r["raw_eos"] and not r["unexpected_special"]),ordered=ordered)
def semantic(d):
 rows=[r for p in sorted(d.glob("batch_*.json")) for r in read(p)["rows"]]
 out=dict(rows=len(rows),sentences=0,classes=0,complete_sentences=0,complete_classes=0,subject=0,action=0,object=0,ordered_words=0)
 for r in rows:
  q=word_marks(r)
  if q["kind"]=="class":out["classes"]+=1;out["complete_classes"]+=q["complete"];continue
  out["sentences"]+=1;out["complete_sentences"]+=q["complete"]
  for k in ("subject","action","object"):out[k]+=q[k]
  out["ordered_words"]+=q["ordered"]
 return out
def semkey(q):
 s=q["semantic"];g=q["generation"]
 return (s["complete_sentences"],s["complete_classes"],s["subject"]+s["action"]+s["object"],s["ordered_words"],s["subject"],g["exact"],g["first"],-g["repeat"],g["mean_lcp"] or 0,-q["native_school"]["ce"])
def semantic_preserved(new,old):
 # Preserve actual correct completed answers; enforce per-role aggregate nonregression.
 # Partial changed outputs still require human review; no general semantic proof.
 a,b=new["semantic"],old["semantic"]
 return all(a[k]>=b[k] for k in ("complete_sentences","complete_classes","subject","action","object"))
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
  row=dict(proposal=q,native_legacy=a,native_school=b,native_guard_pass=bool(ok),generation=g,semantic=semantic(d/"generation"),quarantine=read(d/"QUARANTINED.json"))
  if g["rows"]:row["paired"]=paired(d/"generation",O/"AD4_generation")
  out.append(row)
 return out
def parent():
 rows=candidate_report();old=read(C/"SELECTED.json");assert old
 matches=[q for q in rows if q["proposal"]["sha"]==old["proposal"]["sha"]];assert len(matches)==1
 old=matches[0];assert old["native_guard_pass"] and old["generation"]["full"]
 opts=[q for q in rows if not q["quarantine"] and q["native_guard_pass"] and q["generation"]["full"] and q["proposal"]["parent_head"]==old["proposal"]["sha"] and not any(q["paired"][k] for k in ("lost_exact","lost_first","lost_utf8","extra_special"))]
 for q in sorted(opts,key=semkey,reverse=True):
  if semkey(q)<=semkey(old) or not semantic_preserved(q,old):continue
  if q["native_legacy"]["ce"]>old["native_legacy"]["ce"] or q["native_school"]["ce"]>old["native_school"]["ce"]:continue
  qd=C/"candidates"/q["proposal"]["sha"];od=C/"candidates"/old["proposal"]["sha"]
  diff=paired(qd/"generation",od/"generation")
  if any(diff[k] for k in ("lost_exact","lost_first","lost_utf8","extra_special")):continue
  if not preserve_native(qd,od):continue
  old=q;save(C/"SELECTED.json",old);break
 return C/"candidates"/old["proposal"]["sha"]/"HEAD",old
def preserve_native(qd,od):
 for name in ("legacy","school"):
  a={r[0]:r for p in (od/"native_guard"/name).glob("batch_*.json") for r in read(p)["rows"]}
  b={r[0]:r for p in (qd/"native_guard"/name).glob("batch_*.json") for r in read(p)["rows"]}
  assert set(a)==set(b)
  if any(v[3]>0 and b[j][3]<min(v[3]*.5,.02) for j,v in a.items()):return False
 return True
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
 # Target difficult initial predictions rather than optimizing only the mean.
 a=aa[1];ce,ma=v0[1]
 roles,ends=role_rows()
 for label,mask in (("subject_wrong",(roles==0)&(ma.detach()<0)),("subject_ending_wrong",(roles==0)&ends&(ma.detach()<0)),("action_wrong",(roles==1)&(ma.detach()<0)),("object_wrong",(roles==2)&(ma.detach()<0)),("category_wrong",(roles==3)&(ma.detach()<0))):
  if mask.any():
   add(-grad((ce[mask]+.5*F.softplus(1-ma[mask])).mean(),d,z),"target_"+label)
 for k in (0,1):add(-grad(wc(aa[k],v0[k][0]),d,z),"gradient_ce_"+str(k))
 # Most vulnerable protected rows: paired gradient directions, not a penalty-only update.
 for k,a in enumerate(aa):
  m=v0[k][1];slack=m.detach()-res[k]
  ids=T.where(masks[k])[0];ids=ids[T.argsort(slack[ids])[:(8 if rnd<5 else 16)]]
  for chunk in ids.split(2):
   add(grad(m[chunk].mean(),d,z),"guard_"+str(k)+"_"+str(int(chunk[0])))
 for f in CI["pins"]:
  v=flatten(*load_head(O/"source_heads"/f/"HEAD"))
  add(v-pv,"toward_"+f[:8])
 # Only meaningful coordinates are changed. Include fixed-down and full directions
 # on alternating rounds; retain actual old frozen core weights.
 if rnd%4==1:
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
  for trust in ((.05,.1,.25,.5,1.,2.,4.,8.) if rnd%2 else (.025,.1,.5,1.,2.,4.,8.,12.)):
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
     rank=(-score0,info[1]["correct"],info[1]["first_correct"],-info[1]["ce"])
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
 save(C/"FINAL_REPORT.json",dict(joint=joint_report(),cfl03_source=SOURCE3,baseline_cfl9=semantic(C/"candidates"/SOURCE3["selected"]/"generation"),status="terminal" if terminal else "running",train_only=True,production_promotion=False,parent_bank_sha=S4,selected=sel,accepted_research=accepted,baseline=gen_summary(O/"AD4_generation"),preparation=read(C/"PREPARED.json"),rounds=[read(p) for p in sorted(C.glob("round_*/REPORT.json"))],candidates=rows,remaining_seconds=max(0,int(left())),stop_reason=read(C/"STOP.json"),limitations="Low dimensional projected directions, not proof of global feasibility. FP16 shadow screening plus strict native guard. No independent DEV/EXAM or semantic attestation. Word-based structured TRAIN proxy only. Main HEAD projection uses AD4 CORE; separate joint branch recalibrates HEAD on fresh changed-bank features and requires full paired native guards. No independent semantic generalization proof."))

# Fixed AD4 baseline ledger from a previously fully verified CFL-2. Reuse
# only exact historical reference values (not changed candidate scores).
SOURCE=read(O/"CFL02_SOURCE.json")
SOURCE3=read(O/"CFL03_SOURCE.json")
JDIR=C/"joint";JDIR.mkdir(exist_ok=True)
@functools.lru_cache(maxsize=2)
def reference_rows(k):
 name=("legacy","school")[k];d=C/"candidates"/SOURCE["selected"]/"native_guard"/name
 rr={}
 for f in sorted(d.glob("batch_*.json")):
  q=read(f);assert q["bank_sha"]==S4 and q["head_sha"]==SOURCE["selected"]
  for r in q["rows"]:
   assert r[0] not in rr;rr[r[0]]=r
 assert set(rr)==set(range((1232,3784)[k]))
 return rr
def fast_guard(bank,head,out,k,b):
 ps,ts,by,order=groups(k);keys=order[b*48:(b+1)*48];ix=[i for a in keys for i in by[a]]
 name=("legacy","school")[k];dest=out/name;dest.mkdir(parents=True,exist_ok=True);p=dest/f"batch_{b:03d}.json"
 if p.exists():
  a=read(p);assert a["head_sha"]==digest(head) and a["bank_sha"]==digest(bank) and [r[0] for r in a["rows"]]==ix;return
 ref=reference_rows(k);v=h.native_read(bank,[ps[i] for i in keys],head);rows=[]
 for i,(_,z,_) in zip(keys,v):
  for j in by[i]:
   _,s,y,w=ts[j];ce,ma=score(z[s],y);r=ref[j];assert r[1]==w
   rows.append([j,w,ce,ma,r[4],r[5],r[6],r[7]])
 save(p,dict(head_sha=digest(head),bank_sha=digest(bank),rows=rows,reference_head=SOURCE["selected"],reference_bank=S4))
# Native scores are still evaluated on every changed candidate. A bounded
# CORE gradient probe uses actual current trained HEAD, not the original HEAD.
def joint_setup(head,selected):
 import sfl_train as sfl
 d,z=load_head(head);net=sfl.net_at(A4)
 net.head=[(T.tensor(IDS),d[k].float(),z[k,:,:64].float(),z[k,:,64].float()) for k in (0,1)]
 p=JDIR/"setup";p.mkdir(exist_ok=True);ids=[0,1,2,3,4,5,6,7,24,49,71,100,130,160,190,220,250,283]
 offsets0=[0 if k%3==0 else max(0,(len(PLAN[i][2])-2)*(k%3)//3) for k,i in enumerate(ids)]
 ps=[PLAN[i][1]+PLAN[i][2][:j] for i,j in zip(ids,offsets0)];ta,_=native(M,R/"BANK.c3pk",ps,"tail7")
 nr=h.native_read(A4,ps,head);g=[];errors=[]
 for i,j,prefix,(_,v),(_,nz,_) in zip(ids,offsets0,ps,ta,nr):
  gold=PLAN[i][2][j:]
  q=sfl.forward(net,prefix,v)[0];err=float(np.max(np.abs(q.detach().numpy()-nz)));errors.append(err)
  assert err<.003 and np.array_equal(q.detach().numpy().argmax(-1),nz.argmax(-1)),("joint parity",err)
  loss=0.
  for slot,y in enumerate(gold[:2]):
   rival=nz[slot].copy();rival[y]=-np.inf
   loss+=(1. if slot==0 else .5)*(q[slot].logsumexp(0)-q[slot,y]+.35*F.softplus(1.+q[slot,int(rival.argmax())]-q[slot,y]))
  g.append(net.vector_grad(loss))
 # Estimate protected anchor directions at the exact same HEAD. These are
 # screening gradients; full native checks are mandatory and not replaced.
 anchors=[];slack=[]
 for k in (0,1):
  ps,ts,_,_=groups(k);pr=reference_rows(k)
  par=C/"candidates"/selected["proposal"]["sha"]/"native_guard"/("legacy","school")[k]
  ledger={r[0]:r for f in par.glob("batch_*.json") for r in read(f)["rows"]}
  ids=sorted((j for j in ledger if ledger[j][3]>0),key=lambda j:ledger[j][3]-max(pr[j][5],min(ledger[j][3]*.5,.02)))[:8]
  prefixes=[ps[ts[j][0]] for j in ids];ta,_=native(M,R/"BANK.c3pk",prefixes,"tail7");nr=h.native_read(A4,prefixes,head)
  for j,prefix,(_,v),(_,nz,_) in zip(ids,prefixes,ta,nr):
   _,slot,y,_=ts[j];q=sfl.forward(net,prefix,v)[0][slot];assert float(np.max(np.abs(q.detach().numpy()-nz[slot])))<.003
   r=nz[slot].copy();r[y]=-np.inf;rr=int(r.argmax());anchors.append(net.vector_grad(q[y]-q[rr]));slack.append(float(nz[slot,y]-nz[slot,rr]-max(pr[j][5],min(ledger[j][3]*.5,.02))))
 assert len(g)==18 and len(anchors)==16 and min(slack)>=-1e-5
 gv=np.mean(g,axis=0);A=np.stack(anchors);slack=np.array(slack);base=A4.read_bytes();cur=T.cat([x.detach().reshape(-1).double() for x in net.params]).numpy()
 # Discrete physical directions: exact adjacent FP16 steps. No full-size float
 # model and no change outside the six existing L8 records.
 offsets=[];delta=[];count=0
 for i in net.mids:
  c,s,code,shape,unit,dc,ds=net.train[i];a,b,e=net.rec[i][4:]
  for start,origin,coord,u,physical in [(a,c,dc,unit,base[a:b]),(b,s,ds,None,base[b:e])]:
   raw=np.frombuffer(physical,"<f2");orig=origin.numpy().flatten().astype("f8");qq=coord.detach().numpy().flatten().astype("f8")
   offsets.extend(range(start,start+2*len(raw),2))
   vals=[]
   for sign in (-1,1):
    v=np.nextafter(raw,np.float16(sign*np.inf),dtype=np.float16).astype("f8")
    vals.append(((v-orig)/u if u is not None else np.log(v/orig))-qq)
   delta.extend(np.stack(vals,1));count+=len(raw)
 D=np.array(delta);assert D.shape==(N,2) and len(cur)==N and np.isfinite(D).all()
 # One discrete direction per coordinate, ranked by first/second-token objective.
 # Limit changes using all sampled protected anchor gradients.
 step=(gv[:,None]*D).argmin(1);ds=D[np.arange(N),step];cost=gv*ds;J=A*ds
 # LP screening, then deterministic greedy binary rounding with exact original
 # anchor inequalities. Full native guard still determines scientific eligibility.
 for budget in (32,128,384):
  take=[];change=np.zeros(len(A))
  for j in np.argsort(cost):
   if len(take)>=budget or cost[j]>=0:break
   proposed=change+J[:,j]
   if np.all(proposed>=-slack*.5):take.append(int(j));change=proposed
  if not take:continue
  # Serialize byte-identical physical ULP moves directly, avoiding approximate
  # reconstruction of the fixed bank. Assert unchanged size and six-record scope.
  buf=bytearray(base)
  for j in take:
   off=offsets[j];v=np.frombuffer(base[off:off+2],"<f2")[0]
   buf[off:off+2]=np.nextafter(v,np.float16(-np.inf if step[j]==0 else np.inf),dtype=np.float16).tobytes()
  t=sha(buf);dest=JDIR/t;dest.mkdir(exist_ok=True);atomic(dest/"BANK.c3pk",bytes(buf));atomic(dest/"HEAD",head.read_bytes())
  save(dest/"PROPOSAL.json",dict(bank_sha=t,head_sha=digest(head),parent_head=digest(head),parent_bank=S4,changed_coordinates=len(take),budget=budget,anchor_min_slack=float(np.min(slack+change)),estimated_objective_delta=float(cost[take].sum()),core_bytes=len(buf),head_bytes=len(head.read_bytes()),train_only=True))
 save(p/"REPORT.json",dict(parent_head=digest(head),parent_bank=S4,first_slot_and_second_slot_prompts=len(g),anchor_rows=len(anchors),max_parity=max(errors),candidates=[x.parent.name for x in JDIR.glob("*/PROPOSAL.json")],limitations="CORE screening uses sampled anchor constraints, not full CFL projection; unchanged trained HEAD is paired with updated CORE. No full joint gradient claim."))

# Alternating joint compensation: new CORE bank, fresh complete native features,
# constrained HEAD step at exact new bank, independent native validation.
def joint_anchor():
 q=read(JDIR/"ANCHOR.json");assert q
 p=C/"candidates"/q["head"];assert digest(p/"HEAD")==q["head"]
 return q,p
@functools.lru_cache(maxsize=2)
def joint_data(k):
 q,p=joint_anchor();tag="joint-"+q["bank"][:12]
 a=list(h.all_data(tag,k));ps,ts,by,order=groups(k)
 name=("legacy","school")[k]
 parent_rows={r[0]:r for f in (p/"native_guard"/name).glob("batch_*.json") for r in read(f)["rows"]}
 ix=[j for i in order for j in by[i]];assert len(parent_rows)==len(ix)==(1232,3784)[k]
 ar=np.array([parent_rows[j] for j in ix])
 # Original AD4 historical reserve AND all acquired correct predictions of the anchor.
 a[9]=T.tensor((ar[:,4]>0)|(ar[:,3]>0))
 a[10]=T.tensor(np.maximum(ar[:,5],np.where(ar[:,3]>0,np.minimum(ar[:,3]*.5,.02),0.)),dtype=T.float64)
 a[12]=T.tensor(ar[:,3]);a[13]=T.tensor(ar[:,2])
 return tuple(x.double() if x.is_floating_point() else x for x in a)
def joint_compensate():
 q,p=joint_anchor();dest=JDIR/"compensated";dest.mkdir(exist_ok=True)
 aa=[joint_data(0),joint_data(1)];d,z=load_head(p/"HEAD");pv=flatten(d,z);d=d.requires_grad_();z=z.requires_grad_()
 vals=[calc(a,d,z) for a in aa];dirs=[];names=[]
 def add(v,n):
  if T.isfinite(v).all() and float(v.abs().max())>1e-14:dirs.append(v*(.02/v.abs().max()));names.append(n)
 for mode in ("first","continuation","eos"):add(-grad(loss_lang(aa[1],*vals[1],mode),d,z),mode)
 for k in (0,1):
  a=aa[k];ce,m=vals[k];add(-grad(wc(a,ce),d,z),"ce"+str(k))
  ids=T.where(a[9])[0];ids=ids[T.argsort((m.detach()-a[10])[ids])[:16]]
  for chunk in ids.split(2):add(grad(m[chunk].mean(),d,z),"guard"+str(k)+":"+str(int(chunk[0])))
 for f in CI["pins"]:add(flatten(*load_head(O/"source_heads"/f/"HEAD"))-pv,"night:"+f[:8])
 A=T.stack(dirs);ceil=np.array([float(wc(a,a[13])) for a in aa]);masks=[a[9] for a in aa];res=T.cat([a[10][a[9]] for a in aa])
 def quant(v,physical=False):
  dd,zz=unflat(v);vs=[calc(a,dd,zz,physical) for a in aa]
  return T.cat([m[a[9]] for a,(c,m) in zip(aa,vs)]),T.stack([wc(a,c) for a,(c,m) in zip(aa,vs)]),loss_lang(aa[1],*vs[1],"continuation"),vs
 with T.no_grad():
  m0,c0,o0,_=quant(pv);js=[];cs=[];obj=[]
  for v in A:
   m,c,o,_=quant(pv+.01*v);js.append(((m-m0)/.01).numpy());cs.append(((c-c0)/.01).numpy());obj.append(float((o-o0)/.01))
  J=np.stack(js,1);CJ=np.stack(cs,1);obj=np.array(obj)
  # May start from an infeasible CORE step: explicitly require restoration, not merely
  # descent relative to the changed bank. Cushion does not relax the native guard.
  slack=(m0-res).numpy();rhs0=slack-np.minimum(np.maximum(slack,0)*.05,.0003)
  trials=[];best=[]
  for trust in (.025,.1,.25,.5,1.,2.,4.,8.,12.):
   if left()<180:break
   mat=np.vstack((-J,CJ,np.ones((1,len(A)))))
   rhs=np.r_[rhs0,ceil-c0.numpy()-2e-5,trust]
   sol=linprog(obj,A_ub=mat,b_ub=rhs,bounds=(0,trust),method="highs",options={"time_limit":5.})
   rec=dict(trust=trust,feasible=bool(sol.success),status=int(sol.status),message=sol.message)
   if sol.success:
    assert np.max(mat@sol.x-rhs)<1e-6
    delta=T.from_numpy(sol.x)@A;physical=[]
    for step in (1.,.5,.25):
     vec=pv+step*delta;m,c,o,vs=quant(vec,True);dd,zz=unflat(vec)
     safe=bool(T.all(m>=res) and np.all(c.numpy()<=ceil-2e-5))
     raw=head_bytes(dd,zz);t=sha(raw);entry=dict(sha=t,step=step,safe=safe,ce=c.tolist(),min_slack=float((m-res).min()),loss=float(o))
     physical.append(entry)
     if safe:best.append((float(o),t,raw,entry))
    rec["physical"]=physical
   trials.append(rec)
  exported=[];seen=set()
  for _,t,raw,entry in sorted(best,key=lambda x:x[0]):
   if t in seen:continue
   seen.add(t);d=dest/t;d.mkdir(exist_ok=True);atomic(d/"HEAD",raw)
   save(d/"PROPOSAL.json",dict(head_sha=t,bank_sha=q["bank"],parent_head=q["head"],parent_bank=S4,screen=entry,train_only=True));exported.append(t)
   if len(exported)>=2:break
  save(JDIR/"COMPENSATION.json",dict(anchor=q,ce_ceil=ceil.tolist(),baseline_core_ce=c0.tolist(),baseline_min_slack=float(slack.min()),constraints=len(slack)+2,directions=names,trials=trials,exported=exported))
def joint_report():
 q=read(JDIR/"ANCHOR.json");rows=[]
 for f in sorted((JDIR/"compensated").glob("*/PROPOSAL.json")):
  v=read(f);d=f.parent;assert v["head_sha"]==digest(d/"HEAD")
  a,b=[guard_summary(d/"native_guard",k) for k in (0,1)];g=gen_summary(d/"generation")
  parent_dir=C/"candidates"/v["parent_head"]
  ok=a["full"] and b["full"] and not any(x["lost"] or x["reserve_fail"] for x in (a,b))
  if ok:
   ok=preserve_native(d,parent_dir)
   for k,x in enumerate((a,b)):
    ref=guard_summary(parent_dir/"native_guard",k);ok=bool(ok and x["ce"]<=ref["ce"] and x["ce"]<=x["parent_ce"])
  dif=paired(d/"generation",parent_dir/"generation") if g["rows"] else None
  rows.append(dict(proposal=v,native_legacy=a,native_school=b,native_guard_pass=bool(ok),generation=g,semantic=semantic(d/"generation"),paired=dif))
 eligible=[v for v in rows if v["native_guard_pass"] and v["generation"]["full"] and not any(v["paired"][k] for k in ("lost_exact","lost_first","lost_utf8","extra_special"))]
 if q:
  anchor_sem=semantic(C/"candidates"/q["head"]/"generation")
  eligible=[v for v in eligible if semantic_preserved(v,dict(semantic=anchor_sem))]
 return dict(setup=read(JDIR/"setup/REPORT.json"),anchor=q,compensation=read(JDIR/"COMPENSATION.json"),cache_batches=len(list((O/"cache").glob("joint-*/*/batch_*.json"))),candidates=rows,selected=max(eligible,key=semkey) if eligible else None,paused=read(JDIR/"PAUSED.json"),research_only=True)
def joint_next(head,selected):
 if not selected or (JDIR/"PAUSED.json").exists():return False
 # First finish CFL-10, even if it is not chosen by the stronger word-based gate.
 pending=C/"candidates"/SOURCE3["pending"];a,b=[guard_summary(pending/"native_guard",k) for k in (0,1)]
 if not (pending/"QUARANTINED.json").exists() and not (a["full"] and b["full"] and gen_summary(pending/"generation")["full"]) and not any(x["lost"] or x["reserve_fail"] or (x["full"] and x["ce"]>x["parent_ce"]) for x in (a,b)):return False
 if not (JDIR/"ANCHOR.json").exists():
  if left()<2700:return False
  save(JDIR/"START.json",dict(start=time.time(),parent_head=digest(head)))
  try:
   joint_setup(head,selected)
   opts=[read(f) for f in JDIR.glob("*/PROPOSAL.json")];assert opts
   q=min(opts,key=lambda x:(abs(x["budget"]-128),x["estimated_objective_delta"]))
   bank=JDIR/q["bank_sha"]/"BANK.c3pk";assert digest(bank)==q["bank_sha"]
   save(JDIR/"ANCHOR.json",dict(bank=q["bank_sha"],head=digest(head),start=time.time(),budget=q["budget"]))
  except (AssertionError,subprocess.TimeoutExpired) as e:
   save(JDIR/"PAUSED.json",dict(reason="joint setup rejected",detail=str(e)));return False
  return True
 q,p=joint_anchor()
 if time.time()-read(JDIR/"START.json")["start"]>65*60 or left()<900:
  save(JDIR/"PAUSED.json",dict(reason="bounded joint allocation exhausted; preserve partial evidence"));return False
 bank=JDIR/q["bank"]/"BANK.c3pk";assert digest(bank)==q["bank"];tag="joint-"+q["bank"][:12]
 try:
  for k in (0,1):
   ps,ts,by,order=groups(k);d=O/"cache"/tag/("legacy","school")[k]
   for b in range((len(ps)+31)//32):
    if not (d/f"batch_{b:03d}.json").exists():h.cache_one(bank,tag,k,b);return True
  if not (JDIR/"COMPENSATION.json").exists():joint_compensate();return True
  for v in sorted(joint_report()["candidates"],key=lambda x:x["proposal"]["screen"]["loss"]):
   d=JDIR/"compensated"/v["proposal"]["head_sha"];a,b=v["native_legacy"],v["native_school"]
   if any(x["lost"] or x["reserve_fail"] or (x["full"] and x["ce"]>x["parent_ce"]) for x in (a,b)):continue
   for k,n in ((0,18),(1,54)):
    if (a,b)[k]["full"]:continue
    name=("legacy","school")[k]
    j=next(j for j in range(n) if not (d/"native_guard"/name/f"batch_{j:03d}.json").exists())
    fast_guard(bank,d/"HEAD",d/"native_guard",k,j);return True
   if v["native_guard_pass"]:
    for j in range(71):
     if not (d/"generation"/f"batch_{j:03d}.json").exists():generation(bank,d/"HEAD",d/"generation",j);return True
   if v["native_guard_pass"] and v["generation"]["full"]:break
  save(JDIR/"PAUSED.json",dict(reason="joint branch evaluated"));return False
 except (AssertionError,subprocess.TimeoutExpired) as e:
  save(JDIR/"PAUSED.json",dict(reason="joint branch stopped; strict check or timeout",detail=str(e)));return False

def safe_unit(task,fn):
 # Preserve successful work; a repeated timeout cannot make a partial candidate eligible.
 p=C/"candidates"/task[1];r=p/"RETRIES.json";v=read(r,{})
 key=":".join(map(str,task))
 try:fn();return True
 except subprocess.TimeoutExpired as e:
  v[key]=v.get(key,0)+1;save(r,v)
  if v[key]>=2:save(p/"QUARANTINED.json",dict(task=task,reason="two native timeouts",seconds=e.timeout))
  print("CFL03_TIMEOUT",task,v[key],flush=True);return False
def run_slice(seconds):
 limit=min(DEADLINE,time.time()+seconds)
 if not (C/"PREPARED.json").exists():prepare()
 roles,ends=role_rows()
 if not (C/"SEMANTIC_PROTOCOL.json").exists():
  save(C/"SEMANTIC_PROTOCOL.json",dict(train_only=True,role_targets={str(k):int((roles==k).sum()) for k in range(5)},word_end_targets=int(ends.sum()),roles=["subject","action","object","classification","punctuation_EOS"],strict_sentence="canonical three complete words and period, valid UTF8, native EOS; no decoder rules",baseline=semantic(C/"candidates"/SOURCE3["selected"]/"generation"),limitations="Partial role matches and canonical completion are structured TRAIN proxies, not independent linguistic evaluation."))
 while min(left(),limit-time.time())>150:
  work=False
  pp,selected=parent();parent_sha=digest(pp)
  # Resume exact unfinished CFL-3 first; joint probe gets a bounded turn after its disposition.
  if joint_next(pp,selected):continue
  for q in sorted(candidate_report(),key=lambda x:(x["proposal"]["sha"]==SOURCE3["pending"],x["proposal"]["rank"]),reverse=True):
   if q["proposal"]["parent_head"]!=parent_sha:continue
   p=q["proposal"];d=C/"candidates"/p["sha"];a,b=q["native_legacy"],q["native_school"]
   if (d/"QUARANTINED.json").exists():continue
   rejected=any(v["lost"] or v["reserve_fail"] or (v["full"] and v["ce"]>v["parent_ce"]) for v in (a,b))
   if rejected:continue
   # Guard before language claim. Complete one leading candidate rather than screen all.
   for k,n in ((0,18),(1,54)):
    if (a,b)[k]["full"]:continue
    dest=d/"native_guard"/("legacy","school")[k]
    i=next(i for i in range(n) if not (dest/f"batch_{i:03d}.json").exists())
    # Retry a transient native timeout once per unit; isolate a repeated failure.
    if not safe_unit(("guard",p["sha"],k,i),lambda:fast_guard(A4,d/"HEAD",d/"native_guard",k,i)):work=True;break
    work=True;break
   if work:break
   if q["native_guard_pass"]:
    if selected and (a["ce"]>selected["native_legacy"]["ce"] or b["ce"]>selected["native_school"]["ce"] or not preserve_native(d,C/"candidates"/selected["proposal"]["sha"])):
     save(d/"QUARANTINED.json",dict(reason="immediate parent native gate not passed"));continue
    g=d/"generation";missing=[i for i in range(71) if not (g/f"batch_{i:03d}.json").exists()]
    if missing:
     safe_unit(("generate",p["sha"],missing[0]),lambda:generation(A4,d/"HEAD",g,missing[0]));work=True;break
  if work:continue
  rnd=len(list(C.glob("round_*/REPORT.json")))
  propose(rnd)
 report();assert_inputs()
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--slice",type=int,default=380);p.add_argument("--final",action="store_true");a=p.parse_args()
 if a.final:report(True)
 else:run_slice(a.slice)
