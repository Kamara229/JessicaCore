"""Direct trainable native HEAD, exact compact full-vocabulary objective.
No external model, no inference rules or forced decoding in quality evaluation.
Existing C3L2 format supports <=4096 rows. Add only missing TRAIN target IDs.
"""
from gqm_native import *
import gqm_native as gn
import math
ROOT=Path(os.environ["GITHUB_WORKSPACE"]);O=ROOT/"direct-state";I=json.loads((O/"IDENTITY.json").read_text())
DEADLINE=min(int(I["deadline"]),int(os.environ["DIRECT_DEADLINE"]))
A4,S4=candidate(O/"AD4");A5,S5=candidate(O/"AD5");assert S4==I["ad4"] and S5==I["ad5"]
DEC=decoder();PLAN=plan_all(DEC);assert len(PLAN)==284
RAW=(R/"HEAD").read_bytes();assert RAW[:12]==struct.pack("<4sII",b"C3L2",53248,162)
def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default
def left():return DEADLINE-time.time()
def atomic(p,b):
 tmp=p.with_suffix(".tmp");tmp.write_bytes(b);os.replace(tmp,p)
def parse_head(raw):
 magic,v,n=struct.unpack_from("<4sII",raw);assert magic==b"C3L2" and v==53248 and 1<=n<=4096
 p=12;out=[]
 for k in range(2):
  d=np.frombuffer(raw[p:p+40960],"<f2").astype("f4").reshape(64,320);p+=40960
  ids=[];z=[]
  for j in range(n):
   ids.append(struct.unpack_from("<H",raw,p)[0]);z.append(np.frombuffer(raw[p+2:p+132],"<f2").astype("f4"));p+=132
  assert ids==sorted(set(ids));out.append((ids,d,np.array(z)))
 assert p==len(raw);return out
OLD=parse_head(RAW)
IDS=sorted({y for x in OLD for y in x[0]}|{y for k in ("legacy","school") for _,s,y,w in F0[k]["targets"]})
assert len(IDS)==189
CP=(R/"CONTEXT").read_bytes();assert CP[:8]==struct.pack("<4sI",b"C3P4",53248)
pos=8
def take(shape):
 global pos
 n=math.prod(shape);a=f16(CP[pos:pos+n*2]).reshape(shape);pos+=n*2;return a
PTR=[tuple(take(s) for s in ((32,320),(32,320),(1,320),(1,))) for _ in range(2)]
nr=struct.unpack_from("<I",CP,pos)[0];pos+=4
RQ,RK,RV=[take((32,320)) for _ in range(3)];RIDS=[];rr=[]
for j in range(nr):
 RIDS.append(struct.unpack_from("<H",CP,pos)[0]);pos+=2;rr.append(take((33,)))
RR=T.stack(rr);assert pos==len(CP)
U=sorted(set(IDS)|set(RIDS)|{i for g in F0.values() for p in g["prefixes"] for i in p});UM={y:i for i,y in enumerate(U)};UI=np.array(U);HI=T.tensor([UM[y] for y in IDS]);RI=T.tensor([UM[y] for y in RIDS]);OUT=np.ones(53248,bool);OUT[UI]=False
# Build exactly equivalent expanded HEAD, old rows bit-identical, new rows zero.
D0=T.tensor(np.stack([x[1] for x in OLD]));Z0=T.zeros(2,len(IDS),65)
for k,(ids,d,z) in enumerate(OLD):
 for j,y in enumerate(ids):Z0[k,IDS.index(y)]=T.tensor(z[j])
def head_bytes(d,z):
 dd=d.detach().cpu().numpy().astype("<f2");zz=z.detach().cpu().numpy().astype("<f2")
 assert np.isfinite(dd).all() and np.isfinite(zz).all()
 raw=struct.pack("<4sII",b"C3L2",53248,len(IDS))
 for k in range(2):
  raw+=dd[k].tobytes()+b"".join(struct.pack("<H",y)+zz[k,j].tobytes() for j,y in enumerate(IDS))
 assert len(raw)==len(RAW)+7128;return raw
EXPANDED=head_bytes(D0,Z0)
def native_read(bank,ps,head=None):
 # Without HEAD/COPY, context mode emits base vocabulary scores and actual slot vectors.
 mode="context" if head is None else "context_scores";env={**os.environ,"OMP_NUM_THREADS":"2","OMP_DYNAMIC":"FALSE","C3_A910_ROLE_PLAN":str(R/"ROLE")}
 with tempfile.TemporaryDirectory(dir=W) as td:
  req=Path(td)/"in";res=Path(td)/"out";req.write_bytes(struct.pack("<I",len(ps))+b"".join(struct.pack("<"+"I"*(len(p)+1),len(p),*p) for p in ps))
  cmd=[str(W/"native"),str(bank),*[str(R/n) for n in M["plan_names"][1:]],str(R/"TOKENIZER"),str(R/"RECIPE"),str(head) if head is not None else "-",mode,str(req),str(res),str(R/"CONTEXT") if head is not None else "-"]
  subprocess.run(cmd,check=True,capture_output=True,timeout=140,env=env);raw=res.read_bytes()
 assert struct.unpack_from("<I",raw)[0]==len(ps);off=4;rows=[]
 for p in ps:
  n=640+2*53248+320*len(p);a=np.frombuffer(raw[off:off+4*n],"<f4").copy();assert np.isfinite(a).all();off+=4*n
  rows.append((a[:640].reshape(2,320),a[640:640+2*53248].reshape(2,53248),a[640+2*53248:].reshape(len(p),320)))
 assert off==len(raw);return rows
def pointer(p,q,ctx,k):
 x=F.layer_norm(T.tensor(q[k]),(320,));c=F.layer_norm(T.tensor(ctx),(320,));pq,pk,g,b=PTR[k]
 att=((F.linear(c,pk)*F.linear(x,pq)).sum(-1)/math.sqrt(32)).softmax(0)
 gate=F.linear(x,g,b).clamp(-20,20)[0]
 mass=T.zeros(len(U)).scatter_add(0,T.tensor([UM[i] for i in p]),att)
 lp=T.where(mass>0,gate+mass.clamp_min(T.finfo(T.float32).tiny).log(),T.full_like(mass,-1e9))
 residual=T.zeros(len(U))
 if k==1:
  mean=c.mean(0);rq=F.linear(c[-1]-mean,RQ);a=((F.linear(c,RK)*rq).sum(-1)/math.sqrt(32)).softmax(0);pool=(a[:,None]*c).sum(0)-mean
  residual[RI]=F.linear(T.tanh(F.linear(pool,RV)+rq),RR[:,:32],RR[:,32])
 return x.numpy(),lp.numpy(),residual.numpy()
def logits(data,d,z):
 x,base,ol,om,lp,rr,slot,*_=data
 # Each row has its actual slot; projection remains fully differentiable, with physical FP16 STE.
 d=ste(d);z=ste(z)
 a=T.bmm(d[slot],x[:,:,None]).squeeze(-1);h=F.gelu(a)
 delta=T.bmm(z[slot,:,:64],h[:,:,None]).squeeze(-1)+z[slot,:,64]
 v=base.index_add(1,HI,delta)
 logz=T.logaddexp(v.logsumexp(1),ol)
 v=T.logaddexp(v,logz[:,None]+lp)+rr
 return v,T.logaddexp(v.logsumexp(1),ol),om
def ce_margin(data,d,z):
 v,lse,om=logits(data,d,z);y=data[7];gy=v.gather(1,y[:,None])[:,0];mask=F.one_hot(y,len(U)).bool();rival=T.maximum(v.masked_fill(mask,-1e9).max(1).values,om)
 return lse-gy,gy-rival
def load_np(p):
 with np.load(p,allow_pickle=False) as a:return tuple(T.from_numpy(a[k].copy()) for k in ("x","base","ol","om","lp","rr","slot","y","weight","prot","reserve","first","parent_margin","parent_ce"))
def cache_keys(k,b):
 ps,ts,by,order=groups(k);keys=order[b*32:(b+1)*32];return ps,ts,by,keys
def cache_one(bank,tag,k,b):
 d=O/"cache"/tag/("legacy","school")[k];d.mkdir(parents=True,exist_ok=True);p=d/f"batch_{b:03d}.npz";j=p.with_suffix(".json")
 ps,ts,by,keys=cache_keys(k,b);ix=[i for a in keys for i in by[a]]
 if j.exists():
  q=read(j);assert q["sha"]==digest(p) and q["bank"]==digest(bank) and q["targets"]==ix;return
 _,_,prot,res=L[k];rows=[];before=native_read(bank,[ps[i] for i in keys],R/"HEAD");base=native_read(bank,[ps[i] for i in keys])
 first_prefix={tuple(x[1]) for x in PLAN}
 for i,(q,basez,ctx),(nq,nz,nctx) in zip(keys,base,before):
  assert np.max(abs(q-nq))<.002 and np.max(abs(ctx-nctx))<.002
  for j0 in by[i]:
   _,s,y,w=ts[j0];v=basez[s];x,lp,rr=pointer(ps[i],q,ctx,s);ce,ma=score(nz[s],y)
   rows.append((x,v[UI],np.float32(np.logaddexp.reduce(v[OUT].astype("f8"))),np.float32(v[OUT].max()),lp,rr,s,UM[y],np.float32(w),bool(prot[j0] or ma>0),np.float32(max(res[j0],min(ma*.5,.02) if ma>0 else 0.)),bool(tuple(ps[i]) in first_prefix and k==1 and s==0),np.float32(ma),np.float32(ce)))
 cols=list(zip(*rows));names=("x","base","ol","om","lp","rr","slot","y","weight","prot","reserve","first","parent_margin","parent_ce")
 arr={n:np.array(v) for n,v in zip(names,cols)}
 data=tuple(T.from_numpy(arr[n]) for n in names)
 with T.no_grad():
  c,m=ce_margin(data,D0,Z0);err=max(float((c-data[13]).abs().max()),float((m-data[12]).abs().max()))
  assert err<.003 and T.equal(m>0,data[12]>0),("compact parity",err)
 np_save(p,**arr);save(j,dict(sha=digest(p),bank=digest(bank),targets=ix,parity_error=err,rows=len(rows)))
 print("DIRECT_CACHE",tag,k,b,len(rows),err,flush=True)
def all_data(tag,k):
 d=O/"cache"/tag/("legacy","school")[k];ps,ts,by,order=groups(k);a=[]
 for b in range((len(ps)+31)//32):
  p=d/f"batch_{b:03d}.npz";q=read(p.with_suffix(".json"));assert q["sha"]==digest(p)
  a.append(load_np(p))
 return tuple(T.cat([x[k] for x in a]) for k in range(len(a[0])))
def inspect(data,d,z):
 ce,ma=ce_margin(data,d,z);w=data[8];pr=data[9];res=data[10]
 return dict(ce=float((ce*w).sum()/w.sum()),correct=int((ma>0).sum()),first_correct=int(((ma>0)&data[11]).sum()),protected=int(pr.sum()),lost=int((pr&(ma<=0)).sum()),reserve_fail=int((pr&(ma<res)).sum()),min_reserve=float((ma[pr]-res[pr]).min()))
def training(tag,bank,cycle,epochs):
 out=O/"training"/tag;out.mkdir(parents=True,exist_ok=True)
 legacy=all_data(tag,0);school=all_data(tag,1)
 # Adam on all existing output parameters + zero initialized uncovered target rows.
 # Never decode using a rule or per-prompt selector; frozen input states, native HEAD only.
 state=out/"state.npz";j=out/"STATE.json"
 if state.exists() and j.exists():
  rec=read(j);assert rec["sha"]==digest(state) and rec["bank"]==digest(bank)
  with np.load(state,allow_pickle=False) as a:d=T.tensor(a["d"],requires_grad=True);z=T.tensor(a["z"],requires_grad=True)
  start=rec["epochs"]
 else:d=D0.clone().requires_grad_();z=Z0.clone().requires_grad_();start=0
 if start>=epochs:return
 opt=T.optim.Adam([{"params":[d],"lr":.0005},{"params":[z],"lr":.015}])
 # Constraint repair: optimize school+first token, penalize every protected margin and incumbent legacy CE.
 parent_ce=I["ad4_ce"] if tag=="AD4" else I["ad5_ce"]
 rng=T.Generator();history=read(out/"HISTORY.json",[])
 for ep in range(start,min(epochs,start+cycle)):
  # Adapt constraint pressure to actual measured full-set violations, not fixed loss alone.
  last=history[-1] if history else {}
  violations=sum(last.get(k,{}).get("reserve_fail",0) for k in ("legacy","school"))
  pressure=30.+min(300.,5.*violations)
  old_mask=T.tensor([[v in set(old[0]) for v in IDS] for old in OLD],dtype=T.bool)
  if left()<180:break
  rng.manual_seed(20261210+ep);perm=T.randperm(len(school[0]),generator=rng)
  for offset in range(0,len(perm),96):
   if left()<150:return
   ix=perm[offset:offset+96];iy=T.randint(len(legacy[0]),(96,),generator=rng)
   a=tuple(v[ix] for v in school);b=tuple(v[iy] for v in legacy)
   cs,ms=ce_margin(a,d,z);cl,ml=ce_margin(b,d,z)
   # First-token CE and smooth margin prioritized; gold-prefix full sequence and slot 1 remain trained.
   ws=a[8]*(1.+3.*a[11].float());ls=(cs*ws).sum()/ws.sum()+.35*(F.softplus(1-ms)*ws).sum()/ws.sum()
   def violation(m,x):
    v=F.relu(x[10]+.005-m)*x[9].float();return v.mean()+v.square().mean()+v.max()
   loss=ls+2.*(cl*b[8]).sum()/b[8].sum()+pressure*(violation(ms,a)+violation(ml,b))+20.*F.relu((cl*b[8]).sum()/b[8].sum()-(b[13]*b[8]).sum()/b[8].sum())
   loss+=.001*((d-D0).square().mean()+(z-Z0).square().mean())
   opt.zero_grad();loss.backward()
   # Two-epoch coverage warmup: only genuinely new output rows. No change to original head.
   if ep<2:
    d.grad.zero_();z.grad[old_mask]=0
   T.nn.utils.clip_grad_norm_([d,z],5.);opt.step()
  # Full constraint repair of the current physical candidate. Concentrate gradients
  # on actually endangered protected rows, plus full weighted CE, without changing architecture.
  if ep>=2:
   for repair in range(3):
    with T.no_grad():
     lc,lm=ce_margin(legacy,d,z);sc,sm=ce_margin(school,d,z)
     bad0=T.where(legacy[9] & (lm<legacy[10]+.005))[0]
     bad1=T.where(school[9] & (sm<school[10]+.005))[0]
    if not len(bad0) and not len(bad1):break
    for ds,ix in ((legacy,bad0),(school,bad1)):
     for off in range(0,len(ix),96):
      a=tuple(v[ix[off:off+96]] for v in ds);cc,mm=ce_margin(a,d,z)
      repair_loss=F.relu(a[10]+.015-mm).square().mean()+.1*(cc*a[8]).sum()/a[8].sum()
      opt.zero_grad();repair_loss.backward();T.nn.utils.clip_grad_norm_([d,z],2.);opt.step()
  # Full exact compact objective, all 5016 target rows. Native independent guard follows.
  with T.no_grad():
   l=inspect(legacy,d,z);s=inspect(school,d,z)
   # Export measured interpolation candidates on actual FP16 bytes, not just float master.
   for alpha in (1.,.5,.25,.125,.0625,.03125):
    dd=D0+(d-D0)*alpha;zz=Z0+(z-Z0)*alpha;aa=inspect(legacy,dd,zz);bb=inspect(school,dd,zz)
    feasible=aa["lost"]==aa["reserve_fail"]==bb["lost"]==bb["reserve_fail"]==0 and aa["ce"]<=parent_ce[0] and bb["ce"]<=parent_ce[1]
    raw=head_bytes(dd,zz);t=sha(raw);dest=O/"candidates"/t
    rank=(bb["first_correct"],bb["correct"],-bb["ce"],-aa["ce"])
    previous=read(out/"BEST.json",{})
    # Keep best feasible and best language challenger separately; no automatic acceptance.
    bucket="feasible" if feasible else "challenger"
    old=previous.get(bucket)
    if old is None or list(rank)>old["rank"]:
     dest.mkdir(parents=True,exist_ok=True);atomic(dest/"HEAD",raw)
     rec=dict(sha=t,bank=tag,bank_sha=digest(bank),epoch=ep+1,alpha=alpha,legacy=aa,school=bb,shadow_feasible=feasible,rank=list(rank),head_bytes=len(raw),added_bytes=len(raw)-len(RAW),candidate_accepted=False)
     save(dest/"PROPOSAL.json",rec);previous[bucket]=rec;save(out/"BEST.json",previous)
   history.append(dict(epoch=ep+1,legacy=l,school=s,guard_penalty=pressure));save(out/"HISTORY.json",history)
   np_save(state,d=d.detach().numpy(),z=z.detach().numpy());save(j,dict(sha=digest(state),epochs=ep+1,bank=digest(bank)))
  print("DIRECT_TRAIN_EPOCH",tag,ep+1,l,s,flush=True)
def generation(bank,head,out,b):
 out.mkdir(parents=True,exist_ok=True);p=out/f"batch_{b:03d}.json";rows=PLAN[b*4:(b+1)*4];hs=digest(head);bs=digest(bank)
 if p.exists():
  a=read(p);assert a["head_sha"]==hs and a["bank_sha"]==bs;return
 # Keep portable F55 immutable. Overlay changes only HEAD path; the C executable is unchanged.
 overlay=W/"direct-overlay";overlay.mkdir(exist_ok=True)
 for q in R.iterdir():
  dest=overlay/q.name
  if dest.is_symlink():dest.unlink()
  assert not dest.exists()
  dest.symlink_to(head.resolve() if q.name=="HEAD" else q.resolve())
 oldr,oldn=gn.R,gn.native
 try:
  gn.R=overlay
  gn.native=lambda m,bank,ps,mode: ([(z,c.reshape(-1)) for q,z,c in native_read(bank,ps,head)],0.)
  v=gn.generate_batch(bank,rows,DEC)
 finally:gn.R=oldr;gn.native=oldn
 save(p,dict(head_sha=hs,bank_sha=bs,rows=v))
def gen_summary(out):
 rows=[r for p in sorted(out.glob("batch_*.json")) for r in read(p)["rows"]]
 assert len({(r["index"],r["mode"]) for r in rows})==len(rows)
 return dict(rows=len(rows),full=len(rows)==568,first=sum(r["first_correct"] for r in rows),exact=sum(r["exact_tokens"] for r in rows),utf8=sum(r["utf8_strict"] for r in rows),repeat=sum(r["repeat_bigram_excess"]>0 for r in rows),mean_lcp=float(np.mean([r["lcp_fraction"] for r in rows])) if rows else None)
def guard_one(bank,head,out,k,b):
 ps,ts,by,order=groups(k);keys=order[b*48:(b+1)*48];ix=[i for a in keys for i in by[a]];name=("legacy","school")[k];dest=out/name;dest.mkdir(parents=True,exist_ok=True);p=dest/f"batch_{b:03d}.json"
 if p.exists():
  a=read(p);assert a["head_sha"]==digest(head) and a["bank_sha"]==digest(bank) and [r[0] for r in a["rows"]]==ix;return
 _,_,prot,res=L[k];v=native_read(bank,[ps[i] for i in keys],head);parent=native_read(bank,[ps[i] for i in keys],R/"HEAD");rr=[]
 for i,(_,z,_),(_,pz,_) in zip(keys,v,parent):
  for j in by[i]:
   _,s,y,w=ts[j];ce,ma=score(z[s],y);pc,pm=score(pz[s],y);pr=bool(prot[j] or pm>0);reserve=max(float(res[j]),min(pm*.5,.02) if pm>0 else 0.)
   rr.append([j,w,ce,ma,pr,reserve,pc,pm])
 save(p,dict(head_sha=digest(head),bank_sha=digest(bank),rows=rr))
def guard_summary(out,k):
 dest=out/("legacy","school")[k];rows=[r for p in sorted(dest.glob("batch_*.json")) for r in read(p)["rows"]]
 if not rows:return dict(full=False,rows=0,lost=0,reserve_fail=0)
 a=np.array(rows);assert len(set(a[:,0]))==len(a);pr=a[:,4]>0
 return dict(full=len(a)==(1232,3784)[k],rows=len(a),ce=float(np.average(a[:,2],weights=a[:,1])),parent_ce=float(np.average(a[:,6],weights=a[:,1])),protected=int(pr.sum()),lost=int(np.sum(pr&(a[:,3]<=0))),reserve_fail=int(np.sum(pr&(a[:,3]<a[:,5]))))
def prepare():
 assert_inputs();assert digest(A4)==I["ad4"] and digest(A5)==I["ad5"]
 p=O/"EXPANDED_HEAD";atomic(p,EXPANDED)
 ps=[x[1] for x in PLAN[:12]];a=native_read(A4,ps,R/"HEAD");b=native_read(A4,ps,p)
 err=max(float(np.max(abs(x[1]-y[1]))) for x,y in zip(a,b));assert err<.00001
 assert all(np.array_equal(x[1].argmax(1),y[1].argmax(1)) for x,y in zip(a,b))
 # Conservative same bank denominator accounting, plus independently reported complete weight bytes.
 historical_bpp=.6560232709535514;delta=(len(EXPANDED)-len(RAW))*historical_bpp/7232156
 weight_names=("ADAPTER.bin","BANK.c3pk","CONTEXT","CORE.bin","GT.bin","HEAD","LEGACY.bin","NRA_BALANCE.bin","NRA_GRAPH.bin","NRA_JOINT.bin","RECIPE","ROLE")
 total=sum((R/n).stat().st_size for n in weight_names)+len(EXPANDED)-len(RAW)
 assert historical_bpp+delta<=.7 and 8*total/133693440<=.7
 save(O/"PREPARED.json",dict(ad4=S4,ad5=S5,old_rows=162,new_rows=len(IDS),added_bytes=7128,head_sha=digest(p),native_zero_expansion_parity=err,bank_denominator_accounting=historical_bpp+delta,serialized_weight_bytes=total,all_weight_bpp_per_133693440_core_parameters=8*total/133693440,train_only=True))
def choose_bank():
 g=gen_summary(O/"AD5_generation");base=gen_summary(O/"AD4_generation")
 # AD5 already passed guards. Use it only with complete matched generation and no language regression,
 # no noncanonical changes. Otherwise exact AD4 remains provisional parent.
 if g["full"]:
  a={(r["index"],r["mode"]):r for p in (O/"AD4_generation").glob("batch_*.json") for r in read(p)["rows"]}
  b={(r["index"],r["mode"]):r for p in (O/"AD5_generation").glob("batch_*.json") for r in read(p)["rows"]}
  assert set(a)==set(b)
  ok=all((x["tokens"]==b[k]["tokens"] or b[k]["exact_tokens"]) and not(x["first_correct"] and not b[k]["first_correct"]) and not(x["exact_tokens"] and not b[k]["exact_tokens"]) and not(x["utf8_strict"] and not b[k]["utf8_strict"]) for k,x in a.items())
  if ok:return "AD5",A5
 return "AD4",A4
def report(terminal=False):
 tag,bank=choose_bank();cands=[]
 for p in sorted((O/"candidates").glob("*/PROPOSAL.json")):
  q=read(p);d=p.parent;assert q["sha"]==digest(d/"HEAD")
  a,b=[guard_summary(d/"native_guard",k) for k in (0,1)];g=gen_summary(d/"generation")
  pass0=a["full"] and b["full"] and a["lost"]==a["reserve_fail"]==b["lost"]==b["reserve_fail"]==0 and a["ce"]<=min(a["parent_ce"],I["ad4_ce"][0] if q["bank"]=="AD4" else I["ad5_ce"][0]) and b["ce"]<=min(b["parent_ce"],I["ad4_ce"][1] if q["bank"]=="AD4" else I["ad5_ce"][1])
  cands.append(dict(proposal=q,native_legacy=a,native_school=b,native_guard_pass=bool(pass0),generation=g))
 eligible=[v for v in cands if v["native_guard_pass"] and v["generation"]["full"]]
 selected=max(eligible,key=lambda v:(v["generation"]["exact"],v["generation"]["first"],v["generation"]["mean_lcp"],-v["native_school"]["ce"])) if eligible else None
 # Human review of changed noncanonical output and all independent evaluation remain mandatory.
 save(O/"FINAL_REPORT.json",dict(status="terminal" if terminal else "running",parent=tag,baseline_ad4=gen_summary(O/"AD4_generation"),ad5=gen_summary(O/"AD5_generation"),prepared=read(O/"PREPARED.json"),candidates=cands,selected=selected,accepted_research=False,production_promotion=False,train_only=True,remaining_seconds=max(0,int(left())),cache_batches=len(list((O/"cache").rglob("batch_*.json"))),epochs=read(O/"training"/tag/"STATE.json",{}).get("epochs",0),limitations="TRAIN only. Native HEAD grows 27 rows/slot within existing C3L2 format. No CORE change, no proof of generalization or semantic correctness. Best rejected candidate is diagnostic only."))
def run_slice(seconds):
 limit=min(DEADLINE,time.time()+seconds)
 if not (O/"PREPARED.json").exists():prepare()
 while min(left(),limit-time.time())>160:
  # Resume incomplete AD5 qualification, then select exact AD4 or AD5 based on matched text evidence.
  g=O/"AD5_generation";missing=[b for b in range(71) if not (g/f"batch_{b:03d}.json").exists()]
  if missing:
   generation(A5,R/"HEAD",g,missing[0]);continue
  tag,bank=choose_bank()
  pending=[]
  for k in (0,1):
   ps,ts,by,order=groups(k);d=O/"cache"/tag/("legacy","school")[k]
   pending.extend((k,b) for b in range((len(ps)+31)//32) if not (d/f"batch_{b:03d}.json").exists())
  if pending:
   cache_one(bank,tag,*pending[0]);continue
  state=read(O/"training"/tag/"STATE.json",{});ep=state.get("epochs",0)
  best=read(O/"training"/tag/"BEST.json",{})
  # Qualify the current best candidate before spending further budget on training.
  # At least 4 epochs first, then alternate bounded optimization and native attestation.
  if ep<4:
   training(tag,bank,1,4);continue
  work=False
  for bucket in ("feasible","challenger"):
   if bucket not in best:continue
   q=best[bucket];d=O/"candidates"/q["sha"];h=d/"HEAD";assert digest(h)==q["sha"] and digest(bank)==q["bank_sha"]
   a,b=[guard_summary(d/"native_guard",k) for k in (0,1)]
   rejected=any(v["lost"] or v["reserve_fail"] or (v["full"] and v["ce"]>v["parent_ce"]) for v in (a,b))
   if not rejected:
    for k,n in ((0,18),(1,54)):
     v=guard_summary(d/"native_guard",k)
     if v["full"]:continue
     first=next(j for j in range(n) if not (d/"native_guard"/("legacy","school")[k]/f"batch_{j:03d}.json").exists())
     guard_one(bank,h,d/"native_guard",k,first);work=True;break
    if work:break
   # A failed guard can still inform diagnosis; screen 24 actual native prompts only, never promote.
   n=6 if rejected else 71
   if rejected:
    summary=gen_summary(d/"generation")
    # Full free-generation diagnosis only when the rejected candidate has a material
    # actual gain on the original 24 prompts. Never allow this to bypass native guards.
    if summary["rows"]>=48 and (summary["exact"]>0 or summary["first"]>=12):n=71
   missing=[j for j in range(n) if not (d/"generation"/f"batch_{j:03d}.json").exists()]
   if missing:generation(bank,h,d/"generation",missing[0]);work=True;break
  if work:continue
  if ep>=40:
   save(O/"STOP.json",dict(reason="registered_training_and_attestation_complete"));break
  training(tag,bank,1,ep+1)
 report();assert_inputs();assert digest(A4)==S4 and digest(A5)==S5
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--slice",type=int,default=540);p.add_argument("--final",action="store_true");a=p.parse_args()
 if a.final:report(True)
 else:run_slice(a.slice)
