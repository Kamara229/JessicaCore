"""AD1 continuation, exact physical parent, native TRAIN only."""
from gqm_native import *
import sfl_train as sfl
import fco_worker as fco
from sfl_milp import solve
ROOT=Path(os.environ["GITHUB_WORKSPACE"]);O=ROOT/"ad1-state";SRC=ROOT/"ad1-source";FCO=ROOT/"ad1-fco-source"
ID=json.loads((O/"IDENTITY.json").read_text());A1=ID["ad1"];DEADLINE=min(ID["deadline"],int(os.environ["AD1_DEADLINE"]))
D=SRC/"trials/trial_books_s8_b384";PROPOSAL=D/"proposals/trial_books_s8_b384"
AD1,tsha=candidate(PROPOSAL);assert tsha==A1 and digest(AD1)==A1 and digest(B)==E
DEC=decoder();PLAN=plan_all(DEC);assert len(PLAN)==284
E3CE=[.5833563130091504,8.018125792148721];ADCE=[.5834203862649496,8.01403655799931]
def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default
def left():return DEADLINE-time.time()
def prepare():
 assert_inputs()
 for k,name in enumerate(("legacy","school")):
  dest=D/"guards/trial_books_s8_b384"/name;g=read(dest/"PROGRESS.json")
  assert g["full"] and g["status"]=="pass" and g["trial_sha"]==A1 and g["parent_sha"]==P and g["lost"]==g["reserve_fail"]==0 and g["trial_ce"]==ADCE[k]
  ps,ts,by,order=groups(k);ce,ma,pr,res=L[k];rows={}
  for b in range((len(ps)+47)//48):
   q=read(dest/f"batch_{b:03d}.json");keys=order[b*48:(b+1)*48];ix=[j for a in keys for j in by[a]]
   assert q["trial_sha"]==A1 and q["parent_sha"]==P and q["keys"]==keys and [r[0] for r in q["rows"]]==ix
   for r in q["rows"]:
    i,w,pc,pm,tc,tm,prot,rr=r;assert i not in rows and w==ts[i][3] and prot==bool(pr[i]) and rr==res[i] and np.isfinite(r[:6]).all() and (not prot or tm>=rr and tm>0)
    rows[i]=r
  assert len(rows)==len(ts)
  r=np.array([rows[i] for i in range(len(ts))]);assert abs(np.average(r[:,4],weights=r[:,1])-ADCE[k])<1e-12
  np_save(O/(name+"_AD1_LEDGER.npz"),rows=r)
 # Validate old generation coverage and copy exact verified rows, no rerun of 216 existing prompts.
 out=O/"AD1_generation";out.mkdir(exist_ok=True)
 for p in (D/"generation").glob("batch_*.json"):
  b=int(p.stem.split("_")[1]);q=read(p);assert q["sha"]==A1 and [(r["index"],r["mode"]) for r in q["rows"]]==[(r[0],"parallel" if k else "sequential") for k in (0,1) for r in PLAN[b*4:(b+1)*4]]
  dest=out/p.name
  if dest.exists():assert read(dest)==q
  else:save(dest,q)
 save(O/"PREPARED.json",dict(ad1=A1,legacy_ce=ADCE[0],school_ce=ADCE[1],protected=2240,old_generation_batches=len(list((D/"generation").glob("batch_*.json"))),train_only=True,candidate_accepted=False))
def base_rows():
 out={}
 for p in (FCO/"gqm").glob("batch_*_E3.json"):
  q=read(p);assert q["sha"]==E and q["model"]=="E3"
  for r in q["rows"]:
   key=(r["index"],r["mode"]);assert key not in out;out[key]=r
 assert len(out)==568
 return out
def generate(bank,sha0,out,first,last):
 out.mkdir(parents=True,exist_ok=True);base=base_rows()
 for b in range(first,last):
  if left()<150:return
  p=out/f"batch_{b:03d}.json";rows=PLAN[b*4:(b+1)*4];expect=[(r[0],"parallel" if k else "sequential") for k in (0,1) for r in rows]
  if p.exists():
   q=read(p);assert q["sha"]==sha0 and [(r["index"],r["mode"]) for r in q["rows"]]==expect;continue
  v=generate_batch(bank,rows,DEC);paired=[]
  for r in v:
   a=base[r["index"],r["mode"]];paired.append(dict(index=r["index"],mode=r["mode"],changed=r["tokens"]!=a["tokens"],gained_first=r["first_correct"] and not a["first_correct"],lost_first=a["first_correct"] and not r["first_correct"],gained_exact=r["exact_tokens"] and not a["exact_tokens"],lost_exact=a["exact_tokens"] and not r["exact_tokens"],margin_delta=r["first_token_score"]["margin"]-a["first_token_score"]["margin"]))
  save(p,dict(sha=sha0,rows=v,paired=paired));print("AD1_GENERATION",out.name,b,flush=True)
def gen_report(out,sha0):
 base=base_rows();rows={};changes=[]
 for p in sorted(out.glob("batch_*.json")):
  q=read(p);assert q["sha"]==sha0
  b=int(p.stem.split("_")[1]);expected=[(r[0],"parallel" if k else "sequential") for k in (0,1) for r in PLAN[b*4:(b+1)*4]]
  assert [(r["index"],r["mode"]) for r in q["rows"]]==expected
  for r in q["rows"]:
   key=(r["index"],r["mode"]);assert key not in rows;rows[key]=r;a=base[key]
   if r["tokens"]!=a["tokens"]:changes.append(dict(index=key[0],mode=key[1],prompt=r["prompt"],reference=r["reference"],before=a["text"],after=r["text"],before_tokens=a["tokens"],after_tokens=r["tokens"]))
 result={}
 for mode in ("sequential","parallel"):
  v=[(base[key],r) for key,r in rows.items() if key[1]==mode]
  if not v:continue
  result[mode]=dict(n=len(v),changed=sum(a["tokens"]!=r["tokens"] for a,r in v),gained_first=sum(r["first_correct"] and not a["first_correct"] for a,r in v),lost_first=sum(a["first_correct"] and not r["first_correct"] for a,r in v),gained_exact=sum(r["exact_tokens"] and not a["exact_tokens"] for a,r in v),lost_exact=sum(a["exact_tokens"] and not r["exact_tokens"] for a,r in v),median_first_margin_gain=float(np.median([r["first_token_score"]["margin"]-a["first_token_score"]["margin"] for a,r in v])),first_correct=sum(r["first_correct"] for a,r in v),exact=sum(r["exact_tokens"] for a,r in v),utf8=sum(r["utf8_strict"] for a,r in v))
 return dict(sha=sha0,rows=len(rows),full=len(rows)==568,modes=result,changed_outputs=changes,semantic_review="pending_human_review")
def calibrate(k,first,last):
 name=("legacy","school")[k];out=O/"gradient"/name;out.mkdir(parents=True,exist_ok=True)
 net=net_at(AD1);ps,ts,by,order=groups(k)
 with np.load(O/(name+"_AD1_LEDGER.npz"),allow_pickle=False) as a:ledger=a["rows"].copy()
 key=dict(ad1=A1,source=digest(Path(__file__)),tail=digest(W/"tail.py"),manifest=digest(R/"manifest.json"),order_sha=sha(json.dumps(order,separators=(",",":")).encode()),batch_size=24,torch=T.__version__,numpy=np.__version__)
 ip=out/"IDENTITY.json"
 if ip.exists():assert read(ip)==key
 else:save(ip,key)
 for b in range(first,min(last,(len(ps)+23)//24)):
  if left()<180:return
  keys=order[b*24:(b+1)*24];ix=[i for a in keys for i in by[a]];dest=out/f"batch_{b:03d}.npz";j=dest.with_suffix(".json")
  if j.exists():
   q=read(j);assert q["sha"]==digest(dest) and q["identity"]==digest(ip) and q["targets"]==ix and q["prefixes"]==keys;continue
  pp=[ps[i] for i in keys];ta,_=native(M,R/"BANK.c3pk",pp,"tail7");na,_=native(M,AD1,pp,"context_scores")
  grad=np.zeros(N);rows=[];err=0.
  for i,p,(_,v),(nz,_) in zip(keys,pp,ta,na):
   z=forward(net,p,v)[0];zz=z.detach().numpy();err=max(err,float(np.max(abs(zz-nz))));assert err<.002 and np.array_equal(zz.argmax(-1),nz.argmax(-1));loss=0
   for j0 in by[i]:
    _,s,y,w=ts[j0];ce,ma=score(nz[s],y);assert abs(ce-ledger[j0,4])<.002 and abs(ma-ledger[j0,5])<.002
    assert not bool(ledger[j0,6]) or ma>=ledger[j0,7] and ma>0
    loss+=w*(z[s].logsumexp(0)-z[s,y]);rows.append([j0,w,ce,ma])
   grad+=net.vector_grad(loss)
  assert np.isfinite(grad).all()
  np_save(dest,gradient_sum=grad,rows=np.array(rows));save(j,dict(sha=digest(dest),identity=digest(ip),targets=ix,prefixes=keys,max_logit_error=err))
  print("AD1_GRADIENT_COMMITTED",name,b,len(ix),flush=True)
def collect(k):
 name=("legacy","school")[k];out=O/"gradient"/name;ip=out/"IDENTITY.json";ps,ts,by,order=groups(k)
 total=np.zeros(N);rows=[]
 for b in range((len(ps)+23)//24):
  keys=order[b*24:(b+1)*24];ix=[i for a in keys for i in by[a]];p=out/f"batch_{b:03d}.npz";j=p.with_suffix(".json")
  if not j.exists():return None
  q=read(j);assert q["sha"]==digest(p) and q["identity"]==digest(ip) and q["targets"]==ix and q["prefixes"]==keys
  with np.load(p,allow_pickle=False) as a:
   r=a["rows"];assert r[:,0].astype(int).tolist()==ix and np.array_equal(r[:,1],[ts[i][3] for i in ix]) and np.isfinite(a["gradient_sum"]).all()
   total+=a["gradient_sum"];rows.extend(r)
 r=np.array(rows);assert len(r)==len(ts) and len(set(r[:,0]))==len(ts)
 return total/r[:,1].sum(),r,float(np.average(r[:,2],weights=r[:,1]))
def objectives():
 out=O/"objectives";out.mkdir(exist_ok=True);p=out/"OBJECTIVES.npz";j=out/"REPORT.json"
 if j.exists():
  assert read(j)["sha"]==digest(p);return
 data=[collect(k) for k in (0,1)]
 if any(x is None for x in data):return
 net=net_at(AD1);sfl.B=AD1
 # Use exactly recomputed gradients and native E3/AD1 comparison; no reuse of E3 gradients.
 g0,r0,ce0=data[0];g1,r1,ce1=data[1]
 assert abs(ce0-ADCE[0])<.000002 and abs(ce1-ADCE[1])<.000002
 a0,s0,i0=sfl.anchors(net,0,r0);a1,s1,i1=sfl.anchors(net,1,r1)
 sg,sem=sfl.semantic(net)
 assert np.isfinite(sg).all() and np.isfinite(sem)
 np_save(p,G=np.stack([g0,g1,sg]),A=np.concatenate([a0,a1]),slack=np.r_[s0,s1],ce=np.array([ce0,ce1]),semantic=sem)
 save(j,dict(sha=digest(p),ad1=A1,targets=[1232,3784],prefixes=[846,2582],ce=[ce0,ce1],anchor_count=144,semantic=sem,candidate_accepted=False))
 print("AD1_OBJECTIVES_COMPLETE",flush=True)
def propose(steps):
 p=O/"objectives/OBJECTIVES.npz";j=p.with_name("REPORT.json")
 if not j.exists() or left()<200:return
 assert read(j)["sha"]==digest(p)
 with np.load(p,allow_pickle=False) as a:G,A,slack,ce,sem=[a[k].copy() for k in ("G","A","slack","ce","semantic")]
 net=net_at(AD1);fco.B=AD1;d,values,offsets,mask=fco.physical(net,steps)
 n=2*N;Q=(A[:,:,None]*d).reshape(len(A),-1);C=(G[:,:,None]*d).reshape(3,-1);pair=csr_matrix((np.ones(n),(np.repeat(np.arange(N),2),np.arange(n))),shape=(N,n))
 # Recover legacy to incumbent E3, preserve measured AD1 school and semantic surrogate.
 upper=np.r_[slack-.0003,E3CE[0]-ce[0]-.000005,-.00002,0.,np.ones(N),768]
 mat=vstack([csr_matrix(-Q),csr_matrix(C),pair,csr_matrix(np.ones((1,n)))]).tocsr()
 o=O/"proposals"/f"trial_AD2_s{steps}";o.mkdir(parents=True,exist_ok=True)
 if (o/"PROPOSAL.json").exists():return
 x,h=solve(C[1]*1e5/max(float(np.max(abs(C[1]))),1e-12),mat,upper)
 save(o/"SOLVER.json",dict(attempts=h,ad1=A1))
 if x is None or not x.any():
  save(o/"PROPOSAL.json",dict(status="no_candidate",candidate_accepted=False));return
 assert np.all(mat@x<=upper)
 raw=net.raw;buf=bytearray(AD1.read_bytes());sel=np.flatnonzero(x)
 for k in sel:
  off=offsets[k//2];buf[off:off+2]=values[k//2,k%2].tobytes()
 assert len(buf)==len(raw)==7232156 and not np.any((np.frombuffer(raw,"u1")!=np.frombuffer(buf,"u1"))&~mask)
 t=sha(buf);assert t not in (P,E,A1)
 delta=np.bitwise_xor(np.frombuffer(raw,"u1")[mask],np.frombuffer(buf,"u1")[mask])
 # Compatibility envelope is relative to immutable F55; lineage separately binds actual parent AD1.
 patch=dict(schema="F55_L8_FP16_XOR_ZLIB_V1",parent_sha=P,seed_sha=E,trial_sha=t,mids=list(net.mids),bank_bytes=len(buf),xor_zlib_b64=base64.b64encode(zlib.compress(delta.tobytes())).decode())
 save(o/"PATCH.json",patch);b,c=candidate(o);assert c==t and b.read_bytes()==bytes(buf)
 save(o/"PROPOSAL.json",dict(status="candidate_exported",trial_sha=t,actual_optimization_parent=A1,patch_sha=digest(o/"PATCH.json"),moves=len(sel),steps=steps,predicted_deltas=(C@x).tolist(),bpp=.6560232709535514,candidate_accepted=False))
 print("AD2_PROPOSAL",steps,t,flush=True)
def next_guard():
 # Attest the strongest available projected candidate first; no batch is shared across models.
 out=O/"proposals";items=[]
 for p in sorted(out.glob("trial_*")):
  q=read(p/"PROPOSAL.json",{})
  if q.get("status")=="candidate_exported":items.append((q["predicted_deltas"][1],p,q))
 for _,p,q in sorted(items,key=lambda x:x[0]):
  single=O/"single"/p.name;single.mkdir(parents=True,exist_ok=True);dest=single/p.name
  if not dest.exists():dest.mkdir();save(dest/"PATCH.json",read(p/"PATCH.json"));save(dest/"PROPOSAL.json",q)
  o=O/"guards";a=read(o/p.name/"legacy/PROGRESS.json",{});b=read(o/p.name/"school/PROGRESS.json",{})
  if a.get("status","").startswith("rejected") or b.get("status","").startswith("rejected"):continue
  if a.get("status")=="pass" and a["trial_ce"]>E3CE[0]:continue
  if a.get("status")==b.get("status")=="pass":
   if b["trial_ce"]<=ADCE[1]:
    bank,t=candidate(p);generate(bank,t,O/"generation"/p.name,0,71)
   continue
  for k,n in (("legacy",18),("school",54)):
   name=("legacy","school")[k];g=read(o/p.name/name/"PROGRESS.json",{})
   if g.get("status")=="pass":continue
   if k and (a.get("status")!="pass" or a["trial_ce"]>E3CE[0]):break
   first=next((i for i in range(n) if not (o/p.name/name/f"batch_{i:03d}.json").exists()),n-1)
   if left()<180:return
   guard(single,o,k,first,min(first+1,n));return
 return
def final():
 ad=gen_report(O/"AD1_generation",A1);out=[]
 for p in sorted((O/"proposals").glob("trial_*")):
  q=read(p/"PROPOSAL.json",{});a=read(O/"guards"/p.name/"legacy/PROGRESS.json",{});b=read(O/"guards"/p.name/"school/PROGRESS.json",{});g=gen_report(O/"generation"/p.name,q["trial_sha"]) if q.get("trial_sha") else {}
  pass0=a.get("status")==b.get("status")=="pass" and a.get("full") and b.get("full") and a["trial_ce"]<=E3CE[0] and b["trial_ce"]<=ADCE[1] and a["protected"]+b["protected"]==2240
  out.append(dict(name=p.name,proposal=q,legacy=a,school=b,generation=g,incumbent_relative_guard_pass=bool(pass0)))
 ready=[x for x in out if x["incumbent_relative_guard_pass"] and x["generation"].get("full") and all(v["lost_first"]==v["lost_exact"]==0 for v in x["generation"]["modes"].values())]
 chosen=min(ready,key=lambda x:x["school"]["trial_ce"])["name"] if ready else None
 save(O/"FINAL_REPORT.json",dict(ad1_sha=A1,ad1_generation=ad,gradient_batches={k:len(list((O/"gradient"/k).glob("batch_*.json"))) for k in ("legacy","school")},objectives=read(O/"objectives/REPORT.json"),descendants=out,selected_for_semantic_review=chosen,incumbent="E3",challenger="AD1",candidate_accepted=False,train_only=True,remaining_seconds=max(0,int(left())),notes="No automatic acceptance before complete semantic review. AD1 is selected challenger, E3 remains rollback/incumbent. No DEV/EXAM."))
 assert_inputs();assert digest(AD1)==A1 and digest(B)==E
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("phase");p.add_argument("--first",type=int,default=0);p.add_argument("--last",type=int,default=0);p.add_argument("--group",type=int,default=0);a=p.parse_args()
 try:
  if a.phase=="prepare":prepare()
  elif a.phase=="gen":generate(AD1,A1,O/"AD1_generation",a.first,a.last)
  elif a.phase=="gradient":calibrate(a.group,a.first,a.last)
  elif a.phase=="objectives":objectives()
  elif a.phase=="propose":propose(a.first)
  elif a.phase=="continue":
   start=time.monotonic()
   while left()>240 and time.monotonic()-start<420: 
    before=len(list((O/"guards").rglob("batch_*.json")))+len(list((O/"generation").rglob("batch_*.json")))
    next_guard()
    after=len(list((O/"guards").rglob("batch_*.json")))+len(list((O/"generation").rglob("batch_*.json")))
    if after==before:break
  elif a.phase=="final":final()
  else:raise ValueError(a.phase)
 except subprocess.TimeoutExpired as e:
  print("AD1_RETRYABLE_NATIVE_TIMEOUT",e.timeout,flush=True);sys.exit(75)
