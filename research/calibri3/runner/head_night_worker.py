"""Night direct HEAD continuation: unit-sized work, versioned masters, exact native gates.
No forced decoding, no new training data outside TRAIN, no production deployment.
"""
import head_direct_worker as h
from head_direct_worker import *
from pathlib import Path
import collections
NIGHT=O/"night";NIGHT.mkdir(exist_ok=True)
NI=read(O/"NIGHT_IDENTITY.json")
# Exact native read batching is associative across independent prefixes. Subdivide only
# a timed-out native call; never weaken parity, guard thresholds, or source verification.
_native_read=h.native_read
def resilient_read(bank,ps,head=None):
 try:return _native_read(bank,ps,head)
 except subprocess.TimeoutExpired:
  if len(ps)<=1 or left()<180:raise
  m=len(ps)//2;print("NIGHT_SUBDIVIDE_NATIVE_BATCH",len(ps),flush=True)
  return resilient_read(bank,ps[:m],head)+resilient_read(bank,ps[m:],head)
h.native_read=resilient_read
def state():
 return read(NIGHT/"STATE.json",dict(epochs=0,events=[],interruptions=[],attempts={},selected=None,master=None,stop=None,source_parent=None,round=0,quarantined={},ad5_unfinished=False))
def persist(s):save(NIGHT/"STATE.json",s)
def paired(out,other):
 def get(d):
  v={}
  for p in sorted(d.glob("batch_*.json")):
   q=read(p)
   for r in q["rows"]:
    key=(r["index"],r["mode"]);assert key not in v;v[key]=r
  return v
 a,b=get(out),get(other);keys=set(a)&set(b)
 assert len(keys)==len(a) and keys
 changes=[]
 for k in sorted(keys):
  x,y=a[k],b[k]
  if x["tokens"]!=y["tokens"]:changes.append(dict(index=k[0],mode=k[1],prompt=x["prompt"],reference=x["reference"],before=y["text"],after=x["text"],exact=x["exact_tokens"]))
 return dict(rows=len(keys),changed=len(changes),gained_first=sum(a[k]["first_correct"] and not b[k]["first_correct"] for k in keys),lost_first=sum(b[k]["first_correct"] and not a[k]["first_correct"] for k in keys),gained_exact=sum(a[k]["exact_tokens"] and not b[k]["exact_tokens"] for k in keys),lost_exact=sum(b[k]["exact_tokens"] and not a[k]["exact_tokens"] for k in keys),lost_utf8=sum(b[k]["utf8_strict"] and not a[k]["utf8_strict"] for k in keys),extra_special=sum(a[k]["unexpected_special"]>b[k]["unexpected_special"] for k in keys),unreviewed=sum(not x["exact"] for x in changes),changes=changes)
def load_head(p):
 v=parse_head(p.read_bytes());assert all(q[0]==IDS for q in v)
 return T.tensor(np.stack([x[1] for x in v])),T.tensor(np.stack([x[2] for x in v]))
def qualified(q,d):
 a,b=[guard_summary(d/"native_guard",k) for k in (0,1)]
 # Full original historical and incumbent bank guards, exactly as prior direct runner.
 ce=I["ad4_ce"] if q["bank"]=="AD4" else I["ad5_ce"]
 ok=a["full"] and b["full"] and a["lost"]==a["reserve_fail"]==b["lost"]==b["reserve_fail"]==0 and a["ce"]<=min(a["parent_ce"],ce[0]) and b["ce"]<=min(b["parent_ce"],ce[1])
 return bool(ok),a,b
def evidence(tag,bank):
 base=O/(tag+"_generation");v=[]
 for p in sorted((O/"candidates").glob("*/PROPOSAL.json")):
  q=read(p);d=p.parent
  if q["bank"]!=tag:continue
  assert q["bank_sha"]==digest(bank) and q["sha"]==digest(d/"HEAD")
  ok,a,b=qualified(q,d);g=gen_summary(d/"generation")
  row=dict(proposal=q,native_legacy=a,native_school=b,native_guard_pass=ok,generation=g)
  if g["rows"]:row["paired"]=paired(d/"generation",base)
  v.append(row)
 return v
def rank(v):
 g=v["generation"];return (g["exact"],g["first"],g["mean_lcp"] or 0,-v["native_school"]["ce"])
def select(s,tag,bank):
 v=evidence(tag,bank);base=gen_summary(O/(tag+"_generation"))
 options=[q for q in v if q["native_guard_pass"] and q["generation"]["full"] and not any(q["paired"][k] for k in ("lost_exact","lost_first","lost_utf8","extra_special")) and (q["generation"]["first"]>base["first"] or q["generation"]["exact"]>base["exact"])]
 # Choose only a confirmed paired language gain; noncanonical changes remain provisional.
 options=[q for q in options if q["proposal"]["sha"] not in s.get("quarantined",{})]
 if not options:return
 q=max(options,key=rank);old=s.get("selected")
 if old and old["proposal"]["sha"]==q["proposal"]["sha"]:return
 if old:
  # Stronger full generation rank and preservation of immediate selected successor.
  if rank(q)<=rank(old):return
  p=paired(O/"candidates"/q["proposal"]["sha"]/"generation",O/"candidates"/old["proposal"]["sha"]/"generation")
  if any(p[k] for k in ("lost_exact","lost_first","lost_utf8","extra_special")):return
  # The old candidate's full native teacher-forced protected predictions are also checked.
  for k in ("legacy","school"):
   a={r[0]:r for f in (O/"candidates"/old["proposal"]["sha"]/"native_guard"/k).glob("batch_*.json") for r in read(f)["rows"]}
   b={r[0]:r for f in (O/"candidates"/q["proposal"]["sha"]/"native_guard"/k).glob("batch_*.json") for r in read(f)["rows"]}
   assert set(a)==set(b)
   if any(x[3]>0 and b[j][3]<min(x[3]*.5,.02) for j,x in a.items()):return
  if q["native_legacy"]["ce"]>old["native_legacy"]["ce"] or q["native_school"]["ce"]>old["native_school"]["ce"]:return
 q["research_status"]="selected_pending_semantic_review" if q["paired"]["unreviewed"] else "accepted_research_only"
 s["selected"]=q;s["round"]+=1;s["master"]=None;persist(s)
 print("NIGHT_SELECTION",q["proposal"]["sha"],q["research_status"],flush=True)
def parent_params(s):
 q=s.get("selected")
 if q:return load_head(O/"candidates"/q["proposal"]["sha"]/"HEAD")
 return D0.clone(),Z0.clone()
def data_for(tag,k,s):
 a=all_data(tag,k)
 if not s.get("selected"):return a
 # Same native frozen features. Strengthen guards to preserve every positive target
 # of the selected HEAD, not merely the older bank's positive predictions.
 d,z=parent_params(s)
 with T.no_grad():ce,ma=ce_margin(a,d,z)
 a=list(a);a[9]=a[9]|(ma>0);a[10]=T.maximum(a[10],T.where(ma>0,T.minimum(ma*.5,T.full_like(ma,.02)),T.zeros_like(ma)));a[12]=ma;a[13]=ce
 return tuple(a)
def atomic_master(s,d,z,epoch):
 p=NIGHT/f"master_{epoch:05d}.npz";np_save(p,d=d.detach().numpy(),z=z.detach().numpy())
 s["master"]=dict(path=str(p.relative_to(O)),sha=digest(p),epoch=epoch,round=s["round"])
 # Atomic pointer commits a complete epoch; prior master is intact until this point.
 persist(s)
 for x in NIGHT.glob("master_*.npz"):
  if x!=p and x.name!=f"master_{max(0,epoch-1):05d}.npz":x.unlink()
def train(s,tag,bank):
 a,b=data_for(tag,0,s),data_for(tag,1,s);pd,pz=parent_params(s)
 if s["master"]:
  m=s["master"];p=O/m["path"];assert m["round"]==s["round"] and digest(p)==m["sha"]
  with np.load(p,allow_pickle=False) as q:d=T.tensor(q["d"],requires_grad=True);z=T.tensor(q["z"],requires_grad=True)
 elif s["round"]==0 and (O/"training"/tag/"STATE.json").exists():
  # Continue the previous experiment's verified master, not the initial HEAD.
  p=O/"training"/tag/"state.npz";q=read(p.with_name("STATE.json"));assert q["sha"]==digest(p)
  with np.load(p,allow_pickle=False) as v:d=T.tensor(v["d"],requires_grad=True);z=T.tensor(v["z"],requires_grad=True)
 else:d=pd.clone().requires_grad_();z=pz.clone().requires_grad_()
 ep=s["epochs"];rng=T.Generator();rng.manual_seed(20261211+ep)
 # Curriculum rotates full-sequence, first-token margin and repair. Feedback from full-set
 # native-compatible compact margins controls constraint pressure.
 with T.no_grad():
  la,sa=inspect(a,d,z),inspect(b,d,z)
 bad=la["reserve_fail"]+sa["reserve_fail"];pressure=40.+min(500.,bad*6.)
 phase=ep%4;first_weight=(3.,1.,.25,1.)[phase];lr=(.0004,.00025,.0002,.0003)[phase]
 opt=T.optim.Adam([dict(params=[d],lr=lr),dict(params=[z],lr=lr*30)])
 # One bounded epoch, no silent partial commit. Sampling visits every School target.
 perm=T.randperm(len(b[0]),generator=rng)
 for offset in range(0,len(perm),96):
  if left()<150:return False
  ix=perm[offset:offset+96];iy=T.randint(len(a[0]),(96,),generator=rng);x=tuple(v[ix] for v in b);y=tuple(v[iy] for v in a)
  cs,ms=ce_margin(x,d,z);cl,ml=ce_margin(y,d,z)
  # Strengthen difficult continuation and EOS positions in separate curriculum phases;
  # use only correct existing TRAIN targets, never invent a label for an erroneous prefix.
  difficult=(x[12]<0).float();continuation=(~x[11]).float();eos=(x[7]==UM[2]).float()
  w=x[8]*(1.+first_weight*x[11].float()+(.75 if phase==1 else 0.)*difficult*continuation+(2. if phase==2 else 0.)*eos)
  def loss_guard(m,q):
   t=F.relu(q[10]+.005-m)*q[9].float();return t.mean()+t.square().mean()+t.max()
  loss=(cs*w).sum()/w.sum()+.4*(F.softplus(1-ms)*w).sum()/w.sum()+2.*(cl*y[8]).sum()/y[8].sum()+pressure*(loss_guard(ms,x)+loss_guard(ml,y))+20.*F.relu((cl*y[8]).sum()/y[8].sum()-(y[13]*y[8]).sum()/y[8].sum())+.001*((d-pd).square().mean()+(z-pz).square().mean())
  assert T.isfinite(loss);opt.zero_grad();loss.backward();T.nn.utils.clip_grad_norm_([d,z],5.);opt.step()
 # Deterministic constraint repair for newly endangered predictions.
 for _ in range(3):
  with T.no_grad():
   _,m0=ce_margin(a,d,z);_,m1=ce_margin(b,d,z);i0=T.where(a[9]&(m0<a[10]+.005))[0];i1=T.where(b[9]&(m1<b[10]+.005))[0]
  if not len(i0) and not len(i1):break
  for x,ix in ((a,i0),(b,i1)):
   for off in range(0,len(ix),96):
    if left()<150:return False
    q=tuple(v[ix[off:off+96]] for v in x);c,m=ce_margin(q,d,z);loss=F.relu(q[10]+.015-m).square().mean()+.1*(c*q[8]).sum()/q[8].sum()
    assert T.isfinite(loss);opt.zero_grad();loss.backward();T.nn.utils.clip_grad_norm_([d,z],2.);opt.step()
 with T.no_grad():
  pa,pb=inspect(a,pd,pz),inspect(b,pd,pz);choices={}
  for alpha in (1.,.5,.25,.125,.0625,.03125,.015625):
   dd=pd+(d-pd)*alpha;zz=pz+(z-pz)*alpha;l=inspect(a,dd,zz);sc=inspect(b,dd,zz);raw=head_bytes(dd,zz);t=sha(raw)
   if (O/"candidates"/t/"PROPOSAL.json").exists():continue
   feasible=l["lost"]==l["reserve_fail"]==sc["lost"]==sc["reserve_fail"]==0 and l["ce"]<=pa["ce"] and sc["ce"]<=pb["ce"]
   r=(sc["first_correct"],sc["correct"],-sc["ce"],-l["ce"]);bucket="feasible" if feasible else "challenger"
   if bucket not in choices or r>choices[bucket][0]:choices[bucket]=(r,t,raw,l,sc,alpha,feasible)
  for bucket,(r,t,raw,l,sc,alpha,feasible) in choices.items():
   dest=O/"candidates"/t;dest.mkdir(parents=True,exist_ok=True);atomic(dest/"HEAD",raw)
   save(dest/"PROPOSAL.json",dict(sha=t,bank=tag,bank_sha=digest(bank),epoch=ep+1,night_epoch=True,round=s["round"],parent_head=s["selected"]["proposal"]["sha"] if s["selected"] else digest(O/"EXPANDED_HEAD"),alpha=alpha,legacy=l,school=sc,shadow_feasible=feasible,rank=list(r),head_bytes=len(raw),added_bytes=len(raw)-len(RAW),candidate_accepted=False))
  s["epochs"]=ep+1;atomic_master(s,d,z,ep+1)
 print("NIGHT_EPOCH",ep+1,phase,bad,flush=True)
 return True
def next_task(s):
 if not (O/"PREPARED.json").exists():return ("prepare",)
 if not s.get("ad5_unfinished"):
  for b in range(71):
   if not (O/"AD5_generation"/f"batch_{b:03d}.json").exists():return ("ad5",b)
 tag,bank=choose_bank()
 if s["source_parent"] is None:s["source_parent"]=tag;persist(s)
 assert s["source_parent"]==tag
 for k in (0,1):
  ps,ts,by,order=groups(k);d=O/"cache"/tag/("legacy","school")[k]
  for b in range((len(ps)+31)//32):
   if not (d/f"batch_{b:03d}.json").exists():return ("cache",tag,k,b)
 select(s,tag,bank)
 cand=[]
 for p in (O/"candidates").glob("*/PROPOSAL.json"):
  q=read(p)
  if q["bank"]==tag and q["sha"] not in s.get("quarantined",{}):cand.append(q)
 # Complete a promising candidate before making more. Rejected candidates only
 # receive small native screens. Do not spend the remaining budget screening dozens of failures.
 cand.sort(key=lambda q:(q["shadow_feasible"],q["rank"]),reverse=True)
 feasible=[q for q in cand if q["shadow_feasible"]]
 # Prioritize the best shadow-feasible candidate that has not been resolved;
 # cap diagnostic challenger effort to one per four epochs.
 shortlist=feasible[:3]+[q for q in cand if not q["shadow_feasible"]][:1]
 for q in shortlist:
  d=O/"candidates"/q["sha"];a,b=[guard_summary(d/"native_guard",k) for k in (0,1)]
  rejected=any(v["lost"] or v["reserve_fail"] or (v["full"] and v["ce"]>v["parent_ce"]) for v in (a,b))
  if not rejected and q["shadow_feasible"]:
   for k,n in ((0,18),(1,54)):
    if (a,b)[k]["full"]:continue
    for j in range(n):
     if not (d/"native_guard"/("legacy","school")[k]/f"batch_{j:03d}.json").exists():return ("guard",tag,q["sha"],k,j)
  ok,_,_=qualified(q,d);n=71 if ok else 6
  for j in range(n):
   if not (d/"generation"/f"batch_{j:03d}.json").exists():return ("generate",tag,q["sha"],j)
 return ("train",tag)
def report(s,terminal=False):
 h.report(terminal)
 r=read(O/"FINAL_REPORT.json");r.update(night=True,night_epochs=s["epochs"],rounds=s["round"],completed_operations=len(s["events"]),interruptions=s["interruptions"],night_selected=s["selected"],accepted_research=bool(s["selected"] and s["selected"]["research_status"]=="accepted_research_only"),deadline=NI["deadline"],remaining_global_seconds=max(0,int(NI["deadline"]-time.time())),stop_reason=s["stop"],work_seconds=sum(x["seconds"] for x in s["events"]),technical_limits="No external teacher or prompt rules; HEAD only; all language tests TRAIN; no guarantee of independent generalization.")
 r["previous_generic_selection"]=r.get("selected");r["selected"]=s["selected"];r["quarantined"]=s.get("quarantined",{});r["ad5_unfinished"]=s.get("ad5_unfinished",False)
 save(O/"NIGHT_REPORT.json",r)
def selftest():
 assert len(IDS)==189 and len(EXPANDED)==len(RAW)+7128
 # Validate native generation/guard path and exact source inputs before new work.
 assert_inputs();assert digest(A4)==I["ad4"] and digest(A5)==I["ad5"]
 print("NIGHT_PREFLIGHT_OK",flush=True)
def run_slice(seconds):
 s=state();limit=min(DEADLINE,time.time()+seconds)
 if s.get("stop")=="stage_boundary":s["stop"]=None;persist(s)
 while min(left(),limit-time.time())>160:
  t=next_task(s);key=json.dumps(t,separators=(",",":"))
  if t[0]=="train":key+=f':{s["epochs"]}'
  if s["attempts"].get(key,0)>=2:
   if t[0] in ("guard","generate"):
    s.setdefault("quarantined",{})[t[2]]="repeated native timeout: incomplete attestation, never eligible"
    s["interruptions"].append(dict(task=t,reason="quarantined_after_two_interruptions"));persist(s);continue
   if t[0]=="ad5":
    s["ad5_unfinished"]=True;s["interruptions"].append(dict(task=t,reason="AD5 incomplete; retain AD4"));persist(s);continue
   s["stop"]="repeated_unit_timeout";persist(s);report(s);raise RuntimeError("essential unit interrupted twice; fail closed")
  s["attempts"][key]=s["attempts"].get(key,0)+1;persist(s)
  save(NIGHT/"PLAN.json",dict(task=t,epoch=s["epochs"],round=s["round"],remaining_seconds=int(left()),global_remaining=int(NI["deadline"]-time.time())))
  start=time.monotonic();done=True
  try:
   if t[0]=="prepare":prepare()
   elif t[0]=="ad5":generation(A5,R/"HEAD",O/"AD5_generation",t[1])
   elif t[0]=="cache":cache_one(A4 if t[1]=="AD4" else A5,*t[1:])
   elif t[0]=="guard":
    _,tag,sha0,k,b=t;d=O/"candidates"/sha0;guard_one(A4 if tag=="AD4" else A5,d/"HEAD",d/"native_guard",k,b)
   elif t[0]=="generate":
    _,tag,sha0,b=t;d=O/"candidates"/sha0;generation(A4 if tag=="AD4" else A5,d/"HEAD",d/"generation",b)
   elif t[0]=="train":done=train(s,t[1],A4 if t[1]=="AD4" else A5)
   else:raise ValueError(t)
  except subprocess.TimeoutExpired as e:
   s["interruptions"].append(dict(task=t,reason="native_timeout",seconds=e.timeout));persist(s);report(s);return
  if not done:s["attempts"].pop(key,None);persist(s);break
  s["attempts"].pop(key,None);s["events"].append(dict(task=t,seconds=time.monotonic()-start,remaining_seconds=int(left())));persist(s)
  print("NIGHT_COMMITTED",t,flush=True)
 report(s);assert_inputs();assert digest(A4)==S4 and digest(A5)==S5
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--slice",type=int,default=540);p.add_argument("--final",action="store_true");p.add_argument("--selftest",action="store_true");a=p.parse_args()
 if a.selftest:selftest()
 elif a.final:
  s=state();tag,bank=choose_bank()
  if gen_summary(O/(tag+"_generation"))["full"]:select(s,tag,bank)
  s["stop"]=s["stop"] or ("global_budget" if time.time()+180>=NI["deadline"] else "stage_boundary");persist(s);report(s,True)
 else:run_slice(a.slice)
