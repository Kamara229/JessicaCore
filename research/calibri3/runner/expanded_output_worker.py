"""Expand only output rows, keep rank128 and CORE unchanged. Native diagnostic."""
import wide_night_worker as wn
from primary_words_worker import *
import head_direct_worker as hd
import shutil
Q=O/"expanded_output";Q.mkdir(exist_ok=True)
SRC=O/"wide_night_source";REQ=read(ROOT/"research/calibri3/runner/EXPANDED_OUTPUT_REQUEST.json")
assert REQ["budget_minutes"]==120 and REQ["train_only"] and not REQ["production_promotion"]
BANK=SRC/"BANK.c3pk";HEAD=SRC/"HEAD";assert digest(BANK)==REQ["bank"] and digest(HEAD)==REQ["head"]
def load(p):
 raw=p.read_bytes();magic,v,n=struct.unpack_from("<4sII",raw);assert magic==b"C3L3" and v==53248 and 1<=n<=4096
 off=12;dd=[];zz=[];ii=[]
 for k in range(2):
  dd.append(np.frombuffer(raw[off:off+81920],"<f2").astype("f4").reshape(128,320));off+=81920
  rows=[];ids=[]
  for j in range(n):
   ids.append(struct.unpack_from("<H",raw,off)[0]);rows.append(np.frombuffer(raw[off+2:off+260],"<f2").astype("f4"));off+=260
  zz.append(np.stack(rows));ii.append(ids)
 assert off==len(raw) and ii[0]==ii[1]==sorted(set(ii[0]))
 return ii[0],T.tensor(np.stack(dd)),T.tensor(np.stack(zz))
OLD,D0,Z0=load(HEAD);assert len(OLD)==189
NEW=sorted({y for _,p,g,q,c in wn.NATURAL_TRAIN for y in g}-set(OLD));IDSX=sorted(set(OLD)|set(NEW));assert len(NEW)==76 and len(IDSX)==265
OI=T.tensor([IDSX.index(y) for y in OLD]);NI=T.tensor([IDSX.index(y) for y in NEW]);ZX=T.zeros(2,265,129);ZX[:,OI]=Z0
def pack(d,z):
 dd=d.detach().numpy().astype("<f2");zz=z.detach().numpy().astype("<f2");assert np.isfinite(dd).all() and np.isfinite(zz).all()
 raw=struct.pack("<4sII",b"C3L3",53248,len(IDSX))
 for k in range(2):raw+=dd[k].tobytes()+b"".join(struct.pack("<H",y)+zz[k,j].tobytes() for j,y in enumerate(IDSX))
 assert len(raw)==301652
 return raw
NAT=[];NG=[]
for i,p,g,q,cap in wn.NATURAL_TRAIN:
 for mode in (0,1):
  ix=[]
  for j,y in enumerate(g):
   slot=j%2 if mode else 0;ix.append(len(NAT));NAT.append((tuple(p+g[:j-slot]),slot,y,1.,j==0))
  NG.append(ix)
assert len(NAT)==568 and len(NG)==64
# Every pointer recipient, residual recipient, target and corrected output
# is inside the compact union. Untouched logits retain their exact mass.
U=sorted(set(hd.U)|set(IDSX)|{i for p,s,y,w,first in NAT for i in p});UM={v:i for i,v in enumerate(U)};UI=np.array(U);HI=T.tensor([UM[y] for y in IDSX]);OUT=np.ones(53248,bool);OUT[UI]=False
hd.U=U;hd.UM=UM;hd.UI=UI;hd.HI=HI;hd.RI=T.tensor([UM[y] for y in hd.RIDS]);hd.OUT=OUT
def features(desc):
 rows=[]
 for off in range(0,len(desc),96):
  if left()<700:raise RuntimeError("insufficient feature budget")
  batch=desc[off:off+96];ps=list(dict.fromkeys(p for p,s,y,w,f in batch));cache={}
  for k in range(0,len(ps),24):
   pp=ps[k:k+24];cache.update(zip(pp,native_read(BANK,[list(p) for p in pp])))
  for p,s,y,w,f in batch:
   q,b,ctx=cache[p];v=b[s];x,lp,rr=hd.pointer(list(p),q,ctx,s)
   rows.append((x,v[UI],np.float32(np.logaddexp.reduce(v[OUT].astype("f8"))),np.float32(v[OUT].max()),lp,rr,s,UM[y],np.float32(w),f,y==2,y in NEW))
 return tuple(T.from_numpy(np.array(v)) for v in zip(*rows))
def scores(a,d,z):
 x,base,ol,om,lp,rr,slot,*_=a
 delta=T.bmm(ste(z[slot,:,:128]),F.gelu(T.bmm(ste(d[slot]),x[:,:,None]).squeeze(-1))[:,:,None]).squeeze(-1)+ste(z[slot,:,128])
 v=base.index_add(1,HI,delta);normal=T.logaddexp(v.logsumexp(1),ol)
 v=T.logaddexp(v,normal[:,None]+lp)+rr
 return v,T.logaddexp(v.logsumexp(1),ol),om
def cm(a,d,z):
 v,ls,om=scores(a,d,z);y=a[7];gy=v.gather(1,y[:,None])[:,0]
 rival=T.maximum(v.masked_fill(F.one_hot(y,len(U)).bool(),-1e9).max(1).values,om)
 return ls-gy,gy-rival
def audit(a,d,z):
 c=[];m=[]
 with T.no_grad():
  for j in range(0,len(a[0]),96):
   cc,mm=cm(subset(a,T.arange(j,min(j+96,len(a[0])))),d,z);c.append(cc);m.append(mm)
 c=T.cat(c);m=T.cat(m);return dict(rows=len(c),ce=float((c*a[8]).sum()/a[8].sum()),correct=int((m>0).sum()),first=int(((m>0)&a[9]).sum()),new_correct=int(((m>0)&a[11]).sum()),new_total=int(a[11].sum()))
def dependence(a,d,z):
 ix=T.where(a[9])[0];a=subset(a,ix);g=T.Generator().manual_seed(7401)
 with T.no_grad():
  c,m=cm(a,d,z);real=dict(correct=int((m>0).sum()),ce=float(c.mean()));out=[]
  for _ in range(3):
   b,_=shuffle(a,g);cc,mm=cm(b,d,z);out.append(dict(correct=int((mm>0).sum()),ce=float(cc.mean())))
 return dict(real=real,shuffled=out,gap=real["correct"]-float(np.mean([x["correct"] for x in out])))
def natural_loss(a,d,z):
 v,ls,om=scores(a,d,z);y=a[7];gy=v.gather(1,y[:,None])[:,0]
 rival=T.maximum(v.masked_fill(F.one_hot(y,len(U)).bool(),-1e9).max(1).values,om)
 weight=1.+1.2*a[9].float()+.5*a[11].float()
 eos=v[:,UM[2]]
 termination=T.where(a[10],F.softplus(.7+rival-gy),F.softplus(.7+eos-gy))
 return ((ls-gy+.55*F.softplus(.8+rival-gy)+.45*termination)*weight).sum()/weight.sum()
def checkpoint(src,rec):
 dst=Q/"selected";tmp=Q/"selected-next";prev=Q/"selected-prev"
 shutil.rmtree(tmp,ignore_errors=True);shutil.copytree(src,tmp)
 if not (tmp/"BANK.c3pk").exists():atomic(tmp/"BANK.c3pk",BANK.read_bytes())
 save(tmp/"SELECTION.json",rec);shutil.rmtree(prev,ignore_errors=True)
 if dst.exists():dst.rename(prev)
 tmp.rename(dst);shutil.rmtree(prev,ignore_errors=True);return dst
def main():
 assert_inputs()
 base=rows_at(SRC/"generation");bm=measure(base);assert len(base)==568 and bm["correct_role_words"]==187
 initial=Q/"initial";initial.mkdir();atomic(initial/"HEAD",pack(D0,ZX));atomic(Q/"BANK.c3pk",BANK.read_bytes())
 assert digest(initial/"HEAD")==REQ["zero_expanded_sha"]
 ps=[list(x[1]) for x in wn.NATURAL_TRAIN[:12]]+[list(x[1]) for x in PLAN[:8]]
 old=native_read(BANK,ps,HEAD);new=native_read(BANK,ps,initial/"HEAD")
 assert all(np.array_equal(a[1],b[1]) for a,b in zip(old,new))
 assert eval_batches(BANK,initial/"HEAD",initial/"generation",range(71),200)
 rows=rows_at(initial/"generation");assert len(rows)==568 and all(rows[k]["tokens"]==base[k]["tokens"] for k in base)
 nt0=wn.natural_eval(BANK,HEAD,wn.NATURAL_TRAIN);nt=wn.natural_eval(BANK,initial/"HEAD",wn.NATURAL_TRAIN)
 assert [r["tokens"] for r in nt0]==[r["tokens"] for r in nt]
 save(initial/"natural_train.json",nt)
 bpp=8*(read(O/"PREPARED.json")["serialized_weight_bytes"]+301652-131828)/133693440;assert bpp<=.7
 a0=wn.natural_metrics(nt);rec=dict(bank_sha=digest(BANK),head_sha=digest(initial/"HEAD"),metrics=bm,natural=a0,round=0)
 selected=checkpoint(initial,rec);report=dict(status="running",train_only=True,production_promotion=False,core_frozen=True,old_output_rows=189,new_output_rows=265,added_ids=NEW,head_parameters=150290,head_bytes=301652,bpp=bpp,zero_parity_contexts=len(ps),initial=rec,selected=rec,rounds=[],limitations="32 authored natural TRAIN prompts. Frozen CORE, rank128 unchanged. First phase only new output rows, then jointly train HEAD old and new with replay. Separate diagnostic paraphrases evaluated only at end. No open-domain generalization or production promotion.")
 save(Q/"REPORT.json",report);print("EXPAND_INITIAL",json.dumps(report),flush=True)
 a=[features(DES[0]),features(DES[1]),features(NAT)]
 # Check exact compact objective against original physical full vocabulary
 # native logits on a fixed sample from all three sets.
 for data,desc in zip(a,(DES[0],DES[1],NAT)):
  ix=list(range(min(16,len(desc))));v=native_read(BANK,[list(desc[j][0]) for j in ix],initial/"HEAD")
  c,m=cm(subset(data,T.tensor(ix)),D0,ZX)
  gold=[score(x[1][desc[j][1]],desc[j][2]) for j,x in zip(ix,v)]
  err=max(max(abs(float(c[j])-gold[j][0]),abs(float(m[j])-gold[j][1])) for j in ix);assert err<.003,err
 audits=[audit(x,D0,ZX) for x in a];ca0=dependence(a[1],D0,ZX);report["initial_audit"]=audits;report["initial_causal"]=ca0
 # Protect actually correct target margins and full exact classification answers.
 with T.no_grad():
  cs,ms=cm(a[1],D0,ZX);cl,ml=cm(a[0],D0,ZX)
 pos=[T.where(ml>0)[0],T.where(ms>0)[0]]
 exact_keys={k for k,r in base.items() if r["exact_tokens"]}
 ids=sorted({i for g in GROUPS["class"] if (g["index"],g["mode"]) in exact_keys for i in g["ix"]});anchor=subset(a[1],T.tensor(ids));_,am=cm(anchor,D0,ZX)
 # A continuous exploratory path is retained even when a round fails a
 # guard, instead of repeatedly restarting from identical zero rows.
 dd=D0.clone().requires_grad_();zo=Z0.clone().requires_grad_();zn=T.zeros(2,76,129,requires_grad=True)
 def assemble():return T.zeros_like(ZX).index_copy(1,OI,zo).index_copy(1,NI,zn)
 opt=T.optim.Adam([dict(params=[dd],lr=.00008),dict(params=[zo],lr=.00018),dict(params=[zn],lr=.003)])
 rng=T.Generator().manual_seed(20261214);switch=time.time()+max(900.,(left()-700.)*.35);best_nat=None
 for rnd in range(1,1000):
  if left()<650:break
  phase="new_rows_only" if time.time()<switch else "full_head"
  steps=0;hist=[]
  for step in range(80):
   if left()<650:break
   ix=T.randint(len(NG),(12,),generator=rng);j=T.tensor([k for i in ix.tolist() for k in NG[i]])
   z=assemble();loss=2.2*natural_loss(subset(a[2],j),dd,z)
   for k in (0,1):
    ix=T.randint(len(a[k][0]),(96,),generator=rng);b=subset(a[k],ix);c,m=cm(b,dd,z);loss+=(.9 if k==0 else .7)*(c*b[8]).sum()/b[8].sum()
    ii=pos[k][T.randint(len(pos[k]),(64,),generator=rng)];_,mm=cm(subset(a[k],ii),dd,z);ref=(ml if k==0 else ms)[ii]
    loss+=.7*F.relu(T.minimum(ref,T.full_like(ref,.7))-mm).mean()
   c,m=cm(anchor,dd,z);keep=am>0
   if keep.any():loss+=2.*F.relu(T.minimum(am[keep],T.full_like(am[keep],1.))-m[keep]).mean()
   loss+=.3*c.mean()+.002*zn.square().mean()
   opt.zero_grad();loss.backward()
   if phase=="new_rows_only":dd.grad=None;zo.grad=None
   g=float(T.nn.utils.clip_grad_norm_([dd,zo,zn],3.));assert math.isfinite(g) and g>0
   opt.step()
   with T.no_grad():
    if phase=="new_rows_only":assert T.equal(dd,D0) and T.equal(zo,Z0)
    else:
     dd.copy_(D0+(dd-D0).clamp(-.025,.025));zo.copy_(Z0+(zo-Z0).clamp(-.12,.12))
   hist.append(float(loss.detach()));steps+=1
  if not steps:break
  trial=Q/f"round_{rnd:03d}";trial.mkdir();raw=pack(dd,assemble());atomic(trial/"HEAD",raw);ids,d,z=load(trial/"HEAD");assert ids==IDSX
  au=[audit(x,d,z) for x in a];ca=dependence(a[1],d,z)
  nt=wn.natural_eval(BANK,trial/"HEAD",wn.NATURAL_TRAIN);nm=wn.natural_metrics(nt);save(trial/"natural_train.json",nt)
  ev=dict(round=rnd,phase=phase,steps=steps,head_sha=digest(trial/"HEAD"),bank_sha=digest(BANK),natural=nm,audit=au,causal=ca,loss_start=hist[0],loss_end=hist[-1],accepted=False)
  nk=(nm["exact"],nm["prefix_tokens"],-nm["early_eos"],nm["utf8"],-nm["repeat"])
  if best_nat is None or nk>best_nat:
   best_nat=nk;report["best_natural_probe"]=dict(round=rnd,head_sha=ev["head_sha"],natural=nm)
  if eval_batches(BANK,trial/"HEAD",trial/"generation",range(71),160):
   rr=rows_at(trial/"generation");m=measure(rr);old=read(selected/"SELECTION.json");ev["metrics"]=m;cmp=compare(rr,base);ev["comparison"]=cmp
   gain=(nm["exact"],nm["prefix_tokens"],m["complete_sentences"],m["correct_role_words"])>(old["natural"]["exact"],old["natural"]["prefix_tokens"],old["metrics"]["complete_sentences"],old["metrics"]["correct_role_words"])
   preserve=not cmp["lost_exact"] and m["correct_role_words"]>=bm["correct_role_words"]-5 and m["utf8"]>=bm["utf8"]-3 and m["repeat"]<=bm["repeat"]+5 and m["special"]==0 and nm["special"]==0 and ca["gap"]>=.85*ca0["gap"] and au[0]["correct"]>=audits[0]["correct"]-20 and au[0]["ce"]<=audits[0]["ce"]+.15
   ev.update(gain=gain,preserve=preserve)
   if gain and preserve:
    rec=dict(bank_sha=digest(BANK),head_sha=ev["head_sha"],metrics=m,natural=nm,round=rnd,audit=au,causal=ca,phase=phase)
    selected=checkpoint(trial,rec);report["selected"]=rec;ev["accepted"]=True
  else:ev["reason"]="budget_partial"
  report["rounds"].append(ev);save(Q/"REPORT.json",report);print("EXPAND_ROUND",json.dumps(ev),flush=True)
  if ev.get("reason")=="budget_partial":break
 if left()>150:
  nh=wn.natural_eval(BANK,selected/"HEAD",wn.NATURAL_HOLD);save(selected/"natural_holdout.json",nh);report["holdout"]=wn.natural_metrics(nh);report["holdout_examples"]=[dict(prompt=r["prompt"],text=r["text"],reference=r["reference"],mode=r["mode"]) for r in nh]
 report["status"]="complete";report["steps"]=sum(x["steps"] for x in report["rounds"]);report["accepted_count"]=sum(x["accepted"] for x in report["rounds"])
 report["examples"]=[dict(prompt=r["prompt"],text=r["text"],reference=r["reference"],mode=r["mode"]) for r in read(selected/"natural_train.json")]
 assert digest(BANK)==REQ["bank"] and digest(selected/"HEAD")==report["selected"]["head_sha"]
 save(Q/"REPORT.json",report);print("EXPAND_RESULT",json.dumps({k:v for k,v in report.items() if k not in ("rounds","added_ids")},ensure_ascii=False),flush=True);assert_inputs()
if __name__=="__main__":main()
