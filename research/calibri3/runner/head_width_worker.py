"""Controlled width test on one frozen CORE, C3L2 rank64 vs C3L3 rank128.
Same data/order/optimizer steps. Existing output row IDs unchanged. No production.
"""
from primary_words_worker import *
import shutil
Q=O/"head_width";Q.mkdir(exist_ok=True)
SRC=O/"width_source";BANK=SRC/"BANK.c3pk";HEAD=SRC/"HEAD";REQ=read(ROOT/"research/calibri3/runner/HEAD_WIDTH_REQUEST.json")
assert digest(BANK)==REQ["bank"] and digest(HEAD)==REQ["head"]
assert REQ["budget_minutes"]==120 and REQ["train_only"] and not REQ["production_promotion"]
def loadw(p):
 raw=p.read_bytes();magic,v,n=struct.unpack_from("<4sII",raw);r={b"C3L2":64,b"C3L3":128}[magic];assert v==53248 and n==len(IDS)
 off=12;dd=[];zz=[]
 for slot in range(2):
  d=np.frombuffer(raw[off:off+2*r*320],"<f2").astype("f4").reshape(r,320);off+=2*r*320
  ids=[];z=[]
  for _ in range(n):
   ids.append(struct.unpack_from("<H",raw,off)[0]);off+=2
   z.append(np.frombuffer(raw[off:off+2*(r+1)],"<f2").astype("f4"));off+=2*(r+1)
  assert ids==IDS;dd.append(d);zz.append(z)
 assert off==len(raw)
 return T.tensor(np.stack(dd)),T.tensor(np.array(zz))
def pack(d,z):
 r=d.shape[1];assert r in (64,128);dd=d.detach().numpy().astype("<f2");zz=z.detach().numpy().astype("<f2");assert np.isfinite(dd).all() and np.isfinite(zz).all()
 raw=struct.pack("<4sII",b"C3L2" if r==64 else b"C3L3",53248,len(IDS))
 for k in range(2):raw+=dd[k].tobytes()+b"".join(struct.pack("<H",y)+zz[k,j].tobytes() for j,y in enumerate(IDS))
 assert len(raw)==12+4*(r*320+len(IDS)*(r+2))
 return raw
def enlarge(d,z):
 # Preserve all old values and the exact old residual. New down units have
 # distinct random directions at old weight scale; their up weights are zero.
 rng=T.Generator().manual_seed(20261213)
 q=T.randn((2,64,320),generator=rng)*d.std(dim=(1,2),keepdim=True)
 a=T.cat((d,q),1);b=T.cat((z[:,:,:64],T.zeros_like(z[:,:,:64]),z[:,:,64:]),2)
 return a,b
def logitsw(data,d,z):
 x,base,ol,om,lp,rr,slot,*_=data;r=d.shape[1]
 d=ste(d);z=ste(z)
 a=T.bmm(d[slot],x[:,:,None]).squeeze(-1)
 delta=T.bmm(z[slot,:,:r],F.gelu(a)[:,:,None]).squeeze(-1)+z[slot,:,r]
 v=base.index_add(1,HI,delta);normal=T.logaddexp(v.logsumexp(1),ol)
 v=T.logaddexp(v,normal[:,None]+lp)+rr
 return v,T.logaddexp(v.logsumexp(1),ol),om
def cm(data,d,z):
 v,lse,om=logitsw(data,d,z);y=data[7];gy=v.gather(1,y[:,None])[:,0]
 rival=T.maximum(v.masked_fill(F.one_hot(y,len(U)).bool(),-1e9).max(1).values,om)
 return lse-gy,gy-rival
def group_loss(a,ix,mask,d,z):
 c,m=cm(subset(a,ix.flatten()),d,z);c=c.reshape(ix.shape);m=m.reshape(ix.shape)
 return ((c*mask).sum(1)/mask.sum(1)+.55*F.softplus(1.+(-m).masked_fill(~mask,-1e9).logsumexp(1)-mask.sum(1).float().log())).mean()
def score_all(a,d,z):
 with T.no_grad():
  c,m=cm(a,d,z);w=a[8];return dict(rows=len(c),ce=float((c*w).sum()/w.sum()),correct=int((m>0).sum()),first_correct=int(((m>0)&a[11]).sum()))
def dependence(a,d,z):
 a=subset(a,T.where(a[11])[0]);assert len(a[0])==284
 rng=T.Generator().manual_seed(7401)
 with T.no_grad():
  c,m=cm(a,d,z);real=dict(correct=int((m>0).sum()),ce=float(c.mean()))
  out=[]
  for _ in range(3):
   b,_=shuffle(a,rng);cc,mm=cm(b,d,z);out.append(dict(correct=int((mm>0).sum()),ce=float(cc.mean())))
  return dict(real=real,shuffled=out,gap=real["correct"]-float(np.mean([x["correct"] for x in out])))
def fixed_features(k):
 # All 5016 actual gold targets of the current bank, with bounded memory.
 out=[]
 for off in range(0,len(DES[k]),96):
  if left()<900:raise RuntimeError("insufficient time for exact matched feature cache")
  out.append(native_features(BANK,DES[k][off:off+96]))
 return tuple(T.cat([v[j] for v in out]) for j in range(len(out[0])))
def get_group_table(a,gg):
 ids,ix,mask=make_groups(gg)
 return subset(a,T.tensor(ids)),ix,mask
def train_pair(arms,aa,groups0,hard,epoch,steps,lr):
 rng=T.Generator().manual_seed(20261213+epoch);tg=groups0
 hist={r:[] for r in arms}
 for step in range(steps):
  if left()<1000:break
  # The identical batch indices and actual error examples are shared by both arms.
  picks=[T.randint(len(x[1]),(16 if k=="subject" else 8,),generator=rng) for k,x in tg.items()]
  li=T.randint(len(aa[0][0]),(64,),generator=rng)
  hi=T.randint(len(hard[1]),(24,),generator=rng) if hard else None
  for r,(d,z,opt,d0,z0) in arms.items():
   ls=0.
   for (k,(a,ix,mask)),j in zip(tg.items(),picks):
    w={"subject":1.4,"action":.7,"object":.7,"class":1.2}[k];ls+=w*group_loss(a,ix[j],mask[j],d,z)
   l=subset(aa[0],li);cc,mm=cm(l,d,z);ls+=.9*(cc*l[8]).sum()/l[8].sum()
   if hard:
    a=subset(hard[0],hi);v,lse,_=logitsw(a,d,z);gy=v.gather(1,a[7][:,None])[:,0];by=v.gather(1,hard[1][hi,None])[:,0]
    ls+=.65*((lse-gy)+.4*F.softplus(1.+by-gy)).mean()
   # Anchor solved classifications, but not every old teacher-forced token.
   a,ix,mask=tg["class"];j=picks[-1];u=subset(a,ix[j].flatten())
   with T.no_grad():_,pm=cm(u,d0,z0)
   _,mm=cm(u,d,z);valid=(pm>0)&mask[j].flatten()
   if valid.any():ls+=.5*F.relu(T.minimum(pm[valid],T.full_like(pm[valid],.5))-mm[valid]).mean()
   ls+=.005*((d-d0).square().mean()+(z-z0).square().mean())
   opt.zero_grad();ls.backward();T.nn.utils.clip_grad_norm_([d,z],3.);opt.step()
   hist[r].append(float(ls.detach()))
 return hist
def eligible(m,n,base):
 return m["complete_sentences"]>=n["complete_sentences"] and (m["complete_sentences"]>n["complete_sentences"] or m["correct_role_words"]>n["correct_role_words"]) and m["exact"]>=base["exact"] and m["utf8"]>=base["utf8"] and m["special"]<=base["special"] and m["repeat"]<=base["repeat"]+5
def main():
 assert_inputs()
 base=rows_at(SRC/"generation");assert len(base)==568
 bm=measure(base);assert bm==read(SRC/"SELECTION.json")["metrics"]
 d,z=loadw(HEAD);a,b=enlarge(d,z)
 assert pack(d,z)==HEAD.read_bytes()
 initial=Q/"initial";initial.mkdir(exist_ok=True)
 atomic(initial/"HEAD64",pack(d,z));atomic(initial/"HEAD128",pack(a,b));atomic(Q/"BANK.c3pk",BANK.read_bytes())
 # Compare the original executable, new backward-compatible executable and
 # expanded initialized HEAD on identical real contexts, all vocabulary scores.
 ps=[x[1] for x in PLAN[::18]]
 original=W/"native-original";wide=W/"native-wide"
 (W/"native").rename(wide);original.rename(W/"native")
 try:ref=native_read(BANK,ps,initial/"HEAD64")
 finally:(W/"native").rename(original);wide.rename(W/"native")
 rr=native_read(BANK,ps,initial/"HEAD64");ww=native_read(BANK,ps,initial/"HEAD128")
 err=max(float(np.max(np.abs(x[1]-y[1]))) for x,y in zip(ref,rr));err2=max(float(np.max(np.abs(x[1]-y[1]))) for x,y in zip(rr,ww))
 assert err<1e-5 and err2<1e-5 and all(np.array_equal(x[1].argmax(1),y[1].argmax(1)) for x,y in zip(ref,ww)),(err,err2)
 for r in (64,128):
  assert eval_batches(BANK,initial/f"HEAD{r}",initial/f"gen{r}",[0,35,70],100)
  for k,v in rows_at(initial/f"gen{r}").items():assert v["tokens"]==base[k]["tokens"]
 weights=read(O/"PREPARED.json")["serialized_weight_bytes"];sz=[len(pack(d,z)),len(pack(a,b))]
 # Confirm exact physical size, not the old historical HEAD denominator.
 bpp=[8*(weights+sz[0]-131828)/133693440,8*(weights+sz[1]-131828)/133693440];assert max(bpp)<=.7
 report=dict(status="running",train_only=True,production_promotion=False,core_frozen=True,bank_sha=digest(BANK),source_head=digest(HEAD),source_run=49022149081,baseline=bm,head_bytes={"64":sz[0],"128":sz[1]},head_parameters={"64":d.numel()+z.numel(),"128":a.numel()+b.numel()},bpp={"64":bpp[0],"128":bpp[1]},native_original_parity=err,expanded_initial_parity=err2,epochs=[],limitations="Matched TRAIN-only rank64 vs rank128 experiment. Frozen physical CORE. Same data/order/steps and learning rates. Negative result cannot establish an architecture limit. C3L3 is research-only native format. No independent generalization or production promotion.")
 save(Q/"REPORT.json",report);print("WIDTH_INITIAL",json.dumps(report),flush=True)
 aa=[fixed_features(k) for k in (0,1)]
 # Full compact feature cache must reproduce native seed scores.
 ca=[score_all(t,d,z) for t in aa];cb=[score_all(t,a,b) for t in aa]
 assert all(x["correct"]==y["correct"] and abs(x["ce"]-y["ce"])<1e-5 for x,y in zip(ca,cb))
 assert ca[0]["correct"]==991 and abs(ca[0]["ce"]-.5449245111673757)<.003
 report["baseline_native_cache"]=ca
 groups0={k:get_group_table(aa[1],GROUPS[k]) for k in ("subject","action","object","class")}
 errors=rollout_desc(base,96);hard=(native_features(BANK,[x[:5] for x in errors]),T.tensor([UM[x[5]] for x in errors])) if errors else None
 arms={};best={r:dict(metrics=bm,head_sha=digest(initial/f"HEAD{r}"),epoch=0,causal=dependence(aa[1],*( (d,z) if r==64 else (a,b)))) for r in (64,128)}
 for r,(dd,zz) in ((64,(d,z)),(128,(a,b))):
  x=dd.clone().requires_grad_();y=zz.clone().requires_grad_()
  opt=T.optim.Adam([dict(params=[x],lr=.00008),dict(params=[y],lr=.00065)])
  arms[r]=(x,y,opt,dd,zz);dest=Q/f"best{r}";dest.mkdir();atomic(dest/"HEAD",pack(dd,zz));shutil.copytree(SRC/"generation",dest/"generation",dirs_exist_ok=True) if r==64 else None
  save(dest/"SELECTION.json",best[r])
 report["best"]=best;save(Q/"REPORT.json",report)
 for epoch in range(1,1000):
  if left()<1400:break
  hist=train_pair(arms,aa,groups0,hard,epoch,64,1.)
  assert len(hist[64])==len(hist[128])
  ev=dict(epoch=epoch,steps=len(hist[64]),arms={})
  if not hist[64]:break
  for r,(x,y,opt,dd,zz) in arms.items():
   p=Q/f"trial{r}";shutil.rmtree(p,ignore_errors=True);p.mkdir();atomic(p/"HEAD",pack(x,y))
   rec=dict(head_sha=digest(p/"HEAD"),train_loss_start=hist[r][0],train_loss_end=hist[r][-1],token_audit=[score_all(t,x,y) for t in aa],causal=dependence(aa[1],x,y))
   ev["arms"][str(r)]=rec
  # Full paired actual generation, both arms. Never compare partial against full.
  # Alternate order to avoid systematic end-of-budget bias.
  complete=True
  for r in ((64,128) if epoch%2 else (128,64)):
   p=Q/f"trial{r}"
   if not eval_batches(BANK,p/"HEAD",p/"generation",range(71),200):complete=False;break
   rows=rows_at(p/"generation");assert len(rows)==568
   rec=ev["arms"][str(r)];rec["generation"]=measure(rows);rec["paired"]=compare(rows,base)
  ev["full_pair"]=complete;report["epochs"].append(ev)
  if complete:
   for r in (64,128):
    p=Q/f"trial{r}";rec=ev["arms"][str(r)];m=rec["generation"];old=best[r]
    # Preserve real completed answers and CORE dependence. Keep best physical
    # pair per arm; only rank128 is a proposed expanded research candidate.
    ok=eligible(m,old["metrics"],bm) and rec["paired"]["lost_exact"]==0 and rec["causal"]["gap"]>=.85*old["causal"]["gap"] and rec["token_audit"][0]["correct"]>=ca[0]["correct"]-35 and rec["token_audit"][0]["ce"]<=ca[0]["ce"]+.2
    rec["selected"]=bool(ok)
    if ok:
     dest=Q/f"best{r}";tmp=Q/f"next{r}";shutil.rmtree(tmp,ignore_errors=True);shutil.copytree(p,tmp)
     best[r]=dict(metrics=m,head_sha=rec["head_sha"],epoch=epoch,causal=rec["causal"],token_audit=rec["token_audit"]);save(tmp/"SELECTION.json",best[r])
     shutil.rmtree(dest);tmp.rename(dest)
   # Preserve paired evidence even if later trajectories deteriorate.
   ep=Q/f"epoch_{epoch:03d}";ep.mkdir()
   for r in (64,128):
    p=Q/f"trial{r}";shutil.copytree(p,ep/str(r))
  report["best"]=best;report["remaining_seconds"]=max(0,int(left()));save(Q/"REPORT.json",report)
  print("WIDTH_EPOCH",json.dumps({**ev,"arms":{r:{k:v for k,v in rec.items() if k!="paired"} for r,rec in ev["arms"].items()}},ensure_ascii=False),flush=True)
  if not complete:break
 report["status"]="complete";report["matched_steps"]=sum(x["steps"] for x in report["epochs"]);report["complete_paired_evaluations"]=sum(x["full_pair"] for x in report["epochs"])
 for r in (64,128):
  p=Q/f"best{r}";assert digest(p/"HEAD")==best[r]["head_sha"]
  if (p/"generation").exists():
   rows=rows_at(p/"generation");best[r]["examples"]=[dict(prompt=v["prompt"],reference=v["reference"],before=base[k]["text"],after=v["text"],mode=v["mode"]) for k,v in rows.items() if v["tokens"]!=base[k]["tokens"]][:12]
 report["best"]=best;save(Q/"REPORT.json",report)
 print("WIDTH_RESULT",json.dumps({k:report[k] for k in ("status","baseline","best","head_parameters","head_bytes","bpp","matched_steps","complete_paired_evaluations")},ensure_ascii=False),flush=True)
 assert_inputs();assert digest(BANK)==REQ["bank"] and digest(HEAD)==REQ["head"]
if __name__=="__main__":main()
