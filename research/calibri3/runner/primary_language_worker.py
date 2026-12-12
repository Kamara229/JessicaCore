"""Four-hour single-lineage AD4 + FP16 C3L2 language recovery.
Physical CORE updates only in existing L8 packed codebook/scales, FP16 HEAD
of unchanged shape. Native free generation selects candidates. TRAIN only.
No external model, decoder rules, new architecture, or production promotion.
"""
from head_direct_worker import *
import head_direct_worker as h
import sfl_train as sfl
from gfl01_worker import roles,metrics,load_head
import re,shutil,collections
Q=O/"primary_language";Q.mkdir(exist_ok=True)
REQ=read(ROOT/"research/calibri3/runner/PRIMARY_LANGUAGE_REQUEST.json")
GI=read(O/"GFL_IDENTITY.json");SEED=GI["seed_head"];S=O/"candidates"/SEED
assert REQ["seed_head"]==SEED and REQ["bank"]==S4==GI["bank"] and REQ["budget_minutes"]==240
assert REQ["train_only"] and not REQ["production_promotion"]
assert digest(S/"HEAD")==SEED and digest(A4)==S4
SCREEN=[0,1,2,7,12,18,24,35,42,52,61,70]
def rows_at(p):
 out={}
 for f in sorted(p.glob("batch_*.json")):
  q=read(f)
  for r in q["rows"]:
   key=(r["index"],r["mode"]);assert key not in out;out[key]=r
 return out
def measure(rows):
 v=list(rows.values());r=metrics(v)
 r.update(exact_class=sum(x["exact_tokens"] and len(re.findall(r"[а-яё]+",x["reference"].casefold()))==1 for x in v),special=sum(bool(x["unexpected_special"]) for x in v),eos=sum(x["raw_eos"] for x in v),distinct=len({x["text"] for x in v}))
 r["correct_role_words"]=r["subject"]+r["action"]+r["object"]
 return r
def rank(a):
 return (a["complete_sentences"],a["exact_class"],a["correct_role_words"],a["ordered"],a["exact"],a["utf8"],-a["repeat"],a["first"])
def compare(new,old):
 assert set(new)<=set(old)
 old={k:old[k] for k in new}
 a,b=measure(new),measure(old)
 lost=sum(bool(y["exact_tokens"] and not new[k]["exact_tokens"]) for k,y in old.items())
 lostutf=sum(bool(y["utf8_strict"] and not new[k]["utf8_strict"]) for k,y in old.items())
 return dict(rows=len(new),new=a,old=b,lost_exact=lost,lost_utf8=lostutf,rank_gain=rank(a)>rank(b),changed=sum(new[k]["tokens"]!=y["tokens"] for k,y in old.items()))
def subset(a,ix):return tuple(v[ix] for v in a)
def descriptors(k):
 ps,ts,by,order=groups(k)
 return [(tuple(ps[i]),int(ts[j][1]),int(ts[j][2]),float(ts[j][3]),bool(k==1 and ts[j][1]==0 and tuple(ps[i]) in FIRST)) for i in order for j in by[i]]
FIRST={tuple(x[1]) for x in PLAN}
DES=[descriptors(k) for k in (0,1)];assert list(map(len,DES))==[1232,3784]
ROLE=roles()
# Train on the same established TRAIN set. No DEV/EXAM is accessed.
AA=[all_data("AD4",k) for k in (0,1)]
def native_features(bank,desc):
 ps=list(dict.fromkeys(x[0] for x in desc));base={}
 for start in range(0,len(ps),24):
  pp=ps[start:start+24];rr=native_read(bank,[list(p) for p in pp])
  for p,v in zip(pp,rr):base[p]=v
 cols=[]
 for p,s,y,w,first in desc:
  q,b,ctx=base[p];v=b[s];x,lp,rr=pointer(list(p),q,ctx,s)
  cols.append((x,v[UI],np.float32(np.logaddexp.reduce(v[OUT].astype("f8"))),np.float32(v[OUT].max()),lp,rr,s,UM[y],np.float32(w),False,np.float32(0.),first,np.float32(0.),np.float32(0.)))
 return tuple(T.from_numpy(np.array(v)) for v in zip(*cols))
def data_at(bank,k,ix):
 ix=T.as_tensor(ix,dtype=T.long)
 if digest(bank)==S4:return subset(AA[k],ix)
 return native_features(bank,[DES[k][int(i)] for i in ix])
def loss_rows(a,d,z,w=None):
 c,m=ce_margin(a,d,z);w=a[8] if w is None else w
 return (w*(c+.25*F.softplus(1-m))).sum()/w.sum()
def shuffle(a,rng):
 p=T.arange(len(a[0]))
 for s in (0,1):
  ix=T.where(a[6]==s)[0]
  if len(ix)>1:
   j=ix[T.randperm(len(ix),generator=rng)];p[j]=j.roll(1)
 b=list(a)
 for j in range(6):b[j]=a[j][p]
 return tuple(b),p
def core_dependence(bank,head):
 # Fixed first-token screen from the entire original TRAIN prompt set.
 idx=T.where(AA[1][11])[0];assert len(idx)==284
 a=data_at(bank,1,idx);d,z=load_head(head);g=T.Generator().manual_seed(7401)
 with T.no_grad():
  c,m=ce_margin(a,d,z);real=dict(correct=int((m>0).sum()),ce=float(c.mean()))
  out=[]
  for _ in range(3):
   b,_=shuffle(a,g);cc,mm=ce_margin(b,d,z)
   out.append(dict(correct=int((mm>0).sum()),ce=float(cc.mean())))
  b=list(a);b[0]=T.zeros_like(a[0]);b[1]=T.zeros_like(a[1]);b[2]=T.full_like(a[2],math.log(int(OUT.sum())));b[3]=T.zeros_like(a[3]);b[4]=T.full_like(a[4],-1e9);b[5]=T.zeros_like(a[5])
  cc,mm=ce_margin(tuple(b),d,z)
  return dict(real=real,shuffled=out,zero=dict(correct=int((mm>0).sum()),ce=float(cc.mean())),gap=real["correct"]-float(np.mean([x["correct"] for x in out])),ce_gap=float(np.mean([x["ce"] for x in out]))-real["ce"])
def rollout_desc(rows,limit=96):
 # First actual divergence: learn correct token against the model's real wrong
 # token, not fabricated labels. Prefer word endings, actions/objects, EOS.
 by={x[0]:x for x in PLAN};out=[];seen=set()
 for key,r in sorted(rows.items()):
  i,p,g,_,_=by[key[0]];j=int(r["lcp"])
  if j>=len(g) or j>=len(r["tokens"]):continue
  bad=int(r["tokens"][j]);good=int(g[j])
  if bad==good or bad not in UM or good not in UM:continue
  slot=0 if key[1]=="sequential" or j%2==0 else 1
  if j<slot:continue
  pp=tuple(p+g[:j-slot]);k=(pp,slot,good,bad)
  if k in seen:continue
  seen.add(k);out.append((pp,slot,good,3.,j==0,bad))
 rng=np.random.default_rng(20261212);ids=rng.permutation(len(out))[:limit]
 return [out[int(i)] for i in ids]
def train_head(bank,head,rows,round_no,steps,lr):
 d0,z0=load_head(head);d=d0.clone().requires_grad_();z=z0.clone().requires_grad_()
 rng=T.Generator().manual_seed(20261212+round_no)
 # Recompute real CORE features after physical CORE changes. Sampling limits CPU cost.
 si=T.randperm(len(AA[1][0]),generator=rng)[:768];li=T.randperm(len(AA[0][0]),generator=rng)[:192]
 a=data_at(bank,1,si);b=data_at(bank,0,li)
 hard=rollout_desc(rows)
 c=native_features(bank,[x[:5] for x in hard]) if hard else None
 wrong=T.tensor([UM[x[5]] for x in hard]) if hard else None
 opt=T.optim.Adam([dict(params=[d],lr=.0003*lr),dict(params=[z],lr=.006*lr)])
 hist=[]
 for i in range(steps):
  if left()<300:break
  j=T.randint(len(si),(96,),generator=rng);k=T.randint(len(li),(64,),generator=rng)
  x=subset(a,j);y=subset(b,k)
  w=x[8]*ROLE[si[j]]*(1.+.5*x[11].float())
  ls=loss_rows(x,d,z,w)+1.2*loss_rows(y,d,z)
  # Contrast correct same-slot binding against a different prompt's real CORE
  # outputs. Don't train a standalone HEAD or permit bias-only answers.
  sw,p=shuffle(x,rng);cx,mx=ce_margin(x,d,z);cw,mw=ce_margin(sw,d,z)
  diff=x[7]!=x[7][p]
  if diff.any():ls+=.12*F.softplus(.5+cx[diff]-cw[diff].detach()).mean()
  if c is not None:
   j=T.randint(len(hard),(32,),generator=rng);v=subset(c,j);log,lse,_=logits(v,d,z);good=log.gather(1,v[7][:,None])[:,0];bad=log.gather(1,wrong[j,None])[:,0]
   ls+=.8*((lse-good)+.35*F.softplus(1+bad-good)).mean()
  ls+=.001*((d-d0).square().mean()+(z-z0).square().mean())
  opt.zero_grad();ls.backward();T.nn.utils.clip_grad_norm_([d,z],3.);opt.step()
  hist.append(float(ls.detach()))
 raw=head_bytes(d,z);return raw,dict(steps=len(hist),start_loss=hist[0] if hist else None,last_loss=hist[-1] if hist else None,rollout_divergences=len(hard),sampled_school=len(si),sampled_legacy=len(li),lr_scale=lr)
def core_trial(bank,head,rows,round_no,budget):
 # Native verified shadow from frozen L1-L6 state; update existing six L8
 # codebook/scale records only. Current FP16 HEAD participates in gradients.
 d,z=load_head(head);net=sfl.net_at(bank);net.head=[(T.tensor(IDS),d[k].float(),z[k,:,:64].float(),z[k,:,64].float()) for k in (0,1)]
 rng=np.random.default_rng(20261212+round_no)
 hard=rollout_desc(rows,32)
 items=[(x[0],x[1],x[2],x[5]) for x in hard[:16]]
 for i in rng.choice(len(PLAN),12,replace=False):
  _,p,g,_,_=PLAN[int(i)];j=int(rng.integers(len(g)));items.append((tuple(p+g[:j]),0,g[j],None))
 assert items
 ps=[list(x[0]) for x in items]
 ta,_=native(M,R/"BANK.c3pk",ps,"tail7");nr=native_read(bank,ps,head)
 grad=np.zeros(N);err=0.
 for (p,s,y,bad),(_,v),(_,nz,_) in zip(items,ta,nr):
  zz=sfl.forward(net,list(p),v)[0];err=max(err,float(np.max(np.abs(zz.detach().numpy()-nz))))
  assert err<.003 and np.array_equal(zz.detach().numpy().argmax(-1),nz.argmax(-1)),("joint native parity",err)
  q=zz[s];r=nz[s].copy();r[y]=-np.inf;bad=int(r.argmax()) if bad is None else bad
  loss=q.logsumexp(0)-q[y]+.35*F.softplus(1+q[bad]-q[y])
  grad+=net.vector_grad(loss)
 grad/=len(items);base=bank.read_bytes();cur=T.cat([x.detach().reshape(-1).double() for x in net.params]).numpy()
 offsets=[];delta=[]
 for i in net.mids:
  c,s,code,shape,unit,dc,ds=net.train[i];a,b,e=net.rec[i][4:]
  for start,origin,coord,u,physical in [(a,c,dc,unit,base[a:b]),(b,s,ds,None,base[b:e])]:
   raw=np.frombuffer(physical,"<f2");orig=origin.numpy().flatten().astype("f8");qq=coord.detach().numpy().flatten().astype("f8")
   offsets.extend(range(start,start+2*len(raw),2));vals=[]
   for sign in (-1,1):
    v=np.nextafter(raw,np.float16(sign*np.inf),dtype=np.float16).astype("f8")
    vals.append(((v-orig)/u if u is not None else np.log(v/orig))-qq)
   delta.extend(np.stack(vals,1))
 D=np.array(delta);assert D.shape==(N,2) and len(cur)==N and np.isfinite(D).all()
 step=(grad[:,None]*D).argmin(1);ds=D[np.arange(N),step];cost=grad*ds
 take=[int(j) for j in np.argsort(cost)[:budget] if cost[j]<0];buf=bytearray(base)
 for j in take:
  off=offsets[j];v=np.frombuffer(base[off:off+2],"<f2")[0];buf[off:off+2]=np.nextafter(v,np.float16(-np.inf if step[j]==0 else np.inf),dtype=np.float16).tobytes()
 assert len(buf)==len(base)
 return bytes(buf),dict(changed_coordinates=len(take),budget=budget,gradient_rows=len(items),native_parity_error=err,estimated_delta=float(cost[take].sum()))
def legacy_probe(bank,head):
 # Fixed aggregate replay screen, not a historical per-token veto.
 ix=T.randperm(len(AA[0][0]),generator=T.Generator().manual_seed(931))[:192]
 a=data_at(bank,0,ix);d,z=load_head(head)
 with T.no_grad():
  c,m=ce_margin(a,d,z);return dict(rows=len(ix),ce=float((c*a[8]).sum()/a[8].sum()),correct=int((m>0).sum()))
def eval_batches(bank,head,out,batches,minleft):
 for b in batches:
  if left()<minleft:return False
  generation(bank,head,out,b)
 return True
def checkpoint(src,rec):
 # Atomic selected-pair directory; never replace the immutable seed artifacts.
 dest=Q/"selected";tmp=Q/"selected-next"
 if tmp.exists():shutil.rmtree(tmp)
 shutil.copytree(src,tmp)
 save(tmp/"SELECTION.json",rec)
 old=Q/"selected-prev"
 if old.exists():shutil.rmtree(old)
 if dest.exists():dest.rename(old)
 tmp.rename(dest)
 if old.exists():shutil.rmtree(old)
 return dest
def main():
 assert_inputs()
 src=Q/"initial";src.mkdir(exist_ok=True)
 atomic(src/"BANK.c3pk",A4.read_bytes());atomic(src/"HEAD", (S/"HEAD").read_bytes());shutil.copytree(S/"generation",src/"generation",dirs_exist_ok=True)
 baseline=rows_at(src/"generation");assert len(baseline)==568
 bm=measure(baseline);assert bm["first"]==304 and bm["exact"]==16
 # Verify actual physical model parity by reproducing two fixed native batches.
 assert eval_batches(src/"BANK.c3pk",src/"HEAD",src/"reproduced",[0,35],100)
 for k,r in rows_at(src/"reproduced").items():assert r["tokens"]==baseline[k]["tokens"]
 core0=core_dependence(src/"BANK.c3pk",src/"HEAD");leg0=legacy_probe(src/"BANK.c3pk",src/"HEAD")
 prepared=read(O/"PREPARED.json");bpp=prepared["all_weight_bpp_per_133693440_core_parameters"];assert bpp<=.7
 rec=dict(bank_sha=S4,head_sha=SEED,metrics=bm,causal=core0,legacy=leg0,round=0)
 selected=checkpoint(src,rec);report=dict(status="running",seed_head=SEED,seed_bank=S4,train_only=True,production_promotion=False,physical_weight_bpp=bpp,historical_accounting_bpp=prepared["bank_denominator_accounting"],initial=rec,selected=rec,rounds=[],limitations="TRAIN structured tasks only; native greedy both modes. Physical CORE changes confined to existing six L8 down codebooks/scales. No independent semantic generalization or production approval. Aggregate legacy screen, not complete historical guard during candidate selection.")
 save(Q/"REPORT.json",report)
 print("PRIMARY_INITIAL",json.dumps(rec),flush=True)
 for rnd in range(1,10000):
  if left()<900:break
  tick=time.time();old=rows_at(selected/"generation");assert len(old)==568
  bank=selected/"BANK.c3pk";head=selected/"HEAD";rec=read(selected/"SELECTION.json")
  cand=Q/"trial";shutil.rmtree(cand,ignore_errors=True);cand.mkdir()
  # One candidate each round. Alternate HEAD refinement and true joint CORE+HEAD.
  # Keep a CORE-only round every fourth round to test contribution.
  do_core=rnd%3!=1;do_head=rnd%4!=0 or not do_core
  a=dict(round=rnd,parent_bank=digest(bank),parent_head=digest(head),core_train=do_core,head_train=do_head)
  if do_core:
   raw,cinfo=core_trial(bank,head,old,rnd,[32,128,64,256][rnd%4]);a["core"]=cinfo
  else:raw=bank.read_bytes()
  atomic(cand/"BANK.c3pk",raw);cb=cand/"BANK.c3pk"
  if do_head:
   raw,hi=train_head(cb,head,old,rnd,24+(rnd%3)*12,[.4,.7,1.,1.4][rnd%4]);a["head"]=hi
  else:raw=head.read_bytes()
  atomic(cand/"HEAD",raw);ch=cand/"HEAD"
  assert cb.stat().st_size==bank.stat().st_size and ch.stat().st_size==head.stat().st_size
  a.update(bank_sha=digest(cb),head_sha=digest(ch),accepted=False)
  if (a["bank_sha"],a["head_sha"])==(a["parent_bank"],a["parent_head"]):a["reason"]="no_physical_change"
  elif eval_batches(cb,ch,cand/"generation",SCREEN,700):
   screen=rows_at(cand/"generation");cmp=compare(screen,old);a["screen"]=cmp
   # Only spend full native pass on promising candidates; every 5th round
   # allows a full check despite neutral screen to reduce screen overfit.
   if cmp["lost_exact"]==0 and (cmp["rank_gain"] or rnd%5==0) and left()>650:
    ca=core_dependence(cb,ch);le=legacy_probe(cb,ch);a.update(causal=ca,legacy=le)
    # Retain signal dependence and aggregate legacy capabilities.
    causal_ok=ca["gap"]>=max(1.,.75*rec["causal"]["gap"]) and ca["ce_gap"]>0
    legacy_ok=le["correct"]>=min(leg0["correct"],rec["legacy"]["correct"])-5 and le["ce"]<=max(leg0["ce"],rec["legacy"]["ce"])+.15
    a.update(causal_ok=causal_ok,legacy_ok=legacy_ok)
    if causal_ok and legacy_ok and eval_batches(cb,ch,cand/"generation",[b for b in range(71) if b not in SCREEN],260):
     new=rows_at(cand/"generation");cmp=compare(new,old);a["full"]=cmp
     # Protect completed answers, improve actual words/sentences or later rank
     # tie-breaks. UTF8 aggregate and special-token count cannot deteriorate.
     if len(new)==568 and cmp["rank_gain"] and not cmp["lost_exact"] and cmp["new"]["utf8"]>=cmp["old"]["utf8"] and cmp["new"]["special"]<=cmp["old"]["special"]:
      nxt=dict(bank_sha=a["bank_sha"],head_sha=a["head_sha"],metrics=cmp["new"],causal=ca,legacy=le,round=rnd)
      selected=checkpoint(cand,nxt);report["selected"]=nxt;a["accepted"]=True
     else:a["reason"]="full_free_generation_gate"
    else:a["reason"]="causal_or_legacy_or_budget_gate"
   else:a["reason"]="screen_gate"
  else:a["reason"]="budget"
  a["seconds"]=time.time()-tick;report["rounds"].append(a);report["remaining_seconds"]=max(0,int(left()));save(Q/"REPORT.json",report)
  print("PRIMARY_ROUND",json.dumps({k:v for k,v in a.items() if k not in ("screen","full")}),flush=True)
  if a.get("full"):print("PRIMARY_FULL",json.dumps(a["full"]),flush=True)
 # Final native teacher-forced full audit is diagnostic, not a new token veto.
 # Preserve the selected weights and paired raw output before spending time here.
 bank=selected/"BANK.c3pk";head=selected/"HEAD";out=Q/"native_audit";out.mkdir(exist_ok=True)
 for k in (0,1):
  ps,ts,by,order=groups(k);rr=[]
  for start in range(0,len(ps),48):
   if left()<55:break
   ix=order[start:start+48];v=native_read(bank,[ps[i] for i in ix],head)
   for i,(_,z,_) in zip(ix,v):
    for j in by[i]:
     _,s,y,w=ts[j];ce,ma=score(z[s],y);rr.append([j,w,ce,ma])
   save(out/f"{k}.json",dict(bank_sha=digest(bank),head_sha=digest(head),rows=rr))
  if rr:
   a=np.array(rr);report.setdefault("final_native_audit",{})[str(k)]=dict(rows=len(rr),full=len(rr)==len(ts),correct=int((a[:,3]>0).sum()),ce=float(np.average(a[:,2],weights=a[:,1])))
  save(Q/"REPORT.json",report)
 report["status"]="complete";report["accepted_count"]=sum(x["accepted"] for x in report["rounds"]);report["final_examples"]=[dict(prompt=r["prompt"],reference=r["reference"],text=r["text"],mode=r["mode"]) for r in list(rows_at(selected/"generation").values())[:24]]
 save(Q/"REPORT.json",report);print("PRIMARY_RESULT",json.dumps({k:report.get(k) for k in ("status","initial","selected","accepted_count","final_native_audit","physical_weight_bpp")},ensure_ascii=False),flush=True)
 assert_inputs();assert digest(S/"HEAD")==SEED and digest(A4)==S4
if __name__=="__main__":main()
