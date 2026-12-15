"""Primary FP16 word curriculum. Same physical pair, no new architecture.
One sequential lineage. Whole-word grouped objectives, conservative updates,
native greedy sequence and parallel tests. TRAIN only; no external model.
"""
from primary_language_worker import *
import primary_language_worker as p0
import math,collections
Q=O/"primary_words";Q.mkdir(exist_ok=True)
REQUEST=read(ROOT/"research/calibri3/runner/PRIMARY_WORDS_REQUEST.json")
assert REQUEST["seed_head"]==SEED and REQUEST["bank"]==S4 and REQUEST["budget_minutes"]==240
assert REQUEST["train_only"] and not REQUEST["production_promotion"]
assert digest(S/"HEAD")==SEED and digest(A4)==S4
# Each group contains every actual gold token belonging to one word. Parallel
# groups use actual slot1 prefix; they are not simulated sequential targets.
MAP={}
for i,(p,s,y,w,first) in enumerate(DES[1]):MAP.setdefault((p,s,y),i)
GROUPS={k:[] for k in ("subject","action","object","sentence","class")}
LOOK={k:set() for k in GROUPS}
for i,p,g,prompt,cap in PLAN:
 raw=DEC(g,True);words=list(re.finditer(rb"[^\s.]+",raw))
 assert len(words) in (1,3),(i,raw)
 spans=[];off=0
 for j,y in enumerate(g):
  b=DEC([y],True);spans.append((off,off+len(b)));off+=len(b)
 assert off==len(raw)
 for mode in ("sequential","parallel"):
  ix=[];keys=[]
  for j,y in enumerate(g):
   slot=j%2 if mode=="parallel" else 0
   key=(tuple(p+g[:j-slot]),slot,y);assert key in MAP,(i,j,mode)
   ix.append(MAP[key]);keys.append(key)
  def add(k,jj):
   a=[ix[j] for j in jj];assert a
   GROUPS[k].append(dict(index=i,mode=mode,ix=a))
   LOOK[k].update(keys[j] for j in jj)
  if len(words)==1:add("class",list(range(len(g))))
  else:
   for k,m in zip(("subject","action","object"),words):
    jj=[j for j,(a,b) in enumerate(spans) if a<m.end() and b>m.start()]
    add(k,jj)
   add("sentence",list(range(len(g))))
assert all(len(GROUPS[k])==528 for k in ("subject","action","object","sentence")) and len(GROUPS["class"])==40
def current_phase(m):
 for k in ("subject","action","object"):
  if m[k]<math.ceil(.95*m["sentences"]):return k
 return "sentence"
def phasekey(m,phase):
 return (m["complete_sentences"],m[phase] if phase!="sentence" else m["complete_sentences"],m["correct_role_words"],m["ordered"],m["exact"],m["utf8"],-m["repeat"],m["first"])
def phase_gain(a,b,phase):
 # A real word or complete sentence must improve. Do not select by first
 # subword or CE alone. Preserve finished answers and prior phase skills.
 if a["complete_sentences"]>b["complete_sentences"]:return True
 if phase=="sentence":return False
 return a[phase]>b[phase] and a["complete_sentences"]>=b["complete_sentences"]
def word_errors(rows,phase,limit):
 errors=rollout_desc(rows,568)
 return [r for r in errors if (r[0],r[1],r[2]) in LOOK[phase]][:limit]
def make_groups(groups):
 # Map global cached target indices to a compact unique feature table.
 ids=list(dict.fromkeys(i for g in groups for i in g["ix"]))
 pos={i:j for j,i in enumerate(ids)}
 maxlen=max(len(g["ix"]) for g in groups)
 ix=np.zeros((len(groups),maxlen),np.int64);mask=np.zeros_like(ix,dtype=bool)
 for j,g in enumerate(groups):
  n=len(g["ix"]);ix[j,:n]=[pos[i] for i in g["ix"]];mask[j,:n]=True
 return ids,T.tensor(ix),T.tensor(mask)
def grouped(a,ix,mask,d,z):
 # Every token must be correct for a completed word; a strong first
 # token cannot cancel a wrong final token. Smooth worst-margin penalty.
 c,m=ce_margin(subset(a,ix.flatten()),d,z);c=c.reshape(ix.shape);m=m.reshape(ix.shape)
 mean=(c*mask).sum(1)/mask.sum(1)
 worst=(-m).masked_fill(~mask,-1e9).logsumexp(1)
 # logsumexp normalized by length, plus explicit per-word CE.
 hard=F.softplus(1.+worst-mask.sum(1).float().log())
 return (mean+.55*hard).mean()
def proxy(a,ix,mask,d,z):
 with T.no_grad():
  c,m=ce_margin(subset(a,ix.flatten()),d,z);c=c.reshape(ix.shape);m=m.reshape(ix.shape)
  return dict(complete=int(((m>0)|~mask).all(1).sum()),groups=len(ix),worst_margin=float(m.masked_fill(~mask,1e9).min(1).values.mean()),ce=float((c*mask).sum()/mask.sum()))
def word_training(bank,head,rows,phase,rnd,lr):
 d0,z0=load_head(head);d=d0.clone().requires_grad_();z=z0.clone().requires_grad_()
 rng=np.random.default_rng(20261212+rnd);tg=T.Generator().manual_seed(7401+rnd)
 # Focus on incorrectly generated words, but retain some already learned
 # examples, all classification groups and replay of the other roles.
 focus=GROUPS[phase];known=[]
 for g in focus:
  r=rows[(g["index"],g["mode"])]
  a=re.findall(r"[а-яё]+",r["reference"].casefold());b=re.findall(r"[а-яё]+",r["text"].casefold()) if r["utf8_strict"] else []
  k=("subject","action","object").index(phase) if phase!="sentence" else -1
  ok=(r["exact_tokens"] if k<0 else (bool(b and b[0]==a[0]) if k==0 else a[k] in b))
  known.append(bool(ok))
 fail=np.where(~np.array(known))[0];good=np.where(known)[0]
 def pick(g,ids,n):
  if not len(ids):return []
  return [g[int(i)] for i in rng.choice(ids,min(n,len(ids)),replace=False)]
 # Changed bank requires freshly recomputed native features; use a smaller
 # batch of groups rather than reusing the wrong AD4 activations.
 n=56 if digest(bank)==S4 else 32
 fg=pick(focus,fail,n)+pick(focus,good,16)
 if not fg:fg=pick(focus,np.arange(len(focus)),n)
 cg=GROUPS["class"] # preserve existing complete classification behavior
 others=[g for k in ("subject","action","object") if k!=phase for g in GROUPS[k]]
 rg=pick(others,np.arange(len(others)),32 if digest(bank)==S4 else 16)
 allg=fg+cg+rg
 ids,ix,mask=make_groups(allg);a=data_at(bank,1,ids)
 f=len(fg);c=len(cg);r=len(rg)
 li=rng.choice(len(DES[0]),128 if digest(bank)==S4 else 64,replace=False);legacy=data_at(bank,0,li)
 hard=word_errors(rows,phase,32)
 hdata=native_features(bank,[x[:5] for x in hard]) if hard else None
 wrong=T.tensor([UM[x[5]] for x in hard]) if hard else None
 oldp=proxy(a,ix[:f],mask[:f],d0,z0);oldc=proxy(a,ix[f:f+c],mask[f:f+c],d0,z0)
 # Small actual FP16 updates, avoid the previous aggressive Adam steps.
 opt=T.optim.Adam([dict(params=[d],lr=.00008*lr),dict(params=[z],lr=.0007*lr)])
 hist=[]
 for step in range(12+(rnd%3)*6):
  if left()<500:break
  j=T.randint(f,(12,),generator=tg);k=f+T.randint(c,(10,),generator=tg);l=f+c+T.randint(r,(8,),generator=tg)
  loss=grouped(a,ix[j],mask[j],d,z)+.9*grouped(a,ix[k],mask[k],d,z)+.4*grouped(a,ix[l],mask[l],d,z)
  loss+=.9*loss_rows(subset(legacy,T.randint(len(li),(48,),generator=tg)),d,z)
  # Maintain positive margins for every token of currently mastered
  # classification answers. No absolute historical per-token veto.
  kk=ix[k].flatten();ca=subset(a,kk)
  with T.no_grad():_,pm=ce_margin(ca,d0,z0)
  _,cm=ce_margin(ca,d,z);keep=(pm>0)&mask[k].flatten()
  if keep.any():loss+=.5*F.relu(T.minimum(pm[keep],T.full_like(pm[keep],.5))-cm[keep]).mean()
  # Train the actual first divergence inside the focused word (same prefix).
  if hdata is not None:
   j=T.randint(len(hard),(16,),generator=tg);v=subset(hdata,j)
   logits0,lse,_=logits(v,d,z);gy=logits0.gather(1,v[7][:,None])[:,0];by=logits0.gather(1,wrong[j,None])[:,0]
   loss+=.65*((lse-gy)+.45*F.softplus(1+by-gy)).mean()
  # Contrasting real and mismatched CORE signals, no standalone HEAD training.
  v=subset(a,ix[T.randint(f,(8,),generator=tg)].flatten());sw,perm=shuffle(v,tg)
  cc,_=ce_margin(v,d,z);cw,_=ce_margin(sw,d,z);valid=v[7]!=v[7][perm]
  if valid.any():loss+=.10*F.softplus(.5+cc[valid]-cw[valid].detach()).mean()
  loss+=.005*((d-d0).square().mean()+(z-z0).square().mean())
  opt.zero_grad();loss.backward();T.nn.utils.clip_grad_norm_([d,z],2.);opt.step()
  hist.append(float(loss.detach()))
 # One line search within the same gradient trajectory; evaluate physical
 # FP16 coefficients, do not export multiple competing branches.
 options=[]
 for alpha in (1.,.5,.25,.125):
  raw=head_bytes(d0+alpha*(d-d0),z0+alpha*(z-z0))
  hh=parse_head(raw);dd=T.tensor(np.stack([v[1] for v in hh]));zz=T.tensor(np.stack([v[2] for v in hh]))
  pp=proxy(a,ix[:f],mask[:f],dd,zz);pc=proxy(a,ix[f:f+c],mask[f:f+c],dd,zz)
  # Whole-word proxy is only a screening signal. Actual generation decides.
  key=(pc["complete"]>=oldc["complete"],pp["complete"],pp["worst_margin"],-pp["ce"],pc["complete"],-pc["ce"])
  options.append((key,alpha,raw,pp,pc))
 best=max(options,key=lambda x:x[0])
 return best[2],dict(steps=len(hist),focus_groups=f,classification_groups=c,replay_groups=r,unique_targets=len(ids),rollout_errors=len(hard),phase=phase,lr_scale=lr,alpha=best[1],before_word_proxy=oldp,after_word_proxy=best[3],before_class_proxy=oldc,after_class_proxy=best[4],start_loss=hist[0] if hist else None,last_loss=hist[-1] if hist else None)
def targeted_core(bank,head,rows,round_no,budget,phase):
 # Native verified shadow from frozen L1-L6 state; update existing six L8
 # codebook/scale records only. Current FP16 HEAD participates in gradients.
 d,z=load_head(head);net=sfl.net_at(bank);net.head=[(T.tensor(IDS),d[k].float(),z[k,:,:64].float(),z[k,:,64].float()) for k in (0,1)]
 rng=np.random.default_rng(20261212+round_no)
 hard=word_errors(rows,phase,24)
 items=[(x[0],x[1],x[2],x[5]) for x in hard[:12]]
 pool=GROUPS[phase]
 for i in rng.choice(len(pool),16,replace=False):
  g=pool[int(i)];j=int(g["ix"][-1] if rng.random()<.65 else rng.choice(g["ix"]))
  p,s,y,_,_=DES[1][j];items.append((p,s,y,None))
 for i in rng.choice(len(GROUPS["class"]),4,replace=False):
  g=GROUPS["class"][int(i)];p,s,y,_,_=DES[1][int(rng.choice(g["ix"]))];items.append((p,s,y,None))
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

def checkpoint_words(src,rec):
 dest=Q/"selected";tmp=Q/"selected-next";prev=Q/"selected-prev"
 shutil.rmtree(tmp,ignore_errors=True);shutil.copytree(src,tmp);save(tmp/"SELECTION.json",rec)
 shutil.rmtree(prev,ignore_errors=True)
 if dest.exists():dest.rename(prev)
 tmp.rename(dest);shutil.rmtree(prev,ignore_errors=True)
 return dest
def main():
 assert_inputs()
 src=Q/"initial";src.mkdir(exist_ok=True)
 atomic(src/"BANK.c3pk",A4.read_bytes());atomic(src/"HEAD",(S/"HEAD").read_bytes());shutil.copytree(S/"generation",src/"generation",dirs_exist_ok=True)
 baseline=rows_at(src/"generation");assert len(baseline)==568
 bm=measure(baseline);assert bm["first"]==304 and bm["exact"]==16 and bm["subject"]==54
 # Same native control as preceding successful reproduction; no stale metrics.
 assert eval_batches(src/"BANK.c3pk",src/"HEAD",src/"reproduced",[0,35],100)
 for k,r in rows_at(src/"reproduced").items():assert r["tokens"]==baseline[k]["tokens"]
 core0=core_dependence(src/"BANK.c3pk",src/"HEAD");leg0=legacy_probe(src/"BANK.c3pk",src/"HEAD")
 prepared=read(O/"PREPARED.json");bpp=prepared["all_weight_bpp_per_133693440_core_parameters"];assert bpp<=.7
 rec=dict(bank_sha=S4,head_sha=SEED,metrics=bm,causal=core0,legacy=leg0,round=0,phase=current_phase(bm))
 selected=checkpoint_words(src,rec)
 # Include every batch containing a mastered answer and a balanced diverse
 # fixed screen. Full 568-row generation decides every accepted transition.
 screen=sorted(set(SCREEN)|{j//4 for j,g in enumerate(PLAN) if any(baseline[(g[0],k)]["exact_tokens"] for k in ("sequential","parallel"))})
 report=dict(status="running",seed_head=SEED,seed_bank=S4,source_previous_run=48941635089,source_previous_artifact=16610983727,train_only=True,production_promotion=False,physical_weight_bpp=bpp,historical_accounting_bpp=prepared["bank_denominator_accounting"],initial=rec,selected=rec,rounds=[],screen_batches=screen,group_counts={k:len(v) for k,v in GROUPS.items()},limitations="Structured existing TRAIN only; word grouping uses gold prefixes; actual free generation gates. 95% whole-word /90% sentence targets not guaranteed. CORE updates six existing L8 records. No new architecture, no independent generalization or production approval.")
 save(Q/"REPORT.json",report);print("WORDS_INITIAL",json.dumps(rec),flush=True)
 for rnd in range(1,10000):
  if left()<850:break
  tick=time.time();old=rows_at(selected/"generation");assert len(old)==568
  bank=selected/"BANK.c3pk";head=selected/"HEAD";rec=read(selected/"SELECTION.json");phase=current_phase(rec["metrics"])
  if phase=="sentence" and rec["metrics"]["complete_sentences"]>=math.ceil(.90*rec["metrics"]["sentences"]):break
  cand=Q/"trial";shutil.rmtree(cand,ignore_errors=True);cand.mkdir()
  # 2 HEAD-focused proposals, then one joint, then one CORE-only, sequentially.
  do_core=rnd%4 in (3,0);do_head=rnd%4!=0
  a=dict(round=rnd,phase=phase,parent_bank=digest(bank),parent_head=digest(head),core_train=do_core,head_train=do_head,accepted=False)
  if do_core:
   raw,cinfo=targeted_core(bank,head,old,rnd,[64,128,256,384][(rnd//4)%4],phase);a["core"]=cinfo
  else:raw=bank.read_bytes()
  atomic(cand/"BANK.c3pk",raw);cb=cand/"BANK.c3pk"
  if do_head:
   raw,hi=word_training(cb,head,old,phase,rnd,[.35,.65,1.,1.5,2.][rnd%5]);a["head"]=hi
  else:raw=head.read_bytes()
  atomic(cand/"HEAD",raw);ch=cand/"HEAD"
  assert cb.stat().st_size==bank.stat().st_size and ch.stat().st_size==head.stat().st_size
  a.update(bank_sha=digest(cb),head_sha=digest(ch))
  if (a["bank_sha"],a["head_sha"])==(a["parent_bank"],a["parent_head"]):a["reason"]="no_physical_change"
  elif eval_batches(cb,ch,cand/"generation",screen,600):
   scr=rows_at(cand/"generation");cmp=compare(scr,old);a["screen"]=cmp
   if not cmp["lost_exact"] and (phase_gain(cmp["new"],cmp["old"],phase) or (rnd%5==0 and phasekey(cmp["new"],phase)>=phasekey(cmp["old"],phase))) and left()>550:
    ca=core_dependence(cb,ch);le=legacy_probe(cb,ch);a.update(causal=ca,legacy=le)
    causal_ok=ca["gap"]>=max(1.,.75*rec["causal"]["gap"],.75*core0["gap"]) and ca["ce_gap"]>0
    legacy_ok=le["correct"]>=min(leg0["correct"],rec["legacy"]["correct"])-5 and le["ce"]<=max(leg0["ce"],rec["legacy"]["ce"])+.15
    a.update(causal_ok=causal_ok,legacy_ok=legacy_ok)
    if causal_ok and legacy_ok and eval_batches(cb,ch,cand/"generation",[b for b in range(71) if b not in screen],220):
     new=rows_at(cand/"generation");cmp=compare(new,old);a["full"]=cmp
     m,n=cmp["new"],cmp["old"];roles=("subject","action","object")
     preserve=all(m[k]>=n[k] if n[k]>=math.ceil(.95*n["sentences"]) else m[k]>=n[k]-max(3,math.ceil(.05*n[k])) for k in roles if k!=phase)
     if len(new)==568 and phase_gain(m,n,phase) and preserve and not cmp["lost_exact"] and m["utf8"]>=n["utf8"] and m["special"]<=n["special"] and m["repeat"]<=n["repeat"]+5:
      nxt=dict(bank_sha=a["bank_sha"],head_sha=a["head_sha"],metrics=m,causal=ca,legacy=le,round=rnd,phase=current_phase(m))
      selected=checkpoint_words(cand,nxt);report["selected"]=nxt;a["accepted"]=True
     else:a["reason"]="whole_word_full_generation_gate"
    else:a["reason"]="causal_legacy_or_budget_gate"
   else:a["reason"]="whole_word_screen_gate"
  else:a["reason"]="budget"
  a["seconds"]=time.time()-tick;report["rounds"].append(a);report["remaining_seconds"]=max(0,int(left()));save(Q/"REPORT.json",report)
  print("WORDS_ROUND",json.dumps({k:v for k,v in a.items() if k not in ("screen","full")}),flush=True)
  if a.get("screen"):print("WORDS_SCREEN",rnd,json.dumps(a["screen"]),flush=True)
  if a.get("full"):print("WORDS_FULL",rnd,json.dumps(a["full"]),flush=True)
 # Final native full token audit and real examples. Keep chosen pair even
 # if time prevents complete audit. No promotion or active-pointer mutation.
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
 report["status"]="complete";report["accepted_count"]=sum(x["accepted"] for x in report["rounds"])
 final=rows_at(selected/"generation");report["examples"]=[dict(prompt=r["prompt"],reference=r["reference"],before=baseline[k]["text"],after=r["text"],mode=r["mode"]) for k,r in final.items() if r["tokens"]!=baseline[k]["tokens"]][:40]
 save(Q/"REPORT.json",report);print("WORDS_RESULT",json.dumps({k:report.get(k) for k in ("status","initial","selected","accepted_count","final_native_audit","physical_weight_bpp","examples")},ensure_ascii=False),flush=True)
 assert_inputs();assert digest(S/"HEAD")==SEED and digest(A4)==S4
if __name__=="__main__":main()
