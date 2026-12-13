"""Reproduce the exact rejected round 8, then calibrate its physical HEAD.
No production promotion. The original, reproduced and repaired checkpoints
are retained separately. Actual native 568-row generation is the authority.
"""
from head128_joint_worker import *
import codecs,collections
Q=O/"round8_calibrate";Q.mkdir(exist_ok=True)
SAVED8=O/"round8_saved"
REQ8=read(ROOT/"research/calibri3/runner/ROUND8_CALIBRATE_REQUEST.json")
assert REQ8["budget_minutes"]==120 and REQ8["train_only"] and not REQ8["production_promotion"]
assert digest(SRC/"BANK.c3pk")==REQ8["parent_bank"] and digest(SRC/"HEAD")==REQ8["parent_head"]
BY={x[0]:x for x in PLAN};ROLE=("subject","action","object")
def roles(r):
 a=re.findall(r"[а-яё]+",r["reference"].casefold());b=re.findall(r"[а-яё]+",r["text"].casefold()) if r["utf8_strict"] else []
 if len(a)!=3:return (False,False,False)
 return (bool(b and b[0]==a[0]),a[1] in b,a[2] in b)
def paired_detail(rows,base):
 utf=[k for k,r in rows.items() if base[k]["utf8_strict"] and not r["utf8_strict"]]
 rep=[k for k,r in rows.items() if r["repeat_bigram_excess"]>base[k]["repeat_bigram_excess"]]
 newrep=[k for k,r in rows.items() if r["repeat_bigram_excess"]>0 and not base[k]["repeat_bigram_excess"]]
 gains=[];losses=[]
 for k,r in rows.items():
  for j,(a,b) in enumerate(zip(roles(base[k]),roles(r))):
   if b and not a:gains.append((*k,ROLE[j]))
   if a and not b:losses.append((*k,ROLE[j]))
 return dict(utf8_lost=[list(k) for k in utf],repeat_worsened=[list(k) for k in rep],new_repeat=[list(k) for k in newrep],role_gains=gains,role_losses=losses,
 examples=[dict(index=k[0],mode=k[1],reference=rows[k]["reference"],before=base[k]["text"],after=rows[k]["text"],before_hex=base[k]["raw_hex"],after_hex=rows[k]["raw_hex"],repeat_before=base[k]["repeat_bigram_excess"],repeat_after=rows[k]["repeat_bigram_excess"]) for k in sorted(set(utf+rep))])
def features(bank,desc):
 a=[]
 for i in range(0,len(desc),96):
  if left()<550:raise RuntimeError("insufficient budget for feature construction")
  a.append(native_features(bank,desc[i:i+96]))
 return tuple(T.cat([x[j] for x in a]) for j in range(len(a[0])))
def actual_negative(rows,keys):
 # On-policy prefix, not a teacher-forced label after a wrong prefix.
 # Penalize only observed repeated bigrams or illegal UTF-8 transitions.
 # Do not impose a decoding-time mask; learn from the actual errors.
 result=[];seen=set();coverage=collections.Counter()
 for k in sorted(keys):
  r=rows[k];_,p,g,_,_=BY[k[0]];ids=list(r["tokens"])
  gold=collections.Counter(zip(g,g[1:]));counts=collections.Counter()
  dec=codecs.getincrementaldecoder("utf-8")("strict");invalid=False
  for j,y in enumerate(ids):
   why=[]
   if j:
    pair=(ids[j-1],y);counts[pair]+=1
    if counts[pair]>max(1,gold[pair]) and y>=17:why.append("repeat")
   if not invalid:
    try:
     if y>=17:dec.decode(DEC([y],True),final=False)
     elif y==2:dec.decode(b"",final=True)
     if j==len(ids)-1 and y>=17:dec.decode(b"",final=True)
    except UnicodeDecodeError:
     why.append("utf8");invalid=True
   if not why:continue
   slot=j%2 if k[1]=="parallel" else 0
   pp=tuple(p+ids[:j-slot])
   if y not in UM or any(v not in UM for v in pp):
    coverage["outside_compact_vocab"]+=1;continue
   if (pp,slot,y) in seen:continue
   seen.add((pp,slot,y))
   # The y field is used only as the NEGATIVE id in the loss below.
   result.append((pp,slot,y,1.,False))
   for w in why:coverage[w]+=1
 return result,dict(coverage)
def group_ids(keys,k):
 return [g for g in GROUPS[k] if (g["index"],g["mode"]) in keys]
def table(aa,gg):
 if not gg:return None
 return hw.get_group_table(aa,gg)
def pick(tab,n,rng):
 a,ix,mask=tab;j=T.randint(len(ix),(n,),generator=rng)
 return a,ix[j],mask[j]
def grouped_loss(tab,n,rng,d,z):
 a,ix,mask=pick(tab,n,rng);return hw.group_loss(a,ix,mask,d,z)
def calibration(bank,head,rows,baseline,reproduced,aa,seed_d,seed_z,rnd):
 rng=T.Generator().manual_seed(20261213+8101*rnd)
 d0,z0=hw.loadw(head);d=d0.clone().requires_grad_();z=z0.clone().requires_grad_()
 detail=paired_detail(rows,baseline)
 focus={tuple(k) for k in detail["utf8_lost"]+detail["repeat_worsened"]}
 focus.update(k for k,r in rows.items() if not r["utf8_strict"] or r["repeat_bigram_excess"]>0)
 gained={(x[0],x[1]) for x in paired_detail(reproduced,baseline)["role_gains"]}
 exact={k for k,r in reproduced.items() if r["exact_tokens"]}
 target=table(aa[1],group_ids(focus,"sentence")+group_ids(focus,"class"))
 assert target is not None
 replay=table(aa[1],sum((group_ids(gained,k) for k in ROLE),[])+group_ids(exact,"class"))
 assert replay is not None
 general={k:table(aa[1],GROUPS[k]) for k in ROLE+("class",)}
 negatives,cov=actual_negative(rows,focus)
 neg=features(bank,negatives) if negatives else None
 # Actual first wrong token on a still-correct gold prefix. Unlike the
 # negative-only rows, these have an unambiguous supervised correction.
 errors=rollout_desc({k:rows[k] for k in focus},128)
 hard=(features(bank,[x[:5] for x in errors]),T.tensor([UM[x[5]] for x in errors])) if errors else None
 ai=sorted({i for g in group_ids(exact,"class") for i in g["ix"]})
 anchor=subset(aa[1],T.tensor(ai));assert len(ai)>0
 with T.no_grad():_,am=hw.cm(anchor,seed_d,seed_z)
 opt=T.optim.Adam([dict(params=[d],lr=.00004*[.35,.65,1.][(rnd-1)%3]),dict(params=[z],lr=.00030*[.35,.65,1.][(rnd-1)%3])])
 # Alternate repair emphasis without changing the generation algorithm.
 nw=[.8,1.4,.4][(rnd-1)%3];hist=[]
 for step in range((24,36,48)[(rnd-1)%3]):
  if left()<650:break
  loss=1.6*grouped_loss(target,16,rng,d,z)+1.4*grouped_loss(replay,20,rng,d,z)
  for k,t in general.items():loss+=.55*grouped_loss(t,8,rng,d,z)
  li=T.randint(len(aa[0][0]),(64,),generator=rng);l=subset(aa[0],li);cc,mm=hw.cm(l,d,z)
  loss+=.8*(cc*l[8]).sum()/l[8].sum()
  if neg is not None:
   a=subset(neg,T.randint(len(neg[0]),(24,),generator=rng))
   v,ls,_=hw.logitsw(a,d,z);bad=v.gather(1,a[7][:,None])[:,0]
   prob=(bad-ls).exp().clamp(max=1.-1e-6)
   # Penalize probability mass on the observed malformed/repeated token.
   loss+=nw*(-T.log1p(-prob)).mean()
  if hard:
   j=T.randint(len(hard[1]),(16,),generator=rng);a=subset(hard[0],j)
   v,ls,_=hw.logitsw(a,d,z);good=v.gather(1,a[7][:,None])[:,0];bad=v.gather(1,hard[1][j,None])[:,0]
   loss+=.8*((ls-good)+.4*F.softplus(1.+bad-good)).mean()
  ac,ma=hw.cm(anchor,d,z);keep=am>0
  if keep.any():loss+=2.*F.relu(T.minimum(am[keep],T.full_like(am[keep],1.))-ma[keep]).mean()
  loss+=.35*ac.mean()
  # Distillation of successful token margins from the actual candidate8
  # protects its new skills without copying malformed generated text.
  a,ix,mask=pick(replay,12,rng);x=subset(a,ix.flatten())
  with T.no_grad():_,pm=hw.cm(x,seed_d,seed_z)
  _,mm=hw.cm(x,d,z);ok=(pm>0)&mask.flatten()
  if ok.any():loss+=.8*F.relu(T.minimum(pm[ok],T.full_like(pm[ok],.7))-mm[ok]).mean()
  loss+=.01*((d-d0).square().mean()+(z-z0).square().mean())
  opt.zero_grad();loss.backward();grad=float(T.nn.utils.clip_grad_norm_([d,z],2.));assert math.isfinite(grad) and grad>0;opt.step()
  hist.append(float(loss.detach()))
 if not hist:return None
 opts=[]
 with T.no_grad():
  for alpha in (1.,.5,.25,.125):
   dd=(d0+alpha*(d-d0)).half().float();zz=(z0+alpha*(z-z0)).half().float()
   _,m=hw.cm(anchor,dd,zz);lost=int(((am>0)&(m<=0)).sum())
   # Fixed probe per candidate, independent of alpha.
   g=T.Generator().manual_seed(1900+rnd);stats=[]
   for t in (target,replay):
    a,ix,mask=pick(t,min(96,len(t[1])),g);c,m=hw.cm(subset(a,ix.flatten()),dd,zz);m=m.reshape(ix.shape);stats.append(int(((m>0)|~mask).all(1).sum()))
   penalty=0.
   if neg is not None:
    v,ls,_=hw.logitsw(neg,dd,zz);penalty=float((v.gather(1,neg[7][:,None])[:,0]-ls).exp().mean())
   key=(-lost,stats[1],stats[0],-penalty)
   opts.append((key,alpha,hw.pack(dd,zz),dict(anchor_lost=lost,repair_complete=stats[0],replay_complete=stats[1],negative_probability=penalty)))
 best=max(opts,key=lambda x:x[0])
 return best[2],dict(steps=len(hist),alpha=best[1],negative_weight=nw,negative_rows=len(negatives),negative_coverage=cov,focus_rows=len(focus),protected_gain_rows=len(gained),gold_corrections=len(errors),proxy=best[3],loss_start=hist[0],loss_end=hist[-1])
def checkpoint_joint(src,rec):
 dest=Q/"selected";tmp=Q/"selected-next";prev=Q/"selected-prev"
 shutil.rmtree(tmp,ignore_errors=True);shutil.copytree(src,tmp);save(tmp/"SELECTION.json",rec)
 shutil.rmtree(prev,ignore_errors=True)
 if dest.exists():dest.rename(prev)
 tmp.rename(dest);shutil.rmtree(prev,ignore_errors=True);return dest
def main():
 assert_inputs()
 base=rows_at(SRC/"generation");bm=measure(base);assert len(base)==568 and bm["correct_role_words"]==186
 initial=Q/"original";shutil.copytree(SRC,initial)
 report=dict(status="verifying",train_only=True,production_promotion=False,request_id=REQ8["request_id"],source_run=49145689036,source_round=8,baseline=bm,physical_weight_bpp=0.6443202598422182,rounds=[],limitations="TRAIN-only. Resume functionally reproduced round8, not original bitwise-identical weights. Both restored physical hashes checked. HEAD128 only, fixed reproduced CORE. Actual negative transitions and whole-word supervised repair. No inference-time constraints or production promotion.")
 save(Q/"REPORT.json",report)
 p=Q/"candidate8";shutil.copytree(SAVED8,p)
 assert digest(p/"BANK.c3pk")==REQ8["expected_bank"] and digest(p/"HEAD")==REQ8["expected_head"]
 # Rerun actual native generation from the saved weights, not cached scores.
 stored=rows_at(p/"generation");assert len(stored)==568 and measure(stored)==REQ8["expected_metrics"]
 assert eval_batches(p/"BANK.c3pk",p/"HEAD",p/"recheck",range(71),200)
 rows=rows_at(p/"recheck");m=measure(rows);assert len(rows)==568 and m==REQ8["expected_metrics"]
 assert all(rows[k]["tokens"]==stored[k]["tokens"] for k in stored)
 shutil.rmtree(p/"generation");(p/"recheck").rename(p/"generation")
 detail=paired_detail(rows,base);save(p/"ERRORS.json",detail)
 ca=core_dependence(p/"BANK.c3pk",p/"HEAD");leg=legacy_probe(p/"BANK.c3pk",p/"HEAD")
 rec=dict(bank_sha=digest(p/"BANK.c3pk"),head_sha=digest(p/"HEAD"),metrics=m,causal=ca,legacy=leg,round=8,phase="restored_functional",exact_hash_match=False,stored_hash_verified=True)
 save(p/"SELECTION.json",rec);report["reproduction"]=dict(metrics=m,causal=ca,legacy=leg,detail=detail,stored_hash_verified=True,exact_original_hash_match=False)
 print("ROUND8_RESUME_VERIFIED",json.dumps(rec),flush=True)
 selected=checkpoint_joint(p,rec);report["selected"]=rec;report["status"]="calibrating";save(Q/"REPORT.json",report)
 # Build actual full 5016-target feature tables only after archive verification.
 bank=p/"BANK.c3pk";aa=[features(bank,DES[k]) for k in (0,1)]
 sd,sz=hw.loadw(p/"HEAD");audit=[hw.score_all(t,sd,sz) for t in aa]
 report["candidate8_token_audit"]=audit;save(Q/"REPORT.json",report)
 for rnd in range(1,1000):
  if left()<900:break
  tick=time.time();old=rows_at(selected/"generation");parent=read(selected/"SELECTION.json")
  result=calibration(bank,selected/"HEAD",old,base,rows,aa,sd,sz,rnd)
  if result is None:break
  raw,info=result;trial=Q/f"repair_{rnd:03d}";trial.mkdir();atomic(trial/"HEAD",raw)
  # Export the real physical CORE once, at candidate8 and selected; every
  # repair uses the identical bank SHA, no unnecessary duplicate archives.
  dd,zz=hw.loadw(trial/"HEAD");ev=dict(round=rnd,parent_head=parent["head_sha"],head_sha=digest(trial/"HEAD"),bank_sha=digest(bank),training=info,accepted=False,token_audit=[hw.score_all(t,dd,zz) for t in aa])
  if eval_batches(bank,trial/"HEAD",trial/"generation",range(71),180):
   rr=rows_at(trial/"generation");assert len(rr)==568
   cmp=compare(rr,old);mm=cmp["new"];nn=cmp["old"];ddetail=paired_detail(rr,base);save(trial/"ERRORS.json",ddetail)
   dep=hw.dependence(aa[1],dd,zz)
   ev.update(generation=mm,comparison=cmp,causal=dep,utf8_repaired=len(set(map(tuple,detail["utf8_lost"]))-set(map(tuple,ddetail["utf8_lost"]))),new_repeats_repaired=len(set(map(tuple,detail["new_repeat"]))-set(map(tuple,ddetail["new_repeat"]))))
   # Require progress over candidate8, not restoration of the previous
   # model's perfect guard score. No exact answer may be sacrificed.
   quality_gain=(mm["utf8"]-nn["utf8"])+(nn["repeat"]-mm["repeat"])
   gain=mm["complete_sentences"]>nn["complete_sentences"] or mm["correct_role_words"]>nn["correct_role_words"] or quality_gain>0
   preserve=mm["complete_sentences"]>=m["complete_sentences"] and mm["correct_role_words"]>=m["correct_role_words"] and mm["correct_role_words"]>=nn["correct_role_words"]-1 and not cmp["lost_exact"] and not compare(rr,base)["lost_exact"] and mm["utf8"]>=m["utf8"]-1 and mm["repeat"]<=m["repeat"]+2 and mm["special"]<=m["special"] and all(mm[k]>=m[k]-3 for k in ROLE)
   causal_ok=dep["gap"]>=.90*ca["gap"]
   legacy_ok=ev["token_audit"][0]["correct"]>=audit[0]["correct"]-15 and ev["token_audit"][0]["ce"]<=audit[0]["ce"]+.07
   ev.update(gain=gain,preserve=preserve,causal_ok=causal_ok,legacy_ok=legacy_ok)
   if gain and preserve and causal_ok and legacy_ok and (mm["complete_sentences"]>nn["complete_sentences"] or (mm["correct_role_words"]+mm["utf8"]-mm["repeat"]>nn["correct_role_words"]+nn["utf8"]-nn["repeat"])):
    atomic(trial/"BANK.c3pk",bank.read_bytes())
    nxt=dict(bank_sha=digest(bank),head_sha=ev["head_sha"],metrics=mm,causal=dep,token_audit=ev["token_audit"],round=rnd,phase="calibrated",exact_hash_match=False,stored_hash_verified=True)
    selected=checkpoint_joint(trial,nxt);report["selected"]=nxt;ev["accepted"]=True
   else:ev["reason"]="repair_quality_or_guard"
  else:ev["reason"]="budget_partial"
  ev["seconds"]=time.time()-tick;report["rounds"].append(ev);report["remaining_seconds"]=max(0,int(left()));save(Q/"REPORT.json",report)
  print("ROUND8_REPAIR",json.dumps(ev,ensure_ascii=False),flush=True)
  if ev.get("reason")=="budget_partial":break
 report["status"]="complete";report["accepted_count"]=sum(x["accepted"] for x in report["rounds"]);report["steps"]=sum(x["training"]["steps"] for x in report["rounds"])
 final=rows_at(selected/"generation");report["final_detail"]=paired_detail(final,base)
 report["examples"]=[dict(prompt=r["prompt"],reference=r["reference"],before=rows[k]["text"],after=r["text"],mode=r["mode"]) for k,r in final.items() if r["tokens"]!=rows[k]["tokens"]][:20]
 assert digest(p/"BANK.c3pk")==REQ8["expected_bank"] and digest(p/"HEAD")==REQ8["expected_head"]
 assert digest(selected/"BANK.c3pk")==REQ8["expected_bank"] and digest(selected/"HEAD")==report["selected"]["head_sha"]
 save(Q/"REPORT.json",report)
 print("ROUND8_RESULT",json.dumps({k:report[k] for k in ("status","baseline","selected","accepted_count","steps","physical_weight_bpp","examples")},ensure_ascii=False),flush=True)
 assert_inputs()
if __name__=="__main__":main()
