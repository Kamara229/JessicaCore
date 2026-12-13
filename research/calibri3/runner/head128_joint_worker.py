"""Two-hour native joint training with expanded rank128 HEAD and compressed CORE.
Single selected lineage, whole-word and CORE auxiliary losses, physical FP16 parity.
"""
from primary_words_worker import *
import joint_shadow as js
import head_width_worker as hw
import shutil
Q=O/"wide_joint";Q.mkdir(exist_ok=True)
SRC=O/"wide_joint_source";SRCREC=read(SRC/"SELECTION.json")
REQJ=read(ROOT/"research/calibri3/runner/HEAD128_JOINT_REQUEST.json")
STAGE=2;ORIGIN=SRCREC
assert REQJ["budget_minutes"]==120 and REQJ["train_only"] and not REQJ["production_promotion"]
assert digest(SRC/"BANK.c3pk")==REQJ["bank"]==SRCREC["bank_sha"]
assert digest(SRC/"HEAD")==REQJ["head"]==SRCREC["head_sha"]
def core_dependence(bank,head):
 idx=T.where(AA[1][11])[0];assert len(idx)==284
 a=data_at(bank,1,idx);d,z=hw.loadw(head);g=T.Generator().manual_seed(7401)
 with T.no_grad():
  c,m=hw.cm(a,d,z);real=dict(correct=int((m>0).sum()),ce=float(c.mean()))
  out=[]
  for _ in range(3):
   b,_=shuffle(a,g);cc,mm=hw.cm(b,d,z)
   out.append(dict(correct=int((mm>0).sum()),ce=float(cc.mean())))
  b=list(a);b[0]=T.zeros_like(a[0]);b[1]=T.zeros_like(a[1]);b[2]=T.full_like(a[2],math.log(int(OUT.sum())));b[3]=T.zeros_like(a[3]);b[4]=T.full_like(a[4],-1e9);b[5]=T.zeros_like(a[5])
  cc,mm=hw.cm(tuple(b),d,z)
  return dict(real=real,shuffled=out,zero=dict(correct=int((mm>0).sum()),ce=float(cc.mean())),gap=real["correct"]-float(np.mean([x["correct"] for x in out])),ce_gap=float(np.mean([x["ce"] for x in out]))-real["ce"])
def legacy_probe(bank,head):
 ix=T.randperm(len(AA[0][0]),generator=T.Generator().manual_seed(931))[:192]
 a=data_at(bank,0,ix);d,z=hw.loadw(head)
 with T.no_grad():
  c,m=hw.cm(a,d,z);return dict(rows=len(ix),ce=float((c*a[8]).sum()/a[8].sum()),correct=int((m>0).sum()))
def select_mids(bank,rnd):
 core=(R/"CORE.bin").read_bytes();end=min(12,10+((rnd%1000)-1)//4)
 ids=[]
 for layer in range(8,end+1):
  a=struct.unpack_from("<34I",core,12+(layer-1)*(34+640)*4)
  ids.extend(a[j] for j in (18,21,24,27,30,33))
  # Stage 2+: train actual attention output matrices in addition to FFN downs.
  # Stage 3 adds the gate and value of one existing expert per tail layer,
  # alternating its index without adding any parameters.
  if STAGE>=2:ids.extend(a[j] for j in (3,7,11,15))
  if STAGE>=3:
   expert=(rnd+layer)%6
   ids.extend((a[16+3*expert],a[17+3*expert]))
 # Always retain all previously changed records; detect actual physical scope.
 raw=(R/"BANK.c3pk").read_bytes();b=bank.read_bytes();p=12
 for i in range(409):
  o,j,k,n=struct.unpack_from("<IIII",raw,p);e=p+16+n+(1<<k)*16+2*o
  if raw[p:e]!=b[p:e]:ids.append(i)
  p=e
 assert p==len(raw)==len(b)
 return tuple(sorted(set(ids))),end
def restore_coords(net,raw):
 with T.no_grad():
  for i in net.mids:
   c,s,code,shape,unit,dc,ds=net.train[i];a,b,e=net.rec[i][4:]
   nc=js.f16(raw[a:b]).reshape_as(c);ns=js.f16(raw[b:e])
   dc.copy_((nc-c)/unit);ds.copy_((ns/s).log())
   assert T.equal(js.ste(c+unit*dc),nc) and T.equal(js.ste(s*ds.exp()),ns)
def coordvec(net):return T.cat([v.detach().reshape(-1).double() for v in net.params]).numpy()
def bind(net,d,z):
 net.head=[(T.tensor(IDS),js.ste(d[k]),js.ste(z[k,:,:128]),js.ste(z[k,:,128])) for k in (0,1)]
def logits_joint(net,p,tail, d,z,with_core=False):
 # One differentiable graph from the actual tail CORE state to both output slots.
 bind(net,d,z);v=tail.reshape(-1);n=len(p)
 out=net.forward(T.from_numpy(v[:n*320].reshape(n,320)),T.from_numpy(v[n*320:].reshape(n,32)),list(p))
 if not with_core:return out[0]
 # Native CORE logits BEFORE HEAD and CONTEXT, not a new output layer.
 q=out[1]
 b0=F.linear(q,net.tied)+.25*F.linear(F.gelu(F.linear(js.ln(q),net.hd)),net.hu,net.hb)
 b=T.cat((b0,F.linear(q,net.new)),1)
 return out[0],b
def choose_groups(rows,phase,rnd):
 rng=np.random.default_rng(20261212+rnd);pool=GROUPS[phase];bad=[];good=[]
 for g in pool:
  r=rows[(g["index"],g["mode"])];a=re.findall(r"[а-яё]+",r["reference"].casefold());b=re.findall(r"[а-яё]+",r["text"].casefold()) if r["utf8_strict"] else []
  k=("subject","action","object").index(phase) if phase!="sentence" else -1
  ok=(r["exact_tokens"] if k<0 else (bool(b and b[0]==a[0]) if k==0 else a[k] in b))
  (good if ok else bad).append(g)
 def sample(v,n):return [v[int(i)] for i in rng.choice(len(v),min(n,len(v)),replace=False)] if v else []
 chosen=[]
 for g in sample(bad,12)+sample(good,4):chosen.append(("focus",1.55,[DES[1][i][:3] for i in g["ix"]]))
 # Preserve every already correct whole classification answer, not random
 # fragments; include additional incorrect classification cases.
 mastered=[g for g in GROUPS["class"] if rows[(g["index"],g["mode"])]["exact_tokens"]]
 unmastered=[g for g in GROUPS["class"] if not rows[(g["index"],g["mode"])]["exact_tokens"]]
 for g in mastered+sample(unmastered,4):chosen.append(("class",1.25,[DES[1][i][:3] for i in g["ix"]]))
 for p,s,y,w,first,bad in word_errors(rows,phase,8):
  chosen.append(("actual_error",1.5,[(p,s,y)]))
 for k in ("subject","action","object"):
  if k!=phase:
   for g in sample(GROUPS[k],4):chosen.append(("role_replay",.85,[DES[1][i][:3] for i in g["ix"]]))
 for i in rng.choice(len(DES[0]),12,replace=False):
  p,s,y,w,_=DES[0][int(i)];chosen.append(("legacy",.8,[(p,s,y)]))
 assert chosen
 return chosen
def joint_step(bank,head,rows,phase,rnd):
 mids,end=select_mids(bank,rnd);raw0=bank.read_bytes()
 net=js.Shadow(mids);restore_coords(net,raw0)
 assert net.serialize(coordvec(net))==raw0,"bank restoration mismatch"
 init=[p.detach().clone() for p in net.params]
 d0,z0=hw.loadw(head);assert d0.shape==(2,128,320);d=d0.clone().requires_grad_();z=z0.clone().requires_grad_()
 chosen=choose_groups(rows,phase,rnd);ps=list(dict.fromkeys(p for _,_,g in chosen for p,s,y in g))
 hard={(p,s,y):bad for p,s,y,w,first,bad in word_errors(rows,phase,32)}
 # Actual grouped TRAIN replay, no fabricated labels or off-policy targets.
 tail={}
 for start in range(0,len(ps),16):
  pp=ps[start:start+16];v,_=native(M,R/"BANK.c3pk",[list(p) for p in pp],"tail7")
  for p,(_,t) in zip(pp,v):tail[p]=t
 # Verify the expanded shadow against exact native scores before training.
 pp=ps[:8];nr=native_read(bank,[list(p) for p in pp],head);err=0.
 with T.no_grad():
  for p,(_,nz,_) in zip(pp,nr):
   q=logits_joint(net,p,tail[p],d,z).numpy()
   err=max(err,float(np.max(np.abs(q-nz))))
   assert np.array_equal(q.argmax(-1),nz.argmax(-1)),("native argmax",err)
 assert err<.003,("native parity",err)
 # Single optimizer, one loss, both parameter sets receive its gradient.
 scale=[.35,.55,.8,1.15][rnd%4]
 opt=T.optim.Adam([dict(params=net.params,lr=.003*scale),dict(params=[d],lr=.00005*scale),dict(params=[z],lr=.00040*scale)])
 history=[];rng=np.random.default_rng(7401+rnd)
 # A few accumulated joint mini-batches; each group is complete word or replay.
 order=rng.permutation(len(chosen))
 for off in range(0,len(order),5):
  if left()<900:break
  jj=order[off:off+5];opt.zero_grad();lsum=0.
  for j in jj:
   kind,w,g=chosen[int(j)];ces=[];margins=[];coreloss=[];actual=[]
   # All tokens in a word share one differentiable group objective.
   for p,s,y in g:
    qq,bb=logits_joint(net,p,tail[p],d,z,True);q=qq[s];b=bb[s]
    rival=q.detach().clone();rival[y]=-T.inf;bad=int(rival.argmax())
    ces.append(q.logsumexp(0)-q[y]);margins.append(q[y]-q[bad])
    # Encourage CORE itself to rank the actual target rather than outsourcing
    # semantic discrimination entirely to the sparse correction in HEAD.
    br=b.detach().clone();br[y]=-T.inf;rb=int(br.argmax())
    coreloss.append(.35*(b.logsumexp(0)-b[y])+F.softplus(1.+b[rb]-b[y]))
    if (p,s,y) in hard:actual.append(F.softplus(1.+q[hard[(p,s,y)]]-q[y]))
   c=T.stack(ces);m=T.stack(margins)
   loss=w*(c.mean()+.70*F.softplus(1.+(-m).logsumexp(0)-math.log(len(g)))+.12*T.stack(coreloss).mean())/len(jj)
   if actual:loss+=.3*T.stack(actual).mean()/len(jj)
   loss.backward();lsum+=float(loss.detach())
  cn=float(T.nn.utils.clip_grad_norm_(net.params,2.));hn=float(T.nn.utils.clip_grad_norm_([d,z],2.))
  assert np.isfinite([cn,hn,lsum]).all() and cn>0 and hn>0,("joint gradient",cn,hn)
  opt.step()
  # Bound drift, then project both sets to their physical FP16 storage.
  with T.no_grad():
   for p,x in zip(net.params,init):p.copy_(x+(p-x).clamp(-.010*scale,.010*scale))
   d.copy_(d0+(d-d0).clamp(-.002*scale,.002*scale));z.copy_(z0+(z-z0).clamp(-.012*scale,.012*scale))
   b=net.serialize(coordvec(net));restore_coords(net,b)
   d.copy_(d.half().float());z.copy_(z.half().float())
  history.append(dict(loss=lsum,core_grad_norm=cn,head_grad_norm=hn,groups=len(jj)))
 # Physical joint line search on the same optimization trajectory, with
 # completed-word proxy, never CE alone, to choose a single exported pair.
 endv=coordvec(net);startv=T.cat([x.reshape(-1).double() for x in init]).numpy()
 dd=d.detach().clone();zz=z.detach().clone()
 probe=[g for g in chosen if g[0] in ("focus","class")];probe=probe[:16]+[g for g in probe if g[0]=="class"][:12]
 options=[]
 with T.no_grad():
  for alpha in (1.,.5,.25,.125):
   if left()<750 and options:break
   b=net.serialize(startv+alpha*(endv-startv));restore_coords(net,b)
   d.copy_((d0+alpha*(dd-d0)).half().float());z.copy_((z0+alpha*(zz-z0)).half().float())
   counts=dict(focus=0,klass=0);score0=0.;marg=0.
   for kind,w,g in probe:
    ms=[];cs=[]
    for p,s,y in g:
     q=logits_joint(net,p,tail[p],d,z)[s];r=q.clone();r[y]=-T.inf
     ms.append(float(q[y]-r.max()));cs.append(float(q.logsumexp(0)-q[y]))
    counts["klass" if kind=="class" else "focus"]+=int(min(ms)>0)
    marg+=min(ms);score0+=float(np.mean(cs))
   hh=hw.pack(d,z);key=(counts["klass"],counts["focus"],marg,-score0)
   options.append((key,alpha,b,hh,counts))
 assert options
 best=max(options,key=lambda x:x[0]);_,alpha,b,hh,counts=best
 assert len(b)==len(raw0) and len(hh)==head.stat().st_size
 changed=sum(int(np.sum(np.frombuffer(b[a:e],"<u2")!=np.frombuffer(raw0[a:e],"<u2"))) for i in net.mids for a,_,e in [net.rec[i][4:]])
 return b,hh,dict(layers=list(range(8,end+1)),matrix_ids=list(mids),core_coordinates=sum(x.numel() for x in net.params),changed_core_coordinates=changed,changed_head_bytes=sum(a!=b for a,b in zip(hh,head.read_bytes())),native_parity_error=err,steps=len(history),history=history,groups=len(chosen),prefixes=len(ps),scale=scale,alpha=alpha,word_proxy=counts,core_auxiliary_weight=.12,epochs=1,stage=STAGE)
def checkpoint_joint(src,rec):
 dest=Q/"selected";tmp=Q/"selected-next";prev=Q/"selected-prev"
 shutil.rmtree(tmp,ignore_errors=True);shutil.copytree(src,tmp);save(tmp/"SELECTION.json",rec)
 shutil.rmtree(prev,ignore_errors=True)
 if dest.exists():dest.rename(prev)
 tmp.rename(dest);shutil.rmtree(prev,ignore_errors=True);return dest
def night_gain(a,b,phase):
 if phase_gain(a,b,phase):return True
 # Permit meaningful progress on other whole words while the current role
 # plateaus. Never promote based on the first token alone.
 return a["complete_sentences"]>=b["complete_sentences"] and a["correct_role_words"]>b["correct_role_words"]
def main():
 assert_inputs()
 src=Q/"initial";shutil.copytree(SRC,src,dirs_exist_ok=True);baseline=rows_at(src/"generation");assert len(baseline)==568
 bm=measure(baseline);assert bm==SRCREC["metrics"]
 assert eval_batches(src/"BANK.c3pk",src/"HEAD",src/"reproduced",[0,35],100)
 for k,r in rows_at(src/"reproduced").items():assert r["tokens"]==baseline[k]["tokens"]
 core0=core_dependence(src/"BANK.c3pk",src/"HEAD");leg0=legacy_probe(src/"BANK.c3pk",src/"HEAD")
 prepared=read(O/"PREPARED.json");bpp=8*(prepared["serialized_weight_bytes"]+262132-131828)/133693440;assert bpp<=.7
 rec=dict(bank_sha=digest(src/"BANK.c3pk"),head_sha=digest(src/"HEAD"),metrics=bm,causal=core0,legacy=leg0,round=0,phase=current_phase(bm))
 selected=checkpoint_joint(src,rec)
 origin=rec
 screen=sorted(set(SCREEN)|{j//4 for j,g in enumerate(PLAN) if any(baseline[(g[0],k)]["exact_tokens"] for k in ("sequential","parallel"))})
 report=dict(status="running",request_id=REQJ["request_id"],source_run=49104880558,source_artifact=16682280587,initial=rec,selected=rec,rounds=[],train_only=True,production_promotion=False,head_parameters=130682,head_bytes=262132,physical_weight_bpp=bpp,screen_batches=screen,limitations="True joint gradient on existing L8-L12 codebooks/scales and rank128 FP16 HEAD; auxiliary CORE pre-HEAD objective, rotate role focus, whole-word grouped loss, physical paired line search. L1-L7 frozen. TRAIN-only native generation, no independent generalization or production promotion.")
 save(Q/"REPORT.json",report);print("WIDE_JOINT_INITIAL",json.dumps(rec),flush=True)
 for rnd in range(1,10000):
  if left()<1100:break
  tick=time.time();old=rows_at(selected/"generation");bank=selected/"BANK.c3pk";head=selected/"HEAD";rec=read(selected/"SELECTION.json");phase=("subject","action","object")[(rnd-1)%3] if rec["metrics"]["complete_sentences"]<math.ceil(.90*rec["metrics"]["sentences"]) else "sentence"
  if phase=="sentence" and rec["metrics"]["complete_sentences"]>=math.ceil(.90*rec["metrics"]["sentences"]):break
  cand=Q/"trial";shutil.rmtree(cand,ignore_errors=True);cand.mkdir()
  b,h,info=joint_step(bank,head,old,phase,rnd+1000*STAGE);atomic(cand/"BANK.c3pk",b);atomic(cand/"HEAD",h);cb=cand/"BANK.c3pk";ch=cand/"HEAD"
  a=dict(round=rnd,phase=phase,parent_bank=digest(bank),parent_head=digest(head),bank_sha=digest(cb),head_sha=digest(ch),joint=info,accepted=False)
  if not info["changed_core_coordinates"] or not info["changed_head_bytes"]:a["reason"]="no_joint_physical_change"
  elif eval_batches(cb,ch,cand/"generation",screen,600):
   scr=rows_at(cand/"generation");cmp=compare(scr,old);a["screen"]=cmp
   if not cmp["lost_exact"] and (night_gain(cmp["new"],cmp["old"],phase) or (rnd%3==0 and cmp["new"].get(phase,0)>=cmp["old"].get(phase,0)-2)) and left()>550:
    ca=core_dependence(cb,ch);le=legacy_probe(cb,ch);a.update(causal=ca,legacy=le)
    causal_ok=ca["gap"]>=max(1.,.80*rec["causal"]["gap"],.85*origin["causal"]["gap"]) and ca["ce_gap"]>0
    legacy_ok=le["correct"]>=max(origin["legacy"]["correct"]-5,rec["legacy"]["correct"]-5) and le["ce"]<=min(origin["legacy"]["ce"]+.15,rec["legacy"]["ce"]+.10)
    a.update(causal_ok=causal_ok,legacy_ok=legacy_ok)
    if causal_ok and legacy_ok and eval_batches(cb,ch,cand/"generation",[b for b in range(71) if b not in screen],220):
     new=rows_at(cand/"generation");cmp=compare(new,old);a["full"]=cmp;m,n=cmp["new"],cmp["old"]
     preserve=all(m[k]>=n[k] if n[k]>=math.ceil(.95*n["sentences"]) else m[k]>=max(n[k]-max(3,math.ceil(.05*n[k])),origin["metrics"][k]-max(3,math.ceil(.05*origin["metrics"][k]))) for k in ("subject","action","object") if k!=phase)
     if len(new)==568 and night_gain(m,n,phase) and preserve and m["correct_role_words"]>=n["correct_role_words"] and not cmp["lost_exact"] and not compare(new,baseline)["lost_exact"] and m["utf8"]>=n["utf8"] and m["special"]<=n["special"] and m["repeat"]<=min(n["repeat"]+5,origin["metrics"]["repeat"]+5):
      nxt=dict(bank_sha=a["bank_sha"],head_sha=a["head_sha"],metrics=m,causal=ca,legacy=le,round=rnd,phase=current_phase(m),joint=info)
      selected=checkpoint_joint(cand,nxt);report["selected"]=nxt;a["accepted"]=True
     else:a["reason"]="whole_word_full_generation_gate"
    else:a["reason"]="causal_legacy_or_budget_gate"
   else:a["reason"]="whole_word_screen_gate"
  else:a["reason"]="budget"
  a["seconds"]=time.time()-tick;report["rounds"].append(a);report["remaining_seconds"]=max(0,int(left()));save(Q/"REPORT.json",report)
  print("WIDE_JOINT_ROUND",json.dumps({k:v for k,v in a.items() if k not in ("screen","full")}),flush=True)
  if a.get("screen"):print("WIDE_JOINT_SCREEN",rnd,json.dumps(a["screen"]),flush=True)
  if a.get("full"):print("WIDE_JOINT_FULL",rnd,json.dumps(a["full"]),flush=True)
 # Final native teacher-forced audit with coverage explicitly reported.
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
 save(Q/"REPORT.json",report);print("WIDE_JOINT_RESULT",json.dumps({k:report.get(k) for k in ("status","initial","selected","accepted_count","final_native_audit","physical_weight_bpp","examples")},ensure_ascii=False),flush=True)
 assert_inputs();assert digest(SRC/"BANK.c3pk")==SRCREC["bank_sha"] and digest(SRC/"HEAD")==SRCREC["head_sha"]
if __name__=="__main__":main()
