"""Joint end-to-end tail CORE + FP16 HEAD gradient on the same word loss.
Frozen first six layers; expand existing down-codebooks/scales L8-L12.
No new model or architecture, no standalone HEAD, native free-generation gates.
"""
from primary_words_worker import *
import joint_shadow as js
import shutil
Q=O/"primary_joint";Q.mkdir(exist_ok=True)
SRC=O/"joint_source";SRCREC=read(SRC/"SELECTION.json")
REQJ=read(ROOT/"research/calibri3/runner/PRIMARY_JOINT_REQUEST.json")
assert REQJ["budget_minutes"]==240 and REQJ["train_only"] and not REQJ["production_promotion"]
assert digest(SRC/"BANK.c3pk")==REQJ["bank"]==SRCREC["bank_sha"]
assert digest(SRC/"HEAD")==REQJ["head"]==SRCREC["head_sha"]
def select_mids(bank,rnd):
 core=(R/"CORE.bin").read_bytes();end=min(12,8+(rnd-1)//4)
 ids=[]
 for layer in range(8,end+1):
  a=struct.unpack_from("<34I",core,12+(layer-1)*(34+640)*4)
  ids.extend(a[j] for j in (18,21,24,27,30,33))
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
 net.head=[(T.tensor(IDS),js.ste(d[k]),js.ste(z[k,:,:64]),js.ste(z[k,:,64])) for k in (0,1)]
def logits_joint(net,p,tail, d,z):
 # One differentiable graph from the actual tail CORE state to both output slots.
 bind(net,d,z);v=tail.reshape(-1);n=len(p)
 return net.forward(T.from_numpy(v[:n*320].reshape(n,320)),T.from_numpy(v[n*320:].reshape(n,32)),list(p))[0]
def choose_groups(rows,phase,rnd):
 rng=np.random.default_rng(20261212+rnd);pool=GROUPS[phase];bad=[];good=[]
 for g in pool:
  r=rows[(g["index"],g["mode"])];a=re.findall(r"[а-яё]+",r["reference"].casefold());b=re.findall(r"[а-яё]+",r["text"].casefold()) if r["utf8_strict"] else []
  k=("subject","action","object").index(phase) if phase!="sentence" else -1
  ok=(r["exact_tokens"] if k<0 else (bool(b and b[0]==a[0]) if k==0 else a[k] in b))
  (good if ok else bad).append(g)
 def sample(v,n):return [v[int(i)] for i in rng.choice(len(v),min(n,len(v)),replace=False)] if v else []
 chosen=[]
 for g in sample(bad,12)+sample(good,4):chosen.append(("focus",1.4,[DES[1][i][:3] for i in g["ix"]]))
 for g in sample(GROUPS["class"],6):chosen.append(("class",1.2,[DES[1][i][:3] for i in g["ix"]]))
 for k in ("subject","action","object"):
  if k!=phase:
   for g in sample(GROUPS[k],3):chosen.append(("role_replay",.6,[DES[1][i][:3] for i in g["ix"]]))
 for i in rng.choice(len(DES[0]),12,replace=False):
  p,s,y,w,_=DES[0][int(i)];chosen.append(("legacy",.8,[(p,s,y)]))
 assert chosen
 return chosen
def joint_step(bank,head,rows,phase,rnd):
 mids,end=select_mids(bank,rnd);raw0=bank.read_bytes()
 net=js.Shadow(mids);restore_coords(net,raw0)
 assert net.serialize(coordvec(net))==raw0,"bank restoration mismatch"
 init=[p.detach().clone() for p in net.params]
 d0,z0=load_head(head);d=d0.clone().requires_grad_();z=z0.clone().requires_grad_()
 chosen=choose_groups(rows,phase,rnd);ps=list(dict.fromkeys(p for _,_,g in chosen for p,s,y in g))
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
 scale=[.35,.65,1.,1.4][rnd%4]
 opt=T.optim.Adam([dict(params=net.params,lr=.0015*scale),dict(params=[d],lr=.00006*scale),dict(params=[z],lr=.00045*scale)])
 history=[];rng=np.random.default_rng(7401+rnd)
 # A few accumulated joint mini-batches; each group is complete word or replay.
 order=rng.permutation(len(chosen))
 for off in range(0,len(order),5):
  if left()<900:break
  jj=order[off:off+5];opt.zero_grad();lsum=0.
  for j in jj:
   kind,w,g=chosen[int(j)];ces=[];margins=[]
   # All tokens in a word share one differentiable group objective.
   for p,s,y in g:
    q=logits_joint(net,p,tail[p],d,z)[s]
    rival=q.detach().clone();rival[y]=-T.inf;bad=int(rival.argmax())
    ces.append(q.logsumexp(0)-q[y]);margins.append(q[y]-q[bad])
   c=T.stack(ces);m=T.stack(margins)
   loss=w*(c.mean()+.55*F.softplus(1.+(-m).logsumexp(0)-math.log(len(g))))/len(jj)
   loss.backward();lsum+=float(loss.detach())
  cn=float(T.nn.utils.clip_grad_norm_(net.params,2.));hn=float(T.nn.utils.clip_grad_norm_([d,z],2.))
  assert np.isfinite([cn,hn,lsum]).all() and cn>0 and hn>0,("joint gradient",cn,hn)
  opt.step()
  # Bound drift, then project both sets to their physical FP16 storage.
  with T.no_grad():
   for p,x in zip(net.params,init):p.copy_(x+(p-x).clamp(-.004*scale,.004*scale))
   d.copy_(d0+(d-d0).clamp(-.001*scale,.001*scale));z.copy_(z0+(z-z0).clamp(-.007*scale,.007*scale))
   b=net.serialize(coordvec(net));restore_coords(net,b)
   d.copy_(d.half().float());z.copy_(z.half().float())
  history.append(dict(loss=lsum,core_grad_norm=cn,head_grad_norm=hn,groups=len(jj)))
 b=net.serialize(coordvec(net));hh=head_bytes(d,z)
 assert len(b)==len(raw0) and len(hh)==head.stat().st_size
 changed=sum(int(np.sum(np.frombuffer(b[a:e],"<u2")!=np.frombuffer(raw0[a:e],"<u2"))) for i in net.mids for a,_,e in [net.rec[i][4:]])
 return b,hh,dict(layers=list(range(8,end+1)),matrix_ids=list(mids),core_coordinates=sum(x.numel() for x in net.params),changed_core_coordinates=changed,changed_head_bytes=sum(a!=b for a,b in zip(hh,head.read_bytes())),native_parity_error=err,steps=len(history),history=history,groups=len(chosen),prefixes=len(ps),scale=scale)
def checkpoint_joint(src,rec):
 dest=Q/"selected";tmp=Q/"selected-next";prev=Q/"selected-prev"
 shutil.rmtree(tmp,ignore_errors=True);shutil.copytree(src,tmp);save(tmp/"SELECTION.json",rec)
 shutil.rmtree(prev,ignore_errors=True)
 if dest.exists():dest.rename(prev)
 tmp.rename(dest);shutil.rmtree(prev,ignore_errors=True);return dest
def main():
 assert_inputs()
 src=Q/"initial";shutil.copytree(SRC,src,dirs_exist_ok=True);baseline=rows_at(src/"generation");assert len(baseline)==568
 bm=measure(baseline);assert bm==SRCREC["metrics"]
 assert eval_batches(src/"BANK.c3pk",src/"HEAD",src/"reproduced",[0,35],100)
 for k,r in rows_at(src/"reproduced").items():assert r["tokens"]==baseline[k]["tokens"]
 core0=core_dependence(src/"BANK.c3pk",src/"HEAD");leg0=legacy_probe(src/"BANK.c3pk",src/"HEAD")
 prepared=read(O/"PREPARED.json");bpp=prepared["all_weight_bpp_per_133693440_core_parameters"];assert bpp<=.7
 rec=dict(bank_sha=digest(src/"BANK.c3pk"),head_sha=digest(src/"HEAD"),metrics=bm,causal=core0,legacy=leg0,round=0,phase=current_phase(bm))
 selected=checkpoint_joint(src,rec)
 screen=sorted(set(SCREEN)|{j//4 for j,g in enumerate(PLAN) if any(baseline[(g[0],k)]["exact_tokens"] for k in ("sequential","parallel"))})
 report=dict(status="running",source_run=48964569223,source_artifact=16621228979,initial=rec,selected=rec,rounds=[],train_only=True,production_promotion=False,physical_weight_bpp=bpp,screen_batches=screen,limitations="True joint gradients on existing L8-L12 codebook/scales and FP16 HEAD. First six layers and all other tensors frozen. Whole-word gold-prefix objective, actual native free generation acceptance, no independent generalization or production promotion.")
 save(Q/"REPORT.json",report);print("JOINT_INITIAL",json.dumps(rec),flush=True)
 for rnd in range(1,10000):
  if left()<1100:break
  tick=time.time();old=rows_at(selected/"generation");bank=selected/"BANK.c3pk";head=selected/"HEAD";rec=read(selected/"SELECTION.json");phase=current_phase(rec["metrics"])
  if phase=="sentence" and rec["metrics"]["complete_sentences"]>=math.ceil(.90*rec["metrics"]["sentences"]):break
  cand=Q/"trial";shutil.rmtree(cand,ignore_errors=True);cand.mkdir()
  b,h,info=joint_step(bank,head,old,phase,rnd);atomic(cand/"BANK.c3pk",b);atomic(cand/"HEAD",h);cb=cand/"BANK.c3pk";ch=cand/"HEAD"
  a=dict(round=rnd,phase=phase,parent_bank=digest(bank),parent_head=digest(head),bank_sha=digest(cb),head_sha=digest(ch),joint=info,accepted=False)
  if not info["changed_core_coordinates"] or not info["changed_head_bytes"]:a["reason"]="no_joint_physical_change"
  elif eval_batches(cb,ch,cand/"generation",screen,600):
   scr=rows_at(cand/"generation");cmp=compare(scr,old);a["screen"]=cmp
   if not cmp["lost_exact"] and (phase_gain(cmp["new"],cmp["old"],phase) or (rnd%4==0 and phasekey(cmp["new"],phase)>=phasekey(cmp["old"],phase))) and left()>550:
    ca=core_dependence(cb,ch);le=legacy_probe(cb,ch);a.update(causal=ca,legacy=le)
    causal_ok=ca["gap"]>=max(1.,.75*rec["causal"]["gap"],.75*core0["gap"]) and ca["ce_gap"]>0
    legacy_ok=le["correct"]>=min(leg0["correct"],rec["legacy"]["correct"])-5 and le["ce"]<=max(leg0["ce"],rec["legacy"]["ce"])+.15
    a.update(causal_ok=causal_ok,legacy_ok=legacy_ok)
    if causal_ok and legacy_ok and eval_batches(cb,ch,cand/"generation",[b for b in range(71) if b not in screen],220):
     new=rows_at(cand/"generation");cmp=compare(new,old);a["full"]=cmp;m,n=cmp["new"],cmp["old"]
     preserve=all(m[k]>=n[k] if n[k]>=math.ceil(.95*n["sentences"]) else m[k]>=n[k]-max(3,math.ceil(.05*n[k])) for k in ("subject","action","object") if k!=phase)
     if len(new)==568 and phase_gain(m,n,phase) and preserve and not cmp["lost_exact"] and m["utf8"]>=n["utf8"] and m["special"]<=n["special"] and m["repeat"]<=n["repeat"]+5:
      nxt=dict(bank_sha=a["bank_sha"],head_sha=a["head_sha"],metrics=m,causal=ca,legacy=le,round=rnd,phase=current_phase(m),joint=info)
      selected=checkpoint_joint(cand,nxt);report["selected"]=nxt;a["accepted"]=True
     else:a["reason"]="whole_word_full_generation_gate"
    else:a["reason"]="causal_legacy_or_budget_gate"
   else:a["reason"]="whole_word_screen_gate"
  else:a["reason"]="budget"
  a["seconds"]=time.time()-tick;report["rounds"].append(a);report["remaining_seconds"]=max(0,int(left()));save(Q/"REPORT.json",report)
  print("JOINT_ROUND",json.dumps({k:v for k,v in a.items() if k not in ("screen","full")}),flush=True)
  if a.get("screen"):print("JOINT_SCREEN",rnd,json.dumps(a["screen"]),flush=True)
  if a.get("full"):print("JOINT_FULL",rnd,json.dumps(a["full"]),flush=True)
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
 save(Q/"REPORT.json",report);print("JOINT_RESULT",json.dumps({k:report.get(k) for k in ("status","initial","selected","accepted_count","final_native_audit","physical_weight_bpp","examples")},ensure_ascii=False),flush=True)
 assert_inputs();assert digest(SRC/"BANK.c3pk")==REQJ["bank"] and digest(SRC/"HEAD")==REQJ["head"]
if __name__=="__main__":main()
