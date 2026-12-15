"""HEAD128 staged continuation, one frozen CORE and one accepted lineage.
Warm up only the added rank64 channels, then optimize the entire HEAD.
All candidates preserve the old model until a full native generation pass.
"""
from head_width_worker import *
import shutil
Q=O/"head128_continue";Q.mkdir(exist_ok=True)
REQC=read(ROOT/"research/calibri3/runner/HEAD128_CONTINUE_REQUEST.json")
assert REQC["budget_minutes"]==240 and REQC["train_only"] and not REQC["production_promotion"]
assert digest(BANK)==REQC["bank"] and digest(SRC/"HEAD128")==REQC["wide_seed"]
def anchor_mask(aa,base):
 # Exact classification responses protected as complete words in both slots.
 keys={(g["index"],g["mode"]) for g in GROUPS["class"] if base[(g["index"],g["mode"])]["exact_tokens"]}
 ids=sorted({i for g in GROUPS["class"] if (g["index"],g["mode"]) in keys for i in g["ix"]})
 assert ids and len(keys)==16
 return subset(aa[1],T.tensor(ids))
def make_tables(aa,rows):
 # Equal role coverage; prefer failure examples while replaying solved words.
 tables={}
 for k in ("subject","action","object","class","sentence"):
  good=[];bad=[]
  for g in GROUPS[k]:
   r=rows[(g["index"],g["mode"])]
   a=re.findall(r"[а-яё]+",r["reference"].casefold());b=re.findall(r"[а-яё]+",r["text"].casefold()) if r["utf8_strict"] else []
   if k in ("class","sentence"):ok=bool(r["exact_tokens"])
   else:
    j=("subject","action","object").index(k);ok=bool(b and b[0]==a[0]) if j==0 else a[j] in b
   (good if ok else bad).append(g)
  gg=bad+good
  a,ix,mask=get_group_table(aa[1],gg)
  tables[k]=(a,ix,mask,len(bad))
 return tables
def choose_rows(n,nb,generator,count):
 if nb==0 or nb==n:return T.randint(n,(count,),generator=generator)
 return T.cat((T.randint(nb,(count*3//4,),generator=generator),nb+T.randint(n-nb,(count-count*3//4,),generator=generator)))
def learn(head,aa,tables,anchor,hard,seed_d,seed_z,phase,rnd,explore=None):
 d0,z0=loadw(head);d=d0.clone().requires_grad_();z=z0.clone().requires_grad_()
 assert d.shape==(2,128,320)
 # Reuse previously trained extra input directions (epoch 4) only on the
 # first proposal. Its unaccepted output changes are not promoted.
 if explore is not None:
  ed,ez=explore
  with T.no_grad():d[:,64:].copy_(ed[:,64:])
 fixed_d=d0[:,:64].clone();fixed_z=z0[:,:,:64].clone();fixed_bias=z0[:,:,128].clone()
 rng=T.Generator().manual_seed(20261213+1009*rnd)
 scale=[.25,.5,1.,1.5,.75][(rnd-1)%5]
 opt=T.optim.Adam([dict(params=[d],lr=.00012*scale),dict(params=[z],lr=.00065*scale)])
 with T.no_grad():_,am=cm(anchor,seed_d,seed_z)
 hist=[]
 for step in range([32,48,64][(rnd-1)%3]):
  if left()<800:break
  loss=0.
  for k,(a,ix,mask,nb) in tables.items():
   j=choose_rows(len(ix),nb,rng,12 if k=="subject" else 8)
   w={"subject":1.2,"action":1.,"object":1.,"class":1.3,"sentence":.5}[k]
   loss+=w*group_loss(a,ix[j],mask[j],d,z)
  l=subset(aa[0],T.randint(len(aa[0][0]),(96,),generator=rng));c,m=cm(l,d,z)
  loss+=(c*l[8]).sum()/l[8].sum()
  if hard:
   j=T.randint(len(hard[1]),(24,),generator=rng);a=subset(hard[0],j)
   v,lse,_=logitsw(a,d,z);gy=v.gather(1,a[7][:,None])[:,0];by=v.gather(1,hard[1][j,None])[:,0]
   loss+=.6*((lse-gy)+.4*F.softplus(1.+by-gy)).mean()
  # Protect correct native classification margins from the source model,
  # including the final token/EOS. Whole-word loss remains the main objective.
  ac,ma=cm(anchor,d,z);keep=am>0
  if keep.any():loss+=2.*F.relu(T.minimum(am[keep],T.full_like(am[keep],1.))-ma[keep]).mean()
  loss+=.35*ac.mean()
  # The head must continue using real CORE features, not memorize constant
  # output preferences. Mismatched context is a detached negative reference.
  a,ix,mask,nb=tables["subject"];j=choose_rows(len(ix),nb,rng,8);v=subset(a,ix[j].flatten())
  sw,perm=shuffle(v,rng);cc,_=cm(v,d,z);cw,_=cm(sw,d,z);valid=(v[7]!=v[7][perm])&mask[j].flatten()
  if valid.any():loss+=.12*F.softplus(.5+cc[valid]-cw[valid].detach()).mean()
  loss+=.01*((d-d0).square().mean()+(z-z0).square().mean())
  opt.zero_grad();loss.backward()
  if phase=="new_channels_only":
   d.grad[:,:64].zero_();z.grad[:,:,:64].zero_();z.grad[:,:,128].zero_()
  grad=float(T.nn.utils.clip_grad_norm_([d,z],3.));assert math.isfinite(grad) and grad>0
  opt.step()
  with T.no_grad():
   if phase=="new_channels_only":
    d[:,:64].copy_(fixed_d);z[:,:,:64].copy_(fixed_z);z[:,:,128].copy_(fixed_bias)
  hist.append(float(loss.detach()))
 if not hist:return None
 # Select a single physical interpolation by complete-word token margins,
 # rather than the previous aggressive continuous training trajectory.
 opts=[]
 probes={}
 for k,(a,ix,mask,nb) in tables.items():
  g=T.Generator().manual_seed(528+len(k)+rnd)
  j=choose_rows(len(ix),nb,g,min(96,len(ix)))
  probes[k]=(a,ix[j],mask[j])
 with T.no_grad():
  for alpha in (1.,.5,.25,.125):
   dd=(d0+alpha*(d-d0)).half().float();zz=(z0+alpha*(z-z0)).half().float()
   # Previously trained extra down channels have no initial output influence.
   # The interpolation scales their actual residual update together with all
   # other weights; no change to old channels during the frozen phase.
   if phase=="new_channels_only":assert T.equal(dd[:,:64],fixed_d) and T.equal(zz[:,:,:64],fixed_z) and T.equal(zz[:,:,128],fixed_bias)
   _,mm=cm(anchor,dd,zz);lost=int(((am>0)&(mm<=0)).sum())
   stats={};worst=0.
   for k,(a,ix,mask) in probes.items():
    c,m=cm(subset(a,ix.flatten()),dd,zz);c=c.reshape(ix.shape);m=m.reshape(ix.shape)
    stats[k]=int(((m>0)|~mask).all(1).sum());worst+=float(m.masked_fill(~mask,1e9).min(1).values.mean())
   key=(-lost,stats["sentence"],stats["subject"]+stats["action"]+stats["object"],stats["class"],worst)
   opts.append((key,alpha,pack(dd,zz),stats,lost))
 best=max(opts,key=lambda x:x[0])
 return best[2],dict(steps=len(hist),phase=phase,lr_scale=scale,alpha=best[1],word_proxy=best[3],anchor_lost=best[4],start_loss=hist[0],end_loss=hist[-1],reused_extra_directions=explore is not None)
def store_selected(src,record):
 dst=Q/"selected";tmp=Q/"selected-next";prev=Q/"selected-prev"
 shutil.rmtree(tmp,ignore_errors=True);shutil.copytree(src,tmp);save(tmp/"SELECTION.json",record)
 shutil.rmtree(prev,ignore_errors=True)
 if dst.exists():dst.rename(prev)
 tmp.rename(dst);shutil.rmtree(prev,ignore_errors=True)
 return dst
def main():
 assert_inputs()
 base=rows_at(SRC/"generation");bm=measure(base);assert len(base)==568 and bm["correct_role_words"]==185 and bm["exact"]==16
 sd,sz=loadw(SRC/"HEAD128");nd,nz=loadw(HEAD);ed,ez=loadw(SRC/"HEAD128_exploratory")
 assert T.equal(sd[:,:64],nd) and T.equal(sz[:,:,:64],nz[:,:,:64]) and T.equal(sz[:,:,128],nz[:,:,64]) and not T.count_nonzero(sz[:,:,64:128])
 initial=Q/"initial";initial.mkdir();atomic(initial/"HEAD",(SRC/"HEAD128").read_bytes());atomic(Q/"BANK.c3pk",BANK.read_bytes())
 # Fully reproduce the wide initialized model, with the exact current CORE.
 assert eval_batches(BANK,initial/"HEAD",initial/"generation",range(71),900)
 gen0=rows_at(initial/"generation");assert len(gen0)==568
 assert all(gen0[k]["tokens"]==base[k]["tokens"] for k in base)
 aa=[fixed_features(k) for k in (0,1)]
 audit=[score_all(t,sd,sz) for t in aa];ca0=dependence(aa[1],sd,sz)
 assert audit[0]["correct"]==991 and abs(audit[0]["ce"]-.5449245111673757)<.003
 anchor=anchor_mask(aa,base)
 rec=dict(head_sha=digest(initial/"HEAD"),bank_sha=digest(BANK),metrics=bm,token_audit=audit,causal=ca0,round=0,phase="initial")
 selected=store_selected(initial,rec)
 report=dict(status="running",source_run=49092726100,source_artifact=16671291063,core_frozen=True,train_only=True,production_promotion=False,head_parameters=130682,head_bytes=262132,physical_weight_bpp=0.6443202598422182,initial=rec,selected=rec,rounds=[],limitations="TRAIN-only continuation of rank128 HEAD. First phase preserves inherited rank64 weights and bias exactly. Second phase trains entire HEAD on unchanged CORE. Exploratory epoch4 new input directions reused only on first trial, never promoted without native free generation. No independent generalization or production promotion.")
 save(Q/"REPORT.json",report);print("HEAD128_INITIAL",json.dumps(rec),flush=True)
 # Reserve enough time for native full evaluations. First ~half of available
 # training time is frozen; switch by elapsed time, not an arbitrary score.
 switch=time.time()+max(900.,(left()-700.)*.48)
 for rnd in range(1,1000):
  if left()<850:break
  tick=time.time();old=rows_at(selected/"generation");rec=read(selected/"SELECTION.json")
  phase="new_channels_only" if time.time()<switch else "full_head"
  tables=make_tables(aa,old);errors=rollout_desc(old,96)
  hard=(native_features(BANK,[x[:5] for x in errors]),T.tensor([UM[x[5]] for x in errors])) if errors else None
  result=learn(selected/"HEAD",aa,tables,anchor,hard,sd,sz,phase,rnd,(ed,ez) if rnd==1 else None)
  if result is None:break
  raw,info=result;p=Q/"trial";shutil.rmtree(p,ignore_errors=True);p.mkdir();atomic(p/"HEAD",raw)
  dd,zz=loadw(p/"HEAD");assert len(raw)==262132
  if phase=="new_channels_only":assert T.equal(dd[:,:64],sd[:,:64]) and T.equal(zz[:,:,:64],sz[:,:,:64]) and T.equal(zz[:,:,128],sz[:,:,128])
  ev=dict(round=rnd,phase=phase,parent_head=rec["head_sha"],head_sha=digest(p/"HEAD"),training=info,accepted=False,token_audit=[score_all(t,dd,zz) for t in aa],causal=dependence(aa[1],dd,zz))
  if ev["head_sha"]==rec["head_sha"]:ev["reason"]="no_physical_change"
  elif eval_batches(BANK,p/"HEAD",p/"generation",range(71),150):
   rows=rows_at(p/"generation");assert len(rows)==568
   cmp=compare(rows,old);orig=compare(rows,base);m=cmp["new"];n=cmp["old"];ev.update(generation=m,comparison=cmp,origin_comparison=orig)
   gain=m["complete_sentences"]>n["complete_sentences"] or (m["complete_sentences"]==n["complete_sentences"] and m["correct_role_words"]>n["correct_role_words"])
   preserve=m["exact"]>=n["exact"] and not cmp["lost_exact"] and not orig["lost_exact"] and m["utf8"]>=bm["utf8"] and m["special"]<=bm["special"] and m["repeat"]<=bm["repeat"]+5
   ca=ev["causal"];leg=ev["token_audit"][0]
   causal_ok=ca["gap"]>=max(.85*ca0["gap"],.85*rec["causal"]["gap"])
   legacy_ok=leg["correct"]>=audit[0]["correct"]-25 and leg["ce"]<=audit[0]["ce"]+.15
   ev.update(gain=gain,preserve=preserve,causal_ok=causal_ok,legacy_ok=legacy_ok)
   if gain and preserve and causal_ok and legacy_ok:
    nxt=dict(head_sha=ev["head_sha"],bank_sha=digest(BANK),metrics=m,token_audit=ev["token_audit"],causal=ca,round=rnd,phase=phase)
    selected=store_selected(p,nxt);report["selected"]=nxt;ev["accepted"]=True
   else:ev["reason"]="full_generation_or_guard"
   # Preserve all complete candidate evidence for diagnosis of capacity.
   dest=Q/f"round_{rnd:03d}";shutil.copytree(p,dest)
  else:ev["reason"]="budget_partial"
  ev["seconds"]=time.time()-tick;report["rounds"].append(ev);report["remaining_seconds"]=max(0,int(left()));save(Q/"REPORT.json",report)
  print("HEAD128_ROUND",json.dumps(ev,ensure_ascii=False),flush=True)
  if ev.get("reason")=="budget_partial":break
 report["status"]="complete";report["accepted_count"]=sum(x["accepted"] for x in report["rounds"]);report["steps"]=sum(x["training"]["steps"] for x in report["rounds"])
 rows=rows_at(selected/"generation");report["examples"]=[dict(prompt=v["prompt"],reference=v["reference"],before=base[k]["text"],after=v["text"],mode=v["mode"]) for k,v in rows.items() if v["tokens"]!=base[k]["tokens"]][:30]
 assert digest(selected/"HEAD")==report["selected"]["head_sha"] and digest(BANK)==REQC["bank"] and digest(SRC/"HEAD128")==REQC["wide_seed"]
 save(Q/"REPORT.json",report);print("HEAD128_RESULT",json.dumps({k:report[k] for k in ("status","initial","selected","accepted_count","steps","physical_weight_bpp","examples")},ensure_ascii=False),flush=True)
 assert_inputs()
if __name__=="__main__":main()
