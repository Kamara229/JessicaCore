"""Two-hour native joint training with expanded rank128 HEAD and compressed CORE.
Single selected lineage, whole-word and CORE auxiliary losses, physical FP16 parity.
"""
from primary_words_worker import *
import joint_shadow as js
import head_width_worker as hw
import shutil
Q=O/"wide_night";Q.mkdir(exist_ok=True)
SRC=O/"wide_night_source";SRCREC=read(SRC/"SELECTION.json");SOURCE=read(SRC/"SOURCE.json")
REQJ=read(ROOT/"research/calibri3/runner/WIDE_NIGHT_REQUEST.json")
NIGHT_STAGE=int(os.environ["WIDE_NIGHT_STAGE"]);STAGE=2;ORIGIN=SOURCE["origin"]
assert REQJ["budget_minutes"]==480 and REQJ["train_only"] and not REQJ["production_promotion"]
assert digest(SRC/"BANK.c3pk")==SRCREC["bank_sha"] and ORIGIN["bank_sha"]==REQJ["bank"]
assert digest(SRC/"HEAD")==SRCREC["head_sha"] and ORIGIN["head_sha"]==REQJ["head"]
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
 core=(R/"CORE.bin").read_bytes();end=11 if NIGHT_STAGE==1 else 12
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
 for g in sample(bad,10)+sample(good,4):chosen.append(("focus",1.55,[DES[1][i][:3] for i in g["ix"]]))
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
 for i in rng.choice(len(DES[0]),10,replace=False):
  p,s,y,w,_=DES[0][int(i)];chosen.append(("legacy",.8,[(p,s,y)]))
 # Ordinary-language training prompts: actual native tokenizer prefixes and whole responses, both slots.
 natural=sample(NATURAL_TRAIN,6 if NIGHT_STAGE==1 else 8)
 for i,p,g,q,cap in natural:
  for mode in (0,1):
   seq=[(tuple(p+g[:j-(j%2 if mode else 0)]),j%2 if mode else 0,y) for j,y in enumerate(g)]
   chosen.append(("natural",1.25,seq))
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
 scale=[.18,.25,.35,.5][rnd%4]
 opt=T.optim.Adam([dict(params=net.params,lr=.003*scale),dict(params=[d],lr=.00005*scale),dict(params=[z],lr=.00040*scale)])
 history=[];rng=np.random.default_rng(7401+rnd)
 # A few accumulated joint mini-batches; each group is complete word or replay.
 order=rng.permutation(len(chosen))
 for off in range(0,len(order),5):
  if left()<900:break
  jj=order[off:off+5];opt.zero_grad();lsum=0.
  for j in jj:
   kind,w,g=chosen[int(j)];ces=[];margins=[];coreloss=[];actual=[];termination=[]
   # All tokens in a word share one differentiable group objective.
   for p,s,y in g:
    qq,bb=logits_joint(net,p,tail[p],d,z,True);q=qq[s];b=bb[s]
    rival=q.detach().clone();rival[y]=-T.inf;bad=int(rival.argmax())
    ces.append(q.logsumexp(0)-q[y]);margins.append(q[y]-q[bad])
    if kind=="natural" or kind=="focus":
     # Explicitly distinguish continuation from the genuine EOS target.
     termination.append(F.softplus(.7+q[2]-q[y]) if y!=2 else F.softplus(.7+q[bad]-q[2]))
    # Encourage CORE itself to rank the actual target rather than outsourcing
    # semantic discrimination entirely to the sparse correction in HEAD.
    br=b.detach().clone();br[y]=-T.inf;rb=int(br.argmax())
    coreloss.append(.35*(b.logsumexp(0)-b[y])+F.softplus(1.+b[rb]-b[y]))
    if (p,s,y) in hard:actual.append(F.softplus(1.+q[hard[(p,s,y)]]-q[y]))
   c=T.stack(ces);m=T.stack(margins)
   loss=w*(c.mean()+.70*F.softplus(1.+(-m).logsumexp(0)-math.log(len(g)))+.12*T.stack(coreloss).mean())/len(jj)
   if actual:loss+=.3*T.stack(actual).mean()/len(jj)
   if termination:loss+=.35*T.stack(termination).mean()/len(jj)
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
 probe=[g for g in chosen if g[0] in ("focus","class")];probe=probe[:12]+[g for g in probe if g[0]=="class"][:8]+[g for g in chosen if g[0]=="natural"][:6]
 options=[]
 with T.no_grad():
  for alpha in (1.,.5,.25,.125):
   if left()<750 and options:break
   b=net.serialize(startv+alpha*(endv-startv));restore_coords(net,b)
   d.copy_((d0+alpha*(dd-d0)).half().float());z.copy_((z0+alpha*(zz-z0)).half().float())
   counts=dict(focus=0,klass=0,natural=0);score0=0.;marg=0.
   for kind,w,g in probe:
    ms=[];cs=[]
    for p,s,y in g:
     q=logits_joint(net,p,tail[p],d,z)[s];r=q.clone();r[y]=-T.inf
     ms.append(float(q[y]-r.max()));cs.append(float(q.logsumexp(0)-q[y]))
    counts["klass" if kind=="class" else "natural" if kind=="natural" else "focus"]+=int(min(ms)>0)
    marg+=min(ms);score0+=float(np.mean(cs))
   hh=hw.pack(d,z);key=(counts["klass"],counts["natural"]+counts["focus"],marg,-score0)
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

# Small explicitly authored TRAIN extension, not a claim of open-domain knowledge.
# Holdout prompts are never used in gradients or selection.
TRAIN=[
 ("Привет!","Привет."),("Как тебя зовут?","Меня зовут Calibri."),("Кто ты?","Я модель Calibri."),("Как дела?","У меня всё хорошо."),("Что такое книга?","Книга содержит текст."),("Что делает мама с ручкой?","Мама берёт ручку."),("Скажи, что папа несёт книгу.","Папа несёт книгу."),("Кто читает книгу?","Девочка читает книгу."),("Что делает мальчик с мячом?","Мальчик держит мяч."),("Что делает учитель с тетрадью?","Учитель берёт тетрадь."),("Составь предложение: Олег, читает, газету.","Олег читает газету."),("Что делает врач с чашкой?","Врач держит чашку."),("Скажи: мама, несёт, сумку.","Мама несёт сумку."),("Сколько будет два плюс два?","Два плюс два равно четырём."),("Какого цвета снег?","Снег белый."),("Какого цвета трава?","Трава зелёная."),("Что пьёт человек?","Человек пьёт воду."),("Зачем люди читают?","Люди читают книги."),("Продолжи фразу: Мама берёт","Мама берёт книгу."),("Составь фразу про девочку и книгу.","Девочка читает книгу."),("Скажи одним предложением: папа держит ручку.","Папа держит ручку."),("Что делает Анна с книгой?","Анна читает книгу."),("Поблагодари меня.","Спасибо за помощь."),("Попрощайся со мной.","До свидания."),("Скажи, что солнце светит.","Солнце светит ярко."),("Расскажи, что делает мальчик.","Мальчик читает книгу."),("Составь предложение о маме и чашке.","Мама держит чашку."),("Что делает Олег с газетой?","Олег читает газету."),("Напиши предложение о папе и книге.","Папа читает книгу."),("Что такое вода?","Вода нужна для жизни."),("Назови три цвета.","Красный, синий, зелёный."),("Что ты умеешь?","Я отвечаю на вопросы.")
]
HOLDOUT=[
 ("Добрый день!","Добрый день."),("Назови своё имя.","Меня зовут Calibri."),("Как ты себя чувствуешь?","У меня всё хорошо."),("Составь предложение: мама, берёт, ручку.","Мама берёт ручку."),("Что делает папа с книгой?","Папа несёт книгу."),("Напиши фразу: девочка читает книгу.","Девочка читает книгу."),("Напиши, что мальчик держит мяч.","Мальчик держит мяч."),("Что делает Олег с газетой? Ответь предложением.","Олег читает газету."),("Назови цвет снега.","Снег белый."),("Как сказать спасибо?","Спасибо за помощь."),("Назови цвет травы.","Трава зелёная."),("Что нужно пить человеку?","Человек пьёт воду.")
]
def tokenize(s,mode):
 a=subprocess.check_output([str(W/"night_tok"),str(R/"TOKENIZER"),mode,s],text=True,timeout=10)
 return list(map(int,a.split()))
def natural_plan(items,offset):
 out=[]
 for i,(prompt,gold) in enumerate(items):
  p=tokenize(prompt,"chat");g=tokenize(gold,"encode")+[2]
  assert DEC(g,True).decode("utf8")==gold and 2 not in g[:-1] and len(p)+32<=256 and len(g)<=32
  out.append((offset+i,p,g,prompt,32))
 return out
NATURAL_TRAIN=natural_plan(TRAIN,10000);NATURAL_HOLD=natural_plan(HOLDOUT,20000)
def natural_eval(bank,head,plan):
 overlay=W/"night-overlay";overlay.mkdir(exist_ok=True)
 for q in R.iterdir():
  dest=overlay/q.name
  if dest.is_symlink():dest.unlink()
  assert not dest.exists();dest.symlink_to(head.resolve() if q.name=="HEAD" else q.resolve())
 oldr,oldn=gn.R,gn.native;out=[]
 try:
  gn.R=overlay
  gn.native=lambda m,bank,ps,mode: ([(z,c.reshape(-1)) for q,z,c in native_read(bank,ps,head)],0.)
  for i in range(0,len(plan),4):
   out+=gn.generate_batch(bank,plan[i:i+4],DEC)
 finally:gn.R=oldr;gn.native=oldn
 assert len(out)==2*len(plan)
 return out
def natural_metrics(rows):
 return dict(rows=len(rows),exact=sum(r["exact_tokens"] for r in rows),first=sum(r["first_correct"] for r in rows),prefix_tokens=sum(r["lcp"] for r in rows),reference_tokens=sum(len(r["reference_tokens"]) for r in rows),early_eos=sum(r["eos_before_canonical_length"] for r in rows),utf8=sum(r["utf8_strict"] for r in rows),repeat=sum(r["repeat_bigram_excess"]>0 for r in rows),special=sum(bool(r["unexpected_special"]) for r in rows),mean_words=float(np.mean([len(re.findall(r"[а-яёa-z]+",r["text"].casefold())) for r in rows])))
def joint_gain(m,n,u,v):
 # Completed canonical answers take priority; a longer wrong answer is
 # never by itself sufficient to accept a candidate.
 a=(m["complete_sentences"]+u["exact"],m["correct_role_words"]+u["prefix_tokens"]*.5)
 b=(n["complete_sentences"]+v["exact"],n["correct_role_words"]+v["prefix_tokens"]*.5)
 return a>b or (a==b and u["early_eos"]<v["early_eos"] and u["utf8"]>=v["utf8"] and u["repeat"]<=v["repeat"])
def main():
 assert_inputs()
 src=Q/"initial";shutil.copytree(SRC,src,dirs_exist_ok=True);base=rows_at(src/"generation");bm=measure(base);assert len(base)==568 and bm==SRCREC["metrics"]
 assert eval_batches(src/"BANK.c3pk",src/"HEAD",src/"reproduced",[0,35],100)
 for k,r in rows_at(src/"reproduced").items():assert r["tokens"]==base[k]["tokens"]
 bank=src/"BANK.c3pk";head=src/"HEAD";ca=core_dependence(bank,head);leg=legacy_probe(bank,head)
 nt=natural_eval(bank,head,NATURAL_TRAIN);nh=natural_eval(bank,head,NATURAL_HOLD)
 save(src/"natural_train.json",nt);save(src/"natural_holdout.json",nh)
 u0=natural_metrics(nt);h0=natural_metrics(nh)
 prepared=read(O/"PREPARED.json");bpp=8*(prepared["serialized_weight_bytes"]+262132-131828)/133693440;assert bpp<=.7
 rec=dict(bank_sha=digest(bank),head_sha=digest(head),metrics=bm,natural=u0,causal=ca,legacy=leg,round=0)
 selected=checkpoint_joint(src,rec)
 # Stage1 retains its origin metrics for stage2. The holdout is not used
 # in any acceptance decision or example sampling.
 origin=ORIGIN if NIGHT_STAGE==2 else rec
 if NIGHT_STAGE==2:assert "natural" in origin and "causal" in origin
 report=dict(status="running",stage=NIGHT_STAGE,request_id=REQJ["request_id"],source=SOURCE["source"],origin=origin,previous_stages=SOURCE["history"],initial=rec,holdout_initial=h0,selected=rec,rounds=[],train_only=True,production_promotion=False,physical_weight_bpp=bpp,limitations="32 authored natural TRAIN prompts and existing 568-row TRAIN generation. 12 separately authored diagnostic holdout prompts never used in optimization or selection; narrow paraphrase evaluation, not independent general intelligence. Joint compressed tail CORE and HEAD128; EOS margin, full-vocabulary whole-response supervision, native generation. No inference-time constraints.")
 save(Q/"REPORT.json",report);print("WIDE_NIGHT_INITIAL",json.dumps(rec),flush=True)
 screen=sorted(set(SCREEN)|{j//4 for j,g in enumerate(PLAN) if any(base[(g[0],k)]["exact_tokens"] for k in ("sequential","parallel"))})
 for rnd in range(1,10000):
  if left()<1250:break
  tick=time.time();old=rows_at(selected/"generation");bank=selected/"BANK.c3pk";head=selected/"HEAD";rec=read(selected/"SELECTION.json");phase=("subject","action","object","sentence")[(rnd-1)%4]
  cand=Q/"trial";shutil.rmtree(cand,ignore_errors=True);cand.mkdir()
  b,h,info=joint_step(bank,head,old,phase,rnd+1000*NIGHT_STAGE);atomic(cand/"BANK.c3pk",b);atomic(cand/"HEAD",h);cb=cand/"BANK.c3pk";ch=cand/"HEAD"
  ev=dict(round=rnd,phase=phase,parent_bank=digest(bank),parent_head=digest(head),bank_sha=digest(cb),head_sha=digest(ch),joint=info,accepted=False)
  if not info["changed_core_coordinates"] or not info["changed_head_bytes"]:ev["reason"]="no_joint_change"
  elif eval_batches(cb,ch,cand/"generation",screen,650):
   cmp=compare(rows_at(cand/"generation"),old);ev["screen"]=cmp
   if not cmp["lost_exact"] and left()>650:
    nt=natural_eval(cb,ch,NATURAL_TRAIN);u=natural_metrics(nt);save(cand/"natural_train.json",nt);ev["natural"]=u
    if (u["exact"]>rec["natural"]["exact"] or u["prefix_tokens"]>=rec["natural"]["prefix_tokens"]-2 or cmp["new"]["correct_role_words"]>cmp["old"]["correct_role_words"]) and left()>550:
     c=core_dependence(cb,ch);l=legacy_probe(cb,ch);ev.update(causal=c,legacy=l)
     if c["gap"]>=.85*origin["causal"]["gap"] and c["ce_gap"]>0 and l["correct"]>=origin["legacy"]["correct"]-5 and l["ce"]<=origin["legacy"]["ce"]+.12 and eval_batches(cb,ch,cand/"generation",[b for b in range(71) if b not in screen],220):
      new=rows_at(cand/"generation");cmp=compare(new,old);m,n=cmp["new"],cmp["old"];ev["full"]=cmp
      preserve=m["exact"]>=n["exact"] and not cmp["lost_exact"] and m["correct_role_words"]>=max(origin["metrics"]["correct_role_words"]-3,n["correct_role_words"]-3) and m["complete_sentences"]>=n["complete_sentences"] and m["utf8"]>=origin["metrics"]["utf8"]-3 and m["repeat"]<=origin["metrics"]["repeat"]+5 and m["special"]==0 and u["exact"]>=rec["natural"]["exact"] and u["special"]==0
      if len(new)==568 and preserve and joint_gain(m,n,u,rec["natural"]):
       nxt=dict(bank_sha=ev["bank_sha"],head_sha=ev["head_sha"],metrics=m,natural=u,causal=c,legacy=l,round=rnd,phase=phase)
       selected=checkpoint_joint(cand,nxt);report["selected"]=nxt;ev["accepted"]=True
      else:ev["reason"]="full_generation_gate"
      # Keep full candidate weights even if rejected.
      shutil.copytree(cand,Q/f"round_{rnd:03d}")
     else:ev["reason"]="causal_legacy_or_budget"
    else:ev["reason"]="natural_screen"
   else:ev["reason"]="exact_screen"
  else:ev["reason"]="budget"
  ev["seconds"]=time.time()-tick;report["rounds"].append(ev);report["remaining_seconds"]=max(0,int(left()));save(Q/"REPORT.json",report)
  print("WIDE_NIGHT_ROUND",json.dumps({k:v for k,v in ev.items() if k not in ("screen","full")},ensure_ascii=False),flush=True)
  if "full" in ev:print("WIDE_NIGHT_FULL",rnd,json.dumps(ev["full"]),flush=True)
 bank=selected/"BANK.c3pk";head=selected/"HEAD"
 if left()>150:
  nh=natural_eval(bank,head,NATURAL_HOLD);save(selected/"natural_holdout.json",nh);report["holdout_final"]=natural_metrics(nh)
  report["holdout_examples"]=[dict(prompt=r["prompt"],reference=r["reference"],text=r["text"],mode=r["mode"],eos=r["raw_eos"]) for r in nh]
 report["status"]="complete";report["accepted_count"]=sum(x["accepted"] for x in report["rounds"]);report["steps"]=sum(x["joint"]["steps"] for x in report["rounds"])
 report["natural_examples"]=[dict(prompt=r["prompt"],reference=r["reference"],text=r["text"],mode=r["mode"],eos=r["raw_eos"]) for r in read(selected/"natural_train.json")]
 assert digest(bank)==report["selected"]["bank_sha"] and digest(head)==report["selected"]["head_sha"]
 save(Q/"REPORT.json",report);print("WIDE_NIGHT_RESULT",json.dumps({k:report.get(k) for k in ("status","stage","initial","selected","accepted_count","steps","holdout_initial","holdout_final","physical_weight_bpp","natural_examples","holdout_examples")},ensure_ascii=False),flush=True)
 assert_inputs()
if __name__=="__main__":main()
