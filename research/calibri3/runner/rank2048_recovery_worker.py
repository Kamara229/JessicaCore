"""Rank2048 research: stage1 frozen CORE, stage2 joint physical CORE and HEAD.
Output support unchanged at265. No production promotion or claims of budget compliance.
"""
import wide_night_worker as wn
from primary_words_worker import *
import head_direct_worker as hd
import joint_shadow as js
import shutil
Q=O/"rank2048_recovery";Q.mkdir(exist_ok=True)
SRC=O/"rank2048_recovery_source";SOURCE=read(SRC/"SOURCE.json");SRCREC=read(SRC/"SELECTION.json");ORIGIN=SOURCE["origin"]
REQ=read(ROOT/"research/calibri3/runner/RANK2048_RECOVERY_REQUEST.json")
NIGHT_STAGE=int(os.environ["RANK2048_RECOVERY_STAGE"]);STAGE=2
assert REQ["budget_minutes"]==480 and REQ["train_only"] and not REQ["production_promotion"] and NIGHT_STAGE in (1,2)
BANK=SRC/"BANK.c3pk";HEAD=SRC/"HEAD";assert digest(BANK)==SRCREC["bank_sha"] and digest(HEAD)==SRCREC["head_sha"]
assert ORIGIN["bank_sha"]==REQ["bank"] and ORIGIN["head_sha"]==REQ["head"]
def load(p):
 raw=p.read_bytes();magic,v,n=struct.unpack_from("<4sII",raw);assert magic in (b"C3L3",b"C3L4") and v==53248 and n==265
 r=128 if magic==b"C3L3" else 2048;off=12;dd=[];zz=[];ii=[]
 for k in range(2):
  b=2*r*320;dd.append(np.frombuffer(raw[off:off+b],"<f2").astype("f4").reshape(r,320));off+=b
  rows=[];ids=[]
  for j in range(n):
   ids.append(struct.unpack_from("<H",raw,off)[0]);rows.append(np.frombuffer(raw[off+2:off+2*(r+2)],"<f2").astype("f4"));off+=2*(r+2)
  zz.append(np.stack(rows));ii.append(ids)
 assert off==len(raw) and ii[0]==ii[1]==sorted(set(ii[0]))
 return ii[0],T.tensor(np.stack(dd)),T.tensor(np.stack(zz))
IDSX,dold,zold=load(HEAD);OLD=sorted(set(hd.IDS));NEW=sorted(set(IDSX)-set(OLD));assert len(OLD)==189 and len(NEW)==76
def pack(d,z):
 dd=d.detach().numpy().astype("<f2");zz=z.detach().numpy().astype("<f2");assert np.isfinite(dd).all() and np.isfinite(zz).all()
 raw=struct.pack("<4sII",b"C3L4",53248,len(IDSX))
 for k in range(2):raw+=dd[k].tobytes()+b"".join(struct.pack("<H",y)+zz[k,j].tobytes() for j,y in enumerate(IDSX))
 assert len(raw)==4794452
 return raw
# Two authored variants of every original TRAIN prompt. Same targets,
# no additions to output support. Original 12 HOLDOUT prompts remain unused.
VARIANTS=[
 ("Здравствуй!","Приветствую тебя!"),
 ("Представься, пожалуйста.","Скажи, как тебя зовут."),
 ("Что ты за модель?","Расскажи, кто ты."),
 ("Как у тебя дела?","Всё ли у тебя хорошо?"),
 ("Расскажи, что содержит книга.","Для чего нужна книга?"),
 ("Мама и ручка: что делает мама?","Опиши, как мама берёт ручку."),
 ("Папа несёт книгу. Повтори.","Напиши про папу, который несёт книгу."),
 ("Книгу читает девочка. Скажи об этом.","Расскажи про девочку, читающую книгу."),
 ("Опиши мальчика с мячом.","Мальчик держит мяч. Напиши это."),
 ("Учитель и тетрадь: составь фразу.","Напиши, как учитель берёт тетрадь."),
 ("Олег читает газету. Повтори фразу.","Газета, Олег, чтение: составь предложение."),
 ("Врач и чашка: составь фразу.","Напиши, как врач держит чашку."),
 ("Мама несёт сумку. Напиши это.","Составь фразу про маму с сумкой."),
 ("Чему равна сумма двух и двух?","Вычисли два плюс два."),
 ("Снег какого цвета?","Скажи, какой цвет у снега."),
 ("Трава какого цвета?","Скажи, какой цвет у травы."),
 ("Расскажи, что человек пьёт.","Человек и вода: составь фразу."),
 ("Что читают люди?","Расскажи о том, что люди читают книги."),
 ("Закончи предложение о маме с книгой.","Напиши, как мама берёт книгу."),
 ("Девочка, книга, чтение: напиши фразу.","Расскажи о читающей книгу девочке."),
 ("Напиши, как папа держит ручку.","Папа и ручка: составь предложение."),
 ("Анна читает книгу. Напиши фразу.","Расскажи об Анне, читающей книгу."),
 ("Скажи слова благодарности.","Вырази благодарность."),
 ("Скажи прощальные слова.","Что говорят при прощании?"),
 ("Напиши фразу о ярком солнце.","Расскажи, как светит солнце."),
 ("Мальчик читает книгу. Скажи это.","Напиши о мальчике, читающем книгу."),
 ("Мама и чашка: составь фразу.","Напиши, как мама держит чашку."),
 ("Что читает Олег?","Расскажи про Олега, читающего газету."),
 ("Папа читает книгу. Повтори.","Расскажи про папу, читающего книгу."),
 ("Зачем нужна вода?","Расскажи о значении воды для жизни."),
 ("Перечисли три цвета.","Приведи примеры трёх цветов."),
 ("Чем ты занимаешься?","Расскажи о своих возможностях.")
]
assert len(VARIANTS)==len(wn.TRAIN)==32
AUG_ITEMS=[(p,wn.TRAIN[i][1]) for i,v in enumerate(VARIANTS) for p in v]
# Entirely separate fresh diagnostics (not used for gradients or selection).
FRESH_ITEMS=[
 ("Поприветствуй меня.","Привет."),("Какое у тебя имя?","Меня зовут Calibri."),
 ("Ты какая модель?","Я модель Calibri."),("Как поживаешь?","У меня всё хорошо."),
 ("Что можно найти в книге?","Книга содержит текст."),("Ручка у мамы. Что она делает?","Мама берёт ручку."),
 ("Кто несёт книгу, если это папа?","Папа несёт книгу."),("Девочка с книгой читает. Опиши это.","Девочка читает книгу."),
 ("Какого цвета бывает белый снег?","Снег белый."),("Какого цвета зелёная трава?","Трава зелёная."),
 ("Какую жидкость пьёт человек?","Человек пьёт воду."),("Почему вода важна?","Вода нужна для жизни."),
 ("Перечисли красный, синий и зелёный.","Красный, синий, зелёный."),("Скажи спасибо за помощь.","Спасибо за помощь."),
 ("До встречи!","До свидания."),("Ты можешь отвечать на вопросы?","Я отвечаю на вопросы."),
 ("Кто читает газету: Олег или папа?","Олег читает газету."),("Назови результат сложения 2 и 2.","Два плюс два равно четырём."),
 ("Сумку несёт мама. Напиши предложение.","Мама несёт сумку."),("Что делает Анна, когда читает книгу?","Анна читает книгу."),
 ("Солнце светит. Как именно?","Солнце светит ярко."),("Опиши врача, держащего чашку.","Врач держит чашку."),
 ("Мальчик читает. Что он читает?","Мальчик читает книгу."),("Папа держит ручку. Составь предложение.","Папа держит ручку.")
]
assert not ({p for p,g in AUG_ITEMS+wn.TRAIN}&{p for p,g in FRESH_ITEMS+wn.HOLDOUT})
AUG=wn.natural_plan(AUG_ITEMS,30000);FRESH=wn.natural_plan(FRESH_ITEMS,40000)
D0,ZX=dold,zold
assert D0.shape==(2,2048,320)
NAT=[];NG=[]
for i,p,g,q,cap in wn.NATURAL_TRAIN+(AUG if NIGHT_STAGE==2 else []):
 for mode in (0,1):
  ix=[]
  for j,y in enumerate(g):
   slot=j%2 if mode else 0;ix.append(len(NAT));NAT.append((tuple(p+g[:j-slot]),slot,y,1.,j==0))
  NG.append(ix)
assert len(NAT)==(568 if NIGHT_STAGE==1 else 1704) and len(NG)==(64 if NIGHT_STAGE==1 else 192)
# Every pointer recipient, residual recipient, target and corrected output
# is inside the compact union. Untouched logits retain their exact mass.
U=sorted(set(hd.U)|set(IDSX)|{i for p,s,y,w,first in NAT for i in p});UM={v:i for i,v in enumerate(U)};UI=np.array(U);HI=T.tensor([UM[y] for y in IDSX]);OUT=np.ones(53248,bool);OUT[UI]=False
hd.U=U;hd.UM=UM;hd.UI=UI;hd.HI=HI;hd.RI=T.tensor([UM[y] for y in hd.RIDS]);hd.OUT=OUT
def features(desc,bank=None):
 if bank is None:bank=BANK
 rows=[]
 for off in range(0,len(desc),96):
  if left()<700:raise RuntimeError("insufficient feature budget")
  batch=desc[off:off+96];ps=list(dict.fromkeys(p for p,s,y,w,f in batch));cache={}
  for k in range(0,len(ps),24):
   pp=ps[k:k+24];cache.update(zip(pp,native_read(bank,[list(p) for p in pp])))
  for p,s,y,w,f in batch:
   q,b,ctx=cache[p];v=b[s];x,lp,rr=hd.pointer(list(p),q,ctx,s)
   rows.append((x,v[UI],np.float32(np.logaddexp.reduce(v[OUT].astype("f8"))),np.float32(v[OUT].max()),lp,rr,s,UM[y],np.float32(w),f,y==2,y in NEW))
 return tuple(T.from_numpy(np.array(v)) for v in zip(*rows))
def scores(a,d,z):
 x,base,ol,om,lp,rr,slot,*_=a
 # Slot-wise GEMM avoids materializing batch x rank x 320.
 sd=ste(d);sz=ste(z);delta=T.zeros(len(x),len(IDSX),dtype=x.dtype)
 for k in (0,1):
  ix=T.where(slot==k)[0]
  if len(ix):delta=delta.index_copy(0,ix,F.linear(F.gelu(F.linear(x[ix],sd[k])),sz[k,:,:2048],sz[k,:,2048]))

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

def select_mids(bank,rnd):
 core=(R/"CORE.bin").read_bytes();end=12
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
 net.head=[(T.tensor(IDSX),js.ste(d[k]),js.ste(z[k,:,:2048]),js.ste(z[k,:,2048])) for k in (0,1)]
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
 natural=sample(wn.NATURAL_TRAIN,5)+sample(AUG,5)
 for i,p,g,q,cap in natural:
  for mode in (0,1):
   seq=[(tuple(p+g[:j-(j%2 if mode else 0)]),j%2 if mode else 0,y) for j,y in enumerate(g)]
   chosen.append(("natural",2.0,seq))
 assert chosen
 return chosen
def joint_step(bank,head,rows,phase,rnd):
 mids,end=select_mids(bank,rnd);raw0=bank.read_bytes()
 net=js.Shadow(mids);restore_coords(net,raw0)
 assert net.serialize(coordvec(net))==raw0,"bank restoration mismatch"
 init=[p.detach().clone() for p in net.params]
 ids,d0,z0=load(head);assert ids==IDSX and d0.shape==(2,2048,320);d=d0.clone().requires_grad_();z=z0.clone().requires_grad_()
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
 scale=[.10,.18,.25,.35][rnd%4]
 opt=T.optim.Adam([dict(params=net.params,lr=.003*scale),dict(params=[d],lr=.00006*scale),dict(params=[z],lr=.00022*scale)])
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
   loss=w*(c.mean()+.70*F.softplus(1.+(-m).logsumexp(0)-math.log(len(g)))+.25*T.stack(coreloss).mean())/len(jj)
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
   hh=pack(d,z);key=(counts["klass"],counts["natural"]+counts["focus"],marg,-score0)
   options.append((key,alpha,b,hh,counts))
 assert options
 best=max(options,key=lambda x:x[0]);_,alpha,b,hh,counts=best
 assert len(b)==len(raw0) and len(hh)==head.stat().st_size
 changed=sum(int(np.sum(np.frombuffer(b[a:e],"<u2")!=np.frombuffer(raw0[a:e],"<u2"))) for i in net.mids for a,_,e in [net.rec[i][4:]])
 return b,hh,dict(layers=list(range(8,end+1)),matrix_ids=list(mids),core_coordinates=sum(x.numel() for x in net.params),changed_core_coordinates=changed,changed_head_bytes=sum(a!=b for a,b in zip(hh,head.read_bytes())),native_parity_error=err,steps=len(history),history=history,groups=len(chosen),prefixes=len(ps),scale=scale,alpha=alpha,word_proxy=counts,core_auxiliary_weight=.25,epochs=1,stage=STAGE)

def objective(rec):
 n=rec["natural"];m=rec["metrics"];l=rec["legacy"]
 return 10*n["exact"]+.25*n["prefix_tokens"]+m["correct_role_words"]+.8*l["correct"]-0.25*m["repeat"]-.1*n["early_eos"]+0.5*m["utf8"]+3*m["complete_sentences"]+ (4*rec.get("augmented",{}).get("exact",0)+.10*rec.get("augmented",{}).get("prefix_tokens",0) if NIGHT_STAGE==2 else 0)
def probe_legacy(bank,head):
 rng=np.random.default_rng(931);ix=sorted(rng.choice(len(DES[0]),192,replace=False).tolist())
 # Full 1232 audited separately in stage1. Fixed native 192 rows across joint rounds.
 desc=[DES[0][i] for i in ix];vals=[]
 for j in range(0,len(desc),24):
  pp=desc[j:j+24];rr=native_read(bank,[list(p) for p,s,y,w,f in pp],head)
  vals.extend((score(v[1][s],y),w) for (p,s,y,w,f),v in zip(pp,rr))
 return dict(rows=len(vals),correct=sum(m>0 for (c,m),w in vals),ce=sum(c*w for (c,m),w in vals)/sum(w for (c,m),w in vals))
def metrics_pair(bank,head,trial,base,ref_legacy):
 if not eval_batches(bank,head,trial/"generation",range(71),200):return None
 rows=rows_at(trial/"generation");assert len(rows)==568;m=measure(rows);cmp=compare(rows,base)
 nt=wn.natural_eval(bank,head,wn.NATURAL_TRAIN);n=wn.natural_metrics(nt);save(trial/"natural_train.json",nt)
 ids,d,z=load(head)
 if NIGHT_STAGE==1:
  ca=dependence(A[1],d,z);la=audit(A[0],d,z);au=[la,audit(A[1],d,z),audit(A[2],d,z)]
 else:
  # Exact native first-prefix states from the candidate's actual changed CORE.
  a=features([x for x in DES[1] if x[4]],bank);ca=dependence(a,d,z);au=None
 leg=probe_legacy(bank,head)
 r=dict(bank_sha=digest(bank),head_sha=digest(head),metrics=m,natural=n,legacy=leg,causal=ca,comparison=cmp)
 if au is not None:r["audit"]=au
 if NIGHT_STAGE==2:
  aug=wn.natural_eval(bank,head,AUG);r["augmented"]=wn.natural_metrics(aug);save(trial/"augmented_train.json",aug)
 r["objective"]=objective(r)
 return r
def preserve(rec,initial):
 m=rec["metrics"];n=rec["natural"];c=rec["causal"];l=rec["legacy"]
 return (rec["comparison"]["lost_exact"]<=1 and m["exact_class"]>=16 and m["complete_sentences"]>=ORIGIN["metrics"]["complete_sentences"]-1 and m["correct_role_words"]>=ORIGIN["metrics"]["correct_role_words"]-8 and m["utf8"]>=ORIGIN["metrics"]["utf8"] and m["special"]==0 and n["special"]==0 and n["exact"]>=ORIGIN["natural"]["exact"] and c["gap"]>=.95*initial["causal"]["gap"] and l["correct"]>=initial["legacy"]["correct"]-2 and l["ce"]<=initial["legacy"]["ce"]+.05)
def main():
 global A
 assert_inputs()
 base=rows_at(SRC/"generation");bm=measure(base);assert len(base)==568 and bm==SRCREC["metrics"]
 initial=Q/"initial";initial.mkdir();atomic(initial/"BANK.c3pk",BANK.read_bytes());atomic(initial/"HEAD",pack(D0,ZX))
 ps=[list(x[1]) for x in wn.NATURAL_TRAIN[:12]]+[list(x[1]) for x in PLAN[:8]]
 old=native_read(BANK,ps,HEAD);new=native_read(BANK,ps,initial/"HEAD")
 assert all(np.array_equal(a[1],b[1]) for a,b in zip(old,new)),"zero expansion parity"
 assert eval_batches(BANK,initial/"HEAD",initial/"generation",range(71),200)
 rows=rows_at(initial/"generation");assert len(rows)==568 and all(rows[k]["tokens"]==base[k]["tokens"] for k in base)
 nt=wn.natural_eval(BANK,initial/"HEAD",wn.NATURAL_TRAIN);n=wn.natural_metrics(nt);assert n==SRCREC["natural"];save(initial/"natural_train.json",nt)
 # Initialize a recoverable physical checkpoint before expensive feature construction.
 bpp=8*(read(O/"PREPARED.json")["serialized_weight_bytes"]+4794452-131828)/133693440
 leg=probe_legacy(BANK,initial/"HEAD");af=features([x for x in DES[1] if x[4]],BANK);ca=dependence(af,D0,ZX)
 rec=dict(bank_sha=digest(BANK),head_sha=digest(initial/"HEAD"),metrics=bm,natural=n,legacy=leg,causal=ca,round=0);
 if NIGHT_STAGE==2:
  aug=wn.natural_eval(BANK,initial/"HEAD",AUG);rec["augmented"]=wn.natural_metrics(aug);save(initial/"augmented_train.json",aug)
 rec["objective"]=objective(rec)
 selected=checkpoint(initial,rec);startrec=rec
 report=dict(status="running",stage=NIGHT_STAGE,request_id=REQ["request_id"],source=SOURCE["source"],origin=ORIGIN,previous_stages=SOURCE["history"],initial=rec,selected=rec,rounds=[],train_only=True,production_promotion=False,rank=2048,output_rows=265,head_parameters=2396690,head_bytes=4794452,physical_weight_bpp=bpp,target_bpp=.7,over_target=bpp>.7,zero_parity_contexts=len(ps),limitations="Research FP16 expansion exceeds 0.7 bpp; no production promotion. Stage1 trains HEAD only; stage2 trains physical compressed codebooks/scales in CORE L8-L12 and HEAD jointly. Layers1-7, routing, tokenizer and CONTEXT remain frozen. Stage1 recovery using original TRAIN; stage2 64 additional authored paraphrases of original 32 TRAIN examples, plus original replay. 12 prior and 24 fresh diagnostic prompts excluded from training and selection. No claim of open-domain generalization.")
 save(Q/"REPORT.json",report);print("RECOVERY2048_INITIAL",json.dumps(rec),flush=True)
 if NIGHT_STAGE==1:
  A=[features(DES[0]),features(DES[1]),features(NAT)]
  for data,desc in zip(A,(DES[0],DES[1],NAT)):
   ix=list(range(min(16,len(desc))));v=native_read(BANK,[list(desc[j][0]) for j in ix],initial/"HEAD")
   c,m=cm(subset(data,T.tensor(ix)),D0,ZX);gold=[score(x[1][desc[j][1]],desc[j][2]) for j,x in zip(ix,v)]
   err=max(max(abs(float(c[j])-gold[j][0]),abs(float(m[j])-gold[j][1])) for j in ix);assert err<.005,err
  report["initial_audit"]=[audit(x,D0,ZX) for x in A];save(Q/"REPORT.json",report)
  dd=D0.clone().requires_grad_();zz=ZX.clone().requires_grad_()
  rng=T.Generator().manual_seed(20482026)
  opt=T.optim.Adam([dict(params=[dd],lr=.000035),dict(params=[zz],lr=.00012)])
  # Protect successful pre-expansion tokens with fixed reference margins.
  pos=[];marg=[]
  with T.no_grad():
   for a in A:
    ms=T.cat([cm(subset(a,T.arange(j,min(j+96,len(a[0])))),D0,ZX)[1] for j in range(0,len(a[0]),96)])
    marg.append(ms);pos.append(T.where(ms>0)[0])
  for rnd in range(1,1000):
   if left()<1000:break
   steps=0;hist=[]
   for step in range(100):
    if left()<1000:break
    j=T.tensor([k for i in T.randint(len(NG),(12,),generator=rng).tolist() for k in NG[i]])
    loss=1.8*natural_loss(subset(A[2],j),dd,zz)
    for k in (0,1,2):
     ii=pos[k][T.randint(len(pos[k]),(64,),generator=rng)];_,mm=cm(subset(A[k],ii),dd,zz)
     loss+=2.0*F.relu(T.minimum(marg[k][ii],T.full_like(mm,1.))-mm).mean()
     if k<2:
      b=subset(A[k],T.randint(len(A[k][0]),(96,),generator=rng));c,m=cm(b,dd,zz)
      loss+=(2.5 if k==0 else 1.4)*((c+.25*F.softplus(.7-m))*b[8]).sum()/b[8].sum()
    loss+=.002*(dd[:,128:].square().mean()+zz[:,:,128:2048].square().mean())
    opt.zero_grad();loss.backward();grad=float(T.nn.utils.clip_grad_norm_([dd,zz],3.));assert math.isfinite(grad) and grad>0
    opt.step()
    with T.no_grad():
     dd[:,:128].copy_(D0[:,:128]+(dd[:,:128]-D0[:,:128]).clamp(-.025,.025))
     zz[:,:,:128].copy_(ZX[:,:,:128]+(zz[:,:,:128]-ZX[:,:,:128]).clamp(-.12,.12))
    hist.append(float(loss.detach()));steps+=1
   if not steps:break
   trial=Q/f"round_{rnd:03d}";trial.mkdir();atomic(trial/"HEAD",pack(dd,zz));atomic(trial/"BANK.c3pk",BANK.read_bytes())
   r=metrics_pair(BANK,trial/"HEAD",trial,base,leg);ev=dict(round=rnd,steps=steps,loss_start=hist[0],loss_end=hist[-1],accepted=False)
   if r is None:ev["reason"]="budget_partial"
   else:
    r.update(round=rnd,phase="head_only");ev.update(r);ev["preserve"]=preserve(r,startrec)
    if ev["preserve"] and r["objective"]>report["selected"]["objective"]:
     selected=checkpoint(trial,r);report["selected"]=r;ev["accepted"]=True
   report["rounds"].append(ev);save(Q/"REPORT.json",report);print("RECOVERY2048_ROUND",json.dumps(ev),flush=True)
   if r is None:break
 else:
  # Always continue the best verified stage1 pair. Optimize true native
  # tail CORE codebooks/scales and rank2048 HEAD on the same gradient.
  for rnd in range(1,1000):
   if left()<1400:break
   bank=selected/"BANK.c3pk";head=selected/"HEAD";rows=rows_at(selected/"generation");phase=("subject","action","object","sentence")[(rnd-1)%4]
   b,h,info=joint_step(bank,head,rows,phase,2000+rnd)
   trial=Q/f"round_{rnd:03d}";trial.mkdir();atomic(trial/"BANK.c3pk",b);atomic(trial/"HEAD",h)
   ev=dict(round=rnd,steps=info["steps"],joint=info,accepted=False)
   if info["changed_core_coordinates"] and info["changed_head_bytes"]:
    r=metrics_pair(trial/"BANK.c3pk",trial/"HEAD",trial,base,leg)
    if r is None:ev["reason"]="budget_partial"
    else:
     r.update(round=rnd,phase=phase);ev.update(r);ev["preserve"]=preserve(r,startrec)
     if ev["preserve"] and r["objective"]>report["selected"]["objective"]:
      selected=checkpoint(trial,r);report["selected"]=r;ev["accepted"]=True
   else:ev["reason"]="no_joint_change"
   report["rounds"].append(ev);save(Q/"REPORT.json",report);print("RECOVERY2048_ROUND",json.dumps(ev),flush=True)
   if ev.get("reason")=="budget_partial":break
 if left()>400:
  fresh=wn.natural_eval(selected/"BANK.c3pk",selected/"HEAD",FRESH);save(selected/"fresh_holdout.json",fresh);report["fresh_holdout"]=wn.natural_metrics(fresh);report["fresh_examples"]=[dict(prompt=x["prompt"],text=x["text"],reference=x["reference"],mode=x["mode"],exact=x["exact_tokens"]) for x in fresh]
  nh=wn.natural_eval(selected/"BANK.c3pk",selected/"HEAD",wn.NATURAL_HOLD);save(selected/"natural_holdout.json",nh);report["holdout"]=wn.natural_metrics(nh)
  report["holdout_examples"]=[dict(prompt=x["prompt"],text=x["text"],reference=x["reference"],mode=x["mode"]) for x in nh]
 report["status"]="complete";report["steps"]=sum(x["steps"] for x in report["rounds"]);report["accepted_count"]=sum(x["accepted"] for x in report["rounds"])
 report["examples"]=[dict(prompt=x["prompt"],text=x["text"],reference=x["reference"],mode=x["mode"],exact=x["exact_tokens"]) for x in read(selected/"natural_train.json")]
 assert digest(selected/"BANK.c3pk")==report["selected"]["bank_sha"] and digest(selected/"HEAD")==report["selected"]["head_sha"]
 save(Q/"REPORT.json",report);print("RECOVERY2048_RESULT",json.dumps({k:v for k,v in report.items() if k!="rounds"},ensure_ascii=False),flush=True);assert_inputs()
if __name__=="__main__":main()
