import wide_night_worker as wn
from primary_words_worker import *
import head_direct_worker as hd
import calibri41_arch_shadow as js
import shutil
Q=O/"calibri4_beta";Q.mkdir(exist_ok=True)
SRC=O/"calibri4_source";SOURCE=read(SRC/"SOURCE.json");SRCREC=read(SRC/"SELECTION.json");ORIGIN=SOURCE["origin"]
REQ=read(ROOT/"research/calibri3/runner/CALIBRI4_BETA_REQUEST.json")
NIGHT_STAGE=int(os.environ["CALIBRI4_STAGE"]);STAGE=3
assert REQ["budget_minutes"]==300 and REQ["train_only"] and not REQ["production_promotion"] and NIGHT_STAGE in (1,2)
BANK=SRC/"BANK.c3pk";HEAD=SRC/"HEAD";assert digest(BANK)==SRCREC["bank_sha"] and digest(HEAD)==SRCREC["head_sha"]
assert ORIGIN["bank_sha"]==REQ["bank"] and ORIGIN["head_sha"]==REQ["head"]
def load(p):
 raw=p.read_bytes();magic,v,n=struct.unpack_from("<4sII",raw);assert magic in (b"C3L5",b"C3L6") and v==53248 and n==265
 r=128 if magic==b"C3L3" else 2048;off=12;dd=[];zz=[];ii=[]
 for k in range(2):
  b=2*r*320;dd.append(np.frombuffer(raw[off:off+b],"<f2").astype("f4").reshape(r,320));off+=b
  rows=[];ids=[]
  for j in range(n):
   ids.append(struct.unpack_from("<H",raw,off)[0]);rows.append(np.frombuffer(raw[off+2:off+2*(r+2)],"<f2").astype("f4"));off+=2*(r+2)
  zz.append(np.stack(rows));ii.append(ids)
 gu=T.tensor(np.frombuffer(raw[off:off+1310720],"<f2").astype("f4").reshape(320,2048));off+=1310720
 beta=T.zeros(11520) if magic==b"C3L5" else T.tensor(np.frombuffer(raw[off:],"<f2").astype("f4"));off+=0 if magic==b"C3L5" else 23040
 assert off==len(raw) and beta.shape==(11520,) and ii[0]==ii[1]==sorted(set(ii[0]))
 return ii[0],T.tensor(np.stack(dd)),T.tensor(np.stack(zz)),gu,beta
IDSX,dold,zold,G0,B0=load(HEAD);OLD=sorted(set(hd.IDS));NEW=sorted(set(IDSX)-set(OLD));assert len(OLD)==189 and len(NEW)==76
def pack(d,z,gu,beta):
 dd=d.detach().numpy().astype("<f2");zz=z.detach().numpy().astype("<f2");gg=gu.detach().numpy().astype("<f2")
 assert np.isfinite(dd).all() and np.isfinite(zz).all() and np.isfinite(gg).all()
 raw=struct.pack("<4sII",b"C3L6",53248,len(IDSX))
 for k in range(2):raw+=dd[k].tobytes()+b"".join(struct.pack("<H",y)+zz[k,j].tobytes() for j,y in enumerate(IDSX))
 bb=beta.detach().numpy().astype("<f2");assert np.isfinite(bb).all()
 raw+=gg.tobytes()+bb.tobytes();assert len(raw)==6128212
 return raw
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

# Authored compositional TRAIN only. No external teacher, no evaluation reuse.
EXTRA_ITEMS=[
 ("Что растёт в саду?","В саду растут деревья."),
 ("Что можно увидеть ночью?","Ночью на небе видны звёзды."),
 ("Почему люди спят?","Сон помогает человеку отдыхать."),
 ("Что делает птица?","Птица летит по небу."),
 ("Для чего нужна ложка?","Ложкой едят суп."),
 ("Что делает ветер?","Ветер качает ветви деревьев."),
 ("Что делает кошка?","Кошка спит на диване."),
 ("Что нужно растениям?","Растениям нужны вода и свет."),
 ("Что происходит зимой?","Зимой бывает холодно."),
 ("Какой бывает дождь?","Дождь бывает сильным и слабым."),
 ("Зачем нужны часы?","Часы показывают время."),
 ("Что такое река?","Река течёт по земле."),
 ("Как передвигается рыба?","Рыба плавает в воде."),
 ("Для чего нужен телефон?","Телефон помогает людям общаться."),
 ("Что делает повар?","Повар готовит еду."),
 ("Для чего нужен автобус?","Автобус перевозит людей."),
 ("Что делает художник?","Художник рисует картины."),
 ("Что делает собака?","Собака бежит по двору."),
 ("Почему нужно мыть руки?","Чистые руки помогают сохранить здоровье."),
 ("Сколько будет три плюс два?","Три плюс два равно пяти."),
 ("Сколько будет пять минус два?","Пять минус два равно трём."),
 ("Как называется столица России?","Столица России называется Москва."),
 ("Что бывает после ночи?","После ночи наступает утро."),
 ("Что происходит с водой на морозе?","Вода замерзает и превращается в лёд.")
]
# Systematic subject/action/object combinations with varied wording.
for subject in ("Мальчик","Девочка","Мама","Папа","Учитель","Анна","Олег","Врач"):
 for verb,obj in (("читает","книгу"),("держит","карандаш"),("несёт","пакет"),("видит","машину"),("берёт","яблоко"),("рисует","круг")):
  EXTRA_ITEMS.append((f"Напиши фразу со словами: {subject.lower()}, {verb}, {obj}.",f"{subject} {verb} {obj}."))
assert len({p for p,g in EXTRA_ITEMS})==len(EXTRA_ITEMS)
assert not ({p for p,g in EXTRA_ITEMS}&{p for p,g in wn.TRAIN+wn.HOLDOUT+AUG_ITEMS+FRESH_ITEMS})
def plan64(items,offset):
 out=[]
 for i,(prompt,gold) in enumerate(items):
  p=wn.tokenize(prompt,"chat");g=wn.tokenize(gold,"encode")+[2]
  assert DEC(g,True).decode("utf8")==gold and 2 not in g[:-1] and len(p)+48<=256 and len(g)<=48
  out.append((offset+i,p,g,prompt,48))
 return out
EXTRA=plan64(EXTRA_ITEMS,50000)
TRAIN=wn.NATURAL_TRAIN+AUG+EXTRA
NAT=[];NG=[]
for i,p,g,q,cap in TRAIN:
 for mode in (0,1):
  ix=[]
  for j,y in enumerate(g):
   slot=j%2 if mode else 0;ix.append(len(NAT));NAT.append((tuple(p+g[:j-slot]),slot,y,1.,j==0))
  NG.append(ix)
U=sorted(set(hd.U)|set(IDSX)|{i for p,s,y,w,first in NAT for i in p}|{y for p,s,y,w,first in NAT});UM={v:i for i,v in enumerate(U)};UI=T.tensor(U);HI=T.tensor(IDSX);OUT=np.ones(53248,bool);OUT[np.array(U)]=False
hd.U=U;hd.UM=UM;hd.UI=np.array(U);hd.HI=T.tensor([UM[y] for y in IDSX]);hd.RI=T.tensor([UM[y] for y in hd.RIDS]);hd.OUT=OUT
# Extract tied embeddings from actual frozen codebook bank and exact recipe,
# not a new dense trained output table. Dense view only used for TRAIN.
def tied():
 net=js.Shadow(())
 e=T.cat((net.tied,net.new),0).contiguous()
 assert e.shape==(53248,320)
 return e
E=tied()
os.environ["C4_BETA_DEPTH"]="4"
def trace_call(fn,n):
 with tempfile.TemporaryDirectory(dir=W) as td:
  p=Path(td)/"trace";old=os.environ.get("C4_BETA_TRACE");os.environ["C4_BETA_TRACE"]=str(p)
  try:v=fn()
  finally:
   if old is None:os.environ.pop("C4_BETA_TRACE",None)
   else:os.environ["C4_BETA_TRACE"]=old
  x=np.fromfile(p,dtype="<f4").reshape(n,992);assert np.isfinite(x).all()
  return v,x
def features(desc,bank):
 rows=[]
 for off in range(0,len(desc),48):
  if left()<550:raise RuntimeError("insufficient feature budget")
  batch=desc[off:off+48];ps=list(dict.fromkeys(p for p,s,y,w,f in batch));cache={}
  for k in range(0,len(ps),12):
   pp=ps[k:k+12];v,trace=trace_call(lambda:native_read(bank,[list(p) for p in pp]),len(pp));cache.update(zip(pp,zip(v,trace)))
  for p,s,y,w,f in batch:
   (q,b,ctx),tr=cache[p];x,lp,rr=hd.pointer(list(p),q,ctx,s)
   pool=F.layer_norm(T.tensor(ctx),(320,)).mean(0).numpy()
   rows.append((x,b[s].copy(),lp,rr,pool,s,y,np.float32(w),f,y==2,y not in IDSX,tr.copy()))
 return tuple(T.from_numpy(np.array(v)) for v in zip(*rows))
def scores(a,d,z,gu,beta):
 x,base,lp,rr,pool,slot,*_=a
 sd=ste(d);sz=ste(z);sg=ste(gu)
 delta=T.zeros(len(x),265);globalv=T.zeros(len(x),320)
 for k in (0,1):
  ix=T.where(slot==k)[0]
  if len(ix):
   delta=delta.index_copy(0,ix,F.linear(F.gelu(F.linear(x[ix],sd[k])),sz[k,:,:2048],sz[k,:,2048]))
   tr=a[11][ix];be=ste(beta);bx=x[ix]+.25*pool[ix]
   bx=bx+be[:320]*F.layer_norm(tr[:,:320],(320,))+be[320:640]*F.layer_norm(tr[:,320:640],(320,))+be[640:960]*F.layer_norm(tr[:,640:960],(320,))+F.linear(tr[:,960:],be[1280:].reshape(320,32))
   depth=int(os.environ.get("C4_BETA_DEPTH","4"))
   anchor=bx
   for step in range(depth):
    dv=F.linear(F.gelu(F.linear(bx,sd[k])),sg)
    if step+1<depth:
     update=be[960:1280]*dv.tanh()
     bx=anchor+.5*(bx-anchor)+.5*update if os.environ.get("C41_ANCHORED")=="1" else bx+update
   globalv=globalv.index_copy(0,ix,dv)
 v=(base+F.linear(globalv,E)).index_add(1,HI,delta)
 normal=v.logsumexp(1)
 return v.index_copy(1,UI,T.logaddexp(v[:,UI],normal[:,None]+lp)+rr)
def cm(a,d,z,gu,beta):
 v=scores(a,d,z,gu,beta);y=a[6];gy=v.gather(1,y[:,None])[:,0]
 rival=v.masked_fill(F.one_hot(y,53248).bool(),-1e9).max(1).values
 return v.logsumexp(1)-gy,gy-rival
def lossfn(a,d,z,gu,beta):
 v=scores(a,d,z,gu,beta);y=a[6];gy=v.gather(1,y[:,None])[:,0];rv=v.masked_fill(F.one_hot(y,53248).bool(),-1e9).max(1).values
 eos=v[:,2];term=T.where(a[9],F.softplus(.7+rv-gy),F.softplus(.7+eos-gy))
 w=a[7]*(1.+.7*a[8].float()+.5*a[10].float())
 return ((v.logsumexp(1)-gy+.5*F.softplus(.7+rv-gy)+.3*term)*w).sum()/w.sum()
def dep(bank,head):
 rng=np.random.default_rng(7401);ps=[x for x in DES[1] if x[4]]
 v=[]
 for j in range(0,len(ps),16):
  a=ps[j:j+16];v.extend(x[1][s].copy() for (p,s,y,w,f),x in zip(a,native_read(bank,[list(p) for p,s,y,w,f in a],head)))
 ar=np.stack(v);y=np.array([p[2] for p in ps]);real=int((ar.argmax(1)==y).sum());out=[]
 for k in range(3):out.append(int((ar[rng.permutation(len(ar))].argmax(1)==y).sum()))
 return dict(real=dict(correct=real),shuffled=out,gap=real-float(np.mean(out)),note="Permutation of full native logits across prompts; new diagnostic, not comparable numerically to prior compact shuffle.")
def select_mids(bank,rnd):
 core=(R/"CORE.bin").read_bytes();end=12
 ids=[]
 for layer in range(7,end+1):
  a=struct.unpack_from("<34I",core,12+(layer-1)*(34+640)*4)
  ids.extend(a[j] for j in (18,21,24,27,30,33))
  # Stage 2+: train actual attention output matrices in addition to FFN downs.
  # Stage 3 adds the gate and value of one existing expert per tail layer,
  # alternating its index without adding any parameters.
  if STAGE>=2:ids.extend(a[j] for j in (3,7,11,15))
  if STAGE>=3:
   if rnd%2==0:
    branch=(rnd+layer)%4;ids.extend(a[4*branch+j] for j in (0,1,2))
   expert=(rnd+layer)%6
   ids.extend((a[16+3*expert],a[17+3*expert]))
 # The shadow now loads the current bank, including frozen records. Do not
 # add earlier-layer matrices to a tail-only gradient graph.
 return tuple(sorted(set(ids))),end

def restore_coords(net,raw):
 with T.no_grad():
  for i in net.mids:
   c,s,code,shape,unit,dc,ds=net.train[i];a,b,e=net.rec[i][4:]
   nc=js.f16(raw[a:b]).reshape_as(c);ns=js.f16(raw[b:e])
   dc.copy_((nc-c)/unit);ds.copy_((ns/s).log())
   assert T.equal(js.ste(c+unit*dc),nc) and T.equal(js.ste(s*ds.exp()),ns)
def coordvec(net):return T.cat([v.detach().reshape(-1).double() for v in net.params]).numpy()
def bind(net,d,z,gu,beta):
 net.beta=js.ste(beta);net.beta_depth=int(os.environ.get("C4_BETA_DEPTH","4"))
 net.global_up=js.ste(gu)
 net.head=[(T.tensor(IDSX),js.ste(d[k]),js.ste(z[k,:,:2048]),js.ste(z[k,:,2048])) for k in (0,1)]
def logits_joint(net,p,tail,d,z,gu,beta,with_core=False):
 # One differentiable graph from the actual tail CORE state to both output slots.
 bind(net,d,z,gu,beta);raw,early=tail;net.beta_early=T.from_numpy(early);v=raw.reshape(-1);n=len(p)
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
 for g in mastered+sample(unmastered,8):chosen.append(("class",2.0,[DES[1][i][:3] for i in g["ix"]]))
 for p,s,y,w,first,bad in word_errors(rows,phase,8):
  chosen.append(("actual_error",1.5,[(p,s,y)]))
 for k in ("subject","action","object"):
  if k!=phase:
   for g in sample(GROUPS[k],4):chosen.append(("role_replay",.85,[DES[1][i][:3] for i in g["ix"]]))
 for i in rng.choice(len(DES[0]),18,replace=False):
  p,s,y,w,_=DES[0][int(i)];chosen.append(("legacy",1.4,[(p,s,y)]))
 # Ordinary-language training prompts: actual native tokenizer prefixes and whole responses, both slots.
 natural=sample(wn.NATURAL_TRAIN,6)+sample(AUG,4)+sample(EXTRA,6)
 for i,p,g,q,cap in natural:
  for mode in (0,1):
   seq=[(tuple(p+g[:j-(j%2 if mode else 0)]),j%2 if mode else 0,y) for j,y in enumerate(g)]
   chosen.append(("natural",2.0,seq))
 assert chosen
 return chosen
def joint_step(bank,head,rows,phase,rnd):
 mids,end=select_mids(bank,rnd);raw0=bank.read_bytes()
 net=js.Shadow(mids,bank);restore_coords(net,raw0)
 assert net.serialize(coordvec(net))==raw0,"bank restoration mismatch"
 init=[p.detach().clone() for p in net.params]
 ids,d0,z0,g0,b0=load(head);assert ids==IDSX and d0.shape==(2,2048,320);d=d0.clone().requires_grad_();z=z0.clone().requires_grad_();gu=g0.clone().requires_grad_();beta=b0.clone().requires_grad_()
 chosen=choose_groups(rows,phase,rnd)+globals().get("CORPUS_JOINT",[]);ps=list(dict.fromkeys(p for _,_,g in chosen for p,s,y in g))
 hard={(p,s,y):bad for p,s,y,w,first,bad in word_errors(rows,phase,32)}
 # Actual grouped TRAIN replay, no fabricated labels or off-policy targets.
 tail={}
 for start in range(0,len(ps),16):
  pp=ps[start:start+16];v,tr=trace_call(lambda:native(M,bank,[list(p) for p in pp],"tail7"),len(pp))
  for p,(_,t),f in zip(pp,v[0],tr):tail[p]=(t,f[:320].copy())
 # Verify the expanded shadow against exact native scores before training.
 pp=ps[:8];nr=native_read(bank,[list(p) for p in pp],head);err=0.
 with T.no_grad():
  for p,(_,nz,_) in zip(pp,nr):
   q=logits_joint(net,p,tail[p],d,z,gu,beta).numpy()
   err=max(err,float(np.max(np.abs(q-nz))))
   assert np.array_equal(q.argmax(-1),nz.argmax(-1)),("native argmax",err)
 assert err<=.001,("native parity",err)
 # Single optimizer, one loss, both parameter sets receive its gradient.
 scale=[.06,.10,.14,.18][rnd%4]
 opt=T.optim.Adam([dict(params=net.params,lr=.003*scale),dict(params=[d],lr=.00006*scale),dict(params=[z],lr=.00022*scale),dict(params=[gu],lr=.00012*scale),dict(params=[beta],lr=.0008*scale)])
 history=[];rng=np.random.default_rng(7401+rnd)
 # A few accumulated joint mini-batches; each group is complete word or replay.
 order=rng.permutation(len(chosen))
 for off in range(0,len(order),5):
  if left()<3600:break
  jj=order[off:off+5];opt.zero_grad();lsum=0.
  for j in jj:
   kind,w,g=chosen[int(j)];ces=[];margins=[];coreloss=[];actual=[];termination=[]
   # All tokens in a word share one differentiable group objective.
   for p,s,y in g:
    qq,bb=logits_joint(net,p,tail[p],d,z,gu,beta,True);q=qq[s];b=bb[s]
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
   # Sparse-free auxiliary on one supervised token per group; exact native NRA boundary remains frozen.
   p,s,y=g[0];net.disable_sparse=True
   try: reduced=logits_joint(net,p,tail[p],d,z,gu,beta)[s]
   finally: net.disable_sparse=False
   transfer=.18*F.cross_entropy(reduced[None,:],T.tensor([y]))/len(jj)
   c=T.stack(ces);m=T.stack(margins)
   loss=w*(c.mean()+.70*F.softplus(1.+(-m).logsumexp(0)-math.log(len(g)))+.25*T.stack(coreloss).mean())/len(jj)
   loss+=transfer
   if actual:loss+=.3*T.stack(actual).mean()/len(jj)
   if termination:loss+=.35*T.stack(termination).mean()/len(jj)
   loss.backward();lsum+=float(loss.detach())
  cn=float(T.nn.utils.clip_grad_norm_(net.params,2.));hn=float(T.nn.utils.clip_grad_norm_([d,z,gu,beta],2.))
  assert np.isfinite([cn,hn,lsum]).all() and cn>0 and hn>0,("joint gradient",cn,hn)
  opt.step()
  # Bound drift, then project both sets to their physical FP16 storage.
  with T.no_grad():
   for p,x in zip(net.params,init):p.copy_(x+(p-x).clamp(-.010*scale,.010*scale))
   d.copy_(d0+(d-d0).clamp(-.002*scale,.002*scale));z.copy_(z0+(z-z0).clamp(-.012*scale,.012*scale))
   b=net.serialize(coordvec(net));restore_coords(net,b)
   d.copy_(d.half().float());z.copy_(z.half().float());gu.copy_((g0+(gu-g0).clamp(-.004*scale,.004*scale)).half().float());beta.copy_((b0+(beta-b0).clamp(-.03,.03)).half().float())
  history.append(dict(loss=lsum,core_grad_norm=cn,head_grad_norm=hn,groups=len(jj)))
 # Physical joint line search on the same optimization trajectory, with
 # completed-word proxy, never CE alone, to choose a single exported pair.
 endv=coordvec(net);startv=T.cat([x.reshape(-1).double() for x in init]).numpy()
 dd=d.detach().clone();zz=z.detach().clone();gg=gu.detach().clone();be=beta.detach().clone()
 probe=[g for g in chosen if g[0] in ("focus","class")];probe=probe[:8]+[g for g in probe if g[0]=="class"][:4]+[g for g in chosen if g[0]=="natural"][:6]
 options=[]
 with T.no_grad():
  for alpha in (1.,.5,.25):
   if left()<3500 and options:break
   b=net.serialize(startv+alpha*(endv-startv));restore_coords(net,b)
   d.copy_((d0+alpha*(dd-d0)).half().float());z.copy_((z0+alpha*(zz-z0)).half().float());gu.copy_((g0+alpha*(gg-g0)).half().float());beta.copy_((b0+alpha*(be-b0)).half().float())
   counts=dict(focus=0,klass=0,natural=0);score0=0.;marg=0.
   for kind,w,g in probe:
    ms=[];cs=[]
    for p,s,y in g:
     q=logits_joint(net,p,tail[p],d,z,gu,beta)[s];r=q.clone();r[y]=-T.inf
     ms.append(float(q[y]-r.max()));cs.append(float(q.logsumexp(0)-q[y]))
    counts["klass" if kind=="class" else "natural" if kind=="natural" else "focus"]+=int(min(ms)>0)
    marg+=min(ms);score0+=float(np.mean(cs))
   hh=pack(d,z,gu,beta);key=(counts["klass"],counts["natural"]+counts["focus"],marg,-score0)
   options.append((key,alpha,b,hh,counts))
 assert options
 best=max(options,key=lambda x:x[0]);_,alpha,b,hh,counts=best
 assert len(b)==len(raw0) and len(hh)==head.stat().st_size
 changed=sum(int(np.sum(np.frombuffer(b[a:e],"<u2")!=np.frombuffer(raw0[a:e],"<u2"))) for i in net.mids for a,_,e in [net.rec[i][4:]])
 return b,hh,dict(layers=list(range(7,end+1)),matrix_ids=list(mids),core_coordinates=sum(x.numel() for x in net.params),changed_core_coordinates=changed,changed_head_bytes=sum(a!=b for a,b in zip(hh,head.read_bytes())),native_parity_error=err,steps=len(history),history=history,groups=len(chosen),prefixes=len(ps),scale=scale,alpha=alpha,word_proxy=counts,core_auxiliary_weight=.25,epochs=1,stage=STAGE)

def probe_legacy(bank,head):
 rng=np.random.default_rng(931);ix=sorted(rng.choice(len(DES[0]),192,replace=False).tolist())
 # Full 1232 audited separately in stage1. Fixed native 192 rows across joint rounds.
 desc=[DES[0][i] for i in ix];vals=[]
 for j in range(0,len(desc),24):
  pp=desc[j:j+24];rr=native_read(bank,[list(p) for p,s,y,w,f in pp],head)
  vals.extend((score(v[1][s],y),w) for (p,s,y,w,f),v in zip(pp,rr))
 return dict(rows=len(vals),correct=sum(m>0 for (c,m),w in vals),ce=sum(c*w for (c,m),w in vals)/sum(w for (c,m),w in vals))

def checkpoint(src,rec):
 dst=Q/"selected";tmp=Q/"selected-next";prev=Q/"selected-prev"
 shutil.rmtree(tmp,ignore_errors=True);shutil.copytree(src,tmp);save(tmp/"SELECTION.json",rec);shutil.rmtree(prev,ignore_errors=True)
 if dst.exists():dst.rename(prev)
 tmp.rename(dst);shutil.rmtree(prev,ignore_errors=True);return dst
def score_record(rec):
 n=rec["natural"];m=rec["metrics"];l=rec["legacy"];e=rec["extended"];a=rec["augmented"]
 return 10*n["exact"]+.25*n["prefix_tokens"]+m["correct_role_words"]+.9*l["correct"]+.3*m["utf8"]+4*m["complete_sentences"]+4*m["exact_class"]-.2*m["repeat"]+10*e["exact"]+.3*e["prefix_tokens"]+5*a["exact"]+.15*a["prefix_tokens"]
def evaluate(bank,head,trial,base):
 if left()<900:return None
 if not eval_batches(bank,head,trial/"generation",range(71),200):return None
 rows=rows_at(trial/"generation");m=measure(rows);cmp=compare(rows,base)
 out={}
 for name,plan in (("natural",wn.NATURAL_TRAIN),("augmented",AUG),("extended",EXTRA)):
  if left()<500:return None
  v=wn.natural_eval(bank,head,plan);save(trial/(name+"_train.json"),v);out[name]=wn.natural_metrics(v)
 # Old restoration contract expects natural_train.json.
 leg=probe_legacy(bank,head);ca=dep(bank,head)
 r=dict(bank_sha=digest(bank),head_sha=digest(head),metrics=m,comparison=cmp,legacy=leg,causal=ca,**out)
 r["objective"]=score_record(r);return r
def preserve(rec,initial):
 m=rec["metrics"];n=rec["natural"];l=rec["legacy"]
 e=rec["extended"];a=rec["augmented"];return m["exact_class"]>=ORIGIN["metrics"]["exact_class"]-1 and m["correct_role_words"]>=ORIGIN["metrics"]["correct_role_words"]-20 and m["utf8"]>=ORIGIN["metrics"]["utf8"]-8 and m["special"]==0 and n["special"]==0 and e["special"]==0 and a["special"]==0 and n["exact"]>=ORIGIN["natural"]["exact"]-1 and e["exact"]>=ORIGIN["extended"]["exact"] and e["prefix_tokens"]>=.90*ORIGIN["extended"]["prefix_tokens"] and l["correct"]>=initial["legacy"]["correct"]-5 and rec["causal"]["gap"]>=.90*initial["causal"]["gap"]
def main():
 assert_inputs()
 base=rows_at(SRC/"generation");assert len(base)==568 and measure(base)==SRCREC["metrics"]
 initial=Q/"initial";initial.mkdir();atomic(initial/"BANK.c3pk",BANK.read_bytes());atomic(initial/"HEAD",pack(D0,ZX,G0,B0))
 if NIGHT_STAGE==1:
  ctrl=Q/"candidate3_control";ctrl.mkdir()
  for k in ("HEAD","BANK.c3pk","SELECTION.json","natural_train.json"):shutil.copy2(SRC/k,ctrl/k)
  shutil.copytree(SRC/"generation",ctrl/"generation")
 ps=[list(x[1]) for x in wn.NATURAL_TRAIN[:12]]+[list(x[1]) for x in PLAN[:8]]
 old=native_read(BANK,ps,HEAD);new=native_read(BANK,ps,initial/"HEAD")
 assert all(np.array_equal(a[1],b[1]) for a,b in zip(old,new)),"zero global migration parity"
 r=evaluate(BANK,initial/"HEAD",initial,base);assert r is not None and r["metrics"]==SRCREC["metrics"] and r["natural"]==SRCREC["natural"] and r["extended"]==SRCREC["extended"] and r["augmented"]==SRCREC["augmented"]
 r["round"]=0;selected=checkpoint(initial,r);startrec=r
 bpp=8*(read(O/"PREPARED.json")["serialized_weight_bytes"]+6128212-131828)/133693440
 report=dict(status="running",stage=NIGHT_STAGE,request_id=REQ["request_id"],source=SOURCE["source"],origin=ORIGIN,initial=r,selected=r,rounds=[],train_only=True,production_promotion=False,architecture="C4L6 multi-layer fusion L4/L8/L12/GT + shared recurrent state update + global tied output",vocab=53248,rank=2048,head_parameters=3063570,head_bytes=6128212,beta_parameters=11520,training_depth=4,bpp=bpp,target_bpp=.7,training_prompts=len(TRAIN),new_compositional_prompts=len(EXTRA),new_target_ids=sorted({y for _,p,g,q,c in EXTRA for y in g}-set(IDSX)),limitations="Beta experimental shared HEAD projections recurrently update a 320-dimensional state; not a repeat of full CORE or proven reasoning. L1-L6 frozen; joint L7-L12 selected packed centroids/scales, including rotating gate/value matrices. Old sparse bridge remains; same 168 authored prompts, no broad corpus. Fixed training depth4; held-out 1/2/4/8 diagnostic only. No production promotion.")
 save(Q/"REPORT.json",report);print("C4_BETA_INITIAL",json.dumps(report,ensure_ascii=False),flush=True)
 switch=time.time()+min(100*60,max(0.,left()-9000.)*.65)
 if left()>11000:
  rng=T.Generator().manual_seed(420261216);npgen=np.random.default_rng(420261216)
  # Fixed representative replay with full unmasked vocabulary, bounded RAM.
  ds=[[DES[k][i] for i in sorted(set(npgen.choice(len(DES[k]),n,replace=False).tolist())|({i for g in GROUPS["class"] for i in g["ix"]} if k==1 else set()))] for k,n in ((0,256),(1,384))]
  a=[features(ds[0],BANK),features(ds[1],BANK),features(NAT,BANK)]
  for data,desc in zip(a,ds+[NAT]):
   ix=list(range(min(12,len(desc))));v=native_read(BANK,[list(desc[j][0]) for j in ix],initial/"HEAD")
   with T.no_grad():c,m=cm(subset(data,T.tensor(ix)),D0,ZX,G0,B0)
   gold=[score(x[1][desc[j][1]],desc[j][2]) for j,x in zip(ix,v)]
   err=max(max(abs(float(c[j])-gold[j][0]),abs(float(m[j])-gold[j][1])) for j in ix);assert err<.008,err
  d=D0.clone().requires_grad_();z=ZX.clone().requires_grad_();gu=G0.clone().requires_grad_();beta=B0.clone().requires_grad_()
  opt=T.optim.Adam([dict(params=[d],lr=.000012),dict(params=[z],lr=.00005),dict(params=[gu],lr=.00004),dict(params=[beta],lr=.001)])
  # Retain exact target margins on all correctly classified replay and natural targets.
  pos=[];marg=[]
  with T.no_grad():
   for data in a:
    mm=T.cat([cm(subset(data,T.arange(j,min(j+32,len(data[0])))),D0,ZX,G0,B0)[1] for j in range(0,len(data[0]),32)])
    pos.append(T.where(mm>0)[0]);marg.append(mm)
  for rnd in range(1,1000):
   if left()<9000 or (rnd>1 and time.time()>switch):break
   history=[];phase="beta_only" if rnd==1 else "beta_and_head"
   for k in range(60):
    if left()<9000:break
    j=T.tensor([i for h in T.randint(len(NG),(5,),generator=rng).tolist() for i in NG[h]])
    loss=2.0*lossfn(subset(a[2],j),d,z,gu,beta)
    for i in (0,1):
     b=subset(a[i],T.randint(len(a[i][0]),(24,),generator=rng));loss+=(2.3 if i==0 else 1.8)*lossfn(b,d,z,gu,beta)
    for i in (0,1,2):
     if len(pos[i]):
      ii=pos[i][T.randint(len(pos[i]),(16,),generator=rng)];_,mm=cm(subset(a[i],ii),d,z,gu,beta)
      loss+=1.2*F.relu(T.minimum(marg[i][ii],T.full_like(mm,.8))-mm).mean()
    opt.zero_grad();loss.backward()
    if phase=="beta_only":d.grad=None;z.grad=None;gu.grad=None
    norm=float(T.nn.utils.clip_grad_norm_([d,z,gu,beta],2.));assert math.isfinite(norm) and norm>0
    opt.step()
    with T.no_grad():
     d.copy_(D0+(d-D0).clamp(-.012,.012));z.copy_(ZX+(z-ZX).clamp(-.05,.05));gu.copy_(G0+(gu-G0).clamp(-.008,.008));beta.clamp_(-.35,.35)
    history.append(float(loss.detach()))
   if not history:break
   trial=Q/f"round_{rnd:03d}";trial.mkdir();atomic(trial/"BANK.c3pk",BANK.read_bytes());atomic(trial/"HEAD",pack(d,z,gu,beta))
   v=evaluate(BANK,trial/"HEAD",trial,base)
   ev=dict(round=rnd,phase=phase,steps=len(history),loss_start=history[0],loss_end=history[-1],accepted=False)
   if v is not None:
    v.update(round=rnd,phase=phase);ev.update(v);ev["preserve"]=preserve(v,startrec)
    if ev["preserve"] and v["objective"]>report["selected"]["objective"]:
     selected=checkpoint(trial,v);report["selected"]=v;ev["accepted"]=True
   else:ev["reason"]="budget_partial"
   report["rounds"].append(ev);save(Q/"REPORT.json",report);print("C4_BETA_ROUND",json.dumps(ev),flush=True)
   if v is None:break
 # Same job: continue the selected physical candidate, no artifact handoff.
 if "a" in locals():
  del a,pos,marg,ds,d,z,gu,beta,opt
  import gc;gc.collect()
 if left()>4300:
  for rnd in range(101,1000):
   if left()<4300:break
   bank=selected/"BANK.c3pk";head=selected/"HEAD";rows=rows_at(selected/"generation");phase=("subject","action","object","sentence")[(rnd-1)%4]
   b,h,info=joint_step(bank,head,rows,phase,4000+rnd)
   trial=Q/f"round_{rnd:03d}";trial.mkdir();atomic(trial/"BANK.c3pk",b);atomic(trial/"HEAD",h)
   ev=dict(round=rnd,steps=info["steps"],joint=info,accepted=False)
   if info["changed_core_coordinates"] and info["changed_head_bytes"]:
    v=evaluate(trial/"BANK.c3pk",trial/"HEAD",trial,base)
    if v is None:ev["reason"]="budget_partial"
    else:
     v.update(round=rnd,phase=phase);ev.update(v);ev["preserve"]=preserve(v,startrec)
     if ev["preserve"] and v["objective"]>report["selected"]["objective"]:
      selected=checkpoint(trial,v);report["selected"]=v;ev["accepted"]=True
   else:ev["reason"]="no_joint_change"
   report["rounds"].append(ev);save(Q/"REPORT.json",report);print("C4_BETA_ROUND",json.dumps(ev),flush=True)
   if ev.get("reason")=="budget_partial":break
 # Predeclared depth4 selection; depth sweep is diagnostic, not model selection.
 report["depth_diagnostics"]={}
 plan=wn.NATURAL_HOLD+FRESH
 for depth in (4,1,2,8):
  if left()<320:break
  os.environ["C4_BETA_DEPTH"]=str(depth);ts=time.perf_counter()
  v=wn.natural_eval(selected/"BANK.c3pk",selected/"HEAD",plan);elapsed=time.perf_counter()-ts
  save(selected/f"depth_{depth}_holdout.json",v)
  rec=dict(all=wn.natural_metrics(v),sequential=wn.natural_metrics([x for x in v if x["mode"]=="sequential"]),parallel=wn.natural_metrics([x for x in v if x["mode"]=="parallel"]),wall_seconds=elapsed,generated_tokens=sum(len(x["tokens"]) for x in v),note="End-to-end diagnostic including score probes; not pure CPU inference benchmark.")
  report["depth_diagnostics"][str(depth)]=rec
  if depth==4:
   report["holdout"]=wn.natural_metrics([x for x in v if x["index"]<40000])
   report["fresh_holdout"]=wn.natural_metrics([x for x in v if x["index"]>=40000])
  print("C4_BETA_DEPTH",depth,json.dumps(rec),flush=True);save(Q/"REPORT.json",report)
 os.environ["C4_BETA_DEPTH"]="4"
 report["status"]="complete";report["steps"]=sum(x["steps"] for x in report["rounds"]);report["accepted_count"]=sum(x["accepted"] for x in report["rounds"])
 report["examples"]=[dict(prompt=x["prompt"],text=x["text"],reference=x["reference"],mode=x["mode"],exact=x["exact_tokens"]) for x in read(selected/"natural_train.json")]
 assert digest(selected/"BANK.c3pk")==report["selected"]["bank_sha"] and digest(selected/"HEAD")==report["selected"]["head_sha"]
 save(Q/"REPORT.json",report);print("C4_BETA_RESULT",json.dumps({k:v for k,v in report.items() if k!="rounds"},ensure_ascii=False),flush=True);assert_inputs()
if __name__=="__main__":main()
