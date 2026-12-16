"""Eight-hour CPU curriculum experiment. TRAIN-only selection; no external model.
Two four-hour jobs, one physical lineage. Native scores and actual generation.
"""
import calibri4_corpus_base as b
from calibri4_corpus_base import (
 O, ROOT, W, R, Path, read, save, digest, atomic, left, assert_inputs,
 os, struct, tempfile, subprocess, time, math, shutil, np, T, F,
 DEC, wn, hd, IDSX, DES, rows_at, subset, native_read, score, load, pack,
)
import itertools,hashlib,gc,collections,json
Q=O/"calibri4_corpus";Q.mkdir(exist_ok=True);b.Q=Q
C=O/"c4c_candidates";REQ=read(ROOT/"research/calibri3/runner/CALIBRI4_CORPUS_REQUEST.json")
ST=int(os.environ["C4_CORPUS_STAGE"]);assert ST in (1,2) and REQ["budget_minutes"]==480
# Authored synthetic curriculum, not a crawl or naturally occurring corpus.
def texts():
 names=("Анна","Олег","Мария","Иван","Елена","Павел","Нина","Виктор","Ольга","Роман","Ирина","Денис")
 places=("в библиотеке","в парке","в школе","в музее","в мастерской","в магазине","на кухне","в комнате","в саду","на вокзале","в офисе","на даче")
 objects=(("книга","книгу"),("ручка","ручку"),("сумка","сумку"),("чашка","чашку"),("газета","газету"),("тетрадь","тетрадь"),("картина","картину"),("карта","карту"),("коробка","коробку"),("фотография","фотографию"),("яблоко","яблоко"),("письмо","письмо"))
 for n,p,(o,a),tm in itertools.product(names,places,objects,("Утром","Днём","Вечером")):
  yield "prose",f"Составь короткий рассказ о событии: {n}, {p}, {o}, время — {tm.lower()}.",f"{tm} {n} находится {p}. Рядом есть {o}. {n} внимательно рассматривает {a}."
 for n,p,(o,a),n2 in itertools.product(names,places,objects,names[:4]):
  if n==n2:continue
  yield "dialogue",f"{n} говорит: «Я {p}, у меня есть {o}». {n2} спрашивает: «Кто ты, где ты и что у тебя?» Ответь от имени первого собеседника, обратись ко второму по имени.",f"Меня зовут {n}. Я {p}, у меня есть {o}. {n2}, могу показать тебе {a}."
 for n,p,(o,a),v in itertools.product(names,places,objects,("видит","держит","берёт","рассматривает")):
  yield "grammar",f"Составь два грамматически правильных предложения из слов: {n}, {v}, {o}, {p}.",f"{n} {v} {a}. Это происходит {p}."
 for x,y,z in itertools.product(range(2,121),range(1,31),range(1,17)):
  if z>x+y:continue
  yield "logic",f"У человека было {x} предметов. Ему дали ещё {y}, а затем он отдал {z}. Сколько осталось? Объясни коротко.",f"Сначала стало {x+y} предметов. После вычитания {z} остаётся {x+y-z}. Ответ: {x+y-z}."
def batch_tok(items):
 payload=bytearray(struct.pack("<I",2*len(items)))
 for _,p,g in items:
  for mode,s in ((1,p),(0,g)):
   z=s.encode("utf8");payload+=struct.pack("<II",mode,len(z))+z
 with tempfile.TemporaryDirectory(dir=W) as td:
  x=Path(td)/"in";y=Path(td)/"out";x.write_bytes(payload)
  subprocess.run([str(W/"corpus_tok"),str(R/"TOKENIZER"),str(x),str(y)],check=True,timeout=240)
  raw=y.read_bytes()
 off=4;assert struct.unpack_from("<I",raw)[0]==2*len(items)
 out=[]
 for _ in range(2*len(items)):
  n=struct.unpack_from("<I",raw,off)[0];off+=4
  a=list(struct.unpack_from("<"+"I"*n,raw,off));off+=4*n;out.append(a)
 assert off==len(raw)
 return out
def make_corpus():
 rng=np.random.default_rng(2026121508);all_items=list(texts());rng.shuffle(all_items)
 # Count actual native target tokens, excluding EOS, and deduplicate text.
 quotas={"prose":34000,"dialogue":28000,"grammar":23000,"logic":18000}
 count=collections.Counter();groups=[];seenp=set();seeng=set()
 old={p for p,g in wn.TRAIN+wn.HOLDOUT+b.AUG_ITEMS+b.FRESH_ITEMS+b.EXTRA_ITEMS}
 for off in range(0,len(all_items),384):
  if all(count[k]>=v for k,v in quotas.items()):break
  batch=[x for x in all_items[off:off+384] if count[x[0]]<quotas[x[0]] or len(groups)<400]
  if not batch:continue
  tok=batch_tok(batch)
  for i,(cat,prompt,gold) in enumerate(batch):
   if prompt in seenp or prompt in old or gold in seeng:continue
   p,g=tok[2*i:2*i+2]
   if not p or not g or len(g)>58 or len(p)+64>256 or DEC(g,True).decode("utf8",errors="replace")!=gold or any(x<17 for x in g):continue
   # Hash-based disjoint TRAIN-update / TRAIN-selection / independent diagnostic.
   key=int(hashlib.sha256(prompt.encode()).hexdigest()[:8],16)%100
   split="update" if key<94 else "selection" if key<98 else "diagnostic"
   if count[cat]>=quotas[cat] and split=="update":continue
   if split=="update":count[cat]+=len(g)
   seenp.add(prompt);seeng.add(gold);groups.append(dict(cat=cat,prompt=prompt,gold=gold,p=p,g=g+[2],split=split))
 assert sum(count.values())>=100000 and all(count[k]>=v for k,v in quotas.items()),dict(count)
 return dict(schema=1,source="deterministic authored synthetic Russian curriculum; no external corpus",train_target_tokens=sum(count.values()),category_target_tokens=dict(count),rows=groups)
def install(corpus):
 global UP,SEL,HOLD
 UP=[x for x in corpus["rows"] if x["split"]=="update"];SEL=[x for x in corpus["rows"] if x["split"]=="selection"];HOLD=[x for x in corpus["rows"] if x["split"]=="diagnostic"]
 assert len(SEL)>=40 and len(HOLD)>=20
 U=sorted(set(b.U)|{i for r in corpus["rows"] for i in r["p"]+r["g"]})
 b.U=U;b.UM={v:i for i,v in enumerate(U)};b.UI=T.tensor(U);b.OUT=np.ones(53248,bool);b.OUT[np.array(U)]=False
 hd.U=U;hd.UM=b.UM;hd.UI=np.array(U);hd.HI=T.tensor([b.UM[y] for y in IDSX]);hd.RI=T.tensor([b.UM[y] for y in hd.RIDS]);hd.OUT=b.OUT
def desc(r,j):
 return (tuple(r["p"]+r["g"][:j]),0,r["g"][j],1.,j==0)
def balanced(pool,rng,n):
 out=[]
 for cat in ("prose","dialogue","grammar","logic"):
  a=[r for r in pool if r["cat"]==cat]
  if a:out.extend(a[int(i)] for i in rng.choice(len(a),min(n,len(a)),replace=False))
 return out
def sample_desc(pool,rng,n):
 rows=[]
 for r in balanced(pool,rng,n):
  # contiguous short causal spans, with EOS/first-token supervision included
  g=r["g"];j=int(rng.integers(max(1,len(g)-5)));indices=sorted(set([0,len(g)-1]+list(range(j,min(j+5,len(g))))))
  rows.extend(desc(r,k) for k in indices)
 return rows
def corpus_plan(pool,seed,n):
 return [(60000+i,r["p"],r["g"],r["prompt"],min(64,len(r["g"])+6)) for i,r in enumerate(balanced(pool,np.random.default_rng(seed),n))]
def metrics_native(bank,head,rows):
 vals=[]
 for j in range(0,len(rows),16):
  part=rows[j:j+16];v=native_read(bank,[list(p) for p,s,y,w,f in part],head)
  vals.extend(score(z[s],y) for (_,z,_),(p,s,y,w,f) in zip(v,part))
 return dict(rows=len(vals),ce=float(np.mean([c for c,m in vals])),correct=sum(m>0 for c,m in vals))
def quick(bank,head,depth,probe,oldprobe):
 os.environ["C4_BETA_DEPTH"]=str(depth)
 n=metrics_native(bank,head,probe);o=metrics_native(bank,head,oldprobe)
 # Predeclared score on separate TRAIN-selection examples, not heldout.
 return dict(depth=depth,corpus=n,replay=o,score=3*n["correct"]-8*n["ce"]+2*o["correct"]-5*o["ce"])
def generation_depth(bank,head,plan,depth,path):
 os.environ["C4_BETA_DEPTH"]=str(depth);ts=time.perf_counter()
 v=wn.natural_eval(bank,head,plan);save(path,v)
 return dict(all=wn.natural_metrics(v),sequential=wn.natural_metrics([r for r in v if r["mode"]=="sequential"]),wall_seconds=time.perf_counter()-ts)
def cp(src,dst,rec):
 tmp=dst.with_name(dst.name+"-tmp");shutil.rmtree(tmp,ignore_errors=True);shutil.copytree(src,tmp);save(tmp/"SELECTION.json",rec)
 prev=dst.with_name(dst.name+"-prev");shutil.rmtree(prev,ignore_errors=True)
 if dst.exists():dst.rename(prev)
 try:tmp.rename(dst)
 except BaseException:
  if prev.exists() and not dst.exists():prev.rename(dst)
  raise
 shutil.rmtree(prev,ignore_errors=True)
def save_pair(dst,bank,headbytes):
 dst.mkdir(exist_ok=True);atomic(dst/"BANK.c3pk",bank.read_bytes());atomic(dst/"HEAD",headbytes)
def eval_full(src,depth,base):
 os.environ["C4_BETA_DEPTH"]=str(depth)
 r=b.evaluate(src/"BANK.c3pk",src/"HEAD",src,base)
 if r is not None:r["depth"]=depth
 return r
def good(q,anchor):
 return q["replay"]["correct"]>=anchor["replay"]["correct"]-8 and q["replay"]["ce"]<=anchor["replay"]["ce"]+.35
def fullgood(rec,anchor):
 m=rec["metrics"]
 return m["utf8"]>=anchor["metrics"]["utf8"]-12 and m["special"]==0 and rec["natural"]["special"]==0 and rec["extended"]["special"]==0 and rec["augmented"]["special"]<=1 and rec["legacy"]["correct"]>=anchor["legacy"]["correct"]-10 and rec["causal"]["gap"]>=.82*anchor["causal"]["gap"] and m["correct_role_words"]>=anchor["metrics"]["correct_role_words"]-40
def count_training(report,rows,kind):
 t=report["training"];t["target_exposures"][kind]=t["target_exposures"].get(kind,0)+len(rows)
 if kind=="corpus":
  seen=t["unique_corpus_prefixes"]
  seen.update(hashlib.sha256(struct.pack("<"+"I"*(len(p)+2),*p,s,y)).hexdigest() for p,s,y,w,f in rows)
def update_report(report):
 # Serialize exact unique-prefix hashes, not just generated dataset size.
 t=report["training"];seen=t["unique_corpus_prefixes"];t["unique_corpus_prefixes"]=sorted(seen)
 save(Q/"REPORT.json",report);t["unique_corpus_prefixes"]=seen
def early_probe(src,probe,oldprobe,report,rng):
 # Real native SPSA-style directional trials, not full early-layer backprop.
 raw=src/"BANK.c3pk";head=src/"HEAD";depth=report["selected"]["depth"];q0=quick(raw,head,depth,probe,oldprobe)
 core=(R/"CORE.bin").read_bytes();records=[];p=12;bb=raw.read_bytes()
 for i in range(409):
  o,j,k,n=struct.unpack_from("<IIII",bb,p);c=p+16+n;s=c+(1<<k)*16;e=s+2*o;records.append((c,s,e));p=e
 ids=[]
 for layer in (2,4,6):
  m=struct.unpack_from("<34I",core,12+(layer-1)*(34+640)*4);ids.append(m[18])
 choices=[]
 for scale in (.002,.006):
  if left()<2300:break
  signs={i:rng.choice([-1.,1.],size=(records[i][2]-records[i][1])//2) for i in ids}
  for sign in (-1,1):
   if left()<2100:break
   out=bytearray(bb);changed=0
   for i in ids:
    _,s,e=records[i];v=np.frombuffer(bb[s:e],"<f2").astype("f4");z=(v*np.exp(sign*scale*signs[i])).astype("<f2")
    changed+=int((z!=v.astype("<f2")).sum());out[s:e]=z.tobytes()
   dst=Q/f"early_{len(choices):02d}";dst.mkdir();atomic(dst/"BANK.c3pk",bytes(out));atomic(dst/"HEAD",head.read_bytes())
   q=quick(dst/"BANK.c3pk",dst/"HEAD",depth,probe,oldprobe)
   rec=dict(path=dst.name,scale=scale,sign=sign,layers=[2,4,6],matrix_ids=ids,changed_scale_coordinates=changed,quick=q)
   choices.append(rec);print("C4_EARLY",json.dumps(rec),flush=True)
 report["early_probes"]=choices
 better=[r for r in choices if good(r["quick"],q0) and r["quick"]["score"]>q0["score"]+.05]
 return (Q/max(better,key=lambda x:x["quick"]["score"])["path"]) if better else None
def preflight(corpus):
 # Check actual restored weights, tokenization, native forward and differentiable
 # HEAD path before committing the long training budget. Never modify weights.
 src=C/("control" if ST==1 else "resume")
 rec=read(src/"SELECTION.json");bank=src/"BANK.c3pk";head=src/"HEAD"
 assert digest(bank)==rec["bank_sha"] and digest(head)==rec["head_sha"]
 assert len(rows_at(src/"generation"))==568
 ids,d,z,gu,be=load(head);assert ids==IDSX and pack(d,z,gu,be)==head.read_bytes()
 depth=int(rec.get("depth",4));os.environ["C4_BETA_DEPTH"]=str(depth)
 rows=[desc(r,0) for r in balanced(UP,np.random.default_rng(1401),1)]
 assert len(rows)==4 and all(0<=y<53248 for _,_,y,_,_ in rows)
 a=b.features(rows,bank)
 n=metrics_native(bank,head,rows)
 assert n["rows"]==len(rows) and math.isfinite(n["ce"])
 d.requires_grad_();z.requires_grad_();gu.requires_grad_();be.requires_grad_()
 loss=b.lossfn(a,d,z,gu,be);loss.backward()
 norms=[float(x.grad.norm()) for x in (d,z,gu,be) if x.grad is not None]
 assert len(norms)==4 and all(math.isfinite(x) for x in norms) and sum(norms)>0
 print("C4_CORPUS_PREFLIGHT_OK",json.dumps(dict(stage=ST,rows=len(rows),native=n,loss=float(loss.detach()),gradient_norms=norms,depth=depth)),flush=True)
 del a,d,z,gu,be;gc.collect()
def main():
 assert_inputs()
 # Restore the exact prepared corpus from the interrupted run, or the
 # stage1 handoff. No training was completed in that interrupted run.
 if (C/"CORPUS.json").is_file():
  shutil.copy2(C/"CORPUS.json",Q/"CORPUS.json");corpus=read(Q/"CORPUS.json")
  print("C4_CORPUS_RESUMED",digest(Q/"CORPUS.json"),flush=True)
 elif ST==1:
  corpus=make_corpus();save(Q/"CORPUS.json",corpus)
 else:raise RuntimeError("stage2 corpus missing")
 assert corpus["schema"]==1
 rows=corpus["rows"];counts=collections.Counter()
 assert len({r["prompt"] for r in rows})==len(rows)
 assert len({r["gold"] for r in rows})==len(rows)
 for r in rows:
  assert r["split"] in ("update","selection","diagnostic")
  key=int(hashlib.sha256(r["prompt"].encode()).hexdigest()[:8],16)%100
  assert r["split"]==("update" if key<94 else "selection" if key<98 else "diagnostic")
  assert r["p"] and r["g"] and r["g"][-1]==2 and all(0<=v<53248 for v in r["p"]+r["g"])
  if r["split"]=="update":counts[r["cat"]]+=len(r["g"])-1
 assert dict(counts)==corpus["category_target_tokens"]
 assert sum(counts.values())==corpus["train_target_tokens"]>=REQ["corpus_min_unique_target_tokens"]
 install(corpus)
 print("C4_CORPUS_READY",json.dumps(dict(stage=ST,target_tokens=corpus["train_target_tokens"],categories=corpus["category_target_tokens"],update=len(UP),selection=len(SEL),diagnostic=len(HOLD))),flush=True)
 preflight(corpus)
 rng=np.random.default_rng(2026121600+ST)
 probe=sample_desc(SEL,np.random.default_rng(741),4)
 oldprobe=[DES[0][i] for i in np.random.default_rng(742).choice(len(DES[0]),48,replace=False)]+[b.NAT[i] for i in np.random.default_rng(743).choice(len(b.NAT),48,replace=False)]
 control=rows_at(b.SRC/"generation")
 report=dict(status="running",request_id=REQ["request_id"],stage=ST,train_only=True,production_promotion=False,corpus_sha=digest(Q/"CORPUS.json"),corpus_target_tokens=corpus["train_target_tokens"],corpus_categories=corpus["category_target_tokens"],corpus_rows=len(UP),selection_rows=len(SEL),independent_rows=len(HOLD),rounds=[],training=dict(target_exposures={},unique_corpus_prefixes=set()),depth_comparison={},limitations="Synthetic authored curriculum; prepared tokens are not training exposure. Stage1 updates HEAD/fusion with sampled full-vocabulary native features, stage2 joint compressed L7-L12 and directional trials on L2/L4/L6. No full early backprop. Sequential corpus targets; fixed old replay. Final diagnostics not used for acceptance.")
 if ST==1:
  candidates=[]
  plan=wn.NATURAL_TRAIN[:4]+b.EXTRA[:4]
  for name in ("control","beta1","beta2"):
   src=C/name;rec=read(src/"SELECTION.json")
   for depth in (1,2,4,8):
    q=quick(src/"BANK.c3pk",src/"HEAD",depth,probe,oldprobe)
    g=generation_depth(src/"BANK.c3pk",src/"HEAD",plan,depth,Q/f"start_{name}_{depth}.json")
    # Use TRAIN probes only, with preference for actual sequence quality.
    total=q["score"]+8*g["sequential"]["exact"]+.2*g["sequential"]["prefix_tokens"]+.03*rec["objective"]
    x=dict(name=name,depth=depth,quick=q,generation=g,score=total,head_sha=rec["head_sha"])
    candidates.append(x);print("C4_START_COMPARE",json.dumps(x),flush=True)
  best=max(candidates,key=lambda x:x["score"]);src=C/best["name"];rec=read(src/"SELECTION.json");rec.update(depth=best["depth"],quick=best["quick"],round=0)
  report["depth_comparison"]={"initial_train":candidates,"chosen":best}
  # Archive metrics are at depth4. Reproduce chosen weights at actual depth
  # before using them as baseline or transferring their generation files.
  if best["depth"]!=4 and (best["name"]!="control" or bool(T.count_nonzero(load(src/"HEAD")[-1]))):
   check=Q/"chosen_depth_baseline";save_pair(check,src/"BANK.c3pk",(src/"HEAD").read_bytes())
   fresh=eval_full(check,best["depth"],control)
   if fresh is None:
    rec["depth"]=4;rec["quick"]=quick(src/"BANK.c3pk",src/"HEAD",4,probe,oldprobe)
   else:
    rec=fresh;rec.update(depth=best["depth"],quick=best["quick"],round=0);src=check
 else:
  src=C/"resume";rec=read(src/"SELECTION.json");report["previous"]=read(C/"PREVIOUS.json")
 anchor=rec.copy();depth=int(rec.get("depth",4));os.environ["C4_BETA_DEPTH"]=str(depth)
 cp(src,Q/"selected",rec);selected=Q/"selected";report["selected"]=rec
 q0=quick(selected/"BANK.c3pk",selected/"HEAD",depth,probe,oldprobe)
 report["initial_quick"]=q0;report["initial"]=rec;update_report(report)
 print("C4_CORPUS_INITIAL",json.dumps({k:v for k,v in report.items() if k not in ("training","depth_comparison","previous")}),flush=True)
 if ST==1:
  # Randomized sampled exposure, not claimed full corpus epochs.
  best_path=selected;best_quick=q0
  for rnd in range(1,1000):
   if left()<3600:break
   bank=best_path/"BANK.c3pk";head=best_path/"HEAD";_,d0,z0,g0,be0=load(head)
   rows=sample_desc(UP,rng,14)
   replay=[DES[0][i] for i in rng.choice(len(DES[0]),96,replace=False)]+[DES[1][i] for i in rng.choice(len(DES[1]),112,replace=False)]+[b.NAT[i] for i in rng.choice(len(b.NAT),128,replace=False)]
   data=b.features(rows,bank);re=b.features(replay,bank)
   os.environ["C4_BETA_DEPTH"]=str(depth)
   d=d0.clone().requires_grad_();z=z0.clone().requires_grad_();gu=g0.clone().requires_grad_();be=be0.clone().requires_grad_()
   opt=T.optim.Adam([dict(params=[d],lr=.000010),dict(params=[z],lr=.00004),dict(params=[gu],lr=.000035),dict(params=[be],lr=.00045)])
   with T.no_grad():margin=T.cat([b.cm(subset(re,T.arange(j,min(j+24,len(re[0])))),d,z,gu,be)[1] for j in range(0,len(re[0]),24)]);pos=T.where(margin>0)[0]
   history=[]
   for step in range(90):
    if left()<3400:break
    ci=T.tensor(rng.integers(len(rows),size=24));ri=T.tensor(rng.integers(len(replay),size=16))
    os.environ["C4_BETA_DEPTH"]=str((1,2,4,8)[step%4])
    loss=2.2*b.lossfn(subset(data,ci),d,z,gu,be)+1.4*b.lossfn(subset(re,ri),d,z,gu,be)
    if len(pos):
     pi=pos[T.tensor(rng.integers(len(pos),size=12))];_,mm=b.cm(subset(re,pi),d,z,gu,be);loss+=.8*F.relu(T.minimum(margin[pi],T.full_like(mm,.8))-mm).mean()
    opt.zero_grad();loss.backward();norm=float(T.nn.utils.clip_grad_norm_([d,z,gu,be],2.));assert math.isfinite(norm) and norm>0;opt.step()
    with T.no_grad():
     d.copy_(d0+(d-d0).clamp(-.008,.008));z.copy_(z0+(z-z0).clamp(-.03,.03));gu.copy_(g0+(gu-g0).clamp(-.006,.006));be.copy_((be0+(be-be0).clamp(-.08,.08)).clamp(-.5,.5))
    count_training(report,[rows[j] for j in ci.tolist()],"corpus");count_training(report,[replay[j] for j in ri.tolist()],"replay");report["training"]["margin_replay_exposures"]=report["training"].get("margin_replay_exposures",0)+(len(pi) if len(pos) else 0);history.append(float(loss.detach()))
   if not history:break
   dst=Q/f"head_{rnd:03d}";save_pair(dst,bank,pack(d,z,gu,be));q=quick(dst/"BANK.c3pk",dst/"HEAD",depth,probe,oldprobe)
   ev=dict(round=rnd,phase="corpus_head",steps=len(history),loss_start=history[0],loss_end=history[-1],quick=q,bank_sha=digest(dst/"BANK.c3pk"),head_sha=digest(dst/"HEAD"),accepted=False)
   if good(q,q0) and q["score"]>best_quick["score"]:
    best_path=dst;best_quick=q;ev["proxy_accepted"]=True
   report["rounds"].append(ev);update_report(report);print("C4_CORPUS_ROUND",json.dumps(ev),flush=True)
   del data,re,d,z,gu,be,opt;gc.collect()
  # Full audit of the single proxy-selected physical candidate before handoff.
  if best_path!=selected and left()>1800:
   full=eval_full(best_path,depth,control)
   if full is not None:
    full["quick"]=best_quick;full["depth"]=depth;full["round"]=int(best_path.name.split("_")[-1]);report["final_proposal"]=full
    if fullgood(full,anchor):
     cp(best_path,selected,full);report["selected"]=full
     for ev in report["rounds"]:
      if ev["round"]==full["round"]:ev["accepted"]=True
   update_report(report)
 else:
  # Joint stage starts from the actual accepted stage1 pair. Full native
  # generation is used for joint selection; no gradient touches HOLD.
  base=rows_at(selected/"generation");best_quick=q0
  for rnd in range(101,1000):
   if left()<5100:break
   bank=selected/"BANK.c3pk";head=selected/"HEAD";os.environ["C4_BETA_DEPTH"]=str(depth)
   # Short causal chunks from new corpus; no replay of diagnostic examples.
   groups=[];used=[]
   for r in balanced(UP,rng,3):
    g=r["g"];start=int(rng.integers(max(1,len(g)-5)));ix=list(range(start,min(start+5,len(g))))
    dd=[desc(r,j) for j in ix];used+=dd;groups.append(("natural",2.4,[x[:3] for x in dd]))
   b.CORPUS_JOINT=groups
   phase=("subject","action","object","sentence")[(rnd-1)%4]
   raw,hh,info=b.joint_step(bank,head,rows_at(selected/"generation"),phase,6000+rnd)
   dst=Q/f"joint_{rnd:03d}";dst.mkdir();atomic(dst/"BANK.c3pk",raw);atomic(dst/"HEAD",hh)
   q=quick(dst/"BANK.c3pk",dst/"HEAD",depth,probe,oldprobe)
   ev=dict(round=rnd,phase="joint_corpus",steps=info["steps"],joint=info,quick=q,accepted=False)
   # Count unique sampled targets separately; exact processed joint exposure
   # not known when a joint round hits its deadline.
   if info["steps"]>0:
    report["training"]["joint_sampled_targets"]=report["training"].get("joint_sampled_targets",0)+len(used)
   if info["changed_core_coordinates"] and info["changed_head_bytes"] and good(q,q0) and q["score"]>best_quick["score"] and left()>2000:
    full=eval_full(dst,depth,base)
    if full is not None:
     full.update(round=rnd,quick=q,depth=depth);ev.update(full)
     if fullgood(full,anchor):
      cp(dst,selected,full);report["selected"]=full;best_quick=q;ev["accepted"]=True
   report["rounds"].append(ev);update_report(report);print("C4_CORPUS_ROUND",json.dumps(ev),flush=True)
  if left()>2800:
   dst=early_probe(selected,probe,oldprobe,report,rng)
   if dst is not None and left()>1800:
    full=eval_full(dst,depth,base)
    if full is not None:
     full.update(round=900,depth=depth,quick=quick(dst/"BANK.c3pk",dst/"HEAD",depth,probe,oldprobe))
     report["early_proposal"]=full
     if fullgood(full,anchor):
      cp(dst,selected,full);report["selected"]=full
   update_report(report)
  # Depth sweep on selected weights. Trained Beta1/2 were compared on the TRAIN-only initial sweep; if a zero-Beta control wins, final sweep is a control diagnostic.
  plan=wn.NATURAL_HOLD+b.FRESH;report["depth_diagnostics"]={}
  report["selected_beta_nonzero"]=int((load(selected/"HEAD")[-1]!=0).sum())
  for k in (depth,1,2,4,8):
   if str(k) in report["depth_diagnostics"] or left()<320:continue
   v=generation_depth(selected/"BANK.c3pk",selected/"HEAD",plan,k,selected/f"holdout_depth_{k}.json");report["depth_diagnostics"][str(k)]=v
   update_report(report);print("C4_CORPUS_DEPTH",k,json.dumps(v),flush=True)
  if left()>320:
   os.environ["C4_BETA_DEPTH"]=str(depth)
   p=corpus_plan(HOLD,999,3)
   # One prompt at a time to bound generation process timeout for long text.
   rr=[]
   for row in p:
    if left()<150:break
    rr+=wn.natural_eval(selected/"BANK.c3pk",selected/"HEAD",[row])
   if rr:
    save(selected/"new_independent.json",rr);report["new_independent"]=wn.natural_metrics(rr)
   if left()>160:report["new_independent_teacher_forced"]=metrics_native(selected/"BANK.c3pk",selected/"HEAD",sample_desc(HOLD,np.random.default_rng(998),3))
 report["status"]="complete";report["training"]["unique_corpus_count"]=len(report["training"]["unique_corpus_prefixes"])
 assert digest(selected/"BANK.c3pk")==report["selected"]["bank_sha"] and digest(selected/"HEAD")==report["selected"]["head_sha"]
 update_report(report)
 print("C4_CORPUS_RESULT",json.dumps({k:v for k,v in report.items() if k not in ("rounds","training","previous","depth_comparison")}),flush=True)
 print("C4_CORPUS_EXPOSURE",json.dumps({k:v for k,v in report["training"].items() if k!="unique_corpus_prefixes"}),flush=True)
 assert_inputs()
if __name__=="__main__":main()
