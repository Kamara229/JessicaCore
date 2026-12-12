"""GFL-01: one physical HEAD lineage, direct Adam and native paired evaluation.
Do not optimize a historical per-token veto; preserve the immutable rollback.
All training is TRAIN gold-prefix only. No decoder rules or external model.
"""
from head_direct_worker import *
import re
G=O/"gfl";G.mkdir(exist_ok=True)
GI=read(O/"GFL_IDENTITY.json");SEED=GI["seed_head"];S=O/"candidates"/SEED
assert digest(S/"HEAD")==SEED and digest(A4)==GI["bank"]==S4
def load_head(p):
 v=parse_head(p.read_bytes());assert all(q[0]==IDS for q in v)
 return T.tensor(np.stack([x[1] for x in v])),T.tensor(np.stack([x[2] for x in v]))
def roles():
 mp={}
 for _,p,g,q,cap in PLAN:
  raw=DEC(g,True);words=list(re.finditer(rb"[^\s.]+",raw));off=0
  for j,y in enumerate(g):
   bs=DEC([y],True);end=off+len(bs)
   hits=[k for k,m in enumerate(words) if off<m.end() and end>m.start()]
   factor=1.0+ (1.5 if hits and end>=words[hits[-1]].end() else 0.)+(1. if len(words)==1 else 0.)
   for slot in (0,1):
    if j>=slot:
     key=(tuple(p+g[:j-slot]),slot,y);mp[key]=max(mp.get(key,1.),factor)
   off=end
 ps,ts,by,order=groups(1);return T.tensor([mp.get((tuple(ps[i]),ts[j][1],ts[j][2]),1.) for i in order for j in by[i]])
def metrics(rows):
 out=dict(rows=len(rows),first=0,exact=0,utf8=0,repeat=0,sentences=0,complete_sentences=0,subject=0,action=0,object=0,ordered=0)
 for r in rows:
  out["first"]+=r["first_correct"];out["exact"]+=r["exact_tokens"];out["utf8"]+=r["utf8_strict"];out["repeat"]+=r["repeat_bigram_excess"]>0
  ref=re.findall(r"[а-яё]+",r["reference"].casefold());words=re.findall(r"[а-яё]+",r["text"].casefold()) if r["utf8_strict"] and not r["unexpected_special"] else []
  if len(ref)==3:
   out["sentences"]+=1;out["subject"]+=bool(words and words[0]==ref[0]);out["action"]+=ref[1] in words;out["object"]+=ref[2] in words
   out["complete_sentences"]+=bool(words==ref and r["text"].strip().casefold()==" ".join(ref)+"." and r["utf8_strict"] and r["raw_eos"] and not r["unexpected_special"])
   for a,b in zip(ref,words):
    if a!=b:break
    out["ordered"]+=1
 return out
def load_rows(p):
 rows={}
 for f in sorted(p.glob("batch_*.json")):
  q=read(f)
  for r in q["rows"]:
   key=(r["index"],r["mode"]);assert key not in rows;rows[key]=r
 return rows
def report():
 p=G/"HEAD";base=load_rows(S/"generation");trial=load_rows(G/"generation");assert set(trial)<=set(base)
 a=metrics([base[k] for k in sorted(trial)]);b=metrics([trial[k] for k in sorted(trial)])
 changes=[dict(index=k[0],mode=k[1],prompt=base[k]["prompt"],reference=base[k]["reference"],before=base[k]["text"],after=trial[k]["text"]) for k in sorted(trial) if base[k]["tokens"]!=trial[k]["tokens"]]
 lost_exact=sum(base[k]["exact_tokens"] and not trial[k]["exact_tokens"] for k in trial)
 rank=lambda m:(m["complete_sentences"],m["exact"],m["subject"]+m["action"]+m["object"],m["ordered"],m["first"],-m["repeat"])
 # A single successor, with same-row full evaluation required before promotion.
 # UTF8/special loss and exact-answer loss are real output regressions; historical
 # token errors are reported but not a veto in GFL.
 ok=len(trial)==568 and rank(b)>rank(a) and not lost_exact and not any(base[k]["utf8_strict"] and not trial[k]["utf8_strict"] or trial[k]["unexpected_special"]>base[k]["unexpected_special"] for k in trial)
 save(G/"REPORT.json",dict(train_only=True,production_promotion=False,seed_head=SEED,bank_sha=S4,trial_head=digest(p) if p.exists() else None,training=read(G/"TRAINING.json"),baseline_full=metrics(list(base.values())),paired_baseline=a,paired_trial=b,full=len(trial)==568,lost_exact=lost_exact,selected_head=digest(p) if ok else SEED,provisional_successor=bool(ok),semantic_review_required=True,changes=changes,remaining_seconds=max(0,int(left())),limitations="Single lineage. No historical per-token veto. Structured TRAIN proxies only; no independent generalization or full native token guard. Partial generation cannot replace the seed."))
def main():
 assert_inputs();assert digest(A4)==S4
 aa=[all_data("AD4",k) for k in (0,1)];d0,z0=load_head(S/"HEAD")
 with T.no_grad():baseline=[inspect(a,d0,z0) for a in aa]
 assert baseline[0]["correct"]==1023 and baseline[1]["correct"]==1512 and abs(baseline[1]["ce"]-5.500932216644287)<.003
 d=d0.clone().requires_grad_();z=z0.clone().requires_grad_();w=roles();assert len(w)==3784
 opt=T.optim.Adam([{"params":[d],"lr":.0005},{"params":[z],"lr":.015}])
 hist=[];rng=T.Generator();school=aa[1];legacy=aa[0]
 # At most two complete epochs, one evolving candidate (no parallel search).
 # Reserve the rest of the 10-minute job for actual native generation.
 for ep in range(2):
  if left()<200:break
  rng.manual_seed(20261211+ep);perm=T.randperm(len(school[0]),generator=rng);complete=True
  for off in range(0,len(perm),96):
   if left()<180:complete=False;break
   ix=perm[off:off+96];iy=T.randint(len(legacy[0]),(96,),generator=rng)
   a=tuple(v[ix] for v in school);b=tuple(v[iy] for v in legacy)
   cs,ms=ce_margin(a,d,z);cl,ml=ce_margin(b,d,z)
   ws=a[8]*(1.+3.*a[11].float())*w[ix]
   ls=(ws*(cs+.35*F.softplus(1-ms))).sum()/ws.sum()
   # Same direct Adam family, but soft replay instead of a strict AD4 guard.
   loss=ls+2.*(cl*b[8]).sum()/b[8].sum()+.001*((d-d0).square().mean()+(z-z0).square().mean())
   opt.zero_grad();loss.backward();T.nn.utils.clip_grad_norm_([d,z],5.);opt.step()
  if not complete:break
  raw=head_bytes(d,z);atomic(G/"HEAD",raw)
  with T.no_grad():hist.append(dict(epoch=ep+1,sha=sha(raw),legacy=inspect(legacy,d,z),school=inspect(school,d,z)))
  save(G/"TRAINING.json",dict(baseline=baseline,epochs=hist,optimizer="Adam",lr_down=.0005,lr_up=.015,legacy_replay_weight=2.,head_sha=sha(raw),core_unchanged=True,head_bytes=len(raw),added_bytes=7128))
  print("GFL_EPOCH",hist[-1],flush=True)
  report()
 if not (G/"HEAD").exists():report();return
 # First evaluate a fixed diverse 48-row screen, then remaining batches
 # including all classifications. Paired comparisons always use identical rows.
 priority=[0,7,18,35,52,70];order=priority+[i for i in range(71) if i not in priority]
 for b in order:
  if left()<105:break
  try:generation(A4,G/"HEAD",G/"generation",b)
  except subprocess.TimeoutExpired as e:
   save(G/"NATIVE_TIMEOUT.json",dict(batch=b,seconds=e.timeout));break
  report()
 report()
if __name__=="__main__":main()
