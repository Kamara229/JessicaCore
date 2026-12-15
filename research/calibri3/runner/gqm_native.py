"""GQM-01 native TRAIN diagnostics. No weight update, no forced decoding, no DEV/EXAM."""
from sfl_attest import *
import collections
import statistics
def decoder():
 b=zlib.decompress((R/"TOKENIZER").read_bytes()[12:]);v,n=struct.unpack_from("<II",b);assert v==53248
 D={i:bytes([j]) for j,i in enumerate(struct.unpack_from("<256H",b,8)) if i!=65535}
 D.update({i:s.encode() for i,s in enumerate(["<|endoftext|>","<|im_start|>","<|im_end|>","<repo_name>","<reponame>","<file_sep>","<filename>","<gh_stars>","<issue_start>","<issue_comment>","<issue_closed>","<jupyter_start>","<jupyter_text>","<jupyter_code>","<jupyter_output>","<jupyter_script>","<empty_output>"])})
 for i,(a,c) in enumerate(struct.iter_unpack("<HH",b[520:])):D[i+252]=D[a]+D[c]
 return lambda ids,skip=False:b"".join(D[i] for i in ids if not skip or i>=17)
def plan_all(decode):
 g=F0["school"];seq=[];cur=[]
 for t in g["targets"]:
  if t[1]==0:
   cur.append(t)
   if t[2]==2:seq.append(cur);cur=[]
 assert len(seq)==284 and not cur
 # Original 24 diagnostic rows first, then all remaining TRAIN rows.
 order=list(sequences())+[i for i in range(len(seq)) if i not in sequences()]
 plan=[]
 for i in order:
  s=seq[i];p=list(g["prefixes"][s[0][0]]);gold=[t[2] for t in s]
  q=decode(p).decode("utf8").split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
  assert gold[-1]==2 and 2 not in gold[:-1]
  assert all(list(g["prefixes"][t[0]])==p+gold[:j] for j,t in enumerate(s))
  cap=max(24,len(gold)+4) if i not in sequences() else 24
  assert len(gold)<=cap<=160
  plan.append((i,p,gold,q,cap))
 return plan
def generate_batch(bank,rows,decode):
 tasks=[(r,k) for k in (0,1) for r in rows];payload=struct.pack("<I",len(tasks))
 for (i,p,g,q,cap),k in tasks:
  raw=q.encode("utf8");payload+=struct.pack("<III",len(raw),cap,k)+raw
 env={**os.environ,"OMP_NUM_THREADS":"2","OMP_DYNAMIC":"FALSE","C3_A910_ROLE_PLAN":str(R/"ROLE")}
 with tempfile.TemporaryDirectory(dir=W) as td:
  req=Path(td)/"req";res=Path(td)/"res";req.write_bytes(payload)
  cmd=[str(W/"native"),str(bank),*[str(R/n) for n in M["plan_names"][1:]],str(R/"TOKENIZER"),str(R/"RECIPE"),str(R/"HEAD"),"text",str(req),str(res),str(R/"CONTEXT")]
  subprocess.run(cmd,check=True,capture_output=True,timeout=100,env=env);data=res.read_bytes()
 off=0
 def take(n):
  nonlocal off
  a=struct.unpack_from("<"+"I"*n,data,off);off+=4*n;return list(a)
 assert take(1)==[len(tasks)]
 result=[];contexts={}
 for (i,p,g,q,cap),k in tasks:
  assert take(take(1)[0])==p
  n,calls,nb=take(3);ids=take(n);raw=data[off:off+nb];off+=nb
  assert raw==decode(ids,True) and 1<=n<=cap and 2 not in ids[:-1]
  assert calls==(n if k==0 else (n+1)//2)
  try:txt=raw.decode("utf8");utf8=True
  except UnicodeDecodeError:txt=raw.decode("utf8","replace");utf8=False
  lcp=0
  for x,y in zip(ids,g):
   if x!=y:break
   lcp+=1
  pairs=list(zip(ids,ids[1:]));eos=ids[-1]==2
  row=dict(index=i,mode="parallel" if k else "sequential",prompt=q,text=txt,raw_hex=raw.hex(),reference=decode(g,True).decode("utf8"),tokens=ids,reference_tokens=g,cap=cap,utf8_strict=utf8,unexpected_special=sum(x<17 and x!=2 for x in ids),exact_tokens=ids==g,exact_text=txt.strip()==decode(g,True).decode("utf8").strip(),first_correct=ids[0]==g[0],lcp=lcp,lcp_fraction=lcp/len(g),raw_eos=eos,eos_before_canonical_length=eos and n<len(g),cap_hit=not eos and n==cap,repeat_bigram_excess=len(pairs)-len(set(pairs)),calls=calls)
  result.append(row)
  contexts.setdefault(tuple(p),None)
  if lcp<len(g):contexts.setdefault(tuple(p+ids[:lcp]),None)
 assert off==len(data)
 keys=list(contexts);scored,_=native(M,bank,[list(p) for p in keys],"context_scores")
 for p,(z,_) in zip(keys,scored):contexts[p]=z
 by={r[0]:r for r in rows}
 def rank_margin(z,y):
  ce,margin=score(z,y);return dict(rank=1+int((z>z[y]).sum()),margin=margin,ce=ce)
 for row in result:
  i,p,g,q,cap=by[row["index"]];z=contexts[tuple(p)]
  row["first_token_score"]=rank_margin(z[0],g[0])
  row["second_slot_score"]=rank_margin(z[1],g[1]) if len(g)>1 else None
  j=row["lcp"]
  row["first_divergence_score"]=rank_margin(contexts[tuple(p+row["tokens"][:j])][0],g[j]) if j<len(g) else None
 return result
def summary(out,banks,plan):
 result={};missing=[]
 for label,(_,sha0) in banks.items():
  rows=[]
  for p in sorted(out.glob("batch_*_"+label+".json")):
   b=json.loads(p.read_text());assert b["sha"]==sha0 and b["model"]==label
   rows+=b["rows"]
  assert len({(r["index"],r["mode"]) for r in rows})==len(rows)
  modes={}
  for mode in ("sequential","parallel"):
   v=[r for r in rows if r["mode"]==mode];n=len(v)
   if not n:continue
   counts={k:sum(bool(r[k]) for r in v) for k in ("utf8_strict","exact_tokens","exact_text","first_correct","raw_eos","eos_before_canonical_length","cap_hit")}
   counts["any_repeated_bigram"]=sum(r["repeat_bigram_excess"]>0 for r in v)
   counts["unexpected_special"]=sum(r["unexpected_special"]>0 for r in v)
   ms=[r["first_divergence_score"]["margin"] for r in v if r["first_divergence_score"]]
   modes[mode]=dict(n=n,counts=counts,mean_lcp=sum(r["lcp"] for r in v)/n,mean_lcp_fraction=sum(r["lcp_fraction"] for r in v)/n,first_margin_median=statistics.median(r["first_token_score"]["margin"] for r in v),first_divergence_margin_median=statistics.median(ms) if ms else None,second_slot_correct=sum(r["second_slot_score"] is not None and r["second_slot_score"]["margin"]>0 for r in v),second_slot_n=sum(r["second_slot_score"] is not None for r in v),semantic_correct=None,grammar_correct=None,proper_eos=None,complete_valid_response=None)
  # paired comparison restricted to identical prompts actually processed
  result[label]=dict(sha=sha0,modes=modes,covered_pairs=len({r["index"] for r in rows}),pair_exact_discordance=sum(1 for i in {r["index"] for r in rows} if len({r["exact_tokens"] for r in rows if r["index"]==i})>1))
  if len(rows)!=2*len(plan):missing.append(label)
 save(out/"REPORT.json",dict(protocol="GQM-01",status="partial" if missing else "completed",train_only=True,training_performed=False,candidate_accepted=False,planned_prompts=len(plan),incomplete_models=missing,results=result,notes="Canonical exact metrics and raw EOS are diagnostic only. Semantic/grammar/role/valid termination need separate reviewed labels. No held-out generalization claimed."))
def main(first,last,out):
 source=json.loads((out/"SOURCE.json").read_text());decode=decoder();plan=plan_all(decode)
 banks={"F55":(R/"BANK.c3pk",P),"E3":(B,E)}
 for a in source["eligible"]:
  d=Path(os.environ["GITHUB_WORKSPACE"])/"sfl-source/proposals"/a["name"]
  bank,tsha=candidate(d);assert tsha==a["sha"];banks[a["name"]]=(bank,tsha)
 deadline=int(os.environ["GQM_DEADLINE"])
 for start in range(first,min(last,len(plan)),4):
  rows=plan[start:start+4]
  for label,(bank,sha0) in banks.items():
   dest=out/f"batch_{start:03d}_{label}.json"
   if dest.exists():
    v=json.loads(dest.read_text());assert v["sha"]==sha0 and v["model"]==label and [(r["index"],r["mode"]) for r in v["rows"]]==[(r[0],"parallel" if k else "sequential") for k in (0,1) for r in rows]
    continue
   if time.time()+240>deadline:
    summary(out,banks,plan);print("GQM_BUDGET_CHECKPOINT",flush=True);return
   for attempt in range(2):
    try:
     st=time.perf_counter();v=generate_batch(bank,rows,decode);break
    except subprocess.TimeoutExpired:
     if attempt or time.time()+240>deadline:raise
     print("GQM_RETRY_NATIVE_TIMEOUT",start,label,flush=True)
   save(dest,dict(model=label,sha=sha0,seconds=time.perf_counter()-st,rows=v))
   print("GQM_BATCH",start,label,len(v),flush=True)
  summary(out,banks,plan)
 assert_inputs();summary(out,banks,plan)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--first",type=int,required=True);p.add_argument("--last",type=int,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();main(a.first,a.last,a.out)
