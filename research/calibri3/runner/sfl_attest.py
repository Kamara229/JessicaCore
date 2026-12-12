"""Fresh native guards of candidate physical bytes and actual TRAIN generation.
Never promote, never replace F55 or modify runtime. Exact historical reserves.
"""
from sfl_train import *
import collections
def candidate(d):
 p=json.loads((d/"PATCH.json").read_text());raw=(R/"BANK.c3pk").read_bytes()
 assert p["parent_sha"]==P and p["seed_sha"]==E and p["mids"]==[257,260,263,266,269,272] and p["bank_bytes"]==len(raw)==7232156
 b=bytearray(raw);delta=zlib.decompress(base64.b64decode(p["xor_zlib_b64"],validate=True));off=0;i=12
 for k in range(409):
  o,j,n,t=struct.unpack_from("<IIII",raw,i);c=i+16+t;s=c+(1<<n)*16;e=s+2*o
  if k in p["mids"]:
   q=e-c;b[c:e]=np.bitwise_xor(np.frombuffer(raw[c:e],"u1"),np.frombuffer(delta[off:off+q],"u1")).tobytes();off+=q
  i=e
 assert i==len(raw) and off==len(delta) and sha(b)==p["trial_sha"]
 dest=W/("trial_"+p["trial_sha"]+".c3pk");dest.write_bytes(b);return dest,p["trial_sha"]
def guard(proposals,out,k,first,last):
 out.mkdir(parents=True,exist_ok=True);name=["legacy","school"][k];ps,ts,by,order=groups(k);ce,ma,pr,res=L[k];order_sha=sha(json.dumps(order,separators=(",",":")).encode())
 for d in sorted(proposals.glob("trial_*")):
  dest=out/d.name/name;dest.mkdir(parents=True,exist_ok=True);pp=json.loads((d/"PROPOSAL.json").read_text())
  if pp["status"]!="candidate_exported":
   save(dest/"PROGRESS.json",dict(status="no_candidate",candidate_accepted=False));continue
  if k:
   prior=out/d.name/"legacy"/"PROGRESS.json"
   if not prior.exists() or json.loads(prior.read_text())["status"]!="pass":
    save(dest/"PROGRESS.json",dict(status="skipped_legacy_not_passed",candidate_accepted=False));continue
  bank,tsha=candidate(d);existing={}
  def valid(b):
   p=dest/f"batch_{b:03d}.json"
   if not p.exists():return None
   v=json.loads(p.read_text());keys=order[b*48:(b+1)*48];ix=[j for a in keys for j in by[a]]
   assert v["parent_sha"]==P and v["trial_sha"]==tsha and v["order_sha"]==order_sha and v["batch"]==b and v["keys"]==keys and [r[0] for r in v["rows"]]==ix
   for i,w,pc,pm,tc,tm,prot,rr in v["rows"]:
    assert w==ts[i][3] and prot==bool(pr[i]) and rr==res[i] and np.isfinite([pc,pm,tc,tm]).all() and abs(pc-ce[i])<.002 and abs(pm-ma[i])<.002
   return v
  count=(len(ps)+47)//48
  existing={b:v for b in range(count) if (v:=valid(b)) is not None}
  def broken(v):return any(r[6] and (r[5]<=0 or r[5]<r[7]) for r in v["rows"])
  for b in range(first,min(last,count)):
   if any(broken(v) for v in existing.values()):break
   if b in existing:continue
   keys=order[b*48:(b+1)*48];p=[ps[i] for i in keys]
   a,at=native(M,R/"BANK.c3pk",p,"context_scores");v,vt=native(M,bank,p,"context_scores");rows=[]
   for i,(az,_),(vz,_) in zip(keys,a,v):
    for j in by[i]:
     _,s,y,w=ts[j];pc,pm=score(az[s],y);tc,tm=score(vz[s],y);assert (pm>0)==(ma[j]>0) and abs(pc-ce[j])<.002 and abs(pm-ma[j])<.002
     rows.append([j,w,pc,pm,tc,tm,bool(pr[j]),float(res[j])])
   save(dest/f"batch_{b:03d}.json",dict(parent_sha=P,trial_sha=tsha,order_sha=order_sha,batch=b,keys=keys,rows=rows,native_seconds=at+vt))
   existing[b]=valid(b);print("GUARD",d.name,name,b,len(rows),not broken(existing[b]),flush=True)
  rows=[r for b,v in sorted(existing.items()) for r in v["rows"]];prefix=[p for b,v in sorted(existing.items()) for p in v["keys"]]
  assert len(set(r[0] for r in rows))==len(rows) and len(set(prefix))==len(prefix)
  a=np.array(rows);idx=a[:,0].astype(int);full=len(rows)==len(ts) and len(prefix)==len(ps) and len(existing)==count
  pc=float(np.average(a[:,2],weights=a[:,1]));tc=float(np.average(a[:,4],weights=a[:,1]));fc=float(np.average(ce[idx],weights=a[:,1]))
  fail=int(np.sum((a[:,6]>0)&(a[:,5]<a[:,7])));lost=int(np.sum((a[:,6]>0)&(a[:,5]<=0)))
  status="rejected_reserve" if fail or lost else ("pass" if full and tc<=min(pc,fc) else "rejected_ce" if full else "partial")
  save(dest/"PROGRESS.json",dict(status=status,parent_sha=P,trial_sha=tsha,full=full,prefixes=len(prefix),targets=len(rows),protected=int(a[:,6].sum()),lost=lost,reserve_fail=fail,parent_ce=pc,frozen_parent_ce=fc,trial_ce=tc,correct_parent=int((a[:,3]>0).sum()),correct_trial=int((a[:,5]>0).sum()),native_seconds=sum(v["native_seconds"] for v in existing.values()),candidate_accepted=False))
  print("GUARD_SUMMARY",d.name,name,(dest/"PROGRESS.json").read_text(),flush=True)
  assert_inputs()
def generation(proposals,guards,out,first=0,last=6):
 assert 0<=first<last<=6
 out.mkdir(parents=True,exist_ok=True);b=zlib.decompress((R/"TOKENIZER").read_bytes()[12:]);v,n=struct.unpack_from("<II",b);assert v==53248
 D={i:bytes([j]) for j,i in enumerate(struct.unpack_from("<256H",b,8)) if i!=65535};D.update({i:s.encode() for i,s in enumerate(["<|endoftext|>","<|im_start|>","<|im_end|>","<repo_name>","<reponame>","<file_sep>","<filename>","<gh_stars>","<issue_start>","<issue_comment>","<issue_closed>","<jupyter_start>","<jupyter_text>","<jupyter_code>","<jupyter_output>","<jupyter_script>","<empty_output>"])})
 for i,(a,c) in enumerate(struct.iter_unpack("<HH",b[520:])):D[i+252]=D[a]+D[c]
 def decode(ids,skip=False):return b"".join(D[i] for i in ids if not skip or i>=17)
 seq=sequences();plan=[]
 for i,(p,g) in seq.items():
  prompt=decode(p).decode("utf8").split("<|im_start|>user\n")[1].split("<|im_end|>")[0];assert len(g)<=24
  plan.append((i,p,g,prompt))
 banks={"F55":(R/"BANK.c3pk",P),"E3":(B,E)}
 for d in sorted(proposals.glob("trial_*")):
  if not (d/"PATCH.json").exists():continue
  # Only full dual token guard passes proceed to free generation.
  lp=guards/d.name/"legacy"/"PROGRESS.json";sp=guards/d.name/"school"/"PROGRESS.json"
  if not lp.exists() or not sp.exists():continue
  l=json.loads(lp.read_text());s=json.loads(sp.read_text())
  if l["status"]=="pass" and s["status"]=="pass":
   bank,sha0=candidate(d);assert l["trial_sha"]==s["trial_sha"]==sha0 and l["protected"]+s["protected"]==2240
   banks[d.name]=(bank,sha0)
 if len(banks)==2:
  save(out/"REPORT.json",dict(status="no_dual_guard_pass",candidate_accepted=False));return
 for label,(bank,sha0) in banks.items():
  for batch in range(first,last):
   dest=out/f"{label}_{batch:02d}.json"
   if dest.exists():
    cached=json.loads(dest.read_text());assert cached["bank_sha"]==sha0
    expected=[(r[0],"parallel" if k else "sequential") for k in (0,1) for r in plan[batch*4:(batch+1)*4]]
    assert [(r["index"],r["mode"]) for r in cached["rows"]]==expected
    for r in cached["rows"]:
     assert 1<=len(r["tokens"])<=24 and 2 not in r["tokens"][:-1] and r["eos"]==(r["tokens"][-1]==2)
     assert r["text"]==decode(r["tokens"],True).decode("utf8","replace")
    continue
   rows=plan[batch*4:(batch+1)*4];tasks=[(r,k) for k in (0,1) for r in rows];payload=struct.pack("<I",len(tasks))
   for (i,p,g,prompt),k in tasks:
    q=prompt.encode("utf8");payload+=struct.pack("<III",len(q),24,k)+q
   env={**os.environ,"OMP_NUM_THREADS":"2","OMP_DYNAMIC":"FALSE","C3_A910_ROLE_PLAN":str(R/"ROLE")}
   with tempfile.TemporaryDirectory(dir=W) as td:
    req=Path(td)/"req";res=Path(td)/"res";req.write_bytes(payload);start=time.perf_counter()
    cmd=[str(W/"native"),str(bank),*[str(R/n) for n in M["plan_names"][1:]],str(R/"TOKENIZER"),str(R/"RECIPE"),str(R/"HEAD"),"text",str(req),str(res),str(R/"CONTEXT")]
    proc=subprocess.run(cmd,check=True,capture_output=True,text=True,timeout=100,env=env);data=res.read_bytes()
   off=0
   def take(n):
    nonlocal off
    a=struct.unpack_from("<"+"I"*n,data,off);off+=4*n;return list(a)
   assert take(1)==[len(tasks)];results=[]
   for (i,p,g,prompt),k in tasks:
    assert take(take(1)[0])==p
    n,calls,nb=take(3);ids=take(n);text=data[off:off+nb];off+=nb;assert text==decode(ids,True) and 1<=n<=24 and 2 not in ids[:-1] and calls==(n if k==0 else (n+1)//2)
    lcp=0
    for a,c in zip(ids,g):
     if a!=c:break
     lcp+=1
    pairs=list(zip(ids,ids[1:]))
    results.append(dict(index=i,mode="parallel" if k else "sequential",text=text.decode("utf8","replace"),tokens=ids,reference=decode(g,True).decode("utf8"),exact_tokens=ids==g,exact_text=text.decode("utf8","replace").strip()==decode(g,True).decode("utf8").strip(),first_correct=ids[0]==g[0],eos=ids[-1]==2,lcp=lcp,repeated_bigrams=len(pairs)-len(set(pairs))))
   assert off==len(data);save(dest,dict(bank_sha=sha0,seconds=time.perf_counter()-start,rows=results))
  print("GEN_CHUNK_COMPLETE",label,first,last,flush=True)
 if any(not (out/f"{label}_{i:02d}.json").exists() for label in banks for i in range(6)):
  save(out/"REPORT.json",dict(status="partial",candidate_accepted=False,train_only=True))
  assert_inputs();return
 summary={};paths={}
 for label,(_,sha0) in banks.items():
  rows=[r for i in range(6) for r in json.loads((out/f"{label}_{i:02d}.json").read_text())["rows"]];assert len(rows)==48
  paths[label]={(r["index"],r["mode"]):r["tokens"] for r in rows}
  summary[label]={k:dict(exact_tokens=sum(r["exact_tokens"] for r in rows if r["mode"]==k),exact_text=sum(r["exact_text"] for r in rows if r["mode"]==k),first_correct=sum(r["first_correct"] for r in rows if r["mode"]==k),eos=sum(r["eos"] for r in rows if r["mode"]==k),repetitions=sum(r["repeated_bigrams"] for r in rows if r["mode"]==k)) for k in ("sequential","parallel")}
 save(out/"REPORT.json",dict(status="completed",metrics=summary,changed_paths_vs_E3={k:sum(v[i]!=paths["E3"][i] for i in v) for k,v in paths.items()},candidate_accepted=False,train_only=True))
 assert_inputs()
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("phase",choices=["guard","generate"]);p.add_argument("--proposals",type=Path,required=True);p.add_argument("--guards",type=Path,required=True);p.add_argument("--out",type=Path);p.add_argument("--group",type=int,default=0);p.add_argument("--first",type=int,default=0);p.add_argument("--last",type=int,default=54);a=p.parse_args()
 try:
  if a.phase=="guard":guard(a.proposals,a.guards,a.group,a.first,a.last)
  else:generation(a.proposals,a.guards,a.out,a.first,min(a.last,6))
 except subprocess.TimeoutExpired as e:
  print("RETRYABLE_NATIVE_TIMEOUT",e.timeout,flush=True);sys.exit(75)
