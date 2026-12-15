"""Independent durable remote replay gradient at exact E3 (TRAIN only).
Do not mix these checkpoints with prior local sfl01_replay_gradient.py outputs.
"""
from tail import *
import base64,zlib,zipfile,io,os,subprocess,sys,argparse,tempfile,platform
P="efd4ab9c67d339fce5b7d1957dcecb0492dbeaf8b0d3049ac9ed9554662bdbdd"
E="fb5286431b017715997e640268d461cb4810757a5bea4cdd5eb1080458c4c759"
sha=lambda b:hashlib.sha256(b).hexdigest()
def digest(p):return sha(p.read_bytes())
def save(p,d):
 t=p.with_suffix(".tmp");t.write_text(json.dumps(d,sort_keys=True,allow_nan=False)+"\n")
 with t.open("rb") as f:os.fsync(f.fileno())
 os.replace(t,p)
 fd=os.open(p.parent,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
def assert_inputs():
 m=json.loads((R/"manifest.json").read_text())
 assert len(m["sha256"])==62 and all(digest(R/k)==v for k,v in m["sha256"].items())
 assert not m["dev_scored"] and not m["exam_accessed"] and digest(R/"BANK.c3pk")==P
 return m
def restore_bank():
 patch=json.loads((W/"RISL_E3_PATCH.json").read_text())
 assert patch["parent_sha"]==P and patch["trial_sha"]==E and patch["mids"]==[257,260,263,266,269,272]
 raw=(R/"BANK.c3pk").read_bytes();buf=bytearray(raw);delta=zlib.decompress(base64.b64decode(patch["xor_zlib_b64"],validate=True));off=0;p=12
 assert len(raw)==patch["bank_bytes"]==7232156 and raw[:12]==struct.pack("<4sII",b"C3PK",1,409)
 for i in range(409):
  o,j,b,n=struct.unpack_from("<IIII",raw,p);c=p+16+n;s=c+(1<<b)*16;end=s+2*o
  if i in patch["mids"]:
   q=end-c;buf[c:end]=np.bitwise_xor(np.frombuffer(raw[c:end],"u1"),np.frombuffer(delta[off:off+q],"u1")).tobytes();off+=q
  p=end
 assert p==len(raw) and off==len(delta) and sha(buf)==E
 out=W/"E3.c3pk";out.write_bytes(buf);return out
def load_ledger():
 stages=["a1015","b54","f54","h54","b55","f55"]
 hashes=[("8b782446cf4849c3d6240eee58de78edf347df4399f606bc344944b5f1460a27","29e0e9a93646f5df959abca410bbbe6023f818a544f207b28ed20cb0760f24b3"),("99d30aaf618e25985531dd0296cd5a99bd9eac298cecff8f1bed9f30669a88df","711156b1835fdfdd8a01f9bf1ea599c5ee781787c36904ad0173b5c0a2823aec"),("a5803391972fe21d5c4fb4785b42c7d308fec0f9d29bc9939989d2c0f3fe7360","59b5e5c527df542c64e90e297a51977750ec402105582c1a0a37aa64a93b8007"),("6acc90e3c412299b642dbda94c5e289ae64a31d9de4f769cc64bd6eee5f354d4","5a9854a8ac39e35e2ee74cfaf7d873f02582053eb514b20fa5f53b5383c27856"),("1eff5b2e977b9916111c7cff6f4ee64b36feb579cf7096028cb6ff0972b5d0a7","466deef69eebe5a828b1fec1fd7d4f5a681f78b937e12882c5f117523abaa409"),("ef1b4adec41861f4ea6cb53b1df4cd466ad1b290c11741328b528f739022816f","7112b83af0432cdf6ca2a1803e429413e6774e8ba4875562e19ccd67f26f61a7")]
 hist=[[],[]]
 for st,ex in zip(stages,hashes):
  with zipfile.ZipFile(W/("guard-"+st+".zip")) as z:
   a={sha(z.read(k)):z.read(k) for k in z.namelist() if k.endswith(".npz")};assert set(a)==set(ex)
   for i,k in enumerate(ex):
    with np.load(io.BytesIO(a[k]),allow_pickle=False) as t:
     assert t["margin"].shape==t["ce"].shape==((1232,3784)[i],)
     hist[i].append((t["ce"].copy(),t["margin"].copy()))
 out=[]
 for i,ls in enumerate(hist):
  a=np.stack([m for c,m in ls]);pr=(a>0).any(0);res=np.max(np.where(a>0,np.minimum(a*.5,.02),0),axis=0);ce,ma=ls[-1]
  assert np.all(ma[pr]>=res[pr]) and sha(res.astype("<f8").tobytes())==["5aaab042918680d1ea4b5078c226c6c5f7b0925115f29ad8065a9c7c600a1ddc","a97aed7a3d712d16ccfbd1a2c41395e8e5c26304d1f4c0434940f49d29cbcda3"][i]
  out.append((ce,ma,pr,res))
 assert sum(int(x[2].sum()) for x in out)==2240
 return out
def native(m,bank,ps,mode):
 env={**os.environ,"OMP_NUM_THREADS":"2","OMP_DYNAMIC":"FALSE","C3_A910_ROLE_PLAN":str(R/"ROLE")}
 with tempfile.TemporaryDirectory(dir=W) as td:
  req=Path(td)/"in.bin";out=Path(td)/"out.bin";req.write_bytes(struct.pack("<I",len(ps))+b"".join(struct.pack("<"+"I"*(len(p)+1),len(p),*p) for p in ps))
  cmd=[str(W/"native"),str(bank),*[str(R/n) for n in m["plan_names"][1:]],str(R/"TOKENIZER"),str(R/"RECIPE"),"-" if mode=="tail7" else str(R/"HEAD"),mode,str(req),str(out),"-" if mode=="tail7" else str(R/"CONTEXT")]
  start=time.perf_counter();subprocess.run(cmd,check=True,capture_output=True,timeout=100,env=env);secs=time.perf_counter()-start;raw=out.read_bytes()
  assert struct.unpack_from("<I",raw)[0]==len(ps);off=4;rows=[]
  for p in ps:
   n=640+2*53248+(352 if mode=="tail7" else 320)*len(p);a=np.frombuffer(raw[off:off+4*n],"<f4").copy();assert np.isfinite(a).all();off+=4*n;rows.append((a[640:640+2*53248].reshape(2,53248),a[640+2*53248:]))
  assert off==len(raw)
 return rows,secs
def score(v,y):
 x=v.astype("f8");return float(np.logaddexp.reduce(x)-x[y]),float(x[y]-max(x[:y].max() if y else -np.inf,x[y+1:].max() if y+1<len(x) else -np.inf))
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--limit",type=int,default=1);ap.add_argument("--checkpoint",type=Path,required=True);a=ap.parse_args();assert 1<=a.limit<=71
 o=a.checkpoint.resolve();o.mkdir(parents=True,exist_ok=True)
 m=assert_inputs();bank=restore_bank();ledger=load_ledger();g=json.loads((R/"fixtures.json").read_text())["legacy"];ps=g["prefixes"];ts=g["targets"];ce,ma,pr,res=ledger[0]
 by=[[] for _ in ps];sl=np.full(len(ps),np.inf)
 for j,(i,s,y,w) in enumerate(ts):
  by[i].append(j)
  if pr[j]:sl[i]=min(sl[i],ma[j]-res[j])
 rank=sorted(range(len(ps)),key=lambda i:(sl[i],i));order=rank[:48]+sorted(rank[48:],key=lambda i:(ps[i],i));order_sha=sha(json.dumps([[0,i] for i in order],separators=(",",":")).encode())
 assert order_sha=="68165e91e6e32d4f7b4c82be0d47dc707748b87087f23dc0bdb3ec75282c2d57"
 assert len(ps)==846 and len(ts)==1232 and sum(t[3] for t in ts)==1599
 # Bind immutable science inputs and execution backend. Compiler differences are not hidden.
 key={"schema":1,"parent_sha":P,"seed_sha":E,"order_sha":order_sha,"source_sha":digest(Path(__file__)),"tail_sha":digest(W/"tail.py"),"manifest_sha":digest(R/"manifest.json"),"numpy":np.__version__,"torch":T.__version__,"batch_size":12}
 assert key["tail_sha"]=="200ce42ce060fe984228483639b16cd4942e40af2d23d7bbd2d9003343f1fd60"
 ip=o/"IDENTITY.json"
 if ip.exists():assert json.loads(ip.read_text())==key
 else:save(ip,key)
 identity=digest(ip)
 # A checkpoint is committed only when its JSON and NPZ agree. Orphan NPZ without JSON is uncommitted.
 def valid(b):
  j=o/f"batch_{b:03d}.json";n=j.with_suffix(".npz")
  if not j.exists():return None
  d=json.loads(j.read_text());keys=order[b*12:(b+1)*12];ix=[i for k in keys for i in by[k]]
  assert d["identity"]==identity and d["batch"]==b and d["prefixes"]==keys and d["targets"]==ix and digest(n)==d["npz_sha"]
  with np.load(n,allow_pickle=False) as q:
   assert q["gradient_sum"].shape==(2304,) and np.isfinite(q["gradient_sum"]).all() and q["targets"].tolist()==ix and q["prefixes"].tolist()==keys and np.array_equal(q["weights"],[ts[i][3] for i in ix])
  return d
 existing={b:d for b in range(71) if (d:=valid(b)) is not None}
 before={b:d["npz_sha"] for b,d in existing.items()}
 net=Shadow();raw=bank.read_bytes()
 with T.no_grad():
  for i in net.mids:
   c,s,code,shape,unit,dc,ds=net.train[i];cent,scale,end=net.rec[i][4:];nc=f16(raw[cent:scale]).reshape_as(c);ns=f16(raw[scale:end]);dc.copy_((nc-c)/unit);ds.copy_((ns/s).log());assert T.equal(ste(c+unit*dc),nc) and T.equal(ste(s*ds.exp()),ns)
 for b in [k for k in range(71) if k not in existing][:a.limit]:
  keys=order[b*12:(b+1)*12];prefixes=[ps[i] for i in keys];ix=[j for k in keys for j in by[k]]
  parent,pt=native(m,R/"BANK.c3pk",prefixes,"context_scores");seed,et=native(m,bank,prefixes,"context_scores");tail,bt=native(m,R/"BANK.c3pk",prefixes,"tail7")
  grad=np.zeros(2304,"f8");rows=[];err=0.;parerr=0.;clock=time.perf_counter()
  for k,ids,(pz,_),(nz,_),(_,v) in zip(keys,prefixes,parent,seed,tail):
   t=len(ids);z,_,_,_=net.forward(T.from_numpy(v[:t*320].reshape(t,320)),T.from_numpy(v[t*320:].reshape(t,32)),ids);zz=z.detach().numpy();err=max(err,float(np.max(np.abs(zz-nz))));assert np.array_equal(zz.argmax(-1),nz.argmax(-1));loss=0
   for j in by[k]:
    _,s,y,w=ts[j];pc,pm=score(pz[s],y);ec,em=score(nz[s],y);parerr=max(parerr,abs(pc-ce[j]),abs(pm-ma[j]))
    assert (pm>0)==(ma[j]>0) and (not pr[j] or (pm>=res[j] and em>=res[j]))
    loss=loss+w*(z[s].logsumexp(0)-z[s,y]);rows.append([j,w,pc,pm,ec,em,bool(pr[j]),float(res[j])])
   grad+=net.vector_grad(loss)
  assert err<.002 and parerr<.002 and np.isfinite(grad).all()
  n=o/f"batch_{b:03d}.npz";tmp=n.with_suffix(".tmp")
  with tmp.open("wb") as f:
   np.savez_compressed(f,gradient_sum=grad,targets=np.array(ix),prefixes=np.array(keys),weights=np.array([ts[j][3] for j in ix]),rows=np.array(rows));f.flush();os.fsync(f.fileno())
  os.replace(tmp,n)
  d={"identity":identity,"batch":b,"prefixes":keys,"targets":ix,"npz_sha":digest(n),"native_seconds":pt+et+bt,"gradient_seconds":time.perf_counter()-clock,"max_logit_error":err,"max_parent_error":parerr,"executable_sha":digest(W/"native"),"platform":platform.platform(),"protected":sum(bool(pr[j]) for j in ix)}
  save(n.with_suffix(".json"),d);existing[b]=valid(b);print("COMMITTED",json.dumps(d),flush=True)
 total=np.zeros(2304);allix=[];allp=[];weight=0
 for b,d in sorted(existing.items()):
  assert b not in before or d["npz_sha"]==before[b]
  with np.load(o/f"batch_{b:03d}.npz",allow_pickle=False) as q:
   total+=q["gradient_sum"];allix+=q["targets"].tolist();allp+=q["prefixes"].tolist();weight+=float(q["weights"].sum())
 assert len(allix)==len(set(allix)) and len(allp)==len(set(allp))
 full=len(allix)==1232 and len(allp)==846 and weight==1599 and len(existing)==71
 tmp=o/"ACCUMULATED.tmp"
 with tmp.open("wb") as f:np.savez_compressed(f,gradient_sum=total,gradient_mean=total/weight,weight_sum=weight);f.flush();os.fsync(f.fileno())
 os.replace(tmp,o/"ACCUMULATED.npz")
 report={"identity":identity,"restored_batches":sorted(before),"completed_batches":sorted(existing),"prefixes":len(allp),"targets":len(allix),"weight_sum":weight,"full_gradient":full,"protected":sum(d["protected"] for d in existing.values()),"native_seconds":sum(d["native_seconds"] for d in existing.values()),"gradient_seconds":sum(d["gradient_seconds"] for d in existing.values()),"max_logit_error":max(d["max_logit_error"] for d in existing.values()),"max_parent_error":max(d["max_parent_error"] for d in existing.values()),"accumulated_sha":digest(o/"ACCUMULATED.npz"),"gradient_norm":float(np.linalg.norm(total/weight)),"candidate_accepted":False}
 assert_inputs();assert digest(bank)==E;save(o/"PROGRESS.json",report);print("SUMMARY",json.dumps(report),flush=True)
if __name__=="__main__":main()
