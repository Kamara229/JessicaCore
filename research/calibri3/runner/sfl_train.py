"""Research-only SFL-01 at E3, cumulative replay and school gradients, exact FP16 projection.
No model promotion, no DEV/EXAM. Independent remote evidence; never merge local gradients.
"""
from replay_worker import *
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix,vstack
import re
M=assert_inputs();B=restore_bank();L=load_ledger();F0=json.loads((R/"fixtures.json").read_text())
N=2304
PAIRS=[20,22,24,26,52,84,116,148,180,212,244,276]
BAD={20:[51747,49273,30,2],21:[17868,2],22:[49167,50583,28050,49307,49856,49657,28050,49307,28050,49307,49856,49657,28050,49307,49856,51789,49273,30,2],23:[17868,2],24:[17868,2],25:[17868,2],26:[51747,49273,30,2],27:[17868,2],52:[49918,38759,50940,49856,50072,49273,30,2],53:[17868,2],84:[50974,49972,30,2],85:[17868,2],116:[49918,38759,50940,49856,49856,49856,49856,49856,51789,49273,30,2],117:[49918,38759,50940,49856,31338,2],148:[51747,49273,30,2],149:[17868,2],180:[51747,14714,2],181:[17868,2],212:[50974,49972,30,2],213:[49918,38759,50940,49856,31338,49918,38759,50940,49856,49273,30,2],244:[50974,49972,30,2],245:[17868,2],276:[50974,49972,30,2],277:[17868,2]}
# Previously human-language-reviewed invalid E3 TRAIN outputs only. Revalidate each
# greedy negative on its actual native prefix; do not use new unreviewed output as negative.
def net_at(bank):
 net=Shadow();raw=bank.read_bytes()
 with T.no_grad():
  for i in net.mids:
   c,s,code,shape,unit,dc,ds=net.train[i];a,b,e=net.rec[i][4:]
   nc=f16(raw[a:b]).reshape_as(c);ns=f16(raw[b:e]);dc.copy_((nc-c)/unit);ds.copy_((ns/s).log())
   assert T.equal(ste(c+unit*dc),nc) and T.equal(ste(s*ds.exp()),ns)
 return net
def forward(net,p,v):
 n=len(p);return net.forward(T.from_numpy(v[:n*320].reshape(n,320)),T.from_numpy(v[n*320:].reshape(n,32)),p)
def groups(k):
 g=F0[["legacy","school"][k]];ps=g["prefixes"];ts=g["targets"];by=[[] for p in ps]
 for j,t in enumerate(ts):by[t[0]].append(j)
 ce,ma,pr,res=L[k];assert len(ts)==len(ce)
 sl=np.full(len(ps),np.inf)
 for j,(i,s,y,w) in enumerate(ts):
  if pr[j]:sl[i]=min(sl[i],ma[j]-res[j])
 rank=sorted(range(len(ps)),key=lambda i:(sl[i],i))
 order=rank[:48]+sorted(rank[48:],key=lambda i:(ps[i],i))
 return ps,ts,by,order
def np_save(p,**a):
 tmp=p.with_suffix(".tmp")
 with tmp.open("wb") as f:np.savez_compressed(f,**a);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def school(o,first,last):
 o.mkdir(exist_ok=True,parents=True);net=net_at(B);ps,ts,by,order=groups(1)
 order_sha=sha(json.dumps(order,separators=(",",":")).encode())
 key={"seed_sha":E,"parent_sha":P,"source_sha":digest(Path(__file__)),"tail_sha":digest(W/"tail.py"),"order_sha":order_sha,"batch_size":24,"torch":T.__version__,"numpy":np.__version__}
 ip=o/"IDENTITY.json"
 if ip.exists():assert json.loads(ip.read_text())==key
 else:save(ip,key)
 identity=digest(ip);ce,ma,pr,res=L[1]
 for b in range(first,last):
  keys=order[b*24:(b+1)*24];assert keys;ix=[j for k in keys for j in by[k]];p=o/f"batch_{b:03d}.npz";j=p.with_suffix(".json")
  if j.exists():
   d=json.loads(j.read_text());assert d["identity"]==identity and d["npz_sha"]==digest(p) and d["targets"]==ix and d["prefixes"]==keys
   continue
  pp=[ps[i] for i in keys];ta,at=native(M,R/"BANK.c3pk",pp,"tail7");na,nt=native(M,B,pp,"context_scores")
  grad=np.zeros(N);rows=[];err=0.;start=time.perf_counter()
  for k,ids,(_,v),(nz,_) in zip(keys,pp,ta,na):
   z=forward(net,ids,v)[0];zz=z.detach().numpy();err=max(err,float(np.max(np.abs(zz-nz))));assert np.array_equal(zz.argmax(-1),nz.argmax(-1));loss=0
   for i in by[k]:
    _,s,y,w=ts[i];c,m=score(nz[s],y);assert not pr[i] or m>=res[i]
    loss+=w*(z[s].logsumexp(0)-z[s,y]);rows.append([i,w,c,m])
   grad+=net.vector_grad(loss)
  assert err<.002 and np.isfinite(grad).all()
  np_save(p,gradient_sum=grad,rows=np.array(rows),prefixes=np.array(keys))
  save(j,{"identity":identity,"batch":b,"npz_sha":digest(p),"prefixes":keys,"targets":ix,"native_seconds":at+nt,"gradient_seconds":time.perf_counter()-start,"max_logit_error":err})
  print("SCHOOL_COMMITTED",b,len(ix),flush=True)
 total=np.zeros(N);rows=[];prefix=[];ds=[]
 for j in sorted(o.glob("batch_*.json")):
  d=json.loads(j.read_text());assert d["identity"]==identity and d["npz_sha"]==digest(j.with_suffix(".npz"));b=d["batch"];keys=order[b*24:(b+1)*24];ix=[i for k in keys for i in by[k]]
  assert d["prefixes"]==keys and d["targets"]==ix
  with np.load(j.with_suffix(".npz"),allow_pickle=False) as a:
   assert a["prefixes"].tolist()==keys and a["rows"][:,0].astype(int).tolist()==ix and np.array_equal(a["rows"][:,1],[ts[i][3] for i in ix]) and np.isfinite(a["gradient_sum"]).all()
   total+=a["gradient_sum"];rows.extend(a["rows"]);prefix.extend(keys)
  ds.append(d)
 rows=np.array(rows);assert len(set(prefix))==len(prefix) and len(set(rows[:,0]))==len(rows)
 weight=rows[:,1].sum();full=len(rows)==3784 and len(prefix)==2582 and len(ds)==108
 np_save(o/"ACCUMULATED.npz",gradient_mean=total/weight,rows=rows,weight_sum=weight)
 save(o/"PROGRESS.json",dict(full=full,batches=len(ds),prefixes=len(prefix),targets=len(rows),weight=float(weight),accumulated_sha=digest(o/"ACCUMULATED.npz"),native_seconds=sum(d["native_seconds"] for d in ds),gradient_seconds=sum(d["gradient_seconds"] for d in ds),max_logit_error=max(d["max_logit_error"] for d in ds)))
 print("SCHOOL_PROGRESS",(o/"PROGRESS.json").read_text(),flush=True)
def load_replay(path):
 assert digest(path)=="563ff7b619bb486972d2c0d577f8a5c4e6c2881722b43b99815808daad2e1857"
 ps,ts,by,order=groups(0);total=np.zeros(N);rows=[]
 with zipfile.ZipFile(path) as a:
  identity=a.read("IDENTITY.json");key=json.loads(identity)
  assert sha(identity)=="e132cf5ee52904ecc04474f1a76861ac5799d51e2347e9926c1a99834685ae26" and key["seed_sha"]==E and key["parent_sha"]==P
  for b in range(71):
   keys=order[b*12:(b+1)*12];ix=[j for i in keys for j in by[i]];d=json.loads(a.read(f"batch_{b:03d}.json"));raw=a.read(f"batch_{b:03d}.npz")
   assert d["identity"]==sha(identity) and d["npz_sha"]==sha(raw) and d["prefixes"]==keys and d["targets"]==ix
   with np.load(io.BytesIO(raw),allow_pickle=False) as q:
    assert q["targets"].tolist()==ix and q["prefixes"].tolist()==keys and np.array_equal(q["weights"],[ts[i][3] for i in ix])
    total+=q["gradient_sum"];rows.extend(q["rows"][:,[0,1,4,5]])
  raw=a.read("ACCUMULATED.npz");assert sha(raw)=="42a8fe9b4c1931cb08662f596fb9e53fb56f6cb848c885d548d2acf6459870f9"
  with np.load(io.BytesIO(raw),allow_pickle=False) as q:assert np.array_equal(total,q["gradient_sum"]) and np.array_equal(total/1599,q["gradient_mean"])
 rows=np.array(rows);assert len(set(rows[:,0]))==1232 and rows[:,1].sum()==1599
 return total/1599,rows
def sequences():
 g=F0["school"];seq=[];cur=[]
 for j,t in enumerate(g["targets"]):
  if t[1]==0:
   cur.append(t)
   if t[2]==2:seq.append(cur);cur=[]
 assert len(seq)==284 and not cur
 return {i:(g["prefixes"][seq[i][0][0]],[t[2] for t in seq[i]]) for i in BAD}
def capture(net,ps):
 out=[]
 for k in range(0,len(ps),12):
  pp=ps[k:k+12];ta,_=native(M,R/"BANK.c3pk",pp,"tail7");na,_=native(M,B,pp,"context_scores")
  out.extend((v,nz) for (_,v),(nz,_) in zip(ta,na))
 return out
def sfl(net):
 plan={};tasks=[]
 def add(p,y):
  p=tuple(p);plan.setdefault(p,set()).add(y);return (p,y)
 for i,(p,g) in sequences().items():
  b=BAD[i];d=next(j for j,(x,y) in enumerate(zip(g,b)) if x!=y);assert g[-1]==b[-1]==2
  a=add(p+g[:d],g[d]);z=add(p+b[:d],b[d]);good=[];bad=[]
  if i<28:
   good=[add(p+g[:j],y) for j,y in enumerate(g)]
   bad=[add(p+b[:j],y) for j,y in enumerate(b)]
  tasks.append((i,a,z,good,bad))
 keys=list(plan);data=capture(net,[list(p) for p in keys]);ev={};gg={};err=0
 for p,(v,nz) in zip(keys,data):
  z=forward(net,list(p),v)[0][0];err=max(err,float(np.max(np.abs(z.detach().numpy()-nz[0]))));assert z.argmax()==int(nz[0].argmax()) and err<.002
  ys=sorted(plan[p])
  for j,y in enumerate(ys):
   c,_=score(nz[0],y);ev[p,y]=(c,float(nz[0,y]),int(nz[0].argmax()));gg[p,y]=net.vector_grad(z.logsumexp(0)-z[y],j+1<len(ys))
 pos=[];contrast=[];pref=[];pg=[];cg=[];sg=[];margins=[]
 for i,a,b,g,h in tasks:
  assert ev[b][2]==b[1]
  m=ev[a][1]-ev[b][1];margins.append(m);pos.append(ev[a][0]);contrast.append(np.logaddexp(0,-m));pg.append(gg[a]);cg.append((gg[a]-gg[b])/(1+np.exp(m)))
  if g:
   assert all(ev[x][2]==x[1] for x in h)
   diff=np.mean([ev[x][0] for x in g])-np.mean([ev[x][0] for x in h]);pref.append(np.logaddexp(0,diff));sg.append((np.mean([gg[x] for x in g],axis=0)-np.mean([gg[x] for x in h],axis=0))/(1+np.exp(-diff)))
 assert len(pos)==24 and len(pref)==8
 return np.mean(pg,axis=0)+.5*np.mean(cg,axis=0)+.5*np.mean(sg,axis=0),dict(prefixes=len(keys),targets=len(ev),positive=float(np.mean(pos)),contrast=float(np.mean(contrast)),preference=float(np.mean(pref)),mean_divergence_margin=float(np.mean(margins)),max_logit_error=err)
def semantic(net):
 ps=[p for i,(p,g) in sequences().items() if i<28];ta,_=native(M,R/"BANK.c3pk",ps,"tail7");base=Shadow()
 with T.no_grad():h=T.stack([forward(base,p,v)[3] for p,(_,v) in zip(ps,ta)])
 means=h.reshape(4,2,320).mean(1);_,_,V=T.linalg.svd(means-means.mean(0),full_matrices=False);basis=V[:3].T;target=means@basis;den=float((h@basis-target.repeat_interleave(2,dim=0)).square().mean());assert den>0
 del base
 sg=np.zeros(N);loss=0.
 for j,(p,(_,v)) in enumerate(zip(ps,ta)):
  t=(forward(net,p,v)[3]@basis-target[j//2]).square().mean()/den/8;loss+=float(t.detach());sg+=net.vector_grad(t)
 return sg,loss
def anchors(net,k,rows):
 ps,ts,by,_=groups(k);ce,ma,pr,res=L[k];rows=rows[np.argsort(rows[:,0])];assert np.array_equal(rows[:,0],np.arange(len(ts)))
 ix=sorted(np.flatnonzero(pr),key=lambda j:(rows[j,3]-res[j],j))[:24];pp=[ps[ts[j][0]] for j in ix];data=capture(net,pp);gs=[];sl=[]
 for j,p,(v,nz) in zip(ix,pp,data):
  _,s,y,w=ts[j];z=forward(net,p,v)[0][s];a=nz[s].copy();a[y]=-np.inf;rr=np.argsort(a)[-3:][::-1]
  assert np.max(np.abs(z.detach().numpy()-nz[s]))<.002
  for n,r in enumerate(rr):
   gs.append(net.vector_grad(z[y]-z[int(r)],n<2));sl.append(float(nz[s,y]-nz[s,r]-res[j]))
 assert min(sl)>=0
 return np.array(gs),np.array(sl),[int(j) for j in ix]
def project(o,school_dir,replay):
 o.mkdir(parents=True,exist_ok=True);p=json.loads((school_dir/"PROGRESS.json").read_text());assert p["full"] and p["targets"]==3784 and p["prefixes"]==2582 and p["accumulated_sha"]==digest(school_dir/"ACCUMULATED.npz")
 rg,lr=load_replay(replay)
 with np.load(school_dir/"ACCUMULATED.npz",allow_pickle=False) as a:cg=a["gradient_mean"].copy();sr=a["rows"].copy()
 net=net_at(B);start=time.perf_counter();sf,srep=sfl(net);sem,sem0=semantic(net);ag,al,ai=anchors(net,0,lr);bg,bl,bi=anchors(net,1,sr)
 print("SFL_AND_ANCHORS",srep,ai,bi,sem0,flush=True)
 raw=net.raw;seed=B.read_bytes();deltas=[];offsets=[]
 with T.no_grad():
  for i in net.mids:
   c,s,code,shape,unit,dc,ds=net.train[i];a,b,e=net.rec[i][4:]
   for off,orig,coord,u,physical in [(a,c,dc,unit,seed[a:b]),(b,s,ds,None,seed[b:e])]:
    cur=np.frombuffer(physical,"<f2");orig=orig.numpy().flatten().astype("f8");q=coord.numpy().flatten().astype("f8");offsets.extend(range(off,off+2*len(cur),2))
    moves=[]
    for sign in (-1,1):
     v=np.nextafter(cur,np.float16(sign*np.inf),dtype=np.float16).astype("f8");moves.append(((v-orig)/u if u is not None else np.log(v/orig))-q)
    deltas.extend(np.stack(moves,1))
 d=np.array(deltas);assert d.shape==(N,2) and np.isfinite(d).all()
 G=np.stack([rg,cg,sem,sf]);A=np.concatenate([ag,bg]);slack=np.r_[al,bl]
 ce_seed=[];ce_parent=[]
 for k,rows in enumerate([lr,sr]):
  ps,ts,_,_=groups(k);idx=rows[:,0].astype(int);w=rows[:,1];ce_seed.append(float(np.average(rows[:,2],weights=w)));ce_parent.append(float(np.average(L[k][0][idx],weights=w)))
 assert all(s<=p+.0000001 for s,p in zip(ce_seed,ce_parent)),(ce_seed,ce_parent)
 C=(G[:,:,None]*d).reshape(4,-1);Q=(A[:,:,None]*d).reshape(len(A),-1);n=2*N
 pair=csr_matrix((np.ones(n),(np.repeat(np.arange(N),2),np.arange(n))),shape=(N,n))
 # Both full CE bounds vs original F55, predicted safety cushions, preserve
 # at least half the actual semantic gain if positive. No relaxation of native gates.
 sem_allow=max(0.,(1-sem0)*.5)
 upper=np.r_[slack-.0003,np.array(ce_parent)-ce_seed-[.00002,.0001],sem_allow,np.ones(N)]
 mat=vstack([csr_matrix(-Q),csr_matrix(C[:3]),pair]).tocsr()
 np_save(o/"OBJECTIVES.npz",G=G,A=A,slack=slack,deltas=d,seed_ce=ce_seed,parent_ce=ce_parent)
 save(o/"GRADIENT_REPORT.json",dict(sfl=srep,semantic_seed=sem0,legacy_anchors=ai,school_anchors=bi,anchor_constraints=len(slack),seed_ce=ce_seed,parent_ce=ce_parent,seconds=time.perf_counter()-start))
 for budget in [256,768]:
  mat1=vstack([mat,csr_matrix(np.ones((1,n)))]).tocsr();ub=np.r_[upper,budget]
  r=milp(C[3]*1e5,integrality=np.ones(n),bounds=Bounds(0,1),constraints=LinearConstraint(mat1,-np.inf,ub),options={"time_limit":60,"mip_rel_gap":.03})
  dest=o/f"trial_{budget}";dest.mkdir(exist_ok=True)
  if r.x is None:
   save(dest/"PROPOSAL.json",dict(status="no_feasible_solution",budget=budget,message=r.message));continue
  x=np.rint(r.x).astype(int);assert np.max(mat1@x-ub)<1e-8;sel=np.flatnonzero(x)
  if not len(sel) or float(C[3]@x)>=0:
   save(dest/"PROPOSAL.json",dict(status="no_sfl_descent",budget=budget,predicted=float(C[3]@x)));continue
  buf=bytearray(seed)
  for k in sel:
   off=offsets[k//2];v=np.frombuffer(seed[off:off+2],"<f2")[0];buf[off:off+2]=np.nextafter(v,np.float16(np.inf if k%2 else -np.inf),dtype=np.float16).tobytes()
  mask=np.zeros(len(raw),bool)
  for i in net.mids:a,b,e=net.rec[i][4:];mask[a:e]=True
  assert not np.any((np.frombuffer(raw,"u1")!=np.frombuffer(buf,"u1"))&~mask)
  delta=np.bitwise_xor(np.frombuffer(raw,"u1")[mask],np.frombuffer(buf,"u1")[mask]);trial=sha(buf)
  patch=dict(schema="F55_L8_FP16_XOR_ZLIB_V1",parent_sha=P,seed_sha=E,trial_sha=trial,mids=list(net.mids),bank_bytes=len(buf),xor_zlib_b64=base64.b64encode(zlib.compress(delta.tobytes())).decode())
  rec=bytearray(raw);np.frombuffer(rec,"u1")[mask]^=np.frombuffer(zlib.decompress(base64.b64decode(patch["xor_zlib_b64"])),"u1");assert bytes(rec)==bytes(buf)
  save(dest/"PATCH.json",patch);save(dest/"PROPOSAL.json",dict(status="candidate_exported",trial_sha=trial,budget=budget,moves=len(sel),predicted_deltas=(C@x).tolist(),predicted_min_anchor_slack=float((slack+Q@x).min()),bpp=.6560232709535514,candidate_accepted=False,solver=r.message))
  print("PROPOSAL",budget,(dest/"PROPOSAL.json").read_text(),flush=True)
 assert_inputs()
if __name__=="__main__":
 a=argparse.ArgumentParser();a.add_argument("phase",choices=["school","project"]);a.add_argument("--out",type=Path,required=True);a.add_argument("--first",type=int,default=0);a.add_argument("--last",type=int,default=108);a.add_argument("--school-dir",type=Path);a.add_argument("--replay",type=Path);q=a.parse_args()
 if q.phase=="school":school(q.out,q.first,q.last)
 else:project(q.out,q.school_dir,q.replay)
