"""Resume SFL-01 from verified complete objectives, no recomputation of gradients."""
from sfl_train import *
from sfl_milp import solve
def resume(archive,o):
 o.mkdir(exist_ok=True,parents=True)
 assert digest(archive)=="6c208f1a4839e728623f24e9c531c06955027beeaab499a4fb03de13f38a434c"
 with zipfile.ZipFile(archive) as z:
  assert set(z.namelist())=={"OBJECTIVES.npz","GRADIENT_REPORT.json"}
  rep=json.loads(z.read("GRADIENT_REPORT.json"))
  with np.load(io.BytesIO(z.read("OBJECTIVES.npz")),allow_pickle=False) as a:
   G,A,slack,d,seed_ce,parent_ce=[a[k].copy() for k in ("G","A","slack","deltas","seed_ce","parent_ce")]
 assert G.shape==(4,N) and A.shape==(144,N) and d.shape==(N,2) and slack.shape==(144,)
 assert all(np.isfinite(v).all() for v in (G,A,slack,d,seed_ce,parent_ce))
 assert rep["anchor_constraints"]==144 and rep["sfl"]["prefixes"]==113 and rep["sfl"]["targets"]==137
 assert np.array_equal(seed_ce,rep["seed_ce"]) and np.array_equal(parent_ce,rep["parent_ce"]) and np.all(seed_ce<=parent_ce)
 net=net_at(B);raw=net.raw;seed=B.read_bytes();assert sha(raw)==P and sha(seed)==E
 deltas=[];offsets=[]
 with T.no_grad():
  for i in net.mids:
   c,s,code,shape,unit,dc,ds=net.train[i];a,b,e=net.rec[i][4:]
   for off,orig,coord,u,physical in [(a,c,dc,unit,seed[a:b]),(b,s,ds,None,seed[b:e])]:
    cur=np.frombuffer(physical,"<f2");orig=orig.numpy().flatten().astype("f8");q=coord.numpy().flatten().astype("f8");offsets.extend(range(off,off+2*len(cur),2))
    moves=[]
    for sign in (-1,1):
     v=np.nextafter(cur,np.float16(sign*np.inf),dtype=np.float16).astype("f8");moves.append(((v-orig)/u if u is not None else np.log(v/orig))-q)
    deltas.extend(np.stack(moves,1))
 actual=np.array(deltas);assert actual.shape==d.shape and np.array_equal(actual,d),"physical coordinate mismatch: refuse reuse"
 C=(G[:,:,None]*d).reshape(4,-1);Q=(A[:,:,None]*d).reshape(len(A),-1);n=2*N
 pair=csr_matrix((np.ones(n),(np.repeat(np.arange(N),2),np.arange(n))),shape=(N,n))
 upper=np.r_[slack-.0003,parent_ce-seed_ce-[.00002,.0001],max(0.,(1-rep["semantic_seed"])*.5),np.ones(N)]
 mat=vstack([csr_matrix(-Q),csr_matrix(C[:3]),pair]).tocsr()
 mask=np.zeros(len(raw),bool)
 for i in net.mids:a,b,e=net.rec[i][4:];mask[a:e]=True
 # Original two budgets plus a more conservative fallback; same scientific gates.
 for budget in [128,256,768]:
  dest=o/f"trial_{budget}";dest.mkdir(exist_ok=True)
  mat1=vstack([mat,csr_matrix(np.ones((1,n)))]).tocsr();ub=np.r_[upper,budget]
  x,history=solve(C[3]*1e5,mat1,ub,diagnose=budget==256)
  save(dest/"SOLVER.json",dict(budget=budget,attempts=history))
  if x is None:
   save(dest/"PROPOSAL.json",dict(status="no_strict_feasible_solution",budget=budget,candidate_accepted=False));continue
  sel=np.flatnonzero(x)
  if not len(sel) or float(C[3]@x)>=0:
   save(dest/"PROPOSAL.json",dict(status="no_sfl_descent",budget=budget,predicted=float(C[3]@x),candidate_accepted=False));continue
  assert np.max(mat1@x-ub)<1e-8 and np.all(mat1@x<=ub)
  buf=bytearray(seed)
  for k in sel:
   off=offsets[k//2];v=np.frombuffer(seed[off:off+2],"<f2")[0];buf[off:off+2]=np.nextafter(v,np.float16(np.inf if k%2 else -np.inf),dtype=np.float16).tobytes()
  assert len(buf)==len(raw)==7232156 and not np.any((np.frombuffer(raw,"u1")!=np.frombuffer(buf,"u1"))&~mask)
  delta=np.bitwise_xor(np.frombuffer(raw,"u1")[mask],np.frombuffer(buf,"u1")[mask]);trial=sha(buf)
  patch=dict(schema="F55_L8_FP16_XOR_ZLIB_V1",parent_sha=P,seed_sha=E,trial_sha=trial,mids=list(net.mids),bank_bytes=len(buf),xor_zlib_b64=base64.b64encode(zlib.compress(delta.tobytes())).decode())
  rec=bytearray(raw);np.frombuffer(rec,"u1")[mask]^=np.frombuffer(zlib.decompress(base64.b64decode(patch["xor_zlib_b64"])),"u1");assert bytes(rec)==bytes(buf)
  save(dest/"PATCH.json",patch)
  save(dest/"PROPOSAL.json",dict(status="candidate_exported",trial_sha=trial,budget=budget,moves=len(sel),predicted_deltas=(C@x).tolist(),predicted_min_anchor_slack=float((slack+Q@x).min()),max_original_violation=float((mat1@x-ub).max()),bpp=.6560232709535514,candidate_accepted=False,objectives_archive_sha=digest(archive),patch_sha=digest(dest/"PATCH.json")))
  print("REPAIRED_PROPOSAL",budget,(dest/"PROPOSAL.json").read_text(),flush=True)
 assert_inputs();assert digest(B)==E
 save(o/"RESUME_REPORT.json",dict(objectives_artifact=16273550958,objectives_sha=digest(archive),seed_sha=E,parent_sha=P,gradient_recomputed=False,architecture_changed=False,budgets=[128,256,768],candidate_accepted=False))
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--objectives",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();resume(a.objectives,a.out)
