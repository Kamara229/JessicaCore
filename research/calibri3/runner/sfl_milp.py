"""Numerically robust constrained binary FP16 move selection.
All final checks use the ORIGINAL unscaled constraints in float64.
Tightening is additional safety, never relaxation.
"""
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
import time
def solve(c,mat,ub,scientific_rows=147,diagnose=False):
 mat=csr_matrix(mat,dtype=np.float64);ub=np.asarray(ub,dtype=np.float64)
 n=len(c);assert mat.shape==(len(ub),n) and np.isfinite(mat.data).all() and np.isfinite(ub).all() and np.isfinite(c).all()
 scales=np.ones(len(ub));scales[:scientific_rows]=1/np.maximum(np.asarray(abs(mat[:scientific_rows]).max(axis=1).toarray()).ravel(),1e-12)
 history=[]
 attempts=([(False,0.)] if diagnose else [])+[(True,1e-7),(True,1e-6),(True,1e-5)]
 for scaled,pad in attempts:
  rhs=ub.copy();rhs[:scientific_rows]-=pad
  scale=scales if scaled else np.ones(len(ub))
  t=time.perf_counter()
  r=milp(c,integrality=np.ones(n),bounds=Bounds(0,1),constraints=LinearConstraint(mat.multiply(scale[:,None]).tocsr(),-np.inf,rhs*scale),options={"time_limit":60,"mip_rel_gap":.03})
  d={"scaled":scaled,"extra_cushion":pad,"solver_status":int(r.status),"message":str(r.message),"seconds":time.perf_counter()-t}
  valid=False
  if r.x is not None and np.isfinite(r.x).all():
   x=np.rint(r.x).astype(np.int64);v=mat@x-ub
   integrality=float(np.max(abs(r.x-x)))
   d.update(max_original_violation=float(v.max()),max_scientific_violation=float(v[:scientific_rows].max()),bad_rows=np.flatnonzero(v>=1e-8).tolist(),worst_row=int(v.argmax()),integrality_error=integrality,moves=int(x.sum()),objective=float(c@x))
   valid=bool(integrality<=1e-6 and np.all((x==0)|(x==1)) and np.all(v[scientific_rows:]<=0) and np.all(v[:scientific_rows]<=0) and np.all(v<1e-8))
  d["strict_valid"]=valid;history.append(d)
  if scaled and valid:return x,history
 return None,history
