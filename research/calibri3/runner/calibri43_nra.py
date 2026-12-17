"""Exact native NRA forward, projected finite-difference VJP (research only).
No assertion of an exact analytical derivative; packed NRA weights remain frozen.
"""
import ctypes as C
import os
from pathlib import Path
import numpy as np
import torch as T
W=Path(__file__).parent
class NRA:
 def __init__(self):
  self.lib=C.CDLL(str(W/"nra43.so"))
  self.lib.nra43_open.argtypes=[C.c_char_p]*3;self.lib.nra43_open.restype=C.c_void_p
  self.lib.nra43_run.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p];self.lib.nra43_run.restype=C.c_int
  r=W/"portable_f55"
  os.environ['C3_A910_ROLE_PLAN']=str(r/'ROLE')
  self.rng=np.random.default_rng(4307)
  self.p=self.lib.nra43_open(*[str(r/n).encode() for n in ("NRA_GRAPH.bin","NRA_JOINT.bin","NRA_BALANCE.bin")]);assert self.p
 def correction(self,x):
  a=np.ascontiguousarray(x,dtype=np.float32);assert a.ndim==3 and a.shape[0]==6 and a.shape[2]==320
  out=np.empty(320,np.float32)
  rc=self.lib.nra43_run(self.p,a.ctypes.data,a.shape[1],out.ctypes.data)
  assert rc==0 and np.isfinite(out).all(),rc
  return out
 def __call__(self,states):return Residual.apply(T.stack(states),self)
class Residual(T.autograd.Function):
 @staticmethod
 def forward(ctx,x,nra):
  ctx.nra=nra;ctx.save_for_backward(x.detach())
  return T.from_numpy(nra.correction(x.detach().numpy())).to(x)
 @staticmethod
 def backward(ctx,g):
  x,=ctx.saved_tensors;a=x.numpy();gg=g.detach().numpy()
  rng=ctx.nra.rng;grad=np.zeros_like(a);eps=.002
  # Directional derivative of the native correction, not the identity path.
  # Four random probes; clip the noisy projected estimate for stability.
  for _ in range(4):
   v=rng.choice(np.array([-1.,1.],np.float32),size=a.shape)
   d=(ctx.nra.correction(a+eps*v)-ctx.nra.correction(a-eps*v))/(2*eps)
   grad+=float(d@gg)*v/4
  norm=np.linalg.norm(grad);lim=.5*float(np.linalg.norm(gg))
  grad*=min(1.,lim/(norm+1e-12))
  return T.from_numpy(grad).to(x),None
