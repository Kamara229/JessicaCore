"""Compare exact native layer boundaries to differentiable shadow on one prefix."""
import os,tempfile,json
from pathlib import Path
import numpy as np
import torch as T
import calibri41_arch_worker as w
import calibri41_arch_base as b
from calibri42_full_shadow import Shadow
p=list(b.DES[1][0][0]);n=len(p)
net=Shadow((),w.BANK,first_layer=0);net.layer_trace=[]
_,d,z,gu,beta=b.load(w.HEAD);b.bind(net,d,z,gu,beta)
with T.no_grad():out=net.forward_full(p)
with tempfile.TemporaryDirectory() as td:
 path=Path(td)/"trace";os.environ["C42_LAYER_TRACE"]=str(path)
 try:native=b.native_read(w.BANK,[p],w.HEAD)[0]
 finally:os.environ.pop("C42_LAYER_TRACE",None)
 a=np.fromfile(path,dtype="<f4").reshape(-1,n*352)
 assert a.shape[0]==25,a.shape
 rows=[]
 for l,x in enumerate(net.layer_trace):
  x=x.numpy();pre=a[0 if l==0 else 2*l-1];post=a[2*l]
  rows.append(dict(layer=l,h_pre=float(np.max(np.abs(x[:n*320]-pre[:n*320]))),h_post=float(np.max(np.abs(x[:n*320]-post[:n*320]))),gt=float(np.max(np.abs(x[n*320:]-post[n*320:]))),nra_delta=float(np.max(np.abs(pre-post)))))
 result=dict(layers=rows,logit_error=float(np.max(np.abs(out[0].numpy()-native[1]))))
 print("C42_LAYER_DIAGNOSTIC",json.dumps(result),flush=True)
 w.Q.mkdir(exist_ok=True);b.save(w.Q/"LAYER_TRACE.json",result)
