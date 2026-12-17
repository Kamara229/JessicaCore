"""C43 physical-coordinate optimization with native forward checks.
Exact NRA forward, approximate bounded VJP; fail closed to native-boundary tail.
"""
import os,time,gc,math,hashlib
import numpy as np
import torch as T
from torch.nn import functional as F
import calibri42_night_base as b
from calibri43_full_shadow import Shadow
from calibri43_nra import NRA
def joint(bank,head,samples,rnd,mode,depth,full_allowed=True):
 rng=np.random.default_rng(43000+rnd);raw0=bank.read_bytes()
 _,d0,z0,g0,be0=b.load(head)
 weights=[x.clone().requires_grad_() for x in (d0,z0,g0,be0)]
 ps=list(dict.fromkeys(tuple(x[0]) for x in samples));native={}
 os.environ["C4_BETA_DEPTH"]=str(depth)
 for j in range(0,len(ps),12):
  pp=ps[j:j+12];native.update(zip(pp,b.native_read(bank,[list(p) for p in pp],head)))
 tail={}
 def make(full):
  core=(b.R/"CORE.bin").read_bytes()
  import struct
  mids=[]
  for l in range(1 if full else 7,13):
   ids=struct.unpack_from("<34I",core,12+(l-1)*(34+640)*4)
   mids.extend((ids[3+4*((rnd+l)%4)],ids[18+3*((rnd+l)%6)]))
  net=Shadow(tuple(sorted(set(mids))),bank,first_layer=0 if full else 6)
  if full:net.nra=NRA()
  else:
   for j in range(0,len(ps),12):
    pp=ps[j:j+12];v,tr=b.trace_call(lambda:b.native(b.M,bank,[list(p) for p in pp],"tail7"),len(pp))
    for p,(_,t),f in zip(pp,v[0],tr):tail[p]=(t,f[:320].copy())
  b.restore_coords(net,raw0);assert net.serialize(b.coordvec(net))==raw0
  return net
 def forward(net,p,ds,scale=1.):
  b.bind(net,*weights);net.beta_depth=ds;net.sparse_scale=scale
  if net.first_layer==0:return net.forward_full(list(p))
  v,early=tail[p];n=len(p);v=v.reshape(-1);net.beta_early=T.from_numpy(early)
  return net.forward(T.from_numpy(v[:n*320].reshape(n,320)),T.from_numpy(v[n*320:].reshape(n,32)),list(p))
 def parity(net,keys,teacher):
  err=0.
  with T.no_grad():
   for p in keys:
    z=forward(net,p,depth)[0].numpy();nz=teacher[p][1]
    err=max(err,float(np.max(np.abs(z-nz))))
    assert np.array_equal(z.argmax(-1),nz.argmax(-1)),("native argmax",err)
  assert err<=.001,("native parity",err)
  return err
 fallback=None
 try:
  net=make(full_allowed);err=parity(net,ps[:8],native)
  if full_allowed:
   p,s,y,_,_=samples[0];loss=F.cross_entropy(forward(net,tuple(p),depth)[0][s:s+1],T.tensor([y]));loss.backward()
   norms=[float(x.grad.norm()) if x.grad is not None else 0. for x in net.params]
   assert np.isfinite(norms).all() and all(sum(norms[i:i+2])>0 for i in range(0,len(norms),2)),norms
   for x in net.params+weights:x.grad=None
 except (AssertionError,RuntimeError,OSError) as exc:
  if not full_allowed:raise
  fallback=str(exc);print("C43_FULL_FALLBACK",fallback,flush=True)
  if "net" in locals():del net
  gc.collect();net=make(False);err=parity(net,ps[:8],native)
 full=net.first_layer==0
 init=[p.detach().clone() for p in net.params]
 opt=T.optim.Adam([dict(params=net.params,lr=.00003 if full else .00008),dict(params=weights[:2],lr=.000005),dict(params=[weights[2]],lr=.00003),dict(params=[weights[3]],lr=.00005)])
 history=[];used=[];layernorms=[]
 order=rng.permutation(len(samples))
 # Per-token backprop limits peak memory; optimizer groups two targets.
 for off in range(0,len(order),2):
  if b.left()<3500 or len(history)>=40:break
  jj=order[off:off+2];opt.zero_grad();lsum=0.
  for j in jj:
   p,s,y,kind,wrong=samples[int(j)];p=tuple(p)
   ds=(1,2,4,8)[len(history)%4] if mode=="thinking" else depth
   out,q,_,_=forward(net,p,ds)
   z=out[s];teacher=T.from_numpy(native[p][1][s]);gold=T.tensor([y])
   core=T.cat((F.linear(q,net.tied)+.25*F.linear(F.gelu(F.linear(b.js.ln(q),net.hd)),net.hu,net.hb),F.linear(q,net.new)),1)[s]
   loss=F.cross_entropy(z[None,:],gold)+.25*F.cross_entropy(core[None,:],gold)
   loss+=.35*F.kl_div(F.log_softmax(z/2,dim=-1),F.softmax(teacher/2,dim=-1),reduction="sum")*4
   rival=z.detach().clone();rival[y]=-T.inf;bad=int(rival.argmax())
   loss+=.45*F.softplus(.7+(z[2]-z[y] if y!=2 else z[bad]-z[2]))
   if wrong is not None and wrong!=y:loss+=.6*F.softplus(1.+z[wrong]-z[y])
   (loss/len(jj)).backward();lsum+=float(loss.detach())/len(jj)
   if mode in ("attenuate","distill","joint"):
    scale=(max(.25,1.-.75*(off+2)/max(1,len(order))) if mode=="attenuate" else 0.)
    v=forward(net,p,ds,scale)[0][s]
    aux=F.cross_entropy(v[None,:],gold)
    if mode=="distill":aux=aux+F.kl_div(F.log_softmax(v/2,-1),F.softmax(teacher/2,-1),reduction="sum")*4
    (.35*aux/len(jj)).backward()
   elif mode=="thinking":
    v=forward(net,p,1 if ds!=1 else 8)[0][s]
    # Both depths supervised; penalize deterioration at deeper depth.
    shallow=F.cross_entropy(z[None,:],gold);other=F.cross_entropy(v[None,:],gold)
    pen=F.relu(other-shallow.detach()) if ds==1 else F.relu(shallow.detach()-other)
    (.45*other/len(jj)+.15*pen/len(jj)).backward()
   used.append((p,s,y,kind))
  cn=float(T.nn.utils.clip_grad_norm_(net.params,1.));hn=float(T.nn.utils.clip_grad_norm_(weights,1.))
  assert np.isfinite([cn,hn,lsum]).all() and cn>0 and hn>0
  layernorms.append([float(x.grad.norm()) if x.grad is not None else 0. for x in net.params])
  opt.step()
  with T.no_grad():
   for x,a in zip(net.params,init):x.copy_(a+(x-a).clamp(-.0015,.0015))
   for x,a,lim in zip(weights,(d0,z0,g0,be0),(.001,.003,.002,.01)):x.copy_((a+(x-a).clamp(-lim,lim)).half().float())
   raw=net.serialize(b.coordvec(net));b.restore_coords(net,raw)
  history.append(dict(loss=lsum,core_grad=cn,head_grad=hn))
 assert history
 raw=net.serialize(b.coordvec(net));hh=b.pack(*weights)
 assert len(raw)==len(raw0) and len(hh)==head.stat().st_size
 return raw,hh,dict(mode=mode,full=full,fallback=fallback,steps=len(history),history=history,initial_parity=err,matrix_ids=list(net.mids),layers=list(range(net.first_layer+1,13)),nra_vjp="bounded 4-direction finite differences" if full else "native boundary",used=used,gradient_norms=layernorms)
