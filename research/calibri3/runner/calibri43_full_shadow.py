"""Portable F55 L7-12 training-only shadow of existing native operations.
Only the existing L8 down codebooks/scales are trainable; no dense master weights.
"""
import struct,json,hashlib,time,os
from pathlib import Path
import numpy as np
import torch as T
from torch.nn import functional as F
W=Path(__file__).parent;R=W/'portable_f55'
T.set_num_threads(2)
T.manual_seed(20261208)
def f32(b):return T.from_numpy(np.frombuffer(b,'<f4').copy())
def f16(b):return T.from_numpy(np.frombuffer(b,'<f2').astype('f4'))
def ste(x):return x+(x.half().float()-x).detach()
def ln(x):return F.layer_norm(x,(320,))
def rms(x,w,e):return x*T.rsqrt(x.square().mean(-1,keepdim=True)+e)*w
class Shadow:
 def __init__(self,mids,bank=None,first_layer=6):
  assert 0<=first_layer<=6
  self.first_layer=first_layer
  self.raw=raw=(Path(bank) if bank is not None else R/'BANK.c3pk').read_bytes();assert raw[:12]==struct.pack('<4sII',b'C3PK',1,409)
  self.rec=rec=[];p=12
  for _ in range(409):
   o,i,b,n=struct.unpack_from('<IIII',raw,p);assert i%8==0 and 1<=b<=5 and n==(o*(i//8)*b+7)//8
   start=p+16;cent=start+n;scale=cent+(1<<b)*16;end=scale+o*2;rec.append((o,i,b,start,cent,scale,end));p=end
  assert p==len(raw) and sum(r[0]*r[1] for r in rec)==133693440
  self.mids=tuple(mids);self.fixed={};self.train={};self.params=[]
  def parts(i):
   o,j,b,start,cent,scale,end=rec[i];pos=np.arange(o*(j//8),dtype=np.int64)*b;pad=np.r_[np.frombuffer(raw[start:cent],'u1'),0].astype('u2');v=((pad[pos>>3]|(pad[(pos>>3)+1]<<8))>>(pos&7))&((1<<b)-1)
   return f16(raw[cent:scale]).reshape(1<<b,8),f16(raw[scale:end]),T.from_numpy(v.astype('int64')),(o,j)
  self.parts=parts
  core=(R/'CORE.bin').read_bytes();embed,self.eps,self.theta=struct.unpack_from('<Iff',core);self.norm=f32(core[-1280:]);self.layers=[]
  assert len(core)==12+12*(34+640)*4+1280
  gt_raw=(R/'GT.bin').read_bytes();gt=f32(gt_raw[:82016]);self.enc=gt[:10240].reshape(32,320);self.dec=gt[10240:20480].reshape(320,32);self.gain=gt[20480:20492].tanh();self.mix=gt[20492:20504].sigmoid()
  self.routes=np.zeros((11,32),dtype=np.int64);self.shift=0
  if len(gt_raw)>82016:
   hdr=gt_raw[82016:82028];assert len(gt_raw)==82116 and hdr[:4] in (b'C3R1',b'C3R2') and hdr[4]==11 and hdr[6:8]==bytes(2) and hdr[8:]==struct.pack('<I',32);self.shift=hdr[5];assert (self.shift==0 if hdr[:4]==b'C3R1' else 2<=self.shift<=6)
   self.routes=np.array([(gt_raw[82028+(i>>2)]>>((i&3)*2))&3 for i in range(352)]).reshape(11,32)
  leg=f32((R/'LEGACY.bin').read_bytes());off=10240;sz=12*48*320;assert len(leg)==off+2*sz;self.donor4=(leg[:2560].reshape(8,320),leg[2560:5120].reshape(320,8));self.donor=(leg[5120:7680].reshape(8,320),leg[7680:10240].reshape(320,8))
  for l in range(self.first_layer,12):
   offc=12+l*(34+640)*4;ids=struct.unpack_from('<34I',core,offc);n1=f32(core[offc+136:offc+1416]);n2=f32(core[offc+1416:offc+2696]);d=leg[off+l*48*320:off+(l+1)*48*320].reshape(48,320);u=leg[off+sz+l*48*320:off+sz+(l+1)*48*320].reshape(320,48);self.layers.append((ids,n1,n2,d,u))
   for i in ids:
    c,s,code,shape=parts(i)
    if i in self.mids:
     # Relative codebook and log-scale coordinates, FP16 STE as in training_acceleration.
     unit=float(c.abs().mean());dc=T.zeros_like(c,requires_grad=True);ds=T.zeros_like(s,requires_grad=True);self.params.extend((dc,ds));self.train[i]=(c,s,code,shape,unit,dc,ds)
    else:self.fixed[i]=c[code].reshape(shape)*s[:,None]
  c,s,code,shape=parts(embed);assert shape==(49152,320);self.tied=c[code].reshape(shape)*s[:,None]
  recipe=(R/'RECIPE').read_bytes();assert struct.unpack_from('<4sII',recipe)==(b'C3VX',1,4096);p=12;new=[]
  for _ in range(4096):
   n,k=struct.unpack_from('<HH',recipe,p);p+=4;ids=struct.unpack_from('<'+'H'*n,recipe,p);p+=2*n;mean=np.zeros(320,'f8')
   for j in ids:mean+=self.tied[j].numpy().astype('f8')
   bits=(mean/n).astype('f4').astype('f2').view('u2')
   for _ in range(k):j,val=struct.unpack_from('<HH',recipe,p);p+=4;bits[j]=val
   new.append(bits.view('f2').astype('f4'))
  assert p==len(recipe);self.new=T.from_numpy(np.array(new))
  a=f16((R/'ADAPTER.bin').read_bytes());assert len(a)==514562//2;self.l6d=a[:2560].reshape(8,320);self.l6u=a[2560:5120].reshape(320,8);self.l6budget=.5*a[-1].sigmoid();self.sd=a[5120:7680].reshape(8,320);self.su=a[7680:10240].reshape(320,8);self.hd=a[10240:11520].reshape(4,320);self.hu=a[11520:11520+49152*4].reshape(49152,4);self.hb=a[11520+49152*4:-1]
  rawh=(R/'HEAD').read_bytes();assert struct.unpack_from('<4sII',rawh)==(b'C3L2',53248,162);p=12;self.head=[]
  for slot in (0,1):
   down=f16(rawh[p:p+40960]).reshape(64,320);p+=40960;ids=[];rows=[]
   for _ in range(162):ids.append(struct.unpack_from('<H',rawh,p)[0]);rows.append(f16(rawh[p+2:p+132]));p+=132
   z=T.stack(rows);self.head.append((T.tensor(ids),down,z[:,:64],z[:,64]))
  assert p==len(rawh)
  cp=(R/'CONTEXT').read_bytes();assert struct.unpack_from('<4sI',cp)==(b'C3P4',53248);p=8
  def take(shape):
   nonlocal p
   n=int(np.prod(shape));x=f16(cp[p:p+n*2]).reshape(shape);p+=n*2;return x
  self.ptr=[tuple(take(s) for s in ((32,320),(32,320),(1,320),(1,))) for _ in range(2)];n,=struct.unpack_from('<I',cp,p);p+=4;self.rq,self.rk,self.rv=[take((32,320)) for _ in range(3)];ids=[];rows=[]
  for _ in range(n):ids.append(struct.unpack_from('<H',cp,p)[0]);p+=2;rows.append(take((33,)))
  z=T.stack(rows);self.rids=T.tensor(ids);self.rup=z[:,:32];self.rb=z[:,32];assert p==len(cp)
 def matrix(self,i):
  if i in self.fixed:return self.fixed[i]
  c,s,code,shape,unit,dc,ds=self.train[i];return ste(c+unit*dc)[code].reshape(shape)*ste(s*ds.clamp(-2,2).exp())[:,None]
 def linear(self,x,i):return F.linear(x,self.matrix(i))
 def rotary(self,x):
  a=T.arange(x.shape[0],dtype=x.dtype)[:,None]/(self.theta**(T.arange(32,dtype=x.dtype)/32));c=a.cos()[:,None,:];s=a.sin()[:,None,:];u,v=x.split(32,-1);return T.cat((u*c-v*s,v*c+u*s),-1)
 def forward(self,h,carry,ids):
  nra_states=[]
  t=len(ids);mask=T.ones(t,t,dtype=T.bool).triu(1);state=None
  for l,(mi,n1,n2,d,u) in enumerate(self.layers,self.first_layer):
   x=rms(h,n1,self.eps);att=[]
   for j in range(4):
    q,k,v,o=mi[j*4:j*4+4];q=self.rotary(self.linear(x,q).reshape(t,5,64)).transpose(0,1);k=self.rotary(self.linear(x,k).reshape(t,1,64)).transpose(0,1);v=self.linear(x,v).reshape(t,1,64).transpose(0,1);z=((q@k.transpose(-1,-2)/8.).masked_fill(mask,-T.inf).softmax(-1)@v).transpose(0,1).reshape(t,320);att.append(self.linear(z,o))
   a,b,c,e=att;h=h+.25*((a+e)+(b+c));x=rms(h,n2,self.eps);out=[]
   for j in range(6):g,v,o=mi[16+j*3:19+j*3];out.append(self.linear(F.silu(self.linear(x,g))*self.linear(x,v),o))
   a,b,c,d0,e,f=out;h=h+(((.25*(a+f)+.25*b)+.125*c)+.0625*(d0+e))
   if l==3:h=h+.5*F.linear(F.linear(ln(h),self.donor4[0]).tanh(),self.donor4[1])
   if l==9:h=h+.5*F.linear(F.linear(ln(h),self.donor[0]).tanh(),self.donor[1])
   enc=F.linear(ln(h),self.enc).tanh();mix=self.mix[l];base=mix*carry+(1-mix)*enc;route=T.as_tensor(self.routes[l-1] if l else np.zeros(32,dtype=np.int64));rot=mix*T.roll(carry,-1,-1)+(1-mix)*enc;target=T.where(route==1,enc,T.where(route==2,carry,T.where(route==3,rot,base)));changed=base+(target-base)*2.**(-self.shift) if self.shift else target;carry=enc if l==0 else T.where(route!=0,changed,base);h=h+self.gain[l]*F.linear(carry,self.dec);h=h+F.linear(F.gelu(F.linear(ln(h),d)),u)
   if l==5:
    delta=F.linear(F.gelu(F.linear(ln(h),self.l6d)),self.l6u);lim=self.l6budget*h.norm(dim=-1,keepdim=True).clamp_min(1e-6);h=h+delta*lim/(lim+delta.norm(dim=-1,keepdim=True)+1e-6)
   if l<6:nra_states.append(h)
   if l==5:
    assert len(nra_states)==6 and hasattr(self,'nra')
    correction=self.nra(nra_states);h=T.cat((h[:-1],h[-1:]+correction[None,:]),0)
   if hasattr(self,'layer_trace'):self.layer_trace.append(T.cat((h.detach().reshape(-1),carry.detach().reshape(-1))).clone())
   if l==3:self.beta_early=h[-1]
   if l==7:state=h[-1]
  context=rms(h,self.norm,self.eps);last=context[-1:];second=last+F.linear(F.gelu(F.linear(ln(last),self.sd)),self.su);q=T.cat((last,second));old=F.linear(q,self.tied)+.25*F.linear(F.gelu(F.linear(ln(q),self.hd)),self.hu,self.hb);base=T.cat((old,F.linear(q,self.new)),-1);zs=[];ctx=ln(context);ids=T.tensor(ids)
  for slot,(ix,down,up,bias) in enumerate(self.head):
   x=ln(q[slot:slot+1]);v=base[slot:slot+1]
   if not getattr(self,'disable_sparse',False):v=v.index_add(1,ix,getattr(self,'sparse_scale',1.)*F.linear(F.gelu(F.linear(x,down)),up,bias))
   if getattr(self,"global_up",None) is not None and not getattr(self,"disable_global",False):
    bx=x+.25*ctx.mean(0,keepdim=True)
    beta=None if getattr(self,"disable_beta",False) else getattr(self,"beta",None)
    depth=getattr(self,"beta_depth",1)
    if beta is not None:
     bx=bx+beta[:320]*ln(self.beta_early.reshape(1,320))+beta[320:640]*ln(state.reshape(1,320))+beta[640:960]*ln(last)+F.linear(carry[-1:],beta[1280:].reshape(320,32))
    anchor=bx
    for step in range(depth):
     delta=F.linear(F.gelu(F.linear(bx,down)),self.global_up)
     if beta is not None and step+1<depth:
      update=beta[960:1280]*delta.tanh()
      bx=anchor+.5*(bx-anchor)+.5*update if os.environ.get("C41_ANCHORED")=="1" else bx+update
    v=v+T.cat((F.linear(delta,self.tied),F.linear(delta,self.new)),1)
   pq,pk,g,b=self.ptr[slot];query=F.linear(x,pq);key=F.linear(ctx,pk);att=((key*query).sum(-1)/32**.5).softmax(-1);gate=F.linear(x,g,b).clamp(-20,20);mass=T.zeros_like(v).scatter_add(1,ids[None,:],att[None,:]);branch=(v.logsumexp(-1,keepdim=True)+gate+mass.clamp_min(T.finfo(mass.dtype).tiny).log()).masked_fill(mass==0,-T.inf);v=v if getattr(self,"disable_copy",False) else T.logaddexp(v,branch)
   if slot==1 and not getattr(self,"disable_copy",False):
    mean=ctx.mean(0,keepdim=True);rq=F.linear(ctx[-1:]-mean,self.rq);aa=((F.linear(ctx,self.rk)*rq).sum(-1)/32**.5).softmax(-1);pool=(aa[:,None]*ctx).sum(0,keepdim=True)-mean;v=v.index_add(1,self.rids,F.linear(T.tanh(F.linear(pool,self.rv)+rq),self.rup,self.rb))
   zs.append(v)
  return T.cat(zs),q,context,state
 def forward_full(self,ids):
  assert self.first_layer==0 and ids
  tokens=T.as_tensor(ids,dtype=T.long)
  assert bool(((tokens>=0)&(tokens<53248)).all())
  h=T.cat((self.tied,self.new),0)[tokens]
  carry=h.new_zeros((len(ids),32))
  if hasattr(self,'layer_trace'):self.layer_trace=[T.cat((h.detach().reshape(-1),carry.detach().reshape(-1))).clone()]
  return self.forward(h,carry,ids)
 def vector_grad(self,loss,retain=False):return T.cat([g.detach().reshape(-1).double() for g in T.autograd.grad(loss,self.params,retain_graph=retain)]).numpy()
 def serialize(self,v):
  buf=bytearray(self.raw);p=0
  with T.no_grad():
   for i in self.mids:
    c,s,code,shape,unit,dc,ds=self.train[i];n=dc.numel();dc.copy_(T.from_numpy(v[p:p+n]).reshape_as(dc));p+=n;n=ds.numel();ds.copy_(T.from_numpy(v[p:p+n]).reshape_as(ds));p+=n
    cent,scale,end=self.rec[i][4:];buf[cent:scale]=(c+unit*dc).numpy().astype('<f2').tobytes();buf[scale:end]=(s*ds.exp()).numpy().astype('<f2').tobytes()
  assert p==len(v) and len(buf)==len(self.raw);return bytes(buf)
def read(mode,prefixes):
 raw=(W/(mode+'.bin')).read_bytes();assert struct.unpack_from('<I',raw)[0]==len(prefixes);p=4;rows=[]
 for ids in prefixes:
  t=len(ids);h=f32(raw[p:p+2560]).reshape(2,320);p+=2560;z=f32(raw[p:p+2*53248*4]).reshape(2,53248);p+=2*53248*4;n=t*(352 if mode=='tail7' else 320);ctx=f32(raw[p:p+n*4]);p+=n*4;rows.append((h,z,ctx))
 assert p==len(raw);return rows
