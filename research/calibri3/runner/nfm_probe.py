"""NFM diagnostic-only shadow interventions and native forced-prefix rollout."""
from gqm_native import *
import sfl_train as sfl
def read(p):return json.loads(p.read_text())
def metrics(v,y):
 ce,ma=score(v,y);return dict(ce=ce,margin=ma,rank=1+int((v>v[y]).sum()),correct=bool(v.argmax()==y),argmax=int(v.argmax()))
def readout(net,q,context,p,disable):
 ctx=F.layer_norm(context,(320,));ids=T.tensor(p);tied=F.linear(q,net.tied)
 old=tied if disable=="adapter" else tied+.25*F.linear(F.gelu(F.linear(F.layer_norm(q,(320,)),net.hd)),net.hu,net.hb)
 base=T.cat((old,F.linear(q,net.new)),-1);zs=[]
 for slot,(ix,down,up,bias) in enumerate(net.head):
  x=F.layer_norm(q[slot:slot+1],(320,));v=base[slot:slot+1]
  if disable!="head":v=v.index_add(1,ix,F.linear(F.gelu(F.linear(x,down)),up,bias))
  if disable!="pointer":
   pq,pk,g,b=net.ptr[slot];query=F.linear(x,pq);key=F.linear(ctx,pk);att=((key*query).sum(-1)/32**.5).softmax(-1);gate=F.linear(x,g,b).clamp(-20,20);mass=T.zeros_like(v).scatter_add(1,ids[None,:],att[None,:]);branch=(v.logsumexp(-1,keepdim=True)+gate+mass.clamp_min(T.finfo(mass.dtype).tiny).log()).masked_fill(mass==0,-T.inf);v=T.logaddexp(v,branch)
  if slot==1 and disable!="residual":
   mean=ctx.mean(0,keepdim=True);rq=F.linear(ctx[-1:]-mean,net.rq);aa=((F.linear(ctx,net.rk)*rq).sum(-1)/32**.5).softmax(-1);pool=(aa[:,None]*ctx).sum(0,keepdim=True)-mean;v=v.index_add(1,net.rids,F.linear(T.tanh(F.linear(pool,net.rv)+rq),net.rup,net.rb))
  zs.append(v)
 return T.cat(zs).numpy()
def ablate(bank,t,plan,decode,out,b):
 dest=out/f"batch_{b:03d}.json";rows=plan[b*4:(b+1)*4]
 if dest.exists():
  d=read(dest);assert d["sha"]==t and [v["index"] for v in d["rows"]]==[r[0] for r in rows];return
 net=net_at(bank);sfl.B=bank;data=sfl.capture(net,[r[1] for r in rows]);v=[]
 with T.no_grad():
  for (i,p,g,query,cap),(tail,nz) in zip(rows,data):
   z,q,ctx,state=forward(net,p,tail)
   assert np.max(abs(z.numpy()-nz))<.002 and np.array_equal(z.numpy().argmax(-1),nz.argmax(-1))
   full=readout(net,q,ctx,p,None);assert np.max(abs(full-nz))<.002 and np.array_equal(full.argmax(-1),nz.argmax(-1))
   arms={"full":full}
   for name in ("adapter","head","pointer","residual"):arms["without_"+name]=readout(net,q,ctx,p,name)
   v.append(dict(index=i,prompt=query,reference=decode(g,True).decode("utf8"),slots={str(k):{n:metrics(a[k],g[k]) for n,a in arms.items()} for k in range(min(2,len(g)))},parity_max=float(np.max(abs(full-nz)))))
 save(dest,dict(sha=t,rows=v,interpretation="Fixed hidden state leave-one-component-out shadow intervention; not new native model or semantic proof."))
def oracle_rollout(bank,t,plan,decode,out,b):
 dest=out/f"batch_{b:03d}.json";rows=plan[b*4:(b+1)*4]
 if dest.exists():assert read(dest)["sha"]==t;return
 seq=[list(r[2][:1]) for r in rows]
 for j in range(1,max(r[4] for r in rows)):
  active=[k for k,r in enumerate(rows) if seq[k][-1]!=2 and len(seq[k])<r[4]]
  if not active:break
  z,_=native(M,bank,[rows[k][1]+seq[k] for k in active],"context_scores")
  for k,(nz,_) in zip(active,z):seq[k].append(int(nz[0].argmax()))
 v=[]
 for (i,p,g,q,cap),ids in zip(rows,seq):
  raw=decode(ids,True);v.append(dict(index=i,prompt=q,reference=decode(g,True).decode("utf8"),text=raw.decode("utf8","replace"),tokens=ids,exact=ids==g,second_correct=len(ids)>1 and len(g)>1 and ids[1]==g[1],forced_first=True,raw_eos=ids[-1]==2))
 save(dest,dict(sha=t,rows=v,diagnostic_only=True))
def probe_report(s):
 rows=[r for p in sorted((s/"causal").glob("batch_*.json")) for r in read(p)["rows"]];oracle=[r for p in sorted((s/"oracle").glob("batch_*.json")) for r in read(p)["rows"]]
 assert len(rows)==284 and len({r["index"] for r in rows})==284 and len(oracle)>=24
 result={}
 for k in ("0","1"):
  a=[r["slots"][k] for r in rows if k in r["slots"]]
  result[k]={n:dict(n=len(a),correct=sum(r[n]["correct"] for r in a),median_margin=float(np.median([r[n]["margin"] for r in a])),gained=sum(r[n]["correct"] and not r["full"]["correct"] for r in a),lost=sum(r["full"]["correct"] and not r[n]["correct"] for r in a),median_margin_delta=float(np.median([r[n]["margin"]-r["full"]["margin"] for r in a]))) for n in a[0]}
 # When forcing token 1 still leaves a weak token 2, increase continuation/parallel-slot emphasis.
 second=sum(r["second_correct"] for r in oracle)/len(oracle)
 weight=.75 if second<.25 else .5
 save(s/"CAUSAL_REPORT.json",dict(slots=result,slot1_weight=weight,weight_rule="0.75 if forced-first sequential next-token accuracy <25%, else 0.5; slot1 is parallel proxy, not identical task",oracle=dict(n=len(oracle),exact=sum(r["exact"] for r in oracle),second_correct=sum(r["second_correct"] for r in oracle),eos=sum(r["raw_eos"] for r in oracle)),limits="Ablations are local causal effects at fixed hidden states, not proof of global component dysfunction. Forced first token is diagnostic only; not counted as free generation."))
def calibration_loss(z,nz,g,slot1_weight):
 loss=0.
 for k,y in enumerate(g[:2]):
  rivals=nz[k].copy();rivals[y]=-np.inf;r=int(rivals.argmax());gap=z[k,r]-z[k,y]
  loss+=(1. if k==0 else slot1_weight)*(F.softplus(gap+1.)+.5*(z[k].logsumexp(0)-z[k,y]))
 return loss
