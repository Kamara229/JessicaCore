"""CPU rank-4 residual on the fixed output head. Never train on held-out answers."""
import numpy as np
import base64,hashlib,struct,json

def encode38(nv,ids,center,left,right):
    d=len(center)
    assert left.shape==(d,4) and right.shape==(len(ids),4)
    assert 0<len(ids)<=256 and min(ids)>=0 and max(ids)<nv
    assert all(np.all(np.isfinite(x)) for x in (center,left,right))
    return (struct.pack('<4i',3801,d,nv,len(ids))+np.asarray(ids,'<i4').tobytes()+
            b''.join(np.ascontiguousarray(t,dtype='<f4').tobytes() for t in (center,left,right)))

def fit38(fit,dev,nv):
    # Each pair contributes its first distinct token. Center normalized hidden states.
    # Fit bounded corrections to the rejected-vs-preferred logit margin using
    # multi-target ridge in the sample space, then compress the solution to rank 4.
    ids=sorted(set(j for x,a,b,gap in fit for j in (a,b)))
    def unit(x):return x.astype(np.float64)/max(1e-9,float(np.linalg.norm(x)))
    X=np.stack([unit(x) for x,*_ in fit])
    mu=X.mean(0)
    X-=mu
    y=np.zeros((len(X),len(ids)))
    for i,(_,a,b,gap) in enumerate(fit):
        t=np.clip((2.0-gap)*0.5,0,1.5)
        y[i,ids.index(a)]=t
        y[i,ids.index(b)]=-t
    kernel=X@X.T
    lam=max(.001,np.trace(kernel)/len(X)*.18)
    W=X.T@np.linalg.solve(kernel+np.eye(len(X))*lam,y)
    u,s,vh=np.linalg.svd(W,full_matrices=False)
    k=min(4,len(s))
    left=np.zeros((X.shape[1],4));left[:,:k]=u[:,:k]*s[:k]
    right=np.zeros((len(ids),4));right[:,:k]=vh[:k].T
    table=[]
    for scale in (0.,.25,.5,1.):
        gaps=[];changes=0;lost=0
        for x,a,b,gap in dev:
            vals=np.clip(((unit(x)-mu)@left)@(right*scale).T,-1.5,1.5)
            adj=dict(zip(ids,vals))
            g=gap+adj.get(a,0)-adj.get(b,0)
            gaps.append(g);changes+=int(abs(g-gap)>1e-7)
            lost+=int(gap>0 and g<=0)
        table.append(dict(scale=scale,loss=float(np.mean(np.logaddexp(0,-np.asarray(gaps)))),
                          wins=sum(int(x>0) for x in gaps),changes=changes,lost=lost))
    best=min((row for row in table if row['lost']==0),key=lambda row:(-row['wins'],row['loss'],row['scale']))
    return encode38(nv,ids,mu,left,right),dict(chosen=best['scale'],scores=table,rank=k,tokens=len(ids),lam=float(lam))

def scaled38(raw,scale):
    magic,d,n,k=struct.unpack_from('<4i',raw)
    assert magic==3801 and 0<d<=65536 and 0<k<=256 and 0<scale<=1
    assert len(raw)==16+4*(5*d+5*k)
    split=len(raw)-16*k
    return raw[:split]+(np.frombuffer(raw[split:],'<f4')*scale).astype('<f4').tobytes()

def digest38(obj):
    return hashlib.sha256(obj if isinstance(obj,bytes) else json.dumps(obj,sort_keys=True).encode()).hexdigest()
