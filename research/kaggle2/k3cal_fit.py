"""Calibrate an independent bounded residual using only train/dev hidden states."""
import numpy as np
import base64, hashlib, json, struct

CAL_RANK=16
def encode_cal(nv,ids,center,left,right):
    d=len(center)
    assert left.shape==(d,CAL_RANK) and right.shape==(len(ids),CAL_RANK)
    assert 0<len(ids)<=512 and len(set(ids))==len(ids)
    assert min(ids)>=0 and max(ids)<nv and 0<d<=65536
    tensors=[np.ascontiguousarray(t,dtype='<f4') for t in (center,left,right)]
    assert all(np.isfinite(x).all() for x in tensors)
    return (struct.pack('<4i',3816,d,nv,len(ids))+np.asarray(ids,'<i4').tobytes()+
            b''.join(t.tobytes() for t in tensors))

def fit_cal(fit,dev,nv):
    # Each context carries the correct token, the contrasting answer or main
    # competitor, their margin, skill, and original training example ID.
    from collections import Counter
    assert fit and dev and not {x[5] for x in dev}.intersection(x[5] for x in fit)
    ids=sorted({int(j) for x,a,b,*_ in fit for j in (a,b)})
    pos={v:i for i,v in enumerate(ids)}
    def unit(rows):
        x=np.asarray([t[0] for t in rows],dtype='float64')
        assert x.ndim==2 and np.isfinite(x).all()
        return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-10)
    # Preserve equal weight for each example even when two positions are used.
    def weights(rows):
        freq=Counter(x[5] for x in rows)
        return np.array([1/freq[x[5]] for x in rows])
    weights_fit=weights(fit)
    xd=unit(dev)
    X=unit(fit)
    mu=np.average(X,axis=0,weights=weights_fit)
    X-=mu
    xd-=mu
    X*=np.sqrt(weights_fit)[:,None]
    y=np.zeros((len(fit),len(ids)))
    for i,(_,a,b,gap,_,_) in enumerate(fit):
        assert a!=b and np.isfinite(gap)
        v=min(1.5,max(0.,(2.-gap)*.5))*np.sqrt(weights_fit[i])
        y[i,pos[a]]=v
        y[i,pos[b]]=-v
    # Only development examples choose the regularizer, rank and strength.
    kernel=X@X.T
    weights_dev=weights(dev)
    initial=np.asarray([v[3] for v in dev],float)
    assert np.isfinite(initial).all()
    def score(margins,rank,lam,scale):
        changes=int(np.count_nonzero(np.abs(margins-initial)>1e-7))
        loss=float(np.average(np.logaddexp(0,-margins),weights=weights_dev))
        return dict(rank=int(rank),lam=float(lam),scale=float(scale),loss=loss,
                    wins=int((margins>0).sum()),changes=changes,
                    lost=int(((initial>0)&(margins<=0)).sum()))
    base=score(initial,0,0.,0.)
    table=[base]; best=None
    for ratio in (.15,.65):
        lam=max(.001,np.trace(kernel)/len(fit)*ratio)
        W=X.T@np.linalg.solve(kernel+np.eye(len(X))*lam,y)
        # Diagonalise in token space (CPU); serialize at fixed width to
        # allow a bit-for-bit restoration independent of BLAS in session 2.
        _,v=np.linalg.eigh(W.T@W)
        for rank in (4,8,16):
            k=min(rank,len(ids),len(fit))
            left=np.zeros((X.shape[1],CAL_RANK)); right=np.zeros((len(ids),CAL_RANK))
            right[:,:k]=v[:,-k:]
            left[:,:k]=W@right[:,:k]
            delta=(xd@left)@right.T
            for strength in (.25,.5,1.):
                change=np.clip(delta*strength,-1.5,1.5)
                z=initial.copy()
                for i,(_,a,b,*_) in enumerate(dev):
                    if a in pos:z[i]+=change[i,pos[a]]
                    if b in pos:z[i]-=change[i,pos[b]]
                item=score(z,k,lam,strength)
                table.append(item)
                # Always measure the safest trained candidate on blind tasks.
                # Zero remains the reference. No fallback to an unearned win.
                key=(item['lost'], -item['wins'],item['loss'],strength,k)
                if best is None or key<best[0]:
                    best=key,item,encode_cal(nv,ids,mu,left,right*strength)
    _,choice,raw=best
    dev_ok=bool(choice['changes'] and choice['lost']==0 and
                choice['wins']>=base['wins'] and choice['loss']<base['loss']-1.e-6)
    return raw,dict(chosen=choice['scale'],rank=choice['rank'],lam=choice['lam'],scores=table,
                    dev_passed=dev_ok,baseline=base,selected=choice,tokens=len(ids),
                    features=len(fit),dev_features=len(dev),bytes=len(raw),already_scaled=True,
                    label='development token preferences only; independent paired exam required')
