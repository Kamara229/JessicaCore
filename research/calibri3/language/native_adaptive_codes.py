"""Training-only local discrete optimization of the native packed 8-weight codes.
A move changes one code index, not the number of bits or codebook size.
No independent dense optimizer weights; decoded views live for one update."""
import numpy as np
import torch
from .native_late_weights import records,ste

def decode(m):
    return ste(m.centers)[m.codes].reshape(m.shape)*m.actual_scales()[:,None]

@torch.no_grad()
def reassign(m,grad,guard,budget):
    if budget<=0:return 0,0.,0.
    centers=ste(m.centers)
    scale=m.actual_scales()[:,None,None]
    g=grad.reshape(*m.codes.shape,8)*scale
    r=guard.reshape_as(g)*scale
    scores=g@centers.T; costs=r@centers.T
    scores-=scores.gather(-1,m.codes[...,None])
    costs-=costs.gather(-1,m.codes[...,None])
    # Independent first-order replay constraint per reassignment, not a
    # substitute for later native exact validation.
    scores=scores.masked_fill(costs>0.,float("inf"))
    val,idx=scores.min(-1);flat=val.flatten()
    k=min(budget,int((flat<0).sum()))
    if not k:return 0,0.,0.
    loc=flat.topk(k,largest=False).indices
    replacement=idx.flatten()[loc]
    predicted=float(flat[loc].sum())
    protected=float(costs.reshape(-1,costs.shape[-1])[loc,replacement].sum())
    assert predicted<0 and protected<=1e-7
    m.codes.view(-1)[loc]=replacement
    return k,predicted,protected

def packed(codes,b,n):
    flat=codes.detach().cpu().numpy().astype(np.uint8).reshape(-1)
    assert int(flat.max())<(1<<b)
    bits=((flat[:,None]>>np.arange(b,dtype=np.uint8))&1).reshape(-1)
    buf=np.packbits(bits,bitorder="little").tobytes()
    assert len(buf)==n
    return buf

@torch.no_grad()
def export(raw,matrices,ids,path,adaptive):
    rec=records(raw);buf=bytearray(raw);rows=[]
    for m,i in zip(matrices,ids):
        o,cols,b,start,cent,scale,end=rec[i]
        assert m.shape==(o,cols)
        original=raw[start:cent];new=packed(m.codes,b,cent-start)
        # Padding bits are part of the original physical ABI; preserve them.
        used=(m.codes.numel()*b)%8
        if used:new=new[:-1]+bytes([(new[-1]&((1<<used)-1))|(original[-1]&~((1<<used)-1))])
        old=m.initial_codes
        changed=int((old!=m.codes).sum())
        assert adaptive or (changed==0 and new==original)
        buf[start:cent]=new
        for a,z in ((cent,m.centers),(scale,m.actual_scales())):
            v=z.detach().cpu().numpy().astype("<f2")
            assert np.isfinite(v).all()
            buf[a:a+v.nbytes]=v.tobytes()
        rows.append({"matrix":i,"bits":b,"groups":m.codes.numel(),"reassigned_groups":changed,
                     "packed_bytes_changed":sum(a!=b for a,b in zip(original,new))})
    assert len(buf)==len(raw)
    # Explicit record-scope proof and decode/pack verification using existing loader.
    from .native_late_weights import Matrix
    cursor=0
    for i in sorted(ids):
        start=rec[i][3];end=rec[i][6]
        assert buf[cursor:start]==raw[cursor:start];cursor=end
    assert buf[cursor:]==raw[cursor:]
    for m,i in zip(matrices,ids):
        restored=Matrix(bytes(buf),rec[i])
        assert torch.equal(restored.codes,m.codes)
    path.write_bytes(buf)
    return rows
