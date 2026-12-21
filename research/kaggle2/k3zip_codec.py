"""Physical sparse PLE packs, dense projected rate, exact block archive measurements."""
import numpy as np, struct, hashlib
from pathlib import Path
from scipy.spatial import cKDTree
def train_zip(x,d,bits):
    x=np.asarray(x,np.float32);sc=np.maximum(np.sqrt(np.mean(x*x,axis=1,keepdims=True)),1e-8)
    a=(x/sc).reshape(-1,d)
    rng=np.random.default_rng(35005)
    if len(a)>180000:a=a[rng.choice(len(a),180000,replace=False)]
    k=2**bits;centers=a[rng.choice(len(a),k,replace=False)].copy();counts=np.ones(k,np.float64)
    for _ in range(90):
        v=a[rng.choice(len(a),min(4096,len(a)),replace=False)]
        ix=cKDTree(centers).query(v)[1];sums=np.zeros_like(centers);np.add.at(sums,ix,v)
        cnt=np.bincount(ix,minlength=k);new=counts+cnt
        centers=((centers*counts[:,None]+sums)/new[:,None]).astype(np.float32);counts=new
    return centers.astype("<f2")
def zip_pack(path,ids,x,book,bits):
    ids=np.asarray(ids,dtype="<u4");x=np.asarray(x,np.float32);d=book.shape[1];width=160
    assert len(ids)>0 and np.all(ids[1:]>ids[:-1]) and x.shape==(len(ids),160)
    assert 160%d==0 and 4<=bits<=8 and len(book)==2**bits
    centers=book.astype(np.float32);tree=cKDTree(centers);rowbytes=2+((160//d)*bits+7)//8
    ss=yy=dot=0.;errors=[]
    with open(path,"wb") as f:
        f.write(struct.pack("<4s5I",b"K35P",width,d,bits,len(ids),len(book)));f.write(book.tobytes());f.write(ids.tobytes())
        for i in range(0,len(ids),1024):
            a=x[i:i+1024];v=a.reshape(-1,160//d,d)
            sc=np.maximum(np.sqrt(np.mean(a*a,axis=1,keepdims=True)),1e-8)
            for _ in range(3):
                ix=tree.query((v/sc[:,:,None]).reshape(-1,d))[1].reshape(len(a),-1)
                q=centers[ix].reshape(len(a),160)
                sc=np.maximum(np.sum(a*q,axis=1,keepdims=True)/np.maximum(np.sum(q*q,axis=1,keepdims=True),1e-20),2**-24).astype("<f2").astype(np.float32)
            ix=tree.query((v/sc[:,:,None]).reshape(-1,d))[1].reshape(len(a),-1)
            raw=np.packbits(((ix[:,:,None]>>np.arange(bits))&1).astype(np.uint8).reshape(len(a),-1),axis=1,bitorder="little")
            packed=np.concatenate([sc.astype("<f2").view(np.uint8).reshape(len(a),2),raw],axis=1);assert packed.shape[1]==rowbytes
            f.write(packed.tobytes())
            dec=np.unpackbits(raw,axis=1,bitorder="little")[:,:160//d*bits].reshape(len(a),-1,bits)@(1<<np.arange(bits))
            assert np.array_equal(dec,ix)
            y=(centers[dec].reshape(-1,160)*sc).astype(np.float64);a=a.astype(np.float64)
            ss+=float(np.sum(a*a));yy+=float(np.sum(y*y));dot+=float(np.sum(a*y))
            errors.extend((np.linalg.norm(a-y,axis=1)/np.maximum(np.linalg.norm(a,axis=1),1e-12)).tolist())
    size=Path(path).stat().st_size
    return dict(rows=len(ids),bytes=size,physical_sparse_bpp=size*8/(160*len(ids)),dense_payload_bpp=rowbytes*8/160,dense_projected_bytes=rowbytes*320001536+24+book.nbytes,relative_rmse=(max(0,ss+yy-2*dot)/max(ss,1e-20))**.5,cosine=dot/max((ss*yy)**.5,1e-20),p95=float(np.percentile(errors,95)),d=d,bits=bits,book_sha256=hashlib.sha256(book.tobytes()).hexdigest())
def read_zip_row(path,id):
    with open(path,"rb") as f:
        magic,width,d,bits,n,k=struct.unpack("<4s5I",f.read(24));assert magic==b"K35P"
        book=np.frombuffer(f.read(k*d*2),"<f2").reshape(k,d).astype(np.float32);ids=np.frombuffer(f.read(n*4),"<u4")
        i=np.searchsorted(ids,id);assert i<n and ids[i]==id
        stride=2+((160//d)*bits+7)//8;f.seek(i*stride,1);rec=f.read(stride)
    sc=np.frombuffer(rec[:2],"<f2").astype(np.float32)[0];ix=np.unpackbits(np.frombuffer(rec[2:],np.uint8),bitorder="little")[:160//d*bits].reshape(-1,bits)@(1<<np.arange(bits))
    return (sc*book[ix]).reshape(-1)
