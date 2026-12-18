"""Experimental, indexed PLE archive; each ID occurs exactly once."""
import struct, numpy as np, zstandard as zstd
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from pathlib import Path
def train_book(x,g,bits):
    x=x.reshape(-1,g//2,2)
    s=np.maximum(np.sqrt(np.mean(x*x,axis=(1,2),keepdims=True)),1e-12)
    z=(x/s).reshape(-1,2)
    return MiniBatchKMeans(n_clusters=2**bits,batch_size=4096,n_init=3,max_iter=80,random_state=22022).fit(z).cluster_centers_.astype('<f2')
def make_archive(path,ids,x,book,g,bits):
    ids=np.asarray(ids,dtype='<u4')
    assert np.all(ids[1:]>ids[:-1]) and x.shape==(len(ids),160) and 160%g==0
    cent=book.astype(np.float32); tree=cKDTree(cent)
    n=len(ids); step=256; k=2**bits
    chunks=[]; errors=[]; S=0.; Y=0.; D=0.
    compressor=zstd.ZstdCompressor(level=9)
    for i in range(0,n,step):
        v=x[i:i+step].reshape(-1,g//2,2)
        sc=np.maximum(np.sqrt(np.mean(v*v,axis=(1,2),keepdims=True)),1e-12)
        for _ in range(5):
            ix=tree.query((v/sc).reshape(-1,2))[1].reshape(v.shape[:-1]); q=cent[ix]
            sc=np.maximum((np.sum(v*q,axis=(1,2),keepdims=True)/np.maximum(np.sum(q*q,axis=(1,2),keepdims=True),1e-20)).astype('<f2').astype(np.float32),np.float32(2**-24))
        ix=tree.query((v/sc).reshape(-1,2))[1].reshape(v.shape[:-1])
        packed=np.packbits(((ix.ravel()[:,None]>>np.arange(bits))&1).astype(np.uint8).ravel(),bitorder='little').tobytes()
        raw=sc.astype('<f2').tobytes()+packed
        enc=compressor.compress(raw); chunks.append(enc)
        restored=zstd.ZstdDecompressor().decompress(enc); assert restored==raw
        ng=len(v); scales=np.frombuffer(restored[:ng*2],'<f2').astype(np.float32).reshape(-1,1,1)
        codes=np.unpackbits(np.frombuffer(restored[ng*2:],np.uint8),bitorder='little')[:ng*g//2*bits].reshape(-1,bits)@(1<<np.arange(bits))
        y=(scales*cent[codes.reshape(ng,g//2)]).reshape(-1,160).astype(np.float64); a=v.reshape(-1,160).astype(np.float64)
        S+=float(np.sum(a*a));Y+=float(np.sum(y*y));D+=float(np.sum(a*y))
        errors.extend((np.linalg.norm(a-y,axis=1)/np.maximum(np.linalg.norm(a,axis=1),1e-12)).tolist())
    offsets=np.array([0]+list(np.cumsum([len(z) for z in chunks])),dtype='<u8')
    path=Path(path)
    with path.open('wb') as f:
        f.write(struct.pack('<4s6I',b'K25P',160,g,bits,n,step,k))
        f.write(book.tobytes());f.write(ids.tobytes());f.write(offsets.tobytes())
        for z in chunks:f.write(z)
    return dict(rows=n,archive_bytes=path.stat().st_size,archive_bpp=8*path.stat().st_size/(160*n),cosine=D/max((S*Y)**.5,1e-20),relative_rmse=(max(0,S+Y-2*D)/max(S,1e-20))**.5,p95_row_rmse=float(np.percentile(errors,95)),group=g,bits_per_pair=bits,unique_ids=True,includes_sparse_id_index=True)
