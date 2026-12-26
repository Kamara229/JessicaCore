"""K3-009. Weight-only C3 split codebook; traces reserved for measuring error.
Injected after k37moe.py. Files ending .bin are expendable FP32 runtime scratch.
"""
import os, shutil, struct, hashlib
from pathlib import Path
import numpy as np

_M39_HEADER=struct.Struct("<4sII32s")
_M39_C3="29c345c43e881f6a02b1d8cd403fdf3dc914f3d8d7e9d76abee7528f031c795c"

def _m39_pack(w,base):
    # Each C3 vector gets one additional choice. Split along a fixed
    # Hadamard basis, then minimize reconstruction error by Lloyd updates.
    # No held-out activations, target tokens or class labels are used.
    if _M37_HEADER.unpack_from(base)[1:3]!=(3,8):raise ValueError("not C3")
    rows,cols=w.shape
    if _m37_unpack(base).shape!=w.shape or not np.isfinite(w).all():
        raise ValueError("C3 source mismatch")
    original=np.frombuffer(base,"<f2",64,_M37_HEADER.size).reshape(8,8).astype(np.float32)
    signs=np.array([[1 if bin(i&j).count('1')%2==0 else -1 for j in range(8)] for i in range(8)],np.float32)
    book=np.vstack((original, original+np.float32(.375)*signs))
    blocks=w.astype(np.float64).reshape(-1,512)
    sigma=np.sqrt(np.mean(blocks*blocks,axis=1,keepdims=True))
    # The grid makes nearest-neighbour ties and accumulated sums deterministic.
    x=(np.rint(np.clip(blocks/np.maximum(sigma,1.e-12),-4,4)*128)/128).astype(np.float32).reshape(-1,8)
    sample=x[::max(1,len(x)//16384)]
    for _ in range(5):
        ix=_m37_nearest(sample,book)
        totals=np.zeros_like(book)
        np.add.at(totals,ix,sample)
        counts=np.bincount(ix,minlength=16)
        nz=counts>0
        book[nz]=np.rint(128*totals[nz]/counts[nz,None])/128
    ix=_m37_nearest(x,book)
    v=book[ix].reshape(-1,512).astype(np.float64)
    scales=(np.sum(v*blocks,axis=1)/np.maximum(np.sum(v*v,axis=1),1.e-12)).astype('<f2')
    if not np.isfinite(scales).all():raise ValueError("K39 invalid scales")
    codes=(ix[::2]|(ix[1::2]<<4)).tobytes()
    payload=book.astype('<f2').tobytes()+scales.tobytes()+codes
    meta=struct.pack('<4sII',b'M39S',rows,cols)
    return meta+hashlib.sha256(meta+payload).digest()+payload

def _m39_unpack(blob):
    if len(blob)<_M39_HEADER.size:raise ValueError("short M39S header")
    magic,rows,cols,digest=_M39_HEADER.unpack_from(blob)
    n=rows*cols
    if magic!=b'M39S' or not n or n%512 or cols%8 or len(blob)!=_M39_HEADER.size+256+n//256+n//16:
        raise ValueError("bad M39S record")
    offset=_M39_HEADER.size
    if hashlib.sha256(blob[:12]+blob[offset:]).digest()!=digest:
        raise ValueError("M39S checksum mismatch")
    book=np.frombuffer(blob,'<f2',128,offset).reshape(16,8).astype(np.float32)
    sc=np.frombuffer(blob,'<f2',n//512,offset+256).astype(np.float32)
    packed=np.frombuffer(blob,np.uint8,n//16,offset+256+n//256)
    ix=np.empty(n//8,dtype=np.uint8);ix[::2]=packed&15;ix[1::2]=packed>>4
    rec=book[ix].reshape(-1,512)*sc[:,None]
    if not np.isfinite(rec).all():raise ValueError("invalid M39S reconstruction")
    return rec.reshape(rows,cols)

def _m39_choose(traces,selected,expand):
    fixed=[];extra=[]
    for b in _M37_BLOCKS:
        rows,_=_m37_select(traces,b,512,frozen=selected)
        if len(rows)!=12:raise ValueError("incomplete K37 selection")
        fixed.extend((b,e,tier) for e,tier,_ in rows)
        if not expand:continue
        used={e for e,tier,count in rows}
        # Keep original 60 in exactly the same order, append 4 per stratum.
        candidates=[e for e in range(512) if e not in used and
                    all(len(traces.get((b,p,e),())) for p in _M37_PROJS)]
        if len(candidates)<12:raise ValueError("insufficient calibration trace coverage")
        counts=getattr(traces,"counts",{})
        candidates.sort(key=lambda e:(-max(counts.get((b,p,e),len(traces[b,p,e])) for p in _M37_PROJS),e))
        mid=(len(candidates)-4)//2
        for tier,subset in [('frequent',candidates[:4]),('middle',candidates[mid:mid+4]),('rare',candidates[-4:])]:
            extra.extend((b,e,tier) for e in subset)
    if len({(b,e) for b,e,tier in fixed+extra})!=len(fixed)+len(extra):
        raise ValueError("duplicate K39 slice")
    return fixed,extra

def _m39_impl(root,read,f,tensors,traces,fixed,extra):
    modes=['c3','better']+(['expanded'] if extra else [])
    for mode in modes:(root/mode).mkdir(exist_ok=False)
    metrics={k:dict(experts=0,parameters=0,bytes=0,measured_experts=0,
                    manifest=hashlib.sha256(),errors=[],by_tier={},weights=[],selection=[]) for k in modes}
    def write(mode,name,blob,decode):
        path=root/mode/(name+'.packed')
        path.write_bytes(blob)
        stored=path.read_bytes()
        if blob!=stored:raise ValueError("K39 readback mismatch")
        z=decode(stored)
        (root/mode/(name+'.bin')).write_bytes(z.astype('<f4',copy=False).tobytes())
        return z
    def account(mode,name,blob):
        entry=metrics[mode]
        entry['manifest'].update(name.encode()+hashlib.sha256(blob).digest())
        entry['bytes']+=len(blob)
    for pos,(block,e,tier) in enumerate(fixed+extra):
        budget(540)
        old=pos<len(fixed)
        improved='better' if old else 'expanded'
        refs=[];c3=[];better=[]
        for pi,p in enumerate(_M37_PROJS):
            name=f'{block}_{p}_{e}'
            w=read(f,tensors[block,p],e)
            refs.append(w)
            raw=_m37_pack(w,3,8,3700000+block*2048+e*3+pi)
            if old:
                c3.append(write('c3',name,raw,_m37_unpack))
                account('c3',name,raw)
            packed=_m39_pack(w,raw)
            better.append(write(improved,name,packed,_m39_unpack))
            account(improved,name,packed)
            if old and extra:
                for ext in ('.packed','.bin'):
                    src=root/'better'/(name+ext);dst=root/'expanded'/(name+ext)
                    try:os.link(src,dst)
                    except OSError:shutil.copyfile(src,dst)
                account('expanded',name,packed)
        v=traces.get((block,'gate',e),())
        if not len(v):v=traces.get((block,'up',e),())
        if len(v):
            x=np.asarray(v[:12],np.float32)
            ref=_m37_joint(*refs,x)
        for mode in (modes if old else ['expanded']):
            decoded=c3 if mode=='c3' else better
            rec=metrics[mode]
            rec['experts']+=1
            rec['selection'].append((block,e,tier))
            for a,z in zip(refs,decoded):
                rec['parameters']+=a.size
                rec['weights'].extend(_m37_error(a.reshape(1,-1),z.reshape(1,-1)))
            if len(v):
                rec['measured_experts']+=1
                err=_m37_error(ref,_m37_joint(*decoded,x))
                rec['errors'].extend(err)
                rec['by_tier'].setdefault(tier,[]).extend(err)
        if (pos+1)%6==0:
            emit('k39_packing',experts=pos+1,planned=len(fixed)+len(extra))
    for key,info in metrics.items():
        info['manifest_sha256']=info.pop('manifest').hexdigest()
        info['bpp']=8*info['bytes']/info['parameters']
        info['joint']=_m37_summary(info.pop('errors'))
        info['by_tier']={tier:_m37_summary(v) for tier,v in info['by_tier'].items()}
        info['weights']=_m37_summary(info['weights'])
        info['slices']=3*info['experts']
        info['fp32_scratch_bytes']=4*info['parameters']
        info['bytes_scope']='packed slice files incl header, checksum, table, scales and codes. Excludes filenames, experiment report and FP32 trial scratch.'
        info['joint_scope']='local SwiGLU on calibration inputs; not a task score'
        emit('k39_format',mode=key,**{k:v for k,v in info.items() if k!='selection'})
    return metrics

def pack39(root,build,mfile,traces,selected,expand=False):
    from gguf import GGUFReader
    from contextlib import nullcontext
    try:
        from threadpoolctl import threadpool_limits
        pool=threadpool_limits(limits=1,user_api='blas')
    except ImportError:pool=nullcontext()
    root=Path(root);mfile=Path(mfile)
    root.mkdir(exist_ok=True,parents=True)
    fixed,extra=_m39_choose(traces,selected,expand)
    # Including a fallback copy when hard links are unavailable.
    if shutil.disk_usage(root).free<(5500000000 if expand else 3000000000):
        raise OSError("not enough scratch space for K39 expert slices")
    reader=GGUFReader(str(mfile));tensors={}
    for t in reader.tensors:
        match=re.fullmatch(r"blk\.(\d+)\.ffn_(down|gate|up)_exps\.weight",t.name)
        if match:
            key=(int(match[1]),match[2])
            if key in tensors or len(t.shape)!=3 or int(t.shape[2])!=512:
                raise ValueError("unexpected MoE tensor "+t.name)
            tensors[key]=t
    if len(tensors)!=144 or sum(int(t.n_bytes) for t in tensors.values())!=33397145600:
        raise ValueError("K37 MoE inventory mismatch")
    read,backend=_m37_dequantizer(build,root)
    with pool,mfile.open('rb') as f:
        result=_m39_impl(root,read,f,tensors,traces,fixed,extra)
    result['c3']['matches_k37']=result['c3']['manifest_sha256']==_M39_C3
    if not result['c3']['matches_k37'] or result['c3']['bytes']!=15007680:
        raise ValueError("C3 digest differs from K3-007")
    return result
